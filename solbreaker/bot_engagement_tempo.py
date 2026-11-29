"""Observe one game bot's engagement clock without changing its decisions."""
from collections import Counter
import math
from statistics import median


SLOW_METRES_PER_SECOND = .25


def shot_times(times, live_seconds):
    """Summarize confirmed launches relative to the start of active play."""
    times = tuple(times)
    if (not math.isfinite(live_seconds) or live_seconds < 0 or
            any(not math.isfinite(t) or t < 0 for t in times) or
            any(b < a for a, b in zip(times, times[1:]))):
        raise ValueError('Invalid active-play or shot time')
    intervals = [b - a for a, b in zip(times, times[1:])]
    return dict(shots=len(times), alive_seconds=round(live_seconds, 6),
                first_shot_seconds=round(times[0], 6) if times else None,
                last_shot_seconds=round(times[-1], 6) if times else None,
                interval_seconds=[round(dt, 6) for dt in intervals],
                median_interval_seconds=round(median(intervals), 6) if intervals else None)


def replay_tempo(match, *, survived):
    """Use the active arena period and verified owner-death observation, if applicable."""
    proof = match['evidence']
    start, end = proof['period_start'], proof['period_end']
    death = proof['owner_death']
    if survived != (death is None) or death is not None and not start <= death <= end:
        raise ValueError('Scorecard and recorded owner-death evidence disagree')
    stop = end if death is None else death
    if any(not start <= t <= stop for t in match['shots']):
        raise ValueError('Recorded launch outside the owner active interval')
    return shot_times((t-start for t in match['shots']), stop-start)


class SeatTempo:
    """Tag physical intervals with the seat's own perception and game input at their start."""

    def __init__(self, arena, seat, start):
        matches = [eid for eid, location in arena.spawn_slots.items() if location == tuple(seat)]
        if len(matches) != 1 or matches[0] not in arena.training_bots:
            raise ValueError('Expected one active game bot in the requested observation seat')
        self.bot = arena.vehicles[matches[0]]
        self.ai = arena.training_bots[matches[0]]
        self.traffic = arena.bot_director.traffic
        self.start = self.previous = start
        self.position = self.bot.pose.position
        self.state = self._state()
        self.intervals = []
        self.shots = []

    def _state(self):
        if self.ai.visible:
            contact = 'visible'
        elif self.ai.known:
            contact = 'known_only'
        else:
            contact = 'none_known'
        if self.traffic.immobilized(self.bot):
            movement = 'broken_track_or_engine'
        elif self.bot.entity_id in self.traffic.by_entity:
            movement = 'traffic_reservation'
        elif self.bot.flags & (self.ai.FORWARD | self.ai.REVERSE):
            movement = 'forward_or_reverse_input'
        elif self.bot.flags & (self.ai.LEFT | self.ai.RIGHT):
            movement = 'turn_only_input'
        else:
            movement = 'no_drive_input'
        return contact, movement

    def tick(self, now):
        if self.state is None:
            return
        dt = now - self.previous
        if dt <= 0:
            raise ValueError('Game observation clock must advance')
        pos = self.bot.pose.position
        slow = math.hypot(pos[0]-self.position[0], pos[2]-self.position[2]) < SLOW_METRES_PER_SECOND * dt
        contact, movement = self.state
        tags = (contact, movement if slow else None)
        # Preserve state transitions, permitting a timestamped death or round
        # end to clip an earlier interval when terminal outcomes are delivered.
        if not self.intervals or self.intervals[-1][1] != tags:
            self.intervals.append((self.previous, tags))
        self.position, self.previous = pos, now
        self.state = self._state() if self.bot.alive else None

    def record_shot(self, actor, at):
        if actor == self.bot.entity_id:
            self.shots.append(at-self.start)

    def result(self, finish):
        stop = finish if self.bot.alive else min(finish, self.bot.death_at)
        exposure = Counter(dict.fromkeys(('none_known', 'known_only', 'visible'), 0.))
        slow = Counter()
        first_visible = None
        for index, (begin, (contact, movement)) in enumerate(self.intervals):
            if begin >= stop:
                break
            end = self.intervals[index+1][0] if index+1 < len(self.intervals) else self.previous
            dt = max(0., min(end, stop) - begin)
            exposure[contact] += dt
            if movement is not None:
                slow[movement] += dt
            if contact == 'visible' and first_visible is None and dt:
                first_visible = round(begin - self.start, 6)
        live = stop-self.start
        if abs(sum(exposure.values())-live) > 1e-5:
            raise ValueError('Observed perception intervals do not cover the living seat')
        return dict(**shot_times(self.shots, live), first_visible_seconds=first_visible,
                    perception_seconds={k:round(v, 6) for k,v in exposure.items()},
                    slow_seconds_by_state={k:round(v, 6) for k,v in slow.items()})
