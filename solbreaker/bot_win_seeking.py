"""Decide when to press the Encounter button using the public match HUD."""
from dataclasses import dataclass


@dataclass
class WinSeeking:
    next_review: float = 0.
    last_event: float | None = None
    last_score: tuple | None = None
    friendly_peak: float = 0.
    mode: str = 'opening'

    def review(self, arena, team, now, counts):
        if now < self.next_review:
            return self.mode
        self.next_review = now + 1.
        capture = arena.base_capture
        progress, _ = capture.view()
        friendly, opposing = (progress[team-1], progress[2-team])
        scores = [0, 0]
        friends_alive = 0
        for tank in arena.vehicles.values():
            # Credited eliminations are public scoreboard events. Only friendly
            # vehicles contribute any other live state to this decision.
            scores[tank.team-1] += tank.kills
            if tank.team == team and tank.alive:
                friends_alive += 1
        score = tuple(scores)
        elapsed = now - arena.started
        remaining = max(0., arena.battle_seconds - elapsed)
        if self.last_event is None or self.last_score != score or friendly >= self.friendly_peak + 5:
            self.last_event = now
            self.friendly_peak = friendly
        self.last_score = score
        # The public counter rounds down. Give it one extra point for an
        # optimistic bound before abandoning the chance of a flag victory.
        can_capture = friendly + 1. + remaining * capture.point.max_points_per_second >= capture.TARGET
        if not can_capture:
            deficit = scores[2-team] - scores[team-1]
            mode = 'deny' if deficit >= 3 and friends_alive <= 2 else 'finish'
        elif (self.mode == 'press' or opposing >= 20 or remaining <= arena.battle_seconds * .5
              or elapsed >= 90. and now - self.last_event >= 45.):
            mode = 'press'
        else:
            mode = 'opening'
        if self.mode != mode:
            counts['win_seeking_' + mode] += 1
        self.mode = mode
        return mode
