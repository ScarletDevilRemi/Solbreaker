"""Evaluate a colored-cell teacher inside a local Solbreaker Encounter."""
from collections import Counter
from dataclasses import dataclass


@dataclass
class AimChoice:
    target: int
    shell: int
    tick: int
    original: tuple
    chosen: tuple
    green_cells: int
    known_cells: int
    panel: tuple
    original_class: str | None


class ScopePolicy:
    # NPC scope observations run at 2 Hz. The ordinary turret continues to
    # traverse between observations; each trigger check measures a fresh disk.
    VIEW_INTERVAL = .5

    def __init__(self, director, team, mode, seats, view):
        self.director = director
        self.arena = director.arena
        self.team = team
        self.mode = mode
        self.seats = seats
        self.view = view
        self.aim = {}
        self.next_view = {}
        self.engagement = {}
        self.waiting = {}
        self.shots = {}
        self.first_intervention = None
        self.counts = Counter()

    def controls(self, tank):
        return (tank.team == self.team and tank.entity_id in self.seats
                and tank.account_id is None and tank.alive
                and tank.entity_id not in self.director.direct_control_entities
                and tank.entity_id not in self.arena.disabled_training_bots)

    def choose_point(self, tank, ai, selected, original, now):
        eid = tank.entity_id
        pending = self.waiting.get(eid)
        if pending and (pending['shell'] != tank.shell_id or pending['life'] != tank.generation):
            self.waiting.pop(eid)
        visible = selected if selected in ai.visible and original is not None else None
        previous = self.engagement.get(eid)
        if visible != previous:
            waiting = self.waiting.pop(eid, None)
            if waiting and previous not in ai.visible:
                self.counts['visibility_lost_while_waiting'] += 1
            self.engagement[eid] = visible
            if visible is not None:
                self.counts['visible_engagements'] += 1
        if visible is None:
            self.aim.pop(eid, None)
            self.next_view.pop(eid, None)
            return original
        key = (visible, tank.shell_id, tank.generation)
        deadline = self.next_view.get(eid)
        if deadline is not None and deadline[0] == key and now < deadline[1]:
            previous_choice = self.aim.get(eid)
            return previous_choice.chosen if previous_choice is not None else original
        self.next_view[eid] = key, now + self.VIEW_INTERVAL
        frame = self.view(self.arena, tank, ai, visible, now, reference_point=original)
        if frame is None or frame.aim_point is None:
            self.counts['fallbacks'] += 1
            self.aim.pop(eid, None)
            return original
        self.counts['valid_views'] += 1
        choice = AimChoice(visible, tank.shell_id, self.arena.step_count, tuple(original),
                           tuple(frame.aim_point), frame.green_cells, frame.known_cells,
                           frame.panel, frame.reference_kind)
        self.aim[eid] = choice
        if choice.original != choice.chosen:
            self.counts['aim_changes'] += 1
            self.counts['aim_from_' + (choice.original_class or 'unknown')] += 1
            if self.first_intervention is None:
                self.first_intervention = dict(
                    tick=choice.tick, entity=eid, target=visible, shell=choice.shell,
                    original_point=choice.original, chosen_point=choice.chosen,
                    original_class=choice.original_class, panel=choice.panel,
                    previous_game_point=tank.gun.point, shots_before=tank.shots)
        return choice.chosen

    def submit(self, tank, ai, target, now, fire):
        """Called only after the ordinary NPC's visibility and submission checks."""
        eid = tank.entity_id
        choice = self.aim.get(eid)
        valid = (choice is not None and choice.target == target.entity_id
                 and choice.target in ai.visible and choice.shell == tank.shell_id
                 and choice.chosen == tank.gun.point and not tank.gun.local
                 and 0 <= self.arena.step_count - choice.tick <=
                 round(self.VIEW_INTERVAL/self.arena.STEP) + self.director.DECISION_TICKS)
        view = self.view(self.arena, tank, ai, target.entity_id, now, gate_only=True) if valid else None
        reason = 'incumbent_fallback'
        if valid and self.mode == 'aim_only':
            reason = 'incumbent_timing'
        elif valid and view is not None and view.center_green is not None:
            # The local battle HUD reports zero aim time at full aim_progress.
            # Its game timer also accounts for continued motion and shot bloom.
            if view.center_green and view.green_fraction > .8:
                reason = 'circle_above_eighty_percent'
            elif view.center_green and tank.gun.aim_progress >= 1.:
                reason = 'game_aim_timer_finished'
            else:
                wait = self.waiting.setdefault(eid, dict(count=0, first_tick=self.arena.step_count,
                                                          shell=tank.shell_id, life=tank.generation))
                wait.update(count=wait['count']+1, last_tick=self.arena.step_count,
                            center_green=view.center_green, green_fraction=view.green_fraction,
                            game_aim_progress=tank.gun.aim_progress)
                self.counts['aim_waits'] += 1
                return

        before = tank.shots
        progress = tank.gun.aim_progress
        result = fire(tank, now)
        if tank.shots == before:
            self.counts['native_rejections'] += 1
            return result
        wait = self.waiting.pop(eid, None)
        if reason == 'incumbent_fallback':
            self.counts['fallback_accepted_shots'] += 1
            return result
        self.counts['scope_accepted_shots'] += 1
        self.counts[reason] += 1
        self.counts['accepted_from_' + (choice.original_class or 'unknown')] += 1
        self.shots[self.arena.next_shot] = dict(
            entity=eid, target=choice.target, shell=choice.shell, aim_tick=choice.tick,
            shot_tick=self.arena.step_count, reason=reason, prior_waits=wait['count'] if wait else 0,
            wait=wait,
            aim_changed=choice.original != choice.chosen, original_point=choice.original,
            chosen_point=choice.chosen, green_cells=choice.green_cells, known_cells=choice.known_cells,
            panel=choice.panel, original_class=choice.original_class,
            center_green=view.center_green if view is not None else None,
            green_fraction=view.green_fraction if view is not None else None,
            ring_radius=view.ring_radius if view is not None else None,
            game_aim_progress=progress, impact=None)
        return result

    def observe_events(self, events):
        # Observation of resolved projectiles is kept exclusively in the report.
        # Neither choose_point nor submit reads an impact entry.
        for event in events:
            if event.kind not in ('impact', 'shot_end'):
                continue
            shot = self.shots.get(event.data['shot'])
            if shot is None or shot['entity'] != event.actor or shot['impact'] is not None:
                continue
            result = event.data.get('result')
            hit = result is not None and result.hit is not None
            on_target = bool(hit and event.target == shot['target'])
            damage = event.data.get('applied_damage', 0)
            self.counts['impacts_on_selected'] += on_target
            self.counts['damaging_impacts'] += bool(on_target and damage > 0)
            shot['impact'] = dict(kind=event.kind, target=event.target, point=event.data.get('point'),
                                  outcome=result.outcome if result is not None else None,
                                  selected_target_hit=on_target, applied_damage=damage)

    def activity(self):
        return dict(mode=self.mode, team=self.team, controlled_entities=sorted(self.seats),
                    counts=dict(self.counts), first_intervention=self.first_intervention, examples=self.shots)


def install_scope_policy(director, team, mode, *, slots=None):
    from .bot_scope_view import scope_view
    from .neural_arena import _seats

    if mode not in ('aim_only', 'aim_then_wait') or team not in (1, 2):
        raise ValueError('Select aim_only or aim_then_wait for one Encounter team')
    arena = director.arena
    if getattr(arena, 'bot_scope_evidence', None) is None:
        raise ValueError('Missing local game scope evidence for this comparison')
    if getattr(director, 'scope_policy', None) is not None:
        raise ValueError('A scope policy is already installed in this room')
    roster = _seats(arena, team)
    slots = list(range(len(roster))) if slots is None else list(slots)
    if not slots or any(type(s) is not int or not 0 <= s < len(roster) for s in slots) or len(slots) != len(set(slots)):
        raise ValueError('Choose distinct in-range native bot slots')
    seats = {roster[slot] for slot in slots}
    if any(eid not in arena.training_bots or arena.vehicles[eid].account_id is not None for eid in seats):
        raise ValueError('The local scope experiment requires NPC seats')
    policy = ScopePolicy(director, team, mode, seats, scope_view)
    director.scope_policy = policy
    drain = arena.drain_events

    def observe_and_drain():
        events = drain()
        policy.observe_events(events)
        return events

    arena.drain_events = observe_and_drain
    return policy
