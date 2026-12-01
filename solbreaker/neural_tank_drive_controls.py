"""Evaluate learned Blitz driving keys while the ordinary stock bot handles combat."""
from collections import Counter

import numpy as np

from .neural_arena import _seats
from .neural_tank_controls import _DRIVE, _TURN


class StudentDriveControls:
    """Sample after personal perception. Apply the held keys before each native physics step."""
    def __init__(self, director, team, on_tick):
        arena = director.arena
        if (team not in (1, 2) or arena.bot_director is not director or arena.step_count or not arena.started
                or arena.players or arena.battle_mode != 'encounter' or arena.sandbox_enabled
                or arena.use_local_bot_policy or director.direct_control_teams or director.neural_teams
                or getattr(director, '_student_drive_controls', None) is not None):
            raise ValueError('Attach one driving policy at the start of a local offline Encounter')
        self.entity_ids = tuple(_seats(arena, team))
        self.arena = arena
        self.team = team
        self.batches = 0
        self.keys = None
        self.stats = Counter()
        self._in_tick = False
        self._applied_tick = None
        perceive, decide = director._perceive, director.step

        def sample(due, now):
            perceive(due, now)
            self._in_tick = True
            try:
                on_tick(self, now)
            finally:
                self._in_tick = False

        def drive(now):
            targets = decide(now)
            self.apply_held_keys()
            return targets

        director._student_drive_controls = self
        director._perceive = sample
        director.step = drive

    def apply(self, fast):
        if not self._in_tick or self._applied_tick == self.arena.step_count:
            raise RuntimeError('Expected one batched input per decision')
        a = np.asarray(fast)
        if a.shape != (7, 8) or a.dtype.kind not in 'iu' or (a[:, 2:4] < 0).any() or (a[:, 2:4] > 2).any():
            raise ValueError('Expected seven rows of native driving choices')
        self.keys = [_DRIVE[d] | _TURN[t] for d,t in a[:, 2:4]]
        self._applied_tick = self.arena.step_count
        self.batches += 1

    def apply_held_keys(self):
        if self.keys is None:
            return
        a = self.arena
        movement_bits = _DRIVE[0] | _DRIVE[2] | _TURN[0] | _TURN[2]
        for eid, flags in zip(self.entity_ids, self.keys, strict=True):
            tank = a.vehicles[eid]
            if not tank.alive or eid in a.disabled_training_bots:
                continue
            motion = a.world.motion.get(eid) if a.world is not None else None
            if motion is not None and not motion.grounded:
                flags = 0
            previous = tank.flags & movement_bits
            tank.flags = (tank.flags & ~movement_bits) | flags
            self.stats['living_drive_ticks'] += 1
            self.stats['keys_differed_from_stock_flags'] += previous != flags
            self.stats['ticks_with_driving_input'] += bool(flags)

    def activity(self):
        return dict(team=self.team, owned_slots=list(range(7)), batches=self.batches, totals=dict(self.stats),
                    learned_controls=['drive','turn'], combat_controller='stock',
                    actual_shots=sum(self.arena.vehicles[e].shots for e in self.entity_ids))
