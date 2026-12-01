"""Exclusive local player commands for the offline, fixed-step Encounter evaluator.

Head order matches TankActor's fast heads. The first two are interpreted as
manual game joint input in this headless adapter. There is no viewport, zoom,
mouse calibration, target lock or navigation controller. Slow intentions are
inputs to the actor's own fast heads and do not dispatch game commands.
"""
from collections import Counter
from numbers import Integral

import numpy as np

from .arena_commands import ArenaCommand, apply_at_tick
from .bot_ai import TrainingBot
from .entities import Player

HEADS = ('camera_x', 'camera_y', 'drive', 'turn', 'fire', 'zoom', 'ammo', 'supply')
CLASSES = (9, 9, 3, 3, 2, 2, 4, 4)
INPUT_SECONDS = .1
TRAVERSE_FRACTIONS = (-1., -.5, -.25, -1./12., 0., 1./12., .25, .5, 1.)
_DRIVE = (TrainingBot.REVERSE, 0, TrainingBot.FORWARD)
_TURN = (TrainingBot.LEFT, 0, TrainingBot.RIGHT)


class TankTeamControls:
    """Attach at run_game(on_start=...). on_tick(controls, now) may call apply once.

    Owned seats retain ordinary personal perception. They are in-memory local
    players until the arena closes, with the same input validation, physical
    joints and item gates as ordinary players. No services or sockets are used.
    """

    supported = dict(camera_x=True, camera_y=True, drive=True, turn=True, fire=True,
                     zoom=False, ammo=True, supply=True, target=False, goal=False,
                     rendered_camera=False)

    def __init__(self, director, team, on_tick, *, slots=tuple(range(7))):
        arena = director.arena
        if (type(team) is not int or team not in (1, 2) or not callable(on_tick)
                or arena.use_local_bot_policy or arena.battle_mode != 'encounter'
                or arena.sandbox_enabled or not arena.started or arena.step_count
                or arena.bot_director is not director):
            raise ValueError('Attach to the opening of an offline headless Encounter room')
        owners = director.direct_control_teams
        attached = {account for owner in owners.values() for account in owner.accounts.values()}
        if set(arena.players) != attached or team in owners or team in director.neural_teams:
            raise ValueError('The room or team already has an input owner')
        if director.match_strategy and team in director.match_strategy.variants:
            raise ValueError('An exclusive team cannot share a tactical controller')
        slots = tuple(slots)
        if (not slots or any(type(s) is not int or not 0 <= s <= 6 for s in slots)
                or len(set(slots)) != len(slots)):
            raise ValueError('Choose unique zero-based seat slots from 0 through 6')
        by_slot = {slot: eid for eid, (side,slot) in arena.spawn_slots.items() if side == team}
        if set(by_slot) != set(range(7)):
            raise ValueError('Expected seven initialized team seats')
        self.entity_ids = tuple(by_slot[s] for s in range(7))
        self.slots = tuple(sorted(slots))
        self.director, self.team, self.on_tick = director, team, on_tick
        self.accounts = {s: 1 + 7 * (team - 1) + s for s in self.slots}
        for s, account in self.accounts.items():
            eid = by_slot[s]
            if (eid not in arena.training_bots or eid in director.direct_control_entities
                    or eid in arena.disabled_training_bots or account in arena.players
                    or arena.vehicles[eid].account_id is not None):
                raise ValueError('A selected game seat already has a driver or is disabled')
        self._counters = {s: Counter() for s in self.slots}
        self._pending_fire = []
        self._callback_tick = self._applied_tick = None
        self._now = None
        self.batches = 0
        for s, account in self.accounts.items():
            eid = by_slot[s]
            tank = arena.vehicles[eid]
            # The ordinary room evaluator has already detached its temporary
            # setup host. The new owners exist only in this local Arena.
            avatar = arena.entity_base + 100 + account
            arena.players[account] = Player(account, tank.nickname, avatar, eid, team, loaded=True)
            tank.account_id = account
            tank.flags = 0
            tank.autoaim_target, tank.autoaim_offset = 0, None
            tank.gun.set_angles(tank.gun.yaw, tank.gun.pitch)
        director.direct_control_entities.update(by_slot[s] for s in self.slots)
        owners[team] = self

    def step(self, now):
        self._callback_tick = self.director.arena.step_count
        self._now = now
        try:
            self.on_tick(self, now)
        finally:
            self._callback_tick = None

    def _send(self, slot, action, *args):
        apply_at_tick(self.director.arena, ArenaCommand(self.accounts[slot], action, args, self._now))

    def apply(self, fast):
        """Apply one batch of integer categories [7,8]; button 1 requests one game pulse."""
        if self._callback_tick is None or self._applied_tick == self._callback_tick:
            raise RuntimeError('Apply at most one action batch from the native tick callback')
        a = np.asarray(fast)
        if (a.shape != (7, len(HEADS)) or a.dtype.kind not in 'iu'
                or (a < 0).any() or (a >= CLASSES).any()):
            raise ValueError('Expected seven rows of valid fast-head integer categories')
        self._applied_tick = self._callback_tick
        self.batches += 1
        arena = self.director.arena
        for slot in self.slots:
            tank = arena.vehicles[self.entity_ids[slot]]
            if not tank.alive or tank.entity_id in arena.disabled_training_bots:
                continue
            x, y, drive, turn, fire, zoom, ammo, supply = map(int, a[slot])
            stats = self._counters[slot]
            stats['live_decisions'] += 1
            flags = _DRIVE[drive] | _TURN[turn]
            self._send(slot, 'control', flags)
            stats['movement_inputs'] += bool(flags)
            # Use native hull-relative angles and authored joint rates only.
            # No entity, ray, world destination or rendered target is consulted.
            gun = tank.gun
            self._send(slot, 'aim_angles',
                       gun.yaw + TRAVERSE_FRACTIONS[x] * gun.yaw_rate * INPUT_SECONDS,
                       gun.pitch + TRAVERSE_FRACTIONS[y] * gun.pitch_rate * INPUT_SECONDS)
            stats['manual_traverse_inputs'] += x != 4 or y != 4
            stats['masked_zoom_requests'] += zoom
            if ammo:
                stats['ammo_presses'] += 1
                rack = (tank.loadout_shells or ())[::2]
                if ammo <= len(rack):
                    chosen = rack[ammo - 1]
                    before = tank.shell_id, tank.burst_switch_shell
                    self._send(slot, 'select_shell', 0, chosen)
                    stats['ammo_switches'] += before != (tank.shell_id, tank.burst_switch_shell)
                else:
                    stats['absent_ammo_slots'] += 1
            if supply:
                stats['supply_presses'] += 1
                item = tank.consumables[supply - 1] if supply <= len(tank.consumables) else None
                if item is not None:
                    uses = item.uses
                    self._send(slot, 'consumable', tank.entity_id, item.spec.ident, b'')
                    stats['consumables_used'] += item.uses - uses
                else:
                    stats['absent_supply_slots'] += 1
            if fire:
                stats['fire_presses'] += 1
                self._pending_fire.append(slot)

    def finish_tick(self, now):
        """Shoot after this interval's projectiles and ordinary joints have advanced."""
        arena = self.director.arena
        for slot in self._pending_fire:
            tank = arena.vehicles[self.entity_ids[slot]]
            shots = tank.shots
            self._send(slot, 'fire')
            count = self._counters[slot]
            count['accepted_fire_presses'] += tank.shots > shots
            count['immediate_shot_events'] += tank.shots - shots
        self._pending_fire.clear()

    def activity(self):
        arena = self.director.arena
        rows = {str(s): dict(entity_id=self.entity_ids[s], **self._counters[s],
                             actual_shots=arena.vehicles[self.entity_ids[s]].shots) for s in self.slots}
        counts = sum(self._counters.values(), Counter())
        return dict(team=self.team, owned_slots=list(self.slots), batches=self.batches,
                    supported=dict(self.supported), per_slot=rows, totals=dict(counts),
                    actual_shots=sum(r['actual_shots'] for r in rows.values()),
                    semantics=dict(manual_joint_rate_fractions=list(TRAVERSE_FRACTIONS),
                        joint_command_span_seconds=INPUT_SECONDS, horizontal='positive game turret yaw',
                        vertical='positive game gun pitch (down)', camera='no framebuffer or screen camera',
                        drive=['reverse','neutral','forward'], turn=['left','neutral','right'],
                        fire='one pulse at this tick for category 1; ordinary reload and burst rules',
                        ammo='0 retains; 1..3 press the installed rack slot',
                        supply='0 retains; 1..3 press the installed consumable slot',
                        zoom='unavailable', target='internal intent only', goal='internal intent only'))
