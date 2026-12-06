"""Multi-agent 7v7 Encounter environment at 10 Hz (6 fixed ticks per step).

Every action is delivered as client RPC bytes through ``battle.dispatch_input``
(``HeadlessArena.send_*``): control flags, a world aim point, fire, shell selection
and consumable use. Nothing moves a tank or turret directly; the turret traverses
toward the aim point at its real speed and dispersion blooms physically.

Action (per policy seat, a dict of ints):

=============  =========  =====================================================
``drive``      9          none, F, B, L, R, FL, FR, BL, BR (control flags)
``target``     8          0 = no target, k = enemy slot k-1 (must be spotted)
``cell``       144        aim cell on the target's 12x12 grid (row*12+col)
``sub``        16         4x4 sub-cell inside ``cell`` (row*4+col): the aim point is the
                          centre of one pixel of the 48x48 shading the policy observes
``lead``       45         9 forward/back x 5 sideways target-frame speeds, times
                          the shell's flight time to the target
``look``       48         16 yaw x 3 pitch, used only when there is no target
``fire``       2          send Fire
``shell``      4          0 = keep, k = select shell slot k-1
``consumable`` 4          0 = none, k = use consumable slot k-1
``key_w/a/s/d`` 3 each   optional (``rl.keys``): keep / press / release that key; held keys
                          persist and are sent every step. A seat that sends any key event
                          drives by held keys; ``obs['keys_held']`` gives its held W, A, S, D.
``goal``       1026       optional (``rl.goal``, parked): a 32x32 map cell to drive to, hold, or
                          free drive (use ``drive``). A decision is kept for 1 s unless
                          interrupted; ``obs['goal_due']`` says when a new one is taken.
                          Without ``goal`` the seat free-drives as before.
=============  =========  =====================================================

Rewards are returned per component (see ``REWARD_COMPONENTS``); a timeout counts as
a loss for both teams. All components except ``spotting_assist`` and ``win`` are deltas of
the server's own per-tank tally (``TALLY_FIELDS``); ``info['tally']`` carries the cumulative
tally for all 14 tanks.

Observation additions: ``shading`` (5, 48, 48) one-hot classes for the current target
(``shading_raster.RasterShader``, same pixel centres as ``cell``+``sub``), and
``enemy_shading`` (7, 5, 12, 12): a coarse 12x12 shading of every visible enemy slot, so
the policy can compare targets before switching (zeros and ``enemy_shading_valid`` False
for unseen slots). ``privileged_state()`` exposes full state for critics and is
never mixed into the actor observation.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .arena_factory import STEP, build_arena, tier_x_loadout, MapResources
from .client_view import ClientView, vehicle_card
from .shading import GRID, grid_for
from .shading_raster import FINE, RasterShader

SUB = FINE // GRID                     # 4 x 4 sub-cells per aim cell
ENEMY_SHADING_PERIOD = 5               # steps between refreshes of the per-enemy coarse shading
FINE_SHADING_PERIOD = 1                # steps a target's fine shading may be reused (1 = always fresh)

TICKS_PER_STEP = 6
from .keys import (BACKWARD, DRIVE_FLAGS, FORWARD, KEY_HEADS, LEFT, RIGHT,  # noqa: F401 (re-exported)
                   apply_events, held_vector)
LEAD_FORWARD = tuple(v * 3. for v in range(-4, 5))      # m/s along the target hull: -12..12
LEAD_SIDE = tuple(v * 3. for v in range(-2, 3))          # m/s across the target hull: -6..6
LOOK_YAWS = 16
LOOK_PITCHES = (-.06, 0., .06)                            # radians relative to horizontal
LOOK_DISTANCE = 300.
ACTION_SIZES = dict(drive=9, target=8, cell=GRID * GRID, sub=SUB * SUB, lead=len(LEAD_FORWARD) * len(LEAD_SIDE),
                    look=LOOK_YAWS * len(LOOK_PITCHES), fire=2, shell=4, consumable=4)
REWARD_COMPONENTS = ('damage_dealt', 'damage_received', 'kills', 'tracking_assist', 'spotting_assist',
                     'damage_blocked', 'capture_points', 'defense_points', 'win')
# Reward components read as deltas of the server's own per-vehicle battle tally.
TALLY_FIELDS = dict(damage_dealt='damage', damage_received='damage_received', kills='kills',
                    tracking_assist='assisted_damage', damage_blocked='blocked_damage',
                    capture_points='capture_points', defense_points='defense_points')


def noop_action():
    return dict(drive=0, target=0, cell=GRID * GRID // 2, sub=0, lead=len(LEAD_FORWARD) * len(LEAD_SIDE) // 2,
                look=0, fire=0, shell=0, consumable=0)


class BlitzEnv:
    """``reset(seed, map_key, lineup, policy_seats) -> {seat: obs}``; ``step({seat: action})``."""

    def __init__(self, game, *, minutes=7, shading=True, enemy_shading=True, cache_resources=True,
                 randomize=True):
        self.game = game
        # Seeded spawn-set assignment and per-game bot aim noise (see ``build_arena``).
        self.randomize = randomize
        self.minutes = minutes
        self.shading_enabled = shading
        self.enemy_shading_enabled = enemy_shading
        self.cache_resources = cache_resources
        self._resources = {}
        self.match = None
        self.timings = dict(input=0., ticks=0., observe=0., shading=0., steps=0)

    # -- lifecycle ---------------------------------------------------------
    def _map_resources(self, map_key):
        if not self.cache_resources:
            return None
        if map_key not in self._resources:
            self._resources[map_key] = MapResources(self.game, map_key)
        return self._resources[map_key]

    def close(self):
        if self.match is not None:
            self.match.close()
            self.match = None
        for resources in self._resources.values():
            resources.close()
        self._resources.clear()

    def _variation(self):
        return dict(swap_spawns='seeded', seeded_noise=True) if self.randomize else {}

    def reset(self, seed, map_key, lineup=None, policy_seats=(), strategies=None):
        """``strategies`` (e.g. ``{2: 'win-seeking-pilot'}``) gives the stock bots of a team a scripted
        match strategy (RL opponents)."""
        if self.match is not None:
            self.match.close()
        self.match = build_arena(self.game, map_key, seed, lineup, policy_seats, minutes=self.minutes,
                                 resources=self._map_resources(map_key), strategies=strategies,
                                 **self._variation())
        match, arena = self.match, self.match.arena
        cards = {eid: vehicle_card(*self._loadout(seat)) for seat, eid in match.seats.items()}
        self.views = {seat: ClientView(match, seat, cards, arena.terrain, match.resources.raster) for seat in match.accounts}
        self.shader = RasterShader(arena) if self.shading_enabled else None
        self.targets = {seat: None for seat in match.accounts}
        from .goal import GoalDriver, GoalPlanner
        planner = GoalPlanner.from_raster(match.resources.raster)
        self.goal_drivers = {seat: GoalDriver(planner, arena.map_spec.bounds) for seat in match.accounts}
        self.step_index = 0
        self.held = {seat: 0 for seat in match.accounts}       # rl.keys held flags
        self._enemy_memo = {}
        self._fine_memo = {}
        self._health = {eid: v.health for eid, v in arena.vehicles.items()}
        self._tally = {eid: self._read_tally(v) for eid, v in arena.vehicles.items()}
        self.spotting_assist = dict.fromkeys(arena.vehicles, 0.)
        self._rewards = None
        return {seat: self._observe(seat) for seat in match.accounts}

    def _loadout(self, seat):
        load = tier_x_loadout(self.game, *self.match.lineup[seat])
        return load.definition, load.vehicle_class

    # -- actions -----------------------------------------------------------
    def _apply(self, seat, action):
        match, arena = self.match, self.match.arena
        own = arena.vehicles[match.seats[seat]]
        if not own.alive or arena.finished_at:
            return
        view = self.views[seat]
        driver = self.goal_drivers[seat]
        goal = action.get('goal')
        if goal is not None and driver.due(self.step_index):
            driver.decide(goal, self.step_index, own.health)
        if any(k in action for k in KEY_HEADS):
            self.held[seat] = apply_events(self.held[seat], action)
            free = self.held[seat]
        else:
            # Per-step drive class: the held keys are that class's flags (observed next step).
            self.held[seat] = free = DRIVE_FLAGS[int(action.get('drive', 0))]
        x, _, z = own.pose.position
        match.send_control(seat, driver.flags(self.step_index, x, z, own.pose.yaw, own.health, free))
        slot = int(action.get('shell', 0))
        if slot:
            shells = sorted(own.ammo_by_shell)
            if slot - 1 < len(shells) and own.ammo_by_shell[shells[slot - 1]] > 0:
                match.send_select_shell(seat, shells[slot - 1])
        target = int(action.get('target', 0))
        target_entity = view.enemies[target - 1] if target else None
        if target_entity is not None and target_entity in view.visible_enemies():
            point = self.aim_point(own, arena.vehicles[target_entity], int(action.get('cell', 0)),
                                   int(action.get('lead', 0)), int(action.get('sub', 0)))
            self.targets[seat] = target_entity
        else:
            point = self.look_point(own, int(action.get('look', 0)))
            self.targets[seat] = None
        match.send_aim_point(seat, point)
        slot = int(action.get('consumable', 0))
        if slot and slot - 1 < len(own.consumables) and own.consumables[slot - 1] is not None:
            match.send_consumable(seat, own.consumables[slot - 1].spec.ident)
        if action.get('fire'):
            match.send_fire(seat)

    def aim_point(self, own, target, cell, lead, sub=0):
        """Target + cell + sub-cell + lead -> the world point a client's reticle would send."""
        arena = self.match.arena
        grid = grid_for(arena, own, target)
        row, col = divmod(cell % (GRID * GRID), GRID)
        sub_row, sub_col = divmod(sub % (SUB * SUB), SUB)
        point = pixel_point(grid, row * SUB + sub_row, col * SUB + sub_col)
        forward_index, side_index = divmod(lead % (len(LEAD_FORWARD) * len(LEAD_SIDE)), len(LEAD_SIDE))
        shell = arena.shell_for(own)
        flight = grid.distance / max(getattr(shell, 'speed', 1.), 1.)
        yaw = target.pose.yaw
        forward = np.array((math.sin(yaw), 0., math.cos(yaw)))
        right = np.array((math.cos(yaw), 0., -math.sin(yaw)))
        point = point + (LEAD_FORWARD[forward_index] * forward + LEAD_SIDE[side_index] * right) * flight
        return tuple(map(float, point))

    def look_point(self, own, look):
        arena = self.match.arena
        yaw_index, pitch_index = divmod(look % (LOOK_YAWS * len(LOOK_PITCHES)), len(LOOK_PITCHES))
        origin, _ = arena.shot_ray(own)
        yaw = own.pose.yaw + yaw_index * math.tau / LOOK_YAWS
        pitch = LOOK_PITCHES[pitch_index]
        direction = (math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch))
        return tuple(o + d * LOOK_DISTANCE for o, d in zip(origin, direction))

    # -- stepping ----------------------------------------------------------
    def step(self, actions):
        match, arena = self.match, self.match.arena
        started = time.perf_counter()
        for seat in sorted(match.accounts):
            self._apply(seat, actions.get(seat, noop_action()))
        after_input = time.perf_counter()
        self._rewards = {seat: dict.fromkeys(REWARD_COMPONENTS, 0.) for seat in match.accounts}
        views = tuple(self.views.values())

        def on_tick(events):
            for view in views:
                view.on_tick(events)
            self._score(events)

        match.advance(TICKS_PER_STEP, on_tick=on_tick)
        self.step_index += 1
        after_ticks = time.perf_counter()
        self._tally_deltas()
        terminated = bool(arena.finished_at)
        if terminated:
            for seat in match.accounts:
                self._rewards[seat]['win'] = 1. if arena.winner == seat[0] else -1.
        observations = {seat: self._observe(seat) for seat in match.accounts}
        done = time.perf_counter()
        t = self.timings
        t['input'] += after_input - started
        t['ticks'] += after_ticks - after_input
        t['observe'] += done - after_ticks
        t['steps'] += 1
        terminations = {seat: terminated or not arena.vehicles[match.seats[seat]].alive for seat in match.accounts}
        terminations['__all__'] = terminated
        truncations = {seat: False for seat in match.accounts}
        truncations['__all__'] = False
        info = dict(tick=arena.step_count, winner=arena.winner if terminated else None,
                    finish_reason=arena.finish_reason if terminated else None, tally=self.tally())
        return observations, self._rewards, terminations, truncations, info

    @staticmethod
    def _read_tally(vehicle):
        return {name: float(getattr(vehicle, field, 0) or 0) for name, field in TALLY_FIELDS.items()}

    def tally(self):
        """Cumulative per-tank battle tally for all 14 seats (stock bots included)."""
        match, arena = self.match, self.match.arena
        out = {}
        for seat, entity in match.seats.items():
            row = self._read_tally(arena.vehicles[entity])
            row['spotting_assist'] = self.spotting_assist[entity]
            out[seat] = row
        return out

    def _tally_deltas(self):
        match, arena = self.match, self.match.arena
        for seat in self._rewards:
            entity = match.seats[seat]
            now = self._read_tally(arena.vehicles[entity])
            before = self._tally[entity]
            for name, value in now.items():
                self._rewards[seat][name] += value - before[name]
            self._tally[entity] = now
        for entity, vehicle in arena.vehicles.items():
            if match.entity_seat.get(entity) not in self._rewards:
                self._tally[entity] = self._read_tally(vehicle)

    def _score(self, events):
        """Spotting assist: enemy damage dealt by a teammate to a target this tank spotted.

        The server tally has no spotting assist (its ``assisted_damage`` is tracking only),
        so it is credited here from ``arena.last_spotters`` (the latest observer that
        spotted the target). Everything else comes from the server tally.
        """
        arena = self.match.arena
        seat_of = self.match.entity_seat
        for event in events:
            if event.kind != 'health' or event.target not in self._health:
                continue
            before, after = self._health[event.target], event.data['health']
            self._health[event.target] = after
            damage = before - after
            if damage <= 0:
                continue
            victim = arena.vehicles[event.target]
            shooter = arena.vehicles.get(event.actor)
            if shooter is None or shooter.team == victim.team:
                continue
            spotter = arena.last_spotters.get(event.target)
            if spotter is None or spotter == event.actor or arena.vehicles[spotter].team != shooter.team:
                continue
            self.spotting_assist[spotter] += damage
            spotter_seat = seat_of.get(spotter)
            if spotter_seat in self._rewards:
                self._rewards[spotter_seat]['spotting_assist'] += damage

    # -- observations ------------------------------------------------------
    def _observe(self, seat):
        started = time.perf_counter()
        obs = self.views[seat].observation()
        shading = np.zeros((5, FINE, FINE), np.float32)
        valid = False
        target = self.targets.get(seat)
        arena = self.match.arena
        own = arena.vehicles[self.match.seats[seat]]
        view = self.views[seat]
        visible = view.visible_enemies() if own.alive else ()
        if self.shader is not None and target is not None and target in visible:
            shade_started = time.perf_counter()
            step = self.timings['steps']
            kept = self._fine_memo.get(seat)
            if kept is not None and kept[1] == target and step - kept[0] < FINE_SHADING_PERIOD:
                classes = kept[2]
            else:
                classes, _ = self.shader.shade(own, arena.vehicles[target], FINE)
                self._fine_memo[seat] = (step, target, classes)
            self.timings['shading'] += time.perf_counter() - shade_started
            shading[classes, np.arange(FINE)[:, None], np.arange(FINE)[None, :]] = 1.
            valid = True
        obs['shading'] = shading
        obs['shading_valid'] = np.array(valid)
        obs['enemy_shading'], obs['enemy_shading_valid'] = self._enemy_shading(seat, own, view, visible)
        obs['action_mask_target'] = np.concatenate(([True], obs['enemy_mask']))
        held = getattr(self, 'held', {}).get(seat)                 # (TeacherRecorder has none)
        if held is not None:
            obs['keys_held'] = held_vector(held)
        driver = getattr(self, 'goal_drivers', {}).get(seat)
        if driver is not None:
            obs['goal_due'] = np.array(driver.due(self.step_index))
            obs['goal_current'] = np.array(driver.goal, np.int16)
        self.timings['observe_inner'] = self.timings.get('observe_inner', 0.) + time.perf_counter() - started
        return obs

    def _enemy_shading(self, seat, own, view, visible):
        """Coarse 12x12 shading of every visible enemy, refreshed every ``ENEMY_SHADING_PERIOD``
        steps (and at once for an enemy that just became visible); in between the last
        result is repeated, so it can be up to 0.4 s old. The current target's fine shading
        is always fresh."""
        slots = len(view.enemies)
        memo = self._enemy_memo.setdefault(seat, {})
        enemy = np.zeros((slots, 5, GRID, GRID), np.float32)
        valid = np.zeros(slots, bool)
        if self.shader is None or not self.enemy_shading_enabled:
            return enemy, valid
        started = time.perf_counter()
        step = self.timings['steps']
        arena = self.match.arena
        for k, entity in enumerate(view.enemies):
            if entity not in visible:
                memo.pop(entity, None)
                continue
            entry = memo.get(entity)
            if entry is None or step - entry[0] >= ENEMY_SHADING_PERIOD:
                classes, _ = self.shader.shade(own, arena.vehicles[entity], GRID)
                entry = memo[entity] = (step, classes)
            enemy[k, entry[1], np.arange(GRID)[:, None], np.arange(GRID)[None, :]] = 1.
            valid[k] = True
        self.timings['enemy_shading'] = self.timings.get('enemy_shading', 0.) + time.perf_counter() - started
        return enemy, valid

    def privileged_state(self):
        """Full simulator state for training-time critics only (never an actor input)."""
        arena = self.match.arena
        rows = {}
        for seat, entity in self.match.seats.items():
            v = arena.vehicles[entity]
            rows[seat] = dict(position=tuple(v.pose.position), yaw=v.pose.yaw, speed=v.speed, health=v.health,
                              max_health=v.max_health, alive=v.alive, turret_yaw=v.gun.yaw, gun_pitch=v.gun.pitch,
                              reload_left=max(0., v.reload_at - arena.simulation_time) if v.reload_at else 0.,
                              clip=v.clip, ammo=dict(v.ammo_by_shell), shell=v.shell_id,
                              spotted_by_enemy=not v.mad_unspotted, damage=v.damage, kills=v.kills)
        capture = arena.base_capture
        return dict(vehicles=rows, time=arena.simulation_time - arena.started,
                    capture=tuple(capture.totals) if capture is not None else None)


def pixel_point(grid, row, col, n=FINE):
    """World centre of pixel (row, col) of an n x n grid (same points as the shading)."""
    c, r, u = np.asarray(grid.center), np.asarray(grid.right), np.asarray(grid.up)
    x = ((col + .5) / n - .5) * grid.width
    y = (.5 - (row + .5) / n) * grid.height
    return c + r * x + u * y


def random_action(rng, obs):
    """Uniform random valid action (benchmarks only)."""
    mask = obs['action_mask_target']
    targets = np.flatnonzero(mask)
    return dict(drive=int(rng.integers(9)), target=int(rng.choice(targets)), cell=int(rng.integers(GRID * GRID)),
                sub=int(rng.integers(SUB * SUB)),
                lead=int(rng.integers(ACTION_SIZES['lead'])), look=int(rng.integers(ACTION_SIZES['look'])),
                fire=int(rng.random() < .3), shell=int(rng.random() < .02) * int(rng.integers(1, 4)),
                consumable=int(rng.random() < .01) * int(rng.integers(1, 4)))
