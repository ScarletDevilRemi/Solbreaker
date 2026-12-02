"""Client-equivalent observations for one policy seat.

Implementation (b) of the stage 0 spec: the view reads arena state, but only
through the same visibility rules ``battle.py`` applies when it builds that
player's byte stream:

* motion: ``world_motion_messages`` sends a pose for every present vehicle that is
  not ``mad_games.concealed`` from the viewer's team (allies, spotted enemies and
  wrecks); unspotted enemies are omitted, so the client keeps a last-known pose;
* ``health`` events for a concealed enemy are dropped unless lethal
  (``hidden_from_team``); ``mad_cloak`` un-hiding carries that enemy's health;
* ``shot`` and ``killed`` events go to every client (tracers and the kill feed),
  so the time since any enemy last fired is known;
* reload timers are visible for allies only (``_can_view_reload``); own reload,
  ammunition, consumables and gun marker are the owner's private messages;
* turret yaw and gun pitch arrive packed with every motion pose (property 2), so a
  visible enemy's gun direction is known;
* module state (Vehicle properties 7-9: state modifiers such as fire and torn tracks,
  critical and destroyed devices; ``module_state`` / ``state_modifiers`` events) is
  sent for allies and visible enemies only: changes to an enemy concealed from the
  viewer's team are not sent (live client: you do not learn you damaged an enemy you
  cannot see), and ``mad_cloak`` un-hiding carries a fresh snapshot; own crew
  injuries are the owner's Avatar method 16.

The view consumes events and motion frames every fixed tick (as a client would)
and the parity test (``tests/test_rl_client_view.py``) decodes the real byte
stream (implementation (a)) and checks every field below tick by tick.

Nothing here reads an unspotted enemy's live pose, health, reload, ammunition or
consumables. ``privileged_state`` (for critics) lives in ``env.py``, not here.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from types import SimpleNamespace

import numpy as np

from .. import mad_games
from ..battle import AMMO_RACK_DEVICE, ENGINE_DEVICE, FUEL_TANK_DEVICE, GUN_DEVICE, TRACK_DEVICES, present_vehicles
from ..consumables import ACTIVE, READY

HISTORY_SECONDS = 2.
HISTORY_TAPS = (.5, 1., 1.5, 2.)          # seconds before the latest sighting
LOCAL_CELLS, LOCAL_SPACING = 32, 4.        # egocentric terrain raster: 128 m square
MAP_CELLS = 32                              # whole-map raster
MAP_CHANNELS = ('height', 'self', 'allies', 'enemies_visible', 'enemies_last_known', 'capture_point',
                'cover', 'foliage', 'water', 'blocked')
LOCAL_CHANNELS = ('height', 'cover', 'foliage', 'water', 'blocked')
FIRE_MODIFIER = 4
CREW_ROLES = ('commander', 'gunner', 'driver', 'loader')
CLASSES = ('lightTank', 'mediumTank', 'heavyTank', 'AT-SPG')
CARD_SIZE = 12
MODULE_FEATURES = 6        # tracks broken, engine, gun, ammo rack, fuel damaged, on fire
ALLY_FEATURES = 12 + MODULE_FEATURES + CARD_SIZE
ENEMY_FEATURES = 15 + 2 + 2 * len(HISTORY_TAPS) + MODULE_FEATURES + CARD_SIZE
OWN_FEATURES = 52
POSITION_SCALE = 500.


@dataclass
class Known:
    """What this client has been told about one vehicle."""
    team: int
    health: int
    alive: bool = True
    visible: bool = False
    seen_at: float | None = None
    position: tuple | None = None
    yaw: float = 0.
    fired_at: float | None = None
    gun_packed: bytes | None = None         # turret yaw / gun pitch from the motion stream
    critical: tuple = ()                    # Vehicle property 8
    destroyed: tuple = ()                   # Vehicle property 9
    modifiers: tuple = ()                   # Vehicle property 7 (fire, torn tracks...)
    history: deque = field(default_factory=lambda: deque())   # (time, x, z) while visible


def vehicle_card(definition, vehicle_class):
    """Static installed-data card (client-local): class, HP, mobility, gun and shells."""
    weapon = definition.weapon
    shells = list(weapon.shells)[:3] + [None] * (3 - min(3, len(weapon.shells)))
    card = [float(vehicle_class == c) for c in CLASSES]
    card += [definition.health / 3000., definition.drive.forward / 20., weapon.reload / 20.,
             getattr(definition, 'view_range', 250.) / 445.]
    for shell in shells[:2]:
        card += [0., 0.] if shell is None else [shell.damage / 800., shell.penetration[0] / 400.]
    return card[:CARD_SIZE]


class ClientView:
    def __init__(self, match, seat, cards, terrain, raster=None):
        self.match = match
        self.arena = match.arena
        self.seat = seat
        self.entity = match.seats[seat]
        account = match.accounts.get(seat)
        # A stock-bot seat has no client; its view is what a client in that seat would
        # receive (used to record teacher demonstrations from every seat).
        self.player = (self.arena.players[account] if account is not None
                       else SimpleNamespace(team=seat[0], account_id=None))
        self.team = self.player.team
        self.cards = cards                      # entity -> card list (static, client-local)
        self.terrain = terrain
        self.raster = raster                    # rl.map_raster.MapRaster (client-local layers)
        self._frame_tick = None
        self.injured = {}                       # own crew: Health extra -> injured (Avatar 16)
        self.known = {}
        # spawn_messages: every participant with its observer health and alive flag.
        for _, v in present_vehicles(self.arena, self.player, include_phased=True):
            self.known[v.entity_id] = Known(v.team, v.health, v.alive)
        self.allies = [match.seats[(self.team, s)] for s in range(7) if (self.team, s) != seat]
        self.enemies = [match.seats[(3 - self.team, s)] for s in range(7)]
        self._static_map = self._map_heights()
        self._static_layers = np.zeros((4, MAP_CELLS, MAP_CELLS), np.float32)
        if raster is not None:
            scale = dict(cover=8., foliage=1., water=3., blocked=1.)
            for i, name in enumerate(MAP_CHANNELS[6:]):
                self._static_layers[i] = np.clip(raster.coarse(name, MAP_CELLS), 0., scale[name]) / scale[name]
        self.on_motion()

    # -- stream consumption (called every fixed tick) ----------------------
    def on_events(self, events):
        arena, team = self.arena, self.team
        for event in events:
            d = event.data
            kind = event.kind
            if kind == 'shot':
                known = self.known.get(event.actor)
                if known is not None:
                    # The client learns of a shot when the tick's messages arrive.
                    known.fired_at = arena.simulation_time
            elif kind == 'health':
                victim = arena.vehicles.get(event.target)
                hidden = (d['hidden_from_team'] == team if 'hidden_from_team' in d
                          else victim is not None and mad_games.concealed(victim, team))
                if hidden and d['health'] > 0:
                    continue
                if event.target in self.known:
                    self.known[event.target].health = d['health']
            elif kind == 'killed':
                if event.target in self.known:
                    self.known[event.target].alive = False
            elif kind == 'module_state':
                if event.actor != self.entity and self._hidden(event):
                    continue
                known = self.known.get(event.actor)
                if known is not None:
                    known.critical, known.destroyed = tuple(d['critical']), tuple(d['destroyed'])
                if event.actor == self.entity and 'person' in d:
                    self.injured[d['extra']] = bool(d['injured'])
            elif kind == 'state_modifiers':
                if event.actor != self.entity and self._hidden(event):
                    continue
                known = self.known.get(event.actor)
                if known is not None:
                    known.modifiers = tuple(d['modifiers'])
            elif kind == 'mad_cloak':
                actor = arena.vehicles.get(event.actor)
                if actor is not None and actor.team != team and not d['enabled'] and actor.alive:
                    known = self.known[event.actor]
                    known.health = d.get('health', actor.health)
                    if 'critical' in d:
                        known.critical, known.destroyed = tuple(d['critical']), tuple(d['destroyed'])
                        known.modifiers = tuple(d['modifiers'])

    def _hidden(self, event):
        d = event.data
        if 'hidden_from_team' in d:
            return d['hidden_from_team'] == self.team
        vehicle = self.arena.vehicles.get(event.actor)
        return vehicle is not None and mad_games.concealed(vehicle, self.team)

    def on_motion(self):
        """Apply the current 30 Hz motion frame once, as ``world_motion_messages`` would."""
        frame = self.arena.motion_frame
        tick = None if frame is None else frame.tick
        if tick is not None and tick == self._frame_tick:
            return
        self._frame_tick = tick
        at = frame.at if frame is not None else self.arena.simulation_time
        sent = set()
        for _, v in present_vehicles(self.arena):
            if mad_games.concealed(v, self.team):
                continue
            sample = frame.samples[v.entity_id] if frame is not None else None
            pose = sample.pose if sample is not None else v.pose
            known = self.known[v.entity_id]
            known.position, known.yaw, known.seen_at = tuple(pose.position), pose.yaw, at
            known.gun_packed = sample.gun_packed if sample is not None else v.gun.packed()
            known.history.append((at, pose.position[0], pose.position[2]))
            while known.history and known.history[0][0] < at - HISTORY_SECONDS - 1e-6:
                known.history.popleft()
            sent.add(v.entity_id)
        for entity, known in self.known.items():
            known.visible = entity in sent

    def on_tick(self, events):
        self.on_events(events)
        self.on_motion()

    # -- parity-test view --------------------------------------------------
    def snapshot(self):
        out = {entity: dict(visible=k.visible, position=k.position, yaw=k.yaw, seen_at=k.seen_at,
                            health=k.health, alive=k.alive, fired_at=k.fired_at, gun_packed=k.gun_packed,
                            critical=k.critical, destroyed=k.destroyed, modifiers=k.modifiers)
               for entity, k in self.known.items()}
        out['own_injured'] = {extra for extra, hurt in self.injured.items() if hurt}
        return out

    def visible_enemies(self):
        return [e for e in self.enemies if self.known[e].visible and self.known[e].alive]

    # -- features ----------------------------------------------------------
    def _map_heights(self):
        x0, z0, x1, z1 = self.arena.map_spec.bounds
        xs = np.linspace(x0, x1, MAP_CELLS)
        zs = np.linspace(z0, z1, MAP_CELLS)
        gx, gz = np.meshgrid(xs, zs)
        heights = self.terrain.sample_grid(gx, gz, np.asarray(self.terrain.heights, dtype=float))
        return ((heights - heights.mean()) / max(heights.std(), 1.)).astype(np.float32)

    def _map_cell(self, x, z):
        x0, z0, x1, z1 = self.arena.map_spec.bounds
        i = int((z - z0) / (z1 - z0) * (MAP_CELLS - 1) + .5)
        j = int((x - x0) / (x1 - x0) * (MAP_CELLS - 1) + .5)
        return min(max(i, 0), MAP_CELLS - 1), min(max(j, 0), MAP_CELLS - 1)

    def observation(self):
        arena = self.arena
        now = arena.simulation_time
        own = arena.vehicles[self.entity]
        ox, oy, oz = own.pose.position
        c, s = math.cos(own.pose.yaw), math.sin(own.pose.yaw)

        def relative(position):
            dx, dy, dz = position[0] - ox, position[1] - oy, position[2] - oz
            # Egocentric: forward along hull yaw (x = right, z = forward).
            return dx * c - dz * s, dy, dx * s + dz * c

        def since(at, cap):
            return 1. if at is None else min(cap, max(0., now - at)) / cap

        allies = np.zeros((len(self.allies), ALLY_FEATURES), np.float32)
        for i, entity in enumerate(self.allies):
            k, v = self.known[entity], arena.vehicles[entity]
            rx, ry, rz = relative(k.position)
            vx, vz = self._velocity(k)
            reload_left = max(0., v.reload_at - now) if v.reload_at else 0.   # allies only
            allies[i, :12] = (k.alive, k.health / max(v.max_health, 1), rx / POSITION_SCALE, rz / POSITION_SCALE,
                              ry / 50., math.sin(k.yaw - own.pose.yaw), math.cos(k.yaw - own.pose.yaw),
                              vx / 15., vz / 15., min(reload_left, 20.) / 20., since(k.fired_at, 10.),
                              math.hypot(rx, rz) / POSITION_SCALE)
            allies[i, 12:12 + MODULE_FEATURES] = self._modules(k)
            allies[i, 12 + MODULE_FEATURES:] = self._cards_of(entity)
        enemies = np.zeros((len(self.enemies), ENEMY_FEATURES), np.float32)
        for i, entity in enumerate(self.enemies):
            k = self.known[entity]
            max_hp = self.cards[entity][4] * 3000.
            row = [float(k.seen_at is not None), float(k.visible), float(k.alive), k.health / max(max_hp, 1),
                   since(k.seen_at, 30.)]
            if k.position is not None:
                rx, ry, rz = relative(k.position)
                vx, vz = self._velocity(k)
                row += [rx / POSITION_SCALE, rz / POSITION_SCALE, ry / 50., math.sin(k.yaw - own.pose.yaw),
                        math.cos(k.yaw - own.pose.yaw), vx / 15., vz / 15., math.hypot(rx, rz) / POSITION_SCALE]
                row += self._gun_towards_me(k, own)
            else:
                row += [0.] * 10
            row += [since(k.fired_at, 10.), float(k.fired_at is not None)]
            row += self._history(k)
            row += self._modules(k)
            enemies[i, :len(row)] = row
            enemies[i, len(row):] = self._cards_of(entity)
        return dict(own=self._own(own, now), allies=allies, enemies=enemies,
                    enemy_mask=np.array([self.known[e].visible and self.known[e].alive for e in self.enemies]),
                    local_terrain=self._local_terrain(own), map=self._map_raster(own, now))

    def _cards_of(self, entity):
        return self.cards[entity]

    @staticmethod
    def _gun_yaw(packed):
        value = int.from_bytes(packed, 'little')
        return (value >> 6) * math.tau / 1024 - math.pi

    def _gun_towards_me(self, known, own):
        """sin/cos of the enemy gun's world yaw relative to the line from it to me (0 = aimed at me)."""
        if known.gun_packed is None:
            return [0., 0.]
        dx = own.pose.position[0] - known.position[0]
        dz = own.pose.position[2] - known.position[2]
        bearing = math.atan2(dx, dz)
        angle = known.yaw + self._gun_yaw(known.gun_packed) - bearing
        return [math.sin(angle), math.cos(angle)]

    @staticmethod
    def _modules(known):
        damaged = set(known.critical) | set(known.destroyed)
        return [float(any(t in known.destroyed for t in TRACK_DEVICES) or any(t in known.modifiers for t in (34, 35))),
                float(ENGINE_DEVICE in damaged), float(GUN_DEVICE in damaged), float(AMMO_RACK_DEVICE in damaged),
                float(FUEL_TANK_DEVICE in damaged), float(FIRE_MODIFIER in known.modifiers)]

    def _velocity(self, known):
        if len(known.history) < 2:
            return 0., 0.
        t1, x1, z1 = known.history[-1]
        for t0, x0, z0 in reversed(known.history):
            if t1 - t0 >= .25:
                return (x1 - x0) / (t1 - t0), (z1 - z0) / (t1 - t0)
        return 0., 0.

    def _history(self, known):
        if not known.history:
            return [0.] * (2 * len(HISTORY_TAPS))
        t1, x1, z1 = known.history[-1]
        out = []
        for tap in HISTORY_TAPS:
            match = min(known.history, key=lambda row: abs(row[0] - (t1 - tap)))
            ok = abs(match[0] - (t1 - tap)) < .2
            out += [(match[1] - x1) / 30. if ok else 0., (match[2] - z1) / 30. if ok else 0.]
        return out

    def _own(self, own, now):
        arena = self.arena
        x0, z0, x1, z1 = arena.map_spec.bounds
        shells = [cd for cd, _ in sorted(own.ammo_by_shell.items())][:3]
        shells += [None] * (3 - len(shells))
        capacity = max(1, own.definition.weapon.ammo)
        _, _, dispersion = arena.aim_marker(own, now) if own.alive else (None, None, 0.)
        consumables = []
        for state in tuple(own.consumables)[:3]:
            if state is None:
                consumables += [0., 0., 0.]
                continue
            view = state.state_at(now)
            consumables += [float(view.state == READY), float(view.state == ACTIVE),
                            min(1., view.remaining / max(view.total, 1))]
        consumables += [0.] * (9 - len(consumables))
        capture = arena.base_capture
        totals = capture.totals if capture is not None else (0., 0.)
        mine, theirs = (totals[0], totals[1]) if self.team == 1 else (totals[1], totals[0])
        values = [float(own.alive), own.health / max(own.max_health, 1),
                  (own.pose.position[0] - x0) / (x1 - x0), (own.pose.position[2] - z0) / (z1 - z0),
                  math.sin(own.pose.yaw), math.cos(own.pose.yaw), own.speed / 20.,
                  math.sin(own.gun.yaw), math.cos(own.gun.yaw), own.gun.pitch,
                  min(20., max(0., own.reload_at - now) if own.reload_at else 0.) / 20.,
                  own.reload_total / 20., own.clip / 10.]
        values += [own.ammo_by_shell.get(cd, 0) / capacity if cd is not None else 0. for cd in shells]
        values += [float(cd == own.shell_id) for cd in shells]
        values += consumables
        values += [min(1., dispersion * 10.), max(0., arena.battle_seconds - (now - arena.started)) / arena.battle_seconds,
                   mine / 100., theirs / 100.]
        # Own modules (public properties 7-9) and crew injuries (Avatar 16), per role.
        k = self.known[self.entity]
        values += self._modules(k)
        for device in (ENGINE_DEVICE, GUN_DEVICE, AMMO_RACK_DEVICE, FUEL_TANK_DEVICE):
            values += [float(device in k.critical), float(device in k.destroyed)]
        values += [float(t in k.destroyed) for t in TRACK_DEVICES]
        crews = getattr(arena, 'crews', {}).get(self.entity, {})
        hurt = {extra for extra, injured in self.injured.items() if injured}
        for role in CREW_ROLES:
            values.append(float(any(state.spec.extra_health_index in hurt and role in state.spec.roles
                                    for state in crews.values())))
        if len(values) != OWN_FEATURES:
            raise AssertionError(f'own features: {len(values)} != {OWN_FEATURES}')
        return np.asarray(values, np.float32)

    def _local_terrain(self, own):
        ox, oy, oz = own.pose.position
        c, s = math.cos(own.pose.yaw), math.sin(own.pose.yaw)
        steps = (np.arange(LOCAL_CELLS) - (LOCAL_CELLS - 1) / 2) * LOCAL_SPACING
        right, forward = np.meshgrid(steps, steps[::-1])
        xs = ox + right * c + forward * s
        zs = oz - right * s + forward * c
        heights = self.terrain.sample_grid(xs, zs, self._terrain_grid())
        out = np.zeros((len(LOCAL_CHANNELS), LOCAL_CELLS, LOCAL_CELLS), np.float32)
        out[0] = (heights - oy) / 20.
        if self.raster is not None:
            out[1] = np.clip(self.raster.sample('cover', xs, zs), 0., 8.) / 8.
            out[2] = self.raster.sample('foliage', xs, zs)
            out[3] = np.clip(self.raster.sample('water', xs, zs), 0., 3.) / 3.
            out[4] = self.raster.sample('blocked', xs, zs, outside=1.)
        return out

    def _terrain_grid(self):
        grid = getattr(self.terrain, '_rl_grid', None)
        if grid is None:
            grid = self.terrain._rl_grid = np.asarray(self.terrain.heights, dtype=np.float32)
        return grid

    def _map_raster(self, own, now):
        raster = np.zeros((len(MAP_CHANNELS), MAP_CELLS, MAP_CELLS), np.float32)
        raster[0] = self._static_map
        raster[1][self._map_cell(own.pose.position[0], own.pose.position[2])] = 1.
        for entity in self.allies:
            k = self.known[entity]
            if k.alive and k.position is not None:
                raster[2][self._map_cell(k.position[0], k.position[2])] = 1.
        for entity in self.enemies:
            k = self.known[entity]
            if k.position is None or not k.alive:
                continue
            cell = self._map_cell(k.position[0], k.position[2])
            if k.visible:
                raster[3][cell] = 1.
            else:
                raster[4][cell] = max(raster[4][cell], 1. - min(1., (now - k.seen_at) / 60.))
        capture = self.arena.base_capture
        if capture is not None:
            x, _, z = capture.point.position
            raster[5][self._map_cell(x, z)] = 1.
        raster[6:] = self._static_layers
        return raster
