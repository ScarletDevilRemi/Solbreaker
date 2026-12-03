"""Rebuild the policy's client-view observations from a Blitz replay's own records.

A replay is the recording of what the server sent the recorder's client, so everything the
client knew is in it: the recorder's own state, every ally, and each enemy only while it was
spotted. ``ReplayView`` consumes those records in time order and fills the same ``Known``
table that ``client_view.ClientView`` fills from the simulator's wire stream; the feature code
(``ClientView.observation``) is reused unchanged, so a feature means the same thing in both.

Sources (11.22 replays; record layouts in ``replay_records``):

* **Visibility.** Kind 5 (entity create) = a vehicle enters the client's area of interest,
  kind 4 (u32 entity) = it leaves; between the two the server streams its 0x0A poses. On 40
  replays allies have a fresh pose 99.97 % of their alive time and enemies 48 %. Kind 33 (u32,
  u32) precedes each kind 5 by about 0.1 s. (``REPLAY_LABEL_QA.md`` listed kind 4 as a
  candidate lock target; it is the leave record.)
* **Pose** 0x0A at about 10 Hz (the simulator's motion frames are 30 Hz): position, hull yaw.
* **Vehicle properties** (kind 7, same numbering as ``battle.py``): 1 alive (u8), 2 packed
  turret yaw / gun pitch (u16), 3 health (i16), 7 state modifiers, 8 critical and 9 destroyed
  devices (vector<u8>), 13 max health. A kind 5 create carries 1, 2, 3 and 13 as well. Health
  of a hidden enemy is only sent when lethal, as in the simulator.
* **Shots**: Vehicle method 0 (showShooting) for every vehicle, as ``ClientView`` uses the
  ``shot`` event.
* **Own state** (Avatar methods): 12 reload ``<IBf>`` (state 3 = reloading for ``f`` s, 0 =
  ready), 7 shell selected ``<BI>`` (setting 0), 17 ``<BIHBhh>`` rows (kind 10 ammo: count of
  each shell and the clip of the selected one; kind 11 consumable slot: state 1 ready, 2
  active, 3 cooldown, remaining and total seconds; slot order = the first kind 11 listing), 16
  own module/crew damage ``<IBBI>``. Turret yaw and gun pitch relative to the hull come from the
  0x27 camera record (fields 5, 6).

Not in a replay, filled with a stated substitute (see ``GAPS``): ally reload timers, the aim
circle (dispersion), the Encounter capture totals and circle (replays are random battles in
other modes), the own speed (derived from poses), crew injuries by role.

    python -m solbreaker.rl.replay_view coverage --game G [--limit N]
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import numpy as np

from .client_view import CLASSES, ClientView, Known, vehicle_card
from .replay_records import (CAMERA, KIND_CAMERA, KIND_METHOD, KIND_POSITION, KIND_PROPERTY, METHOD, POSITION,
                             read_replay)

KIND_CREATE, KIND_LEAVE = 0x05, 0x04
VEHICLE_SHOT = 0                 # Vehicle method 0: showShooting
AVATAR_RELOAD, AVATAR_SHELL, AVATAR_AMMO, AVATAR_DAMAGE, AVATAR_ROSTER = 12, 7, 17, 16, 48
AMMO_ROW, EQUIPMENT_ROW = 10, 11
ARENA_RELOAD = 15                # Avatar method 48 (UpdateArena) op 15: team reload timers
ARENA_BASE_POINTS = 8            # op 8: BasePoints {1 defending team, 2 base id, 3 points, 4 blocked}
ENCOUNTER, SUPREMACY = 0, 1      # gameplay word of the arena type id (Avatar base create)
STEP = .1
BATTLE_SECONDS = 420.            # random battles: 7 minutes
REPLAYS = Path(os.path.expanduser('~/Downloads/training replays'))
GAPS = dict(
    dispersion='not recorded: estimated from hull speed and turret traverse (dispersion_estimate)',
    capture='Supremacy replays: no Encounter circle (capture totals 0, no circle in the map raster)',
    crew=('own crew injuries: Avatar method 16 has another layout in 11.22 replays (10 bytes, no vehicle '
          'id), so they are not recovered: 0 (the simulator sets one in about 0.2 % of steps)'),
    speed='own speed from 0x0A positions (the client shows it from the same poses)')
_CREATE_STATE = re.compile(rb'\x01([\x00\x01])\x02(..)\x03(..)\x04..\x05', re.S)
_CREATE_MAX = re.compile(rb'\x0d(..)(?=[\x0e\x0b\x08\x09\x07]|$)', re.S)


@dataclass
class Timeline:
    """One replay's records, decoded and in time order."""
    path: str
    meta: dict
    map_key: str
    avatar: int
    vehicle: int
    team: int
    roster: list
    gameplay: int | None         # ENCOUNTER (one base, BasePoints) or SUPREMACY (team points)
    start: float                 # battle start (recording time)
    end: float
    events: list                 # (t, seq, kind, entity, value) sorted
    poses: dict                  # entity -> (times array, values (n, 6): x, y, z, yaw, pitch, roll)
    camera: tuple                # (times, (n, 7))


def _create_state(payload):
    m = _CREATE_STATE.search(payload, 30)
    if m is None:
        return None
    alive, gun, health = m.group(1)[0], m.group(2), struct.unpack('<h', m.group(3))[0]
    top = _CREATE_MAX.search(payload, m.end())
    max_health = struct.unpack('<h', top.group(1))[0] if top else None
    return alive, gun, health, max_health


def _reload_updates(args):
    """UpdateArena op 15 (Avatar method 48): RELOAD_TIME, protobuf field 14 holding entries
    {1 vehicle, 2 state (0 ready, omitted), 3 time left (float s), 4 clip left} -> rows."""
    from .replay_decode import _varint, protobuf_fields
    out = []
    try:
        n, pos = _varint(args, 1)
        for field, _, value in protobuf_fields(args[pos:pos + n]):
            if field != 14:
                continue
            for _, _, entry in protobuf_fields(value):
                f = {k: v for k, _, v in protobuf_fields(entry)}
                if 1 in f:
                    left = f.get(3, 0.)
                    if isinstance(left, (bytes, bytearray)):
                        left = struct.unpack('<f', left[:4])[0]
                    out.append((f[1], f.get(2, 0), float(left)))
    except (IndexError, ValueError, struct.error):
        return out
    return out


def _base_points(args):
    """UpdateArena op 8 -> [(defending team, base id, points, blocked)] (``battle.base_points_message``)."""
    from .replay_decode import _varint, protobuf_fields
    out = []
    try:
        n, pos = _varint(args, 1)
        for field, _, value in protobuf_fields(args[pos:pos + n]):
            if field == 8:
                f = {k: v for k, _, v in protobuf_fields(value)}
                out.append((f.get(1, 0), f.get(2, 0), f.get(3, 0), f.get(4, 0)))
    except (IndexError, ValueError, struct.error):
        return out
    return out


def gameplay_of(replay):
    """Gameplay word of the arena type id in the Avatar base create (kind 0): it follows the u64
    arena id, low word = ``meta['mapId']``. 0 = Encounter (one base, op 8 BasePoints on every such
    replay), 1 = Supremacy (op 12 capture points and op 13 team points instead)."""
    mid = int(replay.meta.get('mapId') or -1)
    payload = next((p for kind, _, p in replay.records if kind == 0), b'')
    for gameplay in (ENCOUNTER, SUPREMACY):
        i = payload.find(struct.pack('<I', (gameplay << 16) | mid))
        if 0 <= i < 100:
            return gameplay
    return None


def _vector(payload):
    """vector<u8> property: count u8 then that many bytes."""
    if not payload:
        return ()
    n = payload[0]
    return tuple(payload[1:1 + n])


def timeline(path, map_key=None):
    """Decode one replay into a ``Timeline`` (read only)."""
    from .replay_decode import parse_roster
    replay = read_replay(path)
    roster, events, seq = [], [], 0
    poses = defaultdict(list)
    cams_t, cams = [], []
    vehicles = set()

    def add(t, kind, entity, value):
        nonlocal seq
        events.append((t, seq, kind, entity, value))
        seq += 1

    for kind, t, payload in replay.records:
        if kind == KIND_POSITION and len(payload) == POSITION.size:
            v = POSITION.unpack(payload)
            poses[v[0]].append((t, v[3], v[4], v[5], v[9], v[10], v[11]))
            add(t, 'pose', v[0], len(poses[v[0]]) - 1)
        elif kind == KIND_CAMERA and len(payload) == CAMERA.size:
            cams_t.append(t)
            cams.append(CAMERA.unpack(payload))
        elif kind == KIND_CREATE and len(payload) > 60:
            entity = struct.unpack_from('<I', payload)[0]
            state = _create_state(payload)
            if state is not None:
                add(t, 'enter', entity, state)
            else:
                add(t, 'enter_unparsed', entity, None)
        elif kind == KIND_LEAVE and len(payload) == 4:
            add(t, 'leave', struct.unpack('<I', payload)[0], None)
        elif kind == KIND_PROPERTY and len(payload) >= 12:
            entity, prop, size = struct.unpack_from('<III', payload)
            data = payload[12:12 + size]
            if prop in (1, 2, 3, 7, 8, 9, 13):
                add(t, f'prop{prop}', entity, data)
        elif kind == KIND_METHOD and len(payload) >= METHOD.size:
            entity, method, size = METHOD.unpack_from(payload)
            args = payload[12:12 + size]
            if entity == replay.avatar:
                if method == AVATAR_ROSTER and args[:1] == bytes([ARENA_RELOAD]):
                    for vehicle, state, left in _reload_updates(args):
                        add(t, 'team_reload', vehicle, (state, left))
                elif method == AVATAR_ROSTER and args[:1] == bytes([ARENA_BASE_POINTS]):
                    for defending, base, points, blocked in _base_points(args):
                        add(t, 'base_points', 3 - defending, (base, points, blocked))
                elif method == AVATAR_ROSTER and not roster and len(args) > 200:
                    try:
                        roster = parse_roster(args)
                    except (ValueError, IndexError, struct.error):
                        roster = []
                elif method == AVATAR_RELOAD and len(args) == 9:
                    add(t, 'reload', entity, struct.unpack('<IBf', args))
                elif method == AVATAR_SHELL and len(args) == 5:
                    add(t, 'shell', entity, struct.unpack('<BI', args))
                elif method == AVATAR_AMMO and len(args) == 12:
                    add(t, 'ammo', entity, struct.unpack('<BIHBhh', args))
                elif method == AVATAR_DAMAGE and len(args) == 10:
                    add(t, 'own_damage', entity, struct.unpack('<IBBI', args))
            elif method == VEHICLE_SHOT:
                add(t, 'shot', entity, None)
    events.sort()
    own = next((r for r in roster if r['entity'] == replay.vehicle), None)
    if own is None:
        raise ValueError('no roster entry for the recorder')
    end = max((t for _, t, _ in replay.records), default=0.)
    duration = float(replay.meta.get('battleDuration') or 0.)
    start = max(0., end - duration) if duration else 0.
    pose_tables = {e: (np.array([r[0] for r in rows]), np.array([r[1:] for r in rows], np.float64))
                   for e, rows in poses.items()}
    return Timeline(str(path), replay.meta, map_key or replay.meta.get('mapName'), replay.avatar, replay.vehicle,
                    own['team'], roster, gameplay_of(replay), start, end, events, pose_tables,
                    (np.array(cams_t), np.array(cams, np.float64).reshape(-1, 7)))


# -- the client-side vehicle stand-ins ------------------------------------------------
class _Consumable:
    """A consumable slot as the client knows it: last state message plus elapsed time."""

    def __init__(self):
        self.state, self.remaining, self.total, self.at = 1, 0, 0, 0.

    def state_at(self, now):
        left = max(0, math.ceil(self.remaining - (now - self.at))) if self.state in (2, 3) else 0
        state = self.state if (self.state == 1 or left > 0) else 1
        return SimpleNamespace(state=state, remaining=left, total=self.total)


class DispersionTracker:
    """The aim-circle size, from the simulator's own model (``aiming.GunAim.update_dispersion`` and
    ``dispersion_tangent``) driven by the recorded hull poses, turret and gun angles and own shots.
    The client draws the circle from the same inputs; the replay does not record it. Equipment and
    crew factors are taken as 1 (unknown for a player's tank)."""

    def __init__(self, definition):
        from ..aiming import GunAim
        self.config = getattr(definition, 'aiming', None)
        self.aim = GunAim()
        self.last = None                        # (t, pose namespace, turret yaw, gun pitch)
        self.shot_at = None

    def update(self, t, pose, turret, pitch):
        if self.last is not None and self.config is not None and t > self.last[0]:
            t0, before, turret0, pitch0 = self.last
            self.aim.yaw, self.aim.pitch = turret, pitch
            self.aim.update_dispersion(self.config, before, pose, turret0, t - t0, 1., previous_pitch=pitch0,
                                       shot_age=None if self.shot_at is None else t - self.shot_at)
        self.last = (t, pose, turret, pitch)

    def value(self, now):
        from ..aiming import dispersion_tangent
        return dispersion_tangent(self.config, shot_age=None if self.shot_at is None else now - self.shot_at,
                                  movement_factor=self.aim.movement_dispersion)


class ReplayView(ClientView):
    """``ClientView`` fed from a replay ``Timeline`` instead of the simulator."""

    def __init__(self, line, definitions, terrain, raster, map_spec, crew_specs=None):
        self.line = line
        self.seat = None
        self.entity = line.vehicle
        self.team = line.team
        self.terrain, self.raster = terrain, raster
        self.injured = {}
        self._frame_tick = None
        roster = sorted(line.roster, key=lambda r: (r['team'], r['entity']))
        self.definitions = definitions          # entity -> (definition, vehicle class)
        if definitions.get(line.vehicle) is None:
            raise ValueError('the recorder\'s vehicle has no supported definition')
        # A vehicle our data cannot build gets an empty card; its HP comes from its records.
        self.unsupported = [r['entity'] for r in roster if definitions.get(r['entity']) is None]
        self.cards = {r['entity']: vehicle_card(*definitions[r['entity']]) if definitions.get(r['entity'])
                      else [0.] * 12 for r in roster}
        self.allies = [r['entity'] for r in roster if r['team'] == line.team and r['entity'] != line.vehicle][:6]
        self.enemies = [r['entity'] for r in roster if r['team'] != line.team][:7]
        self.allies += [None] * (6 - len(self.allies))      # (a 7-player team is assumed)
        health = {r['entity']: definitions[r['entity']][0].health if definitions.get(r['entity']) else 1
                  for r in roster}
        self.known = {r['entity']: Known(r['team'], health[r['entity']]) for r in roster}
        self.vehicles = {r['entity']: SimpleNamespace(max_health=health[r['entity']], reload_at=0.) for r in roster}
        d = definitions[line.vehicle][0]
        self.own = SimpleNamespace(
            entity_id=line.vehicle, alive=True, health=d.health, max_health=d.health, definition=d,
            pose=SimpleNamespace(position=(0., 0., 0.), yaw=0.), speed=0., gun=SimpleNamespace(yaw=0., pitch=0.),
            reload_at=0., reload_total=d.weapon.reload, clip=0, ammo_by_shell={}, shell_id=None,
            consumables=(), dispersion=0.)
        self.vehicles[line.vehicle] = self.own
        self.dispersion = DispersionTracker(d)
        self._clip_rows, self._last_reload = {}, None
        self.slots = []                         # consumable compact ids, first listing order
        self._slot_state = {}
        point = getattr(map_spec, 'capture_point', None)
        capture = (SimpleNamespace(point=point, totals=(0., 0.)) if line.gameplay == ENCOUNTER and point is not None
                   else None)
        self.arena = SimpleNamespace(vehicles=self.vehicles, simulation_time=line.start, map_spec=map_spec,
                                     base_capture=capture, battle_seconds=BATTLE_SECONDS, started=line.start,
                                     crews={}, aim_marker=lambda v, now: (None, None, v.dispersion))
        if crew_specs:          # own crew roles by Health extra (Avatar 16 names the extra)
            self.arena.crews[line.vehicle] = {spec.index: SimpleNamespace(spec=spec) for spec in crew_specs}
        self._static_map = self._map_heights()
        self._static_layers = np.zeros((4, 32, 32), np.float32)
        if raster is not None:
            scale = dict(cover=8., foliage=1., water=3., blocked=1.)
            for i, name in enumerate(('cover', 'foliage', 'water', 'blocked')):
                self._static_layers[i] = np.clip(raster.coarse(name, 32), 0., scale[name]) / scale[name]
        self.inside = {e: e in self.allies or e == line.vehicle for e in self.known}
        self._cursor = 0
        self._pose_cursor = {}
        self.counts = Counter()

    # The base class indexes allies by entity; a missing ally slot is a dead placeholder.
    def observation(self):
        missing = [i for i, e in enumerate(self.allies) if e is None]
        if missing:
            for i in missing:
                self.allies[i] = -1 - i
                self.known[-1 - i] = Known(self.team, 0, alive=False, position=self.own.pose.position)
                self.vehicles[-1 - i] = SimpleNamespace(max_health=1, reload_at=0.)
                self.cards[-1 - i] = [0.] * 12
        return ClientView.observation(self)

    def ready(self):
        """The own state has arrived (pose, shell selection and ammo rows)."""
        return (self.known[self.entity].position is not None and self.own.shell_id is not None
                and bool(self.own.ammo_by_shell))

    # -- record consumption ------------------------------------------------------------
    def advance(self, now):
        """Apply every record up to ``now`` (recording time)."""
        line, events = self.line, self.line.events
        while self._cursor < len(events) and events[self._cursor][0] <= now:
            t, _, kind, entity, value = events[self._cursor]
            self._cursor += 1
            self.counts[kind] += 1
            known = self.known.get(entity)
            if kind == 'pose':
                if known is None:
                    continue
                times, rows = line.poses[entity]
                x, y, z, yaw, pitch, roll = rows[value]
                known.position, known.yaw, known.seen_at = (x, y, z), yaw, t
                known.history.append((t, x, z))
                while known.history and known.history[0][0] < t - 2. - 1e-6:
                    known.history.popleft()
                if entity == self.entity:
                    self._own_pose(t, value)
            elif kind == 'enter' and known is not None:
                alive, gun, health, max_health = value
                self.inside[entity] = True
                known.alive, known.gun_packed, known.health = bool(alive), gun, health
                if max_health:
                    self.vehicles[entity].max_health = max(max_health, 1)
                    # The card's HP is the stock value; equipment can raise the real one.
                    self.cards[entity][4] = max(self.cards[entity][4], max_health / 3000.)
            elif kind == 'leave' and known is not None:
                self.inside[entity] = False
            elif kind.startswith('prop') and known is not None:
                prop = int(kind[4:])
                if prop == 1:
                    known.alive = bool(value and value[0])
                elif prop == 2 and len(value) == 2:
                    known.gun_packed = value
                elif prop == 3 and len(value) == 2:
                    known.health = struct.unpack('<h', value)[0]
                    if known.health <= 0:
                        known.alive = False
                elif prop == 7:
                    known.modifiers = _vector(value)
                elif prop == 8:
                    known.critical = _vector(value)
                elif prop == 9:
                    known.destroyed = _vector(value)
                elif prop == 13 and len(value) == 2:
                    self.vehicles[entity].max_health = max(1, struct.unpack('<h', value)[0])
            elif kind == 'shot' and known is not None:
                known.fired_at = t
                if entity == self.entity:
                    self.dispersion.shot_at = t
            elif kind == 'reload':
                vehicle, state, seconds = value
                if vehicle == self.entity:
                    self.counts[f'reload_state{state}'] += 1
                    if state in (3, 7):         # full reload / autoloader shell interval, s
                        self.own.reload_at, self.own.reload_total = t + seconds, seconds
                    elif state == 4:            # remaining time changed
                        self.own.reload_at = t + seconds
                    elif state == 0:
                        if self.own.reload_at and self._last_reload == 3:
                            self.own.clip = max(1, self.own.definition.weapon.clip)
                        self.own.reload_at = t
                    self._last_reload = state
            elif kind == 'base_points':
                capture = self.arena.base_capture
                if capture is not None:
                    totals = list(capture.totals)
                    totals[entity - 1] = float(value[1])          # entity = attacking team
                    capture.totals = tuple(totals)
            elif kind == 'team_reload':
                state, left = value
                if entity != self.entity and entity in self.vehicles and self.known[entity].team == self.team:
                    self.vehicles[entity].reload_at = t + left if state and left > 0 else 0.
            elif kind == 'shell':
                setting, shell = value
                if setting == 0:
                    self.own.shell_id = shell
                    self.own.clip = self._clip_rows.get(shell, self.own.clip)
            elif kind == 'ammo':
                row, compact, count, state, remaining, total = value
                if row == AMMO_ROW:
                    self.own.ammo_by_shell[compact] = count
                    self._clip_rows[compact] = state
                    if compact == self.own.shell_id:
                        self.own.clip = state
                elif row == EQUIPMENT_ROW and compact:
                    if compact not in self._slot_state:
                        if len(self.slots) < 3:
                            self.slots.append(compact)
                        self._slot_state[compact] = _Consumable()
                    slot = self._slot_state[compact]
                    slot.state, slot.remaining, slot.total, slot.at = state, remaining, total, t
                    self.own.consumables = tuple(self._slot_state[c] for c in self.slots)
            elif kind == 'own_damage':
                vehicle, reason, extra, _ = value
                if vehicle == self.entity and extra in (39, 40, 41, 42, 43, 44):
                    self.injured[extra] = reason == 0
        own = self.known[self.entity]
        self.own.alive, self.own.health = own.alive, own.health
        self.own.dispersion = self.dispersion.value(now)
        if self.own.definition.weapon.clip <= 1:
            # Single-shot guns: the records carry clip 0; the simulator's clip is 1 when loaded.
            self.own.clip = 0 if self.own.reload_at and self.own.reload_at > now else 1
        self.own.max_health = self.vehicles[self.entity].max_health
        for entity, known in self.known.items():
            # In the client's area of interest (kind 5 .. kind 4) = drawn at its latest pose.
            known.visible = bool(self.inside.get(entity)) and known.position is not None
            if known.visible:
                known.seen_at = now
        self.arena.simulation_time = now

    def _own_pose(self, t, index):
        times, rows = self.line.poses[self.entity]
        x, y, z, yaw = rows[index][:4]
        self.own.pose = SimpleNamespace(position=(x, y, z), yaw=yaw)
        j = index
        while j > 0 and t - times[j - 1] < .25:
            j -= 1
        if j < index:
            dt = t - times[j - 1] if j > 0 else t - times[j]
            j0 = max(j - 1, 0)
            dx, dz = x - rows[j0][0], z - rows[j0][2]
            dt = max(t - times[j0], 1e-3)
            forward = dx * math.sin(yaw) + dz * math.cos(yaw)
            self.own.speed = forward / dt
        cams_t, cams = self.line.camera
        k = bisect.bisect_right(cams_t, t) - 1
        if k >= 0:
            turret, pitch = cams[k][5], cams[k][6]
            k0 = bisect.bisect_right(cams_t, t - .25) - 1
            self.own.gun.yaw, self.own.gun.pitch = turret, pitch
            self.dispersion.update(t, SimpleNamespace(position=(x, y, z), yaw=yaw), turret, pitch)


def _wrap(a):
    return (a + math.pi) % math.tau - math.pi


# -- validation against the simulator --------------------------------------------------
class SimRecorder:
    """Write a simulated game, as seen by one seat, in the form ``timeline`` decodes a replay into.

    After every env step it diffs that seat's ``ClientView`` table (which the parity test,
    ``tests/test_rl_client_view.py``, checks against the decoded wire stream every tick) and the
    own vehicle's private state, and emits the records a replay of that client would hold: kind 5
    enter / kind 4 leave on visibility changes, a 0x0A pose per visible vehicle per step (replays
    hold about 10 Hz), properties 1, 2, 3, 7, 8, 9 on change, Vehicle method 0 per shot, and the
    Avatar reload / shell / ammo / consumable messages, in the replay's encodings (single-shot guns
    send clip 0). ``timeline()`` then gives a ``Timeline`` for ``ReplayView``, whose observations
    are compared with the env's own (``compare``)."""

    def __init__(self, env, seat):
        self.env, self.seat = env, seat
        match = env.match
        self.view = env.views[seat]
        self.entity = match.seats[seat]
        self.events, self.poses, self.cam_t, self.cams = [], defaultdict(list), [], []
        self.prev = {}
        self.own_prev = None
        self.slots = None
        arena = match.arena
        self.start = arena.started
        self.roster = [dict(entity=eid, team=s[0], key=match.lineup[s]) for s, eid in match.seats.items()]
        self.record()

    def _add(self, t, kind, entity, value):
        self.events.append((t, len(self.events), kind, entity, value))

    def record(self):
        arena = self.env.match.arena
        now = arena.simulation_time
        for entity, k in self.view.known.items():
            v = arena.vehicles[entity]
            mods = (k.modifiers, k.critical, k.destroyed)
            state = (k.visible, k.health, k.alive, k.fired_at, k.gun_packed, mods)
            old = self.prev.get(entity)
            if k.visible and (old is None or not old[0]):
                self._add(now, 'enter', entity, (int(k.alive), k.gun_packed, k.health, v.max_health))
            elif not k.visible and old is not None and old[0]:
                self._add(now, 'leave', entity, None)
            if old is not None:
                if k.health != old[1]:
                    self._add(now, 'prop3', entity, struct.pack('<h', k.health))
                if k.alive != old[2]:
                    self._add(now, 'prop1', entity, bytes([k.alive]))
                if k.fired_at != old[3] and k.fired_at is not None:
                    self._add(k.fired_at, 'shot', entity, None)
                if k.visible and k.gun_packed != old[4] and k.gun_packed is not None:
                    self._add(now, 'prop2', entity, k.gun_packed)
                for prop, new, was in zip((7, 8, 9), mods, old[5]):
                    if new != was:
                        self._add(now, f'prop{prop}', entity, bytes([len(new), *new]))
            if k.visible and k.position is not None:
                self.poses[entity].append((k.seen_at, *k.position, k.yaw, v.pose.pitch, v.pose.roll))
                self._add(k.seen_at, 'pose', entity, len(self.poses[entity]) - 1)
            self.prev[entity] = state
        for entity in self.view.allies:                  # UpdateArena 15: team reload timers
            v = arena.vehicles[entity]
            left = max(0., v.reload_at - now) if v.reload_at else 0.
            was = self.prev.get(('reload', entity))
            if was is None or (left > 0) != (was > 0) or left > was + 1e-6:
                self._add(now, 'team_reload', entity, (3 if left > 0 else 0, left))
            self.prev[('reload', entity)] = left
        capture = arena.base_capture                     # UpdateArena 8: BasePoints (integer points)
        if capture is not None:
            points, blocked = capture.view()
            for team in (1, 2):
                if self.prev.get(('base', team)) != points[team - 1]:
                    self._add(now, 'base_points', team, (1, points[team - 1], int(blocked)))
                self.prev[('base', team)] = points[team - 1]
        for extra, hurt in self.view.injured.items():       # Avatar 16: own crew injuries
            if self.prev.get(('crew', extra)) != hurt:
                self._add(now, 'own_damage', 0, (self.entity, 0 if hurt else 1, extra, 0))
            self.prev[('crew', extra)] = hurt
        own = arena.vehicles[self.entity]
        self.cam_t.append(now)
        point = own.gun.point if own.gun.point is not None else (0., 0., 0.)
        self.cams.append((0., 0., *map(float, point), own.gun.yaw, own.gun.pitch))     # 0x27: aim point
        reload_at = own.reload_at or 0.
        shells = dict(own.ammo_by_shell)
        slots = tuple(s.state_at(now) if s is not None else None for s in own.consumables)
        prev = self.own_prev
        loading = reload_at > now
        if loading and (prev is None or reload_at != prev[0]):
            self._add(max(reload_at - own.reload_total, self.start), 'reload', 0, (self.entity, 3, own.reload_total))
        elif not loading and (prev is None or prev[3]):
            self._add(now, 'reload', 0, (self.entity, 0, own.reload_total))
        if prev is None or own.shell_id != prev[1]:
            self._add(now, 'shell', 0, (0, own.shell_id))
        clip_gun = own.definition.weapon.clip > 1
        if prev is None or shells != prev[2] or (clip_gun and own.clip != prev[4]):
            for compact, count in sorted(shells.items()):
                clip = own.clip if (clip_gun and compact == own.shell_id) else 0
                self._add(now, 'ammo', 0, (10, compact, count, clip, 0, 0))
        for i, (spec, view) in enumerate(zip(own.consumables, slots)):
            if view is None:
                continue
            compact = 1000 + i                   # any id: the view keys slots by first listing
            was = prev[5][i] if prev is not None else None
            if was is None or view.state != was.state:
                self._add(now, 'ammo', 0, (11, compact, 1, view.state, view.remaining, view.total))
        self.own_prev = (reload_at, own.shell_id, shells, loading, own.clip, slots)

    def timeline(self, map_key):
        arena = self.env.match.arena
        events = sorted(self.events)
        poses = {e: (np.array([r[0] for r in rows]), np.array([r[1:] for r in rows], np.float64))
                 for e, rows in self.poses.items()}
        team = self.seat[0]
        return Timeline('sim', {}, map_key, 0, self.entity, team, self.roster, ENCOUNTER, self.start,
                        arena.simulation_time, events, poses,
                        (np.array(self.cam_t), np.array(self.cams, np.float64)))


# -- shading on the replay's own scene ---------------------------------------------------
INVALID = 255
PARK = (-3000., -600., -3000.)


class ReplayShading:
    """Our shader (``RasterShader``) on the replay's scene: a headless arena holding the battle's
    14 vehicles (``arena_factory.any_loadout``: top configuration, stock equipment). Each step the
    vehicles the client can see are placed at their recorded hull poses with their recorded turret
    and gun angles (own: the 0x27 record; others: packed property 2); vehicles out of the client's
    area of interest are parked far away, so they neither occlude nor get shaded. The fine 48x48
    grid is for the given target (the previous step's target, as in the teacher data); the coarse
    12x12 grids for every visible enemy are refreshed every ``ENEMY_SHADING_PERIOD`` steps."""

    def __init__(self, game, line, resources, seed=1):
        from ..loadouts import vehicle_key
        from .arena_factory import any_loadout, build_arena
        from .shading_raster import RasterShader
        lineup, loads, self.arena_id = {}, {}, {}
        for team in (1, 2):
            rows = sorted((r for r in line.roster if r['team'] == team), key=lambda r: r['entity'])
            if len(rows) != 7:
                raise ValueError(f'team {team} has {len(rows)} vehicles')
            for slot, r in enumerate(rows):
                key = tuple(r['key']) if 'key' in r else vehicle_key(Path(game), r['compact'])
                lineup[(team, slot)], loads[(team, slot)] = key, any_loadout(game, *key)
                self.arena_id[r['entity']] = (team, slot)
        self.match = build_arena(game, line.map_key, seed, lineup=lineup, policy_seats=sorted(lineup),
                                 resources=resources, loadouts=loads)
        self.arena = self.match.arena
        self.arena_id = {e: self.match.seats[seat] for e, seat in self.arena_id.items()}
        self.shader = RasterShader(self.arena)
        self.line = line
        self.step = 0
        self.memo = {}
        self.seconds = 0.

    def close(self):
        self.match.close()

    def _place(self, view, now):
        from dataclasses import replace
        from .replay_scene import _unpack_gun
        world = self.arena.world
        for entity, aid in self.arena_id.items():
            v = self.arena.vehicles[aid]
            known = view.known[entity]
            if entity == view.entity or known.visible:
                times, rows = self.line.poses[entity]
                i = max(0, bisect.bisect_right(times, now) - 1)
                x, y, z, yaw, pitch, roll = rows[i]
                pose = replace(v.pose, position=(x, y, z), yaw=yaw, pitch=pitch, roll=roll)
                if entity == view.entity:
                    v.gun.yaw, v.gun.pitch = view.own.gun.yaw, view.own.gun.pitch
                    shells = {s.compact_id for s in v.definition.weapon.shells}
                    if view.own.shell_id in shells:
                        v.selected_shell = view.own.shell_id
                elif known.gun_packed is not None:
                    v.gun.yaw, v.gun.pitch = _unpack_gun(v.gun, int.from_bytes(known.gun_packed, 'little'))
            else:
                k = list(self.arena_id).index(entity)
                pose = replace(v.pose, position=(PARK[0] - 30 * k, PARK[1], PARK[2]))
            world.relocate_training_body(aid, pose)
            v.pose = pose

    def shade(self, view, target=None):
        """-> (fine (48, 48) uint8 classes or INVALID, enemy (7, 12, 12) uint8 classes or INVALID)."""
        import time as _time
        from .env import ENEMY_SHADING_PERIOD
        from .shading_raster import FINE
        from .shading import GRID
        started = _time.perf_counter()
        now = view.arena.simulation_time
        self._place(view, now)
        own = self.arena.vehicles[self.arena_id[view.entity]]
        visible = set(view.visible_enemies())
        fine = np.full((FINE, FINE), INVALID, np.uint8)
        if target is not None and target in visible:
            classes, _ = self.shader.shade(own, self.arena.vehicles[self.arena_id[target]], FINE)
            fine[:] = classes
        enemy = np.full((len(view.enemies), GRID, GRID), INVALID, np.uint8)
        for k, entity in enumerate(view.enemies):
            if entity not in visible:
                self.memo.pop(entity, None)
                continue
            entry = self.memo.get(entity)
            if entry is None or self.step - entry[0] >= ENEMY_SHADING_PERIOD:
                classes, _ = self.shader.shade(own, self.arena.vehicles[self.arena_id[entity]], GRID)
                entry = self.memo[entity] = (self.step, np.asarray(classes, np.uint8))
            enemy[k] = entry[1]
        self.step += 1
        self.seconds += _time.perf_counter() - started
        return fine, enemy


# -- demonstrations in the teacher's file format ----------------------------------------
LABELS = Path('runtime/replay-labels')
DATA_OUT = Path('runtime/replay-demos')


def drive_flags(name, times):
    """Per-step held W/A/S/D flags at ``times`` from the replay's motion-derived drive classes
    (``replay_labels``: hull motion, not recorded input), smoothed (``keys.smooth_bits``); -1 where
    the pose is stale."""
    from .keys import flags_of, smooth_bits
    with np.load(LABELS / (Path(name).stem + '.npz')) as z:
        lt, drive = z['step_t'], z['step_drive']
    # The nearest label step (the two 10 Hz grids have different phases).
    j = np.clip(np.searchsorted(lt, times), 1, len(lt) - 1)
    j = np.where(np.abs(lt[j - 1] - times) <= np.abs(lt[j] - times), j - 1, j)
    near = np.abs(lt[j] - times) <= .06
    flags = np.where(near, flags_of(drive[j]), -1).astype(np.int16)
    return smooth_bits(flags)


def repair_drive(path):
    """Recompute ``label_drive`` of a written demonstration file (``drive_flags`` fix)."""
    from .keys import DRIVE_FLAGS
    path = Path(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    summary = json.loads(bytes(arrays['summary']).decode())
    flags = drive_flags(summary['file'], arrays['meta_time'].astype(np.float64))
    index = {f: i for i, f in enumerate(DRIVE_FLAGS)}
    drive = np.array([index.get(int(f), -1) if f >= 0 else -1 for f in flags], np.int16)
    if np.array_equal(drive, arrays['label_drive']):
        return summary['drive_known'], False
    arrays['label_drive'] = drive
    summary['drive_known'] = int((drive >= 0).sum())
    arrays['summary'] = np.frombuffer(json.dumps(summary).encode(), np.uint8)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return summary['drive_known'], True


ON_TARGET_M = 6.                 # aim point within this of an enemy's hull origin = on that enemy
TARGET_FRESH = .5                # enemy poses used for the on-target test (s)
AIM_YAWS = 16
AIM_RANGES = np.geomspace(5., 1000., 17)       # 16 log-uniform horizontal range bins (as replay_labels)
AIM_CLASSES = AIM_YAWS * (len(AIM_RANGES) - 1)


def aim_class(own_position, own_yaw, point):
    """Aim point in the own-hull frame -> ``aim`` head class: 16 yaw bins x 16 range bins."""
    d = np.asarray(point, float) - np.asarray(own_position, float)
    yaw = (math.atan2(d[0], d[2]) - own_yaw) % math.tau
    yaw_index = int(round(yaw / (math.tau / AIM_YAWS))) % AIM_YAWS
    rng = math.hypot(d[0], d[2])
    range_index = int(np.clip(np.searchsorted(AIM_RANGES, rng) - 1, 0, len(AIM_RANGES) - 2))
    return yaw_index * (len(AIM_RANGES) - 1) + range_index


def _interpolated(line, entity, t):
    """Hull position of ``entity`` at ``t`` from its 10 Hz poses (linear), or None if stale."""
    times, rows = line.poses.get(entity, (None, None))
    if times is None or not len(times):
        return None
    i = bisect.bisect_right(times, t) - 1
    if i < 0 or t - times[i] > TARGET_FRESH:
        return None
    if i + 1 < len(times) and times[i + 1] - times[i] <= TARGET_FRESH:
        w = (t - times[i]) / max(times[i + 1] - times[i], 1e-6)
        return (1 - w) * rows[i, :3] + w * rows[i + 1, :3]
    return rows[i, :3].copy()


class ReplayActions:
    """The recorder's actions in the decision step (t, t + 0.1] after the observation at t, in the
    policy's heads, as the teacher labels the stock bot's (``teacher.TeacherRecorder._label``).

    * ``fire``: an own shot (Vehicle method 0 of the recorder) in the step.
    * ``shell``: a shell selection (Avatar 7, setting 0) of another shell -> slot + 1 in the sorted
      ammo rows, as the env and teacher number shells; else 0.
    * ``consumable``: an activation (Avatar 17 kind 11, state 2) -> slot + 1 in the first-listing
      order (HUD order R, F, V; ``REPLAY_LABEL_QA.md``), which is also the observation's slot order.
    * aim, from the last 0x27 camera record in the step (the aim point the client sent): ``target``
      = the visible enemy whose interpolated hull origin is nearest the aim point within
      ``ON_TARGET_M`` (slot + 1), else 0; ``cell`` = the aim pixel on that target's grid (the
      target's interpolated motion between its pose and the aim time is taken out); ``look`` (no
      target) = direction relative to the hull (no cell label when the aim pixel is off the target's
      grid); ``aim`` = 16 yaw x 16 range bins of the aim point
      in the own-hull frame, every step. ``sub`` and ``lead`` are not labelled (-1): the sub-pixel
      is below the replay's accuracy, and lead is left to RL. Aim heads are -1 without a camera
      record in the step, or when the nearest enemy within range is not visible to the client.
    """

    def __init__(self, line):
        self.line = line
        cams_t, cams = line.camera
        self.cams_t, self.cams = cams_t, cams
        own_events = [(t, kind, value) for t, _, kind, entity, value in line.events
                      if kind in ('shot', 'shell', 'ammo') and (kind != 'shot' or entity == line.vehicle)]
        self.times = np.array([e[0] for e in own_events])
        self.own_events = own_events

    def _events(self, t0, t1):
        a, b = np.searchsorted(self.times, t0, side='right'), np.searchsorted(self.times, t1, side='right')
        return self.own_events[a:b]

    def label(self, t, view, scene):
        from .env import GRID, SUB
        from .shading import grid_for
        from .teacher import aim_pixel, look_index
        out = dict(fire=0, shell=0, consumable=0, target=-1, cell=-1, sub=-1, lead=-1, look=-1, aim=-1,
                   aim_inside=-1)
        t1 = t + STEP
        shells = sorted(view.own.ammo_by_shell)
        for _, kind, value in self._events(t, t1):
            if kind == 'shot':
                out['fire'] = 1
            elif kind == 'shell' and value[0] == 0 and value[1] != view.own.shell_id and value[1] in shells:
                out['shell'] = shells.index(value[1]) + 1
            elif kind == 'ammo' and value[0] == EQUIPMENT_ROW and value[3] == 2 and value[1] in view.slots:
                out['consumable'] = view.slots.index(value[1]) + 1
        k = bisect.bisect_right(self.cams_t, t1) - 1
        if k < 0 or self.cams_t[k] <= t:
            return out, None
        tc, point = float(self.cams_t[k]), np.asarray(self.cams[k][2:5], float)
        own = scene.arena.vehicles[scene.arena_id[view.entity]]
        out['aim'] = aim_class(own.pose.position, own.pose.yaw, point)
        best, best_d = None, ON_TARGET_M
        for entity in view.enemies:
            if entity is None or not view.known[entity].alive:
                continue
            q = _interpolated(self.line, entity, tc)
            if q is None:
                continue
            d = float(np.linalg.norm(q - point))
            if d < best_d:
                best, best_d, best_q = entity, d, q
        origin, _ = scene.arena.shot_ray(own)
        if best is None:
            out['target'] = 0
            out['look'] = look_index(own.pose.yaw, origin, point)
            return out, None
        if best not in set(view.visible_enemies()):
            return out, None
        target = scene.arena.vehicles[scene.arena_id[best]]
        # The target is placed at its latest pose at t; move the aim point with it.
        shifted = point + (np.asarray(target.pose.position, float) - best_q)
        row, col, inside = aim_pixel(grid_for(scene.arena, own, target), origin, shifted)
        out['target'] = view.enemies.index(best) + 1
        # Off the grid (the aim point is near the target but its ray misses the target plane's
        # square, e.g. a led shot): no cell label rather than a clipped edge cell.
        out['cell'] = (row // SUB) * GRID + col // SUB if inside else -1
        out['aim_inside'] = int(inside)
        return out, best


def write_demos(game, name, row, resources, out_dir=DATA_OUT):
    """One replay -> ``out_dir/<stem>.npz`` in the teacher's per-game format (``teacher._compact``
    arrays, ``meta_*``, ``static_map``, ``summary``), every 10 Hz step while the recorder is alive.

    Labels: ``label_drive`` is the smoothed motion-derived class (the key-event labels and the
    held-keys input follow from it in ``bc``); the other heads come from ``ReplayActions``
    (``sub`` and ``lead`` are -1). ``label_aim`` is the extra aim-point head and ``label_trigger``
    marks steps with a shot (for weighting the aim heads). The fine shading follows the previous
    step's target label, as teacher data follows the teacher's previous target. ``summary`` has the
    recorder's nickname and the battle's gameplay (the ``mode`` input)."""
    from .keys import DRIVE_FLAGS
    from .replay_decode import load as load_table
    from .teacher import DYNAMIC_MAP, STATIC_MAP, _compact
    line = timeline(REPLAYS / name, row['map'])
    definitions = definitions_for(game, line.roster)
    if definitions.get(line.vehicle) is None:
        return dict(file=name, skipped='recorder vehicle unsupported')
    view = ReplayView(line, definitions, resources.terrain, resources.raster, resources.spec,
                      crew_specs_for(game, definitions[line.vehicle][0]))
    scene = ReplayShading(game, line, resources)
    actions = ReplayActions(line)
    roster = load_table(Path('runtime/replay-tables') / (Path(name).stem + '.npz'))['meta']['roster']
    rows = {k: [] for k in ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map_dynamic',
                            'shading', 'enemy_shading')}
    labels = {k: [] for k in ('target', 'cell', 'sub', 'lead', 'look', 'fire', 'shell', 'consumable', 'aim',
                              'aim_inside')}
    times, static_map, previous = [], None, None
    try:
        for t, obs in steps(line, view):
            fine, enemy = scene.shade(view, previous)
            obs = dict(obs, shading=np.eye(5, dtype=np.float32)[np.minimum(fine, 4)].transpose(2, 0, 1),
                       shading_valid=np.array(fine[0, 0] != INVALID),
                       enemy_shading=np.eye(5, dtype=np.float32)[np.minimum(enemy, 4)].transpose(0, 3, 1, 2),
                       enemy_shading_valid=enemy[:, 0, 0] != INVALID)
            if static_map is None:
                static_map = obs['map'][list(STATIC_MAP)].astype(np.float16)
            for k, v in _compact(obs).items():
                rows[k].append(v)
            label, previous = actions.label(t, view, scene)
            for k in labels:
                labels[k].append(label[k])
            times.append(t)
    finally:
        scene.close()
    if not times:
        return dict(file=name, skipped='no steps')
    times = np.array(times)
    flags = drive_flags(name, times)
    index = {f: i for i, f in enumerate(DRIVE_FLAGS)}
    drive = np.array([index.get(int(f), -1) if f >= 0 else -1 for f in flags], np.int16)
    n = len(times)
    arrays = {k: np.stack(v) for k, v in rows.items()}
    arrays.update(meta_seat=np.zeros(n, np.int32), meta_step=np.arange(n, dtype=np.int32),
                  meta_window=np.zeros(n, np.int32), meta_team=np.full(n, line.team, np.int32),
                  meta_time=times.astype(np.float32), static_map=static_map, label_drive=drive)
    arrays.update({f'label_{k}': np.asarray(v, np.int16) for k, v in labels.items()})
    arrays['label_trigger'] = arrays['label_fire'].copy()
    recorder = next((r.get('nickname') for r in roster if r['entity'] == line.vehicle), None)
    fire = arrays['label_fire']
    summary = dict(source='replay', file=name, map=row['map'],
                   gameplay={ENCOUNTER: 'encounter', SUPREMACY: 'supremacy'}.get(line.gameplay, 'unknown'),
                   recorder=recorder or line.meta.get('playerName'), vehicle=line.meta.get('playerVehicleName'),
                   steps=n, drive_known=int((drive >= 0).sum()), shots=int(fire.sum()),
                   shell_switches=int((arrays['label_shell'] > 0).sum()),
                   consumables=int((arrays['label_consumable'] > 0).sum()),
                   aim_known=int((arrays['label_aim'] >= 0).sum()),
                   on_target=int((arrays['label_target'] > 0).sum()),
                   cell_inside=int((arrays['label_aim_inside'] == 1).sum()),
                   shading_seconds=round(scene.seconds, 1))
    arrays['summary'] = np.frombuffer(json.dumps(summary).encode(), np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (Path(name).stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out_dir / (Path(name).stem + '.npz'))
    return summary


# -- building a view for one replay -----------------------------------------------------
def crew_specs_for(game, definition):
    """The simulator's crew specs (roles per Health extra) for one vehicle, from the same
    module source the env's arenas use (``module_volumes.AuthoredVolumes``)."""
    from .module_volumes import AuthoredVolumes, configure_scene
    source = SimpleNamespace(definition=definition, armor=SimpleNamespace(health=definition.health))
    try:
        configure_scene(source, Path(game), AuthoredVolumes())
    except (ValueError, KeyError, AttributeError, OSError):
        return None
    return getattr(source, 'crew_specs', None)


def definitions_for(game, roster):
    """entity -> (definition, vehicle class) for every roster vehicle (top configuration).
    A roster row names its vehicle by compact descriptor, or directly by (nation, name) ``key``."""
    from ..bot_roster import TOP, _bot_vehicle, vehicle_class
    from ..loadouts import vehicle_key
    from .arena_factory import apply_definition, equipment_loadout
    out = {}
    for r in roster:
        nation, name = r['key'] if 'key' in r else vehicle_key(Path(game), r['compact'])
        d = _bot_vehicle(Path(game), nation, name, TOP)
        if d is not None:
            try:            # the simulator's stock equipment (cards then mean the same thing)
                d = apply_definition(Path(game), d, equipment_loadout(Path(game), d))
            except (ValueError, KeyError, AttributeError, IndexError):
                pass
        out[r['entity']] = (d, vehicle_class(Path(game), d)) if d is not None else None
    return out


def steps(line, view, every=STEP):
    """Yield (t, observation) at ``every`` s from the battle start while the recorder is alive."""
    t = line.start + every
    while t <= line.end:
        view.advance(t)
        if not view.own.alive:
            return
        if view.ready():
            yield t, view.observation()
        t += every


OWN_NAMES = ('alive hp x z sin_yaw cos_yaw speed sin_gun cos_gun gun_pitch reload reload_total clip ammo0 ammo1 '
             'ammo2 shell0 shell1 shell2 c0_ready c0_active c0_left c1_ready c1_active c1_left c2_ready c2_active '
             'c2_left dispersion time_left capture_mine capture_theirs mod_tracks mod_engine mod_gun mod_ammo '
             'mod_fuel mod_fire crit_engine dest_engine crit_gun dest_gun crit_ammo dest_ammo crit_fuel dest_fuel '
             'track0 track1 crew_commander crew_gunner crew_driver crew_loader').split()


def validate(game, map_key, seed, seats=None, seconds=180., shading=False):
    """Record a stock game from several seats with ``SimRecorder``, rebuild each seat's
    observations with ``ReplayView`` (and ``ReplayShading`` with ``shading``) and return them
    next to the env's own, for ``error_table``."""
    from .teacher import TeacherRecorder
    env = TeacherRecorder(game, shading=shading, enemy_shading=shading)
    try:
        obs = env.reset(seed, map_key)
        seats = seats or env.seats
        recorders = {seat: SimRecorder(env, seat) for seat in seats}
        truth = {seat: [] for seat in seats}
        done = False
        while not done and env.match.arena.simulation_time - env.match.arena.started < seconds:
            obs, _, done, _ = env.step()
            now = env.match.arena.simulation_time
            for seat in seats:
                recorders[seat].record()
                if env.match.arena.vehicles[env.match.seats[seat]].alive:
                    truth[seat].append((now, obs[seat], env.targets.get(seat)))
        resources = env.match.resources
        out = {}
        for seat in seats:
            line = recorders[seat].timeline(map_key)
            definitions = definitions_for(game, line.roster)
            view = ReplayView(line, definitions, resources.terrain, resources.raster, resources.spec,
                              crew_specs_for(game, definitions[line.vehicle][0]))
            scene = ReplayShading(game, line, resources) if shading else None
            rows = []
            try:
                for t, ref, target in truth[seat]:
                    view.advance(t + 1e-6)
                    if not view.ready() or not view.own.alive:
                        if scene is not None:
                            scene.step += 1
                        continue
                    got = view.observation()
                    row = {k: (np.asarray(got[k], np.float32), np.asarray(ref[k], np.float32))
                           for k in ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map')}
                    if scene is not None:
                        fine, enemy = scene.shade(view, target)
                        ref_fine = (ref['shading'].argmax(0).astype(np.uint8) if ref['shading_valid']
                                    else np.full(fine.shape, INVALID, np.uint8))
                        ref_enemy = ref['enemy_shading'].argmax(1).astype(np.uint8)
                        ref_enemy[~ref['enemy_shading_valid']] = INVALID
                        row['shading'] = (fine, ref_fine)
                        row['enemy_shading'] = (enemy, ref_enemy)
                    rows.append(row)
            finally:
                if scene is not None:
                    scene.close()
            out[seat] = rows
        return out
    finally:
        env.close()


def validate_actions(game, map_key, seed, seats=None, seconds=120.):
    """Label a stock game's seats from their ``SimRecorder`` records with ``ReplayActions`` and
    compare with the teacher's own labels for the same steps (``TeacherRecorder``). The teacher's
    ``target`` is the stock bot's chosen enemy, the replay's the enemy nearest the aim point, so
    they can differ when the bot aims between tanks or the aim point lands off the hull."""
    from .teacher import TeacherRecorder
    env = TeacherRecorder(game, shading=False, enemy_shading=False)
    try:
        env.reset(seed, map_key)
        seats = seats or env.seats
        recorders = {seat: SimRecorder(env, seat) for seat in seats}
        steps_, done = [], False
        while not done and env.match.arena.simulation_time - env.match.arena.started < seconds:
            before = env.match.arena.simulation_time
            _, labels, done, _ = env.step()
            for seat in seats:
                recorders[seat].record()
            steps_.append((before, labels))
        resources = env.match.resources
        out = {}
        for seat in seats:
            line = recorders[seat].timeline(map_key)
            definitions = definitions_for(game, line.roster)
            view = ReplayView(line, definitions, resources.terrain, resources.raster, resources.spec)
            scene = ReplayShading(game, line, resources)
            actions = ReplayActions(line)
            rows, previous = [], None
            try:
                for t, labels in steps_[1:]:
                    view.advance(t + 1e-6)
                    if seat not in labels or not view.ready() or not view.own.alive:
                        continue
                    scene.shade(view, previous)
                    got, previous = actions.label(t + 1e-6, view, scene)
                    rows.append((got, labels[seat]))
            finally:
                scene.close()
            out[seat] = rows
        return out
    finally:
        env.close()


def action_agreement(results):
    """Per head: share of steps where the replay-derived label equals the teacher's (where both
    exist), and counts of positive events (fire, shell, consumable)."""
    table = {}
    rows = [r for seat_rows in results.values() for r in seat_rows]
    for head in ('fire', 'shell', 'consumable', 'target', 'cell', 'look'):
        pairs = [(g[head], t[head]) for g, t in rows if g[head] >= 0
                 and (head not in ('cell',) or (g['target'] > 0 and g['target'] == t['target']))
                 and (head != 'look' or (g['target'] == 0 and t['target'] == 0))]
        entry = dict(n=len(pairs), agree=round(float(np.mean([a == b for a, b in pairs])), 4) if pairs else None)
        if head in ('fire', 'shell', 'consumable'):
            entry.update(replay_events=sum(a > 0 for a, _ in pairs), teacher_events=sum(b > 0 for _, b in pairs),
                         both=sum(a > 0 and a == b for a, b in pairs))
        if head == 'cell' and pairs:
            from .env import GRID
            d = [max(abs(a // GRID - b // GRID), abs(a % GRID - b % GRID)) for a, b in pairs]
            entry['within_1'] = round(float(np.mean([x <= 1 for x in d])), 4)
        if head == 'look' and pairs:
            entry['yaw_agree'] = round(float(np.mean([a // 3 == b // 3 for a, b in pairs])), 4)
        table[head] = entry
    return table


def error_table(results):
    """Per-feature agreement over all seats and steps: fraction of steps within 0.01 and the
    mean and max absolute error."""
    table = {}
    for rows in results.values():
        for row in rows:
            for key, (got, ref) in row.items():
                g, r = got.reshape(-1 if key != 'own' else 52).astype(np.float32), ref.astype(np.float32)
                if key == 'own':
                    names = OWN_NAMES
                    diffs = np.abs(g - r.reshape(-1))
                elif key in ('allies', 'enemies'):
                    names = [f'{key}[{j}]' for j in range(ref.shape[-1])]
                    diffs = np.abs(got - ref).max(axis=0)
                elif key == 'enemy_mask':
                    names = ['enemy_mask']
                    diffs = np.array([float((got != ref).any())])
                elif key in ('shading', 'enemy_shading'):
                    valid = (got != INVALID) | (ref != INVALID)
                    if not valid.any():
                        continue
                    # Fraction of pixels whose class differs (validity counted as a class).
                    names = [key]
                    diffs = np.array([float((got != ref)[valid].mean())])
                else:
                    names = [f'{key}[{c}]' for c in range(ref.shape[0])]
                    diffs = np.abs(got - ref).reshape(ref.shape[0], -1).max(axis=1)
                for name, d in zip(names, diffs):
                    table.setdefault(name, []).append(float(d))
    return {name: dict(n=len(v), within_001=round(float(np.mean(np.array(v) <= .01)), 4),
                       mean_abs=round(float(np.mean(v)), 4), max_abs=round(float(np.max(v)), 4))
            for name, v in table.items()}


QA_OUT = Path('runtime/replay-view')
QA_SAMPLE = 5.                   # s between observations kept for the distribution check


def qa_replay(game, name, row, resources):
    """Coverage and consistency checks for one replay; also returns observations every QA_SAMPLE s."""
    out = dict(file=name, map=row.get('map'))
    line = timeline(REPLAYS / name, row.get('map'))
    out.update(gameplay={ENCOUNTER: 'encounter', SUPREMACY: 'supremacy'}.get(line.gameplay, 'unknown'),
               vehicle=line.meta.get('playerVehicleName'), version=line.meta.get('version'),
               roster=len(line.roster), start=round(line.start, 2), end=round(line.end, 2))
    kinds = Counter(e[2] for e in line.events)
    out['records'] = {k: kinds[k] for k in sorted(kinds)}
    team = {r['entity']: r['team'] for r in line.roster}
    # Enemy poses only inside a kind 5 .. kind 4 window (the area-of-interest semantics).
    inside, outside, poses_enemy = {}, 0, 0
    for t, _, kind, entity, _ in line.events:
        if kind == 'enter':
            inside[entity] = True
        elif kind == 'leave':
            inside[entity] = False
        elif kind == 'pose' and team.get(entity) not in (None, line.team):
            poses_enemy += 1
            outside += not inside.get(entity, False)
    out['enemy_poses_outside_aoi'] = [outside, poses_enemy]
    # Own reload message after each own shot (within 0.5 s).
    shots = [e[0] for e in line.events if e[2] == 'shot' and e[3] == line.vehicle]
    reloads = [e[0] for e in line.events if e[2] == 'reload' and e[4][1] in (3, 7)]
    out['own_shots'] = len(shots)
    out['own_shots_with_reload'] = sum(1 for t in shots if any(abs(r - t) < .5 for r in reloads))
    definitions = definitions_for(game, line.roster)
    out['unsupported'] = [r['entity'] == line.vehicle for r in line.roster if definitions.get(r['entity']) is None]
    if definitions.get(line.vehicle) is None:
        out['skipped'] = 'recorder vehicle unsupported'
        return out, None
    view = ReplayView(line, definitions, resources.terrain, resources.raster, resources.spec,
                      crew_specs_for(game, definitions[line.vehicle][0]))
    kept, n, last, first = [], 0, -1e9, None
    for t, obs in steps(line, view):
        n += 1
        first = first if first is not None else t
        if t - last >= QA_SAMPLE:
            kept.append(obs)
            last = t
    out['steps'] = n
    out['first_step'] = round(first - line.start, 2) if first is not None else None
    out['reload_states'] = {k: v for k, v in view.counts.items() if k.startswith('reload_state')}
    out['consumable_slots'] = len(view.slots)
    samples = None
    if kept:
        samples = {k: np.stack([o[k] for o in kept]) for k in ('own', 'allies', 'enemies', 'enemy_mask')}
    return out, samples


def _qa_shard(game, names, part, workers):
    index = json.loads(Path('runtime/replay-tables/index.json').read_text())
    from .arena_factory import MapResources
    rows, samples = [], {}
    resources = None
    for name in sorted(names[part::workers], key=lambda n: (index[n]['map'], n)):
        try:
            if resources is None or resources.spec.key != index[name]['map']:
                if resources is not None:
                    resources.close()
                resources = MapResources(game, index[name]['map'], None)
            row, sample = qa_replay(game, name, index[name], resources)
        except Exception as error:                      # recorded, the run continues
            row, sample = dict(file=name, error=repr(error)), None
        rows.append(row)
        if sample is not None:
            for k, v in sample.items():
                samples.setdefault(k, []).append(v)
        (QA_OUT / f'qa.part{part}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    if samples:
        np.savez_compressed(QA_OUT / f'samples.part{part}.npz', **{k: np.concatenate(v) for k, v in samples.items()})


def _demo_shard(game, names, part, workers, per_process):
    """Write demos for this shard's replays that have none yet; stop after ``per_process`` replays
    (the parent starts a fresh process: workers are recycled)."""
    index = json.loads(Path('runtime/replay-tables/index.json').read_text())
    from .arena_factory import MapResources
    todo = [n for n in sorted(names[part::workers], key=lambda n: (index[n]['map'], n))
            if not (DATA_OUT / (Path(n).stem + '.npz')).exists()
            and n not in _demo_done(part)]
    resources = None
    log = DATA_OUT / f'demos.part{part}.jsonl'
    for name in todo[:per_process]:
        with log.open('a') as f:            # a replay that kills the process is not retried
            f.write(json.dumps(dict(file=name, started=True)) + '\n')
        try:
            if resources is None or resources.spec.key != index[name]['map']:
                if resources is not None:
                    resources.close()
                resources = MapResources(game, index[name]['map'], None)
            row = write_demos(game, name, index[name], resources)
        except Exception as error:                      # recorded, the run continues
            row = dict(file=name, error=repr(error))
        with log.open('a') as f:
            f.write(json.dumps(row) + '\n')
    if resources is not None:
        resources.close()


def _demo_done(part):
    """Replays this shard already tried (skipped or failed ones are not retried)."""
    log = DATA_OUT / f'demos.part{part}.jsonl'
    if not log.exists():
        return set()
    return {json.loads(line)['file'] for line in log.read_text().splitlines() if line.strip()}


def qa_summary(teacher_dirs=('runtime/teacher/ws-v1',), every=8):
    """Aggregate the ``qa`` parts: coverage counts, consistency checks, and per-feature means of
    the rebuilt observations next to the simulator's teacher data (distribution shift)."""
    import glob
    rows = [json.loads(line) for f in sorted(QA_OUT.glob('qa.part*.jsonl')) for line in f.read_text().splitlines()
            if line.strip()]
    ok = [r for r in rows if 'steps' in r]
    out = dict(replays=len(rows), errors=sum('error' in r for r in rows),
               skipped=Counter(r['skipped'] for r in rows if 'skipped' in r),
               rebuilt=len(ok), gameplay=Counter(r['gameplay'] for r in ok),
               steps=sum(r['steps'] for r in ok),
               steps_by_gameplay={g: sum(r['steps'] for r in ok if r['gameplay'] == g)
                                  for g in ('encounter', 'supremacy', 'unknown')},
               hours=round(sum(r['steps'] for r in ok) * STEP / 3600, 2),
               unsupported_other_vehicles=sum(len(r.get('unsupported', [])) for r in ok),
               replays_with_unsupported_other=sum(bool(r.get('unsupported')) for r in ok),
               enemy_poses_outside_aoi=[sum(r['enemy_poses_outside_aoi'][0] for r in ok),
                                        sum(r['enemy_poses_outside_aoi'][1] for r in ok)],
               own_shots=sum(r['own_shots'] for r in ok),
               own_shots_with_reload=sum(r['own_shots_with_reload'] for r in ok),
               first_step_median=float(np.median([r['first_step'] for r in ok if r.get('first_step') is not None])),
               consumable_slots=Counter(r['consumable_slots'] for r in ok),
               versions=Counter(r.get('version') for r in ok))
    samples = {}
    for f in sorted(QA_OUT.glob('samples.part*.npz')):
        with np.load(f) as z:
            for k in z.files:
                samples.setdefault(k, []).append(z[k])
    samples = {k: np.concatenate(v) for k, v in samples.items()}
    teacher = {}
    for d in teacher_dirs:
        for f in sorted(glob.glob(f'{d}/*.npz'))[::every]:
            with np.load(f) as z:
                for k in ('own', 'allies', 'enemies', 'enemy_mask'):
                    teacher.setdefault(k, []).append(z[k][::10].astype(np.float32))
    teacher = {k: np.concatenate(v) for k, v in teacher.items()}
    if samples and teacher:
        shift = {}
        for j, name in enumerate(OWN_NAMES):
            a, b = samples['own'][:, j], teacher['own'][:, j]
            shift[name] = dict(replay=round(float(a.mean()), 3), sim=round(float(b.mean()), 3),
                               replay_sd=round(float(a.std()), 3), sim_sd=round(float(b.std()), 3))
        out['own_feature_means'] = shift
        out['visible_enemies_per_step'] = dict(replay=round(float(samples['enemy_mask'].sum(1).mean()), 2),
                                               sim=round(float(teacher['enemy_mask'].sum(1).mean()), 2))
        out['samples'] = dict(replay=int(len(samples['own'])), sim=int(len(teacher['own'])))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('coverage')
    c.add_argument('--game', required=True)
    c.add_argument('--limit', type=int, default=10)
    c.add_argument('--every', type=float, default=1.)
    q = sub.add_parser('qa')
    q.add_argument('--game', required=True)
    q.add_argument('--workers', type=int, default=2)
    q.add_argument('--limit', type=int)
    q.add_argument('--shard', type=int, help=argparse.SUPPRESS)
    sub.add_parser('qa-summary')
    d = sub.add_parser('demos', help='write teacher-format demonstrations for every rebuilt replay')
    d.add_argument('--game', required=True)
    d.add_argument('--workers', type=int, default=3)
    d.add_argument('--limit', type=int)
    d.add_argument('--per-process', type=int, default=25, help='replays per worker process before it is recycled')
    d.add_argument('--shard', type=int, help=argparse.SUPPRESS)
    v = sub.add_parser('validate')
    v.add_argument('--game', required=True)
    v.add_argument('--map', default='canyon')
    v.add_argument('--seed', type=int, default=1)
    v.add_argument('--seconds', type=float, default=180.)
    v.add_argument('--out')
    v.add_argument('--shading', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'qa':
        import subprocess
        import sys
        index = json.loads(Path('runtime/replay-tables/index.json').read_text())
        names = [n for n in sorted(index) if 'error' not in index[n]][:args.limit]
        QA_OUT.mkdir(parents=True, exist_ok=True)
        if args.shard is not None:
            _qa_shard(args.game, names, args.shard, args.workers)
            return
        if not 1 <= args.workers <= 4:
            raise SystemExit('--workers must be 1-4 (CPU share left for the other jobs)')
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        procs = [subprocess.Popen([sys.executable, '-m', 'solbreaker.rl.replay_view', 'qa', '--game', args.game,
                                   '--workers', str(args.workers), '--shard', str(k)]
                                  + (['--limit', str(args.limit)] if args.limit else []),
                                  env=env, preexec_fn=lambda: os.nice(10))
                 for k in range(args.workers)]
        print(json.dumps(dict(replays=len(names), exit_codes=[p.wait() for p in procs])), flush=True)
        return
    if args.command == 'demos':
        import subprocess
        import sys
        index = json.loads(Path('runtime/replay-tables/index.json').read_text())
        names = [n for n in sorted(index) if 'error' not in index[n]][:args.limit]
        DATA_OUT.mkdir(parents=True, exist_ok=True)
        if args.shard is not None:
            _demo_shard(args.game, names, args.shard, args.workers, args.per_process)
            return
        if not 1 <= args.workers <= 6:
            raise SystemExit('--workers must be 1-6 (CPU share left for the other jobs)')
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')

        def left(k):
            done = _demo_done(k)
            return [n for n in names[k::args.workers] if n not in done
                    and not (DATA_OUT / (Path(n).stem + '.npz')).exists()]

        procs = {}
        while True:
            for k in range(args.workers):
                if (k not in procs or procs[k].poll() is not None) and left(k):
                    procs[k] = subprocess.Popen(
                        [sys.executable, '-m', 'solbreaker.rl.replay_view', 'demos', '--game', args.game,
                         '--workers', str(args.workers), '--shard', str(k), '--per-process', str(args.per_process)]
                        + (['--limit', str(args.limit)] if args.limit else []),
                        env=env, preexec_fn=lambda: os.nice(10))
            if all(procs.get(k) is None or procs[k].poll() is not None for k in range(args.workers)) \
                    and not any(left(k) for k in range(args.workers)):
                break
            import time
            time.sleep(5)
        print(json.dumps(dict(replays=len(names), written=len(list(DATA_OUT.glob('*.npz'))))), flush=True)
        return
    if args.command == 'qa-summary':
        summary = qa_summary()
        (QA_OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=dict))
        print(json.dumps({k: v for k, v in summary.items() if k != 'own_feature_means'}, default=dict))
        return
    if args.command == 'validate':
        table = error_table(validate(args.game, args.map, args.seed, seconds=args.seconds, shading=args.shading))
        text = json.dumps(table, indent=1)
        if args.out:
            Path(args.out).write_text(text)
        for name, row in table.items():
            if row['within_001'] < .99:
                print(name, row)
        return
    from .arena_factory import MapResources
    index = json.loads(Path('runtime/replay-tables/index.json').read_text())
    for name, row in sorted(index.items())[:args.limit]:
        if 'error' in row:
            continue
        line = timeline(REPLAYS / name, row['map'])
        resources = MapResources(args.game, row['map'], None)
        try:
            view = ReplayView(line, definitions_for(args.game, line.roster), resources.terrain,
                              resources.raster, resources.spec)
            n = 0
            for t, obs in steps(line, view, args.every):
                n += 1
            print(json.dumps(dict(file=name, map=row['map'], steps=n, counts=dict(view.counts))), flush=True)
        finally:
            resources.close()


if __name__ == '__main__':
    main()
