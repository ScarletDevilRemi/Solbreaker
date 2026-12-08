"""Decode replay records relevant to aiming, and test what record type 0x27 holds.

Read-only: replays are opened as ZIP archives and parsed in memory (standard
library only); nothing is extracted or written next to them.

Record layout (``data.wotreplay``): 12-byte prefix, two u8-length strings and one
byte, then ``<IIf`` (payload length, kind, seconds) + payload records.

Kinds used here (11.22 Blitz recordings):

* ``0x00`` base player create: first u32 = the recorder's Avatar entity id.
* ``0x01`` cell player create: Avatar cell snapshot; its property block contains
  the recorder's own *vehicle* id (found by matching the moving entities).
* ``0x0A`` (49 bytes, ``<III9fB``): entity, space, vehicle-id field, x, y, z, then six
  floats (index 3 is the hull yaw in radians) and a flag byte, ~10 Hz per entity.
* ``0x08`` entity method calls ``<III>`` (entity, method index, length) + args. On the
  Avatar, method 29 is the projectile tracer ``<IIB7f>``: shooter, shot id, effect,
  origin xyz, velocity xyz, gravity (the same layout this server sends, battle.py).
* ``0x27`` (28 bytes, ``<7f>``, ~60 Hz). Hypothesis tested: ``(camera angle, zoom distance,
  aim x, aim y, aim z, angle a, angle b)``. Measured on 535 local replays
  (docs/STAGE0_RESULTS.md): [0] camera yaw (world, degrees); [1] *not* a zoom distance:
  it behaves as camera pitch in degrees (down positive); [2:5] the aim world point
  (confirmed: own shells leave toward it within dispersion); [5] turret yaw relative to the
  hull (radians); [6] gun pitch relative to the hull (radians, negative = up).

``analyse(path)`` checks the hypothesis on one replay: it identifies the recorder's
vehicle, then for every one of that vehicle's tracers measures the angle between the
shell's launch velocity and the direction from the muzzle to the latest 0x27 point
before the shot. If the point is the aim point, that angle is the shot dispersion only
(a fraction of a degree); for any other vehicle's shots it is unrelated (tens of degrees).
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import statistics
import struct
import zipfile

MAGIC = 0x12345678
HEADER = struct.Struct('<IIf')
POSITION = struct.Struct('<III9fB')
CAMERA = struct.Struct('<7f')
TRACER = struct.Struct('<IIB7f')
METHOD = struct.Struct('<III')
KIND_BASE_PLAYER, KIND_CELL_PLAYER, KIND_PROPERTY, KIND_METHOD = 0x00, 0x01, 0x07, 0x08
KIND_POSITION, KIND_CAMERA = 0x0A, 0x27
AVATAR_TRACER = 29
MAX_MEMBER = 64 << 20


@dataclass
class Replay:
    path: str
    meta: dict
    version: str
    records: list                      # (kind, seconds, payload)
    avatar: int | None = None
    vehicle: int | None = None
    positions: dict = field(default_factory=lambda: defaultdict(list))   # entity -> [(t, x, y, z, yaw)]
    cameras: list = field(default_factory=list)                            # (t, 7 floats)
    tracers: list = field(default_factory=list)                            # (t, shooter, origin, velocity)


def read_replay(path):
    with zipfile.ZipFile(path) as archive:
        for name in ('meta.json', 'data.wotreplay'):
            if archive.getinfo(name).file_size > MAX_MEMBER:
                raise ValueError(f'{name} is too large')
        meta = json.loads(archive.read('meta.json'))
        data = archive.read('data.wotreplay')
    if len(data) < 15 or struct.unpack_from('<I', data)[0] != MAGIC:
        raise ValueError('Not a replay stream')
    pos = 12
    pos += 1 + data[pos]
    size = data[pos]
    version = data[pos + 1:pos + 1 + size].decode('ascii', 'replace')
    pos += 1 + size + 1
    records = []
    while pos + HEADER.size <= len(data):
        length, kind, seconds = HEADER.unpack_from(data, pos)
        pos += HEADER.size
        if pos + length > len(data):
            raise ValueError('Truncated record')
        records.append((kind, seconds, data[pos:pos + length]))
        pos += length
    replay = Replay(str(path), meta if isinstance(meta, dict) else {}, version, records)
    _index(replay)
    return replay


def _index(replay):
    cell = None
    for kind, t, payload in replay.records:
        if kind == KIND_BASE_PLAYER and replay.avatar is None and len(payload) >= 4:
            replay.avatar = struct.unpack_from('<I', payload)[0]
        elif kind == KIND_CELL_PLAYER and cell is None:
            cell = payload
        elif kind == KIND_POSITION and len(payload) == POSITION.size:
            entity, _, _, x, y, z, *rest = POSITION.unpack(payload)
            replay.positions[entity].append((t, x, y, z, rest[3]))
        elif kind == KIND_CAMERA and len(payload) == CAMERA.size:
            replay.cameras.append((t, CAMERA.unpack(payload)))
        elif kind == KIND_METHOD and len(payload) >= METHOD.size:
            entity, method, length = METHOD.unpack_from(payload)
            if entity == replay.avatar and method == AVATAR_TRACER and length == TRACER.size == len(payload) - 12:
                shooter, _, _, ox, oy, oz, vx, vy, vz, _ = TRACER.unpack_from(payload, 12)
                replay.tracers.append((t, shooter, (ox, oy, oz), (vx, vy, vz)))
    if cell is not None:
        # The Avatar cell snapshot carries the owner's vehicle id: the one moving entity id in it.
        ids = [e for e in replay.positions if e != replay.avatar
               and struct.pack('<I', e) in cell[4:]]
        if len(ids) == 1:
            replay.vehicle = ids[0]


def _angle(a, b):
    na, nb = math.hypot(*a), math.hypot(*b)
    if na < 1e-9 or nb < 1e-9:
        return None
    cosine = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1., min(1., cosine))))


def _camera_before(replay, times, t):
    i = bisect.bisect_right(times, t) - 1
    return replay.cameras[i] if i >= 0 else None


def _pose_at(series, times, t):
    i = bisect.bisect_right(times, t) - 1
    return series[i] if i >= 0 else None


def _percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + .5))]


def analyse(path):
    """Per-replay evidence for the 0x27 hypothesis (see module docstring)."""
    replay = read_replay(path)
    out = dict(path=Path(path).name, version=replay.version, map=replay.meta.get('mapName'),
               records=len(replay.records), camera_records=len(replay.cameras), vehicle=replay.vehicle,
               tracers=len(replay.tracers))
    if not replay.cameras:
        return out
    span = replay.cameras[-1][0] - replay.cameras[0][0]
    out['camera_hz'] = len(replay.cameras) / span if span > 0 else None
    times = [t for t, _ in replay.cameras]
    own, other = [], []
    per_shooter = defaultdict(list)
    for t, shooter, origin, velocity in replay.tracers:
        camera = _camera_before(replay, times, t)
        if camera is None:
            continue
        point = camera[1][2:5]
        error = _angle(tuple(p - o for p, o in zip(point, origin)), velocity)
        if error is None:
            continue
        per_shooter[shooter].append(error)
        (own if shooter == replay.vehicle else other).append(error)
    out['own_shots'] = len(own)
    out['own_error_deg_median'] = statistics.median(own) if own else None
    out['own_error_deg_p90'] = _percentile(own, .9)
    out['other_error_deg_median'] = statistics.median(other) if other else None
    # Independent check of the vehicle id: the shooter whose shells best follow the point.
    ranked = sorted(((statistics.median(v), s) for s, v in per_shooter.items() if len(v) >= 3))
    out['best_shooter'] = ranked[0][1] if ranked else None
    # Zoom field: arcade (~8-16) versus sniper (~0-3) modes.
    zoom = [c[1][1] for c in replay.cameras]
    out['zoom_sniper_fraction'] = sum(z < 3 for z in zoom) / len(zoom)
    out['zoom_arcade_fraction'] = sum(8 <= z <= 17 for z in zoom) / len(zoom)
    out['zoom_other_fraction'] = 1. - out['zoom_sniper_fraction'] - out['zoom_arcade_fraction']
    # Camera angle field vs. the bearing from the own hull to the aim point.
    series = replay.positions.get(replay.vehicle, [])
    stamps = [row[0] for row in series]
    bearing, horizontal = [], []
    for t, values in replay.cameras[::30]:
        pose = _pose_at(series, stamps, t)
        if pose is None or pose[1:4] == (0., 0., 0.):
            continue
        dx, dz = values[2] - pose[1], values[4] - pose[3]
        if math.hypot(dx, dz) < 5:
            continue
        b = math.degrees(math.atan2(dx, dz)) % 360
        bearing.append(abs((values[0] - b + 180) % 360 - 180))
        horizontal.append(math.hypot(dx, dz))
    out['angle_vs_bearing_deg_median'] = statistics.median(bearing) if bearing else None
    out['aim_distance_m_median'] = statistics.median(horizontal) if horizontal else None
    return out


def recoverable(path):
    """Per own shot: fire time, aim point, target guess, hull-frame aim offset and lead evidence.

    The target guess is the other vehicle whose last 0x0A position (at most 0.5 s old) lies
    within 10 m of the aim point. ``aim_offset_hull`` is the aim point minus that position in
    the target's hull frame (right, up, forward). ``lead_expected_m`` is the target's own
    forward/sideways speed (from successive 0x0A positions) times the shell flight time.
    """
    replay = read_replay(path)
    times = [t for t, _ in replay.cameras]
    stamps = {e: [r[0] for r in s] for e, s in replay.positions.items()}
    shots = []
    for t, shooter, origin, velocity in replay.tracers:
        if shooter != replay.vehicle:
            continue
        camera = _camera_before(replay, times, t)
        if camera is None:
            continue
        point = camera[1][2:5]
        best = None
        for entity, series in replay.positions.items():
            if entity in (replay.vehicle, replay.avatar):
                continue
            i = bisect.bisect_right(stamps[entity], t) - 1
            if i < 1 or t - series[i][0] > .5:
                continue
            d = math.dist(series[i][1:4], point)
            if best is None or d < best[0]:
                best = (d, entity, series[i], series[i - 1])
        row = dict(time=t, aim_point=point, camera_pitch_deg=camera[1][1], launch_error_deg=_angle(
            tuple(p - o for p, o in zip(point, origin)), velocity))
        if best is not None and best[0] < 10.:
            d, entity, pose, before = best
            yaw = pose[4]
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy, dz = (p - q for p, q in zip(point, pose[1:4]))
            dt = pose[0] - before[0]
            vx, vz = ((pose[1] - before[1]) / dt, (pose[3] - before[3]) / dt) if dt > 1e-3 else (0., 0.)
            flight = math.dist(origin, pose[1:4]) / max(math.hypot(*velocity), 1.)
            row.update(target=entity, aim_offset_hull=(dx * c - dz * s, dy, dx * s + dz * c),
                       target_speed=(vx * c - vz * s, vx * s + vz * c),
                       lead_expected_m=((vx * c - vz * s) * flight, (vx * s + vz * c) * flight))
        shots.append(row)
    return shots
