"""Extract anonymous owner movement and causal ally observations from saved Blitz matches.

The default capture is the 11.22.0_apple Encounter stream. The independent
stream evaluator also selects the packaged 11.22.0 format explicitly. The recorder's
Avatar, metadata and separately created Vehicle must agree. Only in-period,
live, contiguous movement can become a demonstration. All combat effects
reported here are game observations and never imply a particular intended aim.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import zipfile
import zlib

from .replay_inspector import (
    DATA_MEMBER, DEFAULT_MAX_BYTES, DEFAULT_MAX_SAMPLES, HEADER_STRUCT, MAGIC,
    POSITION_STRUCT, ReplayError, _load_meta, _member, _read_u8_blob,
)

VERSION = '11.22.0_apple'
PACKAGED_VERSION = '11.22.0'
GAP_SECONDS = 0.5
MAX_METRES_PER_SECOND = 35
FRESH_SECONDS = 1.0
_HEADER = struct.Struct('<III')


def _check(condition, message):
    if not condition:
        raise ReplayError(message)


def _blob(data, offset):
    _check(offset < len(data), 'Missing packed byte string')
    size = data[offset]
    offset += 1
    if size == 255:
        _check(offset + 3 <= len(data), 'Truncated packed size')
        size = int.from_bytes(data[offset:offset + 3], 'little')
        offset += 3
    _check(offset + size <= len(data), 'Truncated packed byte string')
    return data[offset:offset + size], offset + size


def _vehicle_info(payload, *, full_descriptor=False):
    _check(len(payload) >= 6, 'Truncated entity creation')
    entity, kind = struct.unpack_from('<IH', payload)
    if kind != 2:
        return None
    _check(len(payload) >= 58 and struct.unpack_from('<I', payload, 38)[0] == len(payload) - 42,
           'Unexpected Vehicle creation size')
    props = payload[42:]
    # Initial indexed properties 0..5, including active, health, publicInfo.
    # The property widths before publicInfo are 1, 1, 2, 2 and 2 bytes.
    offsets = (1, 3, 5, 8, 11, 14)
    _check(props[0] >= 6 and [props[i] for i in offsets] == list(range(6)),
           'Unknown Vehicle publicInfo layout')
    name, offset = _blob(props, 15)
    descriptor, offset = _blob(props, offset)
    _check(len(descriptor) >= 2, 'Missing vehicle compact descriptor')
    _check(offset + 5 <= len(props) and props[offset] in (1, 2), 'Unknown vehicle team')
    _check(props[4] in (0, 1), 'Unknown vehicle activity flag')
    alive = bool(props[4]) and struct.unpack_from('<h', props, 9)[0] > 0
    model = descriptor if full_descriptor else struct.unpack_from('<H', descriptor)[0]
    return entity, name, props[offset], alive, model


def _vehicle(payload):
    info = _vehicle_info(payload)
    return info[:4] if info else None


def _period(data):
    # UpdateArena op 3, length-prefixed protobuf field 3 (PeriodInfo), whose
    # field 1 contains the enum. Reject unknown framing instead of guessing.
    outer, end = _blob(data, 1)
    _check(end == len(data) and outer[:1] == b'\x1a', 'Unknown period envelope')
    inner, end = _blob(outer, 1)
    _check(end == len(outer) and len(inner) >= 2 and inner[0] == 8 and inner[1] in (1, 2, 3, 4),
           'Unknown arena period')
    return inner[1]


def _ally_context(owner_x, owner_z, now, positions):
    nearby = []
    for seen, x, z in positions.values():
        if 0 <= now - seen <= FRESH_SECONDS:
            distance = math.hypot(x - owner_x, z - owner_z)
            if distance <= 100:
                nearby.append((distance, x, z))
    if not nearby:
        return None
    _, nx, nz = min(nearby)
    group = [(x, z) for distance, x, z in nearby if distance <= 75]
    count = len(group)
    return [nx, nz, sum(x for x, _ in group) / count if count else None,
            sum(z for _, z in group) / count if count else None, count]


def _append_pose(segments, context, nearby, now, x, z, restart):
    if segments:
        previous = segments[-1][-1]
        dt = now - previous[0]
        if dt == 0 and [x, z] == previous[1:]:
            return False
        if dt <= 0 or dt > GAP_SECONDS or math.hypot(x - previous[1], z - previous[2]) > MAX_METRES_PER_SECOND * dt:
            restart = True
    if restart or not segments:
        segments.append([])
        context.append([])
    segments[-1].append([now, x, z])
    context[-1].append(_ally_context(x, z, now, nearby))
    return True


class _Match:
    def __init__(self, meta, *, version=VERSION):
        _check(version in (VERSION, PACKAGED_VERSION) and meta.get('version') == version
               and meta.get('arenaBonusType') == 1, f'Expected an {version} Encounter recording')
        _check(isinstance(meta.get('mapName'), str) and re.fullmatch('[a-z][a-z0-9_]{0,63}', meta['mapName']),
               'Missing stock map key')
        _check(isinstance(meta.get('playerName'), str) and meta['playerName'], 'Missing recorder in metadata')
        try:
            self.arena = int(meta['arenaUniqueId'])
            self.map_id = int(meta['mapId'])
        except (TypeError, ValueError, KeyError) as exc:
            raise ReplayError('Missing numeric arena or map identity') from exc
        self.map = meta['mapName']
        self.owner_name = meta['playerName'].encode()
        self.avatar = self.owner = self.team = None
        self.owner_confirmed = False
        self.teams = {}
        self.models = {}
        self.active = set()
        self.dead = set()
        self.allies = {}
        self.periods = []
        self.in_battle = False
        self.start = self.end = self.death = None
        self.segments = []
        self.context = []
        self.new_segment = True
        self.poses = 0
        self.tracers = {}
        self.effects = []
        self.impacts = set()
        self.angles = 0

    def record(self, kind, now, body):
        if kind == 0:
            _check(self.avatar is None and len(body) >= 10, 'Invalid Avatar base snapshot')
            self.avatar, ty, size = struct.unpack_from('<IHI', body)
            name, offset = _blob(body, 10)
            _check(ty == 1 and size == len(body) - 10 and name == self.owner_name
                   and offset + 12 <= len(body), 'Recorder does not match Avatar base')
            arena, map_and_mode = struct.unpack_from('<QI', body, offset)
            _check(arena == self.arena and map_and_mode & 0xffff == self.map_id, 'Arena metadata mismatch')
            _check(map_and_mode >> 16 == 0, 'Unsupported arena gameplay code for Encounter extraction')
        elif kind == 1:
            _check(self.owner is None and len(body) >= 45 and struct.unpack_from('<I', body, 36)[0] == len(body) - 40,
                   'Invalid Avatar cell snapshot')
            self.team, self.owner = struct.unpack_from('<BI', body, 40)
            _check(self.team in (1, 2) and self.owner and self.owner != self.avatar, 'Invalid recorder vehicle')
        elif kind == 5:
            vehicle = _vehicle_info(body)
            if vehicle is None:
                return
            entity, name, team, alive, compact = vehicle
            _check(compact == self.models.setdefault(entity, compact), 'Vehicle changed model')
            _check(team == self.teams.setdefault(entity, team), 'Vehicle changed team')
            self.allies.pop(entity, None)
            if alive and entity not in self.dead:
                self.active.add(entity)
            else:
                self.active.discard(entity)
            if entity == self.owner:
                _check(name == self.owner_name and team == self.team, 'Recorder Vehicle and Avatar disagree')
                self.owner_confirmed = True
                self.new_segment = True
        elif kind == 4:
            _check(len(body) == 4, 'Invalid entity removal')
            entity, = struct.unpack('<I', body)
            self.active.discard(entity)
            self.allies.pop(entity, None)
            if entity == self.owner:
                self.new_segment = True
        elif kind in (7, 8):
            _check(len(body) >= _HEADER.size, 'Truncated entity update')
            entity, index, size = _HEADER.unpack_from(body)
            _check(size == len(body) - _HEADER.size, 'Invalid entity update size')
            data = body[_HEADER.size:]
            if kind == 8:
                self.method(entity, index, data, now)
            elif entity in self.teams:
                if index == 1:
                    _check(data in (b'\0', b'\1'), 'Invalid vehicle activity update')
                if index == 3:
                    _check(len(data) == 2, 'Invalid vehicle HP update')
                if (index == 1 and data == b'\0') or (index == 3 and struct.unpack('<h', data)[0] <= 0):
                    self.active.discard(entity)
                    self.dead.add(entity)
                    self.allies.pop(entity, None)
                    if entity == self.owner and self.death is None:
                        self.death = now
                if entity == self.owner and index == 2 and size == 2:
                    self.angles += 1
        elif kind == 10:
            _check(len(body) == POSITION_STRUCT.size, 'Unknown position record')
            self.poses += 1
            _check(self.poses <= DEFAULT_MAX_SAMPLES, 'Too many position samples')
            entity, _, _, x, _, z, *_ = POSITION_STRUCT.unpack(body)
            if entity not in self.active:
                return
            _check(math.isfinite(x) and math.isfinite(z), 'Non-finite active vehicle position')
            if (entity != self.owner and self.teams[entity] == self.team):
                self.allies[entity] = (now, x, z)
            elif entity == self.owner and self.in_battle and self.owner_confirmed:
                self.position(now, x, z)

    def method(self, entity, index, data, now):
        if entity == self.avatar and index == 48 and data[:1] == b'\3':
            value = _period(data)
            self.periods.append(value)
            self.in_battle = value == 3
            if value == 3:
                self.start = now
                self.new_segment = True
            elif value == 4:
                self.end = now
        elif self.in_battle and entity == self.owner and index == 0 and len(data) == 1:
            self.effects.append(now)
        elif self.in_battle and entity == self.avatar:
            if index == 29 and len(data) == 37:
                shooter, shot = struct.unpack_from('<II', data)
                if shooter == self.owner:
                    # The client can receive its same tracer again on the next tick.
                    self.tracers.setdefault(shot, now)
            elif index == 20 and len(data) == 16:
                self.impacts.add(struct.unpack_from('<I', data)[0])

    def position(self, now, x, z):
        if _append_pose(self.segments, self.context, self.allies, now, x, z, self.new_segment):
            self.new_segment = False

    def validate_complete(self):
        _check(self.owner_confirmed and self.periods == [1, 2, 3, 4], 'Incomplete Encounter owner or period sequence')
        _check(self.segments and all(list(self.teams.values()).count(team) == 7 for team in (1, 2)),
               'Incomplete Encounter movement or vehicle teams')

    def confirmed_projectiles(self):
        # Allow one effect for a multi-projectile group. A tracer needs both
        # independent observations before it earns an exported shot timestamp.
        return {shot: t for shot, t in self.tracers.items() if shot in self.impacts and
                any(abs(t - effect) <= .2 for effect in self.effects)}

    def result(self, digest):
        self.validate_complete()
        shots = sorted(self.confirmed_projectiles().values())
        return {'id': digest, 'map': self.map, 'team': self.team, 'segments': self.segments, 'context': self.context,
                'shots': shots, 'evidence': {
                    'period_start': self.start, 'period_end': self.end, 'owner_death': self.death,
                    'owner_shooting_effects': len(self.effects), 'owner_tracers': len(self.tracers),
                    'owner_tracer_end_effects': len(self.impacts.intersection(self.tracers)),
                    'owner_packed_angle_updates': self.angles, 'team_sizes': [7, 7],
                }}


def iter_records(data, *, version=VERSION):
    """Yield validated pinned replay envelopes in capture order."""
    stream = io.BytesIO(data)
    header = stream.read(12)
    _check(len(header) == 12 and struct.unpack_from('<I', header)[0] == MAGIC, 'Invalid replay stream header')
    _read_u8_blob(stream)
    _check(version in (VERSION, PACKAGED_VERSION) and _read_u8_blob(stream) == version.encode()
           and len(stream.read(1)) == 1, 'Unsupported replay stream version')
    previous = 0.
    while raw := stream.read(HEADER_STRUCT.size):
        _check(len(raw) == HEADER_STRUCT.size, 'Truncated record header')
        size, kind, now = HEADER_STRUCT.unpack(raw)
        _check(size <= len(data) - stream.tell(), 'Truncated record')
        payload = stream.read(size)
        if kind in (0, 1, 4, 5, 7, 8, 10):
            _check(math.isfinite(now) and now >= previous, 'Replay observations are out of time order')
            previous = now
        yield kind, now, payload


def _parse(meta, data, *, version=VERSION):
    match = _Match(meta, version=version)
    for kind, now, payload in iter_records(data, version=version):
        match.record(kind, now, payload)
    return match.arena, match.result(hashlib.sha256(data).hexdigest())


def read_capture(path):
    """Read bounded local replay members without extracting or unpickling."""
    with zipfile.ZipFile(path) as archive:
        _check(sum(info.filename == DATA_MEMBER for info in archive.infolist()) == 1 and
               sum(info.filename == 'meta.json' for info in archive.infolist()) == 1,
               'Expected unique root replay members')
        meta = _load_meta(archive, DEFAULT_MAX_BYTES, [])
        data = archive.read(_member(archive, DATA_MEMBER, DEFAULT_MAX_BYTES))
    return meta, data


def extract(paths, *, include_unsuffixed=False):
    """Extract only explicit input files. Reject duplicate captures of a match."""
    matches, arenas = [], set()
    for index, path in enumerate(paths, 1):
        try:
            meta, data = read_capture(path)
            version = meta.get('version') if include_unsuffixed else VERSION
            arena, result = _parse(meta, data, version=version)
            _check(arena not in arenas, 'Duplicate match in input list')
            arenas.add(arena)
            matches.append(result)
        except (OSError, EOFError, zlib.error, zipfile.BadZipFile, RuntimeError) as exc:
            raise ReplayError(f'Input {index} could not be read') from exc
        except ReplayError as exc:
            raise ReplayError(f'Input {index}: {exc}') from exc
    _check(matches, 'At least one replay is required')
    return {'schema': 1, 'matches': sorted(matches, key=lambda item: item['id'])}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Extract private driving demonstrations from explicit Blitz replays.')
    parser.add_argument('--inputs', required=True, type=Path, help='JSON array of explicit replay paths')
    parser.add_argument('--output', required=True, type=Path, help='Private trajectory dataset')
    parser.add_argument('--include-unsuffixed', action='store_true',
                        help='also accept 11.22.0 Encounter streams with matching metadata and replay headers')
    args = parser.parse_args(argv)
    try:
        paths = json.loads(args.inputs.read_text(encoding='utf-8'))
        _check(isinstance(paths, list) and all(isinstance(p, str) and p for p in paths),
               'Inputs must be a JSON array of replay paths')
        paths = [args.inputs.parent / Path(p).expanduser() for p in paths]
        _check(args.output.resolve() not in {Path(p).resolve() for p in [args.inputs, *paths]},
               'Output must be separate from inputs')
        result = extract(paths, include_unsuffixed=args.include_unsuffixed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent, delete=False)
        try:
            with tmp:
                json.dump(result, tmp, separators=(',', ':'), allow_nan=False)
            os.replace(tmp.name, args.output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    except (ReplayError, ValueError) as exc:
        parser.exit(2, f'{exc}\n')
    except OSError:
        parser.exit(2, 'Could not read the input manifest or write the requested output.\n')
    print(f"Extracted {len(result['matches'])} anonymous replay groups.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
