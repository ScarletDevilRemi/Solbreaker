"""Decode Blitz replays into per-battle tables (read only; nothing is written next to a replay).

One compressed ``.npz`` per replay under ``runtime/replay-tables/`` plus ``index.json``.
Tables (record layouts: ``replay_records`` module docstring):

* ``pose_*``     every 0x0A record: entity, t, (x, y, z, f3..f8) floats, flag byte. f6 is the
                 hull yaw (index 3 of the six trailing floats in ``replay_records``).
* ``cam_*``      the recorder's 0x27 records: t and 7 floats (camera yaw deg, camera pitch deg,
                 aim point xyz, turret yaw and gun pitch relative to the hull).
* ``tracer_*``   Avatar method 29 ``<IIB7f>``: shooter, shot id, effect, origin, velocity, gravity.
* ``prop_*``     kind 7 property updates: t, entity, property index, payload (offset/length
                 into ``prop_blob``). Vehicle property 2 is the packed gun angle (u16).
* ``method_*``   kind 8 entity method calls: t, entity, method index, args (``method_blob``).
* ``create_*``   kind 5 entity creates of vehicles: t, entity, compact descriptor (u16).
* ``misc_*``     every other record kind with a payload of at most 64 bytes: t, kind, payload.
* ``roster``     (in ``meta``) Avatar method 48 at battle start: one protobuf entry per player
                 with vehicle entity id, compact descriptor, nickname and team; nation, type
                 and vehicle id decoded from the descriptor (low byte nation << 4 | type, high
                 byte vehicle id).
* ``meta``       JSON: meta.json, client version, Avatar and recorder vehicle ids, recorder
                 team, record counts per kind, duration.

Usage::

    python -m solbreaker.rl.replay_decode ~/Downloads/'training replays' --workers 2
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

from .replay_records import (CAMERA, KIND_CAMERA, KIND_METHOD, KIND_POSITION, KIND_PROPERTY, METHOD,
                             POSITION, TRACER, read_replay)

OUT = Path('runtime/replay-tables')
KIND_CREATE = 0x05
AVATAR_ROSTER = 48
AVATAR_TRACER = 29
NATIONS = ('ussr', 'germany', 'usa', 'china', 'france', 'uk', 'japan', 'other', 'european')
MISC_MAX = 64
VERSION = 1


def _varint(data, pos):
    value = shift = 0
    while True:
        b = data[pos]
        pos += 1
        value |= (b & 0x7f) << shift
        shift += 7
        if not b & 0x80:
            return value, pos


def protobuf_fields(data):
    """Flat list of (field, wire type, value) of one protobuf message (bytes for wire type 2)."""
    out, pos = [], 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire == 2:
            size, pos = _varint(data, pos)
            value = bytes(data[pos:pos + size])
            pos += size
        elif wire == 5:
            value = data[pos:pos + 4]
            pos += 4
        elif wire == 1:
            value = data[pos:pos + 8]
            pos += 8
        else:
            raise ValueError(f'wire type {wire}')
        out.append((field, wire, value))
    return out


def descriptor(compact):
    """Compact u16 descriptor -> (nation, type id, vehicle id)."""
    low, high = compact & 0xff, compact >> 8
    nation = low >> 4
    return (NATIONS[nation] if nation < len(NATIONS) else str(nation)), low & 0xf, high


def parse_roster(args):
    """Avatar method 48 args -> [{entity, nickname, team, compact, nation, type, vehicle_id}]."""
    # Args: a flag byte, a blob length (0xff + 3 bytes, or 1 byte), then the protobuf. Its outer
    # field 1 (tag 0x0a) holds one field-1 entry per player.
    start = args.find(b'\n')
    if start < 0:
        return []
    size, pos = _varint(args, start + 1)
    body = args[start:pos + size]
    rows = []
    for field, wire, outer in protobuf_fields(body):
        if field != 1 or wire != 2:
            continue
        for f, w, entry in protobuf_fields(outer):
            if f != 1 or w != 2:
                continue
            row = {}
            for k, kw, v in protobuf_fields(entry):
                if k == 1 and kw == 0:
                    row['entity'] = v
                elif k == 2 and kw == 2 and len(v) >= 2:
                    row['compact'] = struct.unpack_from('<H', v)[0]
                elif k == 3 and kw == 2:
                    row['nickname'] = v.decode('utf-8', 'replace')
                elif k == 4 and kw == 0:
                    row['team'] = v
            if 'entity' in row and 'compact' in row:
                row['nation'], row['type'], row['vehicle_id'] = descriptor(row['compact'])
                rows.append(row)
    return rows


def _create_descriptor(payload):
    """Kind 5 vehicle create: (nickname, compact) from its property stream, else None."""
    i = payload.find(b'\x05', 38)
    while 0 <= i < len(payload) - 2:
        n = payload[i + 1]
        end = i + 2 + n
        if 2 <= n <= 40 and end + 3 <= len(payload) and payload[end] == 0x0f:
            try:
                nick = payload[i + 2:end].decode('utf-8')
            except UnicodeDecodeError:
                nick = None
            if nick and nick.isprintable():
                return nick, struct.unpack_from('<H', payload, end + 1)[0]
        i = payload.find(b'\x05', i + 1)
    return None


def _blob_table(rows):
    """[(t, a, b, payload)] -> t, a, b, offset, length arrays and a uint8 blob."""
    blob = bytearray()
    offsets, lengths = [], []
    for _, _, _, payload in rows:
        offsets.append(len(blob))
        lengths.append(len(payload))
        blob += payload
    t = np.array([r[0] for r in rows], np.float32)
    a = np.array([r[1] for r in rows], np.int64)
    b = np.array([r[2] for r in rows], np.int32)
    return t, a, b, np.array(offsets, np.int64), np.array(lengths, np.int32), np.frombuffer(bytes(blob), np.uint8)


def decode(path):
    """One replay -> (arrays dict, summary dict)."""
    replay = read_replay(path)
    counts = Counter(kind for kind, _, _ in replay.records)
    poses, cams, tracers, props, methods, creates, misc = [], [], [], [], [], [], []
    roster = []
    for kind, t, payload in replay.records:
        if kind == KIND_POSITION and len(payload) == POSITION.size:
            entity, _, _, *floats, flag = POSITION.unpack(payload)
            poses.append((t, entity, floats, flag))
        elif kind == KIND_CAMERA and len(payload) == CAMERA.size:
            cams.append((t, CAMERA.unpack(payload)))
        elif kind == KIND_PROPERTY and len(payload) >= 12:
            entity, prop, size = struct.unpack_from('<III', payload)
            props.append((t, entity, prop, payload[12:12 + size]))
        elif kind == KIND_METHOD and len(payload) >= METHOD.size:
            entity, method, size = METHOD.unpack_from(payload)
            args = payload[12:12 + size]
            methods.append((t, entity, method, args))
            if entity == replay.avatar and method == AVATAR_TRACER and len(args) == TRACER.size:
                tracers.append((t, *TRACER.unpack(args)))
            elif entity == replay.avatar and method == AVATAR_ROSTER and not roster and len(args) > 200:
                try:
                    roster = parse_roster(args)
                except (ValueError, IndexError, struct.error):
                    roster = []
        elif kind == KIND_CREATE and len(payload) > 60:
            found = _create_descriptor(payload)
            if found is not None:
                creates.append((t, struct.unpack_from('<I', payload)[0], found[1], found[0]))
        elif len(payload) <= MISC_MAX and kind not in (KIND_PROPERTY, KIND_METHOD, KIND_POSITION, KIND_CAMERA):
            misc.append((t, kind, 0, payload))
    arrays = {}
    arrays['pose_t'] = np.array([p[0] for p in poses], np.float32)
    arrays['pose_entity'] = np.array([p[1] for p in poses], np.int64)
    arrays['pose_v'] = np.array([p[2] for p in poses], np.float32).reshape(-1, 9)
    arrays['pose_flag'] = np.array([p[3] for p in poses], np.uint8)
    arrays['cam_t'] = np.array([c[0] for c in cams], np.float32)
    arrays['cam'] = np.array([c[1] for c in cams], np.float32).reshape(-1, 7)
    arrays['tracer_t'] = np.array([r[0] for r in tracers], np.float32)
    arrays['tracer_shooter'] = np.array([r[1] for r in tracers], np.int64)
    arrays['tracer_shot'] = np.array([r[2] for r in tracers], np.int64)
    arrays['tracer_effect'] = np.array([r[3] for r in tracers], np.uint8)
    arrays['tracer_v'] = np.array([r[4:] for r in tracers], np.float32).reshape(-1, 7)
    for name, rows in (('prop', props), ('method', methods), ('misc', misc)):
        t, a, b, off, length, blob = _blob_table(rows)
        arrays[f'{name}_t'], arrays[f'{name}_entity' if name != 'misc' else 'misc_kind'] = t, a
        if name != 'misc':
            arrays[f'{name}_id'] = b
        arrays[f'{name}_offset'], arrays[f'{name}_len'], arrays[f'{name}_blob'] = off, length, blob
    arrays['create_t'] = np.array([c[0] for c in creates], np.float32)
    arrays['create_entity'] = np.array([c[1] for c in creates], np.int64)
    arrays['create_compact'] = np.array([c[2] for c in creates], np.int32)
    nick_of = {c[1]: c[3] for c in creates}
    own = next((r for r in roster if r['entity'] == replay.vehicle), None)
    meta = dict(format=VERSION, file=Path(path).name, meta=replay.meta, version=replay.version,
                avatar=replay.avatar, vehicle=replay.vehicle, recorder_team=own['team'] if own else None,
                roster=roster, create_nicknames={str(k): v for k, v in nick_of.items()},
                counts={str(k): v for k, v in sorted(counts.items())},
                duration=float(max((t for _, t, _ in replay.records), default=0.)))
    arrays['meta'] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    summary = dict(file=meta['file'], map=replay.meta.get('mapName'), version=replay.version,
                   client_version=replay.meta.get('version'), battle_duration=replay.meta.get('battleDuration'),
                   duration=meta['duration'], vehicle=replay.meta.get('playerVehicleName'),
                   avatar=replay.avatar, recorder=replay.vehicle, recorder_team=meta['recorder_team'],
                   roster=len(roster), poses=len(poses), cameras=len(cams), tracers=len(tracers),
                   own_shots=sum(1 for r in tracers if r[1] == replay.vehicle), props=len(props),
                   methods=len(methods), creates=len(creates), misc=len(misc), records=len(replay.records))
    return arrays, summary


def load(path):
    """Read a decoded table; ``meta`` is returned parsed."""
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays['meta'] = json.loads(bytes(arrays['meta']).decode())
    return arrays


def blob(arrays, name, i):
    o, n = int(arrays[f'{name}_offset'][i]), int(arrays[f'{name}_len'][i])
    return arrays[f'{name}_blob'][o:o + n].tobytes()


def _work(path, out_dir):
    started = time.perf_counter()
    target = Path(out_dir) / (Path(path).stem + '.npz')
    try:
        arrays, summary = decode(path)
        tmp = target.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(target)
    except Exception as error:                                   # recorded in the index, run continues
        return dict(file=Path(path).name, error=repr(error))
    summary['seconds'] = round(time.perf_counter() - started, 2)
    return summary


THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _shard(files, out, part):
    """Decode ``files`` one after another in this process; write ``index.part<k>.json``."""
    rows = {}
    path = out / f'index.part{part}.json'
    for n, f in enumerate(files, 1):
        row = _work(str(f), str(out))
        rows[row['file']] = row
        if n % 10 == 0 or n == len(files):
            path.write_text(json.dumps(rows))
    path.write_text(json.dumps(rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', help='directory of .wotbreplay files (read only)')
    p.add_argument('--output', default=str(OUT))
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--shard', type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not 1 <= args.workers <= 2:
        raise SystemExit('--workers must be 1 or 2 (CPU share left for the other jobs)')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    files = sorted(Path(args.source).expanduser().glob('*.wotbreplay'))
    todo = [f for f in files if not (out / (f.stem + '.npz')).exists() or f.name not in index
            or 'error' in index.get(f.name, {})]
    if args.shard is not None:
        _shard(todo[args.shard::args.workers], out, args.shard)
        return
    print(json.dumps(dict(replays=len(files), todo=len(todo))), flush=True)
    # Plain subprocesses (one per shard, niced, single-threaded): no multiprocessing locks,
    # whose POSIX semaphores can run out while other job pools hold them.
    env = dict(os.environ, **{k: '1' for k in THREADS})
    procs = [subprocess.Popen([sys.executable, '-m', 'solbreaker.rl.replay_decode', str(args.source),
                               '--output', str(out), '--workers', str(args.workers), '--shard', str(k)],
                              env=env, preexec_fn=lambda: os.nice(10))
             for k in range(args.workers)]
    codes = [proc.wait() for proc in procs]
    for k in range(args.workers):
        part = out / f'index.part{k}.json'
        if part.exists():
            index.update(json.loads(part.read_text()))
            part.unlink()
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
    errors = [r for r in index.values() if 'error' in r]
    print(json.dumps(dict(decoded=len(index) - len(errors), errors=len(errors), exit_codes=codes)), flush=True)


if __name__ == '__main__':
    main()
