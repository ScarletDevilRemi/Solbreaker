"""Checks on decoded replay tables (``replay_decode``): map alignment, record search, label coverage.

Analysis only: nothing here fits a model to replay data. Outputs JSON under
``runtime/replay-tables/qa/``; the findings are written up in ``docs/REPLAY_LABEL_QA.md``.

* ``alignment``  per map: replay 0x0A positions against our map (terrain heightmap, playable
                 bounds, team spawn points), under the identity transform and the three axis
                 mirrors, one map at a time (terrain only, no arena build).
* ``records``    record kinds and Avatar/vehicle property and method signatures, and the
                 candidates for view mode (sniper/arcade), shell selection and consumable use,
                 correlated with the recorder's own shots.
* ``labels``     per action head: how often a label can be derived from the recorder's data at
                 10 Hz, and accuracy evidence, split by view mode.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import struct

import numpy as np

from .replay_decode import OUT, blob, load

QA = OUT / 'qa'
AVATAR_SHELL = 7            # Avatar method 7 <BI>: (setting, shell compact id) = shell selected
AVATAR_AMMO = 17            # Avatar method 17 <BIHBhh>: kind 10 ammo row, 11 equipment slot, 13 provision
VIEW_KIND = 23              # misc record kind 23 (u32 0/1): candidate view mode, 0 = sniper
ZOOM_KIND = 31              # misc record kind 31 (f32): candidate camera zoom / distance


def _tables(index, map_key=None):
    for name, row in sorted(index.items()):
        if 'error' in row or (map_key and row['map'] != map_key):
            continue
        yield row, OUT / (Path(name).stem + '.npz')


def _index():
    return json.loads((OUT / 'index.json').read_text())


def _series(arrays, kind, fmt):
    sel = np.flatnonzero(arrays['misc_kind'] == kind)
    t = arrays['misc_t'][sel]
    values = [struct.unpack(fmt, blob(arrays, 'misc', i))[0] if arrays['misc_len'][i] == struct.calcsize(fmt) else None
              for i in sel]
    keep = [i for i, v in enumerate(values) if v is not None]
    return t[keep], np.array([values[i] for i in keep])


def _at(times, values, t, default=None):
    i = np.searchsorted(times, t, side='right') - 1
    return values[i] if i >= 0 else default


# -- alignment -----------------------------------------------------------------
def alignment(game, maps=None, per_map=60000, seed=0):
    from ..map_catalog import load_map_spec
    from ..terrain import MapTerrain
    index = _index()
    rng = np.random.default_rng(seed)
    keys = sorted({r['map'] for r in index.values() if 'map' in r})
    results = {}
    for key in keys if not maps else maps:
        try:
            spec = load_map_spec(Path(game), key)
            terrain = MapTerrain(Path(game), spec)
        except Exception as error:
            results[key] = dict(error=repr(error))
            continue
        xs, ys, zs, spawn_rows = [], [], [], []
        replays = 0
        for row, path in _tables(index, key):
            a = load(path)
            replays += 1
            v = a['pose_v']
            # Vehicles only (the roster); other entities with 0x0A records are not tanks.
            tanks = np.flatnonzero(np.isin(a['pose_entity'], [r['entity'] for r in a['meta']['roster']]))
            take = rng.choice(tanks, size=min(len(tanks), per_map // 10), replace=False) if len(tanks) else []
            xs += v[take, 0].tolist()
            ys += v[take, 1].tolist()
            zs += v[take, 2].tolist()
            # Spawn: each roster vehicle's first pose in the first 3 s of records.
            teams = {r['entity']: r['team'] for r in a['meta']['roster']}
            for entity, team in teams.items():
                sel = np.flatnonzero(a['pose_entity'] == entity)
                if len(sel) and a['pose_t'][sel[0]] < 3.:
                    spawn_rows.append((team, float(v[sel[0], 0]), float(v[sel[0], 2])))
        if not xs:
            results[key] = dict(replays=replays, error='no positions')
            continue
        x, y, z = map(np.asarray, (xs, ys, zs))
        min_x, min_z, max_x, max_z = spec.bounds
        variants = {}
        for name, (sx, sz) in dict(identity=(1, 1), mirror_x=(-1, 1), mirror_z=(1, -1), rotate_180=(-1, -1)).items():
            px, pz = sx * x, sz * z
            inside = (px >= min_x) & (px <= max_x) & (pz >= min_z) & (pz <= max_z)
            dy = np.array([yy - terrain.height(a_, b_) for a_, b_, yy in zip(px, pz, y)])
            variants[name] = dict(inside_bounds=round(float(inside.mean()), 4),
                                  dy_median=round(float(np.median(dy)), 3),
                                  abs_dy_p50=round(float(np.percentile(np.abs(dy), 50)), 3),
                                  abs_dy_p90=round(float(np.percentile(np.abs(dy), 90)), 3),
                                  within_1m=round(float((np.abs(dy) < 1.).mean()), 4))
        spawn = {}
        ours = [np.asarray(s) for s in spec.team_spawns]
        for team in (1, 2):
            pts = np.array([(px, pz) for t, px, pz in spawn_rows if t == team])
            if not len(pts):
                continue
            d_same = [float(np.min(np.linalg.norm(ours[team - 1] - p, axis=1))) for p in pts]
            d_other = [float(np.min(np.linalg.norm(ours[2 - team] - p, axis=1))) for p in pts]
            spawn[f'team{team}'] = dict(n=len(pts), nearest_own_team_spawn_m_median=round(float(np.median(d_same)), 1),
                                        nearest_other_team_spawn_m_median=round(float(np.median(d_other)), 1))
        best = min(variants, key=lambda k: variants[k]['abs_dy_p50'])
        identity = variants['identity']
        verdict = ('identity' if best == 'identity' and identity['inside_bounds'] > .99 and identity['abs_dy_p50'] < .5
                   else f'check ({best} best)')
        results[key] = dict(replays=replays, samples=len(x), bounds=spec.bounds, verdict=verdict,
                            variants=variants, spawns=spawn)
        print(json.dumps({key: dict(verdict=verdict, identity=identity, spawns=spawn)}), flush=True)
        del terrain
    return results


# -- record search ---------------------------------------------------------------
def records(limit=None):
    index = _index()
    kinds = Counter()
    misc_sizes = defaultdict(Counter)
    avatar_props, vehicle_props, avatar_methods, vehicle_methods = Counter(), Counter(), Counter(), Counter()
    shots = Counter()                    # own shots by candidate view state
    time_in_view = Counter()
    zoom_at_shot = Counter()
    camera_pitch = defaultdict(list)
    shell_events = Counter()
    shell_switch_then_effect = Counter()
    ammo_kinds = Counter()
    equipment_states = Counter()
    consumable_activations = 0
    replays_with_view = 0
    n = 0
    for row, path in _tables(index):
        if limit and n >= limit:
            break
        n += 1
        a = load(path)
        meta = a['meta']
        avatar, vehicle = meta['avatar'], meta['vehicle']
        for k, c in meta['counts'].items():
            kinds[int(k)] += c
        for kind, size in zip(a['misc_kind'], a['misc_len']):
            misc_sizes[int(kind)][int(size)] += 1
        for e, p, size in zip(a['prop_entity'], a['prop_id'], a['prop_len']):
            if e == avatar:
                avatar_props[(int(p), int(size))] += 1
            elif e == vehicle:
                vehicle_props[(int(p), int(size))] += 1
        shell_t, shell_ids = [], []
        for i, (e, m, size) in enumerate(zip(a['method_entity'], a['method_id'], a['method_len'])):
            if e == avatar:
                avatar_methods[(int(m), int(size))] += 1
                if m == AVATAR_SHELL and size == 5:
                    _, shell = struct.unpack('<BI', blob(a, 'method', i))
                    shell_t.append(float(a['method_t'][i]))
                    shell_ids.append(shell)
                    shell_events['select'] += 1
                elif m == AVATAR_AMMO and size == 12:
                    kind, compact, count, state, remaining, total = struct.unpack('<BIHBhh', blob(a, 'method', i))
                    ammo_kinds[kind] += 1
                    if kind == 11:
                        equipment_states[state] += 1
                        consumable_activations += state == 2
            elif e == vehicle:
                vehicle_methods[(int(m), int(size))] += 1
        # View mode candidate.
        vt, vv = _series(a, VIEW_KIND, '<I')
        zt, zv = _series(a, ZOOM_KIND, '<f')
        own = a['tracer_t'][a['tracer_shooter'] == vehicle]
        if len(vt):
            replays_with_view += 1
        for t in own:
            state = _at(vt, vv, t, 'none')
            shots[str(state)] += 1
            z = _at(zt, zv, t)
            zoom_at_shot[(str(state), None if z is None else round(float(z), 1))] += 1
        cam_t, cam = a['cam_t'], a['cam']
        for i in range(0, len(cam_t), 6):                 # 10 Hz
            state = str(_at(vt, vv, cam_t[i], 'none'))
            time_in_view[state] += 1
            if len(camera_pitch[state]) < 200000:
                camera_pitch[state].append(float(cam[i, 1]))
        # Shell selection vs the effect byte of the next own tracer.
        effects = a['tracer_effect'][a['tracer_shooter'] == vehicle]
        if shell_t and len(own):
            for t, shell in zip(shell_t, shell_ids):
                j = np.searchsorted(own, t)
                if j < len(own):
                    shell_switch_then_effect[(shell & 0xffff, int(effects[j]))] += 1
    pitch = {k: dict(n=len(v), median=round(float(np.median(v)), 2), p10=round(float(np.percentile(v, 10)), 2),
                     p90=round(float(np.percentile(v, 90)), 2)) for k, v in camera_pitch.items() if v}
    # Effect byte -> distinct shells it follows (an effect identifies a shell if it maps to one).
    by_shell = defaultdict(set)
    for (shell, effect), c in shell_switch_then_effect.items():
        by_shell[shell].add(effect)
    return dict(replays=n, kinds=dict(sorted(kinds.items())),
                misc_sizes={k: dict(v.most_common(4)) for k, v in sorted(misc_sizes.items())},
                avatar_props=[[*k, c] for k, c in avatar_props.most_common(30)],
                vehicle_props=[[*k, c] for k, c in vehicle_props.most_common(30)],
                avatar_methods=[[*k, c] for k, c in avatar_methods.most_common(60)],
                vehicle_methods=[[*k, c] for k, c in vehicle_methods.most_common(30)],
                view_candidate=dict(kind=VIEW_KIND, replays_with_records=replays_with_view,
                                    own_shots_by_state=dict(shots), time_by_state_10hz=dict(time_in_view),
                                    camera_pitch_deg_by_state=pitch),
                zoom_at_shot=[[*k, c] for k, c in zoom_at_shot.most_common(20)],
                shell=dict(select_events=shell_events['select'],
                           shells_with_single_next_effect=sum(1 for s in by_shell.values() if len(s) == 1),
                           shells_seen=len(by_shell)),
                avatar17_kinds=dict(ammo_kinds), equipment_states=dict(equipment_states),
                consumable_activations=consumable_activations)


# -- label coverage ---------------------------------------------------------------
def labels(game=None, limit=None):
    """Per head: fraction of recorder 10 Hz decisions (alive, battle running) with a derivable label."""
    index = _index()
    total = Counter()
    by_view = defaultdict(Counter)
    aim_error = defaultdict(list)
    fire_gap = []
    drive_moves = Counter()
    n = 0
    for row, path in _tables(index):
        if limit and n >= limit:
            break
        n += 1
        a = load(path)
        meta = a['meta']
        vehicle = meta['vehicle']
        own_sel = np.flatnonzero(a['pose_entity'] == vehicle)
        if len(own_sel) < 20:
            continue
        pt, pv = a['pose_t'][own_sel], a['pose_v'][own_sel]
        cam_t, cam = a['cam_t'], a['cam']
        if not len(cam_t):
            continue
        vt, vv = _series(a, VIEW_KIND, '<I')
        teams = {r['entity']: r['team'] for r in meta['roster']}
        my_team = meta['recorder_team']
        enemies = [e for e, t in teams.items() if t != my_team]
        enemy_series = {}
        for e in enemies:
            sel = np.flatnonzero(a['pose_entity'] == e)
            if len(sel):
                enemy_series[e] = (a['pose_t'][sel], a['pose_v'][sel])
        own_shots = a['tracer_t'][a['tracer_shooter'] == vehicle]
        start, end = float(pt[0]), float(pt[-1])
        steps = np.arange(start, end, .1)
        for t in steps:
            view = 'sniper' if _at(vt, vv, t, 1) == 0 else 'arcade'
            c = by_view[view]
            c['decisions'] += 1
            total['decisions'] += 1
            i = np.searchsorted(pt, t, side='right') - 1
            j = min(i + 1, len(pt) - 1)
            fresh = t - pt[i] < .25
            if fresh:
                c['drive'] += 1
            # Aim: latest 0x27 within 0.1 s.
            k = np.searchsorted(cam_t, t, side='right') - 1
            if k < 0 or t - cam_t[k] > .1:
                continue
            c['aim_point'] += 1
            aim = cam[k, 2:5]
            # Target: the nearest enemy (0x0A within 0.5 s) to the aim point within 6 m.
            best, dist = None, 6.
            for e, (et, ev) in enemy_series.items():
                q = np.searchsorted(et, t, side='right') - 1
                if q < 0 or t - et[q] > .5:
                    continue
                d = float(np.linalg.norm(ev[q, :3] - aim))
                if d < dist:
                    best, dist = e, d
            if best is not None:
                c['target'] += 1
                aim_error[view].append(dist)
            else:
                c['look'] += 1
        # Fire: own tracers; their time vs. the 10 Hz grid is exact up to the record clock.
        total['own_shots'] += len(own_shots)
        for s in own_shots:
            view = 'sniper' if _at(vt, vv, s, 1) == 0 else 'arcade'
            by_view[view]['fire_events'] += 1
        # Drive ambiguity: hull displacement over 0.1 s, forward/backward/turn from yaw change.
        if len(pt) > 2:
            d = np.diff(pv[:, :3], axis=0)
            dt = np.diff(pt)
            ok = (dt > 0) & (dt < .25)
            speed = np.linalg.norm(d[ok][:, [0, 2]], axis=1) / dt[ok]
            yaw = pv[:, 6]
            dyaw = np.angle(np.exp(1j * np.diff(yaw)))[ok] / dt[ok]
            heading = np.stack([np.sin(yaw[:-1]), np.cos(yaw[:-1])], 1)[ok]
            along = (d[ok][:, [0, 2]] * heading).sum(1) / dt[ok]
            moving = speed > .5
            turning = np.abs(dyaw) > .05
            drive_moves['samples'] += int(ok.sum())
            drive_moves['still'] += int((~moving & ~turning).sum())
            drive_moves['forward'] += int((moving & (along > 0)).sum())
            drive_moves['backward'] += int((moving & (along < 0)).sum())
            drive_moves['turn_only'] += int((~moving & turning).sum())
            drive_moves['coasting_ambiguous'] += int((moving & (np.abs(along) < .3 * speed)).sum())
    err = {k: dict(n=len(v), median_m=round(float(np.median(v)), 2), p90_m=round(float(np.percentile(v, 90)), 2))
           for k, v in aim_error.items() if v}
    return dict(replays=n, total=dict(total), by_view={k: dict(v) for k, v in by_view.items()},
                aim_to_target_distance=err, drive_motion=dict(drive_moves))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('alignment')
    a.add_argument('--game', required=True)
    a.add_argument('--maps', nargs='*')
    r = sub.add_parser('records')
    r.add_argument('--limit', type=int)
    l = sub.add_parser('labels')
    l.add_argument('--limit', type=int)
    args = p.parse_args(argv)
    QA.mkdir(parents=True, exist_ok=True)
    if args.command == 'alignment':
        out = alignment(args.game, args.maps)
    elif args.command == 'records':
        out = records(args.limit)
    else:
        out = labels(limit=args.limit)
    (QA / f'{args.command}.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, default=str)[:4000])


if __name__ == '__main__':
    main()
