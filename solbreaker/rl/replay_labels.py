"""Replay labels for analysis: aim point (throughout and at every trigger pull) and driving.

Decided 2 December 2026 (``docs/REPLAY_LABEL_QA.md``, "Decisions"): lead is left to RL, so a
replay's aim is labelled as a raw **aim point** instead of being forced into ``cell``/``lead``;
still steps are kept as ``stop``. Nothing here is used for training.

Per replay, ``runtime/replay-labels/<stem>.npz`` holds two tables.

``step_*`` (10 Hz over the recorder's own pose span, from its first to its last pose):

* ``t``           recording time (s)
* ``view``        kind 23 view mode: 0 sniper, 1 arcade (confirmed by playback), -1 unknown. The
                  mode is the low bit; 33 of about 20,800 records (12 of 535 replays) also set
                  bit 31, in short mid-battle runs, meaning not yet checked in playback
* ``view_flag``   that bit 31 is set on the current kind 23 record
* ``drive``       ``DRIVE_FLAGS`` index from hull motion over the step, ``stop`` (0) kept; -1 if
                  the pose is stale (> 0.25 s). Forward/backward from the along-hull speed
                  (> 0.5 m/s); left/right from the yaw rate (> 0.05 rad/s, yaw decreasing =
                  left, the engine's convention; inverted when reversing, as the keys are).
* ``aim_ok``      a camera record (0x27) within 0.1 s gives the aim point
* ``aim_yaw``     azimuth of own position -> aim point, relative to the hull yaw (rad, [-pi, pi))
* ``aim_pitch``   elevation of the aim point seen from the own position (rad)
* ``aim_range``   horizontal distance to the aim point (m), and ``aim_range_bin`` (16
                  log-uniform bins, 5 m to 1 km)
* ``turret_yaw``, ``gun_pitch``  the camera record's turret yaw and gun pitch relative to the hull
* ``enemy``       roster index (into ``meta['roster']``) of the enemy whose hull centre is
                  nearest the aim point within ``ON_TARGET_M``, using poses no older than 0.5 s;
                  -1 if none
* ``enemy_offset``  aim point in that enemy's hull frame (forward, right, up; m)
* ``trigger``     an own shot (tracer) falls in this step

``shot_*`` (one row per own tracer, i.e. every trigger pull, on target or not): ``t``, ``view``
and the same aim features at the latest camera record at or before the shot. ``view_before`` is
the view 0.3 s earlier: players leave sniper view right after firing, and the switch is often
recorded just before the tracer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .replay_decode import OUT as TABLES, load
from .replay_qa import VIEW_KIND, _at, _index, _series, _tables

OUT = Path('runtime/replay-labels')
STEP = .1
ON_TARGET_M = 6.
POSE_FRESH = .25
ENEMY_FRESH = .5
RANGE_BINS = np.geomspace(5., 1000., 17)
VIEW_FLAG = 1 << 31
VIEW_MODE_MASK = VIEW_FLAG - 1
MOVE_SPEED = .5          # m/s along the hull
TURN_RATE = .05          # rad/s


def drive_class(along, yaw_rate):
    """Hull motion -> ``DRIVE_FLAGS`` index (0 stop, 1 F, 2 B, 3 L, 4 R, 5 FL, 6 FR, 7 BL, 8 BR)."""
    fwd, back = along > MOVE_SPEED, along < -MOVE_SPEED
    left, right = yaw_rate < -TURN_RATE, yaw_rate > TURN_RATE
    if back:
        # Reversing inverts the steering: BL turns the hull to the right (yaw increasing).
        return 7 if right else 8 if left else 2
    if fwd:
        return 5 if left else 6 if right else 1
    return 3 if left else 4 if right else 0


def aim_features(own, yaw, aim):
    """Own position (x, y, z), hull yaw, aim point -> (yaw rel hull, pitch, horizontal range)."""
    d = np.asarray(aim, float) - np.asarray(own, float)
    horizontal = math.hypot(d[0], d[2])
    azimuth = math.atan2(d[0], d[2])
    return math.remainder(azimuth - yaw, math.tau), math.atan2(d[1], max(horizontal, 1e-6)), horizontal


def hull_frame(enemy_pos, enemy_yaw, point):
    """``point`` in an enemy's hull frame: (forward, right, up) metres."""
    d = np.asarray(point, float) - np.asarray(enemy_pos, float)
    forward = np.array((math.sin(enemy_yaw), 0., math.cos(enemy_yaw)))
    right = np.array((math.cos(enemy_yaw), 0., -math.sin(enemy_yaw)))
    return float(d @ forward), float(d @ right), float(d[1])


def replay_labels(a):
    meta = a['meta']
    vehicle = meta['vehicle']
    own = np.flatnonzero(a['pose_entity'] == vehicle)
    if len(own) < 20 or not len(a['cam_t']):
        return None
    pt, pv = a['pose_t'][own], a['pose_v'][own]
    cam_t, cam = a['cam_t'], a['cam']
    vt, vv = _series(a, VIEW_KIND, '<I')
    roster = meta['roster']
    slot = {r['entity']: i for i, r in enumerate(roster)}
    my_team = meta['recorder_team']
    enemies = {}
    for r in roster:
        if r['team'] != my_team:
            sel = np.flatnonzero(a['pose_entity'] == r['entity'])
            if len(sel):
                enemies[r['entity']] = (a['pose_t'][sel], a['pose_v'][sel])
    shots = np.sort(a['tracer_t'][a['tracer_shooter'] == vehicle])

    def aim_at(t, k):
        i = max(np.searchsorted(pt, t, side='right') - 1, 0)
        position, yaw = pv[i, :3], float(pv[i, 6])
        point = cam[k, 2:5]
        ay, ap, rng = aim_features(position, yaw, point)
        best, dist, offset = -1, ON_TARGET_M, (np.nan, np.nan, np.nan)
        for e, (et, ev) in enemies.items():
            q = np.searchsorted(et, t, side='right') - 1
            if q < 0 or t - et[q] > ENEMY_FRESH:
                continue
            dd = float(np.linalg.norm(ev[q, :3] - point))
            if dd < dist:
                best, dist, offset = slot[e], dd, hull_frame(ev[q, :3], float(ev[q, 6]), point)
        return (ay, ap, rng, float(cam[k, 5]), float(cam[k, 6]), best, offset)

    def view_raw(t):
        v = _at(vt, vv, t, None)
        return None if v is None else int(v)

    def view_at(t):
        v = view_raw(t)
        return -1 if v is None or v & VIEW_MODE_MASK > 1 else v & 1

    steps = np.arange(float(pt[0]), float(pt[-1]), STEP)
    n = len(steps)
    out = {k: np.full(n, -1, np.int16) for k in ('view', 'drive', 'enemy', 'aim_range_bin')}
    out.update({k: np.full(n, np.nan, np.float32) for k in ('aim_yaw', 'aim_pitch', 'aim_range', 'turret_yaw',
                                                             'gun_pitch')})
    out['enemy_offset'] = np.full((n, 3), np.nan, np.float32)
    out['aim_ok'] = np.zeros(n, bool)
    out['view_flag'] = np.zeros(n, bool)
    out['trigger'] = np.zeros(n, bool)
    hits = np.searchsorted(steps, shots, side='right') - 1
    out['trigger'][hits[(hits >= 0) & (hits < n)]] = True
    for s, t in enumerate(steps):
        out['view'][s] = view_at(t)
        out['view_flag'][s] = (view_raw(t) or 0) >= VIEW_FLAG
        i = np.searchsorted(pt, t, side='right') - 1
        j = np.searchsorted(pt, t + STEP, side='right') - 1
        if i >= 0 and t - pt[i] < POSE_FRESH and j > i and pt[j] - pt[i] > 0:
            dt = float(pt[j] - pt[i])
            d = pv[j, :3] - pv[i, :3]
            yaw = float(pv[i, 6])
            along = (d[0] * math.sin(yaw) + d[2] * math.cos(yaw)) / dt
            rate = math.remainder(float(pv[j, 6]) - yaw, math.tau) / dt
            out['drive'][s] = drive_class(along, rate)
        k = np.searchsorted(cam_t, t, side='right') - 1
        if k < 0 or t - cam_t[k] > STEP:
            continue
        ay, ap, rng, ty, gp, enemy, offset = aim_at(t, k)
        out['aim_ok'][s] = True
        out['aim_yaw'][s], out['aim_pitch'][s], out['aim_range'][s] = ay, ap, rng
        out['aim_range_bin'][s] = int(np.clip(np.searchsorted(RANGE_BINS, rng) - 1, 0, len(RANGE_BINS) - 2))
        out['turret_yaw'][s], out['gun_pitch'][s] = ty, gp
        out['enemy'][s] = enemy
        out['enemy_offset'][s] = offset
    arrays = {'step_' + k: v for k, v in out.items()}
    arrays['step_t'] = steps.astype(np.float32)
    rows = []
    for t in shots:
        k = np.searchsorted(cam_t, t, side='right') - 1
        if k < 0:
            continue
        rows.append((float(t), view_at(t), *aim_at(float(t), k), view_at(float(t) - .3)))
    arrays['shot_t'] = np.array([r[0] for r in rows], np.float32)
    arrays['shot_view'] = np.array([r[1] for r in rows], np.int16)
    for i, name in enumerate(('aim_yaw', 'aim_pitch', 'aim_range', 'turret_yaw', 'gun_pitch')):
        arrays['shot_' + name] = np.array([r[2 + i] for r in rows], np.float32)
    arrays['shot_enemy'] = np.array([r[7] for r in rows], np.int16)
    arrays['shot_enemy_offset'] = np.array([r[8] for r in rows], np.float32).reshape(-1, 3)
    arrays['shot_view_before'] = np.array([r[9] for r in rows], np.int16)
    arrays['shot_camera_age'] = np.array([float(t) - float(cam_t[np.searchsorted(cam_t, t, side='right') - 1])
                                          for t in arrays['shot_t']], np.float32)
    return arrays


def summarize(all_arrays):
    drive = np.concatenate([a['step_drive'] for a in all_arrays])
    known = drive[drive >= 0]
    aim_ok = np.concatenate([a['step_aim_ok'] for a in all_arrays])
    enemy = np.concatenate([a['step_enemy'] for a in all_arrays])
    shots_enemy = np.concatenate([a['shot_enemy'] for a in all_arrays])
    shot_view = np.concatenate([a['shot_view_before'] for a in all_arrays])
    offsets = np.concatenate([a['shot_enemy_offset'] for a in all_arrays])
    on = offsets[~np.isnan(offsets[:, 0])]
    return dict(replays=len(all_arrays), steps=int(len(drive)),
                drive_known=round(float(len(known) / max(len(drive), 1)), 4),
                drive_classes={int(k): round(float((known == k).mean()), 4) for k in range(9)},
                aim_ok=round(float(aim_ok.mean()), 4), aim_on_enemy=round(float((enemy >= 0)[aim_ok].mean()), 4),
                shots=int(len(shots_enemy)), shots_on_enemy=round(float((shots_enemy >= 0).mean()), 4),
                shots_in_sniper_0_3s_before=round(float((shot_view == 0).mean()), 4),
                view_flag_steps=int(sum(a['step_view_flag'].sum() for a in all_arrays)),
                shot_offset_median_m=[round(float(x), 2) for x in np.median(on, 0)] if len(on) else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--limit', type=int)
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    done = []
    for n, (row, path) in enumerate(_tables(_index())):
        if args.limit and n >= args.limit:
            break
        arrays = replay_labels(load(path))
        if arrays is None:
            continue
        np.savez_compressed(OUT / path.name, **arrays)
        done.append(arrays)
    summary = summarize(done)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
