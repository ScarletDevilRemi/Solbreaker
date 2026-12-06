"""Rebuild one recorded sniper-view moment headless and render our shading for it.

Used to compare the 48x48 shading with the client's own armour highlight on a replay
frame (docs/STAGE0_RESULTS.md, section 7.12). Read-only on the replay.

From the replay (``replay_records``): both hulls' positions and yaw/pitch/roll (0x0A),
the recorder's turret yaw, gun pitch and aim point (0x27), and the target's packed
turret/gun angles (Vehicle property 2 in record kind 0x07). Both vehicles are placed
at those poses in a headless arena on the same map, the shooter's gun is set to the
recorded angles, and ``RasterShader`` classifies the target at 48x48.

Outputs (PNG): the shading grid alone, and the grid projected into the client
screenshot through a pinhole camera at the gun looking at the recorded aim point. The
one free parameter, the camera's focal length, is fitted so that the projected
target silhouette has the same width as the client's red target outline.

    python -m solbreaker.rl.replay_scene --game G --replay R.wotbreplay --time 88.9 \\
        --shooter ussr/R120_T22SR --target china/Ch25_121_mod_1971B --target-entity 136610780 \\
        --map savanna --screenshot basic.jpg --out DIR
"""
from __future__ import annotations

import argparse
import bisect
from dataclasses import replace
import json
import math
from pathlib import Path
import struct

import numpy as np

from . import shading
from .arena_factory import build_arena, default_lineup
from .replay_records import KIND_PROPERTY, POSITION, read_replay
from .shading_raster import FINE, RasterShader, pixel_points

# Class colours (RGBA) for the rendered grid: penetrable plain-green, HE splash yellow,
# not penetrable red, occluded grey, miss transparent.
COLOURS = {0: (40, 200, 70, 150), 1: (240, 200, 30, 150), 2: (230, 30, 30, 150), 3: (110, 110, 110, 150),
           4: (0, 0, 0, 0)}


def _sample(series, t):
    times = [row[0] for row in series]
    i = bisect.bisect_right(times, t) - 1
    if i < 0:
        raise ValueError('no sample before that time')
    return series[i]


def _full_poses(replay, entity):
    """(t, x, y, z, yaw, pitch, roll) from the 0x0A records of one entity."""
    out = []
    for kind, t, payload in replay.records:
        if kind == 0x0A and len(payload) == POSITION.size:
            values = POSITION.unpack(payload)
            if values[0] == entity:
                out.append((t, *values[3:6], *values[9:12]))
    return out


def _gun_packed(replay, entity, t):
    """Latest Vehicle property 2 (packed turret yaw / gun pitch) of ``entity`` at ``t``."""
    best = None
    for kind, when, payload in replay.records:
        if when > t:
            break
        if kind == KIND_PROPERTY and len(payload) == 14:
            e, prop, size = struct.unpack_from('<III', payload)
            if e == entity and prop == 2 and size == 2:
                best = struct.unpack_from('<H', payload, 12)[0]
    return best


def _unpack_gun(gun, packed):
    yaw = (packed >> 6) * math.tau / 1024 - math.pi
    pitch = gun.PACKED_MIN + (packed & 63) * (gun.PACKED_MAX - gun.PACKED_MIN) / 63
    return yaw, pitch


def rebuild(game, replay_path, t, shooter, target, target_entity, map_key, seed=1):
    replay = read_replay(replay_path)
    own = _sample(_full_poses(replay, replay.vehicle), t)
    tgt = _sample(_full_poses(replay, target_entity), t)
    camera = _sample(replay.cameras, t)[1]
    lineup = dict(default_lineup(seed))
    lineup[(1, 0)] = tuple(shooter.split('/'))
    lineup[(2, 0)] = tuple(target.split('/'))
    match = build_arena(game, map_key, seed, lineup=lineup, policy_seats=sorted(lineup))
    arena, world = match.arena, match.arena.world
    A = arena.vehicles[match.seats[(1, 0)]]
    T = arena.vehicles[match.seats[(2, 0)]]
    # Park every other tank far away so it cannot occlude.
    for k, (seat, entity) in enumerate(sorted(match.seats.items())):
        if entity not in (A.entity_id, T.entity_id):
            v = arena.vehicles[entity]
            pose = replace(v.pose, position=(-2000. - 20 * k, -500., -2000.))
            world.relocate_training_body(entity, pose)
            v.pose = pose
    placed = {}
    for v, row in ((A, own), (T, tgt)):
        _, x, y, z, yaw, pitch, roll = row
        pose = replace(v.pose, position=(x, y, z), yaw=yaw, pitch=pitch, roll=roll)
        world.relocate_training_body(v.entity_id, pose)
        v.pose = pose
        placed[v.entity_id] = dict(position=(x, y, z), yaw=yaw, pitch=pitch, roll=roll)
    A.gun.yaw, A.gun.pitch = camera[5], camera[6]
    packed = _gun_packed(replay, target_entity, t)
    if packed is not None:
        T.gun.yaw, T.gun.pitch = _unpack_gun(T.gun, packed)
    aim = np.asarray(camera[2:5], float)
    return dict(match=match, arena=arena, shooter=A, target=T, aim=aim, camera=camera, poses=placed,
                target_gun=(T.gun.yaw, T.gun.pitch), replay=replay)


def shade(scene, shell_index=0, n=FINE):
    arena, A, T = scene['arena'], scene['shooter'], scene['target']
    shell = A.definition.weapon.shells[shell_index]
    original = type(arena).shell_for
    arena.shell_for = lambda v: shell if v is A else original(arena, v)
    try:
        grid = shading.grid_for(arena, A, T)
        classes = RasterShader(arena, adaptive=False).classify(A, T, grid, n)
    finally:
        del arena.shell_for
    return shell, grid, np.asarray(classes).reshape(n, n)


def props_on_line(scene, n=FINE):
    """Intact destructible props crossed by the gun's rays to the target's grid cells."""
    arena, A, T = scene['arena'], scene['shooter'], scene['target']
    world = arena.world
    grid = shading.grid_for(arena, A, T)
    origin = np.asarray(grid.origin, float)
    offsets = (np.arange(n) + .5) / n - .5
    ends = [np.asarray(grid.center) + np.asarray(grid.right) * (c * grid.width) - np.asarray(grid.up) * (r * grid.height)
            for r in offsets for c in offsets]
    keys = set()
    for end in ends:
        start = origin.copy()
        direction = (end - origin) / np.linalg.norm(end - origin)
        for _ in range(256):
            hit = world._visibility_rays([tuple(start)], [tuple(end)])[0]
            key = world.breakable_bodies.get(hit[0]) if hit[0] >= 0 and hit[2] < .999 else None
            if key is None:
                break
            keys.add(key)
            start = np.asarray(hit[3], float) + direction * 1e-3
    return sorted(keys)


def break_props(scene, keys):
    """Mark ``keys`` broken, as they would be after earlier shots or rams in the replay."""
    world = scene['arena'].world
    A, T = scene['shooter'], scene['target']
    d = np.asarray(T.pose.position) - np.asarray(A.pose.position)
    return [k for k in keys if world.destroy(k, (float(d[0]), float(d[2])))]


def grid_image(classes, scale=8, mirror=False):
    """The grid as the shooter sees it (``mirror`` when ``grid.right`` points screen-left)."""
    from PIL import Image
    if mirror:
        classes = classes[:, ::-1]
    n = classes.shape[0]
    rgba = np.zeros((n, n, 4), np.uint8)
    for c, colour in COLOURS.items():
        rgba[classes == c] = colour
    rgba[..., 3] = np.where(classes == 4, 0, 255)
    return Image.fromarray(rgba, 'RGBA').resize((n * scale, n * scale), Image.NEAREST)


def camera_frame(origin, aim):
    """Camera axes; the game world is left-handed (x right, y up, z forward at yaw 0)."""
    forward = aim - origin
    forward = forward / np.linalg.norm(forward)
    right = np.cross((0., 1., 0.), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return forward, right, up


def project(points, origin, frame, focal, size):
    forward, right, up = frame
    rel = np.asarray(points) - origin
    depth = rel @ forward
    w, h = size
    return np.stack([w / 2 + focal * (rel @ right) / depth, h / 2 - focal * (rel @ up) / depth], -1)


def outline_box(screenshot, region=None):
    """Bounding box of the client's saturated red target outline (and red tint)."""
    rgb = np.asarray(screenshot.convert('RGB')).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (r > 200) & (g < 60) & (b < 60)
    if region is not None:
        x0, y0, x1, y1 = region
        keep = np.zeros_like(mask)
        keep[y0:y1, x0:x1] = True
        mask &= keep
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def fit_camera(scene, grid, classes, screenshot, region):
    """Project our grid into the client frame.

    The camera sits at the gun and looks at the recorded aim point. Its focal length is
    fitted so the projected silhouette is as wide as the client's red outline; a small
    screen shift then centres it horizontally and puts its bottom edge on the outline's
    (the outline's top includes the cupola and other visual parts the armour model lacks).
    The shift is reported as the residual aim error in degrees.
    """
    arena, A = scene['arena'], scene['shooter']
    origin = np.asarray(arena.shot_ray(A)[0], float)
    frame = camera_frame(origin, scene['aim'])
    n = classes.shape[0]
    points = pixel_points(grid, n)                       # (row, col, 3) cell centres
    hit = classes != 4
    size = screenshot.size
    box = outline_box(screenshot, region)
    unit = project(points[hit], origin, frame, 1., size) - np.array(size) / 2
    span = unit[:, 0].max() - unit[:, 0].min()
    focal = (box[2] - box[0]) / (span * (1 + 1. / n))
    screen = project(points.reshape(-1, 3), origin, frame, focal, size).reshape(n, n, 2)
    hits = screen[hit]
    shift = np.array([(box[0] + box[2]) / 2 - (hits[:, 0].min() + hits[:, 0].max()) / 2,
                      box[3] - (box[2] - box[0] - np.ptp(hits[:, 0])) / 2 - hits[:, 1].max()])
    screen = screen + shift
    half = focal * np.array([grid.width, grid.height]) / n / grid.distance / 2
    hits = screen[hit]
    return screen, half, dict(
        focal_px=float(focal), horizontal_fov_deg=math.degrees(2 * math.atan(size[0] / 2 / focal)),
        outline_box=box, projected_box=[float(hits[:, 0].min()), float(hits[:, 1].min()),
                                        float(hits[:, 0].max()), float(hits[:, 1].max())],
        shift_px=shift.tolist(), shift_deg=[math.degrees(math.atan(v / focal)) for v in shift])


def overlay(screenshot, screen, half, classes):
    from PIL import Image, ImageDraw
    n = classes.shape[0]
    layer = Image.new('RGBA', screenshot.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for i in range(n):
        for j in range(n):
            c = int(classes[i, j])
            if c != 4:
                x, y = screen[i, j]
                draw.rectangle([x - half[0], y - half[1], x + half[0], y + half[1]], fill=COLOURS[c][:3] + (170,))
    return Image.alpha_composite(screenshot.convert('RGBA'), layer)


def classes_at(screen, half, classes, points):
    """Our class under each screen point (nearest projected cell; 'miss' if none covers it)."""
    flat, cls = screen.reshape(-1, 2), classes.ravel()
    out = []
    for x, y in points:
        d = np.abs(flat - (x, y))
        inside = np.nonzero((d[:, 0] <= half[0]) & (d[:, 1] <= half[1]))[0]
        if not len(inside):
            out.append('miss')
            continue
        k = inside[np.argmin(np.hypot(*d[inside].T))]
        out.append(shading.CLASS_NAMES[int(cls[k])])
    return out


def main(argv=None):
    from PIL import Image
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--game', required=True)
    p.add_argument('--replay', required=True)
    p.add_argument('--time', type=float, nargs='+', required=True, help='record time(s), seconds')
    p.add_argument('--shooter', required=True, help='nation/vehicle of the recorder')
    p.add_argument('--target', required=True, help='nation/vehicle of the target')
    p.add_argument('--target-entity', type=int, required=True)
    p.add_argument('--map', required=True)
    p.add_argument('--shell', type=int, default=0, help='index in the gun\'s shell list (HUD slot - 1)')
    p.add_argument('--screenshot', help='client frame to overlay (optional)')
    p.add_argument('--outline-region', type=int, nargs=4, help='x0 y0 x1 y1 to search for the red outline')
    p.add_argument('--reference-cells', help='reference.json with the client\'s supported green cells')
    p.add_argument('--break-props-on-line', action='store_true',
                   help='break every destructible prop between the gun and the target first '
                        '(the replay does not tell us which props were already broken)')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for t in args.time:
        scene = rebuild(args.game, args.replay, t, args.shooter, args.target, args.target_entity, args.map)
        try:
            crossing = props_on_line(scene)
            broken = break_props(scene, crossing) if args.break_props_on_line else []
            shell, grid, classes = shade(scene, args.shell)
            tag = f't{t:.2f}'
            arena, A, T = scene['arena'], scene['shooter'], scene['target']
            origin, direction = arena.shot_ray(A)
            screen_right = camera_frame(np.asarray(origin), scene['aim'])[1]
            grid_image(classes, mirror=float(np.dot(grid.right, screen_right)) < 0).save(out / f'shading-{tag}.png')
            aim_dir = scene['aim'] - np.asarray(origin)
            row = dict(time=t, shell=shell.kind, shell_penetration=getattr(shell, 'penetration', None),
                       range_m=float(np.linalg.norm(np.asarray(T.pose.position) - np.asarray(origin))),
                       gun_vs_aim_deg=math.degrees(math.acos(max(-1., min(1., float(
                           np.dot(direction, aim_dir) / np.linalg.norm(aim_dir)))))),
                       poses={str(k): v for k, v in scene['poses'].items()}, target_gun=scene['target_gun'],
                       props_on_line=len(crossing), props_broken=len(broken),
                       class_counts={shading.CLASS_NAMES[c]: int((classes == c).sum()) for c in range(5)})
            if args.screenshot:
                shot = Image.open(args.screenshot)
                screen, half, fit = fit_camera(scene, grid, classes, shot, args.outline_region)
                overlay(shot, screen, half, classes).convert('RGB').save(out / f'overlay-{tag}.jpg', quality=92)
                row.update(fit)
                if args.reference_cells:
                    ref = json.loads(Path(args.reference_cells).read_text())['active_pair']
                    x0, y0, x1, y1 = ref['rect_xyxy_in_basic_view']
                    rows, cols = ref['grid_rows_cols']
                    centres = [(x0 + (c + .5) * (x1 - x0) / cols, y0 + (r + .5) * (y1 - y0) / rows)
                               for r, c in ref['green_supported_row_col_zero_based']]
                    row['client_green_cells'] = [dict(row_col=rc, ours=ours) for rc, ours in zip(
                        ref['green_supported_row_col_zero_based'], classes_at(screen, half, classes, centres))]
            report.append(row)
            print(json.dumps(row), flush=True)
        finally:
            scene['match'].close()
    (out / 'replay-scene.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
