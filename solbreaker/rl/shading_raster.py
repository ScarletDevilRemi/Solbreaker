"""Rasterized sniper-view shading: the ray-cast classes of ``shading.py`` at 48x48 for
a fraction of the cost, so small weak spots (cupolas, hatches) stay resolved.

Every ray of the grid starts at the shooter's gun origin, so "ray through pixel p
hits triangle T" is exactly "the pixel centre lies inside T's perspective
projection on the grid plane". ``ArmorModel.intersections`` only reports
front-facing triangles, so the same set is selected here once per triangle.
Per pixel the struck surfaces are sorted by distance and the shell is resolved
through them with a vectorised copy of ``armor.resolve_ap`` / ``resolve_heat`` /
``resolve_he`` at nominal rolls (one numpy pass per layer, all pixels at once).

* HE splash for a non-penetrating contact is ``ArmorModel.blast`` evaluated once
  per (vehicle type, shell, struck plate) and remembered for the whole game (the
  ray-cast shader remembered it per grid only).
* Terrain/props occlusion uses the world's ray test for each covered pixel (in
  batches below pybullet's threaded size); other vehicles occlude when their own
  rasterized front surfaces are nearer than the target's first surface.

Classes are the same five as ``shading.CLASS_NAMES``. Results are cached per
(shooter, target, resolution) while the relative geometry (line of sight in the
target frame, turret yaw, gun pitch) moves less than about one pixel's worth of angle
(1 degree at 48x48, 4 degrees at 12x12) and the range less than 2 %.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..orientation import matrix
from .shading import (CACHE_DISTANCE, PROP_FACTOR, static_occlusion, GRID, HE_SPLASH, MISS, NOT_PENETRABLE, OCCLUDED, PENETRABLE,
                      Shader, _NominalRng, _rotation, grid_for)

FINE = 4 * GRID                        # 48 x 48: 4 x 4 sub-cells per action cell
RASTER_CACHE_ANGLE = math.radians(1.)  # at 48x48; scaled by 48/n for coarser grids (4 degrees at 12x12)
_EPS = 1e-9


def pixel_points(grid, n):
    c, r, u = np.asarray(grid.center), np.asarray(grid.right), np.asarray(grid.up)
    steps = (np.arange(n) + .5) / n - .5
    xs, ys = steps * grid.width, -steps * grid.height
    return c + xs[None, :, None] * r + ys[:, None, None] * u           # (row, col, 3)


def _part_frame(model, name, turret_yaw, gun_pitch):
    turret = matrix(turret_yaw, 0, 0)
    if name.startswith('turret'):
        return turret, np.asarray(model.turret_position, float)
    if name.startswith('gun'):
        return turret @ matrix(0, gun_pitch, 0), np.asarray(model.turret_position, float) + turret @ model.gun_position
    return np.eye(3), np.zeros(3)


class _Static:
    """Per-model triangle data in part-local frames, built once and reused."""

    def __init__(self, model, movable_state):
        a, b, c, part, material, thickness, factor, external, kind, names = [], [], [], [], [], [], [], [], [], []
        for name, triangles, ids, thick, factors in model._parts_for_query(movable_state):
            tri = np.asarray(triangles, float)
            a.append(tri[:, 0]); b.append(tri[:, 1]); c.append(tri[:, 2])
            k = len(tri)
            # Parts are identified by name, as ArmorHit.part is in resolve_* and intersections().
            ident = names.index(name) if name in names else len(names)
            if name not in names:
                names.append(name)
            part.append(np.full(k, ident)); material.append(ids); thickness.append(thick); factor.append(factors)
            external.append(np.full(k, name.startswith(('chassis', 'gun'))))
            kind.append(np.full(k, 1 if name.startswith('turret') else 2 if name.startswith('gun') else 0))
        self.a, self.b, self.c = (np.concatenate(x) for x in (a, b, c))
        self.part = np.concatenate(part)
        self.material = np.concatenate(material)
        self.thickness = np.concatenate(thickness).astype(float)
        self.factor = np.concatenate(factor).astype(float)
        self.external = np.concatenate(external)
        self.names = names
        kind = np.concatenate(kind)
        self.turret, self.gun = np.flatnonzero(kind == 1), np.flatnonzero(kind == 2)
        normal = np.cross(self.b - self.a, self.c - self.a)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        # Degenerate (zero-area) triangles get a zero normal and are never front-facing.
        self.normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 1e-12)


_STATIC = {}
# HE splash at a non-penetrating contact, remembered per (target type, shell, struck
# plate) for the whole process: ``ArmorModel.blast`` costs ~10-15 ms and the answer
# depends mostly on the plate, not on where on it the shell lands (the ray-cast
# shader made the same approximation per grid).
_SPLASH = {}


def _static_for(model, movable_state):
    key = (id(model), None if movable_state is None else tuple(movable_state.states))
    entry = _STATIC.get(key)
    if entry is None or entry[0] is not model:
        entry = _STATIC[key] = (model, _Static(model, movable_state))
    return entry[1]


class _Surfaces:
    """All armor triangles of one vehicle pose in its hull frame, with per-triangle data."""

    def __init__(self, model, vehicle, rotation, movable_state):
        static = _static_for(model, movable_state)
        for name in ('part', 'material', 'thickness', 'factor', 'external', 'names'):
            setattr(self, name, getattr(static, name))
        a, b, c, normal = static.a.copy(), static.b.copy(), static.c.copy(), static.normal.copy()
        for rows, frame in ((static.turret, 'turret'), (static.gun, 'gun')):
            if len(rows):
                rot, offset = _part_frame(model, frame, vehicle.gun.yaw, vehicle.gun.pitch)
                a[rows] = a[rows] @ rot.T + offset
                b[rows] = b[rows] @ rot.T + offset
                c[rows] = c[rows] @ rot.T + offset
                normal[rows] = normal[rows] @ rot.T
        self.a, self.b, self.c, self.normal = a, b, c, normal
        self.rotation = rotation
        self.position = np.asarray(vehicle.pose.position, float)


def _rasterize(surfaces, origin_w, plane, n):
    """Pairs (pixel, triangle, t) for front-facing triangles covering pixel centres."""
    rot, pos = surfaces.rotation, surfaces.position
    o = (origin_w - pos) @ rot
    f, r, u = (np.asarray(v) @ rot for v in plane['axes'])
    D, W, H = plane['distance'], plane['width'], plane['height']
    front = np.einsum('ij,ij->i', o - surfaces.a, surfaces.normal) > 0
    idx = np.flatnonzero(front)
    if not len(idx):
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    verts = np.stack([surfaces.a[idx], surfaces.b[idx], surfaces.c[idx]], axis=1) - o     # (m, 3, 3)
    depth = verts @ f
    ok = np.all(depth > 1e-3, axis=1)
    idx, verts, depth = idx[ok], verts[ok], depth[ok]
    x = (verts @ r) * D / depth
    y = (verts @ u) * D / depth
    col = (x / W + .5) * n - .5
    row = (.5 - y / H) * n - .5
    c0 = np.clip(np.ceil(col.min(axis=1) - 1e-6), 0, n - 1).astype(int)
    c1 = np.clip(np.floor(col.max(axis=1) + 1e-6), 0, n - 1).astype(int)
    r0 = np.clip(np.ceil(row.min(axis=1) - 1e-6), 0, n - 1).astype(int)
    r1 = np.clip(np.floor(row.max(axis=1) + 1e-6), 0, n - 1).astype(int)
    keep = (c1 >= c0) & (r1 >= r0) & (col.max(axis=1) >= -.5) & (col.min(axis=1) <= n - .5) \
        & (row.max(axis=1) >= -.5) & (row.min(axis=1) <= n - .5)
    idx, x, y, c0, c1, r0, r1 = idx[keep], x[keep], y[keep], c0[keep], c1[keep], r0[keep], r1[keep]
    widths, heights = c1 - c0 + 1, r1 - r0 + 1
    counts = widths * heights
    total = int(counts.sum())
    if not total:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    owner = np.repeat(np.arange(len(idx)), counts)
    local = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    pc = c0[owner] + local % widths[owner]
    pr = r0[owner] + local // widths[owner]
    # Pixel centre in plane coordinates, 2D point-in-triangle with a tiny tolerance.
    px = ((pc + .5) / n - .5) * W
    py = (.5 - (pr + .5) / n) * H
    xa, xb, xc = x[owner, 0], x[owner, 1], x[owner, 2]
    ya, yb, yc = y[owner, 0], y[owner, 1], y[owner, 2]
    e0 = (xb - xa) * (py - ya) - (yb - ya) * (px - xa)
    e1 = (xc - xb) * (py - yb) - (yc - yb) * (px - xb)
    e2 = (xa - xc) * (py - yc) - (ya - yc) * (px - xc)
    tol = 1e-9 * (np.abs(e0) + np.abs(e1) + np.abs(e2) + 1e-12)
    inside = ((e0 >= -tol) & (e1 >= -tol) & (e2 >= -tol)) | ((e0 <= tol) & (e1 <= tol) & (e2 <= tol))
    owner, pr, pc = owner[inside], pr[inside], pc[inside]
    tri = idx[owner]
    pixel = pr * n + pc
    # Distance along the unit ray through the pixel centre.
    point = plane['points'][pixel]                                   # world
    d = point - origin_w
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d_h = d @ rot
    nrm = surfaces.normal[tri]
    t = np.einsum('ij,ij->i', nrm, surfaces.a[tri] - o) / np.einsum('ij,ij->i', nrm, d_h)
    good = t > 1e-5
    return pixel[good], tri[good], t[good]


class RasterShader(Shader):
    """Drop-in for ``shading.Shader`` with ``shade(shooter, target, n=FINE)``."""

    def __init__(self, arena, n=FINE, adaptive=True):
        super().__init__(arena)
        self.n = n
        self.adaptive = adaptive
        self.occlusion_rays = 0
        self._splash = _SPLASH     # shared by every shader in this process (see _splash_flags)

    def shade(self, shooter, target, n=None):
        n = n or self.n
        started = time.perf_counter()
        grid = grid_for(self.arena, shooter, target)
        key = self._key(shooter, target, grid)
        entry = self._cache.get((shooter.entity_id, target.entity_id, n))
        if entry is not None and self._reusable(entry[0], key, RASTER_CACHE_ANGLE * FINE / n):
            self.cached += 1
            self.seconds += time.perf_counter() - started
            return entry[1], grid
        classes = self.classify(shooter, target, grid, n)
        self._cache[(shooter.entity_id, target.entity_id, n)] = (key, classes)
        self.computed += 1
        self.seconds += time.perf_counter() - started
        return classes, grid

    @staticmethod
    def _reusable(old, new, angle=RASTER_CACHE_ANGLE):
        if old[4] != new[4] or old[5] != new[5]:
            return False
        if math.acos(float(np.clip(np.dot(old[0], new[0]), -1., 1.))) > angle:
            return False
        if abs(old[1] - new[1]) > angle or abs(old[2] - new[2]) > angle:
            return False
        return abs(old[3] - new[3]) <= CACHE_DISTANCE * max(old[3], 1.)

    def invalidate(self, entity=None):
        if entity is None:
            self._cache.clear()
        else:
            for key in [k for k in self._cache if entity in k[:2]]:
                del self._cache[key]

    # -- classification ----------------------------------------------------
    def classify(self, shooter, target, grid, n):
        arena = self.arena
        world = arena.world
        shell = arena.shell_for(shooter)
        model = world.assets_for(target.entity_id).armor
        movable = getattr(target, 'movable_armor_state', None)
        rotation = _rotation(arena, target)
        origin = np.asarray(grid.origin, float)
        points = pixel_points(grid, n).reshape(-1, 3)
        forward = np.asarray(grid.center) - origin
        forward /= np.linalg.norm(forward)
        plane = dict(axes=(forward, np.asarray(grid.right), np.asarray(grid.up)), distance=grid.distance,
                     width=grid.width, height=grid.height, points=points)
        surfaces = _Surfaces(model, target, rotation, movable)
        pixel, tri, t = _rasterize(surfaces, origin, plane, n)
        out = np.full(n * n, MISS, np.int8)
        if not len(pixel):
            return out.reshape(n, n)
        order = np.lexsort((t, pixel))
        pixel, tri, t = pixel[order], tri[order], t[order]
        # Same de-duplication as ArmorModel.intersections: one hit per part per distance.
        dup = np.r_[False, (pixel[1:] == pixel[:-1]) & (surfaces.part[tri[1:]] == surfaces.part[tri[:-1]])
                    & (np.abs(t[1:] - t[:-1]) < 1e-5)]
        pixel, tri, t = pixel[~dup], tri[~dup], t[~dup]
        first = np.r_[True, pixel[1:] != pixel[:-1]]
        hit_pixels = pixel[first]
        start = np.flatnonzero(first)
        rank = np.arange(len(pixel)) - np.repeat(start, np.diff(np.r_[start, len(pixel)]))
        slot = np.searchsorted(hit_pixels, pixel)
        depth = int(rank.max()) + 1
        P = len(hit_pixels)
        T = np.full((P, depth), -1, int)
        Tt = np.full((P, depth), np.inf)
        T[slot, rank] = tri
        Tt[slot, rank] = t
        directions = points[hit_pixels] - origin
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        dirs_h = directions @ rotation
        # Occlusion: terrain/props on the way to the first surface, then other vehicles.
        first_t = Tt[:, 0]
        ends = origin + directions * first_t[:, None]
        blocked, props = self._static_blocked(world, origin, ends, hit_pixels, n, shell)
        outcome, last = self._resolve(shell, surfaces, T, Tt, dirs_h, PROP_FACTOR ** props)
        blocked |= self._vehicles_block(shooter, target, origin, plane, n, hit_pixels, first_t)
        classes = np.full(P, NOT_PENETRABLE, np.int8)
        classes[outcome == 1] = PENETRABLE
        if shell.kind == 'HIGH_EXPLOSIVE':
            need = (outcome != 1) & (last >= 0)
            if need.any():
                classes[need] = np.where(self._splash_flags(shell, surfaces, target, model, rotation, movable,
                                                            T, Tt, last, directions, origin, need),
                                         HE_SPLASH, NOT_PENETRABLE)
        classes[blocked] = OCCLUDED
        out[hit_pixels] = classes
        return out.reshape(n, n)

    def _static_blocked(self, world, origin, ends, hit_pixels, n, shell):
        """Terrain/prop occlusion of each covered pixel's ray to its first armor surface.

        Returns (blocked bool[P], props int[P]) from ``shading.static_occlusion``. With
        ``adaptive`` (the default) rays are cast at even (row, col) pixels first; an odd
        pixel inherits the answer when every cast even pixel of its 2x2 neighbourhood
        agrees (same blocked flag and prop count), and is cast itself otherwise, so
        occlusion edges stay at full resolution.
        """
        P = len(hit_pixels)
        rows, cols = hit_pixels // n, hit_pixels % n
        state = np.full(n * n, -1, np.int16)          # -1 not cast, else blocked + 2 * props

        def cast(sel):
            if not len(sel):
                return
            blocked, props = static_occlusion(world, origin, ends[sel], shell)
            state[hit_pixels[sel]] = blocked.astype(np.int16) + 2 * props
            self.occlusion_rays += len(sel)

        if not self.adaptive:
            cast(np.arange(P))
        else:
            anchor = (rows % 2 == 0) & (cols % 2 == 0)
            cast(np.flatnonzero(anchor))
            rest = np.flatnonzero(~anchor)
            r0, c0 = rows[rest] - rows[rest] % 2, cols[rest] - cols[rest] % 2
            votes = []
            for dr in (0, 2):
                for dc in (0, 2):
                    rr, cc = r0 + dr, c0 + dc
                    inside = (rr < n) & (cc < n)
                    v = np.full(len(rest), -1, np.int16)
                    v[inside] = state[rr[inside] * n + cc[inside]]
                    votes.append(v)
            votes = np.stack(votes, axis=1)
            known = votes >= 0
            some = known.any(axis=1)
            first = np.where(known, votes, -1).max(axis=1)
            same = some & np.all(~known | (votes == first[:, None]), axis=1)
            state[hit_pixels[rest[same]]] = first[same]
            cast(rest[~same])
        code = state[hit_pixels]
        return (code % 2) == 1, code // 2

    @staticmethod
    def _resolve(shell, s, T, Tt, dirs, prop_factor=None):
        """Vectorised nominal (roll 1) resolve_ap / resolve_heat / resolve_he.

        Returns per pixel: outcome (1 penetrated, 0 otherwise) and the column of the
        deciding surface (-1 if none), mirroring ShotResult.hit.
        """
        P, K = T.shape
        outcome = np.zeros(P, np.int8)
        last = np.full(P, -1, int)
        if getattr(shell, 'railgun', False):
            # resolve_shell: a railgun penetrates at the first HP surface along the ray.
            hp = (T >= 0) & (s.factor[np.maximum(T, 0)] > 0)
            outcome[hp.any(axis=1)] = 1
            last[:] = np.where(hp.any(axis=1), hp.argmax(axis=1), (T >= 0).sum(axis=1) - 1)
            return outcome, last
        active = np.ones(P, bool)
        spent = np.zeros(P)
        crossed = np.zeros(P, np.int64)          # external part bitmask
        kind = shell.kind
        chem_remaining = np.full(P, np.nan)
        chem_distance = np.full(P, np.nan)
        for k in range(K if kind != 'HIGH_EXPLOSIVE' else 1):
            tri = T[:, k]
            live = active & (tri >= 0)
            if not live.any():
                break
            idx = tri[live]
            dist = Tt[live, k]
            ext = s.external[idx]
            bit = np.left_shift(np.int64(1), s.part[idx].astype(np.int64))
            seen = (crossed[live] & bit) != 0
            skip = ext & seen
            cosine = np.clip(-np.einsum('ij,ij->i', dirs[live], s.normal[idx]), 0., 1.)
            angle = np.arccos(cosine)
            thick = s.thickness[idx]
            factor = s.factor[idx]
            pen = np.asarray(shell.penetration, float)
            if kind == 'HIGH_EXPLOSIVE':
                power = np.full(len(idx), pen[0])
                effective = np.where(ext, thick, thick / np.maximum(1e-8, cosine))
                res = np.where(power <= effective, 0, np.where(ext | (factor <= 0), 2, 1))
                rows = np.flatnonzero(live)
                outcome[rows] = (res == 1)
                last[rows] = k
                active[rows] = False
                continue
            fraction = np.clip((dist - 100.) / 400., 0., 1.)
            base = pen[0] * (1 - fraction) + pen[1] * fraction
            rows = np.flatnonzero(live)
            if kind == 'HOLLOW_CHARGE':
                power = base.copy()
                prior = ~np.isnan(chem_distance[rows])
                gap = np.maximum(0., dist - np.nan_to_num(chem_distance[rows]))
                loss = shell.penetration_loss_by_distance
                power[prior] = chem_remaining[rows][prior] * np.maximum(0., 1. - loss * 10. * gap[prior])
                effective = np.where(ext, thick, thick / np.maximum(1e-8, cosine))
                stop = ~skip & (power <= effective)
                hit_pen = ~skip & ~stop & (factor > 0)
                go_on = ~skip & ~stop & ~hit_pen
                for mask, value in ((stop, 0), (hit_pen, 1)):
                    sel = rows[mask]
                    outcome[sel] = value
                    last[sel] = k
                    active[sel] = False
                sel = rows[go_on]
                crossed[sel] |= np.where(ext[go_on], bit[go_on], 0)
                spent[sel] += effective[go_on]
                chem_remaining[sel] = power[go_on] - effective[go_on]
                chem_distance[sel] = dist[go_on]
                last[sel] = k
                continue
            # Armor piercing (AP / APCR).
            power = base * (1. if prop_factor is None else prop_factor[rows]) - spent[rows]
            zero = thick == 0
            ric = ~skip & ~ext & ~zero & (angle >= shell.ricochet) & (shell.caliber <= 3 * thick)
            normalization = np.where(shell.caliber > 2 * thick,
                                     shell.normalization * 1.4 * shell.caliber / (2 * np.maximum(thick, 1e-8)),
                                     shell.normalization)
            effective = np.where(ext, thick, np.where(zero, 0., thick / np.maximum(
                1e-8, np.cos(np.maximum(0., angle - normalization)))))
            stop = ~skip & ~ric & (power <= effective)
            hit_pen = ~skip & ~ric & ~stop & (factor > 0)
            go_on = ~skip & ~ric & ~stop & ~hit_pen
            for mask, value in ((ric, 0), (stop, 0), (hit_pen, 1)):
                sel = rows[mask]
                outcome[sel] = value
                last[sel] = k
                active[sel] = False
            sel = rows[go_on]
            crossed[sel] |= np.where(ext[go_on], bit[go_on], 0)
            spent[sel] += effective[go_on]
            last[sel] = k
        return outcome, last

    def _splash_flags(self, shell, s, target, model, rotation, movable, T, Tt, last, directions, origin, need):
        from ..armor import ArmorHit
        rows = np.flatnonzero(need)
        tri = T[rows, last[rows]]
        definition = getattr(target, 'definition', None)
        prefix = (getattr(definition, 'name', id(definition)), shell.kind, float(shell.caliber),
                  tuple(map(float, shell.penetration)), float(shell.damage))
        # One lookup per distinct struck plate (part, material, thickness to 0.1 mm).
        plates = np.stack([s.part[tri], s.material[tri], np.round(s.thickness[tri] * 10).astype(int)], axis=1)
        unique, first, inverse = np.unique(plates, axis=0, return_index=True, return_inverse=True)
        values = np.zeros(len(unique), bool)
        for u, (part, material, tenths) in enumerate(unique):
            plate = prefix + (s.names[part], int(material), tenths / 10.)
            value = self._splash.get(plate)
            if value is None:
                row, k = rows[first[u]], tri[first[u]]
                distance = float(Tt[row, last[row]])
                point = origin + directions[row] * distance
                normal = s.normal[k] @ rotation.T
                hit = ArmorHit(distance, tuple(map(float, point)), tuple(map(float, normal)), s.names[s.part[k]],
                               int(s.material[k]), float(s.thickness[k]), float(s.factor[k]), bool(s.external[k]))
                blast = model.blast(hit.point, shell, target.pose, target.gun.yaw, target.gun.pitch, _NominalRng,
                                    contact=hit, rotation=rotation, movable_state=movable)
                value = self._splash[plate] = blast.damage > 0
            values[u] = value
        return values[np.ravel(inverse)]

    def _vehicles_block(self, shooter, target, origin, plane, n, hit_pixels, first_t):
        arena = self.arena
        blocked = np.zeros(len(hit_pixels), bool)
        forward = plane['axes'][0]
        half = .5 * math.hypot(plane['width'], plane['height'])
        for other in arena.vehicles.values():
            if other.entity_id in (shooter.entity_id, target.entity_id):
                continue
            model = arena.world.assets_for(other.entity_id).armor
            delta = np.asarray(other.pose.position) - origin
            along = float(delta @ forward)
            if along <= 0 or along - model.radius > plane['distance'] + half:
                continue
            # Cone test: the other vehicle's sphere must reach the grid's view cone.
            off = np.linalg.norm(delta - forward * along)
            if off > model.radius + half * along / max(plane['distance'], 1e-6) + 1.:
                continue
            surfaces = _Surfaces(model, other, _rotation(arena, other), getattr(other, 'movable_armor_state', None))
            pixel, _, t = _rasterize(surfaces, origin, plane, n)
            if not len(pixel):
                continue
            nearest = np.full(n * n, np.inf)
            np.minimum.at(nearest, pixel, t)
            blocked |= nearest[hit_pixels] < first_t
        return blocked
