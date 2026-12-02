"""Headless sniper-view shading (the client's "green" armor setting) on a 12x12 grid.

For one shooter and one target the grid spans the target's silhouette as seen
from the shooter's gun: a plane through the target's centre, perpendicular to
the line of sight, bounded by the projection of the target's hull and turret
collision boxes. Each cell's ray runs from the gun origin through the cell
centre and is classified with the server's own armor model and shell
resolution for the currently selected shell:

* ``PENETRABLE``  - nominal (roll 1.0) shell resolution penetrates;
* ``HE_SPLASH``   - an HE shell does not penetrate but its splash still damages
  (``ArmorModel.blast`` at the contact, evaluated once per struck plate - part,
  material and thickness - within a grid, since it is ~3 ms per call);
* ``NOT_PENETRABLE`` - ricochet, non-penetration, or an external module only;
* ``OCCLUDED``    - terrain, a map prop or another vehicle is hit first;
* ``MISS``        - the ray misses the target (outside the silhouette). This fifth
  class is needed because a box grid over a tank always has empty corners.

Only client-local data is used (installed armor models and shell tables plus the
poses the client already receives), so the grid is admissible in an observation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np

from ..armor import PenetrationState, resolve_shell
from ..orientation import matrix

GRID = 12
PENETRABLE, HE_SPLASH, NOT_PENETRABLE, OCCLUDED, MISS = range(5)
CLASS_NAMES = ('penetrable', 'he_splash', 'not_penetrable', 'occluded', 'miss')
CACHE_ANGLE = math.radians(1.5)     # reuse while relative geometry moves less than this
CACHE_DISTANCE = .02                # ... and range changes by under 2 %


PROP_PASS_KINDS = ('ARMOR_PIERCING', 'ARMOR_PIERCING_CR')
PROP_FACTOR = .95          # ballistics.advance: AP/APCR keep 95 % penetration per prop crossed
_SAFETY_PASSES = 256       # loop bound only; ballistics has no cap on props crossed


def static_occlusion(world, origin, ends, shell, batch=96):
    """Terrain/prop occlusion of rays from ``origin`` to each of ``ends``.

    Mirrors ``ballistics.advance`` against the world's current state:

    * props already destroyed are gone from the collision world
      (``World.destroy`` removes their bodies), so rays pass them for every shell;
    * AP and APCR shells pass through intact destructible props
      (``world.breakable_bodies``), keeping ``PROP_FACTOR`` of their penetration
      per prop. The first contact destroys the whole prop (all its bodies), so
      further bodies of a prop already crossed cost nothing more;
    * HE and HEAT shells detonate on an intact prop, and every shell stops at
      terrain and indestructible map geometry.

    The world is never changed. Returns (blocked bool[k], props int[k]) where
    props counts the distinct props crossed.
    """
    ends = np.asarray(ends, float)
    k = len(ends)
    blocked = np.zeros(k, bool)
    props = np.zeros(k, int)
    crossed = [set() for _ in range(k)]
    starts = np.repeat(np.asarray(origin, float)[None], k, axis=0)
    passes = shell.kind in PROP_PASS_KINDS and not getattr(shell, 'railgun', False)
    breakable = getattr(world, 'breakable_bodies', {}) if passes else {}
    pending = np.arange(k)
    for _ in range(_SAFETY_PASSES):
        if not len(pending):
            break
        hits = []
        for i in range(0, len(pending), batch):     # 128+ rays take pybullet's threaded path (crashes on macOS)
            chunk = pending[i:i + batch]
            hits += world._visibility_rays([tuple(x) for x in starts[chunk]], [tuple(x) for x in ends[chunk]])
        again = []
        for index, hit in zip(pending, hits):
            if hit[0] < 0 or hit[2] >= .999:
                continue
            key = breakable.get(hit[0])
            if key is None:
                blocked[index] = True
                continue
            if key not in crossed[index]:
                crossed[index].add(key)
                props[index] += 1
            direction = ends[index] - starts[index]
            direction /= max(np.linalg.norm(direction), 1e-9)
            starts[index] = np.asarray(hit[3], float) + direction * 1e-3
            again.append(index)
        pending = np.asarray(again, int)
    blocked[pending] = True                         # pathological geometry: treat as blocked
    return blocked, props


class _NominalRng:
    """Deterministic stand-in for the shell RNG: every roll at its midpoint."""

    @staticmethod
    def uniform(a, b):
        return (a + b) / 2

    @staticmethod
    def random():
        return .5


def _rotation(arena, vehicle):
    rotation = None
    if arena.world is not None:
        rotation = arena.world._dynamic_rotation(vehicle.entity_id)
    if rotation is None:
        p = vehicle.pose
        rotation = matrix(p.yaw, p.pitch, p.roll)
    return np.asarray(rotation, dtype=float)


def _box_corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


@dataclass(frozen=True)
class Grid:
    """Grid frame in world space. Cell (row, col): row 0 is the top, col 0 the left."""
    origin: tuple            # shooter gun origin
    center: tuple            # target centre on the grid plane
    right: tuple
    up: tuple
    width: float
    height: float
    distance: float

    def cell_point(self, row, col):
        c, r, u = np.asarray(self.center), np.asarray(self.right), np.asarray(self.up)
        x = ((col + .5) / GRID - .5) * self.width
        y = (.5 - (row + .5) / GRID) * self.height
        return tuple(map(float, c + r * x + u * y))

    def cell_points(self):
        c, r, u = np.asarray(self.center), np.asarray(self.right), np.asarray(self.up)
        steps = (np.arange(GRID) + .5) / GRID - .5
        xs = steps * self.width
        ys = -steps * self.height
        return c + xs[None, :, None] * r + ys[:, None, None] * u     # (row, col, 3)


def target_frame(arena, target):
    """World corners of the target's hull and turret boxes, and its centre."""
    world = arena.world
    rotation = _rotation(arena, target)
    position = np.asarray(target.pose.position, dtype=float)
    model = world.assets_for(target.entity_id).armor
    corners = []
    for name, lo, hi in world._component_bounds(target.entity_id):
        local = _box_corners(lo, hi)
        if name != 'hull':
            # Turret boxes rotate with the turret about its pivot.
            pivot = model.turret_position
            local = (local - pivot) @ matrix(target.gun.yaw, 0, 0).T + pivot
        corners.append(local @ rotation.T + position)
    corners = np.concatenate(corners)
    return corners, corners.mean(axis=0)


def grid_for(arena, shooter, target):
    origin, _ = arena.shot_ray(shooter)
    origin = np.asarray(origin, dtype=float)
    corners, center = target_frame(arena, target)
    sight = center - origin
    distance = float(np.linalg.norm(sight))
    forward = sight / max(distance, 1e-6)
    right = np.cross(forward, (0., 1., 0.))
    if np.linalg.norm(right) < 1e-6:
        right = np.array((1., 0., 0.))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    # Project the corners through the gun origin onto the grid plane.
    rel = corners - origin
    depth = rel @ forward
    scale = distance / np.maximum(depth, 1e-3)
    xs, ys = (rel @ right) * scale, (rel @ up) * scale
    width = 2 * float(np.max(np.abs(xs))) * 1.02
    height = 2 * float(np.max(np.abs(ys))) * 1.02
    return Grid(tuple(origin), tuple(center), tuple(right), tuple(up), width, height, distance)


class Shader:
    """Per-arena shading with a per-(shooter, target) geometric cache and timing."""

    def __init__(self, arena):
        self.arena = arena
        self._cache = {}
        self.computed = 0
        self.cached = 0
        self.seconds = 0.

    def _key(self, shooter, target, grid):
        rot = _rotation(self.arena, target)
        sight = np.asarray(grid.center) - np.asarray(grid.origin)
        local = sight @ rot / max(grid.distance, 1e-6)        # line of sight in the target's frame
        return (local, target.gun.yaw, target.gun.pitch, grid.distance, shooter.shell_id,
                getattr(target, 'movable_armor_state', None))

    def shade(self, shooter, target):
        """Return (classes[12,12] int8, Grid). Classes per module docstring."""
        started = time.perf_counter()
        grid = grid_for(self.arena, shooter, target)
        key = self._key(shooter, target, grid)
        entry = self._cache.get((shooter.entity_id, target.entity_id))
        if entry is not None and self._reusable(entry[0], key):
            self.cached += 1
            self.seconds += time.perf_counter() - started
            return entry[1], grid
        classes = self._classify(shooter, target, grid)
        self._cache[(shooter.entity_id, target.entity_id)] = (key, classes)
        self.computed += 1
        self.seconds += time.perf_counter() - started
        return classes, grid

    @staticmethod
    def _reusable(old, new):
        if old[4] != new[4] or old[5] != new[5]:
            return False
        cosine = float(np.clip(np.dot(old[0], new[0]), -1., 1.))
        if math.acos(cosine) > CACHE_ANGLE:
            return False
        if abs(old[1] - new[1]) > CACHE_ANGLE or abs(old[2] - new[2]) > CACHE_ANGLE:
            return False
        return abs(old[3] - new[3]) <= CACHE_DISTANCE * max(old[3], 1.)

    def invalidate(self, entity=None):
        if entity is None:
            self._cache.clear()
        else:
            for key in [k for k in self._cache if entity in k]:
                del self._cache[key]

    def _classify(self, shooter, target, grid):
        arena = self.arena
        world = arena.world
        shell = arena.shell_for(shooter)
        model = world.assets_for(target.entity_id).armor
        rotation = _rotation(arena, target)
        origin = np.asarray(grid.origin)
        points = grid.cell_points().reshape(-1, 3)
        directions = points - origin
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        reach = grid.distance + 2 * model.radius
        out = np.full(GRID * GRID, MISS, dtype=np.int8)
        first = [None] * len(points)
        for i, direction in enumerate(directions):
            hits = model.intersections(tuple(origin), tuple(direction), target.pose, target.gun.yaw,
                                       target.gun.pitch, distance=reach, rotation=rotation,
                                       movable_state=getattr(target, 'movable_armor_state', None))
            if hits:
                first[i] = hits
        rows = [i for i, hits in enumerate(first) if hits]
        if not rows:
            return out.reshape(GRID, GRID)
        # Static occlusion (terrain, map geometry; props only stop HE and HEAT).
        static, props = static_occlusion(world, origin, [first[i][0].point for i in rows], shell)
        others = [v for v in arena.vehicles.values()
                  if v.entity_id not in (shooter.entity_id, target.entity_id)]
        blasts = {}
        for i, blocked, crossed in zip(rows, static, props):
            hits = first[i]
            if blocked:
                out[i] = OCCLUDED
                continue
            if self._vehicle_blocks(others, origin, directions[i], hits[0].distance):
                out[i] = OCCLUDED
                continue
            result = resolve_shell(hits, directions[i], shell, _NominalRng, state=PenetrationState(roll=1., prop_factor=PROP_FACTOR ** crossed),
                                   target=target.entity_id)
            if result.outcome == 'penetrated':
                out[i] = PENETRABLE
            elif shell.kind == 'HIGH_EXPLOSIVE' and result.hit is not None:
                # Splash at a contact depends on the struck plate; evaluate it once per
                # (part, material, thickness) in this grid (see module docstring).
                plate = (result.hit.part, result.hit.material, round(result.hit.thickness, 1))
                splash = blasts.get(plate)
                if splash is None:
                    blast = model.blast(result.hit.point, shell, target.pose, target.gun.yaw, target.gun.pitch,
                                        _NominalRng, contact=result.hit, rotation=rotation,
                                        movable_state=getattr(target, 'movable_armor_state', None))
                    splash = blasts[plate] = blast.damage > 0
                out[i] = HE_SPLASH if splash else NOT_PENETRABLE
            else:
                out[i] = NOT_PENETRABLE
        return out.reshape(GRID, GRID)

    def _vehicle_blocks(self, others, origin, direction, limit):
        world = self.arena.world
        for other in others:
            model = world.assets_for(other.entity_id).armor
            delta = np.asarray(other.pose.position) - origin
            t = float(np.dot(delta, direction))
            if t <= 0 or t - model.radius > limit:
                continue
            if np.linalg.norm(delta - direction * t) > model.radius:
                continue
            hits = model.intersections(tuple(origin), tuple(direction), other.pose, other.gun.yaw, other.gun.pitch,
                                       distance=limit, rotation=_rotation(self.arena, other),
                                       movable_state=getattr(other, 'movable_armor_state', None))
            if hits and hits[0].distance < limit:
                return True
        return False
