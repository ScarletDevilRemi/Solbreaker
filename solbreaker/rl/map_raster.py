"""Static map layers for observations, from client-installed map data only.

Built once per map from the same files the client loads (heightmap, map scene
collision meshes, foliage materials and water surfaces) at ``CELL`` metres:

* ``height``     terrain height (m);
* ``cover``      height of hard static cover above the terrain (buildings, rocks,
                 walls, destructible props in their intact state), in metres;
* ``foliage``    1 where a bush or tree canopy (concealment vegetation) covers the cell;
* ``water``      water depth above the terrain (m), 0 where dry;
* ``blocked``    1 where a tank cannot drive: outside the map border, water deeper
                 than ``DEEP_WATER``, terrain steeper than ``MAX_SLOPE``, or hard cover
                 taller than ``WALL``.

Destroyed props are not removed (the client would see them go; that is left to
stage 1). ``sample(name, xs, zs)`` gives nearest-cell values for world points.
"""
from __future__ import annotations

import math

import numpy as np

CELL = 2.
DEEP_WATER = 1.2           # m: deeper water is treated as impassable (drowning risk)
MAX_SLOPE = math.radians(35.)
WALL = 1.               # m of hard cover above terrain blocks driving
COVER_CHUNK = 20000          # triangles per sampling batch (bounds peak memory)
LAYERS = ('height', 'cover', 'foliage', 'water', 'blocked')


class MapRaster:
    def __init__(self, scene, terrain):
        x0, z0, x1, z1 = scene.bounds
        self.x0, self.z0 = x0, z0
        self.nx = int(math.ceil((x1 - x0) / CELL))
        self.nz = int(math.ceil((z1 - z0) / CELL))
        xs = x0 + (np.arange(self.nx) + .5) * CELL
        zs = z0 + (np.arange(self.nz) + .5) * CELL
        gx, gz = np.meshgrid(xs, zs)                    # (nz, nx)
        grid = np.asarray(terrain.heights, dtype=float)
        height = terrain.sample_grid(gx, gz, grid)
        self.layers = dict(height=height.astype(np.float32))
        self.layers['cover'] = self._cover(scene, terrain, grid, height)
        self.layers['foliage'] = self._foliage(scene)
        self.layers['water'] = self._water(scene, height)
        gzs, gxs = np.gradient(height, CELL)
        slope = np.arctan(np.hypot(gxs, gzs))
        blocked = (self.layers['water'] > DEEP_WATER) | (slope > MAX_SLOPE) | (self.layers['cover'] > WALL)
        self.layers['blocked'] = blocked.astype(np.float32)

    def _index(self, xs, zs):
        i = np.floor((np.asarray(zs) - self.z0) / CELL).astype(int)
        j = np.floor((np.asarray(xs) - self.x0) / CELL).astype(int)
        return i, j

    def _scatter_max(self, out, xs, zs, values):
        i, j = self._index(xs, zs)
        ok = (i >= 0) & (i < self.nz) & (j >= 0) & (j < self.nx)
        np.maximum.at(out, (i[ok], j[ok]), values[ok])

    def _cover(self, scene, terrain, grid, height):
        out = np.zeros((self.nz, self.nx), np.float32)
        groups = [(scene.vertices, scene.triangles)]
        groups += [(d.vertices, d.triangles) for d in scene.destructibles.values()]
        for vertices, triangles in groups:
            vertices, triangles = np.asarray(vertices), np.asarray(triangles)
            # In chunks: the samples of a whole city map would take ~1 GB at once.
            for start in range(0, len(triangles), COVER_CHUNK):
                self._cover_chunk(out, terrain, grid, vertices[triangles[start:start + COVER_CHUNK]])
        return out

    def _cover_chunk(self, out, terrain, grid, tri):
        if not len(tri):
            return
        # Sample each triangle at its vertices, edge midpoints and centroid, plus a
        # grid over large triangles, so walls and roofs fill every cell they span.
        pts = [tri[:, k] for k in range(3)]
        pts += [(tri[:, a] + tri[:, b]) / 2 for a, b in ((0, 1), (1, 2), (2, 0))]
        pts.append(tri.mean(axis=1))
        samples = np.concatenate(pts)
        span = np.ptp(tri[:, :, (0, 2)], axis=1).max(axis=1)
        big = tri[span > CELL]
        if len(big):
            steps = 6
            u, v = np.meshgrid(np.linspace(0, 1, steps), np.linspace(0, 1, steps))
            keep = (u + v) <= 1
            u, v = u[keep], v[keep]
            a, b, c = big[:, 0], big[:, 1], big[:, 2]
            extra = (a[:, None] + u[None, :, None] * (b - a)[:, None] + v[None, :, None] * (c - a)[:, None])
            samples = np.concatenate([samples, extra.reshape(-1, 3)])
        ground = terrain.sample_grid(samples[:, 0], samples[:, 2], grid)
        above = np.clip(samples[:, 1] - ground, 0., 20.).astype(np.float32)
        self._scatter_max(out, samples[:, 0], samples[:, 2], above)

    def _foliage(self, scene):
        out = np.zeros((self.nz, self.nx), np.float32)
        for low, high, _ in scene.foliage_bounds:
            i0, j0 = self._index(low[0], low[2])
            i1, j1 = self._index(high[0], high[2])
            i0, i1 = max(int(i0), 0), min(int(i1), self.nz - 1)
            j0, j1 = max(int(j0), 0), min(int(j1), self.nx - 1)
            if i0 <= i1 and j0 <= j1:
                out[i0:i1 + 1, j0:j1 + 1] = 1.
        return out

    def _water(self, scene, height):
        env = scene.environment
        out = np.zeros((self.nz, self.nx), np.float32)
        if not env.water:
            return out
        for i in range(self.nz):
            z = self.z0 + (i + .5) * CELL
            for j in range(self.nx):
                level = env.water_height(self.x0 + (j + .5) * CELL, z) if (
                    (math.floor((self.x0 + (j + .5) * CELL) / env.CELL), math.floor(z / env.CELL)) in env.water) else None
                if level is not None and level > height[i, j]:
                    out[i, j] = level - height[i, j]
        return out

    def sample(self, name, xs, zs, outside=0.):
        layer = self.layers[name]
        i, j = self._index(xs, zs)
        ok = (i >= 0) & (i < self.nz) & (j >= 0) & (j < self.nx)
        out = np.full(np.shape(i), outside, np.float32)
        out[ok] = layer[i[ok], j[ok]]
        return out

    def coarse(self, name, cells, reduce=np.max):
        """Whole-map ``cells x cells`` reduction of a layer (rows = z, columns = x)."""
        layer = self.layers[name]
        rows = np.array_split(np.arange(self.nz), cells)
        cols = np.array_split(np.arange(self.nx), cells)
        return np.array([[reduce(layer[np.ix_(r, c)]) for c in cols] for r in rows], np.float32)
