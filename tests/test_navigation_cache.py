from dataclasses import replace
import math
from pathlib import Path
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.base_capture import CapturePoint
from solbreaker.bot_navigation import Navigation
from solbreaker.collision import CollisionScene, CollisionWorld
from solbreaker.map_cache import DERIVED_ARRAYS, MapCache
from solbreaker.mesh_files import MeshFiles
from solbreaker.navigation_cache import prewarm
from solbreaker.terrain import MapTerrain
from tests.test_map_cache import TestCacheStore, concurrent_cache_results, fixture, map_only


def finish(generator):
    while True:
        try:
            next(generator)
        except StopIteration as result:
            return result.value


def read_derived(cache):
    def build():
        with (cache.root / 'derived-builds').open('a') as stream:
            stream.write('build\n')
        time.sleep(.1)
        yield
        return {'data': np.arange(16)}

    arrays, hit = finish(cache.derive('a'*64, build))
    return arrays['data'].tolist(), hit


class EncounterDestinationTests(unittest.TestCase):
    def setUp(self):
        self.center = (20.5, 0., 20.5)
        self.circle = CapturePoint(self.center, radius=12.)
        self.blocked = np.zeros((42, 42), dtype=bool)

    def graph(self):
        return Navigation((0., 0., 42., 42.), np.zeros(self.blocked.shape),
                          self.blocked, cell=1.)

    def test_preserves_a_valid_preferred_point_and_ordinary_path(self):
        nav = self.graph()
        goal = (21.2, 0., 20.7)
        with patch.object(nav, 'nearest', wraps=nav.nearest) as nearest:
            for _ in range(3):
                self.assertIs(nav.capture_goal(1, goal, self.circle, 2.), goal)
            self.assertEqual(nearest.call_count, 1)
        search = nav.request(1, (3.5, 0., 3.5), goal)
        while nav.queue:
            nav.step()
        self.assertEqual(search.path[-1], nav.node(goal))

    def test_resolves_a_blocked_goal_with_actor_clearance_and_stopping_room(self):
        self.blocked[14:27, 14:27] = True
        nav = self.graph()
        self.assertIsNone(nav.nearest(self.center))
        start = (7.5, 0., 11.5)
        first = nav.capture_goal(1, self.center, self.circle, 2.)
        mask = ~self.blocked.ravel()
        mask[nav.node(first)] = False
        nav.actor_terrain_cells[2] = mask
        second = nav.capture_goal(2, self.center, self.circle, 2.)
        self.assertNotEqual(first, second)
        blocked = frozenset({nav.node(second)})
        third = nav.capture_goal(2, self.center, self.circle, 2., blocked)
        self.assertNotIn(third, (first, second))
        self.assertLessEqual(math.dist(third, self.center), self.circle.radius - 2.)
        search = nav.request(2, start, third, blocked=blocked)
        while nav.queue:
            nav.step()
        self.assertEqual(nav.point(search.path[-1]), third)

    def test_a_snap_outside_the_circle_cannot_become_a_capture_goal(self):
        self.blocked[:] = True
        self.blocked[20, 25] = False
        nav = self.graph()
        circle = CapturePoint(self.center, radius=4.)
        self.assertFalse(circle.contains(nav.point(nav.nearest(self.center))))
        with patch.object(nav, 'nearest', wraps=nav.nearest) as nearest:
            for _ in range(3):
                self.assertIsNone(nav.capture_goal(1, self.center, circle, 1.))
            self.assertEqual(nearest.call_count, 1)
        nav.generation += 1
        nav.walkable[20, 20] = True
        self.assertEqual(nav.capture_goal(1, self.center, circle, 1.), self.center)

    def test_exhausting_a_route_to_a_legal_endpoint_keeps_the_preferred_order(self):
        self.blocked[19:22, 19:22] = True
        self.blocked[20, 20] = False
        nav = self.graph()
        start = (8.5, 0., 20.5)
        clear = frozenset()
        self.assertEqual(nav.capture_goal(1, self.center, self.circle, 2., clear), self.center)
        failed = nav.request(1, start, self.center)
        while nav.queue:
            nav.step()
        self.assertTrue(failed.done)
        self.assertFalse(failed.path)
        self.assertEqual(nav.capture_goal(1, self.center, self.circle, 2., clear, failed), self.center)
        new_preference = (20.7, 0., 20.5)
        for _ in range(2):
            self.assertEqual(nav.capture_goal(1, new_preference, self.circle, 2., clear, failed), new_preference)

    def test_unreachable_replacement_advances_to_a_reachable_cell(self):
        self.blocked[14:27, 14:27] = True
        self.blocked[12:15, 19:22] = True
        self.blocked[13, 20] = False  # Isolated first candidate, seven cells from the preferred point.
        nav = self.graph()
        start = (8.5, 0., 20.5)
        clear = frozenset()
        self.assertIsNone(nav.nearest(self.center))
        isolated = nav.capture_goal(1, self.center, self.circle, 2., clear)
        self.assertEqual(isolated, (20.5, 0., 13.5))
        failed = nav.request(1, start, isolated)
        while nav.queue:
            nav.step()
        self.assertTrue(failed.done)
        self.assertFalse(failed.path)
        replacement = nav.capture_goal(1, self.center, self.circle, 2., clear, failed)
        self.assertNotEqual(replacement, isolated)
        self.assertEqual(nav.capture_goal(1, self.center, self.circle, 2., clear, failed), replacement)
        route = nav.request(1, start, replacement)
        while nav.queue:
            nav.step()
        self.assertEqual(nav.point(route.path[-1]), replacement)


class NavigationCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = TestCacheStore(self.root / 'cache')
        self.spec = replace(fixture(self.root), bounds=(-12., -12., 12., 12.),
                            landscape_bbox=(-12., -12., -1., 12., 12., 1.))
        self.terrain = MapTerrain(self.root, self.spec)
        self.scene = CollisionScene.__new__(CollisionScene)
        self.scene._init_map(self.spec, MeshFiles())
        self.addCleanup(self.scene.close)
        self.store.load(self.scene, self.terrain)

    def build(self, *, cached=True, entity=201, width=.7, engine_power=380., other_slope=None):
        world = CollisionWorld.__new__(CollisionWorld)
        world.assets = self.scene
        world.terrain = self.terrain
        world._terrain_grid = None
        world.poses = {entity: SimpleNamespace(position=(-7., 0., -7.))}
        vehicle = SimpleNamespace(tank_shapes=(('hull', np.array(((-width, -.3, -1.), (width, 1., 1.)))),),
            turret_node=None, max_slope=.5, definition=SimpleNamespace(mass=25000.,
                drive=SimpleNamespace(engine_power_hp=engine_power, terrain_resistance=(1., 1.2, 1.4))))
        vehicles = {entity: vehicle}
        if other_slope is not None:
            other = entity + 1
            world.poses[other] = SimpleNamespace(position=(7., 0., -7.))
            vehicles[other] = SimpleNamespace(**{**vars(vehicle), 'max_slope': other_slope})
        world.assets_for = vehicles.__getitem__
        prepared = self.scene.mesh_files.prepared
        if not cached:
            self.scene.mesh_files.prepared = None
        try:
            return finish(Navigation.build(world, vehicles, {member: (7., 0., 7.) for member in vehicles}))
        finally:
            self.scene.mesh_files.prepared = prepared

    def assert_nav_equal(self, first, second, first_actor=201, second_actor=201):
        for name in ('heights', 'base', 'counts', 'walkable', '_edges'):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        self.assertEqual(first.actor_climb_costs[first_actor], second.actor_climb_costs[second_actor])
        self.assertEqual(first._landmark_fields, second._landmark_fields)
        a, b = first.searches[first_actor], second.searches[second_actor]
        self.assertEqual((a.start, a.goal, a.path, a.route), (b.start, b.goal, b.path, b.route))

    def test_mixed_chassis_use_their_own_xml_grade_for_routes_and_corridors(self):
        start, goal = (-14., 0., -6.), (14., 0., -6.)
        hull = np.array(((-.7, 0., -1.), (.7, 1., 1.)))
        angles = {1: math.radians(25), 2: math.radians(.1), 3: math.radians(.1)}
        drive = SimpleNamespace(engine_power_hp=380., terrain_resistance=(1., 1.2, 1.4))
        definition = SimpleNamespace(mass=25000., drive=drive)
        world = SimpleNamespace(
            poses={entity: SimpleNamespace(position=start) for entity in angles},
            assets=SimpleNamespace(bounds=(-20., -16., 20., 16.), vertices=np.empty((0, 3)),
                                   triangles=np.empty((0, 3), dtype=int), destructibles={}),
            assets_for=lambda entity: SimpleNamespace(tank_shapes=(('hull', hull),), turret_node=None,
                                                      max_slope=angles[entity], definition=definition),
            _terrain_heights=lambda x, z: np.clip(x, -4., 4.) * .15,
        )

        def build(actors):
            return finish(Navigation.build(world, actors, {i: goal for i in actors}))

        # Both endpoints are on flats. Crossing the ramp between them requires
        # 8.5 degrees. A mild hill for one tank remains a barrier for the other.
        mixed, ordinary, restricted = build((1, 2, 3)), build((1,)), build((2,))
        self.assertEqual(mixed.searches[1].path, ordinary.searches[1].path)
        self.assertTrue(mixed.searches[1].path)
        self.assertFalse(mixed.searches[2].path or restricted.searches[2].path)
        self.assertIs(mixed.actor_climb_edges[2], mixed.actor_climb_edges[3])
        self.assertEqual(mixed.actor_slopes[2], restricted.actor_slopes[2])
        self.assertEqual(mixed.actor_climb_costs.get(2), restricted.actor_climb_costs.get(2))
        self.assertEqual(mixed.actor_climb_costs.get(1), ordinary.actor_climb_costs.get(1))

        mask = mixed.actor_climb_edges[2]
        self.assertTrue(mixed.clear(start, goal))
        self.assertFalse(mixed.clear(start, goal, climb_edges=mask))
        self.assertTrue(mixed.clear(start, (-10., 0., -6.), climb_edges=mask))
        # The body footprint and diagonal corner checks must match the grid
        # this tank gets when it is alone, in both travel directions.
        np.testing.assert_array_equal(mixed._edges & mask, restricted._edges)
        np.testing.assert_array_equal(mixed.walkable.ravel() & mixed.actor_terrain_cells[2],
                                      restricted.walkable.ravel())
        hill = (0., 0., -6.)
        self.assertEqual(mixed.nearest(hill, rings=0, entity=1), mixed.node(hill))
        self.assertIsNone(mixed.nearest(hill, rings=0, entity=2))
        self.assertFalse(mixed.clear(hill, (.1, 0., -6.), climb_edges=mask))
        self.assertTrue(mixed.clear(hill, (.1, 0., -6.)))

    def test_mixed_chassis_terrain_cache_reuses_constraints_by_grade(self):
        limit = math.radians(.1)
        cold = self.build(other_slope=limit)
        warm = self.build(entity=213, other_slope=limit)
        direct = self.build(cached=False, other_slope=limit)
        self.assertGreater(cold.build_timings['nav_cache_misses'], 0)
        self.assertEqual(warm.build_timings['nav_cache_misses'], 0)
        self.assert_nav_equal(cold, warm, second_actor=213)
        self.assert_nav_equal(cold, direct)
        for label in ('actor_terrain_cells', 'actor_climb_edges'):
            mask = getattr(cold, label)[202]
            np.testing.assert_array_equal(mask, getattr(warm, label)[214])
            np.testing.assert_array_equal(mask, getattr(direct, label)[202])
            self.assertFalse(mask.flags.writeable)

    def test_prewarm_and_profile_reuse_preserve_paths_and_destruction(self):
        self.assertEqual(prewarm(self.scene.mesh_files.prepared, self.terrain, may_evict=lambda: False),
                         {'nav_cache_hits': 0, 'nav_cache_misses': 1})
        reference = self.build(cached=False)
        first = self.build()
        second = self.build(entity=213)
        self.assertEqual(first.build_timings['nav_cache_hits'], 1)
        self.assertEqual(second.build_timings['nav_cache_misses'], 0)
        self.assert_nav_equal(reference, first)
        self.assert_nav_equal(reference, second, second_actor=213)
        first.refresh({7})
        reference.refresh({7})
        self.assert_nav_equal(reference, first)
        self.assertEqual(second.removed, set())
        self.assertNotEqual(first.removed, second.removed)

    def test_exact_size_and_drivetrain_inputs_invalidate_independent_layers(self):
        self.build()
        wide = self.build(width=1.9)
        stronger = self.build(engine_power=550.)
        self.assertGreater(wide.build_timings['nav_cache_misses'], 0)
        self.assertGreater(wide.build_timings['nav_cache_hits'], 0)
        self.assertGreater(stronger.build_timings['nav_cache_misses'], 0)
        self.assertGreater(stronger.build_timings['nav_cache_hits'], 0)
        self.assert_nav_equal(self.build(cached=False, width=1.9), wide)
        self.assert_nav_equal(self.build(cached=False, engine_power=550.), stronger)

    def test_derived_corruption_rebuilds_exact_bytes(self):
        self.build()
        path = next(self.store.root.glob(f'*/{DERIVED_ARRAYS}'))
        expected = path.read_bytes()
        path.write_bytes(b'damaged')
        rebuilt = self.build()
        self.assertEqual(rebuilt.build_timings['nav_cache_misses'], 1)
        self.assertEqual(path.read_bytes(), expected)
        self.assert_nav_equal(self.build(cached=False), rebuilt)

    def test_cached_narrow_passage_keeps_width_gates(self):
        def walls(spec, meshes):
            scene = map_only(spec, meshes)
            scene.vertices = np.array([(0., y, z) for lo, hi in ((-12., -3.), (3., 12.))
                                       for y, z in ((-2., lo), (4., lo), (4., hi), (-2., hi))])
            scene.triangles = np.array(((0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)), dtype=np.int32)
            scene.destructibles = {}
            return scene

        self.scene = CollisionScene.__new__(CollisionScene)
        self.scene._init_map(self.spec, MeshFiles())
        self.addCleanup(self.scene.close)
        with patch.object(CollisionScene, 'map_only', side_effect=walls):
            MapCache(self.root/'walls').load(self.scene, self.terrain)
        small, wide = self.build(), self.build(width=1.9)
        self.assertTrue(small.searches[201].path)
        self.assertFalse(wide.searches[201].path)
        self.assert_nav_equal(self.build(cached=False), self.build())
        self.assert_nav_equal(self.build(cached=False, width=1.9), self.build(width=1.9))

    def test_cached_terrain_preserves_steep_slope_gates(self):
        flat = self.build()
        self.spec.heightmap_path.write_bytes(struct.pack('<II4H', 2, 1, 0, 65535, 0, 65535))
        spec = replace(self.spec, landscape_bbox=(-12., -12., -1., 12., 12., 18.))
        self.terrain = MapTerrain(self.root, spec)
        self.scene = CollisionScene.__new__(CollisionScene)
        self.scene._init_map(spec, MeshFiles())
        self.addCleanup(self.scene.close)
        self.store.load(self.scene, self.terrain)
        steep = self.build()
        self.assertGreater(np.count_nonzero(steep.base), np.count_nonzero(flat.base))
        self.assert_nav_equal(self.build(cached=False), self.build())

    def test_two_owners_publish_one_derived_entry(self):
        results = concurrent_cache_results(read_derived, self.store)
        self.assertCountEqual(results, [(list(range(16)), False), (list(range(16)), True)])
        self.assertEqual((self.store.root / 'derived-builds').read_text().splitlines(), ['build'])
