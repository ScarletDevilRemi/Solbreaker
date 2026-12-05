"""Shells against wrecks and destructible props, in the server and in the headless shading.

Live game rules (confirmed by the owner, 2026-12-02):

* a destroyed tank's armour, spaced armour and gun are indestructible and absorb any
  shell that touches them: no penetration, no damage, no pass-through to a tank behind;
* HE that detonates on a wreck still splashes live tanks nearby (rare in practice);
* AP and APCR pass through destructible props (cars, walls, fences), destroying them;
  HE and HEAT detonate on them.

Shots are fired through the normal server path (``Arena._fire_vehicle`` and the
projectile simulation) with the barrel pointed exactly at a chosen point and no
dispersion, so each scenario is deterministic.
"""
import math
import unittest

import numpy as np

from solbreaker.rl import shading
from solbreaker.rl.arena_factory import build_arena, default_lineup
from solbreaker.rl.shading_raster import RasterShader
from tests.rl_support import GAME, requires_game

KINETIC = ('ARMOR_PIERCING', 'ARMOR_PIERCING_CR')
CHEMICAL = ('HIGH_EXPLOSIVE', 'HOLLOW_CHARGE')


class _Range:
    """All 14 seats as idle policy seats; A = (1, 0) shoots, W = (2, 0), T = (2, 1)."""

    def __init__(self, map_key, seed=1):
        lineup = default_lineup(seed)
        self.match = build_arena(GAME, map_key, seed, policy_seats=sorted(lineup))
        self.arena = arena = self.match.arena
        self.world = arena.world
        while not arena.started:
            self.match.advance(60)
        seats = self.match.seats
        self.A, self.W, self.T = (arena.vehicles[seats[s]] for s in ((1, 0), (2, 0), (2, 1)))
        self.aim = None
        self._shot_ray = type(arena).shot_ray
        arena.shot_ray = self._exact_shot_ray
        arena.shot_dispersion = lambda vehicle, now: 0.

    def close(self):
        self.match.close()

    def _exact_shot_ray(self, vehicle):
        origin, direction = self._shot_ray(self.arena, vehicle)
        if vehicle is self.A and self.aim is not None:
            d = np.subtract(self.aim, origin)
            return origin, tuple(map(float, d / np.linalg.norm(d)))
        return origin, direction

    def gun_origin(self):
        return np.asarray(self._shot_ray(self.arena, self.A)[0], float)

    def shells(self):
        out = {}
        for shell in self.A.definition.weapon.shells:
            out.setdefault(shell.kind, shell)
        return out

    def place(self, vehicle, x, z, yaw):
        pose = self.world.training_placement(vehicle.entity_id, x, z, yaw, stationary=True)
        if pose is None:
            return False
        self.world.relocate_training_body(vehicle.entity_id, pose)
        vehicle.pose = pose
        return True

    def fire(self, point, shell):
        """Fire one exact shot at ``point``; return the impact events of that shot."""
        arena = self.arena
        self.aim = tuple(point)
        self.A.reload_at = 0.
        arena.shell_for = lambda v, _o=type(arena).shell_for: shell if v is self.A else _o(arena, v)
        try:
            self.match.advance(1)
            arena._fire_vehicle(self.A, arena.simulation_time)
            shot = arena.next_shot
            events = []
            for _ in range(60):
                events += self.match.advance(1) or []
        finally:
            del arena.shell_for
            self.aim = None
        self.last_events = events
        return [e for e in events if e.kind == 'impact' and e.data.get('shot') == shot]


@requires_game
class WreckTests(unittest.TestCase):
    """A wreck side-on 15 m in front of the shooter, a live tank side-on 30 m away behind it."""

    @classmethod
    def setUpClass(cls):
        cls.range = r = _Range('rudniki')
        x0, _, z0 = r.A.pose.position
        for heading in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            dx, dz = math.sin(heading), math.cos(heading)
            if (r.place(r.A, x0, z0, heading) and r.place(r.W, x0 + dx * 15, z0 + dz * 15, heading + math.pi / 2)
                    and r.place(r.T, x0 + dx * 30, z0 + dz * 30, heading + math.pi / 2)):
                break
        else:
            raise unittest.SkipTest('no clear placement for the wreck scenario')
        r.match.advance(30)
        r.arena._damage_health(r.W, r.W.health, r.A.entity_id, r.arena.simulation_time, shell_hit=False)
        r.match.advance(30)
        # Lines from the gun through the wreck that also reach the live tank, split by
        # whether every wreck surface on the line is a non-HP one (gun, tracks, spaced armour).
        origin = r.gun_origin()
        wm = r.world.assets_for(r.W.entity_id).armor
        tm = r.world.assets_for(r.T.entity_id).armor
        centre = np.asarray(r.W.pose.position, float)
        forward = centre - origin
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0., 1., 0.))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        cls.non_hp, cls.hp = [], []
        for u in np.linspace(-4, 4, 41):
            for v in np.linspace(-1.5, 3.5, 26):
                d = centre + right * u + up * v - origin
                d /= np.linalg.norm(d)
                wreck = wm.intersections(tuple(origin), tuple(d), r.W.pose, r.W.gun.yaw, r.W.gun.pitch, distance=60.)
                live = tm.intersections(tuple(origin), tuple(d), r.T.pose, r.T.gun.yaw, r.T.gun.pitch, distance=60.)
                if wreck and live and live[0].distance > wreck[-1].distance:
                    point = tuple(origin + d * live[0].distance)
                    only_non_hp = all(h.external or h.damage_factor <= 0 for h in wreck)
                    (cls.non_hp if only_non_hp else cls.hp).append(point)

    @classmethod
    def tearDownClass(cls):
        cls.range.close()

    def assert_absorbed(self, point, shell):
        r = self.range
        health = r.T.health
        impacts = self.fire_checked(point, shell)
        self.assertEqual(len(impacts), 1)
        self.assertEqual(impacts[0].target, r.W.entity_id, f'{shell.kind} reached {impacts[0].target}')
        self.assertEqual(r.T.health, health)

    def fire_checked(self, point, shell):
        self.assertFalse(self.range.W.alive)
        self.assertTrue(self.range.T.alive)
        return self.range.fire(point, shell)

    def test_shell_through_wreck_hull_stops_at_the_wreck(self):
        self.assertTrue(self.hp)
        for kind, shell in self.range.shells().items():
            with self.subTest(kind=kind):
                self.assert_absorbed(self.hp[len(self.hp) // 2], shell)

    def test_shell_through_wreck_gun_or_tracks_stops_at_the_wreck(self):
        # Before ``ballistics.WRECKS_ABSORB_SHELLS`` a wreck's gun, tracks and spaced armour
        # acted as on a live tank (``external``): AP/APCR/HEAT went on into the tank behind.
        self.assertTrue(self.non_hp)
        for kind, shell in self.range.shells().items():
            for point in self.non_hp[:3]:
                with self.subTest(kind=kind, point=point):
                    self.assert_absorbed(point, shell)
                    module_hits = [e for e in self.range.last_events if e.kind == 'module_hit']
                    self.assertEqual(module_hits, [])

    def test_shading_treats_the_wreck_as_a_full_blocker(self):
        from solbreaker.rl.shading_raster import pixel_points
        r = self.range
        grid = shading.grid_for(r.arena, r.A, r.T)
        classes = RasterShader(r.arena, adaptive=False).classify(r.A, r.T, grid, 48).ravel()
        origin = np.asarray(grid.origin)
        wm = r.world.assets_for(r.W.entity_id).armor
        tm = r.world.assets_for(r.T.entity_id).armor
        crossing = non_hp = 0
        for k, p in enumerate(pixel_points(grid, 48).reshape(-1, 3)):
            d = (p - origin) / np.linalg.norm(p - origin)
            wreck = wm.intersections(tuple(origin), tuple(d), r.W.pose, r.W.gun.yaw, r.W.gun.pitch, distance=60.)
            live = tm.intersections(tuple(origin), tuple(d), r.T.pose, r.T.gun.yaw, r.T.gun.pitch, distance=60.)
            if wreck and live and wreck[0].distance < live[0].distance:
                crossing += 1
                non_hp += all(h.external or h.damage_factor <= 0 for h in wreck)
                self.assertEqual(classes[k], shading.OCCLUDED, f'pixel {k} through {[h.part for h in wreck]}')
        self.assertGreater(crossing, 0)


@requires_game
class WreckSplashTests(unittest.TestCase):
    """HE hitting a wreck 15 m out, with a thinly armoured live tank parked right beside it."""

    def test_he_detonating_on_a_wreck_splashes_a_live_tank_beside_it(self):
        r = _Range('rudniki')
        try:
            shell = r.shells().get('HIGH_EXPLOSIVE')
            if shell is None:
                self.skipTest('shooter has no HE')
            x0, _, z0 = r.A.pose.position

            def setup():
                # Leopard 1 / T-100 LT: side armour thin enough for a tier X HE splash.
                for seat in ((2, 6), (2, 5)):
                    r.T = r.arena.vehicles[r.match.seats[seat]]
                    for offset in (3.4, 3.6, 3.8, 4.0):
                        for heading in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                            dx, dz = math.sin(heading), math.cos(heading)
                            sx, sz = math.cos(heading), -math.sin(heading)      # sideways
                            wx, wz = x0 + dx * 15, z0 + dz * 15
                            if (r.place(r.A, x0, z0, heading) and r.place(r.W, wx, wz, heading)
                                    and r.place(r.T, wx + sx * offset, wz + sz * offset, heading)):
                                return np.array([sx, 0., sz])
                return None

            side = setup()
            if side is None:
                self.skipTest('no clear placement for the splash scenario')
            r.match.advance(30)
            r.arena._damage_health(r.W, r.W.health, r.A.entity_id, r.arena.simulation_time, shell_hit=False)
            r.match.advance(30)
            self.assertFalse(r.W.alive)
            # Aim at the wreck's side facing the live tank.
            point = tuple(np.asarray(r.W.pose.position) + side * 1.4 + (0., .9, 0.))
            self.assertTrue(r.arena.WRECK_HE_SPLASH)
            health = r.T.health
            impacts = r.fire(point, shell)
            self.assertEqual([i.target for i in impacts], [r.W.entity_id])
            self.assertLess(r.T.health, health)
            # Control: with the switch off, the wreck absorbs the splash too.
            r.arena.WRECK_HE_SPLASH = False
            health = r.T.health
            impacts = r.fire(point, shell)
            self.assertEqual([i.target for i in impacts], [r.W.entity_id])
            self.assertEqual(r.T.health, health)
        finally:
            r.close()


@requires_game
class PropTests(unittest.TestCase):
    """A destructible prop on the line between the shooter (25 m before) and a tank 10 m behind it."""

    @classmethod
    def setUpClass(cls):
        cls.range = _Range('himmelsdorf')

    @classmethod
    def tearDownClass(cls):
        cls.range.close()

    def scenarios(self):
        r = self.range
        world = r.world
        for key in [k for k in world.object_health if k not in world.destroyed]:
            obj = world.assets.destructibles[key]
            lo, hi = obj.vertices.min(axis=0), obj.vertices.max(axis=0)
            size = hi - lo
            if not (1. < size[1] < 4. and max(size[0], size[2]) < 8):
                continue
            cx, _, cz = (lo + hi) / 2
            for heading in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                dx, dz = math.sin(heading), math.cos(heading)
                if r.place(r.A, cx - dx * 25, cz - dz * 25, heading) and \
                        r.place(r.T, cx + dx * 10, cz + dz * 10, heading + math.pi / 2):
                    break
            else:
                continue
            r.match.advance(10)
            point = np.asarray(r.T.pose.position) + (0., 1., 0.)
            body, _, _ = world.static_segment(tuple(r.gun_origin()), tuple(point))
            if body is not None and world.breakable_bodies.get(body) == key:
                yield key, point

    def fire_through_prop(self, kinds):
        r = self.range
        shells = [s for k, s in r.shells().items() if k in kinds]
        if not shells:
            self.skipTest(f'shooter has none of {kinds}')
        results = []
        for (key, point), shell in zip(self.scenarios(), shells * 2):
            origin = r.gun_origin()
            impacts = r.fire(point, shell)
            self.assertEqual(len(impacts), 1)
            # Distance along the shot of the impact, as a fraction of the distance to the tank.
            reach = np.linalg.norm(np.asarray(impacts[0].data['point']) - origin) / np.linalg.norm(point - origin)
            results.append((key, shell, impacts[0], reach))
        self.assertGreaterEqual(len(results), len(shells))
        return results

    def test_kinetic_shells_pass_through_and_destroy_the_prop(self):
        for key, shell, impact, _ in self.fire_through_prop(KINETIC):
            with self.subTest(kind=shell.kind, prop=key):
                self.assertIn(key, self.range.world.destroyed)
                self.assertEqual(impact.target, self.range.T.entity_id)

    def test_he_and_heat_detonate_on_the_prop(self):
        for key, shell, impact, reach in self.fire_through_prop(CHEMICAL):
            with self.subTest(kind=shell.kind, prop=key):
                self.assertEqual(impact.target, 0)
                self.assertIsNone(impact.data['result'].hit)
                self.assertLess(reach, .9)          # the prop is ~25 m out of ~35 m

    def test_shading_lets_kinetic_shells_through_props_but_not_he_or_heat(self):
        r = self.range
        key, point = next(self.scenarios())
        origin = r.gun_origin()
        shells = r.shells()
        blocked = {}
        for kind, shell in shells.items():
            b, props = shading.static_occlusion(r.world, origin, [point], shell)
            blocked[kind] = (bool(b[0]), int(props[0]))
        for kind, (b, props) in blocked.items():
            with self.subTest(kind=kind):
                if kind in KINETIC:
                    self.assertFalse(b)
                    self.assertGreaterEqual(props, 1)
                else:
                    self.assertTrue(b)
        self.assertNotIn(key, r.world.destroyed)      # shading never changes the world

    def test_shading_uses_the_current_broken_state_of_props(self):
        r = self.range
        shells = r.shells()
        kinetic = next((s for k, s in shells.items() if k in KINETIC), None)
        chemical = next((s for k, s in shells.items() if k in CHEMICAL), None)
        if kinetic is None or chemical is None:
            self.skipTest('shooter lacks a kinetic or a chemical shell')
        for key, point in self.scenarios():
            origin = r.gun_origin()
            _, props = shading.static_occlusion(r.world, origin, [point], kinetic)
            if props[0] == 1:                      # exactly this one prop on the line
                break
        else:
            self.skipTest('no single-prop line found')
        b, _ = shading.static_occlusion(r.world, origin, [point], chemical)
        self.assertTrue(b[0])                      # intact: HE/HEAT detonate on it
        direction = np.asarray(point) - origin
        self.assertTrue(r.world.destroy(key, (float(direction[0]), float(direction[2]))))
        for shell in (kinetic, chemical):
            with self.subTest(kind=shell.kind):
                b, props = shading.static_occlusion(r.world, origin, [point], shell)
                self.assertFalse(b[0])             # broken: nothing left to stop or slow the shell
                self.assertEqual(props[0], 0)


if __name__ == '__main__':
    unittest.main()
