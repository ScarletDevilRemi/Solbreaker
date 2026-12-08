"""The 10 Hz environment acts only through the client input path."""
import math
import unittest
from unittest import mock

import numpy as np

from solbreaker.rl import arena_factory, env as env_module
from solbreaker.rl.env import ACTION_SIZES, REWARD_COMPONENTS, TICKS_PER_STEP, BlitzEnv, noop_action
from solbreaker.rl.shading import CLASS_NAMES, GRID, Shader
from tests.rl_support import GAME, requires_game


@requires_game
class EnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = BlitzEnv(GAME)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_step_advances_six_ticks_and_returns_components(self):
        obs = self.env.reset(31, 'rudniki', policy_seats=[(1, 0), (2, 0)])
        tick = self.env.match.tick
        obs, rewards, terminated, truncated, info = self.env.step({})
        self.assertEqual(self.env.match.tick, tick + TICKS_PER_STEP)
        self.assertEqual(set(obs), {(1, 0), (2, 0)})
        for seat in obs:
            self.assertEqual(set(rewards[seat]), set(REWARD_COMPONENTS))
        self.assertFalse(terminated['__all__'])

    def test_every_action_is_a_dispatched_client_rpc(self):
        self.env.reset(32, 'rudniki', policy_seats=[(1, 0)])
        calls = []
        real = arena_factory.dispatch_input

        def spy(arena, account, kind, body, now=None):
            calls.append(kind)
            return real(arena, account, kind, body, now)

        tank = self.env.match.arena.vehicles[self.env.match.seats[(1, 0)]]
        shells = sorted(tank.ammo_by_shell)
        other = next(i for i, cd in enumerate(shells) if cd != tank.shell_id and tank.ammo_by_shell[cd])
        action = dict(noop_action(), drive=1, look=5, fire=1, shell=other + 1, consumable=1)
        with mock.patch.object(arena_factory, 'dispatch_input', spy):
            self.env.step({(1, 0): action})
        self.assertEqual(sorted(set(calls)), sorted({arena_factory.RPC_CONTROL, arena_factory.RPC_AIM_POINT,
                                                     arena_factory.RPC_FIRE, arena_factory.RPC_SELECT_SHELL,
                                                     arena_factory.RPC_CONSUMABLE}))
        tank = self.env.match.arena.vehicles[self.env.match.seats[(1, 0)]]
        self.assertEqual(tank.flags, env_module.FORWARD)
        self.assertIsNotNone(tank.gun.point)

    def test_turret_traverses_at_its_own_rate(self):
        self.env.reset(33, 'rudniki', policy_seats=[(1, 0)])
        tank = self.env.match.arena.vehicles[self.env.match.seats[(1, 0)]]
        start = tank.gun.yaw
        # Look directly behind the hull: the turret needs time to come round.
        behind = dict(noop_action(), look=(env_module.LOOK_YAWS // 2) * 3 + 1)
        self.env.step({(1, 0): behind})
        moved = abs(math.remainder(tank.gun.yaw - start, math.tau))
        rate = tank.gun.RATE      # rad/s from the vehicle's aiming yaw_rate (before any factor)
        self.assertGreater(moved, 0.)
        self.assertLessEqual(moved, rate * 1.5 * TICKS_PER_STEP * arena_factory.STEP + 1e-6)

    def test_privileged_state_is_separate_from_observations(self):
        obs = self.env.reset(34, 'rudniki', policy_seats=[(1, 0)])
        state = self.env.privileged_state()
        self.assertEqual(len(state['vehicles']), 14)
        self.assertNotIn('vehicles', obs[(1, 0)])
        self.assertEqual(obs[(1, 0)]['action_mask_target'].shape, (ACTION_SIZES['target'],))

    def test_timeout_is_a_loss_for_both_teams(self):
        env = BlitzEnv(GAME, minutes=1, shading=False)
        try:
            env.reset(35, 'rudniki', policy_seats=[(1, 0), (2, 0)])
            env.match.arena.battle_seconds = 1.
            for _ in range(20):
                _, rewards, terminated, _, info = env.step({})
                if terminated['__all__']:
                    break
            self.assertTrue(terminated['__all__'])
            self.assertEqual(info['finish_reason'], 'timeout')
            self.assertEqual(rewards[(1, 0)]['win'], -1.)
            self.assertEqual(rewards[(2, 0)]['win'], -1.)
        finally:
            env.close()


@requires_game
class ShadingTests(unittest.TestCase):
    def test_close_unoccluded_target_has_penetrable_cells_and_is_cached(self):
        match = arena_factory.build_arena(GAME, 'rudniki', 3)
        try:
            arena = match.arena
            shooter = arena.vehicles[match.seats[(1, 0)]]
            shader = Shader(arena)
            classes = None
            for slot in range(1, 7):
                classes, grid = shader.shade(shooter, arena.vehicles[match.seats[(1, slot)]])
                if (classes == 0).any():
                    break
            self.assertEqual(classes.shape, (GRID, GRID))
            self.assertTrue((classes == CLASS_NAMES.index('penetrable')).any())
            computed = shader.computed
            shader.shade(shooter, arena.vehicles[match.seats[(1, slot)]])
            self.assertEqual(shader.computed, computed)
            self.assertGreaterEqual(shader.cached, 1)
        finally:
            match.close()

    def test_raster_shading_matches_ray_cast_at_the_same_pixels(self):
        from solbreaker.rl import shading
        from solbreaker.rl.shading_raster import RasterShader
        match = arena_factory.build_arena(GAME, 'rudniki', 3)
        try:
            arena = match.arena
            shooter = arena.vehicles[match.seats[(1, 0)]]
            raster, ray = RasterShader(arena, adaptive=False), Shader(arena)
            adaptive = RasterShader(arena)
            hits = 0
            for slot in range(1, 7):
                target = arena.vehicles[match.seats[(1, slot)]]
                grid = shading.grid_for(arena, shooter, target)
                fine = raster.classify(shooter, target, grid, 24)
                shading.GRID = 24
                try:
                    reference = ray._classify(shooter, target, grid)
                finally:
                    shading.GRID = GRID
                np.testing.assert_array_equal(fine, reference)
                # Adaptive occlusion (rays at even pixels, refined at disagreements) is near-exact.
                self.assertGreaterEqual((adaptive.classify(shooter, target, grid, 24) == reference).mean(), .98)
                hits += int((fine != CLASS_NAMES.index('miss')).sum())
            self.assertGreater(hits, 0)
        finally:
            match.close()

    def test_sub_cell_aim_point_is_the_fine_pixel_centre(self):
        from solbreaker.rl.env import SUB, pixel_point
        from solbreaker.rl.shading import Grid
        grid = Grid((0., 0., 0.), (0., 0., 100.), (1., 0., 0.), (0., 1., 0.), 4.8, 2.4, 100.)
        self.assertTrue(np.allclose(pixel_point(grid, 0, 0), (-2.35, 1.175, 100.)))
        # The 4x4 sub-cells of a cell average to the cell centre.
        row, col = 5, 7
        points = [pixel_point(grid, row * SUB + r, col * SUB + c) for r in range(SUB) for c in range(SUB)]
        self.assertTrue(np.allclose(np.mean(points, axis=0), grid.cell_point(row, col)))


if __name__ == '__main__':
    unittest.main()
