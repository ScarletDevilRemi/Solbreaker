"""Goal driving: map-cell goals planned on client map layers and executed as control flags."""
import math
import unittest

import numpy as np
import torch

from solbreaker.rl import goal as G
from solbreaker.rl.env import BACKWARD, FORWARD, LEFT, RIGHT
from tests.rl_support import GAME, requires_game

BOUNDS = (-100., -100., 100., 100.)


def open_planner(n=50, cell=4.):
    """n x n nav cells of ``cell`` m over BOUNDS-like ground (border blocked by the planner)."""
    return G.GoalPlanner(np.zeros((n, n), bool), -n * cell / 2, -n * cell / 2, cell, cell=cell)


class GridTests(unittest.TestCase):
    def test_goal_cells_use_the_map_raster_convention(self):
        # ClientView._map_cell: round((v - v0) / (v1 - v0) * 31), row from z, column from x.
        self.assertEqual(G.cell_of(-100., -100., BOUNDS), (0, 0))
        self.assertEqual(G.cell_of(100., 100., BOUNDS), (31, 31))
        self.assertEqual(G.cell_of(100., -100., BOUNDS), (0, 31))
        self.assertEqual(G.cell_of(1e6, -1e6, BOUNDS), (0, 31))
        for goal in (0, 5, 31, 32, 517, 1023):
            x, z = G.goal_point(goal, BOUNDS)
            self.assertEqual(G.goal_of(x, z, BOUNDS), goal)
        self.assertEqual((G.GOAL_HOLD, G.GOAL_FREE, G.GOAL_SIZE), (1024, 1025, 1026))


class PlannerTests(unittest.TestCase):
    def test_route_goes_through_the_gap_in_a_wall(self):
        blocked = np.zeros((40, 40), bool)
        blocked[20, :] = True
        blocked[20, 30] = False                       # one-cell gap at column 30
        p = G.GoalPlanner(blocked, 0., 0., 4., cell=4.)
        goal = p.centre(35, 5)
        field = p.field(*goal)
        self.assertEqual(field[35, 5], 0.)
        self.assertTrue(np.isinf(field[20, 10]))      # wall
        start = p.centre(5, 5)
        straight = math.dist(start, goal)
        self.assertGreater(field[5, 5], straight + 100.)          # detours via column 30
        # Following waypoints from the start reaches the goal through the gap.
        x, z = start
        visited = []
        for _ in range(200):
            route = p.waypoint(field, x, z, lookahead=4.)
            if route[2] == 0:
                break
            x, z = route[0], route[1]
            visited.append(p.node(x, z))
        self.assertIn((20, 30), visited)
        self.assertEqual(p.node(x, z), (35, 5))

    def test_no_corner_cutting_between_diagonal_walls(self):
        blocked = np.zeros((10, 10), bool)
        blocked[4, 5] = blocked[5, 4] = True
        p = G.GoalPlanner(blocked, 0., 0., 4., cell=4.)
        field = p.field(*p.centre(5, 5))
        # (4, 4) -> (5, 5) diagonally would squeeze between the two blocked cells.
        self.assertGreater(field[4, 4], 4. * math.sqrt(2) * G.WALL_COST + 1e-3)

    def test_unreachable_cells_and_fields_are_cached(self):
        blocked = np.zeros((20, 20), bool)
        blocked[5:10, 5] = blocked[5:10, 9] = blocked[5, 5:10] = blocked[9, 5:10] = True
        p = G.GoalPlanner(blocked, 0., 0., 4., cell=4.)
        field = p.field(*p.centre(7, 7))              # inside a closed box
        self.assertIsNone(p.waypoint(field, *p.centre(15, 15)))
        self.assertIs(p.field(*p.centre(7, 7)), field)

    def test_planner_reads_the_client_raster_blocked_layer(self):
        class Raster:
            x0, z0 = -10., -20.
            layers = dict(blocked=np.zeros((40, 30), np.float32))
        Raster.layers['blocked'][10:12, :] = 1.
        p = G.GoalPlanner.from_raster(Raster)
        self.assertIs(G.GoalPlanner.from_raster(Raster), p)
        self.assertEqual((p.nz, p.nx, p.cell), (20, 15, 4.))
        self.assertTrue(p.blocked[5].all())


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.planner = open_planner()
        self.bounds = (-100., -100., 100., 100.)
        self.driver = G.GoalDriver(self.planner, self.bounds)

    def test_hold_and_free_drive(self):
        d = self.driver
        self.assertTrue(d.due(0))
        d.decide(G.GOAL_FREE, 0)
        self.assertEqual(d.flags(0, 0., 0., 0., free_flags=FORWARD | LEFT), FORWARD | LEFT)
        d.decide(G.GOAL_HOLD, 10)
        self.assertEqual(d.flags(10, 0., 0., 0., free_flags=FORWARD), 0)
        with self.assertRaises(ValueError):
            d.decide(G.GOAL_SIZE, 20)

    def test_decision_is_held_for_one_second(self):
        d = self.driver
        d.decide(G.GOAL_HOLD, 3)
        self.assertEqual([d.due(s) for s in (3, 4, 12, 13)], [False, False, False, True])

    def test_steers_towards_the_goal(self):
        d = self.driver
        east = G.goal_of(60., 0., self.bounds)       # +x; yaw 0 faces +z
        d.decide(east, 0)
        self.assertEqual(d.flags(0, 0., 0., 0.), RIGHT)          # 90 deg off: pivot right
        self.assertEqual(d.flags(1, 0., 0., math.pi / 2 - .5), FORWARD | RIGHT)
        self.assertEqual(d.flags(2, 0., 0., math.pi / 2) & (FORWARD | BACKWARD), FORWARD)
        west = G.goal_of(-60., 0., self.bounds)
        d.decide(west, 10)
        self.assertEqual(d.flags(10, 0., 0., 0.), LEFT)

    def test_arrival_and_damage_interrupt_the_decision(self):
        d = self.driver
        goal = G.goal_of(60., 0., self.bounds)
        gx, gz = G.goal_point(goal, self.bounds)
        d.decide(goal, 0, health=1000)
        self.assertFalse(d.due(1))
        self.assertEqual(d.flags(1, gx - 2., gz, math.pi / 2, health=1000), 0)
        self.assertEqual(d.interrupt, 'arrived')
        self.assertTrue(d.due(2))
        d.decide(G.GOAL_HOLD, 2, health=1000)
        d.flags(3, 0., 0., 0., health=900)
        self.assertEqual(d.interrupt, 'damaged')
        self.assertTrue(d.due(4))

    def test_stuck_tank_reverses_and_detours(self):
        d = self.driver
        goal = G.goal_of(0., 80., self.bounds)       # straight ahead (+z)
        d.decide(goal, 0)
        flags = [d.flags(s, 0., 0., 0.) for s in range(25)]    # never moves
        self.assertEqual(flags[0] & (FORWARD | BACKWARD), FORWARD)
        stuck_at = next(i for i, f in enumerate(flags) if f & BACKWARD)
        self.assertEqual(stuck_at, 20)                          # after 2 s without progress
        self.assertEqual(d.interrupt, 'stuck')
        self.assertIn(self.planner.node(0., 4.), d.avoid)
        self.assertTrue(all(f & BACKWARD for f in flags[stuck_at:]))
        # Re-deciding the same goal keeps the detour and the reverse manoeuvre.
        d.decide(goal, 25)
        self.assertIn(self.planner.node(0., 4.), d.avoid)
        self.assertEqual(d.flags(26, 0., -3., 0.) & BACKWARD, BACKWARD)
        # After reversing, the route bends around the avoided cells.
        wx, wz, _ = self.planner.waypoint(d.field, 0., -3.)
        self.assertNotAlmostEqual(wx, 0., places=3)

    def test_repeating_a_goal_does_not_restart_the_stuck_check(self):
        d = self.driver
        goal = G.goal_of(0., 80., self.bounds)
        for s in range(25):
            if d.due(s):
                d.decide(goal, s)
            d.flags(s, 0., 0., 0.)
        self.assertGreaterEqual(d.stats['stuck'], 1)

    def test_pivot_blocked_counts_as_stuck(self):
        d = self.driver
        d.decide(G.goal_of(60., 0., self.bounds), 0)
        flags = [d.flags(s, 0., 0., 0.) for s in range(21)]   # turning but the hull never turns
        self.assertEqual(flags[-1] & BACKWARD, BACKWARD)

    def test_unreachable_goal_interrupts(self):
        blocked = np.zeros((50, 50), bool)
        blocked[30:50, 30:50] = True                  # the north-east corner is solid
        d = G.GoalDriver(G.GoalPlanner(blocked, -100., -100., 4., cell=4.), self.bounds)
        d.decide(G.goal_of(95., 95., self.bounds), 0)
        self.assertEqual(d.interrupt, 'unreachable')
        self.assertEqual(d.flags(0, 0., 0., 0.), 0)


class LabelTests(unittest.TestCase):
    def rows(self, xs, zs, alive=None):
        n = len(xs)
        own = np.zeros((n, 52), np.float32)
        own[:, 0] = 1. if alive is None else alive
        own[:, 2] = (np.asarray(xs) + 100.) / 200.
        own[:, 3] = (np.asarray(zs) + 100.) / 200.
        return own

    def test_hold_when_still_and_lead_along_the_motion(self):
        n = 64
        still = self.rows(np.zeros(n), np.zeros(n))
        moving = self.rows(np.arange(n) * 1., np.zeros(n))    # 10 m/s along +x
        own = np.concatenate([still, moving])
        seat = np.r_[np.zeros(n, int), np.ones(n, int)]
        window = np.r_[np.zeros(n, int), np.ones(n, int)]
        step = np.r_[np.arange(n), np.arange(n)]
        y = G.teacher_goal_labels(own, seat, window, step, BOUNDS)
        self.assertTrue((y[:n - G.LABEL_MIN_HORIZON] == G.GOAL_HOLD).all())
        self.assertTrue((y[n - G.LABEL_MIN_HORIZON + 1:n] == -1).all())
        # Moving 15 m in 1.5 s -> pushed out to 24 m ahead along +x.
        self.assertEqual(y[n], G.goal_of(24., 0., BOUNDS))
        self.assertEqual(y[n + 10], G.goal_of(10. + 24., 0., BOUNDS))
        # Near the window end a 1 s look-ahead is used, then nothing.
        self.assertEqual(y[n + n - G.LABEL_MIN_HORIZON - 1], G.goal_of(n - G.LABEL_MIN_HORIZON - 1 + 24., 0., BOUNDS))
        self.assertEqual(y[2 * n - 1], -1)

    def test_rows_are_matched_by_window_and_step_not_file_order(self):
        n = 40
        own = self.rows(np.arange(n) * 2., np.zeros(n))
        perm = np.random.default_rng(0).permutation(n)
        y = G.teacher_goal_labels(own[perm], np.zeros(n, int), np.zeros(n, int), np.arange(n)[perm], BOUNDS)
        reference = G.teacher_goal_labels(own, np.zeros(n, int), np.zeros(n, int), np.arange(n), BOUNDS)
        np.testing.assert_array_equal(y, reference[perm])

    def test_dead_and_learner_rows_have_no_label(self):
        n = 30
        alive = np.ones(n)
        alive[20:] = 0
        own = self.rows(np.arange(n) * 1., np.zeros(n), alive)
        y = G.teacher_goal_labels(own, np.zeros(n, int), np.zeros(n, int), np.arange(n), BOUNDS)
        self.assertTrue((y[6:] == -1).all())            # the tank is dead 15 steps later
        self.assertTrue((y[:5] >= 0).all())
        y = G.teacher_goal_labels(own, np.zeros(n, int), np.zeros(n, int), np.arange(n), BOUNDS, skip_seats=(0,))
        self.assertTrue((y == -1).all())


class PolicyGoalHeadTests(unittest.TestCase):
    def test_goal_logits_and_checkpoint_compatibility(self):
        from solbreaker.rl.policy import Policy
        torch.manual_seed(0)
        model = Policy()
        self.assertFalse(model.goal_trained)
        x = torch.zeros(2, 3, 10, 32, 32)
        x[:, :, 1, 4, 9] = 1.
        out = model.goal_logits(x, torch.randn(2, 3, 512))
        self.assertEqual(out.shape, (2, 3, G.GOAL_SIZE))
        # A checkpoint from before the goal head loads; other missing keys still fail.
        old = {k: v for k, v in model.state_dict().items() if not k.startswith('goal_')}
        fresh = Policy()
        fresh.load_state_dict(old)
        self.assertFalse(fresh.goal_trained)
        broken = dict(old)
        broken.pop('own_in.weight')
        with self.assertRaises(RuntimeError):
            Policy().load_state_dict(broken)
        model.goal_head_trained.fill_(True)
        again = Policy()
        again.load_state_dict(model.state_dict())
        self.assertTrue(again.goal_trained)

    def test_bc_goal_loss_skips_unlabelled_rows(self):
        from solbreaker.rl import bc
        B, T = 2, 4
        out = {k: torch.zeros(B, T, n, requires_grad=True) for k, n in
               dict(drive=9, target=8, cell=144, sub=16, lead=45, look=48, fire=2, shell=4, consumable=4).items()}
        out['goal'] = torch.zeros(B, T, G.GOAL_SIZE, requires_grad=True)
        y = {k: torch.zeros(B, T, dtype=torch.long) for k in bc.HEADS}
        y['goal'] = torch.full((B, T), -1, dtype=torch.long)
        y['goal'][0, 1] = G.GOAL_HOLD
        _, parts, correct = bc.losses(out, y, torch.ones(B, T, dtype=torch.bool))
        self.assertAlmostEqual(parts['goal'], math.log(G.GOAL_SIZE), places=4)
        self.assertEqual(correct['goal'][1], 1)


@requires_game
class EnvGoalTests(unittest.TestCase):
    def test_goal_action_drives_the_tank_through_the_control_rpc(self):
        from unittest import mock
        from solbreaker.rl import arena_factory
        from solbreaker.rl.env import BlitzEnv, noop_action
        env = BlitzEnv(GAME, shading=False, enemy_shading=False)
        try:
            obs = env.reset(5, 'holland', policy_seats=[(1, 0)])
            self.assertTrue(bool(obs[(1, 0)]['goal_due']))
            self.assertEqual(int(obs[(1, 0)]['goal_current']), G.GOAL_FREE)
            arena = env.match.arena
            own = arena.vehicles[env.match.seats[(1, 0)]]
            cp = arena.base_capture.point.position
            goal = G.goal_of(cp[0], cp[2], arena.map_spec.bounds)
            gx, gz = G.goal_point(goal, arena.map_spec.bounds)
            start = math.hypot(gx - own.pose.position[0], gz - own.pose.position[2])
            calls = []
            real = arena_factory.dispatch_input

            def spy(arena_, account, kind, body, now=None):
                calls.append(kind)
                return real(arena_, account, kind, body, now)

            dues = []
            with mock.patch.object(arena_factory, 'dispatch_input', spy):
                for _ in range(150):
                    obs, *_ = env.step({(1, 0): dict(noop_action(), goal=goal)})
                    dues.append(bool(obs[(1, 0)]['goal_due']))
            self.assertIn(arena_factory.RPC_CONTROL, calls)
            self.assertEqual(int(obs[(1, 0)]['goal_current']), goal)
            self.assertFalse(all(dues))
            end = math.hypot(gx - own.pose.position[0], gz - own.pose.position[2])
            self.assertLess(end, start - 100.)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
