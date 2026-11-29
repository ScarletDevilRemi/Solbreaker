from collections import Counter
from types import SimpleNamespace as N
import unittest

import numpy as np

from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_navigation import Navigation
from solbreaker.bot_objective_route import ObjectiveRoutes
from solbreaker.bot_orders import Order


class ObjectiveRouteTests(unittest.TestCase):
    def make_map(self, closed=False):
        obstacles = np.zeros((12, 50), dtype=bool)
        if closed:
            obstacles[:, 25] = True
        self.nav = Navigation((0., 0., 50., 12.), np.zeros_like(obstacles), obstacles, cell=1.)
        self.point = CapturePoint((45.5, 0., 6.5), radius=3.)
        self.director = N(navigation=self.nav, arena=N(base_capture=BaseCapture(self.point)))
        self.bot = N(entity_id=29, pose=N(position=(2.5, 0., 6.5)), death_at=None)
        self.ai = N(route_bad_cells={})
        self.capture = Order('capture', self.point.position, 2.)
        self.patrol = Order('patrol', (10.5, 0., 6.5), 2.)
        self.policy = ObjectiveRoutes()
        self.stats = Counter()

    def decide(self, now=1., stock=None):
        return self.policy.order(self.director, self.bot, self.ai, now, self.capture, stock, self.stats)

    def finish_search(self, now=1.):
        for _ in range(20):
            order = self.decide(now)
            if self.policy.plans[29].path:
                return order
        self.fail('small route search did not complete')

    def test_incremental_plan_and_legal_legs(self):
        self.make_map()
        first = self.decide()
        self.assertIs(first, self.capture)
        self.assertFalse(self.policy.plans[29].path)
        leg = self.finish_search()
        self.assertEqual(leg.kind, 'objective_approach')
        for _ in range(10):
            self.assertTrue(self.nav.clear(self.bot.pose.position, leg.goal))
            self.bot.pose.position = leg.goal
            if leg.kind == 'capture':
                break
            leg = self.decide()
        self.assertTrue(self.point.contains(self.bot.pose.position))
        self.assertEqual(self.stats['route_in_circle'], 1)
        self.assertFalse(self.nav.searches)
        self.assertFalse(self.nav.stats['requests'])

    def test_disconnected_goal_releases_driver_only_at_reachable_frontier(self):
        self.make_map(closed=True)
        order = self.finish_search()
        plan = self.policy.plans[29]
        self.assertEqual(order.kind, 'objective_approach')
        self.assertTrue(all(self.nav.traversable(a, b) for a, b in zip(plan.path, plan.path[1:])))
        self.assertEqual(self.nav.point(plan.best), (24.5, 0., 6.5))
        self.bot.pose.position = self.nav.point(plan.best)
        self.assertIs(self.decide(stock=self.patrol), self.patrol)
        self.assertIsNone(self.decide(stock=self.capture))
        self.assertEqual(self.stats['route_to_frontier'], 1)

    def test_directed_actor_limits_and_expiring_local_bans(self):
        self.make_map()
        # Only this actor cannot cross x=15 eastward. Diagonal edges that
        # would cross that boundary are excluded by the same actor mask.
        climb = np.full(self.nav.nx * self.nav.nz, 255, dtype=np.uint8)
        climb[15::self.nav.nx] &= 255 ^ (1 | 16 | 128)
        self.nav.actor_climb_edges[29] = climb
        self.ai.route_bad_cells = {z*self.nav.nx+10: 5. for z in range(self.nav.nz)}
        self.finish_search()
        self.assertEqual(self.nav.point(self.policy.plans[29].best)[0], 9.5)
        self.finish_search(now=6.)
        plan = self.policy.plans[29]
        self.assertEqual(self.nav.point(plan.best)[0], 15.5)
        self.assertTrue(all(self.nav.traversable(a, b, climb_edges=climb) for a, b in zip(plan.path, plan.path[1:])))
        self.nav.generation += 1
        self.finish_search(now=7.)
        self.assertEqual(self.stats['route_plans'], 3)
