import unittest

import numpy as np

from solbreaker.bot_navigation import Navigation


class UnreachableRegionTests(unittest.TestCase):
    @staticmethod
    def grid(blocked):
        rows, columns = blocked.shape
        return Navigation((0, 0, columns, rows), np.zeros(blocked.shape), blocked, cell=1.)

    def partition(self):
        blocked = np.zeros((6, 10), dtype=bool)
        blocked[:, 5] = True
        return self.grid(blocked)

    @staticmethod
    def start(grid, start, goal, *, actor=1, blocked=()):
        return grid.request(actor, grid.point(start), grid.point(goal), blocked=blocked, restart=True)

    def finish(self, grid, start, goal, *, actor=1, blocked=(), budget=7):
        search = self.start(grid, start, goal, actor=actor, blocked=blocked)
        while grid.queue:
            grid.step(budget)
        return search

    def test_directed_exhaustion_only_rules_out_leaving_the_proven_set(self):
        grid = self.grid(np.zeros((1, 7), dtype=bool))
        # Only positive X edges are legal to actor 1.
        grid.actor_climb_edges[1] = np.ones(7, dtype=np.uint8)
        original = self.finish(grid, 3, 0)
        self.assertTrue(original.done)
        self.assertGreater(original.expanded, 0)
        self.assertFalse(original.path)
        self.assertFalse(original.costs)

        excluded = self.finish(grid, 4, 0)
        self.assertTrue(excluded.done)
        self.assertEqual(excluded.expanded, 0)
        # Both ends inside a closed set need a real search, in each direction.
        self.assertGreater(self.finish(grid, 6, 4).expanded, 0)
        self.assertTrue(self.finish(grid, 3, 6).path)
        self.assertTrue(self.finish(grid, 0, 6).path)
        self.assertTrue(self.finish(grid, 4, 0, actor=2).path)

    def test_cached_failure_obeys_queue_order_and_budget_during_compaction(self):
        grid = self.partition()
        self.finish(grid, 0, 9, budget=1)
        pending = grid._unreachable.pending
        self.assertIsNotNone(pending)
        original_count = len(pending.remaining)
        self.assertEqual(grid.step(0), 0)
        self.assertEqual(grid.step(3), 3)
        self.assertEqual(len(pending.remaining), original_count - 3)
        self.start(grid, 6, 9, actor=2)
        cached = self.start(grid, 0, 8)
        self.assertFalse(cached.done)
        self.assertEqual(grid.step(1), 1)
        self.assertFalse(cached.done)
        self.assertEqual(grid.step(1), 1)
        self.assertTrue(cached.done)
        self.assertEqual(cached.expanded, 0)
        self.assertFalse(cached.frontier or cached.costs or cached.parents)
        self.assertIs(grid.request(1, grid.point(0), grid.point(8)), cached)
        self.assertEqual(grid.stats['reused_failures'], 1)

        while grid.queue or grid._unreachable.pending is not None:
            self.assertLessEqual(grid.step(8), 8)
        self.assertFalse(pending.remaining)
        self.assertTrue(pending.contains(0))
        self.assertEqual(self.finish(grid, 3, 8).expanded, 0)

    def test_destroying_a_barrier_invalidates_pending_and_published_proofs(self):
        for finish_first in (True, False):
            with self.subTest(finish_first=finish_first):
                grid = self.partition()
                barrier = np.arange(5, grid.nx * grid.nz, grid.nx)
                grid.base.ravel()[barrier] = False
                grid.counts.ravel()[barrier] = 1
                grid.breakables[87] = barrier
                if finish_first:
                    self.finish(grid, 0, 9)
                search = self.start(grid, 0, 8)
                if not finish_first:
                    grid.step(3)
                grid.refresh([87])
                self.assertNotEqual(search.origin_generation, grid.generation)
                while grid.queue:
                    grid.step()
                self.assertFalse(grid._unreachable.regions)
                self.assertTrue(self.finish(grid, 0, 8).path)
                self.assertEqual(grid.stats['reused_failures'], 0)

    def test_partial_and_transient_failures_never_publish(self):
        grid = self.partition()
        grid.MAX_SEARCH_NODES = 5
        self.finish(grid, 0, 9)
        self.assertFalse(grid._unreachable.regions)

        grid = self.grid(np.zeros((1, 10), dtype=bool))
        grid.MAX_PATH_NODES = 1
        self.finish(grid, 0, 9)
        self.assertFalse(grid._unreachable.regions)

        grid = self.partition()
        self.start(grid, 0, 9)
        grid.step(2)
        grid.cancel(1)
        self.assertFalse(grid._unreachable.regions)
        self.finish(grid, 0, 9, blocked={1})
        self.assertFalse(grid._unreachable.regions)
        self.assertTrue(self.finish(grid, 0, 2).path)
        self.finish(grid, 0, 9)
        self.assertFalse(grid._unreachable.regions)

    def test_chassis_profiles_and_local_bans_do_not_share_proofs(self):
        for field, replacement in (
            ('actor_climb_edges', np.full(60, 255, np.uint8)),
            ('actor_terrain_cells', np.ones(60, dtype=bool)),
            ('actor_climb_costs', bytes([16] * 480)),
        ):
            with self.subTest(field=field):
                grid = self.partition()
                self.finish(grid, 0, 9)
                self.assertGreater(self.finish(grid, 0, 8, blocked={2}).expanded, 0)
                getattr(grid, field)[1] = replacement
                self.assertGreater(self.finish(grid, 0, 7).expanded, 0)
                self.assertEqual(grid.stats['reused_failures'], 0)

    def test_large_sets_are_discarded_and_old_proofs_are_evicted(self):
        grid = self.partition()
        grid._unreachable.MAX_NODES = 3
        self.finish(grid, 0, 9)
        self.assertFalse(grid._unreachable.regions)

        blocked = np.zeros((1, 15), dtype=bool)
        blocked[:, 1::2] = True
        grid = self.grid(blocked)
        for start in (0, 2, 4, 6, 8, 10):
            self.finish(grid, start, 14)
            grid.step()
        self.assertEqual(len(grid._unreachable.regions), grid._unreachable.MAX_REGIONS)
        self.assertEqual(self.finish(grid, 10, 12).expanded, 0)
        self.assertGreater(self.finish(grid, 0, 12).expanded, 0)
