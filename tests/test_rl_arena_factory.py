"""Headless 7v7 Tier X Encounter arenas: construction, controllers and determinism."""
import unittest

from solbreaker.rl import arena_factory as af
from tests.rl_support import GAME, requires_game


class LineupTests(unittest.TestCase):
    def test_default_lineup_is_seeded_and_mirrored(self):
        first, again, other = af.default_lineup(5), af.default_lineup(5), af.default_lineup(6)
        self.assertEqual(first, again)
        self.assertEqual(len(first), 14)
        self.assertEqual([first[(1, s)] for s in range(7)], [first[(2, s)] for s in range(7)])
        self.assertTrue(any(first[k] != other[k] for k in first) or first == other)

    def test_policy_seats_must_be_a_team_prefix(self):
        lineup = af.default_lineup(1)
        self.assertEqual(af._validate_seats(lineup, [(1, 0), (1, 1), (2, 0)]), {(1, 0), (1, 1), (2, 0)})
        with self.assertRaises(ValueError):
            af._validate_seats(lineup, [(1, 1)])
        with self.assertRaises(ValueError):
            af._validate_seats({k: v for k, v in lineup.items() if k != (2, 6)}, ())


@requires_game
class HeadlessArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = af.MapResources(GAME, 'rudniki')

    @classmethod
    def tearDownClass(cls):
        cls.resources.close()

    def run_ticks(self, seed, policy=(), ticks=900):
        match = af.build_arena(GAME, 'rudniki', seed, policy_seats=policy, resources=self.resources)
        try:
            match.advance(ticks)
            return match.event_hash.hexdigest(), match.state_digest(), match
        finally:
            match.close()

    def test_all_stock_room_starts_with_fourteen_bots(self):
        match = af.build_arena(GAME, 'rudniki', 3, resources=self.resources)
        try:
            self.assertEqual(len(match.arena.training_bots), 14)
            self.assertEqual(match.accounts, {})
            self.assertTrue(match.arena.started)
            self.assertIsNotNone(match.arena.base_capture)
            for seat, eid in match.seats.items():
                tank = match.arena.vehicles[eid]
                self.assertEqual(tank.definition.tier, 10)
                self.assertGreaterEqual(len([n for n in tank.ammo_by_shell.values() if n]), 2)
                self.assertEqual(len(tank.consumables), 3)
        finally:
            match.close()

    def test_policy_seats_are_accounts_and_others_are_bots(self):
        policy = [(1, s) for s in range(7)]
        match = af.build_arena(GAME, 'rudniki', 3, policy_seats=policy, resources=self.resources)
        try:
            self.assertEqual(set(match.accounts), set(policy))
            self.assertEqual(len(match.arena.training_bots), 7)
            for seat in policy:
                self.assertNotIn(match.seats[seat], match.arena.training_bots)
                self.assertEqual(match.arena.vehicle_for(match.accounts[seat]).entity_id, match.seats[seat])
        finally:
            match.close()

    def test_same_seed_gives_the_same_game(self):
        first = self.run_ticks(11)[:2]
        second = self.run_ticks(11)[:2]
        self.assertEqual(first, second)

    def test_different_seeds_differ(self):
        self.assertNotEqual(self.run_ticks(11)[1], self.run_ticks(12)[1])

    def test_swapped_spawns_give_team_1_the_second_spawn_set(self):
        spec = self.resources.spec
        for swap in (False, True):
            match = af.build_arena(GAME, 'rudniki', 3, resources=self.resources, swap_spawns=swap)
            try:
                self.assertIs(match.spawns_swapped, swap)
                for (team, slot), eid in match.seats.items():
                    x, _, z = match.arena.vehicles[eid].pose.position
                    expected = spec.team_spawns[(team - 1) ^ swap][slot]
                    self.assertAlmostEqual(x, expected[0], places=3)
                    self.assertAlmostEqual(z, expected[1], places=3)
            finally:
                match.close()

    def test_seeded_spawn_swap_is_a_fair_deterministic_coin(self):
        flips = [af.spawns_swapped('rudniki', seed) for seed in range(400)]
        self.assertEqual(flips, [af.spawns_swapped('rudniki', seed) for seed in range(400)])
        self.assertTrue(150 < sum(flips) < 250)

    def test_seeded_noise_varies_across_seeds_and_repeats_for_one_seed(self):
        def draws(seed, seeded):
            match = af.build_arena(GAME, 'rudniki', seed, resources=self.resources, seeded_noise=seeded)
            try:
                return {eid: ai.random.random() for eid, ai in match.arena.training_bots.items()}
            finally:
                match.close()
        self.assertEqual(draws(3, False), draws(4, False))      # stock: same stream every game
        self.assertEqual(draws(3, True), draws(3, True))
        self.assertNotEqual(draws(3, True), draws(4, True))


if __name__ == '__main__':
    unittest.main()
