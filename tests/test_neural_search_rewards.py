import unittest

import numpy as np

from solbreaker.neural_arena import EGO
from solbreaker.neural_search_rewards import CONTACT_CREDIT, COVERAGE_CREDIT, FADE_GAMES, discovery_credit


def episode(frames):
    obs = np.zeros((frames, 7, len(EGO)), np.float32)
    alive = np.ones((frames, 7), bool)
    rewards = np.zeros(frames, np.float32)
    rewards[-1] = .05
    obs[:, :, EGO.index('elapsed_fraction')] = np.linspace(0, 1, frames)[:, None]
    return dict(obs=obs, alive=alive, rewards=rewards)


class SearchRewardsTests(unittest.TestCase):
    def test_transition_alignment_stops_at_contact_and_preserves_raw_rewards(self):
        raw = episode(6)
        raw['obs'][1:3, 0, EGO.index('map_x')] = .14
        raw['obs'][2:, 0, EGO.index('visible_count_over_7')] = 1/7
        raw['obs'][3:, :, EGO.index('map_x')] = -.5
        shaped, stats = discovery_credit(raw, 0)
        self.assertAlmostEqual(shaped['rewards'][0], COVERAGE_CREDIT / 8)
        self.assertAlmostEqual(shaped['rewards'][1], CONTACT_CREDIT * .8)
        np.testing.assert_array_equal(shaped['rewards'][2:], raw['rewards'][2:])
        np.testing.assert_array_equal(raw['rewards'][:-1], 0)
        self.assertEqual(stats['new_cells_credited'], 1)
        self.assertTrue(stats['sampled_contact'])

    def test_only_distinct_team_cells_pay_and_the_curriculum_expires(self):
        raw = episode(24)
        raw['obs'][:, :, EGO.index('map_z')] = np.linspace(-1, 1, 24)[:, None]
        raw['obs'][1::2, 1:, EGO.index('map_z')] = -1
        full, stats = discovery_credit(raw, 0)
        self.assertAlmostEqual(np.sum(full['rewards'] - raw['rewards']), COVERAGE_CREDIT)
        self.assertEqual(stats['new_cells_credited'], 8)
        half, _ = discovery_credit(raw, FADE_GAMES // 2)
        np.testing.assert_allclose((full['rewards'] - raw['rewards']) / 2, half['rewards'] - raw['rewards'])
        expired, _ = discovery_credit(raw, FADE_GAMES)
        np.testing.assert_array_equal(expired['rewards'], raw['rewards'])

    def test_initial_sight_dead_seats_and_revisits_cannot_pay_again(self):
        raw = episode(7)
        raw['alive'][:, 0] = False
        raw['obs'][:, 0, EGO.index('visible_count_over_7')] = 1
        raw['obs'][1::2, :, EGO.index('map_x')] = -.6
        _, stats = discovery_credit(raw, 10)
        self.assertEqual(stats['new_cells_credited'], 1)
        self.assertFalse(stats['sampled_contact'])
        raw['obs'][0, 1, EGO.index('visible_count_over_7')] = 1
        shaped, stats = discovery_credit(raw, 0)
        np.testing.assert_array_equal(shaped['rewards'], raw['rewards'])
        self.assertEqual(stats['contact_reward'], 0)
        self.assertLess(CONTACT_CREDIT + COVERAGE_CREDIT, .05)
