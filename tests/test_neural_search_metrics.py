import unittest

import numpy as np

from solbreaker.neural_search_metrics import search_metrics


class SearchMetricsTests(unittest.TestCase):
    def room(self):
        obs = np.zeros((5, 7, 130), np.float32)
        alive = np.ones((5, 7), bool)
        actions = np.zeros((5, 7), np.int64)
        mask = np.ones((5, 7, 9), bool)
        return dict(obs=obs, alive=alive, actions=actions, mask=mask)

    def test_opening_ends_at_first_personal_sighting(self):
        data = self.room()
        data['obs'][2, 0, 15] = 1/7
        data['obs'][1, 0, 6:8] = 3/256, 4/256
        data['actions'][1, 0] = 1
        data['alive'][1:, 1] = False
        data['mask'][0, 3, 1:] = False
        metrics = search_metrics(data, 4)
        self.assertEqual(metrics['first_observed_contact_s'], 8.)
        self.assertEqual(metrics['opening_move_decisions'], 1)
        self.assertEqual(metrics['opening_hold_decisions'], 12)
        self.assertEqual(metrics['opening_legal_move_opportunities'], 12)
        self.assertEqual(metrics['opening_sampled_displacement_m'], 5.)
        self.assertEqual(metrics['opening_living_seat_intervals'], 6)
        self.assertEqual(metrics['seats_ever_observed_contact'], 1)
        self.assertEqual(metrics['post_contact_blind_seat_decisions'], 17)

    def test_no_sighting_and_clipped_map_offsets(self):
        data = self.room()
        data['obs'][0, 0, 6] = -2.
        result = search_metrics(data, 4)
        self.assertIsNone(result['first_observed_contact_s'])
        self.assertEqual(result['opening_seat_decisions'], 35)
        self.assertEqual(result['opening_living_seat_intervals'], 28)
        self.assertEqual(result['opening_displacement_intervals'], 27)
        self.assertEqual(result['opening_sampled_displacement_m'], 0.)
        self.assertEqual(result['post_contact_blind_seat_decisions'], 0)
        data['obs'][0, 2, 15] = 2/7
        initial = search_metrics(data, 4)
        self.assertEqual(initial['first_observed_contact_s'], 0.)
        self.assertEqual(initial['opening_living_seat_intervals'], 0)
