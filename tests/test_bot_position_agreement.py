from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.bot_position_agreement import _errors, compare
from solbreaker.train_bot_position import RecordedDestinations


class PositionAgreementTests(unittest.TestCase):
    def sample(self, future):
        return RecordedDestinations(np.zeros(2), np.array([12., 0.]), np.array(future),
                                    np.array([[30., 0.], [0., 3.]]), np.array([[0.], [1.]]), False)

    def test_selected_destination_stops_at_goal_and_forecasts_use_past_speed(self):
        policy = SimpleNamespace(weights=np.ones(1))
        self.assertEqual(_errors(self.sample([0., 3.]), policy)[0], 0.)
        self.assertEqual(_errors(self.sample([0., 12.]), policy)[0], 9.)
        self.assertEqual(_errors(self.sample([12., 0.]), policy)[1:], [0., 12.])

    def test_long_records_do_not_outvote_short_matches(self):
        policy = SimpleNamespace(weights=np.ones(1))
        ids = ['long', 'short', 'empty']
        records = {'matches': [dict(id=i, map='map', team=1) for i in ids]}
        split = dict(train=[], tune=[], test=ids)
        cases = {'long': [self.sample([0., 3.])] * 8, 'short': [self.sample([0., 12.])], 'empty': []}
        with (patch('solbreaker.bot_position_agreement.load_map_spec'),
              patch('solbreaker.bot_position_agreement.PublicMap.from_spec'),
              patch('solbreaker.bot_position_agreement.MapTerrain'),
              patch('solbreaker.bot_position_agreement.recorded_destinations',
                    side_effect=lambda record, *args, **kwargs: cases[record['id']])):
            r = compare(None, policy, records, split)['summary']['test']
            self.assertEqual((r['windows'], r['matches'], r['scorable']), (9, 3, 2))
            self.assertEqual(r['mean_match_error_m']['position'], 4.5)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                compare(None, policy, records, dict(split, train=['long']))
            with self.assertRaisesRegex(ValueError, 'Missing'):
                compare(None, policy, {'matches': records['matches'][:-1]}, split)
