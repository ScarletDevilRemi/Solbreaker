import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.bot_position_agreement import _errors, _verify_sources, compare, main
from solbreaker.bot_position_policy import PositionPolicy, WIDTH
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

    def test_direct_and_bound_prior_receipts_at_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base/'wotblitz.exe').touch()
            (base/'model').write_bytes(PositionPolicy(np.zeros(WIDTH)).to_bytes())
            (base/'tracks').write_text('{"matches":[]}')
            (base/'split').write_text('{"split":{"train":[],"tune":[],"test":[]}}')
            def digest(name):
                return sha256((base/name).read_bytes()).hexdigest()
            direct = dict(model_sha256=digest('model'), development=[dict(model_sha256='imitation')],
                          input_sha256=dict(trajectories=digest('tracks'), split_report=digest('split')))
            (base/'direct').write_text(json.dumps(direct))
            common = ['--game', directory, '--model', str(base/'model'), '--trajectories', str(base/'tracks'),
                      '--report', str(base/'split'), '--output', str(base/'out')]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(common+['--position-report', str(base/'direct')]), 0)
            self.assertNotIn('prior_position_report', json.loads((base/'out').read_bytes())['source_sha256'])
            (base/'model').write_bytes(PositionPolicy(np.ones(WIDTH)).to_bytes())
            origins = dict(first_model='matched_first_training_report', first_training_report_sha256=digest('direct'),
                           imitation='matched_imitation_checkpoint_in_first_training_report')
            seat = dict(schema='solbreaker-seat-position-v1', model_sha256=digest('model'), model_origins=origins,
                        input_sha256=dict(split_report=digest('split'), first_model=direct['model_sha256'],
                                          imitation='imitation'))
            (base/'seat').write_text(json.dumps(seat))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(common+['--position-report', str(base/'seat'),
                                              '--prior-position-report', str(base/'direct')]), 0)
            result = json.loads((base/'out').read_bytes())
            self.assertEqual(result['source_sha256']['prior_position_report'], digest('direct'))
            self.assertEqual(result['model_origins'], origins)

    def test_chained_receipt_checks_all_model_and_data_links(self):
        prior = dict(model_sha256='first', input_sha256=dict(trajectories='tracks', split_report='split'),
                     development=[dict(model_sha256='imitation')])
        raw = json.dumps(prior).encode()
        sources = dict(model='seat', trajectories='tracks', split_report='split',
                       prior_position_report=sha256(raw).hexdigest())
        inputs = dict(first_model='first', imitation='imitation', split_report='split')
        origins = dict(first_model='matched_first_training_report', first_training_report_sha256=sha256(raw).hexdigest())
        seat = dict(schema='solbreaker-seat-position-v1', model_sha256='seat', input_sha256=inputs, model_origins=origins)
        for field in sources:
            with self.subTest(field=field), self.assertRaises(ValueError):
                _verify_sources(seat, dict(sources, **{field: 'different'}), raw)
        for field in inputs:
            with self.subTest(field=field), self.assertRaises(ValueError):
                _verify_sources(dict(seat, input_sha256=dict(inputs, **{field: 'different'})), sources, raw)
        with self.assertRaisesRegex(ValueError, 'does not bind'):
            _verify_sources(dict(seat, model_origins={'first_model': 'external_checkpoint_unverified'}), sources, raw)
        with self.assertRaisesRegex(ValueError, 'Supply'):
            _verify_sources(seat, sources, None)
        with self.assertRaisesRegex(ValueError, 'only'):
            _verify_sources(prior, dict(sources, model='first'), raw)
        for field in ('model', 'trajectories', 'split_report'):
            with self.subTest(direct=field), self.assertRaises(ValueError):
                _verify_sources(prior, {**sources, 'model': 'first', field: 'different'}, None)
