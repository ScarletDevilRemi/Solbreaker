from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.bot_position_policy import WIDTH
from solbreaker.train_bot_path import _route_error, fit, main
from solbreaker.train_bot_position import RecordedDestinations


class PathTrainingTests(unittest.TestCase):
    def test_early_route_can_favor_a_different_destination_than_the_endpoint(self):
        sample = RecordedDestinations(
            np.zeros(2), np.zeros(2), np.array([0., 12.]), np.array([[20., 0.], [0., 20.]]),
            np.zeros((2, WIDTH)), False, np.array([[12., 0.], [12., 0.], [0., 12.]]))
        self.assertEqual(_route_error(sample, 'path').argmin(), 0)
        self.assertEqual(_route_error(sample, 'endpoint').argmin(), 1)

    def test_holdout_excludes_a_second_copy_of_the_same_geometry_and_every_label_on_it(self):
        with TemporaryDirectory() as td:
            directory = Path(td)
            for name in ('train', 'held', 'weather'):
                (directory / name).write_bytes(b'first' if name == 'train' else b'second')
            board = SimpleNamespace(axes=np.eye(2), flag=np.array([35., 30.]),
                                    bounds=(np.array([-100., -100.]), np.array([100., 100.])),
                                    base=np.zeros(2), span=100.)
            def spec(_game, key):
                return SimpleNamespace(geometry_path=directory/key)

            track = [[t, float(t), 0.] for t in range(31)]
            owner = dict(id='a', map='train', team=1, evidence={'period_start':0.},
                         shots=[], segments=[track], context=[[None]*len(track)])
            other = dict(id='b', map='weather')
            records = dict(schema=1, matches=[owner, other])
            with (patch('solbreaker.train_bot_path.load_map_spec', side_effect=spec),
                  patch('solbreaker.train_bot_path.PublicMap.from_spec', return_value=board),
                  patch('solbreaker.train_bot_path.MapTerrain', return_value=SimpleNamespace(height=lambda x,z:0.))):
                model, counts = fit(directory, records, hold_out=['held'])
                owner['shots'] = [15., 16., 21.]
                only, partition = fit(directory, records, split={'train':['a'],'tune':['b'],'test':[]})
                self.assertEqual(counts, partition)
                self.assertEqual(set(counts), {'a'})
                self.assertGreater(counts['a'], 0)
                self.assertGreater(np.linalg.norm(model.weights), 0.)
                np.testing.assert_array_equal(model.weights, only.weights)
                with self.assertRaisesRegex(ValueError, 'No recorder'):
                    fit(directory, records, hold_out=['held', 'train'])
                with self.assertRaisesRegex(ValueError, 'disjoint'):
                    fit(directory, records, split={'train':['a'],'tune':['a'],'test':['b']})

    def test_malformed_split_cannot_silently_fit_the_full_dataset(self):
        with TemporaryDirectory() as td:
            directory = Path(td)
            tracks, report, out = (directory / name for name in ('tracks.json','split.json','out.json'))
            tracks.write_text(json.dumps({'schema':1,'matches':[]}))
            report.write_text(json.dumps({'split':None}))
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()), patch('solbreaker.train_bot_path.fit') as trainer:
                main(['--game',td,'--trajectories',str(tracks),'--split-report',str(report),'--output',str(out)])
            trainer.assert_not_called()
            self.assertFalse(out.exists())

    def test_oversized_coordinate_reports_a_training_error_before_writing(self):
        with TemporaryDirectory() as td:
            directory = Path(td)
            tracks, out = directory/'tracks.json', directory/'out.json'
            bad = dict(id='game', map='train', team=1, evidence={'period_start':0.},
                       shots=[], segments=[[[0., 10**400, 1.]]], context=[[None]])
            tracks.write_text(json.dumps({'schema':1, 'matches':[bad]}))
            errors = StringIO()
            with (self.assertRaises(SystemExit), redirect_stderr(errors),
                  patch('solbreaker.train_bot_path.resolve_resource_root', return_value=directory),
                  patch('solbreaker.train_bot_path.load_map_spec'),
                  patch('solbreaker.train_bot_path.PublicMap.from_spec'),
                  patch('solbreaker.train_bot_path.MapTerrain')):
                main(['--game',td,'--trajectories',str(tracks),'--all-games','--output',str(out)])
            self.assertIn('Path training failed', errors.getvalue())
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
