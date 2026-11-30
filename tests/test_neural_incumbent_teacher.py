from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.neural_incumbent_teacher import MovementObserver, Sample, _cases, _counts, collect, project


class IncumbentProjectionTests(unittest.TestCase):
    def setUp(self):
        angles = np.arange(8) * np.pi / 4.
        self.goals = np.zeros((9, 3))
        self.goals[1:, 0] = np.sin(angles) * 24.
        self.goals[1:, 2] = np.cos(angles) * 24.
        self.mask = np.ones(9, bool)

    def path(self, x=lambda t: 0., z=lambda t: 0., driven=False):
        return [Sample(t, x(t), z(t), 1, 0., driven, True) for t in np.arange(17)*.25]

    def label(self, path):
        return project(path, self.goals, self.mask, 16.)[0]

    def test_legal_clear_translation_and_genuine_hold(self):
        east = self.path(lambda t: t*3, driven=True)
        self.assertEqual(self.label(east), 3)
        self.mask[3] = False
        self.assertIsNone(self.label(east))
        self.assertEqual(self.label(self.path()), 0)
        self.assertIsNone(self.label(self.path(driven=True)))
        self.mask[1:] = False
        self.assertIsNone(self.label(self.path()))

    def test_schedule_holds_out_whole_maps_and_balances_sides_and_lineups(self):
        train, held = ['rudniki', 'fort'], ['rock']
        cases = _cases(train, held, 4, 676031)
        self.assertEqual(cases, _cases(train, held, 4, 676031))
        self.assertEqual(len({c['seed'] for c in cases}), 12)
        for key in train + held:
            rows = [c for c in cases if c['map'] == key]
            self.assertEqual({c['split'] for c in rows}, {'train' if key in train else 'validation'})
            self.assertEqual({(c['side'], c['lineup']) for c in rows}, {(1,0), (1,1), (2,0), (2,1)})

    def test_different_scene_names_with_shared_heightmap_are_rejected_before_play(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'heights').write_bytes(b'common terrain')
            def map_spec(_, key):
                g = root / key
                g.write_bytes(key.encode())
                return SimpleNamespace(geometry_path=g, heightmap_path=root / 'heights')
            with patch('solbreaker.map_catalog.load_map_spec', side_effect=map_spec), patch(
                    'solbreaker.resource_source.resolve_resource_root', return_value=root):
                with self.assertRaisesRegex(ValueError, 'Separate physical maps'):
                    collect(root, root/'unused', root/'out', ['first'], ['variant'])
            self.assertFalse((root / 'out').exists())

    def test_doubtful_tracks_stay_unlabeled(self):
        base = self.path(lambda t: t*4)
        for change in ({'generation': 2}, {'time': 4.}, {'eligible':False}, {'x':80.}, {'x':np.nan}):
            changed = list(base)
            changed[5] = changed[5]._replace(**change)
            with self.subTest(change=change):
                self.assertIsNone(self.label(changed))
        self.assertIsNone(self.label(base[:-1]))
        self.assertIsNone(self.label(self.path(lambda t: max(0., t-2.)*3)))
        self.assertIsNone(self.label(self.path(lambda t: t*3, lambda t: t*3*np.tan(np.pi/8))))
        self.assertIsNone(self.label(self.path(lambda t: 4*t if t < 2 else 4*(4-t))))

    def test_exact_decision_boundary_keeps_unlabeled_recurrent_frames_and_only_observes(self):
        from solbreaker.neural_arena import OBS_DIM
        drive = SimpleNamespace(forward=12., reverse=6.)
        tanks = {i: SimpleNamespace(pose=SimpleNamespace(position=(0., 0., 0.)), generation=1, health=10,
                                    alive=True, flags=1, speed=3., definition=SimpleNamespace(drive=drive))
                 for i in range(7)}
        controllers = {i:SimpleNamespace(FORWARD=1, REVERSE=2, LEFT=4, RIGHT=8) for i in tanks}
        arena = SimpleNamespace(started=10., vehicles=tanks, training_bots=controllers, disabled_training_bots=set())
        calls = []
        def perceive(due, now):
            calls.append((due, now))
            return len(calls)
        director = SimpleNamespace(arena=arena, traffic=SimpleNamespace(immobilized=lambda bot: False),
                                   _perceive=perceive, neural_teams={})
        observed = []
        def observe(director, team, now):
            observed.append((len(calls), now))
            obs = np.zeros((7, OBS_DIM), np.float32)
            obs[:, 0] = 1.
            obs[:, 15] = float(bool(calls))
            goals = np.tile(self.goals, (7, 1, 1))
            for i in tanks:
                goals[i] += tanks[i].pose.position
            return obs, np.tile(self.mask, (7,1)), goals
        recorder = MovementObserver(1)
        with patch('solbreaker.neural_arena._seats',return_value=list(tanks)), patch(
                'solbreaker.neural_arena.observation_batch',side_effect=observe):
            recorder.start(director, [])
            for tick in range(1, 301):
                for tank in tanks.values():
                    tank.pose.position = (tick/60*3., 0., 0.)
                self.assertEqual(director._perceive([4,5], 10+tick/60), tick)
        self.assertEqual(observed, [(0, 10.), (240, 14.)])
        self.assertEqual(len(calls), 300)
        self.assertEqual(director.neural_teams, {})
        self.assertTrue(all(tank.flags == 1 and tank.health == 10 for tank in tanks.values()))
        rows = recorder.rows()
        self.assertTrue(rows['alive'].all())
        self.assertTrue((rows['actions'][0] == 3).all())
        self.assertTrue(rows['label_mask'][0].all())
        self.assertFalse(rows['label_mask'][1].any())
        self.assertFalse(rows['obs'][0, :, 15].any())  # Subsequent contact never enters the opening row.
        self.assertTrue(rows['obs'][1, :, 15].all())
        self.assertEqual((_counts(rows)['labels'], _counts(rows)['contact_labels']), (7, 0))
