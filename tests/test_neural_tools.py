import unittest

import numpy as np

from solbreaker.neural_imitation import motion_label


class ReplayLabelTests(unittest.TestCase):
    def setUp(self):
        self.goals = np.zeros((9, 3))
        for i in range(8):
            phi = np.pi * i / 4
            self.goals[i + 1] = [18 * np.sin(phi), 0.0, 18 * np.cos(phi)]
        self.mask = np.ones(9, bool)
        self.times = np.linspace(10, 14, 41)

    def track(self, dx, dz):
        return [[t, dx * (t - 10), dz * (t - 10)] for t in self.times]

    def test_unambiguous_hold_and_heading(self):
        self.assertEqual(motion_label(self.track(0.0, 0.0), 10.0, self.goals, self.mask), 0)
        self.assertEqual(motion_label(self.track(3.0, 0.0), 10.0, self.goals, self.mask), 3)

    def test_rejects_packet_gap_ambiguous_heading_and_unreachable_goal(self):
        track = self.track(3.0, 0.0)
        self.assertIsNone(motion_label(track[:10] + track[20:], 10.0, self.goals, self.mask))
        self.mask[3] = False
        self.assertIsNone(motion_label(track, 10.0, self.goals, self.mask))
        self.mask[3] = True
        self.assertIsNone(motion_label(self.track(3.0, 3.0 * np.tan(np.pi / 8)), 10.0, self.goals, self.mask))


class CheckpointComparisonTests(unittest.TestCase):
    def test_joint_fit_requires_identical_rooms_and_counts_incumbent_once(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from solbreaker.bot_elo_series import plan_openings, _save
        from solbreaker.neural_compare import compare
        from solbreaker.neural_evaluation import _digest, _opening_key, _seal

        plan = dict(seed=21, cases=plan_openings(['fort'], 21, 1))
        prov = dict(
            entries={_opening_key(c): '5' * 64 for c in plan['cases']},
            engine={},
            game_assets_sha256='2' * 64,
            openings_sha256=_digest(plan),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index, arms in enumerate([('incumbent', 'scripted', 'initial', 'trained'), ('trained',)]):
                target = root / str(index)
                (target / 'artifacts').mkdir(parents=True)
                _save(target / 'openings.json', plan)
                _save(target / 'provenance.json', prov)
                weights = {}
                for arm in arms:
                    model = None
                    if arm in ('initial', 'trained'):
                        data = (arm + str(index)).encode()
                        model = hashlib.sha256(data).hexdigest()
                        weights[arm] = f'artifacts/{model}.policy.npz'
                        (target / weights[arm]).write_bytes(data)
                    for rival in ('stock', 'incumbent'):
                        for i, case in enumerate(plan['cases']):
                            row = dict(
                                case=case,
                                arm=arm,
                                opponent=rival,
                                policy_sha256=model,
                                winner=1,
                                score=float(case['candidate_side'] == 1),
                                entry_sha256='5' * 64,
                                ticks=1,
                                native_steps=14,
                                reason='capture',
                                neural={},
                            )
                            _save(target / f'{arm}-{rival}-{i:03}.json', _seal(row, _digest(prov)))
                _save(target / 'checkpoints.json', weights)
            report = compare(root / '0', [('next', root / '1')])
            self.assertEqual(report['ladder']['games'], 36)
            self.assertEqual(report['paired_against_pilot']['next']['equal'], 8)
            self.assertAlmostEqual(report['ladder']['ratings']['next']['rating'], 100.0)
            _save(root / '1' / 'provenance.json', dict(prov, game_assets_sha256='3' * 64))
            with self.assertRaisesRegex(ValueError, 'identical'):
                compare(root / '0', [('next', root / '1')])


class ExplorationCalibrationTests(unittest.TestCase):
    def test_target_probability_preserves_greedy_options(self):
        import importlib.util

        if not importlib.util.find_spec('torch'):
            self.skipTest('PyTorch required')
        import torch
        from solbreaker.neural_exploration import _scale

        x = torch.tensor([[0.02, 0.3, -1e9], [0.2, 0.05, -0.15]])
        scale, before = _scale(x, 0.8)
        self.assertLess(before, 0.8)
        self.assertGreater(scale, 1.0)
        self.assertAlmostEqual((scale * x).softmax(-1).amax(-1).mean().item(), 0.8, places=5)
        self.assertTrue(torch.equal(x.argmax(-1), (scale * x).argmax(-1)))
        with self.assertRaises(ValueError):
            _scale(x, 0.1)
