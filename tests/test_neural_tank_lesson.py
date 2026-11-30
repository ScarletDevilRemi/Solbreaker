from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec('torch') and find_spec('PIL'), 'optional neural / player-view dependencies')
class TankLessonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_reticle_and_camera_labels_repeat_on_independent_seat_frames(self):
        import torch
        from solbreaker.neural_tank_lesson import PROTOCOL, DELTAS, _cases, _forward, _measure
        from solbreaker.neural_tank_policy import TankPolicy
        with TemporaryDirectory() as tmp:
            cases = _cases(Path(tmp) / 'known', PROTOCOL['diagnostic_seed'], 4, diagnostic=True)
        self.assertEqual(tuple(cases.reticle.shape), (16, 3, 72, 72))
        self.assertEqual(int(cases.fire.sum()), 8)
        self.assertGreater(int((cases.reticle[0] != cases.reticle[2]).sum()), 0)
        np.testing.assert_array_equal(DELTAS[cases.camera[0].numpy()], [0, 0])
        self.assertIn(abs(int(DELTAS[cases.camera[2, 0]])), (3,))
        policy = TankPolicy(seed=313)
        a = _forward(policy, cases, [0, 2])
        b = _forward(policy, cases, [2, 0])
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y.flip(0))
        result = _measure(policy, cases)
        self.assertEqual(result['counts']['labelled_button'], 16)
        self.assertEqual(result['counts']['labelled_camera'], 16)
        self.assertEqual(result['counts']['retain_cursor_exact'], 16)

    def test_balanced_sampler_excludes_unknowns_and_includes_all_labels(self):
        from solbreaker.neural_tank_lesson import _cases, _schedule, PROTOCOL
        with TemporaryDirectory() as tmp:
            cases = _cases(Path(tmp) / 'training', PROTOCOL['train_seed'], 12)
        first = next(iter(_schedule(cases)))
        labels = cases.fire[first].numpy()
        self.assertEqual((np.count_nonzero(labels == 1), np.count_nonzero(labels == 0)), (16, 16))
