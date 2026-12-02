"""Behaviour-cloning metrics and the fire loss (no game data needed)."""
import unittest

import numpy as np


class BcMetricTests(unittest.TestCase):
    def test_fire_metrics_tolerance_and_balance(self):
        from solbreaker.rl.bc import fire_metrics
        y = np.zeros(20, np.int64); y[[5, 12]] = 1
        p = np.zeros(20); p[6] = .9; p[15] = .8             # one shot a step late, one false alarm
        r = fire_metrics([p], [y], .5)
        self.assertEqual(r['recall'], 0.)
        self.assertEqual(r['recall_pm1'], .5)                # shot at 5 matched by fire at 6
        self.assertEqual(r['precision_pm1'], .5)             # fire at 15 has no shot within 1 step
        self.assertAlmostEqual(r['balanced_accuracy'], (0 + 16 / 18) / 2, places=4)
        # Tolerance never crosses chunk boundaries.
        r2 = fire_metrics([p[:6], p[6:]], [y[:6], y[6:]], .5)
        self.assertEqual(r2['recall_pm1'], 0.)

    def test_cell_metrics(self):
        import torch
        from solbreaker.rl.bc import cell_metrics
        from solbreaker.rl.env import GRID, SUB
        logits = torch.zeros(2, GRID * GRID)
        logits[0, 13] = 3; logits[0, 14] = 2; logits[0, 15] = 1   # top1 13, top3 has 15
        logits[1, 0] = 5
        cells = torch.tensor([15, 0]); subs = torch.tensor([0, SUB * SUB - 1])
        top3, dist = cell_metrics(logits, cells, subs)
        self.assertEqual(top3, 2)
        # sample 1: predicted centre (1.5,1.5) vs teacher pixel (3,3)
        self.assertAlmostEqual(float(dist[1]), (2 * 1.5 ** 2) ** .5, places=5)
        # sample 0: predicted cell 13 centre (5.5, 5.5) vs teacher pixel (4, 12)
        self.assertAlmostEqual(float(dist[0]), (1.5 ** 2 + 6.5 ** 2) ** .5, places=5)

    def test_focal_fire_loss_is_finite_and_prefers_correct_logits(self):
        import torch
        from solbreaker.rl.bc import HEADS, losses
        from solbreaker.rl.env import ACTION_SIZES
        y = {k: torch.zeros(1, 4, dtype=torch.long) for k in HEADS}
        y['fire'][0, 1] = 1
        valid = torch.ones(1, 4, dtype=torch.bool)
        def out(sign):
            o = {k: torch.zeros(1, 4, ACTION_SIZES[k]) for k in HEADS}
            o['fire'][..., 1] = sign * (2 * y['fire'].float() - 1) * 3
            return o
        good = losses(out(1), y, valid, fire_loss='focal')[1]['fire']
        bad = losses(out(-1), y, valid, fire_loss='focal')[1]['fire']
        self.assertTrue(np.isfinite(good) and good < bad)


if __name__ == '__main__':
    unittest.main()
