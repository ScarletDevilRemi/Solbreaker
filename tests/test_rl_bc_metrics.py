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


def _fake_game(path, windows=3, steps=10, seed=0):
    """A tiny per-game file in the teacher's format (shapes shrunk)."""
    from solbreaker.rl.bc import EXTRA, FIELDS, HEADS, META
    from solbreaker.rl.teacher import DYNAMIC_MAP, STATIC_MAP
    rng = np.random.default_rng(seed)
    n = windows * steps
    arrays = dict(own=rng.random((n, 4)).astype(np.float16), allies=rng.random((n, 6, 4)).astype(np.float16),
                  enemies=rng.random((n, 7, 4)).astype(np.float16), enemy_mask=np.ones((n, 7), bool),
                  local_terrain=rng.random((n, 5, 4, 4)).astype(np.float16),
                  map_dynamic=rng.integers(0, 255, (n, len(DYNAMIC_MAP), 4, 4), dtype=np.uint8),
                  shading=rng.integers(0, 4, (n, 8, 8), dtype=np.uint8),
                  enemy_shading=rng.integers(0, 4, (n, 7, 4, 4), dtype=np.uint8))
    assert set(arrays) == set(FIELDS)
    for k in (*HEADS, *EXTRA):
        arrays['label_' + k] = np.zeros(n, np.int16)
    arrays['label_drive'] = np.arange(n, dtype=np.int16) + 100 * seed    # row identity
    arrays['meta_window'] = np.repeat(np.arange(windows), steps).astype(np.int32)
    arrays['meta_step'] = np.tile(np.arange(steps), windows).astype(np.int32)
    arrays['meta_seat'] = np.zeros(n, np.int32)
    arrays['meta_team'] = np.ones(n, np.int32)
    assert {'meta_' + k for k in META} <= set(arrays)
    arrays['static_map'] = rng.random((len(STATIC_MAP), 4, 4)).astype(np.float16)
    np.savez_compressed(path, **arrays)


class GameStreamTests(unittest.TestCase):
    def test_batches_are_contiguous_windows_and_the_buffer_rotates(self):
        import tempfile
        from pathlib import Path
        from solbreaker.rl.bc import GameStream, game_files, split_games
        with tempfile.TemporaryDirectory() as d:
            for g in range(6):
                _fake_game(Path(d) / f'm-{g}.npz', seed=g)
            paths = game_files([d])
            train, held = split_games(paths, .15)
            self.assertEqual(len(held), 1)
            self.assertFalse(set(train) & set(held))
            stream = GameStream(train, 4, np.random.default_rng(0), buffer=2, refresh=1)
            seen = set()
            for _ in range(40):
                obs, labels, valid = stream.batch(5)
                self.assertEqual(obs['own'].shape[:2], (5, 4))
                self.assertEqual(obs['map'].shape[2], 10)
                y = labels['drive']
                for b in range(5):
                    rows = y[b][valid[b]]
                    # Consecutive steps of one window of one game: ids increase by one.
                    self.assertTrue((np.diff(rows) == 1).all())
                    seen.add(int(rows[0]) // 100)
                if stream._thread is not None:
                    stream._thread.join()
            self.assertGreater(len(seen), 2)          # rotation brought in games beyond the first two
            chunks = list(GameStream(held, 4, np.random.default_rng(1), buffer=1).sequential())
            self.assertEqual(len(chunks), 3)


if __name__ == '__main__':
    unittest.main()
