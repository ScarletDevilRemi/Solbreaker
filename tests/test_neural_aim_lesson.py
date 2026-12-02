from collections import Counter
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from solbreaker.neural_aim_lesson import _generate, _interior, _teacher


class AimLessonTests(unittest.TestCase):
    def test_connected_core_ignores_singletons_strips_and_diagonal_contact(self):
        grid = np.zeros((5, 7), bool)
        grid[1:4, 1:4] = True
        grid[4, 4:] = True
        chosen, region = _interior(grid)
        self.assertEqual(chosen, (2, 2))
        self.assertEqual(len(region), 9)
        self.assertNotIn((4, 4), region)
        grid[:] = False
        grid[2, :] = True
        self.assertEqual(_interior(grid), (None, set()))

    def test_centered_and_off_center_in_one_tile_and_other_game_states(self):
        a = np.ones((5, 7), bool)
        empty = ~a
        board = dict(tiles=[empty, a], origins=[(5, 24), (86, 29)], selected=1, near=True)
        goal, _, region = _teacher(board, (0, 0), ready=True)
        self.assertEqual(len(region), 35)
        x, y = goal
        for dx, ready, expected in [(0, True, 1), (1, True, 1), (3, True, 0), (0, False, 0)]:
            with self.subTest(offset=dx, ready=ready):
                expected_goal, click, _ = _teacher(board, (x + dx, y), ready)
                self.assertEqual((expected_goal, click), (goal, expected))
        self.assertEqual(_teacher(dict(board, selected=0), goal, True)[:2], (None, 0))
        self.assertEqual(_teacher(dict(board, selected=None), goal, True)[:2], (None, 0))
        self.assertEqual(_teacher(dict(board, near=False), goal, True)[:2], (None, None))

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'optional game view export dependency')
    def test_generated_groups_are_reproducible_isolated_and_labels_match_decoder(self):
        from solbreaker.neural_player_view import iter_segments

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            one, rows = _generate(root / 'a', 1234, 12)
            repeat, _ = _generate(root / 'b', 1234, 12)
            _, validation = _generate(root / 'c', 2345, 12)
            self.assertEqual(one.read_bytes(), repeat.read_bytes())
            for key in ('frame', 'board'):
                self.assertFalse({r[key] for r in rows} & {r[key] for r in validation})
            counts = Counter()
            for example, row in zip(iter_segments(one), rows, strict=True):
                self.assertEqual(example['source'], 'synthetic')
                self.assertEqual(example['recording_id'], row['board'])
                self.assertEqual(len(example['rgb']), 1)
                self.assertFalse(example['target_valid'][0])
                self.assertFalse(example['drive_valid'][0])
                self.assertEqual(example['aim_valid'][0], row['goal'] is not None)
                self.assertEqual(example['fire_valid'][0], row['click'] is not None)
                if row['click'] is not None:
                    self.assertEqual(example['fire'][0], row['click'])
                counts[row['click']] += 1
            self.assertEqual(dict(counts), {0: 31, 1: 18, None: 2})
            self.assertEqual(len(json.loads(one.read_bytes())['segments']), 51)
