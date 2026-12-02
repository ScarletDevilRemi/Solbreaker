import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from solbreaker import neural_blitz_combat_teacher as teacher


class NativeTeacherTests(unittest.TestCase):
    def test_holdout_is_independent_of_training_size(self):
        def validation(rooms):
            return [c for c in rooms if c['split'] == 'validation']
        rooms = teacher.schedule(61, 24, 8)
        self.assertEqual(validation(rooms), validation(teacher.schedule(61, 10, 8)))
        self.assertEqual(len(rooms), len({c['seed'] for c in rooms}))
        for split in ('train', 'validation'):
            subset = [c for c in rooms if c['split'] == split]
            self.assertEqual({c['map'] for c in subset}, set(teacher.MAPS))
            self.assertEqual({c['side'] for c in subset}, {1, 2})
            self.assertEqual({c['lineup'] for c in subset}, {0, 1})

    def test_saved_receipts_only_count_witnessed_multi_option_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seen = []

            def game(_game, arena, seed, lineup, side, policy):
                self.assertEqual(policy, 'stock')
                seen.append(seed)
                receipt = dict(native={'physics': 'native'}, winner=1, entry=[], entry_sha256='entry',
                               case=dict(map=arena, seed=seed, lineup=lineup, side=side))
                mask = np.zeros((1, 7, 8), bool)
                mask[:, :, :2] = True
                mask[:, :3, 2] = True
                episode = dict(obs=np.zeros((1, 7, 26)), alive=np.ones((1, 7), bool), mask=mask,
                               teacher_actions=np.array([[2, 0, -1, 1, 0, 0, 0]]))
                return receipt, episode

            def run(worker, jobs, workers, on_result):
                for i, job in enumerate(jobs):
                    on_result(i, worker(job))

            cases = teacher.schedule(17, 1, 1)
            with (patch.object(teacher, 'collect_game', game), patch.object(teacher, 'check_entry'),
                  patch.object(teacher, 'resolve_resource_root', return_value=root),
                  patch.object(teacher, '_asset_paths', return_value=[]),
                  patch.object(teacher, '_isolated_map', run)):
                teacher.collect(root, root, cases, 1)
                self.assertEqual(json.loads((root / 'summary.json').read_bytes())['multi_option_submissions'],
                                 {'train': 1, 'validation': 1})
                teacher.collect(root, root, cases, 1)
                self.assertEqual(len(seen), 2)
                (root / 'validation' / '0000.npz').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    teacher.collect(root, root, cases, 1)
