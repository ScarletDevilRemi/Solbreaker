"""Teacher recorder: all-stock labels from client views, and the DAgger learner override."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

GAME = os.environ.get('SOLBREAKER_GAME', '/Applications/World of Tanks Blitz.app/Contents/Resources')
requires_game = unittest.skipUnless(Path(GAME).exists(), 'game resources not installed')


@requires_game
class TeacherTests(unittest.TestCase):
    def test_recorded_file_has_only_client_fields_and_valid_labels(self):
        from solbreaker.rl.env import ACTION_SIZES
        from solbreaker.rl.teacher import HEADS, collect_game
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'g.npz'
            summary = collect_game(GAME, 'rudniki', 7, None, path, max_steps=80, window=16, period=32)
            self.assertGreater(summary['decisions'], 0)
            with np.load(path) as z:
                fields = set(z.files)
                self.assertEqual({f for f in fields if not f.startswith(('label_', 'meta_'))},
                                 {'own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map_dynamic',
                                  'shading', 'enemy_shading', 'static_map', 'summary'})
                for head in HEADS:
                    y = z['label_' + head]
                    self.assertTrue(((y >= 0) & (y < ACTION_SIZES[head])).all(), head)
                # A target label always names an enemy that the seat's view could target.
                target = z['label_target']
                mask = z['enemy_mask']
                picked = target > 0
                self.assertTrue(mask[picked, target[picked] - 1].all())

    def test_scripted_strategy_teacher_records_valid_labels(self):
        from solbreaker.rl.env import ACTION_SIZES
        from solbreaker.rl.teacher import HEADS, collect_game
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'g.npz'
            summary = collect_game(GAME, 'fort', 7, None, path, max_steps=80, window=16, period=32,
                                   strategy='win-seeking-pilot')
            self.assertGreater(summary['decisions'], 0)
            with np.load(path) as z:
                for head in HEADS:
                    y = z['label_' + head]
                    self.assertTrue(((y >= 0) & (y < ACTION_SIZES[head])).all(), head)

    def test_learner_seats_are_driven_by_the_learner_and_labelled_by_the_teacher(self):
        from solbreaker.rl.env import DRIVE_FLAGS
        from solbreaker.rl.teacher import TeacherRecorder
        env = TeacherRecorder(GAME, cache_resources=False)
        try:
            seats = [(1, s) for s in range(7)]
            env.reset(11, 'rudniki', None, learner_seats=seats)
            arena = env.match.arena
            shots = []
            labels_seen = 0
            for step in range(60):
                actions = {seat: dict(drive=2, target=0, look=8, fire=0) for seat in seats}   # reverse, look back
                obs, labels, done, info = env.step(actions, observe=seats)
                for seat in seats:
                    bot = arena.vehicles[env.match.seats[seat]]
                    if bot.alive:
                        self.assertEqual(bot.flags & 15, DRIVE_FLAGS[2])
                        labels_seen += seat in labels
                if done:
                    break
            self.assertGreater(labels_seen, 0)
            # The teacher drives forward out of spawn; the learner reverses. Labels follow the teacher.
            drives = [labels[s]['drive'] for s in seats if s in labels]
            self.assertTrue(any(d != 2 for d in drives))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
