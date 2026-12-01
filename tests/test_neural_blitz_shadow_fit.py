from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.test_neural_blitz_choice_fit import choice, native_game
from solbreaker import neural_blitz_shadow_fit as shadow


def example(path, seed, model_sha):
    path.mkdir()
    data = native_game(seed / 100)
    # Shadow collection records only witnessed positive choices on multi-option frames.
    data['teacher_actions'][0] = 2
    data['teacher_actions'][1:4] = -1
    data.pop('teacher_valid')
    np.savez(path / 'choices.npz', **data)
    raw = (path / 'choices.npz').read_bytes()
    receipt = dict(format='solbreaker-native-shadow-choices-v1', case=dict(map='rock', seed=seed, lineup=1, side=2),
                   weight_sha256=model_sha, choices_sha256=sha256(raw).hexdigest(), frames=5,
                   counts=dict(multi_option_nominations=14, with_previous=14, proposed_legal_at_observation=14),
                   sources={'simulator':'a' * 64}, game_build_sha256='b' * 64, game_assets_sha256='c' * 64)
    (path / 'room.json').write_text(json.dumps(receipt))
    return receipt


class ShadowFitTests(unittest.TestCase):
    def test_receipts_split_and_visible_previous_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = choice.CombatPolicy()
            source = root / 'model.npz'
            parent.save(source)
            model_sha = sha256(source.read_bytes()).hexdigest()
            first, second = root / 'first', root / 'second'
            example(first, 1, model_sha)
            receipt = example(second, 2, model_sha)
            groups, manifest, _ = shadow.read_splits([first], [second], model_sha)
            self.assertEqual(manifest['validation'][0]['frames'], 5)
            scores = shadow.stick_switch(groups['validation'], parent, parent)
            self.assertEqual((scores['stock_stick'], scores['stock_switch']), (7, 7))
            self.assertEqual(scores['conditional_slot_changed'], 0)
            self.assertEqual(scores['parent']['stick'] + scores['parent']['switch'], 14)
            self.assertEqual(scores['parent'], scores['candidate'])
            self.assertEqual(scores['all_previous_greedy_action_changed'], 0)
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                shadow.read_splits([first], [first], model_sha)
            for changed, expected in ((dict(weight_sha256='other'), 'frozen parent'),
                                      (dict(choices_sha256='other'), 'batch'), (dict(frames=3), 'Frame'),
                                      (dict(sources={}), 'mixed source')):
                (second / 'room.json').write_text(json.dumps(dict(receipt, **changed)))
                with self.assertRaisesRegex(ValueError, expected):
                    shadow.read_splits([first], [second], model_sha)
