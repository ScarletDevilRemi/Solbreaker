from importlib.util import find_spec
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

import torch
from solbreaker import neural_blitz_choice_fit as choice


def native_game(phase=0.):
    obs = np.zeros((5, 7, 26), np.float32)
    obs[:, :, :5] = (1., .6, 1., phase, 1.)
    obs[:, :, 5:11] = (1., .3, 0., 1., .8, 1.)
    mask = np.zeros((5, 7, 8), bool)
    mask[:, :, :3] = True
    # Single-slot submissions, waits and unverified labels do not identify a ranking.
    mask[3, :, 2] = False
    obs[3, :, 8:11] = 0.
    targets = np.tile(np.array([1, 0, -1, 1, 2])[:, None], (1, 7))
    obs[4, :, 5:11] = (1., .8, 1., 1., .3, 0.)
    return dict(obs=obs, mask=mask, alive=np.ones(targets.shape, bool),
                teacher_actions=targets, teacher_valid=targets >= 0)


def splits(root, duplicate=False):
    cases = []
    for i, split in enumerate(('train', 'validation')):
        case = dict(split=split, map='rock', seed=i, index=0)
        cases.append(case)
        path = root / split / '0000.npz'
        path.parent.mkdir()
        if duplicate and i == 1:
            path.write_bytes((root / 'train' / '0000.npz').read_bytes())
        else:
            np.savez(path, **native_game(.1 + i * .7))
        receipt = dict(case=case, sha256=sha256(path.read_bytes()).hexdigest(), multi_option_submissions=14)
        path.with_suffix('.json').write_text(json.dumps(receipt))
    (root / 'plan.json').write_text(json.dumps(dict(format='solbreaker-stock-choice-rooms-v1', cases=cases)))


class ConditionalChoiceTest(unittest.TestCase):
    def test_held_out_score_and_policy_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits(root)
            parent = choice.CombatPolicy()
            path = root / 'parent.npz'
            parent.save(path)
            report = choice.run(path, root, root / 'fit')
            learned = choice.CombatPolicy.load(root / 'fit' / (report['candidate_sha256'] + '.policy.npz'))
            changes = [key for key, v in parent.state_dict().items() if not torch.equal(v, learned.state_dict()[key])]
            self.assertEqual(changes, ['actor.score.2.weight'])
            self.assertEqual(report['validation']['summary']['witnessed_multi_slot'], 14)
            self.assertEqual(report['train']['summary']['opportunities'], 35)
            self.assertLess(report['train']['summary']['candidate']['game_mean_nll'],
                            report['train']['summary']['parent']['game_mean_nll'])
            self.assertLessEqual(report['validation']['summary']['max_nomination_probability_change'],
                                 report['max_nomination_probability_drift_bound'] + 1.e-6)
            room = choice.read_room(root / 'train' / '0000.npz')
            permuted = torch.tensor([0, 2, 1, 3, 4, 5, 6, 7])
            obs = room.obs.clone()
            obs[:, 5:11] = obs[:, [8, 9, 10, 5, 6, 7]]
            expected = choice.logits(learned, room.obs, room.mask)[:, permuted]
            self.assertTrue(torch.allclose(choice.logits(learned, obs, room.mask[:, permuted]), expected))

    def test_invalid_or_shared_game_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits(root, duplicate=True)
            with self.assertRaisesRegex(ValueError, 'Duplicate game'):
                choice.read_splits(root)
            source = root / 'train' / '0000.npz'
            native = native_game()
            native['teacher_actions'][0, 0] = 6
            np.savez(source, **native)
            with self.assertRaisesRegex(ValueError, 'outside the observed choices'):
                choice.read_room(source)
