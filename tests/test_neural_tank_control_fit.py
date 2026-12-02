import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

import torch
from solbreaker import neural_tank_control_fit as fit
from solbreaker.neural_tank_button_imitation import Room
from solbreaker.neural_tank_policy import FAST_HEADS, TankPolicy


class DirectControlFitTests(unittest.TestCase):
    def setUp(self):
        before = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, before)
        rng = np.random.default_rng(31)
        x = torch.tensor(rng.normal(0, .04, (64,226)), dtype=torch.float32)
        labels = torch.full((64,8), -1, dtype=torch.long)
        labels[:,4] = torch.arange(64) % 2
        x[:,0] = labels[:,4] * 2. - 1.
        labels[:,7] = 0  # Only no-use examples on this head.
        labels[5::9,4] = -1
        self.room = Room(x, labels, labels >= 0, torch.full_like(labels, -1), {})

    def test_uncertain_and_single_class_inputs_leave_weights_alone(self):
        x, groups = fit.index_labels([self.room])
        self.assertEqual(fit.trainable_heads(groups), [4])
        self.assertEqual(sum(map(len,groups[4])), int(self.room.valid[:,4].sum()))
        parent = TankPolicy(3)
        known = fit.known_batch(parent, x, groups, [4])['fire']
        self.assertEqual(known['after']['correct'], known['rows'])
        self.assertLess(known['after']['loss'], known['before']['loss'])
        self.room.actions[0,0] = 1
        with self.assertRaisesRegex(ValueError,'masks'):
            fit.index_labels([self.room])

    def test_frozen_recurrent_policy_is_exported_and_holdout_waits_until_after_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p = TankPolicy(9)
            src = root/'parent.npz'
            p.save(src)
            data = root/'rooms'
            data.mkdir()
            cases = [dict(seed=i,map=name,lineup=0,side=1,split=name)
                     for i, name in enumerate(('train','validation','test'))]
            (data/'plan.json').write_text(json.dumps(dict(cases=cases)))
            seen = []
            def rows(demos, cases, split, policy):
                self.assertTrue(policy.actor.game_hud)
                seen.append(split)
                case = next(c for c in cases if c['split'] == split)
                r = self.room
                return [Room(r.features,r.actions,r.valid,r.prior,dict(case=case,entry_sha256='b'*64,trajectory_sha256='a'*64))]
            with patch.object(fit, 'examples', side_effect=rows):
                out = root/'fitted'
                result = fit.fit(data, src, out, epochs=4, steps=8)
                self.assertNotIn('test', seen)
                self.assertEqual(result['changed_heads'], ['fire'])
                self.assertEqual(result['trained_heads'], ['fire'])
                self.assertEqual(result['initial_sha256'], fit.digest(src))
                self.assertTrue(TankPolicy.load(out/'student.npz').actor.game_hud)
                scored = fit.holdout(data, src, out)
                self.assertEqual(seen[-1], 'test')
                self.assertGreater(scored['student']['fire']['pooled']['accuracy'],.95)
                self.assertIsNone(scored['student']['zoom']['pooled']['accuracy'])
                self.assertEqual(set(scored['student']),set(FAST_HEADS))


if __name__ == '__main__':
    unittest.main()
