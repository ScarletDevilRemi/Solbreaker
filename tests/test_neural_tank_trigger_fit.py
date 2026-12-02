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
from solbreaker import neural_tank_trigger_fit as fitter
from solbreaker.neural_tank_policy import TankPolicy


class TriggerFitTests(unittest.TestCase):
    def test_tied_scores_have_prevalence_ap_and_waiting_has_undefined_precision(self):
        y = np.zeros(103, dtype=np.int64)
        y[3] = 1
        logits = np.full(103, -4.)
        threshold, _ = fitter.select_threshold(logits, y)
        m = fitter.metrics(logits, y, threshold)
        self.assertEqual(m['average_precision'], 1/103)
        self.assertEqual(m['predicted_presses'], 0)
        self.assertIsNone(m['precision'])
        self.assertEqual((m['recall'], m['misses']), (0., 1))
        logits[3] = 0.
        threshold, _ = fitter.select_threshold(logits, y)
        m = fitter.metrics(logits, y, threshold)
        self.assertEqual((m['true_presses'], m['false_presses'], m['average_precision']), (1, 0, 1.))

    def test_only_fire_changes_and_test_is_opened_after_export(self):
        before=torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,before)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            parent=TankPolicy(13)
            parent.enable_game_hud()
            initial=root/'parent.npz'
            parent.save(initial)
            data, out = root/'data', root/'fit'
            data.mkdir()
            out.mkdir()
            cases=[dict(seed=i,map=split,lineup=0,split=split) for i,split in enumerate(('train','validation','test'))]
            (data/'plan.json').write_text(json.dumps(dict(cases=cases)))
            seen=[]
            def load(demos,cases,role,policy):
                seen.append(role)
                c = next(case for case in cases if case['split']==role)
                x = torch.zeros(400,226)
                y = torch.zeros(400,dtype=torch.long)
                y[::80]=1
                x[:,7] = y.float()
                return x,y,np.arange(400)%2==0,[dict(case=c,trajectory_sha256='f'*64)]
            with patch.object(fitter,'read_split',side_effect=load):
                fit=fitter.fit(data, initial, out)
                self.assertEqual(fit['changed_heads'], ['fire'])
                self.assertEqual(seen, ['train','validation'])
                result=fitter.holdout(data, initial, out)
            self.assertEqual(seen[-1],'test')
            s=result['student']['all']
            self.assertLess(s['log_loss'],result['prevalence_baseline']['all']['log_loss'])
            self.assertEqual((s['true_presses'],s['false_presses'],s['misses']), (5,0,0))
            self.assertAlmostEqual(s['mean_probability'],5/400,places=4)


if __name__=='__main__':
    unittest.main()
