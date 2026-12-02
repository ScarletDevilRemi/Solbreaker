from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

import torch

from solbreaker.neural_tank_board_teacher import clear_patch
from solbreaker.neural_tank_tile_imitation import (
    BLOCKED_CENTER, COLS, FAMILIES, Board, TileSelector, _baselines, cells, geometry_key,
    load_weights, sample, save_weights, scores, select,
)


class TileImitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_whole_shape_fingerprint_groups_translations_mirrors_and_nonclear_kinds(self):
        one=('.......','.CC....','..C....','.......','.......')
        reflect=('XXXXXXX','???????','XXXXXCC','XXXXXCX','.......')
        different=('.......','.CC....','...C...','.......','.......')
        self.assertEqual(geometry_key(cells(one)),geometry_key(cells(reflect)))
        self.assertNotEqual(geometry_key(cells(one)),geometry_key(cells(different)))
        with self.assertRaises(ValueError):
            cells(('CCD',)*5)

    def test_test_and_special_geometry_are_excluded_from_train(self):
        held=geometry_key(cells(BLOCKED_CENTER))
        used={held}
        train=sample(11,64,used)
        test=sample(12,32,used)
        self.assertEqual(len(used),97)
        self.assertFalse({b.geometry for b in train} & {b.geometry for b in test})
        self.assertNotIn(held,{b.geometry for b in train+test})
        self.assertEqual(set(FAMILIES),{b.family for b in test})
        self.assertEqual(train,sample(11,64,{held}))
        for b in train+test:
            self.assertEqual(divmod(b.center,COLS),clear_patch(b.panel).center)

    def test_raw_argmax_exposes_blocked_errors_and_empty_board_has_no_label(self):
        model=TileSelector()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        panel=('X.C....','.......','.......','.......','.......')
        self.assertEqual(select(panel,model),(0,0))
        self.assertIsNone(select(('???????',)*5,model))
        board=Board('test',panel,2,geometry_key(cells(panel)))
        result=scores([board,board,board],[0,2,1])
        self.assertEqual((result['exact'],result['blocked'],result['background'],result['unknown']),(1,1,1,0))
        self.assertEqual(result['nonclear'],2)
        with self.assertRaises(ValueError):
            scores([board],[36])

    def test_held_fixture_teacher_and_baselines(self):
        board=Board('fixture',BLOCKED_CENTER,2*COLS+1,geometry_key(cells(BLOCKED_CENTER)))
        self.assertEqual(divmod(board.center,COLS),clear_patch(BLOCKED_CENTER).center)
        baselines=_baselines(board)
        self.assertEqual(scores([board],[baselines['board_midpoint']])['blocked'],1)
        for k in ('clear_nearest_centroid','densest_clear_3x3'):
            self.assertEqual(scores([board],[baselines[k]])['nonclear'],0)

    def test_numeric_checkpoint_reproduces_unmasked_cell_logits(self):
        model=TileSelector()
        x=torch.from_numpy(cells(BLOCKED_CENTER)[None])
        expected=model(x)
        self.assertEqual(expected.shape,(1,35))
        torch.nn.functional.cross_entropy(expected,torch.tensor([15])).backward()
        self.assertGreater(float(model.input.weight.grad.abs().sum()),0)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'tiles.npz'
            save_weights(model,path)
            restored=load_weights(path)
            torch.testing.assert_close(restored(x),expected,rtol=0,atol=0)
            path=Path(tmp)/'mismatch.npz'
            np.savez(path,other=np.zeros(1,np.float32))
            with self.assertRaises(ValueError):
                load_weights(path)


if __name__=='__main__':
    unittest.main()
