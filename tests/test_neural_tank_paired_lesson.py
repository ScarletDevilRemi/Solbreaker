from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(find_spec('torch') and find_spec('PIL'), 'optional player-view dependencies')
class PairedButtonTests(unittest.TestCase):
    def test_factorial_keeps_the_existing_view_and_pointer_crop(self):
        import torch
        from solbreaker.neural_tank_lesson import _cases
        from solbreaker.neural_tank_paired_lesson import _boards
        with TemporaryDirectory() as temp:
            root=Path(temp)
            original=_cases(root/'original',729043,4,diagnostic=True)
            paired=_boards(root/'paired',729043,4)
        for b in range(4):
            for old,new in enumerate((0,1,2,3)):
                i,j=b*4+old,b*6+new
                torch.testing.assert_close(original.view[i],paired.view[j],rtol=0,atol=0)
                torch.testing.assert_close(original.reticle[i],paired.reticle[j],rtol=0,atol=0)
                self.assertEqual(original.fire[i],paired.fire[j])
        self.assertEqual(paired.fire.tolist(), [1,1,0,0,0,0]*4)
        self.assertEqual(sum(r['ready'] for r in paired.rows),12)
        self.assertEqual(len({r['frame'] for r in paired.rows}),24)

    def test_same_board_logit_difference_changes_loss_with_unchanged_marginals(self):
        import torch
        from solbreaker.neural_tank_paired_lesson import _loss
        scores=torch.tensor([[7.,7.,6.,-1.,-1.,-1.],[1.,1.,0.,-1.,-1.,-1.]])
        def loss(s):
            return float(_loss(torch.stack((torch.zeros_like(s),s),dim=-1).reshape(-1,2)))
        original=loss(scores)
        scores[:,2]=scores[:,2].flip(0)
        self.assertGreater(loss(scores),original)
        self.assertAlmostEqual(loss(scores),loss(scores.flip(0)),places=6)


if __name__=='__main__':
    unittest.main()
