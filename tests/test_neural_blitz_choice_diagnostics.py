import unittest

import torch

from solbreaker.neural_blitz_choice_diagnostics import ambiguity, conditional_loss
from solbreaker.neural_blitz_choice_fit import RoomChoices


class ChoiceDiagnosticTests(unittest.TestCase):
    def test_only_equivalent_legal_choices_count_as_twins(self):
        obs = torch.zeros(4, 26)
        mask = torch.zeros(4, 8, dtype=torch.bool)
        mask[:, :4] = True
        for slot in (0, 1, 2, 3):
            obs[:, 5 + 3 * slot:7 + 3 * slot] = 1
        obs[0, 7] = 1  # Previous nomination distinguishes slot 1 on the first row.
        mask[1, 3] = False
        room = RoomChoices('game', 'digest', obs, mask, torch.tensor([1, 1, 2, 0]))
        result = ambiguity([room])
        self.assertEqual(result['by_equivalent_slot_count'], [1, 1, 1, 0, 0, 0, 0])
        self.assertAlmostEqual(result['uniform_tie_break_given_correct_class'], (1 + .5 + 1/3) / 3)

    def test_smoothing_uses_only_eligible_slots(self):
        scores = torch.tensor([[2., 0., 1.e3]], requires_grad=True)
        legal = torch.tensor([[True, True, False]])
        target = torch.tensor([0])
        best, alternate = -scores[0, :2].log_softmax(-1)
        loss = conditional_loss(scores, legal, target, .1)
        torch.testing.assert_close(loss, .95 * best + .05 * alternate)
        torch.testing.assert_close(conditional_loss(scores, legal, target, 0.), best)
        loss.backward()
        self.assertEqual(float(scores.grad[0, 2]), 0.)
