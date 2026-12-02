"""Tests for fixed, outcome-blind point selection in native target practice."""
import importlib.util
import unittest

if importlib.util.find_spec('torch'):
    from solbreaker.bot_scope_practice import Practice, choices, paired_damage


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch room dependency')
class PracticeTests(unittest.TestCase):
    def test_a_failed_trial_keeps_the_planned_pair_and_zero_damage(self):
        trial = Practice(None, None, ('fine', 'lower', 5), None)
        failed = trial.failure('room ended before the selected scene')
        self.assertEqual((failed['condition'], failed['arm'], failed['repeat']), ('fine', 'lower', 5))
        self.assertIsNone(failed['initial_state'])
        self.assertEqual(failed['damage'], 0)
        shot = dict(condition='fine', arm='favorable', repeat=5, initial_state='frozen', damage=80)
        self.assertEqual(paired_damage(shot, failed), 80)
        del failed['damage']
        self.assertEqual(paired_damage(shot, failed), 80)
        del shot['damage']
        with self.assertRaisesRegex(ValueError, 'must report its damage'):
            paired_damage(shot, failed)

    def test_fine_requires_both_colors_in_same_component(self):
        panel = ('CX.....',) + ('.......',) * 4
        cells = {(0, 0): ('C', (1., 0., 0.), 'a'), (0, 1): ('X', (2., 0., 0.), 'b')}
        self.assertIsNone(choices(panel, cells, True, (0., 0., 0.)))
        self.assertEqual(set(choices(panel, cells, False, None)['points']), {'favorable', 'lower'})
        cells[0, 1] = ('X', (2., 0., 0.), 'a')
        result = choices(panel, cells, True, None)
        self.assertEqual(result['points']['lower']['cell'], (0, 1))
        self.assertEqual(result['points']['favorable']['cell'], (0, 0))

    def test_ungraded_cell_cannot_supply_a_lower_point(self):
        panel = ('C?.....',) + ('.......',) * 4
        cells = {(0, 0): ('C', (1., 0., 0.), 'a'), (0, 1): ('?', (2., 0., 0.), 'a')}
        result = choices(panel, cells, False, (3., 0., 0.))
        self.assertNotIn('lower', result['points'])
        self.assertEqual(result['points']['incumbent']['point'], (3., 0., 0.))
        self.assertIsNone(choices(panel, cells, True, None))
