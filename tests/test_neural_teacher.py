from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.neural_teacher import (D4, _bouts, _check_rows, _resolve_scripted_ties, _schedule, _sequence,
                                      collect, fit, transform_room)


def observations():
    from solbreaker.neural_arena import MENU_OFFSET, OBS_DIM
    obs = np.zeros((3, 7, OBS_DIM), np.float32)
    obs[:, :, 0] = 1
    obs[:, :, 6] = .125
    obs[:, :, MENU_OFFSET] = 1
    obs[:, :, MENU_OFFSET + 12:MENU_OFFSET + 14] = (1., .5)
    mask = np.zeros((3, 7, 9), bool)
    mask[:, :, [0, 3]] = True
    return dict(obs=obs, mask=mask, alive=np.ones((3, 7), bool), actions=np.full((3, 7), 3, np.int64))


class ScriptedWarmStartTests(unittest.TestCase):
    def test_per_seat_binary_bouts_break_at_gaps_death_forced_hold_and_episode_end(self):
        rows = {key: np.repeat(value[:1], 8, axis=0) for key, value in observations().items()}
        rows['label_mask'] = np.zeros_like(rows['alive'])
        rows['label_mask'][:, :2] = True
        rows['label_mask'][2, 0] = False
        rows['alive'][6, 0] = False
        rows['actions'][:] = 0
        rows['actions'][4:, 0] = (3, 7, 0, 7)
        rows['mask'][..., 7] = True
        rows['mask'][1, 1, 1:] = False
        weights, onsets = _bouts(rows)
        np.testing.assert_array_equal(weights[:, 0], [.5, .5, 0, 1, .5, .5, 0, 1])
        np.testing.assert_array_equal(onsets[:, 0], [True, False, False, True, True, False, False, True])
        np.testing.assert_allclose(weights[:, 1], [1, 0] + [1 / 6] * 6)
        np.testing.assert_array_equal(np.flatnonzero(onsets[:, 1]), [0, 2])
        self.assertFalse(weights[:, 2:].any())
        self.assertAlmostEqual(weights.sum(), float(onsets.sum()), places=5)
        # A new episode begins a new bout even if the preceding episode ended in motion.
        second = {key: value[-1:] for key, value in rows.items()}
        self.assertEqual(_bouts(second)[0][0, 0], 1)
        self.assertTrue(_bouts(second)[1][0, 0])
        for matrix in D4:
            for expected, actual in zip((weights, onsets), _bouts(transform_room(rows, matrix))):
                np.testing.assert_array_equal(expected, actual)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional neural training dependency')
    def test_bout_objective_and_contact_onsets_use_complete_sequence(self):
        import torch
        from torch.nn import functional as F
        from unittest.mock import Mock
        rows = observations()
        rows['label_mask'] = np.zeros_like(rows['alive'])
        rows['label_mask'][:, 0] = True
        rows['actions'][:] = 0
        rows['actions'][2, 0] = 3
        rows['obs'][1:, 0, 15] = 1 / 7
        model = Mock()
        logits = torch.zeros((3, 7, 9))
        logits[2, 0, 3] = 2
        model.actor.sequence.return_value = logits, None
        diagnostics = {}
        frame, _, _ = _sequence(model, rows, bout_diagnostics=diagnostics)
        weighted, _, _ = _sequence(model, rows, weights=_bouts(rows)[0])
        errors = F.cross_entropy(logits[:, 0], torch.tensor([0, 0, 3]), reduction='none')
        torch.testing.assert_close(frame, errors.mean())
        torch.testing.assert_close(weighted, (errors[:2].mean() + errors[2]) / 2)
        self.assertEqual(diagnostics['cross_entropy'], weighted.item())
        self.assertEqual(diagnostics['all'].sum(), 2)
        self.assertEqual(diagnostics['personally_visible'].sum(), 1)
        self.assertEqual(diagnostics['personally_visible'][3, 3], 1)
        self.assertEqual(tuple(model.actor.sequence.call_args.args[0].shape), (3, 7, 130))

    def test_separate_deterministic_room_schedule_and_frozen_labels(self):
        cases = _schedule(['a'], ['b'], 2, 1)
        self.assertEqual(cases, _schedule(['a'], ['b'], 2, 1))
        self.assertEqual(len({r['seed'] for r in cases}), 4)
        self.assertEqual({r['side'] for r in cases if r['map'] == 'a'}, {1, 2})
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            _schedule(['a'], ['a'], 1, 3)
        demo = observations()
        _check_rows(demo)
        demo['actions'][0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'frozen scripted comparator'):
            _check_rows(demo)

    def test_group_inverses_vector_fields_and_legality_on_full_recurrent_tracks(self):
        from solbreaker.neural_arena import MENU_OFFSET
        rows = observations()
        rows['label_mask'] = rows['alive'].copy()
        rows['label_mask'][1, 2] = False
        rows['actions'][1, 2] = 0
        # Include a signed direction, unequal normalized xy positions, observed height, and real token yaw.
        rows['obs'][..., [3, 4, 12, 13, 17, 18, 20, 21, 53, 54, 55]] = (
            .6, -.8, -.7, .2, 1., -1.5, -.8, -.6, .5, .1, .9)
        self.assertEqual(len({tuple(m.flat) for m in D4}), 8)
        for matrix in D4:
            self.assertTrue(any(np.array_equal(matrix.T, inverse) for inverse in D4))
            transformed = transform_room(rows, matrix)
            for field, expected in rows.items():
                np.testing.assert_array_equal(transform_room(transformed, matrix.T)[field], expected)
            _check_rows(transformed, projected=True)
        east_to_south = transform_room(rows, D4[1])
        self.assertEqual(east_to_south['actions'][0, 0], 5)
        np.testing.assert_array_equal(east_to_south['obs'][0, 0, 3:5], rows['obs'][0, 0, [4, 3]] * [1., -1.])
        np.testing.assert_array_equal(east_to_south['obs'][0, 0, 12:14], rows['obs'][0, 0, [13, 12]] * [1., -1.])
        np.testing.assert_array_equal(east_to_south['obs'][0, 0, 53:56], [np.float32(.1), -.5, np.float32(.9)])
        np.testing.assert_array_equal(east_to_south['obs'][0, 0, MENU_OFFSET + 20:MENU_OFFSET + 24], [1., 0., -.5, 0.])

    def test_exact_ties_follow_the_frozen_comparators_new_index(self):
        from solbreaker.neural_arena import MENU_OFFSET
        rows = observations()
        rows['obs'][:] = 0.
        rows['obs'][..., 0] = 1.
        rows['obs'][..., 7] = 1.
        rows['mask'][:] = False
        rows['mask'][..., [0, 2, 8]] = True
        for action, dx in ((2, .5), (8, -.5)):
            rows['obs'][..., MENU_OFFSET + 4 * action:MENU_OFFSET + 4 * action + 4] = (1., dx, .5, 0.)
        rows['actions'][:] = 2
        mirrored = transform_room(rows, D4[4])
        self.assertTrue((mirrored['actions'] == 8).all())
        self.assertEqual(_resolve_scripted_ties(mirrored), 21)
        _check_rows(mirrored)
        mirrored['actions'][1, 1] = 0
        with self.assertRaisesRegex(ValueError, 'strictly closer'):
            _resolve_scripted_ties(mirrored)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional neural training dependency')
    def test_unlabeled_context_is_kept_for_later_trusted_decisions(self):
        import torch
        from unittest.mock import Mock
        rows = observations()
        rows['label_mask'] = np.zeros((3, 7), bool)
        rows['label_mask'][2, 4] = True
        rows['actions'][~rows['label_mask']] = 0
        _check_rows(rows, projected=True)
        model = Mock()
        logits = torch.zeros((3, 7, 9))
        logits[2, 4, 3] = 2.
        model.actor.sequence.return_value = (logits, None)
        rows['obs'][..., 15] = 1/7
        tally = np.zeros((2, 9, 9), np.int64)
        loss, correct, count = _sequence(model, rows, tally=tally)
        np.testing.assert_array_equal(tally.sum(axis=(1, 2)), [1, 1])
        np.testing.assert_array_equal(tally[:, 3, 3], [1, 1])
        x = model.actor.sequence.call_args.args[0]
        self.assertEqual(tuple(x.shape), (3, 7, 130))
        np.testing.assert_array_equal(x, rows['obs'])
        np.testing.assert_array_equal(model.actor.sequence.call_args.kwargs['alive'], rows['alive'])
        self.assertEqual((correct, count), (1, 1))
        self.assertAlmostEqual(loss.item(), torch.logsumexp(logits[2, 4], 0).item() - 2., places=5)
        rows['label_mask'][:] = False
        rows['actions'][:] = 0
        self.assertEqual(_sequence(model, rows), (None, 0, 0))
        for bad in (1, -1, 9):
            rows['actions'][2, 4] = bad
            rows['label_mask'][2, 4] = True
            with self.assertRaisesRegex(ValueError, 'legal actions'):
                _check_rows(rows, projected=True)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional neural training dependency')
    def test_fit_validates_projected_corpus_and_counts_only_trustworthy_labels(self):
        from solbreaker.neural_arena import SCHEMA
        from solbreaker.neural_teacher import PROJECTED
        from solbreaker.neural_evaluation import _digest
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = dict(format=PROJECTED, schema=SCHEMA, teacher='win-seeking-observed-movement',
                        opponent='stock', cadence=4, projection='continuous-four-second-motion-v1',
                        position_sha256='1' * 64, capture_routes_sha256='2' * 64,
                        geometry={'a': '3' * 64, 'b': '4' * 64}, cases=_schedule(['a'], ['b'], 1, 0))
            (root / 'plan.json').write_text(json.dumps(plan))
            rows = observations()
            rows['label_mask'] = np.zeros((3, 7), bool)
            rows['label_mask'][-1, 1] = True
            rows['actions'][~rows['label_mask']] = 0
            for i, case in enumerate(plan['cases']):
                path = root / f'room-{i:05}.npz'
                np.savez(path, **rows)
                path.with_suffix('.json').write_text(json.dumps(dict(
                    case=case, frames=3, ticks=720, native_steps=7200, plan_sha256=_digest(plan),
                    entry_sha256='3' * 64, trajectory_sha256=sha256(path.read_bytes()).hexdigest())))
            report = fit(root, root / 'fit', epochs=1)
            self.assertEqual(report['teacher'], plan['teacher'])
            self.assertEqual(report['actor_updates'], 1)
            self.assertEqual(report['after']['training']['decisions'], 1)
            self.assertEqual(report['after']['validation']['living_choices'], 21)
            self.assertEqual(report['loss_weighting'], 'frame')
            self.assertEqual(report['after']['validation']['bout_onsets']['all']['decisions'], 1)
            # Both the receipt and its exact numeric trajectory still agree with one another.
            # The original archived room cannot be reused for a different frozen teacher.
            plan['capture_routes_sha256'] = '5' * 64
            (root / 'plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'different collection plan'):
                fit(root, root / 'wrong-plan', epochs=1)
            self.assertFalse((root / 'wrong-plan').exists())
            plan['position_sha256'] = ''
            (root / 'plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'teacher fingerprints'):
                fit(root, root / 'invalid', epochs=1)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional neural training dependency')
    def test_offline_fit_preserves_critic_reproduces_model_and_rejects_corrupted_example(self):
        from solbreaker.neural_ppo import NeuralPolicy
        with TemporaryDirectory() as temp:
            root = Path(temp)
            depot = root / 'game'
            depot.mkdir()
            (depot / 'wotblitz.exe').touch()
            def map_spec(game, key):
                geom = game / key
                geom.write_text(key)
                return SimpleNamespace(geometry_path=geom)
            response = (dict(winner=0, entry_sha256='unit fixture', native=dict(ticks=600, native_ground_steps=400)), observations())
            with patch('solbreaker.map_catalog.load_map_spec', side_effect=map_spec), patch(
                    'solbreaker.neural_arena.collect_game', return_value=response) as simulate:
                collect(depot, root / 'examples', ['a'], ['b'])
                collect(depot, root / 'examples', ['a'], ['b'])
                self.assertEqual(simulate.call_count, 2)
            report = fit(root / 'examples', root / 'first', epochs=2)
            repeated = fit(root / 'examples', root / 'second', epochs=2, loss_weighting='frame')
            with self.assertRaisesRegex(ValueError, 'projected incumbent'):
                fit(root / 'examples', root / 'wrong-weighting', epochs=2, loss_weighting='bout')
            self.assertEqual(report['model_sha256'], repeated['model_sha256'])
            self.assertEqual((report['actor_updates'], report['after']['validation']['decisions']), (2, 21))
            self.assertEqual(report['after']['validation']['games'][0]['map'], 'b')
            fresh = NeuralPolicy(seed=report['seed'])
            learned = NeuralPolicy.load(root / 'first/model.npz')
            np.testing.assert_array_equal(next(fresh.critic.parameters()).detach(), next(learned.critic.parameters()).detach())
            self.assertGreater(report['before']['training']['mean_room_cross_entropy'], report['after']['training']['mean_room_cross_entropy'])
            path = root / 'examples/room-00000.npz'
            path.write_bytes(path.read_bytes()[:-100])
            with self.assertRaisesRegex(ValueError, 'changed'):
                fit(root / 'examples', root / 'corrupt', epochs=1)
            self.assertFalse((root / 'corrupt').exists())
