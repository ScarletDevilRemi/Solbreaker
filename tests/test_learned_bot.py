import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from solbreaker.learned_bot import (ACTIONS, FEATURE_NAMES, MAX_MODEL_BYTES, MovementContext,
                                    MovementPolicy, action_label, mirror, observation)
from solbreaker.train_bot import Match, examples, fit, split, train


def synthetic_match(index):
    t = np.arange(0., 41., .25)
    x = .1 * np.square(np.maximum(0., t - 5. - index/2))
    z = 2.3 * np.minimum(t, 12. + index) + np.maximum(0., t - 18.) * 3.
    samples = np.column_stack((t, x, z)).tolist()
    return examples(dict(id=f'group-{index}', segments=[samples]))


class MovementPolicyTests(unittest.TestCase):
    def test_online_context_is_relative_and_mirrors_left_and_right(self):
        history = np.array([[7., 4. * i] for i in range(7)])
        ctx = MovementContext(lambda x, z: .2*x + .1*z, (20., 100.), (11., 24.), (3., 24.), 2)
        x, axes, heading = observation(history, ctx)
        self.assertTrue(heading)
        np.testing.assert_allclose(axes, [[0., 1.], [1., 0.]])
        np.testing.assert_allclose(x[19:24], [.1, -.1, -.2, .2, 1.])
        self.assertEqual(x[31], 1)
        self.assertEqual(x[36], 1)
        flipped = mirror(x[None])[0]
        np.testing.assert_allclose(flipped[21:23], x[[22, 21]])
        self.assertAlmostEqual(flipped[29], -x[29])
        np.testing.assert_array_equal(mirror(flipped[None])[0], x)
        self.assertEqual(action_label((2., -8.), 2., True), ACTIONS.index('turn_left'))

    def test_segments_gaps_and_exactly_causal_team_context(self):
        samples = [[float(i), 0., 2.*i] for i in range(20)]
        gap = samples[:7] + samples[11:]
        with self.assertRaisesRegex(ValueError, 'no complete'):
            examples(dict(id='missing', segments=[gap]))
        ctx = [None] * len(samples)
        ctx[7] = [1., 14., 1., 14., 1]
        result = examples(dict(id='group', segments=[samples], context=[ctx]))
        self.assertEqual(result.x[0, 31], 0.)
        self.assertEqual(result.x[1, 31], 1.)
        self.assertEqual(result.x[2, 31], 0.)
        self.assertEqual(len(result.x), 11)
        np.testing.assert_allclose(result.y[:, 0], 6.)
        # Isolated fragments never create an artificial cross-fragment window.
        with self.assertRaisesRegex(ValueError, 'no complete'):
            examples(dict(id='short', segments=[samples[:6], samples[12:]]))

    def test_artifact_roundtrip_and_validation(self):
        model = fit([synthetic_match(i) for i in range(4)], 12, .004, True)
        history = [[.03*i*i, 2*i] for i in range(7)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'model.json'
            path.write_text(json.dumps(model.to_dict(), allow_nan=False))
            load = MovementPolicy.load(path)
            self.assertEqual(model.predict(history), load.predict(history))
            stationary = load.predict([(0., 0.)]*7)
            self.assertFalse(stationary.has_heading)
            self.assertEqual((stationary.dx, stationary.dz), (0., 0.))
            self.assertGreaterEqual(stationary.move_probability, 0)
            self.assertLessEqual(stationary.move_probability, 1)
            self.assertIn(stationary.action, ACTIONS)
            doc = model.to_dict(); doc['coefficients'][0][0] = float('nan')
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'coefficients'):
                MovementPolicy.load(path)
            path.write_bytes(b' '*(MAX_MODEL_BYTES+1))
            with self.assertRaisesRegex(ValueError, 'too large'):
                MovementPolicy.load(path)
        with self.assertRaisesRegex(ValueError, 'Discontinuous'):
            model.predict([[0., 0.]]*6 + [[200., 0.]])

    def test_holdout_does_not_fit_or_choose_model(self):
        matches = [synthetic_match(i) for i in range(10)]
        train_set, tune_set, test_set = split(matches)
        self.assertEqual(list(map(len, (train_set, tune_set, test_set))), [6, 2, 2])
        self.assertEqual([m.ident for m in split(list(reversed(matches)))[2]],
                         [m.ident for m in test_set])
        a, evaluation = train(matches)
        ids = {m.ident for m in test_set}
        changed = [Match(m.ident, m.x, -100.*m.y, (m.actions+2) % len(ACTIONS))
                   if m.ident in ids else m for m in matches]
        b, shifted = train(changed)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertNotEqual(evaluation['test'], shifted['test'])
        with self.assertRaisesRegex(ValueError, 'distinct'):
            split(matches + [matches[0]])
