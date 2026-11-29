from collections import Counter
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from solbreaker.bot_target_policy import POSITION_AGE, SIGNAL_AGE, TargetPolicy, candidate_features
from solbreaker.train_bot_target import Choice, Observations, experiment, pair_contacts


class ReplayContactPolicyTests(unittest.TestCase):
    def test_unique_shot_contact_join(self):
        result = pair_contacts({1: 3., 2: 3.05, 3: 6., 4: 7., 5: 9.},
                               {1: [3.15], 2: [3.20], 3: [6.25], 4: [7.50], 5: [9.2, 9.2]},
                               [(3.18, 10), (6.24, 13), (7.5, 15), (7.52, 16), (9.2, 11)])
        self.assertEqual(result, {3: 13})

    def test_candidate_requires_fresh_pose_and_prior_signal_in_this_entry(self):
        state = Observations(10, 1)
        state.active.update([10, 11, 12])
        state.teams.update({10: 1, 11: 2, 12: 2})
        state.positions.update({10: (10., (0., 0.)), 11: (10., (7., 0.)), 12: (10., (9., 3.))})
        counts = Counter()
        self.assertIsNone(state.choice(10., 11, counts))
        state.event(8, 8., struct.pack('<III', 11, 0, 1) + b'\1', 1)
        # The muzzle observation has not yet been corroborated by its tracer.
        self.assertNotIn(11, state.cue)
        state.event(8, 8.05, struct.pack('<III', 1, 29, 37) + struct.pack('<II', 11, 77) + bytes(29), 1)
        self.assertIsNone(state.choice(10., 11, counts))
        state.event(8, 9., struct.pack('<III', 12, 8, 21) + bytes(21), 1)
        self.assertEqual(state.choice(10., 11, counts).features.shape, (2, 3))
        state.positions[12] = (10. - POSITION_AGE - .01, (9., 3.))
        self.assertIsNone(state.choice(10., 11, counts))
        state.positions[12] = (10., (9., 3.))
        state.cue[12] = 10. - SIGNAL_AGE - .01
        self.assertIsNone(state.choice(10., 11, counts))
        state.clear(11)
        self.assertNotIn(11, state.cue)
        self.assertNotIn(11, state.muzzle)
        self.assertNotIn(11, state.positions)

    def test_fit_preserves_default_abstention_and_validates_artifact(self):
        obs = Choice(np.array([[.2, .4, 0.], [1.1, 1., 0.]]), 0)
        groups = {k: [obs]*6 for k in ('a', 'b', 'c', 'd')}
        policy, report = experiment(groups, {'train': ['a'], 'tune': ['b'], 'test': ['c', 'd']}, {})
        self.assertFalse(policy.eligible)
        self.assertIsNone(policy.choose((0., 0.), {9: (20., 0.), 10: (100., 0.)}))
        self.assertEqual(policy.choose((0., 0.), {9: (20., 0.), 10: (100., 0.)}, experimental=True), 9)
        self.assertIsNone(policy.choose((0., 0.), {9: (20., 0.)}, experimental=True))
        self.assertEqual(report['test']['fitted']['unique_correct'], 12)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'policy.json'
            doc = policy.to_dict(); f.write_text(json.dumps(doc))
            self.assertEqual(TargetPolicy.load(f), policy)
            doc['weights'][0] = float('nan'); f.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                TargetPolicy.load(f)
        with self.assertRaises(ValueError):
            candidate_features((0., 0.), {9: (float('nan'), 7.)})
