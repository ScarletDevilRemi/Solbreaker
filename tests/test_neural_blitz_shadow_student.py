import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

import torch
from solbreaker import neural_blitz_shadow_student as student
from solbreaker.neural_blitz_choice_fit import CombatPolicy
from tests.test_neural_blitz_shadow_fit import example


class ShadowStudentTests(unittest.TestCase):
    def test_hidden_layer_trains_deterministically_and_only_scorer_changes(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = CombatPolicy(seed=74)
            blob = parent.to_bytes()
            digest = student.sha256(blob).hexdigest()
            path = root / 'train-00'
            receipt = example(path, 11, digest)
            plan = root / 'plan.json'
            plan.write_text(json.dumps(dict(cases=[dict(name=path.name, **receipt['case'])])))
            room, _, _ = student.shadow._read(student.planned_rooms(plan, 'train')[0], digest)
            weights = []
            for _ in range(2):
                model = CombatPolicy.from_bytes(blob)
                student.fit_scorer(model, [room], steps=3)
                weights.append(model.to_bytes())
            self.assertEqual(weights[0], weights[1])
            changed = student.changed_weights(parent, CombatPolicy.from_bytes(weights[0]))
            self.assertGreater(changed['actor.score.0.weight'], 1)
            self.assertTrue(all(name.startswith('actor.score.') for name in changed))

    def test_gate_requires_all_three_conditions(self):
        summary = dict(mean_abs_nomination_probability_change=.03, parent=dict(game_mean_accuracy=.5),
                       candidate=dict(game_mean_accuracy=.6))
        switches = dict(parent=dict(exact_slot_on_switch=1), candidate=dict(exact_slot_on_switch=2))
        self.assertTrue(student.gate(summary, switches)['passed'])
        self.assertFalse(student.gate(dict(summary, mean_abs_nomination_probability_change=.0301), switches)['passed'])
        self.assertFalse(student.gate(dict(summary, candidate=summary['parent']), switches)['passed'])
        self.assertFalse(student.gate(summary, dict(switches, candidate=switches['parent']))['passed'])
