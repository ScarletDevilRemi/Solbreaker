from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from solbreaker.bot_ai import BotDirector

from solbreaker.bot_gate import MovementGate, policy_fingerprint
from solbreaker.bot_gate_training import reward, select_gate
from solbreaker.bot_movement import BotMovement
from solbreaker.learned_bot import MovementPrediction


def match(side, *, baseline=False):
    a = dict(base_peak=40., base_occupied_seconds=60., survivors=3, damage=350., initial_health=500.)
    b = dict(base_peak=10., base_occupied_seconds=10., survivors=2, damage=170., initial_health=500.)
    if side == 2 and not baseline:
        a, b = b, a
    return dict(map='game_map', seed=14, learned_team=side, seconds=120., winner=0, finish_reason='timeout',
                teams={'1':a, '2':b}, step_wall_seconds=5.)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.to_dict.return_value = {'coefficients': [0., 1.]}
        self.gate = MovementGate((.5, -.5, .5), policy_fingerprint(self.model))

    def test_gate_uses_public_circle_and_nearby_team_count(self):
        point = SimpleNamespace(radius=25., position=(30., 40., 10.))
        self.assertEqual(self.gate.probability((30, 10), point, 0), 0.)
        self.assertEqual(self.gate.probability((30, 10), point, 6), .5)
        self.assertEqual(self.gate.probability((130, 10), point, 6), 1.)
        self.assertEqual(self.gate.probability((30, 10), None, 6), 1.)

    def test_reproducible_draw_separate_from_game_rng(self):
        arena = SimpleNamespace(base_capture=None, STEP=1/60, result_id='a'*32, step_count=61)
        first = self.gate.proposal(arena, 201, (0., 0.), 0)
        arena.step_count = 79
        self.assertEqual(self.gate.proposal(arena, 201, (0., 0.), 0), first)
        for weights, answer in (((0.,0.,0.), False), ((1.,0.,0.), True)):
            gate = replace(self.gate, weights=weights)
            self.assertIs(gate.proposal(arena, 202, (0., 0.), 6), answer)

    def test_artifact_round_trip_rejects_different_weights_and_malformed_data(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'gate.json'
            self.gate.save(path)
            self.assertEqual(self.gate, MovementGate.load(path, self.model))
            self.model.to_dict.return_value = {'coefficients':[0.]}
            with self.assertRaisesRegex(ValueError, 'different movement model'):
                MovementGate.load(path, self.model)
            bad = json.loads(path.read_text())
            bad['weights'] = [0, float('nan'), 1]
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'coefficients'):
                MovementGate.load(path, self.model)

    def test_director_loads_matching_gate_only_on_explicit_opt_in(self):
        arena = SimpleNamespace(training_bots={}, vehicles={})
        with TemporaryDirectory() as root:
            path = Path(root) / 'gate.json'
            self.gate.save(path)
            with patch.dict(os.environ, {'SOLBREAKER_BOT_GATE': str(path), 'SOLBREAKER_BOT_POLICY': 'model',
                                         'SOLBREAKER_TARGET_POLICY': ''}), patch(
                        'solbreaker.learned_bot.MovementPolicy.load', return_value=self.model):
                self.assertEqual(BotDirector(arena).movement.gate, self.gate)
                self.assertIsNone(BotDirector(arena, use_local_policy=False).movement)
                with patch.dict(os.environ, {'SOLBREAKER_BOT_POLICY': ''}):
                    with self.assertRaisesRegex(ValueError, 'requires'):
                        BotDirector(arena)

    def test_gate_credits_paired_game_outcomes_and_favors_stock_on_equal_utility(self):
        zero, half, full = (0.,0.,0.), (.5,0.,0.), (1.,0.,0.)
        equal = [match(side, baseline=True) for side in (1,2)]
        better = [match(side) for side in (1,2)]
        self.assertEqual(reward(equal[0], 7), -reward(equal[1], 7))
        best, _ = select_gate({half: equal, zero: equal, full: equal}, 7)
        self.assertEqual(best, zero)
        best, _ = select_gate({zero:equal, full:better}, 7)
        self.assertEqual(best, full)
        with self.assertRaisesRegex(ValueError, 'both side'):
            select_gate({zero:equal[:1]}, 7)
        with self.assertRaisesRegex(ValueError, 'same paired'):
            select_gate({zero:equal, full:[{**row, 'map':'other'} for row in better]}, 7)

    def test_gating_removes_stale_proposal_and_only_uses_selected_seat(self):
        model = self.model
        model.predict.return_value = MovementPrediction(2., 3., 3., 2., .8, True, 'coast')
        movement = BotMovement(model, (1,), entities=(10,))
        movement.gate = Mock()
        movement.gate.proposal.side_effect = [True, False]
        vehicle = SimpleNamespace(entity_id=10, team=1, alive=True, account_id=None, death_at=0.,
                                  pose=SimpleNamespace(position=(0.,0.,0.)), definition=object())
        other = SimpleNamespace(**{**vehicle.__dict__, 'entity_id':11})
        arena = SimpleNamespace(vehicles={10:vehicle,11:other},training_bots={10:None,11:None}, STEP=1/60,
                                terrain=SimpleNamespace(MIN=-20., MAX_X=20., MIN_Z=-20., MAX_Z=20., height=Mock()))
        for second in range(7):
            arena.step_count=60*second+1
            movement.sample(arena, ())
        self.assertEqual(movement.predictions.keys(), {10})
        arena.step_count += 60
        movement.sample(arena, ())
        self.assertEqual(movement.predictions, {})
        model.predict.assert_called_once()
        self.assertEqual(movement.stats['gate_stock'], 1)


if __name__ == '__main__':
    unittest.main()
