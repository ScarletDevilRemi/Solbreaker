from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from solbreaker.neural_contact import ContactPolicy, Observation, _compare, main


class ContactProofTests(unittest.TestCase):
    def test_first_moving_seat_in_contact_gets_only_one_intervention(self):
        obs = np.zeros((7, 130), np.float32)
        mask = np.ones((7, 9), bool)
        memory = np.zeros((7, 192), np.float32)
        alive = np.ones(7, bool)
        logp, values = np.zeros(7, np.float32), np.ones(7, np.float32)
        sampled = np.array([2, 3, 0, 7, 8, 5, 2])
        model = Mock()
        model.act.return_value = (sampled, logp, values, memory)
        trace = Observation()
        player = ContactPolicy(model, trace, True)
        self.assertIs(player.act(obs, mask, memory, None, alive=alive)[0], sampled)

        later = ContactPolicy(model, Observation(), True, decision_ordinal=2)
        self.assertIs(later.act(obs, mask, memory, None, alive=alive)[0], sampled)
        self.assertFalse(later.observed.selection)
        # Slot 0 cannot see a rival, slot 1 is too slow, and slot 2 already sampled hold.
        obs[1:, 15] = 1/7
        obs[2:, 2] = .15
        self.assertIs(later.act(obs, mask, memory, None, alive=alive)[0], sampled)
        self.assertFalse(later.observed.selection)
        self.assertEqual(later.act(obs, mask, memory, None, alive=alive)[0][3], 0)
        actions, original_logp, original_values, _ = player.act(obs, mask, memory, None, alive=alive)
        np.testing.assert_array_equal(actions, [2, 3, 0, 0, 8, 5, 2])
        self.assertIs(original_logp, logp)
        self.assertIs(original_values, values)
        self.assertEqual((trace.selection['slot'], trace.selection['action'], trace.selection['visible']), (3, 7, 1))
        self.assertIs(player.act(obs, mask, memory, None, alive=alive)[0], sampled)

    def arms(self):
        trajectory = dict(obs=np.zeros((2, 7, 130)), mask=np.ones((2, 7, 9), bool),
                          alive=np.ones((2, 7), bool), actions=np.array([[0]*7, [0, 3, 0, 0, 0, 0, 0]]),
                          logp=np.zeros((2, 7)), values=np.ones(2))
        room = dict(entry=list(range(14)), entry_sha256='same', candidate_score=0, native=dict(ticks=333))
        selected = dict(slot=1, action=3)
        first = Observation(selection=dict(selected), positions={240:(0.,0.,0.), 241:(2.,0.,0.)},
                            buttons={240:(1,True)})
        second = Observation(selection=dict(selected), positions={240:(0.,0.,0.), 241:(0.,0.,0.)},
                             buttons={240:(0,True)})
        control = deepcopy(trajectory)
        control['actions'][1, 1] = 0
        return (room, trajectory, first), (deepcopy(room), control, second)

    def test_compares_native_positions_and_visible_controls(self):
        evidence = _compare(*self.arms())
        self.assertEqual(evidence['matched_entry'], 'same')
        self.assertEqual(evidence['time_seconds'], 4.)
        self.assertEqual(evidence['final_separation_metres'], 2.)
        self.assertEqual(evidence['actual_visible_differing_inputs'], 1)

    def test_pre_contact_comparison_only_counts_ticks_before_either_team_detects_any_rival(self):
        first, second = self.arms()
        for _, _, trace in (first, second):
            trace.first_sighting_tick = 242
            flags, _ = trace.buttons[240]
            trace.buttons[240] = (flags, False)
            trace.positions[242] = (500., 0., 0.)
        first[2].positions[242] = (0., 0., 0.)
        result = _compare(first, second, pre_contact=True)
        self.assertEqual(result['peak_separation_metres'], 2.)
        self.assertEqual(result['ticks_before_either_team_saw_rival'], 2)
        self.assertEqual(result['pre_contact_differing_inputs'], 1)
        second[2].first_sighting_tick = 240
        with self.assertRaisesRegex(ValueError, 'precede first sight'):
            _compare(first, second, pre_contact=True)

    def test_changed_prefix_hidden_contact_or_extra_intervention_fails(self):
        for reason in ('entries', 'observations', 'extra', 'visibility', 'separation'):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                first, second = self.arms()
                room, trajectory, trace = second
                if reason == 'entries':
                    room['entry'][1] = 'different'
                elif reason == 'observations':
                    trajectory['obs'][0, 1, 2] = 1.
                elif reason == 'extra':
                    trajectory['actions'][1, 5] = 3
                elif reason == 'visibility':
                    trace.buttons[240] = (0, False)
                else:
                    trace.positions[241] = first[2].positions[241]
                _compare(first, second)

    def test_cli_writes_provenance_and_checks_both_arms(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            game = root / 'depot'
            game.mkdir()
            (game / 'wotblitz.exe').touch()
            model, output = root / 'model.npz', root / 'proof.json'
            model.write_bytes(b'fixture model bytes')
            actor = Mock()
            modules = {'torch':Mock(), 'solbreaker.neural_ppo':Mock(NeuralPolicy=actor)}
            with patch.dict('sys.modules', modules), patch('solbreaker.neural_contact._arm', side_effect=self.arms()) as run:
                main(['--game', str(game), '--model', str(model), '--output', str(output)])
            self.assertEqual([call.args[2] for call in run.call_args_list], [False, True])
            self.assertEqual([call.args[3] for call in run.call_args_list], ['supplies'] * 2)
            self.assertEqual([call.args[0] for call in actor.from_bytes.call_args_list], [model.read_bytes()] * 2)
            proof = json.loads(output.read_bytes())
            self.assertEqual(proof['protocol']['combat_controller'], 'supplies')
            self.assertEqual(proof['protocol']['weights'], sha256(model.read_bytes()).hexdigest())
            self.assertEqual(proof['protocol']['native_adapter'], proof['source_sha256']['neural_arena.py'])
            self.assertEqual((proof['learned'], proof['counterfactual']), (3, 0))

    def test_help_documents_fixed_pair_and_model_arguments(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as status:
            main(['--help'])
        self.assertEqual(status.exception.code, 0)
        for text in ('--game', '--model', '--output', '7v7 Fort Despair'):
            self.assertIn(text, output.getvalue())


if __name__ == '__main__':
    unittest.main()
