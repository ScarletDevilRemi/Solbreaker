"""Replay -> client-view observation rebuild (``solbreaker.rl.replay_view``)."""
import struct
import unittest

import numpy as np

from solbreaker import battle
from solbreaker.rl import replay_view as RV
from tests.rl_support import GAME, requires_game


def _avatar_args(message):
    """The args of an Avatar method message built by ``battle`` (opcode, method, u16 length)."""
    assert message[0] == 0x13
    size = struct.unpack_from('<H', message, 2)[0]
    return message[4:4 + size]


class RecordDecodingTests(unittest.TestCase):
    def test_vehicle_create_carries_alive_gun_health_and_max_health(self):
        account = dict(nickname='someone')
        wire = battle.create_vehicle(account, b'\x51\x3c', (1., 2., 3.), health=1234, max_health=1500,
                                     gun_angles=struct.pack('<H', 777))
        alive, gun, health, max_health = RV._create_state(b'\0' * 40 + wire)
        self.assertEqual((alive, gun, health, max_health), (1, struct.pack('<H', 777), 1234, 1500))

    def test_base_points_name_the_attacking_team(self):
        args = _avatar_args(battle.base_points_message(1, 37, True, 1))
        self.assertEqual(args[0], RV.ARENA_BASE_POINTS)
        # base_points_message(team=1) is team 1's progress, sent with the defending side (2).
        self.assertEqual(RV._base_points(args), [(2, 1, 37, 1)])

    def test_device_vectors(self):
        self.assertEqual(RV._vector(battle.device_vector((33, 4))), (33, 4))
        self.assertEqual(RV._vector(b'\0'), ())

    def test_team_reload_rows(self):
        body = battle.pb_blob(14, battle.pb_blob(1, battle.pb_int(1, 4242) + battle.pb_int(2, 3)
                                                 + bytes([(3 << 3) | 5]) + struct.pack('<f', 6.5)
                                                 + battle.pb_int(4, 1)))
        args = _avatar_args(battle.arena_update(RV.ARENA_RELOAD, body))
        rows = RV._reload_updates(args)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:2], (4242, 3))
        self.assertAlmostEqual(rows[0][2], 6.5)

    def test_consumable_slot_counts_down_from_its_last_message(self):
        slot = RV._Consumable()
        slot.state, slot.remaining, slot.total, slot.at = 3, 10, 60, 100.
        view = slot.state_at(104.2)
        self.assertEqual((view.state, view.remaining, view.total), (3, 6, 60))
        self.assertEqual(slot.state_at(111.).state, 1)


@requires_game
class SimulatorAgreementTests(unittest.TestCase):
    """A stock game recorded as a replay would be (``SimRecorder``) and rebuilt by ``ReplayView``
    gives the env's own observations, except for the stated approximations."""

    APPROXIMATE = {'speed': .25, 'dispersion': .3}      # own features: estimates, max abs error
    POSE_RATE = {'allies[7]', 'allies[8]', 'enemies[10]', 'enemies[11]', *(f'enemies[{j}]' for j in range(17, 25))}

    def test_rebuilt_observations_match_the_env(self):
        table = RV.error_table(RV.validate(GAME, 'canyon', 1, seats=[(1, 0), (2, 3)], seconds=40.))
        self.assertGreater(table['alive']['n'], 500)
        for name, row in table.items():
            if name in self.APPROXIMATE:
                self.assertLessEqual(row['max_abs'], self.APPROXIMATE[name], name)
            elif name in self.POSE_RATE:
                # Velocities and position-history taps from 10 Hz poses instead of 30 Hz frames.
                self.assertLessEqual(row['max_abs'], .05, name)
            else:
                self.assertGreaterEqual(row['within_001'], .99, f'{name}: {row}')

    def test_replay_action_labels_match_the_teacher(self):
        table = RV.action_agreement(RV.validate_actions(GAME, 'canyon', 3, seats=[(1, 0), (2, 1)], seconds=60.))
        self.assertEqual(table['fire']['agree'], 1.)
        self.assertGreater(table['target']['n'], 500)
        self.assertGreaterEqual(table['target']['agree'], .97)
        self.assertGreaterEqual(table['cell']['within_1'], .97)


class ReplayTrainingTests(unittest.TestCase):
    def test_aim_classes_match_the_policy_head(self):
        from solbreaker.rl.policy import AIM_CLASSES
        self.assertEqual(RV.AIM_CLASSES, AIM_CLASSES)
        self.assertEqual(RV.aim_class((0., 0., 0.), 0., (0., 0., 100.)) // 16, 0)          # straight ahead
        self.assertEqual(RV.aim_class((0., 0., 0.), 0., (-100., 0., 0.)) // 16, 12)       # 90 deg left

    def test_replay_rows_are_weighted_per_head(self):
        import torch
        from solbreaker.rl import bc
        B, T = 2, 1
        out = {k: torch.zeros(B, T, n) for k, n in dict(drive=9, target=8, cell=144, sub=16, lead=45, look=48,
                                                         fire=2, shell=4, consumable=4, aim=256).items()}
        out['drive'][0, 0, 0] = 5.                       # teacher row right, replay row wrong
        y = {k: torch.zeros(B, T, dtype=torch.long) for k in bc.HEADS}
        y.update(aim=torch.full((B, T), -1), trigger=torch.zeros(B, T, dtype=torch.long),
                 source=torch.tensor([[0], [1]]))
        valid = torch.ones(B, T, dtype=torch.bool)
        _, plain, _ = bc.losses(out, y, valid)
        _, scaled, _ = bc.losses(out, y, valid, source_weights=dict(drive=0.))
        self.assertLess(scaled['drive'], plain['drive'] / 10)
        self.assertNotIn('aim', plain)                   # no aim labels
        _, same, _ = bc.losses(out, y, valid, source_weights={})
        self.assertAlmostEqual(same['drive'], plain['drive'], places=5)

    def test_replay_split_keeps_recorders_apart(self):
        import json
        import tempfile
        from pathlib import Path
        from solbreaker.rl import bc
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i in range(40):
                p = Path(d) / f'{i:02d}.npz'
                summary = dict(source='replay', recorder=f'r{i % 13}', steps=1000 + 50 * i,
                               gameplay='encounter' if i % 3 else 'supremacy')
                np.savez(p, summary=np.frombuffer(json.dumps(summary).encode(), np.uint8))
                paths.append(p)
            parts, weights, info = bc.replay_split(paths, large=.2, cap=.1)
        owners = {k: set(info['recorders'][k]) for k in parts}
        self.assertFalse(owners['train'] & owners['validation'] or owners['train'] & owners['test']
                         or owners['validation'] & owners['test'])
        self.assertTrue(parts['validation'] and parts['test'])
        self.assertEqual(set(weights), {str(p) for p in parts['train']})


if __name__ == '__main__':
    unittest.main()
