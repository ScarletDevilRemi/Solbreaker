import hashlib
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker.bot_demonstrations import read_capture
from solbreaker.bot_team_openings import extract_ally_openings
from solbreaker.replay_inspector import ReplayError
from tests.test_bot_demonstrations import capture, position, update


class TeamOpeningTests(unittest.TestCase):
    def test_full_track_accepts_one_confirmed_shot_per_effect_while_owner_lives(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            compact = int.from_bytes(b'ta', 'little')
            roster = {100+i: (1 if i < 7 else 2, compact) for i in range(14)}
            models = {compact: SimpleNamespace(installed=True, vehicle_class='lightTank')}
            def tracer(actor, shot):
                return update(50, 29, struct.pack('<II29x', actor, shot))
            def end(shot):
                return update(50, 20, struct.pack('<I12x', shot))
            pre = [(10, 2.9, position(101, 0, 0))]
            rows = [(10, 3.0, position(100, 3, 0)), (10, 3.1, position(101, 0, 0)),
                    (8, 3.2, update(101, 0, b'\0')), (8, 3.2, tracer(101, 1)),
                    (8, 3.21, tracer(101, 2)), (8, 3.26, end(1)), (8, 3.27, end(2)),
                    (10, 3.5, position(101, 1, 0)), (8, 3.6, tracer(101, 3)), (8, 3.6, end(3)),
                    (8, 3.8, update(101, 0, b'\0')), (8, 3.81, tracer(101, 4)),
                    (8, 3.83, tracer(107, 4)), (8, 3.85, end(4)),
                    (8, 3.86, tracer(101, 5)), (10, 3.9, position(101, 2, 0)),
                    (7, 4.0, update(100, 1, b'\0')), (8, 4.2, update(101, 0, b'\0')),
                    (8, 4.21, tracer(101, 6)), (8, 4.25, end(6)), (10, 4.3, position(101, 3, 0))]
            selected = capture(root / 'training.replay', rows, countdown=pre)
            group = hashlib.sha256(read_capture(selected)[1]).hexdigest()
            with (patch('solbreaker.bot_team_openings.replay_vehicles', return_value=roster),
                  patch('solbreaker.bot_team_openings.catalog', return_value=models)):
                data = extract_ally_openings([selected], [group], root, full_match=True)
            self.assertEqual(data['scope'], 'recorded-live-allies')
            ally, = data['matches'][0]['allies']
            self.assertEqual(len(ally['shots']), 1)
            self.assertAlmostEqual(ally['shots'][0], 3.2, places=5)
            self.assertAlmostEqual(ally['segments'][0][-1][0], 3.9, places=5)

    def test_train_only_group_preserves_observation_order_omits_id_and_gaps(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            selected = root / 'training.replay'
            excluded = root / 'held-out.replay'
            compact = int.from_bytes(b'ta', 'little')
            roster = {100+i: (1 if i < 7 else 2, compact) for i in range(14)}
            models = {compact: SimpleNamespace(installed=True, vehicle_class='lightTank')}
            # One ally has no recent pre-start position, another has a single
            # uninterrupted update, and an opposing vehicle passes nearby.
            pre = [(10, 1.1, position(103, 9, 0)), (10, 2.9, position(101, 0, 0)),
                   (10, 2.9, position(102, 80, 0)), (10, 2.9, position(107, 2, 0))]
            rows = [(10, 3.1, position(101, 0, 0)), (10, 3.2, position(100, 3, 0)),
                    (10, 3.3, position(102, 78, 0)), (10, 3.4, position(101, 1, 0)),
                    (10, 3.5, position(103, 8, 0)), (10, 4.1, position(101, 2, 0)),
                    (7, 4.2, update(101, 1, b'\0')), (10, 4.3, position(101, 4, 0))]
            capture(selected, rows, countdown=pre)
            capture(excluded, rows, countdown=pre, arena=124)
            group = hashlib.sha256(read_capture(selected)[1]).hexdigest()
            with (patch('solbreaker.bot_team_openings.replay_vehicles', return_value=roster) as read_roster,
                  patch('solbreaker.bot_team_openings.catalog', return_value=models)):
                data = extract_ally_openings([selected, excluded], [group], root)
                read_roster.assert_called_once_with(selected)
                result, = data['matches']
                self.assertEqual(result['id'], group)
                self.assertEqual(len(result['allies']), 2)
                row = result['allies'][0]
                self.assertEqual(row['team'], 1)
                self.assertEqual(row['start'], [0, 0])
                self.assertEqual(row['vehicle_class'], 'lightTank')
                self.assertEqual([len(seg) for seg in row['segments']], [2, 1])
                self.assertEqual(row['context'][0][0], [80, 0, None, None, 0])
                self.assertEqual(row['context'][0][1], [3, 0, 3, 0, 1])
                self.assertNotIn('id', row)
                self.assertNotIn('slot', row)
                self.assertNotIn('Synthetic', json.dumps(data))
                roster[101] = (2, compact)
                with self.assertRaisesRegex(ReplayError, 'scorecard'):
                    extract_ally_openings([selected], [group], root)
                with self.assertRaisesRegex(ValueError, 'Missing requested'):
                    extract_ally_openings([excluded], [group], root)
