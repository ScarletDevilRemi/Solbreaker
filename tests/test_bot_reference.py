import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from solbreaker.battle import FINISH_REASONS, pb_blob, pb_int
from solbreaker.bot_reference import read_scorecard, reference_roster, replay_vehicles, summarize


class ScorecardTests(unittest.TestCase):
    def capture(self, path, *, arena=1234, end=b'\x86q\x01.', omit_owner=False, winner=1, reason=None,
                health=(), version='11.22.0_apple', owner_public_damage=99):
        meta = dict(version=version, arenaUniqueId=1234, mapName='sample',
                    mapId=3, dbid='75', vehicleCompDescriptor=150)
        owner = b''.join(pb_int(k, v) for k, v in (
            (101, 75), (102, 1), (1, 100), (4, 3), (5, 2), (7, 1), (8, 99), (18, 1)))
        payload = pb_int(1, 3) + pb_int(3, winner)
        if reason is not None:
            payload += pb_int(4, reason)
        if not omit_owner:
            payload += pb_blob(8, owner)
        for i in range(14):
            tank = 75 + i
            record = pb_int(101, tank) + pb_int(102, 1 + i // 7) + pb_int(103, tank * 2)
            if i == 0:
                record += b''.join(pb_int(125, value) for value in health)
            if i < 3:
                record += pb_int(8, (owner_public_damage, 99, 199)[i])
            payload += pb_blob(301, pb_int(1, i + 1) + pb_blob(2, record))
        raw = b'\x80\x02\x8a\x02' + struct.pack('<h', arena) + b'T' + struct.pack('<I', len(payload)) + payload + end
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('meta.json', json.dumps(meta))
            archive.writestr('battle_results.dat', raw)

    def test_resolves_anonymous_roster_and_sums_scorecards(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            self.capture(path)
            info = reference_roster(path)
            self.assertEqual(info['owner_slot'], [1, 0])
            self.assertEqual(info['finish_reason'], 'unknown')
            self.assertEqual(info['owner_context'], dict(team_damage=397, damage_rank=2, team_damage_share=99/397))
            self.assertEqual(replay_vehicles(path), {i+1: (1+i//7, (75+i)*2) for i in range(14)})
            self.assertEqual(info['teams'][2], list(range(164, 178, 2)))
            self.assertEqual(summarize([path]), dict(matches=1, won=1, draw=0, survived=1,
                shots=3, hits=2, penetrations=1, damage=99, kills=1))

    def test_finish_reason_is_independent_of_winner_or_draw(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            cases = [(1, 1, 'elimination'), (0, FINISH_REASONS['timeout'], 'timeout'),
                     (2, FINISH_REASONS['capture'], 'capture'), (1, FINISH_REASONS['disconnect'], 'departure'),
                     (1, FINISH_REASONS['supremacy'], 'supremacy'),
                     (2, FINISH_REASONS['supremacy_timeout'], 'supremacy_timeout'),
                     (2, 99, 'unknown'), (0, None, 'unknown')]
            for winner, code, reason in cases:
                with self.subTest(winner=winner, code=code):
                    self.capture(path, winner=winner, reason=code)
                    self.assertEqual(reference_roster(path)['finish_reason'], reason)
                    self.assertEqual(read_scorecard(path)['draw'], winner == 0)

    def test_unsuffixed_scorecard_requires_its_exact_version_and_valid_recorder(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            self.capture(path, version='11.22.0', winner=2)
            result = reference_roster(path, version='11.22.0')
            self.assertEqual(result['owner_slot'], [1, 0])
            self.assertFalse(result['owner_stats']['won'])
            self.assertEqual(result['owner_stats'], read_scorecard(path, version='11.22.0'))
            for reader in (reference_roster, read_scorecard):
                with self.subTest(reader=reader), self.assertRaisesRegex(ValueError, 'version'):
                    reader(path)
            self.capture(path, version='11.22.0', owner_public_damage=98)
            with self.assertRaisesRegex(ValueError, 'damage differs'):
                reference_roster(path, version='11.22.0')
            self.capture(path, version='11.23.0')
            with self.assertRaisesRegex(ValueError, 'version'):
                reference_roster(path, version='11.23.0')

    def test_optional_result_health_rejects_missing_ambiguous_or_out_of_range_maxima(self):
        from solbreaker.bot_reference import _validated_roster
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            for fields, expected in [((),None), ((875,),875), ((875,875),None), ((0,),None), ((32768,),None)]:
                self.capture(path, health=fields)
                maxima = {}
                _validated_roster(path, public_max_hp=maxima)
                self.assertEqual(maxima.get(1), expected)

    def test_both_roster_interfaces_reject_invalid_participants(self):
        from solbreaker.bot_reference import _read_result
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            self.capture(path)
            meta, stats, participants, damage, reason = _read_result(path)
            for update in ((1, 80, 1, 4), (0, 80, 1, 4), (2, 80, 0, 4), (2, 80, 1, 0x10000)):
                malformed = [participants[0], update, *participants[2:]]
                with patch('solbreaker.bot_reference._read_result', return_value=(meta, stats, malformed, damage, reason)):
                    for read in (replay_vehicles, reference_roster):
                        with self.subTest(update=update, read=read), self.assertRaises(ValueError):
                            read(path)

    def test_rejects_unrecognized_envelopes_and_invalid_result_identity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            for kwargs in (dict(arena=1235), dict(end=b'unsupported data'), dict(omit_owner=True)):
                with self.subTest(kwargs=kwargs):
                    self.capture(path, **kwargs)
                    with self.assertRaises(ValueError):
                        read_scorecard(path)
