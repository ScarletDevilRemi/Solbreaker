import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from solbreaker.battle import pb_blob, pb_int
from solbreaker.bot_reference import read_scorecard, reference_roster, replay_vehicles, summarize


class ScorecardTests(unittest.TestCase):
    def capture(self, path, *, arena=1234, end=b'\x86q\x01.', omit_owner=False):
        meta = dict(version='11.22.0_apple', arenaUniqueId=1234, mapName='sample',
                    mapId=3, dbid='75', vehicleCompDescriptor=150)
        owner = b''.join(pb_int(k, v) for k, v in (
            (101, 75), (102, 1), (1, 100), (4, 3), (5, 2), (7, 1), (8, 99), (18, 1)))
        payload = pb_int(1, 3) + pb_int(3, 1)
        if not omit_owner:
            payload += pb_blob(8, owner)
        for i in range(14):
            tank = 75 + i
            record = pb_int(101, tank) + pb_int(102, 1 + i // 7) + pb_int(103, tank * 2)
            if i in (0, 1, 2):
                record += pb_int(8, 199 if i == 2 else 99)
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
            self.assertEqual(info['owner_context'], dict(team_damage=397, damage_rank=2, team_damage_share=99/397))
            self.assertEqual(replay_vehicles(path), {i+1: (1+i//7, (75+i)*2) for i in range(14)})
            self.assertEqual(info['teams'][2], list(range(164, 178, 2)))
            self.assertEqual(summarize([path]), dict(matches=1, won=1, draw=0, survived=1,
                shots=3, hits=2, penetrations=1, damage=99, kills=1))

    def test_both_roster_interfaces_reject_invalid_participants(self):
        from solbreaker.bot_reference import _read_result
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.wotbreplay'
            self.capture(path)
            meta, stats, participants, damage = _read_result(path)
            for update in ((1, 80, 1, 4), (0, 80, 1, 4), (2, 80, 0, 4), (2, 80, 1, 0x10000)):
                malformed = [participants[0], update, *participants[2:]]
                with patch('solbreaker.bot_reference._read_result', return_value=(meta, stats, malformed, damage)):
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
