"""Synthetic observer streams, independent of locally saved matches and the game."""
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from solbreaker.bot_demonstrations import PACKAGED_VERSION, VERSION, extract, main
from solbreaker.replay_inspector import HEADER_STRUCT, MAGIC, POSITION_STRUCT, ReplayError


def blob(data):
    return bytes([len(data)]) + data


def record(kind, at, data):
    return HEADER_STRUCT.pack(len(data), kind, at) + data


def update(entity, index, data):
    return struct.pack('<III', entity, index, len(data)) + data


def period(value):
    return update(50, 48, b'\3' + blob(b'\x1a' + blob(bytes([8, value]))))


def vehicle(entity, name, team):
    public = blob(name) + blob(b'tank') + struct.pack('<BI', team, 0)
    props = b'\x06\0\0\1\1\2\0\0\3\x64\0\4\0\0\5' + public
    return struct.pack('<IH32xI', entity, 2, len(props)) + props


def position(entity, x, z):
    return POSITION_STRUCT.pack(entity, 0, 0, x, 0, z, 0, 0, 0, 0, 0, 0, 1)


def capture(path, observations, *, nickname=b'SyntheticRecorder', owner_team=1, arena=123, gameplay=0, countdown=(),
            version=VERSION, stream_version=None):
    name = b'SyntheticRecorder'
    meta = dict(version=version, arenaUniqueId=str(arena), arenaBonusType=1, mapId=4, mapName='sample',
                playerName=name.decode(), title='Mock private title', dbid=19789)
    base = blob(name) + struct.pack('<QI', arena, (gameplay << 16) | 4)
    cell = struct.pack('<BI', owner_team, 100)
    names = [nickname] + [f'SyntheticOther{i}'.encode() for i in range(1, 14)]
    rows = [(0, 0, struct.pack('<IHI', 50, 1, len(base)) + base),
            (1, .1, bytes(36) + struct.pack('<I', len(cell)) + cell),
            (8, .1, period(1))]
    rows.extend((5, .2, vehicle(100 + i, name, 1 if i < 7 else 2)) for i, name in enumerate(names))
    rows += [(8, .5, period(2)), (10, 1, position(100, 0, 0)), *countdown, (8, 3, period(3))]
    rows += observations
    rows += [(8, 10, period(4)), (10, 11, position(100, 2, 0))]
    stream = struct.pack('<III', MAGIC, 0, 0) + b'\0' + blob((stream_version or version).encode()) + b'\0'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('meta.json', json.dumps(meta))
        archive.writestr('data.wotreplay', stream + b''.join(record(*row) for row in rows))
        archive.writestr('battle_results.dat', b'unused private member')
    return path


class DemonstrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'synthetic-private-filename.wotbreplay'

    def test_recording_owner_live_window_and_anonymous_observations(self):
        rows = [(10, 3.0, position(107, 1, 0)),  # Enemy proximity cannot enter the ally input.
                (10, 3.1, position(100, 0, 0)),
                (10, 3.2, position(101, 25, 0)), (10, 3.2, position(102, 50, 10)),
                (10, 3.3, position(100, 0, 0)),
                (4, 3.4, struct.pack('<I', 101)), (7, 3.5, update(102, 3, struct.pack('<h', 0))),
                (10, 3.6, position(100, 2, 0)),
                (10, 3.7, position(103, 90, 0)), (10, 3.8, position(100, 3, 0)),
                (10, 4.9, position(100, 3, 0)),
                (7, 5.0, update(100, 1, b'\0')), (10, 5.1, position(100, 3, 0))]
        match, = extract([capture(self.path, rows)])['matches']
        self.assertEqual([len(s) for s in match['segments']], [4, 1])
        self.assertEqual(match['context'], [[None, [25, 0, 37.5, 5, 2], None, [90, 0, None, None, 0]], [None]])
        self.assertEqual(match['team'], 1)
        self.assertEqual(match['evidence']['owner_death'], 5)
        self.assertEqual(match['evidence']['period_start'], 3)
        self.assertEqual(match['evidence']['period_end'], 10)
        output = json.dumps(match)
        for private in ('Mock private title', 'SyntheticRecorder', 'SyntheticOther', '19789', self.path.name):
            self.assertNotIn(private, output)

    def test_one_group_per_match_sorted_independent_of_input_order(self):
        a = capture(self.path, [(10, 4, position(100, 0, 0))])
        b = capture(self.root / 'b.wotbreplay', [(10, 4, position(100, 0, 0))], arena=456)
        self.assertEqual(extract([a, b]), extract([b, a]))
        with self.assertRaisesRegex(ReplayError, 'Duplicate match'):
            extract([a, a])

    def test_refuse_identity_mismatch_and_nonmonotonic_capture(self):
        for kwargs in ({'nickname': b'Other'}, {'owner_team': 2}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ReplayError, 'Vehicle and Avatar disagree'):
                extract([capture(self.path, [], **kwargs)])
        with self.assertRaisesRegex(ReplayError, 'gameplay code'):
            extract([capture(self.path, [], gameplay=1)])
        rows = [(10, 5, position(100, 0, 0)), (10, 4, position(100, 0, 0))]
        with self.assertRaisesRegex(ReplayError, 'time order'):
            extract([capture(self.path, rows)])

    def test_mixed_versions_are_explicit_and_bound_to_the_stream(self):
        rows = [(10, 4, position(100, 1, 0))]
        apple = capture(self.path, rows)
        other = capture(self.root / 'other.wotbreplay', rows, arena=456, version=PACKAGED_VERSION)
        with self.assertRaises(ReplayError):
            extract([other])
        result = extract([apple, other], include_unsuffixed=True)
        self.assertEqual(len(result['matches']), 2)
        manifest, output = self.root / 'files.json', self.root / 'out.json'
        manifest.write_text(json.dumps([apple.name, other.name]))
        main(['--inputs', str(manifest), '--output', str(output), '--include-unsuffixed'])
        self.assertEqual(json.loads(output.read_bytes()), result)
        for archive_version, stream_version in ((PACKAGED_VERSION, VERSION), ('11.23.0', '11.23.0')):
            with self.subTest(version=archive_version), self.assertRaises(ReplayError):
                extract([capture(other, rows, version=archive_version, stream_version=stream_version)],
                        include_unsuffixed=True)

    def test_duplicate_pose_teleport_and_unconfirmed_shot(self):
        shot = struct.pack('<II29x', 100, 10101)
        rows = [(10, 4, position(100, 0, 0)), (10, 4, position(100, 0, 0)),
                (10, 4.1, position(100, 99, 0)), (10, 4.1, position(100, 100, 0)),
                (8, 4.2, update(100, 0, b'\1')), (8, 4.2, update(50, 29, shot)),
                (8, 4.3, update(50, 29, shot)), (8, 4.5, update(50, 20, struct.pack('<I12x', 10101))),
                (8, 4.6, update(50, 29, struct.pack('<II29x', 100, 10102)))]
        match, = extract([capture(self.path, rows)])['matches']
        self.assertEqual([len(s) for s in match['segments']], [1, 1, 1])
        self.assertEqual(len(match['shots']), 1)
        self.assertAlmostEqual(match['shots'][0], 4.2, places=5)
        self.assertEqual(match['evidence']['owner_tracers'], 2)

    def test_cli_writes_private_json_and_keeps_output_if_input_invalid(self):
        capture(self.path, [(10, 4, position(100, 0, 0))])
        inputs = self.root / 'files.json'
        out = self.root / 'dataset.json'
        inputs.write_text(json.dumps([self.path.name]))
        self.assertEqual(main(['--inputs', str(inputs), '--output', str(out)]), 0)
        if os.name == 'posix':
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        before = out.read_bytes()
        inputs.write_text('[]')
        with self.assertRaises(SystemExit):
            main(['--inputs', str(inputs), '--output', str(out)])
        self.assertEqual(out.read_bytes(), before)
