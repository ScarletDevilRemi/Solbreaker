"""Replay record 0x27: the aim point hypothesis on locally available recordings (read only)."""
import os
from pathlib import Path
import struct
import unittest
import zipfile
import io
import json

from solbreaker.rl import replay_records as rr

REPLAYS = Path(os.environ.get('SOLBREAKER_REPLAYS', Path.home() / 'Downloads/training replays'))
FILES = sorted(REPLAYS.glob('*.wotbreplay'))[:12] if REPLAYS.is_dir() else []


def _synthetic(tmp):
    """A minimal stream: avatar 1, own vehicle 7, one 0x27 point and one own tracer toward it."""
    def record(kind, t, payload):
        return struct.pack('<IIf', len(payload), kind, t) + payload
    body = struct.pack('<I', rr.MAGIC) + bytes(8) + b'\x00' + b'\x0711.22.0' + b'\x00'
    body += record(0x00, 0., struct.pack('<I', 1))
    body += record(0x01, 0., struct.pack('<I', 1) + bytes(40) + struct.pack('<I', 7))
    body += record(0x0A, 0., rr.POSITION.pack(7, 0, 0, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0))
    body += record(0x27, 1., rr.CAMERA.pack(0., 15., 0., 1., 100., 0., 0.))
    tracer = rr.TRACER.pack(7, 1, 0, 0., 1., 0., 0., 0., 800., 9.81)
    body += record(0x08, 1.01, struct.pack('<III', 1, rr.AVATAR_TRACER, len(tracer)) + tracer)
    path = Path(tmp) / 'synthetic.wotbreplay'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('meta.json', json.dumps({'mapName': 'test'}))
        archive.writestr('data.wotreplay', body)
    return path


class SyntheticTests(unittest.TestCase):
    def test_own_vehicle_and_aim_error_are_decoded(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            row = rr.analyse(_synthetic(tmp))
        self.assertEqual(row['vehicle'], 7)
        self.assertEqual(row['own_shots'], 1)
        self.assertLess(row['own_error_deg_median'], 1e-6)


@unittest.skipUnless(FILES, 'No local training replays')
class LocalReplayTests(unittest.TestCase):
    def test_own_shells_leave_toward_the_0x27_point(self):
        own, other = [], []
        for path in FILES:
            row = rr.analyse(path)
            self.assertGreater(row['camera_records'], 0)
            self.assertIsNotNone(row['vehicle'])
            self.assertGreater(row['camera_hz'], 40)
            if row['own_error_deg_median'] is not None:
                own.append(row['own_error_deg_median'])
            if row['other_error_deg_median'] is not None:
                other.append(row['other_error_deg_median'])
        own.sort(), other.sort()
        self.assertLess(own[len(own) // 2], 1.)       # dispersion-sized
        self.assertGreater(other[len(other) // 2], 10.)


if __name__ == '__main__':
    unittest.main()
