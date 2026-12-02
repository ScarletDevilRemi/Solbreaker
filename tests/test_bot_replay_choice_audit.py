from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest

from solbreaker.bot_demonstrations import read_capture
from solbreaker.bot_replay_choice_audit import audit_replays
from solbreaker.neural_tank_replays import FORMAT, _save_identities, _token
from solbreaker.replay_inspector import ReplayError
from tests.test_bot_demonstrations import capture, position, update


class ReplayChoiceAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_projectile_set_and_feedback_do_not_supply_player_intent(self):
        tracer = update(50, 29, struct.pack('<II29x', 100, 9876))
        rows = [(10, 4., position(100, 1, 0)), (4, 4.1, struct.pack('<I', 109)),
                (8, 4.2, update(100, 0, b'\1')), (8, 4.2, tracer),
                (4, 4.25, struct.pack('<I', 110)), (8, 4.3, tracer),
                (8, 4.45, update(50, 20, struct.pack('<I12x', 9876))),
                (8, 4.5, update(50, 38, struct.pack('<II2x', 107, 16)))]
        report = audit_replays([capture(self.root/'player-private-name.wotbreplay', rows)])
        counts = report['counts']
        self.assertEqual(counts['confirmed_projectiles'], 1)
        self.assertEqual(report['replicated_live_opponents_at_confirmed_projectile'][6], 1)
        self.assertEqual(counts['private_feedback_with_known_opponent_id'], 1)
        self.assertEqual(counts['verified_roster_choice_labels'], 0)
        self.assertNotIn('private-name', json.dumps(report))

    def test_reference_matches_arena_when_stream_bytes_change(self):
        old = capture(self.root/'old', [(10, 4., position(100, 1, 0))], arena=180)
        _, data = read_capture(old)
        digest = sha256(data).hexdigest()
        manifest = dict(format=FORMAT, card_schema_sha256='cards', cases=[dict(recording_id=digest)],
                        sources=[dict(stream_sha256=digest)])
        raw = json.dumps(manifest).encode()
        stamp = sha256(raw).hexdigest()
        (self.root/'manifest.json').write_bytes(raw)
        (self.root/'summary.json').write_text(json.dumps(dict(manifest_sha256=stamp, card_schema_sha256='cards')))
        key = '89' * 32
        _save_identities(self.root, dict(key=key, manifest_sha256=stamp,
                                         identities={digest: ['owner', _token(key, 'arena', 180)]}))
        changed = capture(self.root/'changed', [(10, 4., position(100, 2, 0))], arena=180)
        other = capture(self.root/'other', [(10, 4., position(100, 2, 0))], arena=181, gameplay=1)
        comparison = audit_replays([changed, other], reference=self.root)['reference_comparison']
        self.assertEqual(comparison['new_streams'], 2)
        self.assertEqual(comparison['same_complete_arenas'], 1)
        self.assertEqual(comparison['new_complete_arenas'], 0)
        self.assertEqual(sum(comparison['new_streams_excluded'].values()), 1)
        with self.assertRaisesRegex(ReplayError, 'Repeated arena'):
            audit_replays([old, changed])
