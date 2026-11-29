"""Exercise temporary local sign-in over HTTP without redistributing game resources."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from solbreaker import dvpl, multiplayer_accounts
from solbreaker.build_info import BUILD_SHA256, VERSION


class MultiplayerAccountsTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_distinct_game_sessions_and_temporary_storage(self):
        with TemporaryDirectory() as temporary:
            game = Path(temporary).resolve()
            (game / 'Data').mkdir()
            (game / 'Data/regions_publish.yaml.dvpl').write_bytes(
                dvpl.encode(b'Common: {}\nRegions: {Europe: {}}\n'))
            facts = dict(game=str(game), version=VERSION, exe_sha256=BUILD_SHA256)
            # Only the commercial donor, vehicle model and map patch are replaced.
            # Bootstrap, HTTP handling, password hashing and persisted sessions are real.
            with (patch('solbreaker.bootstrap.inspect_server_game', return_value=facts),
                  patch('solbreaker.bootstrap.load_vehicle'),
                  patch('solbreaker.server.validate_snapshot'),
                  patch('solbreaker.proving_ground_map.install')):
                async with multiplayer_accounts.isolated_players(game) as (server, players):
                    state = server.lab
                    ids = {player.id for player in players}
                    self.assertEqual(len(ids), 2)
                    self.assertEqual(len({player.nickname for player in players}), 2)
                    self.assertFalse(server.accounts.autocreate)
                    self.assertEqual(server.counters['http_request'], 8)
                    for sessions in (server.accounts.access, server.accounts.game):
                        self.assertEqual({entry.account_id for key, entry in sessions.items()
                                          if server.accounts.valid(sessions, key)}, ids)
                    db_path = server.accounts.store.db.execute('PRAGMA database_list').fetchone()[2]
                    self.assertEqual(Path(db_path).parent, state / 'private')
                self.assertFalse(state.exists())

    def test_identity_mismatch_stops_before_returning_players(self):
        replies = [{'status': 'ok', 'spa_id': 1}, {'user': 2, 'access_token': 'unused'}]
        with (patch.object(multiplayer_accounts, '_post', side_effect=replies),
              self.assertRaisesRegex(ValueError, 'did not match')):
            multiplayer_accounts._register_and_sign_in(0, 'CheckPlayer1')
