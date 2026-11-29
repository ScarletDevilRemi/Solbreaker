import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless

from solbreaker.multiplayer_check import LocalTestLobby, run


class MultiplayerCheckTests(IsolatedAsyncioTestCase):
    def test_headless_lobby_refuses_a_network_transport(self):
        with self.assertRaisesRegex(RuntimeError, 'cannot accept network connections'):
            LocalTestLobby.__new__(LocalTestLobby).connection_made(object())

    async def test_invalid_resource_manifest_is_rejected(self):
        with TemporaryDirectory() as temp:
            state = Path(temp)
            manifest = state / 'manifest.json'
            manifest.write_text(json.dumps({'game': ''}))
            with self.assertRaisesRegex(ValueError, 'game resources path'):
                await run(state)
            self.assertEqual(list(state.iterdir()), [manifest])

    @skipUnless(os.environ.get('SOLBREAKER_TEST_STATE'), 'Requires a prepared game resource installation')
    async def test_multiplayer_lifecycle_with_owned_game(self):
        report = await run(Path(os.environ['SOLBREAKER_TEST_STATE']))
        self.assertEqual(report['registered_and_authenticated'], 2)
        self.assertEqual(report['queue'], {'enqueued': 2, 'cancelled': 1, 'admitted': 1, 'opposing_bots': 1})
        battle = report['training_room']
        self.assertEqual((battle['players'], battle['bots']), (2, 1))
        self.assertTrue(all(battle['player_shots']))
        self.assertTrue(all(battle['damage_to_opponent']))
        self.assertEqual((battle['saved_player_reports'], battle['room_battles']), (2, 1))
