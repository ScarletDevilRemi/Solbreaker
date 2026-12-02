from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from solbreaker.base import BaseEndpoint, BattleRefused
from solbreaker.profile import account_snapshot, PROVING_GROUND_TITLE
from solbreaker.rooms import RoomManager
from solbreaker.training_config import (PROVING_GROUND_ID, PROVING_GROUND_KEY, PROVING_GROUND_MODE,
                                       TrainingConfig)


class ProvingGroundHangarTests(unittest.TestCase):
    def endpoint(self):
        base = BaseEndpoint.__new__(BaseEndpoint)
        base.game = Path('prepared-client')
        base.map_spec = SimpleNamespace(map_id=6, key='rudniki')
        ground = SimpleNamespace(map_id=PROVING_GROUND_ID, key=PROVING_GROUND_KEY)
        base.map_specs = {6: base.map_spec, PROVING_GROUND_ID: ground}
        base.map_catalog = {i: spec.key for i, spec in base.map_specs.items()}
        base.server = SimpleNamespace(
            event=Mock(), training_config=TrainingConfig(mode='bots', map='rudniki', battle_mode='gravity'),
            accounts=SimpleNamespace(get=lambda i: SimpleNamespace(identity=lambda: {'id': i})))
        base.clients = {i: SimpleNamespace(account_id=i, phase='account', account_created=True,
                        arena_id=None, reliable_window_used=0) for i in (1, 2)}
        base.arenas = Mock(sandbox_enabled=False)
        base.arenas.create.return_value = SimpleNamespace(result_id='test', vehicles={})
        base.map_runtime = Mock(return_value={'terrain': None, 'collision_scene': None})
        base.begin_load = Mock()
        return base

    def test_card_presence_is_conditional(self):
        state = {'revision': 1, 'credits': 0}
        inventory = {'descriptor': '01', 'shells': []}
        for installed in (True, False):
            modes = account_snapshot(None, None, state, inventory,
                                     proving_ground=installed)['cache']['gameModes']
            self.assertEqual(PROVING_GROUND_MODE in modes, installed)
            if installed:
                self.assertEqual(modes[PROVING_GROUND_MODE]['name'], 'arcade')
                self.assertEqual(modes[PROVING_GROUND_MODE]['titleString'], PROVING_GROUND_TITLE)

    def test_snapshot_uses_native_vehicle_lock_and_delta_tombstone(self):
        state = {'revision': 1, 'credits': 0}
        inventory = {'descriptor': '01', 'shells': []}
        locked = account_snapshot(None, None, state, inventory,
                                  vehicle_locks=(42,))['cache']['vehsLock']
        cleared = account_snapshot(1, None, state, inventory,
                                   cleared_vehicle_locks=(42,))['cache']['vehsLock']
        self.assertEqual(locked, {42: (1, 0)})
        self.assertEqual(cleared, {42: None})

    def test_arena_vehicle_is_locked_until_its_result_is_recorded(self):
        base = self.endpoint()
        player = SimpleNamespace(inventory_id=42)
        arena = SimpleNamespace(players={1: player}, finished_at=None, started=True,
                                recorded_accounts=set())
        base.arenas = SimpleNamespace(arenas={'battle': arena})
        self.assertEqual(base.locked_vehicle_ids(1), {42})
        with self.assertRaisesRegex(ValueError, 'still in a battle'):
            base.require_vehicle_available(1, 42)
        arena.finished_at = 10.
        arena.recorded_accounts.add(1)
        self.assertEqual(base.locked_vehicle_ids(1), set())

    def test_card_overrides_previous_map_and_rules(self):
        base = self.endpoint()
        base.start_battle(1, base.clients[1], map_id=6, game_mode=PROVING_GROUND_MODE)
        options = base.arenas.create.call_args.kwargs
        self.assertEqual(options['map_spec'].map_id, PROVING_GROUND_ID)
        self.assertFalse(options['training'].bots_enabled)
        self.assertEqual((options['training'].minutes, options['training'].unlimited_lives), (0, True))
        self.assertEqual((options['bot_game'], options['bot_roster']), (base.game, ()))
        self.assertEqual(base.server.training_config.map, 'rudniki')
        base.begin_load.assert_called_once()

    def test_missing_map_refuses_stale_selection(self):
        base = self.endpoint()
        del base.map_catalog[PROVING_GROUND_ID]
        with self.assertRaisesRegex(BattleRefused, 'not installed'):
            base.start_battle(1, base.clients[1], map_id=-1, game_mode=PROVING_GROUND_MODE)
        base.arenas.create.assert_not_called()

    def test_random_bots_omit_proving_ground(self):
        base = self.endpoint()
        base.server.training_config = TrainingConfig(mode='bots')
        with patch('secrets.choice', side_effect=lambda rows: rows[0]) as choice:
            base.start_battle(1, base.clients[1], map_id=-1, game_mode=7)
        self.assertEqual(choice.call_args.args[0], (6,))

    def test_friends_can_start_on_the_same_team(self):
        base = self.endpoint()
        arena = base.arenas.create.return_value
        arena.vehicles = {205: object(), 212: object(), 213: object()}
        arena.players = {1: SimpleNamespace(vehicle_id=212), 2: SimpleNamespace(vehicle_id=205)}
        base.rooms = RoomManager(base)
        room = base.rooms.create(1, map_id=PROVING_GROUND_ID)
        base.rooms.join(2, room.id, team=1)
        base.rooms.ready(1, True)
        base.rooms.ready(2, True)
        base.rooms.start(1)
        accounts, = base.arenas.create.call_args.args
        self.assertEqual([a['team'] for a in accounts], [1, 1])
        options = base.arenas.create.call_args.kwargs
        self.assertEqual((options['map_spec'].map_id, options['bot_game'], options['bot_roster']),
                         (PROVING_GROUND_ID, base.game, ()))
        self.assertFalse(options['solo'])
        base.begin_load.assert_called_once()
        event, = (c for c in base.server.event.call_args_list if c.args == ('shared_requested',))
        self.assertEqual(event.kwargs['player_vehicles'], {'1': 212, '2': 205})

    def test_mac_solo_requests_use_normal_refusal_before_queue_or_arena_creation(self):
        from solbreaker.account import join_failure
        from solbreaker.build_info import MACOS_VERSION, VERSION
        base = self.endpoint()
        base.server.manifest = {'version': MACOS_VERSION}
        base.matchmaking_enabled = True
        base.send = Mock()
        client = base.clients[1]
        for mode in (1, 7, PROVING_GROUND_MODE):
            base.start_battle(1, client, game_mode=mode)
            base.send.assert_called_with(1, client, b'\x13' + join_failure(base.JOIN_WRONG_ARENA_STATE))
            self.assertEqual(client.phase, 'account')
        base.arenas.create.assert_not_called()
        base.begin_load.assert_not_called()
        base.server.manifest['version'] = VERSION
        self.assertFalse(base.graphical_battle_blocked)

    def test_only_the_verified_1121_mac_executable_enters_the_native_battle(self):
        from solbreaker.build_info import MACOS_11_21_SHA256, MACOS_11_21_VERSION, MACOS_BUILD_SHA256, MACOS_VERSION

        for version, digest, admitted in (
            (MACOS_11_21_VERSION, MACOS_11_21_SHA256, True),
            (MACOS_11_21_VERSION, None, False),
            (MACOS_11_21_VERSION, MACOS_BUILD_SHA256, False),
            (MACOS_VERSION, MACOS_BUILD_SHA256, False),
            (MACOS_VERSION, MACOS_11_21_SHA256, False),
        ):
            with self.subTest(version=version, digest=digest):
                base = self.endpoint()
                base.server.manifest = dict(version=version, exe_sha256=digest)
                base.send = Mock()
                base.start_battle(1, base.clients[1], map_id=6, game_mode=7)
                self.assertEqual(base.arenas.create.call_count, int(admitted))
                self.assertEqual(base.begin_load.call_count, int(admitted))
                if not admitted:
                    base.send.assert_called_once()

    def test_mac_room_owner_keeps_room_and_receives_normal_command_error(self):
        import struct
        from solbreaker.account import command_response, join_failure
        from solbreaker.build_info import MACOS_VERSION
        from solbreaker.localization import MACOS_BATTLE_NOTICE
        base = self.endpoint()
        base.server.manifest = {'version': MACOS_VERSION}
        base.send = Mock()
        room = base.rooms.create(1, map_id=PROVING_GROUND_ID)
        base.rooms.join(2, room.id, team=1)
        base.rooms.ready(1, True)
        base.rooms.ready(2, True)
        client = base.clients[1]
        for request in (99, 202):
            with self.subTest(request=request):
                body = struct.pack('<HHqii', request, 411, 1, 1, 0)
                self.assertTrue(base.native_rooms.command(client, 140, body, request, 411))
                expected = (join_failure(base.JOIN_WRONG_ARENA_STATE) if request == 202 else
                            command_response(request, -1, message=MACOS_BATTLE_NOTICE[1]))
                self.assertIn((1, client, b'\x13' + expected), [c.args for c in base.send.call_args_list])
        self.assertIsNone(room.arena_id)
        self.assertTrue(room.members[1].ready and room.members[2].ready)
        base.arenas.create.assert_not_called()
        base.begin_load.assert_not_called()

    def test_mac_reconnect_and_reserved_training_seat_never_start_a_battle(self):
        from solbreaker.base import ClientSession, ReconnectLease
        from solbreaker.build_info import MACOS_VERSION
        base = self.endpoint()
        base.server.manifest = {'version': MACOS_VERSION}
        base.send = Mock()
        client = ClientSession(b'test', 1)
        base.clients = {1: client}
        base.arenas.get.return_value = None
        for choose in (False, True):
            base.reconnects = {1: ReconnectLease(1, 'prior', 1000, choose_tank=choose)}
            client.blocked_battle_reconnect = False
            self.assertFalse(base._claim_reconnect(client, 3))
            self.assertTrue(client.blocked_battle_reconnect)
            self.assertFalse(base.reconnects)
            self.assertEqual(client.phase, 'account')
            self.assertIsNone(client.arena_id)
            self.assertFalse(client.reconnect_replay)
        base.send.assert_not_called()  # New Account must initialize before the notice.
        base.reconnects = {1: ReconnectLease(1, 'prior', 1000, choose_tank=True)}
        self.assertTrue(base.resume_training(1, client, 42))
        self.assertFalse(base.reconnects)
        base.send.assert_called_once()
        base.arenas.create.assert_not_called()
        base.begin_load.assert_not_called()

    def test_mac_refusal_explanation_matches_client_and_server_locales(self):
        import yaml
        from solbreaker.build_info import MACOS_11_21_VERSION
        from solbreaker.localization import additional_labels, BATTLE_REFUSAL_LABEL, MACOS_BATTLE_NOTICE
        from solbreaker.macos_game_login import _server_labels
        for locale, index in (('en', 1), ('ru', 0)):
            self.assertEqual(yaml.safe_load(additional_labels(locale, battle_blocked=True))[BATTLE_REFUSAL_LABEL],
                             MACOS_BATTLE_NOTICE[index])
            self.assertEqual(_server_labels(locale == 'ru')[BATTLE_REFUSAL_LABEL], MACOS_BATTLE_NOTICE[index])
            self.assertNotIn(BATTLE_REFUSAL_LABEL, _server_labels(locale == 'ru', MACOS_11_21_VERSION))
            self.assertNotIn(BATTLE_REFUSAL_LABEL, yaml.safe_load(additional_labels(locale)))

    def test_reconnect_notice_follows_hangar_initialization_and_only_appears_once(self):
        import struct
        import tempfile
        from solbreaker.account import join_failure
        from solbreaker.base import ClientSession
        from solbreaker.build_info import MACOS_VERSION
        base = self.endpoint()
        base.server.manifest = {'version': MACOS_VERSION}
        base.send = Mock()
        base.progression = None
        client = ClientSession(b'test', 2, account_created=True, blocked_battle_reconnect=True)
        base.clients = {1: client}
        expected = b'\x13' + join_failure(base.JOIN_WRONG_ARENA_STATE)
        with tempfile.TemporaryDirectory() as folder:
            base.server.lab = Path(folder)
            (base.server.lab / 'private').mkdir()
            body = struct.pack('<HH', 9, 11210)
            with patch('solbreaker.base.base_elements', return_value=[(144, None, body)]):
                base.handle_elements(1, client, b'')
                self.assertTrue(client.blocked_battle_reconnect)
                client.account_revision = 1
                base.handle_elements(1, client, b'')
                base.handle_elements(1, client, b'')
        self.assertEqual(sum(c.args[2] == expected for c in base.send.call_args_list), 1)
        self.assertEqual(client.phase, 'account')
        self.assertFalse(client.blocked_battle_reconnect)
        self.assertFalse(client.reconnect_replay)
