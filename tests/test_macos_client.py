import hashlib
import json
from pathlib import Path
import plistlib
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from solbreaker import dvpl, macos_client, macos_game_login
from solbreaker.build_info import MACOS_11_21_VERSION, MACOS_VERSION, graphical_battle_blocked
from solbreaker.connection import key_id


class NativeGameTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.app, self.lab = self.root / 'Game.app', self.root / 'separate'
        contents = self.app / 'Contents'
        data = contents / 'Resources/Data'
        data.mkdir(parents=True)
        binary = contents / 'MacOS' / macos_client.EXECUTABLE
        binary.parent.mkdir()
        binary.write_bytes(b'unmodified game code')
        self.pin = dict(version=MACOS_VERSION, exe_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
        (data / 'version.txt.dvpl').write_bytes(dvpl.encode(MACOS_VERSION.encode()))
        (contents / 'Info.plist').write_bytes(plistlib.dumps({
            'CFBundleIdentifier': 'net.wargaming.wotblitz.macos',
            'CFBundleExecutable': macos_client.EXECUTABLE, 'CFBundleURLTypes': ['example'],
            'UTExportedTypeDeclarations': [{'UTTypeIdentifier': macos_client.REPLAY_TYPE,
                'UTTypeTagSpecification': {'public.filename-extension': 'wotbreplay'}}]}))
        for name in macos_client.CONNECTION_FILES:
            (data / name).write_bytes(dvpl.encode(b'Common: {}\nRegions: {Europe: {}}'))
        (contents / '_MASReceipt').mkdir()
        (contents / '_MASReceipt/receipt').write_bytes(b'publisher receipt')
        pub = rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key()
        pem = pub.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        self.profile = dict(version=1, game_version=self.pin['version'],
                            exe_sha256=self.pin['exe_sha256'], server_id=key_id(pem),
                            login_public_key=pem.decode(), advertise=dict(http='http://127.0.0.1:18080',
                            login='127.0.0.1:20016', base='127.0.0.1:20017'))
        self.connection = self.root / 'connection.json'
        self.connection.write_text(json.dumps(self.profile))
        self.calls = []
        self.app_preferences = {}

        def run(args):
            self.calls.append([str(arg) for arg in args])
            if args[:2] == ['/usr/bin/defaults', 'export']:
                return plistlib.dumps(self.app_preferences.get(args[2], {})).decode()
            if args[:2] == ['/usr/bin/defaults', 'write']:
                self.app_preferences.setdefault(args[2], {})[args[3]] = args[5:]
            if args[0] == '/bin/cp':
                shutil.copytree(args[-2], args[-1])
            return ''

        self.enterContext(patch.object(macos_client, '_source', return_value=(self.app, self.pin)))
        self.enterContext(patch.dict(macos_client.MACOS_PINS, {MACOS_VERSION: self.pin['exe_sha256']}))
        self.enterContext(patch.object(macos_client, '_run', side_effect=run))
        self.enterContext(patch.object(macos_client, 'report'))
        self.resources = self.enterContext(patch.object(macos_client, '_install_resources'))

        def swap(staged, current):
            old = self.root / 'old.app'
            current.rename(old)
            staged.rename(current)
            old.rename(staged)

        self.enterContext(patch.object(macos_client, '_replace_bundle', side_effect=swap))

    def prepare(self):
        macos_client.prepare(self.app, self.lab, self.connection)

    def test_prepare_launch_preserves_donor_and_reuses_profile(self):
        self.prepare()
        clone = self.lab / macos_client.APP
        self.assertTrue(macos_client.is_prepared(self.lab, self.connection))
        self.assertEqual((clone / 'Contents/_MASReceipt/receipt').read_bytes(), b'publisher receipt')
        self.assertEqual((clone / 'Contents/MacOS' / macos_client.EXECUTABLE).read_bytes(), b'unmodified game code')
        donor_info = plistlib.loads((self.app / 'Contents/Info.plist').read_bytes())
        info = plistlib.loads((clone / 'Contents/Info.plist').read_bytes())
        self.assertEqual(donor_info['CFBundleIdentifier'], 'net.wargaming.wotblitz.macos')
        self.assertNotEqual(donor_info['CFBundleIdentifier'], info['CFBundleIdentifier'])
        self.assertNotIn('CFBundleURLTypes', info)
        self.assertNotIn('UTExportedTypeDeclarations', info)
        self.assertEqual(info['UTImportedTypeDeclarations'], donor_info['UTExportedTypeDeclarations'])
        self.assertEqual(info['CFBundleDocumentTypes'], [{'CFBundleTypeName': 'WoT Blitz Replay',
            'CFBundleTypeRole': 'Viewer', 'LSHandlerRank': 'Alternate',
            'LSItemContentTypes': [macos_client.REPLAY_TYPE]}])
        self.assertTrue(macos_client.ENTITLEMENTS['com.apple.security.files.user-selected.read-only'])
        self.assertEqual(dvpl.read(clone / 'Contents/Resources/Data/loginapp_wot.pubkey.dvpl'),
                         self.profile['login_public_key'].encode())
        count = len(self.calls)
        self.prepare()
        self.assertEqual(self.calls[count:], [['/usr/bin/defaults', 'export', info['CFBundleIdentifier'], '-']])
        self.assertEqual(self.app_preferences, {info['CFBundleIdentifier']: {'AppleLanguages': ['en']}})
        self.app_preferences[info['CFBundleIdentifier']]['AppleLanguages'] = ['ru']
        self.connection.write_text(json.dumps({**self.profile, 'server_name': 'Renamed server'}))
        self.assertTrue(macos_client.is_prepared(self.lab, self.connection))
        self.assertTrue(macos_client.connect(self.lab, profile=self.connection)['restart_required'])
        renamed_info = plistlib.loads((clone / 'Contents/Info.plist').read_bytes())
        self.assertEqual(info['CFBundleIdentifier'], renamed_info['CFBundleIdentifier'])
        self.assertEqual(self.resources.call_args.args[2], 'Renamed server')
        self.assertEqual(macos_client.launch(self.lab, profile=self.connection, refresh_lan=True), 0)
        self.assertEqual(self.calls[-1], ['/usr/bin/open', '-W', '-a', str(clone)])
        self.assertEqual(self.app_preferences[info['CFBundleIdentifier']]['AppleLanguages'], ['ru'])
        replay = self.root / 'Imported replay.wotbreplay'
        replay.touch()
        self.assertEqual(macos_client.launch(self.lab, replay=replay), 0)
        self.assertEqual(self.calls[-1], ['/usr/bin/open', '-W', '-a', str(clone), str(replay)])

    def test_unavailable_preferences_fall_back_to_process_language(self):
        self.prepare()
        original = macos_client._run.side_effect
        def denied(args):
            if args[0] == '/usr/bin/defaults':
                raise PermissionError('preferences unavailable')
            return original(args)
        macos_client._run.side_effect = denied
        self.assertEqual(macos_client.launch(self.lab), 0)
        self.assertEqual(self.calls[-1][-3:], ['--args', '-AppleLanguages', '(en)'])

    def test_windowed_launch_preserves_other_graphics_settings_and_retries(self):
        from solbreaker.macos_window import configure_windowed
        from solbreaker.dava_scene import Archive

        self.prepare()
        project = self.root / 'DAVAProject'
        cache = project / 'cache'
        cache.mkdir(parents=True)
        startup = project / 'startupOptions.archive'
        native = cache / 'game_options_local_options.dat'
        backup = native.with_suffix('.dat.bk')
        header = b'KA\x01\x00' + struct.pack('<I', 2)
        def string(value):
            return b'\x04' + struct.pack('<I', len(value)) + value
        startup.write_bytes(header + string(b'vsync') + b'\x01\x01' + string(b'fullscreen') + b'\x01\x01')
        local = header + string(b'Fullscreen') + string(b'true') + string(b'FPSLimit') + string(b'60')
        native.write_bytes(local)
        backup.write_bytes(local.replace(b'true', b'junk'))
        original = startup.read_bytes()
        with self.assertRaisesRegex(ValueError, 'fullscreen setting'):
            configure_windowed(project)
        self.assertEqual(startup.read_bytes(), original)
        self.assertEqual(native.read_bytes(), local)
        backup.write_bytes(local)
        with patch.object(macos_client, '_project_directory', return_value=project):
            self.assertEqual(macos_client.launch(self.lab, windowed=True), 0)
        self.assertEqual(self.calls[-1], ['/usr/bin/open', '-W', '-a', str(self.lab / macos_client.APP)])
        self.assertEqual(startup.read_bytes(), original[:-1] + b'\x00')
        self.assertEqual(Archive(native.read_bytes()).load(), dict(FPSLimit='60', Fullscreen='false'))
        self.assertEqual(backup.read_bytes(), native.read_bytes())
        with patch('solbreaker.macos_window.atomic_write') as write:
            configure_windowed(project)
            write.assert_not_called()

    def test_windowed_launch_refuses_running_client_and_non_mac(self):
        from solbreaker.management_tasks import launch_client
        self.prepare()
        original = macos_client._run.side_effect
        macos_client._run.side_effect = lambda args: 'running' if args[0]=='/usr/bin/lsappinfo' else original(args)
        with patch('solbreaker.macos_window.configure_windowed') as configure:
            with self.assertRaisesRegex(ValueError, 'Quit this private game'):
                macos_client.launch(self.lab, windowed=True)
            configure.assert_not_called()
        self.assertTrue(all(args[0] != '/usr/bin/open' for args in self.calls))
        with patch('solbreaker.management_tasks.native_macos_client', return_value=False):
            with self.assertRaisesRegex(ValueError, 'requires a prepared native macOS game'):
                launch_client(self.lab, windowed=True)

    def test_windowed_option_seeds_missing_keys_in_an_initialized_profile(self):
        from solbreaker.dava_scene import Archive
        from solbreaker.macos_window import configure_windowed
        project = self.root / 'DAVAProject'
        with self.assertRaisesRegex(ValueError, 'initialize'):
            configure_windowed(project)
        (project / 'cache').mkdir(parents=True)
        configure_windowed(project)
        self.assertEqual(Archive((project / 'startupOptions.archive').read_bytes()).load(), {'fullscreen': 0})
        local = project / 'cache/game_options_local_options.dat'
        self.assertEqual(Archive(local.read_bytes()).load(), {'Fullscreen': 'false'})
        self.assertFalse(local.with_suffix('.dat.bk').exists())

    def test_rejects_donor_destination_and_invalid_profile(self):
        with self.assertRaisesRegex(ValueError, 'outside the original'):
            macos_client.prepare(self.app, self.app / 'new', self.connection)
        self.profile['server_id'] = 'x'
        self.connection.write_text(json.dumps(self.profile))
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            self.prepare()
        self.assertFalse(self.lab.exists())

    def test_tampered_endpoints_and_aliases_fail_before_launch(self):
        self.prepare()
        data = self.lab / macos_client.APP / 'Contents/Resources/Data'
        (data / macos_client.REGIONS[0]).write_bytes(dvpl.encode(b'wrong region'))
        with self.assertRaisesRegex(ValueError, 'connection resources'):
            macos_client.launch(self.lab)
        self.assertFalse(any(args[0] == '/usr/bin/open' for args in self.calls))
        profile = self.lab / macos_client.APP / 'Contents/Resources' / macos_client.PROFILE
        profile.unlink()
        profile.symlink_to(self.connection)
        self.assertFalse(macos_client.is_prepared(self.lab))

    def test_archived_build_has_its_own_profile_and_destination(self):
        self.prepare()
        self.pin['version'] = MACOS_11_21_VERSION
        with patch.dict(macos_client.MACOS_PINS, {MACOS_11_21_VERSION: self.pin['exe_sha256']}):
            second = self.root / 'archived'
            with self.assertRaisesRegex(ValueError, 'different pinned client build'):
                macos_client.prepare(self.app, second, self.connection)
            self.profile['game_version'] = MACOS_11_21_VERSION
            self.connection.write_text(json.dumps(self.profile))
            with self.assertRaisesRegex(ValueError, 'separate client folder'):
                self.prepare()
            with self.assertRaisesRegex(ValueError, 'resources changed'):
                macos_client.prepare(self.app, second, self.connection)
            (self.app/'Contents/Resources/Data/version.txt.dvpl').write_bytes(dvpl.encode(MACOS_11_21_VERSION.encode()))
            macos_client.prepare(self.app, second, self.connection)
            a, _, a_info = macos_client._read_state(self.lab)
            b, _, b_info = macos_client._read_state(second)
            self.assertEqual((a['version'], b['version']), (MACOS_VERSION, MACOS_11_21_VERSION))
            self.assertNotEqual(a_info['CFBundleIdentifier'], b_info['CFBundleIdentifier'])
            self.assertTrue(graphical_battle_blocked(b))
            self.assertEqual(self.resources.call_args.args[3], MACOS_11_21_VERSION)

    def test_failed_reconfiguration_preserves_existing_app_and_server_profile(self):
        self.prepare()
        new_profile = {**self.profile, 'advertise': {**self.profile['advertise'], 'http': 'http://127.0.0.1:18081'}}
        second = self.root / 'new.json'
        second.write_text(json.dumps(new_profile))
        self.assertFalse(macos_client.is_prepared(self.lab, second))
        with patch.object(macos_client, '_replace_bundle', side_effect=OSError('busy')):
            with self.assertRaisesRegex(OSError, 'busy'):
                macos_client.connect(self.lab, profile=second)
        self.assertTrue(macos_client.is_prepared(self.lab, self.connection))
        self.assertFalse(list(self.lab.glob('.solbreaker-client-*')))

    def test_upgrade_preexisting_copy_keeps_its_sandbox(self):
        self.profile['server_name'] = 'Earlier server'
        self.connection.write_text(json.dumps(self.profile))
        self.prepare()
        clone = self.lab / macos_client.APP
        path = clone / 'Contents/Info.plist'
        info = plistlib.loads(path.read_bytes())
        manifest = json.loads((self.lab / 'manifest.json').read_bytes())
        previous = macos_client._identity(manifest['installation_id'], self.profile)
        info['CFBundleIdentifier'] = previous
        del info['SolbreakerIdentityName'], info['SolbreakerContentVersion']
        path.write_bytes(plistlib.dumps(info))
        self.assertTrue(macos_client.is_prepared(self.lab))
        self.assertFalse(macos_client.is_prepared(self.lab, self.connection))
        self.prepare()
        self.assertTrue(macos_client.is_prepared(self.lab, self.connection))
        self.assertEqual(plistlib.loads(path.read_bytes())['CFBundleIdentifier'], previous)
        self.assertEqual(self.resources.call_count, 2)
        self.assertFalse(macos_client.prepare_registration(self.lab)['restart_required'])

    def test_native_login_labels_preserve_unrelated_translations_and_map(self):
        import yaml
        labels = macos_game_login.EN
        original = b'"Keep": "original"\n"#maps:example": "Map name"\n' + b''.join(
            (json.dumps(key) + ': "donor label"\n').encode() for key in labels)
        result = macos_game_login._labels(original, labels, 'Custom: "local"')
        self.assertTrue(result.startswith(b'"Keep": "original"\n"#maps:example": "Map name"\n'))
        mapping = yaml.safe_load(result)
        self.assertEqual(mapping['Local PoC'], 'Custom: "local"')
        self.assertEqual(mapping['Login/LogInScreen/LoginWithWGN'], labels['Login/LogInScreen/LoginWithWGN'])
        self.assertEqual(mapping['Login/NewGame/GameButton'], 'CREATE LOCAL ACCOUNT')

    def test_native_locale_tables_cover_every_advertised_match_mode(self):
        import yaml
        from solbreaker import profile
        from solbreaker.training_config import BATTLE_MODES

        keys = {'Local/TargetTitle', profile.PROVING_GROUND_TITLE, profile.PROVING_GROUND_DESCRIPTION}
        for mode in BATTLE_MODES:
            for returning in (True, False):
                for values in profile.game_mode_descriptions(returning, mode).values():
                    keys.update(v for v in values.values() if v.startswith('Local/'))
        for russian in (True, False):
            labels = macos_game_login._server_labels(russian)
            encoded = macos_game_login._labels(b'"Stock": "original"\n', {}, 'Solbreaker', labels)
            decoded = yaml.safe_load(encoded)
            self.assertTrue(keys <= decoded.keys())
            self.assertEqual(decoded['Local/TargetTitle'], 'ПОЛИГОН' if russian else 'TRAINING GROUND')
            self.assertEqual(decoded['Stock'], 'original')
            self.assertNotIn('Local/SbGod', decoded)
