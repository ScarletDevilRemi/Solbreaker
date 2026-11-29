"""Installer preflight and resumable setup regressions."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import plistlib
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.setup import install, parser


class SetupTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.game = self.root/'owned game'
        self.game.mkdir()

    def options(self, *extra):
        return parser().parse_args(['--game', str(self.game), '--state', str(self.root/'state'),
                                    '--skip-build', '--skip-dependencies', *extra])

    def test_setup_output_uses_english_by_default_and_honors_russian(self):
        from solbreaker.cli import main
        from solbreaker.resource_source import VehicleCatalogError
        from solbreaker.setup_progress import report_copy

        missing = Path('техника/missing.xml.dvpl')
        for language, progress, diagnostic in (
            (None, 'Copying game resources — 1 of 2 MiB',
             'The selected game build is missing this vehicle catalog file: '),
            ('ru', 'Копируем ресурсы игры — 1 из 2 МиБ',
             'В выбранной сборке отсутствует файл каталога техники '),
        ):
            with self.subTest(language=language), patch.dict(os.environ):
                if language is None:
                    os.environ.pop('SOLBREAKER_LANGUAGE', None)
                else:
                    os.environ['SOLBREAKER_LANGUAGE'] = language
                out, err = io.StringIO(), io.StringIO()
                with (redirect_stdout(out), redirect_stderr(err),
                      patch('solbreaker.bootstrap.prepare', side_effect=VehicleCatalogError(missing))):
                    report_copy(1 << 20, 2 << 20)
                    with self.assertRaises(SystemExit) as exit_status:
                        main(['init', '--game', str(self.game)])
                self.assertEqual(exit_status.exception.code, 1)
                stage, failure = map(json.loads, out.getvalue().splitlines())
                self.assertEqual(stage, dict(event='setup_progress', message=progress,
                                             completed=1 << 20, total=2 << 20))
                self.assertEqual(failure, dict(event='vehicle_catalog_error',
                                               message=diagnostic + missing.as_posix()))
                self.assertIn(failure['message'], err.getvalue())

    def test_additional_client_locales_keep_stock_labels_and_get_solbreaker_keys(self):
        import yaml
        from solbreaker import client_ui, dvpl

        strings = self.game/'Data/Strings'
        strings.mkdir(parents=True)
        original = dvpl.encode('Cancel: Annuler\nNumeric: "001"\n'.encode())
        french = strings/'fr.yaml.dvpl'
        french.write_bytes(original)
        (strings/'en.yaml.dvpl').write_bytes(dvpl.encode(b'Cancel: Cancel\n'))

        patches = client_ui._fallback_locale_patches(self.game, 'Local server')
        self.assertEqual(set(patches), {'Strings/fr.yaml.dvpl'})
        labels = yaml.load(dvpl.decode(patches['Strings/fr.yaml.dvpl']), Loader=client_ui._StringsLoader)
        self.assertEqual(labels['Cancel'], 'Annuler')
        self.assertEqual(labels['Numeric'], '001')
        self.assertEqual(labels['Local/BotsTitle'], 'BATTLE WITH BOTS')
        self.assertEqual(labels['gameplaymode/Supremacy'], 'SUPREMACY')
        self.assertEqual(labels['Local PoC'], 'Local server')
        self.assertIn('Local/SbSetupRandom', labels)
        self.assertEqual(french.read_bytes(), original)

    def test_existing_state_requires_explicit_resume_before_mutation(self):
        state = self.root/'state'
        state.mkdir()
        account = state/'existing-account'
        account.write_text('original')
        with self.assertRaisesRegex(ValueError, 'resume'):
            install(self.options())
        self.assertEqual(account.read_text(), 'original')

    def test_macos_without_cargo_needs_all_four_libraries_to_reuse_the_build(self):
        from solbreaker.native_platform import SERVER_CRATES, library_filename
        args = self.options()
        args.skip_build = False
        python = self.root/'.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        with (patch('tools.setup.ROOT', self.root), patch('tools.setup.sys.platform', 'darwin'),
              patch('tools.setup.supported_host', return_value=True),
              patch('tools.setup.shutil.which', return_value=None), patch('tools.setup.run') as run):
            paths = [self.root/'solbreaker/native'/crate/library_filename(crate) for crate in SERVER_CRATES]
            for path in paths:
                path.parent.mkdir(parents=True)
            for path in paths[:-1]:
                path.touch()
            with self.assertRaisesRegex(ValueError, 'Missing build tools'):
                install(args)
            run.assert_not_called()
            paths[-1].touch()
            install(args)
            command, = run.call_args.args
            self.assertEqual(command[1], self.root/'tools/setup_state.py')
            self.assertTrue(json.loads(command[-1])['skip_build'])

    def test_linux_client_requires_runtime_paths_before_creating_environment(self):
        with patch('tools.setup.sys.platform', 'linux'), \
             patch('solbreaker.native_platform.platform.machine', return_value='x86_64'), \
             self.assertRaisesRegex(ValueError, '--proton and --steam'):
            install(self.options('--client', str(self.root/'client')))
        self.assertFalse((self.root/'client').exists())
        self.assertFalse((self.root/'state').exists())

    def test_existing_client_is_preserved(self):
        client = self.root/'client'
        client.mkdir()
        (client/'sentinel').write_text('original')
        with self.assertRaisesRegex(ValueError, 'Client directory already exists'):
            install(self.options('--client', str(client), '--windows-client'))
        self.assertEqual((client/'sentinel').read_text(), 'original')

    def test_unsupported_platform_is_rejected_with_supported_entry_point(self):
        with patch('tools.setup.sys.platform', 'freebsd'):
            with self.assertRaisesRegex(ValueError, 'setup.ps1'):
                install(self.options())

    def test_macos_setup_forwards_app_or_resources_and_native_client(self):
        app = self.root/'World of Tanks Blitz.app'
        resources = app/'Contents/Resources'
        resources.mkdir(parents=True)
        (resources.parent/'Info.plist').write_bytes(plistlib.dumps({
            'CFBundleIdentifier': 'net.wargaming.wotblitz.macos',
            'CFBundleVersion': '11.22.189', 'CFBundleExecutable': 'World of Tanks Blitz'}))
        python = self.root/'.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        client = self.root/'client'
        with (patch('tools.setup.ROOT', self.root), patch('tools.setup.sys.platform', 'darwin'),
              patch('tools.setup.supported_host', return_value=True), patch('tools.setup.run') as run):
            for source in (app, resources):
                with self.subTest(source=source):
                    args = self.options('--client', str(client))
                    args.game = source
                    install(args)
                    command, = run.call_args.args
                    self.assertEqual(command[:2], [python, self.root/'tools/setup_state.py'])
                    options = json.loads(command[-1])
                    self.assertEqual(options['game'], str(source.resolve()))
                    self.assertEqual(options['client'], str(client))
                    self.assertFalse(options['windows_client'])
                    self.assertIsNone(options['proton'])
                    self.assertIsNone(options['steam'])
            run.reset_mock()
            for extra in (('--windows-client',), ('--proton', 'proton'), ('--steam', 'steam')):
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'installed Mac app'):
                    install(self.options('--client', str(client), *extra))
            with self.assertRaisesRegex(ValueError, 'outside the original app'):
                args = self.options('--client', str(app/'client'))
                args.game = app
                install(args)
            run.assert_not_called()

    def test_windows_copy_requires_client_destination(self):
        with self.assertRaisesRegex(ValueError, '--windows-client requires --client'):
            install(self.options('--windows-client'))

    def test_missing_listed_vehicle_is_reported_before_server_or_client_preparation(self):
        from solbreaker import dvpl
        from solbreaker.bootstrap import prepare as prepare_server
        from solbreaker.build_info import VERSION
        from solbreaker.client_setup import prepare as prepare_client
        from solbreaker.resource_source import VehicleCatalogError, inspect_game

        game = self.game
        vehicle_root = game/'Data/XML/item_defs/vehicles'
        (vehicle_root/'common').mkdir(parents=True)
        (vehicle_root/'other').mkdir()
        (game/'wotblitz.exe').write_bytes(b'fixture')
        (game/'Data/version.txt.dvpl').write_bytes(dvpl.encode(VERSION.encode()))
        (vehicle_root/'common/nations.xml.dvpl').write_bytes(dvpl.encode(b'<nations><other/></nations>'))
        listing = vehicle_root/'other/list.xml.dvpl'
        listing.write_bytes(dvpl.encode(b'<vehicles><Oth99_Relic/></vehicles>'))
        state, client = self.root/'state', self.root/'client'

        with patch('solbreaker.platform_runtime._platform', return_value='linux'), \
             patch('solbreaker.resource_source.BUILD_SHA256', hashlib.sha256(b'fixture').hexdigest()):
            for prepare in (lambda: prepare_server(game, state),
                            lambda: prepare_client(game, client, state/'connection.json')):
                with self.assertRaisesRegex(VehicleCatalogError, 'other/Oth99_Relic.xml.dvpl'):
                    prepare()
            self.assertFalse(state.exists())
            self.assertFalse(client.exists())

            (vehicle_root/'other/Oth99_Relic.xml.dvpl').write_bytes(dvpl.encode(b'<vehicle/>'))
            self.assertEqual(inspect_game(game)['game'], str(game.resolve()))
            listing.write_bytes(dvpl.encode(b'<broken'))
            with self.assertRaisesRegex(VehicleCatalogError, 'other/list.xml.dvpl'):
                inspect_game(game)
