"""Normal builds and setup include the required native ground controller."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import build_native
from tools.setup_state import verify_native
from solbreaker.revision import implementation_revision


class NativeBuildTests(unittest.TestCase):
    def test_default_build_installs_production_libraries_on_each_platform(self):
        for platform, machine, legacy in (('linux', 'x86_64', False), ('win32', 'amd64', False),
                                          ('linux', 'x86_64', True), ('darwin', 'arm64', True),
                                          ('darwin', 'x86_64', False)):
            with self.subTest(platform=platform, legacy=legacy), TemporaryDirectory() as temporary:
                root = Path(temporary)
                calls = []
                suffix = '.dylib' if platform == 'darwin' else '.so'

                def run(command, **kwargs):
                    calls.append(command)
                    if command[0] != 'cargo':
                        return
                    self.assertIn('--locked', command)
                    crate = Path(command[command.index('--manifest-path')+1]).parent
                    name = 'solbreaker_physics_core' if crate.name == 'physics_core' else 'tfs_'+crate.name
                    filename = name+'.dll' if platform == 'win32' else 'lib'+name+suffix
                    output = crate/'target/release'/filename
                    output.parent.mkdir(parents=True)
                    output.write_bytes(b'synthetic native output')

                arguments = ['build_native.py', '--with-legacy-fixture'] if legacy else ['build_native.py']
                with patch.object(build_native, '__file__', str(root/'tools/build_native.py')), \
                     patch('tools.build_native.sys.platform', platform), \
                     patch('solbreaker.native_platform.platform.machine', return_value=machine), \
                     patch('tools.build_native.sys.argv', arguments), \
                     patch('tools.build_native.subprocess.run', side_effect=run), \
                     patch.dict(os.environ, clear=True):
                    build_native.main()
                crates = [Path(call[call.index('--manifest-path') + 1]).parent.name
                          for call in calls if call[0] == 'cargo']
                expected = ('sim_core', 'impact_core', 'armor_query', 'physics_core')
                self.assertCountEqual(crates, (*expected, 'rapier_dynamic') if legacy else expected)
                filename = ('solbreaker_physics_core.dll' if platform == 'win32'
                            else 'libsolbreaker_physics_core'+suffix)
                self.assertEqual((root/'solbreaker/native/physics_core'/filename).read_bytes(),
                                 b'synthetic native output')
                self.assertEqual(calls[-1][-1], '--optional')
                if legacy:
                    self.assertEqual((root/'solbreaker/native/rapier_dynamic'/('libtfs_rapier_dynamic'+suffix)).read_bytes(),
                                     b'synthetic native output')

    def test_reused_setup_requires_the_ground_controller(self):
        with patch('solbreaker.sim_native.load_library', return_value=object()), \
             patch('solbreaker.impact_native.load_library', return_value=object()), \
             patch('solbreaker.armor_native.load_library', return_value=object()), \
             patch('solbreaker.native_physics.load_library', side_effect=RuntimeError('missing physics_core')) as load:
            with self.assertRaisesRegex(RuntimeError, 'missing physics_core'):
                verify_native()
            load.assert_called_once_with()

    def test_revision_changes_when_ground_controller_changes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'manifest.json').write_text(json.dumps(dict(version='synthetic')))
            physics = root/'solbreaker/native/physics_core'
            (physics/'src').mkdir(parents=True)
            source = physics/'src/ground.rs'
            source.write_text('first source')
            library = physics/'libsolbreaker_physics_core.so'
            library.write_bytes(b'first build')
            with patch('solbreaker.revision.__file__', str(root/'solbreaker/revision.py')), \
                 patch('solbreaker.native_platform.sys.platform', 'linux'):
                first = implementation_revision(root)
                source.write_text('changed source')
                second = implementation_revision(root)
                self.assertNotEqual(first, second)
                library.write_bytes(b'changed build')
                self.assertNotEqual(second, implementation_revision(root))
