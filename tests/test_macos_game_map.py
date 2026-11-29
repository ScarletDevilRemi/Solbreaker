import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml

from solbreaker import dvpl, macos_game_map
from solbreaker.client_ui import PROVING_GROUND_MAP_NAME
from solbreaker.proving_ground_map import KEY


class MacGameMapTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        parent = Path(temporary.name).resolve()
        self.original = parent/'Original.app/Contents/Resources'
        self.private = parent/'Local.app/Contents/Resources'
        self.locale = b'"Numeric": "001"\n'
        for root in (self.original, self.private):
            data = root/'Data'
            (data/'Strings').mkdir(parents=True)
            (data/'maps.yaml.dvpl').write_bytes(dvpl.encode(b'maps:\n  rudniki: {id: 6}\n'))
            (data/'sounds.yaml.dvpl').write_bytes(dvpl.encode(
                b'ambient: {rudniki: wind}\nmusic_play: {rudniki: music}\n'))
            for name in ('en', 'ru', 'fr'):
                (data/f'Strings/{name}.yaml.dvpl').write_bytes(dvpl.encode(self.locale))

    def test_staged_map_audio_and_localized_labels_use_private_files(self):
        relative = '3d/Maps/06_rudniki_rd/solbreaker_proving_ground.sc2'
        source_files = {p: p.read_bytes() for p in self.original.rglob('*.dvpl')}
        with (patch.object(macos_game_map, 'BUNDLE', self.original/'Data/maps.yaml.dvpl'),
              patch.object(macos_game_map, 'compile_resources', return_value={relative: b'SFV2'}) as compile_map):
            result = macos_game_map.install(self.private, self.original)
            compile_map.assert_called_once_with(source_files[self.original/'Data/maps.yaml.dvpl'],
                                                self.original, macos_game_map.MACOS_SOURCE_HASHES)
            self.assertEqual(result, macos_game_map.install(self.private, self.original))
        self.assertEqual(result['wire_id'], 107)
        resource = 'Data/' + relative + '.dvpl'
        self.assertEqual(result['files'][resource], hashlib.sha256((self.private/resource).read_bytes()).hexdigest())
        data = self.private/'Data'
        self.assertEqual(yaml.safe_load(dvpl.read(data/'maps.yaml.dvpl'))['maps'][KEY]['id'], 107)
        self.assertEqual(yaml.safe_load(dvpl.read(data/'sounds.yaml.dvpl'))['ambient'][KEY], 'wind')
        for name, label in (('ru', 'Испытательный полигон'), ('en', 'Proving Ground'), ('fr', 'Proving Ground')):
            raw = dvpl.read(data/f'Strings/{name}.yaml.dvpl')
            self.assertTrue(raw.startswith(self.locale))
            self.assertEqual(raw.count(PROVING_GROUND_MAP_NAME.encode()), 1)
            self.assertEqual(yaml.safe_load(raw)[PROVING_GROUND_MAP_NAME], label)
        self.assertEqual(source_files, {p: p.read_bytes() for p in self.original.rglob('*.dvpl')})

    def test_donor_and_aliased_destinations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'separate from the original'):
            macos_game_map.install(self.original, self.original)
        catalog = self.private/'Data/maps.yaml.dvpl'
        catalog.unlink()
        try:
            catalog.symlink_to(self.original/'Data/maps.yaml.dvpl')
        except OSError as error:
            if getattr(error, 'winerror', None) == 1314:
                self.skipTest('Windows symlinks require privileges')
            raise
        with self.assertRaisesRegex(ValueError, 'private map resource'):
            macos_game_map.install(self.private, self.original)
