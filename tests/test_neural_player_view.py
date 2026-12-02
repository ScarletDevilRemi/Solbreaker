"""All RGB and annotations here are generated fixtures, never player recordings."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from solbreaker.neural_player_view import FORMAT, iter_segments, original_rgb


@unittest.skipUnless(importlib.util.find_spec('PIL'), 'optional player-view image dependency')
class PlayerViewTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'export'
        self.root.mkdir()
        self.path = self.root / 'clip.json'
        self.red = Image.new('RGB', (200, 100), (235, 0, 0))
        self.red.save(self.root / 'a.png')
        self.red.save(self.root / 'b.jpg')
        self.recording_id = sha256((self.root / 'a.png').read_bytes()).hexdigest()

    def frame(self, time_ms, name='a.png', **extra):
        return dict(time_ms=time_ms, image=name, sha256=sha256((self.root / name).read_bytes()).hexdigest(),
                    **extra)

    def load(self, *segments):
        for segment in segments:
            segment.setdefault('recording_id', self.recording_id)
        self.path.write_text(json.dumps(dict(format=FORMAT, segments=segments)))
        return list(iter_segments(self.path))

    def test_reads_both_formats_and_preserves_display_coordinates_and_masks(self):
        labels = dict(time_ms=100, aim_xy=[.25, .75], drive=2, turn=0, target=3, fire=0)
        rows = [self.frame(100, input=labels, hud=dict(sniper_view=True, opponents={'3': [.4,.6]})),
                self.frame(180, 'b.jpg', hud=dict(sniper_view=False, opponents={}), input=dict(time_ms=180, turn=1))]
        segment, = self.load(dict(source='synthetic', frames=rows))
        self.assertEqual(segment['source'], 'synthetic')
        self.assertEqual(segment['recording_id'], self.recording_id)
        self.assertEqual(segment['frame_sha256'], tuple(row['sha256'] for row in rows))
        self.assertNotEqual(segment['frame_sha256'][0], segment['frame_sha256'][1])
        with original_rgb(self.root, rows[0]) as source:
            self.assertEqual((source.mode, source.size), ('RGB', (200, 100)))
            self.assertEqual(source.getpixel((199, 99)), (235, 0, 0))
        self.assertEqual(segment['rgb'].shape, (2, 80, 160, 3))
        self.assertEqual(segment['rgb'].dtype, np.uint8)
        np.testing.assert_array_equal(segment['rgb'][0, 1, 1], [235, 0, 0])
        np.testing.assert_allclose(segment['aim_xy'][0], [.25, .75])
        np.testing.assert_allclose(segment['opponent_xy'][0, 2], [.4, .6])
        for key, expected in dict(opponents_valid=[True, True], sniper_view=[True, False], sniper_valid=[True, True],
                                  turn=[0, 1], turn_valid=[True, True], drive=[2, 1], drive_valid=[True, False],
                                  target=[3, 0], target_valid=[True, False], fire=[0, 0], fire_valid=[True, False],
                                  time_ms=[100, 180]).items():
            np.testing.assert_array_equal(segment[key], expected)

    def test_replay_is_observation_only_and_labels_do_not_cross_clip_boundaries(self):
        # Both source modes are exercised using the same synthetic image.
        recorded, playback = self.load(dict(source='live-player', frames=[
            self.frame(70, input=dict(time_ms=70, target=0))]),
            dict(source='replay-playback', frames=[self.frame(0, hud=dict(sniper_view=True)), self.frame(3)]))
        self.assertTrue(recorded['target_valid'][0])
        self.assertFalse(recorded['opponents_valid'][0])
        np.testing.assert_array_equal(playback['sniper_valid'], [True, False])
        self.assertFalse(any(playback[key].any() for key in ('drive_valid','turn_valid','fire_valid','aim_valid','target_valid')))
        with self.assertRaisesRegex(ValueError, 'original human input'):
            self.load(dict(source='replay-playback', frames=[self.frame(0, input=dict(time_ms=0, fire=1))]))

    def test_center_crop_uses_original_upright_pixels_before_thumbnail(self):
        from PIL import Image
        image = Image.new('RGB', (407, 201), (255, 0, 0))
        left, top = (407 - 144) // 2, (201 - 144) // 2
        image.paste((0, 255, 0), (left, top, left+144, top+144))
        image.save(self.root / 'center.png')
        segment, = self.load(dict(source='synthetic', frames=[self.frame(0, 'center.png')]))
        crop = segment['fovea_rgb']
        self.assertEqual(crop.shape, (1, 72, 72, 3))
        self.assertTrue(np.all(crop == np.array([0, 255, 0])))
        np.testing.assert_array_equal(segment['rgb'][0,0,0], [255, 0, 0])
        plain, = iter_segments(self.path, include_fovea=False)
        self.assertNotIn('fovea_rgb', plain)
        np.testing.assert_array_equal(plain['rgb'], segment['rgb'])

    def test_invalid_timing_visibility_metadata_and_labels_raise(self):
        invalid = [dict(input=dict(time_ms=21, drive=2)), dict(input=dict(time_ms=20, target=1)),
                   dict(input=dict(time_ms=20, fire=True)), dict(input=dict(time_ms=20, aim_xy=[-1, .5])),
                   dict(hud=dict(opponents={'8': [0, 0]})), dict(hud=dict(sniper_view='yes')),
                   dict(hidden_enemy_health=100)]
        for extra in invalid:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.load(dict(source='synthetic', frames=[self.frame(20, **extra)]))
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            self.load(dict(source='synthetic', frames=[self.frame(20), self.frame(20)]))
        with self.assertRaisesRegex(ValueError, 'SHA-256 of the original'):
            self.load(dict(source='synthetic', recording_id='player-name', frames=[self.frame(20)]))

    def test_checksum_path_and_changed_geometry_raise(self):
        from PIL import Image
        Image.new('RGB', (100, 50)).save(self.root / 'c.png')
        Image.new('RGBA', (32, 18), (0, 0, 0, 0)).save(self.root / 'blank.png')
        row = self.frame(10)
        with self.assertRaisesRegex(ValueError, 'Transparent pixels'):
            self.load(dict(source='synthetic', frames=[self.frame(0, 'blank.png')]))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.load(dict(source='synthetic', frames=[dict(row, sha256='0'*64)]))
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            self.load(dict(source='synthetic', frames=[row, self.frame(11, 'c.png')]))
        outside = self.root.parent / 'outside.png'
        self.red.save(outside)
        with self.assertRaisesRegex(ValueError, 'manifest directory'):
            self.load(dict(source='synthetic', frames=[dict(row, image='../outside.png')]))
