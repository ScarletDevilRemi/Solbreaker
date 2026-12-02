import base64
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from solbreaker import neural_blitz_replay_terrain as replay
from solbreaker.terrain import MapTerrain


class TerrainLayerTests(unittest.TestCase):
    def terrain(self):
        grid = MapTerrain.__new__(MapTerrain)
        grid.size = 6
        grid.MIN, grid.MIN_Z = -10., -12.
        grid.WIDTH = grid.DEPTH = 12.
        grid.HEIGHT_MIN, grid.HEIGHT = -30., 65535.
        grid.heights = np.arange(36, dtype=np.uint16)
        return grid

    def test_native_actor_coordinates_align_with_all_grid_nodes_and_raster_centers(self):
        terrain = self.terrain()
        bounds = [-9., -11., 0., -5.]
        for centers in (True, False):
            actual = replay._sample(terrain, bounds, (7, 11), pixel_centers=centers)
            for row, col in np.ndindex(actual.shape):
                u = (col+.5)/11 if centers else col/10
                v = (row+.5)/7 if centers else row/6
                self.assertAlmostEqual(actual[row, col], terrain.height(-9.+9.*u, -5.-6.*v))
        self.assertGreater(actual[0, 0], actual[-1, 0])  # positive game Z is image up

    def test_compact_height_encoding_and_embedded_raster(self):
        terrain = self.terrain()
        spec = SimpleNamespace(key='unit-map', map_id=123, bounds=(-9., -11., 0., -5.),
                               heightmap_path=Path(__file__))
        with patch.object(replay, 'resolve_resource_root', return_value=Path('.')), \
             patch.object(replay, 'load_map_spec', return_value=spec), \
             patch.object(replay, 'MapTerrain', return_value=terrain):
            layer = replay.terrain_layer('unused', spec.key, size=17)
            larger = replay.terrain_layer('unused', spec.key, size=17, image_pixels=768)
            self.assertEqual(larger['image_size'], [768, 512])
            self.assertEqual(larger['bounds'], layer['bounds'])
            self.assertEqual(larger['heights'], layer['heights'])
        packed = layer['heights']
        grid = np.frombuffer(base64.b64decode(packed['data'], validate=True), '<u2').reshape(17, 17)
        heights = packed['offset'] + grid * packed['scale']
        expected = replay._sample(terrain, spec.bounds, (17, 17), pixel_centers=False)
        np.testing.assert_allclose(heights, expected, atol=packed['scale']/2 + 1e-12, rtol=0)
        image = Image.open(BytesIO(base64.b64decode(layer['image'].split(',')[1], validate=True)))
        self.assertEqual(image.size, (512, 341))
        self.assertEqual(image.format, 'PNG')
        self.assertGreater(len(image.getcolors()), 1)
        self.assertEqual(layer['bounds'], list(spec.bounds))
        self.assertEqual(layer['axes']['elevation'], '+Y')

    def test_size_is_bounded_before_loading_game_resources(self):
        for pixels in (1, 2049, True, 12.5):
            with self.subTest(pixels=pixels), self.assertRaisesRegex(ValueError, 'image long edge'):
                replay.terrain_layer('unused', 'map', image_pixels=pixels)
        for size in (1, 258, True, 3.5):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'grid size'):
                replay.terrain_layer('unused', 'map', size=size)


if __name__ == '__main__':
    unittest.main()
