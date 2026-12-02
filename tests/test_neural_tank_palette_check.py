from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("PIL"), "optional game image dependency")
class ReplayPaletteCheckTests(unittest.TestCase):
    def test_margin_uses_signed_color_differences(self):
        from solbreaker.neural_tank_palette_check import dominant_green, palette_margin
        margin = palette_margin((0, .608, 0, .216))
        self.assertEqual(margin, 17)
        colors = np.array([[[185, 202, 181], [192, 208, 2], [66, 2, 255], [53, 90, 82]]],
                          dtype=np.uint8)
        self.assertEqual(dominant_green(colors, margin).tolist(), [[True, False, False, False]])
        with self.assertRaises(ValueError):
            palette_margin((0, .784, 1., .502))

    def test_reference_grid_samples_the_registered_green_pixels(self):
        from solbreaker.neural_tank_palette_check import registered_pixels
        # The upper pair has shear as well as translation in this fixture.
        src = np.zeros((18, 18), dtype=bool)
        src[5, 9] = src[8, 8] = True
        x = np.array([3., 4.])
        y = np.array([8., 5.])
        xx, yy = registered_pixels(x, y, [[0, 0], [1., 0], [-2, 0]])
        self.assertEqual(xx.tolist(), [9, 7])
        self.assertEqual(yy.tolist(), [8, 5])
        src[8, 9] = True
        self.assertEqual(src[yy, xx].tolist(), [True, False])
        self.assertFalse(src[y.astype(int), x.astype(int)].any())

    def test_reviewed_mask_leaves_an_interior_margin(self):
        from solbreaker.neural_tank_palette_check import interior
        mask = interior((50, 36), [[(7, 9), (17, 9), (17, 19), (7, 19)]])
        expected = np.zeros((36, 50), dtype=bool)
        expected[12:17, 10:15] = True
        np.testing.assert_array_equal(mask, expected)

    def test_fine_patch_uses_view_coordinates_and_does_not_truncate(self):
        from solbreaker.neural_tank_palette_check import patch_annotation
        cells = {(2, col) for col in range(1, 8)}
        edges = np.arange(0, 100, 10)
        model = [[0, 0], [0, 0], [3, -2]]
        sight = {"center_px": [50, 25]}
        annotation = patch_annotation(cells, edges, edges, model, sight)
        self.assertEqual(annotation["fine_grid_row_col"], [2, 4])
        self.assertEqual(annotation["offset_from_sight_px"], [-2.5, -2.5])
        self.assertIsNone(patch_annotation(cells | {(2, 8)}, edges, edges, model, sight))
        self.assertIsNone(patch_annotation(cells, edges, edges, model, None))


if __name__ == "__main__":
    unittest.main()
