"""Replay label geometry (no replay files needed)."""
import math
import unittest

import numpy as np

from solbreaker.rl.replay_labels import aim_features, drive_class, hull_frame


class ReplayLabelTests(unittest.TestCase):
    def test_drive_classes_keep_stop_and_follow_engine_steering(self):
        self.assertEqual(drive_class(0., 0.), 0)            # holding position stays a label
        self.assertEqual(drive_class(5., 0.), 1)
        self.assertEqual(drive_class(-5., 0.), 2)
        self.assertEqual(drive_class(0., -.5), 3)           # yaw decreasing = left (engine measured)
        self.assertEqual(drive_class(0., .5), 4)
        self.assertEqual(drive_class(5., -.5), 5)
        self.assertEqual(drive_class(5., .5), 6)
        self.assertEqual(drive_class(-5., .5), 7)           # reversing inverts the steering
        self.assertEqual(drive_class(-5., -.5), 8)

    def test_aim_features_are_relative_to_the_hull(self):
        yaw, pitch, rng = aim_features((0., 0., 0.), 0., (0., 10., 100.))
        self.assertAlmostEqual(yaw, 0.)
        self.assertAlmostEqual(pitch, math.atan2(10., 100.))
        self.assertAlmostEqual(rng, 100.)
        yaw, _, _ = aim_features((0., 0., 0.), math.pi / 2, (0., 0., 100.))   # hull facing +x
        self.assertAlmostEqual(yaw, -math.pi / 2)

    def test_hull_frame(self):
        f, r, u = hull_frame((10., 0., 0.), math.pi / 2, (12., 1., 3.))     # enemy faces +x
        self.assertAlmostEqual(f, 2.)
        self.assertAlmostEqual(r, -3.)
        self.assertAlmostEqual(u, 1.)


if __name__ == '__main__':
    unittest.main()
