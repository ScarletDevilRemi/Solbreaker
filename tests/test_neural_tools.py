import unittest

import numpy as np

from solbreaker.neural_imitation import motion_label


class ReplayLabelTests(unittest.TestCase):
    def setUp(self):
        self.goals = np.zeros((9, 3))
        for i in range(8):
            phi = np.pi * i / 4
            self.goals[i + 1] = [18 * np.sin(phi), 0.0, 18 * np.cos(phi)]
        self.mask = np.ones(9, bool)
        self.times = np.linspace(10, 14, 41)

    def track(self, dx, dz):
        return [[t, dx * (t - 10), dz * (t - 10)] for t in self.times]

    def test_unambiguous_hold_and_heading(self):
        self.assertEqual(motion_label(self.track(0.0, 0.0), 10.0, self.goals, self.mask), 0)
        self.assertEqual(motion_label(self.track(3.0, 0.0), 10.0, self.goals, self.mask), 3)

    def test_rejects_packet_gap_ambiguous_heading_and_unreachable_goal(self):
        track = self.track(3.0, 0.0)
        self.assertIsNone(motion_label(track[:10] + track[20:], 10.0, self.goals, self.mask))
        self.mask[3] = False
        self.assertIsNone(motion_label(track, 10.0, self.goals, self.mask))
        self.mask[3] = True
        self.assertIsNone(motion_label(self.track(3.0, 3.0 * np.tan(np.pi / 8)), 10.0, self.goals, self.mask))
