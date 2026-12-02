import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from solbreaker import neural_room_scheduler as scheduler


def blocked_room(case):
    root, slot = case
    (root / f'start-{slot}').touch()
    until = time.monotonic() + 15
    while not (root / f'release-{slot}').exists():
        if time.monotonic() > until:
            raise TimeoutError('Room admission test timed out')
        time.sleep(.01)
    return slot, os.getpid()


class RoomSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        timer = patch.object(scheduler, '_POLL_SECONDS', .02)
        timer.start()
        self.addCleanup(timer.stop)

    def test_zero_then_scale_up_then_drain_to_one(self):
        parent = os.getpid()
        limits = []
        results = {}

        def budget(active, cap):
            self.assertEqual(os.getpid(), parent)
            self.assertEqual(cap, 3)
            limits.append(active)
            if len(limits) <= 2:
                self.assertEqual(active, 0)
                self.assertFalse(list(self.root.glob('start-*')))
                return 0
            if not (self.root / 'start-0').exists():
                return 1
            if len(list(self.root.glob('start-*'))) < 3:
                return 3
            for i in (1, 2):
                (self.root / f'release-{i}').touch()
            if active == 1 and set(results) == {1, 2}:
                self.assertFalse((self.root / 'start-3').exists())
                (self.root / 'release-0').touch()
            if 0 in results:
                (self.root / 'release-3').touch()
            return 1

        scheduler.adaptive_rooms(blocked_room, [(self.root, i) for i in range(4)], 3,
                                 room_limit=budget, on_result=results.__setitem__)
        self.assertEqual(sorted(results), list(range(4)))
        self.assertEqual(sorted(results[i][0] for i in results), list(range(4)))
        self.assertEqual(len({pid for _, pid in results.values()}), 4)
        self.assertEqual(list(results)[-2:], [0, 3])
        self.assertIn(3, limits)

    def test_admission_pause_drains_receipts_including_the_final_wave(self):
        for n in (2, 3):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                saved = {}

                def pause(active, cap):
                    if (root / 'start-0').exists() and (root / 'start-1').exists():
                        for i in (0, 1):
                            (root / f'release-{i}').touch()
                        raise ValueError('stop for checkpoint review')
                    return cap

                with self.assertRaisesRegex(ValueError, 'stop for checkpoint review'):
                    scheduler.adaptive_rooms(blocked_room, [(root, i) for i in range(n)], 2,
                                             room_limit=pause, on_result=saved.__setitem__)
                self.assertEqual(set(saved), {0, 1})
                self.assertFalse((root / 'start-2').exists())

    def test_out_of_range_or_non_integer_admission_rejected(self):
        for limit in (-1, 2, .5, True):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'worker cap'):
                scheduler.adaptive_rooms(blocked_room, [(self.root, 0)], 1, room_limit=lambda *_: limit,
                                         on_result=lambda *_: None)
