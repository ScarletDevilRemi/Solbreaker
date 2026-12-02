import io
import unittest
from unittest.mock import patch

from solbreaker.neural_resources import CpuGovernor, cpu_ticks


class Meter:
    def __init__(self):
        self.time = self.busy = self.total = 0
        self.error = None

    def read(self):
        if self.error is not None:
            raise self.error
        return self.busy, self.total

    def advance(self, percent, seconds=1):
        self.time += seconds
        self.total += 100 * seconds
        self.busy += percent * seconds


class CpuGovernorTest(unittest.TestCase):
    def setUp(self):
        self.meter = Meter()
        self.govern = CpuGovernor(target=.8, read_ticks=self.meter.read, clock=lambda: self.meter.time,
                                  host_cpus=10, available_cpus=9)

    def sample(self, load, active, *, seconds=1, cap=9):
        self.meter.advance(load, seconds)
        return self.govern(active, cap)

    def test_initial_measurement_reserves_space_for_other_work(self):
        self.assertEqual(self.govern(0, 16), 0)
        self.assertEqual(self.sample(30, 0), 5)
        self.assertEqual(self.govern(2, 4), 4)  # Apply a smaller pool cap between samples.
        self.assertEqual(self.govern.status()['samples'], 1)
        self.assertEqual(self.sample(80, 5), 5)
        self.assertEqual(self.sample(95, 5), 3)  # Shrink admissions while all five rooms finish.
        self.assertEqual(self.sample(95, 5), 3)  # Draining rooms never cause integral windup.

    def test_background_load_can_pause_and_resume_till_full_capacity(self):
        self.assertEqual(self.govern(0, 9), 0)
        self.assertEqual(self.sample(99, 0), 0)
        self.assertEqual(self.sample(5, 0), 0)
        self.assertEqual(self.sample(5, 0), 1)
        for active in range(1, 9):
            self.assertEqual(self.sample(10, active, cap=16), active)
            self.assertEqual(self.sample(10, active, cap=16), active + 1)
        self.assertEqual(self.sample(80, 9, cap=16), 9)
        self.assertEqual(self.govern.status()['peak_worker_limit'], 9)

    def test_sensor_failure_and_recovery_without_oversubscribing(self):
        self.meter.error = OSError('sensor unavailable')
        self.assertEqual(self.govern(0, 9), 1)
        self.assertEqual(self.govern(0, 9), 1)
        self.assertEqual(self.govern.status()['sensor_errors'], 1)
        self.meter.error = None
        self.assertEqual(self.sample(50, 1), 1)  # Re-prime the counter.
        self.assertEqual(self.sample(70, 1), 2)
        self.assertIsNone(self.govern.status()['last_error'])
        self.meter.total = self.meter.busy = 0
        self.assertEqual(self.sample(0, 2), 1)
        self.assertEqual(self.govern.status()['sensor_errors'], 2)

    def test_resample_after_idle_gap_and_weight_samples_by_interval(self):
        self.govern(0, 9)
        self.sample(30, 0)
        self.sample(90, 5, seconds=2)
        self.meter.advance(100, seconds=100)
        self.assertIsNone(self.govern.status()['last_cpu_fraction'])
        self.assertEqual(self.govern(0, 9), 0)
        s = self.govern.status()
        self.assertIsNone(s['last_cpu_fraction'])
        self.assertEqual((s['samples'], s['measured_seconds']), (2, 3))
        self.assertAlmostEqual(s['mean_cpu_fraction'], .7)
        self.assertEqual((s['min_cpu_fraction'], s['max_cpu_fraction']), (.3, .9))
        self.assertEqual(self.sample(90, 0), 0)
        self.assertEqual(self.govern.status()['zero_limit_samples'], 1)

    def test_linux_aggregate_excludes_duplicate_guest_counters(self):
        data = io.StringIO('cpu 100 20 30 40 10 10 20 10 55 4\ncpu0 123\n')
        with patch('solbreaker.neural_resources.sys.platform', 'linux'), patch('pathlib.Path.open', return_value=data):
            self.assertEqual(cpu_ticks(), (190, 240))

    def test_validation(self):
        for value in (0, -.8, 1.01, float('nan')):
            with self.assertRaises(ValueError):
                CpuGovernor(target=value)
        with self.assertRaises(ValueError):
            self.govern(0, 0)
