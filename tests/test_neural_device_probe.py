import importlib.util
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from solbreaker import neural_device_probe as probe


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional Torch training dependencies')
class DeviceProbeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        plan = dict(model='model', optimizer='adam', cases=[dict(index=0)])
        state = dict(updates=1, last_batch='batch', configuration=dict(epochs=3))
        (self.root / 'plan.json').write_bytes(b'plan')
        probe.training._case_path(self.root, 0).write_bytes(b'room')
        self.stack.enter_context(patch('solbreaker.neural_ppo.resolve_device', return_value='mps'))
        self.stack.enter_context(patch.object(probe, 'hardware', return_value={}))
        self.stack.enter_context(patch.object(probe.training, 'read_checkpoint', return_value=state))
        self.stack.enter_context(patch.object(probe.training, '_last', return_value=(state, self.root, plan)))
        self.stack.enter_context(patch.object(probe.training, '_read_games', return_value=([{'sentinel': True}], [])))

    def test_alternates_fresh_trials_and_requires_speed_margin(self):
        for gpu_seconds, winner in ((.8, 'mps'), (.98, 'cpu')):
            calls = []
            def trial(device, root, cfg, plan, experiences):
                calls.append(device)
                self.assertEqual(plan['optimizer'], 'adam')
                self.assertTrue(experiences[0]['sentinel'])
                return (gpu_seconds if device == 'mps' else 1.), 'policy', 'adam'
            with patch.object(probe, '_timed_step', side_effect=trial):
                report = probe.select_learner_device(self.root)
            self.assertEqual(calls, ['cpu', 'mps', 'mps', 'cpu', 'cpu', 'mps', 'mps', 'cpu'])
            self.assertEqual(report['selected_device'], winner)
            self.assertEqual(report['seconds']['mps'], [gpu_seconds] * 3)
            self.assertEqual(report['games'], 1)
            self.assertFalse((self.root / '.neural-training.lock').exists())

    def test_accelerator_failure_falls_back_after_completing_cpu_baseline(self):
        def unsupported(device, *args):
            if device == 'mps':
                raise RuntimeError('unsupported operation')
            return .5, 'policy', 'adam'
        with patch.object(probe, '_timed_step', side_effect=unsupported):
            report = probe.select_learner_device(self.root)
        self.assertEqual(report['selected_device'], 'cpu')
        self.assertEqual(report['median_seconds'], {'cpu': .5})
        self.assertIn('unsupported operation', report['accelerator_error'])

    def test_calibration_sizes_the_timing_batch_without_changing_archived_trajectories(self):
        archive = ['first', 'second']
        for size, expected in [(1, ['first']), (3, ['first', 'second', 'first'])]:
            with (patch.object(probe.training, '_read_games', return_value=(archive, [])),
                  patch.object(probe, '_timed_step', return_value=(1., 'policy', 'adam')) as steps):
                report = probe.select_learner_device(self.root, games_per_update=size)
            self.assertTrue(all(call.args[-1] == expected for call in steps.call_args_list))
            self.assertEqual((report['archived_games'], report['games']), (2, size))
            self.assertEqual(archive, ['first', 'second'])

    def test_explicit_selection_no_accelerator_and_busy_reference(self):
        with patch.object(probe, '_timed_step', side_effect=AssertionError):
            self.assertEqual(probe.select_learner_device(self.root, 'mps')['selected_device'], 'mps')
            with patch('solbreaker.neural_ppo.resolve_device', return_value='cpu'):
                self.assertEqual(probe.select_learner_device(self.root)['reason'], 'no available accelerator')
            (self.root / '.neural-training.lock').touch()
            with patch.object(probe, '_try_lock', return_value=None):
                self.assertEqual(probe.select_learner_device(self.root)['reason'], 'reference run is busy')
