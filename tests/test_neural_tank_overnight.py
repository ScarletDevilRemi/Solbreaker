import json
import math
from pathlib import Path
import plistlib
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from solbreaker import neural_tank_overnight as night


class OvernightTests(unittest.TestCase):
    def test_directory_scan_reconsiders_replaced_and_incomplete_files(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'partial.zip').write_bytes(b'')
            count, _ = night._snapshot(p)
            self.assertEqual(count, 0)
            replay = p/'sample.wotbreplay'
            replay.touch()
            count, original = night._snapshot(p)
            self.assertEqual(count, 1)
            replay.write_bytes(b'complete')
            self.assertNotEqual(original, night._snapshot(p)[1])
            night.main(['scan','--source',str(p/'missing'),'--output',str(p/'result.json')])
            self.assertIn('error', json.loads((p/'result.json').read_text()))

    def test_fixed_epoch_and_handoff_to_new_cohort(self):
        from solbreaker import neural_tank_replays as data_module
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = root/'original'
            initial.mkdir()
            night._write(initial/'summary.json', {'splits':{'train':{'games':10}}})
            state = dict(source=str(root), first_dataset=str(initial), deadline=time.time()+30,
                         game_resources=str(root), min_new_games=2, poll_seconds=1,
                         recorder_check=dict(count=1,folds=[]),
                         cohorts=[dict(data=str(initial), fit=str(root/'first-fit'), archive_count=10, completed=True)])
            def fit(data, directory, *_args, fold=None):
                if fold is not None:
                    directory.mkdir()
                    night._write(directory/'epochs.json', [dict(mode=m,epoch=e,validation={'error':e})
                                         for m in ('full','none') for e in (1,20)])
                else:
                    self.assertEqual(data, root/'data-001')
                    (root/'STOP').touch()
                return 'completed'
            def expand(source, game, output, *, reference_dir, min_new_games):
                self.assertEqual(reference_dir, initial)
                self.assertEqual(min_new_games, 2)
                output.mkdir()
                summary = {'splits':{'train':{'games':12}}}
                night._write(output/'summary.json', summary)
                return summary
            with patch.object(night, '_fit', side_effect=fit), patch.object(data_module,'prepare_expansion'), \
                    patch.object(data_module,'build_dataset', side_effect=expand), \
                    patch.object(night,'_inspect_source',return_value=(12,'new')):
                night.supervise(root,state,(root/'STOP').exists)
            self.assertEqual(state['recorder_check']['folds'],[{'full':{'error':20}, 'none':{'error':20}}])
            self.assertEqual(state['status'],'paused')
            self.assertEqual(len(state['cohorts']),2)
            self.assertTrue(state['cohorts'][-1]['completed'])

    def test_project_inbox_can_supply_additions_while_external_folder_is_unavailable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root/'incoming'
            inbox.mkdir()
            (inbox/'finished.wotbreplay').write_bytes(b'fixture')
            state = dict(min_new_games=1, source=str(root/'absent'), deadline=time.time()+10)
            local = night._inspect_source(root, state, lambda:False)
            self.assertEqual(local['inbox'], str(inbox))
            state['last_inbox_snapshot'] = local['stamp']
            self.assertIn('error', night._inspect_source(root, state, lambda:False))

    def test_expired_run_can_watch_until_stopped_and_resume_without_a_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root/'data'
            deadline = time.time()-30
            state = dict(source=str(root/'source'), first_dataset=str(data), deadline=deadline,
                         min_new_games=8, poll_seconds=17,
                         cohorts=[dict(data=str(data), fit=str(root/'fit'), archive_count=2)])
            night._write(root/'status.json', state)
            run = ['--run', str(root)]
            with patch.object(night, '_fit') as fit:
                night.main(['resume', *run])
                fit.assert_not_called()
            self.assertEqual(night._read(root/'status.json')['status'], 'time-budget-complete')
            with patch.object(night.sys, 'platform', 'darwin'), patch.object(night, '_launch_macos') as launch:
                night.main(['resume', '--watch', '--detach', *run])
                launch.assert_called_once_with(root, watch=True)

            # A stop immediately after scheduling must reach the child as well.
            night.main(['stop', *run])
            with patch.object(night, '_fit') as fit:
                night.main(['resume', '--launchd-child', *run])
                fit.assert_not_called()
            self.assertEqual(night._read(root/'status.json')['status'], 'paused')

            def stop_while_idle(seconds, stopped):
                self.assertEqual(seconds, 17)
                self.assertFalse(stopped())
                night.main(['stop', *run])

            with patch.object(night, '_fit', return_value='completed') as fit, \
                    patch.object(night, '_inspect_source', return_value=(2, 'same')), \
                    patch.object(night, '_nap', side_effect=stop_while_idle) as nap:
                night.main(['resume', *run])
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[2], math.inf)
            nap.assert_called_once()
            state = night._read(root/'status.json')
            self.assertEqual(state['deadline'], deadline)
            self.assertTrue(state['watch'])
            self.assertTrue(state['cohorts'][0]['completed'])
            self.assertEqual(state['status'], 'paused')

    def test_watch_reaps_blocked_scan_on_stop_after_original_deadline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'incoming').mkdir()
            child = Mock()
            child.poll.return_value = None
            stopped = False

            def wait(timeout=None):
                nonlocal stopped
                if timeout is not None:
                    stopped = True
                    raise subprocess.TimeoutExpired('scan', timeout)
                return 0

            child.wait.side_effect = wait
            state = dict(source=str(root), deadline=time.time()-30, min_new_games=1, watch=True)
            with patch.object(night.subprocess, 'Popen', return_value=child):
                self.assertIsNone(night._inspect_source(root, state, lambda: stopped))
            self.assertTrue(stopped)
            child.kill.assert_called_once_with()
            child.wait.assert_called_with()

    def test_macos_watch_allows_idle_sleep_and_holds_an_assertion_during_fitting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(night.os, 'getuid', return_value=501, create=True), \
                    patch.object(night.subprocess, 'run', return_value=Mock(returncode=0)) as ctl:
                night._launch_macos(root)
                night._launch_macos(root, watch=True)
            bounded = plistlib.loads((root/'worker.plist').read_bytes())
            watch = plistlib.loads((root/'worker-watch.plist').read_bytes())
            self.assertNotEqual(bounded['Label'], watch['Label'])
            self.assertEqual(bounded['ProgramArguments'][:2], ['/usr/bin/caffeinate', '-i'])
            self.assertEqual(watch['ProgramArguments'][0], night.sys.executable)
            self.assertIn('--launchd-child', watch['ProgramArguments'])
            self.assertNotIn('--launchd-child', bounded['ProgramArguments'])
            ctl.assert_called_with(['launchctl', 'kickstart', 'gui/501/'+watch['Label']], check=True)

            fit = root/'fit'
            fit.mkdir()
            night._write(fit/'status.json', {'status':'paused'})
            stopped = False

            def tick(_):
                nonlocal stopped
                self.assertEqual((fit/'STOP').exists(), stopped)
                stopped = True

            child = Mock(returncode=0)
            child.poll.side_effect = [None, None, 0]
            with patch.object(night.sys, 'platform', 'darwin'), \
                    patch.object(night.subprocess, 'Popen', return_value=child) as popen, \
                    patch.object(night.time, 'sleep', side_effect=tick):
                self.assertEqual(night._fit(root, fit, math.inf, lambda: stopped), 'paused')
            self.assertEqual(popen.call_args.args[0][:3], ['/usr/bin/caffeinate', '-i', night.sys.executable])


if __name__=='__main__':
    unittest.main()
