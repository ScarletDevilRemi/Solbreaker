import json
import os
from pathlib import Path
import plistlib
import sys
import tempfile
import unittest

from tools import launch_search_campaign as launcher


@unittest.skipUnless(os.name == 'posix', 'macOS launchd supervisor uses POSIX process groups')
class SearchCampaignLauncherTests(unittest.TestCase):
    def test_prepares_plist_and_preserves_virtual_environment_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / 'frozen engine'
            campaign = root / 'day run'
            interpreter = root / 'venv python'
            interpreter.symlink_to(sys.executable)
            campaign.mkdir()
            for name in ('tools/launch_search_campaign.py', 'solbreaker/neural_search_campaign.py'):
                path = engine / name
                path.parent.mkdir(parents=True)
                path.touch()
            job = launcher.prepare(engine, interpreter, campaign)
            self.assertEqual(job, plistlib.loads((campaign / 'search-campaign.plist').read_bytes()))
            self.assertEqual(job['ProgramArguments'][0], str(interpreter))
            self.assertEqual(job['WorkingDirectory'], str(engine.resolve()))
            self.assertEqual(job['Label'], launcher.label_for(campaign))
            self.assertTrue(job['RunAtLoad'])
            self.assertFalse(job['KeepAlive'])
            self.assertEqual(job, launcher.prepare(engine, interpreter, campaign))
            with self.assertRaisesRegex(ValueError, 'different settings'):
                launcher.prepare(engine, Path(sys.executable), campaign)

    def test_retries_failure_then_stops_at_first_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flag = root / 'tried'
            script = ('from pathlib import Path; import sys; p=Path(sys.argv[1]); '
                      'previous=p.exists(); p.touch(); sys.exit(0 if previous else 1)')
            self.assertEqual(launcher.run_attempts(root, [sys.executable, '-c', script, str(flag)], (0, 0)), 0)
            state = json.loads((root / 'launcher-status.json').read_bytes())
            self.assertEqual((state['stage'], state['attempt'], state['returncode']), ('exited', 2, 0))
            self.assertEqual(launcher.run_attempts(root, [sys.executable, '-c', 'raise SystemExit(9)'], (0,)), 1)
            state = json.loads((root / 'launcher-status.json').read_bytes())
            self.assertEqual((state['stage'], state['attempt'], state['returncode']), ('failed', 2, 9))

    def test_explicit_stop_suppresses_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = 'import os, signal, time; os.kill(os.getppid(), signal.SIGTERM); time.sleep(5)'
            self.assertEqual(launcher.run_attempts(root, [sys.executable, '-c', script], (0,)), 0)
            state = json.loads((root / 'launcher-status.json').read_bytes())
            self.assertEqual((state['stage'], state['attempt']), ('stopped', 1))
