import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from solbreaker import bot_training_cli as cli


class BotCommandTests(unittest.TestCase):
    def test_private_paths_reject_overlapping_or_symlinked_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'training-report.json'
            manifest.write_text(json.dumps(['owned.wotbreplay'] * 5))
            with self.assertRaisesRegex(ValueError, 'distinct'):
                cli.train_from_replays(manifest, None, root)
            self.assertTrue(manifest.read_text().startswith('['))
            link = root / 'link'
            link.symlink_to(manifest)
            with self.assertRaisesRegex(ValueError, 'regular files'):
                cli._check_outputs([link], [])

    def test_serve_validates_before_start_and_restores_after_errors(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / 'target.json'
            from solbreaker.bot_target_policy import TargetPolicy
            model.write_text(json.dumps(TargetPolicy((1, 0, 0), False).to_dict()))
            with patch.dict(os.environ, {'SOLBREAKER_TARGET_POLICY': 'original'}, clear=True):
                with self.assertRaisesRegex(RuntimeError, 'in server'):
                    with cli.serve_policies(target_path=model):
                        pinned = Path(os.environ['SOLBREAKER_TARGET_POLICY'])
                        self.assertNotEqual(pinned, model.resolve())
                        self.assertEqual(pinned.read_bytes(), model.read_bytes())
                        model.write_text('invalid replacement')
                        # A later server child must still see the original model.
                        compiled = subprocess.check_output([sys.executable, '-c',
                            "import os; from solbreaker.bot_target_policy import TargetPolicy; "
                            "print(TargetPolicy.load(os.environ['SOLBREAKER_TARGET_POLICY']).weights)"],
                            text=True)
                        self.assertEqual(compiled.strip(), '(1, 0, 0)')
                        raise RuntimeError('in server')
                self.assertFalse(pinned.exists())
                self.assertEqual(os.environ['SOLBREAKER_TARGET_POLICY'], 'original')
            with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'matching'):
                with cli.serve_policies(gate_path=model):
                    self.fail('invalid gate reached the server')

    def test_inherited_model_pinned_and_unconfigured_fast_path(self):
        from solbreaker.bot_target_policy import TargetPolicy
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / 'target.json'
            model.write_text(json.dumps(TargetPolicy((1, 0, 0), False).to_dict()))
            relative = os.path.relpath(model, start=Path.cwd())
            with patch.dict(os.environ, {'SOLBREAKER_TARGET_POLICY': relative}, clear=True):
                with cli.serve_policies():
                    snapshot = Path(os.environ['SOLBREAKER_TARGET_POLICY'])
                    self.assertTrue(snapshot.is_absolute())
                    self.assertEqual(snapshot.read_bytes(), model.read_bytes())
                self.assertFalse(snapshot.exists())
                self.assertEqual(os.environ['SOLBREAKER_TARGET_POLICY'], relative)
        with patch.dict(os.environ, {}, clear=True), patch.object(cli, '_model_snapshots') as snapshot:
            with cli.serve_policies():
                self.assertNotIn('SOLBREAKER_BOT_POLICY', os.environ)
            snapshot.assert_not_called()

    def test_manifest_validation(self):
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'inputs.json'
            for malformed in ({}, ['one'], [None] * 6):
                with self.subTest(malformed=malformed):
                    manifest.write_text(json.dumps(malformed))
                    with self.assertRaisesRegex(ValueError, 'JSON array'):
                        cli.train_from_replays(manifest, None, Path(tmp) / 'model')
