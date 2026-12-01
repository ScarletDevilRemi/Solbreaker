from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from solbreaker import bot_training_cli as cli


class BotCommandTests(unittest.TestCase):
    def test_serve_pins_frozen_combat_weights_until_server_exit(self):
        from solbreaker.cli import main
        try:
            from solbreaker.neural_blitz_combat_ppo import CombatPolicy
        except ImportError:
            self.skipTest('optional neural runtime unavailable')

        model_key = 'SOLBREAKER_COMBAT_ROSTER_POLICY'
        side_key = 'SOLBREAKER_COMBAT_ROSTER_SIDE'
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {side_key: '2'}, clear=True):
            model = Path(tmp) / 'frozen.policy.npz'
            weights = CombatPolicy(12).to_bytes()
            model.write_bytes(weights)
            snapshots = []

            async def observe(*args, **kwargs):
                snapshot = Path(os.environ[model_key])
                snapshots.append(snapshot)
                model.write_bytes(b'replaced while serving')
                self.assertEqual(snapshot.read_bytes(), weights)
                self.assertEqual(os.environ[side_key], 'both')

            with patch('solbreaker.server.serve_cli', observe), patch('logging.basicConfig'), redirect_stderr(StringIO()):
                main(['serve', '--combat-roster-policy', str(model), '--combat-roster-side', 'both'])
            self.assertEqual(len(snapshots), 1)
            self.assertFalse(snapshots[0].exists())
            self.assertNotIn(model_key, os.environ)
            self.assertEqual(os.environ[side_key], '2')
            with self.assertRaisesRegex(ValueError, 'requires a combat roster policy'), cli.serve_combat_roster():
                self.fail('side-only configuration reached the server')

    def test_opposing_position_models_pin_the_bytes_used_by_each_side(self):
        from solbreaker.bot_position_policy import PositionPolicy, WIDTH
        from solbreaker.cli import main

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = [root/name for name in ('first.json', 'second.json')]
            output = root/'scores.json'
            inputs = [first, second]
            base = ['bot-evaluate', '--game', tmp, '--maps', 'one', '--seeds', '20']
            paths = ['--position-policy', str(first), '--opponent-position-policy', str(second)]
            movement_path = root/'movement.json'
            movement_path.write_bytes(b'synthetic movement fixture')
            movement = Mock()

            def simulate(game, resources, seed, minutes, policy=None, side=0, configure=None, **kwargs):
                if configure is not None:
                    self.assertIs(policy, movement if primary_kind == 'movement' else None)
                    director = Mock()
                    configure(director, side)
                    (primary, teams), opts = director.set_position_policy.call_args
                    self.assertEqual(teams, (side,))
                    if primary_kind == 'position':
                        self.assertEqual(primary.weights.tolist(), [1]*WIDTH)
                    else:
                        self.assertIsNone(primary)
                    self.assertEqual(opts['opponent_policy'].weights.tolist(), [-1]*WIDTH)
                for p in inputs:
                    p.write_text('replaced after the snapshot')
                return dict(map='one', seed=seed, ticks=60, learned_team=side, winner=0, seconds=1.,
                            finish_reason='timeout', step_wall_seconds=1., teams={'1':{'damage':3},'2':{'damage':3}})

            with patch('solbreaker.resource_source.resolve_resource_root', return_value=root), patch(
                    'solbreaker.bot_policy_evaluation.evaluation_map'), patch(
                    'solbreaker.learned_bot.MovementPolicy.load', return_value=movement), patch(
                    'solbreaker.bot_policy_evaluation.run_match', side_effect=simulate) as play, redirect_stdout(
                    StringIO()), redirect_stderr(StringIO()):
                for primary_kind in ('position', 'stock', 'movement'):
                    PositionPolicy([1]*WIDTH).save(first)
                    PositionPolicy([-1]*WIDTH).save(second)
                    expected = {'opponent_position':sha256(second.read_bytes()).hexdigest()}
                    options = paths[2:]
                    if primary_kind == 'position':
                        expected['position'] = sha256(first.read_bytes()).hexdigest()
                        options = paths
                    elif primary_kind == 'movement':
                        expected['movement'] = sha256(movement_path.read_bytes()).hexdigest()
                        options = [*options, '--movement-policy', str(movement_path)]
                    main([*base, *options, '--output', str(output)])
                    report = json.loads(output.read_bytes())
                    self.assertEqual(report['models'], expected)
                    self.assertEqual(report['protocol']['position_model_roles'], dict(
                        learned='position' if primary_kind == 'position' else 'stock', baseline='opponent_position'))
                    self.assertEqual([r['learned_team'] for r in report['matches']], [1, 2])
                self.assertEqual(play.call_count, 12)
            for path in inputs:
                with self.subTest(path=path.name), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                    main([*base, *paths, '--output', str(path)])
                self.assertIn('distinct', err.getvalue())
            alias = root/'alternate-name.json'
            os.link(second, alias)
            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                main([*base, *paths, '--output', str(alias)])
            self.assertIn('distinct', err.getvalue())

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
                            "import json, os; from pathlib import Path; "
                            "p=Path(os.environ['SOLBREAKER_TARGET_POLICY']); print(json.loads(p.read_bytes())['weights'])"],
                            text=True)
                        self.assertEqual(json.loads(compiled), [1, 0, 0])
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
