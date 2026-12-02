import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from solbreaker import neural_blitz_combat_night as night
from solbreaker import neural_blitz_combat_train as trainer


class NightTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run_dir = self.root/'run'
        self.output = self.root/'night'
        (self.run_dir/'artifacts').mkdir(parents=True)
        (self.run_dir/'updates').mkdir()
        trainer._save(self.run_dir/'plan.json', dict(format=trainer.FORMAT, maps=['train'],
                                                     game=str(self.root/'game'), batch=8))
        self.refs = [trainer._store(self.run_dir, bytes([i]), 'policy') for i in range(8)]
        self.advance(2)
        self.args = dict(run=self.run_dir, output=self.output, hours=6.5, maps=['held'],
                         seeds=[21, 35], lineups=1, workers=2)
        patched = patch.object(night, '_map_identity',
                               side_effect=lambda game, key: dict(geometry=key, heightmap=key))
        patched.start()
        self.addCleanup(patched.stop)

    def advance(self, update, stage='budget-complete'):
        for i in range(1, update+1):
            path = self.run_dir/f'updates/{i:06d}.json'
            if not path.exists():
                trainer._save(path, dict(first_match=(i-1)*8+1, last_match=i*8,
                                         behavior=self.refs[i-1], challenger=self.refs[i]))
        state = dict(format=trainer.FORMAT, plan_sha256=night._fingerprint(self.run_dir/'plan.json'),
                     stage=stage, updates=update, matches=update*8, warm_start=self.refs[0],
                     model=self.refs[update])
        if update:
            state['last_report'] = f'updates/{update:06d}.json'
        trainer._save(self.run_dir/'state.json', state)

    def test_training_pins_launch_before_first_game_and_evaluation_keeps_exact_midpoint_on_resume(self):
        calls = []
        def train(args):
            design = night._read(self.output/'night-plan.json')
            self.assertEqual(design['launch'], dict(update=2, matches=16, source=self.refs[2],
                                                    sha256=Path(self.refs[2]).name.split('.')[0]))
            self.advance(7)

        def evaluate(game, before, after, output, *, middle, **kwargs):
            self.assertTrue((self.output/'frozen.json').is_file())
            self.assertEqual([f.read_bytes() for f in (before, middle, after)], [bytes([i]) for i in (2, 4, 7)])
            calls.append(kwargs['seed'])
            output.mkdir(exist_ok=True)
            trainer._save(output/'results.json', {'arms': {}})
            return {'arms': {}}

        with patch.object(trainer, 'main', side_effect=train) as training, patch.object(night.evaluation, 'evaluate', side_effect=evaluate):
            result = night.night(**self.args)
            training.assert_called_once_with(['resume', '--run', str(self.run_dir), '--hours', '6.5', '--workers', '2'])
            self.assertEqual(list(result['seeds']), ['21', '35'])
            self.assertEqual(result['roles'], dict(before='launch', middle='middle', after='final'))
            # Evaluation-only should still use the frozen final even if the caller later trains again.
            state = night._read(self.run_dir/'state.json')
            state.update(model=self.refs[0], updates=8, matches=64)
            trainer._save(self.run_dir/'state.json', state)
            self.assertEqual(result, night.night(self.run_dir, self.output, evaluate_only=True, workers=1))
            self.assertEqual(training.call_count, 1)
            self.assertEqual(calls, [21, 35, 21, 35])
            with self.assertRaisesRegex(ValueError, 'original saved schedule'):
                night.night(self.run_dir, self.output, evaluate_only=True, seeds=[40])
            with self.assertRaisesRegex(ValueError, 'Existing night'):
                night.night(**self.args)

    def test_stopped_training_excludes_evaluation_and_one_new_update_has_no_midpoint(self):
        with patch.object(trainer, 'main', side_effect=lambda argv: self.advance(3, 'stopped')), patch.object(night.evaluation, 'evaluate') as ev:
            self.assertIsNone(night.night(**self.args))
            self.assertFalse((self.output/'frozen.json').exists())
            with self.assertRaisesRegex(ValueError, 'two fully committed PPO updates after launch'):
                night.night(self.run_dir, self.output, evaluate_only=True)
            ev.assert_not_called()

    def test_unseen_geometry_and_broken_intermediate_parent_fail_before_evaluation(self):
        with patch.object(trainer, 'main') as train, patch.object(night.evaluation, 'evaluate') as ev:
            with self.assertRaisesRegex(ValueError, 'distinct physical'):
                night.night(**dict(self.args, maps=['train']))
            train.assert_not_called()
            def corrupt(args):
                self.advance(7)
                path = self.run_dir/'updates/000006.json'
                data = night._read(path)
                data['behavior'] = self.refs[0]
                trainer._save(path, data)
            train.side_effect = corrupt
            with self.assertRaisesRegex(ValueError, 'history is inconsistent'):
                night.night(**self.args)
            ev.assert_not_called()
            self.assertFalse((self.output/'frozen.json').exists())

    def test_launch_tampering_between_training_and_explicit_evaluation_is_rejected(self):
        with patch.object(trainer, 'main', side_effect=lambda argv: self.advance(4, 'stopped')):
            night.night(**self.args)
        anchor = self.run_dir/'updates/000002.json'
        row = night._read(anchor)
        row['challenger'] = self.refs[0]
        trainer._save(anchor, row)
        with self.assertRaisesRegex(ValueError, 'inconsistent with the launch checkpoint'):
            night.night(self.run_dir, self.output, evaluate_only=True)

    def test_legacy_frozen_comparison_retains_original_roles(self):
        self.output.mkdir()
        design = night._design(self.run_dir, 1, ['held'], [51], 2)
        del design['launch']
        design.update(format=night.LEGACY_FORMAT, roles=dict(before='warm', middle='middle', after='final'))
        trainer._save(self.output/'night-plan.json', design)
        with self.assertRaisesRegex(ValueError, 'Legacy schedule has no frozen comparison'):
            night.night(self.run_dir, self.output, evaluate_only=True)
        rows = {}
        (self.output/'checkpoints').mkdir()
        for index, role in enumerate(('warm', 'middle', 'final')):
            source = self.refs[index]
            path = self.output/'checkpoints'/Path(source).name
            path.write_bytes(trainer.artifact(self.run_dir, source))
            rows[role] = dict(source=source, sha256=night._fingerprint(path), path=path.relative_to(self.output).as_posix())
        frozen = dict(format=night.LEGACY_FORMAT, plan_sha256=night.evaluation._digest(design), checkpoints=rows)
        paths = night._paths(self.output, design, frozen)
        self.assertEqual(paths['warm'].read_bytes(), bytes([0]))

    def test_zero_update_launch_checkpoint_and_corrupt_copy(self):
        self.advance(0)
        design = night._design(self.run_dir, 1, ['held'], [51], 2)
        self.assertEqual(design['launch']['update'], 0)
        self.advance(3)
        self.output.mkdir()
        pin = night._pin(self.run_dir, self.output, design, night._state(self.run_dir, design))
        row = pin['checkpoints']['middle']
        self.assertEqual(row['update'], 1)
        mutated = json.loads(json.dumps(pin))
        mutated['checkpoints']['launch'] = dict(row)
        with self.assertRaisesRegex(ValueError, 'verified overnight update history'):
            night._paths(self.output, design, mutated)
        (self.output/row['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed on disk'):
            night._paths(self.output, design, pin)
        with self.assertRaisesRegex(ValueError, 'separate output'):
            night.night(self.run_dir, self.run_dir/'inside', evaluate_only=True)


if __name__ == '__main__':
    unittest.main()
