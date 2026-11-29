import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker import neural_evaluation as evaluation


class EvaluationCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.output, self.run = base / 'evaluation', base / 'training'
        (self.run / 'artifacts').mkdir(parents=True)
        self.geometry = base / 'map'
        self.geometry.write_bytes(b'fixture geometry')
        self.state = dict(configuration=dict(seed=7, decision_seconds=4),
                          position=self.store(b'position', 'position.json'),
                          capture_routes=self.store(b'routes', 'routes.json'),
                          opponents=[self.store(b'initial', 'policy.npz')],
                          model=self.store(b'trained', 'policy.npz'))
        self.engine = {'sources': {'arena.py': 'old'}}
        self.rooms = 0
        self.patch('solbreaker.neural_training.read_checkpoint', return_value=self.state)
        self.patch('solbreaker.neural_training._worker_environment', side_effect=nullcontext)
        self.patch('solbreaker.map_catalog.load_map_spec', return_value=SimpleNamespace(geometry_path=self.geometry))
        self.patch('solbreaker.neural_evaluation._engine', side_effect=lambda *args: self.engine)
        self.patch('solbreaker.neural_evaluation._asset_paths', return_value=[self.geometry])
        self.patch('solbreaker.neural_evaluation._entry_hashes', side_effect=lambda _, cases: {
            evaluation._opening_key(c): self.entry(c) for c in cases})
        self.patch('solbreaker.neural_evaluation._play', side_effect=self.room)
        self.patch('solbreaker.neural_evaluation.rate_ladder', return_value={})

    def patch(self, path, **kw):
        ctx = patch(path, **kw)
        self.addCleanup(ctx.stop)
        return ctx.start()

    def store(self, data, suffix):
        name = f'artifacts/{hashlib.sha256(data).hexdigest()}.{suffix}'
        (self.run / name).write_bytes(data)
        return name

    def run_eval(self, *arms):
        return evaluation.evaluate(self.geometry.parent, self.run, self.output, maps=('map',),
                                   arms=arms, progress=None)

    @staticmethod
    def entry(case):
        return hashlib.sha256(evaluation._opening_key(case).encode()).hexdigest()

    def room(self, task):
        self.rooms += 1
        _, case, arm, rival, assets, _ = task
        for path, digest in filter(None, assets):
            self.assertEqual(Path(path).parent.parent, self.output)
            self.assertEqual(evaluation._hash(path), digest)
        return dict(case=case, arm=arm, opponent=rival, policy_sha256=assets[2][1] if assets[2] else None,
                    entry_sha256=self.entry(case), winner=2, score=float(case['candidate_side'] == 2),
                    ticks=100, native_steps=1340, reason='capture', neural={})

    def test_new_arms_then_resume_from_frozen_bytes_after_trainer_collects(self):
        self.run_eval('scripted')
        self.assertEqual(self.rooms, 8)
        report = self.run_eval('scripted', 'trained')
        self.assertEqual(self.rooms, 16)
        saved = self.state['model']
        self.assertEqual(report['model'], saved)
        for ref in (saved, self.state['position'], self.state['capture_routes']):
            (self.run / ref).unlink()
        self.state['model'] = self.store(b'later', 'policy.npz')
        (self.output / 'trained-stock-000.json').unlink()
        self.assertEqual(self.run_eval('scripted', 'trained'), report)
        self.assertEqual(self.rooms, 17)
        (self.output / saved).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            self.run_eval('trained')

    def test_reject_corruption_at_source_and_unbound_legacy_rows(self):
        (self.run / self.state['position']).write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            self.run_eval('scripted')
        (self.output / 'scripted-stock-000.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'missing their frozen provenance'):
            self.run_eval('scripted')
        self.assertEqual(self.rooms, 0)

    def test_reject_model_case_entry_score_and_unsigned_changes_before_submitting(self):
        self.run_eval('trained')
        path = self.output / 'trained-stock-001.json'
        original = json.loads(path.read_bytes())
        unsign = {k: v for k, v in original.items() if k not in ('provenance_sha256', 'receipt_sha256')}
        for change in ({'score': 0}, {'winner': False}, {'winner': 4}, {'entry_sha256': '0'*64},
                       {'policy_sha256': None}, {'case': dict(original['case'], lineup=True)},
                       {'opponent': 'incumbent'}, {'native_steps': 1500}, {'reason': 'other'}):
            with self.subTest(change=change):
                row = evaluation._seal(dict(unsign, **change), original['provenance_sha256'])
                path.write_text(json.dumps(row))
                with self.assertRaises(ValueError):
                    self.run_eval('trained')
        path.write_text(json.dumps(dict(original, neural={'edited': True})))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.run_eval('trained')
        self.assertEqual(self.rooms, 8)

    def test_reject_changed_engine_even_for_fully_cached_arm(self):
        self.run_eval('scripted')
        self.engine = {'sources': {'arena.py': 'new'}}
        with self.assertRaisesRegex(ValueError, 'frozen provenance'):
            self.run_eval('scripted')
        self.assertEqual(self.rooms, 8)

    def test_refuse_first_model_from_another_training_run(self):
        self.run_eval('scripted')
        self.state['opponents'] = [self.store(b'other initial', 'policy.npz')]
        with self.assertRaisesRegex(ValueError, 'source training run'):
            self.run_eval('scripted', 'initial')
        self.assertEqual(self.rooms, 8)
        self.assertNotIn('initial', json.loads((self.output / 'checkpoints.json').read_bytes()))

    def test_worker_checks_binaries_and_asset_file_bytes_again(self):
        expected = dict(sources={'arena.py': 'different'})
        task = (str(self.geometry.parent), None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'worker differs'):
            evaluation._bound_play((task, expected, (), '0'*64))
        with self.assertRaisesRegex(ValueError, 'worker differs'):
            evaluation._bound_play((task, self.engine, (self.geometry.name,), '0'*64))
        self.assertEqual(self.rooms, 0)


if __name__ == '__main__':
    unittest.main()
