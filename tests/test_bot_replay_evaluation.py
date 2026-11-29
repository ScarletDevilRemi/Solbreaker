from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from solbreaker import bot_replay_evaluation as evaluation


class MatchedReplayTests(unittest.TestCase):
    def test_frozen_split_rejects_duplicate_or_unmatched_captures(self):
        roster = {'map': 'stock'}
        groups = {key: sha256(key.encode()).hexdigest() for key in ('first', 'second')}
        split = dict(train=[groups['first']], tune=[], test=[groups['second']])
        with (patch.object(evaluation, 'read_capture', side_effect=lambda path: ({}, path.encode())),
              patch.object(evaluation, 'reference_roster', return_value=roster)):
            cases = evaluation._prepare(['first', 'second'], split)
            self.assertEqual({case[1] for case in cases}, {'train', 'test'})
            for paths in (['first'], ['first', 'first'], ['first', 'third']):
                with self.assertRaises(ValueError):
                    evaluation._prepare(paths, split)

    def test_pair_compares_only_original_seat_and_aggregates_without_private_labels(self):
        reference = dict(map='example', teams={1: list(range(7)), 2: list(range(7, 14))},
                         owner_slot=[2, 3], owner_stats=dict.fromkeys(evaluation.COUNTERS, 1),
                         finish_reason='elimination',
                         owner_context=dict(team_damage=7, damage_rank=1, team_damage_share=1/7))
        targets = {i: SimpleNamespace(nation='game', model=f'v{i}', installed=True) for i in range(14)}
        slots = {'2': [dict(nation='game', vehicle=f'v{i}', survived=True, shots=3, direct_hits=3, hits=2,
                            piercings=1, damage=100+i, kills=0) for i in range(7, 14)]}
        opening = Mock()
        with (patch.object(evaluation, 'catalog', return_value=targets),
              patch.object(evaluation, 'evaluation_map', return_value=nullcontext('resources')) as map_setup,
              patch.object(evaluation, 'run_match', side_effect=[
                  dict(slots=slots, winner=0, finish_reason='timeout', policy={}),
                  dict(slots=slots, winner=2, finish_reason='capture', policy={})]) as run):
            row = evaluation._pair('resources', 'weights', ('private-hash', 'test', reference), 9, opening)
        self.assertEqual(map_setup.call_args.args[2], [('game', f'v{i}') for i in range(7)])
        self.assertEqual(map_setup.call_args.kwargs['opponents'], [('game', f'v{i}') for i in range(7, 14)])
        stock, learned = run.call_args_list
        self.assertEqual(stock.args[2], learned.args[2])
        self.assertEqual(learned.args[5], 2)
        self.assertEqual(learned.kwargs['learned_slot'], 3)
        self.assertNotIn('learned_slot', stock.kwargs)
        director = SimpleNamespace(arena=SimpleNamespace(spawn_slots={42: (2, 3), 17: (1, 3)}))
        learned.kwargs['configure'](director, 2)
        opening.attach.assert_called_once_with(director, 2, entities=frozenset([42]))
        director.arena.spawn_slots = {}
        with self.assertRaisesRegex(ValueError, 'one recorder seat'):
            learned.kwargs['configure'](director, 2)
        self.assertEqual(row['learned']['damage'], 110)
        self.assertEqual((row['learned']['hits'], row['learned']['damaging_hits']), (3, 2))
        self.assertEqual(row['team_context']['learned']['damage_rank'], 4)
        self.assertEqual(row['finish_reasons'], dict(human='elimination', stock='timeout', learned='capture'))
        self.assertTrue(row['stock']['draw'])
        older = dict(row, partition='train')
        del older['finish_reasons']
        summary = evaluation.aggregate([row, older])
        self.assertEqual(summary['train']['finish_reasons']['human'], {'unknown': 1})
        self.assertEqual(summary['all']['finish_reasons']['stock'], {'timeout': 1, 'unknown': 1})
        self.assertEqual(summary['test']['fresh_simulations'], 2)
        self.assertEqual(summary['all']['matches'], 2)
        self.assertEqual(summary['all']['stock']['damaging_hits'], 4)
        self.assertNotIn('private-hash', str(summary))
        self.assertNotIn('example', str(summary))
        with (patch.object(evaluation, '_prepare', return_value=[('private-hash', 'test', reference)]),
              patch.object(evaluation, '_pair', return_value=row)):
            report = evaluation.evaluate('resources', 'weights', [], {})
        self.assertEqual(report['scorecards'][0]['finish_reasons'], row['finish_reasons'])
        self.assertEqual(report['summary']['test']['finish_reasons']['learned'], {'capture': 1})

    def test_frozen_model_hash_and_manifest_relative_paths(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            manifest, report, model = (root / name for name in ('inputs.json', 'report.json', 'model.json'))
            manifest.write_text(json.dumps(['nested/match.wotbreplay', str(root / 'absolute.wotbreplay')]))
            payload = b'{"synthetic":true}'
            model.write_bytes(payload)
            digest = sha256(payload).hexdigest()
            report.write_text(json.dumps({'split': {}, 'model_sha256': digest}))
            with patch.object(evaluation.MovementPolicy, 'from_dict', return_value='frozen') as decode:
                paths, split, policy, actual = evaluation._frozen_inputs(manifest, report, model)
                decode.assert_called_once_with({'synthetic': True})
                self.assertEqual(paths, [root/'nested/match.wotbreplay', root/'absolute.wotbreplay'])
                self.assertEqual((split, policy, actual), ({}, 'frozen', digest))
                model.write_bytes(payload + b' ')
                with self.assertRaisesRegex(ValueError, 'frozen training report'):
                    evaluation._frozen_inputs(manifest, report, model)
                self.assertEqual(decode.call_count, 1)

    def test_reject_substituted_tank(self):
        with self.assertRaisesRegex(RuntimeError, 'different vehicle'):
            evaluation._slot_stats({'slots': {'1': [dict(nation='game', vehicle='wrong')]}}, 1, 0, ('game', 'wanted'))

    def test_position_provenance_binds_model_and_replay_partition(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            split = {'train': ['example'], 'tune': [], 'test': []}
            report, model, evidence = (root / k for k in ('split.json', 'position.json', 'fit.json'))
            report.write_text(json.dumps({'split': split}))
            model.write_bytes(b'example model')
            digest = sha256(model.read_bytes()).hexdigest()
            evidence.write_text(json.dumps(dict(model_sha256=digest, input_sha256={
                'split_report': sha256(report.read_bytes()).hexdigest()})))
            with patch('solbreaker.bot_position_policy.PositionPolicy.from_bytes', return_value='frozen'):
                self.assertEqual(evaluation._position_input(model, evidence, report, split),
                                 ('frozen', digest, sha256(evidence.read_bytes()).hexdigest()))
                self.assertEqual(evaluation._position_input(model, None, report, split), ('frozen', digest, None))
                for source in (model, report):
                    original = source.read_bytes()
                    source.write_bytes(original + b' ')
                    with self.assertRaisesRegex(ValueError, 'provenance'):
                        evaluation._position_input(model, evidence, report, split)
                    source.write_bytes(original)
