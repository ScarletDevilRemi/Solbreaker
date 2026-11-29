from contextlib import nullcontext, redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from solbreaker import bot_replay_evaluation as evaluation
from solbreaker.battle import pb_blob, pb_int
from solbreaker.bot_demonstrations import VERSION
from solbreaker.bot_position_policy import PositionPolicy, WIDTH
from solbreaker.replay_inspector import MAGIC, ReplayError
from tests.test_bot_demonstrations import blob, record


def synthetic_archive(path, arena, player=b'TestPlayer', *, declared_arena=None, gameplay=0):
    base = blob(player) + struct.pack('<QI', arena, 3 | gameplay << 16)
    data = struct.pack('<III', MAGIC, 0, 0) + b'\0' + blob(VERSION.encode()) + b'\0'
    data += record(0, 0, struct.pack('<IHI', 50, 1, len(base))+base)
    meta = dict(version=VERSION, arenaUniqueId=str(declared_arena or arena), arenaBonusType=1, playerName=player.decode(),
                mapId=3, mapName='sample', dbid='75', vehicleCompDescriptor=150)
    owner = pb_int(101, 75) + pb_int(102, 1)
    result = pb_int(1, 3) + pb_blob(8, owner)
    for i in range(14):
        vehicle = pb_int(101, 75+i) + pb_int(102, 1+i//7) + pb_int(103, 150+i)
        result += pb_blob(301, pb_int(1, i+1)+pb_blob(2, vehicle))
    encoded = arena.to_bytes(8, 'little', signed=True)
    raw = b'\x80\x02\x8a\x08' + encoded + b'T' + struct.pack('<I', len(result)) + result + b'\x86q\x01.'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('meta.json', json.dumps(meta))
        archive.writestr('data.wotreplay', data)
        archive.writestr('battle_results.dat', raw)
    return sha256(data).hexdigest()


class MatchedReplayTests(unittest.TestCase):
    def test_independence_requires_all_originals_and_distinct_verified_arenas(self):
        with tempfile.TemporaryDirectory() as work:
            a,b,c,d = (Path(work)/name for name in 'abcd')
            split = dict(train=[synthetic_archive(a, 101)], tune=[], test=[synthetic_archive(b, 102)])
            synthetic_archive(c, 103)
            def prepare(originals, independent):
                return evaluation._prepare(originals, split, independent_paths=independent)
            cases = prepare([a,b], [c])
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0][1], 'independent')
            with self.assertRaisesRegex(ValueError, 'every replay'):
                prepare([a],[d])  # original membership checked before opening new inputs
            for paths in ([a], [c,c]):
                with self.assertRaisesRegex(ValueError, 'stream overlaps'):
                    prepare([a,b], paths)
            for arena, paths in ((101, [d]), (103, [c,d])):
                synthetic_archive(d, arena, b'AnotherRecorder')
                with self.assertRaisesRegex(ValueError, 'arena overlaps'):
                    prepare([a,b], paths)
            synthetic_archive(d, 101, b'AnotherRecorder', declared_arena=104)
            with self.assertRaisesRegex(ReplayError, 'metadata mismatch'):
                prepare([a,b],[d])
            synthetic_archive(d, 104, gameplay=1)
            with self.assertRaisesRegex(ReplayError, 'gameplay code'):
                prepare([a,b],[d])

    def test_independent_cli_provenance_output_aliases_and_privacy(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            (base/'wotblitz.exe').touch()
            old, new = base/'original.wotbreplay', base/'new.wotbreplay'
            old_group, new_group = synthetic_archive(old, 70816451), synthetic_archive(new, 70816452)
            src, other, report, output = (base/s for s in ('inputs.json','other.json','training.json','out.json'))
            src.write_text(json.dumps([old.name]))
            other.write_text(json.dumps([new.name]))
            report.write_text(json.dumps({'split': dict(train=[old_group], tune=[], test=[])}))
            model, receipt = base/'position.json', base/'fit.json'
            model.write_bytes(PositionPolicy([0.] * WIDTH).to_bytes())
            receipt.write_text(json.dumps(dict(schema='solbreaker-seat-position-v1',
                    model_sha256=sha256(model.read_bytes()).hexdigest(),
                    input_sha256={'split_report': sha256(report.read_bytes()).hexdigest()})))
            args = ['--inputs', str(src), '--independent-inputs', str(other), '--report', str(report),
                    '--game', str(base), '--position-policy', str(model), '--position-report', str(receipt), '--output']
            def synthetic_pair(game, model, case, seed, **kwargs):
                group, partition, ref = case
                seat = dict(ref['owner_stats'], damaging_hits=0)
                return dict(group=group, partition=partition, map=ref['map'], human=ref['owner_stats'],
                            stock=seat, learned=seat, policy={}, finish_reasons={},
                            team_context=dict.fromkeys(('human','stock','learned'),ref['owner_context']))
            with (patch.object(evaluation, '_pair', side_effect=synthetic_pair) as pair,
                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                alias = base/'same-new-replay'
                alias.hardlink_to(new)
                for target in (src, other, report, old, new, alias, model, receipt):
                    with self.subTest(target=target.name), self.assertRaises(SystemExit):
                        evaluation.main([*args,str(target)])
                pair.assert_not_called()
                self.assertEqual(evaluation.main([*args,str(output)]), 0)
                pair.assert_called_once()
            raw = output.read_text()
            result = json.loads(raw)
            self.assertEqual(result['partition'],'independent')
            self.assertEqual(result['summary']['independent']['matches'],1)
            proof = result['independent_evidence']
            self.assertEqual(proof['training_report_sha256'], sha256(report.read_bytes()).hexdigest())
            self.assertEqual(result['position_training_report_sha256'], sha256(receipt.read_bytes()).hexdigest())
            self.assertEqual(proof['independent_groups_sha256'], sha256(new_group.encode()).hexdigest())
            self.assertEqual((proof['original_matches'],proof['independent_matches']),(1,1))
            for private in (old.name,new.name,str(base),'TestPlayer','70816451','70816452',old_group):
                self.assertNotIn(private,raw)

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
                         participant_scores=dict(owner_hp=10, others=[(60, 100)] * 13),
                         owner_context=dict(team_damage=7, damage_rank=1, team_damage_share=1/7))
        targets = {i: SimpleNamespace(nation='game', model=f'v{i}', installed=True) for i in range(14)}
        slots = {'2': [dict(nation='game', vehicle=f'v{i}', survived=True, shots=3, direct_hits=3, hits=2,
                            piercings=1, damage=100+i, kills=0, max_health=200) for i in range(7, 14)]}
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
        self.assertEqual(report['scorecards'][0]['archived_damage_ranks']['learned'],
                         dict(damage_percentile=1.0, damage_per_hp_percentile=0.0))
        self.assertEqual(report['summary']['all']['archived_damage_ranks']['human'],
                         dict(damage_percentile=0.0, damage_per_hp_percentile=0.0, games=1, games_with_hp=1))
        self.assertNotIn('participant_scores', str(report))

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
                for schema in ('solbreaker-game-position-training-v1', 'solbreaker-seat-position-v1'):
                    receipt = json.loads(evidence.read_bytes())
                    evidence.write_text(json.dumps(dict(receipt, schema=schema)))
                    self.assertEqual(evaluation._position_input(model, evidence, report, split),
                                     ('frozen', digest, sha256(evidence.read_bytes()).hexdigest()))
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    evaluation._position_input(model, evidence, report, split, expected_report_digest='different')
                self.assertEqual(evaluation._position_input(model, None, report, split), ('frozen', digest, None))
                for source in (model, report):
                    original = source.read_bytes()
                    source.write_bytes(original + b' ')
                    with self.assertRaisesRegex(ValueError, 'provenance'):
                        evaluation._position_input(model, evidence, report, split)
                    source.write_bytes(original)
