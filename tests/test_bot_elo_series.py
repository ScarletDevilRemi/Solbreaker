from copy import deepcopy
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker.bot_capture_memory import FORMAT, MAX_MODEL_BYTES
from solbreaker.bot_elo_series import (_checkpoint, _play_one, _run_lock, _validate_series,
                                      compare_outcomes, ladder, main, plan_openings)
from solbreaker.bot_opening import OpeningPolicy


class SeriesTests(unittest.TestCase):
    @staticmethod
    def route_bytes(team):
        route = dict(map='fort', side=team, vehicle='Maus', arrival=30, held_seconds=15,
                     path=[[0, 0, z] for z in (0, 2, 4, 6)])
        return json.dumps(dict(format=FORMAT, routes=[route])).encode()

    def series(self):
        cases = plan_openings(['map'], 12, 1)
        plan = dict(maps=['map'],seed=12,blocks=1,cases=cases,
                    checkpoints=[{'name':'candidate'},{'name':'stock'}])
        matches = []
        for c in cases:
            entry = [dict(team=team, slot=slot, nation='a', vehicle=str(slot + 7*c['lineup']*(slot<2)))
                     for team in (1,2) for slot in range(7)]
            digest = sha256(json.dumps(entry,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            matches.append(dict(**c,winner=1,candidate_score=float(c['candidate_side']==1),
                                candidate='candidate',opponent='stock',entry=entry,entry_sha256=digest,
                                native=dict(winner=1,physics='native',native_ground_steps=12)))
        return dict(format='solbreaker-elo-series-v1',protocol=plan,matches=matches)

    def test_balanced_openings_and_rating(self):
        report = self.series()
        rows = ladder([report])['ratings']
        self.assertEqual(rows['candidate']['rating'], 100.)
        self.assertEqual(rows['candidate']['openings'], 1)
        self.assertEqual(rows['candidate']['wins'], 2)
        self.assertEqual(rows['candidate']['losses'], 2)
        self.assertNotEqual(plan_openings(['a','b'],14,2), plan_openings(['a','b'],15,2))

    def test_damage_cannot_change_a_rating(self):
        report = self.series()
        original = ladder([report])
        report['matches'][0]['native']['teams'] = {'1': {'damage': 1000000}, '2': {'damage': 0}}
        self.assertEqual(ladder([report]), original)

    def test_paired_draw_transitions_require_the_same_opponent_and_start(self):
        first = self.series()
        second = deepcopy(first)
        for match in first['matches']:
            match.update(winner=0, candidate_score=.5)
            match['native']['winner'] = 0
        report = compare_outcomes(first, second)
        self.assertEqual(report['transitions']['draw'], dict(win=2, draw=0, loss=2))
        self.assertEqual(report['baseline']['chess_points'], report['challenger']['chess_points'])
        self.assertEqual(report['challenger']['win_rate'], .5)
        for field in ('engine', 'runner'):
            with self.subTest(field=field):
                second['protocol'][field] = 'different simulation'
                with self.assertRaisesRegex(ValueError, 'same opponent'):
                    compare_outcomes(first, second)
                del second['protocol'][field]
        second['protocol']['checkpoints'][1]['version'] = 2
        with self.assertRaisesRegex(ValueError, 'same opponent'):
            compare_outcomes(first, second)

    def test_cached_games_require_the_frozen_worker_revision_and_matched_kits(self):
        report = self.series()
        report['protocol']['worker_sources'] = {'arena.py': 'initial-source'}
        for match in report['matches']:
            match['worker_sources'] = dict(report['protocol']['worker_sources'])
        ladder([report])
        match = report['matches'][0]
        match['worker_sources']['arena.py'] = 'changed-mid-series'
        with self.assertRaisesRegex(ValueError, 'worker loaded different'):
            ladder([report])
        match['worker_sources'] = dict(report['protocol']['worker_sources'])
        match['entry'][0]['selected_shell'] = 'different'
        raw = json.dumps(match['entry'], sort_keys=True, separators=(',', ':')).encode()
        match['entry_sha256'] = sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, 'different vehicles or equipment'):
            ladder([report])

    def test_unfinished_unbalanced_and_repeated_games_cannot_be_rated(self):
        valid = self.series()
        with self.assertRaises(ValueError):
            ladder([valid,valid])
        for field, wrong in (('candidate_score',.5), ('entry_sha256','changed'), ('seed',42)):
            bad=deepcopy(valid)
            bad['matches'][1][field]=wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                ladder([bad])
        incomplete=deepcopy(valid)
        incomplete['matches'].pop()
        with self.assertRaises(ValueError):
            ladder([incomplete])

    def test_worker_directory_lock_releases(self):
        with TemporaryDirectory() as directory:
            with _run_lock(Path(directory)):
                with self.assertRaises(ValueError), _run_lock(Path(directory)):
                    pass
            with _run_lock(Path(directory)):
                pass

    def test_route_model_rejects_tampered_worker_input_and_preserves_stock(self):
        first, second = [self.route_bytes(t) for t in (1, 2)]
        with self.assertRaisesRegex(ValueError, 'stock anchor'):
            _checkpoint('stock', None, None, capture_route_bytes=first)
        with self.assertRaisesRegex(ValueError, 'oversized'):
            _checkpoint('candidate', None, None, capture_route_bytes=b'0' * (MAX_MODEL_BYTES + 1))
        plan = self.series()['protocol']
        checkpoint = _checkpoint('candidate', None, None, capture_route_bytes=first)
        stock = _checkpoint('stock', None, None)
        self.assertNotIn('capture_route', stock)
        self.assertIn('bot_capture_memory.py', checkpoint['strategy_sources'])
        for altered in (second, None):
            with self.subTest(altered=altered is None), self.assertRaisesRegex(ValueError, 'differs from its checkpoint'):
                _play_one(('game', plan['cases'][0], (checkpoint, stock), (None, None),
                           (None, None), (altered, None)))

    def test_cli_binds_capture_routes_to_actual_sides_and_checks_saved_receipts(self):
        matches = self.series()['matches']
        bodies = [self.route_bytes(t) for t in (1, 2)]
        digests = [sha256(raw).hexdigest() for raw in bodies]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / name for name in ('first', 'second')]
            for path, raw in zip(paths, bodies):
                path.write_bytes(raw)
            geometry = root / 'geometry'
            geometry.write_bytes(b'geometry fixture')

            def match(game, key, seed, lineup, side, candidate, opponent):
                for spec, team in ((candidate, 1), (opponent, 2)):
                    self.assertEqual(spec.capture_route.routes[0].team, team)
                paths[0].write_bytes(b'changed after dispatch')
                return dict(matches[lineup*2 + side-1], opponent='other',
                            activity=dict(capture_route={'1': {'assigned': 0}, '2': {'assigned': 1}}))

            with patch('solbreaker.map_catalog.load_map_spec', return_value=SimpleNamespace(geometry_path=geometry)), \
                    patch('solbreaker.bot_elo_matches.run_game', side_effect=match), redirect_stdout(StringIO()):
                main(['play', '--game', directory, '--maps', 'map', '--seed', '12', '--output', str(root/'out'),
                      '--candidate', 'candidate', '--candidate-capture-route', str(paths[0]),
                      '--opponent', 'other', '--opponent-capture-route', str(paths[1])])
            report = json.loads((root/'out'/'series.json').read_bytes())
        self.assertEqual([a['capture_route'] for a in report['protocol']['checkpoints']], digests)
        for row in report['matches']:
            side = row['candidate_side']
            self.assertEqual(row['capture_route_sha256'], {str(side): digests[0], str(3 - side): digests[1]})
        for field in ('capture_route_sha256', 'activity'):
            bad = deepcopy(report)
            del bad['matches'][0][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'capture route'):
                _validate_series(bad)
        del report['protocol']['checkpoints'][0]['strategy_sources']['bot_capture_memory.py']
        with self.assertRaisesRegex(ValueError, 'frozen worker sources'):
            _validate_series(report)

    def test_cli_freezes_each_opening_before_dispatch_and_retains_legacy_checkpoint_shape(self):
        self.assertEqual(_checkpoint('stock', None, None), dict(name='stock', position=None,
                         strategy=None, strategy_sources={}))
        with self.assertRaisesRegex(ValueError, 'stock anchor'):
            _checkpoint('stock', None, None, opening_bytes=b'{}')
        with self.assertRaisesRegex(ValueError, 'size limit'):
            _checkpoint('model', None, None, opening_bytes=b'0'*4097)
        examples = self.series()['matches']
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root/'first', root/'second']
            for p, rewards in zip(paths, [(0., 0., 1., 0.), (0., 1., 0., 0.)]):
                OpeningPolicy(rewards, 8).save(p)
            digests = [sha256(p.read_bytes()).hexdigest() for p in paths]
            geo = root/'geometry'
            geo.write_bytes(b'game-geometry-fixture')
            calls = []

            def match(game, key, seed, lineup, side, candidate, opponent):
                calls.append((candidate.opening.arm, opponent.opening.arm, side))
                if len(calls) == 1:
                    for p in paths:
                        p.write_bytes(b'changed after dispatch')
                return dict(examples[lineup*2 + side-1], opponent='other')

            with patch.dict(os.environ), patch('solbreaker.map_catalog.load_map_spec', return_value=SimpleNamespace(geometry_path=geo)), \
                    patch('solbreaker.bot_elo_matches.run_game', side_effect=match), redirect_stdout(StringIO()):
                main(['play', '--game', directory, '--maps', 'map', '--seed', '12', '--output', str(root/'out'),
                      '--candidate', 'candidate', '--candidate-opening', str(paths[0]),
                      '--opponent', 'other', '--opponent-opening', str(paths[1])])
            report = json.loads((root/'out'/'series.json').read_bytes())
            checkpoints = report['protocol']['checkpoints']
            self.assertEqual([c['opening'] for c in checkpoints], digests)
            for row in report['matches']:
                self.assertEqual(row['worker_sources']['bot_opening.py'], checkpoints[0]['strategy_sources']['bot_opening.py'])
            self.assertEqual(calls, [('three_circle', 'circle', s) for s in (1, 2, 1, 2)])
