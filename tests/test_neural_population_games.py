from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from solbreaker import neural_population_games as games
from solbreaker.bot_elo_matches import PolicySpec
from solbreaker.bot_match_strategy import MatchStrategy
from solbreaker.neural_evaluation import _digest, _opening_key, _seal


class ScheduleTests(unittest.TestCase):
    def test_short_stages_rotate_six_maps_and_reuse_the_room_on_both_sides(self):
        maps = ('a', 'b', 'c', 'd', 'e', 'f')
        opts = dict(maps=maps, seed=4911, blocks=2, opponents=('stock', 'incumbent', 'league'))
        stages = [games.plan_cases(**opts, generation=g) for g in range(6)]
        self.assertEqual(stages[0], games.plan_cases(**opts, generation=0))
        openings = [c for stage in stages for c in stage if c['candidate_side'] == 1]
        self.assertEqual(set(Counter(c['map'] for c in openings).values()), {2})
        self.assertEqual({c['opponent'] for c in openings}, {'stock', 'incumbent', 'league'})
        self.assertEqual(len({c['seed'] for c in openings}), len(openings))
        self.assertTrue(all(2**33 <= c['seed'] < 3*2**32 for c in openings))
        for stage in stages:
            for side1, side2 in zip(stage[::2], stage[1::2], strict=True):
                self.assertEqual(side1['candidate_side'], 1)
                self.assertEqual(dict(side1, candidate_side=2), side2)

    def test_incomplete_mismatched_and_evaluation_openings_are_rejected(self):
        pair = games.plan_cases(['map'], seed=0, generation=0, blocks=1)
        for rows in (pair[:1], pair + pair, [pair[0], dict(pair[1], lineup=1-pair[1]['lineup'])],
                     [dict(c, seed=2**32+11) for c in pair], [pair[0], dict(pair[1], candidate_side=True)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                games._check_cases(rows)


class PopulationRoomsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.position = self.artifact('position')
        self.routes = self.artifact('routes')
        self.policies = {name: self.artifact(name) for name in ('alpha', 'beta')}
        self.rivals = {'frozen': self.artifact('earlier-neural')}
        self.cases = games.plan_cases(['a', 'b', 'c'], seed=6, generation=0, blocks=3,
                                      opponents=('stock', 'incumbent', 'frozen'))
        self.entry = [dict(team=team, slot=i, tier=10) for team in (1, 2) for i in range(7)]
        self.calls = []
        self.receipt_change = {}
        self.code = {'arena.py': 'a'*64}
        self.resources = 'b'*64
        self.patch('solbreaker.neural_population_games._engine',
                   side_effect=lambda names=None: {'sources': self.code.copy() if names is None else
                                                   {**dict(names), **self.code}})
        self.patch('solbreaker.neural_population_games._entry_hashes', side_effect=lambda _, cases: {
            _opening_key(c): _digest(self.entry) for c in cases})
        self.patch('solbreaker.neural_population_games._asset_paths', return_value=[])
        self.patch('solbreaker.neural_population_games._assets_digest', side_effect=lambda *_: self.resources)
        self.patch('solbreaker.neural_population_games._worker_environment', side_effect=nullcontext)
        self.patch('solbreaker.neural_population_games.resolve_resource_root', return_value=self.root)
        self.patch('solbreaker.neural_arena.collect_game', side_effect=self.fake_native)
        self.patch('solbreaker.neural_ppo.NeuralPolicy.from_bytes', side_effect=lambda x: ('model', x))
        self.patch('solbreaker.bot_position_policy.PositionPolicy.from_bytes', side_effect=lambda x: ('pos', x))
        self.patch('solbreaker.bot_capture_memory.CaptureRoutePolicy.from_bytes', side_effect=lambda x: ('cap', x))

    def patch(self, target, **options):
        context = patch(target, **options)
        self.addCleanup(context.stop)
        return context.start()

    def artifact(self, name):
        data = name.encode()
        path = self.root/name
        path.write_bytes(data)
        return path, sha256(data).hexdigest()

    def fake_native(self, game, map_key, seed, lineup, side, policy, other, *, deterministic, decision_seconds,
                    combat_controller):
        self.assertIs(deterministic, True)
        self.assertEqual(decision_seconds, 4.)
        self.calls.append((map_key, seed, lineup, side, policy, other))
        neural = {str(side): {'alive_decisions': 70}}
        if isinstance(other, tuple):
            self.assertEqual(other, ('model', b'earlier-neural'))
            opponent = 'neural-opponent'
            neural[str(3-side)] = {'alive_decisions': 64}
        elif isinstance(other, PolicySpec):
            self.assertEqual(other.tactical, MatchStrategy.WIN_SEEKING)
            self.assertEqual(other.position, ('pos', b'position'))
            self.assertEqual(other.capture_route, ('cap', b'routes'))
            opponent = 'incumbent'
        else:
            self.assertEqual(other, 'stock')
            opponent = 'stock'
        winner = 0 if opponent == 'stock' else 2
        actor = 'supplies-only' if combat_controller == 'supplies' else None
        rival = {'stock':None, 'incumbent':'win-seeking-pilot', 'neural-opponent':actor}[opponent]
        supplies={str(team):dict(tactical=tactic, consumable_uses={'berserk':0},shell_switches=0)
                  for team,tactic in ((side,actor),(3-side,rival))}
        row = dict(map=map_key, seed=seed, lineup=lineup, candidate_side=side,
                   combat_controller=combat_controller, combat_supplies=supplies,
                   entry=self.entry, entry_sha256=_digest(self.entry), native=dict(
                       ticks=50, native_ground_steps=700, physics='native', winner=winner,
                       finish_reason='timeout' if winner == 0 else 'capture'),
                   neural=neural, winner=winner, candidate='neural', opponent=opponent,
                   candidate_score=.5 if winner == 0 else float(winner == side))
        return {**row, **self.receipt_change}, {}

    def play(self, **opts):
        return games.run_population_games(self.root, self.policies, self.cases, position=self.position,
                                          capture_routes=self.routes, neural_opponents=self.rivals, **opts)

    def test_side_assignment_signed_models_opponents_equipment_and_scores(self):
        events = []
        result = self.play(on_result=events.append)
        self.assertEqual(events, result)
        self.assertEqual([r['candidate'] for r in result], ['alpha']*6+['beta']*6)
        self.assertEqual([r['case'] for r in result], self.cases*2)
        for i, row in enumerate(result):
            name, case = row['candidate'], row['case']
            self.assertEqual(self.calls[i][4], ('model', name.encode()))
            self.assertEqual(row['policy_sha256'], self.policies[name][1])
            self.assertEqual(row['entry_sha256'], _digest(self.entry))
            self.assertEqual(row['score'], .5 if case['opponent']=='stock' else float(case['candidate_side']==2))
            self.assertEqual(row['native_steps'], 700)
            is_neural = case['opponent']=='frozen'
            self.assertEqual(row['opponent_decisions'], 64 if is_neural else 0)
            self.assertEqual(row['opponent_policy_sha256'], self.rivals['frozen'][1] if is_neural else None)
        self.assertEqual([r[:4] for r in self.calls[:6]], [r[:4] for r in self.calls[6:]])

    def test_interrupted_run_resumes_only_missing_rooms_and_keeps_order(self):
        done = []
        def interrupt(row):
            done.append(row)
            if len(done)==3:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.play(on_result=interrupt)
        self.assertEqual(len(self.calls), 3)
        def out_of_order(func, tasks, jobs, on_result):
            self.assertEqual(jobs, 2)
            for slot in reversed(range(len(tasks))):
                on_result(slot, func(tasks[slot]))
        self.patch('solbreaker.neural_population_games._isolated_map', side_effect=out_of_order)
        resumed = self.play(completed=reversed(done), workers=2)
        self.assertEqual(resumed[:3], done)
        self.assertEqual(len(self.calls), 12)
        self.assertEqual(self.play(completed=reversed(resumed)), resumed)
        self.assertEqual(len(self.calls), 12)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.play(completed=[done[0], done[0]])
        self.assertEqual(len(self.calls), 12)

    def test_supply_mode_seals_both_roles_and_cannot_mix_modes_or_combat_activity(self):
        result=self.play(combat_controller='supplies')
        for row in result:
            side=row['case']['candidate_side']
            self.assertEqual(row['combat_controller'],'supplies')
            self.assertEqual(row['combat_supplies'][str(side)]['tactical'],'supplies-only')
            self.assertEqual(row['combat_supplies'][str(3-side)]['tactical'],
                             {'stock':None,'incumbent':'win-seeking-pilot','frozen':'supplies-only'}[row['opponent']])
        with self.assertRaisesRegex(ValueError,'different checkpoint'):
            self.play(completed=result,combat_controller='stock')
        row=result[0]
        activities={**row['combat_supplies'],'1':{**row['combat_supplies']['1'],'tactical':None}}
        body={k:v for k,v in row.items() if k not in ('provenance_sha256','receipt_sha256')}
        altered=_seal(dict(body,combat_supplies=activities),row['provenance_sha256'])
        with self.assertRaisesRegex(ValueError,'unexpected team combat'):
            self.play(completed=[altered],combat_controller='supplies')
        self.assertEqual(len(self.calls),12)

    def test_rejects_broken_and_resealed_inconsistent_rows_before_dispatch(self):
        row = self.play()[0]
        self.calls.clear()
        body = {k:v for k,v in row.items() if k not in ('receipt_sha256', 'provenance_sha256')}
        for edits in (dict(entry_sha256='0'*64), dict(policy_sha256='f'*64), dict(score=1.),
                      dict(winner=False), dict(opponent_decisions=9), dict(candidate_decisions=0),
                      dict(case=dict(row['case'], candidate_side=2, seed=games.TRAIN_SEED_START)),
                      dict(ticks=0), dict(opponent_policy_sha256='0'*64), dict(candidate='absent')):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.play(completed=[_seal({**body, **edits},row['provenance_sha256'])])
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.play(completed=[dict(row,ticks=10)])
        self.resources = 'd'*64
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            self.play(completed=[row])
        self.assertEqual(self.calls, [])

    def test_changed_baseline_or_candidate_and_wrong_live_entry_or_side(self):
        row = self.play()[0]
        self.calls.clear()
        self.routes = self.artifact('new-routes')
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            self.play(completed=[row])
        self.routes = self.artifact('routes')
        self.receipt_change = {'candidate_side': 0}
        with self.assertRaisesRegex(RuntimeError, 'inconsistent'):
            self.play()
        different = [dict(r, tier=9) for r in self.entry]
        self.receipt_change = dict(entry=different,entry_sha256=_digest(different))
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            self.play()
        self.policies['alpha'][0].write_bytes(b'different checkpoint')
        calls = len(self.calls)
        with self.assertRaisesRegex(ValueError, 'asset changed'):
            self.play(completed=[row])
        self.assertEqual(len(self.calls), calls)


if __name__ == '__main__':
    unittest.main()
