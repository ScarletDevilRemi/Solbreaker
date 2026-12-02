"""Exercise resume and checkpoint commits with real PPO updates on small synthetic rooms."""
import importlib.util
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from solbreaker import neural_training as trainer


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional Torch training dependencies')
class NeuralTrainingTests(unittest.TestCase):
    def setUp(self):
        from solbreaker.bot_capture_memory import CaptureRoutePolicy
        from solbreaker.bot_position_policy import PositionPolicy, WIDTH
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.game = self.root / 'game'
        self.game.mkdir()
        (self.game / 'wotblitz.exe').touch()
        self.position = self.root / 'position.json'
        PositionPolicy(np.zeros(WIDTH)).save(self.position)
        self.routes = self.root / 'routes.json'
        policy = CaptureRoutePolicy.from_demonstrations([dict(map='fort', side=1, paths=[dict(
            vehicle='Maus', arrival=40, held_seconds=30, path=[[0, 0, k] for k in range(4)])])])
        self.routes.write_bytes(policy.to_bytes())
        self.calls = []
        self.interrupt_after = None
        self.stack.enter_context(patch('solbreaker.neural_arena.collect_game', side_effect=self.native_room))
        self.stack.enter_context(patch.object(trainer, '_run_jobs', side_effect=self.workers))

    def workers(self, tasks, workers, callback):
        for i, task in enumerate(reversed(tasks)):
            if self.interrupt_after is not None and len(self.calls) >= self.interrupt_after:
                raise KeyboardInterrupt
            callback(i, trainer._collect(task))

    def native_room(self, game, map_key, seed, lineup, side, learner, opponent, *, sample_seed, decision_seconds,
                    combat_controller):
        from solbreaker.bot_elo_matches import PolicySpec
        from solbreaker.neural_ppo import NeuralPolicy
        label = 'win-seeking' if isinstance(opponent, PolicySpec) else 'neural' if isinstance(opponent, NeuralPolicy) else opponent
        if label == 'win-seeking':
            self.assertEqual(opponent.tactical, 'win-seeking-pilot')
            self.assertIsNotNone(opponent.capture_route)
            self.assertIsNotNone(opponent.position)
        self.calls.append((map_key, seed, lineup, side, sample_seed, label))
        rng = np.random.default_rng(sample_seed)
        obs = rng.uniform(-1, 1, (3, 7, 130)).astype('float32')
        alive = np.ones((3, 7), bool)
        obs[:, :, 0] = alive
        mask = np.ones((3, 7, 9), bool)
        actions, logps, values = [], [], []
        memory = np.zeros((7, 192), np.float32)
        for frame in range(len(obs)):
            act, logp, v, memory = learner.act(obs[frame], mask[frame], memory, rng, alive=alive[frame])
            actions.append(act)
            logps.append(logp)
            values.append(v[0])
        finish = seed % 3
        score = .5 if finish == 0 else float(finish == side)
        terminal = .05 if finish == 0 else score
        actor = 'supplies-only' if combat_controller == 'supplies' else None
        rival = {'neural': actor, 'win-seeking':'win-seeking-pilot', 'stock':None}[label]
        supplies = {str(team): dict(tactical=tactic, consumable_uses={'berserk': 0}, shell_switches=0)
                    for team,tactic in ((side, actor),(3-side, rival))}
        return (dict(candidate_side=side, winner=finish, candidate_score=score, entry_sha256='synthetic',
                     combat_controller=combat_controller, combat_supplies=supplies,
                     native=dict(finish_reason='synthetic', physics='native', native_ground_steps=42,
                                 seconds=12., ticks=3)),
                dict(obs=obs, mask=mask, alive=alive, actions=np.stack(actions), logp=np.stack(logps),
                     values=np.asarray(values), rewards=np.array([0., 0., terminal], np.float32),
                     done=np.array([False, False, True]), initial_memory=np.zeros((7, 192), np.float32)))

    def start(self, name='a', **kwargs):
        return trainer.train(self.game, self.root / name, maps=['fort', 'rudniki'], seed=1, games_per_update=3,
                             position_path=self.position, capture_route_path=self.routes, epochs=1,
                             snapshot_every=1, progress=None, **kwargs)

    def test_interrupted_collection_matches_uninterrupted_training_and_saved_update(self):
        self.interrupt_after = 1
        with self.assertRaises(KeyboardInterrupt):
            self.start(matches=3)
        out = self.root / 'a'
        self.assertEqual(trainer.read_checkpoint(out)['matches'], 0)
        self.assertEqual(len(list((out / 'batches/00000001').glob('game-*.npz'))), 1)
        self.interrupt_after = None
        a = trainer.train(self.game, out, resume=True, matches=3, workers=2, progress=None)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual({row[-1] for row in self.calls}, {'stock', 'win-seeking', 'neural'})
        b = self.start('b', matches=3)
        for key in ('model', 'optimizer', 'opponents', 'rng', 'matches', 'updates', 'outcomes'):
            self.assertEqual(a[key], b[key], key)
        self.assertNotEqual(a['opponents'][0], a['model'])
        self.assertEqual(len(trainer.load_last_batch(out)), 3)
        replay = trainer.replay_update(out)
        self.assertTrue(replay['matches_committed_policy'])
        self.assertIn(replay['optimizer_sha256'], a['optimizer'])
        self.assertEqual(replay['update_metrics']['team_steps'], 9)

    def test_adaptive_partial_resume_preserves_rng_optimizer_and_checkpoint(self):
        def dispatch(run, tasks, workers, *, room_limit, on_result):
            self.assertEqual(workers, 2)
            self.assertEqual(room_limit(0, workers), 1)
            if len(tasks) == 3:
                on_result(1, run(tasks[1]))
                raise InterruptedError('host paused')
            self.assertEqual(len(tasks), 2)
            for i, task in enumerate(tasks):
                on_result(i, run(task))
        options = dict(matches=3, workers=2, room_limit=lambda active, cap: 1)
        with patch('solbreaker.neural_room_scheduler.adaptive_rooms', side_effect=dispatch):
            with self.assertRaisesRegex(InterruptedError, 'host paused'):
                self.start(**options)
            self.assertEqual(trainer.read_checkpoint(self.root/'a')['updates'], 0)
            adaptive = trainer.train(self.game, self.root/'a', resume=True, progress=None, **options)
        fixed = self.start('fixed', matches=3)
        self.assertEqual(len(self.calls), 6)
        self.assertNotEqual(self.calls[:3], self.calls[3:])
        self.assertCountEqual(self.calls[:3], self.calls[3:])
        for key in ('configuration', 'model', 'optimizer', 'opponents', 'rng', 'outcomes'):
            self.assertEqual(fixed[key], adaptive[key])

    def test_failure_between_update_and_commit_resumes_and_bounds_retention(self):
        out = self.root / 'a'
        original = trainer._save
        def interrupt(path, value):
            if path.name == 'state.json' and value['updates'] == 1:
                raise KeyboardInterrupt
            return original(path, value)
        with patch.object(trainer, '_save', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.start(matches=3)
        self.assertEqual(len(self.calls), 3)
        result = trainer.train(self.game, out, resume=True, matches=4, progress=None)
        self.assertEqual((len(self.calls), result['matches'], result['updates']), (4, 4, 2))
        self.assertFalse(list((out / 'batches/00000001').glob('game-*.npz')))
        self.assertTrue((out / 'batches/00000001/games.json').is_file())
        self.assertEqual(len(trainer.load_last_batch(out)), 1)
        self.assertTrue(trainer.replay_update(out)['matches_committed_policy'])
        same = trainer.train(self.game, out, resume=True, matches=4, progress=None)
        self.assertEqual(result, same)
        self.assertEqual(len(self.calls), 4)

    def test_search_update_is_replayable_and_commit_callback_yields_at_a_boundary(self):
        called = []
        def stop(state):
            called.append(state['updates'])
            return True
        s = self.start(search_curriculum=True, gamma=1., gae_lambda=1., matches=12, on_commit=stop)
        self.assertEqual(called, [1])
        self.assertEqual(s['matches'], 3)
        directory = self.root / 'a'
        metrics = json.loads((directory / s['last_batch'] / 'metrics.json').read_bytes())
        self.assertEqual(len(metrics['update_metrics']['search_rewards']), 3)
        result = trainer.replay_update(directory)
        self.assertEqual(result['policy_sha256'], Path(s['model']).name.split('.')[0])
        self.assertEqual(result['optimizer_sha256'], Path(s['optimizer']).name.split('.')[0])
        with self.assertRaisesRegex(ValueError, 'original training configuration'):
            trainer.train(self.game, directory, resume=True, search_curriculum=False, updates=2)

    def test_existing_output_changed_inputs_and_config_are_rejected(self):
        output = self.root / 'occupied'
        output.mkdir()
        user_file = output / 'notes'
        user_file.write_text('keep')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.start('occupied', matches=1)
        self.assertEqual(user_file.read_text(), 'keep')
        a = self.start(matches=0)
        with self.assertRaisesRegex(ValueError, 'configuration'):
            trainer.train(self.game, self.root / 'a', matches=0, epochs=2, resume=True)
        self.position.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'different frozen opponent'):
            trainer.train(self.game, self.root / 'a', matches=0, position_path=self.position, resume=True)
        self.assertEqual(trainer.read_checkpoint(self.root / 'a'), a)

    def test_legacy_credit_replays_and_resumes_without_rewriting_the_original_config(self):
        state = self.start(matches=3)
        out = self.root / 'a'
        del state['configuration']['gamma'], state['configuration']['gae_lambda']
        trainer._save(out / 'state.json', state)
        replay = trainer.replay_update(out)
        self.assertTrue(replay['matches_committed_policy'])
        self.assertIn(replay['optimizer_sha256'], state['optimizer'])
        self.assertEqual((replay['update_metrics']['gamma'], replay['update_metrics']['gae_lambda']), (.99, .95))
        with self.assertRaisesRegex(ValueError, 'original training configuration'):
            trainer.train(self.game, out, resume=True, matches=6, gamma=1.)
        resumed = trainer.train(self.game, out, resume=True, matches=6, progress=None)
        direct = self.start('direct', matches=6)
        for key in ('model', 'optimizer', 'rng', 'outcomes'):
            self.assertEqual(resumed[key], direct[key])
        self.assertEqual(resumed['configuration'], state['configuration'])

    def test_full_episode_credit_is_frozen_and_replayed_through_real_ppo(self):
        state = self.start(matches=3, gamma=1., gae_lambda=1.)
        out = self.root / 'a'
        for key in ('gamma', 'gae_lambda'):
            self.assertEqual(state['configuration'][key], 1.)
        replay = trainer.replay_update(out)
        self.assertTrue(replay['matches_committed_policy'])
        self.assertIn(replay['optimizer_sha256'], state['optimizer'])
        self.assertEqual((replay['update_metrics']['gamma'], replay['update_metrics']['gae_lambda']), (1., 1.))
        standard = self.start('standard', matches=3)
        self.assertEqual(state['outcomes'], standard['outcomes'])
        self.assertNotEqual(state['model'], standard['model'])
        for opts in ({'gamma': .99}, {'gae_lambda': .95}):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, 'original training configuration'):
                trainer.train(self.game, out, resume=True, matches=3, **opts)
        for opts in ({'gamma': -1}, {'gae_lambda': 1.01}, {'gamma': float('nan')}, {'gae_lambda': True}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                trainer._options(['fort'], opts)

    def test_pending_plan_mismatch_fails_without_running_a_game(self):
        out = self.root / 'a'
        self.interrupt_after = 0
        with self.assertRaises(KeyboardInterrupt):
            self.start(matches=3)
        path = out / 'batches/00000001/plan.json'
        doc = json.loads(path.read_bytes())
        doc['cases'][0]['side'] = 9
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'Pending neural rollout plan'):
            trainer.train(self.game, out, matches=3, resume=True, progress=None)
        self.assertFalse(self.calls)

    def test_combat_default_frozen_resume_sources_and_historical_stock_plans(self):
        run = self.root / 'a'
        state = self.start(matches=3)
        self.assertEqual(state['configuration']['combat_controller'], 'supplies')
        plan = trainer._read(run/'batches/00000001/plan.json')
        self.assertEqual(plan['combat_controller'], 'supplies')
        self.assertEqual(plan['combat_sources_sha256'], state['combat_sources_sha256'])
        with self.assertRaisesRegex(ValueError,'original training configuration'):
            trainer.train(self.game, run, resume=True,matches=3,combat_controller='stock')
        with patch.object(trainer,'_combat_sources',return_value='0'*64):
            with self.assertRaisesRegex(ValueError,'sources differ'):
                trainer.train(self.game, run, resume=True,matches=3)
            self.assertTrue(trainer.replay_update(run)['matches_committed_policy'])
        historical = self.start('historical',matches=0)
        del historical['configuration']['combat_controller'],historical['combat_sources_sha256']
        folder=self.root/'historical'
        trainer._save(folder/'state.json', historical)
        old_plan = trainer._make_plan(historical, 3)
        self.assertNotIn('combat_controller',old_plan)
        self.assertNotIn('combat_sources_sha256',old_plan)
        old_batch=folder/'batches/00000001'
        old_batch.mkdir()
        trainer._save(old_batch/'plan.json',old_plan)
        with self.assertRaisesRegex(ValueError,'original training configuration'):
            trainer.train(self.game,folder,resume=True,matches=3,combat_controller='supplies')
        old=trainer.train(self.game,folder,resume=True,matches=3,combat_controller='stock',progress=None)
        self.assertEqual(old['configuration'],historical['configuration'])
        self.assertEqual(old_plan,trainer._read(old_batch/'plan.json'))
        self.assertTrue(all(r['combat_controller']=='stock' for r in trainer._read(old_batch/'games.json')))
        self.assertTrue(trainer.replay_update(folder)['matches_committed_policy'])

    def test_portable_native_benchmark_keeps_its_stock_workload(self):
        from solbreaker.neural_benchmark import benchmark_native

        run = self.root / 'portable'
        geometry = SimpleNamespace(geometry_path=self.position)
        with patch('solbreaker.map_catalog.load_map_spec', return_value=geometry), \
             patch('solbreaker.dvpl.read', return_value=b'fixture'), \
             patch('solbreaker.neural_benchmark.hardware', return_value={}):
            report = benchmark_native(self.game, run, workers=1, device='cpu',
                                      position=self.position, capture_routes=self.routes)
        self.assertEqual(report['combat_controller'], 'stock')
        self.assertEqual(report['training_matches'], 4)
        rows = [row for path in (run / 'batches').glob('*/games.json') for row in trainer._read(path)]
        self.assertEqual([row['combat_controller'] for row in rows], ['stock'] * 4)

    def test_opponent_snapshots_and_reciprocal_seeds_in_frozen_plan(self):
        state = self.start(matches=0)
        state['opponents'] = ['first', 'older', 'new']
        plan = trainer._make_plan(state, 24)
        self.assertEqual(plan, trainer._make_plan(state, 24))
        pairs = zip(plan['cases'][::2], plan['cases'][1::2])
        for first, second in pairs:
            self.assertEqual((first['map'], first['seed'], first['lineup']), (second['map'], second['seed'], second['lineup']))
            self.assertNotEqual(first['side'], second['side'])
        from collections import Counter
        self.assertEqual(Counter(c['opponent'] for c in plan['cases']), {'stock':8, 'neural':8, 'win-seeking':8})
        self.assertGreater(len({r['opponent_model'] for r in plan['cases'] if r['opponent']=='neural'}), 1)

    def test_stop_finishes_current_update_and_is_ignored_on_future_resume(self):
        root = self.root / 'stop'
        with self.assertRaisesRegex(ValueError, 'No active trainer'):
            trainer.request_stop(root)
        request = {}
        def stop_after_game(text):
            if text.startswith('Game ') and not request:
                request.update(trainer.request_stop(root))
        state = trainer.train(self.game, root, maps=['fort'], games_per_update=2, epochs=1, matches=4,
                              position_path=self.position, capture_route_path=self.routes, progress=stop_after_game)
        self.assertEqual(state['matches'], 2)
        self.assertEqual(request['status'], 'stop requested')
        self.assertFalse((root / trainer._ACTIVE).exists())
        self.assertFalse(list(root.glob('.neural-stop-*')))
        stale = root / ('.neural-stop-' + request['session'])
        stale.touch()
        later = trainer.train(self.game, root, resume=True, matches=4, progress=None)
        self.assertFalse(stale.exists())
        self.assertEqual(later['matches'], 4)
        self.assertEqual(later['timing']['games'], 4)
        self.assertEqual(later['timing']['updates'], 2)
        self.assertGreater(later['timing']['matches_per_hour'], 0.)
        self.assertAlmostEqual(later['timing']['matches_per_hour'], 14400 / later['timing']['wall_seconds'])
        self.assertGreater(later['timing']['learning_wall_seconds'], 0.)
        self.assertGreater(later['timing']['collection_wall_seconds'], 0.)
        self.assertGreaterEqual(later['timing']['simulated_game_seconds'], 48.)

    def test_unmeasured_crash_explicitly_censors_wall_throughput(self):
        root = self.root / 'a'
        self.interrupt_after = 1
        with self.assertRaises(KeyboardInterrupt):
            self.start(matches=3)
        timing = root / 'batches/00000001/timing.json'
        observed = json.loads(timing.read_bytes())
        self.assertFalse(observed['active'])
        self.assertGreater(observed['seconds']['collection'], 0.)
        observed['active'] = True  # Simulate loss of the process before its interruption handler.
        timing.write_text(json.dumps(observed))
        self.interrupt_after = None
        state = trainer.train(self.game, root, resume=True, matches=3, progress=None)
        metrics = json.loads((root / state['last_batch'] / 'metrics.json').read_bytes())
        self.assertEqual(metrics['attempts'], 2)
        self.assertGreater(metrics['collection_wall_seconds'], observed['seconds']['collection'])
        self.assertFalse(metrics['wall_time_complete'])
        self.assertIsNone(metrics['matches_per_hour'])
        self.assertIsNone(state['timing']['matches_per_hour'])
