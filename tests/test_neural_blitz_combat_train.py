from importlib.util import find_spec
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

from solbreaker import neural_blitz_combat_train as trainer


class TrainingStateTests(unittest.TestCase):
    def test_greedy_league_visits_each_family_for_each_map_lineup_on_both_sides(self):
        for size in (1, 3, 4, 6):
            plan = dict(maps=list(range(size)), incumbent_archive='frozen archive')
            for after in range(4):
                grouped = {}
                for n in range(after*size*4, (after+4)*size*4, 2):
                    family = trainer.opponent_family(plan, n, has_peer=True)
                    self.assertEqual(family, trainer.opponent_family(plan, n+1, has_peer=True))
                    k = (plan['maps'][(n//4)%size], n//2 % 2)
                    grouped.setdefault(k, Counter())[family] += 1
                    self.assertEqual(trainer.opponent_family(plan, n, has_peer=False), 'stock')
                    without = trainer.opponent_family(dict(maps=plan['maps']), n, has_peer=True)
                    self.assertEqual(without, 'frozen' if family == 'win-seeking' else family)
                self.assertEqual(len(grouped), size*2)
                for count in grouped.values():
                    self.assertEqual(count, dict(stock=2, frozen=1, **{'win-seeking':1}))

    def _legacy_fixture(self, root):
        import torch
        from solbreaker.neural_blitz_combat_ppo import CombatPolicy, make_optimizer, optimizer_to_bytes

        torch.set_num_threads(1)
        root.mkdir()
        for folder in ('artifacts','updates'):
            (root/folder).mkdir()
        plan = dict(format=trainer.FORMAT, seed=1, maps=['fort'], batch=2, warm_games=0,
                    game='/virtual/game', torch=str(torch.__version__), incumbent_archive=None,
                    sources=dict(trainer._sources(), neural_blitz_combat_train=trainer.LEGACY_TRAINER))
        trainer._save(root/'plan.json', plan)
        state = trainer._prepare(root, plan, 1)
        challenger = CombatPolicy(seed=2)
        model = trainer._store(root, challenger.to_bytes(), 'policy')
        adam = trainer._store(root, optimizer_to_bytes(challenger, make_optimizer(challenger)), 'adam')
        rooms = []
        entry = [dict(team=t, slot=i, tier=10) for t in (1,2) for i in range(7)]
        digest = trainer._hash(json.dumps(entry,sort_keys=True,separators=(',',':')).encode())
        behavior = Path(state['model']).name.split('.')[0]
        for n in range(2):
            c = trainer._case(plan, n, 'training')
            case = dict(map=c['map_key'], lineup=c['lineup'], side=c['side'], seed=c['seed'])
            teams = {str(t): dict(damage=10, initial_health=100) for t in (1,2)}
            rooms.append(dict(**case, case=case, sampled=True, candidate='roster-choice', winner=0, outcome='draw',
                              candidate_side=case['side'], entry=entry, entry_sha256=digest, teams=teams,
                              opponent='stock', opponent_controller='stock', opponent_sha256=None,
                              behavior_sha256=behavior, native=dict(winner=0, teams=teams, ticks=60,
                                                                   native_ground_steps=60, seed=c['seed'])))
        reward = dict(credited_enemy_damage=10, opening_enemy_hp=100, terminal_utility=.05)
        rel = 'updates/000001.json'
        trainer._save(root/rel, dict(first_match=1, last_match=2, rooms=rooms, wins=0, draws=2, losses=0,
                                     metrics=dict(behavior_sha256=behavior, episodes=2, episode_rewards=[reward]*2),
                                     behavior=state['model'], challenger=model, optimizer=adam))
        state.update(model=model, adam=adam, last_report=rel, updates=1, matches=2, wdl=dict(win=0,draw=2,loss=0))
        trainer._save_state(root, state)
        return state

    def test_fork_preserves_immutable_prefix_and_refuses_other_implementation_or_damage(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            src, dest = base/'old', base/'success'
            state = self._legacy_fixture(src)
            original = {p.relative_to(src): p.read_bytes() for p in src.rglob('*') if p.is_file()}
            receipt = trainer.fork_run(src, dest, expect_matches=2)
            self.assertEqual(receipt['matches'], 2)
            for name, digest in receipt['prefix_sha256'].items():
                self.assertEqual((dest/name).read_bytes(), original[Path(name)])
                self.assertEqual(trainer._hash(original[Path(name)]), digest)
            self.assertEqual(trainer._read(dest/'state.json')['model'], state['model'])
            self.assertEqual(trainer._read(dest/'state.json')['adam'], state['adam'])
            self.assertEqual((dest/'pre-rotation-plan.json').read_bytes(), original[Path('plan.json')])
            self.assertEqual(trainer._read(dest/'plan.json')['opponent_schedule'], trainer.SCHEDULE)
            self.assertEqual(original, {p.relative_to(src):p.read_bytes() for p in src.rglob('*') if p.is_file()})
            with self.assertRaisesRegex(ValueError, 'new output'):
                trainer.fork_run(src, dest)
            with self.assertRaisesRegex(ValueError, 'expected committed'):
                trainer.fork_run(src, base/'failed', expect_matches=16)
            for key in ('arena','neural_blitz_combat_train'):
                plan = json.loads(original[Path('plan.json')])
                plan['sources'][key] = '9'*64
                trainer._save(src/'plan.json', plan)
                trainer._save_state(src, dict(state, plan_sha256=trainer._hash((src/'plan.json').read_bytes())))
                with self.assertRaisesRegex(ValueError, 'pinned pre-rotation'):
                    trainer.fork_run(src, base/'failed')
            (src/'plan.json').write_bytes(original[Path('plan.json')])
            trainer._save_state(src, dict(state, matches=34, updates=17))
            with self.assertRaisesRegex(ValueError, 'at most 32'):
                trainer.fork_run(src, base/'failed')
            trainer._save_state(src, state)
            update = trainer._read(src/state['last_report'])
            update['rooms'][0]['opponent_controller'] = 'frozen'
            trainer._save(src/state['last_report'], update)
            with self.assertRaisesRegex(ValueError, 'stock-only prefix'):
                trainer.fork_run(src, base/'failed')
            (src/state['last_report']).write_bytes(original[Path(state['last_report'])])
            (src/state['adam']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'digest changed'):
                trainer.fork_run(src, base/'failed')
            self.assertFalse((base/'failed').exists())

    def test_live_resume_status_and_failure_retain_the_last_committed_boundary(self):
        with TemporaryDirectory() as temp:
            src, dest = Path(temp)/'src', Path(temp)/'dest'
            state = self._legacy_fixture(src)
            trainer.fork_run(src, dest)
            args = SimpleNamespace(command='resume', run=dest, workers=1, matches=4, hours=None)
            def fail(root, plan, old, workers):
                live = trainer._read(root/'state.json')
                self.assertEqual((live['stage'], live['pid'], live['matches']), ('training', os.getpid(), 2))
                self.assertGreater(live['started_at'], 0)
                raise RuntimeError('fixture failure')
            with patch.object(trainer, '_one', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                    trainer.run(args)
            failed = trainer._read(dest/'state.json')
            self.assertEqual((failed['stage'], failed['matches'], failed['model'], failed['adam']),
                             ('failed', 2, state['model'], state['adam']))
            self.assertIsNone(failed['pid'])
            self.assertIn('fixture failure', failed['error'])
            args.matches = 2
            resumed = trainer.run(args)
            self.assertEqual((resumed['stage'], resumed['pid']), ('budget-complete', None))
            self.assertNotIn('error', resumed)

    def test_training_pairs_and_independent_warmup(self):
        plan=dict(seed=12345, maps=['a','b','c'])
        cases=[trainer._case(plan,i,'training') for i in range(16)]
        self.assertEqual([x['side'] for x in cases[:4]],[1,2,1,2])
        self.assertEqual([x['lineup'] for x in cases[:4]],[0,0,1,1])
        self.assertEqual(len({c['seed'] for c in cases}),4)
        for i,c in enumerate(cases):
            warm=trainer._case(plan,i,'teacher')
            self.assertEqual(warm['map_key'],c['map_key'])
            self.assertLess(c['seed'],200_000_000)
            self.assertTrue(210_000_000 <= warm['seed'] < 380_000_000)

    def test_corrupt_checkpoint_is_rejected_and_other_run_protected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'artifacts').mkdir()
            name=trainer._store(root,b'example','policy')
            self.assertEqual(trainer.artifact(root,name),b'example')
            (root/name).write_bytes(b'bad')
            with self.assertRaises(ValueError):
                trainer.artifact(root,name)
            with self.assertRaises(ValueError):
                trainer.artifact(root,'../../state.json')

    def test_fresh_and_resumed_updates_use_the_committed_model(self):
        import numpy as np
        from solbreaker.neural_blitz_combat_ppo import CombatPolicy
        def room(plan, start, count, mode, model, peer, workers):
            net=CombatPolicy.from_bytes(model)
            result=[]
            for i in range(count):
                obs=np.zeros((3,7,26),np.float32)
                obs[...,:3]=1
                obs[...,5:7]=1
                alive=np.ones((3,7),bool)
                mask=np.zeros((3,7,8),bool)
                mask[:,:,:2]=True
                rng=np.random.default_rng(i+start)
                actions,logp,values=zip(*(net.act(x,m,a,rng) for x,m,a in zip(obs,mask,alive,strict=True)),strict=True)
                ep=dict(obs=obs,alive=alive,mask=mask,actions=np.asarray(actions),logp=np.asarray(logp),
                        values=np.asarray(values), done=np.array([False,False,True]),credited_damage=np.array([0,1,2]),
                        enemy_hp_remaining=np.array([10,10,9,7]),winner=1,side=i%2+1,sampled=True)
                result.append((dict(outcome='win' if ep['side']==1 else 'loss'),ep))
            return result
        with TemporaryDirectory() as tmp, patch.object(trainer,'_batch',side_effect=room):
            root=Path(tmp)
            for d in ('artifacts','updates'):
                (root/d).mkdir()
            plan=dict(batch=2,seed=1,warm_games=0)
            trainer._save(root/'plan.json',plan)
            state=trainer._prepare(root,plan,1)
            first=trainer._one(root,plan,state,1)
            second=trainer._one(root,plan,trainer._read(root/'state.json'),1)
            self.assertEqual(second['wdl'],dict(win=2,draw=0,loss=2))
            self.assertEqual(trainer._read(root/second['last_report'])['behavior'],first['model'])
            self.assertNotEqual(second['model'],first['model'])
            self.assertEqual(trainer._one(root,plan,first,1)['model'],second['model'])
