"""Training action modes for frozen neural league opponents."""
import argparse
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker import neural_training as training
from solbreaker.neural_cli import register


class OpponentConfigTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('torch'), 'optional neural training dependencies')
    def test_combat_controller_cli_dispatches_explicit_and_inherited_settings(self):
        from solbreaker.neural_cli import dispatch
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        state = dict(configuration={'combat_controller': 'stock'}, matches=0, updates=0,
                     model='snapshot', outcomes={}, last_batch=None)
        for op in ('train', 'resume', 'evaluate'):
            for extra, expected in (([], None), (['--combat-controller', 'stock'], 'stock'),
                                    (['--combat-controller', 'supplies'], 'supplies')):
                with self.subTest(operation=op, mode=expected):
                    args = ['neural', op, '--game', 'game', '--run', 'run']
                    if op == 'evaluate':
                        args += ['--output', 'evaluation']
                    target = ('solbreaker.neural_evaluation.evaluate' if op == 'evaluate'
                              else 'solbreaker.neural_training.train')
                    with patch('solbreaker.resource_source.resolve_resource_root', return_value=Path('game')), \
                         patch(target, return_value=state) as call:
                        dispatch(parser.parse_args(args + extra))
                    self.assertEqual(call.call_args.kwargs['combat_controller'], expected)

    def test_mode_is_a_new_run_setting_and_preserves_pending_legacy_plans(self):
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        args = parser.parse_args(['neural', 'train', '--game', 'game', '--run', 'run',
                                  '--frozen-neural-opponent', 'greedy', '--learning-rate', '.001'])
        self.assertEqual(args.frozen_neural_opponent, 'greedy')
        self.assertEqual(args.learning_rate, .001)
        resume = parser.parse_args(['neural', 'resume', '--game', 'game', '--run', 'run'])
        self.assertFalse(hasattr(resume, 'frozen_neural_opponent'))

        cfg = training._options(['fort'], {})
        self.assertEqual(cfg['frozen_neural_opponent'], 'sample')
        legacy = dict(cfg)
        del legacy['frozen_neural_opponent']
        self.assertEqual(training._options(None, {}, legacy), cfg)
        with self.assertRaisesRegex(ValueError, 'original training configuration'):
            training._options(None, {'frozen_neural_opponent':'greedy'}, legacy)
        with self.assertRaisesRegex(ValueError, 'sample or greedy'):
            training._options(['fort'], {'frozen_neural_opponent':'other'})

        state = dict(updates=1, matches=3, opponents=['snapshot-A','snapshot-B'], model='learner',
                     combat_sources_sha256=training._combat_sources(),
                     position='p', capture_routes='r', optimizer='adam', rng=np.random.default_rng(5).bit_generator.state)
        historic = training._make_plan(dict(state,configuration=legacy), 9)
        self.assertTrue(all('frozen_neural_opponent' not in c for c in historic['cases']))
        for mode in ('sample','greedy'):
            modern = training._make_plan(dict(state,configuration=dict(cfg,frozen_neural_opponent=mode)), 9)
            self.assertEqual(historic['rng_for_update'], modern['rng_for_update'])
            for old, new in zip(historic['cases'], modern['cases']):
                if old['opponent']=='neural':
                    self.assertEqual(new,dict(old,frozen_neural_opponent=mode))
                else:
                    self.assertEqual(new,old)


@unittest.skipUnless(find_spec('torch'), 'Install neural training dependencies')
class OpponentActionTests(unittest.TestCase):
    def test_collector_uses_frozen_weights_and_keeps_stochastic_learner_log_probabilities(self):
        import torch
        from solbreaker.neural_ppo import NeuralPolicy
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,previous_threads)
        torch.set_num_threads(1)
        learner = NeuralPolicy(11)
        frozen = NeuralPolicy(29)
        with torch.no_grad():
            learner.actor.action_prior.bias[2] += .6
            frozen.actor.action_prior.bias[6] += .8
        obs = np.zeros((7,130),np.float32)
        mask = np.ones((7,9),bool)
        alive = np.ones(7,bool)
        obs[:,0] = alive
        mask[1,6] = False
        memory = np.random.default_rng(7).uniform(-.2,.2,(7,192)).astype('f')
        def decisions(model,sampling_seed,greedy):
            return model.act(obs,mask,memory,np.random.default_rng(sampling_seed),deterministic=greedy,alive=alive)
        expected_learner=decisions(learner,91,False)
        self.assertTrue(np.any(expected_learner[0] != decisions(learner,91,True)[0]))
        opponent_results={}
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'artifacts').mkdir()
            active_ref=training._store(root,learner.to_bytes(),'policy.npz')
            frozen_ref=training._store(root,frozen.to_bytes(),'policy.npz')
            for mode in (None,'sample','greedy'):
                with self.subTest(mode=mode):
                    case=dict(index=0,map='fort',seed=13,lineup=0,side=1,opponent='neural',
                              opponent_model=frozen_ref,sample_seed=91)
                    if mode is not None:
                        case['frozen_neural_opponent']=mode
                    plan=dict(model=active_ref,cases=[case])
                    folder=root/str(mode);folder.mkdir()
                    def synthetic(game,map_key,seed,lineup,side,actor,rival,*,sample_seed,decision_seconds,combat_controller):
                        # Both use the same stochastic-dispatch interface as TeamController.
                        a,lp,v,hm=decisions(actor,sample_seed,False)
                        got=decisions(rival,72,False)
                        expected=decisions(frozen,72,mode=='greedy')
                        for x,y in zip(got,expected):
                            np.testing.assert_array_equal(x,y)
                        opponent_results[mode]=got[0].tolist()
                        for x,y in zip((a,lp,v,hm),expected_learner):
                            np.testing.assert_array_equal(x,y)
                        with torch.no_grad():
                            logits,_=learner.actor.sequence(torch.tensor(obs)[None],torch.tensor(mask)[None],
                                                            torch.tensor(memory),torch.tensor(alive)[None])
                            expected_lp=logits[0].log_softmax(-1)[torch.arange(7),torch.tensor(a)]
                        np.testing.assert_allclose(lp,expected_lp.numpy(),atol=1e-6)
                        audit={s:dict(tactical=None,consumable_uses={'berserk':0},shell_switches=0) for s in ('1','2')}
                        return (dict(candidate_side=side,winner=side,candidate_score=1.,entry_sha256='synthetic',
                                     combat_controller=combat_controller,combat_supplies=audit,
                                     native=dict(physics='native',native_ground_steps=1,finish_reason='test',ticks=1,seconds=1)),
                                dict(obs=obs[None],mask=mask[None],alive=alive[None],actions=a[None],
                                     logp=lp[None],values=v[:1],rewards=np.ones(1,np.float32),done=np.ones(1,bool),
                                     initial_memory=memory))
                    with patch('solbreaker.neural_arena.collect_game',side_effect=synthetic):
                        receipt=training._collect((root,'game',folder,plan,case,4.))
                    self.assertEqual(receipt['case'],case)
                    with np.load(training._case_path(folder,0),allow_pickle=False) as pack:
                        np.testing.assert_array_equal(pack['logp'][0],expected_learner[1])
            self.assertEqual(opponent_results[None],opponent_results['sample'])
            self.assertNotEqual(opponent_results['sample'],opponent_results['greedy'])
