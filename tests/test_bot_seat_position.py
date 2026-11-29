from hashlib import sha256
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from solbreaker.bot_position_policy import ACTIONS, GEOMETRY, STATE, WIDTH, PositionPolicy
from solbreaker.train_bot_seat_position import (BASIS, CONFIRM_SEEDS, FIT_SEEDS, TUNE_SEEDS, SeatReturns,
                                               _room, compare, confirmation_report, fit, main, model_origins,
                                               provenance, read_training_cases, train, transfer,
                                               score, symmetric_prior, validate_run)


class SeatPositionTests(unittest.TestCase):
    def test_action_families_share_corrections_and_the_prior_is_mirror_symmetric(self):
        source = PositionPolicy(np.arange(WIDTH, dtype=float)/100)
        prior = symmetric_prior(source)
        projected = prior.weights + BASIS@np.linspace(-1, 1, BASIS.shape[1])
        n = 1+len(STATE)
        for i in range(n):
            left, right = ACTIONS.index('lane_left')*n+i, ACTIONS.index('lane_right')*n+i
            self.assertEqual(projected[left], projected[right])
        self.assertEqual(projected[WIDTH-len(GEOMETRY)+GEOMETRY.index('lane_change')], 0.)
        self.assertNotEqual(source.weights.tolist(), prior.weights.tolist())
        np.testing.assert_array_equal(symmetric_prior(prior).weights, prior.weights)

    def test_only_training_streams_reach_the_scorecard_reader(self):
        with TemporaryDirectory() as td:
            good, reserved = (Path(td)/name for name in ('fit.zip','reserved.zip'))
            bodies = (b'train bytes', b'query only for its group digest')
            for path, body in zip((good, reserved), bodies, strict=True):
                with zipfile.ZipFile(path, 'w') as archive:
                    archive.writestr('data.wotreplay', body)
            selected, held = [sha256(b).hexdigest() for b in bodies]
            split = dict(train=[selected], tune=[], test=[held])
            with patch('solbreaker.train_bot_seat_position._prepare', return_value=[]) as prepare:
                read_training_cases([reserved, good], split)
                prepare.assert_called_once_with([good], dict(train=[selected], tune=[], test=[]),
                                                'recorded','recorded')
            with self.assertRaisesRegex(ValueError,'disjoint'):
                read_training_cases([], dict(split, tune=[held]))

    def test_ranker_samples_only_one_seat_and_pair_baseline_changes_credit(self):
        sampler = SeatReturns(122)
        bot = N(damage=100, max_health=1000, health=1000, assisted_damage=0)
        rows = np.eye(WIDTH)[:3]
        arena = N(started=10.)
        sampler.choose(arena, bot, 22., rows, np.zeros(3))
        with self.assertRaisesRegex(ValueError, 'second actor'):
            sampler.choose(arena, N(), 23., rows, np.zeros(3))
        baseline = dict(result=.5, survived=1, damage_per_hp=.5)
        bot.damage += 400
        first_x, first_y = sampler.training_values(dict(seconds=28., result=1), baseline)
        second_x, second_y = sampler.training_values(dict(seconds=28., result=1),
                                                     dict(baseline, damage_per_hp=.8))
        np.testing.assert_equal(first_x,second_x)
        self.assertLess(second_y[0],first_y[0])
        self.assertEqual(first_x.shape,(1,BASIS.shape[1]))

    def test_one_hundred_duplicate_ticks_do_not_outweigh_a_second_room(self):
        prior = PositionPolicy(np.zeros(WIDTH))
        x = np.ones((1,BASIS.shape[1]))*.1
        training = [(x, np.ones(1)), (x, -np.ones(1))]
        repeated = [(np.repeat(x,100,axis=0), np.ones(100)), training[1]]
        a, _ = fit(prior,prior,training)
        b, _ = fit(prior,prior,repeated)
        np.testing.assert_allclose(a.weights,b.weights,atol=1e-12)
        with self.assertRaisesRegex(ValueError,'No recorder'):
            fit(prior,prior,[])

    def test_scorecard_and_paired_sign_flip_use_independent_map_clusters(self):
        tank = dict(max_health=1000, damage=400, survived=True, shots=4, direct_hits=2)
        match = dict(winner=0, slots={'1':[tank, dict(tank, damage=600)]}, position_policy={},
                     native_ground_steps=12, seconds=120., simulation_speed=4.)
        base = score(match,1,0)
        self.assertEqual(base['damage_share'],.4)
        self.assertEqual(base['damage_rank'],2)
        rows = [dict(map=k, scores={'stock':base, 'trial':dict(base, damage_per_hp=.5)})
                for k in ('one','one','two')]
        result = compare(rows,'trial')
        self.assertEqual(result['maps'],2)
        self.assertEqual(result['p_one_sided'],.25)
        self.assertAlmostEqual(result['paired_mean']['damage_per_hp'],.1)
        aliases = [dict(row, map_family='same-geometry') for row in rows]
        grouped = compare(aliases,'trial')
        self.assertEqual(grouped['maps'], 1)
        self.assertEqual(grouped['clustering'], 'physical_game_geometry')
        self.assertEqual(grouped['p_one_sided'], .5)

    def test_room_applies_the_hard_recorder_preset_in_both_arms(self):
        from unittest.mock import Mock
        def run(game, resources, seed, minutes, **kw):
            controls = {i:Mock() for i in (10, 20, 21)}
            arena = N(spawn_slots={10:(1,0),20:(2,0),21:(2,1)}, training_bots=controls)
            director = N(arena=arena, position_orders=N(training=None), set_position_policy=Mock())
            kw['configure'](director, kw['learned_team'])
            controls[21].set_difficulty.assert_called_once_with('hard')
            controls[10].set_difficulty.assert_not_called()
            controls[20].set_difficulty.assert_not_called()
            applied.append(director.set_position_policy.call_args)
            tank = dict(max_health=1000, damage=200, survived=True, shots=2, direct_hits=1)
            return dict(winner=2, slots={'2':[tank,tank]}, position_policy={},native_ground_steps=1,
                        seconds=100., simulation_speed=6.)

        @contextmanager
        def matched(game, reference, loadouts, spawns):
            self.assertEqual((loadouts,spawns),('recorded','recorded'))
            yield N(spawn_evidence={'2':{'source':'verified_countdown_scene_pads'}},
                    resources=(N(geometry_path=Path('/resources/fort.scg')),)), []

        applied = []
        ref = dict(map='fort',owner_slot=(2,1),countdown={})
        job = (Path('/resources'),'group',ref,17,[('stock',None),('candidate',np.zeros(WIDTH))],None)
        with patch('solbreaker.train_bot_seat_position.matched_resources', matched), patch(
                'solbreaker.train_bot_seat_position.run_match', side_effect=run) as simulate:
            row, values = _room(job)
        self.assertEqual(simulate.call_count,2)
        self.assertEqual(simulate.call_args_list[0].args[2], simulate.call_args_list[1].args[2])
        self.assertIsNone(applied[0])
        self.assertEqual(applied[1].kwargs['entities'], {21})
        self.assertEqual(applied[1].args[1], (2,))
        self.assertEqual(row['friendly_spawns'], 'verified_countdown_scene_pads')
        self.assertIsNone(values)

    def test_transfer_binds_rosters_loadouts_and_actual_fit_and_tuning_receipts(self):
        cases = [('a', dict(map='fort',teams={1:[1],2:[2]},equipment={'part':b'\0'}))]
        raw = b'weights'
        hashes = {'imitation':'a', 'first_model':'b', 'split_report':'c'}
        with TemporaryDirectory() as td:
            out = Path(td)
            def save(name, obj):
                (out/(name+'.json')).write_text(json.dumps(obj))
            save('provenance', provenance(cases))
            save('protocol', dict(inputs=hashes,fit=FIT_SEEDS,tune=TUNE_SEEDS,confirmation=CONFIRM_SEEDS))
            save('freeze', dict(priors=hashes,model_sha256=sha256(raw).hexdigest()))
            for label, tags in [('fit_1',FIT_SEEDS[0]),('fit_2',FIT_SEEDS[1]),('tuning',TUNE_SEEDS)]:
                save(label+'-rooms',[dict(group='a',map='fort',seed_group=tag) for tag in tags])
            validate_run(out,cases,hashes,raw)
            with self.assertRaisesRegex(ValueError,'rosters'):
                validate_run(out,[('a',dict(cases[0][1],equipment={'part':b'1'}))],hashes,raw)
            save('tuning-rooms',[dict(group='a',map='fort',seed_group=17)])
            with self.assertRaisesRegex(ValueError,'receipts'):
                validate_run(out,cases,hashes,raw)

    def test_public_trajectory_and_team_outputs_reconstruct_prior(self):
        zero = PositionPolicy(np.zeros(WIDTH))
        with TemporaryDirectory() as td:
            out = Path(td)
            for name, obj in [('manifest',['local.zip']),('report', {'split':{'train':['a'],'tune':[],'test':[]}}),
                              ('trajectories',{'matches':[]}),('activity',{'matches':[]})]:
                (out/name).write_text(json.dumps(obj))
            zero.save(out/'first')
            with patch('solbreaker.train_bot_seat_position.resolve_resource_root',return_value=out), patch(
                    'solbreaker.train_bot_seat_position.read_training_cases',return_value=[]), patch(
                    'solbreaker.train_bot_position.imitate',return_value=(zero,{'examples':1})) as im, patch(
                    'solbreaker.train_bot_seat_position.train') as train:
                main(['--game',td,'--inputs',str(out/'manifest'),'--report',str(out/'report'),
                      '--reference',str(out/'first'),'--trajectories',str(out/'trajectories'),
                      '--team-activity',str(out/'activity'),'--output-dir',str(out/'results')])
                im.assert_called_once_with(out, {'matches':[]},{'matches':[]},{'train':['a'],'tune':[],'test':[]})
                self.assertEqual(train.call_args.args[-1]['imitation'],sha256(zero.to_bytes()).hexdigest())

    def test_promotable_initializer_has_zero_incremental_outcome_learning(self):
        prior = PositionPolicy(np.zeros(WIDTH))
        base = dict(damage_per_hp=0.,damage=0,damage_share=0.,damage_rank=7,result=.5,survived=1,shots=2,hits=1)
        trial = dict(base,damage_per_hp=1.,damage=1000)
        rows = [dict(map=str(i), scores={'stock':base,'first_model':base,'candidate':trial}) for i in range(6)]
        freeze = dict(model_sha256=sha256(prior.to_bytes()).hexdigest(),priors={})
        with patch('solbreaker.train_bot_seat_position.batch') as batch:
            result = confirmation_report(None, [], prior, 1, None, freeze, rows, {})
            batch.assert_not_called()
        self.assertTrue(result['recommended'])
        self.assertFalse(result['outcome_learning']['improvement_supported'])
        self.assertEqual(result['outcome_learning']['status'],'identical_to_initialization')

    def test_external_checkpoints_need_matching_training_evidence(self):
        sha = dict(first_model='f',imitation='i',split_report='s')
        self.assertEqual(model_origins(sha,False)['imitation'],'external_checkpoint_unverified')
        self.assertEqual(model_origins(sha,True)['imitation'],'reconstructed_train_only')
        receipt = json.dumps(dict(model_sha256='f',input_sha256={'split_report':'s'},
                                  development=[{'model_sha256':'i'}])).encode()
        self.assertEqual(model_origins(sha,False,receipt)['first_model'],'matched_first_training_report')
        with self.assertRaisesRegex(ValueError,'training report'):
            model_origins(dict(sha,imitation='other'),True,receipt)
        with self.assertRaisesRegex(ValueError,'at least three'):
            transfer(None,[('a',{}),('b',{})],None,1,None,{})

    def test_resume_reuses_completed_fit_and_recomputes_incomplete_phase(self):
        zero=PositionPolicy(np.zeros(WIDTH))
        cases=[(str(i),dict(map=str(i))) for i in range(2)]
        sha={'imitation':'i','first_model':'f','split_report':'s'}
        observed=[]
        first=True
        def simulate(game,cases,tags,arms,explore,workers):
            nonlocal first
            observed.append(tags)
            if tags==FIT_SEEDS[1] and first:
                first=False
                raise RuntimeError('interruption')
            score=dict(damage_per_hp=.5,damage=300,damage_share=.2,damage_rank=2,result=.5,
                       survived=1,shots=2,hits=1)
            rows=[dict(group=g,map=r['map'],seed_group=t,scores={a:score for a,_ in arms})
                  for g,r in cases for t in tags]
            return rows, [(np.ones((2,BASIS.shape[1])),np.zeros(2))]
        with TemporaryDirectory() as directory, patch('solbreaker.train_bot_seat_position.batch',simulate):
            out=Path(directory)
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                train(None,cases,zero,zero,1,out,sha)
            self.assertTrue((out/'fit_1-phase.json').is_file())
            self.assertFalse((out/'fit_2-phase.json').exists())
            (out/'fit_2-rooms.json').write_text('unfinished')
            train(None,cases,zero,zero,1,out,sha,resume=True)
            self.assertEqual(observed.count(FIT_SEEDS[0]),1)
            self.assertEqual(observed.count(FIT_SEEDS[1]),2)
            before=list(observed)
            train(None,cases,zero,zero,1,out,sha,resume=True)
            self.assertEqual(observed,before)
            with self.assertRaisesRegex(ValueError,'input differs'):
                train(None,cases,zero,zero,1,out,dict(sha,first_model='different'),resume=True)
            (out/'fit_1.json').write_text('modified')
            with self.assertRaisesRegex(ValueError,'checkpoint changed'):
                train(None,cases,zero,zero,1,out,sha,resume=True)


if __name__ == '__main__':
    unittest.main()
