import json
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.bot_macro import PublicMap
from solbreaker.bot_orders import Order
from solbreaker.bot_position_policy import ACTIONS, PERIOD, STATE, WIDTH, PositionOrders, PositionPolicy, choices
from solbreaker.train_bot_position import OutcomeSamples, _observations, imitate, improve, resolve_partitions


class MinimapPolicyTests(unittest.TestCase):
    def setUp(self):
        self.board=PublicMap(np.array((0.,-200.)), np.array(((0.,1.),(1.,0.))),np.array((0.,30.)),
                             np.array(((-200.,-200.),(200.,200.))),400.)
        self.zero=PositionPolicy(np.zeros(WIDTH))

    def test_candidate_generation_has_no_privileged_inputs_and_respects_map(self):
        kinds,points,x=choices(self.board,(199.,20.),(3.,0.),40.,None,None,0,(10.,10.),lambda x,z:0.)
        self.assertNotIn(ACTIONS.index('ally'),kinds)
        self.assertNotIn(ACTIONS.index('group'),kinds)
        self.assertEqual(x.shape,(len(points),WIDTH))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(all(-199.<=p[0]<=199. and -199.<=p[1]<=199. for p in points))
        self.assertEqual(kinds[0],ACTIONS.index('stock'))

    def test_learned_weights_and_format_are_checked(self):
        with TemporaryDirectory() as root:
            path=Path(root)/'model.json'
            self.zero.save(path)
            np.testing.assert_array_equal(self.zero.weights,PositionPolicy.load(path).weights)
            np.testing.assert_array_equal(self.zero.weights,PositionPolicy.from_bytes(path.read_bytes()).weights)
            doc=json.loads(path.read_text());doc['actions']=list(reversed(doc['actions']))
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'Unknown'):
                PositionPolicy.load(path)
        with self.assertRaisesRegex(ValueError,'weights'):
            PositionPolicy([float('nan')]*WIDTH)

    def test_json_weights_must_be_bounded_numbers(self):
        doc = json.loads(self.zero.to_bytes())
        for invalid in ({}, [0.] * (WIDTH-1), ['0'] + [0.] * (WIDTH-1),
                        [True] + [0.] * (WIDTH-1), [10**400] * WIDTH, [float('inf')] * WIDTH):
            with self.subTest(first=str(invalid)[:12]), self.assertRaisesRegex(ValueError, 'weights'):
                PositionPolicy.from_bytes(json.dumps(dict(doc, weights=invalid)).encode())
        integers = PositionPolicy.from_bytes(json.dumps(dict(doc, weights=[1] * WIDTH)).encode())
        np.testing.assert_array_equal(integers.weights, np.ones(WIDTH))

    def test_environment_policy_is_opt_in_and_evaluation_host_can_exclude_ambient_models(self):
        from solbreaker.bot_ai import BotDirector
        with TemporaryDirectory() as root:
            path = Path(root)/'position.json'
            self.zero.save(path)
            flags = {k:'' for k in ('SOLBREAKER_BOT_POLICY', 'SOLBREAKER_BOT_GATE',
                                    'SOLBREAKER_TARGET_POLICY', 'SOLBREAKER_OPENING_POLICY')}
            flags['SOLBREAKER_POSITION_POLICY'] = str(path)
            with patch.dict(os.environ, flags):
                arena = N(training_bots={},vehicles={})
                self.assertIsNotNone(BotDirector(arena).position_orders)
                self.assertIsNone(BotDirector(arena,use_local_policy=False).position_orders)

    @staticmethod
    def bot(eid,team,x,z):
        return N(entity_id=eid,team=team,pose=N(position=(x,0.,z)),death_at=0.,alive=True,account_id=None)

    def test_active_route_is_resampled_and_urgent_stock_orders_keep_priority(self):
        b=self.bot(200,1,0.,0.); ally=self.bot(201,1,15.,25.); hidden=self.bot(202,2,19.,20.)
        flag=N(position=(0.,0.,30.),contains=lambda p:True)
        terrain=N(height=lambda x,z:0.)
        arena=N(started=10.,battle_mode='encounter',base_capture=N(point=flag),terrain=terrain,
                vehicles={v.entity_id:v for v in (b,ally,hidden)})
        class Nav:
            def nearest(self,xyz,**kwargs): return xyz
            def point(self,node): return node
        director=N(arena=arena,navigation=Nav(),patrol_goal=lambda b,ai:(0.,0.,70.))
        weights=np.zeros(WIDTH);weights[ACTIONS.index('ally')*(1+len(STATE))]=3.
        runtime=PositionOrders(director,PositionPolicy(weights),(1,),(200,))
        runtime.boards[1]=self.board; ai=N(route_bad_cells={})
        command=runtime.order(b,ai,12.,None)
        self.assertEqual(command.goal,(15.,0.,25.))
        ally.pose.position=(22.,0.,32.); hidden.pose.position=(1.,0.,1.)
        self.assertEqual(runtime.order(b,ai,12.+PERIOD/2,None),command)
        self.assertEqual(runtime.order(b,ai,12.+PERIOD,None).goal,(22.,0.,32.))
        for kind in ('defend','investigate','capture'):
            stock=Order(kind,(1.,0.,1.),1.)
            self.assertIs(runtime.order(b,ai,40.,stock),stock)
        self.assertIsNone(runtime.order(ally,ai,40.,None))
        self.assertIsNone(runtime.order(hidden,ai,40.,None))
        self.assertEqual(runtime.stats['decisions'],2)

    def test_unreachable_model_preference_keeps_the_original_stock_order(self):
        b=self.bot(200,1,0.,0.); terrain=N(height=lambda x,z:0.)
        arena=N(started=10.,battle_mode='encounter',base_capture=N(point=N(contains=lambda p:False)),
                terrain=terrain,vehicles={200:b})
        def unreachable(position, *, rings, blocked, entity):
            self.assertEqual(entity, b.entity_id)
            return None

        director=N(arena=arena,navigation=N(nearest=unreachable),patrol_goal=lambda b,ai:(0.,0.,30.))
        runtime=PositionOrders(director,self.zero,(1,))
        runtime.boards[1]=self.board;stock=Order('regroup',(30.,0.,30.),3.)
        self.assertIs(runtime.order(b,N(route_bad_cells={}),12.,stock),stock)
        self.assertEqual(runtime.stats['stock'],1)

    def test_two_models_swap_teams_and_keep_individual_decision_counts(self):
        bots = [self.bot(200, 1, 0., 0.), self.bot(201, 2, 0., -10.)]
        arena = N(started=10., battle_mode='encounter', base_capture=N(point=N(contains=lambda p:False)),
                  terrain=N(height=lambda x,z:0.), vehicles={b.entity_id:b for b in bots})
        nav = N(nearest=lambda p,**kwargs:p, point=lambda p:p)
        director = N(arena=arena, navigation=nav)
        flag = np.zeros(WIDTH)
        flag[ACTIONS.index('circle')*(1+len(STATE))] = 2.
        stock = Order('regroup', (40., 0., 40.), 2.)
        for side in (1, 2):
            orders = PositionOrders(director, PositionPolicy(flag), (side,), opponent_policy=self.zero)
            orders.boards.update({1:self.board, 2:self.board})
            for bot in bots:
                chosen = orders.order(bot, N(route_bad_cells={}), 12., stock)
                if bot.team == side:
                    self.assertEqual(chosen.goal, (0., 0., 30.))
                else:
                    self.assertIs(chosen, stock)
            self.assertEqual(orders.stats, dict(decisions=1, circle=1))
            self.assertEqual(orders.opponent_stats, dict(decisions=1, stock=1))
        with self.assertRaisesRegex(ValueError, 'one primary team'):
            PositionOrders(director, self.zero, (1, 2), opponent_policy=self.zero)
        for side in (1, 2):
            orders = PositionOrders(director, None, (side,), opponent_policy=PositionPolicy(flag))
            orders.boards.update({1:self.board, 2:self.board})
            for bot in bots:
                order = orders.order(bot, N(route_bad_cells={}), 12., stock)
                self.assertEqual(order is stock, bot.team == side)
            self.assertFalse(orders.stats)
            self.assertEqual(orders.opponent_stats, dict(decisions=1, circle=1))

    def test_cli_reads_the_recovered_snapshot_and_publishes_matching_hashes(self):
        from solbreaker.train_bot_position import main
        with TemporaryDirectory() as root:
            directory = Path(root)
            frozen = [directory/f'snapshot-{i}' for i in range(3)]
            for path, doc in zip(frozen, ({'schema':1}, {'schema':1}, {'schema':1,'split':{'train':[]}})):
                path.write_text(json.dumps(doc))
            @contextmanager
            def recovered(inputs):
                self.assertEqual(len(inputs),3)
                yield frozen
            output = directory / 'output'
            with patch('solbreaker.bot_training_output.stable_training_sources',side_effect=recovered), patch(
                    'solbreaker.resource_source.resolve_resource_root',return_value=directory), patch(
                    'solbreaker.train_bot_position.train',return_value=(self.zero, {'selected_index':0})):
                rc=main(['--game',root,'--trajectories',str(directory/'interrupted-a'),
                         '--team-activity',str(directory/'interrupted-b'),'--report',str(directory/'interrupted-c'),
                         '--output-dir',str(output)])
            self.assertEqual(rc,0)
            model=(output/'position-policy.json').read_bytes()
            report=json.loads((output/'position-training.json').read_bytes())
            self.assertEqual(report['model_sha256'],hashlib.sha256(model).hexdigest())
            self.assertEqual(report['input_sha256']['split_report'],hashlib.sha256(frozen[2].read_bytes()).hexdigest())

    def test_imitation_present_is_a_real_packet_and_uses_its_own_past_only(self):
        times = np.arange(0., 45., .7)
        segment = [[float(t), float(2*t), float(t*t/10.)] for t in times]
        near = [[float(i), 0., None, None, 0] for i in range(len(times))]
        record = {'segments':[segment], 'context':[near], 'shots':[], 'evidence':{'period_start':0.}}
        calls = []
        def capture(board, pos, velocity, elapsed, ally, group, count, stock, height):
            calls.append((pos.copy(), velocity.copy(), elapsed, ally))
            return choices(board,pos,velocity,elapsed,ally,group,count,stock,height)
        with patch('solbreaker.train_bot_position.choices', side_effect=capture):
            self.assertTrue(list(_observations(record,self.board,N(height=lambda x,z:0.))))
        for pos, velocity, now, ally in calls:
            index = np.flatnonzero(times == now).item()
            past = np.asarray(segment[:index+1])
            np.testing.assert_array_equal(pos, past[-1,1:])
            expected = np.array([np.interp(now-PERIOD, past[:,0], axis) for axis in past[:,1:].T])
            np.testing.assert_allclose(velocity,(pos-expected)/PERIOD)
            self.assertEqual(ally,(float(index),0.))

    def test_imitation_rejects_ambiguous_match_identity_before_loading_game_data(self):
        split = {'train':['a'], 'tune':['b'], 'test':['c']}
        owner = {'id':'a'}
        ally = {'id':'a', 'allies':[]}
        for owners, allies, part in (([owner,owner],[ally],split), ([owner],[ally,ally],split),
                                     ([owner],[ally],{**split,'test':['b']})):
            with self.assertRaisesRegex(ValueError,'identifiers'):
                imitate(None,{'matches':owners},{'matches':allies},part)

    def test_partition_defaults_and_deterministic_replacement_for_user_maps(self):
        from solbreaker.train_bot_position import DEVELOPMENT_MAPS, VALIDATION_MAPS
        available = (*DEVELOPMENT_MAPS, *VALIDATION_MAPS, 'extra', 'extra_other', 'italy_evening',
                     'amigosville', 'amigosville_fog')
        family = {'italy_evening':'italy', 'amigosville_fog':'amigosville'}
        def fake(_game, key):
            return N(capture_point=object(), team_spawns=([1]*7,[2]*7), geometry_path=Path(family.get(key,key)))
        with patch('solbreaker.train_bot_position.training_map_catalog',
                   return_value=dict(enumerate(available))), patch(
                   'solbreaker.train_bot_position.load_map_spec',side_effect=fake):
            self.assertEqual(resolve_partitions(None,['unrelated']), (DEVELOPMENT_MAPS,VALIDATION_MAPS))
            dev, test = resolve_partitions(None,['canal'])
            self.assertEqual(dev,('amigosville','himmelsdorf','italy'))
            self.assertEqual(test,VALIDATION_MAPS)
            self.assertEqual(resolve_partitions(None,[],('canal',),('extra',)),(('canal',),('extra',)))
            with self.assertRaisesRegex(ValueError,'disjoint'):
                resolve_partitions(None,['canal'],('canal',),None)
            with self.assertRaisesRegex(ValueError,'disjoint'):
                resolve_partitions(None,['italy'],('italy_evening',),('extra',))
            with self.assertRaisesRegex(ValueError,'disjoint'):
                resolve_partitions(None,[],('amigosville',),('amigosville_fog',))
            dev, test = resolve_partitions(None,['italy_evening','amigosville_fog'])
            self.assertNotIn('italy',dev)
            self.assertNotIn('amigosville',dev)
            self.assertEqual(test,VALIDATION_MAPS)

    def test_trainer_selects_only_development_scores_and_fingerprints_each_candidate(self):
        from solbreaker.train_bot_position import train
        calls=[]
        def synthetic_games(game,policy,maps,seeds,epsilon,workers):
            calls.append((tuple(maps),epsilon))
            alternatives=[]
            for side in (1,2):
                scores=dict(shots=1,hits=1,damage=10,health=100,initial_health=100,survivors=1,
                            kills=0,base_peak=0.,base_occupied_seconds=0.)
                winner=side if policy.weights[0]==1. else 0
                alternatives.append(dict(map=maps[0],seed=seeds[0],learned_team=side,winner=winner,
                                         finish_reason='timeout',seconds=30.,step_wall_seconds=1.,
                                         teams={'1':scores,'2':scores}))
            return [(alternatives,np.eye(WIDTH),np.ones(WIDTH),2)]
        policies=[PositionPolicy(np.full(WIDTH,i)) for i in (1.,2.)]
        with patch('solbreaker.train_bot_position.imitate', return_value=(self.zero,{'maps':['train']})), patch(
                'solbreaker.train_bot_position.resolve_partitions',return_value=(('dev',),('final',))), patch(
                'solbreaker.train_bot_position.games',side_effect=synthetic_games), patch(
                'solbreaker.train_bot_position.improve',side_effect=[(p,2) for p in policies]):
            p,report=train(Path('.'),{}, {}, {})
        self.assertEqual(report['selected_index'],1)
        self.assertEqual(report['model_sha256'],hashlib.sha256(p.to_bytes()).hexdigest())
        self.assertEqual(report['development'][1]['model_sha256'],report['model_sha256'])
        self.assertTrue(all('final' not in maps for maps,_ in calls))

    def test_simulator_update_uses_observed_rewards_and_exploration_is_independent(self):
        x=np.eye(WIDTH)
        n=100; y=np.zeros(WIDTH);y[2]=24.
        model,count=improve(self.zero,[([],x,y,n)])
        self.assertGreater(model.weights[2],1.)
        self.assertEqual(np.count_nonzero(model.weights),1)
        self.assertEqual(count,n)
        a=OutcomeSamples(44,.5); b=OutcomeSamples(44,.5)
        np.testing.assert_array_equal(a.rng.random(8),b.rng.random(8))


if __name__=='__main__':
    unittest.main()
