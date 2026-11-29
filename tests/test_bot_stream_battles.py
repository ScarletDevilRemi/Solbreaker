"""Independent simulated-room and CLI contract tests with synthetic scorecard-free recordings."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker import bot_stream_battles as battles
from solbreaker.bot_position_policy import PositionPolicy, WIDTH
from solbreaker.bot_stream_reference import stream_reference
from tests.test_bot_stream_reference import VERSION, archive, recording


def _worker_fixture(task):
    label, marker = task
    if label == 'slow':
        time.sleep(.15)
    elif label == 'peer':
        marker.write_text(str(os.getpid()))
        time.sleep(30)
    elif label in ('exception', 'crash'):
        end = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < end:
            time.sleep(.02)
        if not marker.exists():
            raise RuntimeError('Second fixture process did not start')
        if label == 'crash':
            os._exit(7)
        raise ValueError('synthetic worker error')
    return label, os.getpid()


class Controller:
    difficulty = 'normal'

    def set_difficulty(self, value):
        self.difficulty = value


class FixtureArena:
    STEP = 1 / 60

    def __init__(self, reference):
        self.started = False
        self.step_count = 0
        self.spawn_slots, self.vehicles, self.training_bots = {}, {}, {}
        for side, team in reference['teams'].items():
            for slot, cd in enumerate(team):
                eid = cd + 998
                self.spawn_slots[eid] = (side, slot)
                self.training_bots[eid] = Controller()
                self.vehicles[eid] = SimpleNamespace(
                    team=side, descriptor=cd.to_bytes(2, 'little') + bytes(13), health=100, max_health=100,
                    alive=True, pose=SimpleNamespace(position=(float(slot), 0., float(side))), shell_id=7,
                    ammo_by_shell={7: 9}, definition=SimpleNamespace(nation='example', name='v'+str(cd)))

    def step(self, now):
        self.step_count = round(now / self.STEP)


def fake_room(game, resources, seed, minutes, **options):
    arena = FixtureArena(resources.reference)
    director = SimpleNamespace(arena=arena, position_orders=None)

    def attach(policy, teams, *, entities):
        director.position_orders = SimpleNamespace(policy=policy, teams=frozenset(teams),
                                                   entities=frozenset(entities), opponent_policy=None)
    director.set_position_policy = attach
    options['configure'](director, options['learned_team'])
    arena.started = True
    arena.step(1 / 60)
    arena.step(1.)
    rows = {}
    for tm in (1, 2):
        rows[str(tm)] = [dict(nation='example', vehicle='v'+str(cd), max_health=100, survived=True,
                             damage=cd, shots=slot, direct_hits=2, hits=1, piercings=1, kills=0, distance_m=2.3)
                        for slot, cd in enumerate(resources.reference['teams'][tm])]
    return dict(winner=options['learned_team'] if director.position_orders else 0, slots=rows, policy={},
                target_policy={}, opening_policy={}, position_policy={'decisions': 2} if director.position_orders else {},
                seconds=1., ticks=60, native_ground_steps=840, setup_wall_seconds=.02, step_wall_seconds=.01,
                simulation_speed=100., finish_reason='elimination', physics='native')


def fake_resources(game, ref, loadouts, spawns):
    if (loadouts, spawns) != ('recorded', 'recorded'):
        raise AssertionError('Expected both source loadouts and countdown evidence')
    details = [dict(team=t, slot=i, modules='stock_unverified', recorder=[t,i]==ref['owner_slot'])
               for t in (1, 2) for i in range(7)]
    pads = {str(t): dict(source='verified_countdown_scene_pads') for t in (1, 2)}
    return nullcontext((SimpleNamespace(resources=[SimpleNamespace(map_id=4)], reference=ref, spawn_evidence=pads), details))


class StreamBattleTests(unittest.TestCase):
    def test_real_semaphore_free_workers_preserve_order_and_reap_peers_after_failure(self):
        with TemporaryDirectory() as td:
            marker = Path(td) / 'started'
            rows = battles._isolated_map(_worker_fixture, [('slow', marker), ('fast', marker)], 2)
            self.assertEqual([label for label, _ in rows], ['slow', 'fast'])
            self.assertEqual(len({pid for _, pid in rows} | {os.getpid()}), 3)
            existing = {p.pid for p in multiprocessing.active_children()}
            for mode, message in [('exception', 'synthetic worker error'), ('crash', 'exit code 7')]:
                with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, message):
                    battles._isolated_map(_worker_fixture, [(mode, marker), ('peer', marker)], 2)
                self.assertTrue(marker.is_file())
                self.assertEqual({p.pid for p in multiprocessing.active_children()}, existing)
                marker.unlink()

    def test_controls_on_correct_seat_and_seed_with_full_scorecard_joins(self):
        meta, data = recording(owner=113)
        _, record, reference, observed = stream_reference(meta, data)
        model = PositionPolicy([0.] * WIDTH)
        group = record['id']
        with (patch.object(battles, 'run_match', side_effect=fake_room) as run,
              patch.object(battles, 'matched_resources', side_effect=fake_resources)):
            row = battles._pair((group,4,reference,observed,{0:(6.,2.),1:(8.,2.)}),
                                game='synthetic', model=model, seed_tag=95021)
        self.assertEqual(len(run.call_args_list),2)
        for call in run.call_args_list:
            self.assertEqual(call.args[2:],(int.from_bytes(sha256(f'95021/{group}'.encode()).digest()[:4],'big'),7))
            self.assertEqual((call.kwargs['learned_team'],call.kwargs['learned_slot'],call.kwargs['difficulty']),(2,6,'normal'))
            self.assertFalse(call.kwargs['validate_mirror'])
        self.assertEqual(row['live_route_seconds'],2)
        self.assertEqual(row['learned']['route_error_m'],1.)
        self.assertEqual(row['stock']['damage'],1113)
        self.assertEqual((row['stock']['draw'],row['learned']['won']),(True,True))
        self.assertEqual(row['stock']['position_activity'],{})
        self.assertEqual(row['learned']['position_activity'],{'decisions':2})
        self.assertEqual([(r['team'],r['slot'])for r in row['verified_seats']if r['difficulty']=='hard'],[(2,6)])
        self.assertEqual(len(row['verified_seats']),14)

    def test_wdl_coverage_equal_game_summary_and_route_lifetimes(self):
        t=battles._recorded_route(dict(evidence=dict(period_start=10.25,period_end=17.25),
            segments=[[[10.5,2.,4.],[12.5,6.,8.]], [[14.25,11.,12.],[15.25,12.,13.]]]))
        self.assertEqual(t,{1:(3.5,5.5),2:(5.5,7.5),4:(11.,12.),5:(12.,13.)})
        source=dict(visible_damage=0,confirmed_shots=1,outcome=None)
        sample=dict(won=False,draw=True,shots=3,damage=40,native_ground_steps=100,seconds=3.,
                    step_wall_seconds=1.,route_error_m=15.,position_activity={})
        one=dict(recorded=source,stock=sample,learned=sample,live_route_seconds=1)
        two=deepcopy(one)
        two.update(recorded=dict(visible_damage=100,confirmed_shots=4,outcome=dict(won=False,draw=False)),
                   live_route_seconds=100)
        for arm in battles.ARMS:
            two[arm]=dict(sample, damage=80,shots=7,route_error_m=5.,draw=False,won=True)
        info=battles.summarize([one,two])
        self.assertEqual((info['native_rooms'],info['recorded']['unknown'],info['recorded']['losses']),(4,1,1))
        self.assertEqual((info['learned']['damage_mae_vs_visible'],info['learned']['shots_mae_vs_confirmed']),(30.,2.5))
        self.assertEqual((info['stock']['mean_route_error_m'],info['stock']['wins'],info['stock']['draws']),(10.,1,1))
        two['stock']['route_error_m']=None
        self.assertEqual(battles.summarize([one,two])['stock']['route_games'],1)

    def test_room_rejects_substituted_team_vehicle_or_scorecard_and_unverified_pads(self):
        meta, body = recording()
        _, rec, ref, obs = stream_reference(meta,body)
        model=PositionPolicy([0.]*WIDTH)
        task=(rec['id'],4,ref,obs,{1:(2.,3.)})
        def mismatched(*args, **kw):
            result=fake_room(*args,**kw)
            result['slots']['2'][3]['vehicle']='wrong'
            return result
        with (patch.object(battles,'matched_resources',side_effect=fake_resources),
              patch.object(battles,'run_match',side_effect=mismatched),
              self.assertRaisesRegex(RuntimeError,'scorecard')):
            battles._pair(task,game='example',model=model,seed_tag=2)
        resources,details=fake_resources('example',ref,'recorded','recorded').enter_result
        resources.spawn_evidence['1']['source']='standard_incomplete_countdown'
        with (patch.object(battles,'matched_resources',return_value=nullcontext((resources,details))),
              patch.object(battles,'run_match',side_effect=fake_room)):
            self.assertIsNone(battles._pair(task,game='example',model=model,seed_tag=2)['stock']['route_error_m'])
            with self.assertRaisesRegex(ValueError,'map identity'):
                battles._pair((rec['id'],55,ref,obs,{}),game='example',model=model,seed_tag=2)
        arena=FixtureArena(ref)
        eid=next(iter(arena.spawn_slots));arena.training_bots[eid].set_difficulty('hard')
        arena.vehicles[eid].descriptor=b'bad'
        with self.assertRaisesRegex(RuntimeError,'differs from the matched seat'):
            battles._entry(SimpleNamespace(arena=arena),ref['teams'],eid)

    def test_cli_binds_receipt_and_all_sources_before_jobs_and_preserves_unknown_recorded_outcomes(self):
        with TemporaryDirectory() as td:
            base=Path(td)
            original=archive(base/'private-original',recording(arena=20,version=VERSION))
            target=archive(base/'private-source',recording(arena=21))
            other=archive(base/'private-other',recording(arena=22))
            src,ind=base/'original.json',base/'cases.json'
            src.write_text(json.dumps([original.name]))
            ind.write_text(json.dumps([other.name,target.name]))
            split=base/'split.json';model=base/'policy.json';receipt=base/'receipt.json';out=base/'out'/'report.json'
            model.write_bytes(PositionPolicy([0.]*WIDTH).to_bytes())
            split.write_text(json.dumps(dict(split=dict(train=[sha256(recording(arena=20,version=VERSION)[1]).hexdigest()],tune=[],test=[]))))
            def write_receipt():
                receipt.write_text(json.dumps(dict(model_sha256=sha256(model.read_bytes()).hexdigest(),
                    input_sha256=dict(split_report=sha256(split.read_bytes()).hexdigest()))))
            write_receipt()
            args=['--game',str(base),'--inputs',str(src),'--report',str(split),'--independent-inputs',str(ind),
                  '--position-policy',str(model),'--position-report',str(receipt),'--seed','23','--jobs','2','--output']
            link=base/'source-alias';link.hardlink_to(target)
            with (patch.object(battles,'matched_resources',side_effect=fake_resources),
                  patch.object(battles,'run_match',side_effect=fake_room) as run,
                  patch.object(battles,'resolve_resource_root',return_value=base),
                  patch.object(battles,'_isolated_map',side_effect=lambda run, cases, jobs:list(map(run, cases))) as pool,
                  redirect_stderr(StringIO()),redirect_stdout(StringIO())):
                for alias in (src,ind,split,model,receipt,original,target,other,link):
                    with self.subTest(alias=alias.name),self.assertRaises(SystemExit):
                        battles.main([*args,str(alias)])
                model.write_bytes(model.read_bytes()+b' ')
                with self.assertRaises(SystemExit):
                    battles.main([*args,str(out)])
                pool.assert_not_called()
                run.assert_not_called()
                write_receipt()
                self.assertEqual(battles.main([*args,str(out)]),0)
                self.assertEqual(run.call_count,4)
                pool.assert_called_once()
                self.assertEqual(pool.call_args.args[2], 2)
                document=json.loads(out.read_bytes())
                self.assertEqual(document['summary']['recorded']['unknown'],2)
                self.assertEqual(document['summary']['stock']['draws'],2)
                self.assertEqual(document['position_model_sha256'],sha256(model.read_bytes()).hexdigest())
                self.assertEqual(document['seed'],23)
                for identity in ('SyntheticMember','70100',str(base),'private-source',original.name,
                                 sha256(recording(arena=20,version=VERSION)[1]).hexdigest()):
                    self.assertNotIn(identity,out.read_text())
                ind.write_text(json.dumps([target.name,target.name]))
                with self.assertRaises(SystemExit):
                    battles.main([*args,str(out)])
                self.assertEqual(json.loads(out.read_bytes()),document)
                self.assertEqual(run.call_count,4)
