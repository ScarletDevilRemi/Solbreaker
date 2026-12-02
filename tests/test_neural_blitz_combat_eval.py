import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from solbreaker import neural_blitz_combat_eval as ev


def receipt(arm, case, winner, finish, *, fingerprint='1'*64, model=None, pin='2'*64):
    team = dict(damage=350, shots=5, hits=3, kills=2, base_peak=2, base_occupied_seconds=3.)
    late = dict(multiple_rows=5, multiple_select=2, multiple_wait=1, multiple_unknown=2)
    row = dict(case=case, arm=arm, protocol_sha256=pin, policy_sha256=model, winner=winner,
               score=.5 if winner==0 else int(winner==case['candidate_side']), finish=finish,
               teams={'1':team, '2':dict(team, damage=215)}, native_steps=71, ticks=10, seconds=315,
               late_priority=dict(distinct_health_rows=4,lowest_visible_chosen=1,
                                  higher_visible_chosen=1,wait=1,unknown=1),
               entry_sha256=fingerprint, late_damage=75, combat_activity={'1':{'late':late},'2':{'late':late}})
    return dict(row, receipt_sha256=ev._digest(row))


class CombatEvaluationTests(unittest.TestCase):
    def test_case_domain_spawns_and_seed_rotation(self):
        a=ev.plan(['fort','rudniki'],718)
        self.assertEqual(a,ev.plan(['fort','rudniki'],718))
        self.assertNotEqual(a,ev.plan(['fort','rudniki'],719))
        self.assertEqual(len(a),8)
        self.assertTrue(all(500_000_000<=r['seed']<900_000_000 for r in a))
        for name in ('fort','rudniki'):
            group=[r for r in a if r['map']==name]
            self.assertEqual({(r['lineup'],r['candidate_side']) for r in group},
                             {(0,1),(0,2),(1,1),(1,2)})
            self.assertEqual(len({r['seed'] for r in group}),1)
        for invalid in ([],['fort','fort'],['/external']):
            with self.assertRaises(ValueError):
                ev.plan(invalid,1)

    def test_native_entry_kits_and_interval_credit(self):
        entries=[dict(team=t,slot=i,tier=10,kit=i,position=[t,0,i],yaw=t)
                 for t in (1,2) for i in range(7)]
        ev.check_entry(entries,ev._digest(entries))
        entries[-1]['kit']='different'
        with self.assertRaisesRegex(ValueError,'same verified'):
            ev.check_entry(entries,ev._digest(entries))
        t=dict(timestamps=[0.,299.,300.,301.],credited_damage=[22,40,13,7])
        self.assertEqual(ev._late_damage(t,82),20)
        with self.assertRaisesRegex(ValueError,'reconcile'):
            ev._late_damage(t,83)
        with self.assertRaisesRegex(ValueError,'reconcile'):
            ev._late_damage(dict(t,timestamps=[0.,299.,298.,301.]),82)

    def test_genuine_wins_captures_opportunities_and_both_sides(self):
        cases=ev.plan(['fort'],17,1)
        arms=('stock','uniform','before','after','scratch')
        rows=[]
        for i,c in enumerate(cases):
            for a in arms:
                if a=='after':
                    winner,reason=c['candidate_side'],('capture' if i==0 else 'elimination')
                elif i==0:
                    winner,reason=0,'timeout'
                else:
                    winner,reason=3-c['candidate_side'],'elimination'
                row=receipt(a,c,winner,reason)
                ev._validate(row,a,c,None,'2'*64)
                rows.append(row)
        r=ev.summarize(rows,cases,arms)
        post=r['arms']['after']
        self.assertEqual((post['wins'],post['capture_wins'],post['elimination_wins'],post['points']),(2,1,1,2.))
        self.assertEqual((post['damage'],post['shots'],post['late_damage']),(565,10,150))
        self.assertEqual(post['late_multiple_choice']['multiple_unknown'],4)
        self.assertEqual(r['paired']['stock']['outcome_transitions'],{'D_to_W':1,'L_to_W':1})
        self.assertIn('scratch',r['paired'])
        self.assertIsNone(r['wn8'])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            ev.summarize(rows[:-1],cases,arms)
        with self.assertRaisesRegex(ValueError,'different vehicles'):
            ev.summarize([*rows[:-1],dict(rows[-1],entry_sha256='a'*64)],cases,arms)
        with self.assertRaisesRegex(ValueError,'integrity'):
            ev._validate(dict(rows[0],score=1),arms[0],cases[0],None,'2'*64)

    def test_late_priority_uses_only_available_ui_slots_and_preserves_stock_unknowns(self):
        data=dict(obs=np.zeros((2,7,26)),mask=np.zeros((2,7,8),bool),alive=np.ones((2,7),bool),
                  actions=np.full((2,7),1),teacher_actions=np.full((2,7),-1),timestamps=np.array([0,300]))
        data['mask'][:,:,:3]=True
        data['obs'][:,:,6]=.9
        data['obs'][:,:,9]=.7
        data['obs'][:,3,6]=.7  # Indistinguishable displayed fractions.
        data['alive'][:,4]=False
        data['mask'][:,5,2]=False  # Only one option.
        data['teacher_actions'][1,:3]=[0,2,1]
        self.assertEqual(ev._late_choices(data,True),dict(distinct_health_rows=4,lowest_visible_chosen=1,
            higher_visible_chosen=1,wait=1,unknown=1))
        self.assertEqual(ev._late_choices(data,False)['higher_visible_chosen'],4)
        data['actions'][1,0]=3  # Invisible slot's health must never contribute.
        with self.assertRaisesRegex(ValueError,'outside'):
            ev._late_choices(data,False)

    def test_saved_receipts_resume_without_replaying_or_trusting_changed_inputs(self):
        from contextlib import ExitStack, nullcontext
        import sys
        from types import SimpleNamespace
        from hashlib import sha256

        fake_policy=SimpleNamespace(from_bytes=lambda raw,device: None)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            before,after=root/'founder',root/'new'
            before.write_bytes(b'A')
            after.write_bytes(b'B')
            out=root/'results'
            stack.enter_context(patch.dict(sys.modules,{'solbreaker.neural_blitz_combat_ppo':
                SimpleNamespace(CombatPolicy=fake_policy)}))
            for name,value in (('_sources',{}),('_asset_paths',[]),('_assets_digest','fixture'),
                               ('_engine',{}),('_worker_environment',nullcontext())):
                stack.enter_context(patch.object(ev,name,return_value=value))
            stack.enter_context(patch.object(ev,'resolve_resource_root',side_effect=Path))
            def play(task, *, assets, pin, **unused):
                arm,case=task
                return receipt(arm,case,0,'timeout',model=assets[arm][1] if arm in assets else None,pin=pin)
            fn=stack.enter_context(patch.object(ev,'_play',side_effect=play))
            config=dict(game=root/'game',before=before,after=after,output=out,maps=['fort'],seed=12,lineups=1)
            first=ev.evaluate(**config)
            self.assertEqual(fn.call_count,8)
            self.assertEqual(ev.evaluate(**config),first)
            self.assertEqual(fn.call_count,8)
            self.assertEqual((out/(sha256(b'B').hexdigest()+'.npz')).read_bytes(),b'B')
            after.write_bytes(b'C')
            with self.assertRaisesRegex(ValueError,'different model'):
                ev.evaluate(**config)
            self.assertEqual(json.loads((out/'results.json').read_bytes())['arms']['stock']['draws'],2)
            middle=root/'halfway'
            middle.write_bytes(b'M')
            night=ev.evaluate(**dict(config,output=root/'with-middle',middle=middle))
            self.assertIn('middle',night['arms'])
            self.assertIn('middle',night['paired'])
            self.assertNotIn('scratch',night['arms'])
            plan=json.loads((root/'with-middle'/'plan.json').read_bytes())
            self.assertEqual(plan['models']['middle'],sha256(b'M').hexdigest())


if __name__=='__main__':
    unittest.main()
