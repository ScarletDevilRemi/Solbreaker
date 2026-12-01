import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("optional PyTorch training dependency")

import torch

from solbreaker.neural_tank_button_imitation import (
    ROWS, Readout, Room, counts, criterion, dataset, evaluate, extract, preservation, tiny_check,
)
from solbreaker.neural_tank_policy import FAST_CLASSES, TankPolicy
from solbreaker.neural_tank_room_demos import expand_cards
from solbreaker.neural_tank_room_view import TankRoomObservation
from solbreaker.neural_tank_rooms import RoomActor

SCHEMA = 'a'*64


def example():
    n=13
    rng=np.random.default_rng(143)
    alive=np.ones((n,7),bool)
    alive[3:5,1]=False
    reset=np.zeros_like(alive)
    reset[0]=True
    reset[5,1]=True
    hud=np.zeros((n,7,48),np.float32)
    hud[:,:,:12]=rng.normal(0,.25,(n,7,12))
    hud[:,:,12:24]=1.
    visible=rng.random((n,7,13))>.5
    visible &= alive[:,:,None]
    actions=rng.integers(3,size=(n,7,2),dtype=np.int8)
    labels=np.repeat(alive[:,:,None],2,axis=2)
    labels[7,3,1]=False
    labels[9,2,0]=False
    actions[~labels]=-1
    return dict(tick=1+6*np.arange(n),visible=visible,hud=hud,alive=alive,reset=reset,
                model_ids=rng.integers(8,size=(7,14)),static=rng.normal(0,.1,(7,14,24)).astype(np.float32),
                known=np.ones((7,14,24),bool),actions=actions,label_mask=labels)


class ButtonImitationTests(unittest.TestCase):
    def setUp(self):
        self.threads=torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,self.threads)

    def test_cached_features_reproduce_deployed_recurrent_actions_including_resets(self):
        from collections import Counter
        from hashlib import sha256
        from types import SimpleNamespace
        from solbreaker.neural_tank_policy import FAST_HEADS
        data=example()
        model=TankPolicy(33,card_schema_sha256=SCHEMA)
        room=extract(model,data,{'card_schema_sha256':SCHEMA})
        rows=len(data['tick'])
        actor=RoomActor.__new__(RoomActor)
        actor.first_tick=actor.hidden=actor.target=actor.goal=None
        actor.policy=model
        actor.stats=Counter()
        actor.choices={k:Counter() for k in FAST_HEADS}
        actor.choice_hash=sha256()
        actor.arena=SimpleNamespace(step_count=0)
        obs=[]
        for i in range(rows):
            ident,static,known=expand_cards(data,i)
            obs.append(TankRoomObservation(np.arange(7),np.full((7,13),-1),data['hud'][i],
                       np.zeros((7,13,16),np.float32),data['visible'][i],ident,static,known,
                       data['alive'][i],data['reset'][i],SCHEMA))
        actor.view=SimpleNamespace(sample=lambda i:None,observe=lambda i:obs[i])
        actions=[]
        controls=SimpleNamespace(entity_ids=tuple(range(7)),apply=actions.append)
        for i in range(rows):
            actor.arena.step_count=int(data['tick'][i])
            actor.tick(controls,i)
        actual=np.stack(actions)[data['label_mask'].any(2)]
        logits=model.actor.controls(room.features)
        predicted=torch.stack([part.argmax(1) for part in logits.split(FAST_CLASSES,1)],dim=1)
        np.testing.assert_array_equal(actual,predicted.numpy())
        self.assertEqual(actor.stats['slow_batches'],2)
        self.assertEqual(room.valid.sum().item(),data['label_mask'].sum())
        self.assertEqual(room.prior.reshape(-1,2)[0].tolist(),[-1,-1])
        bad=dict(data,tick=data['tick'].copy())
        bad['tick'][-1]+=6
        with self.assertRaises(ValueError):
            extract(model,bad,{'card_schema_sha256':SCHEMA})

    def test_tiny_balanced_axes_and_export_preserve_unrelated_parameters_and_outputs(self):
        base=TankPolicy(17)
        student=TankPolicy(17)
        x=torch.zeros(18,226)
        y=torch.tensor([(j//3,j%3) for j in range(9)]*2)
        x[torch.arange(18),y[:,0]]=1.
        x[torch.arange(18),3+y[:,1]]=1.
        x[:,6]=torch.arange(18)/10.
        valid=torch.ones_like(y,dtype=torch.bool)
        room=Room(x,y,valid,torch.full_like(y,-1),{})
        diagnostic=tiny_check([room],base)
        self.assertEqual(diagnostic['after']['axis_correct'],[18,18])
        self.assertLess(diagnostic['after']['loss'],diagnostic['before']['loss']/10)
        head=Readout(student,x.mean(0),x.std(0,unbiased=False).clamp_min(.04))
        with torch.no_grad():
            head.layer.weight.add_(.3)
        expected=head(x).detach().reshape(-1,6)
        head.install(student)
        torch.testing.assert_close(student.actor.controls(x)[:,ROWS],expected,atol=2e-6,rtol=2e-5)
        self.assertEqual(preservation(base,student,[room])['max_other_fast_logit_delta'],0)
        with torch.no_grad():
            student.actor.controls.bias[0]+=1
        with self.assertRaisesRegex(RuntimeError,'Unrelated checkpoint'):
            preservation(base,student,[room])

    def test_axis_masks_and_whole_room_weighting(self):
        x=torch.zeros(3,226)
        y=torch.tensor([[0,1],[1,-1],[2,1]])
        mask=y>=0
        room=Room(x,y,mask,torch.full_like(y,-1),{})
        second=Room(x[:1],y[:1],mask[:1],room.prior[:1],{})
        total,freq=counts([room,second])
        self.assertEqual(total.tolist(),[[2,1,1],[0,3,0]])
        self.assertGreater(float(freq[0,0]),.5)
        scores=evaluate([room,second],lambda r:torch.zeros_like(r.actions))
        self.assertAlmostEqual(scores['equal_room']['drive']['balanced_accuracy'],(1/3+1)/2)
        self.assertEqual(scores['pooled']['turn']['n'],3)
        loss=criterion(torch.zeros(3,2,3),y,mask,torch.ones(2,3))
        self.assertAlmostEqual(float(loss),float(np.log(3)),places=6)

    def test_split_rejects_reciprocal_opening_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            cases=[dict(map=k,seed=8,lineup=0,side=1,split=s)
                   for k,s in [('a','train'),('b','validation'),('c','test')]]
            (out/'plan.json').write_text(json.dumps({'cases':cases}))
            self.assertEqual(dataset(out),cases)
            cases.append(dict(cases[0],side=2,split='test'))
            (out/'plan.json').write_text(json.dumps({'cases':cases}))
            with self.assertRaisesRegex(ValueError,'opening'):
                dataset(out)

    def test_interrupted_epoch_resumes_exact_student_and_test_waits_for_frozen_selection(self):
        from solbreaker import neural_tank_button_imitation as bc
        policy=TankPolicy(11,card_schema_sha256=SCHEMA)
        cases=[dict(map=name,seed=i,lineup=0,side=1,split=role) for i,(name,role) in
               enumerate((('a','train'),('b','validation'),('c','test')))]
        examples={}
        for i,c in enumerate(cases):
            data=example()
            data['hud'][:,:,:12]+=i*.07
            examples[c['split']]=[extract(policy,data,dict(card_schema_sha256=SCHEMA,case=c,
                                            trajectory_sha256='f'*64,entry_sha256='e'*64))]
        seen=[]
        def split(_d,_c,role,_p):
            seen.append(role)
            return examples[role]
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            original=base/'initial.npz'
            policy.save(original)
            demos=base/'data'
            demos.mkdir()
            (demos/'plan.json').write_text(json.dumps(dict(cases=cases)))
            reference,interrupted=base/'reference',base/'interrupted'
            reference.mkdir()
            interrupted.mkdir()
            with patch.object(bc,'EPOCHS',3), patch.object(bc,'STEPS',2), patch.object(bc,'BATCH',16), \
                    patch.object(bc,'read_split',side_effect=split), patch.object(bc,'tiny_check',return_value={}):
                complete=bc._fit(demos,original,reference)
                original_write=bc.atomic_write
                def commit_one(path,data):
                    original_write(path,data)
                    raise KeyboardInterrupt
                with patch.object(bc,'atomic_write',side_effect=commit_one), self.assertRaises(KeyboardInterrupt):
                    bc._fit(demos,original,interrupted)
                self.assertFalse((interrupted/'student.npz').exists())
                restored=bc._fit(demos,original,interrupted)
                self.assertEqual(complete,restored)
                self.assertNotIn('test',seen)
                test=bc._test(demos,original,interrupted)
            self.assertEqual(seen[-1],'test')
            self.assertEqual(test['student_sha256'],restored['student_sha256'])


if __name__=='__main__':
    unittest.main()
