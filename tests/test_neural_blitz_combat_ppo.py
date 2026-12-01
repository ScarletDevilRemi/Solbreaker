from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

import torch

from solbreaker.neural_blitz_combat_ppo import (
    CombatPolicy, damage_weight, make_optimizer, optimizer_from_bytes, optimizer_to_bytes,
    team_rewards, update_ppo, warm_start,
)


def fixture():
    obs=np.zeros((7,26),np.float32)
    obs[:,:5]=(1,.8,1,.1,1)
    obs[:,5:11]=(1,.6,0,1,.8,1)
    mask=np.zeros((7,8),bool)
    mask[:,:3]=True
    alive=np.ones(7,bool)
    return obs,mask,alive


def game(policy,rng,*,choices=True,winner=0,n=4):
    obs,mask,alive=fixture()
    if not choices:
        mask[:,1:]=False
    frames=[]
    for tick in range(n):
        obs[:,3]=tick/n
        k,lp,v=policy.act(obs,mask,alive,rng)
        frames.append((obs.copy(),mask.copy(),alive.copy(),k,lp,v))
    names=('obs','mask','alive','actions','logp','values')
    d={key:np.asarray(items) for key,items in zip(names,zip(*frames,strict=True),strict=True)}
    d.update(done=np.arange(n)==n-1,sampled=True,credited_damage=np.zeros(n),
             enemy_hp_remaining=np.full(n+1,100.),side=1,winner=winner)
    return d


class CombatPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_probability_masks_and_slot_permutation(self):
        p=CombatPolicy(seed=45)
        x,m,a=fixture()
        x[6]=0
        m[6,1:]=False
        a[6]=False
        k,lp,value=p.act(x,m,a,np.random.default_rng(982))
        self.assertEqual((k[6],lp[6]),(0,0))
        self.assertTrue(m[np.arange(7),k].all())
        def forward(data,mask):
            return p.actor(torch.from_numpy(data),torch.from_numpy(mask),torch.from_numpy(a))
        old=forward(x,m)
        np.testing.assert_allclose(lp,old.log_softmax(-1).detach().numpy()[np.arange(7),k],atol=1e-7)
        self.assertTrue(np.isfinite(value))
        corrupt=x.copy()
        corrupt[:,12:14]=12345  # HP and memory of an unseen scoreboard slot.
        torch.testing.assert_close(forward(corrupt,m),old,rtol=0,atol=0)
        self.assertEqual(p.act(corrupt,m,a,deterministic=True)[2],value)
        flip=x.copy()
        flip[:,5:8],flip[:,8:11]=x[:,8:11],x[:,5:8]
        torch.testing.assert_close(forward(flip,m)[:,[0,2,1]],old[:,:3])
        invalid=m.copy();invalid[0,3]=True
        with self.assertRaisesRegex(ValueError,'visible'):
            p.act(x,invalid,a,deterministic=True)

    def test_team_damage_requires_new_low_and_credit_and_decays_to_terminal_only(self):
        credit=[10,0,15,20,80]
        hp=[100,90,100,85,82,0]
        r,s=team_rewards(credit,hp,0,1,completed_games=0)
        np.testing.assert_allclose(r,[.1,0.,.05,.03,.85])
        self.assertEqual(s['eligible_new_enemy_hp'],98)
        self.assertAlmostEqual(s['terminal_utility'],.05)
        for outcome,terminal in ((0,.05),(1,1.),(2,0.)):
            r,s=team_rewards(credit,hp,outcome,1,completed_games=1024)
            np.testing.assert_allclose(r,[0,0,0,0,terminal])
        self.assertEqual(damage_weight(512),.5)
        r,_=team_rewards([0,150],[100,50,0],2,1,completed_games=0)
        np.testing.assert_allclose(r,[0,.5])
        with self.assertRaises(ValueError):
            team_rewards([1],[100,-1],0,1,completed_games=0)
        with self.assertRaises(ValueError):
            team_rewards([1],[100,99],True,1,completed_games=0)

    def test_rejects_stale_probabilities_greedy_incomplete_and_illegal_rollouts(self):
        p=CombatPolicy(43)
        r=game(p,np.random.default_rng(5))
        opt=make_optimizer(p)
        for d in (dict(r,sampled=False),dict(r,done=np.zeros(4,bool)),
                  dict(r,logp=r['logp']+.15),dict(r,values=r['values']-.2),
                  dict(r,behavior_sha256='broken'),dict(r,actions=np.full((4,7),7)),
                  dict(r,done=np.array([False,True,False,True]))):
            with self.subTest(keys=set(d)), self.assertRaises(ValueError):
                update_ppo(p,opt,[d],seed=123,completed_games=0)

    def test_seeded_snapshot_and_adam_continue_exact_and_forced_wait_cannot_change_actor(self):
        p=CombatPolicy(seed=12);opt=make_optimizer(p)
        rng=np.random.default_rng(77)
        batch=[game(p,rng,winner=i) for i in (0,1,2)]
        stats=update_ppo(p,opt,batch,seed=123,completed_games=0,epochs=2,minibatch_frames=6)
        self.assertEqual(stats['team_frames'],12)
        self.assertAlmostEqual(stats['mean_terminal_utility'],1.05/3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy.npz'
            p.save(path)
            same=CombatPolicy.load(path)
        restored=optimizer_from_bytes(same,optimizer_to_bytes(p,opt))
        next_batch=[game(p,rng,winner=2),game(p,rng,winner=1)]
        for model,o in ((p,opt),(same,restored)):
            update_ppo(model,o,next_batch,seed=333,completed_games=3)
        self.assertEqual(p.to_bytes(),same.to_bytes())
        self.assertEqual(optimizer_to_bytes(p,opt),optimizer_to_bytes(same,restored))
        before={k:v.clone() for k,v in p.actor.state_dict().items()}
        result=update_ppo(p,opt,[game(p,rng,choices=False)],seed=1234,completed_games=5)
        self.assertEqual(result['active_seat_decisions'],0)
        self.assertTrue(all(torch.equal(v,p.actor.state_dict()[k]) for k,v in before.items()))

    def test_stock_imitation_uses_only_verified_choices_and_freezes_value_function(self):
        p=CombatPolicy(seed=73)
        rng=np.random.default_rng(343)
        r=game(p,rng,n=8)
        # Artificial labeled puzzle: select the previous visible symbol or wait
        # based on an editable public HUD bit. Unknown labels stay outside fitting.
        r['obs'][::2,:,2]=0.
        r['teacher_actions']=np.where(r['obs'][:,:,2]>0,2,0).astype(int)
        r['teacher_valid']=r['alive'].copy()
        r['teacher_valid'][::2,1]=False
        r['teacher_actions'][::2,1]=-1
        before={k:v.clone() for k,v in p.critic.state_dict().items()}
        stats=warm_start(p,[r],seed=824,steps=96)
        self.assertEqual(stats['teacher_decisions'],52)
        self.assertEqual(stats['after']['balanced_accuracy'],1.)
        self.assertLess(stats['after']['balanced_cross_entropy'],stats['before']['balanced_cross_entropy']*.2)
        self.assertTrue(all(torch.equal(v,p.critic.state_dict()[k]) for k,v in before.items()))
        r['teacher_valid'][0,1]=True
        with self.assertRaisesRegex(ValueError,'illegal'):
            warm_start(p,[r],seed=2,steps=1)

    def test_fresh_on_policy_feedback_increases_probability_of_rewarded_choice(self):
        p=CombatPolicy(seed=32);opt=make_optimizer(p,learning_rate=.003)
        rng=np.random.default_rng(415991)
        x,m,a=fixture()
        m[1:,1:]=False  # One eligible seat and one sampled decision per synthetic episode.
        def wait_probability():
            xx=x.copy();xx[:,3]=0.
            return float(p.actor(torch.tensor(xx),torch.tensor(m),torch.tensor(a))[0].softmax(-1)[0].detach())
        before=wait_probability()
        for block in range(4):
            batch=[]
            for _ in range(64):
                o=x.copy();o[:,3]=0
                action,lp,v=p.act(o,m,a,rng)
                won=action[0]==0
                batch.append(dict(obs=o[None],mask=m[None],alive=a[None],actions=action[None],logp=lp[None],
                                  values=np.array([v]),credited_damage=[0],enemy_hp_remaining=[100,100],
                                  done=np.array([True]),sampled=True,side=1,winner=1 if won else 2))
            metrics=update_ppo(p,opt,batch,seed=42+block,completed_games=1024+64*block,epochs=3,minibatch_frames=16)
            self.assertEqual(metrics['active_seat_decisions'],64)
        self.assertGreater(wait_probability(),before+.30)


if __name__=='__main__':
    unittest.main()
