"""Recurrent policy, portable numeric checkpoint, and team-advantage invariants."""
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec('torch'), 'Install the optional neural training dependencies')
class NeuralPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.old_threads)

    def fixtures(self, n=5):
        rng = np.random.default_rng(101)
        x = rng.normal(0,.25,(n,7,130)).astype('f')
        x[:,:,0] = 1
        x[:,:,16:94:6] = 1
        x[:,:,94::4] = 1
        m = np.zeros((n,7,9),'?')
        m[:,:,:4] = True
        return x,m

    def episode(self, policy, n=5):
        x,m = self.fixtures(n)
        live = np.ones((n,7), bool)
        live[n//2:,3] = False
        x[:,:,0] = live
        rng = np.random.default_rng(5)
        actions=[];logp=[];values=[];state=None
        for ob,mask,alive in zip(x,m,live):
            a,lp,v,state = policy.act(ob,mask,state,rng,alive=alive)
            actions.append(a);logp.append(lp);values.append(v[0])
        return dict(obs=x,mask=m,alive=live,actions=np.array(actions),logp=np.array(logp),
                    values=np.array(values),rewards=np.array([0.]*(n-1)+[1.]),
                    done=np.array([False]*(n-1)+[True]))

    def test_actor_locality_presence_mask_separate_memories_and_critic(self):
        import torch
        from solbreaker.neural_ppo import NeuralPolicy
        p = NeuralPolicy(seed=7)
        self.assertEqual(p.parameter_counts(),{'actor':254025,'critic':46849,'total':300874})
        self.assertTrue(set(map(id,p.actor.parameters())).isdisjoint(map(id,p.critic.parameters())))
        ob,m = self.fixtures(3)
        ob[:,:,52:94:6]=0
        x=torch.tensor(ob);mask=torch.tensor(m)
        logits,state=p.actor.sequence(x,mask)
        altered=ob.copy()
        altered[:,1:,:16]+=3
        hidden=altered[:,:,52:94].reshape(3,7,7,6)
        hidden[:,:,:,1:]+=80
        changed,_=p.actor.sequence(torch.tensor(altered),mask)
        torch.testing.assert_close(logits[:,0],changed[:,0],rtol=0,atol=0)
        self.assertTrue((logits[:,:,4:] < -1e6).all())
        part,mid=p.actor.sequence(x[:1],mask[:1])
        end,state2=p.actor.sequence(x[1:],mask[1:],mid)
        torch.testing.assert_close(torch.cat([part,end]),logits)
        torch.testing.assert_close(state,state2)
        c=p.critic(x,x[:,:,0].bool())
        perm=[3,2,0,1,6,4,5]
        torch.testing.assert_close(c,p.critic(x[:,perm],x[:,perm,0].bool()))
        dead=np.zeros(7,dtype=bool)
        a,lp,vals,after=p.act(ob[0],m[0],mid.detach().numpy(),np.random.default_rng(2),alive=dead)
        self.assertTrue(np.all(a==0) and np.all(lp==0) and np.all(after==0) and np.isfinite(vals).all())

    def test_gae_terminal_and_truncation(self):
        from solbreaker.neural_ppo import team_gae
        a,r=team_gae([0,1,0],[.1,.2,.3],[0,1,0],.5,gamma=.5,gae_lambda=1)
        np.testing.assert_allclose(r,[.5,1,.25])
        np.testing.assert_allclose(a,[.4,.8,-.05],rtol=1e-5)

    def test_recurrent_ppo_changes_actor_and_critic_and_restores_adam(self):
        import torch
        from solbreaker.neural_ppo import NeuralPolicy,make_optimizer,optimizer_to_bytes,optimizer_from_bytes,update_ppo
        p=NeuralPolicy(41);opt=make_optimizer(p)
        batch=[self.episode(p,n) for n in (5,7)]
        actor0=[q.detach().clone() for q in p.actor.parameters()]
        critic0=[q.detach().clone() for q in p.critic.parameters()]
        cfg=dict(epochs=2,chunk_length=3,minibatch_chunks=4)
        s=update_ppo(p,opt,batch,seed=1,**cfg)
        self.assertEqual(s['team_steps'],12)
        self.assertEqual(s['windows'],5)
        self.assertEqual(s['minibatches'],4)
        self.assertGreater(s['grad_norm'],0)
        self.assertTrue(all(np.isfinite(v) for v in s.values()))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(actor0,p.actor.parameters())))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(critic0,p.critic.parameters())))
        with TemporaryDirectory() as td:
            path=Path(td)/'policy.npz';p.save(path);q=NeuralPolicy.load(path)
        self.assertEqual(p.to_bytes(),q.to_bytes())
        opt2=optimizer_from_bytes(q,optimizer_to_bytes(p,opt))
        fresh=[self.episode(p,6)]
        self.assertEqual(update_ppo(p,opt,fresh,seed=355,**cfg),update_ppo(q,opt2,fresh,seed=355,**cfg))
        self.assertEqual(p.to_bytes(),q.to_bytes())
        self.assertEqual(optimizer_to_bytes(p,opt),optimizer_to_bytes(q,opt2))
        e=fresh[0].copy();e['done']=np.zeros(len(e['obs']),bool)
        with self.assertRaisesRegex(ValueError,'bootstrap'):update_ppo(p,opt,[e],**cfg)
        e=fresh[0].copy();e['actions']=np.full_like(e['actions'],8)
        with self.assertRaisesRegex(ValueError,'unavailable'):update_ppo(p,opt,[e],**cfg)

    def test_invalid_checkpoint_and_initial_rng_isolation(self):
        import torch
        from solbreaker.neural_ppo import NeuralPolicy
        state=torch.random.get_rng_state();p=NeuralPolicy(seed=17)
        torch.testing.assert_close(state,torch.random.get_rng_state(),rtol=0,atol=0)
        with np.load(BytesIO(p.to_bytes()),allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        key='actor.action_prior.weight'
        arrays[key][0,0]=np.nan
        b=BytesIO();np.savez(b,**arrays)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):NeuralPolicy.from_bytes(b.getvalue())

    def test_tiny_two_context_terminal_task_overfit(self):
        import torch
        from solbreaker.neural_ppo import NeuralPolicy,make_optimizer,update_ppo
        # One active seat, one public bit and ordinary sampled actions. A
        # correct action wins the toy episode. This measures gradient direction.
        p=NeuralPolicy(13);opt=make_optimizer(p,lr=.002)
        rng=np.random.default_rng(924); n=32
        x=np.zeros((n,7,130),np.float32);x[:,0,0]=1
        x[0::2,0,1]=1;x[1::2,0,1]=-1
        mask=np.zeros((n,7,9),bool);mask[:,:,0]=1;mask[:,0,1:3]=1
        alive=x[:,:,0].astype(bool);correct=np.where(x[:,0,1]>0,1,2)
        def predictions():
            with torch.no_grad():
                z,_=p.actor.sequence(torch.tensor(x).reshape(1,-1,130),torch.tensor(mask).reshape(1,-1,9))
                return z.reshape(n,7,9)[:,0].softmax(-1).numpy()
        before=predictions()[np.arange(n),correct].mean()
        for _ in range(16):
            proba=predictions()
            ac=np.zeros((n,7),np.int64)
            ac[:,0]=[rng.choice(9,p=row/row.sum()) for row in proba]
            lp=np.zeros((n,7),np.float32)
            lp[:,0]=np.log(proba[np.arange(n),ac[:,0]])
            with torch.no_grad():v=p.critic(torch.tensor(x),torch.tensor(alive)).numpy()
            e=dict(obs=x,mask=mask,actions=ac,logp=lp,alive=alive,values=v,
                   rewards=(ac[:,0]==correct).astype('f'),done=np.ones(n,bool))
            update_ppo(p,opt,[e],rng,epochs=3,minibatch_chunks=n,entropy_coef=0)
        after=predictions()[np.arange(n),correct]
        self.assertLess(before,.45)
        self.assertGreater(after.min(),.9)
