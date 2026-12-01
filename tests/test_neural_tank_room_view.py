from importlib.util import find_spec
from types import SimpleNamespace as NS
import unittest

import numpy as np

from solbreaker.bot_demonstrations import _ally_context
from solbreaker.neural_tank_replays import _motion
from solbreaker.neural_tank_room_view import TankRoomView


class FixtureCards:
    sha256 = 'a'*64
    rows = {1001:{}, 1002:{}}

    def owner(self, compact, raw):
        stats, known = np.zeros(24,np.float32), np.zeros(24,bool)
        known[:8] = True
        stats[4] = .8
        if raw is not None:
            known[8:11] = True
            stats[8:11] = np.array([.5,.2,.1])
        return compact-1001,stats,known


def fixture():
    descriptor = (1001).to_bytes(2,'little') + bytes(13)
    # Reverse insertion order to exercise stable public roster slot ordering.
    slots = {base+i:(team,i) for team,base in ((2,200),(1,100)) for i in reversed(range(7))}
    tanks = {eid:NS(alive=True,descriptor=descriptor,pose=NS(position=(0.,0.,0.))) for eid in range(100,107)}
    bots = {eid:NS(known={},visible=set()) for eid in tanks}
    arena=NS(spawn_slots=slots,vehicles=tanks,started=12.,training_bots=bots,disabled_training_bots=set())
    return arena, TankRoomView(NS(arena=arena),1,FixtureCards())


class TankRoomViewTests(unittest.TestCase):
    def test_live_hud_matches_replay_and_lags_do_not_depend_on_decision_cadence(self):
        a,view=fixture()
        poses,context,online=[],[],[]
        for i in range(145):
            t=i/12
            friends={}
            for seat in range(7):
                point=(3*t + 17*seat,0.,-t + 3*seat)
                a.vehicles[100+seat].pose.position=point
                if seat:
                    friends[100+seat] = t,point[0],point[2]
            view.sample(a.started+t)
            if i%3==0:
                poses.append([t,3*t,-t])
                context.append(_ally_context(3*t,-t,t,friends))
            if i%12==0 and 4<=t<=8:
                online.append(view.observe(a.started+t).hud[0].copy())
        expected=_motion(poses,context,0.)
        np.testing.assert_allclose(online,expected['hud'],rtol=0,atol=3e-8)
        obs=view.observe(a.started+12)
        self.assertTrue(obs.alive.all())
        self.assertEqual(obs.entity_ids.tolist(),list(range(100,107)))
        self.assertEqual(obs.marker_eids[0,:6].tolist(),list(range(101,107)))
        self.assertTrue(obs.known[0,0,8:11].all())
        self.assertFalse(obs.known[0,1:,8:11].any())
        self.assertFalse(obs.hud[:,24:].any())
        self.assertFalse(obs.public.any())

    def test_rival_requires_personal_fresh_sighting_and_exposes_only_public_type(self):
        a,view = fixture()
        class Hidden:
            def __getattr__(self,k):
                raise AssertionError('Read a concealed rival: '+k)
        class Seen:
            descriptor = (1002).to_bytes(2,'little') + bytes(13)
            def __getattr__(self,k):
                raise AssertionError('Read a rival simulation field: '+k)
        a.vehicles.update({e:Hidden() for e in range(200,207)})
        ai=a.training_bots[100]
        ai.known[201]=((80.,0.,90.),12.)
        self.assertFalse(view.observe(12.).visible[:,6:].any())
        a.vehicles[201]=Seen()
        ai.visible.add(201)
        seen=view.observe(12.1)
        self.assertEqual(seen.marker_eids[0,7],201)
        self.assertEqual(seen.model_ids[0,8],1)
        self.assertEqual(seen.visible[:,6:].sum(),1)
        self.assertFalse(seen.known[0,8,8:11].any())
        a.vehicles[201]=Hidden()
        self.assertFalse(view.observe(13.1).visible[:,6:].any())
        ai.known[201]=((80.,0.,90.),15.)
        self.assertFalse(view.observe(13.2).visible[:,6:].any())

    def test_missing_history_reset_for_relocation_death_replacement_and_disabled_seat(self):
        a,view=fixture()
        first=view.observe(12.)
        self.assertTrue(first.reset.all())
        self.assertFalse(first.hud[:,15:19].any())
        for i in range(1,21):
            view.sample(12+i*.25)
        self.assertTrue(view.observe(17.).hud[0,15:19].all())
        a.vehicles[100].pose.position=(999.,0.,999.)
        relocated=view.observe(17.1)
        self.assertTrue(relocated.reset[0])
        self.assertFalse(relocated.hud[0,15:19].any())
        a.vehicles[100].alive=False
        self.assertFalse(view.observe(17.2).alive[0])
        a.vehicles[100]=NS(alive=True,descriptor=b'',pose=NS(position=(4.,0.,5.)))
        replaced=view.observe(17.3)
        self.assertTrue(replaced.reset[0])
        self.assertEqual(replaced.model_ids[0,0],-1)
        a.disabled_training_bots.add(100)
        off=view.observe(17.4)
        self.assertFalse(off.alive[0])
        self.assertTrue((off.model_ids[0]==-1).all())
        self.assertFalse(off.hud[0].any())
        with self.assertRaisesRegex(ValueError,'time'):
            view.observe(16.)

    @unittest.skipUnless(find_spec('torch'), 'optional neural dependencies')
    def test_public_actor_call_masks_lives_and_matches_direct_pixel_free_forward(self):
        import torch
        from solbreaker.neural_tank_policy import MEMORY, TankPolicy
        from solbreaker.neural_tank_room_view import tank_actor_step
        a,view=fixture()
        a.disabled_training_bots.add(106)
        obs=view.observe(12.)
        policy=TankPolicy(seed=53,card_schema_sha256=view.cards.sha256)
        policy.eval()
        h=torch.ones(7,MEMORY)
        out=tank_actor_step(policy,obs,h)
        with torch.inference_mode():
            direct,tokens=policy.actor.encode_context(None,None,torch.tensor(obs.hud),None,
                torch.tensor(obs.public),torch.tensor(obs.visible),torch.zeros_like(h),
                torch.tensor(obs.model_ids),torch.tensor(obs.static),torch.tensor(obs.known))
            direct[~torch.tensor(obs.alive)]=0
            tl, gl, fast=policy.actor.action_logits(direct,tokens,torch.tensor(obs.visible))
        torch.testing.assert_close(out[0],direct)
        torch.testing.assert_close(out[1],tl)
        torch.testing.assert_close(out[2],gl)
        for actual,reference in zip(out[3],fast,strict=True):
            torch.testing.assert_close(actual,reference)
        self.assertFalse(out[0][6].any())
        self.assertTrue((out[1][:,1:]<-1e7).all())
        policy.card_schema_sha256='0'*64
        with self.assertRaisesRegex(ValueError,'schemas differ'):
            tank_actor_step(policy,obs)


if __name__ == '__main__':
    unittest.main()
