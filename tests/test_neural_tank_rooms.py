import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch training dependency')
class RoomActorTests(unittest.TestCase):
    def test_fast_and_slow_clocks_drop_a_lost_focus(self):
        import torch
        from solbreaker.neural_tank_rooms import RoomActor

        states = []
        passed = []
        def observe(now):
            visible = np.zeros((7,13),bool)
            visible[:,6] = now < .2
            return SimpleNamespace(entity_ids=np.arange(7), alive=np.ones(7,bool), reset=np.zeros(7,bool),
                                   visible=visible, hud=np.zeros((7,48),np.float32))
        def step(policy, obs, hidden, *,slow_target,slow_goal):
            states.append(None if slow_target is None else slow_target.tolist())
            t = torch.zeros(7,8)
            t[:,1] = torch.from_numpy(obs.visible[:,6]).float()
            g = torch.zeros(7,65)
            f = tuple(torch.zeros(7,n) for n in (9,9,3,3,2,2,4,4))
            return torch.zeros(7,192),t,g,f
        def attach(director, team, callback, **kwargs):
            return SimpleNamespace(entity_ids=tuple(range(7)), apply=lambda a:passed.append(a.copy()))
        director=SimpleNamespace(arena=SimpleNamespace(step_count=0))
        view=SimpleNamespace(sample=lambda now:None,observe=observe)
        with patch('solbreaker.neural_tank_controls.TankTeamControls',side_effect=attach), \
                patch('solbreaker.neural_tank_room_view.TankRoomView',return_value=view), \
                patch('solbreaker.neural_tank_room_view.tank_actor_step',side_effect=step):
            actor=RoomActor(director,1,SimpleNamespace(actor=SimpleNamespace(game_hud=False)),None)
            for tick in range(61):
                director.arena.step_count=tick
                actor.tick(actor.controls,tick/60)
        self.assertEqual(len(passed),11)
        self.assertTrue(all(a.shape==(7,8) for a in passed))
        self.assertEqual([i for i,s in enumerate(states) if s is None],[0,10])
        self.assertEqual(states[1],[1]*7)
        self.assertEqual(states[2],[0]*7)

    def test_summary_uses_candidate_side_for_damage_and_travel(self):
        from solbreaker.neural_tank_rooms import summarize
        def team(n):
            return dict(damage=n, shots=3,hits=2,kills=1,survivors=6,base_peak=0)
        entry=dict(arm='current',case=dict(side=2),outcome='win',reason='elimination',
                   native_steps=1234,teams={'1':team(100),'2':team(200)},
                   slots={'2':[{'distance_m':14} for _ in range(7)]})
        s=summarize([entry])['current']
        self.assertEqual((s['wins'],s['mean_team']['damage'],s['mean_opponent_damage'],s['mean_distance_per_tank_m']),
                         (1,200,100,14))


if __name__=='__main__':
    unittest.main()
