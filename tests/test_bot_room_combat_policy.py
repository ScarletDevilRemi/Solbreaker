import os
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.bot_room_combat_policy import attach_configured
if find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch training dependency')

from solbreaker.neural_blitz_combat_ppo import CombatPolicy


def fixture():
    arena = NS(solo=False, players={}, room_mode='encounter', battle_mode='encounter', endless=False,
               unlimited_ammo=False, unlimited_lives=False, training_bots={}, vehicles={},
               spawn_slots={}, disabled_training_bots=set(), started=10., battle_seconds=420,
               step_count=0, STEP=1/60)
    for team in (1,2):
        for slot in range(7):
            eid = 100*team+slot
            tank = NS(entity_id=eid,team=team,account_id=team if slot==0 else None,
                      health=80,max_health=100,alive=True,shots=0,ammo=30,reload_at=0)
            arena.spawn_slots[eid]=team,slot
            arena.vehicles[eid]=tank
            if slot:
                arena.training_bots[eid]=NS(visible=set(),known={},target_id=None)
            else:
                arena.players[team]=NS(vehicle_id=eid)
    def perceive(due, now):
        for e in due:
            ai=arena.training_bots[e]
            target=200 if e<200 else 100
            ai.known[target]=((1,0,1),now)
            ai.known[target+1]=((4,0,4),now)  # Team knowledge without personal sight.
            ai.visible={target}
            ai.target_id=target
    def shoot(bot, now):
        bot.shots+=1
        return 'submitted'
    arena._fire_vehicle=shoot
    arena.bot_director=NS(arena=arena,_perceive=perceive,direct_control_entities=set(),
                          _finisher_target=lambda bot,ai,candidates,chosen,now: chosen)
    return arena


class ChooseVisible:
    def __init__(self): self.seen=[]
    def act(self,obs,mask,alive,rng,*,deterministic):
        self.seen.append((obs.copy(),mask.copy(),alive.copy()))
        assert deterministic
        actions=np.where(mask[:,1],1,0)
        return actions,np.zeros(7),0.


class RoomCombatTests(unittest.TestCase):
    def test_human_ownership_and_personal_visibility_with_both_teams(self):
        room=fixture()
        model=ChooseVisible()
        room.disabled_training_bots.add(106)
        room.bot_director.direct_control_entities.add(205)
        with TemporaryDirectory() as d:
            path=Path(d)/'policy.npz'
            path.write_bytes(b'fixture')
            with (patch.dict(os.environ,{'SOLBREAKER_COMBAT_ROSTER_POLICY':str(path),
                                         'SOLBREAKER_COMBAT_ROSTER_SIDE':'both'}),
                  patch.object(CombatPolicy,'from_bytes',return_value=model)):
                binding=attach_configured(room)
                self.assertIs(attach_configured(room),binding)
        director=room.bot_director
        room.step_count=1
        director._perceive(list(room.training_bots),10.0167)
        self.assertEqual(len(model.seen),2)
        self.assertFalse(any(mask[:,1:].any() for obs,mask,alive in model.seen)) # t=0 is pre-perception
        self.assertIsNone(room._fire_vehicle(room.vehicles[101],10.02)) # explicit wait
        room.step_count=60
        director._perceive(list(room.training_bots),11.)
        director._perceive([],11.)
        self.assertEqual(len(model.seen),4)
        for i,(_,mask,alive) in enumerate(model.seen[2:]):
            off=[0,6 if i==0 else 5]
            self.assertTrue(mask[:,0].all())
            self.assertFalse(mask[:,2:].any())
            self.assertFalse(alive[off].any())
            np.testing.assert_array_equal(mask[:,1],alive)
        tank,ai=room.vehicles[101],room.training_bots[101]
        self.assertEqual(director._finisher_target(tank,ai,(),None,11),200)
        self.assertEqual(room._fire_vehicle(tank,11),'submitted')
        ai.visible.clear()
        self.assertIsNone(director._finisher_target(tank,ai,(),None,11))
        self.assertIsNone(room._fire_vehicle(tank,11))
        before=Counter(binding.teams[1].counts)
        self.assertEqual(room._fire_vehicle(room.vehicles[100],11),'submitted')
        self.assertEqual(binding.teams[1].counts,before)
        self.assertEqual(binding.teams[1].counts['accepted_submissions'],1)
        self.assertEqual(binding.teams[1].counts['suppressed_stale'],1)

    def test_single_selected_side_and_default_irregular_rooms(self):
        with patch.dict(os.environ,{'SOLBREAKER_COMBAT_ROSTER_POLICY':''}):
            self.assertIsNone(attach_configured(NS()))
        room=fixture()
        with TemporaryDirectory() as d:
            file=Path(d)/'fixture.npz'
            CombatPolicy(seed=7).save(file)
            with patch.dict(os.environ,{'SOLBREAKER_COMBAT_ROSTER_POLICY':str(file),
                                        'SOLBREAKER_COMBAT_ROSTER_SIDE':'2'}):
                for key,value in [('room_mode','supremacy'),('solo',True),('endless',True),
                                  ('unlimited_ammo',True),('players',{}),('spawn_slots',{})]:
                    with patch.object(room,key,value):
                        self.assertIsNone(attach_configured(room))
                controller=attach_configured(room)
                self.assertEqual(set(controller.teams),{2})
                room.step_count=60
                room.bot_director._perceive(list(room.training_bots),11)
                self.assertGreater(controller.teams[2].counts['decisions'],0)
                self.assertEqual(room._fire_vehicle(room.vehicles[101],11),'submitted')
                self.assertEqual(room._fire_vehicle(room.vehicles[200],11),'submitted')

    def test_inline_ready_boundary_installs_after_build_before_any_spawn_packet(self):
        from solbreaker.arena_loading import ArenaLoad, ArenaLoader
        from solbreaker.base import BaseEndpoint

        room = fixture()
        director = room.bot_director
        room.result_id = 'mixed-lifecycle-test'
        room.world = NS(assets=NS(cache_metrics={}), build_timings={})
        room.bot_director = None
        def finish_build():
            room.bot_director = director
            return True
        room.advance_build = finish_build
        request = NS()
        events, sent = [], []
        def send(addr, client, message):
            sent.append((addr, set(room.combat_roster_policy.teams)))
        server = NS(event=lambda kind, **fields: events.append((kind,fields)))
        endpoint = NS(validate_load=lambda job: None, server=server, send=send,
                      ENTITY_LOAD_GRACE=3, fail_load=lambda job,error: self.fail(error))
        loader = ArenaLoader(endpoint.validate_load, lambda job: BaseEndpoint.finish_load(endpoint, job),
                             endpoint.fail_load)
        job = ArenaLoad(room,[('local',request)],0.)
        loader.jobs[room.result_id] = job
        with TemporaryDirectory() as d:
            p=Path(d)/'checkpoint'
            CombatPolicy(seed=1).save(p)
            with patch.dict(os.environ,{'SOLBREAKER_COMBAT_ROSTER_POLICY':str(p),
                                        'SOLBREAKER_COMBAT_ROSTER_SIDE':'both'}):
                loader._advance(job)
        self.assertEqual(sent,[('local',{1,2})])
        details = [row for name,row in events if 'combat_roster_policy_sha256' in row]
        self.assertEqual(len(details),1)
        self.assertEqual(details[0]['combat_roster_bot_seats'],{'1':6,'2':6})
        self.assertEqual(request.phase,'battle_pending')
