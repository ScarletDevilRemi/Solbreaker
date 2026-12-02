import math
from types import SimpleNamespace
import unittest

import numpy as np

from solbreaker import neural_tank_control_demos as demos


class ControlDemonstrationTests(unittest.TestCase):
    def test_rotating_the_game_joint_one_controller_span_wraps_at_the_seam(self):
        gun = SimpleNamespace(point=True, yaw_limits=(-math.pi, math.pi), yaw_rate=1.,
                              pitch_limits=lambda _: (-1., 1.), pitch_rate=2.,
                              desired_yaw=-math.pi+.02, desired_pitch=.02)
        xy = demos._joint_fractions(gun, math.pi-.03, 0.)
        np.testing.assert_allclose(xy, (.5,.1))
        self.assertEqual(demos._classes(np.asarray(xy)).tolist(), [7,5])
        gun.yaw_limits = (-1.,1.)
        gun.desired_yaw, gun.desired_pitch = 3.,1.
        xy = demos._joint_fractions(gun, 0.,0.)
        np.testing.assert_allclose(xy, (1., .5))

    def test_conflicting_and_missing_inputs_remain_masked_through_conversion(self):
        buttons = np.zeros((1,7,3),np.int8)
        demos._slot_event(buttons[0,0],2,1)
        demos._slot_event(buttons[0,0],2,2)
        demos._slot_event(buttons[0,0],2,3)
        demos._slot_event(buttons[0,0],1,3)
        buttons[0,0,0]=1
        rows = dict(alive=np.asarray([[True, False, False, False, False, False, False]]),
                    flags=np.asarray([[13,0,0,0,0,0,0]],np.uint8), consumed=np.ones((1,7),bool),
                    joint_fractions=np.zeros((1,7,2),np.float32), buttons=buttons)
        rows['consumed'] &= rows['alive']
        actions, mask = demos._actions(rows)
        self.assertEqual(actions[0,0].tolist(), [4,4,2,-1,1,-1,3,-1])
        self.assertTrue((actions[~rows['alive']] == -1).all())
        np.testing.assert_array_equal(mask,actions>=0)

    def test_instrumentation_records_only_the_current_native_tick(self):
        from unittest.mock import patch
        from solbreaker.neural_tank_room_demos import DrivingObserver
        arena = SimpleNamespace(step_count=1, _aim=lambda *args:None, _fire_vehicle=lambda *args:17,
                                _activate_consumable=lambda *args,**kw:True, select_vehicle_shell=lambda *args:True)
        director = SimpleNamespace(arena=arena)
        tank = SimpleNamespace(entity_id=42, consumables=['x','y','z'], loadout_shells=(11,10,22,5,33,5))
        obs = SimpleNamespace(entity_ids=[42],alive=np.array([True]))

        def base(self, director, team, cards):
            self.pending = None
            self.columns = {}
            def perceive(due,now):
                self.pending = (arena.step_count,obs) if arena.step_count % 6 == 1 else None
                return 13
            director._perceive = perceive

        with patch.object(DrivingObserver,'__init__',base):
            observer = demos.ControlObserver(director,1,object())
        self.assertEqual(director._perceive([], 0.), 13)
        self.assertEqual(arena._fire_vehicle(tank,0.),17)
        self.assertTrue(arena.select_vehicle_shell(tank,0,22))
        self.assertTrue(arena._activate_consumable(tank,'x',0.))
        first = observer.columns['buttons'][0]
        self.assertEqual(first[0].tolist(),[1,2,1])
        arena.step_count += 1
        self.assertTrue(arena._activate_consumable(tank,'y',1.))
        self.assertEqual(first[0].tolist(),[1,2,1])
        director._perceive([],1.)
        self.assertTrue(arena.select_vehicle_shell(tank,0,33))
        self.assertEqual(first[0].tolist(),[1,2,1])


class IntervalDemonstrationTests(unittest.TestCase):
    def fixture(self, *, target=90, due_tick=4, loaded=True, dead=False, end_tick=6):
        from unittest.mock import patch
        ai=SimpleNamespace(target_id=target,visible={90,target})
        tank=SimpleNamespace(entity_id=42,alive=True,loadout_shells=(11,10,22,5,33,4))
        kit=SimpleNamespace(spec=SimpleNamespace(tag='largeRepairkit',automatic=False))
        tank.consumables=[kit]
        arena=SimpleNamespace(step_count=0,finished_at=None,vehicles={42:tank},training_bots={42:ai},
            _fire_vehicle=lambda *a:None,select_vehicle_shell=lambda *a:True,_activate_consumable=lambda *a:True)
        director=SimpleNamespace(arena=arena)
        obs=SimpleNamespace(entity_ids=[42],alive=np.array([True]),hud=np.zeros((1,48),np.float32),
            marker_eids=np.array([[-1]*6+[90]+[-1]*6]))
        obs.hud[0,[30,41,43]]=int(loaded),1,1
        def base(self,director,team,cards):
            self.pending=None
            self.columns={}
            def perceive(due,now):
                self.pending=(arena.step_count,obs) if arena.step_count == 1 else None
            director._perceive=perceive

        def fixed(now):
            director._perceive([],now)
            if arena.step_count == due_tick:
                arena.select_vehicle_shell(tank,0,22)
                arena._fire_vehicle(tank,now)
                arena._activate_consumable(tank,kit,now)
            if arena.step_count == end_tick:
                tank.alive = not dead
                arena.finished_at=now
        arena._fixed_step=fixed
        with patch.object(demos.ControlObserver,'__init__',base):
            observer=demos.IntervalObserver(director,1,None)
        for tick in range(1,end_tick+1):
            arena.step_count=tick
            arena._fixed_step(tick/60)
        self.assertIsNone(observer.window)
        return observer.columns['interval_buttons'][0][0].tolist(), observer.columns['interval_events'][0][0].tolist()

    def test_pulses_belong_to_starting_observation(self):
        self.assertEqual(self.fixture(),([1,2,-1],[1,1,1]))
        # The starting observation had no damage requiring a repair.
        self.assertEqual(self.fixture(due_tick=6),([1,2,-1],[1,1,1]))

    def test_newly_visible_target_unready_fire_and_truncated_intervals_are_masked(self):
        self.assertEqual(self.fixture(target=91),([-1,-1,-1],[1,1,1]))
        self.assertEqual(self.fixture(loaded=False),([-1,2,-1],[1,1,1]))
        self.assertEqual(self.fixture(dead=True),([-1,-1,-1],[1,1,1]))
        self.assertEqual(self.fixture(end_tick=4),([-1,-1,-1],[1,1,1]))
