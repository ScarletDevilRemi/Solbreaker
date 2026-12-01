import unittest
from types import SimpleNamespace

import numpy as np

from solbreaker.neural_tank_drive_controls import StudentDriveControls


class DriveOnlyTests(unittest.TestCase):
    def test_only_discrete_driving_keys_override_stock_after_ordinary_decisions(self):
        slots = {i+10:(1,i) for i in range(7)}
        tanks = {eid:SimpleNamespace(flags=0,alive=True,shots=0) for eid in slots}
        motion = {eid:SimpleNamespace(grounded=True) for eid in slots}
        arena = SimpleNamespace(spawn_slots=slots, vehicles=tanks, world=SimpleNamespace(motion=motion),
                                step_count=0,started=10.,players={},battle_mode='encounter',sandbox_enabled=False,
                                disabled_training_bots=set(),use_local_bot_policy=False)
        sequence = []
        def perceive(due, now):
            sequence.append('perceive')
        director = SimpleNamespace(arena=arena,_perceive=perceive,neural_teams={},direct_control_teams={})
        arena.bot_director = director
        target = object()
        def stock(now):
            director._perceive(list(tanks),now)
            sequence.append('stock')
            for tank in tanks.values():
                tank.flags = 33  # native non-driving bit plus forward
            return target
        director.step = stock
        def decide(control, now):
            sequence.append('actor')
            if now == 10:
                a = np.zeros((7,8),np.int64)
                a[:,2:4] = 0  # reverse and left
                control.apply(a)
        ctrl = StudentDriveControls(director,1,decide)
        arena.step_count=1
        self.assertIs(director.step(10),target)
        self.assertEqual(sequence,['perceive','actor','stock'])
        self.assertEqual(tanks[10].flags,38)
        arena.step_count=2
        motion[10].grounded=False
        director.step(10.01)
        self.assertEqual(tanks[10].flags,32)
        self.assertEqual(tanks[11].flags,38)
        self.assertEqual(ctrl.batches,1)
        self.assertEqual(ctrl.activity()['totals']['living_drive_ticks'],14)
        self.assertEqual(ctrl.activity()['combat_controller'],'stock')
        with self.assertRaises(RuntimeError):
            ctrl.apply(np.zeros((7,8),np.int64))

if __name__=='__main__':
    unittest.main()
