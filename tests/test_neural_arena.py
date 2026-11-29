from types import SimpleNamespace as NS
import unittest

import numpy as np

from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_navigation import Navigation
from solbreaker.neural_arena import (ACTION_DIM, MENU_OFFSET, MEMORY_DIM, OBS_DIM, ScriptedPolicy,
                                    TeamController, _reachable, observation_batch)


class Grid:
    """A horizontal traversable row with only eastbound directed edges."""
    cell = 2.
    nx = 8
    NEIGHBOURS = Navigation.NEIGHBOURS
    _offsets = tuple(dx + dz*8 for dx, dz, _ in NEIGHBOURS)

    def __init__(self):
        self._edges = [1 << Navigation._DIRECTION_INDEX[(1, 0)]] * 7 + [0]
        self.actor_climb_edges = {}

    def node(self, position):
        x, _, z = position
        return int(x//2) if z == 1 and 0 <= x < 16 else None

    def point(self, node):
        return (node*2. + 1, 0., 1.)

    def actor_walkable(self, entity, node):
        return 0 <= node < 8


def fixture():
    grid = Grid()
    seats = {i+10: (1,i) for i in range(7)}
    seats.update({i+30: (2,i) for i in range(7)})
    tanks = {eid: NS(entity_id=eid, alive=True, pose=NS(position=grid.point(slot), yaw=0.),
                     speed=1., health=95, max_health=100, flags=1)
             for eid, (side, slot) in seats.items() if side==1}
    controllers = {eid: NS(known={}, visible=set(), route_bad_cells={}, FORWARD=1, REVERSE=2) for eid in tanks}
    a = NS(base_capture=BaseCapture(CapturePoint((36., 0., 2.), 3.)), spawn_slots=seats,
           vehicles=tanks, training_bots=controllers, disabled_training_bots=set(),
           started=5., battle_seconds=420., map_spec=NS(bounds=(0,0,40,40)))
    return NS(arena=a,navigation=grid,traffic=NS(immobilized=lambda t: False))


class NeuralArenaTests(unittest.TestCase):
    def test_options_obey_directed_chassis_edges_and_current_exclusions(self):
        nav = Grid()
        options = _reachable(nav, 10, nav.point(1), frozenset())
        self.assertEqual([i for i,v in enumerate(options) if v is not None], [0,3])
        self.assertEqual(options[3], nav.point(7))
        nav.actor_climb_edges[10] = [255, 255, 0, 255, 255, 255, 255, 255]
        self.assertEqual(_reachable(nav,10,nav.point(1),frozenset())[3], nav.point(2))
        self.assertIsNone(_reachable(nav,10,nav.point(1),{2})[3])
        self.assertEqual(_reachable(nav,10,(-5,0,1),frozenset())[1:], [None]*8)

    def test_observations_use_visible_snapshots_without_reading_enemy_vehicles(self):
        d = fixture()
        ai = d.arena.training_bots[10]
        ai.known[30] = ((5., 2., 8.), 5.)
        ai.known[31] = ((40., 18., 15.), 4.)
        ai.visible.add(30)
        obs, mask, goals = observation_batch(d,1,5.)
        self.assertEqual((obs.shape,mask.shape,goals.shape), ((7,OBS_DIM),(7,ACTION_DIM),(7,ACTION_DIM,3)))
        self.assertTrue(mask[:,0].all())
        self.assertEqual(obs[0, 52], 1.)
        self.assertAlmostEqual(obs[0, 53], 4./256)
        self.assertFalse(obs[0,58:MENU_OFFSET].any())
        ai.known[31] = ((-1000.,2000.,-910.), 2.)
        later, _, _ = observation_batch(d,1,5.)
        np.testing.assert_array_equal(obs, later)
        self.assertTrue(np.all(obs[:,MENU_OFFSET::4].astype(bool) == mask))
        d.arena.vehicles[10].alive = False
        later, mask, _ = observation_batch(d,1,5.)
        self.assertFalse(later[0].any())
        np.testing.assert_array_equal(mask[0], [True]+[False]*8)
        self.assertFalse(later[1,16:22].any())

    def test_native_controller_batches_each_team_clock_and_reports_terminal_utility(self):
        d = fixture()
        ctrl = TeamController(d,1,ScriptedPolicy(),np.random.default_rng(42),True,4.,record=True)
        ctrl.step(5.)
        ctrl.step(7.)
        ctrl.step(9.)
        self.assertEqual(ctrl.stats['batches'],2)
        tank = d.arena.vehicles[10]
        self.assertEqual(ctrl.order(tank,True).kind, 'neural_move')
        ai = d.arena.training_bots[10]
        ai.visible.add(30)
        ctrl.observe_drive(tank,ai)
        tank.pose.position = (3.,0.,1.)
        ctrl.observe_drive(tank,ai)
        self.assertEqual(ctrl.stats['visible_movement_inputs'],2)
        self.assertEqual(ctrl.visible_displacement,2.)
        for winner, utility in [(0,.05),(1,1.),(2,0.)]:
            rollout = ctrl.trajectory(winner)
            self.assertEqual(rollout['obs'].shape,(2,7,130))
            self.assertEqual(rollout['initial_memory'].shape,(7,MEMORY_DIM))
            np.testing.assert_array_equal(rollout['done'],[False,True])
            np.testing.assert_allclose(rollout['rewards'],[0.,utility])

    def test_out_of_mask_actions_cannot_enter_the_game(self):
        class Illegal(ScriptedPolicy):
            def act(self,*args,**kwargs):
                actions, logp, values, state = super().act(*args,**kwargs)
                actions[:] = 7
                return actions, logp, values, state
        ctrl=TeamController(fixture(),1,Illegal(),np.random.default_rng(0),True,4.,record=True)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            ctrl.step(5.)
        self.assertFalse(ctrl.frames)
