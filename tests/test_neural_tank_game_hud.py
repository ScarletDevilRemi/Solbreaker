from pathlib import Path
from importlib.util import find_spec
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from solbreaker.neural_tank_game_hud import owner_hud
from tests.test_neural_tank_room_view import fixture


class GameHudTests(unittest.TestCase):
    def setUp(self):
        self.arena, self.view = fixture()
        self.view.game_hud = True
        self.arena._has_damaged_modules = lambda tank: tank.entity_id == 100
        self.arena.injured_crew = lambda tank: ()
        for eid,tank in self.arena.vehicles.items():
            tank.entity_id = eid
            tank.health, tank.max_health, tank.speed = 240, 1000, -1.
            tank.ammo, tank.reload_at = 9, 0.
            tank.pose.yaw = 0.
            tank.gun = NS(yaw=0., pitch=0.)
            tank.loadout_shells = (3, 10, 4, 5)
            tank.ammo_by_shell = {3: 9, 4: 5}
            tank.shell_id = 3
            tank.consumables = [NS(state_at=lambda now: NS(state=3)), None]

    def test_own_item_controls_and_slot_availability(self):
        hud = np.zeros(48, np.float32)
        tank = self.arena.vehicles[100]
        owner_hud(hud, self.arena, tank, 12.)
        np.testing.assert_allclose(hud[28:37], [1., .24, 1., -.04, 0., 1., 0., 1., 0.])
        np.testing.assert_allclose(hud[37:], [1, 0, 0, .09, .05, 0, -1, 0, 0, 1, 0])
        tank.shell_id = 4
        tank.reload_at = 13.
        owner_hud(hud, self.arena, tank, 12.5)
        self.assertEqual(hud[30], 0.)
        self.assertEqual(list(hud[37:40]), [0, 1, 0])

    def test_personal_marker_freezes_pose_and_health_at_each_observers_own_sighting(self):
        ai = self.arena.training_bots[100]
        ai.visible.add(201)
        ai.known[201] = ((80., 45., 120.), 12.)
        # No live pose, joints, enemy ammo, modules or equipment exist on this test object.
        self.arena.vehicles[201] = NS(descriptor=b'', health=500, max_health=1000)
        rows = self.view.observe(12.).public
        np.testing.assert_allclose(rows[0,7,:5], [1., 20/128, 30/128, .5, 0.])
        self.assertFalse(rows[1:,7,:].any())
        self.arena.vehicles[201].health = 300
        self.assertEqual(self.view.observe(12.).public[0,7,3], .5)
        ally = self.arena.training_bots[101]
        ally.visible.add(201)
        ally.known[201] = ((84., 45., 120.), 12.2)
        self.view.sample(12.2)
        class Hidden:
            def __getattr__(self, key):
                raise AssertionError('Consulted an unsighted vehicle field: '+key)
        self.arena.vehicles[201] = Hidden()
        observations = self.view.observe(12.3)
        np.testing.assert_allclose(observations.public[:2,7,1:5],
                                   [[20/128,30/128,.5,0.], [21/128,30/128,.3,0.]])
        ally.visible.clear()
        self.assertFalse(self.view.observe(12.4).public[1,7].any())
        self.assertFalse(self.view.observe(15.).public[:,7,:].any())

    def test_hp_is_unknown_for_missed_sighting_and_cleared_across_observer_lives(self):
        ai = self.arena.training_bots[100]
        self.view.observe(12.)
        ai.visible.add(201)
        ai.known[201] = ((80.,0.,100.), 12.1)
        # No sample occurred at 12.1. An unsampled sighting provides its saved
        # position but cannot reveal later HP or even the live vehicle descriptor.
        self.arena.vehicles[201] = object()
        unknown = self.view.observe(12.2)
        np.testing.assert_allclose(unknown.public[0,7,:5], [1.,20/128,25/128,0.,1.])
        self.assertEqual(unknown.model_ids[0,8], -1)
        ai.known[201] = ((80.,0.,100.), 12.3)
        self.arena.vehicles[201] = NS(descriptor=b'', health=10, max_health=100)
        self.assertAlmostEqual(self.view.observe(12.3).public[0,7,3], .1)
        owner = self.arena.vehicles[100]
        owner.alive = False
        self.view.sample(12.4)
        owner.alive = True
        self.arena.vehicles[201] = object()
        self.assertFalse(self.view.observe(12.5).visible[0,7])

    @unittest.skipUnless(find_spec('torch'), 'optional PyTorch training dependency')
    def test_v2_roundtrip_keeps_parent_weights_and_zeroes_unavailable_signals(self):
        import torch
        from solbreaker.neural_tank_policy import TankPolicy
        from solbreaker.neural_tank_room_view import tank_actor_step
        obs = self.view.observe(12.)
        model = TankPolicy(seed=11)
        parent = {k:v.clone() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'
            model.save(path)
            self.assertFalse(TankPolicy.load(path).actor.game_hud)
            model.enable_game_hud()
            model.save(path)
            loaded = TankPolicy.load(path)
        self.assertTrue(loaded.actor.game_hud)
        for k,v in parent.items():
            torch.testing.assert_close(loaded.state_dict()[k], v, rtol=0, atol=0)
        h = tank_actor_step(loaded, obs)[0]
        obs.hud[:,28] = 0.
        missing = tank_actor_step(loaded, obs)[0]
        self.assertFalse(torch.equal(h, missing))
        obs.hud[:,29:] = 20000.
        torch.testing.assert_close(missing, tank_actor_step(loaded, obs)[0], rtol=0, atol=0)
