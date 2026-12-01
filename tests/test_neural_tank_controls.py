import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from solbreaker.arena import Arena
from solbreaker.bot_ai import BotDirector, TrainingBot
from solbreaker.neural_tank_controls import CLASSES, HEADS, TankTeamControls
from solbreaker.vehicle_data import Shell


def neutral():
    return np.tile([4, 4, 1, 1, 0, 0, 0, 0], (7, 1))


class TankControlsTests(unittest.TestCase):
    def setUp(self):
        terrain = SimpleNamespace(height=lambda x,z: 0.)
        entries = [dict(id=i+1, nickname=f'Seat {i}', team=1+i//7) for i in range(14)]
        shell = Shell(1, 76., 100., (50., 50.), 0., None, 100., 0., 250.)
        a = self.arena = Arena(entries, b'', terrain, solo=False, now=10., shell=shell,
                               room_mode='encounter', use_local_bot_policy=False)
        self.addCleanup(a.close)
        for e in entries:
            a.ready(e['id'], 10.)
        a.players.clear()
        for v in a.vehicles.values():
            v.account_id = None
            v.loadout_shells = (1, 10, 2, 10)
            v.ammo_by_shell = {1:10, 2:10}
            v.selected_shell = 1
            v.clip = 1
            a.training_bots[v.entity_id] = TrainingBot(v.entity_id)
        self.director = a.bot_director = BotDirector(a, use_local_policy=False)

    def tick(self, i):
        self.arena.step(10. + self.arena.STEP*i)

    @unittest.skipUnless(find_spec('torch'), 'optional neural training dependency')
    def test_categories_match_the_optional_actor(self):
        from solbreaker.neural_tank_policy import FAST_CLASSES, FAST_HEADS
        self.assertEqual((HEADS, CLASSES), (FAST_HEADS, FAST_CLASSES))

    def test_native_commands_and_stock_exclusion_in_contact(self):
        pressed = neutral()
        pressed[0] = [8, 8, 2, 2, 1, 1, 2, 3]
        selected = []
        def action(c, now):
            if self.arena.step_count in (1, 7):
                c.apply(pressed)
            selected.append(set(self.arena.training_bots[c.entity_ids[0]].visible))
        owner = TankTeamControls(self.director, 1, action)
        other = TankTeamControls(self.director, 2, lambda c, now: c.apply(neutral()))
        self.director._decide = Mock(side_effect=AssertionError('stock movement overwrote a player'))
        self.arena._training_bot_fire = Mock(side_effect=AssertionError('stock fire overwrote a player'))
        self.arena.autoaim = Mock(side_effect=AssertionError('unexpected target lock'))
        for i in range(1, 12):
            self.tick(i)
        vehicle = self.arena.vehicles[owner.entity_ids[0]]
        self.assertTrue(any(selected))
        self.assertFalse(vehicle.autoaim_target)
        self.assertIsNone(vehicle.gun.point)
        self.assertEqual(vehicle.flags, TrainingBot.FORWARD | TrainingBot.RIGHT)
        self.assertGreater(vehicle.gun.yaw, 0.)
        self.assertGreater(vehicle.gun.pitch, 0.)
        self.assertEqual(vehicle.selected_shell, 2)
        self.assertEqual(owner.activity()['actual_shots'], 1)
        counts = owner.activity()['totals']
        self.assertEqual((counts['fire_presses'], counts['accepted_fire_presses']), (2, 1))
        self.assertEqual((counts['ammo_switches'], counts['absent_supply_slots']), (1, 2))
        self.assertEqual(counts['masked_zoom_requests'], 2)
        self.assertFalse(owner.supported['zoom'])
        self.assertEqual(other.activity()['actual_shots'], 0)
        shot_events = [e.actor for e in self.arena.drain_events() if e.kind=='shot']
        self.assertEqual(shot_events, [vehicle.entity_id])

    def test_exclusive_slot_preserves_other_thirteen_and_no_press_means_no_fire(self):
        def action(c,now):
            c.apply(neutral())
        owner = TankTeamControls(self.director, 1, action, slots=(3,))
        mine = owner.entity_ids[3]
        self.director._decide = Mock()
        self.arena._training_bot_fire = Mock()
        for i in range(1, 5):
            self.tick(i)
        decided = {call.args[0].entity_id for call in self.director._decide.call_args_list}
        offered = {call.args[0].entity_id for call in self.arena._training_bot_fire.call_args_list}
        self.assertEqual(decided, set(self.arena.vehicles) - {mine})
        self.assertEqual(offered, decided)
        self.assertEqual(owner.activity()['actual_shots'], 0)
        self.assertEqual(self.director.direct_control_entities, {mine})
        self.assertEqual(sum(v.account_id is not None for v in self.arena.vehicles.values()), 1)

    def test_invalid_batch_is_atomic_and_a_tick_cannot_be_applied_twice(self):
        def action(c, now):
            bad = neutral()
            bad[6,7] = 4
            with self.assertRaises(ValueError):
                c.apply(bad)
            with self.assertRaises(ValueError):
                c.apply(neutral().astype(float))
            self.assertEqual(c.batches, 0)
            c.apply(neutral())
            with self.assertRaises(RuntimeError):
                c.apply(neutral())
        owner = TankTeamControls(self.director, 1, action)
        with self.assertRaisesRegex(ValueError, 'owner'):
            TankTeamControls(self.director, 1, action)
        with self.assertRaisesRegex(RuntimeError, 'callback'):
            owner.apply(neutral())
        self.tick(1)
        self.assertEqual(owner.batches, 1)

    def test_existing_player_disallows_local_installation_without_changing_any_seat(self):
        self.arena.players[999] = object()
        with self.assertRaisesRegex(ValueError, 'owner'):
            TankTeamControls(self.director, 1, lambda c,now:None)
        self.assertFalse(self.director.direct_control_entities)
        self.assertTrue(all(v.account_id is None for v in self.arena.vehicles.values()))
