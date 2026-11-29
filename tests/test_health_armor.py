"""Titan H-Nd HP-controlled screens through battle admission and arena updates."""
from dataclasses import replace
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from solbreaker import battle, sandbox
from solbreaker.arena import Arena
from solbreaker.arena_owner_game import snapshot
from solbreaker.arena_owner_service import ArenaOwnerService
from solbreaker.armor import (MovableArmorStateSnapshot, load_movable_armor_geometry,
                             load_playable_vehicle)
from solbreaker.bot_roster import BotVehicle, stock_vehicle
from solbreaker.consumables import ConsumableSpec, ConsumableState
from solbreaker.vehicle_data import TITAN_HND, ArmorState, ArmorStateCondition, ArmorStatesController, load_vehicle


HIGH = MovableArmorStateSnapshot(((0, True), (1, False)))
LOW = MovableArmorStateSnapshot(((0, False), (1, True)))


def titan():
    states = tuple(
        ArmorState(ident, (f'gun_01.armor_{material}', f'hull.armor_{material}'),
                   'health', None, ArmorStateCondition(op, 50), ident == 0)
        for ident, material, op in ((0, 13, 'more'), (1, 14, 'less')))
    return SimpleNamespace(nation=TITAN_HND[0], name=TITAN_HND[1], descriptor=b'tank',
                           health=1500, armor_states_controller=ArmorStatesController(states),
                           weapon=SimpleNamespace(shells=(), ammunition=(), clip=1, ammo=32, reload=1.),
                           aiming=None)


class HealthArmorTests(TestCase):
    def make_arena(self, definition=None, **options):
        definition = definition or titan()
        scene = SimpleNamespace(definition=definition,
                                armor=SimpleNamespace(shell=None, health=definition.health))
        arena = Arena([dict(id=1, nickname='One'), dict(id=2, nickname='Two')],
                      definition.descriptor, SimpleNamespace(height=lambda x, z: 0.), scene,
                      build_world=False, solo=False, now=10., **options)
        self.addCleanup(arena.close)
        return arena

    def test_threshold_crossings_use_current_max_and_frozen_property_events(self):
        arena = self.make_arena()
        shooter, target = arena.vehicles.values()
        self.assertEqual(shooter.movable_armor_state, HIGH)
        self.assertEqual(target.movable_armor_state, HIGH)
        target.max_health = target.health = 2000
        for amount, expected in ((999, HIGH), (1, LOW), (1, LOW)):
            self.assertEqual(arena._damage_health(target, amount, shooter.entity_id, 10., shell_hit=True), amount)
            self.assertEqual(target.movable_armor_state, expected)
        self.assertEqual(arena._heal_health(shooter, target, 1), 1)
        self.assertEqual(target.movable_armor_state, LOW)
        self.assertEqual(arena._heal_health(shooter, target, 1), 1)
        self.assertEqual(target.movable_armor_state, HIGH)
        arena._sync_movable_armor(target, 10. + arena.STEP)
        changes = [event for event in arena.drain_events() if event.kind == 'armor_states']
        self.assertEqual([(e.actor, e.data['states'], e.data['at']) for e in changes],
                         [(target.entity_id, LOW, 10.), (target.entity_id, HIGH, 10.)])
        expected = b''.join(battle.movable_armor_states_message(target, state) for state in (LOW, HIGH))
        for observer in arena.players.values():
            self.assertEqual(battle.event_messages(arena, observer, changes), expected)
        self.assertEqual(shooter.movable_armor_state, HIGH)

    def test_odd_maximum_and_sandbox_restoration(self):
        arena = self.make_arena(sandbox_enabled=True)
        target = arena.vehicle_for(1)
        target.max_health = target.health = 1501
        for amount, expected in ((750, HIGH), (1, LOW)):
            arena._damage_health(target, amount, None, 10., shell_hit=False)
            self.assertEqual(target.movable_armor_state, expected)
        arena.ready(1, 10.)
        arena.ready(2, 10.)
        arena.sandbox_control(1, sandbox.Control(sandbox.token(arena), 1, sandbox.RESTORE_HP, 0, 0., 0., 0.))
        self.assertEqual(target.health, 1501)
        self.assertEqual(target.movable_armor_state, HIGH)

    def test_bot_target_and_parent_mirror_derive_states_independently(self):
        definition = titan()
        roster = (BotVehicle(2, 1, definition, 'heavyTank'),)
        ordinary = titan()
        ordinary.name, ordinary.armor_states_controller = 'Ordinary', None
        owner = self.make_arena(ordinary, bot_roster=roster)
        mirror = self.make_arena(ordinary, bot_roster=roster, result_id=owner.result_id)
        entity = next(iter(owner.training_bots))
        bot = owner.vehicles[entity]
        self.assertEqual(bot.movable_armor_state, HIGH)
        self.assertIsNone(owner.vehicle_for(1).movable_armor_state)
        owner.practice_slots.add(entity)
        owner._damage_health(bot, bot.max_health // 2, owner.vehicle_for(1).entity_id, 10., shell_hit=True)
        self.assertEqual(bot.movable_armor_state, LOW)
        state = snapshot(owner, owner.drain_events())
        ArenaOwnerService(Mock())._observe(SimpleNamespace(arena=mirror),
                                           SimpleNamespace(arena_id=owner.result_id, state=state))
        self.assertEqual(mirror.vehicles[entity].movable_armor_state, LOW)
        self.assertFalse(mirror.drain_events())

    def test_other_health_controllers_still_require_their_own_verified_rule(self):
        definition = titan()
        high, low = definition.armor_states_controller.states
        fixed = replace(low, kind='default', enabled=False, condition=None)
        cases = (
            ('AnotherTank', (high, low)),
            (TITAN_HND[1], (high, replace(low, condition=ArmorStateCondition('less', 49)))),
            (TITAN_HND[1], (replace(high, is_default=False), replace(low, is_default=True))),
            (TITAN_HND[1], (high, fixed)),
            (TITAN_HND[1], (high, low, replace(low, ident=2))),
        )
        for name, states in cases:
            with self.subTest(name=name, states=states):
                definition.name, definition.armor_states_controller = name, ArmorStatesController(states)
                with patch('solbreaker.armor.load_battle_vehicle', return_value=definition):
                    with self.assertRaisesRegex(ValueError, 'Unsupported health-triggered'):
                        load_playable_vehicle(Path('.'), definition.nation, name)
                with self.assertRaisesRegex(ValueError, 'Unsupported health-triggered'):
                    self.make_arena(definition)

    def test_equipment_controlled_armor_remains_independent_of_health(self):
        spec = ConsumableSpec('armorMover', 73, (73 << 8) | 251, 5., 30.,
                              armor_activate_state=1, armor_deactivate_state=0)
        definition = titan()
        definition.name = 'EquipmentTank'
        definition.armor_states_controller = ArmorStatesController(tuple(
            replace(row, kind='default', enabled=row.is_default, condition=None)
            for row in definition.armor_states_controller.states))
        arena = self.make_arena(definition)
        target = arena.vehicle_for(2)
        arena._damage_health(target, target.max_health // 2, None, 10., shell_hit=False)
        self.assertEqual(target.movable_armor_state, HIGH)
        slot = ConsumableState(spec)
        target.consumables = (slot,)
        self.assertTrue(slot.activate(10.))
        arena._sync_movable_armor(target, 10.)
        self.assertEqual(target.movable_armor_state, LOW)
        arena._sync_movable_armor(target, 15.)
        self.assertEqual(target.movable_armor_state, HIGH)

        health_arena = self.make_arena()
        health_tank = health_arena.vehicle_for(1)
        health_tank.consumables = (ConsumableState(spec),)
        with self.assertRaisesRegex(ValueError, 'cannot equip'):
            health_arena._movable_armor_snapshot_at(health_tank, 10.)

    @skipUnless(os.environ.get('SOLBREAKER_TEST_GAME'), 'set SOLBREAKER_TEST_GAME to installed game resources')
    def test_installed_titan_geometry_and_bot_admission(self):
        from solbreaker.progression import ProgressionService

        game = Path(os.environ['SOLBREAKER_TEST_GAME'])
        definition = load_playable_vehicle(game, *TITAN_HND)
        self.assertEqual(load_vehicle(game, *TITAN_HND), definition)
        self.assertEqual(stock_vehicle(game, *TITAN_HND), definition)
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        garage = ProgressionService(SimpleNamespace(db=db), game)
        stock = garage.definition_for(int.from_bytes(definition.descriptor[:2], 'little'))
        self.assertEqual(stock.descriptor, definition.descriptor)
        inventory = stock.inventory
        self.assertEqual(garage.battle_definition(inventory['descriptor'], inventory['shells']).descriptor,
                         definition.descriptor)
        geometry = load_movable_armor_geometry(game, *TITAN_HND)
        for state, material in ((HIGH, 13), (LOW, 14)):
            self.assertEqual({(part.owner, part.material) for part in geometry.parts_for_snapshot(state)},
                             {('gun_01', material), ('hull', material)})

    @skipUnless(os.environ.get('SOLBREAKER_TEST_GAME'), 'set SOLBREAKER_TEST_GAME to installed game resources')
    def test_installed_fixed_step_respawn_and_training_return(self):
        from solbreaker.collision import CollisionScene
        from solbreaker.map_catalog import load_map_spec
        from solbreaker.terrain import MapTerrain
        from solbreaker.training_config import RoomBattleSettings

        game = Path(os.environ['SOLBREAKER_TEST_GAME'])
        definition = load_playable_vehicle(game, *TITAN_HND)
        spec = load_map_spec(game, 'rudniki')
        terrain = MapTerrain(game, spec)
        scene = CollisionScene(game, definition, spec, terrain=terrain)
        self.addCleanup(scene.close)
        scene.prepare(terrain)
        arena = Arena([dict(id=1, nickname='One'), dict(id=2, nickname='Two')],
                      definition.descriptor, terrain, scene, map_spec=spec, solo=False, now=10.,
                      room_settings=RoomBattleSettings(unlimited_lives=True))
        self.addCleanup(arena.close)
        arena.ready(1, 10.)
        arena.ready(2, 10.)
        target = arena.vehicle_for(2)
        entity = target.entity_id
        self.assertEqual((target.health, target.max_health, target.movable_armor_state),
                         (definition.health, definition.health, HIGH))
        arena._damage_health(target, target.health // 2, None, 10., shell_hit=False)
        arena.step(10. + arena.STEP)
        self.assertEqual(target.movable_armor_state, LOW)
        self.assertIn(battle.movable_armor_states_message(target, LOW),
                      battle.reconnect_message_parts(arena, arena.players[2]))
        self.assertEqual([e.data['states'] for e in arena.drain_events() if e.kind == 'armor_states'], [LOW])

        arena._damage_health(target, target.health, None, arena.simulation_time, shell_hit=False)
        arena._advance_respawns(arena.respawn_at[entity])
        target = arena.vehicle_for(2)
        self.assertEqual((target.health, target.movable_armor_state), (target.max_health, HIGH))
        self.assertIn(battle.movable_armor_states_message(target, HIGH),
                      battle.event_messages(arena, arena.players[1], arena.drain_events()))

        # A living seat in a limited-life room preserves its HP fraction across a tank swap.
        arena.unlimited_lives = False
        arena._damage_health(target, target.health // 2, None, arena.simulation_time, shell_hit=False)
        arena.reserve_training_seat(2)
        shell = definition.weapon.shells[0].compact_id
        arena.reenter_training(2, scene, (shell, 1), ())
        target = arena.vehicle_for(2)
        self.assertEqual((target.health, target.movable_armor_state), (target.max_health // 2, LOW))
        self.assertIn(battle.movable_armor_states_message(target, LOW),
                      battle.reconnect_message_parts(arena, arena.players[2]))
