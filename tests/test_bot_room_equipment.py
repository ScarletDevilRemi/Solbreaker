import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

from solbreaker.arena import Arena
from solbreaker.bot_elo_matches import CONSUMABLES, _equipped
from solbreaker.bot_roster import BotVehicle, TOP, _bot_vehicle
from solbreaker.bot_room_equipment import _gear, _rack
from solbreaker.bot_training_cli import serve_policies


class RoomEquipmentTests(unittest.TestCase):
    def game(self):
        manifest = Path(__file__).resolve().parents[1] / 'data/manifest.json'
        if manifest.is_file():
            game = Path(json.loads(manifest.read_bytes())['game'])
            if (game / 'Data/XML/item_defs/vehicles').is_dir():
                return game
        self.skipTest('Installed game resources unavailable')

    def test_partial_gun_catalog_uses_supported_xml_portions_and_conserves_capacity(self):
        shells = [N(compact_id=i, default_portion=p, price_gold=0, kind='ordinary')
                  for i, p in ((20, .6), (21, .1), (22, .3))]
        weapon = N(ammunition=shells, shells=(shells[0], shells[2]), ammo=12)
        self.assertEqual(_rack(weapon), (20, 8, 22, 4))
        weapon.ammunition = ()
        self.assertEqual(_rack(weapon), (20, 12))

    def test_installed_low_tier_and_autoloader_use_only_legal_slots(self):
        game = self.game()
        low = _bot_vehicle(game, 'usa', 'M2_lt', TOP)
        tank, rack, active = _gear(game, low)
        self.assertEqual(sum(rack[1::2]), low.weapon.ammo)
        self.assertEqual(tuple(slot.tag for slot in active), ('largeRecoverkit',))
        self.assertFalse(tank.provisions)
        loader = _bot_vehicle(game, 'france', 'AMX_50B', TOP)
        tank, _, active = _gear(game, loader)
        self.assertEqual([slot.tag for slot in active if slot], ['largeRepairkit', 'largeRecoverkit'])
        self.assertEqual(len(tank.optional_devices), 8)

    def test_encounter_freezes_gear_for_both_bot_teams_and_keeps_human_rack(self):
        game = self.game()
        raw = _bot_vehicle(game, 'japan', 'ST_B1', TOP)
        rated = _equipped(game, 'japan', 'ST_B1')
        # A custom room can mirror a human's already-calibrated vehicle.
        # Deriving the bot recipe must begin from the same raw modules.
        self.assertEqual(_gear(game, rated.definition), (rated.definition, rated.rack, rated.consumables))
        host = N(definition=raw, armor=N(shell=raw.weapon.shells[0]))
        human_shell = raw.weapon.shells[0].compact_id
        accounts = [dict(id=1, nickname='Test player', team=1, shells=(human_shell, 3))]
        roster = tuple(BotVehicle(team, slot, raw, 'mediumTank') for team in (2, 1)
                       for slot in range(team == 1, 7))
        def make(rows, **options):
            arena = Arena(accounts, raw.descriptor, N(height=lambda x,z:0.), host,
                          solo=False, now=10., bot_game=game, bot_roster=rows, build_world=False,
                          **options)
            self.addCleanup(arena.close)
            return arena
        def snapshot(arena):
            return {eid: (v.descriptor, v.max_health, v.ammo_by_shell,
                          tuple(s.spec.tag if s else None for s in v.consumables))
                    for eid, v in arena.vehicles.items()}

        with patch.dict(os.environ, {'SOLBREAKER_BOT_MATCH_STRATEGY': 'capture-support'}):
            mirror = make(roster)
            owner = make(pickle.loads(pickle.dumps(mirror.bot_roster)))
            self.assertEqual(snapshot(mirror), snapshot(owner))
            self.assertEqual(len(owner.training_bots), 13)
            player = owner.vehicle_for(1)
            self.assertIs(player.definition, raw)
            self.assertEqual((player.ammo, player.consumables), (3, ()))
            for eid in owner.training_bots:
                tank = owner.vehicles[eid]
                self.assertEqual(tank.definition, rated.definition)
                self.assertEqual(tank.loadout_shells, rated.rack)
                self.assertEqual(tuple(s.spec.tag for s in tank.consumables), CONSUMABLES)
                self.assertIsNot(tank.consumables[0], mirror.vehicles[eid].consumables[0])
            tank = owner.vehicles[next(iter(owner.training_bots))]
            owner.ready(1, 10.)
            self.assertTrue(owner.select_vehicle_shell(tank, 0, rated.rack[2]))
            self.assertTrue(owner._activate_consumable(tank, tank.consumables[0], 10.))
            self.assertEqual(tank.consumables[0].uses, 1)
            self.assertEqual(mirror.vehicles[tank.entity_id].consumables[0].uses, 0)
            for options in ({'use_local_bot_policy': False}, {'room_mode': 'elimination'}):
                ordinary = make(roster, **options)
                self.assertTrue(all(ordinary.vehicles[e].definition is raw and
                                    not ordinary.vehicles[e].consumables for e in ordinary.training_bots))
        with patch.dict(os.environ, {'SOLBREAKER_BOT_MATCH_STRATEGY': ''}):
            ordinary = make(roster)
            self.assertTrue(all(not ordinary.vehicles[e].loadout_shells for e in ordinary.training_bots))

    def test_practice_room_equips_npcs_and_preserves_human_rack(self):
        game = self.game()
        raw = _bot_vehicle(game, 'usa', 'M48A1', TOP)
        fitted, _, _ = _gear(game, raw, mixed_room=True)
        self.assertEqual(len(fitted.optional_devices), 9)
        self.assertEqual(len(fitted.provisions), 3)
        self.assertEqual(_gear(game, fitted, mixed_room=True)[0], fitted)
        low = _bot_vehicle(game, 'usa', 'M2_lt', TOP)
        self.assertIs(_gear(game, low, mixed_room=True)[0], low)
        shell = raw.weapon.shells[0].compact_id
        account = dict(id=2, nickname='Local', team=1, shells=(shell, 2))
        host = N(definition=raw, armor=N(shell=raw.weapon.shells[0]))
        roster = tuple(BotVehicle(team, slot, raw, 'mediumTank') for team in (2, 1)
                       for slot in range(team == 1, 7))

        def make(rows, **kwargs):
            arena = Arena([account], raw.descriptor, N(height=lambda x,z:0.), host,
                          solo=False, now=0., bot_game=game, bot_roster=rows, build_world=False,
                          **kwargs)
            self.addCleanup(arena.close)
            return arena

        with patch.dict(os.environ, {'SOLBREAKER_COMBAT_ROSTER_POLICY': 'frozen.npz',
                                     'SOLBREAKER_BOT_MATCH_STRATEGY': ''}):
            mirror = make(roster)
            owner = make(pickle.loads(pickle.dumps(mirror.bot_roster)))
            for arena in (mirror, owner):
                player = arena.vehicle_for(2)
                self.assertEqual((player.ammo, player.consumables), (2, ()))
                self.assertEqual(len(arena.training_bots), 13)
                for eid in arena.training_bots:
                    v = arena.vehicles[eid]
                    self.assertEqual(v.definition, fitted)
                    self.assertEqual(v.max_health, fitted.health)
                    self.assertEqual(v.camouflage, owner.vehicles[eid].camouflage)
                    self.assertGreater(v.camouflage, 0)
                    self.assertEqual(sum(v.ammo_by_shell.values()), raw.weapon.ammo)
                    self.assertEqual(set(v.ammo_by_shell), {s.compact_id for s in raw.weapon.shells})
                    self.assertGreater(min(v.ammo_by_shell.values()), 0)
                    self.assertIn('largeRepairkit', [s.spec.tag for s in v.consumables if s])
                    self.assertTrue(all(not s.uses for s in v.consumables if s))
            for small in (make(roster[:-1]), make(roster, use_local_bot_policy=False),
                          make(roster, room_mode='elimination')):
                self.assertTrue(all(not small.vehicles[e].loadout_shells for e in small.training_bots))
                self.assertTrue(all(small.vehicles[e].camouflage == 0 for e in small.training_bots))
        with patch.dict(os.environ, {'SOLBREAKER_COMBAT_ROSTER_POLICY': '',
                                     'SOLBREAKER_PRACTICE_FITTINGS': '0',
                                     'SOLBREAKER_BOT_MATCH_STRATEGY': ''}):
            with serve_policies(practice_fittings=True):
                stock_team = make(roster)
                self.assertTrue(all(stock_team.vehicles[e].definition == fitted for e in stock_team.training_bots))
            self.assertEqual(os.environ['SOLBREAKER_PRACTICE_FITTINGS'], '0')
