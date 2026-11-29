import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from solbreaker import bot_replay_loadouts as loadouts
from solbreaker.replay_inspector import ReplayError
from solbreaker.vehicle_data import VehicleConfiguration


def vehicle(entity, name, team, descriptor):
    public = bytes([len(name)]) + name + bytes([len(descriptor)]) + descriptor + struct.pack('<BI', team, 0)
    props = b'\x06\0\0\1\1\2\0\0\3\x64\0\4\0\0\5' + public
    return struct.pack('<IH32xI', entity, 2, len(props)) + props


def method(index, value, entity=50):
    return struct.pack('<III', entity, index, len(value)) + value


def period(value):
    return method(48, bytes([3, 4, 26, 2, 8, value]))


def descriptor(radio=17, gun=41):
    return struct.pack('<2B6HB', 1, 7, 20, 31, 15, radio, 9, gun, 0)


def tank(raw):
    shells = [SimpleNamespace(compact_id=1, damage=100, tag='standard'),
              SimpleNamespace(compact_id=2, damage=80, tag='alternate')]
    return SimpleNamespace(nation='example', name='testVehicle', radio=SimpleNamespace(ident=17),
                           gun=SimpleNamespace(ident=struct.unpack_from('<H', raw, 12)[0]), configuration=VehicleConfiguration(),
                           descriptor=raw, weapon=SimpleNamespace(shells=shells, ammunition=shells, ammo=40),
                           health=700)


class RecordedEquipmentTests(unittest.TestCase):
    def observations(self):
        raw = descriptor()
        rows = [(0, 0, struct.pack('<IHI', 50, 1, 16) + b'\3one' + struct.pack('<QI', 9, 4)),
                (1, .1, bytes(36) + struct.pack('<IBI', 5, 2, 13)), (8, .1, period(1)),
                (5, .1, vehicle(13, b'one', 2, raw)), (5, .2, vehicle(10, b'two', 1, raw)),
                (8, .3, period(2)), (8, .4, method(7, struct.pack('<BI', 0, 1))),
                (8, .4, method(17, struct.pack('<BIHBhh', 10, 1, 33, 0, 0, 0))),
                (8, .4, method(17, struct.pack('<BIHBhh', 10, 2, 7, 0, 0, 0))),
                (8, .5, period(3)), (8, .6, method(7, struct.pack('<BI', 0, 2))),
                (8, .7, method(17, struct.pack('<BIHBhh', 10, 2, 3, 0, 0, 0))),
                (8, .8, period(4))]
        meta = dict(version='11.22.0_apple', arenaBonusType=1, mapName='example', arenaUniqueId='9',
                    playerName='one', mapId=4)
        public = {13: (2, 1793), 10: (1, 1793)}
        return rows, meta, public

    def test_slot_assignment_starts_with_the_initial_rack_only(self):
        rows, meta, public = self.observations()
        with patch.object(loadouts, 'iter_records', return_value=rows):
            result = loadouts.recorded_equipment(meta, b'', public, dict(owner_slot=[2, 0]))
        self.assertEqual(result, dict(teams={1: [descriptor()], 2: [descriptor()]}, rack={1: 33, 2: 7}, selected=1))

    def test_reject_different_team_and_recorder_slot(self):
        rows, meta, public = self.observations()
        for roster, seat in ((public, [1, 0]), ({**public, 13: (1,1793)}, [2, 0])):
            with patch.object(loadouts, 'iter_records', return_value=rows), self.assertRaises(ReplayError):
                loadouts.recorded_equipment(meta, b'', roster, dict(owner_slot=seat))

    def test_conflicting_modules_are_ambiguous_even_if_original_reappears(self):
        rows, meta, public = self.observations()
        rows.insert(-1, (5, .7, vehicle(13, b'one', 2, descriptor(gun=42))))
        rows.insert(-1, (5, .8, vehicle(13, b'one', 2, descriptor())))
        with patch.object(loadouts, 'iter_records', return_value=rows):
            result = loadouts.recorded_equipment(meta, b'', public, dict(owner_slot=[2, 0]))
        self.assertEqual(result['teams'][2], [None])

    def test_only_single_catalog_radio_may_replace_zero(self):
        stock, installed = tank(descriptor()), tank(descriptor(gun=42))
        with (patch.object(loadouts, 'lookup_vehicle') as lookup,
              patch.object(loadouts, 'descriptor_configuration', return_value=(None, Mock(), None)) as decoder,
              patch.object(loadouts, 'load_battle_vehicle', return_value=installed),
              patch.object(loadouts, 'battle_geometry_issue', return_value=None)):
            lookup.return_value.modules = [SimpleNamespace(slot='radio', ident=17)]
            definition, ammo, info = loadouts.resolve_slot('game', stock, descriptor(radio=0,gun=42),
                                                           rack={1: 33, 2: 7}, selected=1)
            self.assertIs(definition, installed)
            decoder.assert_called_once_with('game', descriptor(gun=42).hex())
            self.assertTrue(info['gun_changed'])
            self.assertEqual(info['modules'], 'verified_except_single_catalog_radio')
            self.assertEqual(ammo, ((1,33,2,7), 1))
            lookup.return_value.modules.append(SimpleNamespace(slot='radio', ident=18))
            definition, ammo, info = loadouts.resolve_slot('game', stock, descriptor(radio=0,gun=42),
                                                           rack={1: 33, 2: 7}, selected=1)
            self.assertIs(definition, stock)
            self.assertIsNone(ammo)
            self.assertEqual(info['modules'], 'stock_ambiguous_radio')

    def test_incomplete_and_invalid_racks_keep_same_verified_modules(self):
        stock = tank(descriptor())
        for rack, selected in ((None, None), ({1: 30}, 1), ({1: 40, 2: 1}, 1), ({1: 0, 2: 10}, 1),
                               ({1: 30, 2: 10}, 3)):
            definition, ammunition, info = loadouts.resolve_slot('game', stock, descriptor(), rack=rack, selected=selected)
            self.assertEqual(info['modules'], 'verified')
            self.assertIs(definition, stock)
            self.assertIsNone(ammunition)
            self.assertTrue(info['ammunition'].startswith('stock_'))

    def test_selected_alternative_round_preserves_verified_descriptor_and_rack(self):
        stock, alternate = tank(descriptor()), tank(descriptor())
        alternate.weapon.shells = alternate.weapon.shells[::-1]
        with patch.object(loadouts, 'load_battle_vehicle', return_value=alternate) as select:
            model, rack, details = loadouts.resolve_slot('game', stock, descriptor(), rack={1: 31, 2: 9}, selected=2)
        self.assertEqual(select.call_args.args[-1].shell, 'alternate')
        self.assertIs(model, alternate)
        self.assertEqual(rack, ((1, 31, 2, 9), 2))
        self.assertEqual(details['configured_start_damage'], 80)
        self.assertFalse(details['modules_changed'])
