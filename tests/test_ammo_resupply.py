"""Default and migrated automatic ammunition replenishment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree.ElementTree import fromstring

from solbreaker.entities import BattleResult
from solbreaker.garage import AMMO_AUTO_RESUPPLY, GarageStore
from solbreaker.storage import AccountStore
from solbreaker.tech_tree import _ammo_layout
from solbreaker.vehicle_data import VehicleConfiguration, load_ammunition, load_crew


class VehicleResourceTests(unittest.TestCase):
    def test_role_outside_a_crew_holder_stays_unassigned(self):
        vehicle = b'<r><crew><commander/><driver/>radioman<loader>gunner</loader></crew></r>'
        resources = {'nations.xml.dvpl': b'<r><usa/></r>', 'list.xml.dvpl': b'<r><test/></r>',
                     'test.xml.dvpl': vehicle}
        with TemporaryDirectory() as temporary, \
             patch('solbreaker.vehicle_data.read', side_effect=lambda path: resources[path.name]):
            crew = load_crew(Path(temporary), 'usa', 'test')
        self.assertEqual(crew, (('commander', ('commander',)), ('driver', ('driver',)),
                                ('loader', ('loader', 'gunner'))))


    def test_named_shell_and_inline_gun_shot_have_the_same_flight_and_supply(self):
        flight = ('<piercingPower>2 1</piercingPower><speed>10</speed><gravity>3</gravity>'
                  '<maxDistance>25</maxDistance><defaultPortion>1</defaultPortion>')
        stock = VehicleConfiguration(turret='tower', gun='main')
        for on_shell in (False, True):
            with self.subTest(on_shell=on_shell), TemporaryDirectory() as directory:
                game = Path(directory)
                vehicle = ('<vehicle><turrets0><tower><guns><main>shared</main></guns></tower></turrets0>'
                           '<chassis><tracks/></chassis><engines><engine/></engines>'
                           '<fuelTanks><tank/></fuelTanks><radios><radio/></radios></vehicle>')
                shells = ('<root><round><id>1</id><price>0</price><kind>ARMOR_PIERCING</kind>'
                          '<caliber>10</caliber><damage><armor>20</armor><devices>5</devices></damage>'
                          + (flight if on_shell else '') + '</round></root>')
                guns = ('<root><shared><main><maxAmmo>10</maxAmmo><shots><round>'
                        + ('' if on_shell else flight) + '</round></shots></main></shared></root>')
                resources = {'nations.xml.dvpl': '<r><usa><id>0</id></usa></r>',
                             'list.xml.dvpl': '<r><test/></r>', 'test.xml.dvpl': vehicle,
                             'guns.xml.dvpl': guns, 'shells.xml.dvpl': shells,
                             'turrets.xml.dvpl': '<r><ids><tower>1</tower></ids></r>'}
                def read(path):
                    return resources[path.name].encode()
                with patch('solbreaker.vehicle_data.read', side_effect=read), \
                     patch('solbreaker.tech_tree.read', side_effect=read):
                    spec, = load_ammunition(game, 'usa', 'test', stock)
                    self.assertEqual((spec.penetration, spec.speed, spec.gravity, spec.max_distance,
                                      spec.default_portion), ((2., 1.), 10., 3., 25., 1.))
                    layout = _ammo_layout(game, 'usa', 0, 'test', fromstring(vehicle), stock, stock)
                    self.assertEqual(layout[-1], (1.,))


class AmmoResupplyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = AccountStore(Path(temporary.name))
        self.addCleanup(self.store.close)
        self.descriptor = (b'\x01\x01'+bytes(13)).hex()
        self.shells = [10, 4, 266, 2]
        with self.store.db:
            self.store.db.execute('UPDATE accounts SET inventory=? WHERE id=1', (
                json.dumps(dict(descriptor=self.descriptor, shells=self.shells)),))
        self.garage = GarageStore(self.store)
        self.garage.ensure(1)

    def vehicle(self, inventory_id=1):
        return next(v for v in self.garage.snapshot(1)['vehicles'] if v['id'] == inventory_id)

    def record(self, result_id, initial, remaining):
        battle = BattleResult(result_id, 1, False, 2, 0, 0, 'test', 1)
        return self.store.record(battle, inventory_id=1, ammo=dict(
            expected_descriptor=self.descriptor, initial=initial, remaining=remaining,
            allowed_shells=[10, 266], capacity=6, layout_key=(3, 4),
            prices={10: ((50, 0), (50, 0), 25), 266: ((0, 5), (200, 0), 100)}))

    def test_first_battle_refills_default_loadout_and_keeps_gold(self):
        self.assertEqual(self.vehicle()['ammo_settings'], AMMO_AUTO_RESUPPLY)
        progress = self.store.get(1).progress
        result = self.record('first', self.shells, {10: 3, 266: 1})
        self.assertEqual(result['ammo']['refill'], 'refilled')
        self.assertEqual(result['ammo']['cost'], [250, 0])
        self.assertEqual(self.vehicle()['shells'], self.shells)
        self.assertEqual(self.vehicle()['ammo_layouts'][0]['shells'], [10, 4, -266, 2])
        self.assertEqual(self.store.get(1).progress['credits'], progress['credits'] + result['credits'] - 250)
        self.assertEqual(self.store.get(1).progress['gold'], progress['gold'])
        self.assertIsNone(self.record('first', self.shells, {10: 3, 266: 1}))

    def test_legacy_flags_migrate_once_and_new_tanks_inherit_default(self):
        self.garage.set_ammo_setting(1, 1, AMMO_AUTO_RESUPPLY, False)
        self.garage.set_ammo_setting(1, 1, 8, True)
        with self.store.db:
            self.store.db.execute('PRAGMA user_version=0')
        self.garage = GarageStore(self.store)
        self.assertEqual(self.vehicle()['ammo_settings'], 8 | AMMO_AUTO_RESUPPLY)
        self.garage.set_ammo_setting(1, 1, AMMO_AUTO_RESUPPLY, False)
        self.garage = GarageStore(self.store)
        self.assertEqual(self.vehicle()['ammo_settings'], 8)
        result = self.record('disabled', self.shells, {10: 3, 266: 1})
        self.assertEqual(result['ammo']['refill'], 'disabled')
        self.assertEqual(self.vehicle()['shells'], [10, 3, 266, 1])

        descriptor = (b'\x01\x02'+bytes(13)).hex()
        self.garage.grant_vehicle(1, 513, dict(descriptor=descriptor, shells=self.shells))
        self.assertEqual(self.vehicle(2)['ammo_settings'], AMMO_AUTO_RESUPPLY)
