from pathlib import Path
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from solbreaker.tier_x_fittings import resolve_fitting, _profiles, _resolve
from tools.build_tier_x_fittings import equipment


class TierXFittingsTests(unittest.TestCase):
    def test_repeated_entity_layout_requires_real_vector_and_complete_slots(self):
        # Include a false field signature in property 10. Only field 11 counts.
        ids = bytes(range(101, 110))
        descriptor = b'\x21\x37' + bytes(13)
        public = b'\x01a\x0f' + descriptor + struct.pack('<BI', 1, 0)
        props = (b'\x12\x00\x00\x01\x01\x02\x00\x00\x03\x01\x00\x04\x00\x00\x05' + public +
                 b'\x06\x00\x07\x00\x08\x00\x09\x00\x0a\x01' + b'\x0b\x09' + bytes(12) +
                 b'\x0b\x09' + ids + b'\x0c\x00')
        def wrap(data):
            return struct.pack('<IH32xI', 1211, 2, len(data)) + data
        self.assertEqual(equipment(wrap(props)), (1211, 14113, tuple(ids)))
        self.assertIsNone(equipment(wrap(props[:-12] + b'\x08' + props[-11:])))

    def test_published_profiles_cover_tier_x_and_record_evidence(self):
        table = _profiles()
        self.assertEqual(len(table), 85)
        self.assertEqual(sum(row['device_seats'] for row in table.values()), 867)
        self.assertEqual(sum(row['provision_recorders'] for row in table.values()), 76)
        for row in table.values():
            self.assertEqual(len(row['device_order']), 9)
            self.assertTrue(all(len(pair) == len(set(pair)) == 2 for pair in row['device_order']))
            self.assertTrue(all(len(set(combo)) == 3 for combo in row['provision_choices']))

    def test_resolver_installs_only_legal_effective_items_and_returns_independent_mapping(self):
        raw = SimpleNamespace(tier=10,nation='usa',name='M48A1',weapon=SimpleNamespace(clip=1),track_spec=True)
        root = Path('example-game')
        ids = list(range(9))
        tags = ('rammer','improvedBattleCompartment','coatedOptics','enhancedAimDrives','highQualityAssembly',
                'recycledEngineSpeed','barrelPrecisionChannel','toolbox','perfectEquipment')
        profile = dict(device_order=[[99,i] for i in ids], provision_choices=[['safety_set','b','c'],['a','b','c']])
        catalog = SimpleNamespace(
            equipment_slots=lambda p: [(99,i) for i in ids],vehicle_preset=lambda n,k:'p',
            vehicle_slots=lambda n,k:(3,3), compatibility=lambda *a,**k:'compatible',
            lookup=lambda kind,i: SimpleNamespace(tag='grousers' if i==99 else tags[i]),
            provisions=[SimpleNamespace(ident=i,tag=k,script=None) for i,k in enumerate(('safety_set','a','b','c'))],
            provision_compatibility=lambda *a,**k:'compatible')
        with patch('solbreaker.tier_x_fittings._profiles', return_value={'usa/M48A1':profile}), \
             patch('solbreaker.tier_x_fittings.load_catalog', return_value=catalog):
            self.addCleanup(_resolve.cache_clear)
            first = resolve_fitting(root, raw)
            self.assertEqual(first, dict(unlocked=511, devices=tags, provisions=('a','b','c')))
            first['unlocked'] = 0
            self.assertEqual(resolve_fitting(root,raw)['unlocked'], 511)
        raw.tier = 9
        with self.assertRaises(ValueError):
            resolve_fitting(root,raw)
