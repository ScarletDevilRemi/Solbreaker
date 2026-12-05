"""Internal modules (engine, ammo rack, fuel tank, crew) are on for every seat."""
import collections
import json
import unittest

import numpy as np

from solbreaker.armor import ArmorModel
from solbreaker.internal_geometry import LOCAL_AUTHORED
from solbreaker.rl import arena_factory
from solbreaker.rl.arena_factory import DESTROYERS, HEAVIES, LIGHTS, MEDIUMS, tier_x_loadout
from solbreaker.rl.module_volumes import AuthoredVolumes, ManifestVolumes, NOTICE
from tests.rl_support import GAME, requires_game

TANKS = MEDIUMS + HEAVIES + DESTROYERS + LIGHTS


@requires_game
class ModuleTests(unittest.TestCase):
    def test_authored_volumes_are_labelled_and_inside_the_hull(self):
        source = AuthoredVolumes()
        for nation, name in TANKS:
            definition = tier_x_loadout(GAME, nation, name).definition
            model = source.model(GAME, definition).geometry
            self.assertEqual(model.source_classification, LOCAL_AUTHORED)
            self.assertTrue(model.provenance.approximation_notice.startswith('APPROXIMATION'))
            names = {m.name for m in model.meshes}
            self.assertTrue({'engine', 'ammo', 'fuel', 'crew_driver', 'crew_commander'} <= names, name)
            hull = next(t for n, t, *_ in ArmorModel(GAME, definition).parts if n == definition.hull.geometry)
            lo, hi = hull.reshape(-1, 3).min(axis=0), hull.reshape(-1, 3).max(axis=0)
            for mesh in model.meshes:
                if mesh.anchor == 'hull':
                    points = np.asarray(mesh.triangles).reshape(-1, 3)
                    self.assertTrue(np.all(points >= lo - 1e-6) and np.all(points <= hi + 1e-6), (name, mesh.name))

    def test_external_manifests_load_through_the_server_loader(self):
        definition = tier_x_loadout(GAME, 'ussr', 'IS-7').definition
        authored = AuthoredVolumes()
        authored.model(GAME, definition)
        path = next(authored.cache.glob('ussr-IS-7-*.json'))
        source = ManifestVolumes(GAME, [dict(path=str(path), source_classification=LOCAL_AUTHORED)])
        loaded = source.model(GAME, definition)
        self.assertEqual(loaded.geometry.geometry_digest(), json.loads(path.read_text())['geometry_sha256'])

    def test_every_seat_has_modules_and_a_game_damages_them(self):
        match = arena_factory.build_arena(GAME, 'fort', 5001)
        try:
            arena = match.arena
            for table in (arena.engines, arena.ammo_racks, arena.fuels, arena.crews, arena.fires):
                self.assertEqual(set(table), set(arena.vehicles))
            kinds, parts = collections.Counter(), collections.Counter()

            def on_tick(events):
                for e in events:
                    kinds[e.kind] += 1
                    if e.kind == 'module_hit' and e.data.get('damage', 0) > 0:
                        parts[e.data['part']] += 1

            while not match.finished:
                match.advance(600, on_tick=on_tick)
            print('module events', dict(kinds), dict(parts))
            self.assertGreater(kinds['internal_module_trace'], 0)
            self.assertGreater(sum(parts[p] for p in ('engine', 'ammo', 'fuel')) + kinds['crew_hit'], 0)
        finally:
            match.close()

    def test_wounded_commander_halves_view_range_factor(self):
        match = arena_factory.build_arena(GAME, 'rudniki', 3)
        try:
            arena = match.arena
            tank = arena.vehicles[match.seats[(1, 0)]]
            commander = next(p for p in arena.crews[tank.entity_id].values() if p.spec.holder == 'commander')
            self.assertEqual(arena._crew_role_factor(tank, 'commander'), 1.)
            commander.injure()
            self.assertEqual(arena._crew_role_factor(tank, 'commander'), .5)
        finally:
            match.close()


if __name__ == '__main__':
    unittest.main()
