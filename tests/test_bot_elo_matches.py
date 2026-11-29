import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from solbreaker.bot_elo_matches import (_ammunition, _entry, _policies, describe_lineup,
                                         lineup_for, PolicySpec, DEVICES, CONSUMABLES)
from solbreaker.bot_opening import OpeningPolicy
from solbreaker.bot_position_policy import WIDTH, PositionPolicy
import numpy as np


class EloMatchesTests(unittest.TestCase):
    def test_seeded_rosters_are_mirrored_deterministic_and_vary_two_roles(self):
        openings = []
        for seed in (0, 1, 42, 4294967295):
            a, b = (lineup_for(seed, i) for i in (0, 1))
            self.assertEqual(len(set(a)), 7)
            self.assertEqual(len(set(b)), 7)
            self.assertEqual([i for i, (x, y) in enumerate(zip(a, b)) if x != y], [2, 6])
            self.assertEqual(len(set(a) & set(b)), 5)
            self.assertEqual(a, lineup_for(seed, 0))
            openings.append(a)
        self.assertEqual(len(set(openings)), len(openings))
        for seed, index in ((True, 0), (9, True), (-1, 0), (0, -1), (1, 2)):
            with self.assertRaises(ValueError):
                lineup_for(seed, index)

    def test_premium_he_gets_distinct_real_rounds(self):
        ammo = tuple(SimpleNamespace(compact_id=i, kind=kind, price_gold=gold)
                     for i, kind, gold in ((100, 'ARMOR_PIERCING', 0), (200, 'HIGH_EXPLOSIVE', 9),
                                           (300, 'HIGH_EXPLOSIVE', 0)))
        gun = SimpleNamespace(ammunition=ammo, shells=ammo, ammo=40)
        self.assertEqual(_ammunition(gun), ((100, 22, 200, 14, 300, 4), ('standard', 'premium', 'he')))
        gun.shells = (ammo[0], ammo[2])
        with self.assertRaises(ValueError):
            _ammunition(gun)

    def test_selected_policies_follow_team_ownership(self):
        d = Mock()
        a = PolicySpec('candidate', PositionPolicy(np.zeros(WIDTH)), 'capture-support')
        b = PolicySpec('opponent', PositionPolicy(np.ones(WIDTH)), 'capture-support')
        _policies(d, 2, a, b)
        d.set_position_policy.assert_called_once_with(a.position, (2,), opponent_policy=b.position)
        d.set_match_strategy.assert_called_once_with({1: 'capture-support', 2: 'capture-support'})
        d.reset_mock()
        _policies(d, 1, PolicySpec('stock'), b)
        d.set_position_policy.assert_called_once_with(None, (1,), opponent_policy=b.position)
        d.set_match_strategy.assert_called_once_with({2: 'capture-support'})
        d.reset_mock()
        _policies(d, 2, PolicySpec('left'), PolicySpec('right'))
        d.set_position_policy.assert_not_called()
        d.set_match_strategy.assert_not_called()

    def test_entry_uses_physical_team_and_checks_live_loadout_after_initialization(self):
        record = dict(nation='usa', vehicle='example', max_hp=100)
        definition = SimpleNamespace(health=100, descriptor=b'sample')
        ammo = (123, 10, 456, 5)
        equipped = SimpleNamespace(definition=definition, rack=ammo, consumables=('real',),
                                   presentation=lambda: record.copy())
        actual = SimpleNamespace(definition=definition, health=100, max_health=100, descriptor=b'sample',
                                 ammo_by_shell={123:10,456:5}, shell_id=123, pose=SimpleNamespace(position=(1,2,3), yaw=.1))
        seats = {t*10+i:(t, i) for t in (1, 2) for i in range(7)}
        tanks = {eid:SimpleNamespace(**vars(actual), team=t, consumables=(SimpleNamespace(spec='real',uses=0),))
                 for eid, (t, i) in seats.items()}
        arena = SimpleNamespace(started=10, step_count=0, spawn_slots=seats, vehicles=tanks,
                                training_bots={eid:SimpleNamespace(difficulty='normal') for eid in seats})
        d = SimpleNamespace(arena=arena)
        observed = _entry(d, [equipped]*7)
        self.assertEqual([(r['team'],r['slot']) for r in observed], sorted(seats.values()))
        for key,value in (('ammo_by_shell',{123:15}), ('consumables',()), ('health',98)):
            with self.subTest(key=key), patch.object(tanks[16],key,value), self.assertRaises(RuntimeError):
                _entry(d,[equipped]*7)

    def test_first_patrol_models_follow_both_sides_and_compose_with_other_policies(self):
        circle = OpeningPolicy((0., 1., 0., 0.), 2)
        lane = OpeningPolicy((0., 0., 0., 1.), 2)
        candidate = PolicySpec('candidate', PositionPolicy(np.zeros(WIDTH)), 'scoreboard-pilot', circle)
        opponent = PolicySpec('other', opening=lane)
        for side in (1, 2):
            director = Mock()
            _policies(director, side, candidate, opponent)
            director.set_opening_policy.assert_called_once_with({side: 'circle', 3-side: 'teammate_lane'},
                                                                (side, 3-side))
            director.set_position_policy.assert_called_once_with(candidate.position, (side,), opponent_policy=None)
            director.set_match_strategy.assert_called_once_with({side: 'scoreboard-pilot'})
        director = Mock()
        _policies(director, 1, PolicySpec('candidate'), opponent)
        director.set_opening_policy.assert_called_once_with({2: 'teammate_lane'}, (2,))

    def test_capture_route_models_follow_their_teams_on_side_swaps(self):
        first, second = Mock(), Mock()
        candidate = PolicySpec('candidate', None, 'scoreboard-pilot', None, first)
        opponent = PolicySpec('opponent', capture_route=second)
        for side in (1, 2):
            director = Mock()
            _policies(director, side, candidate, opponent)
            self.assertEqual(director.set_capture_route_policy.call_args_list,
                             [call(first, (side,)), call(second, (3 - side,))])
            director.set_match_strategy.assert_called_once_with({side: 'scoreboard-pilot'})
        director = Mock()
        _policies(director, 2, PolicySpec('stock'), opponent)
        director.set_capture_route_policy.assert_called_once_with(second, (1,))
        director.reset_mock()
        _policies(director, 2, PolicySpec('candidate'), PolicySpec('stock'))
        director.set_capture_route_policy.assert_not_called()

    def test_installed_roster_equipment_when_game_resources_are_available(self):
        manifest=Path(__file__).resolve().parents[1]/'data/manifest.json'
        if not manifest.is_file():
            self.skipTest('Local game resource manifest unavailable')
        game=Path(json.loads(manifest.read_bytes())['game'])
        if not (game/'Data/XML/item_defs/vehicles').is_dir():
            self.skipTest('Local game resources unavailable')
        for tank in describe_lineup(game, 123, 0) + describe_lineup(game, 123, 1):
            self.assertEqual(tank['tier'],10)
            self.assertEqual(tank['devices'],list(DEVICES))
            self.assertEqual(tank['consumables'],list(CONSUMABLES))
            self.assertEqual(len(set(tank['provisions'])),3)
            self.assertEqual(sum(s['count'] for s in tank['ammunition']), tank['capacity'])
            self.assertEqual({s['role'] for s in tank['ammunition']},{'standard','premium','he'})


if __name__ == '__main__':
    unittest.main()
