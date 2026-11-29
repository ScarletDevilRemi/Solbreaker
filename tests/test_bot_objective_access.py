from collections import deque
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_ai import BotDirector
from solbreaker.bot_match_strategy import MatchStrategy
from solbreaker.bot_navigation import Navigation
from solbreaker.bot_objective_access import reachable_starts
from solbreaker.bot_orders import Order


def complete(build):
    while True:
        try:
            next(build)
        except StopIteration as finished:
            return finished.value


def flat(wall):
    nz, nx = wall.shape
    return Navigation((0., 0., nx, nz), np.zeros_like(wall), wall, cell=1.)


class ObjectiveAccessTests(unittest.TestCase):
    def test_reverse_flood_matches_forward_routes_for_all_starts_and_vehicle_profiles(self):
        wall = np.zeros((12, 21), dtype=bool)
        wall[2:, 9] = True
        wall[6, 16] = True   # The flag's exact center is not the only legal goal.
        nav = flat(wall)
        flag = CapturePoint((16.5, 0., 6.5), radius=2.)
        starts = {}
        uphill = np.full(nav.nx*nav.nz, 255, dtype=np.uint8)
        # Remove only eastbound edges across this actor's pass.
        uphill[8::nav.nx] &= 255 ^ (1 | 16 | 128)
        terrain = (~wall).ravel()
        for entity, (position, restricted) in enumerate([
                ((2.5,0.,8.5), False), ((2.5,0.,8.5), True), ((19.5,0.,10.5), True),
                ((9.5,0.,6.5),False), ((16.5,0.,6.5),True), ((-20.,0.,4.),False)]):
            starts[entity] = position
            if restricted:
                nav.actor_climb_edges[entity] = uphill
                nav.actor_terrain_cells[entity] = terrain
        def forward(entity, pos):
            if flag.contains(pos):
                return True
            node = nav.nearest(pos, entity=entity)
            frontier = deque([node]) if node is not None else deque()
            seen = set(frontier)
            while frontier:
                node = frontier.popleft()
                if flag.contains(nav.point(node)):
                    return True
                for dx,dz,_ in nav.NEIGHBOURS:
                    cell = node + dz*nav.nx + dx
                    if not 0 <= cell < nav.nx*nav.nz or cell in seen:
                        continue
                    if nav.traversable(node, cell, climb_edges=nav.actor_climb_edges.get(entity)):
                        seen.add(cell)
                        frontier.append(cell)
            return False
        predicted = complete(reachable_starts(nav, flag, starts))
        self.assertEqual(predicted, {entity for entity, pos in starts.items() if forward(entity, pos)})
        self.assertEqual(predicted, {0, 2, 3, 4})
        self.assertFalse(nav.searches)
        self.assertEqual(nav.stats['requests'], 0)

    def test_mixed_reachability_keeps_the_two_elections_independent(self):
        wall = np.zeros((14, 50), dtype=bool)
        wall[:, 20] = True
        nav = flat(wall)
        flag = CapturePoint((40.5, 0., 7.5), radius=3.)
        vehicles = {eid:N(team=1, entity_id=eid, alive=True, kills=0, account_id=None, consumables=(),
                          pose=N(position=(x+.5,0.,7.5))) for eid,x in enumerate([3,5,26,28], 1)}
        # Only team identity and broadcast kills may be read for another side.
        vehicles[20] = N(team=2, kills=0)
        arena = N(vehicles=vehicles, training_bots={e:N(visible=set(),target_id=None) for e in range(1, 5)},
                  battle_mode='encounter', base_capture=BaseCapture(flag), started=10.,
                  battle_seconds=420., finished_at=None, players={})
        director = N(arena=arena, orders=N(home_centers={1:(1.,0.,7.)}))
        strategy = MatchStrategy(director,{1:MatchStrategy.OBJECTIVE_PILOT})
        def fine(d, nav, teams, stats, *, exclude):
            self.assertEqual(exclude, {3,4})
            strategy.corridors.volunteers[1] = object()
            yield
        with patch.object(strategy.corridors, 'prepare', fine):
            complete(strategy.prepare_navigation(nav))
        self.assertEqual(strategy.unreachable_at_spawn, {1,2})
        self.assertEqual(strategy.stats[1]['ordinary_circle_reachable'], 2)
        stock = Order('investigate',(29.,0.,9.),2.)
        def decide(eid, now):
            return strategy.order(vehicles[eid], arena.training_bots[eid], now, stock, False)
        self.assertEqual(decide(1, 10.).kind, 'capture')
        self.assertIs(decide(2, 10.), stock)
        self.assertIs(decide(3, 10.), stock)
        self.assertEqual(decide(3, 320.).kind, 'capture')
        self.assertEqual(decide(4, 320.).kind, 'capture')
        self.assertEqual(decide(1, 320.).kind, 'capture')
        self.assertIs(decide(2, 320.), stock)
        self.assertEqual(set(strategy.sides[1].roles), {3,4})
        self.assertTrue(all(role.slot < 3 for role in strategy.sides[1].roles.values()))
        self.assertEqual(strategy.stats[1]['scoreboard_clock_commit'], 1)

    def test_already_connected_team_bypasses_fine_build_and_matches_scoreboard(self):
        from solbreaker.bot_capture_corridor import _MapGrid
        nav = flat(np.zeros((14, 50), dtype=bool))
        vehicles = {e:N(team=1, entity_id=e, alive=True, kills=0, account_id=None, consumables=(),
                        pose=N(position=(4.*e,0.,7.))) for e in range(1, 5)}
        arena = N(vehicles=vehicles, training_bots={e:N(target_id=None,visible=set()) for e in vehicles},
                  battle_mode='encounter', base_capture=BaseCapture(CapturePoint((40.5,0.,7.5),radius=3.)),
                  started=10., battle_seconds=420., finished_at=None, players={})
        director = N(arena=arena, orders=N(home_centers={1:(1.,0.,7.)}))
        candidate=MatchStrategy(director,{1:MatchStrategy.OBJECTIVE_PILOT})
        reference=MatchStrategy(director,{1:MatchStrategy.SCOREBOARD_PILOT})
        with patch.object(_MapGrid, 'build', side_effect=AssertionError('unnecessary fine map')):
            complete(candidate.prepare_navigation(nav))
        self.assertFalse(candidate.unreachable_at_spawn)
        self.assertFalse(candidate.corridors.volunteers)
        for now in (10., 17., 38., 325.):
            if now == 17.:
                vehicles[1].kills = 1
            for e,bot in vehicles.items():
                args=(bot, arena.training_bots[e], now, None, False)
                self.assertEqual(candidate.order(*args), reference.order(*args))
        d=BotDirector(N(vehicles={},training_bots={}),use_local_policy=False)
        d.set_match_strategy({1:MatchStrategy.OBJECTIVE_PILOT})
        self.assertTrue(d.team_focus[1].pilot)
        self.assertNotIn(2,d.team_focus)
