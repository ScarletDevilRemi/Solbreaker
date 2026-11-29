from collections import Counter
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.base_capture import CapturePoint
from solbreaker.bot_ai import BotDirector, TrainingBot
from solbreaker.bot_capture_corridor import CaptureCorridors, _HeadingField, _MapGrid, _Volunteer
from solbreaker.bot_match_strategy import MatchStrategy


def complete(builder):
    while True:
        try:
            next(builder)
        except StopIteration as result:
            return result.value


def grid_for(free, goal):
    height, width = free.shape
    inside = np.zeros_like(free)
    inside[goal[1], goal[0]] = True
    return _MapGrid((0, 0, width, height), np.zeros_like(free, dtype=float), free, 1., .37, inside)


def course(free, start, end, angle=0.):
    field = _HeadingField(grid_for(free, end))
    complete(field.build(.85, 2.4, .37))
    return field.route((start[0] + .5, 0., start[1] + .5), angle)


class CaptureCorridorTests(unittest.TestCase):
    def test_corridor_pilot_enables_the_existing_pilot_only_for_the_selected_side(self):
        director = BotDirector(SimpleNamespace(vehicles={}, training_bots={}), use_local_policy=False)
        director.set_match_strategy({1: MatchStrategy.CORRIDOR, 2: MatchStrategy.CORRIDOR_PILOT})
        self.assertEqual(set(director.team_focus), {2})
        self.assertTrue(director.team_focus[2].pilot)
        self.assertIsInstance(director.match_strategy.corridors, CaptureCorridors)

    def test_fits_straight_lane_and_rejects_closed_gate(self):
        free = np.zeros((43, 43), dtype=bool)
        free[3:38, 10:13] = True
        path = course(free, (11, 8), (11, 33))
        self.assertEqual(path[0], ((11.5, 0., 8.5), 0))
        self.assertEqual(path[-1], ((11.5, 0., 33.5), 0))
        self.assertEqual({heading for _, heading in path}, {0})
        free[20, 10:13] = False
        self.assertFalse(course(free, (11, 8), (11, 33)))

    def test_long_body_can_only_rotate_after_turning_bay_opens(self):
        free = np.zeros((43, 43), dtype=bool)
        free[3:24, 10:13] = free[21:24, 10:35] = True
        self.assertFalse(course(free, (11, 8), (31, 22)))
        free[17:28, 7:18] = True
        path = course(free, (11, 8), (31, 22))
        self.assertEqual(path[-1][0], (31.5, 0., 22.5))
        self.assertTrue(any(a == b and h != k for (a, h), (b, k) in zip(path, path[1:])))

    def test_elects_shortest_two_friendly_routes_and_keeps_each_other_side_private(self):
        free = np.ones((43, 43), dtype=bool)
        free[[0, -1], :] = free[:, [0, -1]] = False
        grid = grid_for(free, (10, 33))
        team = {1: 1, 2: 1, 3: 1, 4: 2}
        positions = {1: (10.5, 0., 7.5), 2: (10.5, 0., 20.5), 3: (10.5, 0., 29.5)}
        vehicles = {e: SimpleNamespace(team=t) for e, t in team.items()}
        for e, pos in positions.items():
            vehicles[e].pose = SimpleNamespace(position=pos, yaw=0.)
        world = SimpleNamespace(assets_for=lambda _: SimpleNamespace(max_slope=.37/.85))
        director = SimpleNamespace(arena=SimpleNamespace(vehicles=vehicles, training_bots=team, world=world,
                                  battle_mode='encounter', base_capture=SimpleNamespace(point=object())))
        strategy = MatchStrategy(director, {1: MatchStrategy.CORRIDOR})
        nav = SimpleNamespace(footprints={e: (1.15, 2.7) for e in positions})

        def build(*args):
            yield
            return grid

        with patch.object(_MapGrid, 'build', build):
            complete(strategy.corridors.prepare(director, nav, {1}, strategy.stats))
        self.assertEqual(set(strategy.corridors.volunteers), {2, 3})
        self.assertEqual((strategy.corridors.volunteers[3].delay, strategy.corridors.volunteers[2].delay), (0., 6.))
        self.assertEqual(strategy.stats, {1: Counter(corridor_checked=3, corridor_complete_routes=3,
                                                     corridor_volunteers=2)})
        self.assertIsNone(MatchStrategy(director, {2: MatchStrategy.PRESSURE}).corridors)

    def test_departure_actions_keep_room_capture_and_ordinary_recovery_authoritative(self):
        strategy = CaptureCorridors()
        strategy.volunteers[10] = _Volunteer(tuple(((0., 0., float(z)), 0) for z in range(16)), 6.)
        director = SimpleNamespace(arena=SimpleNamespace(started=10., base_capture=SimpleNamespace(
            point=CapturePoint((0., 0., 20.), 4.))))
        bot = SimpleNamespace(entity_id=10, speed=0., pose=SimpleNamespace(position=(0., 0., 0.), yaw=0.))
        ai = TrainingBot(10, 'normal')
        counts = Counter()
        ai.order_kind = 'patrol'
        self.assertIsNone(strategy.controls(director, bot, ai, 12., counts))
        ai.order_kind = 'capture'
        self.assertEqual(strategy.controls(director, bot, ai, 12., counts)[1], 0)
        self.assertEqual(strategy.controls(director, bot, ai, 17., counts)[1], ai.FORWARD)
        bot.pose.yaw = math.pi/2
        self.assertEqual(strategy.controls(director, bot, ai, 18., counts)[1], ai.LEFT)
        ai.recovery_replan = True
        self.assertIsNone(strategy.controls(director, bot, ai, 19., counts))
        ai.recovery_replan = False
        bot.pose.position = (0., 0., 20.)
        self.assertIsNone(strategy.controls(director, bot, ai, 20., counts))
        self.assertEqual(counts['corridor_inside'], 1)
