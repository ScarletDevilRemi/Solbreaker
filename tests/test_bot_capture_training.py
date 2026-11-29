from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from solbreaker.base_capture import CapturePoint
from solbreaker.bot_capture_training import CaptureSamples, train_routes


class CaptureTrainingTests(unittest.TestCase):
    @staticmethod
    def observe(tracker, arena, elapsed):
        flag = arena.base_capture.point
        arena.base_capture.members = {eid: arena.spawn_slots[eid][0] for eid, tank in arena.vehicles.items()
                                      if tank.alive and flag.contains(tank.pose.position)}
        tracker.members(arena, elapsed)
        tracker.sample(arena, elapsed)

    def test_short_final_step_across_boundary_remains_in_the_portable_model(self):
        from solbreaker.bot_capture_memory import CaptureRoutePolicy
        tracker = CaptureSamples()
        tank = NS(alive=True, pose=NS(position=(50., 0., 0.)))
        arena = NS(base_capture=NS(point=CapturePoint((0, 0, 0))), vehicles={9:tank}, spawn_slots={9:(2,0)})
        for t, x in [(0, 50.), (1, 40.), (2, 30.), (3, 25.5), (3.5, 24.9), (17, 24.9)]:
            tank.pose.position = (x, 0., 0.)
            self.observe(tracker, arena, t)
        score = dict(map='fort', native=dict(winner=2, finish_reason='capture',
                                             slots={'2':[dict(survived=True, vehicle='fixture')]}))
        demo = tracker.demonstration(score)
        self.assertEqual(demo['paths'][0]['path'][-1], (24.9, 0, 0))
        self.assertEqual(len(CaptureRoutePolicy.from_demonstrations([demo]).routes), 1)

    def test_only_the_winning_survivor_that_finished_the_capture_supplies_a_path(self):
        flag = CapturePoint((0, 0, 0))
        players = {n: NS(alive=True, pose=NS(position=(45., 0., 0.))) for n in range(4)}
        arena = NS(base_capture=NS(point=flag), vehicles=players,
                   spawn_slots={0:(1, 0), 1:(1, 1), 2:(1, 2), 3:(2, 0)})
        record = CaptureSamples()
        for t, x in [(0, 45), (1, 39), (2, 31), (3, 20), (4, 26), (5, 19), (18, 10)]:
            for player in players.values():
                player.pose.position = (x, 0, 0)
            if t == 18:
                players[1].alive = False
                players[2].pose.position = (49, 0, 0)
            self.observe(record, arena, t)
        score = dict(map='fort', native=dict(winner=1, finish_reason='capture', slots={
            '1': [dict(vehicle='a',survived=True), dict(vehicle='b',survived=False),
                  dict(vehicle='c',survived=True)], '2':[dict(vehicle='d',survived=True)]}))
        data = record.demonstration(score)
        self.assertEqual((data['side'], data['map'], data['point']), (1, 'fort', [0,0,0,25.]))
        self.assertEqual([(d['slot'], d['arrival'], d['held_seconds']) for d in data['paths']], [(0, 5, 13)])
        self.assertEqual(data['paths'][0]['path'][-1], (10,0,0))
        score['native']['finish_reason'] = 'elimination'
        self.assertIsNone(record.demonstration(score))

    def test_exit_between_minimap_samples_restarts_the_hold_clock(self):
        flag = CapturePoint((0, 0, 0))
        tank = NS(alive=True, pose=NS(position=(50., 0., 0.)))
        arena = NS(base_capture=NS(point=flag), vehicles={9: tank}, spawn_slots={9: (1, 0)})
        tracker = CaptureSamples()
        for elapsed, x in [(0, 50), (1, 40), (2, 30), (3, 20), (8, 20)]:
            tank.pose.position = (x, 0, 0)
            self.observe(tracker, arena, elapsed)
        arena.base_capture.members = {}
        tracker.members(arena, 8 + 8 / 60)
        arena.base_capture.members = {9: 1}
        tracker.members(arena, 8.15)
        self.observe(tracker, arena, 8.5)
        self.observe(tracker, arena, 20.)
        score = dict(map='fort', native=dict(winner=1, finish_reason='capture',
                                             slots={'1': [dict(survived=True, vehicle='fixture')]}))
        self.assertIsNone(tracker.demonstration(score))
        self.observe(tracker, arena, 20.15)
        self.assertEqual(tracker.demonstration(score)['paths'][0]['held_seconds'], 12.)
        self.observe(tracker, arena, 20.25)
        route = tracker.demonstration(score)['paths'][0]
        self.assertEqual(route['arrival'], 8.15)
        self.assertAlmostEqual(route['held_seconds'], 12.1)

    def test_empty_training_schedule_results_preserve_an_existing_model(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / 'model.json'
            output.write_bytes(b'original')
            opts = NS(output=output, maps=['fort'], seed=1, workers=1, blocks=1, game=Path(temporary),
                      position_policy=None, bot_match_strategy='win-seeking-pilot')
            with patch('solbreaker.resource_source.resolve_resource_root', return_value=Path(temporary)), patch(
                    'solbreaker.bot_capture_training._record', return_value=('timeout', 420., None)) as play:
                with self.assertRaisesRegex(ValueError, 'No winning vehicle'):
                    train_routes(opts)
                self.assertEqual(play.call_count, 4)
            self.assertEqual(output.read_bytes(), b'original')
