from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from solbreaker.bot_demonstrations import read_capture
from solbreaker.bot_replay_spawns import countdown_positions, match_spawns, scene_pads
from solbreaker.map_catalog import MapSpec
from tests.test_bot_demonstrations import capture, position


@dataclass(frozen=True)
class ExampleMap:
    team_spawns: tuple = (tuple((i * 10., 0.) for i in range(7)), tuple((i * 10., 150.) for i in range(7)))
    initial_spawn_slots: tuple | None = None
    key: str = 'example'
    state_tag: str = ''
    scene_path: str = 'synthetic'
    bounds: tuple = (-100, -100, 200, 200)
    spawn = MapSpec.spawn
    yaw = MapSpec.yaw


class ReplaySpawnTests(unittest.TestCase):
    def test_countdown_requires_a_fresh_active_vehicle_and_stops_before_live_input(self):
        public = {100+i: (1 if i < 7 else 2, int.from_bytes(b'ta', 'little')) for i in range(14)}
        countdown = [(10, 1., position(101, 10, 0)),
                     (10, 2.8, position(100, 0, 0)),
                     (10, 2.9, position(102, 20, 0)), (4, 2.9, struct.pack('<I', 102))]
        with tempfile.TemporaryDirectory() as temp:
            p = capture(Path(temp)/'test.zip', [(10, 3.1, position(107, 0, 150))], countdown=countdown)
            evidence = countdown_positions(*read_capture(p), public, {'owner_slot': [1, 0]})
        self.assertAlmostEqual(evidence[1][0][0], .2, places=5)
        self.assertEqual(evidence[1][0][1:], (0., 0.))
        self.assertEqual(evidence[1][1:], [None]*6)
        self.assertEqual(evidence[2], [None]*7)

    def test_only_same_team_authored_pads_change_a_complete_side(self):
        spec = ExampleMap()
        pads = {1: [*spec.team_spawns[0], (90., 30.)], 2: spec.team_spawns[1]}
        exact = [(90., 30.), *spec.team_spawns[0][1:]]
        evidence = {1: [(.1, x+.02, z-.01) for x,z in exact], 2: [None]*7}
        with patch('solbreaker.bot_replay_spawns.scene_pads', return_value=pads):
            matched, details = match_spawns(spec, evidence)
        self.assertEqual(tuple(matched.spawn(1,i) for i in range(7)), tuple(exact))
        self.assertEqual(matched.team_spawns, spec.team_spawns)
        self.assertEqual(tuple(matched.spawn(2,i) for i in range(7)), spec.team_spawns[1])
        self.assertEqual(details['1']['source'], 'verified_countdown_scene_pads')
        self.assertEqual(details['2']['source'], 'standard_incomplete_countdown')
        self.assertEqual([spec.yaw(2, i) for i in range(7)], [matched.yaw(2, i) for i in range(7)])

    def test_duplicate_assignment_close_runner_up_and_wrong_side_leave_standard_starts(self):
        spec = ExampleMap()
        previous = spec.team_spawns[0]
        for coords, pads in (([previous[1], *previous[1:]], previous),
                              (previous, [*previous, (.3, 0.)]),
                              ((spec.team_spawns[1][0], *previous[1:]), previous)):
            observed = {1: [(.1, *pos) for pos in coords], 2: [None]*7}
            with patch('solbreaker.bot_replay_spawns.scene_pads', return_value={1:pads, 2:spec.team_spawns[1]}):
                matched, details = match_spawns(spec, observed)
            self.assertEqual(matched.initial_spawn_slots, spec.team_spawns)
            self.assertEqual(details['1']['source'], 'standard_no_unique_scene_pad')

    def test_scene_uses_only_labeled_active_game_spawns_inside_map(self):
        def node(kind, side, pos):
            return {}, {'CustomPropertiesComponent': {'cpc.properties.archive': {'type': kind, 'team': side}},
                        'TransformComponent': {'tc.worldTranslation': pos}}
        nodes = [node('spawnpoint', 2, (40., -80., 1.)), node('botspawn', 1, (50., 50., 0.)),
                 node('spawnpoint', True, (10., 20., 1.)), node('spawnpoint', 2, (300., 400., 1.))]
        with (patch('solbreaker.bot_replay_spawns.scene', return_value={'#hierarchy': []}),
              patch('solbreaker.bot_replay_spawns.active_nodes', return_value=nodes)):
            self.assertEqual(scene_pads(ExampleMap()), {1: [], 2: [(40., -80.)]})

    def test_spawn_evidence_is_independent_of_equipment_and_keeps_the_same_public_map(self):
        from solbreaker import bot_replay_evaluation as evaluation
        spec = ExampleMap()
        positions = {1: [(.1, x, z) for x, z in reversed(spec.team_spawns[0])], 2: [None]*7}
        reference = dict(map='example', countdown=positions)
        with (patch.object(evaluation, '_team_models', return_value=[['a'], ['b']]),
              patch.object(evaluation, '_load_team', side_effect=lambda game, roster, **kw: roster),
              patch.object(evaluation, 'load_map_spec', return_value=spec),
              patch('solbreaker.bot_replay_spawns.scene_pads', return_value={1:spec.team_spawns[0], 2:spec.team_spawns[1]}),
              patch.object(evaluation, 'evaluation_definitions', return_value=nullcontext(('fixture',))) as setup,
              evaluation.matched_resources('game', reference, loadouts='stock', spawns='recorded') as (prepared, armor)):
            self.assertEqual(armor, [])
            self.assertEqual(prepared.ammunition, {})
            matched = setup.call_args.kwargs['spec']
            self.assertEqual(matched.team_spawns, spec.team_spawns)
            self.assertEqual(matched.spawn(1, 0), spec.team_spawns[0][-1])
            self.assertEqual(prepared.spawn_evidence['1']['fresh_seats'], 7)
