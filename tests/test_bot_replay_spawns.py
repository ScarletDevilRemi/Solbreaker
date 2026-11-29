from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from solbreaker.bot_demonstrations import read_capture
from solbreaker.bot_replay_spawns import countdown_observations, countdown_positions, match_spawns, scene_pads
from solbreaker.map_catalog import MapSpec
from solbreaker.replay_inspector import ReplayError
from tests.test_bot_demonstrations import capture, position, update, vehicle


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
    def test_friendly_hp_requires_matching_fresh_live_state_for_every_slot(self):
        def spawn(eid, name, side):
            head = vehicle(eid, name, side)
            if side == 2:
                return head  # Opponent HP never enters the reconstruction.
            props = bytearray(head[42:])
            props[0] = 18
            props.extend(bytes([6,0,7,0,8,0,9,0,10,0,11,0,12,0]))
            props.extend(struct.pack('<BhBhBQBBBB', 13,100,14,0,15,0,16,0,17,0))
            return head[:38] + struct.pack('<I',len(props)) + props
        compact = int.from_bytes(b'ta','little')
        public = {i: (1 if i < 107 else 2,compact) for i in range(100,114)}
        maxima = dict.fromkeys(range(100,107),100)
        poses = [(10,2.9,position(i,0,0)) for i in maxima]
        with tempfile.TemporaryDirectory() as temp, patch('tests.test_bot_demonstrations.vehicle', spawn):
            def read(rows=poses, result=maxima, roster=public):
                archive = capture(Path(temp)/'replay.zip', [], countdown=rows)
                return countdown_observations(*read_capture(archive), roster, {'owner_slot':[1,0]}, public_max_hp=result)[1]
            self.assertEqual([r['max_hp'] for r in read()], [100]*7)
            for rows, result, roster in ((poses[:-1],maxima,public), (poses,maxima | {100:99},public),
                    (poses + [(7,2.95,update(102,13,struct.pack('<h',101)))],maxima,public),
                    (poses + [(4,2.95,struct.pack('<I',105))],maxima,public),
                    (poses,maxima,public | {104:(1,compact+1)})):
                with self.assertRaises(ReplayError):
                    read(rows,result,roster)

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

    def test_recorded_health_only_applies_to_the_exact_friendly_lineup(self):
        from solbreaker import bot_replay_evaluation as evaluation
        teams = {1:list(range(10,17)), 2:list(range(20,27))}
        observed = [dict(team=2,slot=i,compact=cd,max_hp=900+i) for i,cd in enumerate(teams[2])]
        ref = dict(map='example', teams=teams, owner_slot=[2,4], friendly_health=observed)
        with (patch.object(evaluation,'_team_models',return_value=(teams[1],teams[2])),
              patch.object(evaluation,'_load_team',side_effect=lambda _, r, **kw: r),
              patch.object(evaluation,'evaluation_definitions',return_value=nullcontext('fixture'))):
            with evaluation.matched_resources('game',ref,starting_hp='recorded-friendly') as (prepared,_):
                self.assertEqual(prepared.starting_health,{(2,i):(cd,900+i) for i,cd in enumerate(teams[2])})
            for invalid in (observed[:-1], observed[::-1], [dict(observed[0],compact=12),*observed[1:]]):
                with self.assertRaisesRegex(ValueError,'roster'):
                    with evaluation.matched_resources('game',dict(ref,friendly_health=invalid),starting_hp='recorded-friendly'):
                        self.fail('Mismatched health evidence reached native setup')
