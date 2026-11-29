import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as N

from solbreaker.base_capture import CapturePoint
from solbreaker.bot_capture_memory import CaptureRoutePolicy, FORMAT, MAX_MODEL_BYTES


def path(x=0, **changes):
    return dict(dict(vehicle='Maus', arrival=30., held_seconds=20.,
                     path=[[x, 0, z] for z in range(0, 21, 2)]), **changes)


def demo(*paths, team=1, **changes):
    return dict(dict(map='fort', side=team, paths=list(paths)), **changes)


def vehicle(eid, x, team=1, *, human=False):
    return N(entity_id=eid, team=team, account_id=99 if human else None, alive=True, flags=0, speed=0.,
             pose=N(position=(x, 0, 0), yaw=0.), definition=N(name='Maus'))


def room(vehicles, radius=28.):
    ais = {v.entity_id: N(visible=set(), passing=None, passing_until=0., FORWARD=1, RIGHT=8, LEFT=4)
           for v in vehicles}
    circle = N(point=CapturePoint((0., 0., 40.), radius), view=lambda: ((0, 0), False))
    ar = N(map_spec=N(key='fort'), base_capture=circle, started=10., finished_at=0., battle_mode='encounter',
           vehicles={v.entity_id: v for v in vehicles}, spawn_slots={v.entity_id: (v.team, i) for i, v in enumerate(vehicles)},
           training_bots=ais, disabled_training_bots=set())
    return N(arena=ar, traffic=N(immobilized=lambda v: False))


class CaptureRouteTests(unittest.TestCase):
    def test_portable_import_strips_provenance_and_keeps_route_order(self):
        point = [0., 0., 40., 28.]
        first = demo(path(slot=0, start_yaw=0.), point=point, entry='source label', seed=4100)
        second = demo(path(x=12), team=2, record={'unneeded': 1})
        policy = CaptureRoutePolicy.from_demonstrations([first, second])
        data = policy.to_bytes()
        parsed = json.loads(data)
        self.assertEqual(parsed['format'], FORMAT)
        self.assertEqual([row['side'] for row in parsed['routes']], [1, 2])
        self.assertEqual(set(parsed['routes'][0]), {'map', 'side', 'vehicle', 'arrival', 'held_seconds', 'path', 'point'})
        self.assertNotIn('point', parsed['routes'][1])
        self.assertEqual(CaptureRoutePolicy.from_bytes(data).to_bytes(), data)
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / 'routes.json'
            file.write_bytes(data)
            self.assertEqual(CaptureRoutePolicy.load(file), policy)
            file.write_bytes(b' ' * (MAX_MODEL_BYTES + 1))
            with self.assertRaises(ValueError):
                CaptureRoutePolicy.load(file)

    def test_reject_invalid_documents(self):
        row = dict(map='fort', side=1, **path())
        for change in [dict(side=True), dict(side=3), dict(map='../fort'), dict(vehicle='Maus/../file'),
                       dict(path=[[0, 0, 1]] * 3), dict(path=[[0, float('nan'), 0]] * 4),
                       dict(path=[[0, True, 0]] * 4), dict(path=[[0, 0, 8193]] * 4),
                       dict(path=[[0, 0, 0]] * 1025), dict(held_seconds=3), dict(arrival=float('inf')),
                       dict(point=[100, 0, 200, 25]), dict(point=[0, 0, 20, 0]), dict(callback='unknown')]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                CaptureRoutePolicy.from_bytes(json.dumps(dict(format=FORMAT, routes=[dict(row, **change)])).encode())
        for raw in [b'{}', b'[]', b'\xff', b'{"format":1,"format":2}',
                    json.dumps(dict(format=FORMAT, routes=[])).encode(),
                    json.dumps(dict(format=FORMAT, routes=[row] * 257)).encode()]:
            with self.subTest(n=len(raw)), self.assertRaises(ValueError):
                CaptureRoutePolicy.from_bytes(raw)

    def test_lazy_assignment_ties_nearby_starts_and_team_scope(self):
        a, b, c, human, disabled, foe = (vehicle(10, 0), vehicle(11, 12), vehicle(12, 6),
                                          vehicle(13, 20, human=True), vehicle(14, -18), vehicle(30, 0, team=2))
        d = room([a, b, c, human, disabled, foe], radius=35.)
        ar = d.arena
        ar.disabled_training_bots.add(disabled.entity_id)
        example = demo(path(0, vehicle='Other', arrival=8), path(0, arrival=10, held_seconds=12),
                       path(0, arrival=10, held_seconds=25), path(6, arrival=11), path(12, arrival=12),
                       path(20, arrival=1), path(-18, arrival=2))
        controller = CaptureRoutePolicy.from_demonstrations([example]).attach(d, 1)
        slots = ar.spawn_slots
        ar.spawn_slots = {}
        self.assertIsNone(controller.controls(a, ar.training_bots[10], 10.))
        self.assertFalse(controller.assigned)
        ar.spawn_slots = slots
        # No details of the opposing vehicle are needed to make assignments.
        del ar.vehicles[30]
        counts = controller.stats
        self.assertIsNone(controller.controls(foe, ar.training_bots[30], 10.))
        self.assertEqual(controller.controls(a, ar.training_bots[10], 11.), 1)
        self.assertEqual(set(controller.assignments), {10, 11})
        self.assertEqual((counts['assigned'], counts['steered'], counts['different_flags']), (2, 1, 1))
        for v in (c, human, disabled):
            self.assertIsNone(controller.controls(v, ar.training_bots[v.entity_id], 12.))
        a.account_id = 21
        self.assertIsNone(controller.controls(a, ar.training_bots[10], 12.))
        a.account_id = None
        ar.disabled_training_bots.add(10)
        self.assertIsNone(controller.controls(a, ar.training_bots[10], 12.))

    def test_ties_use_rounded_distance_vehicle_arrival_held_time_and_input_order(self):
        a = vehicle(2, 0)
        d = room([a])
        # All starts round to 0.0 m. The second waypoint identifies the chosen demonstration.
        rows = []
        for number, (name, arrival, held) in enumerate([
                ('Other', 10, 30), ('Maus', 21, 35), ('Maus', 20, 12),
                ('Maus', 20, 24), ('Maus', 20, 24)]):
            points = [[number * .01, 0, 0], [number, 0, 3], [0, 0, 11], [0, 0, 20]]
            rows.append(path(vehicle=name, arrival=arrival, held_seconds=held, path=points))
        controller = CaptureRoutePolicy.from_demonstrations([demo(*rows)]).attach(d, 1)
        controller.controls(a, d.arena.training_bots[2], 10.)
        self.assertEqual(controller.assignments[2].points[1], (3., 0., 3.))

    def test_known_geometry_mode_and_single_assignment(self):
        a = vehicle(1, 0)
        policy = CaptureRoutePolicy.from_demonstrations([demo(path(), point=[0, 0, 40, 28])])
        cases = [('supremacy', 'fort', 40, 28), ('encounter', 'canyon', 40, 28),
                 ('encounter', 'fort', 41, 28), ('encounter', 'fort', 40, 30)]
        for mode, key, centre, radius in cases:
            d = room([a])
            d.arena.map_spec.key = key
            d.arena.battle_mode = mode
            d.arena.base_capture.point = CapturePoint((0, 0, centre), radius)
            controller = policy.attach(d, 1)
            with self.subTest(mode=mode, key=key, centre=centre, radius=radius):
                self.assertIsNone(controller.controls(a, d.arena.training_bots[1], 10.))
                self.assertEqual(controller.stats['assigned'], 0)
                if mode == 'encounter':
                    self.assertTrue(controller.assigned)
        d = room([a])
        d.arena.base_capture.point = CapturePoint((300., 5., 200.))
        newer = CaptureRoutePolicy.from_demonstrations([demo(path())]).attach(d, 1)
        self.assertIsNone(newer.controls(a, d.arena.training_bots[1], 10.))
        self.assertEqual(newer.stats['assigned'], 0)

    def test_ordinary_flags_holding_and_irreversible_release(self):
        a = vehicle(1, 0)
        d = room([a])
        ai = d.arena.training_bots[1]
        c = CaptureRoutePolicy.from_demonstrations([demo(path())]).attach(d, 1)
        self.assertEqual(c.controls(a, ai, 10.), 1)
        a.pose.yaw = 1.
        self.assertEqual(c.controls(a, ai, 11.), 4)
        a.pose.position = (0, 0, 6.)
        a.pose.yaw = 0.
        ai.passing = (1, 0, 1)
        ai.passing_until = 13.
        self.assertIsNone(c.controls(a, ai, 12.))
        self.assertEqual(c.assignments[1].index, 3)
        self.assertEqual(c.controls(a, ai, 13.), 1)
        a.pose.position = (0, 0, 20.)
        self.assertEqual(c.controls(a, ai, 14.), 0)
        d.arena.base_capture.view = lambda: ((0, 0), True)
        ai.visible = {99}
        self.assertIsNone(c.controls(a, ai, 15.))
        ai.visible.clear()
        self.assertEqual(c.controls(a, ai, 15.1), 0)
        a.pose.position = (24., 0, 8.)
        self.assertIsNone(c.controls(a, ai, 16.))
        a.pose.position = (0, 0, 0)
        self.assertIsNone(c.controls(a, ai, 17.))
        self.assertEqual(c.stats['released'], 1)
        self.assertEqual(c.stats['held'], 2)

    def test_nonprogress_timer_immobility_and_finish(self):
        a = vehicle(1, 0)
        d = room([a])
        ai = d.arena.training_bots[1]
        c = CaptureRoutePolicy.from_demonstrations([demo(path())]).attach(d, 1)
        a.flags = 1
        self.assertEqual(c.controls(a, ai, 10.), 1)
        self.assertEqual(c.stats['different_flags'], 0)
        d.traffic.immobilized = lambda v: True
        self.assertIsNone(c.controls(a, ai, 20.))
        d.traffic.immobilized = lambda v: False
        self.assertEqual(c.controls(a, ai, 24.), 1)
        self.assertIsNone(c.controls(a, ai, 24.1))
        self.assertEqual(c.stats['released'], 1)
        d.arena.finished_at = 25.
        a.pose.position = (0, 0, 20.)
        self.assertIsNone(c.controls(a, ai, 26.))

    def test_existing_assignment_cannot_apply_in_another_map_or_objective(self):
        a = vehicle(1, 0)
        d = room([a])
        ai = d.arena.training_bots[1]
        c = CaptureRoutePolicy.from_demonstrations([demo(path())]).attach(d, 1)
        self.assertEqual(c.controls(a, ai, 10.), 1)
        d.arena.map_spec.key = 'canyon'
        self.assertIsNone(c.controls(a, ai, 11.))
        d.arena.map_spec.key = 'fort'
        d.arena.base_capture.point = CapturePoint((400., 2., 350.))
        self.assertIsNone(c.controls(a, ai, 12.))
