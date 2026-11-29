"""Follow successful friendly minimap routes using ordinary Encounter drive inputs."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from .map_catalog import supported_maps


FORMAT = 'solbreaker-encounter-capture-routes-v1'
MAX_MODEL_BYTES = 4 * 1024 * 1024
_MAX_ROUTES = 256
_MAX_POINTS = 65536
_KNOWN_MAPS = frozenset(supported_maps())
_ROUTE_FIELDS = {'map', 'side', 'vehicle', 'arrival', 'held_seconds', 'path'}


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _numeric(value, low, high):
    # A bounded comparison also rejects NaN, infinities and enormous JSON integers.
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError('Invalid capture route numeric value')
    return float(value)


def _vector(values, size):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError('Invalid capture route coordinates')
    return tuple(_numeric(value, -8192, 8192) for value in values)


def _map_side(key, team):
    if not isinstance(key, str) or key not in _KNOWN_MAPS or type(team) is not int or team not in (1, 2):
        raise ValueError('Unknown capture route map or team')


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate capture model field')
    return result


@dataclass(frozen=True)
class _Route:
    map_key: str
    team: int
    vehicle: str
    arrival: float
    held_seconds: float
    points: tuple
    circle: tuple | None

    @classmethod
    def parse(cls, row):
        if not isinstance(row, dict) or set(row) not in (_ROUTE_FIELDS, _ROUTE_FIELDS | {'point'}):
            raise ValueError('Invalid capture route fields')
        _map_side(row['map'], row['side'])
        vehicle = row['vehicle']
        if not isinstance(vehicle, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,96}', vehicle) is None:
            raise ValueError('Invalid capture route vehicle name')
        path = row['path']
        if not isinstance(path, (list, tuple)) or not 4 <= len(path) <= 1024:
            raise ValueError('Invalid capture route length')
        points = tuple(_vector(point, 3) for point in path)
        circle = None
        if 'point' in row:
            circle = _vector(row['point'], 4)
            if not 0 < circle[3] <= 1024 or _distance(circle, points[-1]) > circle[3] + .02:
                raise ValueError('Capture route does not end inside its recorded objective')
        return cls(row['map'], row['side'], vehicle, _numeric(row['arrival'], 0, 3600),
                   _numeric(row['held_seconds'], 12, 3600), points, circle)

    def matches_objective(self, point):
        if self.circle is not None:
            # Original demonstrations retain the author's full objective geometry.
            if any(abs(a - b) > .02 for a, b in zip(self.circle, (*point.position, point.radius))):
                return False
        # Newer captures record only the settled endpoint, quantized to centimetres.
        return _distance(point.position, self.points[-1]) <= point.radius + .02


@dataclass(frozen=True)
class CaptureRoutePolicy:
    routes: tuple

    @classmethod
    def from_bytes(cls, raw):
        if not isinstance(raw, bytes) or len(raw) > MAX_MODEL_BYTES:
            raise ValueError('Invalid or oversized capture route model')
        try:
            doc = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_keys)
        except (UnicodeError, RecursionError) as exc:
            raise ValueError('Invalid capture route model JSON') from exc
        if (not isinstance(doc, dict) or set(doc) != {'format', 'routes'} or doc['format'] != FORMAT
                or not isinstance(doc['routes'], list)):
            raise ValueError('Unknown capture route model format')
        return cls._from_rows(doc['routes'])

    @classmethod
    def _from_rows(cls, rows):
        routes = []
        count = 0
        for row in rows:
            if len(routes) >= _MAX_ROUTES:
                raise ValueError('Too many capture routes')
            route = _Route.parse(row)
            count += len(route.points)
            if count > _MAX_POINTS:
                raise ValueError('Too many capture route coordinates')
            routes.append(route)
        if not routes:
            raise ValueError('Capture model contains no routes')
        return cls(tuple(routes))

    @classmethod
    def from_demonstrations(cls, documents):
        """Export ordered teacher records, discarding source IDs, seats and scores."""
        if not isinstance(documents, (list, tuple)) or len(documents) > _MAX_ROUTES:
            raise ValueError('Invalid capture demonstration collection')

        def rows():
            for doc in documents:
                if not isinstance(doc, dict) or not isinstance(doc.get('paths'), (list, tuple)):
                    raise ValueError('Invalid capture demonstration')
                key, team = doc.get('map'), doc.get('side')
                _map_side(key, team)
                for path in doc['paths']:
                    required = ('vehicle', 'arrival', 'held_seconds', 'path')
                    if not isinstance(path, dict) or not all(field in path for field in required):
                        raise ValueError('Invalid capture demonstration path')
                    row = {field: path[field] for field in required}
                    row.update(map=key, side=team)
                    if 'point' in doc:
                        row['point'] = doc['point']
                    yield row
        return cls._from_rows(rows())

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as stream:
            return cls.from_bytes(stream.read(MAX_MODEL_BYTES + 1))

    def to_bytes(self):
        rows = []
        for route in self.routes:
            row = dict(map=route.map_key, side=route.team, vehicle=route.vehicle,
                       arrival=route.arrival, held_seconds=route.held_seconds, path=route.points)
            if route.circle is not None:
                row['point'] = route.circle
            rows.append(row)
        raw = json.dumps(dict(format=FORMAT, routes=rows), separators=(',', ':'), allow_nan=False).encode()
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError('Capture route model exceeds file size limit')
        return raw

    def attach(self, director, team):
        if type(team) is not int or team not in (1, 2):
            raise ValueError('Invalid capture route team')
        return _Controller(director, team, self.routes)


@dataclass
class _Playback:
    points: tuple
    index: int = 0
    last_progress: float | None = None
    finished: bool = False

    def controls(self, bot, ai, circle, now, stats):
        if self.finished:
            return None
        pos = bot.pose.position
        if circle.point.contains(pos):
            if circle.view()[1] and ai.visible:
                return None
            stats['held'] += 1
            return 0
        if self.last_progress is None:
            self.last_progress = now
        stop = min(len(self.points), self.index + 10)
        nearest = min(range(max(0, self.index - 2), stop), key=lambda i: (_distance(pos, self.points[i]), -i))
        miss = _distance(pos, self.points[nearest])
        if nearest > self.index and miss < 3.5:
            self.index = nearest
            self.last_progress = now
        if now - self.last_progress > 14 or miss > 10:
            self.finished = True
            stats['released'] += 1
            return None
        if ai.passing is not None and now < ai.passing_until:
            return None
        lookahead = min(7., max(3., 3. + bot.speed * .45))
        index = self.index
        while index < len(self.points) - 1 and _distance(self.points[self.index], self.points[index]) < lookahead:
            index += 1
        goal = self.points[nearest if miss > 5 else index]
        heading = math.atan2(goal[0] - pos[0], goal[2] - pos[2])
        error = (heading - bot.pose.yaw + math.pi) % math.tau - math.pi
        flags = ai.RIGHT if error > .07 else ai.LEFT if error < -.07 else 0
        if abs(error) < .40 and bot.speed < min(7.5, 2.8 + _distance(pos, goal) * .7):
            flags |= ai.FORWARD
        stats['steered'] += 1
        return flags


class _Controller:
    def __init__(self, director, team, routes):
        self.director = director
        self.team = team
        self.routes = routes
        self.assigned = False
        self.map_key = None
        self.objective = None
        self.assignments = {}
        self.stats = Counter(assigned=0, steered=0, held=0, released=0, different_flags=0)

    def _assign(self, arena):
        self.assigned = True
        self.map_key = key = arena.map_spec.key
        self.objective = point = arena.base_capture.point
        routes = [r for r in self.routes if r.map_key == key and r.team == self.team and r.matches_objective(point)]
        if not routes:
            return
        options = []
        for eid, (team, slot) in arena.spawn_slots.items():
            if team != self.team or eid not in arena.training_bots or eid in arena.disabled_training_bots:
                continue
            vehicle = arena.vehicles[eid]
            if (vehicle.account_id is not None or vehicle.team != team or not vehicle.alive
                    or self.director.traffic.immobilized(vehicle)):
                continue
            for i, route in enumerate(routes):
                delta = _distance(vehicle.pose.position, route.points[0])
                if delta <= 10.:
                    options.append((round(delta, 1), vehicle.definition.name != route.vehicle,
                                    route.arrival, -route.held_seconds, slot, i, eid))
        chosen = []
        for *_, i, eid in sorted(options):
            route = routes[i]
            if eid in self.assignments or any(_distance(route.points[0], other) < 9. for other in chosen):
                continue
            self.assignments[eid] = _Playback(route.points)
            chosen.append(route.points[0])
            if len(chosen) == 2:
                break
        self.stats['assigned'] = len(chosen)

    def controls(self, bot, ai, now):
        """Return a drive override after the ordinary decision, or None to keep it."""
        arena = self.director.arena
        if (bot.team != self.team or not arena.started or arena.finished_at
                or arena.battle_mode != 'encounter' or arena.base_capture is None):
            return None
        if not self.assigned:
            if not arena.spawn_slots:
                return None
            self._assign(arena)
        eid = bot.entity_id
        playback = self.assignments.get(eid)
        if (playback is None or arena.map_spec.key != self.map_key or self.objective is not arena.base_capture.point
                or bot.account_id is not None or not bot.alive or eid in arena.disabled_training_bots
                or arena.training_bots.get(eid) is not ai or self.director.traffic.immobilized(bot)):
            return None
        flags = playback.controls(bot, ai, arena.base_capture, now, self.stats)
        if flags is not None and flags != bot.flags:
            self.stats['different_flags'] += 1
        return flags
