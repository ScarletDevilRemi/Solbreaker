"""Rank navigation destinations from an Encounter tank's public minimap observations."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .bot_macro import PublicMap
from .bot_orders import Order
from .connection import atomic_write


ACTIONS = ('stock', 'circle', 'ally', 'group', 'course', 'lane_left', 'lane_right')
STATE = ('late', 'flag_distance', 'ally_distance', 'speed', 'nearby_allies', 'advance')
GEOMETRY = ('travel', 'flag_gain', 'nearest_gain', 'group_gain', 'course_alignment',
            'map_advance', 'lane_change', 'grade', 'absolute_grade', 'local_relief')
WIDTH = len(ACTIONS) * (1 + len(STATE)) + len(GEOMETRY)
PERIOD = 12.
FORMAT = 'solbreaker-game-position-ranker-v1'


def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-5 else np.zeros(2)


def choices(board, position, velocity, elapsed, ally, group, count, stock, height):
    """Generate the same action geometry for observed matches and live simulation."""
    p, v = np.asarray(position, dtype=float), np.asarray(velocity, dtype=float)
    fwd, right = board.axes
    flag_delta = board.flag - p
    to_flag = _unit(flag_delta)
    ally = None if ally is None else np.asarray(ally)
    group = None if group is None else np.asarray(group)
    course = _unit(v)
    speed = float(np.linalg.norm(v))
    destinations = [stock, board.flag, ally, group, p + course*min(80., speed*15.) if speed > .5 else None,
                    p + to_flag*48. - right*36., p + to_flag*48. + right*36.]
    kinds, points, rows = [], [], []
    near = np.linalg.norm(ally-p) if ally is not None else 100.
    relative = (p - board.base) / board.span
    state = np.clip([1., elapsed / 420., np.linalg.norm(flag_delta)/board.span,
                     near/100., speed/12., count/6., np.dot(relative, fwd)], -2., 2.)
    base_height = height(*p)
    for k, dest in enumerate(destinations):
        if dest is None:
            continue
        q = np.clip(np.asarray(dest), board.bounds[0] + 1., board.bounds[1] - 1.)
        delta = q - p
        distance = np.linalg.norm(delta)
        if k and distance < 5.:
            continue
        travel = _unit(delta)
        slope = (height(*q) - base_height) / max(distance, 10.)
        midpoint = (q + p) * .5
        relief = (height(*midpoint) - .5*(height(*q) + base_height)) / max(10., distance)
        def gain(anchor):
            return (np.linalg.norm(anchor - p)-np.linalg.norm(anchor - q))/100. if anchor is not None else 0.
        row = np.zeros(WIDTH)
        row[k*len(state):(k+1)*len(state)] = state
        row[-len(GEOMETRY):] = np.clip((distance/100., gain(board.flag), gain(ally), gain(group),
            np.dot(course, travel), np.dot(fwd, delta)/100., np.dot(right, delta)/100., slope, abs(slope), relief), -2., 2.)
        kinds.append(k); points.append(q); rows.append(row)
    return kinds, points, np.asarray(rows)


@dataclass
class PositionPolicy:
    weights: np.ndarray

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=float)
        if (self.weights.shape != (WIDTH,) or not np.isfinite(self.weights).all()
                or np.abs(self.weights).max() > 1e4):
            raise ValueError('Invalid minimap positioning weights')

    def attach(self, director, team, *, entities=None):
        director.set_position_policy(self, (team,), entities=entities)

    def to_bytes(self):
        data = dict(format=FORMAT, actions=ACTIONS, state=STATE, geometry=GEOMETRY, weights=self.weights.tolist())
        return (json.dumps(data, allow_nan=False) + '\n').encode()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, self.to_bytes())

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as stream:
            raw = stream.read(65537)
        return cls.from_bytes(raw)

    @classmethod
    def from_bytes(cls, raw):
        if not isinstance(raw, bytes) or len(raw) > 65536:
            raise ValueError('Invalid or oversized position policy document')
        try:
            doc = json.loads(raw)
        except (UnicodeError, RecursionError) as error:
            raise ValueError('Invalid position policy document') from error
        if (not isinstance(doc, dict) or set(doc) != {'format', 'actions', 'state', 'geometry', 'weights'}
                or doc['format'] != FORMAT or doc['actions'] != list(ACTIONS)
                or doc['state'] != list(STATE) or doc['geometry'] != list(GEOMETRY)):
            raise ValueError('Unknown minimap positioning model')
        weights = doc['weights']
        if (not isinstance(weights, list) or len(weights) != WIDTH or
                any(type(value) not in (int, float) for value in weights)):
            raise ValueError('Invalid minimap positioning weights')
        try:
            return cls(weights)
        except OverflowError:
            raise ValueError('Invalid minimap positioning weights') from None


class PositionOrders:
    def __init__(self, director, policy, teams, entities=None, *, opponent_policy=None):
        self.director = director
        self.policy = policy
        self.teams = frozenset(teams)
        if not self.teams or not self.teams <= {1, 2}:
            raise ValueError('Choose a game team for the position policy')
        if opponent_policy is not None and len(self.teams) != 1:
            raise ValueError('An opposing position policy requires one primary team')
        self.opponent_policy = opponent_policy
        self.opponent_stats = Counter() if opponent_policy is not None else None
        self.entities = frozenset(entities) if entities is not None else None
        self.boards = {}
        self.decisions = {}
        self.stats = Counter()
        self.training = None

    def order(self, bot, ai, now, stock):
        a = self.director.arena
        eid = bot.entity_id
        opponent = bot.team not in self.teams
        policy = self.opponent_policy if opponent else self.policy
        if (policy is None or self.entities is not None and eid not in self.entities
                or a.battle_mode != 'encounter' or a.base_capture is None or not a.started
                or stock is not None and stock.kind in ('defend', 'investigate')
                or self.director.navigation is None):
            return stock
        point = a.base_capture.point
        if point.contains(bot.pose.position) and stock is not None and stock.kind == 'capture':
            return stock
        last = self.decisions.get(eid)
        if last is not None and last[3] == bot.death_at and now - last[0] < PERIOD:
            return last[2] if last[2] is not None else stock
        raw = stock.goal if stock is not None else self.director.patrol_goal(bot, ai)
        if raw is None:
            return stock
        pos = np.array((bot.pose.position[0], bot.pose.position[2]))
        velocity = (pos-last[1])/(now-last[0]) if last is not None and last[3] == bot.death_at and now>last[0] else np.zeros(2)
        friends = []
        for other in a.vehicles.values():
            if (other is not bot and other.team == bot.team and other.alive
                    and (other.account_id is None or a.players[other.account_id].attached)):
                x, _, z = other.pose.position
                distance = math.hypot(x-pos[0], z-pos[1])
                if distance <= 100.:
                    friends.append((distance, other.entity_id, (x,z)))
        friends.sort()
        group = [p for d, _, p in friends[:6] if d <= 75.]
        if bot.team not in self.boards:
            self.boards[bot.team] = PublicMap.from_spec(a.map_spec, bot.team)
        kinds, points, x = choices(self.boards[bot.team], pos, velocity, now-a.started,
                                  friends[0][2] if friends else None, np.mean(group, axis=0) if group else None,
                                  len(group), (raw[0],raw[2]), a.terrain.height)
        nav = self.director.navigation
        valid, goals = [0], [None]
        for i in range(1,len(kinds)):
            q = points[i]
            node = nav.nearest((q[0], 0., q[1]), rings=2, blocked=ai.route_bad_cells, entity=eid)
            if node is not None:
                valid.append(i); goals.append(nav.point(node))
        features = x[valid]
        scores = features @ policy.weights
        index = int(scores.argmax()) if self.training is None else self.training.choose(a, bot, now, features, scores)
        action = kinds[valid[index]]
        goal = Order('position',goals[index],2.) if index else None
        self.decisions[eid] = (now,pos,goal,bot.death_at)
        stats = self.opponent_stats if opponent else self.stats
        stats['decisions'] += 1
        stats[ACTIONS[action]] += 1
        if last is not None and last[2] != goal:
            stats['goal_changes'] += 1
        return goal if goal is not None else stock
