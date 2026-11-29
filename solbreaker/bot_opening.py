"""A simulator-fitted game opening chooses only the first normal Encounter patrol goal."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .connection import atomic_write


ARMS = ('stock', 'circle', 'three_circle', 'teammate_lane')
FORMAT = 'solbreaker-encounter-opening-v1'
OPENING_SECONDS = 90.


@dataclass(frozen=True)
class OpeningPolicy:
    """Empirical mean competitive reward for each team opening; ties retain the earlier arm."""
    utilities: tuple
    games_per_arm: int

    def __post_init__(self):
        if (len(self.utilities) != len(ARMS)
                or any(type(n) not in (int, float) or not math.isfinite(n) for n in self.utilities)
                or type(self.games_per_arm) is not int or self.games_per_arm < 2):
            raise ValueError('Invalid fitted opening rewards or game count')

    @property
    def arm(self):
        return ARMS[max(range(len(ARMS)), key=self.utilities.__getitem__)]

    def attach(self, director, team, *, entities=None):
        director.set_opening_policy(self.arm, (team,), entities=entities)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(format=FORMAT, arms=ARMS, utilities=self.utilities, games_per_arm=self.games_per_arm)
        atomic_write(path, (json.dumps(data, indent=2) + '\n').encode())

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as stream:
            return cls.from_bytes(stream.read(4097))

    @classmethod
    def from_bytes(cls, raw):
        if len(raw) > 4096:
            raise ValueError('Opening policy exceeds its size limit')
        try:
            data = json.loads(raw)
        except (RecursionError, UnicodeError) as error:
            raise ValueError('Invalid opening policy document') from error
        if (not isinstance(data, dict) or set(data) != {'format', 'arms', 'utilities', 'games_per_arm'}
                or data['format'] != FORMAT or data['arms'] != list(ARMS)
                or not isinstance(data['utilities'], list)):
            raise ValueError('Invalid opening policy document')
        return cls(tuple(data['utilities']), data['games_per_arm'])


class OpeningChoices:
    def __init__(self, director, arm, teams, *, entities=None):
        selected = frozenset(entities) if entities is not None else None
        self.arena = arena = director.arena
        self.goals = {}
        self.stats = Counter()
        self.goal_teams = {}
        teams = tuple(teams)
        arms = arm if isinstance(arm, dict) else dict.fromkeys(teams, arm)
        if (not teams or not set(teams) <= {1, 2} or set(arms) != set(teams)
                or any(action not in ARMS for action in arms.values())):
            raise ValueError('Invalid opening action or team')
        self.team_stats = {team: Counter() for team in arms}
        self.arms = dict(arms)
        if arena.started and arena.step_count:
            raise ValueError('Select a game opening before the first live tick')
        if arena.battle_mode != 'encounter' or arena.base_capture is None:
            return
        circle = arena.base_capture.point.position
        for team in teams:
            arm = arms[team]
            bots = [arena.vehicles[eid] for eid in director.patrols if arena.vehicles[eid].team == team]
            counts = self.team_stats[team]
            counts['configured_seats'] = sum(selected is None or v.entity_id in selected for v in bots)
            counts['changed_initial_goals'] = 0
            if arm == 'three_circle':
                bots = sorted(bots, key=lambda v: (self._distance2(v.pose.position, circle), v.entity_id))[:3]
            for bot in bots:
                if selected is not None and bot.entity_id not in selected:
                    continue
                if arm in ('circle', 'three_circle'):
                    goal = circle
                elif arm == 'teammate_lane' and len(bots) > 1:
                    neighbor = min((v for v in bots if v is not bot),
                                   key=lambda v: (self._distance2(v.pose.position, bot.pose.position), v.entity_id))
                    goal = director.patrols[neighbor.entity_id][0]
                else:
                    continue
                if goal != director.patrols[bot.entity_id][0]:
                    self.goals[bot.entity_id] = goal
                    self.goal_teams[bot.entity_id] = team
                    counts['changed_initial_goals'] += 1
            self.stats.update(counts)

    @staticmethod
    def _distance2(a, b):
        return (a[0]-b[0])**2 + (a[2]-b[2])**2

    def goal(self, entity, ai, stock):
        if (entity not in self.goals or ai.patrol_index != 0 or
                self.arena.started and self.arena.simulation_time - self.arena.started >= OPENING_SECONDS):
            return stock
        if self.arena.started:
            self.stats['live_goal_queries'] += 1
            self.team_stats[self.goal_teams[entity]]['live_goal_queries'] += 1
        return self.goals[entity]
