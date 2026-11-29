"""Simulator-fitted choice between stock and imitation travel on local game maps."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .connection import atomic_write


FORMAT = 'solbreaker-movement-gate-v1'
FEATURES = ('bias', 'encounter_circle_proximity', 'nearby_teammate_fraction')


def policy_fingerprint(policy):
    data = json.dumps(policy.to_dict(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class MovementGate:
    weights: tuple
    movement_fingerprint: str

    def __post_init__(self):
        if (not isinstance(self.weights, tuple) or len(self.weights) != 3
                or any(type(n) not in (int, float) or not math.isfinite(n) or abs(n) > 1 for n in self.weights)):
            raise ValueError('Invalid movement gate coefficients')
        if (type(self.movement_fingerprint) is not str or len(self.movement_fingerprint) != 64
                or any(c not in '0123456789abcdef' for c in self.movement_fingerprint)):
            raise ValueError('Invalid base movement model fingerprint')

    def probability(self, location, capture_point, support_count):
        near = 0.
        if capture_point is not None:
            x, _, z = capture_point.position
            distance = math.hypot(location[0] - x, location[1] - z)
            near = max(0., 1. - distance / (4 * capture_point.radius))
        bias, circle, team = self.weights
        return min(1., max(0., bias + circle*near + team*support_count/6.))

    def proposal(self, arena, entity, location, support_count):
        point = arena.base_capture.point if arena.base_capture is not None else None
        probability = self.probability(location, point, support_count)
        if probability in (0., 1.):
            return bool(probability)
        # One choice per game second. Use an independent deterministic draw;
        # selecting a controller must not consume the engine's random sequence.
        stamp = (arena.step_count - 1) // round(1/arena.STEP)
        key = f'{arena.result_id}:{entity}:{stamp}'.encode('ascii')
        draw = int.from_bytes(sha256(key).digest()[:8], 'big') / 2**64
        return draw < probability

    def attach(self, director, team):
        if director.movement is None or director.movement.teams != {team}:
            raise ValueError('Configure the selected movement team before attaching its gate')
        if policy_fingerprint(director.movement.policy) != self.movement_fingerprint:
            raise ValueError('Gate was fitted to a different movement model')
        director.movement.gate = self

    @classmethod
    def load(cls, path, policy):
        with Path(path).open('rb') as source:
            raw = source.read(4097)
        if len(raw) > 4096:
            raise ValueError('Movement gate document exceeds its size limit')
        try:
            obj = json.loads(raw)
            if (not isinstance(obj, dict) or set(obj) != {'format', 'features', 'weights', 'movement_fingerprint'}
                    or obj['format'] != FORMAT or obj['features'] != list(FEATURES)
                    or not isinstance(obj['weights'], list)):
                raise ValueError('Invalid movement gate document')
            gate = cls(tuple(obj['weights']), obj['movement_fingerprint'])
        except (RecursionError, UnicodeError) as error:
            raise ValueError('Invalid movement gate document') from error
        if gate.movement_fingerprint != policy_fingerprint(policy):
            raise ValueError('Gate was fitted to a different movement model')
        return gate

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = dict(format=FORMAT, features=list(FEATURES), weights=self.weights,
                   movement_fingerprint=self.movement_fingerprint)
        atomic_write(path, (json.dumps(obj, indent=2) + '\n').encode('utf-8'))
