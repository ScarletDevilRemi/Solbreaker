"""Local game movement imitation from six seconds of observed vehicle motion."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np


HORIZON = 3.
HISTORY = 7
ALLY_RANGE = 100.
SUPPORT_RANGE = 75.
PROBE_DISTANCE = 12.
ACTIONS = ('hold', 'brake', 'advance', 'turn_left', 'turn_right', 'coast')
FEATURE_NAMES = tuple(f'{kind}_{i}' for kind in ('forward', 'right', 'speed')
                      for i in range(6)) + (
    'heading_available', 'grade_ahead', 'grade_behind', 'grade_left', 'grade_right',
    'terrain_available', 'center_ahead', 'center_right', 'center_distance', 'center_available',
    'ally_ahead', 'ally_right', 'ally_distance', 'ally_available',
    'support_ahead', 'support_right', 'support_distance', 'support_count', 'support_available',
)
HISTORY_WIDTH = 19
FORMAT = 'solbreaker-movement-v1'
MAX_MODEL_BYTES = 384 * 1024


@dataclass(frozen=True)
class MovementContext:
    heights: Callable[[float, float], float] | None = None
    center: tuple | None = None
    ally: tuple | None = None
    support: tuple | None = None
    support_count: int = 0


@dataclass(frozen=True)
class MovementPrediction:
    dx: float
    dz: float
    forward_m: float
    right_m: float
    move_probability: float
    has_heading: bool
    action: str


def observation(history_xz, context=None):
    """Encode only equally spaced, oldest-first samples and the current visible context."""
    h = np.asarray(history_xz, dtype=np.float64)
    if h.shape != (HISTORY, 2) or not np.isfinite(h).all():
        raise ValueError('Expected seven finite X/Z positions at one-second intervals')
    steps = np.diff(h, axis=0)
    speeds = np.linalg.norm(steps, axis=1)
    if speeds.max() > 45.:
        raise ValueError('Discontinuous vehicle history')
    # A stopped vehicle may retain a recent travel direction. From a standing
    # start there is no observed heading, so its world direction is left unset.
    heading = np.array([0., 1.])
    has_heading = False
    for delta in [steps[-2:].sum(axis=0), *reversed(steps)]:
        length = np.linalg.norm(delta)
        if length >= .75:
            heading = delta / length
            has_heading = True
            break
    right = np.array([heading[1], -heading[0]])
    axes = np.stack((heading, right))
    forward = steps @ heading
    lateral = steps @ right
    x = np.zeros(len(FEATURE_NAMES))
    x[:HISTORY_WIDTH] = np.r_[forward / 10., lateral / 10., speeds / 10., float(has_heading)]
    context = context or MovementContext()
    if context.heights is not None and has_heading:
        center = float(context.heights(*h[-1]))
        for i, direction in enumerate((heading, -heading, -right, right)):
            hit = float(context.heights(*(h[-1] + direction * PROBE_DISTANCE)))
            x[19+i] = np.clip((hit - center) / PROBE_DISTANCE, -1., 1.)
        x[23] = 1.
    def place(point, offset, scale):
        if point is None:
            return
        vector = np.asarray(point, dtype=float)
        if vector.shape != (2,) or not np.isfinite(vector).all():
            raise ValueError('Invalid game context position')
        delta = vector - h[-1]
        x[offset:offset+2] = np.clip(axes @ delta / scale, -2., 2.) if has_heading else 0.
        x[offset+2] = min(2., np.linalg.norm(delta) / scale)
    place(context.center, 24, 260.)
    x[27] = float(context.center is not None)
    place(context.ally, 28, ALLY_RANGE)
    x[31] = float(context.ally is not None)
    place(context.support, 32, SUPPORT_RANGE)
    if type(context.support_count) is not int or not 0 <= context.support_count <= 6:
        raise ValueError('Invalid game support count')
    x[35] = context.support_count / 6.
    x[36] = float(context.support is not None)
    if not np.isfinite(x).all():
        raise ValueError('Game context must be finite')
    return x, axes, has_heading


def action_label(local_displacement, past_speed, has_heading):
    forward, right = local_displacement
    travel = math.hypot(forward, right)
    if travel < 3.:
        return 0
    if has_heading and abs(right) > .45 * travel and abs(right) > 2.:
        return 3 if right < 0. else 4
    if past_speed > 2. and travel < .62 * HORIZON * past_speed:
        return 1
    if travel > HORIZON * (past_speed * 1.3 + .85):
        return 2
    return 5


def mirror(rows):
    """Mirror the local coordinate frame together with its terrain and neighbors."""
    rows = rows.copy()
    rows[:, 6:12] *= -1
    rows[:, [21, 22]] = rows[:, [22, 21]]
    rows[:, [25, 29, 33]] *= -1
    return rows


def probabilities(scores):
    values = np.clip(scores, .002, 1.)
    return values / np.sum(values, axis=-1, keepdims=True)


class MovementPolicy:
    def __init__(self, mean, scale, projection, bias, coefficients, prior, use_context):
        self.mean, self.scale = mean, scale
        self.projection, self.bias = projection, bias
        self.coefficients = coefficients
        self.prior, self.use_context = prior, use_context

    def design(self, x):
        x = (np.asarray(x, dtype=float) - self.mean) / self.scale
        x = np.clip(x, -5., 5.)
        if not self.use_context:
            x = x.copy()
            x[..., HISTORY_WIDTH:] = 0.
        return np.concatenate((np.ones((*x.shape[:-1], 1)), x,
                               np.tanh(x @ self.projection + self.bias)), axis=-1)

    def forecast(self, features):
        features = np.asarray(features)
        # Average reflected predictions to enforce the game's left/right symmetry.
        def evaluate(x):
            y = self.design(x) @ self.coefficients
            base = np.stack((x[:, 5], x[:, 11]), axis=-1) * (10. * HORIZON)
            movement = np.clip(y[:, :2] * 20. + self.prior * base, -64., 64.)
            return movement, probabilities(y[:, 2:])
        movement, probs = evaluate(features)
        inverse, p_inv = evaluate(mirror(features))
        inverse[:, 1] *= -1
        p_inv[:, [3, 4]] = p_inv[:, [4, 3]]
        return (movement + inverse) * .5, (probs + p_inv) * .5

    def predict(self, history_xz, *, context=None):
        x, axes, heading = observation(history_xz, context)
        moves, choices = self.forecast(x[None, :])
        local = moves[0] if heading else np.zeros(2)
        world = local @ axes
        return MovementPrediction(float(world[0]), float(world[1]), float(local[0]),
                                  float(local[1]), float(1. - choices[0, 0]), heading,
                                  ACTIONS[int(choices[0].argmax())])

    def to_dict(self):
        return dict(format=FORMAT, features=list(FEATURE_NAMES), actions=list(ACTIONS),
                    prior=self.prior, use_context=self.use_context,
                    **{k: getattr(self, k).tolist() for k in
                       ('mean', 'scale', 'projection', 'bias', 'coefficients')})

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as source:
            raw = source.read(MAX_MODEL_BYTES + 1)
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError('Movement model is too large')
        try:
            return cls.from_dict(json.loads(raw))
        except (TypeError, RecursionError, OverflowError) as exc:
            raise ValueError('Invalid movement model document') from exc

    @classmethod
    def from_dict(cls, d):
        expected = {'format', 'features', 'actions', 'mean', 'scale', 'projection',
                    'bias', 'coefficients', 'prior', 'use_context'}
        if (not isinstance(d, dict) or set(d) != expected or d['format'] != FORMAT
                or d['features'] != list(FEATURE_NAMES) or d['actions'] != list(ACTIONS)
                or type(d['use_context']) is not bool or type(d['prior']) not in (int, float)
                or not 0 <= d['prior'] <= 1):
            raise ValueError('Invalid movement model format')
        def array(key, shape):
            a = np.asarray(d[key])
            if (a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all()
                    or np.max(np.abs(a), initial=0.) > 1e4):
                raise ValueError(f'Invalid movement model {key}')
            return a.astype(np.float64)
        if not isinstance(d['bias'], list) or not 0 <= len(d['bias']) <= 64:
            raise ValueError('Invalid movement model width')
        width, nf = len(d['bias']), len(FEATURE_NAMES)
        mean, scale = array('mean', (nf,)), array('scale', (nf,))
        if np.any(scale < .025):
            raise ValueError('Invalid movement model scale')
        return cls(mean, scale, array('projection', (nf, width)), array('bias', (width,)),
                   array('coefficients', (1+nf+width, 2+len(ACTIONS))),
                   float(d['prior']), d['use_context'])
