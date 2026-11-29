"""Predict a local game travel waypoint from public map geometry and recent friendly motion."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


HORIZON = 15.
FEATURES = (
    'velocity_forward', 'velocity_right', 'drift_forward', 'drift_right',
    'older_forward', 'older_right', 'speed', 'older_speed', 'recent_acceleration',
    'battle_time', 'spawn_progress', 'spawn_offset', 'flag_forward', 'flag_right',
    'flag_range', 'edge_forward', 'edge_back', 'edge_left', 'edge_right',
    'grade_forward', 'grade_back', 'grade_left', 'grade_right', 'grade_on_course',
    'ally_forward', 'ally_right', 'ally_range', 'ally_known',
    'group_forward', 'group_right', 'group_range', 'group_size', 'group_known',
)
FORMAT = 'solbreaker-game-waypoint-v1'
PERMUTE = [1, 3, 5, 11, 13, 25, 29]


@dataclass(frozen=True)
class PublicMap:
    base: np.ndarray
    axes: np.ndarray
    flag: np.ndarray
    bounds: np.ndarray
    span: float

    @classmethod
    def from_spec(cls, spec, team):
        if type(team) is not int or team not in (1, 2) or spec.capture_point is None:
            raise ValueError('Encounter spawn and capture locations are required')
        bases = np.asarray([np.mean(points, axis=0) for points in spec.team_spawns])
        base = bases[team-1]
        delta = bases[2-team]-base
        span = float(np.linalg.norm(delta))
        if not np.isfinite(span) or span < 1.:
            raise ValueError('Invalid map spawn axis')
        heading = delta / span
        right = np.array([heading[1], -heading[0]])
        bounds = np.asarray(spec.bounds).reshape(2, 2)
        flag = np.asarray(spec.capture_point.position)[[0, 2]]
        if not np.isfinite(flag).all() or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            raise ValueError('Invalid public map bounds or capture location')
        return cls(base, np.stack((heading, right)), flag, bounds, span)

    def encode(self, history, elapsed, context):
        h = np.asarray(history, dtype=float)
        if h.shape != (7, 2) or not np.isfinite(h).all() or not np.isfinite(elapsed):
            raise ValueError('Expected seven one-second game observations')
        steps = np.diff(h, axis=0)
        if np.linalg.norm(steps, axis=1).max() > 45.:
            raise ValueError('Discontinuous game motion')
        pos = h[-1]
        recent = self.axes @ steps[-1]
        mid = self.axes @ steps[-3:].mean(axis=0)
        old = self.axes @ steps[:3].mean(axis=0)
        speed, old_speed = np.linalg.norm(recent), np.linalg.norm(old)
        x = [*recent/10., *mid/10., *old/10., speed/10., old_speed/10., (speed-old_speed)/10.,
             np.clip(elapsed/180., 0., 3.), *(self.axes @ (pos-self.base))/self.span,
             *(self.axes @ (self.flag-pos))/self.span, np.linalg.norm(self.flag-pos)/self.span]
        forward, right = self.axes
        directions = (forward, -forward, -right, right)
        for direction in directions:
            distance = min((self.bounds[int(d > 0), axis]-pos[axis])/d for axis, d in
                           enumerate(direction) if abs(d) > 1e-6)
            x.append(np.clip(distance/self.span, 0., 2.))
        course = steps[-3:].mean(axis=0)
        length = np.linalg.norm(course)
        course = course / length if length > .5 else forward
        y = context.heights(*pos) if context.heights else 0.
        for direction in (*directions, course):
            slope = (context.heights(*(pos + direction*35.))-y)/35. if context.heights else 0.
            x.append(np.clip(slope, -1., 1.))
        for point in (context.ally, context.support):
            offset = np.asarray(point)-pos if point is not None else np.zeros(2)
            if offset.shape != (2,):
                raise ValueError('Invalid friendly position')
            x.extend((*((self.axes @ offset)/100.), np.linalg.norm(offset)/100., float(point is not None)))
        if type(context.support_count) is not int or not 0 <= context.support_count <= 6:
            raise ValueError('Invalid observed teammate count')
        x.insert(-1, context.support_count/6.)
        row = np.asarray(x)
        if row.shape != (len(FEATURES),) or not np.isfinite(row).all():
            raise ValueError('Invalid public game context')
        return row


def reflected(x):
    y = x.copy()
    y[:, PERMUTE] *= -1.
    y[:, [17, 18]] = y[:, [18, 17]]
    y[:, [21, 22]] = y[:, [22, 21]]
    return y


class WaypointPolicy:
    def __init__(self, mean, scale, projection, coefficients, context):
        self.mean, self.scale = mean, scale
        self.projection, self.coefficients, self.context = projection, coefficients, context

    def design(self, x):
        z = np.clip((x-self.mean)/self.scale, -4., 4.)
        if not self.context:
            z = z.copy()
            z[:, 9:] = 0.
        return np.column_stack((np.ones(len(x)), z, np.tanh(z@self.projection)))

    def forecast(self, x):
        y = self.design(x) @ self.coefficients
        r = self.design(reflected(x)) @ self.coefficients
        r[:, 1] *= -1.
        return (y+r)*.5*60. + x[:, 2:4] * (10.*HORIZON*.35)

    def goal(self, history_xz, elapsed, public_map, context):
        x = public_map.encode(history_xz, elapsed, context)
        delta = self.forecast(x[None, :])[0] @ public_map.axes
        length = np.linalg.norm(delta)
        if length > 180.:
            delta *= 180./length
        return tuple(np.clip(np.asarray(history_xz[-1])+delta, *public_map.bounds))

    def to_dict(self):
        return {'format': FORMAT, 'features': list(FEATURES), 'context': self.context,
                **{k: getattr(self, k).tolist() for k in ('mean', 'scale', 'projection', 'coefficients')}}

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as f:
            raw = f.read(200_001)
        if len(raw) > 200_000:
            raise ValueError('Waypoint model too large')
        try:
            d = json.loads(raw)
            if (not isinstance(d, dict) or d.get('format') != FORMAT or d.get('features') != list(FEATURES)
                    or type(d.get('context')) is not bool):
                raise ValueError('Unknown waypoint model')
            def array(key):
                a = np.asarray(d[key])
                if a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or np.max(abs(a), initial=0.) > 1e4:
                    raise ValueError('Invalid waypoint model coefficients')
                return a.astype(float)
            mean, scale, p, coef = map(array, ('mean', 'scale', 'projection', 'coefficients'))
            n = len(FEATURES)
            if (mean.shape != (n,) or scale.shape != (n,) or min(scale)<.025 or p.ndim != 2
                    or p.shape[0] != n or p.shape[1]>64 or coef.shape!=(1+n+p.shape[1], 2)):
                raise ValueError('Unknown waypoint model dimensions')
            return cls(mean, scale, p, coef, d['context'])
        except (KeyError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError('Invalid waypoint model') from exc
