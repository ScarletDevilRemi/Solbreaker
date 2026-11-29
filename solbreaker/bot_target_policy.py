"""Rank already-visible game entities using local, replay-fitted choice weights."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


FEATURES = ('owner_range', 'nearest_teammate_range', 'teammates_nearby')
FORMAT = 'solbreaker-replay-contact-choice-v1'
POSITION_AGE = 1.
SIGNAL_AGE = 5.


def candidate_features(owner_xz, opponents, allies=()):
    """Compute dimensions in game units for one already-filtered candidate list."""
    def points(values):
        result = np.asarray(values, dtype=float)
        if result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all():
            raise ValueError('Expected finite game X/Z positions')
        return result
    ids = list(opponents)
    if len(ids) > 7:
        raise ValueError('Expected at most seven visible opponents')
    if not ids:
        return ids, np.empty((0, len(FEATURES)))
    owner = points([owner_xz])
    candidates = points([opponents[k] for k in ids])
    allies = list(allies)
    if len(allies) > 6:
        raise ValueError('Expected at most six teammates')
    owner_range = np.linalg.norm(candidates-owner, axis=1)
    if allies:
        ranges = np.linalg.norm(candidates[:, None, :] - points(allies)[None, :, :], axis=2)
        nearest, close = ranges.min(axis=1), (ranges <= 75.).sum(axis=1)
    else:
        nearest, close = np.full(len(ids), 400.), np.zeros(len(ids))
    return ids, np.column_stack((np.minimum(owner_range, 400.)/100.,
                                 np.minimum(nearest, 400.)/100., close/6.))


@dataclass(frozen=True)
class TargetPolicy:
    weights: tuple
    eligible: bool

    def choose(self, owner_xz, visible_opponents, *, allies=(), experimental=False):
        """Return a game entity ID only when a fitted policy has a genuine choice."""
        if (not self.eligible and experimental is not True) or len(visible_opponents) < 2:
            return None
        ids, features = candidate_features(owner_xz, visible_opponents, allies)
        scores = features @ self.weights
        best = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-9, rtol=0.))
        return ids[best[0]] if len(best) == 1 else None

    def to_dict(self):
        return {'format': FORMAT, 'features': list(FEATURES), 'weights': list(self.weights),
                'eligible': self.eligible}

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as stream:
            raw = stream.read(8193)
        if len(raw) > 8192:
            raise ValueError('Game target policy is too large')
        try:
            d = json.loads(raw)
            if (not isinstance(d, dict) or set(d) != {'format', 'features', 'weights', 'eligible'}
                    or d['format'] != FORMAT or d['features'] != list(FEATURES)
                    or type(d['eligible']) is not bool or not isinstance(d['weights'], list)
                    or len(d['weights']) != len(FEATURES)
                    or any(type(x) not in (float, int) or not math.isfinite(x) or abs(x)>100
                           for x in d['weights'])):
                raise ValueError('Invalid game target policy')
        except (RecursionError, OverflowError) as error:
            raise ValueError('Invalid game target policy') from error
        return cls(tuple(d['weights']), d['eligible'])
