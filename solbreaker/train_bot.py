"""Fit and evaluate game movement imitation on anonymized complete replay matches."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .connection import atomic_write
from .learned_bot import (ACTIONS, FEATURE_NAMES, HISTORY, HORIZON, MovementContext,
                          MovementPolicy, action_label, mirror, observation)


@dataclass
class Match:
    ident: str
    x: np.ndarray
    y: np.ndarray
    actions: np.ndarray


def examples(record, terrain=None):
    """Past positions are interpolated within one live segment, ending at a real sample."""
    segments = record['segments']
    contexts = record.get('context', [None] * len(segments))
    if len(contexts) != len(segments):
        raise ValueError('Movement context and segments have different lengths')
    center = ((terrain.MIN + terrain.WIDTH/2., terrain.MIN_Z + terrain.DEPTH/2.)
              if terrain is not None else None)
    features, labels, actions = [], [], []
    for segment, neighbors in zip(segments, contexts):
        values = np.asarray(segment, dtype=float)
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise ValueError('Invalid motion samples')
        times, positions = values[:, 0], values[:, 1:]
        if len(times) < 2:
            continue
        gaps = np.diff(times)
        if (gaps <= 0.).any():
            raise ValueError('Motion samples must be strictly time ordered')
        if neighbors is not None and len(neighbors) != len(values):
            raise ValueError('Expected context at each observed position')
        # Never manufacture movement during sparse observations. A large gap
        # invalidates only the window spanning it, even if the importer missed it.
        cut = np.r_[0, np.cumsum(gaps > 1.05)]
        index = int(np.searchsorted(times, times[0] + HISTORY - 1))
        while index < len(times):
            t = times[index]
            last = int(np.searchsorted(times, t + HORIZON))
            if last == len(times):
                break
            begin = max(0, np.searchsorted(times, t - HISTORY + 1., side='right') - 1)
            if cut[begin] == cut[last]:
                sample_times = np.r_[t + np.arange(1 - HISTORY, 1), t + HORIZON]
                sampled = np.column_stack([np.interp(sample_times, times, column)
                                           for column in positions.T])
                history, future = sampled[:-1], sampled[-1]
                neighbor = None if neighbors is None else neighbors[index]
                ally = support = None
                count = 0
                if neighbor is not None:
                    if len(neighbor) != 5:
                        raise ValueError('Invalid allied observation')
                    ax, az, sx, sz, count = neighbor
                    ally = (ax, az) if ax is not None and az is not None else None
                    support = (sx, sz) if sx is not None and sz is not None else None
                context = MovementContext(terrain.height if terrain else None,
                                          center, ally, support, count)
                movement = future - history[-1]
                if (np.linalg.norm(np.diff(history, axis=0), axis=1).max() <= 45.
                        and np.linalg.norm(movement) <= 45. * HORIZON):
                    x, axes, has_heading = observation(history, context)
                    local = axes @ movement
                    # From rest the compass direction is unobservable. Fit the
                    # action head but give the vector head no directional target.
                    features.append(x)
                    actions.append(action_label(local, x[17] * 10., has_heading))
                    labels.append(local)
            index = max(index + 1, int(np.searchsorted(times, t + 1.)))
    if not features:
        raise ValueError('A match has no complete live movement windows')
    return Match(record['id'], np.asarray(features), np.asarray(labels), np.asarray(actions))


def split(matches):
    if len(matches) < 5 or len({m.ident for m in matches}) != len(matches):
        raise ValueError('Training requires at least five distinct complete matches')
    # The assignment is independent of labels, map, outcome and sampling order.
    ranked = sorted(matches, key=lambda m: hashlib.sha256(
        ('solbreaker-movement-split-v1/' + m.ident).encode()).digest())
    size = max(1, len(ranked)//5)
    return ranked[:-2*size], ranked[-2*size:-size], ranked[-size:]


def fit(matches, width, ridge, use_context):
    features = np.concatenate([m.x for m in matches])
    labels = np.concatenate([m.y for m in matches])
    actions = np.concatenate([m.actions for m in matches])
    weights = np.concatenate([np.full(len(m.x), 1./(len(matches)*len(m.x))) for m in matches])
    x = np.concatenate((features, mirror(features)))
    y = np.concatenate((labels, labels * np.array([1., -1.])))
    swapped = np.array([0, 1, 2, 4, 3, 5])[actions]
    targets = np.eye(len(ACTIONS))[np.r_[actions, swapped]]
    w = np.tile(weights * .5, 2)
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu) ** 2)).clip(.05, None)
    rng = np.random.default_rng(2369)
    projection = rng.normal(0., .28, size=(len(FEATURE_NAMES), width))
    bias = rng.uniform(-1., 1., size=width)
    regularizer = np.eye(1 + len(FEATURE_NAMES) + width) * ridge
    regularizer[0, 0] = 1e-8
    model = MovementPolicy(mu, scale, projection, bias, None, .75, use_context)
    design = model.design(x)
    def solve(values, weight):
        xt = design.T * weight
        return np.linalg.solve(xt @ design + regularizer, xt @ values)
    base = x[:, [5, 11]] * (10. * HORIZON)
    target = (y - model.prior * base) / 20.
    regression = solve(target, w * (x[:, 18] > .5))
    classification = solve(targets, w)
    model.coefficients = np.column_stack((regression, classification))
    return model


def metrics(match, model=None):
    x, y, actions = match.x, match.y, match.actions
    if model is None:
        # Strong, causal baseline: maintain the latest measured velocity.
        move = x[:, [5, 11]] * (HORIZON * 10.)
        labels = np.array([action_label(v, speed * 10., heading)
                           for v, speed, heading in zip(move, x[:, 17], x[:, 18])])
        prob = np.eye(len(ACTIONS))[labels]
    else:
        move, prob = model.forecast(x)
        move[x[:, 18] < .5] = 0.
    true_speed = np.linalg.norm(y, axis=1)
    estimate = np.linalg.norm(move, axis=1)
    error = np.linalg.norm(y - move, axis=1)
    predicted = prob.argmax(axis=1)
    active = actions != 0
    classes = np.unique(actions)
    result = {
        'endpoint_mae_m': float(error.mean()),
        'travel_mae_m': float(np.abs(true_speed - estimate).mean()),
        'action_accuracy': float((predicted == actions).mean()),
        'action_macro_recall': float(np.mean([(predicted[actions == i] == i).mean()
                                              for i in classes])),
        'moving_endpoint_mae_m': float(error[active].mean()) if active.any() else 0.,
        'action_brier': float(np.square(np.eye(len(ACTIONS))[actions] - prob).sum(axis=1).mean()),
        'move_brier': float(np.square((actions != 0).astype(float) - (1. - prob[:, 0])).mean()),
    }
    return result


def average(matches, model):
    rows = [metrics(m, model) for m in matches]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def train(matches):
    train_set, tune_set, test_set = split(matches)
    result = {}
    for name, context in [('history_only', False), ('tactical_context', True)]:
        candidates = []
        for width in (0, 32, 64):
            for ridge in (.0005, .004, .025):
                m = fit(train_set, width, ridge, context)
                v = average(tune_set, m)
                candidates.append((v['endpoint_mae_m'] + 2.*v['action_brier'], width, ridge, v))
        _, width, ridge, tune_metrics = min(candidates, key=lambda c: c[:3])
        model = fit(train_set + tune_set, width, ridge, context)
        result[name] = (model, dict(width=width, ridge=ridge, tuning=tune_metrics))
    report = {
        'schema': 1, 'horizon_s': HORIZON, 'history_seconds': HISTORY-1,
        'split': {p: [m.ident for m in ms] for p, ms in
                  [('train', train_set), ('tune', tune_set), ('test', test_set)]},
        'samples': {m.ident: len(m.x) for m in matches},
        'observed_context': {m.ident: dict(terrain=int(m.x[:, 23].sum()),
                                           ally=int(m.x[:, 31].sum()),
                                           support=int(m.x[:, 36].sum())) for m in matches},
        'test_actions': dict(zip(ACTIONS, map(int, np.bincount(
            np.concatenate([m.actions for m in test_set]), minlength=len(ACTIONS))))),
        'model_selection': {k: params for k, (_, params) in result.items()},
        'test': {}, 'test_matches': {},
    }
    for label, estimator in [('constant_velocity', None)] + [(k, v[0]) for k, v in result.items()]:
        report['test'][label] = average(test_set, estimator)
        report['test_matches'][label] = {m.ident: metrics(m, estimator) for m in test_set}
    return result['tactical_context'][0], report


def load_dataset(path, game):
    with Path(path).open('rb') as source:
        raw = source.read(128 * 1024 * 1024 + 1)
    if len(raw) > 128 * 1024 * 1024:
        raise ValueError('Movement dataset is too large')
    return matches_from_records(json.loads(raw)['matches'], game)


def matches_from_records(records, game):
    from .map_catalog import load_map_spec
    from .terrain import MapTerrain
    if not isinstance(records, list) or not 5 <= len(records) <= 1000:
        raise ValueError('Expected five to 1,000 anonymized match records')
    terrains, matches = {}, []
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get('id'), str)
                or not re.fullmatch(r'[a-zA-Z0-9_-]{4,96}', record['id'])):
            raise ValueError('Invalid anonymized match ID')
        key = record.get('map')
        if game is not None and key not in terrains:
            terrains[key] = MapTerrain(game, load_map_spec(game, key))
        matches.append(examples(record, terrains.get(key)))
    return matches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--game', type=Path, help='Installed Blitz resources for map context')
    args = parser.parse_args(argv)
    from .management import default_game
    from .resource_source import resolve_resource_root
    if len({p.resolve() for p in (args.output, args.report, args.dataset)}) != 3:
        parser.error('Dataset, model and report must be separate files')
    try:
        game = args.game or default_game()
        game = resolve_resource_root(game) if game else None
        model, report = train(load_dataset(args.dataset, game))
        data = json.dumps(model.to_dict(), allow_nan=False, separators=(',', ':')).encode()
        report['model_sha256'] = hashlib.sha256(data).hexdigest()
        summary = json.dumps(report, allow_nan=False, separators=(',', ':')).encode()
        for path, content in ((args.output, data), (args.report, summary)):
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, content)
    except (KeyError, TypeError, ValueError, OSError, np.linalg.LinAlgError) as error:
        parser.exit(2, f'Movement training failed: {error}\n')
    print(f'Movement model saved to {args.output}. Held-out evaluation saved to {args.report}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
