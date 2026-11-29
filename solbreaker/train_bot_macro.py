"""Train a map-relative 15-second game travel forecast on complete replay groups."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .bot_macro import FEATURES, HORIZON, PublicMap, WaypointPolicy, reflected
from .connection import atomic_write
from .learned_bot import MovementContext
from .map_catalog import load_map_spec
from .resource_source import resolve_resource_root
from .terrain import MapTerrain


@dataclass
class TravelMatch:
    ident: str
    features: np.ndarray
    moves: np.ndarray
    flags: np.ndarray
    weights: np.ndarray | None = None


def openings(match):
    selected = match.features[:, 9] * 180. <= 30.
    return TravelMatch(match.ident, match.features[selected], match.moves[selected], match.flags[selected])


def augmented(owner, allies):
    allies = [a for a in allies if len(a.moves)]
    if not allies:
        return owner
    rows = [owner, *allies]
    weights = [np.full(len(owner.moves), .65/len(owner.moves))]
    weights.extend(np.full(len(a.moves), .35/(len(allies)*len(a.moves))) for a in allies)
    features = np.concatenate([m.features for m in rows])
    moves = np.concatenate([m.moves for m in rows])
    flags = np.concatenate([m.flags for m in rows])
    return TravelMatch(owner.ident, features, moves, flags, np.concatenate(weights))


def samples(record, public_map, terrain):
    x, y, flag = [], [], []
    start = record['evidence']['period_start']
    for segment, neighbors in zip(record['segments'], record['context'], strict=True):
        values = np.asarray(segment, dtype=float)
        if (values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all()
                or len(neighbors) != len(values)):
            raise ValueError('Invalid live vehicle movement segment')
        times, pos = values[:, 0], values[:, 1:]
        gap = np.diff(times)
        if np.any(gap <= 0):
            raise ValueError('Expected ordered movement observations')
        cuts = np.r_[0, np.cumsum(gap > 1.05)]
        i = int(np.searchsorted(times, times[0] + 6.))
        while i < len(times):
            t = times[i]
            end = np.searchsorted(times, t + HORIZON)
            if end == len(times):
                break
            first = max(0, np.searchsorted(times, t-6., side='right') - 1)
            if cuts[first] == cuts[end]:
                target_times = np.r_[t + np.arange(-6, 1), t+HORIZON]
                p = np.column_stack([np.interp(target_times, times, v) for v in pos.T])
                ns = neighbors[i]
                if ns is None:
                    context = MovementContext(heights=terrain.height)
                else:
                    ax, az, sx, sz, n = ns
                    context = MovementContext(heights=terrain.height, ally=(ax, az) if ax is not None else None,
                                              support=(sx, sz) if sx is not None else None, support_count=n)
                x.append(public_map.encode(p[:-1], t-start, context))
                y.append(public_map.axes @ (p[-1]-pos[i]))
                flag.append(public_map.axes @ (public_map.flag-pos[i]))
            i = max(i+1, np.searchsorted(times, t+2.))
    if not x:
        raise ValueError('No complete 21-second live movement windows')
    return TravelMatch(record['id'], np.asarray(x), np.asarray(y), np.asarray(flag))


def fit(groups, width, ridge, context):
    rows = np.concatenate([g.features for g in groups])
    labels = np.concatenate([g.moves for g in groups])
    x = np.concatenate((rows, reflected(rows)))
    y = np.concatenate((labels, labels*np.array([1., -1.])))
    w = np.tile(np.concatenate([(.5/len(groups))*(
        g.weights if g.weights is not None else np.full(len(g.features), 1./len(g.features)))
        for g in groups]), 2)
    mean = w @ x
    scale = np.maximum(.05, np.sqrt(w @ ((x-mean)**2)))
    projection = np.random.default_rng(61513).normal(0., .22, size=(len(FEATURES), width))
    model = WaypointPolicy(mean, scale, projection, None, context)
    d = model.design(x)
    penalty = np.eye(d.shape[1])*ridge
    penalty[0, 0] = 1e-8
    target = (y-x[:, 2:4]*(10.*HORIZON*.35))/60.
    dw = d.T*w
    model.coefficients = np.linalg.solve(dw@d + penalty, dw@target)
    return model


def assess(match, policy):
    x, actual, flag = match.features, match.moves, match.flags
    if isinstance(policy, WaypointPolicy):
        predicted = policy.forecast(x)
    elif policy == 'velocity':
        predicted = x[:, :2]*(10.*HORIZON)
    elif policy == 'flag':
        dist = np.linalg.norm(flag, axis=1).clip(.1, None)
        predicted = flag*np.minimum(1., x[:, 6]*10.*HORIZON/dist)[:, None]
    elif policy == 'hold':
        predicted = np.zeros_like(actual)
    else:
        raise ValueError('Unknown travel baseline')
    travel = np.linalg.norm(actual, axis=1)
    pred_travel = np.linalg.norm(predicted, axis=1)
    errors = np.linalg.norm(predicted-actual, axis=1)
    moving = travel >= 15.
    true_progress = np.linalg.norm(flag, axis=1)-np.linalg.norm(flag-actual, axis=1)
    pred_progress = np.linalg.norm(flag, axis=1)-np.linalg.norm(flag-predicted, axis=1)
    meaningful = abs(true_progress)>=10.
    approach_accuracy = (float((np.sign(pred_progress[meaningful]) == np.sign(true_progress[meaningful])).mean())
                         if meaningful.any() else None)
    return {'endpoint_mae_m': float(errors.mean()), 'travel_mae_m': float(abs(pred_travel-travel).mean()),
            'moving_endpoint_mae_m': float(errors[moving].mean()) if moving.any() else None,
            'flag_progress_mae_m': float(abs(pred_progress-true_progress).mean()),
            'flag_approach_accuracy': approach_accuracy}


def mean_scores(groups, policy):
    rows = [assess(g, policy) for g in groups]
    return {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
            if any(r[k] is not None for r in rows) else None for k in rows[0]}


def train(groups, split, allies=None, opening_only=False, evaluate_test=True):
    if (set(split) != {'train', 'tune', 'test'} or set().union(*map(set, split.values())) != set(groups)
            or sum(map(len, split.values())) != len(groups) or len(split['train']) < 3
            or not split['tune'] or not split['test']):
        raise ValueError('Expected complete, disjoint replay splits')
    original = groups
    groups = {k: openings(v) for k,v in groups.items()} if opening_only else groups
    if any(not len(g.features) for g in groups.values()):
        raise ValueError('Every replay needs a complete window in the selected period')
    dev, tune, test = ([groups[k] for k in split[part]] for part in ('train','tune','test'))
    fitting = {g.ident: augmented(g,(allies or {}).get(g.ident, [])) for g in dev}
    train_rows = [fitting[g.ident] for g in dev]
    models, selection = {}, {}
    for name, context in [('history_only',False),('public_map',True)]:
        candidates = []
        for width in (0, 32):
            for ridge in (.004, .035, .2):
                held = [assess(g, fit([row for row in train_rows if row.ident != g.ident], width, ridge, context))
                        for g in dev]
                err = float(np.mean([r['endpoint_mae_m'] for r in held]))
                candidates.append((err, width, ridge))
        cv, width, ridge = min(candidates)
        before_tune = fit(train_rows, width, ridge, context)
        selection[name] = dict(group_cv_endpoint_mae_m=cv, width=width, ridge=ridge,
                               tune=mean_scores(tune, before_tune),
                               tune_by_match={g.ident: assess(g, before_tune) for g in tune},
                               full_owner_tune=mean_scores([original[k] for k in split['tune']], before_tune))
        models[name] = fit(train_rows+tune, width, ridge, context)
    tune_baselines = {k: mean_scores(tune, k) for k in ('velocity','hold','flag')}
    tactical_err = selection['public_map']['tune']['endpoint_mae_m']
    qualified = (tactical_err <= .95*tune_baselines['velocity']['endpoint_mae_m']
                 and tactical_err <= 1.05*selection['history_only']['tune']['endpoint_mae_m'])
    estimators = {'velocity': 'velocity','hold': 'hold','flag': 'flag', **models}
    report = {'horizon_seconds': HORIZON, 'history_seconds': 6, 'stride_seconds': 2,
              'split': split, 'samples': {k: len(g.features) for k,g in groups.items()},
              'opening_only': opening_only, 'augmented': bool(allies),
              'ally_training_windows': {g.ident: len(fitting[g.ident].moves)-len(g.moves) for g in dev},
              'development_qualification': bool(qualified),
              'development_rule': 'Tuning endpoint error at least 5% below velocity and at most 5% above history-only',
              'metric_scope': 'Raw waypoint forecast before map-boundary clipping or game navigation',
              'selection': selection, 'tune_baselines': tune_baselines,
              'test': {k: mean_scores(test, v) for k,v in estimators.items()} if evaluate_test else {},
              'test_by_match': {k: {g.ident: assess(g,v) for g in test}
                                for k,v in estimators.items()} if evaluate_test else {}}
    return models['public_map'],report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game', required=True, type=Path)
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--split-report',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--report',required=True,type=Path)
    p.add_argument('--ally-openings',type=Path)
    p.add_argument('--opening-only',action='store_true')
    p.add_argument('--development-only',action='store_true',help='Skip scoring the reserved replay partition')
    args=p.parse_args(argv)
    try:
        paths = [args.dataset, args.split_report, args.output, args.report]
        if args.ally_openings:
            paths.append(args.ally_openings)
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError('Inputs and outputs require separate files')
        datasets = [args.dataset]
        if args.ally_openings:
            datasets.append(args.ally_openings)
        if any(p.stat().st_size > 128*1024*1024 for p in datasets):
            raise ValueError('Movement dataset too large')
        g=resolve_resource_root(args.game)
        data=json.loads(args.dataset.read_bytes())['matches']
        splits=json.loads(args.split_report.read_bytes())['split']
        groups={}
        for row in data:
            if row['id'] in groups:
                raise ValueError('Duplicate match')
            spec=load_map_spec(g,row['map'])
            geo=PublicMap.from_spec(spec,row['team'])
            groups[row['id']]=samples(row,geo,MapTerrain(g,spec))
        allies = {}
        if args.ally_openings:
            for group in json.loads(args.ally_openings.read_bytes())['matches']:
                key = group['id']
                if key not in splits['train'] or key in allies:
                    raise ValueError('Ally demonstrations must belong to distinct training groups')
                allies[key] = []
                for ally in group['allies']:
                    spec = load_map_spec(g,ally['map'])
                    try:
                        motion = samples(dict(ally, id=key),PublicMap.from_spec(spec,ally['team']),MapTerrain(g,spec))
                    except ValueError as e:
                        if str(e)!='No complete 21-second live movement windows':
                            raise
                        continue
                    allies[key].append(openings(motion))
        model,report=train(groups,splits,allies,args.opening_only,not args.development_only)
        artifact=json.dumps(model.to_dict(),allow_nan=False,separators=(',',':')).encode()
        report['model_sha256']=hashlib.sha256(artifact).hexdigest()
        for path, content in ((args.output,artifact),(args.report,json.dumps(report,allow_nan=False).encode())):
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic_write(path,content)
        print(f'Saved {HORIZON:g}-second game waypoint model. Development qualification: {report["development_qualification"]}.')
    except (TypeError,ValueError,KeyError,OSError,np.linalg.LinAlgError) as e:
        p.exit(2,f'Waypoint training failed: {e}\n')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
