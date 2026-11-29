"""Fit a minimap destination ranker by human imitation and sampled game returns."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
import hashlib
from pathlib import Path

import numpy as np

from .bot_gate_training import reward
from .bot_macro import PublicMap
from .bot_policy_evaluation import DEFAULT_ROSTER, evaluation_map, run_match, summarize
from .bot_position_policy import ACTIONS, PERIOD, WIDTH, PositionPolicy, choices
from .map_catalog import load_map_spec, training_map_catalog
from .terrain import MapTerrain


DEVELOPMENT_MAPS = ('canal', 'himmelsdorf', 'italy')
VALIDATION_MAPS = ('erlenberg', 'pliego', 'savanna')
FIT_SEEDS = (75127, 75128)
DEVELOPMENT_SEED = 75201
VALIDATION_SEEDS = (75301, 75302)


@dataclass
class RecordedDestinations:
    position: np.ndarray
    previous_displacement: np.ndarray
    future_position: np.ndarray
    destinations: np.ndarray
    features: np.ndarray
    followed_by_shot: bool
    future_path: np.ndarray | None = None


def recorded_destinations(record, board, terrain, *, include_stops=False, sample_path=False):
    start = record['evidence']['period_start']
    shots = np.asarray(record['shots'], dtype=float)
    if shots.ndim != 1 or not np.isfinite(shots).all() or not np.isfinite(start):
        raise ValueError('Invalid replay period or recorded shot time')
    for segment, context in zip(record['segments'], record['context'], strict=True):
        rows = np.asarray(segment, dtype=float)
        if not len(rows):
            continue
        if rows.ndim != 2 or rows.shape[1] != 3 or len(context) != len(rows) or not np.isfinite(rows).all():
            raise ValueError('Invalid game trajectory or teammate context')
        times = rows[:, 0]
        gaps = np.diff(times)
        if np.any(gaps <= 0.) or np.any(gaps > 1.001):
            raise ValueError('Expected physically contiguous replay segments')
        for scheduled in np.arange(times[0]+PERIOD, times[-1]-PERIOD, 3.):
            # Features end exactly at a real observed packet. Interpolation of
            # earlier motion may only use packets available at this decision.
            index = int(np.searchsorted(times, scheduled, side='left'))
            t = times[index]
            if t + PERIOD > times[-1]:
                continue
            p = rows[index, 1:]
            before = np.array([np.interp(t-PERIOD, times[:index+1], axis[:index+1])
                               for axis in rows[:, 1:].T])
            future = np.array([np.interp(t+PERIOD, times, axis) for axis in rows[:, 1:].T])
            step = np.linalg.norm(future-p)
            if (not include_stops and step < 5.) or step > 45.*PERIOD:
                continue
            near = context[index]
            if near is not None and (not isinstance(near, (list, tuple)) or len(near) != 5):
                raise ValueError('Invalid current teammate observations')
            ally = tuple(near[:2]) if near is not None and near[0] is not None else None
            group = tuple(near[2:4]) if near is not None and near[2] is not None else None
            kinds, points, features = choices(board,p,(p-before)/PERIOD,t-start,ally,group,
                                             int(near[4]) if group else 0,p,terrain.height)
            # A historical player's stock-bot order is unidentified. Fit only
            # observable game destinations. The simulator separately learns the stock action.
            points, features = np.asarray(points[1:]), features[1:]
            if len(points)<2:
                continue
            recorded_shot = bool(np.any((shots >= t) & (shots <= t+PERIOD+4.)))
            path = None
            if sample_path:
                horizons = np.array([PERIOD/3, 2*PERIOD/3, PERIOD])
                path = np.column_stack([np.interp(t+horizons, times, axis) for axis in rows[:, 1:].T])
                if np.any(np.linalg.norm(path-p, axis=1) > 45.*horizons):
                    continue
            yield RecordedDestinations(p, p-before, future, points, features, recorded_shot, path)


def _observations(record, board, terrain):
    for sample in recorded_destinations(record, board, terrain):
        p, future = sample.position, sample.future_position
        delta = sample.destinations - p
        step = np.linalg.norm(future-p)
        projected = delta*np.minimum(1.,step/np.maximum(1e-6,np.linalg.norm(delta,axis=1)))[:,None]
        scores = 1. - np.linalg.norm(p+projected-future,axis=1)/max(step,12.)
        features = sample.features
        yield features-features.mean(axis=0), scores-scores.mean(), 1.5 if sample.followed_by_shot else 1.


def imitate(game, trajectories, team_activity, split):
    """Use only the identified training groups; never copy examples into the model."""
    partitions = [split[k] for k in ('train', 'tune', 'test')]
    if any(not isinstance(part, (list, tuple)) for part in partitions):
        raise ValueError('Invalid training partition')
    groups = partitions[0]
    all_ids = [ident for partition in partitions for ident in partition]
    if (not groups or not all(isinstance(ident, str) and ident for ident in all_ids)
            or len(set(all_ids)) != len(all_ids)):
        raise ValueError('Replay partitions must contain unique, disjoint match identifiers')
    owner_rows = trajectories['matches']
    ally_rows = team_activity['matches']
    owners = {r['id']:r for r in owner_rows}
    allies = {r['id']:r['allies'] for r in ally_rows}
    if len(owners) != len(owner_rows) or len(allies) != len(ally_rows):
        raise ValueError('A trajectory source contains duplicate match identifiers')
    if not set(groups) <= owners.keys() or set(allies) != set(groups):
        raise ValueError('Ally positions must match only the full training partition')
    gram = np.zeros((WIDTH,WIDTH)); target = np.zeros(WIDTH)
    counts = Counter(); maps = []
    for ident in groups:
        owner = owners[ident]; key = owner['map']; maps.append(key)
        spec = load_map_spec(game,key); terrain = MapTerrain(game,spec)
        actors = [owner, *allies[ident]]
        for actor in actors:
            if actor['map'] != key or actor['team'] != owner['team']:
                raise ValueError('Training track belongs to a different map or team')
            board = PublicMap.from_spec(spec, actor['team'])
            samples = list(_observations(actor,board,terrain))
            if not samples: continue
            for x,y,weight in samples:
                scale = weight/(len(samples)*len(actors)*len(x))
                gram += scale * x.T@x
                target += scale * x.T@y
                counts['examples'] += 1
                counts['examples_with_future_observed_shot'] += weight > 1.
            counts['actors'] += 1
    if not counts['examples']:
        raise ValueError('No continuous moving replay windows in training partition')
    w = np.linalg.solve(gram + .025*np.eye(WIDTH),target)
    return PositionPolicy(w),dict(counts, maps=sorted(set(maps)), groups=len(groups))


class OutcomeSamples:
    """The simulator observer records game rewards separately from the runtime policy inputs."""
    def __init__(self, seed, epsilon):
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.traces = defaultdict(list)
        self.arena = None

    @staticmethod
    def potential(arena, bot):
        own = [v for v in arena.vehicles.values() if v.team==bot.team]
        other = [v for v in arena.vehicles.values() if v.team!=bot.team]
        score = arena.base_capture.totals
        team_hp = sum(v.max_health for v in own)
        return (bot.damage/bot.max_health + .4*bot.health/bot.max_health
                + (sum(v.damage for v in own)-sum(v.damage for v in other))/team_hp
                + .4*(score[bot.team-1]-score[2-bot.team])/100.)

    def choose(self, arena, bot, now, features, scores):
        self.arena = arena
        mass = np.exp(np.clip((scores-scores.max())/.20, -30., 0.))
        prob = (1.-self.epsilon)*mass/mass.sum() + self.epsilon/len(scores)
        index = int(self.rng.choice(len(scores),p=prob))
        # Centering by the known exploration probabilities removes effects
        # common to all valid choices in this same observed game state.
        diff = features[index] - prob@features
        self.traces[bot.entity_id].append((now, diff, self.potential(arena,bot)))
        return index

    def returns(self, row):
        features, outputs = [], []
        for eid, trace in self.traces.items():
            bot = self.arena.vehicles[eid]
            end = self.arena.finished_at
            potential = self.potential(self.arena,bot)
            value = 0. if not row['winner'] else .8 if row['winner']==bot.team else -.8
            for at, x, before in reversed(trace):
                discount = .92**((end-at)/PERIOD)
                value = potential-before + discount*value
                features.append(x); outputs.append(value)
                potential, end = before,at
        return np.asarray(features).reshape(-1,WIDTH),np.asarray(outputs)


def _game_group(args):
    game, key, seed, weights, epsilon = args
    policy = PositionPolicy(weights)
    gram = np.zeros((WIDTH,WIDTH)); target=np.zeros(WIDTH); n=0; rows=[]
    with evaluation_map(game,key,DEFAULT_ROSTER) as resources:
        for side in (1,2):
            sampler = OutcomeSamples(int.from_bytes(hashlib.sha256(f'{key}/{seed}/{side}'.encode()).digest()[:4],'big'),epsilon)
            def attach(director, team):
                policy.attach(director,team)
                if epsilon:
                    director.position_orders.training=sampler
            row=run_match(game,resources,seed,7,learned_team=side,configure=attach)
            if epsilon:
                x,y=sampler.returns(row)
                if not len(y):
                    raise ValueError('Simulator produced no positioning decisions')
                gram+=x.T@x
                target+=x.T@(y-y.mean())
                n+=len(y)
            rows.append(row)
    return rows,gram,target,n


def games(game, policy, maps, seeds, epsilon, workers):
    args=[(game,key,seed,policy.weights,epsilon) for key,seed in product(maps,seeds)]
    if workers==1:
        return list(map(_game_group,args))
    with ProcessPoolExecutor(max_workers=min(len(args),workers)) as pool:
        return list(pool.map(_game_group,args))


def improve(policy, batches):
    n=sum(batch[3] for batch in batches)
    if n<=0: raise ValueError('No sampled game transitions')
    gram=sum(batch[1] for batch in batches); target=sum(batch[2] for batch in batches)
    # Regularization is proportional to the number of action observations so
    # unequal match lengths do not change its units. Keep a small imitation prior.
    correction=np.linalg.solve(gram + n*.008*np.eye(WIDTH),target)
    return PositionPolicy(.45*policy.weights+correction),n


def resolve_partitions(game, fit_maps, development=None, validation=None):
    """Preserve the published lists when possible and fill unavailable slots deterministically."""
    explicit = [tuple(x) if x is not None else None for x in (development, validation)]
    installed = set(training_map_catalog(game).values())
    metadata = {}
    def info(key):
        if key not in installed:
            return None, False
        if key not in metadata:
            spec = load_map_spec(game, key)
            # A weather or state alias can have a different public key/ID
            # while using exactly the same installed geometry. Keep the
            # whole shared game world in a single experimental partition.
            geometry = Path(spec.geometry_path).resolve()
            supported = spec.capture_point is not None and min(map(len, spec.team_spawns)) >= len(DEFAULT_ROSTER)
            metadata[key] = geometry, supported
        return metadata[key]
    occupied = {info(key)[0] for key in fit_maps}
    for requested in explicit:
        if requested is not None:
            if not requested or not all(info(key)[1] for key in requested):
                raise ValueError('A simulator partition is empty or lacks a seven-seat Encounter map')
            families = {info(key)[0] for key in requested}
            if len(families) != len(requested) or families & occupied:
                raise ValueError('Explicit simulator partitions must use disjoint installed map geometry')
            occupied.update(families)
    defaults = (DEVELOPMENT_MAPS, VALIDATION_MAPS)
    reserved = {info(key)[0] for requested, standard in zip(explicit, defaults)
                if requested is None for key in standard}
    for i, (requested, standard) in enumerate(zip(explicit, defaults)):
        if requested is not None:
            continue
        chosen = []
        for preferred in standard:
            family, available = info(preferred)
            if available and family not in occupied:
                key = preferred
            else:
                # Prefer original map keys over weather and numbered variants.
                key = next((k for k in sorted(installed) if k.isalpha() and info(k)[1]
                            and info(k)[0] not in occupied and info(k)[0] not in reserved), None)
                if key is None:
                    raise ValueError('Too few disjoint installed Encounter map families for the simulator split')
            chosen.append(key)
            occupied.add(info(key)[0])
        explicit[i] = tuple(chosen)
    return tuple(explicit)


def train(game, trajectories, team_activity, split, *, workers=1, progress=None,
          development_maps=None, validation_maps=None):
    if type(workers) is not int or not 1<=workers<=16:
        raise ValueError('Choose one to sixteen training workers')
    game = Path(game)
    prior, human = imitate(game,trajectories,team_activity,split)
    development_maps, validation_maps = resolve_partitions(game, human['maps'], development_maps, validation_maps)
    policies=[prior]; iterations=[]
    if progress: progress('imitation',prior,human)
    for seed,epsilon in zip(FIT_SEEDS,(.65,.4),strict=True):
        batches=games(game,policies[-1],human['maps'],(seed,),epsilon,workers)
        fitted,n=improve(policies[-1],batches)
        rows=[r for batch in batches for r in batch[0]]
        rec=dict(seed=seed,epsilon=epsilon,observed_choices=n,summary=summarize(rows),matches=rows)
        policies.append(fitted);iterations.append(rec)
        if progress: progress('iteration',fitted,rec)
    selection=[]
    for p in policies:
        batches=games(game,p,development_maps,(DEVELOPMENT_SEED,),0.,workers)
        rows=[r for batch in batches for r in batch[0]]
        utility=sum(reward(r,7) for r in rows)/len(rows)
        rec=dict(utility=utility,summary=summarize(rows),matches=rows,
                 model_sha256=hashlib.sha256(p.to_bytes()).hexdigest())
        selection.append(rec)
        if progress: progress('development',p,rec)
    index=max(range(len(selection)),key=lambda i:selection[i]['utility'])
    return policies[index],dict(human=human,iterations=iterations,development=selection,selected_index=index,
                                feature_width=WIDTH,actions=ACTIONS,period=PERIOD,
                                fit_seeds=FIT_SEEDS, development_maps=development_maps,
                                development_seed=DEVELOPMENT_SEED, validation_maps=validation_maps,
                                validation_seeds=VALIDATION_SEEDS,
                                model_sha256=selection[index]['model_sha256'],
                                fit_method='centered-action discounted Monte Carlo ridge regression',
                                discount_per_period=.92, terminal_win_credit=.8, own_damage_weight=1.,
                                own_health_weight=.4, net_team_damage_weight=1., capture_progress_weight=.4)


def main(argv=None):
    import argparse
    import json
    import time

    from .bot_training_cli import _check_outputs
    from .bot_training_output import publish_training, stable_training_sources
    from .resource_source import resolve_resource_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True, help='installed Blitz resources or macOS app')
    parser.add_argument('--trajectories', type=Path, required=True, help='anonymized recorder movement JSON')
    parser.add_argument('--team-activity', type=Path, required=True, help='anonymized training-group teammate JSON')
    parser.add_argument('--report', type=Path, required=True, help='existing human model report with frozen group split')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1, help='parallel native match workers (1 to 16)')
    parser.add_argument('--development-maps', nargs='+', help='distinct seven-seat Encounter map keys')
    parser.add_argument('--validation-maps', nargs='+', help='disjoint map keys to reserve for independent evaluation')
    args = parser.parse_args(argv)
    inputs = (args.trajectories, args.team_activity, args.report)
    names = ('position-policy.json', 'position-training.json')
    try:
        _check_outputs([args.output_dir / name for name in names], inputs)
        with stable_training_sources(inputs) as snapshots:
            bodies = [p.read_bytes() for p in snapshots]
        fingerprints = {key: hashlib.sha256(raw).hexdigest() for key, raw in
                        zip(('trajectories', 'team_activity', 'split_report'), bodies, strict=True)}
        records, activity, frozen = map(json.loads, bodies)
        if any(not isinstance(doc, dict) or doc.get('schema') != 1 for doc in (records, activity, frozen)):
            raise ValueError('Expected version-one replay and split documents')
        del bodies
        start = time.perf_counter()
        def progress(stage, _policy, report):
            if stage == 'imitation':
                print(f"Fitted movement from {report['examples']} observed windows.", flush=True)
            elif stage == 'iteration':
                print(f"Updated the policy from {report['observed_choices']} simulated choices.", flush=True)
            else:
                print(f"Development utility {report['utility']:.4f}.", flush=True)
        selected, metrics = train(resolve_resource_root(args.game), records, activity, frozen['split'],
                                  workers=args.workers, progress=progress, development_maps=args.development_maps,
                                  validation_maps=args.validation_maps)
        model_bytes = selected.to_bytes()
        metrics['schema'] = 'solbreaker-game-position-training-v1'
        metrics['input_sha256'] = fingerprints
        metrics['model_sha256'] = hashlib.sha256(model_bytes).hexdigest()
        metrics['wall_seconds'] = round(time.perf_counter()-start,6)
        publish_training(args.output_dir, {names[0]:model_bytes,
                         names[1]:(json.dumps(metrics,allow_nan=False,indent=2)+'\n').encode()})
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.exit(2, f'Position training failed: {error}\n')
    print(f"Saved {args.output_dir / names[0]} and {args.output_dir / names[1]}.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
