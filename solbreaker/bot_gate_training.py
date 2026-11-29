"""Fit a small movement-controller gate using complete, side-swapped simulator games."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import time

from .bot_gate import MovementGate, policy_fingerprint
from .bot_policy_evaluation import DEFAULT_ROSTER, evaluation_map, run_match, summarize
from .learned_bot import MovementPolicy


DEVELOPMENT_MAPS = ('canyon', 'himmelsdorf')
DEVELOPMENT_SEEDS = (50111, 50112)
VALIDATION_MAPS = ('faust', 'rock', 'karieri')
VALIDATION_SEEDS = (61501, 61502)
CANDIDATES = ((0., 0., 0.), (1., 0., 0.), (.5, 0., 0.), (.5, -.5, .5), (1., -1., -.5))
REWARD_WEIGHTS = dict(result=1., peak_base=.2, occupancy=.1, survival=.05, damage=.05)


def reward(row, team_size):
    """Competitive game score with smaller measured Encounter and combat terms."""
    side = row['learned_team']
    own, other = (row['teams'][str(team)] for team in (side, 3-side))
    terms = {
        'result': 0 if row['winner'] == 0 else 1 if row['winner'] == side else -1,
        'peak_base': (own['base_peak']-other['base_peak']) / 100.,
        'occupancy': (own['base_occupied_seconds']-other['base_occupied_seconds']) / row['seconds'],
        'survival': (own['survivors']-other['survivors']) / team_size,
        'damage': (own['damage']-other['damage']) / own['initial_health'],
    }
    return sum(value*REWARD_WEIGHTS[key] for key, value in terms.items())


def _run_group(args):
    game, movement_path, fingerprint, key, seeds, weights, roster, minutes = args
    policy = MovementPolicy.load(movement_path)
    if policy_fingerprint(policy) != fingerprint:
        raise ValueError('Base movement policy changed during simulator training')
    gate = MovementGate(weights, fingerprint)
    with evaluation_map(game, key, roster) as resources:
        rows = [run_match(game, resources, seed, minutes, policy, team, configure=gate.attach)
                for seed in seeds for team in (1, 2)]
    return weights, key, rows


def select_gate(candidate_rows, team_size):
    if not candidate_rows:
        raise ValueError('No simulator gate candidates were evaluated')
    metrics = []
    expected = None
    for weights, rows in candidate_rows.items():
        summary = summarize(rows)  # each scenario must include both sides.
        schedule = {(row['map'], row['seed'], row['learned_team']) for row in rows}
        if expected is not None and schedule != expected:
            raise ValueError('All gate candidates must play the same paired scenarios')
        expected = schedule
        utility = sum(reward(row, team_size) for row in rows) / len(rows)
        metrics.append(dict(weights=weights, utility=utility, summary=summary, matches=rows))
    # Equal scores prefer less intervention, then fewer/lower coefficients.
    best = min(metrics, key=lambda m: (-m['utility'], m['weights'][0], sum(abs(w) for w in m['weights']),
                                       m['weights']))
    return best['weights'], metrics


def train_gate(game, movement_path, *, maps=DEVELOPMENT_MAPS, seeds=DEVELOPMENT_SEEDS,
               roster=DEFAULT_ROSTER, minutes=7, workers=1, progress=None):
    game, movement_path = Path(game), Path(movement_path)
    maps, seeds, roster = tuple(maps), tuple(seeds), tuple(roster)
    if (not maps or len(set(maps)) != len(maps) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int for seed in seeds)
            or not roster or type(minutes) is not int or not 1 <= minutes <= 60
            or type(workers) is not int or not 1 <= workers <= 16):
        raise ValueError('Invalid development scenarios, duration, or worker count')
    if set(maps).intersection(VALIDATION_MAPS):
        raise ValueError('Reserved validation maps cannot be used to fit the gate')
    fingerprint = policy_fingerprint(MovementPolicy.load(movement_path))
    groups = [(game, movement_path, fingerprint, key, seeds, weights, roster, minutes)
              for weights, key in product(CANDIDATES, maps)]
    rows = {weights: [] for weights in CANDIDATES}
    def collect(results):
        for weights, key, matches in results:
            rows[weights].extend(matches)
            if progress is not None:
                progress(dict(weights=weights, map=key, matches=len(matches)))
    before = time.perf_counter()
    if workers == 1:
        collect(map(_run_group, groups))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as executor:
            collect(executor.map(_run_group, groups))
    weights, metrics = select_gate(rows, len(roster))
    return MovementGate(weights, fingerprint), dict(
        method='side-swapped simulation tournament', maps=maps, seeds=seeds, minutes=minutes, roster=roster,
        movement_fingerprint=fingerprint, reward_weights=REWARD_WEIGHTS, candidates=metrics, selected=weights,
        matches=sum(len(items) for items in rows.values()),
        wall_seconds=round(time.perf_counter()-before, 6), workers=workers)
