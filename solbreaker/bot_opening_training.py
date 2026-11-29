"""Fit a categorical opening bandit from complete side-swapped Encounter games."""
from itertools import product
from pathlib import Path
import time

from .bot_elo import performance_rating
from .bot_opening import ARMS, OpeningPolicy
from .bot_policy_evaluation import DEFAULT_ROSTER, evaluation_map, run_match, summarize


DEVELOPMENT_MAPS = ('karelia', 'italy', 'medvedkovo')
DEVELOPMENT_SEEDS = (52021, 52022)
VALIDATION_MAPS = ('canal', 'holland', 'amigosville')
VALIDATION_SEEDS = (62501, 62502)


def _play(args):
    game, arm, key, seeds, roster, minutes = args
    def install(director, side):
        director.set_opening_policy(arm, (side,))
    with evaluation_map(game, key, roster) as resources:
        rows = [run_match(game, resources, seed, minutes, learned_team=team, configure=install)
                for seed in seeds for team in (1, 2)]
    return arm, key, rows


def fit_scores(groups, team_size, *, objective='win-rate'):
    if type(team_size) is not int or team_size < 1:
        raise ValueError('A training team must have at least one seat')
    if objective not in ('win-rate', 'elo-score'):
        raise ValueError('Unknown training objective')
    if set(groups) != set(ARMS):
        raise ValueError('Each predeclared opening must be evaluated')
    arms, utilities = {}, []
    schedule = None
    for arm in ARMS:
        rows = groups[arm]
        summary = summarize(rows)
        observed = {(r['map'], r['seed'], r['learned_team']) for r in rows}
        if schedule is not None and observed != schedule:
            raise ValueError('Each opening must play the same map/seed pairs')
        schedule = observed
        own = summary['learned']
        score = own['points'] / len(rows)
        # All arms play the same number of games. Any additional outright win
        # outranks all possible draw tiebreaks in this finite tournament.
        utility = ((own['wins'] + .5 * own['draws'] / (len(rows) + 1)) / len(rows)
                   if objective == 'win-rate' else score)
        arms[arm] = dict(utility=utility, win_rate=own['wins'] / len(rows),
                         elo_score=score, performance_elo=performance_rating(score),
                         summary=summary, matches=rows)
        utilities.append(utility)
    return OpeningPolicy(tuple(utilities), len(schedule)), arms


def train_opening(game, *, maps=DEVELOPMENT_MAPS, seeds=DEVELOPMENT_SEEDS, roster=DEFAULT_ROSTER,
                  minutes=7, workers=1, progress=None, objective='win-rate'):
    game = Path(game)
    maps, seeds, roster = tuple(maps), tuple(seeds), tuple(roster)
    if objective not in ('win-rate', 'elo-score'):
        raise ValueError('Unknown training objective')
    if (not maps or len(set(maps)) != len(maps) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int for seed in seeds) or not roster
            or type(minutes) is not int or not 1 <= minutes <= 60
            or type(workers) is not int or not 1 <= workers <= 16):
        raise ValueError('Invalid development scenarios, duration or worker count')
    if set(maps).intersection(VALIDATION_MAPS):
        raise ValueError('Reserved validation maps cannot be used to fit the opening bandit')
    tasks = [(game, arm, key, seeds, roster, minutes) for arm, key in product(ARMS, maps)]
    results = {arm: [] for arm in ARMS}
    def collect(games):
        for arm, key, rows in games:
            results[arm].extend(rows)
            if progress is not None:
                progress(dict(arm=arm, map=key, matches=len(rows)))
    start = time.perf_counter()
    if workers == 1:
        collect(map(_play, tasks))
    else:
        from .bot_stream_battles import _isolated_map
        _isolated_map(_play, tasks, min(workers, len(tasks)),
                      on_result=lambda _, result: collect((result,)))
    policy, arms = fit_scores(results, len(roster), objective=objective)
    return policy, dict(method='matched full-game categorical bandit', maps=maps, seeds=seeds, minutes=minutes,
                        roster=roster, objective=objective, scoring=dict(win=1., draw=.5, loss=0., stock_elo=100.),
                        arms=arms, selected=policy.arm,
                        matches=sum(len(rows) for rows in results.values()),
                        wall_seconds=round(time.perf_counter()-start, 6), workers=workers)
