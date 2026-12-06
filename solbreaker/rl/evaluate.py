"""Closed-loop evaluation of a policy checkpoint against stock bots, side-swapped.

Each pair is one (map, seed): the mirrored seeded lineup is played twice, with the
policy controlling team 1 and then team 2 (all 7 seats, through ``BlitzEnv``, i.e. the
client RPC path); the other team is stock, or with ``--opponent`` another policy checkpoint
(head to head; the ratings are then anchored on the opponent instead of stock). A win scores 1, a draw 0.5, a loss 0.

``elo`` fits stock-anchored ratings (stock = 100, 400-point logistic scale) by maximum
likelihood, treating a draw as half a win, with a 95% interval from a bootstrap over
pairs (games of a pair share map and lineup, so they are resampled together).

Workers are separate processes, one game each (memory is returned after every game),
at most ``floor(cpu_fraction x cores)`` at a time, niced, one compute thread each.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .benchmark import CPU_FRACTION, worker_budget
from .pool import run_tasks

TRAIN_MAPS = ('rudniki', 'fort', 'desert_train', 'canyon', 'pliego', 'lumber', 'skit', 'faust')
EVAL_MAPS = ('holland', 'lagoon', 'erlenberg', 'himmelsdorf')


def play(game, map_key, seed, checkpoint, policy_team, minutes=7, greedy=True, sample_heads=(), temperature=1.,
         opponent=None, key_rule='sample'):
    """One game; returns its outcome row. ``opponent``: a checkpoint for the other team (same
    acting settings) instead of the stock bots."""
    from .actor import PolicyActor
    from .env import BlitzEnv
    started = time.perf_counter()
    actor = PolicyActor.load(checkpoint, 'cpu', greedy=greedy, seed=seed, sample_heads=sample_heads,
                             temperature=temperature, key_rule=key_rule)
    seats = [(policy_team, s) for s in range(7)]
    other = [(3 - policy_team, s) for s in range(7)]
    # ``opponent``: a checkpoint (.pt) plays the other team; any other name is a scripted match
    # strategy for the other team's stock bots (e.g. 'win-seeking-pilot').
    checkpoint_rival = bool(opponent) and str(opponent).endswith('.pt')
    rival = (PolicyActor.load(opponent, 'cpu', greedy=greedy, seed=seed + 1, sample_heads=sample_heads,
                              temperature=temperature) if checkpoint_rival else None)
    strategies = {3 - policy_team: opponent} if opponent and not checkpoint_rival else None
    env = BlitzEnv(game, minutes=minutes, cache_resources=False)
    try:
        obs = env.reset(seed, map_key, None, seats + other if rival else seats, strategies=strategies)
        done, info, step = False, {}, 0
        tank = lambda seat: env.match.arena.vehicles[env.match.seats[seat]]
        arena = env.match.arena
        mine = {eid for seat, eid in env.match.seats.items() if seat[0] == policy_team}
        counts = dict(shots=0, hits=0)
        emit = arena.emit

        def counting_emit(kind, actor=0, target=0, **data):
            if actor in mine:
                if kind == 'shot':
                    counts['shots'] += 1
                elif kind == 'impact' and target in arena.vehicles and arena.vehicles[target].team != policy_team:
                    counts['hits'] += 1
            return emit(kind, actor, target, **data)
        arena.emit = counting_emit
        # Behaviour checks: fire commands, distance driven, steps standing still, alive steps.
        fires, moved, still, lived, last = 0, 0., 0, 0, {}
        flags = {seat: [] for seat in seats}       # control flags each step, while alive (key statistics)
        contact = None                             # first step with damage dealt or received by the team
        while not done:
            actions = actor(step, {s: o for s, o in obs.items() if s[0] == policy_team and tank(s).alive})
            theirs = rival(step, {s: o for s, o in obs.items() if s[0] != policy_team and tank(s).alive}) if rival else {}
            fires += sum(int(a.get('fire', 0)) for a in actions.values())
            for seat in actions:
                p = tank(seat).pose.position
                if seat in last:
                    d = ((p[0] - last[seat][0]) ** 2 + (p[2] - last[seat][2]) ** 2) ** .5
                    moved += d
                    still += d < .05
                last[seat] = p
                lived += 1
            obs, _, terms, _, info = env.step({**actions, **theirs})
            for seat in actions:
                flags[seat].append(int(tank(seat).flags) & 15)
            if contact is None and any(row['damage_dealt'] + row['damage_received'] > 0
                                       for seat, row in info.get('tally', {}).items() if seat[0] == policy_team):
                contact = step + 1
            done = terms['__all__']
            step += 1
        winner = info.get('winner') or 0
        score = .5 if winner == 0 else float(winner == policy_team)
        tally = info.get('tally', {})
        dealt = sum(row['damage_dealt'] for seat, row in tally.items() if seat[0] == policy_team)
        received = sum(row['damage_dealt'] for seat, row in tally.items() if seat[0] != policy_team)
        return dict(map=map_key, seed=seed, policy_team=policy_team, winner=winner, score=score,
                    spawns_swapped=env.match.spawns_swapped, finish_reason=info.get('finish_reason'), steps=step, damage_dealt=dealt,
                    damage_received=received, seconds=round(time.perf_counter() - started, 1),
                    behaviour=dict(fire_commands=fires, shots=counts['shots'], hits=counts['hits'],
                                   metres_driven=round(moved, 1),
                                   still_fraction=round(still / max(lived, 1), 3), tank_steps=lived,
                                   first_contact_s=round(contact * .1, 1) if contact is not None else None,
                                   keys=_key_summary(flags)), opponent=opponent, key_rule=key_rule)
    finally:
        env.close()


def _key_summary(flags):
    """Press/release statistics of the policy tanks' control flags (``rl.keys.event_stats``)."""
    from .keys import KEYS, event_stats
    stats = [event_stats(f) for f in flags.values() if len(f) > 1]
    minutes = sum(s['minutes'] for s in stats)
    if not minutes:
        return None
    holds = {k: sum((s['holds'][k] for s in stats), []) for k in KEYS}
    return dict(minutes=round(minutes, 2),
                presses_per_minute=round(sum(sum(s['presses'].values()) for s in stats) / minutes, 1),
                presses={k: sum(s['presses'][k] for s in stats) for k in KEYS},
                hold_s_median={k: round(float(np.median(v)), 2) if v else None for k, v in holds.items()},
                hold_s_mean={k: round(float(np.mean(v)), 2) if v else None for k, v in holds.items()},
                wiggles_per_minute=round(sum(s['wiggles'] for s in stats) / minutes, 2))


def play_strategy(game, map_key, seed, strategy, policy_team, minutes=7):
    """One all-bot game with ``strategy`` on ``policy_team`` and stock on the other team."""
    from .arena_factory import STEP, build_arena
    started = time.perf_counter()
    match = build_arena(game, map_key, seed, minutes=minutes, strategies={policy_team: strategy},
                        swap_spawns='seeded', seeded_noise=True)
    try:
        limit = round(match.arena.battle_seconds / STEP) + 2
        while not match.finished and match.tick < limit:
            match.advance(60)
        winner = match.arena.winner or 0
        score = .5 if winner == 0 else float(winner == policy_team)
        return dict(map=map_key, seed=seed, policy_team=policy_team, winner=winner, score=score,
                    spawns_swapped=match.spawns_swapped, finish_reason=match.arena.finish_reason, ticks=match.tick,
                    seconds=round(time.perf_counter() - started, 1), strategy=strategy)
    finally:
        match.close()


def elo(scores_by_pair, anchor=100., iterations=2000, seed=0):
    """Stock-anchored Elo from per-pair score lists (one opponent: closed-form MLE)."""
    flat = [s for pair in scores_by_pair for s in pair]
    n = len(flat)

    def rating(total, count):
        p = min(max(total / count, .5 / count), 1 - .5 / count)      # avoid infinite ratings at 0 or 100 %
        return anchor + 400 * math.log10(p / (1 - p))

    if not n:
        return dict(elo=None, n=0)
    point = rating(sum(flat), n)
    rng = np.random.default_rng(seed)
    pairs = [np.asarray(p, float) for p in scores_by_pair]
    boot = []
    for _ in range(iterations):
        pick = rng.integers(len(pairs), size=len(pairs))
        sample = np.concatenate([pairs[i] for i in pick])
        boot.append(rating(sample.sum(), len(sample)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    w = sum(1 for s in flat if s == 1.)
    d = sum(1 for s in flat if s == .5)
    return dict(elo=round(point, 1), ci95=[round(float(lo), 1), round(float(hi), 1)], n=n,
                wins=w, draws=d, losses=n - w - d, score=round(sum(flat) / n, 4))


def summarize(rows):
    pairs = {}
    for r in rows:
        pairs.setdefault((r['map'], r['seed']), []).append(r['score'])
    out = dict(overall=elo(list(pairs.values())))
    for side in (1, 2):
        out[f'policy_team_{side}'] = elo([[r['score']] for r in rows if r['policy_team'] == side])
    by_map = {}
    for (m, _), scores in pairs.items():
        by_map.setdefault(m, []).append(scores)
    out['by_map'] = {m: elo(v) for m, v in sorted(by_map.items())}
    return out


def run(args):
    workers = min(args.workers or worker_budget(args.cpu_fraction), worker_budget(args.cpu_fraction))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    done = set()
    if out.exists():
        rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        done = {(r['map'], r['seed'], r['policy_team']) for r in rows}
    opponent = getattr(args, 'opponent', None)          # callers building their own Namespace (ppo)
    jobs = []
    for i in range(args.pairs):
        map_key = args.maps[i % len(args.maps)]
        seed = args.seed + i
        for team in (1, 2):
            if (map_key, seed, team) not in done:
                jobs.append((map_key, seed, team))
    print(json.dumps(dict(checkpoint=args.checkpoint, games=len(jobs), workers=workers)), flush=True)
    if args.strategy:
        function = 'solbreaker.rl.evaluate:play_strategy'
        tasks = [dict(game=args.game, map_key=m, seed=s, strategy=args.strategy, policy_team=t, minutes=args.minutes)
                 for m, s, t in jobs]
    else:
        function = 'solbreaker.rl.evaluate:play'
        tasks = [dict(game=args.game, map_key=m, seed=s, checkpoint=str(Path(args.checkpoint).resolve()), policy_team=t,
                      minutes=args.minutes, greedy=not args.sample, sample_heads=list(args.sample_heads),
                      temperature=args.temperature,
                      opponent=(str(Path(opponent).resolve()) if str(opponent).endswith('.pt') else opponent)
                      if opponent else None,
                      key_rule=getattr(args, 'key_rule', 'sample'))
                 for m, s, t in jobs]
    with out.open('a') as f:
        for task, row, error in run_tasks(function, tasks, workers):
            if error is not None:
                print(json.dumps(dict(error=error, map=task['map_key'], seed=task['seed'],
                                      policy_team=task['policy_team'])), flush=True)
                continue
            row['checkpoint'] = str(args.checkpoint or args.strategy)
            rows.append(row)
            f.write(json.dumps(row) + '\n')
            f.flush()
            print(json.dumps(dict(done=len(rows), **{k: row[k] for k in ('map', 'seed', 'policy_team', 'score')})),
                  flush=True)
    summary = summarize(rows)
    Path(str(out) + '.summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['overall']), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game', required=True)
    p.add_argument('--checkpoint', help='policy checkpoint to evaluate')
    p.add_argument('--strategy', help='or a scripted bot strategy, e.g. win-seeking-pilot')
    p.add_argument('--pairs', type=int, default=24)
    p.add_argument('--maps', nargs='+', default=list(EVAL_MAPS))
    p.add_argument('--seed', type=int, default=910000)
    p.add_argument('--minutes', type=float, default=7)
    p.add_argument('--workers', type=int)
    p.add_argument('--cpu-fraction', type=float, default=CPU_FRACTION)
    p.add_argument('--sample', action='store_true', help='sample actions instead of greedy')
    p.add_argument('--temperature', type=float, default=1., help='softmax temperature of sampled heads')
    p.add_argument('--sample-heads', nargs='*', default=[], help='heads sampled even when greedy, e.g. drive')
    p.add_argument('--output', required=True, help='games .jsonl (resumable)')
    p.add_argument('--key-rule', choices=('sample', 'threshold', 'state'), default='sample',
                   help="the evaluated policy's key events (rl.actor); the opponent always samples")
    p.add_argument('--opponent', help='checkpoint playing the other team (default: stock bots)')
    args = p.parse_args(argv)
    if bool(args.checkpoint) == bool(args.strategy):
        p.error('give exactly one of --checkpoint and --strategy')
    run(args)


if __name__ == '__main__':
    main()
