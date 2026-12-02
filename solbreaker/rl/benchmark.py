"""Bounded stage 0 measurements: throughput, scaling, memory, determinism, fairness.

Worker processes are plain subprocesses (no multiprocessing primitives), each running
one or more complete games and printing one JSON line per game.

    python -m solbreaker.rl.benchmark game --game G --mode stock --map rudniki --seed 1
    python -m solbreaker.rl.benchmark scale --game G --mode random --workers 1,4,8,10
    python -m solbreaker.rl.benchmark fairness --game G --workers 10 --budget 1500
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from .arena_factory import STEP, MapResources, build_arena
from .env import BlitzEnv, random_action

POLICY_TEAM = [(1, s) for s in range(7)]


def _rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == 'darwin' else peak / 1024


def play(game, mode, map_key, seed, *, max_ticks=None, shading=True, resources=None, sticky=0):
    load_start = os.getloadavg()[0]
    started = time.perf_counter()
    if mode == 'stock':
        match = build_arena(game, map_key, seed, resources=resources)
        setup = time.perf_counter() - started
        try:
            limit = max_ticks or round(match.arena.battle_seconds / STEP) + 2
            ticks_started = time.perf_counter()
            while not match.finished and match.tick < limit:
                match.advance(60)
            wall = time.perf_counter() - ticks_started
            result = match.result()
        finally:
            match.close()
        extra = {}
    else:
        env = BlitzEnv(game, shading=shading, cache_resources=False)
        try:
            obs = env.reset(seed, map_key, policy_seats=POLICY_TEAM)
            setup = time.perf_counter() - started
            rng = np.random.default_rng(seed)
            limit = max_ticks or 10 ** 9
            ticks_started = time.perf_counter()
            steps = 0
            held = {}
            while env.match.tick < limit:
                actions = {s: random_action(rng, obs[s]) for s in obs}
                if sticky:
                    # A stickier random policy: keep each seat's target (and aim cell) for
                    # ``sticky`` steps while it stays legal, as a real policy mostly would.
                    for s, a in actions.items():
                        kept = held.get(s)
                        if kept and kept[0] > 0 and obs[s]['action_mask_target'][kept[1]['target']]:
                            a.update(kept[1])
                            held[s] = (kept[0] - 1, kept[1])
                        else:
                            held[s] = (sticky - 1, dict(target=a['target'], cell=a['cell'], sub=a['sub']))
                obs, _, terminated, _, _ = env.step(actions)
                steps += 1
                if terminated['__all__']:
                    break
            wall = time.perf_counter() - ticks_started
            result = env.match.result()
            timings = dict(env.timings)
            extra = dict(steps=steps, decisions=steps * len(POLICY_TEAM),
                         input_s=timings['input'], ticks_s=timings['ticks'], observe_s=timings['observe'],
                         shading_s=timings['shading'], enemy_shading_s=timings.get('enemy_shading', 0.),
                         shading_grids=env.shader.computed if env.shader else 0,
                         shading_cached=env.shader.cached if env.shader else 0)
        finally:
            env.close()
    return dict(mode=mode, map=map_key, seed=seed, setup_s=setup, wall_s=wall, ticks=result['ticks'],
                ticks_per_s=result['ticks'] / wall, sim_speed=result['ticks'] * STEP / wall,
                finished=result['finish_reason'] != '', winner=result['winner'],
                finish_reason=result['finish_reason'], event_sha256=result['event_sha256'],
                state_sha256=result['state_sha256'], rss_mb=_rss_mb(), load_start=load_start,
                load_end=os.getloadavg()[0], pid=os.getpid(), **extra)


def _worker(args):
    resources = MapResources(args.game, args.map) if args.mode == 'stock' else None
    try:
        for seed in args.seeds:
            row = play(args.game, args.mode, args.map, seed, max_ticks=args.max_ticks,
                       shading=not args.no_shading, resources=resources, sticky=args.sticky)
            print(json.dumps(row), flush=True)
    finally:
        if resources is not None:
            resources.close()


def _launch(game, mode, map_key, seeds, max_ticks=None, no_shading=False):
    cmd = [sys.executable, '-m', 'solbreaker.rl.benchmark', 'game', '--game', str(game), '--mode', mode,
           '--map', map_key, '--seeds', *map(str, seeds)]
    if max_ticks:
        cmd += ['--max-ticks', str(max_ticks)]
    if no_shading:
        cmd.append('--no-shading')
    env = dict(os.environ, SOLBREAKER_SIM_WORKERS='0', PYTHONHASHSEED='0')
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env,
                            cwd=Path(__file__).resolve().parents[2])


def scale(args):
    rows = []
    for count in args.workers:
        started = time.perf_counter()
        load = os.getloadavg()[0]
        procs = [_launch(args.game, args.mode, args.map, [args.seed + i], args.max_ticks) for i in range(count)]
        games = []
        for proc in procs:
            out, _ = proc.communicate()
            games += [json.loads(line) for line in out.splitlines() if line.startswith('{')]
        wall = time.perf_counter() - started
        ticks = sum(g['ticks'] for g in games)
        row = dict(mode=args.mode, workers=count, games=len(games), wall_s=wall, load_before=load,
                   aggregate_ticks_per_s=ticks / wall,
                   per_worker_ticks_per_s=float(np.mean([g['ticks_per_s'] for g in games])) if games else None,
                   mean_ticks=float(np.mean([g['ticks'] for g in games])) if games else None,
                   mean_setup_s=float(np.mean([g['setup_s'] for g in games])) if games else None,
                   rss_mb_max=max((g['rss_mb'] for g in games), default=None), detail=games)
        print(json.dumps({k: v for k, v in row.items() if k != 'detail'}), flush=True)
        rows.append(row)
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=1))


def fairness(args):
    maps = args.maps
    started = time.perf_counter()
    queue = [(maps[i % len(maps)], args.seed + i) for i in range(args.games)]
    running, rows = [], []
    out = open(args.output, 'a') if args.output else None
    while (queue or running) and time.perf_counter() - started < args.budget:
        while queue and len(running) < args.workers:
            map_key, seed = queue.pop(0)
            running.append(_launch(args.game, 'stock', map_key, [seed]))
        for proc in running[:]:
            if proc.poll() is not None:
                running.remove(proc)
                for line in proc.stdout.read().splitlines():
                    if line.startswith('{'):
                        rows.append(json.loads(line))
                        if out:
                            out.write(line + '\n')
                            out.flush()
        time.sleep(.5)
    for proc in running:
        proc.kill()
    wall = time.perf_counter() - started
    decided = [r for r in rows if r['winner']]
    summary = dict(games=len(rows), wall_s=wall, team1_wins=sum(r['winner'] == 1 for r in rows),
                   team2_wins=sum(r['winner'] == 2 for r in rows), draws=sum(not r['winner'] for r in rows),
                   team1_rate_of_decided=(sum(r['winner'] == 1 for r in decided) / len(decided)) if decided else None,
                   unfinished_at_budget=len(running) + len(queue))
    print(json.dumps(summary), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    g = sub.add_parser('game')
    s = sub.add_parser('scale')
    f = sub.add_parser('fairness')
    for p in (g, s, f):
        p.add_argument('--game', required=True)
    for p in (g, s):
        p.add_argument('--mode', choices=('stock', 'random'), default='stock')
        p.add_argument('--map', default='rudniki')
        p.add_argument('--max-ticks', type=int)
    g.add_argument('--seeds', type=int, nargs='+', default=[1])
    g.add_argument('--no-shading', action='store_true')
    g.add_argument('--sticky', type=int, default=0, help='random mode: hold each target for N steps')
    s.add_argument('--workers', type=lambda v: [int(x) for x in v.split(',')], default=[1, 4, 8, 10])
    s.add_argument('--seed', type=int, default=100)
    s.add_argument('--output')
    f.add_argument('--workers', type=int, default=10)
    f.add_argument('--games', type=int, default=400)
    f.add_argument('--budget', type=float, default=1500.)
    f.add_argument('--seed', type=int, default=5000)
    f.add_argument('--maps', nargs='+', default=['rudniki', 'fort', 'desert_train', 'himmelsdorf'])
    f.add_argument('--output')
    args = parser.parse_args(argv)
    {'game': _worker, 'scale': scale, 'fairness': fairness}[args.command](args)


if __name__ == '__main__':
    main()
