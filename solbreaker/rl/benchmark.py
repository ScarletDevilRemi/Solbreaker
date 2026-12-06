"""Bounded stage 0 measurements: throughput, scaling, memory, determinism, fairness.

Worker processes are plain subprocesses (no multiprocessing primitives), each running
one or more complete games and printing one JSON line per game.

    python -m solbreaker.rl.benchmark game --game G --mode stock --map rudniki --seed 1
    python -m solbreaker.rl.benchmark scale --game G --mode random --workers 1,4,8,10
    python -m solbreaker.rl.benchmark fairness --game G --budget 1500
    python -m solbreaker.rl.benchmark throughput --game G --minutes 12

Resource cap: every launcher takes ``--cpu-fraction`` (default 0.8). It allows
floor(fraction x logical cores) worker processes (9 on a 12-core Mac), each pinned
to one compute thread (OMP/MKL/OpenBLAS/vecLib/numexpr/torch threads = 1, the
server's simulation helper threads off) and run at ``nice`` 10, so interactive
apps keep priority and at least a fifth of the machine stays free. No GPU is
used yet; a learner that uses it will take the same fraction (see the docs).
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
CPU_FRACTION = .8
NICE = 10
FULL_BATTLE_TICKS = 25200            # 7 minutes at 60 Hz
THREAD_ENV = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1', SOLBREAKER_SIM_WORKERS='0')


def worker_budget(fraction=CPU_FRACTION):
    """Worker processes allowed by the CPU fraction (one compute thread each)."""
    if not 0 < fraction <= 1:
        raise ValueError('cpu fraction must be in (0, 1]')
    return max(1, int(fraction * (os.cpu_count() or 1)))


def _capped(requested, fraction):
    budget = worker_budget(fraction)
    if requested is not None and requested > budget:
        print(json.dumps(dict(note=f'{requested} workers capped to {budget} by --cpu-fraction {fraction}')),
              file=sys.stderr, flush=True)
    return budget if requested is None else min(requested, budget)


def _limit_threads():
    """Inside a worker: one compute thread, lower priority."""
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == 'darwin' else peak / 1024


def play(game, mode, map_key, seed, *, max_ticks=None, shading=True, resources=None, sticky=0, deadline=None):
    load_start = os.getloadavg()[0]
    started = time.perf_counter()
    if mode == 'stock':
        match = build_arena(game, map_key, seed, resources=resources)
        setup = time.perf_counter() - started
        try:
            limit = max_ticks or round(match.arena.battle_seconds / STEP) + 2
            ticks_started = time.perf_counter()
            while not match.finished and match.tick < limit and (deadline is None or time.time() < deadline):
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
            while env.match.tick < limit and (deadline is None or time.time() < deadline):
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
    _limit_threads()
    resources = MapResources(args.game, args.map) if args.mode == 'stock' else None
    try:
        seeds = list(args.seeds)
        while seeds:
            seed = seeds.pop(0)
            row = play(args.game, args.mode, args.map, seed, max_ticks=args.max_ticks,
                       shading=not args.no_shading, resources=resources, sticky=args.sticky,
                       deadline=args.deadline)
            print(json.dumps(row), flush=True)
            if args.deadline is not None and time.time() >= args.deadline:
                break
    finally:
        if resources is not None:
            resources.close()


def _launch(game, mode, map_key, seeds, max_ticks=None, no_shading=False, deadline=None):
    cmd = [sys.executable, '-m', 'solbreaker.rl.benchmark', 'game', '--game', str(game), '--mode', mode,
           '--map', map_key, '--seeds', *map(str, seeds)]
    if max_ticks:
        cmd += ['--max-ticks', str(max_ticks)]
    if no_shading:
        cmd.append('--no-shading')
    if deadline is not None:
        cmd += ['--deadline', repr(deadline)]
    env = dict(os.environ, PYTHONHASHSEED='0', **THREAD_ENV)
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env,
                            cwd=Path(__file__).resolve().parents[2], preexec_fn=lambda: os.nice(NICE))


def _system_cpu_percent():
    """Whole-machine CPU use now, as a percentage of all logical cores."""
    out = subprocess.run(['ps', '-A', '-o', '%cpu='], capture_output=True, text=True).stdout
    return sum(float(x) for x in out.split()) / (os.cpu_count() or 1)


def _rss_mb_of(pids):
    """Current resident memory (MB) of each live pid."""
    if not pids:
        return {}
    out = subprocess.run(['ps', '-o', 'pid=,rss=', '-p', ','.join(map(str, pids))],
                         capture_output=True, text=True).stdout
    return {int(a): int(b) / 1024 for a, b in (line.split() for line in out.splitlines() if line.strip())}


def throughput(args):
    """Fixed-length run of the full env at the capped worker count (``--minutes``).

    Workers are recycled: each process plays ``--games-per-worker`` battles (default 1)
    and exits, and a fresh one takes its slot, so memory a process keeps after a
    battle (map scenes, physics worlds, caches) never accumulates.
    """
    workers = _capped(args.workers, args.cpu_fraction)
    started = time.perf_counter()
    deadline = time.time() + args.minutes * 60
    load = os.getloadavg()[0]
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    maps = args.maps
    per = max(1, args.games_per_worker)
    launched, running, games, samples, memory = 0, [], [], [], []

    def launch():
        nonlocal launched
        i = launched
        launched += 1
        seeds = [args.seed + 1000 * j + i for j in range(per)]
        return _launch(args.game, 'random', maps[i % len(maps)], seeds, no_shading=args.no_shading,
                       deadline=deadline)

    last_sample = 0.
    while True:
        while len(running) < workers and time.time() < deadline - 30:
            running.append(launch())
        for proc in running[:]:
            if proc.poll() is not None:
                running.remove(proc)
                games += [json.loads(line) for line in proc.stdout.read().splitlines() if line.startswith('{')]
        if not running:
            break
        if time.time() - last_sample >= 10:
            last_sample = time.time()
            samples.append(_system_cpu_percent())
            rss = _rss_mb_of([p.pid for p in running])
            memory.append((sum(rss.values()), max(rss.values(), default=0.)))
        time.sleep(.5)
    wall = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    ticks = sum(g['ticks'] for g in games)
    steps = sum(g.get('steps', 0) for g in games)
    stage = {k: sum(g.get(k, 0.) for g in games) for k in ('input_s', 'ticks_s', 'observe_s', 'shading_s',
                                                          'enemy_shading_s')}
    stepping = stage['input_s'] + stage['ticks_s'] + stage['observe_s']
    split = {k[:-2]: v / stepping for k, v in stage.items()} if stepping else {}
    summary = dict(
        workers=workers, cpu_fraction=args.cpu_fraction, cores=os.cpu_count(), minutes=args.minutes,
        wall_s=wall, load_before=load, games=len(games), finished=sum(g['finished'] for g in games),
        ticks=ticks, aggregate_ticks_per_s=ticks / wall,
        battles_per_hour=ticks / wall * 3600 / FULL_BATTLE_TICKS,
        decisions_per_hour=steps * len(POLICY_TEAM) / wall * 3600,
        step_split=split, shading_grids=sum(g.get('shading_grids', 0) for g in games),
        shading_cached=sum(g.get('shading_cached', 0) for g in games),
        benchmark_cpu_percent=100 * cpu_s / (wall * (os.cpu_count() or 1)),
        system_cpu_percent_mean=float(np.mean(samples)) if samples else None,
        system_cpu_percent_max=float(np.max(samples)) if samples else None,
        rss_mb_max=max((g['rss_mb'] for g in games), default=None),
        processes=launched, games_per_worker=per,
        total_rss_mb_mean=float(np.mean([m[0] for m in memory])) if memory else None,
        total_rss_mb_max=float(max(m[0] for m in memory)) if memory else None,
        worker_rss_mb_max_sampled=float(max(m[1] for m in memory)) if memory else None)
    print(json.dumps(summary), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(dict(summary=summary, games=games), indent=1))


def scale(args):
    rows = []
    for count in args.workers:
        count = _capped(count, args.cpu_fraction)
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
    workers = _capped(args.workers, args.cpu_fraction)
    out = open(args.output, 'a') if args.output else None
    while (queue or running) and time.perf_counter() - started < args.budget:
        while queue and len(running) < workers:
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
    t = sub.add_parser('throughput')
    for p in (g, s, f, t):
        p.add_argument('--game', required=True)
    for p in (s, f, t):
        p.add_argument('--cpu-fraction', type=float, default=CPU_FRACTION,
                       help='share of logical cores to use (default 0.8): workers = floor(share x cores)')
    for p in (g, s):
        p.add_argument('--mode', choices=('stock', 'random'), default='stock')
        p.add_argument('--map', default='rudniki')
        p.add_argument('--max-ticks', type=int)
    g.add_argument('--seeds', type=int, nargs='+', default=[1])
    g.add_argument('--no-shading', action='store_true')
    g.add_argument('--sticky', type=int, default=0, help='random mode: hold each target for N steps')
    g.add_argument('--deadline', type=float, help='stop at this wall-clock time (epoch s), mid-game if needed')
    s.add_argument('--workers', type=lambda v: [int(x) for x in v.split(',')], default=[1, 4, 8, 10])
    s.add_argument('--seed', type=int, default=100)
    s.add_argument('--output')
    f.add_argument('--workers', type=int, help='default: the --cpu-fraction budget')
    f.add_argument('--games', type=int, default=400)
    f.add_argument('--budget', type=float, default=1500.)
    f.add_argument('--seed', type=int, default=5000)
    f.add_argument('--maps', nargs='+', default=['rudniki', 'fort', 'desert_train', 'himmelsdorf'])
    f.add_argument('--output')
    t.add_argument('--minutes', type=float, default=12.)
    t.add_argument('--workers', type=int, help='default: the --cpu-fraction budget')
    t.add_argument('--seed', type=int, default=300)
    t.add_argument('--maps', nargs='+', default=['rudniki', 'fort', 'desert_train', 'himmelsdorf'])
    t.add_argument('--no-shading', action='store_true')
    t.add_argument('--games-per-worker', type=int, default=1, help='battles per process before it is replaced')
    t.add_argument('--output')
    args = parser.parse_args(argv)
    {'game': _worker, 'scale': scale, 'fairness': fairness, 'throughput': throughput}[args.command](args)


if __name__ == '__main__':
    main()
