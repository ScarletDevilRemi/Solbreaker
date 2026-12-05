"""WIP (paused 3 Dec 2026, not reviewed): stock vs stock Encounter outcome mix and capture dynamics.

Usage: PYTHONPATH=. python tools/capture_study_wip.py MAPS SEEDS OUT.jsonl [strategy]
(or `one MAP SEED [strategy]` for a single game). Runs 8 games at a time as separate processes.
"""
import json, math, sys, time
from collections import Counter, defaultdict

G = '/Applications/World of Tanks Blitz.app/Contents/Resources'


def play(task):
    map_key, seed = task[:2]
    strategy = task[2] if len(task) > 2 else None
    from solbreaker.rl.env import BlitzEnv
    from solbreaker import base_capture as bc
    env = BlitzEnv(G, minutes=7, shading=False, enemy_shading=False)
    env.reset(seed, map_key, policy_seats=(), strategies={1: strategy, 2: strategy} if strategy else None)
    arena = env.match.arena
    cap = arena.base_capture
    st = dict(map=map_key, seed=seed, strategy=strategy or 'stock')
    team_of = {e: v.team for e, v in arena.vehicles.items()}
    resets = defaultdict(lambda: dict(n=0, points=0., friendly=0, outside=0))
    leaves = defaultdict(lambda: dict(n=0, points=0.))
    real_reset = cap.reset

    def reset(entity):
        before = cap.points.get(entity, 0.)
        inside = entity in cap.members
        dropped = real_reset(entity)
        if dropped:
            r = resets[team_of[entity]]
            r['n'] += 1; r['points'] += dropped
            if not inside: r['outside'] += 1
        return dropped
    cap.reset = reset
    real_advance = cap.advance

    def advance(members, dt, now):
        for e, p in cap.points.items():
            if e not in members and p > 0:
                l = leaves[team_of[e]]; l['n'] += 1; l['points'] += p
        return real_advance(members, dt, now)
    cap.advance = advance
    # who shot whom when a reset happened (friendly fire check)
    real_rb = arena._reset_base_capture

    def rb(vehicle, source):
        if source in team_of and team_of[source] == vehicle.team and cap.points.get(vehicle.entity_id, 0) > 0:
            resets[vehicle.team]['friendly'] += 1
        return real_rb(vehicle, source)
    arena._reset_base_capture = rb
    first = {1: None, 2: None}
    tank_sec = Counter(); presence = Counter(); uncontested = Counter(); contested = 0.
    peak = [0., 0.]; entered = {1: set(), 2: set()}
    progress_sec = Counter()
    dist_hist = defaultdict(list)
    started = time.time(); step = 0
    p = cap.point
    while True:
        obs, r, term, trunc, info = env.step({})
        step += 1
        t = step * .1
        inside = Counter()
        for e, v in arena.vehicles.items():
            if v.alive and p.contains(v.pose.position):
                inside[v.team] += 1; entered[v.team].add(e)
        for team in (1, 2):
            if inside[team]:
                tank_sec[team] += inside[team] * .1; presence[team] += .1
                if first[team] is None: first[team] = round(t, 1)
                if not inside[3 - team]: uncontested[team] += .1
            peak[team - 1] = max(peak[team - 1], cap.totals[team - 1])
        if inside[1] and inside[2]: contested += .1
        if step % 50 == 0:
            for team in (1, 2):
                ds = [math.hypot(v.pose.position[0] - p.position[0], v.pose.position[2] - p.position[2])
                      for v in arena.vehicles.values() if v.alive and v.team == team]
                if ds: dist_hist[team].append(round(min(ds)))
        if term['__all__']:
            break
    alive = Counter(v.team for v in arena.vehicles.values() if v.alive)
    hp = {team: round(sum(v.health for v in arena.vehicles.values() if v.team == team and v.alive)
                      / sum(v.max_health for v in arena.vehicles.values() if v.team == team), 3) for team in (1, 2)}
    st.update(finish=arena.finish_reason, winner=arena.winner, seconds=round(step * .1, 1),
              wall=round(time.time() - started), alive={k: alive[k] for k in (1, 2)}, hp=hp,
              first_entry=first, tank_seconds={k: round(tank_sec[k], 1) for k in (1, 2)},
              presence_seconds={k: round(presence[k], 1) for k in (1, 2)},
              uncontested_seconds={k: round(uncontested[k], 1) for k in (1, 2)},
              contested_seconds=round(contested, 1), peak=[round(x, 1) for x in peak],
              tanks_entered={k: len(entered[k]) for k in (1, 2)},
              resets={k: dict(resets[k], points=round(resets[k]['points'], 1)) for k in (1, 2)},
              leaves={k: dict(leaves[k], points=round(leaves[k]['points'], 1)) for k in (1, 2)},
              closest={k: dist_hist[k] for k in (1, 2)}, radius=p.radius)
    env.close()
    return st


if __name__ == '__main__':
    import subprocess, os
    if sys.argv[1] == 'one':
        print(json.dumps(play((sys.argv[2], int(sys.argv[3]), *sys.argv[4:5]))), flush=True)
        sys.exit()
    maps = sys.argv[1].split(',')
    seeds = [int(s) for s in sys.argv[2].split(',')]
    out = sys.argv[3]
    strategy = sys.argv[4] if len(sys.argv) > 4 else None
    tasks = [(m, s) for s in seeds for m in maps]
    running = []
    with open(out, 'a') as f:
        while tasks or running:
            while tasks and len(running) < 8:
                m, s = tasks.pop(0)
                running.append(subprocess.Popen([sys.executable, __file__, 'one', m, str(s)] + ([strategy] if strategy else []), stdout=subprocess.PIPE,
                                                stderr=subprocess.DEVNULL, text=True))
            time.sleep(2)
            for p in [p for p in running if p.poll() is not None]:
                running.remove(p)
                lines = [l for l in p.stdout.read().splitlines() if l.startswith('{')]
                if p.returncode or not lines:
                    print('FAILED', p.args[3:], p.returncode, flush=True); continue
                st = json.loads(lines[-1])
                f.write(json.dumps(st) + '\n'); f.flush()
                print(st['map'], st['seed'], st['finish'], st['winner'], st['seconds'], 'peak', st['peak'], 'first', st['first_entry'], flush=True)
