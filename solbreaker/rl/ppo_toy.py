"""Known-answer task for PPO (``python -m solbreaker.rl.ppo_toy``): can PPO learn at all here?

One learner tank, seat (1, 0), driven by the policy through the client input path as in
``ppo.rollout_task``. Every other tank (6 allies, 7 enemies) is a policy seat that only ever
receives the no-op action: it never moves, turns its turret or fires. Episodes end after
``--steps`` decisions (900 = 90 s). The only reward is the learner's damage dealt
(``REWARD_WEIGHTS['damage_dealt']`` per HP); there is no outcome, capture shaping or other term.

``--near``: before the first step, the nearest enemy (2, 0) is moved to a supported spot 60-150 m
from the learner, facing it, so the target can be in view at once and mostly aiming and firing
matter. Without it the enemies stay at their spawns (330-620 m away on the training maps).

A working PPO should raise damage per episode and shorten the time to the first shot within a
few hours. ``--kl-coef 0`` removes the KL-to-BC anchor.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from . import ppo
from .env import REWARD_COMPONENTS

LEARNER = (1, 0)
TARGET = (2, 0)
TOY_MAPS = ('rudniki', 'pliego', 'desert_train', 'lumber')      # nearest spawns (330-470 m)


def place_near(env, rng, low=60., high=150.):
    """Move enemy ``TARGET`` to a supported, contact-free spot ``low``-``high`` m from the learner,
    facing it. Returns the distance, or None if no spot was found."""
    arena = env.match.arena
    learner = arena.vehicles[env.match.seats[LEARNER]]
    target = arena.vehicles[env.match.seats[TARGET]]
    x, _, z = learner.pose.position
    for _ in range(200):
        d, a = rng.uniform(low, high), rng.uniform(-math.pi, math.pi)
        tx, tz = x + d * math.sin(a), z + d * math.cos(a)
        pose = arena.world.training_placement(target.entity_id, tx, tz, math.atan2(x - tx, z - tz), stationary=True)
        if pose is not None:
            arena.world.relocate_training_body(target.entity_id, pose)
            target.pose = pose
            return d
    return None


def toy_rollout_task(game, map_key, seed, checkpoint, out_path, steps=900, chunk=64, temperature=1., keys=True,
                     near=False):
    """One toy episode (worker entry point); writes ``out_path`` (.npz, ``ppo.rollout_task``
    format, one seat) and returns its summary."""
    from .env import BlitzEnv, noop_action
    from .teacher import STATIC_MAP, _compact
    started = time.perf_counter()
    actor = ppo.SamplingActor(ppo.load_policy(checkpoint), temperature, seed, keys=keys)
    heads = ppo.policy_heads(keys)
    seats = [(t, s) for t in (1, 2) for s in range(7)]
    env = BlitzEnv(game, minutes=2, cache_resources=False)
    try:
        obs = env.reset(seed, map_key, None, seats)
        distance = place_near(env, np.random.default_rng(seed)) if near else None
        idle = {s: noop_action() for s in seats if s != LEARNER}
        obs, *_ = env.step({**idle, LEARNER: noop_action()})       # observe after the move
        arena = env.match.arena
        me = env.match.seats[LEARNER]
        counts = dict(shots=0, hits=0, first_shot=None)
        emit = arena.emit
        step_box = [0]

        def counting(kind, actor=0, target=0, **data):
            if actor == me:
                if kind == 'shot':
                    counts['shots'] += 1
                    if counts['first_shot'] is None:
                        counts['first_shot'] = step_box[0]
                elif kind == 'impact' and target in arena.vehicles and arena.vehicles[target].team != 1:
                    counts['hits'] += 1
            return emit(kind, actor=actor, target=target, **data)
        arena.emit = counting
        static_map = obs[LEARNER]['map'][list(STATIC_MAP)].astype(np.float16)
        rows = {k: [] for k in ppo.OBS_FIELDS}
        rec = {k: [] for k in ('t', 'logp', 'privileged', 'rewards', 'keys_held', *('action_' + h for h in heads))}
        h0 = []
        tank = arena.vehicles[me]
        dealt_col = REWARD_COMPONENTS.index('damage_dealt')
        still = moved = 0.
        last = tank.pose.position
        damage = 0.
        for step in range(steps):
            step_box[0] = step
            if not tank.alive:
                break
            picks = actor({LEARNER: obs[LEARNER]})
            action, logp, h = picks[LEARNER]
            compact = _compact(obs[LEARNER])
            for k in ppo.OBS_FIELDS:
                rows[k].append(compact[k])
            if step % chunk == 0:
                h0.append(h.astype(np.float16))
            priv = ppo.privileged_vector(env.privileged_state(), LEARNER)
            priv[ppo.CAPTURE_OWN] = priv[ppo.CAPTURE_ENEMY] = 0.          # no capture shaping
            rec['t'].append(step); rec['logp'].append(logp); rec['privileged'].append(priv)
            rec['keys_held'].append(np.asarray(obs[LEARNER].get('keys_held', np.zeros(4)), np.uint8))
            for k in heads:
                rec['action_' + k].append(action[k])
            obs, rewards, terms, _, info = env.step({**idle, LEARNER: action})
            r = np.zeros(len(REWARD_COMPONENTS), np.float32)
            r[dealt_col] = rewards[LEARNER]['damage_dealt']
            damage += float(r[dealt_col])
            rec['rewards'].append(r)
            p = tank.pose.position
            d = math.hypot(p[0] - last[0], p[2] - last[2])
            moved += d
            still += d < .05
            last = p
            if terms['__all__']:
                break
        n = len(rec['t'])
        arrays = {k: np.stack(v) for k, v in rows.items() if v}
        arrays['static_map'] = static_map
        arrays['seat'] = np.zeros(n, np.int8)
        arrays['t'] = np.asarray(rec['t'], np.int32)
        arrays['logp'] = np.asarray(rec['logp'], np.float32)
        arrays['privileged'] = np.asarray(rec['privileged'], np.float32).reshape(-1, ppo.PRIVILEGED_SIZE)
        arrays['rewards'] = np.asarray(rec['rewards'], np.float32).reshape(-1, len(REWARD_COMPONENTS))
        for k in heads:
            arrays['action_' + k] = np.asarray(rec['action_' + k], np.int16)
        if keys:
            arrays['keys_held'] = np.asarray(rec['keys_held'], np.uint8).reshape(-1, 4)
        arrays['h0'] = np.asarray(h0, np.float16).reshape(-1, ppo.HIDDEN)
        arrays['h0_seat'] = np.zeros(len(h0), np.int8)
        arrays['h0_t'] = np.arange(len(h0), dtype=np.int32) * chunk
        arrays['delay'] = np.zeros(7, np.int32)
        summary = dict(map=map_key, seed=seed, steps=n, damage=round(damage), shots=counts['shots'], hits=counts['hits'],
                       first_shot_s=round(counts['first_shot'] * .1, 1) if counts['first_shot'] is not None else None,
                       still_fraction=round(still / max(n, 1), 3), metres=round(moved, 1),
                       target_distance=round(distance, 1) if distance else None,
                       fires=int(sum(a == 1 for a in rec['action_fire'])), outcome=0., opponent='toy',
                       winner=0, policy_team=1, seconds=round(time.perf_counter() - started, 1))
        arrays['summary'] = np.frombuffer(json.dumps(summary).encode(), np.uint8)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(out_path)
        return summary
    finally:
        env.close()


def train(args):
    import torch
    from .pool import run_tasks
    device = torch.device('mps' if torch.backends.mps.is_available() and not args.cpu else 'cpu')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ppo.Config(keys=True, kl_coef=args.kl_coef, lr=args.lr, workers=args.workers, games=args.games,
                     chunk_fraction=1., critic_warmup=args.critic_warmup)
    model = ppo.load_policy(args.init).to(device)
    if args.start:
        model.load_state_dict(torch.load(args.start, map_location='cpu', weights_only=False)['model'])
    reference = ppo.load_policy(args.init).to(device).eval()
    critic = ppo.make_critic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    rng = np.random.default_rng(args.seed)
    deadline = time.time() + args.minutes * 60
    log = (out / 'curve.jsonl').open('a')
    iteration = 0
    while time.time() < deadline:
        ckpt = out / 'current.pt'
        torch.save(dict(model=model.state_dict()), ckpt)
        roll = out / 'rollouts' / f'{iteration:04d}'
        tasks = []
        for i in range(cfg.games):
            g = iteration * cfg.games + i
            tasks.append(dict(game=args.game, map_key=TOY_MAPS[g % len(TOY_MAPS)], seed=args.seed + g,
                              checkpoint=str(ckpt.resolve()), out_path=str(roll / f'{g}.npz'), steps=args.steps,
                              near=args.near))
        began = time.perf_counter()
        paths, games = [], []
        try:
            for task, result, error in run_tasks('solbreaker.rl.ppo_toy:toy_rollout_task', tasks, cfg.workers):
                if error is None:
                    paths.append(task['out_path'])
                    games.append(result)
                else:
                    print(json.dumps(dict(error=error[:300])), flush=True)
            if not paths:
                raise RuntimeError('every toy rollout failed')
            stats = ppo.update(model, reference, critic, optimizer, critic_optimizer, paths, cfg, device, rng,
                               train_policy=iteration >= cfg.critic_warmup)
        finally:
            shutil.rmtree(roll, ignore_errors=True)
        first = [g['first_shot_s'] for g in games if g['first_shot_s'] is not None]
        row = dict(iteration=iteration, unix=time.time(), games=len(games),
                   damage=round(float(np.mean([g['damage'] for g in games])), 1),
                   hits=round(float(np.mean([g['hits'] for g in games])), 2),
                   shots=round(float(np.mean([g['shots'] for g in games])), 2),
                   fire_commands=round(float(np.mean([g['fires'] for g in games])), 1),
                   first_shot_s_median=round(float(np.median(first)), 1) if first else None,
                   no_shot=len(games) - len(first),
                   still=round(float(np.mean([g['still_fraction'] for g in games])), 3),
                   metres=round(float(np.mean([g['metres'] for g in games])), 1),
                   seconds=round(time.perf_counter() - began, 1),
                   **{k: stats.get(k) for k in ('explained_variance', 'approx_kl', 'kl', 'clipped', 'lr', 'entropy')},
                   head_entropy=stats.get('head_entropy'))
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps(row), flush=True)
        iteration += 1
    torch.save(dict(model=model.state_dict()), out / 'final.pt')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--game', required=True)
    p.add_argument('--init', required=True, help='BC checkpoint (initial policy and KL reference)')
    p.add_argument('--start', help='initial policy weights (default: --init)')
    p.add_argument('--output', required=True)
    p.add_argument('--minutes', type=float, default=120)
    p.add_argument('--games', type=int, default=16)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--steps', type=int, default=900)
    p.add_argument('--near', action='store_true')
    p.add_argument('--kl-coef', type=float, default=.1)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--critic-warmup', type=int, default=2)
    p.add_argument('--seed', type=int, default=5_000_000)
    p.add_argument('--cpu', action='store_true')
    train(p.parse_args(argv))


if __name__ == '__main__':
    main()
