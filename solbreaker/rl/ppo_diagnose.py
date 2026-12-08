"""Static checks of the PPO update on real rollouts (``python -m solbreaker.rl.ppo_diagnose``).

No training. Plays a few rollout games with ``ppo.rollout_task`` (or reads existing rollout
files), then measures:

1. **Log-probability consistency**, per head: the joint log-probability stored at act time vs
   (a) a step-by-step (T = 1) replay of the stored observations with the stored GRU state, and
   (b) the update-time chunk replay (``Batch.gather`` from the chunk's stored h0, T = chunk),
   in eval and in train mode. On the first epoch the PPO ratio should be exactly 1.
2. **Advantages and returns**: mean/std, the share of the return from the outcome vs the dense
   terms, and how much of the outcome reaches early steps through GAE.
3. **Gradients**: per-head norm of the policy-gradient term at ratio 1, the PPO surrogate vs the
   ``kl_coef`` x KL-to-BC term, and the clip fraction after one optimiser step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import ppo


def _per_head_logp(out, actions, temperature=1.):
    import torch.nn.functional as F
    masks = ppo.head_masks(actions)
    res = {}
    for k in ppo._present(actions):
        lp = F.log_softmax(out[k].float() / temperature, -1)
        res[k] = lp.gather(-1, actions[k].long()[..., None])[..., 0].nan_to_num(neginf=-1e9) * masks[k].float()
    return res


def stepwise_logp(model, arrays, seat, temperature=1.):
    """Replay one seat's stored steps one at a time (T = 1), carrying the GRU state from h0 at
    t = 0; returns per-head log-probs (n,) and the joint (n,)."""
    import torch
    from .teacher import DYNAMIC_MAP, STATIC_MAP
    idx = np.flatnonzero(arrays['seat'] == seat)
    idx = idx[np.argsort(arrays['t'][idx])]
    first = [i for i, (s, t) in enumerate(zip(arrays['h0_seat'], arrays['h0_t'])) if s == seat and t == 0]
    h = torch.from_numpy(arrays['h0'][first[0]].astype(np.float32))[None, None]
    heads = [k[7:] for k in arrays if k.startswith('action_')]
    per = {k: [] for k in heads}
    model.eval()
    with torch.no_grad():
        for i in idx:
            x = {k: torch.from_numpy(np.asarray(arrays[k][i]).astype(np.float32 if k not in ('shading', 'enemy_shading',
                                                                                            'enemy_mask') else arrays[k].dtype))[None, None]
                 for k in ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'shading', 'enemy_shading')}
            full = np.zeros((10, *arrays['map_dynamic'].shape[-2:]), np.float32)
            full[list(STATIC_MAP)] = arrays['static_map'].astype(np.float32)
            full[list(DYNAMIC_MAP)] = arrays['map_dynamic'][i].astype(np.float32) / 255.
            x['map'] = torch.from_numpy(full)[None, None]
            if 'keys_held' in arrays:
                x['keys_held'] = torch.from_numpy(arrays['keys_held'][i].astype(np.float32))[None, None]
            a = {k: torch.tensor([[int(arrays['action_' + k][i])]]) for k in heads}
            out, h = model(x, h, target=a['target'], cell=a['cell'])
            for k, v in _per_head_logp(out, a, temperature).items():
                per[k].append(float(v[0, 0]))
    per = {k: np.asarray(v) for k, v in per.items()}
    return idx, per, sum(per.values())


def chunk_logp(model, batch, train_mode=False, temperature=1.):
    """Update-time replay of every chunk (as ``ppo.update``): per-head and joint log-probs and
    the stored joint, flattened over valid steps."""
    import torch
    model.train(train_mode)
    per, joint, stored = {}, [], []
    with torch.no_grad():
        for obs, actions, old_logp, adv, valid, h0 in batch.policy_batches(np.random.default_rng(0)):
            x = {k: torch.as_tensor(v) for k, v in obs.items()}
            a = {k: torch.as_tensor(v) for k, v in actions.items()}
            out, _ = model(x, torch.as_tensor(h0)[None], target=a['target'], cell=a['cell'])
            ph = _per_head_logp(out, a, temperature)
            for k, v in ph.items():
                per.setdefault(k, []).append(v[valid].numpy())
            joint.append(sum(ph.values())[valid].numpy())
            stored.append(old_logp[valid])
    model.eval()
    return {k: np.concatenate(v) for k, v in per.items()}, np.concatenate(joint), np.concatenate(stored)


def gradient_report(model, reference, batch, cfg):
    """Gradient norms (one batch of chunks at ratio 1): per-head policy-gradient term, the full
    PPO surrogate, and kl_coef x KL-to-BC; then one optimiser step to measure the clip fraction
    and the approximate KL on a second pass."""
    import torch
    obs, actions, old_logp, adv, valid, h0 = next(batch.policy_batches(np.random.default_rng(1)))
    x = {k: torch.as_tensor(v) for k, v in obs.items()}
    a = {k: torch.as_tensor(v) for k, v in actions.items()}
    h = torch.as_tensor(h0)[None]
    v = torch.as_tensor(valid, dtype=torch.float32)
    n = v.sum()
    advt = torch.as_tensor(adv)
    params = [p for p in model.parameters() if p.requires_grad]

    def norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))

    model.train()
    out, _ = model(x, h, target=a['target'], cell=a['cell'])
    with torch.no_grad():
        ref, _ = reference(x, h, target=a['target'], cell=a['cell'])
    report = {}
    for k, lp in _per_head_logp(out, a, cfg.temperature).items():
        report[f'pg_{k}'] = round(norm(-(advt * lp * v).sum() / n), 5)
    logp, entropy = ppo.log_probs(out, a, cfg.temperature)
    surrogate, _ = ppo.ppo_loss(logp, torch.as_tensor(old_logp), advt, v, cfg.clip)
    kl = (ppo.kl_divergence(out, ref, a, cfg.temperature) * v).sum() / n
    ent = (entropy * v).sum() / n
    report.update(surrogate=round(norm(surrogate), 5), kl_term=round(norm(cfg.kl_coef * kl), 5),
                  entropy_term=round(norm(cfg.entropy_coef * ent), 5), kl_value=round(float(kl), 5),
                  surrogate_value=round(float(surrogate), 6))
    return report


def advantage_report(batch, cfg):
    adv = np.concatenate([g['advantage'] for g in batch.games])
    ret = np.concatenate([g['return'] for g in batch.games])
    rows = []
    for g, s in zip(batch.games, batch.summaries):
        for seat in range(7):
            idx = np.flatnonzero(g['seat'] == seat)
            if not len(idx):
                continue
            idx = idx[np.argsort(g['t'][idx])]
            dense = ppo.scalar_rewards(g['rewards'][idx], 0., 0, cfg.gamma, privileged=g['privileged'][idx])
            outcome = ppo.OUTCOME_WEIGHT * s['outcome'] * cfg.gamma ** int(g['delay'][seat])
            disc = cfg.gamma ** np.arange(len(idx))
            rows.append(dict(steps=len(idx), dense_sum=float(dense.sum()), dense_abs=float(np.abs(dense).sum()),
                             outcome=float(outcome), outcome_at_t0=float(outcome * cfg.gamma ** (len(idx) - 1)),
                             return_t0=float(g['return'][idx[0]]), dense_disc_t0=float((dense * disc).sum()),
                             adv_abs_mean=float(np.abs(g['advantage'][idx]).mean())))
    # Weight of the final-step reward in the GAE advantage k steps earlier: (gamma lam)^k.
    gl = cfg.gamma * cfg.lam
    return dict(adv_mean=round(float(adv.mean()), 4), adv_std=round(float(adv.std()), 4),
                adv_abs_p50=round(float(np.median(np.abs(adv))), 4), return_mean=round(float(ret.mean()), 3),
                return_std=round(float(ret.std()), 3),
                gae_weight_of_last_reward={f'{s}s': round(gl ** (s * 10), 6) for s in (1, 5, 10, 30, 60)},
                gamma_weight_of_last_reward={f'{s}s': round(cfg.gamma ** (s * 10), 4) for s in (10, 60, 300)},
                seats=len(rows),
                mean_dense_sum=round(float(np.mean([r['dense_sum'] for r in rows])), 3),
                mean_dense_abs=round(float(np.mean([r['dense_abs'] for r in rows])), 3),
                mean_outcome=round(float(np.mean([r['outcome'] for r in rows])), 3),
                outcome_share_of_abs_reward=round(float(np.mean([abs(r['outcome']) / (abs(r['outcome']) + r['dense_abs'])
                                                                for r in rows])), 3),
                outcome_values=sorted({round(s['outcome'] * ppo.OUTCOME_WEIGHT, 3) for s in batch.summaries}))


def main(argv=None):
    import torch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--game', required=True)
    p.add_argument('--checkpoint', required=True, help='PPO checkpoint (policy + critic + config)')
    p.add_argument('--reference', required=True, help='BC checkpoint (KL anchor)')
    p.add_argument('--output', required=True, help='directory for rollouts and the report')
    p.add_argument('--games', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-steps', type=int, default=900)
    p.add_argument('--stepwise-seats', type=int, default=2)
    args = p.parse_args(argv)
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ppo.Config.from_dict(state.get('config', {}))
    cfg.chunk_fraction = 1.
    paths = sorted(out.glob('*.npz'))
    if not paths:
        from .pool import run_tasks
        tasks = ppo.iteration_tasks(args.game, 0, ppo.Config(**{**ppo.asdict(cfg), 'games': args.games}),
                                    Path(args.checkpoint).resolve(), out, seed0=4_000_000)
        for task in tasks:
            task['max_steps'] = args.max_steps
        for task, result, error in run_tasks('solbreaker.rl.ppo:rollout_task', tasks, args.workers):
            if error:
                print(json.dumps(dict(error=error)), flush=True)
        paths = sorted(out.glob('*.npz'))
    model = ppo.load_policy(args.reference)
    model.load_state_dict(state['model'])
    model.eval()
    reference = ppo.load_policy(args.reference).eval()
    critic = ppo.make_critic()
    if 'critic' in state:
        critic.load_state_dict(state['critic'])
    batch = ppo.Batch(paths, critic, cfg, torch.device('cpu'), np.random.default_rng(0))
    report = dict(checkpoint=str(args.checkpoint), games=len(paths), config=dict(gamma=cfg.gamma, lam=cfg.lam,
                  kl_coef=cfg.kl_coef, entropy_coef=cfg.entropy_coef, clip=cfg.clip, lr=cfg.lr, lr_max=cfg.lr_max))
    # 1. log-prob consistency
    per_eval, joint_eval, stored = chunk_logp(model, batch, False, cfg.temperature)
    per_train, joint_train, _ = chunk_logp(model, batch, True, cfg.temperature)
    diff = lambda a, b: dict(max_abs=round(float(np.max(np.abs(a - b))), 6), mean_abs=round(float(np.mean(np.abs(a - b))), 6),
                             ratio_max=round(float(np.exp(np.max(np.abs(a - b)))), 6))
    report['chunk_eval_vs_act'] = diff(joint_eval, stored)
    report['chunk_train_vs_eval'] = diff(joint_train, joint_eval)
    with np.load(paths[0]) as z:
        arrays = {k: z[k] for k in z.files}
    step = {}
    for seat in range(min(args.stepwise_seats, 7)):
        idx, per, joint = stepwise_logp(model, arrays, seat, cfg.temperature)
        step.setdefault('joint_vs_act', []).append(np.abs(joint - arrays['logp'][idx]))
        for k, v in per.items():
            step.setdefault(k, []).append(v)
    report['stepwise_vs_act'] = dict(max_abs=round(float(np.concatenate(step['joint_vs_act']).max()), 6),
                                     mean_abs=round(float(np.concatenate(step['joint_vs_act']).mean()), 6))
    # Per head: chunk replay (eval) vs step-by-step replay of the same seats of game 0.
    g0 = batch.games[0]
    per_head = {}
    for seat in range(min(args.stepwise_seats, 7)):
        idx = np.flatnonzero(g0['seat'] == seat)
        idx = idx[np.argsort(g0['t'][idx])]
        _, per, _ = stepwise_logp(model, g0, seat, cfg.temperature)
        chunks = [c for c in batch.chunks if c[0] == 0 and g0['seat'][c[1][0]] == seat]
        sub = ppo.Batch.__new__(ppo.Batch)
        sub.__dict__.update(batch.__dict__)
        sub.chunks = sorted(chunks, key=lambda c: g0['t'][c[1][0]])
        sub.cfg = ppo.Config(**{**ppo.asdict(cfg), 'batch_chunks': 1})
        pos = {int(i): n for n, i in enumerate(idx)}
        for c in sub.chunks:
            obs, actions, old, adv, valid, h0 = sub.gather([c])
            import torch as _t
            x = {k: _t.as_tensor(v) for k, v in obs.items()}
            a = {k: _t.as_tensor(v) for k, v in actions.items()}
            with _t.no_grad():
                out_, _ = model(x, _t.as_tensor(h0)[None], target=a['target'], cell=a['cell'])
            ph = _per_head_logp(out_, a, cfg.temperature)
            rows = [pos[int(i)] for i in c[1]]
            for k, v in ph.items():
                per_head.setdefault(k, []).append(np.abs(v[0, :len(rows)].numpy() - per[k][rows]))
    report['chunk_vs_stepwise_per_head'] = {k: round(float(np.concatenate(v).max()), 6) for k, v in per_head.items()}
    # 2. advantages
    report['advantages'] = advantage_report(batch, cfg)
    # 3. gradients
    report['gradients'] = gradient_report(model, reference, batch, cfg)
    report['lr_in_checkpoint'] = state['optimizer']['param_groups'][0]['lr'] if 'optimizer' in state else None
    log = [r for r in state.get('log', []) if r.get('kind') == 'iteration']
    if log:
        report['clipped_last_20'] = round(float(np.mean([r['clipped'] for r in log[-20:] if r.get('clipped') is not None])), 4)
        report['lr_last_20'] = sorted({r['lr'] for r in log[-20:] if r.get('lr')})
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
