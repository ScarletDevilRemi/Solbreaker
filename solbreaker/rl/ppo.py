"""PPO fine-tuning of a behaviour-cloned policy against stock and Win-seeking bots.

Prepared on 3 December 2026; not yet run beyond the smoke test (``tests/test_rl_ppo.py``).

One iteration:

1. **Rollouts.** ``Config.games`` games run in recycled, niced, single-thread worker processes
   (``rl.pool``). Each game puts the current policy in all 7 seats of one team, through
   ``BlitzEnv`` (the client RPC path, randomised spawn sides and bot noise). The opponent
   is stock or Win-seeking (``OPPONENTS``), and the policy side alternates. Every head is
   sampled from ``softmax(logits / temperature)``, including fire, so log-probabilities are
   exact. Each seat is recorded from its first step until its tank dies or the game ends: the
   compact observation (as ``rl.teacher``), the action, its log-probability, the critic's
   privileged state vector, the reward components, and the GRU state at every chunk start.
2. **Advantages.** Reward = ``REWARD_WEIGHTS`` . components from ``BlitzEnv``, which are deltas
   of the server tally plus spotting assist. The game outcome is +1 for a win and -1 for a loss
   *or a timeout* (a timeout counts as a loss for both teams). It is credited to every seat's
   last recorded step, discounted by the steps between that seat's death and the end of the
   game. GAE(gamma, lambda) uses the privileged critic's values.
3. **Update.** Recurrent PPO on ``chunk``-step sequences from the stored GRU states. The loss is
   the clipped surrogate, plus ``kl_coef`` x KL(policy || BC reference), minus ``entropy_coef`` x
   entropy. Dependent heads are conditioned on the taken target and cell. Only active heads
   count: cell/sub/lead with a target, look without one. The BC reference runs on the same
   GRU states (an approximation that is exact at the start). The critic is a separate MLP on
   ``privileged_vector``, which is never an actor input. For the first
   ``critic_warmup`` iterations only the critic is trained, so a fresh critic cannot push
   the BC policy around with noise. GPU work is paced to the ``duty`` cycle.

Checkpoints keep the BC format (``model``, so ``PolicyActor.load`` and ``rl.evaluate`` work;
evaluate RL checkpoints with ``--sample``). They also hold the critic, the optimisers and the
config.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import time

import numpy as np

from .env import REWARD_COMPONENTS

HEADS = ('drive', 'target', 'cell', 'sub', 'lead', 'look', 'fire', 'shell', 'consumable')
KEY_HEADS = ('key_w', 'key_a', 'key_s', 'key_d')     # rl.keys: event-based driving
ALL_HEADS = HEADS + KEY_HEADS


def policy_heads(keys=False):
    """Sampled heads: event-based key heads replace ``drive`` when ``keys``."""
    return KEY_HEADS + tuple(h for h in HEADS if h != 'drive') if keys else HEADS


def _present(actions):
    return [k for k in ALL_HEADS if k in actions]
OBS_FIELDS = ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map_dynamic', 'shading', 'enemy_shading')
OPPONENTS = ('stock', 'win-seeking-pilot')
SELF_PLAY = 'self-play'               # a past checkpoint of the run (``--pool-hours``) on the other team
# Per unit of each ``BlitzEnv`` reward component (damage in HP; a tier X tank has ~1,500-2,500).
# Run 1 (3 Dec) used damage_received -5e-4; halved so taking fire costs less than dealing it earns.
REWARD_WEIGHTS = dict(damage_dealt=1e-3, damage_received=-2.5e-4, kills=.2, tracking_assist=5e-4,
                      spotting_assist=5e-4, damage_blocked=0., capture_points=1e-2, defense_points=1e-2,
                      win=0.)
OUTCOME_WEIGHT = 3.                   # x (+1 win, -1 loss or timeout), credited as described above
# Team capture shaping, per full circle (0 -> 100 points): every seat of the team, at every step,
# earns CAPTURE_WEIGHT x (own team's capture gain - enemy team's capture gain). Run 1 never captured
# (capture_points was 0 in all 224 games), and a timeout is scored as a loss, so the outcome was a
# constant -3 that carried no signal towards winning. There is deliberately no per-step time
# penalty: dead tanks receive no further rewards, so one would make dying early pay.
CAPTURE_WEIGHT = 2.
# Timeout scoring (``Config.timeout_hp``, run 6): instead of a flat loss, a timeout earns
# OUTCOME_WEIGHT x outcome = -1 + 2 x clip(dHP / TIMEOUT_HP_SCALE, -1, 1), where dHP = own team's
# remaining HP fraction - the enemy's. Range [-3, +1]: an even timeout is mildly negative, a
# clear HP lead earns up to +1, still below a win (+3).
TIMEOUT_HP_SCALE = .3


def team_hp_fractions(vehicles, team):
    """``privileged_state()['vehicles']`` -> (own, enemy) remaining HP fraction (dead tanks 0)."""
    def frac(t):
        rows = [r for s, r in vehicles.items() if s[0] == t]
        total = sum(r['max_health'] for r in rows)
        return sum(r['health'] for r in rows if r['alive']) / total if total else 0.
    return frac(team), frac(3 - team)


def timeout_outcome(own_hp, enemy_hp):
    """Unweighted outcome of a timeout under HP scoring (x OUTCOME_WEIGHT = -1 + 2 clip(dHP / .3))."""
    d = float(np.clip((own_hp - enemy_hp) / TIMEOUT_HP_SCALE, -1., 1.))
    return (-1. + 2. * d) / OUTCOME_WEIGHT
CAPTURE_OWN, CAPTURE_ENEMY = -2, -1       # privileged_vector indices of the capture fractions
VEHICLE_FEATURES = 19
PRIVILEGED_SIZE = 14 * VEHICLE_FEATURES + 3
HIDDEN = 512


@dataclass
class Config:
    games: int = 8                    # rollout games per iteration (= workers by default)
    workers: int = 8
    game_minutes: int = 7             # whole minutes, 1 to 60 (the room requires an int)
    chunk: int = 64                   # recurrent PPO sequence length (steps of 0.1 s)
    chunk_fraction: float = .5        # share of chunks used for the policy update (memory bound)
    gamma: float = .999               # run 1 used .995 (a ~20 s horizon hid the outcome until the end)
    lam: float = .95
    clip: float = .2
    epochs: int = 2
    batch_chunks: int = 32
    lr: float = 3e-5                  # initial; adapted towards target_kl after every update
    target_kl: float = .01            # per-update KL(old || new); run 1 stayed near .0015 at lr 1e-5
    lr_min: float = 1e-6
    lr_max: float = 3e-4
    critic_lr: float = 3e-4
    critic_epochs: int = 4
    critic_batch: int = 4096
    kl_coef: float = .1
    entropy_coef: float = 1e-3
    temperature: float = 1.
    critic_warmup: int = 2
    max_grad_norm: float = 1.
    duty: float = .8
    keys: bool = False                # event-based driving (rl.keys) instead of the per-step drive head
    timeout_hp: bool = False          # score a timeout by the remaining-HP difference (TIMEOUT_HP_SCALE)
    opponent_mix: str = ''            # e.g. 'win-seeking-pilot:10,stock:7,self-play:3' (pairs per cycle);
                                      # empty: stock, Win-seeking and (with a pool) self-play in turn

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# -- critic input ----------------------------------------------------------------------------

def seat_order(seats, seat):
    """Own seat, then allies, then enemies (each by slot)."""
    team = seat[0]
    return ([seat] + sorted(s for s in seats if s[0] == team and s != seat)
            + sorted(s for s in seats if s[0] != team))


def privileged_vector(state, seat):
    """``BlitzEnv.privileged_state()`` -> fixed-size critic input from ``seat``'s side."""
    rows = state['vehicles']
    own = rows[seat]
    ox, _, oz = own['position']
    out = np.zeros(PRIVILEGED_SIZE, np.float32)
    for i, s in enumerate(seat_order(rows, seat)[:14]):
        r = rows[s]
        x, y, z = r['position']
        out[i * VEHICLE_FEATURES:(i + 1) * VEHICLE_FEATURES] = (
            (x - ox) / 500, (z - oz) / 500, y / 100, math.sin(r['yaw']), math.cos(r['yaw']), r['speed'] / 20,
            r['health'] / max(r['max_health'], 1), r['max_health'] / 3000, float(r['alive']),
            math.sin(r['turret_yaw']), math.cos(r['turret_yaw']), r['gun_pitch'], min(r['reload_left'], 15) / 15,
            (r['clip'] or 0) / 10, r['damage'] / 3000, r['kills'] / 7, float(r['spotted_by_enemy']), x / 1000, z / 1000)
    capture = state['capture'] or (0., 0.)
    team = seat[0]
    out[-3:] = (state['time'] / 420, capture[team - 1] / 100, capture[2 - team] / 100)
    return out


# -- returns ---------------------------------------------------------------------------------

def capture_shaping(privileged, weight=CAPTURE_WEIGHT):
    """(n, PRIVILEGED_SIZE) one seat's critic inputs -> (n,) team capture shaping: the change in
    (own - enemy) capture fraction from step t to t+1 (0 on the last step, whose next state is not
    recorded)."""
    out = np.zeros(len(privileged), np.float32)
    if len(privileged) > 1:
        lead = privileged[:, CAPTURE_OWN] - privileged[:, CAPTURE_ENEMY]
        out[:-1] = weight * np.diff(lead)
    return out


def scalar_rewards(components, outcome, delay, gamma, weights=REWARD_WEIGHTS, outcome_weight=OUTCOME_WEIGHT,
                   privileged=None):
    """(n, len(REWARD_COMPONENTS)) components -> (n,) rewards, with the game outcome credited to
    the last step, discounted by ``delay`` (steps from this seat's last step to the game's end), plus
    the team capture shaping when ``privileged`` is given."""
    w = np.array([weights[k] for k in REWARD_COMPONENTS], np.float32)
    r = components.astype(np.float32) @ w
    if privileged is not None:
        r = r + capture_shaping(privileged)
    if len(r):
        r[-1] += outcome_weight * outcome * gamma ** delay
    return r


def adapt_lr(lr, approx_kl, cfg):
    """Scale the policy learning rate towards ``cfg.target_kl`` (per update)."""
    if approx_kl is None:
        return lr
    if approx_kl > 2 * cfg.target_kl:
        lr /= 1.5
    elif approx_kl < cfg.target_kl / 2:
        lr *= 1.5
    return float(min(max(lr, cfg.lr_min), cfg.lr_max))


def gae(rewards, values, gamma, lam):
    """Advantages and returns of one sequence that ends in a terminal state."""
    n = len(rewards)
    adv = np.zeros(n, np.float32)
    last = 0.
    for t in range(n - 1, -1, -1):
        next_value = values[t + 1] if t + 1 < n else 0.
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.asarray(values, np.float32)


# -- distributions (torch) -------------------------------------------------------------------

def head_masks(actions):
    """Heads that affect the game for each step: cell/sub/lead with a target, look without."""
    import torch
    has = actions['target'] > 0
    ones = torch.ones_like(has)
    # Key events are decided every step ("keep" is a choice too).
    return dict(drive=ones, target=ones, cell=has, sub=has, lead=has, look=~has, fire=ones, shell=ones,
                consumable=ones, **{k: ones for k in KEY_HEADS})


def _plogp(p, a, b):
    """sum p * (a - b) over the last axis, 0 where p == 0 (masked logits are -inf; masking the
    inputs, not the product, keeps gradients finite)."""
    import torch
    live = p > 0
    zero = torch.zeros_like(a)
    return (p * (torch.where(live, a, zero) - torch.where(live, b, zero))).sum(-1)


def log_probs(logits, actions, temperature=1.):
    """Joint log-probability and entropy over the active heads, each (B, T)."""
    import torch
    import torch.nn.functional as F
    masks = head_masks(actions)
    logp = entropy = 0.
    for k in _present(actions):
        lp = F.log_softmax(logits[k].float() / temperature, -1)
        m = masks[k].float()
        logp = logp + lp.gather(-1, actions[k].long()[..., None])[..., 0].nan_to_num(neginf=-1e9) * m
        entropy = entropy - _plogp(lp.exp(), lp, torch.zeros_like(lp)) * m
    return logp, entropy


def head_entropies(logits, actions, valid, temperature=1.):
    """Mean entropy of each head over the valid steps where it is active (for logging)."""
    import torch
    import torch.nn.functional as F
    masks = head_masks(actions)
    out = {}
    with torch.no_grad():
        for k in _present(actions):
            m = masks[k] & valid.bool()
            if m.any():
                lp = F.log_softmax(logits[k].float() / temperature, -1)[m]
                out[k] = float(-_plogp(lp.exp(), lp, torch.zeros_like(lp)).mean())
    return out


def kl_divergence(logits, reference, actions, temperature=1.):
    """KL(policy || reference) summed over the active heads, (B, T)."""
    import torch.nn.functional as F
    masks = head_masks(actions)
    total = 0.
    for k in _present(actions):
        lp = F.log_softmax(logits[k].float() / temperature, -1)
        lq = F.log_softmax(reference[k].float() / temperature, -1)
        total = total + _plogp(lp.exp(), lp, lq) * masks[k].float()
    return total


def ppo_loss(logp, old_logp, advantages, valid, clip):
    """Clipped surrogate (to minimise) and the clipped fraction, over valid steps."""
    import torch
    ratio = torch.exp(logp - old_logp)
    surrogate = torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    n = valid.sum().clamp(min=1)
    loss = -(surrogate * valid).sum() / n
    clipped = (((ratio - 1).abs() > clip).float() * valid).sum() / n
    return loss, clipped


def make_critic():
    from torch import nn
    return nn.Sequential(nn.LayerNorm(PRIVILEGED_SIZE), nn.Linear(PRIVILEGED_SIZE, 256), nn.GELU(),
                         nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))


# -- rollouts --------------------------------------------------------------------------------

class SamplingActor:
    """All heads sampled at ``temperature``; returns actions, joint log-probs and GRU states."""

    def __init__(self, model, temperature=1., seed=0, keys=False):
        import torch
        self.model = model.eval()
        self.heads = policy_heads(keys)
        self.temperature = temperature
        self.generator = torch.Generator().manual_seed(seed)
        self.state = {}

    def _sample(self, logits):
        import torch
        probs = (logits.float() / self.temperature).softmax(-1)
        flat = probs.reshape(-1, probs.shape[-1])
        return torch.multinomial(flat, 1, generator=self.generator).view(probs.shape[:-1])

    def __call__(self, observations):
        import torch
        from .actor import batch_observations
        seats = sorted(observations)
        with torch.no_grad():
            x = batch_observations([observations[s] for s in seats], 'cpu')
            h = torch.cat([self.state.get(s, torch.zeros(1, 1, HIDDEN)) for s in seats], 1)
            feats, tokens, shade, h_next = self.model.core(x, h)
            mask = x['enemy_mask']
            out = self.model.heads(feats, tokens, shade, mask)
            target = self._sample(out['target'])
            out = self.model.heads(feats, tokens, shade, mask, target=target)
            cell = self._sample(out['cell'])
            out = self.model.heads(feats, tokens, shade, mask, target=target, cell=cell)
            out.update(self.model.key_logits(feats, x.get('keys_held')))
            picks = {k: self._sample(out[k]) for k in self.heads if k not in ('target', 'cell')}
            picks.update(target=target, cell=cell)
            logp, _ = log_probs(out, picks, self.temperature)
        result = {}
        for i, seat in enumerate(seats):
            result[seat] = ({k: int(v[i, 0]) for k, v in picks.items()}, float(logp[i, 0]), h[0, i].numpy())
            self.state[seat] = h_next[:, i:i + 1]
        return result


def load_policy(path):
    import torch
    from .policy import Policy
    model = Policy()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'])
    return model


def rollout_task(game, map_key, seed, checkpoint, out_path, policy_team, opponent='stock', minutes=7, chunk=64,
                 temperature=1., max_steps=None, keys=False, timeout_hp=False):
    """One rollout game (worker entry point); writes ``out_path`` (.npz) and returns its summary."""
    from .env import BlitzEnv
    from .teacher import STATIC_MAP, _compact
    started = time.perf_counter()
    actor = SamplingActor(load_policy(checkpoint), temperature, seed, keys=keys)
    heads = policy_heads(keys)
    seats = [(policy_team, s) for s in range(7)]
    # Self-play: ``opponent`` is a past checkpoint of this run (a .pt path) that plays the other
    # team, sampled like the learner; its seats are not recorded.
    self_play = str(opponent).endswith('.pt')
    others = [(3 - policy_team, s) for s in range(7)] if self_play else []
    rival = SamplingActor(load_policy(opponent), temperature, seed + 7, keys=keys) if self_play else None
    strategies = None if opponent == 'stock' or self_play else {3 - policy_team: opponent}
    env = BlitzEnv(game, minutes=minutes, cache_resources=False)
    try:
        obs = env.reset(seed, map_key, None, seats + others, strategies=strategies)
        static_map = obs[seats[0]]['map'][list(STATIC_MAP)].astype(np.float16)
        rows = {k: [] for k in OBS_FIELDS}
        rec = {k: [] for k in ('seat', 't', 'logp', 'privileged', 'rewards', 'keys_held', *('action_' + h for h in heads))}
        presses = 0
        h0, h0_seat, h0_t = [], [], []
        t_of = dict.fromkeys(seats, 0)
        last_step = {}
        arena = env.match.arena
        tank = lambda seat: arena.vehicles[env.match.seats[seat]]
        done, info, step, still, moved, last_pos = False, {}, 0, 0, 0., {}
        while not done and (max_steps is None or step < max_steps):
            live = {s: obs[s] for s in seats if tank(s).alive}
            state = env.privileged_state()
            picks = actor(live) if live else {}
            for seat, (action, logp, h) in picks.items():
                compact = _compact(live[seat])
                for k in OBS_FIELDS:
                    rows[k].append(compact[k])
                t = t_of[seat]
                if t % chunk == 0:
                    h0.append(h.astype(np.float16)); h0_seat.append(seat[1]); h0_t.append(t)
                rec['seat'].append(seat[1]); rec['t'].append(t); rec['logp'].append(logp)
                rec['privileged'].append(privileged_vector(state, seat))
                rec['keys_held'].append(np.asarray(live[seat].get('keys_held', np.zeros(4)), np.uint8))
                for k in heads:
                    rec['action_' + k].append(action[k])
                presses += sum(action.get(k) == 1 for k in KEY_HEADS)
                t_of[seat] = t + 1
                last_step[seat] = step
                p = tank(seat).pose.position
                if seat in last_pos:
                    d = math.hypot(p[0] - last_pos[seat][0], p[2] - last_pos[seat][2])
                    moved += d
                    still += d < .05
                last_pos[seat] = p
            actions = {s: a for s, (a, _, _) in picks.items()}
            if rival is not None:
                rival_live = {s: obs[s] for s in others if tank(s).alive}
                actions.update({s: a for s, (a, _, _) in (rival(rival_live) if rival_live else {}).items()})
            obs, rewards, terms, _, info = env.step(actions)
            for seat in picks:
                rec['rewards'].append([0. if k == 'win' else rewards[seat][k] for k in REWARD_COMPONENTS])
            done = terms['__all__']
            step += 1
        winner = info.get('winner') or 0
        outcome = 1. if winner == policy_team else -1.          # a timeout (winner 0) is a loss for both
        own_hp, enemy_hp = team_hp_fractions(env.privileged_state()['vehicles'], policy_team)
        if winner == 0 and timeout_hp:
            outcome = timeout_outcome(own_hp, enemy_hp)
        tally = info.get('tally', {})
        summary = dict(map=map_key, seed=seed, policy_team=policy_team,
                       opponent=SELF_PLAY if self_play else opponent,
                       opponent_checkpoint=Path(opponent).name if self_play else None, winner=winner,
                       outcome=outcome, finish_reason=info.get('finish_reason'), steps=step,
                       hp_own=round(own_hp, 3), hp_enemy=round(enemy_hp, 3),
                       agent_steps=len(rec['seat']),
                       damage_dealt=sum(r['damage_dealt'] for s, r in tally.items() if s[0] == policy_team),
                       damage_received=sum(r['damage_dealt'] for s, r in tally.items() if s[0] != policy_team),
                       still_fraction=round(still / max(len(rec['seat']), 1), 3), metres_driven=round(moved, 1),
                       presses_per_minute=round(presses / max(len(rec['seat']) * .1 / 60, 1e-9), 1) if keys else None,
                       seconds=round(time.perf_counter() - started, 1))
        arrays = {k: np.stack(v) for k, v in rows.items() if v}
        arrays['static_map'] = static_map
        arrays['seat'] = np.asarray(rec['seat'], np.int8)
        arrays['t'] = np.asarray(rec['t'], np.int32)
        arrays['logp'] = np.asarray(rec['logp'], np.float32)
        arrays['privileged'] = np.asarray(rec['privileged'], np.float32).reshape(-1, PRIVILEGED_SIZE)
        arrays['rewards'] = np.asarray(rec['rewards'], np.float32).reshape(-1, len(REWARD_COMPONENTS))
        for k in heads:
            arrays['action_' + k] = np.asarray(rec['action_' + k], np.int16)
        if keys:
            arrays['keys_held'] = np.asarray(rec['keys_held'], np.uint8).reshape(-1, 4)
        arrays['h0'] = np.asarray(h0, np.float16).reshape(-1, HIDDEN)
        arrays['h0_seat'] = np.asarray(h0_seat, np.int8)
        arrays['h0_t'] = np.asarray(h0_t, np.int32)
        arrays['delay'] = np.asarray([step - 1 - last_step.get((policy_team, s), step - 1) for s in range(7)],
                                     np.int32)
        # Mean per seat of each reward component's (undiscounted) sum over the game, weighted, and
        # the weighted total including the outcome.
        totals = arrays['rewards'].sum(0) / 7 if len(arrays['rewards']) else np.zeros(len(REWARD_COMPONENTS))
        summary['components'] = {k: round(float(v) * REWARD_WEIGHTS[k], 4)
                                 for k, v in zip(REWARD_COMPONENTS, totals) if k != 'win'}
        summary['components']['capture_shaping'] = round(float(sum(
            capture_shaping(arrays['privileged'][arrays['seat'] == s]).sum() for s in range(7)) / 7), 4)
        summary['components']['outcome'] = OUTCOME_WEIGHT * outcome
        summary['return'] = round(sum(summary['components'].values()), 4)
        arrays['summary'] = np.frombuffer(json.dumps(summary).encode(), np.uint8)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(out_path)
        return summary
    finally:
        env.close()


# -- learner ---------------------------------------------------------------------------------

class Batch:
    """Rollout games -> per-step advantages and returns, plus recurrent chunks for the policy."""

    def __init__(self, paths, critic, cfg, device, rng):
        import torch
        self.cfg = cfg
        self.games, self.chunks, self.summaries = [], [], []
        privileged, returns = [], []
        for g, path in enumerate(paths):
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            self.summaries.append(json.loads(bytes(arrays.pop('summary')).decode()))
            outcome = self.summaries[-1]['outcome']
            n = len(arrays['seat'])
            with torch.no_grad():
                values = critic(torch.from_numpy(arrays['privileged']).to(device)).squeeze(-1).float().cpu().numpy() \
                    if n else np.zeros(0, np.float32)
            adv = np.zeros(n, np.float32)
            ret = np.zeros(n, np.float32)
            h0 = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(arrays['h0_seat'], arrays['h0_t']))}
            for s in range(7):
                idx = np.flatnonzero(arrays['seat'] == s)
                if not len(idx):
                    continue
                idx = idx[np.argsort(arrays['t'][idx])]
                r = scalar_rewards(arrays['rewards'][idx], outcome, int(arrays['delay'][s]), cfg.gamma,
                                   privileged=arrays['privileged'][idx])
                adv[idx], ret[idx] = gae(r, values[idx], cfg.gamma, cfg.lam)
                for start in range(0, len(idx), cfg.chunk):
                    self.chunks.append((g, idx[start:start + cfg.chunk], h0[(s, start)]))
            arrays['advantage'], arrays['return'] = adv, ret
            privileged.append(arrays['privileged'])
            returns.append(ret)
            self.games.append(arrays)
        self.privileged = np.concatenate(privileged) if privileged else np.zeros((0, PRIVILEGED_SIZE), np.float32)
        self.returns = np.concatenate(returns) if returns else np.zeros(0, np.float32)
        all_adv = np.concatenate([a['advantage'] for a in self.games]) if self.games else np.zeros(1)
        self.adv_mean, self.adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-8)
        keep = max(1, round(len(self.chunks) * cfg.chunk_fraction))
        order = rng.permutation(len(self.chunks))[:keep]
        self.chunks = [self.chunks[i] for i in order]
        self.values_before = None

    def policy_batches(self, rng):
        order = rng.permutation(len(self.chunks))
        for start in range(0, len(order), self.cfg.batch_chunks):
            yield self.gather([self.chunks[i] for i in order[start:start + self.cfg.batch_chunks]])

    def gather(self, chunks):
        from .teacher import DYNAMIC_MAP, STATIC_MAP
        B, T = len(chunks), self.cfg.chunk
        index = np.zeros((B, T), np.int64)
        valid = np.zeros((B, T), bool)
        for b, (_, idx, _) in enumerate(chunks):
            index[b, :len(idx)] = idx
            index[b, len(idx):] = idx[-1]
            valid[b, :len(idx)] = True
        take = lambda k: np.stack([self.games[g][k][index[b]] for b, (g, _, _) in enumerate(chunks)])
        obs = {k: take(k) for k in OBS_FIELDS}
        full = np.zeros((B, T, 10, *obs['map_dynamic'].shape[-2:]), np.float32)
        for b, (g, _, _) in enumerate(chunks):
            full[b][:, list(STATIC_MAP)] = self.games[g]['static_map'].astype(np.float32)
        full[:, :, list(DYNAMIC_MAP)] = obs.pop('map_dynamic').astype(np.float32) / 255.
        obs['map'] = full
        for k in ('own', 'allies', 'enemies', 'local_terrain'):
            obs[k] = obs[k].astype(np.float32)
        if 'keys_held' in self.games[chunks[0][0]]:
            obs['keys_held'] = take('keys_held').astype(np.float32)
        actions = {k: take('action_' + k).astype(np.int64) for k in ALL_HEADS
                   if 'action_' + k in self.games[chunks[0][0]]}
        adv = (take('advantage') - self.adv_mean) / self.adv_std
        h0 = np.stack([self.games[g]['h0'][i] for g, _, i in chunks]).astype(np.float32)
        return obs, actions, take('logp'), adv.astype(np.float32), valid, h0


def update(model, reference, critic, optimizer, critic_optimizer, paths, cfg, device, rng, *, train_policy=True):
    """One PPO update from rollout files; returns statistics."""
    import torch
    batch = Batch(paths, critic, cfg, device, rng)
    stats = dict(chunks=len(batch.chunks), agent_steps=len(batch.returns))
    tensor = lambda a, dtype=None: torch.as_tensor(a, device=device, dtype=dtype)

    def pace(started):
        if cfg.duty < 1:
            if device.type == 'mps':
                torch.mps.synchronize()
            time.sleep((time.perf_counter() - started) * (1 / cfg.duty - 1))

    # Critic: regression on the returns, on all steps.
    with torch.no_grad():
        before = critic(tensor(batch.privileged)).squeeze(-1).cpu().numpy() if len(batch.returns) else np.zeros(0)
    critic_losses = []
    for _ in range(cfg.critic_epochs):
        order = rng.permutation(len(batch.returns))
        for start in range(0, len(order), cfg.critic_batch):
            started = time.perf_counter()
            pick = order[start:start + cfg.critic_batch]
            loss = (critic(tensor(batch.privileged[pick])).squeeze(-1) - tensor(batch.returns[pick])).pow(2).mean()
            critic_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            critic_optimizer.step()
            critic_losses.append(loss.item())
            pace(started)
    variance = float(np.var(batch.returns)) if len(batch.returns) else 0.
    stats['explained_variance'] = round(1 - float(np.var(batch.returns - before)) / variance, 4) if variance else None
    stats['critic_loss'] = round(float(np.mean(critic_losses)), 5) if critic_losses else None
    if not train_policy:
        return stats
    model.train()
    sums = dict(policy_loss=0., kl=0., entropy=0., clipped=0., approx_kl=0.)
    head_sums, head_counts = {}, {}
    count = 0
    for _ in range(cfg.epochs):
        for obs, actions, old_logp, adv, valid, h0 in batch.policy_batches(rng):
            started = time.perf_counter()
            x = {k: tensor(v) for k, v in obs.items()}
            a = {k: tensor(v) for k, v in actions.items()}
            h = tensor(h0)[None]
            valid_t = tensor(valid, torch.float32)
            out, _ = model(x, h, target=a['target'], cell=a['cell'])
            with torch.no_grad():
                ref, _ = reference(x, h, target=a['target'], cell=a['cell'])
            logp, entropy = log_probs(out, a, cfg.temperature)
            old = tensor(old_logp)
            surrogate, clipped = ppo_loss(logp, old, tensor(adv), valid_t, cfg.clip)
            n = valid_t.sum().clamp(min=1)
            kl = (kl_divergence(out, ref, a, cfg.temperature) * valid_t).sum() / n
            ent = (entropy * valid_t).sum() / n
            loss = surrogate + cfg.kl_coef * kl - cfg.entropy_coef * ent
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite PPO loss {float(loss)}')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                # k3 estimator of KL(old || new): non-negative, low variance.
                log_ratio = logp - old
                approx = (((log_ratio.exp() - 1) - log_ratio) * valid_t).sum() / n
                for k, v in head_entropies(out, a, valid_t).items():
                    head_sums[k] = head_sums.get(k, 0.) + v
                    head_counts[k] = head_counts.get(k, 0) + 1
            for k, v in (('policy_loss', surrogate), ('kl', kl), ('entropy', ent), ('clipped', clipped),
                         ('approx_kl', approx)):
                sums[k] += float(v.detach())
            count += 1
            pace(started)
    model.eval()
    stats.update({k: round(v / max(count, 1), 5) for k, v in sums.items()})
    stats['head_entropy'] = {k: round(head_sums[k] / head_counts[k], 4) for k in head_sums}
    stats['policy_batches'] = count
    lr = adapt_lr(optimizer.param_groups[0]['lr'], stats['approx_kl'] if count else None, cfg)
    for group in optimizer.param_groups:
        group['lr'] = lr
    stats['lr'] = lr
    return stats


def iteration_tasks(game, iteration, cfg, checkpoint, out_dir, seed0=1_000_000, maps=None, pool=()):
    """Rollout tasks: each (map, seed) is played from both sides, against the opponents in turn:
    stock, Win-seeking and, once ``pool`` (past checkpoints) is not empty, self-play against a
    pool checkpoint (the pool entries in turn)."""
    from .evaluate import TRAIN_MAPS
    maps = list(maps or TRAIN_MAPS)
    pool = [str(p) for p in pool]
    kinds = mix_cycle(cfg.opponent_mix) if cfg.opponent_mix else OPPONENTS + ((SELF_PLAY,) if pool else ())
    tasks = []
    for i in range(cfg.games):
        g = iteration * cfg.games + i
        pair = g // 2
        map_key, seed = maps[pair % len(maps)], seed0 + pair
        kind = kinds[pair % len(kinds)]
        if kind == SELF_PLAY and not pool:
            kind = 'stock'
        selfplay_index = sum(k == SELF_PLAY for k in kinds[:pair % len(kinds)]) + \
            (pair // len(kinds)) * sum(k == SELF_PLAY for k in kinds)
        opponent = pool[selfplay_index % len(pool)] if kind == SELF_PLAY else kind
        tasks.append(dict(game=str(game), map_key=map_key, seed=seed, checkpoint=str(checkpoint),
                          out_path=str(Path(out_dir) / f'{map_key}-{seed}-{1 + i % 2}.npz'), policy_team=1 + i % 2,
                          opponent=opponent, minutes=cfg.game_minutes, chunk=cfg.chunk,
                          temperature=cfg.temperature, keys=cfg.keys, timeout_hp=cfg.timeout_hp))
    return tasks


def mix_cycle(spec):
    """'a:10,b:7,c:3' -> a cycle of 20 opponent kinds, spread evenly (largest remainder)."""
    counts = {}
    for part in spec.split(','):
        name, n = part.rsplit(':', 1)
        counts[name.strip()] = int(n)
    total = sum(counts.values())
    out, given = [], dict.fromkeys(counts, 0)
    for i in range(total):
        name = max(counts, key=lambda k: (counts[k] * (i + 1) / total - given[k], counts[k]))
        given[name] += 1
        out.append(name)
    return tuple(out)


def save(path, model, critic, optimizer, critic_optimizer, iteration, cfg, reference_path, log):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), critic=critic.state_dict(), optimizer=optimizer.state_dict(),
                    critic_optimizer=critic_optimizer.state_dict(), iteration=iteration, config=asdict(cfg),
                    reference=str(reference_path), log=log, fire_threshold=None), tmp)
    tmp.replace(path)


def free_gb(path):
    import shutil
    return shutil.disk_usage(path).free / 1e9


def quick_elo(game, checkpoint, output, pairs, workers, seed=910000, minutes=7):
    """Side-swapped Elo vs stock with every head sampled (the PPO policy is stochastic)."""
    from .evaluate import EVAL_MAPS, run
    args = argparse.Namespace(game=str(game), checkpoint=str(checkpoint), strategy=None, pairs=pairs,
                              maps=list(EVAL_MAPS), seed=seed, minutes=minutes, workers=workers, cpu_fraction=.8,
                              sample=True, temperature=1., sample_heads=[], output=str(output))
    return run(args)['overall']


def eval_games(game, checkpoint, output, pairs, workers, seed, opponent=None, minutes=7):
    """Side-swapped games of ``checkpoint`` (every head sampled) vs stock, or vs ``opponent`` (a
    checkpoint, also sampled); returns (Elo summary, behaviour summary)."""
    from .evaluate import EVAL_MAPS, run
    args = argparse.Namespace(game=str(game), checkpoint=str(checkpoint), strategy=None, pairs=pairs,
                              maps=list(EVAL_MAPS), seed=seed, minutes=minutes, workers=workers, cpu_fraction=.8,
                              sample=True, temperature=1., sample_heads=[], output=str(output),
                              opponent=str(opponent) if opponent else None)
    overall = run(args)['overall']
    rows = [json.loads(line) for line in Path(output).read_text().splitlines() if line.strip()]
    return overall, behaviour_summary(rows)


def behaviour_summary(rows):
    """Evaluation rows -> standing-still fraction (tank-step weighted), metres per tank-minute,
    presses per minute, first-contact median and games without contact."""
    b = [r['behaviour'] for r in rows if r.get('behaviour')]
    if not b:
        return {}
    steps = sum(x['tank_steps'] for x in b)
    keys = [x['keys'] for x in b if x.get('keys')]
    minutes = sum(k['minutes'] for k in keys)
    contact = [x['first_contact_s'] for x in b if x.get('first_contact_s') is not None]
    return dict(still=round(sum(x['still_fraction'] * x['tank_steps'] for x in b) / max(steps, 1), 3),
                metres_per_tank_minute=round(sum(x['metres_driven'] for x in b) / max(steps * .1 / 60, 1e-9), 1),
                presses_per_minute=round(sum(k['presses_per_minute'] * k['minutes'] for k in keys) / minutes, 1)
                if minutes else None,
                first_contact_s_median=round(float(np.median(contact)), 1) if contact else None,
                no_contact=len(b) - len(contact),
                damage_ratio=round(sum(r['damage_dealt'] for r in rows) / max(sum(r['damage_received'] for r in rows), 1), 3))


def _training_summary(rows):
    """Means of the KL, learning rate and per-head entropy over iteration rows."""
    rows = [r for r in rows if r.get('kl') is not None]
    if not rows:
        return {}
    heads = sorted({k for r in rows for k in r.get('head_entropy', {})})
    mean = lambda k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 5)
    return dict(iterations=len(rows), kl_to_bc=mean('kl'), approx_kl=mean('approx_kl'), lr=mean('lr'),
                entropy=mean('entropy'),
                head_entropy={h: round(float(np.mean([r['head_entropy'][h] for r in rows if h in r.get('head_entropy', {})])), 4)
                              for h in heads})


def _component_means(games):
    keys = sorted({k for g in games for k in g.get('components', {})})
    return {k: round(float(np.mean([g['components'][k] for g in games])), 4) for k in keys}


def _parse_end(text):
    """'2026-12-03T20:00Z' (UTC) -> unix time."""
    import calendar
    return calendar.timegm(time.strptime(text.rstrip('Z'), '%Y-%m-%dT%H:%M'))


def train(args):
    """Bounded PPO run: iterations until ``--minutes`` (minus the final evaluation) or the disk guard.

    Disk: rollout files live in ``output/rollouts`` only until their update and are deleted even on
    errors; checkpoints keep the latest ``--keep`` iterations plus ``best.pt`` (best quick Elo). The
    run stops cleanly when free space falls below ``--min-free-gb``. Every ``--eval-every`` minutes
    (and before the first update) a quick ``--eval-pairs`` Elo vs stock is logged; at the end a
    ``--final-pairs`` Elo of the last checkpoint.
    """
    import shutil
    import signal
    import torch
    from .pool import run_tasks

    def terminate(signum, frame):     # SIGTERM/SIGHUP: unwind so the rollout cleanup below runs
        raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, terminate)
    device = torch.device('mps' if torch.backends.mps.is_available() and not args.cpu else 'cpu')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / 'log.jsonl'

    def emit(row):
        row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), **row)
        with log_path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)

    # Resume from the latest iteration checkpoint; a new run starts from --start (policy weights,
    # e.g. a previous run's best.pt) or else from --init, which is always the KL reference.
    saved = sorted(out.glob('iter*.pt'))
    state = torch.load(saved[-1] if saved else (args.start or args.init), map_location='cpu', weights_only=False)
    if not saved and 'critic' in state:          # a previous run's checkpoint: keep only the policy
        state = dict(model=state['model'])
    overrides = {k: v for k, v in vars(args).items() if v is not None and k in Config.__dataclass_fields__}
    cfg = Config.from_dict({**state.get('config', {}), **overrides})
    model = load_policy(args.init).to(device)
    model.load_state_dict(state['model'])
    reference = load_policy(args.init).to(device).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    critic = make_critic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    iteration, log = 0, []
    if 'critic' in state:
        critic.load_state_dict(state['critic'])
        optimizer.load_state_dict(state['optimizer'])
        critic_optimizer.load_state_dict(state['critic_optimizer'])
        iteration, log = state['iteration'], state.get('log', [])
    best = max((r for r in log if r.get('kind') == 'eval' and r.get('elo') is not None), key=lambda r: r['elo'],
               default=None)
    rng = np.random.default_rng(args.seed + iteration)
    started_at = time.time()
    end = _parse_end(args.end_at) if args.end_at else started_at + args.minutes * 60
    deadline = end - args.final_reserve * 60
    emit(dict(kind='start', device=str(device), config=asdict(cfg), start_iteration=iteration,
              free_gb=round(free_gb(out), 1)))
    if not any(r.get('kind') == 'run_start' for r in log):
        log.append(dict(kind='run_start', unix=started_at, iteration=iteration))
    run_started = next(r['unix'] for r in log if r.get('kind') == 'run_start')
    start_policy = Path(args.start or args.init)
    pool_dir = out / 'pool'

    def last(kind):
        return max((r['unix'] for r in log if r.get('kind') == kind and 'unix' in r), default=None)

    def progress(text):
        if args.progress_log:
            with open(args.progress_log, 'a') as f:
                f.write(f"- {time.strftime('%H:%M', time.gmtime())}Z PPO `{out.name}` iteration {iteration}: {text}\n")

    def since(kind):
        t = last(kind)
        return [r for r in log if r.get('kind') == 'iteration' and (t is None or r.get('unix', 0) > t)]

    def add_to_pool():
        path = checkpoint_now()
        pool_dir.mkdir(exist_ok=True)
        shutil.copyfile(path, pool_dir / path.name)
        row = dict(kind='pool', iteration=iteration, unix=time.time(), checkpoint=path.name,
                   pool=sorted(p.name for p in pool_dir.glob('iter*.pt')))
        log.append(row)
        emit(row)

    def held_out():
        path = checkpoint_now()
        result, behaviour = eval_games(args.game, path, out / f'heldout-iter{iteration:04d}.jsonl', args.heldout_pairs,
                                       cfg.workers, args.heldout_seed, minutes=args.eval_game_minutes)
        row = dict(kind='heldout', iteration=iteration, unix=time.time(), seed=args.heldout_seed,
                   elo=result.get('elo'), ci95=result.get('ci95'), wins=result.get('wins'), draws=result.get('draws'),
                   losses=result.get('losses'), **behaviour, training=_training_summary(since('heldout')))
        log.append(row)
        emit(row)
        t = row['training']
        progress(f"held-out {2 * args.heldout_pairs}-game Elo vs stock {row['elo']} {row['ci95']} "
                 f"({row['wins']} W / {row['draws']} D / {row['losses']} L), still {row.get('still')}, "
                 f"presses/min {row.get('presses_per_minute')}, first contact {row.get('first_contact_s_median')} s; "
                 f"KL to BC {t.get('kl_to_bc')}, update KL {t.get('approx_kl')}, lr {t.get('lr')}, "
                 f"key entropy {[t.get('head_entropy', {}).get(k) for k in KEY_HEADS]}.")

    def milestone():
        path = checkpoint_now()
        row = dict(kind='milestone', iteration=iteration, unix=time.time())
        for name in args.milestone_opponents:
            opponent = None if name == 'stock' else start_policy if name == 'start' else name
            seed = args.milestone_seed
            result, behaviour = eval_games(args.game, path, out / f'milestone-{name}-iter{iteration:04d}.jsonl',
                                           args.milestone_pairs, cfg.workers, seed, opponent=opponent,
                                           minutes=args.eval_game_minutes)
            row[name] = dict(result, **behaviour)
            progress(f"{2 * args.milestone_pairs}-game check vs {'the run start' if name == 'start' else name}: "
                     f"Elo {result.get('elo')} {result.get('ci95')} ({result.get('wins')} W / {result.get('draws')} D / "
                     f"{result.get('losses')} L), still {behaviour.get('still')}, no contact in {behaviour.get('no_contact')}.")
        log.append(row)
        emit(row)

    def checkpoint_now():
        path = out / f'iter{iteration:04d}.pt'
        if not path.exists():
            save(path, model, critic, optimizer, critic_optimizer, iteration, cfg, args.init, log)
        for old in sorted(out.glob('iter*.pt'))[:-args.keep]:
            old.unlink()
        return path

    def evaluate_now(pairs, tag):
        nonlocal best
        path = checkpoint_now()
        result = quick_elo(args.game, path, out / f'eval-{tag}-iter{iteration:04d}.jsonl', pairs, cfg.workers,
                           minutes=args.eval_game_minutes)
        row = dict(kind='eval', iteration=iteration, pairs=pairs, checkpoint=path.name, unix=time.time(), **result)
        log.append(row)
        emit(row)
        if args.progress_log:
            recent = [r for r in log if r.get('kind') == 'iteration'][-4:]
            still = round(float(np.mean([r['still_fraction'] for r in recent if r.get('still_fraction') is not None])), 3) \
                if recent else None
            with open(args.progress_log, 'a') as f:
                f.write(f"- {time.strftime('%H:%M', time.gmtime())}Z PPO `{out.name}` iteration {iteration}: "
                        f"{2 * pairs}-game Elo vs stock {result.get('elo')} {result.get('ci95')} "
                        f"({result.get('wins')} W / {result.get('draws')} D / {result.get('losses')} L), "
                        f"still {still} over the last {len(recent)} iterations.\n")
        if (pairs == args.eval_pairs and result.get('elo') is not None
                and (best is None or result['elo'] > best['elo'])):
            best = row
            shutil.copyfile(path, out / 'best.pt')
        return row

    stop = None
    # After a restart, keep the evaluation cadence instead of evaluating again at once.
    last_eval = max((r['unix'] for r in log if r.get('kind') == 'eval' and 'unix' in r), default=None)
    failures = 0
    try:
        while iteration < args.iterations:
            if free_gb(out) < args.min_free_gb:
                stop = f'disk guard: {free_gb(out):.1f} GB free < {args.min_free_gb} GB'
                break
            if time.time() >= deadline:
                stop = 'time budget'
                break
            now = time.time()
            if args.pool_hours and (last('pool') is None or now - last('pool') >= args.pool_hours * 3600):
                add_to_pool()
                continue
            if args.heldout_every and (last('heldout') is None or now - last('heldout') >= args.heldout_every * 60):
                held_out()
                continue
            if args.milestone_hours and now - (last('milestone') or run_started) >= args.milestone_hours * 3600:
                milestone()
                continue
            if last_eval is None or time.time() - last_eval >= args.eval_every * 60:
                evaluate_now(args.eval_pairs, 'quick')
                last_eval = time.time()
                continue
            began = time.perf_counter()
            current = checkpoint_now()
            rollout_dir = out / 'rollouts' / f'{iteration:04d}'
            pool = sorted(p.resolve() for p in pool_dir.glob('iter*.pt')) if args.pool_hours else []
            tasks = iteration_tasks(args.game, iteration, cfg, current.resolve(), rollout_dir, args.seed, pool=pool)
            try:
                paths, games, errors = [], [], []
                for task, result, error in run_tasks('solbreaker.rl.ppo:rollout_task', tasks, cfg.workers):
                    if error is None:
                        paths.append(task['out_path'])
                        games.append(result)
                    else:
                        errors.append(dict(error=error, map=task['map_key'], seed=task['seed']))
                rollout_seconds = time.perf_counter() - began
                if len(games) < len(tasks) / 2:
                    failures += 1
                    emit(dict(kind='rollout_failures', iteration=iteration, failed=len(errors), errors=errors[:2]))
                    if failures >= 2:
                        stop = f'rollouts failing: {len(errors)} of {len(tasks)} at iteration {iteration}'
                        break
                    continue
                failures = 0
                if free_gb(out) < args.min_free_gb:
                    stop = f'disk guard after rollouts: {free_gb(out):.1f} GB free < {args.min_free_gb} GB'
                    break
                stats = update(model, reference, critic, optimizer, critic_optimizer, paths, cfg, device, rng,
                               train_policy=iteration >= cfg.critic_warmup)
            finally:
                shutil.rmtree(rollout_dir, ignore_errors=True)
            row = dict(kind='iteration', iteration=iteration, unix=time.time(), games=len(games), errors=errors,
                       rollout_seconds=round(rollout_seconds, 1),
                       update_seconds=round(time.perf_counter() - began - rollout_seconds, 1),
                       components=_component_means(games),
                       still_fraction=round(float(np.mean([g['still_fraction'] for g in games])), 3) if games else None,
                       metres_driven=round(float(np.mean([g.get('metres_driven', 0) for g in games])), 1) if games else None,
                       presses_per_minute=round(float(np.mean([g['presses_per_minute'] for g in games])), 1)
                       if games and games[0].get('presses_per_minute') is not None else None,
                       **stats)
            # Per game: opponent, winner, remaining HP fractions and the weighted outcome reward.
            row['outcomes'] = [[g['opponent'], g['winner'], g.get('hp_own'), g.get('hp_enemy'),
                                round(OUTCOME_WEIGHT * g['outcome'], 3)] for g in games]
            for opponent in OPPONENTS + (SELF_PLAY,):
                mine = [g for g in games if g['opponent'] == opponent]
                if mine:
                    row[opponent] = dict(games=len(mine), wins=sum(g['winner'] == g['policy_team'] for g in mine),
                                         draws=sum(g['winner'] == 0 for g in mine),
                                         damage_dealt=round(float(np.mean([g['damage_dealt'] for g in mine]))),
                                         damage_received=round(float(np.mean([g['damage_received'] for g in mine]))),
                                         still_fraction=round(float(np.mean([g['still_fraction'] for g in mine])), 3))
            log.append(row)
            iteration += 1
            emit(row)
        stop = stop or 'iterations'
    finally:
        shutil.rmtree(out / 'rollouts', ignore_errors=True)
    final = checkpoint_now()
    emit(dict(kind='stop', reason=stop, iteration=iteration, minutes=round((time.time() - started_at) / 60, 1),
              free_gb=round(free_gb(out), 1)))
    if args.final_pairs and free_gb(out) >= args.min_free_gb:
        evaluate_now(args.final_pairs, 'final')
    if args.final_milestone and args.milestone_hours and free_gb(out) >= args.min_free_gb:
        milestone()
    emit(dict(kind='done', best=best and {k: best[k] for k in ('iteration', 'elo', 'ci95')}, final=final.name))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--game', required=True)
    p.add_argument('--init', required=True, help='BC checkpoint: initial policy and KL reference')
    p.add_argument('--output', required=True)
    p.add_argument('--iterations', type=int, default=10_000)
    p.add_argument('--minutes', type=float, default=180, help='wall-clock budget, final evaluation included')
    p.add_argument('--end-at', help="UTC end time, final evaluation included, e.g. 2026-12-03T20:00Z (overrides --minutes; survives restarts)")
    p.add_argument('--start', help='initial policy weights for a new run (default: --init)')
    p.add_argument('--progress-log', help='markdown file to append evaluation results to')
    p.add_argument('--final-reserve', type=float, default=20, help='minutes kept for the final evaluation')
    p.add_argument('--seed', type=int, default=1_000_000)
    p.add_argument('--keep', type=int, default=3, help='latest iteration checkpoints kept (plus best.pt)')
    p.add_argument('--min-free-gb', type=float, default=10.)
    p.add_argument('--eval-every', type=float, default=30., help='minutes between quick evaluations')
    p.add_argument('--eval-pairs', type=int, default=12)
    p.add_argument('--final-pairs', type=int, default=24)
    p.add_argument('--eval-game-minutes', type=int, default=7, help='game length in evaluations (tests only)')
    p.add_argument('--pool-hours', type=float, default=0., help='add the current policy to the self-play pool '
                   'this often (0: no self-play); pool checkpoints are kept')
    p.add_argument('--heldout-every', type=float, default=0., help='minutes between held-out Elo checks (0: none)')
    p.add_argument('--heldout-pairs', type=int, default=12)
    p.add_argument('--heldout-seed', type=int, default=950000, help='fixed held-out seeds, never used to pick best.pt')
    p.add_argument('--milestone-hours', type=float, default=0., help='hours between checks vs stock and vs the start')
    p.add_argument('--milestone-pairs', type=int, default=24)
    p.add_argument('--milestone-seed', type=int, default=960000)
    p.add_argument('--milestone-opponents', nargs='+', default=['stock', 'start'],
                   help="stock, start (the run's starting policy) or a strategy, e.g. win-seeking-pilot")
    p.add_argument('--final-milestone', action='store_true', help='also run the milestone checks at the end')
    p.add_argument('--cpu', action='store_true')
    for f in fields(Config):
        p.add_argument('--' + f.name.replace('_', '-'), type=type(f.default))
    train(p.parse_args(argv))


if __name__ == '__main__':
    main()
