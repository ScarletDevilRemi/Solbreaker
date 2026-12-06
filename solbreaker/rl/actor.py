"""Run a trained ``Policy`` on live ``BlitzEnv``/``TeacherRecorder`` observations."""
from __future__ import annotations

import numpy as np
import torch

from .policy import ACTOR_KEYS, Policy
from .teacher import _compact


def batch_observations(observations, device):
    """[obs, ...] (env format) -> model inputs with B = len, T = 1."""
    rows = [_compact(o) for o in observations]
    out = {}
    for k in ('own', 'allies', 'enemies', 'local_terrain'):
        out[k] = torch.from_numpy(np.stack([r[k] for r in rows]).astype(np.float32))
    out['enemy_mask'] = torch.from_numpy(np.stack([np.asarray(o['enemy_mask'], bool) for o in observations]))
    out['map'] = torch.from_numpy(np.stack([o['map'] for o in observations]).astype(np.float32))
    out['shading'] = torch.from_numpy(np.stack([r['shading'] for r in rows]))
    out['enemy_shading'] = torch.from_numpy(np.stack([r['enemy_shading'] for r in rows]))
    if all('keys_held' in o for o in observations):
        out['keys_held'] = torch.from_numpy(np.stack([np.asarray(o['keys_held'], np.float32) for o in observations]))
    return {k: v.unsqueeze(1).to(device) for k, v in out.items() if k in ACTOR_KEYS}


class PolicyActor:
    """Keeps one recurrent state per seat; ``__call__(step, {seat: obs}) -> {seat: action}``."""

    def __init__(self, model, device='cpu', *, greedy=True, seed=0, fire_threshold=None, sample_heads=(),
                 temperature=1., use_goal=None, use_keys=None, key_rule='sample', key_threshold=None):
        self.model = model.to(device).eval()
        # Emit a ``goal`` action (rl.goal) only for a model with a trained goal head.
        self.use_goal = getattr(model, 'goal_trained', False) if use_goal is None else use_goal
        # Event-based driving (rl.keys) for a model with trained key heads; the key heads are
        # sampled whenever ``drive`` would be (argmax would always "keep").
        self.use_keys = getattr(model, 'keys_trained', False) if use_keys is None else use_keys
        # How key events are chosen: 'sample' (as ``_pick``), 'threshold' (press/release when
        # p(event) = 1 - p(keep) >= the key's threshold, from ``bc key-threshold``), or 'state'
        # (no key heads: the per-step desired held state from the ``drive`` head, whose changes
        # are the presses and releases).
        if key_rule not in ('sample', 'threshold', 'state'):
            raise ValueError(key_rule)
        if key_rule == 'state':
            self.use_keys = False
        if key_rule == 'threshold' and not key_threshold:
            raise ValueError('key_rule threshold needs key thresholds (bc key-threshold --write)')
        self.key_rule = key_rule
        self.key_threshold = dict(key_threshold or {})
        # Fire when p(fire) >= threshold (greedy argmax almost never fires: shots are ~0.3 % of
        # teacher steps and their exact step is close to random).
        self.fire_threshold = fire_threshold
        self.device = torch.device(device)
        self.greedy = greedy
        # Heads sampled even when greedy: argmax over ``drive`` picks "stop" (the teacher's
        # single most common class, ~45 %) nearly always, so greedy tanks stand still.
        self.sample_heads = frozenset(sample_heads)
        if 'drive' in self.sample_heads:
            self.sample_heads |= {'key_w', 'key_a', 'key_s', 'key_d'}
        self.temperature = temperature
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.state = {}

    @classmethod
    def load(cls, path, device='cpu', **kw):
        model = Policy()
        state = torch.load(path, map_location='cpu')
        model.load_state_dict(state['model'])
        kw.setdefault('fire_threshold', state.get('fire_threshold'))
        if kw.get('key_rule') == 'threshold':
            kw.setdefault('key_threshold', state.get('key_threshold'))
        return cls(model, device, **kw)

    def reset(self):
        self.state = {}

    def _pick(self, logits, head=None):
        if self.greedy and head not in self.sample_heads:
            return logits.argmax(-1)
        probs = (logits.float() / self.temperature).softmax(-1).cpu()
        return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=self.generator).view(probs.shape[:-1]).to(logits.device)

    @staticmethod
    def _threshold_event(logits, threshold):
        """(B, T, 3) masked key logits -> the possible event where p(event) >= threshold, else keep."""
        from .keys import KEEP
        p = logits.float().softmax(-1)
        event = p.clone()
        event[..., KEEP] = -1.
        choice = event.argmax(-1)
        return torch.where(1 - p[..., KEEP] >= threshold, choice, torch.full_like(choice, KEEP))

    @torch.no_grad()
    def __call__(self, step, observations):
        seats = sorted(observations)
        if not seats:
            return {}
        x = batch_observations([observations[s] for s in seats], self.device)
        h = torch.cat([self.state.get(s, torch.zeros(1, 1, 512, device=self.device)) for s in seats], 1)
        feats, tokens, shade_map, h_next = self.model.core(x, h)
        mask = x['enemy_mask']
        out = self.model.heads(feats, tokens, shade_map, mask)
        target = self._pick(out['target'], 'target')
        out = self.model.heads(feats, tokens, shade_map, mask, target=target)
        cell = self._pick(out['cell'], 'cell')
        out = self.model.heads(feats, tokens, shade_map, mask, target=target, cell=cell)
        actions = {}
        picks = {k: self._pick(out[k], k) for k in ('drive', 'sub', 'lead', 'look', 'fire', 'shell', 'consumable')}
        if self.use_keys:
            for k, logits in self.model.key_logits(feats, x.get('keys_held')).items():
                if self.key_rule == 'threshold':
                    picks[k] = self._threshold_event(logits, self.key_threshold[k])
                else:
                    picks[k] = self._pick(logits, k)
            picks.pop('drive')
        if self.use_goal:
            picks['goal'] = self._pick(self.model.goal_logits(x['map'], feats), 'goal')
        if self.fire_threshold is not None:
            picks['fire'] = (out['fire'].softmax(-1)[..., 1] >= self.fire_threshold).long()
        for i, seat in enumerate(seats):
            self.state[seat] = h_next[:, i:i + 1]
            a = {k: int(v[i, 0]) for k, v in picks.items()}
            a['target'] = int(target[i, 0])
            a['cell'] = int(cell[i, 0])
            actions[seat] = a
        return actions
