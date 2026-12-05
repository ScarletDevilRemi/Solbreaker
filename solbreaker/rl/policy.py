"""Actor network: entity transformer + CNN rasters + 512-unit GRU, factorized action heads.

Inputs are exactly the actor observation fields (``ACTOR_KEYS``); ``forward`` rejects any
other key, so privileged simulator state (``BlitzEnv.privileged_state``) cannot reach the
actor. Shapes (batch B, time T):

=================  ==================  ==========================================
``own``            (B, T, 52)          own tank
``allies``         (B, T, 6, 30)       ally entities
``enemies``        (B, T, 7, 43)       enemy entities (client knowledge only)
``enemy_mask``     (B, T, 7) bool      enemy targetable now (visible and alive)
``local_terrain``  (B, T, 5, 32, 32)   egocentric terrain
``map``            (B, T, 10, 32, 32)  whole-map raster
``shading``        (B, T, 48, 48) int  fine shading classes of the current target (255 = none)
``enemy_shading``  (B, T, 7, 12, 12)   coarse shading per enemy slot (255 = none)
``keys_held``      (B, T, 4)           optional: own held W, A, S, D (``rl.keys``)
``mode``           (B, T, 1)           optional: game mode, 0 Encounter (the simulator), 1 Supremacy
=================  ==================  ==========================================

``mode`` enters through a zero-initialised projection without bias, so a missing ``mode`` is the
same as Encounter and older checkpoints act as before. ``aim`` (``AIM_CLASSES`` logits, 16 yaw x
16 range bins of the aim point in the own-hull frame) is an auxiliary head trained on replay
demonstrations (``replay_view.ReplayActions``); acting does not use it.

Key heads ``key_w``, ``key_a``, ``key_s``, ``key_d`` (3 logits each: keep, press, release; ``rl.keys``)
replace ``drive`` for event-based driving. With ``keys_held`` the impossible event of each key is
masked (press for a held key, release for a free one). ``keys_held`` enters through a
zero-initialised projection, so older checkpoints (which lack these parameters) load and act
exactly as before; ``keys_trained`` (saved with the weights) is set once a key loss was applied.

Heads: ``drive``, ``fire``, ``shell``, ``consumable``, ``look`` from the recurrent state;
``target`` scores "no target" plus each enemy token (masked by ``enemy_mask``); ``cell``
is a 12x12 spatial map over the shading features conditioned on the chosen target;
``sub`` and ``lead`` are conditioned on the chosen target and cell. During training the
conditioning uses the label (teacher forcing); when acting it uses the sampled value.

``goal`` (``rl.goal``, 1026 logits) scores every pixel of the 32x32 whole-map raster as a
drive-to cell (a convolution over the map layers plus own-relative and absolute
coordinates, modulated by the recurrent state), then "hold" and "free drive". It is
computed by ``goal_logits`` and returned by ``forward``. ``goal_trained`` (saved with the
weights) is set once training has applied a goal loss; checkpoints saved before the goal
head existed load with it freshly initialised and untrained.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .env import ACTION_SIZES
from .goal import GOAL_CELLS, GOAL_SIZE
from .keys import KEY_EVENTS, KEY_HEADS, PRESS, RELEASE

ACTOR_KEYS = ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map', 'shading', 'enemy_shading',
              'keys_held', 'mode')
AIM_CLASSES = 16 * 16
SHADING_CLASSES = 5
NONE = 255
D = 128
HIDDEN = 512


def one_hot_classes(classes, n=SHADING_CLASSES):
    """(..., H, W) uint8 classes with 255 = none -> (..., n+1, H, W) float (last channel = valid)."""
    classes = classes.long()
    valid = classes != NONE
    out = F.one_hot(torch.where(valid, classes, torch.zeros_like(classes)), n).movedim(-1, -3).float()
    out = out * valid.unsqueeze(-3)
    return torch.cat([out, valid.unsqueeze(-3).float()], dim=-3)


def _conv(cin, widths, last_stride=2):
    layers, c = [], cin
    for i, w in enumerate(widths):
        layers += [nn.Conv2d(c, w, 3, stride=2 if i < len(widths) - 1 or last_stride == 2 else 1, padding=1), nn.GELU()]
        c = w
    return nn.Sequential(*layers)


class Policy(nn.Module):
    def __init__(self, own=52, ally=30, enemy=43, layers=2):
        super().__init__()
        self.own_in = nn.Linear(own, D)
        self.ally_in = nn.Linear(ally, D)
        self.enemy_in = nn.Linear(enemy, D)
        self.slot = nn.Parameter(torch.zeros(1 + 6 + 7, D))
        self.enemy_shade = nn.Sequential(_conv(SHADING_CLASSES + 1, (16, 32)), nn.Flatten(), nn.Linear(32 * 3 * 3, D))
        block = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0., batch_first=True, norm_first=True)
        self.entities = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.local = nn.Sequential(_conv(5, (16, 32, 32)), nn.Flatten(), nn.Linear(32 * 4 * 4, D))
        self.map = nn.Sequential(_conv(10, (16, 32, 32)), nn.Flatten(), nn.Linear(32 * 4 * 4, D))
        # Fine shading 48x48 -> 12x12 feature map (stride 4), kept spatial for the cell head.
        self.shade = nn.Sequential(nn.Conv2d(SHADING_CLASSES + 1, 32, 3, 2, 1), nn.GELU(),
                                   nn.Conv2d(32, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.GELU())
        self.shade_pool = nn.Linear(32, D)
        self.fuse = nn.Sequential(nn.Linear(5 * D, HIDDEN), nn.GELU())
        self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.core_mlp = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.simple = nn.ModuleDict({k: nn.Linear(HIDDEN, ACTION_SIZES[k])
                                     for k in ('drive', 'fire', 'shell', 'consumable', 'look')})
        self.no_target = nn.Linear(HIDDEN, 1)
        self.target_query = nn.Linear(HIDDEN, D)
        self.target_ctx = nn.Linear(HIDDEN + D, 32)
        self.cell = nn.Conv2d(32 + 32, 1, 1)
        # Learned prior over aim cells: the shading features alone carry no absolute position
        # (and are all equal when no target is shaded yet).
        self.cell_prior = nn.Parameter(torch.zeros(144))
        self.cell_embed = nn.Embedding(ACTION_SIZES['cell'], 32)
        self.sub = nn.Sequential(nn.Linear(HIDDEN + D + 32 + 32, 128), nn.GELU(), nn.Linear(128, ACTION_SIZES['sub']))
        self.lead = nn.Sequential(nn.Linear(HIDDEN + D, 128), nn.GELU(), nn.Linear(128, ACTION_SIZES['lead']))
        # Goal head: map layers + 4 coordinate channels -> 32x32 cell scores; hold / free drive.
        self.goal_map = nn.Sequential(nn.Conv2d(10 + 4, 32, 3, 1, 1), nn.GELU(),
                                      nn.Conv2d(32, 32, 3, 1, 2, dilation=2), nn.GELU(),
                                      nn.Conv2d(32, 32, 3, 1, 4, dilation=4), nn.GELU())
        self.goal_ctx = nn.Linear(HIDDEN, 32)
        self.goal_cell = nn.Sequential(nn.Conv2d(64, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.goal_special = nn.Linear(HIDDEN, GOAL_SIZE - GOAL_CELLS * GOAL_CELLS)
        # Set by training once the goal head has had a loss; saved with the weights.
        self.register_buffer('goal_head_trained', torch.zeros((), dtype=torch.bool))
        # Event-based driving (rl.keys): held-key input and per-key keep/press/release heads.
        self.keys_in = nn.Linear(4, HIDDEN)
        nn.init.zeros_(self.keys_in.weight)
        nn.init.zeros_(self.keys_in.bias)
        self.keys_head = nn.Linear(HIDDEN, len(KEY_HEADS) * KEY_EVENTS)
        with torch.no_grad():                     # "keep" is the default: ~12 % events per key at first
            self.keys_head.bias.view(len(KEY_HEADS), KEY_EVENTS)[:, 0] = 2.
        self.register_buffer('keys_head_trained', torch.zeros((), dtype=torch.bool))
        # Game-mode input (0 Encounter, 1 Supremacy) and the auxiliary aim-point head.
        self.mode_in = nn.Linear(1, HIDDEN, bias=False)
        nn.init.zeros_(self.mode_in.weight)
        self.aux_aim = nn.Linear(HIDDEN, AIM_CLASSES)

    @property
    def keys_trained(self):
        return bool(self.keys_head_trained)

    @property
    def goal_trained(self):
        return bool(self.goal_head_trained)

    def initial_state(self, batch, device=None):
        return torch.zeros(1, batch, HIDDEN, device=device)

    def encode(self, obs):
        extra = set(obs) - set(ACTOR_KEYS)
        if extra:
            raise KeyError(f'not actor observations: {sorted(extra)}')
        B, T = obs['own'].shape[:2]
        flat = lambda x: x.reshape(B * T, *x.shape[2:])
        own = self.own_in(flat(obs['own'])).unsqueeze(1)
        allies = self.ally_in(flat(obs['allies']))
        enemy_shade = one_hot_classes(flat(obs['enemy_shading']))                  # (BT, 7, 6, 12, 12)
        enemies = self.enemy_in(flat(obs['enemies'])) + self.enemy_shade(enemy_shade.flatten(0, 1)).view(B * T, 7, D)
        tokens = torch.cat([own, allies, enemies], 1) + self.slot
        tokens = self.entities(tokens)
        shade_map = self.shade(one_hot_classes(flat(obs['shading'])))               # (BT, 32, 12, 12)
        features = torch.cat([tokens[:, 0], tokens.mean(1), self.local(flat(obs['local_terrain'])),
                              self.map(flat(obs['map'])), self.shade_pool(shade_map.mean((2, 3)))], -1)
        fused = self.fuse(features)
        if 'keys_held' in obs:
            fused = fused + self.keys_in(flat(obs['keys_held']).float())
        if 'mode' in obs:
            fused = fused + self.mode_in(flat(obs['mode']).float())
        return fused.view(B, T, HIDDEN), tokens[:, 7:].reshape(B, T, 7, D), shade_map.view(B, T, 32, 12, 12)

    def core(self, obs, state=None):
        """Recurrent features: (h, enemy tokens, shading feature map, next state)."""
        x, enemy_tokens, shade_map = self.encode(obs)
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        h, state = self.gru(x, state)
        return self.core_mlp(h), enemy_tokens, shade_map, state

    def heads(self, h, enemy_tokens, shade_map, enemy_mask, *, target=None, cell=None):
        B, T = h.shape[:2]
        out = {k: head(h) for k, head in self.simple.items()}
        scores = torch.einsum('btd,bted->bte', self.target_query(h), enemy_tokens) / D ** .5
        scores = scores.masked_fill(~enemy_mask.bool(), float('-inf'))
        out['target'] = torch.cat([self.no_target(h), scores], -1)
        if target is None:
            target = out['target'].argmax(-1)
        chosen = torch.gather(enemy_tokens, 2, (target.clamp(min=1) - 1)[..., None, None].expand(B, T, 1, D)).squeeze(2)
        chosen = chosen * (target > 0).unsqueeze(-1)
        context = torch.cat([h, chosen], -1)
        ctx = self.target_ctx(context)[..., None, None].expand(B, T, 32, 12, 12)
        cell_logits = self.cell(torch.cat([shade_map, ctx], 2).flatten(0, 1)).view(B, T, 144) + self.cell_prior
        out['cell'] = cell_logits
        if cell is None:
            cell = cell_logits.argmax(-1)
        at_cell = torch.gather(shade_map.flatten(3), 3, cell[..., None, None].expand(B, T, 32, 1)).squeeze(-1)
        out['sub'] = self.sub(torch.cat([context, self.cell_embed(cell), at_cell], -1))
        out['lead'] = self.lead(context)
        return out

    def goal_logits(self, map_raster, h):
        """(B, T, 10, 32, 32) map observation + (B, T, HIDDEN) core features -> (B, T, 1026)."""
        B, T = h.shape[:2]
        m = map_raster.reshape(B * T, *map_raster.shape[2:]).float()
        n = GOAL_CELLS
        axis = torch.linspace(-1., 1., n, device=m.device)
        zz, xx = torch.meshgrid(axis, axis, indexing='ij')
        own = m[:, 1].flatten(1)                                   # own-position channel
        at = own.argmax(-1)
        has = own.amax(-1) > 0
        oi = torch.where(has, axis[at // n], torch.zeros_like(at, dtype=m.dtype))
        oj = torch.where(has, axis[at % n], torch.zeros_like(at, dtype=m.dtype))
        coords = torch.stack([zz.expand(B * T, n, n), xx.expand(B * T, n, n),
                              zz - oi[:, None, None], xx - oj[:, None, None]], 1)
        features = self.goal_map(torch.cat([m, coords], 1))
        ctx = self.goal_ctx(h.reshape(B * T, -1))[..., None, None].expand(-1, -1, n, n)
        cells = self.goal_cell(torch.cat([features, ctx], 1)).view(B, T, n * n)
        return torch.cat([cells, self.goal_special(h)], -1)

    def key_logits(self, h, keys_held=None):
        """(B, T, HIDDEN) core features -> {key head: (B, T, 3)}; with ``keys_held`` (B, T, 4) the
        impossible event per key is masked (-inf)."""
        logits = self.keys_head(h).unflatten(-1, (len(KEY_HEADS), KEY_EVENTS))
        if keys_held is not None:
            held = keys_held.bool()
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[..., PRESS] = held
            mask[..., RELEASE] = ~held
            logits = logits.masked_fill(mask, float('-inf'))
        return {k: logits[..., i, :] for i, k in enumerate(KEY_HEADS)}

    OPTIONAL_PREFIXES = ('goal_', 'keys_', 'mode_', 'aux_')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Older checkpoints have no goal or key heads: load them with those freshly initialised
        (the held-key input is zero-initialised, so behaviour is unchanged)."""
        missing = [k for k in self.state_dict() if k not in state_dict]
        if missing and all(k.startswith(self.OPTIONAL_PREFIXES) for k in missing):
            fresh = {k: v.clone() for k, v in self.state_dict().items() if k in missing}
            for k in missing:
                if k.startswith(('keys_in.', 'mode_in.')):
                    fresh[k].zero_()
                if k.endswith('_trained'):
                    fresh[k].fill_(False)
            result = super().load_state_dict({**state_dict, **fresh}, strict=strict, assign=assign)
            return result
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, obs, state=None, *, target=None, cell=None, goal=None):
        """Logits per head. ``target``/``cell`` (B, T) condition the dependent heads (labels
        when training); if None they are the argmax of their own head. ``goal`` adds the goal
        logits (default: only for a model whose goal head is trained)."""
        h, enemy_tokens, shade_map, state = self.core(obs, state)
        out = self.heads(h, enemy_tokens, shade_map, obs['enemy_mask'], target=target, cell=cell)
        if self.goal_trained if goal is None else goal:
            out['goal'] = self.goal_logits(obs['map'], h)
        out.update(self.key_logits(h, obs.get('keys_held')))
        out['aim'] = self.aux_aim(h)
        return out, state


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
