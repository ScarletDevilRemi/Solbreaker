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
=================  ==================  ==========================================

Heads: ``drive``, ``fire``, ``shell``, ``consumable``, ``look`` from the recurrent state;
``target`` scores "no target" plus each enemy token (masked by ``enemy_mask``); ``cell``
is a 12x12 spatial map over the shading features conditioned on the chosen target;
``sub`` and ``lead`` are conditioned on the chosen target and cell. During training the
conditioning uses the label (teacher forcing); when acting it uses the sampled value.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .env import ACTION_SIZES

ACTOR_KEYS = ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map', 'shading', 'enemy_shading')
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
        return self.fuse(features).view(B, T, HIDDEN), tokens[:, 7:].reshape(B, T, 7, D), shade_map.view(B, T, 32, 12, 12)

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

    def forward(self, obs, state=None, *, target=None, cell=None):
        """Logits per head. ``target``/``cell`` (B, T) condition the dependent heads (labels
        when training); if None they are the argmax of their own head."""
        h, enemy_tokens, shade_map, state = self.core(obs, state)
        return self.heads(h, enemy_tokens, shade_map, obs['enemy_mask'], target=target, cell=cell), state


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
