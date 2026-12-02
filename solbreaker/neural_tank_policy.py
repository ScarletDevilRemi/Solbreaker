"""Recurrent Blitz policy for public seat observations and the game's displayed controls.

Six ally and seven rival marker slots follow the owning seat in the card tensors.
The numeric checkpoint stores both networks and the optional public card schema
digest. No API in this module sends a game input.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .neural_ppo import _pack, _unpack, resolve_device

MEMORY, MODELS, CARD_WIDTH = 192, 762, 24
FAST_HEADS = ('camera_x', 'camera_y', 'drive', 'turn', 'fire', 'zoom', 'ammo', 'supply')
FAST_CLASSES = (9, 9, 3, 3, 2, 2, 4, 4)
FORMAT_VERSION = 1


def _check_shape(x, dimensions, name):
    if tuple(x.shape) != tuple(dimensions):
        raise ValueError(f'Expected {name} shape {tuple(dimensions)}, got {tuple(x.shape)}')


def drop_model_names(ids, drop_clip):
    """Supply one fixed boolean per independent clip/seat, reused at each recurrent step."""
    return torch.where(drop_clip[..., None], -1, ids)


class TankActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.game_hud = False
        self.wide = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.LeakyReLU(.1),
                                  nn.Conv2d(16, 24, 3, 2, 1), nn.LeakyReLU(.1),
                                  nn.Conv2d(24, 32, 3, 2, 1), nn.LeakyReLU(.1))
        self.global_view = nn.Sequential(nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(), nn.Linear(192, 32))
        self.detail = nn.Sequential(nn.Conv2d(3, 12, 3, 1, 1), nn.LeakyReLU(.1),
                                    nn.Conv2d(12, 16, 3, 2, 1), nn.LeakyReLU(.1),
                                    nn.Conv2d(16, 16, 3, 2, 1), nn.LeakyReLU(.1),
                                    nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(64, 24))
        self.model_name = nn.Embedding(MODELS, 8)
        nn.init.zeros_(self.model_name.weight)
        self.card = nn.Sequential(nn.Linear(56, 32), nn.LeakyReLU(.1), nn.Linear(32, 16))
        self.hud = nn.Linear(64, 32)
        self.vehicle = nn.Linear(64, 32)
        self.attend = nn.Linear(MEMORY, 32)
        self.gru = nn.GRUCell(144, MEMORY)
        self.select = nn.Linear(MEMORY, 32)
        self.no_target = nn.Linear(MEMORY, 1)
        self.map_goal = nn.Linear(MEMORY, 65)
        self.controls = nn.Linear(226, sum(FAST_CLASSES))

    def encode_context(self, wide_summary, detail_summary, hud, vehicle_local_features, public,
                       visible, hidden, model_ids, static, known):
        """Advance each seat's GRU. None means a missing visual embedding and runs no CNN.

        The caller supplies acquisition/validity bits in HUD slots 24..27 (wide,
        reticle crop, focus crop, local marker images). Other HUD fields use the
        acquisition schema. 'visible' means currently observed, including allies.
        """
        n = len(hud)
        _check_shape(hud, (n, 48), 'HUD')
        _check_shape(public, (n, 13, 16), 'public marker fields')
        _check_shape(visible, (n, 13), 'marker mask')
        _check_shape(hidden, (n, MEMORY), 'seat memory')
        _check_shape(model_ids, (n, 14), 'model IDs')
        _check_shape(static, (n, 14, CARD_WIDTH), 'vehicle cards')
        _check_shape(known, static.shape, 'vehicle card field masks')
        # V1 HUD slots 0..11 are observed values, 12..23 declare which were
        # measured and 24..27 declare image acquisition. V2 opts into the
        # owner HUD in slots 28..47. Replay-only rows carry a zero availability bit.
        available = hud[:, 12:28] > .5
        game = torch.zeros_like(hud[:, 28:])
        if self.game_hud:
            game = torch.where(hud[:, 28:29] > .5, hud[:, 28:], 0.)
        hud = torch.cat((torch.where(available[:, :12], hud[:, :12], 0.),
                         available.to(hud.dtype), game), dim=1)
        visible = visible.bool()
        present = torch.cat((torch.ones_like(visible[:, :1]), visible), dim=1)
        known = known.bool() & present[..., None]
        named = present & (model_ids != -1)
        names = self.model_name(torch.where(named, model_ids, 0)) * named[..., None]
        cards = self.card(torch.cat((names, torch.where(known, static, 0.), known.to(hud.dtype)), dim=-1))
        local = hud.new_zeros(n, 13, 32) if vehicle_local_features is None else vehicle_local_features
        _check_shape(local, (n, 13, 32), 'local marker features')
        local = torch.where(visible[..., None] & (hud[:, 27, None, None] > .5), local, 0.)
        fields = torch.where(visible[..., None], public, 0.)
        tokens = self.vehicle(torch.cat((local, fields, cards[:, 1:]), dim=-1)).tanh()
        tokens = torch.where(visible[..., None], tokens, 0.)
        scores = (self.attend(hidden)[:, None] * tokens).sum(dim=-1) / math.sqrt(32)
        weights = scores.masked_fill(~visible, -1e9).softmax(-1) * visible
        context = (weights[..., None] * tokens).sum(dim=1)
        wide = hud.new_zeros(n, 32) if wide_summary is None else wide_summary
        detail = hud.new_zeros(n, 48) if detail_summary is None else detail_summary
        _check_shape(wide, (n, 32), 'wide image features')
        _check_shape(detail, (n, 48), 'crop features')
        wide = torch.where(hud[:, 24:25] > .5, wide, 0.)
        detail = torch.where(hud[:, 25:27, None] > .5, detail.reshape(n, 2, 24), 0.).reshape(n, 48)
        own = self.hud(torch.cat((hud, cards[:, 0]), dim=-1)).tanh()
        return self.gru(torch.cat((wide, detail, own, context), dim=-1), hidden), tokens

    def action_logits(self, hidden, tokens, visible, *, slow_target=None, slow_goal=None):
        """Condition the fast heads on actual retained/sampled intentions, or choose them greedily."""
        n = len(hidden)
        visible = visible.bool()
        rivals = tokens[:, 6:]
        scores = (self.select(hidden)[:, None] * rivals).sum(dim=-1) / math.sqrt(32)
        target = torch.cat((self.no_target(hidden), scores.masked_fill(~visible[:, 6:], -1e9)), dim=1)
        goal = self.map_goal(hidden)
        target_id = target.argmax(1) if slow_target is None else slow_target
        goal_id = goal.argmax(1) if slow_goal is None else slow_goal
        _check_shape(target_id, (n,), 'retained target')
        _check_shape(goal_id, (n,), 'retained minimap goal')
        if slow_target is not None and ((target_id < 0) | (target_id > 7)).any():
            raise ValueError('Invalid retained HUD target')
        if slow_goal is not None and ((goal_id < 0) | (goal_id > 64)).any():
            raise ValueError('Invalid retained minimap goal')
        rows = torch.arange(n, device=hidden.device)
        slot = (target_id - 1).clamp(min=0)
        active = (target_id != 0) & visible[rows, 6 + slot]
        selected = torch.where(active[:, None], rivals[rows, slot], 0.)
        coords = torch.stack(((goal_id % 8 + .5) / 8, (goal_id // 8 + .5) / 8), dim=1).to(hidden.dtype)
        coords = torch.where((goal_id == 64)[:, None], -1., coords)
        fast = self.controls(torch.cat((hidden, selected, coords), dim=1))
        return target, goal, fast.split(FAST_CLASSES, dim=-1)

    def forward(self, view, crops, hud, xy, public, visible, hidden, model_ids, static, known,
                *, slow_target=None, slow_goal=None):
        """Images are normalized RGB float32; visible marker coordinates use [-1,1], top-left origin."""
        n = len(hud)
        _check_shape(view, (n, 3, 108, 192), 'wide camera')
        _check_shape(crops, (n, 2, 3, 72, 72), 'two detail crops')
        _check_shape(xy, (n, 13, 2), 'screen marker coordinates')
        wide = self.wide(torch.where(hud[:, 24, None, None, None] > .5, view, 0.))
        xy = torch.where(visible.bool()[..., None] & (hud[:, 27, None, None] > .5), xy, 0.)
        local = F.grid_sample(wide, xy.unsqueeze(2), align_corners=False).squeeze(-1).transpose(1, 2)
        crops = torch.where(hud[:, 25:27, None, None, None] > .5, crops, 0.)
        detail = self.detail(crops.reshape(n * 2, 3, 72, 72)).reshape(n, 48)
        h, tokens = self.encode_context(self.global_view(wide), detail, hud, local, public, visible,
                                        hidden, model_ids, static, known)
        return (h, *self.action_logits(h, tokens, visible, slow_target=slow_target, slow_goal=slow_goal))


class TankCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.seat = nn.Linear(MEMORY, 96)
        self.value = nn.Sequential(nn.Linear(193, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, history, alive):
        _check_shape(history, (len(history), 7, MEMORY), 'team pre-action histories')
        _check_shape(alive, history.shape[:2], 'team alive mask')
        alive = alive.bool()
        z = self.seat(torch.where(alive[..., None], history.detach(), 0.)).tanh()
        count = alive.sum(dim=1, keepdim=True)
        mean = (z * alive[..., None]).sum(dim=1) / count.clamp(min=1)
        largest = z.masked_fill(~alive[..., None], -1e9).amax(1)
        return self.value(torch.cat((mean, torch.where(count > 0, largest, 0.), count / 7), dim=1)).squeeze(-1)


class TankPolicy(nn.Module):
    def __init__(self, seed=0, device='cpu', card_schema_sha256=None):
        super().__init__()
        if card_schema_sha256 is not None and not re.fullmatch('[0-9a-f]{64}', card_schema_sha256):
            raise ValueError('Expected a SHA-256 digest for the public vehicle-card encoding')
        self.card_schema_sha256 = card_schema_sha256
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.actor = TankActor()
            self.critic = TankCritic()
        self.to(resolve_device(device))

    @property
    def device(self):
        return self.actor.hud.weight.device

    def enable_game_hud(self):
        """Use the v2 native observation fields with an existing set of actor weights."""
        self.actor.game_hud = True

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        digest = bytes.fromhex(self.card_schema_sha256) if self.card_schema_sha256 else bytes(32)
        blob = _pack(dict(arrays, tank_policy_schema=np.array([2 if self.actor.game_hud else FORMAT_VERSION], np.int32),
                          card_schema_known=np.array([self.card_schema_sha256 is not None], np.uint8),
                          card_digest=np.frombuffer(digest, np.uint8)))
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            temp.write_bytes(blob)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, device='cpu', expected_card_schema_sha256=None):
        path = Path(path)
        with path.open('rb') as f:
            blob = f.read((8 << 20) + 1)
        model = cls()
        specs = {k: (tuple(v.shape), np.dtype('float32')) for k, v in model.state_dict().items()}
        aux = dict(tank_policy_schema=((1,), np.dtype('int32')), card_schema_known=((1,), np.dtype('uint8')),
                   card_digest=((32,), np.dtype('uint8')))
        arrays = _unpack(blob, dict(specs, **aux))
        version, available = arrays.pop('tank_policy_schema').item(), arrays.pop('card_schema_known').item()
        digest = arrays.pop('card_digest').tobytes()
        if version not in (FORMAT_VERSION, 2) or available not in (0, 1) or (not available and any(digest)):
            raise ValueError('Invalid tank policy checkpoint schema')
        if version == 2:
            model.enable_game_hud()
        model.card_schema_sha256 = digest.hex() if available else None
        if expected_card_schema_sha256 is not None and expected_card_schema_sha256 != model.card_schema_sha256:
            raise ValueError('Vehicle-card encoding differs from the checkpoint')
        model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()})
        return model.to(resolve_device(device))
