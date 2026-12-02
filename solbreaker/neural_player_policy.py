"""Offline imitation of Blitz player-view UI input from timestamp-aligned RGB/HUD clips.

Each sequence is one seat in one unbroken recording. The cursor output uses
normalized screen coordinates, and target classes refer only to the supplied
visible HUD markers in the current frame. This module has no game actuator.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .neural_ppo import _pack, _unpack, resolve_device

MEMORY = 96
SLOTS = 7
CLASSES = {'target': 8, 'drive': 3, 'turn': 3, 'fire': 2}
HEADS = ('aim', *CLASSES)


def _bool_field(segment, name, section, shape):
    if name not in segment:
        return np.zeros(shape, dtype=bool)
    a = np.asarray(segment[name][section])
    if a.shape != shape or not np.isin(a, (0, 1)).all():
        raise ValueError(f'Invalid {name} mask in player-view clip')
    return a.astype(bool, copy=False)


class PlayerViewPolicy(nn.Module):
    """One shared RGB encoder and an independent recurrent memory per clip/seat."""

    def __init__(self, seed=0, device='cpu'):
        super().__init__()
        self._supervised = set()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.image = nn.Sequential(
                nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(),
                nn.Conv2d(16, 24, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(24, 32, 3, 2, 1), nn.ReLU())
            self.screen = nn.Sequential(nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
                                        nn.Linear(32 * 3 * 4, 96), nn.ReLU())
            self.marker = nn.Sequential(nn.Linear(32 + 2, 32), nn.ReLU())
            self.memory = nn.GRUCell(96 + 32 + 3, MEMORY)
            self.cursor = nn.Linear(MEMORY, 2)
            self.controls = nn.ModuleDict({k: nn.Linear(MEMORY, n) for k, n in CLASSES.items() if k != 'target'})
            self.query = nn.Linear(MEMORY, 32)
            self.no_selection = nn.Linear(MEMORY, 1)
            # The adapter takes this crop before shrinking the full viewport. Keeping the
            # first layer at native crop resolution preserves fine displayed HUD features.
            self.fovea = nn.Sequential(
                nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(12, 16, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, 2, 1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                nn.Linear(16 * 3 * 3, 96, bias=False))
        self.to(resolve_device(device))

    @property
    def device(self):
        return self.cursor.weight.device

    @property
    def supervised_heads(self):
        """Heads exposed to at least one measured label during fit, independent of source quality."""
        return tuple(k for k in HEADS if k in self._supervised)

    def _forward(self, segment, section, state):
        rgb = np.asarray(segment['rgb'][section])
        n = len(rgb)
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or min(rgb.shape[1:3]) < 1 or rgb.dtype != np.uint8 or not n:
            raise ValueError('Player-view RGB must be nonempty uint8 [frames,height,width,3]')
        visible = _bool_field(segment, 'opponent_visible', section, (n, SLOTS))
        known = (_bool_field(segment, 'opponents_valid', section, (n,)) if 'opponents_valid' in segment
                 else np.full(n, 'opponent_visible' in segment))
        if np.any(visible & ~known[:, None]):
            raise ValueError('Visible HUD markers require an observed HUD marker list')
        xy = (np.asarray(segment['opponent_xy'][section], dtype=np.float32) if 'opponent_xy' in segment
              else np.zeros((n, SLOTS, 2), np.float32))
        if xy.shape != (n, SLOTS, 2) or (visible.any() and 'opponent_xy' not in segment):
            raise ValueError('Each visible HUD marker needs a normalized screen position')
        if not np.isfinite(xy[visible]).all() or ((xy[visible] < 0) | (xy[visible] > 1)).any():
            raise ValueError('Visible HUD marker lies outside the normalized game viewport')
        sniper_known = _bool_field(segment, 'sniper_valid', section, (n,))
        zoomed = _bool_field(segment, 'sniper_view', section, (n,)) & sniper_known
        if sniper_known.any() and 'sniper_view' not in segment:
            raise ValueError('Missing observed sniper HUD state')
        # Resize byte frames on CPU before transfer to limit accelerator memory at full capture resolution.
        image = torch.from_numpy(np.array(rgb, copy=True)).permute(0, 3, 1, 2)
        image = F.interpolate(image, size=(72, 128), mode='bilinear', align_corners=False)
        feature = self.image(image.to(self.device, torch.float32).div_(255.))
        xy = torch.as_tensor(np.where(visible[..., None], xy, 0.), device=self.device)
        mask = torch.as_tensor(visible, device=self.device)
        index = (xy * xy.new_tensor([feature.shape[3] - 1, feature.shape[2] - 1])).round().long()
        row_index = torch.arange(n, device=self.device)[:, None]
        patches = feature.permute(0, 2, 3, 1)[row_index, index[..., 1], index[..., 0]]
        tokens = self.marker(torch.cat((xy, patches), -1))
        context = (tokens * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        flags = torch.as_tensor(np.stack((known, sniper_known, zoomed), -1), device=self.device)
        screen = self.screen(feature)
        if 'fovea_rgb' in segment:
            crop = np.asarray(segment['fovea_rgb'][section])
            if crop.shape != (n, 72, 72, 3) or crop.dtype != np.uint8:
                raise ValueError('Center HUD crop must be uint8 [frames,72,72,3]')
            pixels = torch.from_numpy(np.array(crop, copy=True)).permute(0, 3, 1, 2)
            screen = screen + self.fovea(pixels.to(self.device, torch.float32).div_(255.) - .5)
        inputs = torch.cat((screen, context, flags), -1)
        hs = []
        for frame in inputs.unbind():
            state = self.memory(frame, state)
            hs.append(state)
        features = torch.stack(hs)
        scores = (self.query(features).unsqueeze(1) * tokens).sum(-1) / math.sqrt(tokens.shape[-1])
        target = torch.cat((self.no_selection(features), scores.masked_fill(~mask, -1e9)), -1)
        outputs = {k: head(features) for k, head in self.controls.items()}
        return dict(outputs, aim=self.cursor(features).sigmoid(), target=target), state, mask

    @torch.inference_mode()
    def predict(self, segment, memory=None, *, window=16):
        """Return suggested game controls for a contiguous clip and its final GRU state."""
        n = _length(segment, window)
        state = None
        if memory is not None:
            a = np.asarray(memory, dtype=np.float32)
            if a.shape != (MEMORY,) or not np.isfinite(a).all():
                raise ValueError('Invalid player-view seat memory')
            state = torch.as_tensor(a, device=self.device)
        parts = {k: [] for k in HEADS}
        for start in range(0, n, window):
            out, state, _ = self._forward(segment, slice(start, start + window), state)
            for k in HEADS:
                parts[k].append((out[k] if k == 'aim' else out[k].argmax(-1)).cpu().numpy())
        result = {k: np.concatenate(rows) for k, rows in parts.items()}
        result['aim_xy'] = result.pop('aim')
        return result, state.cpu().numpy().copy()

    def save(self, path):
        """Atomically store validated-size numeric arrays, including a format identifier."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        trained = np.array([k in self._supervised for k in HEADS], np.uint8)
        data = _pack(dict(arrays, player_view_schema=np.array([2], np.int32), supervised_heads=trained))
        temp = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                f.write(data)
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, device='cpu'):
        model = cls()
        p = Path(path)
        if p.stat().st_size > 8 << 20:
            raise ValueError('Player-view checkpoint exceeds its size limit')
        specs = {k: (tuple(v.shape), np.dtype('float32')) for k, v in model.state_dict().items()}
        specs.update(player_view_schema=((1,), np.dtype('int32')),
                     supervised_heads=((len(HEADS),), np.dtype('uint8')))
        blob = p.read_bytes()
        try:
            data = _unpack(blob, specs)
            version = 2
        except ValueError:
            # The initial RGB-only format has the same actor except for the optional crop branch.
            data = _unpack(blob, {k: v for k, v in specs.items() if not k.startswith('fovea.')})
            version = 1
        if data.pop('player_view_schema').item() != version:
            raise ValueError('Unsupported player-view checkpoint schema')
        trained = data.pop('supervised_heads')
        if np.any(trained > 1):
            raise ValueError('Invalid player-view supervision mask')
        model._supervised.update(k for k, yes in zip(HEADS, trained) if yes)
        if version == 1:
            # Preserve all old predictions, even when the new adapter supplies a crop.
            with torch.no_grad():
                model.fovea[-1].weight.zero_()
        state = model.state_dict()
        state.update({k: torch.from_numpy(v) for k, v in data.items()})
        model.load_state_dict(state)
        return model.to(resolve_device(device))


def _length(segment, window):
    if not isinstance(window, int) or isinstance(window, bool) or not 1 <= window <= 256:
        raise ValueError('Player-view recurrent window must be from 1 to 256 frames')
    n = len(segment['rgb'])
    if not n:
        raise ValueError('Empty player-view clip')
    return n


def _pass(policy, segments, window, optimizer=None):
    counts = dict.fromkeys(HEADS, 0)
    errors = dict.fromkeys(HEADS, 0.)
    losses = dict.fromkeys(HEADS, 0.)
    frames = clips = updates = fovea_frames = 0
    for segment in segments:
        clips += 1
        n = _length(segment, window)
        frames += n
        if 'fovea_rgb' in segment:
            fovea_frames += n
        state = None
        for start in range(0, n, window):
            section = slice(start, min(n, start + window))
            length = section.stop - section.start
            out, state, visible = policy._forward(segment, section, state)
            state = state.detach()
            objectives = {}
            for k in HEADS:
                valid = _bool_field(segment, k + '_valid', section, (length,))
                if not valid.any():
                    continue
                label = 'aim_xy' if k == 'aim' else k
                if label not in segment:
                    raise ValueError(f'Missing observed {label} labels')
                raw = np.asarray(segment[label][section])
                if raw.shape != ((length, 2) if k == 'aim' else (length,)):
                    raise ValueError(f'Invalid {label} shape')
                raw = raw[valid]
                ix = torch.as_tensor(valid, device=policy.device)
                pred = out[k][ix]
                if k == 'aim':
                    if not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
                        raise ValueError('Observed cursor position outside the normalized game viewport')
                    truth = torch.as_tensor(raw, dtype=torch.float32, device=policy.device)
                    loss = F.mse_loss(pred, truth)
                    error = torch.linalg.vector_norm(pred.detach() - truth, dim=-1).sum()
                else:
                    if raw.dtype.kind not in 'iub' or ((raw < 0) | (raw >= CLASSES[k])).any():
                        raise ValueError(f'Invalid {label} control class')
                    truth = torch.as_tensor(raw, dtype=torch.long, device=policy.device)
                    if k == 'target':
                        legal = torch.cat((torch.ones_like(visible[:, :1]), visible), 1)
                        if not legal[ix].gather(1, truth[:, None]).all():
                            raise ValueError('Selected target must be a visible game HUD marker')
                    loss = F.cross_entropy(pred, truth)
                    error = (pred.detach().argmax(-1) != truth).sum()
                cnt = len(raw)
                counts[k] += cnt
                errors[k] += float(error.item())
                losses[k] += float(loss.detach().item()) * cnt
                objectives[k] = loss
            if optimizer is not None and objectives:
                optimizer.zero_grad(set_to_none=True)
                torch.stack(list(objectives.values())).mean().backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                policy._supervised.update(objectives)
                updates += 1
    metrics = {}
    for k, count in counts.items():
        quality = None if not count else (errors[k] / count if k == 'aim' else 1 - errors[k] / count)
        measure = 'mean_normalized_screen_distance' if k == 'aim' else 'accuracy'
        metrics[k] = {'count': count, measure: quality, 'loss': losses[k] / count if count else None}
    return dict(segments=clips, frames=frames, fovea_frames=fovea_frames, updates=updates, heads=metrics)


@torch.inference_mode()
def evaluate(policy, segments, *, window=16):
    """Report each head's coverage and error using only explicitly observed labels."""
    return _pass(policy, segments, window)


def benchmark_inference(policy, segment, *, repeats=5, window=16):
    """Time synchronized inference on one decoded clip, with a matched full-view-only comparison."""
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError('Choose between 1 and 100 inference timing repetitions')
    frames = _length(segment, window)
    views = {'full_view': {k: v for k, v in segment.items() if k != 'fovea_rgb'}}
    if 'fovea_rgb' in segment:
        views['full_view_and_center_crop'] = segment
    timings = {}
    for name, data in views.items():
        policy.predict(data, window=window)
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            # predict returns CPU arrays, including the final state, synchronizing accelerator work.
            policy.predict(data, window=window)
            elapsed.append(time.perf_counter() - start)
        median = float(np.median(elapsed))
        timings[name] = dict(median_seconds=median, milliseconds_per_frame=median * 1000 / frames)
    return dict(frames=frames, repetitions=repeats, window=window, device=policy.device.type,
                parameters=sum(p.numel() for p in policy.parameters()), timings=timings)


def fit(policy, segments, *, epochs=1, learning_rate=.001, window=16):
    """Fit contiguous sequences; supply a re-iterable or a factory for several epochs."""
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError('Epoch count must be a positive integer')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if not callable(segments) and epochs > 1 and iter(segments) is segments:
        raise ValueError('Use a fresh segment iterator per training epoch')
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate, foreach=False)
    history = []
    for _ in range(epochs):
        result = _pass(policy, segments() if callable(segments) else segments, window, optimizer)
        if not result['updates']:
            raise ValueError('Training requires at least one explicitly labeled game UI action')
        history.append(result)
    return history
