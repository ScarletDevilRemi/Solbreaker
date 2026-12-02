"""Pretrain the Blitz player-view image encoder on annotated examples of a displayed color effect.

Points are integer (x, y) coordinates in the original upright image, measured from
its upper left. True/false label the presence/absence of the displayed interior
shading. Null leaves a point unlabelled. Only supplied points are scored.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .neural_player_policy import PlayerViewPolicy
from .neural_player_view import _bytes, _fields, original_rgb
from .neural_tank_policy import TankPolicy


@dataclass
class DisplayExamples:
    patches: np.ndarray
    labels: np.ndarray
    unknown: int
    source: dict


def read_examples(manifest):
    """Decode and bind the inputs once, retaining only labelled local RGB patches."""
    from PIL import Image

    path = Path(manifest).resolve(strict=True)
    raw = _bytes(path, 4 << 20)
    doc = json.loads(raw)
    _fields(doc, ('frames', 'format'), ('frames', 'format'))
    if doc['format'] != 'solbreaker-display-shading-v1' or not isinstance(doc['frames'], list):
        raise ValueError('Expected a Blitz display-shading v1 frame manifest')
    if not 1 <= len(doc['frames']) <= 2048:
        raise ValueError('Choose between 1 and 2048 annotated frames')
    patches, labels = [], []
    unknown = 0
    recording_ids, digests, timestamps = set(), set(), set()
    for frame in doc['frames']:
        required = ('recording_id', 'time_ms', 'image', 'sha256', 'sniper_view', 'points')
        _fields(frame, required, required)
        group, stamp = frame['recording_id'], frame['time_ms']
        if any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v) for v in (group, frame['sha256'])):
            raise ValueError('Expected original recording and frame SHA-256 digests')
        if (type(stamp) is not int or not 0 <= stamp < 2**63 or (group, stamp) in timestamps
                or frame['sha256'] in digests or frame['sniper_view'] is not True):
            raise ValueError('Require unique original sniper HUD frames and presentation timestamps')
        points = frame['points']
        if not isinstance(points, list) or not points or len(labels) + unknown + len(points) > 16_384:
            raise ValueError('Provide annotated points, up to 16384 per manifest')
        with original_rgb(path.parent, frame) as image:
            pixels = np.asarray(image)
        height, width = pixels.shape[:2]
        locations = set()
        for point in points:
            _fields(point, ('x', 'y', 'present'), ('x', 'y', 'present'))
            x, y, present = point['x'], point['y'], point['present']
            if (type(x) is not int or type(y) is not int or not 0 <= x < width or not 0 <= y < height
                    or (x, y) in locations or (present is not None and type(present) is not bool)):
                raise ValueError('Expected unique in-frame pixel coordinates and a boolean or null display label')
            locations.add((x, y))
            if present is None:
                unknown += 1
                continue
            # Around each marked pixel, use the foveal encoder's approximate 2:1 scale.
            # The center sample stays aligned; edges repeat the nearest displayed pixel.
            ys = np.clip(np.arange(y - 16, y + 17), 0, height - 1)
            xs = np.clip(np.arange(x - 16, x + 17), 0, width - 1)
            patch = Image.fromarray(pixels[np.ix_(ys, xs)]).resize((17, 17), Image.Resampling.BILINEAR)
            patches.append(np.asarray(patch))
            labels.append(present)
        recording_ids.add(group)
        digests.add(frame['sha256'])
        timestamps.add((group, stamp))
    source = dict(manifest_sha256=sha256(raw).hexdigest(), recording_ids=sorted(recording_ids),
                  frame_sha256=sorted(digests), frames=len(digests))
    return DisplayExamples(np.asarray(patches, dtype=np.uint8).reshape(-1, 17, 17, 3),
                           np.asarray(labels, dtype=np.bool_), unknown, source)


def _encoder(policy):
    # Use the same RGB range and exact convolutional layers as the deployed actor.
    if isinstance(policy, TankPolicy):
        return policy.actor.detail[:-3], 0.
    return policy.fovea[:-3], .5


def _logits(features, head, patches, rgb_mean):
    x = torch.as_tensor(patches, device=head.weight.device).permute(0, 3, 1, 2).float().div_(255.) - rgb_mean
    spatial = features(x)
    return head(spatial[:, :, spatial.shape[2] // 2, spatial.shape[3] // 2]).flatten()


@torch.inference_mode()
def _score(features, head, examples, rgb_mean):
    labels = examples.labels
    probs = np.empty(len(labels), np.float32)
    total_loss = 0.
    for start in range(0, len(labels), 256):
        idx = slice(start, start + 256)
        logits = _logits(features, head, examples.patches[idx], rgb_mean)
        truth = torch.as_tensor(labels[idx], device=head.weight.device, dtype=torch.float32)
        total_loss += F.binary_cross_entropy_with_logits(logits, truth, reduction='sum').item()
        probs[idx] = logits.sigmoid().cpu().numpy()
    prediction = probs >= .5
    per_class = {}
    for name, value in [('displayed', True), ('plain', False)]:
        chosen = labels == value
        per_class[name] = dict(count=int(chosen.sum()), correct=int((prediction[chosen] == value).sum()),
                               recall=float((prediction[chosen] == value).mean()) if chosen.any() else None)
    return dict(labelled=len(labels), unknown=examples.unknown, per_class=per_class,
                accuracy=float((labels == prediction).mean()) if len(labels) else None,
                binary_cross_entropy=total_loss / len(labels) if len(labels) else None)


def _fingerprint(module):
    h = sha256()
    for key, tensor in sorted(module.state_dict().items()):
        h.update(key.encode('ascii') + b'\0')
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def score_display_shading(policy, examples, training_report):
    """Score supplied points with a saved auxiliary readout and its matching exported encoder."""
    features, rgb_mean = _encoder(policy)
    if _fingerprint(features) != training_report.get('encoder_sha256_after'):
        raise ValueError('Display readout requires its matching trained player-view encoder')
    readout = training_report.get('auxiliary_readout', {})
    weights = np.asarray(readout.get('weights'), dtype=np.float32)
    bias = np.asarray(readout.get('bias'), dtype=np.float32)
    if weights.shape != (16,) or bias.shape != () or not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError('Invalid saved display shading readout')
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(16, 1).to(policy.device)
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(weights, device=policy.device)[None])
        head.bias.fill_(float(bias))
    return _score(features, head, examples, rgb_mean)


def fit_display_shading(policy, examples, *, validation=None, epochs=40, learning_rate=.003, seed=0):
    """Fit the shared foveal convolution layers and a separate point classifier; return JSON metrics."""
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError('Choose between 1 and 1000 display pretraining epochs')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if np.unique(examples.labels).size != 2:
        raise ValueError('Display pretraining needs both displayed and plain labelled pixels')
    if validation is not None:
        for field in ('recording_ids', 'frame_sha256'):
            if set(examples.source[field]) & set(validation.source[field]):
                raise ValueError('Validation requires separate original recordings and frame contents')
    features, rgb_mean = _encoder(policy)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        head = nn.Linear(16, 1).to(policy.device)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam([*features.parameters(), *head.parameters()], lr=learning_rate, foreach=False)
    encoder_before = _fingerprint(features)
    before = _score(features, head, examples, rgb_mean)
    for _ in range(epochs):
        indices = rng.permutation(len(examples.labels))
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            logits = _logits(features, head, examples.patches[ix], rgb_mean)
            targets = torch.as_tensor(examples.labels[ix], dtype=torch.float32, device=policy.device)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*features.parameters(), *head.parameters()], 1., error_if_nonfinite=True)
            opt.step()
    report = dict(objective='Annotated displayed interior shading at supplied game HUD points',
                  training_source=examples.source, epochs=epochs, seed=seed, learning_rate=learning_rate,
                  policy_class=type(policy).__name__, action_labels=0,
                  actor_parameters=sum(p.numel() for p in getattr(policy,'actor',policy).parameters()),
                  trained_actor_parameters=sum(p.numel() for p in features.parameters()),
                  auxiliary_parameters=sum(p.numel() for p in head.parameters()),
                  encoder_sha256_before=encoder_before, encoder_sha256_after=_fingerprint(features),
                  training_before=before, training_after=_score(features, head, examples, rgb_mean),
                  auxiliary_readout=dict(weights=head.weight.detach().cpu().flatten().tolist(),
                                         bias=head.bias.item()))
    if isinstance(policy, PlayerViewPolicy):
        report.update(supervised_action_heads_before=policy.supervised_heads,
                      supervised_action_heads_after=policy.supervised_heads)
    if validation is not None:
        report['validation_source'] = validation.source
        report['recording_disjoint_validation'] = _score(features, head, validation, rgb_mean)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new reusable policy NPZ')
    parser.add_argument('--policy-kind', choices=('player-view', 'tank'), default='player-view')
    parser.add_argument('--report', type=Path, help='optional new JSON with source hashes and point metrics')
    parser.add_argument('--initial', type=Path, help='numeric checkpoint of the selected architecture')
    parser.add_argument('--validation', type=Path, help='annotations from entirely separate recordings')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--learning-rate', type=float, default=.003)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(1)
        outputs = [p.resolve() for p in (args.output, args.report) if p]
        if any(p.exists() for p in outputs) or len(set(outputs)) != len(outputs):
            raise ValueError('Choose distinct new output paths for weights and metrics')
        train = read_examples(args.manifest)
        validation = read_examples(args.validation) if args.validation else None
        model = TankPolicy if args.policy_kind == 'tank' else PlayerViewPolicy
        policy = model.load(args.initial, args.device) if args.initial else model(seed=args.seed, device=args.device)
        report = fit_display_shading(policy, train, validation=validation, epochs=args.epochs,
                                     learning_rate=args.learning_rate, seed=args.seed)
        report['initial_policy_sha256'] = sha256(args.initial.read_bytes()).hexdigest() if args.initial else None
        policy.save(args.output)
        report['output_policy_sha256'] = sha256(args.output.read_bytes()).hexdigest()
        result = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(result, encoding='utf-8')
        print(result, end='')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
