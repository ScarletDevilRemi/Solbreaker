"""Train and test the tank-aware actor on independently seeded flat Blitz HUD puzzles.

All labels, panels, cursor positions and game-button states come from the synthetic
lesson generator. No footage, physical controls, vehicle cards or game outcomes
are imported. Each frame starts with its own zero memory and no retained intent.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .neural_aim_lesson import CELL, COLS, HEIGHT, ROWS, WIDTH, _generate
from .neural_player_view import original_rgb
from .neural_tank_policy import MEMORY, TankPolicy

# Discrete interface of this toy only. Game-camera calibration requires separate evidence.
DELTAS = np.array([-36, -18, -9, -3, 0, 3, 9, 18, 36], dtype=np.int64)
PROTOCOL = dict(diagnostic_seed=82117, train_seed=82129, validation_seed=82139, actor_seed=313,
                train_boards=96, validation_boards=48, diagnostic_steps=400, epochs=80,
                batch_size=32, learning_rate=.001, shuffle_seed=8941)


@dataclass
class Cases:
    view: torch.Tensor
    reticle: torch.Tensor
    camera: torch.Tensor
    fire: torch.Tensor
    rows: list
    manifest_sha256: str


def _rgb(im):
    return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)


def _cases(folder, seed, boards, diagnostic=False):
    manifest, truth = _generate(folder, seed, boards)
    doc = json.loads(manifest.read_bytes())
    views, crops, targets, clicks, rows = [], [], [], [], []
    for segment, row in zip(doc['segments'], truth, strict=True):
        if diagnostic and row['condition'] not in ('ready_center', 'ready_near_center',
                                                    'ready_offset_same_tile', 'reloading_center'):
            continue
        with original_rgb(folder, segment['frames'][0]) as image:
            # The toy UI paints a static cyan pointer, observable before reading any label.
            ys, xs = np.where(np.all(np.asarray(image) == [55, 243, 245], axis=2))
            if len(xs) != 9:
                raise ValueError('Synthetic HUD pointer is missing or ambiguous')
            x, y = round(float(xs.mean())), round(float(ys.mean()))
            side = min(144, image.width, image.height)
            left, top = x - side // 2, y - side // 2
            box = (left, top, left + side, top + side)
            crop = image.crop(box).resize((72, 72), Image.Resampling.BILINEAR)
            views.append(_rgb(image.resize((192, 108), Image.Resampling.BILINEAR)))
            crops.append(_rgb(crop))
        label = [-1, -1]
        if row['goal'] is not None:
            label = [int(np.abs(DELTAS - delta).argmin()) for delta in np.array(row['goal']) - [x, y]]
        targets.append(label)
        clicks.append(-1 if row['click'] is None else row['click'])
        rows.append(dict(row, pointer=(x, y)))
    return Cases(torch.stack(views), torch.stack(crops), torch.tensor(targets), torch.tensor(clicks), rows,
                 sha256(manifest.read_bytes()).hexdigest())


def _forward(policy, cases, indices):
    n = len(indices)
    dev = policy.device
    def zeros(*shape):
        return torch.zeros(*shape, device=dev)
    view = cases.view[indices].to(dev, torch.float32).div_(255.)
    reticle = cases.reticle[indices].to(dev, torch.float32).div_(255.)
    crops = torch.stack((reticle, torch.zeros_like(reticle)), dim=1)
    hud = zeros(n, 48)
    hud[:, 24:26] = 1
    empty = torch.zeros(n, 13, dtype=torch.bool, device=dev)
    _, _, _, logits = policy.actor(view, crops, hud, zeros(n, 13, 2), zeros(n, 13, 16), empty,
                                   zeros(n, MEMORY), torch.full((n, 14), -1, device=dev), zeros(n, 14, 24),
                                   torch.zeros(n, 14, 24, dtype=torch.bool, device=dev),
                                   slow_target=torch.zeros(n, dtype=torch.long, device=dev),
                                   slow_goal=torch.full((n,), 64, device=dev))
    return logits[0], logits[1], logits[4]


def _update(policy, optimizer, cases, ix):
    x, y, button = _forward(policy, cases, ix)
    fire = cases.fire[ix].to(policy.device)
    label = cases.camera[ix].to(policy.device)
    loss = F.cross_entropy(button, fire)
    valid = label[:, 0] >= 0
    if valid.any():
        loss = loss + .5 * (F.cross_entropy(x[valid], label[valid, 0]) + F.cross_entropy(y[valid], label[valid, 1]))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


@torch.inference_mode()
def _measure(policy, cases):
    hist, categories, bce, errors = Counter(), {}, 0., []
    for start in range(0, len(cases.rows), 32):
        ix = np.arange(start, min(start + 32, len(cases.rows)))
        dx, dy, fire = _forward(policy, cases, ix)
        z = torch.stack((dx.argmax(1), dy.argmax(1), fire.argmax(1)), dim=1).cpu().numpy()
        truth = cases.fire[ix].to(fire.device)
        valid = truth >= 0
        if valid.any():
            bce += float(F.cross_entropy(fire[valid], truth[valid], reduction='sum'))
        for index, (actx, acty, press) in zip(ix, z, strict=True):
            row = cases.rows[index]
            expected = row['click']
            if expected is None:
                hist['unknown_far'] += 1
                continue
            outcome = ('true_' if press == expected else 'false_') + ('press' if press else 'wait')
            hist[outcome] += 1
            hist['labelled_button'] += 1
            hist['ready_only_correct_press'] += bool(expected and row['ready'])
            hist['ready_only_correct_wait'] += bool(not expected and not row['ready'])
            category = categories.setdefault(row['condition'], Counter())
            category[outcome] += 1
            if row['goal'] is None:
                continue
            hist['labelled_camera'] += 1
            origin = np.array(row['origin'])
            tile = lambda p: tuple(((np.asarray(p) - origin) // CELL).astype(int)[::-1])
            pointer = np.array(row['pointer'])
            endpoint = pointer + DELTAS[[actx, acty]]
            correct = tile(row['goal'])
            predicted = tile(endpoint)
            oracle = pointer + DELTAS[cases.camera[index].numpy()]
            errors.append(float(np.linalg.norm(endpoint - row['goal'])))
            hist['exact_tile'] += predicted == correct
            hist['chosen_plain_region'] += predicted in row['region']
            hist['midpoint_exact'] += (ROWS // 2, COLS // 2) == correct
            hist['retain_cursor_exact'] += tile(pointer) == correct
            hist['representable_exact'] += tile(oracle) == correct
            category['exact_tile'] += predicted == correct
    tp, tn, fp, fn = (hist[k] for k in ('true_press', 'true_wait', 'false_press', 'false_wait'))
    positives, negatives = tp + fn, tn + fp
    return dict(counts={k: int(v) for k, v in hist.items()}, per_condition=categories,
                button_accuracy=(tp + tn) / (positives + negatives), button_cross_entropy=bce / (positives + negatives),
                balanced_button_accuracy=.5 * (tp / positives + tn / negatives), always_wait_balanced=.5,
                ready_only_balanced=.5 * (hist['ready_only_correct_press'] / positives +
                                           hist['ready_only_correct_wait'] / negatives),
                mean_endpoint_error_toy_pixels=float(np.mean(errors)))


def _fit(policy, cases, schedule):
    opt = torch.optim.Adam(policy.actor.parameters(), lr=PROTOCOL['learning_rate'], foreach=False)
    for ix in schedule:
        _update(policy, opt, cases, ix)


def _schedule(cases):
    rng = np.random.default_rng(PROTOCOL['shuffle_seed'])
    p, n = (np.flatnonzero(cases.fire.numpy() == value) for value in (1, 0))
    half = PROTOCOL['batch_size'] // 2
    length = int(np.ceil(max(len(p), len(n)) / half)) * half
    for _ in range(PROTOCOL['epochs']):
        def sample(pool):
            return np.concatenate((rng.permutation(pool), rng.choice(pool, length - len(pool))))
        pos, neg = sample(p), sample(n)
        for i in range(0, length, half):
            yield rng.permutation(np.concatenate((pos[i:i + half], neg[i:i + half])))


def run(output):
    """Publish the three fixed synthetic cohorts, numeric policies and their checked report together."""
    out = Path(output)
    if out.exists():
        raise ValueError('Choose a new directory for the synthetic tank-policy lesson')
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = PROTOCOL
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / 'result'
        root.mkdir()
        work = Path(temp) / 'generated'
        work.mkdir()
        diag = _cases(work / 'diagnostic', cfg['diagnostic_seed'], 4, diagnostic=True)
        train = _cases(work / 'train', cfg['train_seed'], cfg['train_boards'])
        test = _cases(work / 'validation', cfg['validation_seed'], cfg['validation_boards'])
        cohorts = dict(diagnostic=diag, train=train, validation=test)
        for key in ('board', 'frame'):
            groups = [{r[key] for r in c.rows} for c in cohorts.values()]
            if sum(map(len, groups)) != len(set.union(*groups)):
                raise ValueError('Synthetic board or frame overlap between study partitions')
        if len(diag.rows) != 16 or int(diag.fire.sum()) != 8:
            raise ValueError('The fixed diagnostic requires eight press and eight wait labels')
        model = TankPolicy(seed=cfg['actor_seed'])
        before = _measure(model, diag)
        _fit(model, diag, (np.arange(16) for _ in range(cfg['diagnostic_steps'])))
        small = _measure(model, diag)
        model.save(root / 'known-batch.npz')
        model = TankPolicy(seed=cfg['actor_seed'])
        _fit(model, train, _schedule(train))
        model.save(root / 'trained.npz')
        restored = TankPolicy.load(root / 'trained.npz')
        metrics = _measure(restored, test)
        counts = metrics['counts']
        report = dict(protocol=cfg, camera_increments_toy_pixels=DELTAS.tolist(),
                      scope='Synthetic toy UI, independent single-frame seats, no game recordings or vehicle cards',
                      actor_parameters=sum(p.numel() for p in restored.actor.parameters()),
                      critic_parameters=sum(p.numel() for p in restored.critic.parameters()),
                      supervised_heads=['camera_x', 'camera_y', 'fire'], critic_trained=False,
                      cohorts={k: dict(boards=len({r['board'] for r in c.rows}), frames=len(c.rows),
                                       source_manifest_sha256=c.manifest_sha256) for k, c in cohorts.items()},
                      checkpoint_sha256={f: sha256((root / f).read_bytes()).hexdigest()
                                         for f in ('known-batch.npz', 'trained.npz')},
                      diagnostic_before=before, diagnostic_after=small, validation=metrics,
                      known_gate_passed=small['button_accuracy'] == 1.,
                      validation_gate_passed=(metrics['balanced_button_accuracy'] >
                                              max(.5, metrics['ready_only_balanced']) and
                                              counts.get('exact_tile', 0) > counts.get('midpoint_exact', 0)))
        (root / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        root.rename(out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.output), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
