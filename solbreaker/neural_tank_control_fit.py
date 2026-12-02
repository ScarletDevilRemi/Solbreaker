"""Warm-start the direct Blitz controls from recorded, individually masked game inputs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bot_elo_series import _run_lock, _save
from .neural_tank_button_imitation import _metrics, dataset, digest, evidence, extract, scaling
from .neural_tank_policy import FAST_CLASSES, FAST_HEADS, TankPolicy

SEED = 2026120165
BATCH = 256
RATE = .003
SLICES = tuple(slice(sum(FAST_CLASSES[:i]), sum(FAST_CLASSES[:i+1])) for i in range(len(FAST_HEADS)))


def examples(root, cases, split, policy):
    from .neural_tank_control_demos import load_room
    rooms = []
    for i, case in enumerate(cases):
        if case['split'] != split:
            continue
        receipt, data = load_room(root, i)
        if receipt['case'] != case or data['actions'].shape[2] != len(FAST_HEADS):
            raise ValueError('Expected eight game control labels bound to their assigned room')
        rooms.append(extract(policy, data, receipt))
    return rooms


class GameButtons(nn.Module):
    """Fit only rows of the existing action layer with varied, verified teacher inputs."""
    def __init__(self, policy, mean, scale, heads):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.layers = nn.ModuleDict()
        source = policy.actor.controls
        with torch.no_grad():
            for j in heads:
                layer = nn.Linear(source.in_features, FAST_CLASSES[j])
                layer.weight.copy_(source.weight[SLICES[j]] * scale)
                layer.bias.copy_(source.bias[SLICES[j]] + source.weight[SLICES[j]] @ mean)
                self.layers[FAST_HEADS[j]] = layer

    def logits(self, features, j):
        return self.layers[FAST_HEADS[j]]((features - self.mean) / self.scale)

    @torch.no_grad()
    def install(self, policy):
        target = policy.actor.controls
        for j, name in enumerate(FAST_HEADS):
            if name in self.layers:
                layer = self.layers[name]
                weights = layer.weight / self.scale
                target.weight[SLICES[j]].copy_(weights)
                target.bias[SLICES[j]].copy_(layer.bias - weights @ self.mean)


def index_labels(rooms):
    features = torch.cat([r.features for r in rooms])
    labels = torch.cat([r.actions for r in rooms]).numpy()
    valid = torch.cat([r.valid for r in rooms]).numpy()
    if (labels.shape != valid.shape or labels.shape != (len(features), len(FAST_HEADS))
            or np.any(labels[~valid] != -1)):
        raise ValueError('Invalid game control label masks')
    groups = {}
    for j, classes in enumerate(FAST_CLASSES):
        if np.any(valid[:, j] & ((labels[:, j] < 0) | (labels[:, j] >= classes))):
            raise ValueError('Game control label outside the deployed action space')
        groups[j] = [np.flatnonzero(valid[:, j] & (labels[:, j] == c)) for c in range(classes)]
    return features, groups


def trainable_heads(groups):
    return [j for j, classes in groups.items() if sum(bool(len(rows)) for rows in classes) >= 2]


def sample_head(groups, rng):
    # Temper common button states. Rare but genuine activations are sampled by label class.
    size = np.sqrt([len(rows) for rows in groups])
    counts = rng.multinomial(BATCH, size / size.sum())
    sampled, labels = [], []
    for c, (rows, count) in enumerate(zip(groups, counts, strict=True)):
        if count:
            sampled.append(rng.choice(rows, size=count))
            labels.append(np.full(count, c, np.int64))
    return np.concatenate(sampled), torch.from_numpy(np.concatenate(labels))


@torch.no_grad()
def score(rooms, policy):
    report = {}
    for r in rooms:
        table = [torch.zeros(n, n, dtype=torch.int64) for n in FAST_CLASSES]
        for x, y, mask in zip(r.features.split(2048), r.actions.split(2048), r.valid.split(2048), strict=True):
            for j, logits in enumerate(policy.actor.controls(x).split(FAST_CLASSES, dim=1)):
                m = mask[:, j]
                n = FAST_CLASSES[j]
                pairs = y[m, j] * n + logits[m].argmax(1)
                table[j] += torch.bincount(pairs, minlength=n*n).reshape(n, n)
        for j, name in enumerate(FAST_HEADS):
            report.setdefault(name, []).append(table[j])
    return {name: dict(pooled=_metrics(sum(tables)), rooms=[_metrics(t) for t in tables]) for name, tables in report.items()}


def selection_score(report, heads):
    values = []
    for j in heads:
        measurements = []
        for room in report[FAST_HEADS[j]]['rooms']:
            if sum(v is not None for v in room['recall']) >= 2:
                measurements.append(room['balanced_accuracy'])
        if measurements:
            values.append(float(np.mean(measurements)))
    if not values:
        raise ValueError('Validation rooms have no control with two distinct observed classes')
    return float(np.mean(values))


def changed_heads(parent, student, eligible):
    if not student.actor.game_hud or parent.card_schema_sha256 != student.card_schema_sha256:
        raise ValueError('Exported policy lost its game HUD or garage schema')
    for name, value in parent.state_dict().items():
        if name not in ('actor.controls.weight','actor.controls.bias') and not torch.equal(value, student.state_dict()[name]):
            raise ValueError(f'Unsupervised parameters changed during the button fit: {name}')
    changes = []
    for j, name in enumerate(FAST_HEADS):
        source, dest = parent.actor.controls, student.actor.controls
        rows = SLICES[j]
        if not torch.equal(source.weight[rows], dest.weight[rows]) or not torch.equal(source.bias[rows], dest.bias[rows]):
            if j not in eligible:
                raise ValueError(f'Control changed without varied teacher examples: {name}')
            changes.append(name)
    return changes


def verify_sources(binding):
    for name, expected in binding['sources'].items():
        if digest(Path(__file__).with_name(name+'.py')) != expected:
            raise ValueError('Fitting or deployment source changed since selection')


def known_batch(policy, features, groups, heads):
    """Can each fitted head memorize different actions on a few distinct real training inputs?"""
    report = {}
    for j in heads:
        rows, labels, seen = [], [], set()
        for c, group in enumerate(groups[j]):
            count = 0
            for index in group:
                key = features[index].numpy().tobytes()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(index)
                labels.append(c)
                count += 1
                if count == 2:
                    break
        x, y = features[rows], torch.tensor(labels)
        head = GameButtons(policy, x.mean(0), x.std(0, unbiased=False).clamp_min(.01), [j])
        optimizer = torch.optim.Adam(head.parameters(), lr=.03)
        def metric():
            with torch.no_grad():
                logits = head.logits(x, j)
                return dict(correct=int((logits.argmax(1) == y).sum()), loss=float(F.cross_entropy(logits, y)))
        before = metric()
        for _ in range(128):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(head.logits(x, j), y).backward()
            optimizer.step()
        report[FAST_HEADS[j]] = dict(rows=len(y), classes=sorted(set(labels)), before=before, after=metric())
    return report


def fit(demos, initial, out, *, epochs=12, steps=32):
    if not 1 <= epochs <= 128 or not 1 <= steps <= 1024:
        raise ValueError('Use 1–128 epochs and 1–1024 steps per head each epoch')
    if out.is_relative_to(demos) or demos.is_relative_to(out) or initial.is_relative_to(out):
        raise ValueError('Use an output directory separate from the demonstrations and initial weights')
    cases = dataset(demos)
    binding = dict(initial_sha256=digest(initial), plan_sha256=digest(demos/'plan.json'), seed=SEED,
                   epochs=epochs, steps_per_head=steps, batch=BATCH, learning_rate=RATE,
                   sources={name:digest(Path(__file__).with_name(name+'.py')) for name in
                            ('neural_tank_policy','neural_tank_control_demos','neural_tank_room_view',
                             'neural_tank_room_demos','neural_tank_game_hud','neural_tank_scope',
                             'neural_tank_button_imitation','neural_tank_control_fit')})
    out.mkdir(parents=True, exist_ok=True)
    with _run_lock(out):
        protocol = out/'protocol.json'
        if protocol.exists():
            if json.loads(protocol.read_bytes()) != binding:
                raise ValueError('Output belongs to a different fit or input revision')
        elif any(p.name != '.elo-series.lock' for p in out.iterdir()):
            raise ValueError('Use a fresh output directory')
        _save(protocol, binding)
        policy = TankPolicy.load(initial).eval()
        policy.enable_game_hud()
        train = examples(demos, cases, 'train', policy)
        validation = examples(demos, cases, 'validation', policy)
        features, groups = index_labels(train)
        heads = trainable_heads(groups)
        if not heads:
            raise ValueError('No direct control has two different verified labels in the training rooms')
        source = dict(train=evidence(train), validation=evidence(validation))
        path = out/'student.npz'
        if (out/'fit.json').exists():
            report = json.loads((out/'fit.json').read_bytes())
            if digest(path) != report['student_sha256'] or report['source'] != source:
                raise ValueError('Completed student or training receipts have changed')
            return report
        mean, scale = scaling(train)
        buttons = GameButtons(policy, mean, scale, heads)
        optimizers = {j:torch.optim.Adam(buttons.layers[FAST_HEADS[j]].parameters(), lr=RATE) for j in heads}
        tiny = known_batch(policy, features, groups, heads)
        parent = score(validation, policy)
        best_score = selection_score(parent, heads)
        best_epoch = 0
        best = None
        metrics = []
        for epoch in range(1, epochs+1):
            rng = np.random.default_rng([SEED, epoch])
            for _ in range(steps):
                for j in heads:
                    ids, y = sample_head(groups[j], rng)
                    optimizer = optimizers[j]
                    optimizer.zero_grad(set_to_none=True)
                    F.cross_entropy(buttons.logits(features[ids], j), y).backward()
                    optimizer.step()
            buttons.install(policy)
            value = selection_score(score(validation, policy), heads)
            print(f'Epoch {epoch}/{epochs} equally weighted validation recall {value:.4f}', flush=True)
            metrics.append(value)
            if value > best_score:
                best_score, best_epoch = value, epoch
                best = deepcopy(buttons.state_dict())
        if digest(initial) != binding['initial_sha256'] or digest(demos/'plan.json') != binding['plan_sha256']:
            raise ValueError('Inputs changed while fitting')
        verify_sources(binding)
        parent_policy = TankPolicy.load(initial).eval()
        parent_policy.enable_game_hud()
        student = deepcopy(parent_policy)
        if best is not None:
            buttons.load_state_dict(best)
            buttons.install(student)
        student.save(path)
        deployed = TankPolicy.load(path, expected_card_schema_sha256=student.card_schema_sha256).eval()
        report = dict(student_sha256=digest(path), initial_sha256=binding['initial_sha256'],
                      source=source, trained_heads=[FAST_HEADS[j] for j in heads],
                      counts={FAST_HEADS[j]:[len(v) for v in groups[j]] for j in groups},
                      selection='best whole-room validation balanced recall, equal heads; at least two classes required per room; parent eligible',
                      best_epoch=best_epoch, best_score=best_score, validation_curve=metrics, known_batch=tiny,
                      changed_heads=changed_heads(parent_policy, deployed, heads),
                      validation_parent=parent, validation_student=score(validation, deployed))
        _save(out/'fit.json', report)
        return report


def holdout(demos, initial, out):
    with _run_lock(out):
        plan = json.loads((out/'protocol.json').read_bytes())
        report = json.loads((out/'fit.json').read_bytes())
        if digest(out/'student.npz') != report['student_sha256'] or digest(initial) != plan['initial_sha256'] or digest(demos/'plan.json') != plan['plan_sha256']:
            raise ValueError('Frozen student, initial weights or demo plan has changed')
        verify_sources(plan)
        parent = TankPolicy.load(initial).eval()
        parent.enable_game_hud()
        trained = TankPolicy.load(out/'student.npz', expected_card_schema_sha256=parent.card_schema_sha256).eval()
        test = examples(demos, dataset(demos), 'test', parent)
        result = dict(student_sha256=report['student_sha256'], rooms=evidence(test),
                      parent=score(test, parent), student=score(test, trained))
        if (out/'holdout.json').exists() and json.loads((out/'holdout.json').read_bytes()) != result:
            raise ValueError('Previously scored holdout differs')
        _save(out/'holdout.json', result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit','holdout'))
    for name in ('demos','initial','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--steps', type=int, default=32)
    a = parser.parse_args(argv)
    torch.set_num_threads(1)
    paths = tuple(p.resolve() for p in (a.demos, a.initial, a.output))
    result = fit(*paths, epochs=a.epochs, steps=a.steps) if a.command == 'fit' else holdout(*paths)
    print(f"Frozen student {result['student_sha256']}", flush=True)


if __name__ == '__main__':
    main()
