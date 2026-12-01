"""Fit one gate-anchored slot scorer on native shadow rooms, then assess its sealed weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from . import neural_blitz_shadow_fit as shadow
from .bot_elo_series import _run_lock
from .connection import atomic_write
from .neural_blitz_choice_diagnostics import conditional_loss
from .neural_blitz_choice_fit import logits, score
from .neural_blitz_combat_ppo import CombatPolicy


SETTINGS = dict(steps=400, learning_rate=.003, batch_size=256, seed=414,
                smoothing=.1, gate_loss_weight=24., optimizer='Adam', sampling='equal game then equal row')


def planned_rooms(plan, split):
    raw = plan.read_bytes()
    cases = [c for c in json.loads(raw)['cases'] if c['name'].startswith(split + '-')]
    paths = []
    for case in cases:
        if not re.fullmatch(split + r'-[0-9]+', case['name']):
            raise ValueError('Unexpected shadow room name')
        path = plan.parent / case['name']
        if dict(name=path.name, **json.loads((path / 'room.json').read_bytes())['case']) != case:
            raise ValueError('Shadow room does not match its planned opening')
        paths.append(path)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Expected distinct planned shadow rooms')
    return paths


def equal_game_weights(masks):
    lengths = [int(mask.sum()) for mask in masks]
    n = sum(length > 0 for length in lengths)
    if not n:
        raise ValueError('Training needs eligible samples')
    return np.concatenate([np.full(length, 1. / (length * n)) for length in lengths if length > 0])


def fit_scorer(policy, rooms, *, steps=SETTINGS['steps']):
    policy.requires_grad_(False)
    scorer = policy.actor.score
    scorer.requires_grad_(True)
    obs = torch.cat([r.obs for r in rooms])
    mask = torch.cat([r.mask for r in rooms])
    target = torch.cat([r.target for r in rooms]) - 1
    witnessed = [r.witnessed for r in rooms]
    labeled_rows = torch.where(torch.cat(witnessed))[0].numpy()
    label_weights = equal_game_weights(witnessed)
    anchor_weights = equal_game_weights([torch.ones(len(r.obs), dtype=torch.bool) for r in rooms])
    # Capture the parent's actual inputs to the scorer. All earlier layers and
    # the wait head are frozen, so the student receives these same features.
    features, original = [], []
    handle = scorer[0].register_forward_pre_hook(lambda _, args: features.append(args[0]))
    try:
        with torch.no_grad():
            for offset in range(0, len(obs), 512):
                original.append(logits(policy, obs[offset:offset + 512], mask[offset:offset + 512]))
    finally:
        handle.remove()
    features = torch.cat(features)
    original = torch.cat(original)
    wait_logit = original[:, 0]
    parent_wait = original.softmax(-1)[:, 0]
    legal = mask[:, 1:]
    optimizer = torch.optim.Adam(scorer.parameters(), lr=SETTINGS['learning_rate'])
    rng = np.random.default_rng(SETTINGS['seed'])
    batch_size = SETTINGS['batch_size']
    for _ in range(steps):
        labels = rng.choice(labeled_rows, batch_size, p=label_weights)
        anchors = rng.choice(len(obs), batch_size, p=anchor_weights)
        ix = np.concatenate([labels, anchors])
        ranks = scorer(features[ix]).squeeze(-1)
        loss = conditional_loss(ranks[:batch_size], legal[labels], target[labels], SETTINGS['smoothing'])
        anchor_ranks = ranks[batch_size:].masked_fill(~legal[anchors], -1.e9)
        gate_logits = wait_logit[anchors] - anchor_ranks.logsumexp(-1)
        gate_loss = F.binary_cross_entropy_with_logits(gate_logits, parent_wait[anchors])
        optimizer.zero_grad(set_to_none=True)
        (loss + SETTINGS['gate_loss_weight'] * gate_loss).backward()
        optimizer.step()


def changed_weights(parent, student):
    changes = {}
    for key, original in parent.state_dict().items():
        changed = int((student.state_dict()[key] != original).sum())
        if changed and not key.startswith('actor.score.'):
            raise ValueError('Shadow student changed a frozen parameter')
        if changed:
            changes[key] = changed
    return changes


def gate(summary, switches):
    checks = dict(mean_gate_drift_at_most_three_points=summary['mean_abs_nomination_probability_change'] <= .03,
                  better_game_mean_agreement=summary['candidate']['game_mean_accuracy'] > summary['parent']['game_mean_accuracy'],
                  more_exact_teacher_switches=switches['candidate']['exact_slot_on_switch'] > switches['parent']['exact_slot_on_switch'])
    return dict(passed=all(checks.values()), checks=checks)


def seal(path, report):
    data = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError('A different shadow student result is already sealed here')
    atomic_write(path, data)


def fit(parent_path, train_plan, output):
    blob = parent_path.read_bytes()
    digest = sha256(blob).hexdigest()
    paths = planned_rooms(train_plan, 'train')
    records = [shadow._read(path, digest) for path in paths]
    rooms = [r[0] for r in records]
    if (len({r.digest for r in rooms}) != len(rooms) or
            len({(r[1]['case']['map'], r[1]['case']['seed'], r[1]['case']['lineup'], r[1]['case']['side'])
                 for r in records}) != len(rooms)):
        raise ValueError('Duplicate training room')
    parent, student = CombatPolicy.from_bytes(blob), CombatPolicy.from_bytes(blob)
    fit_scorer(student, rooms)
    weights = student.to_bytes()
    student = CombatPolicy.from_bytes(weights)
    changes = changed_weights(parent, student)
    report = dict(format='solbreaker-native-shadow-student-v1', settings=SETTINGS, torch_version=str(torch.__version__),
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), parent_sha256=digest,
                  candidate_sha256=sha256(weights).hexdigest(), train_plan_sha256=sha256(train_plan.read_bytes()).hexdigest(),
                  training_rooms=[r[2] for r in records], changed_parameters=changes, changed_scalars=sum(changes.values()),
                  counts=student.parameter_counts(), train=score(rooms, parent, student),
                  train_stick_switch=shadow.stick_switch(rooms, parent, student))
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output):
        path = output / (report['candidate_sha256'] + '.policy.npz')
        if path.exists() and path.read_bytes() != weights:
            raise ValueError('Student weights do not match their content address')
        if (output / 'fit.json').exists() and json.loads((output / 'fit.json').read_bytes()) != report:
            raise ValueError('Output belongs to a different training run')
        atomic_write(path, weights)
        seal(output / 'fit.json', report)
    return report


def assess(parent_path, train_plan, holdout_plan, output):
    frozen = json.loads((output / 'fit.json').read_bytes())
    digest = frozen['candidate_sha256']
    if not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Invalid sealed student digest')
    raw = (output / (digest + '.policy.npz')).read_bytes()
    parent_raw = parent_path.read_bytes()
    if (sha256(raw).hexdigest() != digest or sha256(parent_raw).hexdigest() != frozen['parent_sha256']
            or sha256(train_plan.read_bytes()).hexdigest() != frozen['train_plan_sha256']):
        raise ValueError('Frozen weights or training evidence changed')
    rooms, records, protocol = shadow.read_splits(planned_rooms(train_plan, 'train'), planned_rooms(holdout_plan, 'validation'),
                                                frozen['parent_sha256'])
    if records['train'] != frozen['training_rooms']:
        raise ValueError('Shadow training receipts changed since fitting')
    parent, student = CombatPolicy.from_bytes(parent_raw), CombatPolicy.from_bytes(raw)
    validation = score(rooms['validation'], parent, student)
    switches = shadow.stick_switch(rooms['validation'], parent, student)
    report = dict(parent_sha256=frozen['parent_sha256'], candidate_sha256=digest, gate=gate(validation['summary'], switches),
                  holdout_plan_sha256=sha256(holdout_plan.read_bytes()).hexdigest(), protocol=protocol,
                  validation_rooms=records['validation'], validation=validation, stick_switch=switches)
    with _run_lock(output):
        seal(output / 'holdout.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('fit', 'assess'):
        mode = sub.add_parser(command)
        for name in ('parent', 'train-plan', 'output'):
            mode.add_argument('--' + name, type=Path, required=True)
        if command == 'assess':
            mode.add_argument('--holdout-plan', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'fit':
        r = fit(args.parent, args.train_plan, args.output)
        print(json.dumps(dict(candidate_sha256=r['candidate_sha256'], changed_scalars=r['changed_scalars'])))
    else:
        print(json.dumps(assess(args.parent, args.train_plan, args.holdout_plan, args.output)['gate']))
