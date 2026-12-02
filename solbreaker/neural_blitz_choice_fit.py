"""Fit conditional scoreboard-slot preferences from witnessed native submissions."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .bot_elo_series import _run_lock
from .connection import atomic_write
from .neural_blitz_combat_ppo import CombatPolicy, SEATS, _actions, _observations


LOGIT_BOUND = 0.2
STEPS = 64


@dataclass
class RoomChoices:
    name: str
    digest: str
    obs: torch.Tensor
    mask: torch.Tensor
    target: torch.Tensor

    @property
    def witnessed(self):
        return (self.target > 0) & (self.mask[:, 1:].sum(-1) >= 2)


def read_room(path):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        obs, mask, alive = _observations(data['obs'], data['mask'], data['alive'], (len(data['obs']), SEATS))
        targets = _actions(data['teacher_actions'], alive.shape)
        if 'teacher_valid' in data and not np.array_equal(data['teacher_valid'], targets >= 0):
            raise ValueError('Validity mask disagrees with the native submission labels')
        if ((targets < -1) | (targets >= mask.shape[-1])).any():
            raise ValueError('Invalid native submission slot')
        positive = targets > 0
        if not mask[positive, targets[positive]].all():
            raise ValueError('Native submission named a slot outside the observed choices')
        opportunities = alive & mask[..., 1:].any(-1)
        return RoomChoices(path.name, digest, *(torch.from_numpy(value[opportunities])
                                                for value in (obs, mask, targets)))


def read_splits(root):
    groups = {'train': [], 'validation': []}
    plan = json.loads((root / 'plan.json').read_bytes())
    if plan.get('format') != 'solbreaker-stock-choice-rooms-v1':
        raise ValueError('Expected a native stock room collection plan')
    openings = {}
    seen = set()
    for case in plan['cases']:
        split = case['split']
        opening = (case['map'], case['seed'])
        if openings.setdefault(opening, split) != split:
            raise ValueError('A native opening appears in both splits')
        path = root / split / f"{case['index']:04}.npz"
        if split not in groups:
            raise ValueError('Unexpected native evidence split')
        receipt = json.loads(path.with_suffix('.json').read_bytes())
        room = read_room(path)
        if (receipt['case'] != case or room.digest != receipt['sha256']
                or int(room.witnessed.sum()) != receipt['multi_option_submissions']):
            raise ValueError('Room evidence differs from its native receipt')
        if room.digest in seen:
            raise ValueError('Duplicate game in the fit or held-out dataset')
        seen.add(room.digest)
        groups[split].append(room)
    for rooms in groups.values():
        if not rooms or not any(room.witnessed.any() for room in rooms):
            raise ValueError('Each split requires complete games with witnessed multi-slot choices')
    return groups['train'], groups['validation']


def logits(policy, obs, mask):
    alive = torch.ones(len(obs), dtype=torch.bool)
    return policy.actor(obs, mask, alive)


def fit(policy, rooms):
    # Fixed shared features make the conditional softmax loss convex in the last
    # score weight. A shared slot bias cancels in this loss, so preserve its value.
    actor = policy.actor
    if not isinstance(actor.score[-2], torch.nn.Tanh):
        raise ValueError('The per-state bound requires tanh score features')
    final = actor.score[-1].weight
    policy.requires_grad_(False)
    final.requires_grad_(True)
    origin = final.detach().clone()
    selected = [(room, room.witnessed) for room in rooms if room.witnessed.any()]
    if not selected:
        raise ValueError('No witnessed choices to fit')
    obs = torch.cat([room.obs[use] for room, use in selected])
    mask = torch.cat([room.mask[use] for room, use in selected])
    target = torch.cat([room.target[use] for room, use in selected]) - 1
    # Equal total loss per represented training game regardless of its duration.
    weight = torch.cat([torch.full((int(use.sum()),), 1. / (len(selected) * int(use.sum())))
                        for _, use in selected])
    # Cache the actual input of the deployed score layer. This also keeps archived
    # weights and the original actor forward path as the source of these features.
    features = []
    def capture(_, inputs):
        features.append(inputs[0].detach())
    handle = actor.score[-1].register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            for offset in range(0, len(obs), 512):
                logits(policy, obs[offset:offset + 512], mask[offset:offset + 512])
    finally:
        handle.remove()
    hidden = torch.cat(features)
    for step in range(STEPS):
        scores = F.linear(hidden, final, actor.score[-1].bias).squeeze(-1)
        loss = F.cross_entropy(scores.masked_fill(~mask[:, 1:], -1.e9), target, reduction='none')
        grad, = torch.autograd.grad((weight * loss).sum(), final)
        # Frank-Wolfe on ||weight - origin||_1 <= LOGIT_BOUND. Since the input
        # is tanh-bounded, every legal slot logit moves by at most LOGIT_BOUND.
        with torch.no_grad():
            index = grad.abs().argmax()
            corner = origin.clone()
            corner.flatten()[index] -= LOGIT_BOUND * grad.flatten()[index].sign()
            final.lerp_(corner, 2. / (step + 2))
    drift = float((final.detach() - origin).abs().sum())
    if drift > LOGIT_BOUND + 1.e-6:
        raise RuntimeError('Conditional fit exceeded the declared score bound')
    return drift


@torch.inference_mode()
def score(rooms, parent, candidate):
    results = []
    before, after = 'parent', 'candidate'
    for room in rooms:
        use = room.witnessed
        previous = room.obs[:, 5:].reshape(-1, SEATS, 3)[..., 2] > .5
        has_previous = (previous & room.mask[:, 1:]).any(-1)
        row = dict(file=room.name, sha256=room.digest, opportunities=len(room.target),
                   witnessed_multi_slot=int(use.sum()), witnessed_with_previous=int((use & has_previous).sum()))
        base, learned = [logits(policy, room.obs, room.mask) for policy in (parent, candidate)]
        gate_drift = (base.softmax(-1)[:, 0] - learned.softmax(-1)[:, 0]).abs()
        row['max_nomination_probability_change'] = float(gate_drift.max()) if len(gate_drift) else 0.
        row['sum_abs_nomination_probability_change'] = float(gate_drift.sum())
        row['greedy_wait_changed'] = int(((base.argmax(-1) == 0) != (learned.argmax(-1) == 0)).sum())
        row['greedy_slot_changed'] = int((base[:, 1:].argmax(-1) != learned[:, 1:].argmax(-1)).sum())
        for key, values in ((before, base), (after, learned)):
            ranked = values[use, 1:]
            labels = room.target[use] - 1
            row[key] = dict(correct=int((ranked.argmax(-1) == labels).sum()),
                            nll_sum=float(F.cross_entropy(ranked, labels, reduction='sum')))
        results.append(row)
    labeled = [row for row in results if row['witnessed_multi_slot']]
    total = sum(row['witnessed_multi_slot'] for row in labeled)
    summary = dict(games=len(rooms), games_with_labels=len(labeled), witnessed_multi_slot=total,
                   witnessed_with_previous=sum(row['witnessed_with_previous'] for row in results),
                   opportunities=sum(row['opportunities'] for row in results),
                   max_nomination_probability_change=max(row['max_nomination_probability_change'] for row in results),
                   greedy_wait_changed=sum(row['greedy_wait_changed'] for row in results),
                   greedy_slot_changed=sum(row['greedy_slot_changed'] for row in results))
    summary['mean_abs_nomination_probability_change'] = (
        sum(row['sum_abs_nomination_probability_change'] for row in results) / summary['opportunities'])
    for key in (before, after):
        correct = sum(row[key]['correct'] for row in labeled)
        summary[key] = dict(correct=correct, accuracy=correct / total,
                            game_mean_accuracy=sum(row[key]['correct'] / row['witnessed_multi_slot']
                                                   for row in labeled) / len(labeled),
                            game_mean_nll=sum(row[key]['nll_sum'] / row['witnessed_multi_slot']
                                              for row in labeled) / len(labeled))
    return dict(summary=summary, rooms=results)


def run(source, evidence, output):
    training, validation = read_splits(evidence)
    model = source.read_bytes()
    parent, candidate = CombatPolicy.from_bytes(model), CombatPolicy.from_bytes(model)
    drift = fit(candidate, training)
    blob = candidate.to_bytes()
    # Score the materialized candidate through the ordinary native loader.
    candidate = CombatPolicy.from_bytes(blob)
    digest = sha256(blob).hexdigest()
    report = dict(format='solbreaker-native-choice-fit-v1', steps=STEPS,
                  parent_sha256=sha256(model).hexdigest(), candidate_sha256=digest,
                  fit_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), torch_version=str(torch.__version__),
                  evidence_plan_sha256=sha256((evidence / 'plan.json').read_bytes()).hexdigest(),
                  score_weight_l1_change=drift, max_legal_logit_drift_bound=LOGIT_BOUND,
                  max_nomination_probability_drift_bound=math.tanh(LOGIT_BOUND / 4),
                  counts=candidate.parameter_counts(), trained_parameters=candidate.actor.score[-1].weight.numel(),
                  train=score(training, parent, candidate), validation=score(validation, parent, candidate))
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output):
        report_path = output / 'fit.json'
        sealed = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
        if report_path.exists() and report_path.read_bytes() != sealed:
            raise ValueError('Output already contains a different conditional fit')
        atomic_write(output / f'{digest}.policy.npz', blob)
        atomic_write(report_path, sealed)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True, help='Room archives under train/ and validation/')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.parent, args.evidence, args.output)
    print(json.dumps(dict(candidate_sha256=result['candidate_sha256'], validation=result['validation']['summary'])))
