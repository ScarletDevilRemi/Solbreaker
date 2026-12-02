"""Measure slot ambiguity and test whether the existing actor can fit a tiny training batch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .bot_elo_series import _save
from .neural_blitz_choice_fit import logits, read_splits
from .neural_blitz_combat_ppo import CombatPolicy, SEATS


def label_twins(room):
    """Number of equally represented legal slots, including the demonstrator's choice."""
    use = room.witnessed
    features = room.obs[use, 5:].reshape(-1, SEATS, 3)
    legal = room.mask[use, 1:]
    labels = room.target[use] - 1
    chosen = features[torch.arange(len(labels)), labels, :]
    return ((features == chosen[:, None, :]).all(-1) & legal).sum(-1)


def ambiguity(rooms):
    twins = torch.cat([label_twins(room) for room in rooms])
    return dict(witnessed=len(twins), labeled_slot_unique=int((twins == 1).sum()),
                labeled_slot_has_twin=int((twins > 1).sum()),
                uniform_tie_break_given_correct_class=float(twins.float().reciprocal().mean()),
                by_equivalent_slot_count=torch.bincount(twins, minlength=SEATS + 1).tolist()[1:])


def sample_tiny_rows(rooms, seed):
    rng = np.random.default_rng(seed)
    rows, sources = [], []
    for i in rng.permutation(len(rooms)):
        room = rooms[i]
        witnessed = torch.where(room.witnessed)[0]
        eligible = witnessed[label_twins(room) == 1]
        if len(eligible):
            row = int(rng.choice(eligible.numpy()))
            rows.append((room.obs[row], room.mask[row], room.target[row] - 1))
            sources.append(dict(room=room.name, room_sha256=room.digest, opportunity_row=row))
        if len(rows) == 16:
            break
    return rows, sources


def tiny_fit(blob, rooms, seed=413):
    rows, _ = sample_tiny_rows(rooms, seed)
    if not rows:
        return dict(rows=0, reason='No distinguishable labeled choice in the training rooms')
    obs, mask, target = [torch.stack(column) for column in zip(*rows, strict=True)]
    policy = CombatPolicy.from_bytes(blob)
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=.005)

    def metrics():
        scores = logits(policy, obs, mask)[:, 1:]
        return F.cross_entropy(scores, target), int((scores.argmax(-1) == target).sum())

    initial, correct = metrics()
    result = dict(rows=len(rows), before_correct=correct, before_nll=initial.item(), seed=seed)
    for _ in range(400):
        loss, _ = metrics()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    final, correct = metrics()
    result.update(steps=400, after_correct=correct, after_nll=final.item())
    return result


def conditional_loss(scores, legal, target, smoothing):
    lp = scores.masked_fill(~legal, -1.e9).log_softmax(-1)
    nll = F.nll_loss(lp, target)
    if smoothing == 0.:
        return nll
    uniform = -(lp.masked_fill(~legal, 0.).sum(-1) / legal.sum(-1)).mean()
    return (1. - smoothing) * nll + smoothing * uniform


@torch.inference_mode()
def fit_state(policy, obs, mask, target):
    hidden = []
    handle = policy.actor.score[-1].register_forward_pre_hook(lambda _, args: hidden.append(args[0]))
    try:
        scores = logits(policy, obs, mask)[:, 1:]
    finally:
        handle.remove()
    rows = torch.arange(len(target))
    competitor = scores.scatter(1, target[:, None], -1.e9).argmax(-1)
    margins = scores[rows, target] - scores[rows, competitor]
    features = hidden[0][rows[:, None], torch.stack((target, competitor), 1)]
    return dict(nll=float(F.cross_entropy(scores, target)), correct=int((scores.argmax(-1) == target).sum()),
                exact_margin_ties=int((margins == 0).sum()), near_ties_within_001=int((margins.abs() <= .01).sum()),
                score_hidden_fraction_abs_over_099=float((features.abs() > .99).float().mean()),
                labeled_minus_best_other_margin=margins.tolist())


def overfit_comparison(blob, rooms, seed=413):
    rows, sources = sample_tiny_rows(rooms, seed)
    if not rows:
        raise ValueError('The training rooms have no uniquely represented multi-slot choice')
    obs, mask, target = [torch.stack(col) for col in zip(*rows, strict=True)]
    legal = mask[:, 1:]
    slots = obs[:, 5:].reshape(-1, SEATS, 3)
    contexts = {}
    for i, source in enumerate(sources):
        shown = slots[i, legal[i]]
        chosen = slots[i, target[i]]
        context = (tuple(obs[i, :5].tolist()), tuple(sorted(tuple(row.tolist()) for row in shown)))
        contexts.setdefault(context, set()).add(tuple(chosen.tolist()))
        source.update(chosen_slot=int(target[i]) + 1, legal_slots=int(legal[i].sum()),
                      identical_legal_tokens=int((shown == chosen).all(-1).sum()),
                      chosen_has_minimum_displayed_hp=bool(chosen[1] == shown[:, 1].min()))
    report = dict(format='solbreaker-tiny-choice-comparison-v1', seed=seed, parent_sha256=sha256(blob).hexdigest(),
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), torch_version=str(torch.__version__),
                  rows=sources, equivalent_contexts_with_conflicting_labels=sum(len(x) > 1 for x in contexts.values()),
                  optimizer='full-batch Adam', learning_rate=.005, steps=[0, 400, 2000], arms=[])
    for start in ('archived', 'fresh'):
        for smoothing in (0., .1):
            policy = CombatPolicy.from_bytes(blob) if start == 'archived' else CombatPolicy(seed=seed)
            optimizer = torch.optim.Adam(policy.actor.parameters(), lr=.005)
            states = {0: fit_state(policy, obs, mask, target)}
            for step in range(1, 2001):
                scores = logits(policy, obs, mask)[:, 1:]
                loss = conditional_loss(scores, legal, target, smoothing)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step in (400, 2000):
                    states[step] = fit_state(policy, obs, mask, target)
            report['arms'].append(dict(start=start, legal_slot_label_smoothing=smoothing, states=states))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overfit-comparison', action='store_true', help='Compare four fixed train-only fits')
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, validation = read_splits(args.evidence)
    if args.overfit_comparison:
        result = overfit_comparison(args.parent.read_bytes(), train)
    else:
        result = dict(train=ambiguity(train), validation=ambiguity(validation),
                      train_only_overfit=tiny_fit(args.parent.read_bytes(), train))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _save(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
