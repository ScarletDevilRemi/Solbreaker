"""Calibrate the existing actor's stochastic exploration on a saved training batch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def _live_logits(policy, games):
    import torch

    rows = []
    with torch.inference_mode():
        for game in games:
            obs, mask, alive = (torch.from_numpy(game[key]) for key in ('obs', 'mask', 'alive'))
            logits, _ = policy.actor.sequence(obs, mask, alive=alive)
            rows.append(logits[alive & (mask.sum(-1) > 1)])
    result = torch.cat(rows)
    if len(result) == 0:
        raise ValueError('The saved training batch contains no live movement choices')
    return result


def _scale(logits, target):
    """Invert mean greedy-action mass. Preserve tied maxima and use only legal logits."""
    import torch

    if not 0 < target < 1:
        raise ValueError('Target probability must be strictly between zero and one')

    def mean_top(scale):
        return torch.softmax(logits * scale, -1).amax(-1).mean().item()

    lo, hi = 1.0, 1.0
    before = mean_top(lo)
    if target < before:
        raise ValueError('Target lies below the existing probability of the greedy action')
    while mean_top(hi) < target and hi < 1024:
        hi *= 2
    if mean_top(hi) < target:
        raise ValueError('Requested greedy-action probability is unreachable on this batch')
    for _ in range(32):
        mid = (lo + hi) / 2
        if mean_top(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi, before


def initialize(run, output, target=0.65):
    """Return a separate numeric model for a new PPO run. The saved run remains resumable."""
    import torch
    from .map_cache import _try_lock
    from .neural_training import read_checkpoint, load_last_batch, _artifact
    from .neural_ppo import NeuralPolicy
    from .bot_elo_series import _save

    root, output = Path(run), Path(output)
    if output.exists():
        raise ValueError('Choose an unused output directory')
    lock = _try_lock(root / '.neural-training.lock')
    if lock is None:
        raise ValueError('Use a stopped training run')
    with lock:
        state = read_checkpoint(root)
        source = _artifact(root, state['model'])
        games = load_last_batch(root)
        plan_digest = sha256((root / state['last_batch'] / 'plan.json').read_bytes()).hexdigest()
    policy = NeuralPolicy.from_bytes(source)
    torch.set_num_threads(1)
    original = _live_logits(policy, games)
    factor, before = _scale(original, target)
    # The action logit is an intent/option dot product plus an action-specific bias projection.
    # Both projections are linear outputs; the shared GRU and centralized critic are untouched.
    with torch.no_grad():
        for layer in (policy.actor.intent, policy.actor.action_prior):
            layer.weight.mul_(factor)
            layer.bias.mul_(factor)
    actual = _live_logits(policy, games)
    after = actual.softmax(-1).amax(-1).mean().item()
    if not torch.equal(actual.argmax(-1), original.argmax(-1)) or abs(after - target) > 1e-4:
        raise ValueError('Calibrated network failed the same-action or probability check')
    output.mkdir(parents=True)
    policy.save(output / 'model.npz')
    report = dict(
        source_sha256=sha256(source).hexdigest(),
        source_matches=state['matches'],
        training_batch_sha256=plan_digest,
        legal_decisions=len(actual),
        scale=factor,
        mean_greedy_probability_before=before,
        mean_greedy_probability_after=after,
        changed_greedy_actions=0,
        target=target,
        parameters=policy.parameter_counts(),
        policy_sha256=sha256((output / 'model.npz').read_bytes()).hexdigest(),
    )
    _save(output / 'calibration.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--target', type=float, default=0.65, help='Mean probability of the greedy legal action'
    )
    args = parser.parse_args()
    print(json.dumps(initialize(args.run, args.output, args.target), indent=2))


if __name__ == '__main__':
    main()
