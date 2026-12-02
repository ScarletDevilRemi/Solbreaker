"""Select a learner device by replaying one archived movement PPO batch."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

from . import neural_training as training
from .map_cache import _try_lock
from .neural_benchmark import hardware


MEASURED_REPLAYS = 3
MIN_GAIN = .05


def _synchronize(device):
    import torch
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def _timed_step(device, root, config, plan, experience):
    # The production update restores the sealed actor, Adam moments and RNG on
    # each call and materializes both resulting checkpoints. Nothing is saved.
    _synchronize(device)
    start = time.perf_counter()
    model, optimizer, _, _, _ = training._apply_update(root, dict(config, device=device), plan, experience)
    _synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed, sha256(model).hexdigest(), sha256(optimizer).hexdigest()


def select_learner_device(founder_run, requested='auto', *, games_per_update=None):
    """Return a JSON-serializable decision to seal in a new campaign's plan."""
    from .neural_ppo import resolve_device
    if games_per_update is not None and (type(games_per_update) is not int or not 1 <= games_per_update <= 256):
        raise ValueError('Games per timing batch must be an integer between 1 and 256')
    selected = str(resolve_device(requested))
    report = dict(requested=requested, selected_device=selected, available_backend=selected)
    if requested != 'auto':
        return dict(report, reason='explicit device')
    if selected == 'cpu':
        return dict(report, reason='no available accelerator')

    accelerator = selected
    report['selected_device'] = 'cpu'
    root = Path(founder_run)
    lock_path = root / '.neural-training.lock'
    lock = _try_lock(lock_path, shared=True, existing_readonly=True) if lock_path.exists() else nullcontext()
    if lock is None:
        return dict(report, reason='reference run is busy')
    with lock:
        state = training.read_checkpoint(root)
        if not state.get('last_batch'):
            return dict(report, reason='reference run has no committed batch')
        state, batch, plan = training._last(root)
        experience, _ = training._read_games(batch, plan)
        archived_games = len(experience)
        if games_per_update is not None and games_per_update != archived_games:
            # Match training volume while keeping the same workload on both devices.
            experience = [experience[i % archived_games] for i in range(games_per_update)]
        config = state['configuration']
        digest = sha256()
        for path in sorted([batch / 'plan.json', *(training._case_path(batch, c['index']) for c in plan['cases'])]):
            digest.update(path.name.encode('ascii'))
            digest.update(sha256(path.read_bytes()).digest())
        report.update(source_update=state['updates'], archived_games=archived_games, games=len(experience), epochs=config['epochs'],
                      input_batch_sha256=digest.hexdigest(), initial_weights=plan['model'], adam=plan['optimizer'],
                      measured_replays=MEASURED_REPLAYS, required_fraction_faster=MIN_GAIN,
                      hardware={d: hardware(d) for d in ('cpu', accelerator)})
        timings = {'cpu': [], accelerator: []}
        policies, optimizers = {}, {}
        gpu_ok = True
        with training._worker_environment():
            # The first pair warms up device initialization and kernel caches.
            # Alternate subsequent trial order so neither device always runs first.
            for i in range(MEASURED_REPLAYS + 1):
                order = ('cpu', accelerator) if i % 2 == 0 else (accelerator, 'cpu')
                for device in order:
                    if device == accelerator and not gpu_ok:
                        continue
                    try:
                        duration, policy, optimizer = _timed_step(device, root, config, plan, experience)
                    except (RuntimeError, NotImplementedError, OSError) as exc:
                        if device == 'cpu':
                            raise
                        gpu_ok = False
                        report['accelerator_error'] = f'{type(exc).__name__}: {exc}'
                        continue
                    if i:
                        timings[device].append(duration)
                        policies[device], optimizers[device] = policy, optimizer
        if training.read_checkpoint(root) != state:
            raise ValueError('Device probe requires an unchanged reference checkpoint')
    medians = {d: median(ts) for d, ts in timings.items() if len(ts) == MEASURED_REPLAYS}
    report.update(seconds=timings, median_seconds=medians, last_output_policy=policies, last_output_adam=optimizers)
    if not gpu_ok:
        return dict(report, reason='accelerator failed on saved PPO update')
    if medians[accelerator] < medians['cpu'] * (1 - MIN_GAIN):
        return dict(report, selected_device=accelerator, reason='accelerator met measured speed threshold')
    return dict(report, reason='CPU retained by measured speed threshold')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--games-per-update', type=int, help='Time this many archived trajectories per disposable update.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = select_learner_device(args.run, args.device, games_per_update=args.games_per_update)
    if args.output:
        from .bot_elo_series import _save
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _save(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
