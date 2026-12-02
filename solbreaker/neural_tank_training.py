"""Train the tank-aware actor's recurrent state on verified Blitz recorder movement."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn

from .connection import atomic_write
from .map_cache import _try_lock
from .neural_tank_policy import MEMORY, TankPolicy

MODES = ('full', 'stats', 'name', 'none')
SCALE_METRES = 32.


def _dump(path, data):
    atomic_write(path, (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def _hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Clips:
    """Disjoint contiguous windows; draw recordings uniformly for the training loss."""

    def __init__(self, segments, length):
        columns = defaultdict(list)
        recordings = []
        for s in segments:
            for start in range(0, len(s['hud']) - length + 1, length):
                sl = slice(start, start + length)
                if not np.all(s['target_valid'][sl]):
                    continue
                for key in ('hud', 'target_dxz', 'velocity_dxz'):
                    columns[key].append(s[key][sl])
                # This cohort publishes only the recorder's garage card. Validity
                # and the selected configuration can change between recordings.
                for key in ('model_ids', 'static', 'known'):
                    columns[key].append(s[key][sl, 0])
                recordings.append(str(s['recording_id']))
        if not recordings:
            raise ValueError('Split has no complete, valid recurrent windows')
        self.data = {k: torch.from_numpy(np.stack(v)) for k, v in columns.items()}
        self.recording = np.array(recordings)
        self.groups = [np.flatnonzero(self.recording == r) for r in sorted(set(recordings))]
        self.length = length

    def sample(self, rng, count):
        return [rng.choice(self.groups[i]) for i in rng.integers(len(self.groups), size=count)]


class Forecaster(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.offset = nn.Linear(MEMORY, 2, device=policy.device)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, clips, indices, mode):
        d = {k: v[indices].to(self.policy.device) for k, v in clips.data.items()}
        hud = d['hud'].float()
        n, length, _ = hud.shape
        h = hud.new_zeros(n, MEMORY)
        fields = hud.new_zeros(n, 13, 16)
        visible = fields.new_zeros(n, 13, dtype=torch.bool)
        names = torch.full((n, length, 14), -1, device=h.device, dtype=torch.long)
        cards = hud.new_zeros(n, length, 14, 24)
        known = torch.zeros_like(cards, dtype=torch.bool)
        if mode in ('full', 'name'):
            names[:, :, 0] = d['model_ids']
        if mode in ('full', 'stats'):
            cards[:, :, 0] = d['static']
            known[:, :, 0] = d['known']
        outputs = []
        for t in range(length):
            h, _ = self.policy.actor.encode_context(None, None, hud[:, t], None, fields, visible, h,
                                                     names[:, t], cards[:, t], known[:, t])
            if t >= length // 2:
                outputs.append(self.offset(h))
        delta = torch.stack(outputs, dim=1)
        label = d['target_dxz'][:, length // 2:].float()
        velocity = d['velocity_dxz'][:, length // 2:].float()
        return delta, label, velocity


@torch.inference_mode()
def evaluate(model, clips, mode, batch_size):
    by_record = defaultdict(list)
    for start in range(0, len(clips.recording), batch_size):
        sl = slice(start, start + batch_size)
        delta, label, velocity = model(clips, sl, mode)
        errors = torch.stack([tensor.norm(dim=-1) for tensor in
                              (label - velocity - SCALE_METRES * delta, label - velocity, label)], dim=-1)
        for record, per_clip in zip(clips.recording[sl], errors.cpu().numpy(), strict=True):
            by_record[record].append(per_clip)
    per_record = {k: np.concatenate(v).mean(axis=0, dtype=np.float64).tolist() for k, v in by_record.items()}
    model_err, velocity_err, stationary_err = np.mean(list(per_record.values()), axis=0)
    return dict(forecast_m=float(model_err), velocity_m=float(velocity_err), stationary_m=float(stationary_err),
                recordings=len(by_record), windows=len(clips.recording),
                labeled_positions=len(clips.recording) * (clips.length - clips.length // 2),
                per_record_m=per_record)


def _checkpoint(path, model, optimizer, state, binding):
    blob = io.BytesIO()
    torch.save(dict(version=1, config_sha256=binding, model=model.state_dict(), adam=optimizer.state_dict(),
                    progress=state, rng=torch.get_rng_state()), blob)
    atomic_write(path, blob.getvalue())


def _restore(path, model, optimizer, binding):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['version'] != 1 or saved['config_sha256'] != binding:
        raise ValueError('Resume checkpoint does not match the frozen run')
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['adam'])
    torch.set_rng_state(saved['rng'])
    return saved['progress']


def _initial(config, root):
    policy = TankPolicy.load(root / 'initial.npz', config['device'], config['card_schema_sha256'])
    model = Forecaster(policy)
    return model, torch.optim.Adam(model.parameters(), lr=config['lr'])


def _configure(args, root):
    data = args.data.resolve()
    card_digest = json.loads((data / 'summary.json').read_bytes())['card_schema_sha256']
    if args.initial:
        policy = TankPolicy.load(args.initial)
        if policy.card_schema_sha256 not in (None, card_digest):
            raise ValueError('Initial policy uses a different public vehicle catalog')
        policy.card_schema_sha256 = card_digest
    else:
        policy = TankPolicy(args.seed, card_schema_sha256=card_digest)
    policy.save(root / 'initial.npz')
    config = dict(version=1, data=str(data), manifest_sha256=_hash(data / 'manifest.json'),
                  card_schema_sha256=card_digest, initial_sha256=_hash(root / 'initial.npz'),
                  device=args.device, seed=args.seed, lr=args.lr, epochs=args.epochs, patience=args.patience,
                  steps=args.steps, batch=args.batch, window=args.window, hours=args.hours,
                  threads=args.threads, modes=list(args.modes), fold_index=args.fold_index,
                  torch_version=str(torch.__version__))
    _dump(root / 'config.json', config)
    return config


def _score(args, root):
    from .neural_tank_replays import load_sequences
    config_path = root/'config.json'
    config = json.loads(config_path.read_bytes())
    if config.get('fold_index') is not None:
        raise ValueError('Use the frozen per-recorder results in epochs.json for a recorder comparison')
    data = Path(config['data'])
    if _hash(data/'manifest.json') != config['manifest_sha256'] or _hash(root/'initial.npz') != config['initial_sha256']:
        raise ValueError('Frozen replay cohort or starting actor changed')
    status = json.loads((root/'status.json').read_bytes())
    best = status['completed'].get(args.mode)
    if best is None:
        raise ValueError('Select a completed comparison arm')
    path = root/f"best-{args.mode}-{best['epoch']}.pt"
    torch.set_num_threads(config['threads'])
    model, optimizer = _initial(config, root)
    _restore(path, model, optimizer, _hash(config_path))
    clips = Clips(load_sequences(data, args.split), config['window'])
    inputs = args.inputs or args.mode
    results = evaluate(model, clips, inputs, config['batch'])
    print(json.dumps(dict(checkpoint_sha256=_hash(path), trained_inputs=args.mode, scored_inputs=inputs,
                          split=args.split, epoch=best['epoch'], **results), indent=2, allow_nan=False))


def _fit(args, root, stopped):
    from .neural_tank_replays import load_sequences
    config_path = root / 'config.json'
    if args.command == 'start':
        if config_path.exists() or (root / 'latest.pt').exists():
            raise ValueError('Run already exists. Use resume or a new directory.')
        config = _configure(args, root)
    else:
        config = json.loads(config_path.read_bytes())
        (root / 'STOP').unlink(missing_ok=True)
    data = Path(config['data'])
    binding = _hash(config_path)
    if _hash(data / 'manifest.json') != config['manifest_sha256'] or _hash(root / 'initial.npz') != config['initial_sha256']:
        raise ValueError('Frozen replay cohort or starting actor changed')
    torch.set_num_threads(config['threads'])
    torch.manual_seed(config['seed'])
    if config.get('fold_index') is None:
        train, validation = (Clips(load_sequences(data, split), config['window']) for split in ('train', 'validation'))
    else:
        sequences = list(load_sequences(data, 'train'))
        recorders = sorted({s['recorder_group'] for s in sequences})
        index = config['fold_index']
        if len(recorders) < 2 or not 0 <= index < len(recorders):
            raise ValueError('Leave-one-recorder-out fold is outside the original training partition')
        held = recorders[index]
        train = Clips((s for s in sequences if s['recorder_group'] != held), config['window'])
        validation = Clips((s for s in sequences if s['recorder_group'] == held), config['window'])
    model, optimizer = _initial(config, root)
    latest = root / 'latest.pt'
    state = dict(arm=0, epoch=0, best=None, stale=0, seconds=0., history=[], completed={})
    if latest.exists():
        state = _restore(latest, model, optimizer, binding)
    session_start = time.monotonic()
    prior_seconds = state['seconds']
    modes = config['modes']

    def publish(status):
        state['seconds'] = prior_seconds + time.monotonic() - session_start
        _checkpoint(latest, model, optimizer, state, binding)
        _dump(root / 'status.json', dict(status=status, pid=os.getpid(), phase='offline-replay-motion',
              native_matches=0, human_control_labels=0, actor_parameters=sum(p.numel() for p in model.policy.actor.parameters()),
              critic_parameters=sum(p.numel() for p in model.policy.critic.parameters()), auxiliary_parameters=386,
              train_recordings=len(train.groups), train_windows=len(train.recording), validation_recordings=len(validation.groups),
              mode=modes[state['arm']] if state['arm'] < len(modes) else None,
              epoch=state['epoch'], current_best=state['best'], optimizer_updates=len(state['history']) * config['steps'],
              elapsed_s=state['seconds'], completed=state['completed'], latest_epoch=state['history'][-1] if state['history'] else None))
        _dump(root / 'epochs.json', state['history'])

    publish('running')
    while state['arm'] < len(modes):
        if stopped[0] or (root / 'STOP').exists():
            publish('paused')
            return
        if state['seconds'] >= config['hours'] * 3600:
            publish('budget-reached')
            return
        mode = modes[state['arm']]
        epoch = state['epoch'] + 1
        rng = np.random.default_rng([config['seed'], epoch])  # matched samples across the four fits
        started = time.monotonic()
        losses = []
        for _ in range(config['steps']):
            delta, target, velocity = model(train, train.sample(rng, config['batch']), mode)
            loss = nn.functional.smooth_l1_loss(delta, (target - velocity) / SCALE_METRES)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite movement loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        learn_seconds = time.monotonic() - started
        result = evaluate(model, validation, mode, config['batch'])
        error = float(result['forecast_m'])
        if not math.isfinite(error):
            raise ValueError('Nonfinite validation error')
        state.update(epoch=epoch, stale=state['stale'] + 1)
        entry = dict(mode=mode, epoch=epoch, loss=sum(losses)/len(losses), learning_s=learn_seconds,
                     validation_s=time.monotonic()-started-learn_seconds,
                     validation={k: v for k, v in result.items() if k != 'per_record_m'})
        state['history'].append(entry)
        # Only select on recorder-macro development error; the final test split is never loaded here.
        previous_best = None
        if state['best'] is None or error < state['best']['error_m']:
            previous_best = state['best']
            state.update(best=dict(error_m=error, epoch=epoch), stale=0)
            # Each generation is immutable. A crash before publishing latest.pt can leave an orphan.
            model.policy.save(root / f'best-{mode}-{epoch}.npz')
            _checkpoint(root / f'best-{mode}-{epoch}.pt', model, optimizer, state, binding)
            _dump(root / f'validation-{mode}-{epoch}.json', result)
        if epoch >= config['epochs'] or state['stale'] >= config['patience']:
            state['completed'][mode] = state['best']
            state.update(arm=state['arm'] + 1, epoch=0, stale=0, best=None)
            if state['arm'] < len(modes):
                model, optimizer = _initial(config, root)
        publish('running' if state['arm'] < len(modes) else 'completed')
        if previous_best:
            old = previous_best['epoch']
            for name in (f'best-{mode}-{old}.npz', f'best-{mode}-{old}.pt', f'validation-{mode}-{old}.json'):
                (root / name).unlink(missing_ok=True)
        print(json.dumps(entry, allow_nan=False), flush=True)
    publish('completed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('start')
    start.add_argument('--data', type=Path, required=True)
    start.add_argument('--initial', type=Path)
    start.add_argument('--fold-index', type=int, help='hold one complete recorder out of the training split')
    start.add_argument('--modes', choices=MODES, nargs='+', default=MODES)
    start.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    for name, default in [('seed', 82151), ('epochs', 40), ('steps', 24), ('batch', 32), ('window', 8),
                          ('patience', 6), ('threads', 1)]:
        start.add_argument('--' + name, type=int, default=default)
    start.add_argument('--hours', type=float, default=8.)
    start.add_argument('--lr', type=float, default=.0003)
    score = sub.add_parser('score', help='score a saved movement forecaster on an explicit split')
    score.add_argument('--mode', choices=MODES, default='full')
    score.add_argument('--inputs', choices=MODES, help='override which card inputs reach this same checkpoint')
    score.add_argument('--split', choices=['train','validation','test','family'], default='validation')
    for p in (start, score, sub.add_parser('resume'), sub.add_parser('status'), sub.add_parser('stop')):
        p.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.run.resolve()
    if args.command == 'score':
        _score(args, root)
        return
    if args.command == 'status':
        print((root / 'status.json').read_text(), end='')
        return
    if args.command == 'stop':
        if not (root / 'config.json').is_file():
            parser.error('No configured training run')
        (root / 'STOP').touch()
        return
    if args.command == 'start' and (min(args.epochs, args.steps, args.batch, args.window, args.patience, args.threads) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.hours, args.lr)) or args.seed < 0
            or len(set(args.modes)) != len(args.modes)):
        parser.error('Expected positive training settings, nonnegative seed and unique comparison modes')
    root.mkdir(parents=True, exist_ok=True)
    lock = _try_lock(root / '.training.lock')
    if lock is None:
        parser.error('A trainer already owns this run')
    with lock:
        stopped = [False]
        def stop_after_epoch(*_):
            stopped[0] = True
        previous = {s: signal.signal(s, stop_after_epoch) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            _fit(args, root, stopped)
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)


if __name__ == '__main__':
    main()
