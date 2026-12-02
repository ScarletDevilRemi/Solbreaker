"""Behaviour cloning on teacher demonstrations (``rl.teacher``), on MPS when available.

``consolidate`` packs per-game ``.npz`` files into memory-mapped arrays (one file per
field) so training reads random windows without loading the dataset into RAM.
``train`` runs a bounded session (``--minutes``), checkpoints regularly, and reports
per-head offline accuracy on held-out games. GPU work is paced: after each optimizer
step the trainer sleeps ``(1 / duty - 1)`` times the step's duration (default duty 0.8).

Losses (cross entropy, per head): ``drive``, ``fire``, ``shell``, ``consumable``,
``target`` on every decision; ``cell``/``sub``/``lead`` only when the teacher had a
visible target; ``look`` only when it had none. Dependent heads are conditioned on the
teacher's target and cell (teacher forcing).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

FIELDS = ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map_dynamic', 'shading', 'enemy_shading')
HEADS = ('drive', 'target', 'cell', 'sub', 'lead', 'look', 'fire', 'shell', 'consumable')
EXTRA = ('aim_inside',)
META = ('seat', 'step', 'window', 'team')
FIRE_WEIGHT = 30.


def consolidate(sources, out_dir):
    """Pack game files into ``out_dir`` memmaps; returns the dataset summary."""
    from .teacher import STATIC_MAP
    sources = sorted(Path(p) for p in sources)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shapes, dtypes, total, summaries = {}, {}, 0, []
    for path in sources:
        with np.load(path) as z:
            n = len(z['meta_seat'])
            for k in FIELDS:
                shapes[k], dtypes[k] = z[k].shape[1:], z[k].dtype
            summaries.append(dict(json.loads(bytes(z['summary']).decode()), file=path.name, rows=n))
            total += n
    arrays = {k: np.lib.format.open_memmap(out / f'{k}.npy', 'w+', dtypes[k], (total, *shapes[k])) for k in FIELDS}
    labels = {k: np.lib.format.open_memmap(out / f'label_{k}.npy', 'w+', np.int16, (total,)) for k in (*HEADS, *EXTRA)}
    meta = {k: np.lib.format.open_memmap(out / f'meta_{k}.npy', 'w+', np.int32, (total,)) for k in (*META, 'game')}
    static = []
    at = 0
    window_base = 0
    for g, path in enumerate(sources):
        with np.load(path) as z:
            n = len(z['meta_seat'])
            for k in FIELDS:
                arrays[k][at:at + n] = z[k]
            for k in (*HEADS, *EXTRA):
                labels[k][at:at + n] = z['label_' + k]
            for k in META:
                meta[k][at:at + n] = z['meta_' + k]
            meta['window'][at:at + n] += window_base
            window_base = int(meta['window'][at:at + n].max()) + 1 if n else window_base
            meta['game'][at:at + n] = g
            static.append(z['static_map'])
            at += n
    np.save(out / 'static_map.npy', np.stack(static))
    for a in (*arrays.values(), *labels.values(), *meta.values()):
        a.flush()
    stats = dataset_stats(out)
    stats.update(games=summaries, static_channels=list(STATIC_MAP))
    (out / 'dataset.json').write_text(json.dumps(stats, indent=1))
    return stats


def dataset_stats(directory):
    d = Path(directory)
    stats = dict(rows=0, heads={})
    target = np.load(d / 'label_target.npy', mmap_mode='r')
    stats['rows'] = int(len(target))
    has_target = np.asarray(target) > 0
    stats['with_target'] = float(has_target.mean()) if len(target) else 0.
    for k in HEADS:
        y = np.asarray(np.load(d / f'label_{k}.npy', mmap_mode='r'))
        if k in ('cell', 'sub', 'lead'):
            y = y[has_target]
        elif k == 'look':
            y = y[~has_target]
        counts = np.bincount(y.astype(int), minlength=1)
        p = counts / max(counts.sum(), 1)
        stats['heads'][k] = dict(n=int(counts.sum()), classes_used=int((counts > 0).sum()),
                                 majority=float(p.max()) if len(p) else 0.,
                                 entropy_bits=float(-(p[p > 0] * np.log2(p[p > 0])).sum()),
                                 top=[[int(i), round(float(p[i]), 4)] for i in np.argsort(-counts)[:5]])
    inside = np.asarray(np.load(d / 'label_aim_inside.npy', mmap_mode='r'))[has_target]
    stats['aim_inside_grid'] = float(inside.mean()) if len(inside) else None
    return stats


class Windows:
    """Random contiguous chunks from the stored windows of one split."""

    def __init__(self, directory, games, length, rng):
        d = Path(directory)
        self.d = d
        self.arrays = {k: np.load(d / f'{k}.npy', mmap_mode='r') for k in FIELDS}
        self.labels = {k: np.load(d / f'label_{k}.npy', mmap_mode='r') for k in (*HEADS, *EXTRA)}
        self.static = np.load(d / 'static_map.npy')
        self.game = np.load(d / 'meta_game.npy')
        window = np.load(d / 'meta_window.npy')
        step = np.load(d / 'meta_step.npy')
        keep = np.isin(self.game, list(games))
        rows = np.flatnonzero(keep)
        order = rows[np.lexsort((step[rows], window[rows]))]
        w = window[order]
        bounds = np.flatnonzero(np.diff(w)) + 1
        self.chunks = [c for c in np.split(order, bounds) if len(c) >= 2]
        # Split windows where a step is skipped (tank died, or recording resumed).
        out = []
        for c in self.chunks:
            gaps = np.flatnonzero(np.diff(step[c]) != 1) + 1
            out += [p for p in np.split(c, gaps) if len(p) >= 2]
        self.chunks = out
        self.length = length
        self.rng = rng
        self.rows = int(sum(len(c) for c in self.chunks))

    def batch(self, size):
        picks = self.rng.integers(len(self.chunks), size=size)
        index = np.zeros((size, self.length), np.int64)
        valid = np.zeros((size, self.length), bool)
        for b, p in enumerate(picks):
            c = self.chunks[p]
            start = int(self.rng.integers(max(1, len(c) - self.length + 1)))
            part = c[start:start + self.length]
            index[b, :len(part)] = part
            index[b, len(part):] = part[-1]
            valid[b, :len(part)] = True
        return self.gather(index, valid)

    def sequential(self, max_chunks=None):
        """Yield whole chunks (one at a time) for evaluation."""
        for c in self.chunks[:max_chunks]:
            yield self.gather(c[None], np.ones((1, len(c)), bool))

    def gather(self, index, valid):
        from .teacher import DYNAMIC_MAP, STATIC_MAP
        flat = index.ravel()
        order = np.argsort(flat)
        sorted_rows = flat[order]
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        B, T = index.shape
        obs = {}
        for k in FIELDS:
            values = np.asarray(self.arrays[k][sorted_rows])[inverse]
            obs[k] = values.reshape(B, T, *values.shape[1:])
        games = self.game[flat].reshape(B, T)
        full = np.zeros((B, T, 10, *obs['map_dynamic'].shape[-2:]), np.float32)
        full[:, :, list(STATIC_MAP)] = self.static[games].astype(np.float32)
        full[:, :, list(DYNAMIC_MAP)] = obs.pop('map_dynamic').astype(np.float32) / 255.
        obs['map'] = full
        labels = {k: np.asarray(self.labels[k][sorted_rows])[inverse].reshape(B, T) for k in (*HEADS, *EXTRA)}
        return obs, labels, valid


def to_torch(obs, labels, valid, device):
    import torch
    t = {}
    for k, v in obs.items():
        if k in ('shading', 'enemy_shading'):
            t[k] = torch.from_numpy(np.ascontiguousarray(v)).to(device)
        elif k == 'enemy_mask':
            t[k] = torch.from_numpy(np.ascontiguousarray(v)).to(device)
        else:
            t[k] = torch.from_numpy(np.ascontiguousarray(v, np.float32)).to(device)
    y = {k: torch.from_numpy(v.astype(np.int64)).to(device) for k, v in labels.items()}
    return t, y, torch.from_numpy(valid).to(device)


def losses(out, y, valid, burn_in=0):
    import torch.nn.functional as F
    mask = valid.clone()
    if burn_in:
        mask[:, :burn_in] = False
    has_target = y['target'] > 0
    masks = dict(cell=mask & has_target, sub=mask & has_target, lead=mask & has_target, look=mask & ~has_target)
    total, parts, correct = 0., {}, {}
    for k in HEADS:
        m = masks.get(k, mask)
        n = m.sum()
        if n == 0:
            continue
        logits = out[k][m]
        target = y[k][m]
        weight = None
        if k == 'fire':
            # The teacher fires on ~0.3 % of decisions; up-weight shots so argmax still fires
            # (weight 10 gave zero recall in run 1).
            weight = logits.new_tensor([1., FIRE_WEIGHT])
        loss = F.cross_entropy(logits, target, weight=weight)
        total = total + loss
        parts[k] = float(loss.detach())
        correct[k] = (int((logits.argmax(-1) == target).sum()), int(n))
    return total, parts, correct


def evaluate(model, data, device, max_chunks=400):
    """Per-head accuracy with teacher-forced conditioning, whole chunks from a zero state."""
    import torch
    model.eval()
    tally = {k: [0, 0] for k in HEADS}
    fire_pos = [0, 0, 0]
    with torch.no_grad():
        for obs, labels, valid in data.sequential(max_chunks):
            t, y, v = to_torch(obs, labels, valid, device)
            out, _ = model(t, target=y['target'], cell=y['cell'])
            _, _, correct = losses(out, y, v)
            for k, (c, n) in correct.items():
                tally[k][0] += c
                tally[k][1] += n
            pos = y['fire'][v] == 1
            pred = out['fire'][v].argmax(-1) == 1
            fire_pos[0] += int((pred & pos).sum())
            fire_pos[1] += int(pos.sum())
            fire_pos[2] += int(pred.sum())
    model.train()
    result = {k: dict(accuracy=round(c / n, 4) if n else None, n=n) for k, (c, n) in tally.items()}
    result['fire_recall'] = round(fire_pos[0] / fire_pos[1], 4) if fire_pos[1] else None
    result['fire_precision'] = round(fire_pos[0] / fire_pos[2], 4) if fire_pos[2] else None
    return result


def train(args):
    import torch
    from .policy import Policy, parameter_count
    torch.set_num_threads(1)
    device = torch.device('mps' if torch.backends.mps.is_available() and not args.cpu else 'cpu')
    d = Path(args.data)
    games = sorted(set(np.load(d / 'meta_game.npy').tolist()))
    rng = np.random.default_rng(args.seed)
    held = set(games[::max(2, int(round(1 / args.validation)))]) if len(games) > 1 else set()
    train_games = [g for g in games if g not in held] or games
    data = Windows(d, train_games, args.length, rng)
    val = Windows(d, sorted(held) or games, args.length, np.random.default_rng(1))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = Policy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    step = 0
    log = []
    resume = Path(args.resume) if args.resume else (out / 'last.pt' if (out / 'last.pt').exists() else None)
    if resume is not None:
        state = torch.load(resume, map_location=device)
        model.load_state_dict(state['model'])
        if 'optimizer' in state and not args.fresh_optimizer:
            optimizer.load_state_dict(state['optimizer'])
        step = state.get('step', 0)
        log = state.get('log', [])
    print(json.dumps(dict(device=str(device), parameters=parameter_count(model), train_rows=data.rows,
                          val_rows=val.rows, train_games=len(train_games), val_games=len(held), start_step=step)),
          flush=True)
    deadline = time.monotonic() + args.minutes * 60
    next_save = time.monotonic() + args.checkpoint_minutes * 60
    running = {}

    def save(name):
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, log=log,
                        args=vars(args)), out / name)

    while time.monotonic() < deadline:
        started = time.monotonic()
        obs, labels, valid = data.batch(args.batch)
        t, y, v = to_torch(obs, labels, valid, device)
        out_, _ = model(t, target=y['target'], cell=y['cell'])
        loss, parts, _ = losses(out_, y, v, burn_in=args.burn_in)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if device.type == 'mps':
            torch.mps.synchronize()
        step += 1
        for k, value in parts.items():
            running[k] = .98 * running.get(k, value) + .02 * value
        elapsed = time.monotonic() - started
        time.sleep(elapsed * (1 / args.duty - 1))
        if step % args.log_every == 0:
            print(json.dumps(dict(step=step, loss={k: round(v, 4) for k, v in running.items()},
                                  seconds_per_step=round(elapsed, 3))), flush=True)
        if time.monotonic() >= next_save:
            entry = dict(step=step, loss=dict(running), val=evaluate(model, val, device, args.eval_chunks))
            log.append(entry)
            print(json.dumps(entry), flush=True)
            save('last.pt')
            next_save = time.monotonic() + args.checkpoint_minutes * 60
    entry = dict(step=step, loss=dict(running), val=evaluate(model, val, device, args.eval_chunks), final=True)
    log.append(entry)
    print(json.dumps(entry), flush=True)
    save('last.pt')
    save(f'step{step}.pt')
    (out / 'log.json').write_text(json.dumps(log, indent=1))
    return entry


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('consolidate')
    c.add_argument('sources', nargs='+')
    c.add_argument('--output', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--output', required=True)
    t.add_argument('--minutes', type=float, default=55.)
    t.add_argument('--checkpoint-minutes', type=float, default=10.)
    t.add_argument('--batch', type=int, default=32)
    t.add_argument('--length', type=int, default=32)
    t.add_argument('--burn-in', type=int, default=8)
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--validation', type=float, default=.15)
    t.add_argument('--duty', type=float, default=.8, help='GPU duty cycle cap')
    t.add_argument('--log-every', type=int, default=100)
    t.add_argument('--eval-chunks', type=int, default=400)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--resume')
    t.add_argument('--fresh-optimizer', action='store_true')
    t.add_argument('--cpu', action='store_true')
    args = p.parse_args(argv)
    if args.command == 'consolidate':
        print(json.dumps(consolidate(args.sources, args.output), indent=1))
    else:
        train(args)


if __name__ == '__main__':
    main()
