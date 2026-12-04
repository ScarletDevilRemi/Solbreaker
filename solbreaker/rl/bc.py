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

Replay demonstrations (``replay_view.write_demos``, ``--replay-data``) are mixed into every batch
(``--replay-share``). Their rows carry ``source`` 1 and the battle's ``mode`` input (1 =
Supremacy); each head's loss on them is scaled by ``--replay-head-weights``, and the aim heads
(``target``, ``cell``, ``look``, ``aim``) by ``--trigger-aim-weight`` more at a shot. A head a
file does not label (-1) gets no loss there. Replays are split into train / validation / test
by recorder (``replay_split``); each recorder's share of the sampled replay rows is capped and
Encounter battles are up-weighted.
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
# Defaults for replay rows (scale on each head's loss; "key" = the four key-event heads).
REPLAY_HEAD_WEIGHTS = dict(drive=1., key=1., target=.5, cell=.5, look=.5, fire=1., shell=.5, consumable=.25,
                           aim=.5)
AIM_HEADS = ('target', 'cell', 'look', 'aim')
OPTIONAL_LABELS = dict(aim=-1, trigger=0)          # absent from teacher files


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
        n = len(self.game)
        self.labels.update({k: np.full(n, v, np.int16) for k, v in OPTIONAL_LABELS.items()})
        self.labels['source'] = np.zeros(n, np.int16)
        self.mode = 0.
        window, step = np.load(d / 'meta_window.npy'), np.load(d / 'meta_step.npy')
        self._attach_keys(np.asarray(self.labels['drive']), window, step, None)
        self._index(window, step, np.isin(self.game, list(games)), length, rng)

    @classmethod
    def from_game_file(cls, path, length, rng, goal_labels=None):
        """One per-game ``.npz`` (as the teacher writes it), loaded into memory. ``goal_labels``:
        root written by ``rl.goal`` (``<root>/<teacher dir>/<game>.npy``); a game without a
        label file gets -1 (no goal label) everywhere."""
        self = cls.__new__(cls)
        self.d = Path(path)
        with np.load(path) as z:
            self.arrays = {k: z[k] for k in FIELDS}
            self.labels = {k: z['label_' + k] for k in (*HEADS, *EXTRA)}
            if goal_labels is not None:
                side = Path(goal_labels) / self.d.parent.name / f'{self.d.stem}.npy'
                self.labels['goal'] = np.load(side) if side.exists() else np.full(len(z['meta_seat']), -1, np.int16)
            n = len(z['meta_seat'])
            for k, v in OPTIONAL_LABELS.items():
                self.labels[k] = z['label_' + k] if 'label_' + k in z.files else np.full(n, v, np.int16)
            self.static = z['static_map'][None]
            window, step = z['meta_window'], z['meta_step']
            summary = json.loads(bytes(z['summary']).decode()) if 'summary' in z.files else {}
            learner = bool(summary.get('learner_seats'))
        self.replay = summary.get('source') == 'replay'
        self.labels['source'] = np.full(n, int(self.replay), np.int16)
        self.mode = float(summary.get('gameplay') == 'supremacy')
        # DAgger files hold only learner seats: the keys they held were the learner's, so the
        # teacher's drive labels give no press/release transitions there.
        self._attach_keys(self.labels['drive'], window, step, np.ones(len(window), bool) if learner else None)
        self.game = np.zeros(len(window), np.int64)
        self._index(window, step, np.ones(len(window), bool), length, rng)
        return self

    def _attach_keys(self, drive, window, step, skip):
        """Event-based driving (rl.keys): per-key press/release labels and the held-keys input,
        from the teacher's per-step control flags within each (window, step) sequence."""
        from .keys import KEY_HEADS, window_labels
        events, held = window_labels(drive, window, step, skip=skip)
        for i, k in enumerate(KEY_HEADS):
            self.labels[k] = events[:, i]
        self.keys_held = held

    def _index(self, window, step, keep, length, rng):
        rows = np.flatnonzero(keep)
        order = rows[np.lexsort((step[rows], window[rows]))]
        w = window[order]
        bounds = np.flatnonzero(np.diff(w)) + 1
        chunks = [c for c in np.split(order, bounds) if len(c) >= 2]
        # Split windows where a step is skipped (tank died, or recording resumed).
        out = []
        for c in chunks:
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
        obs['keys_held'] = self.keys_held[flat].reshape(B, T, 4)
        obs['mode'] = np.full((B, T, 1), self.mode, np.float32)
        labels = {k: np.asarray(self.labels[k][sorted_rows])[inverse].reshape(B, T) for k in self.labels}
        return obs, labels, valid


class GameStream:
    """Training batches straight from per-game ``.npz`` files, without a consolidated copy.

    Holds ``buffer`` decompressed games in memory and samples chunks uniformly from them;
    every ``refresh`` batches one buffered game is swapped for a random other game, loaded
    in a background thread. ``sequential`` walks the games in order (for evaluation).
    """

    def __init__(self, paths, length, rng, buffer=12, refresh=8, goal_labels=None, weights=None):
        import threading
        self.paths = [Path(p) for p in paths]
        # Optional per-file sampling weight (rows of a file are drawn in proportion to it).
        self.weights = {Path(k): float(v) for k, v in (weights or {}).items()}
        self.length, self.rng, self.refresh = length, rng, refresh
        self.goal_labels = goal_labels
        self.buffer = [Windows.from_game_file(p, length, rng, goal_labels)
                       for p in rng.permutation(self.paths)[:min(buffer, len(self.paths))]]
        self.loaded = {g.d for g in self.buffer}
        self.rows = None                      # unknown without reading every file
        self.batches = 0
        self._next = None
        self._thread = None
        self._lock = threading.Lock()

    def _load_next(self):
        rest = [p for p in self.paths if p not in self.loaded]
        if not rest:
            return
        game = Windows.from_game_file(rest[int(self.rng.integers(len(rest)))], self.length, self.rng,
                                      self.goal_labels)
        with self._lock:
            self._next = game

    def _rotate(self):
        import threading
        with self._lock:
            ready, self._next = self._next, None
        if ready is not None:
            out = int(self.rng.integers(len(self.buffer)))
            self.loaded.discard(self.buffer[out].d)
            self.buffer[out] = ready
            self.loaded.add(ready.d)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._load_next, daemon=True)
            self._thread.start()

    def batch(self, size):
        self.batches += 1
        if self.batches % self.refresh == 0 and len(self.paths) > len(self.buffer):
            self._rotate()
        weights = np.array([len(g.chunks) * self.weights.get(g.d, 1.) for g in self.buffer], float)
        picks = self.rng.choice(len(self.buffer), size=size, p=weights / weights.sum())
        parts = [self.buffer[g].batch(int((picks == g).sum())) for g in np.unique(picks)]
        obs = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        labels = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
        return obs, labels, np.concatenate([p[2] for p in parts])

    def sequential(self, max_chunks=None):
        left = max_chunks
        for path in self.paths:
            game = Windows.from_game_file(path, self.length, self.rng, self.goal_labels)
            for item in game.sequential(left):
                yield item
            if left is not None:
                left -= min(left, len(game.chunks))
                if left <= 0:
                    return


def game_files(data):
    """``--data`` entries (directories of per-game ``.npz`` files, or files) -> sorted paths."""
    paths = []
    for entry in data:
        e = Path(entry)
        paths += sorted(e.glob('*.npz')) if e.is_dir() else [e]
    return sorted(paths, key=lambda p: (p.parent.name, p.name))


def split_games(paths, validation):
    """Held-out games: every round(1/validation)-th file (by name), as the memmap path does."""
    held = set(paths[::max(2, int(round(1 / validation)))]) if len(paths) > 1 else set()
    return [p for p in paths if p not in held] or paths, sorted(held) or paths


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


def losses(out, y, valid, burn_in=0, fire_loss='weighted', fire_weight=None, focal_gamma=2., key_weight=1.,
           drive_weight=1., source_weights=None, trigger_aim_weight=1., key_event_weight=1., key_loss='ce'):
    """Summed cross-entropy over heads. ``fire_loss``: 'weighted' (class-weighted CE) or 'focal'
    (class-weighted focal loss, which also down-weights the many easy no-fire steps).
    ``source_weights`` (head -> scale, "key" for the key heads) scales the loss of replay rows
    (``y['source'] == 1``); ``trigger_aim_weight`` further scales their aim heads at a shot.
    ``key_event_weight`` up-weights press/release against keep (~97 % of key labels) in each key
    head, and ``key_loss='focal'`` uses the class-weighted focal loss there too."""
    import torch
    import torch.nn.functional as F

    def row_weight(k, m):
        if source_weights is None or 'source' not in y:
            return None
        replay = y['source'][m] == 1
        w = torch.where(replay, float(source_weights.get('key' if k.startswith('key_') else k, 1.)), 1.)
        if k in AIM_HEADS and 'trigger' in y:
            w = torch.where(replay & (y['trigger'][m] == 1), w * trigger_aim_weight, w)
        return w

    def ce(logits, target, w):
        if w is None:
            return F.cross_entropy(logits, target)
        return (w * F.cross_entropy(logits, target, reduction='none')).sum() / len(target)

    mask = valid.clone()
    if burn_in:
        mask[:, :burn_in] = False
    has_target = y['target'] > 0
    masks = dict(cell=mask & has_target, sub=mask & has_target, lead=mask & has_target, look=mask & ~has_target)
    total, parts, correct = 0., {}, {}
    for k in (*HEADS, 'aim'):
        if k not in y or k not in out:
            continue
        # -1 = no label for this head on this row (replay demonstrations label driving only;
        # teacher labels are never negative, so teacher training is unchanged).
        m = masks.get(k, mask) & (y[k] >= 0)
        n = m.sum()
        if n == 0:
            continue
        logits = out[k][m]
        target = y[k][m]
        w = row_weight(k, m)
        if k == 'fire':
            # The teacher fires on ~0.3 % of decisions; up-weight shots (weight 10 gave zero
            # recall in run 1).
            weight = logits.new_tensor([1., FIRE_WEIGHT if fire_weight is None else fire_weight])
            if fire_loss == 'focal':
                logp = F.log_softmax(logits, -1).gather(-1, target[:, None])[:, 0]
                cw = weight[target]
                r = cw if w is None else cw * w
                loss = (r * (1 - logp.exp()) ** focal_gamma * -logp).sum() / cw.sum()
            else:
                cw = weight[target]
                per = F.cross_entropy(logits, target, weight=weight, reduction='none')
                loss = (per if w is None else per * w).sum() / cw.sum()
        else:
            loss = ce(logits, target, w)
        total = total + (drive_weight if k == 'drive' else 1.) * loss
        parts[k] = float(loss.detach())
        correct[k] = (int((logits.argmax(-1) == target).sum()), int(n))
    from .keys import KEY_HEADS
    for k in KEY_HEADS:
        # Event-based driving: rows with a known press/release transition only (-1 = none).
        if k not in y or k not in out:
            continue
        m = mask & (y[k] >= 0)
        if not m.any():
            continue
        logits, target = out[k][m], y[k][m]
        if key_event_weight == 1. and key_loss == 'ce':
            loss = ce(logits, target, row_weight(k, m))
        else:
            # Class weights (keep 1, press and release key_event_weight), normalised like fire.
            from .keys import KEEP
            cw = torch.where(target == KEEP, 1., float(key_event_weight))
            w = row_weight(k, m)
            r = cw if w is None else cw * w
            # The impossible event is masked to -inf; its log-probability never enters the loss.
            logp = F.log_softmax(logits, -1).gather(-1, target[:, None])[:, 0]
            per = -logp if key_loss == 'ce' else (1 - logp.exp()) ** focal_gamma * -logp
            loss = (r * per).sum() / cw.sum()
        total = total + key_weight * loss
        parts[k] = float(loss.detach())
        correct[k] = (int((logits.argmax(-1) == target).sum()), int(m.sum()))
    if 'goal' in y and 'goal' in out:
        # Goal head (rl.goal): only rows with a teacher goal label (-1 = none, e.g. DAgger rows).
        m = mask & (y['goal'] >= 0)
        if m.any():
            logits, target = out['goal'][m], y['goal'][m]
            loss = F.cross_entropy(logits, target)
            total = total + loss
            parts['goal'] = float(loss.detach())
            correct['goal'] = (int((logits.argmax(-1) == target).sum()), int(m.sum()))
    return total, parts, correct


def fire_metrics(probs, labels, threshold=.5, tolerance=1):
    """Fire metrics from per-chunk probability and label sequences.

    Exact: per step. Tolerant: a teacher shot counts as recalled if the policy fires within
    +-``tolerance`` steps of it in the same chunk, and a policy shot counts as precise if a teacher
    shot is within +-``tolerance`` steps. Balanced accuracy is the mean of the per-class recalls.
    Average precision is threshold-free (area under the exact precision-recall curve).
    """
    tp = fp = fn = tn = 0
    hit_shots = shots = good_fires = fires = 0
    for p, y in zip(probs, labels):
        pred = p >= threshold
        pos = y == 1
        tp += int((pred & pos).sum()); fp += int((pred & ~pos).sum())
        fn += int((~pred & pos).sum()); tn += int((~pred & ~pos).sum())
        near_pred = _dilate(pred, tolerance)
        near_pos = _dilate(pos, tolerance)
        hit_shots += int((pos & near_pred).sum()); shots += int(pos.sum())
        good_fires += int((pred & near_pos).sum()); fires += int(pred.sum())
    ratio = lambda a, b: round(a / b, 4) if b else None
    p_all = np.concatenate(probs) if probs else np.zeros(0)
    y_all = np.concatenate(labels) if labels else np.zeros(0)
    order = np.argsort(-p_all, kind='stable')
    hits = (y_all[order] == 1)
    ap = None
    if hits.any():
        precision_at = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        ap = round(float(precision_at[hits].mean()), 4)
    recall_pos = tp / (tp + fn) if tp + fn else 0.
    recall_neg = tn / (tn + fp) if tn + fp else 0.
    return dict(threshold=threshold, recall=ratio(tp, tp + fn), precision=ratio(tp, tp + fp),
                recall_pm1=ratio(hit_shots, shots), precision_pm1=ratio(good_fires, fires),
                balanced_accuracy=round((recall_pos + recall_neg) / 2, 4), average_precision=ap,
                fire_rate=ratio(tp + fp, tp + fp + tn + fn), teacher_rate=ratio(tp + fn, tp + fp + tn + fn),
                shots=shots)


def key_event_metrics(probs, labels, threshold=.5, tolerance=1):
    """Press/release metrics of one key head from per-chunk sequences: ``probs`` = p(event) =
    1 - p(keep) per step, ``labels`` = 1 event, 0 keep, -1 unlabelled (not counted). An event is
    predicted where p(event) >= ``threshold``; the event type follows from the held state (a held
    key can only be released, a free one only pressed). Exact and +-``tolerance``-step precision
    and recall, as for fire."""
    tp = fp = fn = 0
    hit = events = good = predicted = rows = 0
    for p, y in zip(probs, labels):
        known = y >= 0
        pred = (p >= threshold) & known
        pos = (y == 1) & known
        tp += int((pred & pos).sum()); fp += int((pred & ~pos).sum()); fn += int((~pred & pos).sum())
        hit += int((pos & _dilate(pred, tolerance)).sum()); events += int(pos.sum())
        good += int((pred & _dilate(pos, tolerance)).sum()); predicted += int(pred.sum())
        rows += int(known.sum())
    ratio = lambda a, b: round(a / b, 4) if b else None
    out = dict(threshold=threshold, recall=ratio(tp, tp + fn), precision=ratio(tp, tp + fp),
               recall_pm1=ratio(hit, events), precision_pm1=ratio(good, predicted),
               event_rate=ratio(events, rows), predicted_rate=ratio(predicted, rows), events=events)
    p, q = out['precision_pm1'] or 0., out['recall_pm1'] or 0.
    out['f1_pm1'] = round(2 * p * q / max(p + q, 1e-9), 4)
    return out


KEY_THRESHOLDS = (.05, .1, .15, .2, .3, .4, .5, .6, .7)


def key_event_sequences(model, data, device, max_chunks=600):
    """{key head: (probs, labels)} per chunk row for ``key_event_metrics``."""
    import torch
    from .keys import KEEP, KEY_HEADS
    seqs = {k: ([], []) for k in KEY_HEADS}
    with torch.no_grad():
        for obs, y, valid in data.sequential(max_chunks):
            t, yy, v = to_torch(obs, y, valid, device)
            out, _ = model(t, target=yy['target'].clamp(min=0), cell=yy['cell'].clamp(min=0), goal='goal' in yy)
            for k in KEY_HEADS:
                if k not in yy or k not in out:
                    continue
                p = (1 - out[k].softmax(-1)[..., KEEP]).cpu().numpy()
                lab = yy[k].cpu().numpy()
                lab = np.where(v.cpu().numpy() & (lab >= 0), (lab != KEEP).astype(np.int64), -1)
                for b in range(p.shape[0]):
                    seqs[k][0].append(p[b]); seqs[k][1].append(lab[b])
    return seqs


def key_thresholds(checkpoint, directory, max_chunks=600, device='mps'):
    """Per-key event precision/recall (exact and +-1 step) at each threshold in ``KEY_THRESHOLDS``
    on the checkpoint's held-out teacher games and, when it was trained with replays, on its
    replay validation recorders. The chosen threshold per key maximises the mean of the two
    +-1-step F1 scores (teacher only without replays)."""
    import torch
    state, model, data = _held_out(checkpoint, directory, device)
    if isinstance(data, GameStream):
        # Held-out files are in name order, so the first chunks would all be DAgger games, whose
        # learner seats carry no key events: use the teacher-only games.
        teacher = [p for p in data.paths if not _summary(p).get('learner_seats')]
        data = GameStream(teacher or data.paths, state['args']['length'], np.random.default_rng(1), buffer=1)
    sets = dict(teacher=key_event_sequences(model, data, device, max_chunks))
    split = Path(checkpoint).parent / 'replay_split.json'
    if split.exists():
        paths = [Path(p) for p in json.loads(split.read_text())['validation']]
        replay = GameStream(paths, state['args']['length'], np.random.default_rng(1), buffer=1)
        sets['replay'] = key_event_sequences(model, replay, device, max_chunks)
    result = {}
    for k in sets['teacher']:
        rows = {name: [key_event_metrics(*seqs[k], t) for t in KEY_THRESHOLDS] for name, seqs in sets.items()}
        score = [np.mean([rows[name][i]['f1_pm1'] for name in rows]) for i in range(len(KEY_THRESHOLDS))]
        best = int(np.argmax(score))
        result[k] = dict(best=KEY_THRESHOLDS[best], **{name: dict(at_best=r[best], at_sample=None, rows=r)
                                                         for name, r in rows.items()})
        for name, seqs in sets.items():
            # Expected event rate when sampling (the default act rule) vs the labelled rate.
            p_all = np.concatenate(seqs[k][0]) if seqs[k][0] else np.zeros(0)
            y_all = np.concatenate(seqs[k][1]) if seqs[k][1] else np.zeros(0)
            known = y_all >= 0
            result[k][name]['at_sample'] = dict(sampled_rate=round(float(p_all[known].mean()), 4) if known.any() else None,
                                                event_rate=round(float((y_all[known] == 1).mean()), 4) if known.any() else None)
    return result


def _dilate(x, k):
    out = x.copy()
    for d in range(1, k + 1):
        out[d:] |= x[:-d]
        out[:-d] |= x[d:]
    return out


def cell_metrics(cell_logits, cell_label, sub_label):
    """Top-1/top-3 cell accuracy and the distance (fine-shading pixels, 48 across the target grid)
    from the centre of the predicted cell to the teacher's aim pixel."""
    from .env import GRID, SUB
    top3 = cell_logits.topk(3, -1).indices
    pred = top3[:, 0]
    pr, pc = (pred // GRID) * SUB + (SUB - 1) / 2, (pred % GRID) * SUB + (SUB - 1) / 2
    lr = (cell_label // GRID) * SUB + sub_label // SUB
    lc = (cell_label % GRID) * SUB + sub_label % SUB
    dist = ((pr - lr) ** 2 + (pc - lc) ** 2).float().sqrt()
    return int((top3 == cell_label[:, None]).any(-1).sum()), dist.cpu().numpy()


def evaluate(model, data, device, max_chunks=400, threshold=.5):
    """Per-head accuracy with teacher-forced conditioning, whole chunks from a zero state, plus
    fire metrics (exact and +-1 step, balanced accuracy, average precision) and cell top-3
    accuracy and pixel distance."""
    import torch
    model.eval()
    from .keys import KEY_HEADS, KEEP
    tally = {k: [0, 0] for k in HEADS}
    events = {k: [0, 0, 0, 0., 0] for k in KEY_HEADS}    # label events, recalled, predicted, p(event) sum, rows
    probs, fire_labels, top3, distances = [], [], 0, []
    with torch.no_grad():
        for obs, labels, valid in data.sequential(max_chunks):
            t, y, v = to_torch(obs, labels, valid, device)
            out, _ = model(t, target=y['target'].clamp(min=0), cell=y['cell'].clamp(min=0), goal='goal' in y)
            _, _, correct = losses(out, y, v)
            for k, (c, n) in correct.items():
                tally.setdefault(k, [0, 0])
                tally[k][0] += c
                tally[k][1] += n
            for k in KEY_HEADS:
                if k in y and k in out:
                    m = v & (y[k] >= 0)
                    if m.any():
                        label, logits = y[k][m], out[k][m]
                        pred = logits.argmax(-1)
                        e = events[k]
                        e[0] += int((label != KEEP).sum())
                        e[1] += int(((pred == label) & (label != KEEP)).sum())
                        e[2] += int((pred != KEEP).sum())
                        e[3] += float((1 - logits.softmax(-1)[:, KEEP]).sum())
                        e[4] += int(m.sum())
            f = v & (y['fire'] >= 0)
            probs.append(out['fire'][f].softmax(-1)[:, 1].cpu().numpy())
            fire_labels.append(y['fire'][f].cpu().numpy())
            m = v & (y['target'] > 0) & (y['cell'] >= 0) & (y['sub'] >= 0)
            if m.any():
                hit, dist = cell_metrics(out['cell'][m], y['cell'][m], y['sub'][m])
                top3 += hit
                distances.append(dist)
    model.train()
    result = {k: dict(accuracy=round(c / n, 4) if n else None, n=n) for k, (c, n) in tally.items()}
    for k, (n_events, hit, predicted, p_sum, rows) in events.items():
        if rows:
            # Event rate: labelled vs expected under sampling; recall of argmax on labelled events.
            result[k].update(event_rate=round(n_events / rows, 4), sampled_event_rate=round(p_sum / rows, 4),
                             event_recall=round(hit / n_events, 4) if n_events else None)
    fire = fire_metrics(probs, fire_labels, threshold)
    result['fire_recall'] = fire['recall']
    result['fire_precision'] = fire['precision']
    result['fire_detail'] = fire
    if distances and 'cell' in result:
        d = np.concatenate(distances)
        result['cell'].update(top3=round(top3 / len(d), 4), pixel_mean=round(float(d.mean()), 2),
                              pixel_median=round(float(np.median(d)), 2))
    return result


def _held_out(checkpoint, directory, device):
    import torch
    from .policy import Policy
    state = torch.load(checkpoint, map_location='cpu')
    args = state['args']
    entries = list(directory) if isinstance(directory, (list, tuple)) else [directory]
    if len(entries) == 1 and (Path(entries[0]) / 'meta_game.npy').exists():
        d = Path(entries[0])
        games = sorted(set(np.load(d / 'meta_game.npy').tolist()))
        held = sorted(set(games[::max(2, int(round(1 / args['validation'])))])) or games
        data = Windows(d, held, args['length'], np.random.default_rng(1))
    else:
        _, held = split_games(game_files(entries), args['validation'])
        data = GameStream(held, args['length'], np.random.default_rng(1), buffer=1)
    model = Policy()
    model.load_state_dict(state['model'])
    model.to(device).eval()
    return state, model, data


def evaluate_checkpoint(checkpoint, directory, max_chunks=600, device='mps'):
    """``evaluate`` on the checkpoint's held-out games, at its stored fire threshold (else 0.5)."""
    state, model, data = _held_out(checkpoint, directory, device)
    return evaluate(model, data, device, max_chunks, threshold=state.get('fire_threshold') or .5)


def fire_threshold(checkpoint, directory, max_chunks=600, device='mps'):
    """Fire metrics for "fire if p(fire) >= t" on the held-out games; returns the t with the best
    +-1-step F1."""
    import torch
    state, model, data = _held_out(checkpoint, directory, device)
    probs, labels = [], []
    with torch.no_grad():
        for obs, y, valid in data.sequential(max_chunks):
            t, yy, v = to_torch(obs, y, valid, device)
            out, _ = model(t, target=yy['target'], cell=yy['cell'], goal='goal' in yy)
            probs.append(out['fire'][v].softmax(-1)[:, 1].cpu().numpy())
            labels.append(yy['fire'][v].cpu().numpy())
    rows = []
    for t in (.02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9):
        r = fire_metrics(probs, labels, t)
        p, q = r['precision_pm1'] or 0., r['recall_pm1'] or 0.
        r['f1_pm1'] = round(2 * p * q / max(p + q, 1e-9), 4)
        rows.append(r)
    best = max(rows, key=lambda r: r['f1_pm1'])
    return dict(rows=rows, best=best)


def _summary(path):
    with np.load(path) as z:
        return json.loads(bytes(z['summary']).decode()) if 'summary' in z.files else {}


def replay_summaries(paths):
    """path -> the ``summary`` of each replay demonstration file."""
    out = {}
    for p in paths:
        with np.load(p) as z:
            out[Path(p)] = json.loads(bytes(z['summary']).decode())
    return out


def replay_split(paths, validation=.1, test=.1, large=.05, cap=.08, encounter_weight=2., seed=0):
    """Split replay demonstrations by recorder, so no player is in two splits.

    Recorders are shuffled (``seed``) and assigned to test until it holds ``test`` of the steps,
    then to validation, the rest to training; a recorder with more than ``large`` of all steps
    always trains (one player would otherwise dominate a held-out split). Training weights per
    file: Encounter ``encounter_weight`` x Supremacy, and each recorder's share of the weighted
    training rows capped at ``cap`` (its files scaled down)."""
    summaries = replay_summaries(paths)
    steps, files = {}, {}
    for p, s in summaries.items():
        r = s.get('recorder') or 'unknown'
        steps[r] = steps.get(r, 0) + s['steps']
        files.setdefault(r, []).append(p)
    total = sum(steps.values())
    rng = np.random.default_rng(seed)
    order = sorted(steps)
    order = [order[i] for i in rng.permutation(len(order))]
    split, held = {}, dict(test=0, validation=0)
    for r in order:
        if steps[r] > large * total:
            split[r] = 'train'
        elif held['test'] < test * total:
            split[r], held['test'] = 'test', held['test'] + steps[r]
        elif held['validation'] < validation * total:
            split[r], held['validation'] = 'validation', held['validation'] + steps[r]
        else:
            split[r] = 'train'
    mode_w = lambda s: encounter_weight if s.get('gameplay') == 'encounter' else 1.
    weights = {p: mode_w(s) for p, s in summaries.items() if split[s.get('recorder') or 'unknown'] == 'train'}
    for _ in range(20):                    # cap each recorder's weighted share (iterate: shares shift)
        per = {}
        for p, w in weights.items():
            r = summaries[p].get('recorder') or 'unknown'
            per[r] = per.get(r, 0.) + w * summaries[p]['steps']
        whole = sum(per.values())
        over = {r: cap * whole / v for r, v in per.items() if v > cap * whole * 1.001}
        if not over:
            break
        for p in weights:
            r = summaries[p].get('recorder') or 'unknown'
            if r in over:
                weights[p] *= over[r]
    out = {k: sorted(p for p, s in summaries.items() if split[s.get('recorder') or 'unknown'] == k)
           for k in ('train', 'validation', 'test')}
    info = dict(recorders={k: sorted(r for r in split if split[r] == k) for k in out},
                steps={k: int(sum(summaries[p]['steps'] for p in v)) for k, v in out.items()},
                files={k: len(v) for k, v in out.items()},
                encounter_steps={k: int(sum(summaries[p]['steps'] for p in v
                                            if summaries[p].get('gameplay') == 'encounter')) for k, v in out.items()})
    return out, {str(p): w for p, w in weights.items()}, info


def train(args):
    import torch
    from .policy import Policy, parameter_count
    torch.set_num_threads(1)
    device = torch.device('mps' if torch.backends.mps.is_available() and not args.cpu else 'cpu')
    rng = np.random.default_rng(args.seed)
    if len(args.data) == 1 and (Path(args.data[0]) / 'meta_game.npy').exists():
        d = Path(args.data[0])
        games = sorted(set(np.load(d / 'meta_game.npy').tolist()))
        held = set(games[::max(2, int(round(1 / args.validation)))]) if len(games) > 1 else set()
        train_games = [g for g in games if g not in held] or games
        data = Windows(d, train_games, args.length, rng)
        val = Windows(d, sorted(held) or games, args.length, np.random.default_rng(1))
    else:
        train_games, held = split_games(game_files(args.data), args.validation)
        data = GameStream(train_games, args.length, rng, buffer=args.buffer_games, goal_labels=args.goal_labels)
        val = GameStream(held, args.length, np.random.default_rng(1), buffer=1, goal_labels=args.goal_labels)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    replay = replay_val = None
    source_weights = None
    if args.replay_data:
        parts, weights, info = replay_split(game_files(args.replay_data), cap=args.recorder_cap,
                                            encounter_weight=args.encounter_weight, seed=args.seed)
        (out / 'replay_split.json').write_text(json.dumps(dict(info=info, weights=weights,
                                                               **{k: [str(p) for p in v] for k, v in parts.items()}),
                                                          indent=1))
        print(json.dumps(dict(replay_split=info['files'], replay_steps=info['steps'],
                              encounter_steps=info['encounter_steps'])), flush=True)
        replay = GameStream(parts['train'], args.length, np.random.default_rng(args.seed + 1),
                            buffer=args.buffer_games, weights=weights)
        replay_val = GameStream(parts['validation'], args.length, np.random.default_rng(2), buffer=1)
        source_weights = dict(REPLAY_HEAD_WEIGHTS, **json.loads(args.replay_head_weights or '{}'))
    replay_rows = int(round(args.batch * args.replay_share)) if replay is not None else 0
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
        obs, labels, valid = data.batch(args.batch - replay_rows)
        if replay_rows:
            r_obs, r_labels, r_valid = replay.batch(replay_rows)
            obs = {k: np.concatenate([obs[k], r_obs[k]]) for k in obs}
            labels = {k: np.concatenate([labels[k], r_labels[k]]) for k in labels}
            valid = np.concatenate([valid, r_valid])
        t, y, v = to_torch(obs, labels, valid, device)
        out_, _ = model(t, target=y['target'].clamp(min=0), cell=y['cell'].clamp(min=0), goal='goal' in y)
        loss, parts, _ = losses(out_, y, v, burn_in=args.burn_in, fire_loss=args.fire_loss,
                                    fire_weight=args.fire_weight, key_weight=args.key_weight,
                                    key_event_weight=args.key_event_weight, key_loss=args.key_loss,
                                    drive_weight=args.drive_weight, source_weights=source_weights,
                                    trigger_aim_weight=args.trigger_aim_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if 'goal' in parts:
            model.goal_head_trained.fill_(True)
        if any(k.startswith('key_') for k in parts):
            model.keys_head_trained.fill_(True)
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
            if replay_val is not None:
                entry['val_replay'] = evaluate(model, replay_val, device, args.eval_chunks)
            log.append(entry)
            print(json.dumps(entry), flush=True)
            save('last.pt')
            next_save = time.monotonic() + args.checkpoint_minutes * 60
    entry = dict(step=step, loss=dict(running), val=evaluate(model, val, device, args.eval_chunks), final=True)
    if replay_val is not None:
        entry['val_replay'] = evaluate(model, replay_val, device, args.eval_chunks)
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
    f = sub.add_parser('fire-threshold')
    f.add_argument('--checkpoint', required=True)
    f.add_argument('--data', required=True, nargs='+')
    f.add_argument('--write', action='store_true', help='store the F1-best threshold in the checkpoint')
    kt = sub.add_parser('key-threshold')
    kt.add_argument('--checkpoint', required=True)
    kt.add_argument('--data', required=True, nargs='+')
    kt.add_argument('--write', action='store_true', help='store the chosen per-key thresholds in the checkpoint')
    e = sub.add_parser('evaluate')
    e.add_argument('--checkpoint', required=True)
    e.add_argument('--data', required=True, nargs='+')
    t = sub.add_parser('train')
    t.add_argument('--data', required=True, nargs='+',
                   help='a consolidated directory, or directories/files of per-game .npz')
    t.add_argument('--buffer-games', type=int, default=12, help='games held in memory (per-game input)')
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
    t.add_argument('--fire-loss', choices=('weighted', 'focal'), default='weighted')
    t.add_argument('--fire-weight', type=float, default=FIRE_WEIGHT)
    t.add_argument('--resume')
    t.add_argument('--key-weight', type=float, default=1., help='weight of each press/release key head loss')
    t.add_argument('--key-event-weight', type=float, default=1.,
                   help='class weight of press/release vs keep in each key head')
    t.add_argument('--key-loss', choices=('ce', 'focal'), default='ce')
    t.add_argument('--drive-weight', type=float, default=1., help='weight of the old per-step drive head loss')
    t.add_argument('--goal-labels', help='rl.goal label root: also train the goal head (per-game input only)')
    t.add_argument('--fresh-optimizer', action='store_true')
    t.add_argument('--replay-data', nargs='*', help='replay demonstration directories (replay_view demos)')
    t.add_argument('--replay-share', type=float, default=.5, help='fraction of each batch from replays')
    t.add_argument('--replay-head-weights', help='JSON head -> loss scale on replay rows (defaults: '
                   'REPLAY_HEAD_WEIGHTS)')
    t.add_argument('--trigger-aim-weight', type=float, default=5., help='extra scale on replay aim heads at a shot')
    t.add_argument('--recorder-cap', type=float, default=.08, help='max share of replay training rows per recorder')
    t.add_argument('--encounter-weight', type=float, default=2., help='Encounter vs Supremacy replay weight')
    t.add_argument('--cpu', action='store_true')
    args = p.parse_args(argv)
    if args.command == 'consolidate':
        print(json.dumps(consolidate(args.sources, args.output), indent=1))
    elif args.command == 'fire-threshold':
        result = fire_threshold(args.checkpoint, args.data)
        print(json.dumps(result, indent=1))
        if args.write:
            import torch
            state = torch.load(args.checkpoint, map_location='cpu')
            state['fire_threshold'] = result['best']['threshold']
            torch.save(state, args.checkpoint)
    elif args.command == 'key-threshold':
        result = key_thresholds(args.checkpoint, args.data)
        print(json.dumps(result, indent=1))
        if args.write:
            import torch
            state = torch.load(args.checkpoint, map_location='cpu')
            state['key_threshold'] = {k: r['best'] for k, r in result.items()}
            torch.save(state, args.checkpoint)
    elif args.command == 'evaluate':
        print(json.dumps(evaluate_checkpoint(args.checkpoint, args.data), indent=1))
    else:
        train(args)


if __name__ == '__main__':
    main()
