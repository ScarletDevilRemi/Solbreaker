"""Collect whole native stock rooms for conditional roster-choice imitation."""
import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .bot_elo_series import _run_lock, _save
from .bot_stream_battles import _isolated_map
from .connection import atomic_write
from .neural_blitz_combat_eval import check_entry
from .neural_blitz_combat_room import collect_game
from .neural_evaluation import _asset_paths, _assets_digest
from .neural_training import _worker_environment
from .resource_source import resolve_resource_root


MAPS = ('desert_train', 'canyon', 'pliego', 'lumber')
FORMAT = 'solbreaker-stock-choice-rooms-v1'


def schedule(seed, train_games, validation_games):
    if not 0 <= seed < 10_000_000 or not all(1 <= n <= 10_000 for n in (train_games, validation_games)):
        raise ValueError('Use a seed below ten million and 1–10,000 games per split')
    cases = []
    for split, n, base in (('train', train_games, 180_000_000), ('validation', validation_games, 195_000_000)):
        for i in range(n):
            cases.append(dict(split=split, index=i, map=MAPS[i % len(MAPS)],
                              seed=base + (seed + i * 104729) % 10_000_000,
                              lineup=(i // len(MAPS) + i) % 2, side=(i // 2 + i // len(MAPS)) % 2 + 1))
    return cases


def _collect(case, *, game, output):
    receipt, episode = collect_game(game, case['map'], case['seed'], case['lineup'], case['side'], 'stock')
    check_entry(receipt['entry'], receipt['entry_sha256'])
    if (receipt['native']['physics'] != 'native' or receipt['case'] !=
            {k: case[k] for k in ('map', 'seed', 'lineup', 'side')}):
        raise ValueError('Unexpected native teacher room')
    fields = {k: episode[k] for k in ('obs', 'mask', 'alive', 'teacher_actions')}
    labels = fields['teacher_actions']
    multi = (fields['mask'][:, :, 1:].sum(-1) >= 2) & fields['alive']
    counted = multi & (labels > 0)
    time, seat = np.where(counted)
    if not fields['mask'][time, seat, labels[counted]].all():
        raise ValueError('Demonstration references a slot outside the seat observation')
    stream = BytesIO()
    np.savez_compressed(stream, **fields)
    blob = stream.getvalue()
    relative = f"{case['split']}/{case['index']:04}.npz"
    atomic_write(output / relative, blob)
    return dict(case=case, path=relative, sha256=sha256(blob).hexdigest(), entry_sha256=receipt['entry_sha256'],
                frames=len(labels), multi_option_submissions=int(counted.sum()), winner=receipt['winner'])


def collect(output, game, cases, workers):
    if not 1 <= workers <= 32:
        raise ValueError('Use 1–32 workers')
    output = Path(output)
    game = resolve_resource_root(game)
    assets = [str(p.relative_to(game)) for p in _asset_paths(game, cases)]
    plan = dict(format=FORMAT, game=str(game), assets_sha256=_assets_digest(game, assets),
                sources={m: sha256(Path(__file__).with_name(m + '.py').read_bytes()).hexdigest()
                         for m in ('neural_blitz_combat_teacher', 'neural_blitz_combat_room', 'bot_ai', 'arena',
                                   'bot_elo_matches', 'bot_policy_evaluation')}, cases=cases)
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output):
        plan_path = output / 'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
            raise ValueError('Output already belongs to a different collection plan')
        _save(plan_path, plan)
        rows, pending = [], []
        for c in cases:
            folder = output / c['split']
            folder.mkdir(exist_ok=True)
            rec = folder / f"{c['index']:04}.json"
            if rec.exists():
                row = json.loads(rec.read_bytes())
                path = folder / f"{c['index']:04}.npz"
                if row['case'] != c or sha256(path.read_bytes()).hexdigest() != row['sha256']:
                    raise ValueError('Saved teacher room changed')
                rows.append(row)
            else:
                pending.append(c)

        def save_room(index, row):
            c = pending[index]
            _save(output / c['split'] / f"{c['index']:04}.json", row)
            rows.append(row)
            print(f"{len(rows)}/{len(cases)} native teacher rooms", flush=True)

        worker = partial(_collect, game=game, output=output)
        with _worker_environment():
            _isolated_map(worker, pending, workers, on_result=save_room)
        counts = Counter()
        for row in rows:
            counts[row['case']['split']] += row['multi_option_submissions']
        _save(output / 'summary.json', dict(format=FORMAT, rooms=len(rows), multi_option_submissions=counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=261201)
    parser.add_argument('--train-games', type=int, default=24)
    parser.add_argument('--validation-games', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    collect(args.output, args.game, schedule(args.seed, args.train_games, args.validation_games), args.workers)


if __name__ == '__main__':
    main()
