"""Compare frozen neural checkpoints on the same sealed development openings."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .bot_elo import GameResult, rate_ladder
from .bot_elo_series import _save
from .neural_evaluation import _digest, _opening_key, _validate


def _read(path):
    return json.loads(path.read_bytes())


def compare(reference, checkpoints):
    """Reuse exactly one incumbent-vs-stock calibration and one row per checkpoint/assignment."""
    reference = Path(reference)
    protocol = _read(reference / 'openings.json')
    provenance = _read(reference / 'provenance.json')
    version = protocol.get('schema', 1)
    if version not in (1, 2):
        raise ValueError('Unknown neural evaluation comparison schema')
    initial_label, trained_label = ('warm-start', 'pilot-128') if version == 1 else ('initial', 'trained')
    shared = ('engine', 'entries', 'game_assets_sha256', 'openings_sha256')
    schedule = [
        ('incumbent', 'incumbent', reference),
        ('scripted', 'scripted', reference),
        (initial_label, 'initial', reference),
        (trained_label, 'trained', reference),
    ]
    names = {name for name, _, _ in schedule} | {'stock'}
    for name, folder in checkpoints:
        if not name or name in names:
            raise ValueError('Use distinct names for the candidate checkpoints')
        schedule.append((name, 'trained', Path(folder)))
        names.add(name)
    games, outcomes, weights, scores = [], {}, {}, {}
    for name, arm, folder in schedule:
        plan = _read(folder / 'openings.json')
        prov = _read(folder / 'provenance.json')
        if plan != protocol or any(prov[key] != provenance[key] for key in shared):
            raise ValueError('Comparison requires identical openings, native engine, game data and equipment')
        if _digest(plan) != prov['openings_sha256']:
            raise ValueError('Opening manifest fingerprint mismatch')
        if version == 2 and (plan.get('combat_controller') not in ('stock', 'supplies')
                             or prov.get('combat_controller') != plan['combat_controller']):
            raise ValueError('Comparison provenance differs from the declared combat controller')
        ref = _read(folder / 'checkpoints.json').get(arm)
        model = Path(ref).name.split('.')[0] if ref else None
        if arm in ('trained', 'initial') and not model:
            raise ValueError('Missing frozen neural weights')
        if ref:
            from .neural_training import _artifact

            _artifact(folder, ref)
        if ref and ref in weights.values():
            raise ValueError('Duplicate frozen weights would double-count a checkpoint')
        weights[name] = ref
        score_rows = []
        outcomes[name] = {}
        for rival in ('stock', 'incumbent'):
            counts = Counter()
            for i, case in enumerate(plan['cases']):
                row = _read(folder / f'{arm}-{rival}-{i:03}.json')
                _validate(row, case, arm, rival, model, _digest(prov), prov['entries'][_opening_key(case)],
                          combat_controller=plan.get('combat_controller', 'stock'),
                          training_identity=prov['training_identity_sha256'] if version == 2 else None)
                score = row['score']
                counts[{1: 'wins', 0.5: 'draws', 0: 'losses'}[score]] += 1
                if name != rival:
                    games.append(GameResult(str(case['block']), name, rival, score))
                score_rows.append(score)
            outcomes[name][rival] = {k: counts[k] for k in ('wins', 'draws', 'losses')}
        scores[name] = score_rows
    changes = {}
    for name, rows in scores.items():
        diffs = [a - b for a, b in zip(rows, scores[trained_label], strict=True)]
        changes[name] = dict(
            higher=sum(x > 0 for x in diffs), equal=diffs.count(0), lower=sum(x < 0 for x in diffs)
        )
    return dict(
        use='development screening',
        cases=len(protocol['cases']),
        seed=protocol['seed'],
        weights=weights,
        outcomes=outcomes,
        ladder=rate_ladder(games),
        **({'paired_against_pilot': changes} if version == 1 else
           {'paired_against_trained': changes, 'combat_controller': protocol['combat_controller']}),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--candidate', nargs=2, metavar=('NAME', 'EVALUATION'), action='append', default=[])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = compare(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _save(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
