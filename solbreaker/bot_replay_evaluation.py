"""Compare one AI seat against the aggregate scorecards on replay-matched 7v7 rosters."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from .bot_demonstrations import read_capture
from .bot_policy_evaluation import evaluation_map, run_match
from .bot_reference import reference_roster
from .bot_training_output import stable_training_sources
from .learned_bot import MAX_MODEL_BYTES, MovementPolicy
from .practice_catalog import catalog
from .resource_source import resolve_resource_root


COUNTERS = ('won', 'draw', 'survived', 'shots', 'hits', 'penetrations', 'damage', 'kills')


def _prepare(paths, split):
    by_group = {}
    for label in ('train', 'tune', 'test'):
        for group in split[label]:
            if group in by_group:
                raise ValueError('Training groups overlap')
            by_group[group] = label
    cases, seen = [], set()
    for path in paths:
        _, data = read_capture(path)
        group = sha256(data).hexdigest()
        if group in seen or group not in by_group:
            raise ValueError('Duplicate replay or mismatch with the frozen training split')
        seen.add(group)
        cases.append((group, by_group[group], reference_roster(path)))
    if set(by_group) != seen:
        raise ValueError('Supply every replay used in the frozen training split')
    return sorted(cases)


def _slot_stats(result, team, slot, vehicle):
    row = result['slots'][str(team)][slot]
    if (row['nation'], row['vehicle']) != vehicle:
        raise RuntimeError('Game placed a different vehicle in the recorder slot')
    return dict(won=result['winner'] == team, draw=result['winner'] == 0, survived=row['survived'],
                shots=row['shots'], hits=row['hits'], penetrations=row['piercings'], damage=row['damage'],
                kills=row['kills'])


def _pair(game, model, case, seed, opening=None):
    group, partition, reference = case
    tanks = catalog(game)
    teams = []
    for team in (1, 2):
        roster = []
        for compact in reference['teams'][team]:
            target = tanks.get(compact)
            if target is None or not target.installed:
                raise ValueError('Original replay vehicle unavailable in installed game catalog')
            roster.append((target.nation, target.model))
        teams.append(roster)
    team, slot = reference['owner_slot']
    selected = teams[team - 1][slot]
    # Both fresh rooms use identical map/seed/side/slot/vehicle models. Only
    # the nominated slot can load the fitted movement policy in the second run.
    game_seed = int.from_bytes(sha256(f'{seed}/{group}'.encode()).digest()[:4], 'big')
    def configure_opening(director, side):
        entities = director.movement.entities
        if entities is None or len(entities) != 1:
            raise ValueError('The matched opening requires exactly one recorder seat')
        opening.attach(director, side, entities=entities)

    with evaluation_map(game, reference['map'], teams[0], opponents=teams[1], exact_models=True) as resources:
        baseline = run_match(game, resources, game_seed, 7, per_slot=True, validate_mirror=False)
        learned = run_match(game, resources, game_seed, 7, model, team, learned_slot=slot,
                            per_slot=True, validate_mirror=False, configure=configure_opening if opening else None)
    return dict(partition=partition, human=reference['owner_stats'],
                stock=_slot_stats(baseline, team, slot, selected), learned=_slot_stats(learned, team, slot, selected),
                policy=learned['policy'], opening=learned.get('opening_policy', {}))


def aggregate(rows):
    summary = {}
    for label in ('test', 'tune', 'train', 'all'):
        included = [row for row in rows if label == 'all' or row['partition'] == label]
        if not included:
            continue
        totals = {arm: {key: sum(row[arm][key] for row in included) for key in COUNTERS}
                  for arm in ('human', 'stock', 'learned')}
        policy, openings = Counter(), Counter()
        for row in included:
            policy.update(row['policy'])
            openings.update(row.get('opening', {}))
        totals.update(matches=len(included), fresh_simulations=2 * len(included), policy=dict(policy))
        if openings:
            totals['opening_activity'] = dict(openings)
        summary[label] = totals
    return summary


def evaluate(game, model, paths, split, *, partition='test', seed=271828, jobs=1, progress=None, opening=None):
    if partition not in ('train', 'test', 'tune', 'development', 'all') or jobs < 1:
        raise ValueError('Invalid partition or job count')
    cases = [case for case in _prepare(paths, split)
             if partition == 'all' or case[1] == partition or (partition == 'development' and case[1] != 'test')]
    if not cases:
        raise ValueError('Empty evaluation partition')
    done = []

    def record(row):
        done.append(row)
        if progress:
            progress(len(done), len(cases))

    if jobs == 1:
        for case in cases:
            record(_pair(game, model, case, seed, opening))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(cases))) as pool:
            futures = [pool.submit(_pair, game, model, case, seed, opening) for case in cases]
            for future in as_completed(futures):
                record(future.result())
    return dict(schema=1, seed=seed, partition=partition, room_minutes=7, summary=aggregate(done),
                scope='Historical player scorecards and fresh normal-difficulty 7v7 Encounter simulations. '
                      'Same map, sides and vehicle models. Stock configurations, standard map spawns and AI opponents. '
                      'Only the recorder slot changes controller between simulations. Stock bots use default armor states '
                      'and do not operate player-triggered armor equipment.')


def _frozen_inputs(manifest, report_path, model_path):
    entries = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not entries or not all(isinstance(p, str) and p for p in entries):
        raise ValueError('Supply a JSON array of replay file paths')
    paths = [manifest.parent / Path(p).expanduser() for p in entries]
    with stable_training_sources((report_path, model_path)) as (report_file, model_file):
        report_data = report_file.read_bytes()
        with model_file.open('rb') as f:
            data = f.read(MAX_MODEL_BYTES + 1)
    report = json.loads(report_data)
    if len(data) > MAX_MODEL_BYTES:
        raise ValueError('Movement model is too large')
    digest = sha256(data).hexdigest()
    if report.get('model_sha256') != digest:
        raise ValueError('Movement model does not match the frozen training report')
    # Every worker receives the already-validated model, even if an input file
    # is subsequently replaced while the simulations are running.
    return paths, report['split'], MovementPolicy.from_dict(json.loads(data)), digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path, help='Private JSON array of explicit replays')
    parser.add_argument('--report', required=True, type=Path, help='Training report with frozen match split')
    parser.add_argument('--model', required=True, type=Path, help='Frozen fitted movement model')
    parser.add_argument('--opening-policy', type=Path, help='also apply a frozen opening to the same recorder seat')
    parser.add_argument('--game', required=True, type=Path, help='Pinned game resources')
    parser.add_argument('--output', required=True, type=Path, help='Aggregate private JSON result')
    parser.add_argument('--partition', choices=('test', 'tune', 'train', 'development', 'all'), default='test')
    parser.add_argument('--seed', type=int, default=271828)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args(argv)
    try:
        paths, split, model, digest = _frozen_inputs(args.inputs, args.report, args.model)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    game = resolve_resource_root(args.game)
    if args.output.resolve() in {Path(p).resolve() for p in [args.inputs, args.report, args.model, args.opening_policy, *paths] if p}:
        parser.error('Output must be separate from inputs')
    opening = None
    if args.opening_policy:
        from .bot_opening import OpeningPolicy
        with args.opening_policy.open('rb') as f:
            data = f.read(4097)
        opening = OpeningPolicy.from_bytes(data)
        opening_digest = sha256(data).hexdigest()
    result = evaluate(game, model, paths, split, partition=args.partition, seed=args.seed, jobs=args.jobs,
                      opening=opening,
                      progress=lambda current, total: print(f'Completed {current}/{total} matched pairs.', flush=True))
    result['model_sha256'] = digest
    if opening:
        result['opening_sha256'] = opening_digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=args.output.parent, delete=False)
    try:
        with tmp:
            json.dump(result, tmp, indent=2, allow_nan=False)
            tmp.write('\n')
        os.replace(tmp.name, args.output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
