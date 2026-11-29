"""Compare one AI seat against the aggregate scorecards on replay-matched 7v7 rosters."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean
import tempfile
import zipfile

from .bot_demonstrations import _Match, iter_records, read_capture
from .bot_policy_evaluation import EquippedMatch, _load_team, evaluation_definitions, evaluation_map, run_match
from .bot_reference import _validated_roster, archived_damage_ranks, damage_context, reference_roster
from .bot_replay_loadouts import recorded_equipment, resolve_slot
from .bot_replay_spawns import countdown_observations, countdown_positions, match_spawns
from .map_catalog import load_map_spec
from .bot_training_output import stable_training_sources
from .learned_bot import MAX_MODEL_BYTES, MovementPolicy
from .practice_catalog import catalog
from .replay_inspector import ReplayError
from .resource_source import resolve_resource_root


COUNTERS = ('won', 'draw', 'survived', 'shots', 'hits', 'penetrations', 'damage', 'kills')


def _partition_groups(split):
    by_group = {}
    for label in ('train', 'tune', 'test'):
        for group in split[label]:
            if group in by_group:
                raise ValueError('Training groups overlap')
            by_group[group] = label
    return by_group


def _reference(path, meta, data, loadouts, spawns, starting_hp='modules', *, participant_scores=False):
    if loadouts == 'stock' and spawns == 'standard' and starting_hp == 'modules':
        return reference_roster(path, participant_scores=participant_scores)
    maxima = {} if starting_hp == 'recorded-friendly' else None
    public, reference = _validated_roster(path, public_max_hp=maxima, participant_scores=participant_scores)
    if loadouts == 'recorded':
        reference['equipment'] = recorded_equipment(meta, data, public, reference)
    if maxima is not None:
        positions, reference['friendly_health'] = countdown_observations(meta, data, public, reference, public_max_hp=maxima)
        if spawns == 'recorded':
            reference['countdown'] = positions
    elif spawns == 'recorded':
        reference['countdown'] = countdown_positions(meta, data, public, reference)
    return reference


def _prepare(paths, split, loadouts='stock', spawns='standard', *, independent_paths=None, starting_hp='modules',
             partitions=None, participant_scores=False):
    if spawns not in ('standard', 'recorded') or loadouts not in ('stock', 'recorded'):
        raise ValueError('Unknown spawn or loadout source')
    if starting_hp not in ('modules', 'recorded-friendly'):
        raise ValueError('Unknown starting HP source')
    by_group = _partition_groups(split)
    cases, seen = [], set()
    arenas = set()
    for path in paths:
        # Keep the source inode fixed when comparing the stream's HP with the result member.
        source = Path(path).open('rb') if starting_hp == 'recorded-friendly' or participant_scores else nullcontext(path)
        with source as archive:
            meta, data = read_capture(archive)
            group = sha256(data).hexdigest()
            if group in seen or group not in by_group:
                raise ValueError('Duplicate replay or mismatch with the frozen training split')
            seen.add(group)
            if independent_paths is None:
                if partitions is None or by_group[group] in partitions:
                    cases.append((group, by_group[group], _reference(archive, meta, data, loadouts, spawns, starting_hp, participant_scores=participant_scores)))
            else:
                arena = _arena_identity(meta, data)
                if arena in arenas:
                    raise ValueError('Original training split contains multiple recordings of the same arena')
                arenas.add(arena)
    if set(by_group) != seen:
        raise ValueError('Supply every replay used in the frozen training split')
    if independent_paths is not None:
        if not seen:
            raise ValueError('Independent evaluation requires a nonempty original replay split')
        for path in independent_paths:
            # Pin the archive while decoding its stream and corresponding scorecard.
            with Path(path).open('rb') as archive:
                meta, data = read_capture(archive)
                group = sha256(data).hexdigest()
                if group in seen:
                    raise ValueError('Independent replay stream overlaps the original dataset or another independent input')
                arena = _arena_identity(meta, data)
                if arena in arenas:
                    raise ValueError('Independent arena overlaps the original dataset or another independent input')
                seen.add(group)
                arenas.add(arena)
                cases.append((group, 'independent', _reference(archive, meta, data, loadouts, spawns, starting_hp, participant_scores=participant_scores)))
    return sorted(cases)


def _arena_identity(meta, data):
    # The pinned Avatar base independently names its arena, map and Encounter mode.
    match = _Match(meta)
    for kind, when, payload in iter_records(data):
        if kind == 0:
            match.record(kind, when, payload)
    if not match.avatar or match.arena <= 0:
        raise ValueError('Replay lacks a verified Avatar arena identity')
    return match.arena


def _slot_stats(result, team, slot, vehicle):
    row = result['slots'][str(team)][slot]
    if (row['nation'], row['vehicle']) != vehicle:
        raise RuntimeError('Game placed a different vehicle in the recorder slot')
    return dict(won=result['winner'] == team, draw=result['winner'] == 0, survived=row['survived'],
                shots=row['shots'], hits=row['direct_hits'], damaging_hits=row['hits'],
                penetrations=row['piercings'], damage=row['damage'],
                kills=row['kills'])


def _team_models(game, reference):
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
    return teams


@contextmanager
def matched_resources(game, reference, loadouts='stock', spawns='standard', starting_hp='modules'):
    teams = _team_models(game, reference)
    if loadouts == 'stock' and spawns == 'standard' and starting_hp == 'modules':
        with evaluation_map(game, reference['map'], teams[0], opponents=teams[1], exact_models=True) as resources:
            yield resources, []
        return
    first, second = (_load_team(game, team, exact_models=True) for team in teams)
    spec, spawn_evidence = None, None
    if spawns == 'recorded' and 'countdown' in reference:
        spec, spawn_evidence = match_spawns(load_map_spec(game, reference['map']), reference['countdown'])
    elif spawns != 'standard':
        raise ValueError('Recorded spawns require verified countdown observations')
    details, racks = [], {}
    if loadouts == 'recorded' and 'equipment' in reference:
        evidence = reference['equipment']
        for side, definitions in ((1, first), (2, second)):
            for slot, (stock, raw) in enumerate(zip(definitions, evidence['teams'][side], strict=True)):
                owner = [side, slot] == list(reference['owner_slot'])
                definition, rack, info = resolve_slot(game, stock, raw,
                                                      rack=evidence['rack'] if owner else None,
                                                      selected=evidence['selected'] if owner else None)
                if 'descriptor_evidence' in evidence:
                    info['descriptor_evidence'] = evidence['descriptor_evidence'][side][slot]
                definitions[slot] = definition
                details.append(dict(team=side, slot=slot, recorder=owner, **info))
                if rack is not None:
                    racks[side, slot] = rack
    elif loadouts != 'stock':
        raise ValueError('Recorded loadouts require verified replay evidence')
    health = None
    if starting_hp == 'recorded-friendly':
        side = reference['owner_slot'][0]
        observed = reference.get('friendly_health', [])
        roster = reference['teams'][side]
        if (len(observed) != len(roster) or len(roster) != 7
                or any((r['team'], r['slot'], r['compact']) != (side, i, compact)
                       for i, (r, compact) in enumerate(zip(observed, roster)))):
            raise ValueError('Recorded friendly health does not match the game roster')
        health = {(side, r['slot']): (r['compact'], r['max_hp']) for r in observed}
    elif starting_hp != 'modules':
        raise ValueError('Unknown starting HP source')
    with evaluation_definitions(game, reference['map'], first, second, spec=spec) as resources:
        yield EquippedMatch(resources, racks, spawn_evidence, health), details


def _pair(game, model, case, seed, opening=None, loadouts='stock', position=None,
          difficulty='normal', candidate_difficulty=None, spawns='standard', starting_hp='modules'):
    group, partition, reference = case
    team, slot = reference['owner_slot']
    target = catalog(game)[reference['teams'][team][slot]]
    selected = (target.nation, target.model)
    game_seed = int.from_bytes(sha256(f'{seed}/{group}'.encode()).digest()[:4], 'big')
    def configure(director, side, *, preset, policies=()):
        entities = {e for e, seat in director.arena.spawn_slots.items() if seat == (side, slot)}
        if len(entities) != 1:
            raise ValueError('Expected exactly one recorder seat')
        if preset != 'normal':
            director.arena.training_bots[next(iter(entities))].set_difficulty(preset)
        for policy in policies:
            policy.attach(director, side, entities=entities)

    with matched_resources(game, reference, loadouts, spawns, starting_hp) as (resources, details):
        base_config = (dict(learned_team=team, learned_slot=slot, configure=partial(configure, preset=difficulty))
                       if difficulty != 'normal' else {})
        baseline = run_match(game, resources, game_seed, 7, per_slot=True, validate_mirror=False, **base_config)
        preset = candidate_difficulty or difficulty
        policies = tuple(p for p in (opening, position) if p is not None)
        learned = run_match(game, resources, game_seed, 7, model, team, learned_slot=slot,
                            per_slot=True, validate_mirror=False,
                            configure=partial(configure, preset=preset, policies=policies) if policies or preset != 'normal' else None)
    contexts = {'human': reference['owner_context']}
    for name, result in (('stock', baseline), ('learned', learned)):
        scores = [v['damage'] for v in result['slots'][str(team)]]
        contexts[name] = damage_context(scores[slot], scores)
        if starting_hp == 'recorded-friendly' and (
                [r['max_health'] for r in result['slots'][str(team)]] != [r['max_hp'] for r in reference['friendly_health']]):
            raise RuntimeError('Native starting HP differs from the recorded friendly lineup')
    ranks = {}
    archived = reference.get('participant_scores')
    if archived is not None:
        ranks['human'] = archived_damage_ranks(reference['owner_stats']['damage'], archived['owner_hp'], archived['others'])
        for name, result in (('stock', baseline), ('learned', learned)):
            seat = result['slots'][str(team)][slot]
            ranks[name] = archived_damage_ranks(seat['damage'], seat['max_health'], archived['others'])
    return dict(archived_damage_ranks=ranks, spawn_detail=getattr(resources, 'spawn_evidence', None), partition=partition, map=reference['map'], loadout_detail=details, group=group,
                starting_hp_detail=reference.get('friendly_health'),
                team_context=contexts, human=reference['owner_stats'],
                finish_reasons=dict(human=reference.get('finish_reason') or 'unknown',
                                    stock=baseline.get('finish_reason') or 'unknown',
                                    learned=learned.get('finish_reason') or 'unknown'),
                stock=_slot_stats(baseline, team, slot, selected), learned=_slot_stats(learned, team, slot, selected),
                policy=learned['policy'], opening=learned.get('opening_policy', {}), position=learned.get('position_policy', {}))


def aggregate(rows):
    summary = {}
    for label in ('test', 'tune', 'train', 'independent', 'all'):
        included = [row for row in rows if label == 'all' or row['partition'] == label]
        if not included:
            continue
        totals = {arm: {key: sum(row[arm][key] for row in included) for key in COUNTERS}
                  for arm in ('human', 'stock', 'learned')}
        totals['finish_reasons'] = {
            arm: dict(Counter(row.get('finish_reasons', {}).get(arm, 'unknown') for row in included))
            for arm in ('human', 'stock', 'learned')}
        for arm in ('stock', 'learned'):
            totals[arm]['damaging_hits'] = sum(row[arm]['damaging_hits'] for row in included)
        policy, openings, positions = Counter(), Counter(), Counter()
        for row in included:
            policy.update(row['policy'])
            openings.update(row.get('opening', {}))
            positions.update(row.get('position', {}))
        totals.update(matches=len(included), fresh_simulations=2 * len(included), policy=dict(policy))
        if openings:
            totals['opening_activity'] = dict(openings)
        if positions:
            totals['position_activity'] = dict(positions)
        ranked = [row['archived_damage_ranks'] for row in included if row.get('archived_damage_ranks')]
        if ranked:
            ranks = {}
            for arm in ('human', 'stock', 'learned'):
                adjusted = [q[arm]['damage_per_hp_percentile'] for q in ranked if q[arm]['damage_per_hp_percentile'] is not None]
                ranks[arm] = dict(damage_percentile=fmean(q[arm]['damage_percentile'] for q in ranked),
                                  damage_per_hp_percentile=fmean(adjusted) if adjusted else None,
                                  games=len(ranked), games_with_hp=len(adjusted))
            totals['archived_damage_ranks'] = ranks
        summary[label] = totals
    return summary


def evaluate(game, model, paths, split, *, partition=None, seed=271828, jobs=1, progress=None, opening=None,
             loadouts='stock', position=None, difficulty='normal', candidate_difficulty=None, spawns='standard',
             independent_paths=None, starting_hp='modules'):
    if partition is None:
        partition = 'independent' if independent_paths is not None else 'test'
    if (independent_paths is not None) != (partition == 'independent'):
        raise ValueError('The independent partition requires independent inputs and evaluates only those games')
    if partition not in ('train', 'test', 'tune', 'development', 'all', 'independent') or jobs < 1:
        raise ValueError('Invalid partition or job count')
    if difficulty not in ('normal', 'hard') or candidate_difficulty not in (None, 'normal', 'hard'):
        raise ValueError('Unknown recorder difficulty')
    partitions = {'train', 'tune'} if partition == 'development' else {partition}
    required = partitions if starting_hp == 'recorded-friendly' and partition != 'all' else None
    cases = _prepare(paths, split, loadouts=loadouts, spawns=spawns, independent_paths=independent_paths,
                     starting_hp=starting_hp, partitions=required, participant_scores=True)
    if partition != 'all':
        cases = [case for case in cases if case[1] in partitions]
    if not cases:
        raise ValueError('Empty evaluation partition')
    done = []

    def record(row):
        done.append(row)
        if progress:
            progress(len(done), len(cases))

    pair = partial(_pair, opening=opening, loadouts=loadouts, spawns=spawns, position=position, difficulty=difficulty,
                   candidate_difficulty=candidate_difficulty, starting_hp=starting_hp)
    if jobs == 1:
        for case in cases:
            record(pair(game, model, case, seed))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(cases))) as pool:
            futures = [pool.submit(pair, game, model, case, seed) for case in cases]
            for future in as_completed(futures):
                record(future.result())
    cards = []
    for row in sorted(done, key=lambda item: item['group']):
        card = {key: row[key] for key in ('group', 'partition', 'map', 'human', 'stock', 'learned', 'team_context', 'finish_reasons')}
        if row.get('archived_damage_ranks'):
            card['archived_damage_ranks'] = row['archived_damage_ranks']
        cards.append(card)
    report = dict(schema=2, seed=seed, partition=partition, room_minutes=7, loadouts=loadouts, spawns=spawns, summary=aggregate(done),
                difficulty=difficulty, candidate_difficulty=candidate_difficulty or difficulty,
                scorecards=cards,
                hit_counters='hits counts direct contacts (scorecard field 5). damaging_hits counts hits applying HP damage in simulation.',
                scope='Historical player scorecards and fresh 7v7 Encounter simulations with thirteen normal-difficulty bots. '
                      'Same map, sides and vehicle models, with AI opponents. '
                      'Only the recorder slot changes controller between simulations. Stock bots use default armor states '
                      'and do not operate player-triggered armor equipment.')
    if 'archived_damage_ranks' in report['summary']['all']:
        report['archived_rank_method'] = (
            'Damage percentile is a fraction from 0 to 1 against the other 13 archived seats, with half credit '
            'for ties. Damage per HP uses each native seat’s actual starting maximum and each archived seat’s '
            'recorded maximum. Missing HP leaves the adjusted rank null. Native scores come from separate battles.')
    if spawns == 'recorded':
        report['spawn_evidence'] = [dict(group=r['group'], map=r['map'], partition=r['partition'], teams=r['spawn_detail'])
                                    for r in sorted(done, key=lambda row: row['group'])]
        report['scope'] += (' All seven fresh same-team countdown positions must match unique authored game pads. '
                            'Other sides use standard spawns. Heading remains the simulator default.')
    else:
        report['scope'] += ' Both sides use standard map spawns.'
    if loadouts == 'recorded':
        report['loadout_evidence'] = [dict(group=r['group'], partition=r['partition'], slots=r['loadout_detail'])
                                      for r in sorted(done, key=lambda row: row['group'])]
        report['scope'] += (' Publicly recorded modules and the pre-battle recorder rack are applied where verified. '
                            'Other ammunition, later player shell switches, equipment and consumables are unmatched.')
    else:
        report['scope'] += ' Every vehicle uses its stock modules and default ammunition.'
    if starting_hp == 'recorded-friendly':
        report['starting_hp'] = starting_hp
        report['starting_hp_evidence'] = [dict(group=r['group'], partition=r['partition'], slots=r['starting_hp_detail'])
                                          for r in sorted(done, key=lambda row: row['group'])]
        report['scope'] += (' All seven friendly tanks use full HP verified before battle against the public '
                            'scorecard. Opposing tanks keep module-derived HP.')
    if partition == 'independent':
        groups = {k: sorted(split[k]) for k in ('train', 'tune', 'test')}
        report['independent_evidence'] = dict(
            original_matches=sum(map(len, groups.values())), independent_matches=len(cases),
            original_split_sha256=sha256(json.dumps(groups, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            independent_groups_sha256=sha256('\n'.join(group for group, _, _ in cases).encode()).hexdigest())
        report['scope'] += (' Each independent stream and Avatar-confirmed arena is distinct from every supplied '
                            'original training, tuning and test match and every other independent match.')
    return report


def _manifest_paths(manifest):
    entries = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not entries or not all(isinstance(p, str) and p for p in entries):
        raise ValueError('Supply a JSON array of replay file paths')
    return [manifest.parent / Path(p).expanduser() for p in entries]


def _frozen_inputs(manifest, report_path, model_path=None, *, include_report_digest=False):
    paths = _manifest_paths(manifest)
    with stable_training_sources((report_path, model_path)) as (report_file, model_file):
        report_data = report_file.read_bytes()
        if model_file is not None:
            with model_file.open('rb') as f:
                data = f.read(MAX_MODEL_BYTES + 1)
    report = json.loads(report_data)
    policy = digest = None
    if model_path is not None:
        if len(data) > MAX_MODEL_BYTES:
            raise ValueError('Movement model is too large')
        digest = sha256(data).hexdigest()
        if report.get('model_sha256') != digest:
            raise ValueError('Movement model does not match the frozen training report')
        policy = MovementPolicy.from_dict(json.loads(data))
    result = paths, report['split'], policy, digest
    return (*result, sha256(report_data).hexdigest()) if include_report_digest else result


def _position_input(path, provenance_path, split_report, split, *, expected_report_digest=None):
    from .bot_position_policy import PositionPolicy
    with stable_training_sources((path, provenance_path, split_report)) as (source, evidence, original_report):
        with source.open('rb') as f:
            raw = f.read(65537)
        policy = PositionPolicy.from_bytes(raw)
        digest = sha256(raw).hexdigest()
        if evidence is None:
            return policy, digest, None
        training = evidence.read_bytes()
        report = original_report.read_bytes()
    manifest = json.loads(training)
    report_digest = sha256(report).hexdigest()
    if (not isinstance(manifest, dict) or manifest.get('model_sha256') != digest
            or not isinstance(manifest.get('input_sha256'), dict)
            or manifest['input_sha256'].get('split_report') != report_digest
            or (expected_report_digest is not None and expected_report_digest != report_digest)
            or json.loads(report).get('split') != split):
        raise ValueError('Position training receipt has inconsistent model or replay split provenance')
    return policy, digest, sha256(training).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path, help='Private JSON array of the original replays in the frozen split')
    parser.add_argument('--independent-inputs', type=Path, help='Private JSON array of new replays to evaluate')
    parser.add_argument('--report', required=True, type=Path, help='Training report with frozen match split')
    parser.add_argument('--model', type=Path, help='Frozen fitted movement model')
    parser.add_argument('--position-policy', type=Path, help='Apply frozen minimap positioning to the recorder seat')
    parser.add_argument('--position-report', type=Path, help='Verify the position model and original training split fingerprints')
    parser.add_argument('--difficulty', choices=('normal', 'hard'), default='normal', help='Recorder preset in both arms')
    parser.add_argument('--candidate-difficulty', choices=('normal', 'hard'), help='Override the recorder preset in the candidate arm')
    parser.add_argument('--opening-policy', type=Path, help='also apply a frozen opening to the same recorder seat')
    parser.add_argument('--game', required=True, type=Path, help='Pinned game resources')
    parser.add_argument('--output', required=True, type=Path, help='Aggregate private JSON result')
    parser.add_argument('--partition', choices=('test', 'tune', 'train', 'development', 'all', 'independent'),
                        help='Defaults to test, or independent with --independent-inputs')
    parser.add_argument('--spawns', choices=('standard', 'recorded'), default='standard',
                        help='Use standard starts or unique game pads verified in the countdown')
    parser.add_argument('--loadouts', choices=('stock', 'recorded'), default='stock',
                        help='Use stock equipment or verified replay modules and the recorder starting rack')
    parser.add_argument('--starting-hp', choices=('modules', 'recorded-friendly'), default='modules',
                        help='Use module-derived HP or require corroborated pre-battle HP for every friendly seat')
    parser.add_argument('--seed', type=int, default=271828)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args(argv)
    if args.position_report and not args.position_policy:
        parser.error('--position-report requires --position-policy')
    if args.independent_inputs and args.position_policy and not args.position_report:
        parser.error('Supply --position-report to verify this independent comparison against the original training report')
    if not (args.model or args.position_policy or args.opening_policy or
            (args.candidate_difficulty and args.candidate_difficulty != args.difficulty)):
        parser.error('Supply a candidate model or a different candidate difficulty')
    try:
        paths, split, model, digest, report_digest = _frozen_inputs(
            args.inputs, args.report, args.model, include_report_digest=True)
        independent = _manifest_paths(args.independent_inputs) if args.independent_inputs else None
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    game = resolve_resource_root(args.game)
    inputs = [args.inputs, args.independent_inputs, args.report, args.model, args.opening_policy, args.position_policy,
              args.position_report, *paths, *(independent or [])]
    sources = {Path(p).resolve() for p in inputs if p}
    if args.output.resolve() in sources or (args.output.exists() and any(
            source.exists() and args.output.samefile(source) for source in sources)):
        parser.error('Output must be separate from inputs')
    opening = None
    if args.opening_policy:
        from .bot_opening import OpeningPolicy
        with args.opening_policy.open('rb') as f:
            data = f.read(4097)
        opening = OpeningPolicy.from_bytes(data)
        opening_digest = sha256(data).hexdigest()
    position = None
    if args.position_policy:
        try:
            position, position_digest, provenance = _position_input(
                args.position_policy, args.position_report, args.report, split, expected_report_digest=report_digest)
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))
    try:
        result = evaluate(game, model, paths, split, partition=args.partition, seed=args.seed, jobs=args.jobs,
                          opening=opening, loadouts=args.loadouts, spawns=args.spawns, position=position, difficulty=args.difficulty,
                          candidate_difficulty=args.candidate_difficulty, independent_paths=independent, starting_hp=args.starting_hp,
                          progress=lambda current, total: print(f'Completed {current}/{total} matched pairs.', flush=True))
    except (OSError, KeyError, ValueError, ReplayError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    if independent is not None:
        result['independent_evidence']['training_report_sha256'] = report_digest
    if digest:
        result['model_sha256'] = digest
    if opening:
        result['opening_sha256'] = opening_digest
    if position:
        result['position_sha256'] = position_digest
        result['position_training_report_sha256'] = provenance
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
