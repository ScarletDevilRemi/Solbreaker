"""Compare repeated recorder-seat simulations against each original player scorecard once."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from .connection import atomic_write


ARMS = ('human', 'stock', 'learned')


def _settings(report):
    if report['schema'] != 2:
        raise ValueError('The comparison requires version 2 direct-hit scorecards')
    settings = {
        **{key: report[key] for key in ('room_minutes', 'loadouts', 'difficulty', 'candidate_difficulty')},
        'spawns': report.get('spawns', 'standard'),
        **{key: report.get(key) for key in ('model_sha256', 'opening_sha256', 'position_sha256')},
    }
    if report.get('starting_hp', 'modules') != 'modules':
        if report['starting_hp'] != 'recorded-friendly':
            raise ValueError('Unknown starting HP source')
        settings['starting_hp'] = report['starting_hp']
    if report.get('partition') == 'independent':
        proof = report['independent_evidence']
        cards = report['scorecards']
        digest = sha256('\n'.join(sorted(row['group'] for row in cards)).encode()).hexdigest()
        if (any(row['partition'] != 'independent' for row in cards) or proof['independent_matches'] != len(cards)
                or proof['independent_groups_sha256'] != digest or proof['original_matches'] < 1
                or not proof['original_split_sha256']):
            raise ValueError('Independent scorecards differ from their verified replay set')
        settings['independent_evidence'] = proof
        settings['position_training_report_sha256'] = report.get('position_training_report_sha256')
    elif any(row['partition'] == 'independent' for row in report['scorecards']):
        raise ValueError('Independent scorecards require independent evaluation provenance')
    return settings


def _values(row, arm):
    seat = row[arm]
    context = row['team_context'][arm]
    return {
        **{key: seat[key] for key in ('damage', 'shots', 'hits', 'penetrations', 'kills', 'survived', 'won', 'draw')},
        'result_points': int(seat['won']) + 0.5 * int(seat['draw']),
        'team_damage_share': context['team_damage_share'],
        'team_damage_rank': context['damage_rank'],
    }


def _average(rows):
    means = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        means[key] = None if None in values else fmean(values)
    return means


def _indexed(report, section, partition):
    rows = {}
    for row in report[section]:
        if partition != 'all' and row['partition'] != partition:
            continue
        if row['group'] in rows:
            raise ValueError(f'Duplicate replay group in {section}')
        rows[row['group']] = row
    return rows


def summarize(reports, partition=None):
    if reports and partition is None:
        partition = 'independent' if reports[0].get('partition') == 'independent' else 'test'
    if not reports or partition not in ('train', 'tune', 'test', 'all', 'independent'):
        raise ValueError('Choose a partition and supply at least one matched evaluation')
    settings = _settings(reports[0])
    evidence_keys = []
    if settings['loadouts'] == 'recorded':
        evidence_keys.append('loadout_evidence')
    if settings['spawns'] == 'recorded':
        evidence_keys.append('spawn_evidence')
    if settings.get('starting_hp') == 'recorded-friendly':
        evidence_keys.append('starting_hp_evidence')
    evidence = {key: _indexed(reports[0], key, partition) for key in evidence_keys}
    originals = _indexed(reports[0], 'scorecards', partition)
    if not originals or any(rows.keys() != originals.keys() for rows in evidence.values()):
        raise ValueError('The selected partition needs scorecards and matching replay evidence')
    seeds = {}
    for report in reports:
        seed = report['seed']
        if seed in seeds:
            raise ValueError('Each evaluation must have a distinct simulator seed')
        if _settings(report) != settings:
            raise ValueError('Recorder settings or policy fingerprints differ across evaluations')
        if any(_indexed(report, key, partition) != rows for key, rows in evidence.items()):
            raise ValueError('Replay equipment, starting HP or starting-position evidence changed between runs')
        cards = _indexed(report, 'scorecards', partition)
        if cards.keys() != originals.keys():
            raise ValueError('Each seed must cover the same original games')
        for group, card in cards.items():
            orig = originals[group]
            if (any(card[key] != orig[key] for key in ('map', 'partition', 'human'))
                    or card['team_context']['human'] != orig['team_context']['human']):
                raise ValueError('Historical player, map or team evidence changed between runs')
        seeds[seed] = cards

    matches = []
    for group, card in sorted(originals.items()):
        arms = {'human': _values(card, 'human')}
        for arm in ('stock', 'learned'):
            arms[arm] = _average([_values(cards[group], arm) for cards in seeds.values()])
        matches.append(dict(group=group, map=card['map'], partition=card['partition'], seats=arms))
    means = {arm: _average([match['seats'][arm] for match in matches]) for arm in ARMS}
    return dict(schema=1, partition=partition, settings=settings, original_games=len(matches),
                simulator_seeds=sorted(seeds), room_pairs=len(matches)*len(seeds),
                simulated_battles=2*len(matches)*len(seeds),
                mean_per_original_game=means, matches=matches,
                paired_change={key: means['learned'][key] - value
                               if value is not None and means['learned'][key] is not None else None
                               for key, value in means['stock'].items()},
                scope='Each original game has equal weight. Simulated scorecards are averaged over seeds '
                      'within each game. Wins, draws and survival are fractions. Result points use one for '
                      'a win and one half for a draw. Team damage share is undefined when its team '
                      'dealt zero damage. Historical and simulated opponents differ.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluations', nargs='+', type=Path)
    parser.add_argument('--partition', choices=('train', 'tune', 'test', 'all', 'independent'),
                        help='Defaults to independent for independent evaluations and test otherwise')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in {p.resolve() for p in args.evaluations}:
        parser.error('Write the summary to a separate file')
    try:
        raw = [p.read_bytes() for p in args.evaluations]
        result = summarize([json.loads(data) for data in raw], args.partition)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    result['input_sha256'] = sorted(sha256(data).hexdigest() for data in raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, (json.dumps(result, indent=2, allow_nan=False) + '\n').encode())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
