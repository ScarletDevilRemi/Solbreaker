"""Publish the independently checked overnight Blitz scorecards and a preselected native recording."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

from . import neural_blitz_combat_eval as evaluation
from . import neural_blitz_combat_night as night_run
from .bot_elo import GameResult, rate_ladder
from .bot_elo_series import _run_lock, _save
from .connection import atomic_write


FORMAT = 'solbreaker-blitz-combat-morning-v1'
ARMS = ('stock', 'uniform', 'before', 'after', 'middle')
DISPLAY = dict(stock='Stock', uniform='Uniform legal choice', before='Launch checkpoint',
               middle='Middle checkpoint', after='Final checkpoint')


def read(path):
    return json.loads(path.read_bytes())


def prepare(night, output):
    """Register the first declared final game before looking at any game scorecards."""
    night, output = Path(night).resolve(), Path(output).resolve()
    plan = read(night/'night-plan.json')
    if plan['format'] != night_run.FORMAT or plan['roles'] != dict(before='launch', middle='middle', after='final'):
        raise ValueError('Expected an overnight study with frozen launch, middle and final roles')
    source = Path(plan['run']).resolve()
    game = Path(plan['game']).resolve()
    installation = next((p for p in (game,*game.parents) if p.suffix.lower()=='.app'),game)
    if (any(output.is_relative_to(p) for p in (night, source, installation))
            or any(p.is_relative_to(output) for p in (night, source, installation))):
        raise ValueError('Use a separate morning output directory')
    cohorts = [evaluation.plan(plan['maps'], seed, plan['lineups']) for seed in plan['seeds']]
    if evaluation._digest(cohorts) != plan['cases_sha256']:
        raise ValueError('Scheduled native assignments differ from the night plan')
    design = dict(format=FORMAT, night_plan_sha256=night_run._fingerprint(night/'night-plan.json'),
                  night=str(night), case_count=sum(map(len, cohorts)), sample=dict(seed_tag=plan['seeds'][0],
                  index=0, case=cohorts[0][0], arm='after'),
                  elo_unit='One equally weighted map and native seed, combining both lineups and reciprocal spawns.',
                  elo_anchor=100, elo_scale=400, confidence=.95)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'report-plan.json'
    with _run_lock(output):
        if path.exists():
            if read(path) != design:
                raise ValueError('Morning directory belongs to a different assessment')
        elif any(p.name != '.elo-series.lock' for p in output.iterdir()):
            raise ValueError('Register in an empty morning output directory')
        else:
            _save(path, design)
    return design


def _cohort(folder, cases, hashes, summary):
    protocol = read(folder/'plan.json')
    arms = protocol['arms']
    if (protocol['format'] != evaluation.FORMAT or protocol['cases'] != cases
            or arms != list(ARMS) or protocol['models'] != hashes
            or protocol['opponent'] != 'stock' or protocol['greedy_neural'] is not True):
        raise ValueError('Evaluation belongs to different assignments, models or opponents')
    pin = evaluation._digest(protocol)
    rows = []
    for case in cases:
        for arm in arms:
            row = read(folder/f'room-{len(rows):04}.json')
            evaluation._validate(row, arm, case, hashes.get(arm), pin)
            rows.append(row)
    path = folder/'results.json'
    recomputed = dict(protocol_sha256=pin, **evaluation.summarize(rows,cases,arms))
    if (night_run._fingerprint(path) != summary['result_sha256'] or read(path) != recomputed
            or summary['arms'] != recomputed['arms'] or summary['path'] != f'{folder.name}/results.json'):
        raise ValueError('Sealed cohort totals differ from the room receipts')
    return rows


def _totals(rows):
    counts = Counter()
    for row in rows:
        counts.update(evaluation._metrics(row))
    n = len(rows)
    return dict(games=n, **{k:counts[k] for k in evaluation.METRICS},
                mean_damage=counts['damage']/n, mean_shots=counts['shots']/n)


def _ratings(rows):
    grouped = defaultdict(list)
    for r in rows:
        c = r['case']
        grouped[c['map'],c['seed']].append(r)
    games = [GameResult(f'{m}/{s}', 'final', 'stock', r['score'])
             for (m,s), group in grouped.items() for r in group]
    return rate_ladder(games, anchor_rating=100, confidence=.95)['ratings']['final']['vs_anchor']


def _training(run, launch, final):
    read_plan = read(run/'plan.json')
    batch = read_plan['batch']
    periods = {'whole_run':Counter(), 'since_launch':Counter()}
    for index in range(1, final+1):
        report = read(run/f'updates/{index:06d}.json')
        rooms = report['rooms']
        counts = Counter()
        for offset, r in enumerate(rooms):
            side = r['side']
            outcome = 'draws' if r['winner']==0 else 'wins' if r['winner']==side else 'losses'
            expected_case = night_run.training._case(read_plan, (index-1)*batch+offset,'training')
            case = dict(map=expected_case['map_key'], seed=expected_case['seed'],
                        lineup=expected_case['lineup'], side=expected_case['side'])
            if (r['case'] != case or r['sampled'] is not True or r['winner'] != r['native']['winner']
                    or r['teams'] != r['native']['teams'] or r['behavior_sha256'] != Path(report['behavior']).name.split('.')[0]):
                raise ValueError('Training game disagrees with its case, checkpoint or scorecard')
            counts[outcome] += 1
            counts['team_damage'] += r['teams'][str(side)]['damage']
            counts['native_seconds'] += r['native']['seconds']
        if (len(rooms)!=batch or report['first_match'] != (index-1)*batch+1 or report['last_match'] != index*batch
                or any(counts[k]!=report[k] for k in ('wins','draws','losses'))):
            raise ValueError('Training W/D/L or update boundary failed verification')
        counts.update(games=len(rooms), updates=1, simulation_s=report['simulation_s'], learning_s=report['learning_s'])
        periods['whole_run'].update(counts)
        if index>launch:
            periods['since_launch'].update(counts)
    return {key:{field:values[field] for field in ('games','updates','wins','draws','losses','team_damage',
                                                 'native_seconds','simulation_s','learning_s')}
            for key,values in periods.items()}


def audit(night, design):
    plan = read(night/'night-plan.json')
    if design['night_plan_sha256'] != night_run._fingerprint(night/'night-plan.json'):
        raise ValueError('Overnight plan changed after sample registration')
    frozen, complete = read(night/'frozen.json'), read(night/'results.json')
    run = Path(plan['run'])
    if (complete['format'] != plan['format'] or complete['roles'] != plan['roles']
            or night_run._fingerprint(run/'plan.json') != plan['training_plan_sha256']
            or complete['frozen_sha256'] != night_run._fingerprint(night/'frozen.json')
            or set(complete['seeds']) != {str(s) for s in plan['seeds']}):
        raise ValueError('Night completion does not bind the scheduled checkpoints and seeds')
    night_run._paths(night, plan, frozen)
    checkpoints = frozen['checkpoints']
    hashes = {arm:checkpoints[role]['sha256'] for arm,role in plan['roles'].items()}
    rows, cases, receipts = [], [], {}
    for seed in plan['seeds']:
        subset = evaluation.plan(plan['maps'], seed, plan['lineups'])
        folder = night/f'eval-{seed}'
        cohort = _cohort(folder, subset, hashes, complete['seeds'][str(seed)])
        cases.extend(subset)
        rows.extend(cohort)
        receipts[str(seed)] = evaluation._digest([row['receipt_sha256'] for row in cohort])
    combined = evaluation.summarize(rows, cases, ARMS)
    post = [r for r in rows if r['arm']=='after']
    breakdown = []
    for m in plan['maps']:
        for side in (1,2):
            group = [r for r in rows if r['case']['map']==m and r['case']['candidate_side']==side]
            by_arm = {arm:_totals([r for r in group if r['arm']==arm]) for arm in ('after','before','stock')}
            breakdown.append(dict(map=m, side=side, final=by_arm['after'], launch=by_arm['before'], stock=by_arm['stock']))
    sample = post[0]
    if sample['case'] != design['sample']['case'] or len(post)!=design['case_count']:
        raise ValueError('Final sample selection differs from the prospective assignment')
    return dict(format=FORMAT, plan_sha256=evaluation._digest(design), sealed_results_sha256=night_run._fingerprint(night/'results.json'),
                checkpoint_sha256=hashes, checkpoint_matches={k:r['matches'] for k,r in checkpoints.items()},
                room_receipt_sets_sha256=receipts, evaluation_games=len(rows), arms=combined['arms'],
                after_minus=combined['paired'], final_by_map_side=breakdown, final_elo=_ratings(post),
                training=_training(run,checkpoints['launch']['update'],checkpoints['final']['update']),
                sample=dict(**design['sample'], receipt_sha256=sample['receipt_sha256'],
                            outcome={0:'loss', .5:'draw', 1:'win'}[sample['score']], finish=sample['finish'],
                            seconds=sample['seconds'], damage=sample['teams'][str(sample['case']['candidate_side'])]['damage']))


def _wdl(row):
    return f"{row['wins']} / {row['draws']} / {row['losses']}"


def _rating(number):
    return 'open' if number is None else f'{number:,.1f}'


def markdown(data):
    final = data['arms']['after']
    prefix = data['checkpoint_matches']
    rating = data['final_elo']
    point = 'Unbounded at this observed score' if rating['rating'] is None else _rating(rating['rating'])
    case = data['sample']['case']
    lines = [
        '# Overnight Blitz results', '',
        f"The final checkpoint at {prefix['final']:,} training games finished **{_wdl(final)} wins / draws / losses** "
        f"against stock, averaging **{final['team_damage_per_game']:,.0f} team damage**. "
        f"It played {final['games']} of the {data['evaluation_games']} evaluation games.", '',
        '## Matched evaluation', '',
        '| Controller | Games | W / D / L | Damage/game | Shots/game | Win by elimination / capture |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for arm in ('stock','uniform','before','middle','after'):
        row = data['arms'][arm]
        lines.append(f"| {DISPLAY[arm]} | {row['games']} | {_wdl(row)} | {row['team_damage_per_game']:,.0f} | "
                     f"{row['shots']/row['games']:.1f} | {row['elimination_wins']} / {row['capture_wins']} |")
    lines += ['', f"The launch, middle and final models were frozen at {prefix['launch']:,}, {prefix['middle']:,} and "
              f"{prefix['final']:,} matches. All controllers faced stock under the same native assignments. "
              "Each model used its most likely legal action.", '',
              '## Final model by map and spawn side', '',
              '| Map | Side | Games per arm | Final W / D / L | Launch W / D / L | Stock W / D / L | Final damage/game |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in data['final_by_map_side']:
        lines.append(f"| {row['map']} | {row['side']} | {row['final']['games']} | {_wdl(row['final'])} | "
                     f"{_wdl(row['launch'])} | {_wdl(row['stock'])} | {row['final']['mean_damage']:,.0f} |")
    lines += ['', '## Outcome-only Elo against stock', '',
              f"**{point}**, with stock fixed at 100. The 95% interval runs from {_rating(rating['lower'])} to "
              f"{_rating(rating['upper'])}. Each of the {rating['openings']} map/seed blocks contributes one equal-weight "
              "mean across its two spawn sides and all scheduled lineups. A win scores one point and a draw half a point. "
              "The interval assumes independent seed blocks within the scheduled maps. These maps give limited evidence "
              "about performance across the wider map catalog.", '', '## Training', '',
              '| Period | Matches | Updates | Sampled W / D / L | Damage/game | Simulation wall time | PPO wall time |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, label in (('since_launch','Since overnight launch'), ('whole_run','Including inherited pilot')):
        row = data['training'][key]
        lines.append(f"| {label} | {row['games']:,} | {row['updates']} | {_wdl(row)} | {row['team_damage']/row['games']:,.0f} "
                     f"| {row['simulation_s']/3600:.2f} h | {row['learning_s']/60:.2f} min |")
    lines += ['', 'Wall times sum the measured simulation and optimizer stages of committed updates. Training sampled actions '
              'and used the scheduled opponent mix. The evaluation above used fixed weights and separate native seeds.', '',
              '## Recorded sample', '',
              f"The first scheduled final assignment was selected in advance. On {case['map']} the final team played side "
              f"{case['candidate_side']}, lineup {case['lineup']}, and recorded a {data['sample']['outcome']} after "
              f"{data['sample']['seconds']:.1f} seconds with {data['sample']['damage']:,} team damage. "
              "The recording repeats this scored game and contributes no additional result.", '',
              '[Open the recorded match](sample/index.html) · [Verified results and digests](results.json)', '']
    return '\n'.join(lines)


def finalize(night, output):
    from .neural_blitz_combat_replay import record_evaluation
    from .neural_blitz_combat_viewer import build_viewer

    design = prepare(night,output)
    night, output = Path(night).resolve(), Path(output).resolve()
    with _run_lock(output):
        result = audit(night, design)
        rec = output/'sample'
        folder = night/f"eval-{design['sample']['seed_tag']}"
        game = Path(read(night/'night-plan.json')['game'])
        recorded = record_evaluation(folder,rec,arm='after',case_index=0,game=game)
        if (recorded['arm'] != 'after' or recorded['case_index'] != 0 or recorded['case'] != result['sample']['case']
                or recorded['policy_sha256'] != result['checkpoint_sha256']['after']
                or recorded['receipt_sha256'] != result['sample']['receipt_sha256']):
            raise ValueError('Recorded sample does not match the final preselected room')
        previous = output/'results.json'
        viewer_path = rec/'index.html'
        if not previous.exists() or not viewer_path.is_file():
            build_viewer(rec,game=game)
        result['recording_manifest_sha256'] = night_run._fingerprint(rec/'manifest.json')
        result['viewer_sha256'] = night_run._fingerprint(viewer_path)
        if previous.exists() and read(previous) != result:
            raise ValueError('Morning results or verified recording differ from their published digests')
        # Completion marker is published after the viewer and human-readable output.
        atomic_write(output/'README.md', markdown(result).encode())
        _save(previous,result)
    return result


def notify_macos(output):
    """Request one local Notification Center banner for the published result."""
    output = Path(output)
    with _run_lock(output):
        path = output/'results.json'
        result = read(path)
        digest = night_run._fingerprint(path)
        if result['format'] != FORMAT or not (output/'README.md').is_file():
            raise ValueError('Missing completed morning report')
        marker = output/'notification.json'
        if marker.exists():
            previous = read(marker)
            if previous['result_sha256'] != digest:
                raise ValueError('Notification receipt belongs to a different result')
            if previous['status'] != 'failed':
                return previous
        final = result['arms']['after']
        message = (f"Final vs stock: {final['wins']} wins, {final['draws']} draws, {final['losses']} losses. "
                   f"Mean team damage {final['team_damage_per_game']:,.0f} per game.")
        receipt = dict(result_sha256=digest, status='attempting', time=time.time())
        _save(marker,receipt)
        # An interrupted or timed-out submission has uncertain delivery; never duplicate it on resume.
        try:
            if sys.platform != 'darwin':
                raise OSError('Local Notification Center requires macOS')
            script = ('function run(argv) { const app = Application.currentApplication(); '
                      'app.includeStandardAdditions = true; '
                      'app.displayNotification(argv[0], {withTitle: "Solbreaker overnight results"}); }')
            subprocess.run(['/usr/bin/osascript','-l','JavaScript','-e',script,message], check=True, capture_output=True,
                           text=True, timeout=10)
            receipt['status'] = 'submitted'
        except subprocess.TimeoutExpired:
            receipt.update(status='unconfirmed', error='Notification request timed out')
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = exc.stderr.strip() if isinstance(exc,subprocess.CalledProcessError) and exc.stderr else str(exc)
            receipt.update(status='failed', error=detail[:400])
        _save(marker,receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--night',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--notify-macos',action='store_true',help='Request a local macOS notification after publication')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare',action='store_true',help='Register the sample selection and return')
    mode.add_argument('--wait',action='store_true',help='Wait for the scheduled evaluation before publishing')
    args = parser.parse_args(argv)
    if args.prepare and args.notify_macos:
        parser.error('--notify-macos requires publication')
    design = prepare(args.night,args.output)
    if args.prepare:
        print(f"Registered {design['case_count']} final-v-stock assignments and the first scheduled sample.",flush=True)
        return
    seal = args.night/'results.json'
    if args.wait:
        run = Path(read(args.night/'night-plan.json')['run'])
        while not seal.exists():
            if read(run/'state.json').get('stage') in ('failed','stopped'):
                raise RuntimeError('Training stopped before the evaluation seal; resume the scheduled night before publishing')
            time.sleep(30)
    if not seal.is_file():
        raise ValueError('Scheduled evaluation has not completed; use --wait or run after completion')
    result = finalize(args.night,args.output)
    print(f"Verified {result['evaluation_games']} room receipts. Report: {args.output/'README.md'}",flush=True)
    if args.notify_macos:
        try:
            receipt = notify_macos(args.output)
            detail = f" ({receipt['error']})" if 'error' in receipt else ''
            print(f"Local notification {receipt['status']}{detail}",flush=True)
        except (OSError, KeyError, ValueError) as exc:
            print(f"Report published. Local notification status unavailable: {exc}",file=sys.stderr,flush=True)


if __name__ == '__main__':
    main()
