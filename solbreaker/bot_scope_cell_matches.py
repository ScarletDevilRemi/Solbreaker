"""Evaluate a frozen local screen-region teacher against stock on matched Tier X openings."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

from .bot_elo_series import _run_lock, _save, _source
from .bot_scope_cells import CellScope, fit_regions, verify_replayed_cases
from .bot_scope_evaluation import ContactAudit, load_openings, read, summary, validate
from .bot_scope_policy import install_scope_policy
from .neural_tank_rooms import digest, play


def checked_model(model_path, source_path, plan):
    model = read(model_path)
    source = read(source_path)
    study = read(model_path.parent / 'plan.json')
    fit = source['fit_games']
    signature = digest(source_path)
    if (model['format'] != 'solbreaker-anonymous-game-screen-regions-v1' or
            model['source_plan_sha256'] != signature or study['source_sha256'] != signature or
            study['fit_games'] != fit or study['cases'] != source['cases'] or
            model['fit_cases'] != source['cases'][:fit]):
        raise ValueError('Frozen screen-region model does not match its calibration schedule')
    version = digest(Path(plan['game_resources']) / 'Data/version.txt.dvpl')
    if version != source['game_version_sha256'] or version != model['game_version_sha256']:
        raise ValueError('Frozen model and native evaluation use different game resources')
    seen = {(c['map'], c['seed']) for c in source['cases']}
    if any((c['map'], c['seed']) in seen for c in plan['cases']):
        raise ValueError('Screen-region study overlaps an evaluation map and seed')
    receipts = [read(model_path.parent/'games'/f'{i:03}.json') for i in range(fit)]
    if ([r['case'] for r in receipts] != model['fit_cases'] or fit_regions(receipts) != model['groups'] or
            verify_replayed_cases(receipts, source_path.parent/'feedback-games') != fit):
        raise ValueError('Frozen regional probabilities do not reproduce from the scheduled game receipts')
    return model['groups'], version


def play_case(game, case, archive, mode, groups):
    policy = audit = None

    def start(director, _entries):
        nonlocal policy, audit
        cells = CellScope(groups)
        director.arena.bot_scope_evidence = cells
        policy = install_scope_policy(director, case['side'], mode)
        policy.view = cells.view
        audit = ContactAudit(director, case['side'])

    begin = time.monotonic()
    game = play((game, case, 'teacher', archive), on_start=start)
    return dict(arm=mode, game=game, contacts=audit.report(), scope=policy.activity(),
                elapsed_seconds=time.monotonic()-begin)


def isolated(task):
    result = subprocess.run([sys.executable, '-m', 'solbreaker.bot_scope_cell_matches', '--worker'],
                            input=json.dumps(task), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Native region match failed ({result.returncode}): {result.stderr[-2400:]}')
    return json.loads(result.stdout)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True, help='Frozen incumbent game scorecards')
    parser.add_argument('--audited-controls', type=Path, required=True, help='v2 native incumbent projectile receipts')
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Choose a positive worker count')
    plan, refs = load_openings(args.plan, args.controls)
    groups, version = checked_model(args.model, args.source_plan, plan)
    control_protocol = read(args.audited_controls / 'protocol.json')
    common_sources = _source(['arena.py','ballistics.py','bot_ai.py','bot_elo_matches.py',
                              'neural_tank_rooms.py','bot_scope_evaluation.py'])
    if (control_protocol['format'] != 'solbreaker-local-cue-matches-v2' or
            control_protocol['plan_sha256'] != digest(args.plan) or control_protocol['game_version_sha256'] != version or
            any(control_protocol['source_sha256'].get(k) != v for k,v in common_sources.items())):
        raise ValueError('Archived control receipts use a different source, game build or schedule')
    rows = []
    control_files = []
    for i, ref in enumerate(refs,1):
        path = args.audited_controls/f'control-{i:02}.json'
        row = read(path)
        if row['index'] != i or row['arm'] != 'control' or row['scope'] is not None:
            raise ValueError('Missing unmodified incumbent audit for opening')
        validate(row, ref)
        control_files.append(digest(path))
        rows.append(row)
    modes = ['aim_only','aim_then_wait']
    spec = dict(format='solbreaker-screen-region-matches-v1', plan_sha256=digest(args.plan),
                arms=modes, audited_control_sha256=control_files, source_plan_sha256=digest(args.source_plan),
                game_version_sha256=version, model_sha256=digest(args.model),
                study_heldout=read(args.model.parent/'heldout.json'),
                source_sha256={**common_sources, **_source(['bot_scope_policy.py','bot_scope_view.py',
                                'bot_scope_cells.py','bot_scope_cell_matches.py','neural_tank_board_teacher.py'])})
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with _run_lock(out):
        protocol = out/'protocol.json'
        if protocol.exists() and read(protocol) != spec:
            raise ValueError('Output contains a different protocol')
        _save(protocol,spec)
        with ThreadPoolExecutor(args.workers) as pool:
            tasks = {}
            for i, case in enumerate(plan['cases'],1):
                for arm in modes:
                    path = out/f'{arm}-{i:02}.json'
                    if path.exists():
                        row = read(path)
                        if row['arm'] != arm or row['index'] != i:
                            raise ValueError('Saved game has the wrong opening or arm')
                        validate(row, refs[i-1])
                        rows.append(row)
                    else:
                        args_game = (plan['game_resources'], case, plan['teacher'], arm, groups)
                        tasks[pool.submit(isolated,args_game)] = (i,arm,path)
            for future in as_completed(tasks):
                i, arm, path = tasks[future]
                row = dict(future.result(), index=i)
                validate(row, refs[i-1])
                _save(path,row)
                rows.append(row)
                print(f"{arm} game {i}: {row['game']['outcome']}, "
                      f"{row['scope']['counts'].get('scope_accepted_shots',0)} scope-accepted shots", flush=True)
        rows.sort(key=lambda r:(r['index'],r['arm']))
        result = summary(rows,refs)
        result['protocol_sha256'] = digest(protocol)
        result['model_sha256'] = spec['model_sha256']
        _save(out/'results.json',result)
        print(out/'results.json',flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        print(json.dumps(play_case(*json.load(sys.stdin)), allow_nan=False))
    else:
        run()
