"""Resume a local Blitz training run for a wall-clock budget, then evaluate three frozen checkpoints."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import signal

from . import neural_blitz_combat_eval as evaluation
from . import neural_blitz_combat_train as training
from .bot_elo_series import _run_lock, _save
from .connection import atomic_write
from .map_catalog import load_map_spec


LEGACY_FORMAT = 'solbreaker-blitz-combat-night-v1'
FORMAT = 'solbreaker-blitz-combat-night-v2'


def _read(path):
    return json.loads(path.read_bytes())


def _fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def _map_identity(game, key):
    spec = load_map_spec(game, key)
    return {'geometry': _fingerprint(spec.geometry_path), 'heightmap': _fingerprint(spec.heightmap_path)}


def _design(run, hours, maps, seeds, lineups):
    source = _read(run/'plan.json')
    if source.get('format') != training.FORMAT or not (run/'state.json').is_file():
        raise ValueError('The training run must already be initialized')
    if not math.isfinite(hours) or hours <= 0 or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Supply a positive time budget and distinct evaluation seed tags')
    cases = [evaluation.plan(maps, s, lineups) for s in seeds]
    room_seeds = {c['seed'] for cohort in cases for c in cohort}
    if len(room_seeds) != len(maps)*len(seeds):
        raise ValueError('Eval seed tags produced an overlapping case')
    game = Path(source['game'])
    trained = [_map_identity(game,k) for k in source['maps']]
    held = {k:_map_identity(game,k) for k in maps}
    for key in maps:
        current = held[key]
        if any(any(current[f]==old[f] for f in current) for old in trained):
            raise ValueError('Evaluation must use distinct physical map geometry outside the training maps')
        trained.append(current)
    design = dict(format=FORMAT, run=str(run), training_plan_sha256=_fingerprint(run/'plan.json'),
                game=str(game), hours=hours, maps=list(maps), seeds=list(seeds), lineups=lineups,
                evaluation_geometry=held,
                cases_sha256=evaluation._digest(cases),
                midpoint='launch update + floor((final update - launch update) / 2)',
                roles={'before':'launch','middle':'middle','after':'final'})
    state = _state(run, design)
    update, matches, ref = state['updates'], state['matches'], state['model']
    batch = source['batch']
    expected_report = f'updates/{update:06d}.json' if type(update) is int and update > 0 else None
    if (type(update) is not int or update < 0 or type(matches) is not int or matches != update * batch
            or state.get('last_report') != expected_report or not _policy_reference(ref)):
        raise ValueError('Invalid committed training boundary at launch')
    if update:
        row = _read(run / expected_report)
        if (row['first_match'], row['last_match'], row['challenger']) != ((update-1)*batch+1, matches, ref):
            raise ValueError('Checkpoint history is inconsistent at launch')
    elif ref != state['warm_start']:
        raise ValueError('Checkpoint history is inconsistent at update zero')
    digest = sha256(training.artifact(run, ref)).hexdigest()
    design['launch'] = dict(update=update, matches=matches, source=ref, sha256=digest)
    return design


def _state(run, design):
    state = _read(run/'state.json')
    if (state.get('format') != training.FORMAT
            or state.get('plan_sha256') != design['training_plan_sha256']
            or _fingerprint(run/'plan.json') != design['training_plan_sha256']):
        raise ValueError('Committed training state belongs to a different plan')
    return state


def _policy_reference(ref):
    return isinstance(ref, str) and re.fullmatch(r'artifacts/[0-9a-f]{64}\.policy\.npz', ref)


def _references(run, design, final):
    """Verify every parent from the launch checkpoint through the frozen final update."""
    launch = design['launch']
    start, ref = launch['update'], launch['source']
    batch = _read(run/'plan.json')['batch']
    if (type(start) is not int or start < 0 or launch['matches'] != start * batch
            or not _policy_reference(ref) or Path(ref).name.split('.')[0] != launch['sha256']):
        raise ValueError('Invalid launch checkpoint binding')
    if type(final) is not int or final < start + 2:
        raise ValueError('Evaluation requires at least two fully committed PPO updates after launch for a distinct midpoint')
    if start:
        anchor = _read(run/f'updates/{start:06d}.json')
        if anchor['last_match'] != launch['matches'] or anchor['challenger'] != ref:
            raise ValueError('Checkpoint history is inconsistent with the launch checkpoint')
    middle = start + (final - start) // 2
    refs = {'launch': (start, ref)}
    for i in range(start+1, final+1):
        row = _read(run/f'updates/{i:06d}.json')
        if (row['first_match'] != (i-1)*batch+1 or row['last_match'] != i*batch
                or row['behavior'] != ref or not _policy_reference(row['challenger'])):
            raise ValueError(f'Checkpoint history is inconsistent at update {i}')
        ref = row['challenger']
        if i == middle:
            refs['middle'] = (i, ref)
    refs['final'] = (final, ref)
    return batch, refs


def _pin(run, output, design, state):
    updates = state['updates']
    batch, refs = _references(run, design, updates)
    if (state['matches'] != updates*batch or state.get('last_report') != f'updates/{updates:06d}.json'
            or state['model'] != refs['final'][1]):
        raise ValueError('Committed checkpoint history is inconsistent with the final training state')
    folder = output/'checkpoints'
    folder.mkdir(exist_ok=True)
    checkpoints = {}
    for name,(index,ref) in refs.items():
        raw = training.artifact(run, ref)
        dest = folder/Path(ref).name
        if not dest.exists():
            atomic_write(dest,raw)
        digest = sha256(raw).hexdigest()
        if _fingerprint(dest) != digest:
            raise ValueError('Saved checkpoint differs from its committed artifact')
        checkpoints[name] = dict(update=index,matches=index*batch,source=ref,
                                 path=dest.relative_to(output).as_posix(),sha256=digest)
    data = dict(format=FORMAT, plan_sha256=evaluation._digest(design), checkpoints=checkpoints)
    _save(output/'frozen.json', data)
    return data


def _paths(output, design, frozen):
    roles = design['roles']
    if (frozen.get('format') != design['format'] or frozen.get('plan_sha256') != evaluation._digest(design)
            or set(frozen.get('checkpoints', {})) != set(roles.values())):
        raise ValueError('Frozen checkpoints do not belong to the overnight plan')
    if design['format'] == FORMAT:
        checkpoints = frozen['checkpoints']
        batch, refs = _references(Path(design['run']), design, checkpoints['final']['update'])
        for role, (index, ref) in refs.items():
            row = checkpoints[role]
            if (row['update'], row['matches'], row['source']) != (index, index*batch, ref):
                raise ValueError('Frozen checkpoint differs from the verified overnight update history')
    paths = {}
    for role,r in frozen['checkpoints'].items():
        digest=r['sha256']
        if (not re.fullmatch(r'[0-9a-f]{64}',digest) or r['path'] != f'checkpoints/{digest}.policy.npz'
                or r['source'] != f'artifacts/{digest}.policy.npz'):
            raise ValueError('Invalid frozen checkpoint binding')
        paths[role]=output/r['path']
        if _fingerprint(paths[role])!=digest:
            raise ValueError('Frozen checkpoint changed on disk')
    return paths


def night(run, output, *, hours=None, maps=None, seeds=None, lineups=None, workers=2,
          evaluate_only=False):
    run, output = Path(run).resolve(), Path(output).resolve()
    if (not run.is_dir() or output.is_relative_to(run) or run.is_relative_to(output)
            or not 1 <= workers <= 32):
        raise ValueError('Use an initialized run, a separate output directory and 1–32 workers')
    game = Path(_read(run/'plan.json')['game']).resolve()
    is_original = next((p for p in (game,*game.parents) if p.suffix.lower()=='.app'),game)
    if output.is_relative_to(is_original):
        raise ValueError('Use an output directory outside the game installation')
    output.mkdir(exist_ok=True,parents=True)
    with _run_lock(output):
        plan_path, pin_path = output/'night-plan.json', output/'frozen.json'
        if evaluate_only:
            if not plan_path.exists() or hours is not None:
                raise ValueError('--evaluate-only requires a saved schedule and no training budget')
            design = _read(plan_path)
            if (design.get('format') not in (FORMAT, LEGACY_FORMAT) or design['run'] != str(run)
                    or _fingerprint(run/'plan.json')!=design['training_plan_sha256']
                    or maps is not None and list(maps)!=design['maps']
                    or seeds is not None and list(seeds)!=design['seeds']
                    or lineups is not None and lineups!=design['lineups']):
                raise ValueError('Resume evaluation with the original saved schedule')
            if design['format'] == LEGACY_FORMAT and not pin_path.exists():
                raise ValueError('Legacy schedule has no frozen comparison or recorded launch checkpoint')
        else:
            if plan_path.exists() or any(p.name!='.elo-series.lock' for p in output.iterdir()):
                raise ValueError('Existing night output; resume with --evaluate-only or use a new directory')
            if hours is None or not maps or not seeds:
                raise ValueError('Supply --hours, --maps and --seeds before starting training')
            # Never initialize a second trainer inside an active experiment.
            with _run_lock(run):
                design = _design(run,hours,maps,seeds,lineups if lineups is not None else 2)
                _save(plan_path, design)
            training.main(['resume','--run',str(run),'--hours',str(hours),'--workers',str(workers)])

        if pin_path.exists():
            frozen = _read(pin_path)
        else:
            with _run_lock(run):
                state = _state(run,design)
                if not evaluate_only and (state.get('stage') != 'budget-complete' or (run/'stop-request').exists()):
                    print('Training stopped; evaluation requires an explicit --evaluate-only.',flush=True)
                    return None
                frozen = _pin(run,output,design,state)
        paths = _paths(output,design,frozen)
        summaries = {}
        for seed in design['seeds']:
            if not evaluate_only and (run/'stop-request').exists():
                print('Stop requested; remaining evaluation can resume with --evaluate-only.',flush=True)
                return None
            folder = output/f'eval-{seed}'
            report = evaluation.evaluate(game, paths[design['roles']['before']], paths['final'], folder, middle=paths['middle'],
                                         maps=design['maps'],seed=seed,lineups=design['lineups'],workers=workers)
            summaries[str(seed)] = dict(path=(folder/'results.json').relative_to(output).as_posix(),
                                        result_sha256=_fingerprint(folder/'results.json'), arms=report['arms'])
        summary = dict(format=FORMAT, frozen_sha256=_fingerprint(pin_path),
                       roles=design['roles'], seeds=summaries)
        _save(output/'results.json',summary)
        return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--hours',type=float)
    parser.add_argument('--maps',nargs='+')
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--lineups',type=int,choices=(1,2))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args(argv)
    # SIGINT/SIGTERM during training are handled by the trainer at a committed
    # boundary. During evaluation propagate interrupts to the evaluator's cleanup.
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    previous={s:signal.signal(s,interrupt) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        night(**vars(args))
    finally:
        for s,handler in previous.items():
            signal.signal(s,handler)


if __name__=='__main__':
    main()
