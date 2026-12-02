"""Run a time-bounded, resumable native movement MAPPO campaign on this computer."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import time

from .bot_elo_series import _run_lock, _save
from .connection import atomic_write
from . import neural_training as training


FORMAT = 'solbreaker-search-campaign-v1'
TRAIN_MAPS = ('rudniki', 'fort', 'desert_train', 'canyon', 'pliego', 'lumber', 'skit', 'faust')
EVAL_MAPS = ('holland', 'lagoon', 'erlenberg', 'himmelsdorf')
STAGES = ('baseline', 'quarter', 'half', 'three-quarters', 'final')
FRACTIONS = dict(quarter=.25, half=.5, **{'three-quarters': .75})


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, game, founder_run, founder_ref, hours, workers, seed, *,
            target_cpu=None, games_per_update=None, learner_device=None):
    from .resource_source import resolve_resource_root
    adaptive = target_cpu is not None
    if adaptive and not 0 < target_cpu <= 100:
        raise ValueError('Target CPU must be a percentage above zero and at most 100')
    if workers is None:
        from .neural_resources import usable_cpus
        workers = min(32, usable_cpus()) if adaptive else 6
    if not math.isfinite(hours) or not 0 < hours <= 24 * 31 or not 1 <= workers <= 32:
        raise ValueError('Use a positive budget up to 31 days and 1–32 workers')
    if games_per_update is None:
        games_per_update = max(8, 2 * workers) if adaptive else 8
    if type(games_per_update) is not int or not 1 <= games_per_update <= 256:
        raise ValueError('Games per PPO update must be an integer between 1 and 256')
    if not 0 <= seed < 2**63 - 2:
        raise ValueError('Choose a nonnegative campaign seed below 2^63 − 2')
    game = resolve_resource_root(game).resolve()
    founder_run = founder_run.resolve()
    state = training.read_checkpoint(founder_run)
    if not founder_ref.endswith('.policy.npz'):
        raise ValueError('Select a frozen policy checkpoint')
    refs = dict(founder=founder_ref, position=state['position'], capture_routes=state['capture_routes'])
    blobs = {name: training._artifact(founder_run, ref) for name, ref in refs.items()}
    from .neural_ppo import NeuralPolicy
    NeuralPolicy.from_bytes(blobs['founder'], device='cpu')
    plan = dict(format=FORMAT, game=str(game), hours=hours, workers=workers, refs=refs,
                train_seed=seed, development_seed=seed + 1, confirmation_seed=seed + 2,
                train_maps=list(TRAIN_MAPS), evaluation_maps=list(EVAL_MAPS), batch=games_per_update, combat='supplies',
                gamma=1., gae_lambda=1., search_curriculum=True, learning_rate=.0001,
                evaluation_stages=list(STAGES), training_budget='absolute wall clock including downtime')
    root.mkdir(parents=True, exist_ok=True)
    with _run_lock(root):
        if any(p.name != '.elo-series.lock' for p in root.iterdir()):
            raise ValueError('Prepare requires an unused campaign directory')
        if adaptive:
            plan['target_cpu_percent'] = target_cpu
        if adaptive or learner_device is not None:
            from .neural_device_probe import select_learner_device
            calibration = select_learner_device(founder_run, requested=learner_device or 'auto',
                                                games_per_update=games_per_update)
            plan['learner_device'] = calibration['selected_device']
            _save(root/'learner-device.json', calibration)
            plan['learner_probe_sha256'] = digest(root/'learner-device.json')
        (root/'artifacts').mkdir()
        for key, ref in refs.items():
            atomic_write(root/ref, blobs[key])
        _save(root/'plan.json', plan)
    return plan


def scheduled(state, now):
    """Decide at a committed update boundary. A pending evaluation always resumes first."""
    if state.get('pending'):
        return state['pending']
    done = state['evaluations']
    if 'baseline' not in done:
        return 'baseline' if state['updates'] or now >= state['deadline'] else None
    if 'final' in done:
        return 'selection'
    duration = state['deadline'] - state['started']
    # Reserve the final evaluation and a potential two-arm fresh confirmation.
    reserve = min(duration * .15, max(duration * .02, 3.5 * done['baseline']['seconds']))
    if now >= state['deadline'] - reserve:
        return 'final'
    elapsed = (now - state['started']) / duration
    # After extended sleep or a restart, evaluate the latest due milestone only.
    for stage, fraction in reversed(tuple(FRACTIONS.items())):
        if elapsed >= fraction and stage not in done:
            if not any(other in done and later > fraction for other, later in FRACTIONS.items()):
                return stage
    return None


def utility(counts):
    return counts['wins'] + .05 * counts['draws']


def outranks(challenger, baseline):
    points = lambda c: c['wins'] + .5 * c['draws']
    return (challenger['wins'] > baseline['wins'] and utility(challenger) > utility(baseline)
            and points(challenger) > points(baseline))


def choose(evaluations):
    baseline = evaluations['baseline']['stock']
    candidates = [stage for stage in STAGES[1:] if stage in evaluations and
                  outranks(evaluations[stage]['stock'], baseline)]
    return max(candidates, key=lambda s: (evaluations[s]['stock']['wins'], utility(evaluations[s]['stock'])),
               default=None)


def record_batch(root, state):
    from .neural_search_metrics import search_metrics
    if not state['updates']:
        return
    run = root / 'training'
    batch = run / state['last_batch']
    path = batch / 'search.json'
    if path.exists():
        saved = read(path)
        if saved['checkpoint'] != state['model'] or saved['update'] != state['updates']:
            raise ValueError('Saved search evidence belongs to another committed checkpoint')
        return saved['summary']
    plan = read(batch/'plan.json')
    trajectories, receipts = training._read_games(batch, plan)
    rows = []
    for trajectory, receipt in zip(trajectories, receipts, strict=True):
        case = receipt['case']
        supplies = receipt['combat_supplies'][str(case['side'])]
        rows.append(dict(case=case, chess_score=receipt['score'], terminal_reward=float(trajectory['rewards'][-1]),
                         search=search_metrics(trajectory, state['configuration']['decision_seconds']),
                         own_supplies=supplies))
    first = [r['search']['first_observed_contact_s'] for r in rows if r['search']['first_observed_contact_s'] is not None]
    batch_summary = dict(games=len(rows), observed_contact_games=len(first), no_observed_contact_games=len(rows)-len(first),
                         median_first_contact_seconds_in_observed_games=median(first) if first else None,
                         opening_moves=sum(r['search']['opening_move_decisions'] for r in rows),
                         opening_move_opportunities=sum(r['search']['opening_legal_move_opportunities'] for r in rows),
                         consumable_uses=sum(sum(r['own_supplies']['consumable_uses'].values()) for r in rows),
                         shell_switches=sum(r['own_supplies']['shell_switches'] for r in rows))
    _save(path, dict(update=state['updates'], behavior=plan['model'], checkpoint=state['model'], summary=batch_summary,
                     games=rows))
    return batch_summary


def summary(report, arm):
    return dict(stock=report['counts'][arm+'/stock'], win_seeking=report['counts'][arm+'/incumbent'],
                stock_elo=report['ladder']['ratings'][arm]['vs_anchor'], games=report['matches'],
                provenance=report['provenance_sha256'])


class Paused(Exception):
    pass


class TrainingDeadline(Exception):
    pass


class CampaignRoomLimit:
    """Apply host load feedback per admission and publish inexpensive live telemetry."""
    def __init__(self, root, plan, state):
        from .neural_resources import CpuGovernor
        self.governor = CpuGovernor(target=plan['target_cpu_percent'] / 100.)
        self.root = root
        self.stop = root/'stop-request'
        self.state = state
        self.next_report = 0.

    def __call__(self, active, cap):
        if self.stop.exists():
            raise Paused()
        if self.state['stage'] == 'training' and time.time() >= self.state['deadline']:
            raise TrainingDeadline()
        limit = self.governor(active, cap)
        now = time.monotonic()
        if now >= self.next_report:
            _save(self.root/'resources.json', dict(self.governor.status(), phase=self.state['stage'],
                                                  worker_cap=cap, active_rooms=active, updated=time.time()))
            self.next_report = now + 5.
        return limit


def evaluate_stage(root, plan, state, stage, persist, **scheduler):
    from .neural_evaluation import evaluate
    arm = 'initial' if stage == 'baseline' else 'trained'
    folder = root / 'evaluation' / stage
    start = time.time()
    stamp = state.get('pending_since', start)
    if state.get('pending') != stage:
        stamp = start
    persist(stage='evaluating', pending=stage, pending_since=stamp)

    def progress(message):
        print(message, flush=True)
        if (root/'stop-request').exists():
            raise Paused()

    report = evaluate(plan['game'], root/'training', folder, maps=plan['evaluation_maps'],
                      seed=plan['development_seed'], workers=plan['workers'], arms=(arm,), progress=progress, **scheduler)
    result = summary(report, arm)
    baseline = state['evaluations'].get('baseline')
    if baseline and result['provenance'] != baseline['provenance']:
        raise ValueError('Development evaluation changed its transitive engine, resources or matched opening entries')
    result.update(seconds=max(0., time.time() - stamp), matches_trained=0 if arm == 'initial' else state['matches'],
                  model=report['initial_model' if arm == 'initial' else 'model'])
    state['evaluations'][stage] = result
    persist(stage='training', pending=None, pending_since=None)
    print(f"{stage} stock results {result['stock']}, model {result['model']}", flush=True)


def finish(root, plan, state, persist, **scheduler):
    from .neural_evaluation import evaluate, _pin
    selected = choose(state['evaluations'])
    founder = plan['refs']['founder']
    report = dict(development=state['evaluations'], selected=selected, confirmed=False,
                  founder=founder, retained_model=founder, confirmation=None)
    if selected:
        source = root / 'evaluation' / selected
        output = root / 'confirmation'
        output.mkdir(exist_ok=True)
        ref = state['evaluations'][selected]['model']
        _pin(source, output, ref, 'policy.npz')
        manifest = output/'checkpoints.json'
        if not manifest.exists():
            _save(manifest, dict(trained=ref))
        elif read(manifest).get('trained') != ref:
            raise ValueError('Confirmation belongs to a different frozen checkpoint')
        persist(stage='confirming', pending='selection')

        def progress(message):
            print(message, flush=True)
            if (root/'stop-request').exists():
                raise Paused()
        result = evaluate(plan['game'], root/'training', output, maps=plan['evaluation_maps'],
                          seed=plan['confirmation_seed'], workers=plan['workers'], arms=('initial','trained'),
                          progress=progress, **scheduler)
        report['confirmation'] = {a:summary(result, a) for a in ('initial','trained')}
        confirmed = outranks(result['counts']['trained/stock'], result['counts']['initial/stock'])
        report.update(confirmed=confirmed, retained_model=ref if confirmed else founder)
    _save(root/'results.json', report)
    persist(stage='complete', pending=None, finished=time.time(), pid=None)
    return state


def drive(root, *, resume=False):
    root = root.resolve()
    plan = read(root/'plan.json')
    if plan['format'] != FORMAT:
        raise ValueError('Unsupported campaign plan')
    with _run_lock(root):
        stop = root/'stop-request'
        if resume:
            stop.unlink(missing_ok=True)
        path = root/'state.json'
        now = time.time()
        state = read(path) if path.exists() else dict(plan_sha256=digest(root/'plan.json'), started=now,
            deadline=now+plan['hours']*3600, stage='prepared', matches=0, updates=0, evaluations={}, pending=None)
        if state['plan_sha256'] != digest(root/'plan.json'):
            raise ValueError('Campaign plan changed')
        if state['stage'] == 'complete':
            return state

        def persist(**changes):
            state.update(changes, updated=time.time())
            _save(path, state)
        if stop.exists():
            persist(stage='paused')
            return state
        run = root/'training'
        scheduler = {}
        if 'target_cpu_percent' in plan:
            scheduler['room_limit'] = CampaignRoomLimit(root, plan, state)

        def committed(checkpoint):
            latest_search = record_batch(root, checkpoint)
            persist(matches=checkpoint['matches'], updates=checkpoint['updates'], model=checkpoint['model'],
                    outcomes=checkpoint['outcomes'], timing=checkpoint.get('timing'), latest_search=latest_search)
            return stop.exists() or scheduled(state, time.time()) is not None

        try:
            persist(stage='initializing', pid=os.getpid(), error=None)
            if 'learner_probe_sha256' in plan and digest(root/'learner-device.json') != plan['learner_probe_sha256']:
                raise ValueError('Saved learner-device calibration changed')
            if not (run/'state.json').exists():
                cfg = dict(seed=plan['train_seed'], maps=plan['train_maps'], games_per_update=plan['batch'],
                           learning_rate=plan['learning_rate'], gamma=plan['gamma'], gae_lambda=plan['gae_lambda'],
                           search_curriculum=plan['search_curriculum'], combat_controller=plan['combat'],
                           frozen_neural_opponent='greedy', initial_policy=root/plan['refs']['founder'],
                           position_path=root/plan['refs']['position'], capture_route_path=root/plan['refs']['capture_routes'])
                if 'learner_device' in plan:
                    cfg['device'] = plan['learner_device']
                training.train(plan['game'], run, updates=0, **cfg)
            committed(training.read_checkpoint(run))
            while not stop.exists():
                stage = scheduled(state, time.time())
                if stage == 'selection':
                    return finish(root, plan, state, persist, **scheduler)
                if stage:
                    evaluate_stage(root, plan, state, stage, persist, **scheduler)
                else:
                    persist(stage='training')
                    try:
                        training.train(plan['game'], run, resume=True, workers=plan['workers'], on_commit=committed,
                                       progress=lambda s: print(s, flush=True), **scheduler)
                    except TrainingDeadline:
                        # The latest committed weights remain playable even if a starved batch is incomplete.
                        continue
            persist(stage='paused', pid=None)
        except (Paused, KeyboardInterrupt):
            stop.touch()
            persist(stage='paused', pid=None)
        except Exception as exc:
            persist(stage='failed', pid=None, error=f'{type(exc).__name__}: {exc}')
            raise
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('prepare','start','run','resume','stop','status'):
        sub = commands.add_parser(name)
        sub.add_argument('--campaign', type=Path, required=True)
        if name in ('prepare','start'):
            sub.add_argument('--game', type=Path, required=True)
            sub.add_argument('--founder-run', type=Path, required=True)
            sub.add_argument('--founder-ref', required=True)
            sub.add_argument('--hours', type=float, default=24.)
            sub.add_argument('--workers', type=int, help='Concurrent room ceiling. Defaults to 6, or available cores in adaptive mode (up to 32).')
            sub.add_argument('--target-cpu', type=float, metavar='PERCENT',
                             help='Aim for this percentage of total system CPU while collecting native games.')
            sub.add_argument('--games-per-update', type=int,
                             help='Freeze the PPO batch size. Defaults to 8, or twice the adaptive room ceiling (minimum 8).')
            sub.add_argument('--learner-device', choices=('auto','cpu','mps','cuda'),
                             help='PPO device. Adaptive mode benchmarks auto by default when archived experience is available.')
            sub.add_argument('--seed', type=int, default=2026120197)
    args = parser.parse_args()
    root = args.campaign.resolve()
    if args.action in ('prepare', 'start'):
        prepare(root, args.game, args.founder_run, args.founder_ref, args.hours, args.workers, args.seed,
                target_cpu=args.target_cpu, games_per_update=args.games_per_update, learner_device=args.learner_device)
        print(f'Prepared campaign at {root}', flush=True)
    if args.action in ('start', 'run', 'resume'):
        drive(root, resume=args.action == 'resume')
    if args.action == 'status':
        status = read(root/'state.json') if (root/'state.json').exists() else dict(stage='prepared', plan=read(root/'plan.json'))
        if (root/'resources.json').is_file():
            resources = read(root/'resources.json')
            resources['sample_age_seconds'] = max(0., time.time() - resources['updated']) + (resources.get('sample_age_seconds') or 0.)
            status['resources'] = resources
        print(json.dumps(status, indent=2))
    if args.action == 'stop':
        if not (root/'plan.json').is_file():
            parser.error('Unknown campaign')
        (root/'stop-request').touch()
        print('Stop requested. Active games will finish and the saved campaign can resume.')


if __name__ == '__main__':
    main()
