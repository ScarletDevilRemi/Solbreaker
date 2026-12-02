"""Standalone, restartable training of a combat-choice policy in local Blitz rooms."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import time

import numpy as np

from .bot_elo_series import _run_lock, _save
from .connection import atomic_write


FORMAT = 'solbreaker-blitz-combat-training-v1'
DEFAULT_MAPS = ('desert_train', 'canyon', 'pliego', 'lumber')
ENGINE = ('neural_blitz_combat_room', 'neural_blitz_combat_ppo', 'neural_blitz_combat_train',
          'bot_ai', 'arena', 'bot_elo_matches', 'bot_policy_evaluation')
SCHEDULE = 'balanced-map-lineup-four-cycles-v1'
LEGACY_TRAINER = '2bcd750387491c1a38685fa4969c3bb543ee0c3007e519af98e51ea47a4b6b3e'
# Seal this specific migration target, excluding this self-referential line from its hash.
FORK_IMPLEMENTATION_SHA256 = 'e78e8393dc3654919336b86f33743015c4a8c1f31d1142097577fdbba26e3cd3'


def _read(path):
    return json.loads(path.read_bytes())


def _hash(data):
    return sha256(data).hexdigest()


def _sources():
    return {name: _hash(Path(__file__).with_name(name + '.py').read_bytes()) for name in ENGINE}


def _store(root, blob, tag):
    name = 'artifacts/' + _hash(blob) + '.' + tag + '.npz'
    p = root / name
    if not p.exists():
        atomic_write(p, blob)
    elif p.read_bytes() != blob:
        raise ValueError('Artifact changed on disk')
    return name


def artifact(root, name):
    p = Path(name)
    if p.parent != Path('artifacts') or len(p.name.split('.')) != 3 or p.suffix != '.npz':
        raise ValueError('Invalid combat artifact name')
    b = (root / p).read_bytes()
    if p.name.split('.')[0] != _hash(b):
        raise ValueError('Checkpoint digest changed')
    return b


def _case(plan, n, phase):
    # One indexed map/seed block contains both spawns of two matched lineups.
    # Disjoint numeric intervals reserve evaluation seeds even across run seeds.
    block = n // 4
    offset = 10_000_000 if phase == 'training' else 210_000_000
    # A permutation within the much larger seed domain keeps blocks distinct.
    seed = offset + (plan['seed'] + block * 104729) % 160_000_000
    return dict(map_key=plan['maps'][block % len(plan['maps'])], seed=seed,
                lineup=(n // 2) % 2, side=n % 2 + 1)


def _worker(job):
    import torch
    from .neural_blitz_combat_ppo import CombatPolicy
    from .neural_blitz_combat_room import collect_game

    torch.set_num_threads(1)
    game, case, mode, model, peer, incumbent, action_seed = job
    actor = 'stock' if mode == 'teacher' else CombatPolicy.from_bytes(model)
    opponent = CombatPolicy.from_bytes(peer) if peer is not None else None
    if incumbent:
        from .neural_tank_room_demos import load_teacher
        opponent = load_teacher(Path(incumbent))
    row, episode = collect_game(game, **case, policy=actor, opponent_policy=opponent, sample_seed=action_seed)
    episode['sampled'] = row['sampled']
    row['behavior_sha256'] = _hash(model) if mode != 'teacher' else None
    if mode != 'teacher':
        episode['behavior_sha256'] = row['behavior_sha256']
    row['opponent_controller'] = 'win-seeking' if incumbent else ('frozen' if peer is not None else 'stock')
    row['opponent_sha256'] = _hash(peer) if peer is not None else None
    return row, episode


def opponent_family(plan, n, *, has_peer):
    """Each map/lineup sees stock twice and the two league opponents once per four visits."""
    if not has_peer:
        return 'stock'
    block, lineup = n // 4, (n // 2) % 2
    cycle, map_index = divmod(block, len(plan['maps']))
    slot = (cycle + map_index + lineup) % 4
    if slot == 3 and plan.get('incumbent_archive'):
        return 'win-seeking'
    return 'frozen' if slot % 2 else 'stock'


def _batch(plan, start, count, mode, model, peer, workers):
    from .bot_stream_battles import _isolated_map
    from .neural_training import _worker_environment

    jobs = []
    for n in range(start, start + count):
        case = _case(plan, n, mode)
        # Physics seed is shared within an opening; sampling streams are independent per seat batch/game.
        action_seed = int(np.random.SeedSequence([plan['seed'], n, int(mode == 'teacher')]).generate_state(1)[0])
        family = opponent_family(plan, n, has_peer=peer is not None)
        incumbent = plan['incumbent_archive'] if family == 'win-seeking' else None
        frozen = peer if family == 'frozen' else None
        jobs.append((plan['game'], case, mode, model, frozen, incumbent, action_seed))
    with _worker_environment():
        if workers == 1:
            return [_worker(j) for j in jobs]
        return _isolated_map(_worker, jobs, min(workers, count))


def _save_state(root, state):
    _save(root/'state.json', state)


def _prepare(root, plan, workers):
    from .neural_blitz_combat_ppo import CombatPolicy, make_optimizer, optimizer_to_bytes, warm_start

    actor = CombatPolicy(seed=plan['seed'])
    initial = _store(root, actor.to_bytes(), 'policy')
    warm = None
    if plan['warm_games']:
        start = time.monotonic()
        rooms = _batch(plan, 0, plan['warm_games'], 'teacher', None, None, workers)
        warm = warm_start(actor, [ep for _, ep in rooms], seed=plan['seed'])
        _save(root/'warm-start.json', dict(metrics=warm, rooms=[row for row,_ in rooms],
                                            elapsed_s=time.monotonic()-start))
    model = _store(root, actor.to_bytes(), 'policy')
    optimizer = make_optimizer(actor)
    state = dict(format=FORMAT, plan_sha256=_hash((root/'plan.json').read_bytes()), initial=initial,
                 warm_start=model, model=model, adam=_store(root, optimizer_to_bytes(actor, optimizer), 'adam'),
                 matches=0, updates=0, pool=[model], wdl={'win':0,'draw':0,'loss':0},
                 simulation_s=0., learning_s=0., stage='ready', updated_at=time.time())
    _save_state(root,state)
    return state


def _one(root, plan, state, workers):
    from .neural_blitz_combat_ppo import CombatPolicy, optimizer_from_bytes, optimizer_to_bytes, update_ppo

    count = plan['batch']
    blob = artifact(root,state['model'])
    actor = CombatPolicy.from_bytes(blob)
    optimizer = optimizer_from_bytes(actor, artifact(root,state['adam']))
    # Sample a previously frozen policy deterministically. Keep stock in half of all later games.
    rng = np.random.default_rng([plan['seed'],state['updates'],771])
    opponent = state['pool'][int(rng.integers(len(state['pool'])))] if state['matches'] >= 32 else None
    peer = artifact(root,opponent) if opponent else None
    start = time.monotonic()
    rooms = _batch(plan,state['matches'],count,'training',blob,peer,workers)
    collected = time.monotonic()
    metrics = update_ppo(actor, optimizer, [ep for _,ep in rooms],seed=plan['seed'] + state['updates'],
                         completed_games=state['matches'])
    learned = time.monotonic()
    model = _store(root, actor.to_bytes(), 'policy')
    adam = _store(root, optimizer_to_bytes(actor, optimizer), 'adam')
    rows = [row for row,_ in rooms]
    outcomes = Counter(r['outcome'] for r in rows)
    if set(outcomes)-{'win','draw','loss'}:
        raise ValueError('Unrecognized native game outcome')
    wdl = {k:v+outcomes[k] for k,v in state['wdl'].items()}
    last = state['matches']+count
    pool = list(state['pool'])
    if (state['updates']+1) % 4 == 0 and model not in pool:
        pool.append(model)
    sim = collected-start
    learning = learned-collected
    report = dict(first_match=state['matches']+1, last_match=last, behavior=state['model'], challenger=model,
                  optimizer=adam, metrics=metrics, wins=outcomes['win'], draws=outcomes['draw'], losses=outcomes['loss'],
                  simulation_s=sim, learning_s=learning, games_per_hour=3600*count/(sim+learning), rooms=rows)
    name = f'updates/{state["updates"]+1:06d}.json'
    _save(root/name,report)
    state = dict(state, model=model, adam=adam, matches=last, updates=state['updates']+1, pool=pool,
                 wdl=wdl, last_report=name, simulation_s=state['simulation_s']+sim,
                 learning_s=state['learning_s']+learning, updated_at=time.time(),stage='training')
    _save_state(root,state)
    print(f'{last} matches, last batch {outcomes["win"]}W/{outcomes["draw"]}D/{outcomes["loss"]}L, '
          f'{report["games_per_hour"]:.1f} games/hour, model {Path(model).name[:12]}',flush=True)
    return state


@contextmanager
def _stop_signals():
    requested = []
    def request(sig, frame):
        requested.append(sig)
    previous = {s:signal.signal(s,request) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        yield requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig,handler)


def _verify_prefix_rooms(rows, plan, start, count, behavior=None):
    from .neural_blitz_combat_eval import check_entry

    if len(rows) != count:
        raise ValueError('Incorrect number of games in committed prefix')
    outcomes = Counter()
    for n, row in enumerate(rows, start):
        training = behavior is not None
        case = _case(plan, n, 'training' if training else 'teacher')
        expected = dict(map=case['map_key'], seed=case['seed'], side=case['side'], lineup=case['lineup'])
        native = row['native']
        winner = row['winner']
        outcome = 'draw' if winner == 0 else 'win' if winner == case['side'] else 'loss'
        if (row['case'] != expected or any(row[k] != v for k, v in expected.items())
                or row['candidate_side'] != case['side'] or row['sampled'] is not training
                or row['candidate'] != ('roster-choice' if training else 'stock')
                or row['behavior_sha256'] != behavior or row['opponent_controller'] != 'stock'
                or row['opponent'] != 'stock' or row['opponent_sha256'] is not None
                or winner not in (0, 1, 2) or native['winner'] != winner or native['seed'] != case['seed']
                or native['ticks'] <= 0 or native['native_ground_steps'] <= 0
                or row['teams'] != native['teams'] or row['outcome'] != outcome):
            raise ValueError('Saved native room differs from expected stock-only prefix')
        check_entry(row['entry'], row['entry_sha256'])
        outcomes[outcome] += 1
    return outcomes


def _copy_prefix(source, target, plan, state):
    from .neural_blitz_combat_ppo import CombatPolicy, make_optimizer, optimizer_from_bytes, optimizer_to_bytes

    digests = {}
    def retain(name, data):
        (target/name).write_bytes(data)
        digests[name] = _hash(data)

    def report(name):
        data = (source/name).read_bytes()
        retain(name, data)
        return json.loads(data)

    def checkpoint(name, kind):
        if not name.endswith('.' + kind + '.npz'):
            raise ValueError('Incorrect checkpoint type in committed prefix')
        data = artifact(source, name)
        if name not in digests:
            retain(name, data)
        return data

    (target/'artifacts').mkdir()
    (target/'updates').mkdir()
    initial = checkpoint(state['initial'], 'policy')
    if initial != CombatPolicy(seed=plan['seed']).to_bytes():
        raise ValueError('Initial weights differ from the declared seed')
    model = state['warm_start']
    actor = CombatPolicy.from_bytes(checkpoint(model, 'policy'))
    if plan['warm_games']:
        warm = report('warm-start.json')
        _verify_prefix_rooms(warm['rooms'], plan, 0, plan['warm_games'])
        acts = [r['combat_activity'][str(r['side'])] for r in warm['rooms']]
        submits, waits = (sum(a[k] for a in acts) for k in ('slot_choices', 'wait_choices'))
        if (warm['metrics']['submissions'], warm['metrics']['waits'], warm['metrics']['teacher_decisions']) != (
                submits, waits, submits+waits):
            raise ValueError('Stock warm-start labels differ from native submissions')
    elif state['initial'] != model:
        raise ValueError('Random-start prefix must preserve initialization')
    initial_adam = optimizer_to_bytes(actor, make_optimizer(actor))
    adam = f'artifacts/{_hash(initial_adam)}.adam.npz'
    checkpoint(adam, 'adam')

    counts = Counter()
    pool = [model]
    batch = plan['batch']
    last_report = None
    for index in range(state['updates']):
        first = index * batch
        last_report = f'updates/{index+1:06d}.json'
        update = report(last_report)
        behavior = Path(model).name.split('.')[0]
        if (update['first_match'] != first+1 or update['last_match'] != first+batch
                or update['behavior'] != model or update['metrics']['behavior_sha256'] != behavior
                or update['metrics']['episodes'] != batch):
            raise ValueError('Broken PPO checkpoint chain')
        room_counts = _verify_prefix_rooms(update['rooms'], plan, first, batch, behavior)
        for r, reward in zip(update['rooms'], update['metrics']['episode_rewards'], strict=True):
            if (reward['credited_enemy_damage'] != r['teams'][str(r['side'])]['damage']
                    or reward['opening_enemy_hp'] != r['teams'][str(3-r['side'])]['initial_health']
                    or reward['terminal_utility'] != {'win':1., 'draw':.05, 'loss':0.}[r['outcome']]):
                raise ValueError('PPO reward differs from native scorecard')
        if [update[k] for k in ('wins','draws','losses')] != [room_counts[k] for k in ('win','draw','loss')]:
            raise ValueError('Update W/D/L differs from native results')
        counts.update(room_counts)
        model, adam = update['challenger'], update['optimizer']
        actor = CombatPolicy.from_bytes(checkpoint(model, 'policy'))
        optimizer_from_bytes(actor, checkpoint(adam, 'adam'))
        if (index+1) % 4 == 0 and model not in pool:
            pool.append(model)
    if (state['model'] != model or state['adam'] != adam or state['pool'] != pool
            or state.get('last_report') != last_report
            or state['wdl'] != {key:counts[key] for key in ('win','draw','loss')}):
        raise ValueError('Committed state differs from the reconstructed prefix')
    return digests


def fork_run(source, destination, *, expect_matches=None):
    """Atomically import a verified committed stock-only pilot prefix; source is read-only."""
    import torch

    torch.set_num_threads(1)
    source, dest = Path(source).resolve(), Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(source):
        raise ValueError('Fork requires a new output directory outside the source')
    old_plan = (source/'plan.json').read_bytes()
    old_state = (source/'state.json').read_bytes()
    plan, state = json.loads(old_plan), json.loads(old_state)
    current = _sources()
    source_code = Path(__file__).read_bytes()
    target_seal = _hash(b''.join(line for line in source_code.splitlines(keepends=True)
                                  if not line.startswith(b'FORK_IMPLEMENTATION_SHA256 = ')))
    if (target_seal != FORK_IMPLEMENTATION_SHA256 or plan['format'] != FORMAT or state['format'] != FORMAT
            or plan['sources'] != dict(current, neural_blitz_combat_train=LEGACY_TRAINER)
            or plan['torch'] != str(torch.__version__) or 'opponent_schedule' in plan
            or state['plan_sha256'] != _hash(old_plan)):
        raise ValueError('Migration requires the pinned pre-rotation trainer, native sources, plan and Torch version')
    if (type(state['matches']) is not int or not 0 <= state['matches'] <= 32
            or type(state['updates']) is not int or state['updates'] < 0
            or plan['batch'] < 2 or state['matches'] != state['updates'] * plan['batch']
            or expect_matches is not None and expect_matches != state['matches']):
        raise ValueError('Migration requires the expected committed stock prefix of at most 32 matches')
    if dest.resolve().is_relative_to(Path(plan['game']).resolve()):
        raise ValueError('Fork output must be outside game resources')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix='.combat-fork-') as stage:
        target = Path(stage) / 'run'
        target.mkdir()
        digests = _copy_prefix(source, target, plan, state)
        (target/'pre-rotation-plan.json').write_bytes(old_plan)
        (target/'pre-rotation-state.json').write_bytes(old_state)
        prefix_binding = _hash(json.dumps(digests, sort_keys=True).encode())
        _save(target/'plan.json', dict(plan, sources=current, opponent_schedule=SCHEDULE,
                                       original_plan_sha256=_hash(old_plan), original_state_sha256=_hash(old_state),
                                       inherited_files_sha256=prefix_binding))
        new_digest = _hash((target/'plan.json').read_bytes())
        _save_state(target, dict(state, plan_sha256=new_digest, stage='ready', pid=None))
        receipt = dict(format='blitz-combat-rotation-fork-v1', matches=state['matches'], updates=state['updates'],
                       original_sources=plan['sources'], original_plan_sha256=_hash(old_plan),
                       original_state_sha256=_hash(old_state), plan_sha256=new_digest, prefix_sha256=digests)
        _save(target/'migration.json', receipt)
        if (source/'plan.json').read_bytes() != old_plan or (source/'state.json').read_bytes() != old_state:
            raise ValueError('Source commit changed during fork; retry with the intended boundary')
        target.rename(dest)
    return receipt


def run(args):
    from .resource_source import resolve_resource_root
    import torch

    torch.set_num_threads(1)
    root = args.run.resolve()
    if args.command == 'start':
        game = resolve_resource_root(args.game).resolve()
        if root.is_relative_to(game) or (root.exists() and any(root.iterdir())):
            raise ValueError('Start in a fresh directory outside game resources')
        root.mkdir(parents=True,exist_ok=True)
    if not root.is_dir():
        raise ValueError('Training directory is missing')
    with _run_lock(root), _stop_signals() as stop:
        if args.command == 'start':
            if (root/'plan.json').exists():
                raise ValueError('A combat run already exists')
            incumbent = args.incumbent_archive
            if incumbent:
                from .neural_tank_room_demos import load_teacher
                load_teacher(incumbent)
            plan = dict(format=FORMAT, incumbent_archive=str(incumbent.resolve()) if incumbent else None, game=str(game), seed=args.seed, maps=args.maps, batch=args.batch,
                        warm_games=args.warm_games, sources=_sources(), torch=str(torch.__version__),
                        opponent_schedule=SCHEDULE)
            (root/'artifacts').mkdir()
            (root/'updates').mkdir()
            _save(root/'plan.json',plan)
        else:
            plan = _read(root/'plan.json')
        if (plan['sources'] != _sources() or plan['torch'] != str(torch.__version__)
                or plan.get('opponent_schedule') != SCHEDULE):
            raise ValueError('The trainer or native combat implementation changed since this run started')
        if args.matches is not None and args.matches % plan['batch']:
            raise ValueError('Target match count must be a whole number of training batches')
        deadline = time.monotonic()+args.hours*3600 if args.hours else math.inf
        flag = root/'stop-request'
        flag.unlink(missing_ok=True)
        state = _read(root/'state.json') if (root/'state.json').exists() else _prepare(root,plan,args.workers)
        if state['plan_sha256'] != _hash((root/'plan.json').read_bytes()):
            raise ValueError('Checkpoint belongs to a different plan')
        state.update(stage='training', pid=os.getpid(), started_at=time.time())
        state.pop('error', None)
        _save_state(root,state)
        try:
            while not stop and not flag.exists() and time.monotonic()<deadline:
                if args.matches is not None and state['matches'] >= args.matches:
                    break
                state = _one(root,plan,state,args.workers)
        except BaseException as exc:
            committed = _read(root/'state.json')
            _save_state(root, dict(committed, stage='failed', pid=None, updated_at=time.time(),
                                   error=f'{type(exc).__name__}: {exc}'))
            raise
        state['stage'] = 'stopped' if flag.exists() or stop else 'budget-complete'
        state['pid'] = None
        _save_state(root,state)
        return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command',required=True)
    for name in ('start','resume','status','stop','fork'):
        c = commands.add_parser(name)
        c.add_argument('--run',type=Path,required=True)
        if name == 'fork':
            c.add_argument('--from-run', type=Path, required=True, help='Read-only, pre-rotation stock pilot directory')
            c.add_argument('--expect-matches', type=int, help='Require this exact committed pilot boundary')
        if name in ('start','resume'):
            c.add_argument('--workers',type=int,default=4)
            c.add_argument('--hours',type=float,help='Finish the current update after this many wall-clock hours')
            c.add_argument('--matches',type=int,help='Absolute limit on committed PPO games, excluding warm-start data')
        if name=='start':
            c.add_argument('--game',type=Path,required=True)
            c.add_argument('--incumbent-archive',type=Path,help='Optional pinned Win-seeking archive for opponent rotation')
            c.add_argument('--seed',type=int,default=120107)
            c.add_argument('--maps',nargs='+',default=list(DEFAULT_MAPS))
            c.add_argument('--batch',type=int,default=8)
            c.add_argument('--warm-games',type=int,default=8,help='Use zero to learn entirely from random weights')
    args=p.parse_args(argv)
    if args.command == 'fork':
        receipt = fork_run(args.from_run, args.run, expect_matches=args.expect_matches)
        print(f"Forked {receipt['matches']} verified stock games into {args.run}.", flush=True)
        return
    if args.command in ('status','stop'):
        if not (args.run/'plan.json').is_file():
            p.error('Unknown combat run')
        if args.command=='stop':
            atomic_write(args.run/'stop-request',b'stop at completed update\n')
        else:
            state=args.run/'state.json'
            print(json.dumps(_read(state) if state.exists() else {'stage':'initializing'},indent=2))
        return
    if (not 1 <= args.workers <= 32 or args.hours is not None and (not math.isfinite(args.hours) or args.hours<=0)
            or args.matches is not None and args.matches < 0):
        p.error('Use positive worker and time budgets and a nonnegative match target')
    if args.matches is None and args.hours is None:
        p.error('Choose --hours or --matches')
    if args.command=='start' and (args.seed<0 or not 2<=args.batch<=64 or args.batch%2
            or not 0<=args.warm_games<=128 or len(set(args.maps))!=len(args.maps)):
        p.error('Use a nonnegative seed, even batch (2–64), 0–128 teacher games and distinct maps')
    run(args)


if __name__=='__main__':
    main()
