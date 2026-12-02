"""Restartable, local MAPPO training using complete native seven-on-seven games."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

import numpy as np

from .connection import atomic_write


_FORMAT = 'solbreaker-neural-training-v1'
_DEFAULT_MAPS = ('rudniki', 'fort', 'desert_train', 'canyon', 'pliego', 'lumber', 'skit', 'faust')
_OPPONENTS = ('stock', 'win-seeking', 'neural')
_CHECKPOINTS = Path(__file__).resolve().parents[1] / 'runtime/bot-elo/checkpoints'
_LEGACY_CREDIT = dict(gamma=.99, gae_lambda=.95)
DEFAULT_COMBAT_CONTROLLER = 'supplies'
_DEFAULTS = dict(seed=1, games_per_update=8, device='cpu', learning_rate=.0003,
                 epochs=3, decision_seconds=4., snapshot_every=4, frozen_neural_opponent='sample',
                 combat_controller=DEFAULT_COMBAT_CONTROLLER, **_LEGACY_CREDIT)
_ARTIFACT = re.compile(r'artifacts/([a-f0-9]{64})\.(policy\.npz|adam\.npz|position\.json|routes\.json)')
_TRAJECTORY = ('obs', 'mask', 'alive', 'actions', 'logp', 'values', 'rewards', 'done', 'initial_memory')


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _save(path, data):
    atomic_write(path, _json(data) + b'\n')


def _read(path):
    return json.loads(path.read_bytes())


def _artifact(root, name):
    match = _ARTIFACT.fullmatch(name) if isinstance(name, str) else None
    if not match:
        raise ValueError('Invalid training artifact reference')
    path = root / name
    data = path.read_bytes()
    if _digest(data) != match[1]:
        raise ValueError(f'Training artifact changed: {path.name}')
    return data


def _store(root, data, suffix):
    name = f'artifacts/{_digest(data)}.{suffix}'
    path = root / name
    if path.exists():
        _artifact(root, name)
    else:
        atomic_write(path, data)
    return name


def read_checkpoint(run_dir):
    """Read the sole committed progress pointer. Model paths are relative to run_dir."""
    state = _read(Path(run_dir) / 'state.json')
    if (not isinstance(state, dict) or state.get('format') != _FORMAT
            or not _ARTIFACT.fullmatch(str(state.get('model', '')))
            or not _ARTIFACT.fullmatch(str(state.get('optimizer', '')))):
        raise ValueError('Invalid neural training checkpoint')
    return state


def _number(name, value, low, high, *, integral=False):
    types = (int,) if integral else (float, int)
    if type(value) not in types or not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}')


def combat_controller(config):
    """Older configurations and plans predate the optional supply controls."""
    mode = config.get('combat_controller', 'stock')
    if mode not in ('stock', 'supplies'):
        raise ValueError('Choose stock or supplies for the neural combat controller')
    return mode


def _combat_sources():
    from .bot_elo_series import _source
    files = ('neural_arena.py', 'bot_ai.py', 'bot_match_strategy.py', 'bot_elo_supplies.py',
             'bot_elo_matches.py', 'consumables.py', 'arena.py')
    return _digest(_json(_source(files)))


def _verify_combat_sources(config, saved_digest):
    combat_controller(config)
    if ('combat_controller' in config and _combat_sources() != saved_digest
            or 'combat_controller' not in config and saved_digest is not None):
        raise ValueError('Neural combat controller sources differ from the saved run')


def validate_combat_activity(supplies, candidate_side, mode, opponent, *, candidate='neural'):
    """Check which tactical controls and native counters actually entered both teams."""
    from .bot_match_strategy import MatchStrategy

    movement_team = MatchStrategy.SUPPLIES_ONLY if mode == 'supplies' else None
    controllers = {'stock': None, 'incumbent': MatchStrategy.WIN_SEEKING, 'win-seeking': MatchStrategy.WIN_SEEKING,
                   'neural': movement_team, 'scripted': movement_team}
    if not isinstance(supplies, dict) or set(supplies) != {'1', '2'}:
        raise ValueError('Native room did not report combat controls for both teams')
    for side, expected in ((candidate_side, controllers[candidate]), (3 - candidate_side, controllers[opponent])):
        seen = supplies[str(side)]
        if not isinstance(seen, dict) or 'tactical' not in seen or seen['tactical'] != expected:
            raise ValueError('Native room used unexpected team combat controls')
        uses = seen.get('consumable_uses')
        if (not isinstance(uses, dict) or not uses or not all(isinstance(k, str) for k in uses)
                or not all(type(n) is int and n >= 0 for n in (*uses.values(), seen.get('shell_switches')))):
            raise ValueError('Native room has invalid supply counters')


def _credit_settings(config):
    present = _LEGACY_CREDIT.keys() & config.keys()
    if present and present != _LEGACY_CREDIT.keys():
        raise ValueError('Incomplete saved MAPPO credit settings')
    settings = {key: config.get(key, default) for key, default in _LEGACY_CREDIT.items()}
    for key, value in settings.items():
        _number(key, value, 0., 1.)
    return settings


def _options(maps, overrides, previous=None):
    from .map_catalog import supported_maps
    original = ({'frozen_neural_opponent': 'sample', 'combat_controller': combat_controller(previous),
                 **previous, **_credit_settings(previous)}
                if previous is not None else _DEFAULTS)
    config = dict(original)
    for k, value in overrides.items():
        if value is not None:
            config[k] = value
    if maps is not None or not previous:
        if isinstance(maps, str):
            raise ValueError('Pass a sequence of map names')
        config['maps'] = list(_DEFAULT_MAPS if maps is None else maps)
    keys = config['maps']
    if (not keys or any(not isinstance(k, str) or k not in supported_maps() for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError('Select distinct supported native maps')
    for name, low, high in [('seed', 0, 2**63-1), ('games_per_update', 1, 256),
                            ('epochs', 1, 64), ('snapshot_every', 1, 10000)]:
        _number(name, config[name], low, high, integral=True)
    _number('learning_rate', config['learning_rate'], 1e-8, .05)
    _number('decision_seconds', config['decision_seconds'], 1., 30.)
    _credit_settings(config)
    combat_controller(config)
    if type(config.get('search_curriculum', False)) is not bool:
        raise ValueError('search_curriculum must be boolean')
    if config['device'] not in ('cpu', 'mps', 'cuda'):
        raise ValueError('Choose cpu, mps or cuda for neural training')
    if config['frozen_neural_opponent'] not in ('sample', 'greedy'):
        raise ValueError('Choose sample or greedy for the frozen neural opponent')
    if previous is not None and config != original:
        raise ValueError('Resume requires the original training configuration')
    return config


def _initialize(root, game, config, position_path, capture_route_path, initial_policy):
    from .bot_capture_memory import CaptureRoutePolicy, MAX_MODEL_BYTES
    from .bot_position_policy import PositionPolicy
    from .neural_ppo import NeuralPolicy, make_optimizer, optimizer_to_bytes

    paths = []
    for path, fallback, suffix, limit, parser in [
            (position_path, 'navigation-v1/position-policy.json', 'position.json', 65536, PositionPolicy),
            (capture_route_path, 'capture-memory-v1/capture-routes.json', 'routes.json', MAX_MODEL_BYTES, CaptureRoutePolicy)]:
        selected = Path(path) if path is not None else _CHECKPOINTS / fallback
        if not selected.is_file():
            raise ValueError(f'The frozen Win-seeking opponent requires its {suffix} model: {selected}')
        with selected.open('rb') as stream:
            raw = stream.read(limit + 1)
        parser.from_bytes(raw)
        paths.append((raw, suffix))
    if initial_policy is None:
        policy = NeuralPolicy(seed=config['seed'], device=config['device'])
    elif isinstance(initial_policy, (str, os.PathLike)):
        policy = NeuralPolicy.load(initial_policy, device=config['device'])
    else:
        policy = NeuralPolicy.from_bytes(initial_policy.to_bytes(), device=config['device'])
    optimizer = make_optimizer(policy, lr=config['learning_rate'])
    model_data, optimizer_data = policy.to_bytes(), optimizer_to_bytes(policy, optimizer)
    (root / 'artifacts').mkdir(exist_ok=True)
    (root / 'batches').mkdir(exist_ok=True)
    model = _store(root, model_data, 'policy.npz')
    frozen = [_store(root, raw, suffix) for raw, suffix in paths]
    state = dict(format=_FORMAT, configuration=config, game=str(game), updates=0, matches=0,
                 model=model, optimizer=_store(root, optimizer_data, 'adam.npz'),
                 position=frozen[0], capture_routes=frozen[1], opponents=[model], last_batch=None,
                 combat_sources_sha256=_combat_sources(),
                 rng=np.random.default_rng(config['seed']).bit_generator.state,
                 outcomes={'wins': 0, 'draws': 0, 'losses': 0})
    if config.get('search_curriculum'):
        from .neural_search_rewards import fingerprint
        state['search_reward_sha256'] = fingerprint()
    _save(root / 'state.json', state)
    return state


def _generator(state):
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    return rng


def _make_plan(state, size):
    cfg = state['configuration']
    rng = _generator(state['rng'])
    cases = []
    for index in range(state['matches'], state['matches'] + size):
        pair = index // 2
        # Consecutive games use reciprocal sides, the same geometry, roster and match seed.
        key = f"solbreaker-mappo-opening-v1/{cfg['seed']}/{pair}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')
        maps = cfg['maps']
        map_key = maps[(cfg['seed'] + pair) % len(maps)]
        kind = _OPPONENTS[(cfg['seed'] + index) % len(_OPPONENTS)]
        opponent = state['opponents'][int(rng.integers(len(state['opponents'])))] if kind == 'neural' else None
        case = dict(index=index, map=map_key, seed=seed, lineup=(pair // len(maps)) % 2,
                    side=1 + ((index + cfg['seed']) % 2), opponent=kind, opponent_model=opponent,
                    sample_seed=int(rng.integers(2**31)))
        # Older pending plans have no mode field and use the original sampling behavior.
        if kind == 'neural' and 'frozen_neural_opponent' in cfg:
            case['frozen_neural_opponent'] = cfg['frozen_neural_opponent']
        cases.append(case)
    plan = dict(update=state['updates'] + 1, start_matches=state['matches'], model=state['model'],
                optimizer=state['optimizer'], rng_before=state['rng'], rng_for_update=rng.bit_generator.state,
                position=state['position'], capture_routes=state['capture_routes'], cases=cases)
    if 'combat_controller' in cfg:
        plan.update(combat_controller=combat_controller(cfg), combat_sources_sha256=state['combat_sources_sha256'])
    if cfg.get('search_curriculum'):
        plan['search_reward_sha256'] = state['search_reward_sha256']
    return plan


def _batch_path(root, number):
    return root / 'batches' / f'{number:08d}'


def _bounded_trajectory(raw):
    data = {k: np.asarray(raw[k]) for k in _TRAJECTORY if k in raw}
    required = set(_TRAJECTORY) - {'initial_memory'}
    if not required <= data.keys():
        raise ValueError('Incomplete neural rollout trajectory')
    t = len(data['obs'])
    if (not 1 <= t <= 4096 or data['obs'].shape != (t, 7, 130) or data['mask'].shape != (t, 7, 9)
            or any(data[k].shape != (t, 7) for k in ('actions', 'logp', 'alive'))
            or any(data[k].shape != (t,) for k in ('values', 'rewards', 'done'))
            or 'initial_memory' in data and data['initial_memory'].shape != (7, 192)):
        raise ValueError('Invalid neural rollout dimensions')
    if any(a.dtype.kind not in 'ibuf' or not np.isfinite(a).all() for a in data.values()):
        raise ValueError('Non-numeric or nonfinite neural rollout')
    if (data['actions'].dtype.kind not in 'iu' or any(data[k].dtype != bool for k in ('mask', 'alive', 'done'))
            or np.any(data['actions'] < 0) or np.any(data['actions'] >= 9) or not data['done'][-1]
            or data['done'][:-1].any() or not data['mask'][:, :, 0].all()
            or not np.take_along_axis(data['mask'], data['actions'][:, :, None], axis=-1).all()):
        raise ValueError('Invalid actions, masks or terminal flags in native trajectory')
    return data


def _case_path(directory, index):
    return directory / f'game-{index:08d}.npz'


class _GreedyOpponent:
    def __init__(self, policy):
        self.policy = policy

    def act(self, obs, mask, memory, rng, deterministic=False, *, alive=None):
        return self.policy.act(obs, mask, memory, rng, deterministic=True, alive=alive)


def _collect(task):
    """Write an atomic learner trajectory in the child, then return only compact metrics."""
    root, game, directory, plan, case, period = task
    from .bot_capture_memory import CaptureRoutePolicy
    from .bot_elo_matches import PolicySpec
    from .bot_position_policy import PositionPolicy
    from .neural_arena import collect_game
    from .neural_ppo import NeuralPolicy
    import torch
    torch.set_num_threads(1)
    mode = combat_controller(plan)
    _verify_combat_sources(plan, plan.get('combat_sources_sha256'))
    learner = NeuralPolicy.from_bytes(_artifact(root, plan['model']), device='cpu')
    opponent = case['opponent']
    if opponent == 'win-seeking':
        position = PositionPolicy.from_bytes(_artifact(root, plan['position']))
        routes = CaptureRoutePolicy.from_bytes(_artifact(root, plan['capture_routes']))
        opponent = PolicySpec('Frozen Win-seeking', position, 'win-seeking-pilot', capture_route=routes)
    elif opponent == 'neural':
        opponent = NeuralPolicy.from_bytes(_artifact(root, case['opponent_model']), device='cpu')
        if case.get('frozen_neural_opponent', 'sample') == 'greedy':
            opponent = _GreedyOpponent(opponent)
    start = time.monotonic()
    result, raw = collect_game(game, case['map'], case['seed'], case['lineup'], case['side'], learner,
                               opponent, sample_seed=case['sample_seed'], decision_seconds=period,
                               combat_controller=mode)
    if result.get('combat_controller') != mode:
        raise ValueError('Native room used a different neural combat controller')
    validate_combat_activity(result.get('combat_supplies'), case['side'], mode, case['opponent'])
    native = result['native']
    score = result['candidate_score']
    expected = 1. if result['winner'] == case['side'] else .5 if result['winner'] == 0 else 0.
    data = _bounded_trajectory(raw)
    reward = 1. if expected == 1 else .05 if expected == .5 else 0.
    if (result['candidate_side'] != case['side'] or score != expected or native['physics'] != 'native'
            or native['native_ground_steps'] <= 0 or np.any(data['rewards'][:-1])
            or not math.isclose(float(data['rewards'][-1]), reward, abs_tol=1e-6)):
        raise ValueError('Native result or terminal reward disagrees with the training opening')
    info = dict(case=case, plan=_digest(_json(plan)), score=score, winner=result['winner'],
                entry_sha256=result['entry_sha256'], finish=native['finish_reason'], ticks=native['ticks'],
                native_steps=native['native_ground_steps'], seconds=native['seconds'], samples=len(data['obs']),
                live_seat_decisions=int(data['alive'].sum()), neural_activity=result.get('neural', {}),
                combat_controller=mode, combat_supplies=result['combat_supplies'],
                team_scorecards=native.get('teams', {}), simulation_wall_seconds=time.monotonic() - start)
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, receipt=np.frombuffer(_json(info), dtype=np.uint8), **data)
        atomic_write(_case_path(directory, case['index']), buffer.getvalue())
    return info


def _read_games(directory, plan):
    experiences, receipts = [], []
    binding = _digest(_json(plan))
    for case in plan['cases']:
        with np.load(_case_path(directory, case['index']), allow_pickle=False) as archive:
            info = json.loads(archive['receipt'].tobytes())
            if (info['case'] != case or info['plan'] != binding or combat_controller(info) != combat_controller(plan)
                    or 'combat_controller' in plan and 'combat_controller' not in info):
                raise ValueError('Saved rollout belongs to a different training opening')
            if 'combat_controller' in info:
                validate_combat_activity(info.get('combat_supplies'), case['side'], combat_controller(plan), case['opponent'])
            receipts.append(info)
            experiences.append(_bounded_trajectory({k: archive[k] for k in _TRAJECTORY if k in archive}))
    return experiences, receipts


def _last(root):
    state = read_checkpoint(root)
    directory = _batch_path(root, state['updates'])
    if not state['last_batch'] or directory.relative_to(root).as_posix() != state['last_batch']:
        raise ValueError('No committed experience batch')
    plan = _read(directory / 'plan.json')
    if (combat_controller(state['configuration']) != combat_controller(plan)
            or state.get('combat_sources_sha256') != plan.get('combat_sources_sha256')):
        raise ValueError('Saved batch and checkpoint use different neural combat controllers')
    return state, directory, plan


def load_last_batch(run_dir):
    root = Path(run_dir)
    _, directory, plan = _last(root)
    return _read_games(directory, plan)[0]


def _apply_update(root, cfg, plan, experiences):
    from .neural_ppo import NeuralPolicy, optimizer_from_bytes, optimizer_to_bytes, update_ppo
    policy = NeuralPolicy.from_bytes(_artifact(root, plan['model']), device=cfg['device'])
    optimizer = optimizer_from_bytes(policy, _artifact(root, plan['optimizer']))
    rng = _generator(plan['rng_for_update'])
    start = time.monotonic()
    credit = _credit_settings(cfg)
    search_stats = {}
    if cfg.get('search_curriculum'):
        from .neural_search_rewards import discovery_credit, fingerprint
        if plan.get('search_reward_sha256') != fingerprint():
            raise ValueError('Search reward differs from the frozen training plan')
        shaped = []
        search_stats['search_rewards'] = []
        for index, episode in enumerate(experiences, start=plan['start_matches']):
            training_episode, credit_summary = discovery_credit(episode, index)
            shaped.append(training_episode)
            search_stats['search_rewards'].append(credit_summary)
        experiences = shaped
    stats = update_ppo(policy, optimizer, experiences, rng, epochs=cfg['epochs'], **credit)
    elapsed = time.monotonic() - start
    return policy.to_bytes(), optimizer_to_bytes(policy, optimizer), rng.bit_generator.state, dict(stats, **credit, **search_stats), elapsed


def replay_update(run_dir, *, device=None):
    """Benchmark the exact last PPO update, without writing to the run."""
    root = Path(run_dir)
    state, directory, plan = _last(root)
    cfg = dict(state['configuration'])
    if device is not None:
        cfg['device'] = device
    experiences, _ = _read_games(directory, plan)
    with _worker_environment():
        model, optimizer, _, stats, elapsed = _apply_update(root, cfg, plan, experiences)
    return dict(update_seconds=elapsed, update_metrics=stats, policy_sha256=_digest(model),
                optimizer_sha256=_digest(optimizer), games=len(experiences),
                matches_committed_policy=_digest(model) == _ARTIFACT.fullmatch(state['model'])[1])


@contextmanager
def _worker_environment():
    # Match processes parallelize across rooms. Each CPU inference engine uses one thread.
    import torch
    settings = dict(OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                    MKL_NUM_THREADS='1', SOLBREAKER_SIM_WORKERS='0')
    old = {k: os.environ.get(k) for k in settings}
    previous_threads = torch.get_num_threads()
    os.environ.update(settings)
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous_threads)
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_jobs(tasks, workers, callback):
    from .bot_stream_battles import _isolated_map
    return _isolated_map(_collect, tasks, workers, on_result=callback)


def _clean(root, state, *, startup=False):
    """Keep the latest experience and its exact PPO starting state, and a bounded pool."""
    number = state['updates']
    keep = {state['model'], state['optimizer'], state['position'], state['capture_routes'], *state['opponents']}
    if number:
        plan = _read(_batch_path(root, number) / 'plan.json')
        keep.update((plan['model'], plan['optimizer']))
        keep.update(c['opponent_model'] for c in plan['cases'] if c['opponent_model'] is not None)
    for file in (root / 'artifacts').iterdir():
        ref = file.relative_to(root).as_posix()
        if ref not in keep and _ARTIFACT.fullmatch(ref):
            file.unlink()
    directories = (root / 'batches').iterdir() if startup else [_batch_path(root, number - 1)]
    for directory in directories:
        if directory.name.isdigit() and int(directory.name) < number and not directory.is_symlink():
            for path in directory.glob('game-*.npz'):
                if re.fullmatch(r'game-\d{8,}\.npz', path.name):
                    path.unlink()


def _same_inputs(root, state, game, position_path, capture_route_path, initial_policy):
    if str(game) != state['game']:
        raise ValueError('Resume requires the original game resources')
    for path, ref in [(position_path, state['position']), (capture_route_path, state['capture_routes'])]:
        blob = _artifact(root, ref)
        if path is not None and Path(path).read_bytes() != blob:
            raise ValueError('Resume received different frozen opponent weights')
    if initial_policy is not None:
        raw = Path(initial_policy).read_bytes() if isinstance(initial_policy, (str, os.PathLike)) else initial_policy.to_bytes()
        if raw != _artifact(root, state['opponents'][0]):
            raise ValueError('Resume received different initial policy weights')


class _BatchTiming:
    """Accumulate active attempt time across graceful stops, excluding time spent offline."""
    def __init__(self, directory, started, previously_planned):
        self.path = directory / 'timing.json'
        self.totals = dict(collection=0., learning=0., other=0.)
        self.attempts = 1
        self.complete = not previously_planned
        if self.path.exists():
            record = _read(self.path)
            self.totals = record['seconds']
            self.attempts = record['attempts'] + 1
            # An abrupt kill leaves the time since the last durable boundary unknown.
            self.complete = record['wall_time_complete'] and not record['active']
        self.phase = 'other'
        self.boundary = started
        self.mark('other')

    def mark(self, phase):
        now = time.monotonic()
        self.totals[self.phase] += now - self.boundary
        self.boundary = now
        self.phase = phase or 'other'
        _save(self.path, dict(seconds=self.totals, attempts=self.attempts, active=phase is not None,
                              wall_time_complete=self.complete))


def _cumulative(root, state, metrics):
    cumulative = dict(state.get('timing', {}))
    # Read the older committed summaries once when resuming a run predating cumulative timing.
    prior = [] if cumulative else [_read(_batch_path(root, i) / 'metrics.json') for i in range(1, state['updates'] + 1)]
    for row in [*prior, metrics]:
        fields = dict(games=row['new_games'] + row['reused_games'], updates=1, wall_seconds=row['batch_wall_seconds'],
                      worker_simulation_seconds=row['worker_simulation_seconds'], simulated_game_seconds=row['simulated_game_seconds'],
                      collection_wall_seconds=row['collection_wall_seconds'], learning_wall_seconds=row.get('learning_wall_seconds', row['update_seconds']),
                      native_steps=row['native_steps'], native_ticks=row['native_ticks'])
        for key, n in fields.items():
            cumulative[key] = cumulative.get(key, 0) + n
        cumulative['wall_time_complete'] = (cumulative.get('wall_time_complete', True)
                                            and row.get('wall_time_complete', not row['reused_games']))
    cumulative['matches_per_hour'] = (3600 * cumulative['games'] / cumulative['wall_seconds']
                                      if cumulative['wall_time_complete'] and cumulative['wall_seconds'] else None)
    return cumulative


def _batch_work(root, game, state, workers, progress, directory, number, plan, timing, room_limit=None):
    pending = [case for case in plan['cases'] if not _case_path(directory, case['index']).exists()]
    if progress:
        progress(f"Update {number} · {len(plan['cases']) - len(pending)}/{len(plan['cases'])} games already saved")
    cfg = state['configuration']
    timing.mark('collection')
    current_collection_started = time.monotonic()
    tasks = [(root, game, directory, plan, case, cfg['decision_seconds']) for case in pending]
    def completed(slot, row):
        if progress:
            case = row['case']
            progress(f"Game {case['index'] + 1} · {case['map']} · {case['opponent']} · "
                     f"score {row['score']:g} · {row['simulation_wall_seconds']:.2f}s")
    if tasks:
        if room_limit is None:
            _run_jobs(tasks, min(workers, len(tasks)), completed)
        else:
            from .neural_room_scheduler import adaptive_rooms
            adaptive_rooms(_collect, tasks, workers, room_limit=room_limit, on_result=completed)
    current_collection_seconds = time.monotonic() - current_collection_started
    timing.mark('other')
    experience, receipts = _read_games(directory, plan)
    timing.mark('learning')
    model, optimizer, rng, update_stats, update_seconds = _apply_update(root, cfg, plan, experience)
    timing.mark('other')
    model = _store(root, model, 'policy.npz')
    optimizer = _store(root, optimizer, 'adam.npz')
    pool = list(state['opponents'])
    if number % cfg['snapshot_every'] == 0 and model not in pool:
        pool.append(model)
        pool = [pool[0], *pool[1:][-7:]]
    outcomes = Counter({'wins': 0, 'draws': 0, 'losses': 0})
    by_opponent = {}
    for r in receipts:
        label = {0.: 'losses', .5: 'draws', 1.: 'wins'}[r['score']]
        outcomes[label] += 1
        by_opponent.setdefault(r['case']['opponent'], Counter())[label] += 1
    worker_seconds = sum(r['simulation_wall_seconds'] for r in receipts)
    simulated_seconds = sum(r['seconds'] for r in receipts)
    _save(directory / 'games.json', receipts)
    timing.mark(None)
    elapsed = sum(timing.totals.values())
    collection_seconds = timing.totals['collection']
    rate = 3600 * len(receipts) / elapsed if elapsed and timing.complete else None
    metrics = dict(update=number, matches=state['matches'] + len(receipts), outcomes=outcomes,
                   by_opponent=by_opponent, update_metrics=update_stats, update_seconds=update_seconds,
                   worker_simulation_seconds=worker_seconds, collection_wall_seconds=collection_seconds,
                   simulated_game_seconds=simulated_seconds, native_steps=sum(r['native_steps'] for r in receipts),
                   native_ticks=sum(r['ticks'] for r in receipts), batch_wall_seconds=elapsed,
                   throughput_new_games_per_second=len(tasks) / current_collection_seconds if tasks and current_collection_seconds else None,
                   simulation_speed_per_worker=simulated_seconds / worker_seconds if worker_seconds else None,
                   new_games=len(tasks), reused_games=len(receipts) - len(tasks), attempts=timing.attempts,
                   learning_wall_seconds=timing.totals['learning'], wall_time_complete=timing.complete, matches_per_hour=rate)
    _save(directory / 'metrics.json', metrics)
    next_state = dict(state, model=model, optimizer=optimizer, rng=rng, opponents=pool, updates=number,
                      matches=metrics['matches'], last_batch=directory.relative_to(root).as_posix(),
                      timing=_cumulative(root, state, metrics), outcomes={k: state['outcomes'][k] + outcomes[k] for k in outcomes})
    _save(root / 'state.json', next_state)
    _clean(root, next_state)
    if progress:
        speed = f"{rate:.2f} matches/hour" if rate is not None else "matches/hour unavailable after unmeasured interruption"
        progress(f"Committed update {number} · {next_state['matches']} games · {outcomes['wins']}W/"
                 f"{outcomes['draws']}D/{outcomes['losses']}L · collect {collection_seconds:.2f}s · "
                 f"PPO {update_seconds:.2f}s · {speed} · model {model}")
    return next_state


def _one_batch(root, game, state, workers, matches, progress, started, room_limit=None):
    cfg = state['configuration']
    number = state['updates'] + 1
    directory = _batch_path(root, number)
    directory.mkdir(exist_ok=True)
    plan_file = directory / 'plan.json'
    size = cfg['games_per_update'] if matches is None else min(cfg['games_per_update'], matches - state['matches'])
    existed = plan_file.exists()
    if existed:
        plan = _read(plan_file)
        # A resumed, previously planned partial final batch keeps its original update boundary.
        pending_size = len(plan['cases'])
        if not 1 <= pending_size <= size or _make_plan(state, pending_size) != plan:
            raise ValueError('Pending neural rollout plan disagrees with the checkpoint or requested target')
    else:
        plan = _make_plan(state, size)
        _save(plan_file, plan)
    timing = _BatchTiming(directory, started, existed)
    try:
        return _batch_work(root, game, state, workers, progress, directory, number, plan, timing, room_limit)
    except BaseException:
        timing.mark(None)
        raise


_ACTIVE = '.neural-training-session.json'


@contextmanager
def _training_session(root):
    session = uuid.uuid4().hex
    stop = root / f'.neural-stop-{session}'
    # The writer owns the OS lock, so any earlier session's stop file is stale.
    for marker in root.glob('.neural-stop-*'):
        if re.fullmatch(r'\.neural-stop-[a-f0-9]{32}', marker.name):
            marker.unlink()
    _save(root / _ACTIVE, dict(session=session, pid=os.getpid()))
    try:
        yield stop
    finally:
        (root / _ACTIVE).unlink(missing_ok=True)
        stop.unlink(missing_ok=True)


def request_stop(run_dir):
    """Ask the active trainer to exit cleanly at its next committed update boundary."""
    from .map_cache import _try_lock
    root = Path(run_dir)
    active, lock = root / _ACTIVE, root / '.neural-training.lock'
    if not active.is_file() or not lock.is_file():
        raise ValueError('No active trainer advertising checkpoint-boundary stop in this run')
    lease = _try_lock(lock)
    if lease is not None:
        lease.close()
        raise ValueError('This training run is inactive')
    try:
        session = _read(active)['session']
        if not isinstance(session, str) or not re.fullmatch('[a-f0-9]{32}', session):
            raise ValueError('Invalid training session')
        marker = root / f'.neural-stop-{session}'
        _save(marker, dict(session=session))
        if not active.exists() or _read(active)['session'] != session:
            marker.unlink(missing_ok=True)
            raise ValueError('That training session already exited')
    except FileNotFoundError as exc:
        raise ValueError('That training session already exited') from exc
    return dict(status='stop requested', boundary='after current committed update', session=session)


def train(game, run_dir, *, maps=None, seed=None, workers=1, games_per_update=None, updates=None, matches=None,
          position_path=None, capture_route_path=None, initial_policy=None, resume=False, device=None,
          learning_rate=None, epochs=None, decision_seconds=None, snapshot_every=None, gamma=None,
          gae_lambda=None, frozen_neural_opponent=None, combat_controller=None, search_curriculum=None,
          progress=print, on_commit=None, room_limit=None):
    """Train to an absolute match/update target, or until interrupted when neither is given.

    A committed state.json references immutable policy/Adam bytes and the NumPy training RNG.
    The next batch plan and its completed games survive interruptions. Resume reuses them in
    schedule order regardless of worker completion order. An explicitly shortened last batch
    takes a PPO step with those games before committing the requested match target.
    An optional on_commit(state) callback can yield control after a complete batch by returning true.
    room_limit(active, cap) optionally controls room admission in the coordinator.
    """
    started = time.monotonic()
    from .map_cache import _try_lock
    from .resource_source import resolve_resource_root
    _number('workers', workers, 1, 64, integral=True)
    for name, value in [('matches', matches), ('updates', updates)]:
        if value is not None:
            _number(name, value, 0, 2**40, integral=True)
    if matches is not None and updates is not None:
        raise ValueError('Choose a match target or an update target')
    root = Path(run_dir).expanduser().resolve()
    game = Path(resolve_resource_root(Path(game).expanduser())).resolve()
    if resume and not (root / 'state.json').is_file():
        raise ValueError('No committed neural training run to resume')
    lock_path = root / '.neural-training.lock'
    if root.is_dir() and not resume and any(p != lock_path for p in root.iterdir()):
        raise ValueError('Training output already exists. Use resume for an existing training run.')
    root.mkdir(parents=True, exist_ok=True)
    if lock_path.is_symlink():
        raise ValueError('Invalid neural training lock file')
    lease = _try_lock(lock_path)
    if lease is None:
        raise ValueError('Another trainer is using this run directory')
    overrides = dict(seed=seed, games_per_update=games_per_update, device=device, learning_rate=learning_rate,
                     epochs=epochs, decision_seconds=decision_seconds, snapshot_every=snapshot_every,
                     gamma=gamma, gae_lambda=gae_lambda, frozen_neural_opponent=frozen_neural_opponent,
                     combat_controller=combat_controller, search_curriculum=search_curriculum)
    with lease:
        if not resume and any(x != lock_path for x in root.iterdir()):
            raise ValueError('Training output already exists. Use resume for an existing training run.')
        with _training_session(root) as stop, _worker_environment():
            def capacity(active, cap):
                limit = room_limit(active, cap)
                # A standalone stop promises to commit the current batch. Allow its
                # remaining rooms to finish serially even if host load stays high.
                return 1 if limit == 0 and stop.exists() else limit

            if resume:
                state = read_checkpoint(root)
                _options(maps, overrides, state['configuration'])
                _verify_combat_sources(state['configuration'], state.get('combat_sources_sha256'))
                if state['configuration'].get('search_curriculum'):
                    from .neural_search_rewards import fingerprint
                    if state.get('search_reward_sha256') != fingerprint():
                        raise ValueError('Search reward differs from the saved run')
                _same_inputs(root, state, game, position_path, capture_route_path, initial_policy)
                _clean(root, state, startup=True)
            else:
                config = _options(maps, overrides)
                state = _initialize(root, game, config, position_path, capture_route_path, initial_policy)
            while (matches is None or state['matches'] < matches) and (updates is None or state['updates'] < updates):
                if stop.exists():
                    break
                state = _one_batch(root, game, state, workers, matches, progress, started,
                                   capacity if room_limit is not None else None)
                if on_commit is not None and on_commit(state):
                    break
                started = time.monotonic()
    return state
