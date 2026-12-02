"""Paired native evaluation on openings reserved from the learner."""

import ast
from collections import Counter
from hashlib import sha256
from importlib import metadata, util
import inspect
import json
import math
import os
import platform
import re
from pathlib import Path

from .bot_elo import GameResult, rate_ladder
from .bot_elo_series import _run_lock, _save, plan_openings


def _hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _play(task):
    from .bot_capture_memory import CaptureRoutePolicy
    from .bot_match_strategy import MatchStrategy
    from .bot_elo_matches import PolicySpec
    from .bot_position_policy import PositionPolicy
    from .neural_arena import collect_game
    from .neural_ppo import NeuralPolicy
    import torch

    torch.set_num_threads(1)
    game, case, arm, rival, assets, decision_seconds, combat_controller = task
    position, routes, model = assets

    def load(asset, cls):
        path, expected = asset
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError('Frozen evaluation input changed')
        return cls.from_bytes(data)

    incumbent = PolicySpec(
        'incumbent',
        load(position, PositionPolicy),
        MatchStrategy.WIN_SEEKING,
        capture_route=load(routes, CaptureRoutePolicy),
    )
    policy = (
        incumbent if arm == 'incumbent' else 'scripted' if arm == 'scripted' else load(model, NeuralPolicy)
    )
    opponent = incumbent if rival == 'incumbent' else 'stock'
    receipt, trajectory = collect_game(
        game,
        case['map'],
        case['seed'],
        case['lineup'],
        case['candidate_side'],
        policy,
        opponent,
        deterministic=True,
        decision_seconds=decision_seconds,
        combat_controller=combat_controller,
    )
    if receipt['combat_controller'] != combat_controller:
        raise RuntimeError('Native evaluation used a different combat controller')
    entry = receipt['entry']

    def kit(row):
        return {k: v for k, v in row.items() if k not in ('team', 'position', 'yaw')}

    kits = {(r['team'], r['slot']): kit(r) for r in entry}
    if len(kits) != 14 or any(kits[1, i] != kits[2, i] or kits[1, i]['tier'] != 10 for i in range(7)):
        raise RuntimeError('Unmatched Tier X equipment in evaluation')
    native = receipt['native']
    movement = {}
    if trajectory:
        choices = trajectory['alive'] & (trajectory['mask'].sum(-1) > 1)
        held = trajectory['actions'] == 0
        visible = trajectory['obs'][..., 15] > 0
        movement = dict(decisions_with_alternatives=int(choices.sum()), voluntary_holds=int((choices & held).sum()),
                        visible_choices=int((choices & visible).sum()),
                        visible_voluntary_holds=int((choices & visible & held).sum()))
    return dict(
        case=case,
        arm=arm,
        opponent=rival,
        score=receipt['candidate_score'],
        winner=receipt['winner'],
        entry_sha256=receipt['entry_sha256'],
        ticks=native['ticks'],
        native_steps=native['native_ground_steps'],
        reason=native['finish_reason'],
        neural=receipt['neural'],
        movement=movement,
        combat_controller=receipt['combat_controller'],
        combat_supplies=receipt['combat_supplies'],
        teams=receipt['teams'],
        policy_sha256=model[1] if model else None,
    )



_SOURCE = Path(__file__).resolve().parent
_ARMS = ('incumbent', 'scripted', 'initial', 'trained')
_HEX = re.compile(r'[a-f0-9]{64}')
# Freeze physics switches. Local garage/serve policy environment is disabled by run_match.
_ENGINE_ENV = ('SOLBREAKER_SIM_', 'SOLBREAKER_DRIVE_', 'SOLBREAKER_ROTATION_', 'SOLBREAKER_SUPPORT_',
               'SOLBREAKER_REPLICA_', 'SOLBREAKER_PHYSICS_', 'SOLBREAKER_NATIVE_', 'SOLBREAKER_EXPERIMENTAL_',
               'SOLBREAKER_GROUND_', 'SOLBREAKER_SPRUNG_', 'SOLBREAKER_VEHICLE_', 'SOLBREAKER_WALL_',
               'SOLBREAKER_ADAPTIVE_', 'SOLBREAKER_TIME_STOP', 'SOLBREAKER_TRAINING_BOT')


def _digest(document):
    return sha256(json.dumps(document, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _source_names():
    """Include local imports inside functions/optional branches as well as module imports."""
    pending = ['neural_arena', 'neural_ppo', 'bot_elo_matches', 'bot_match_strategy']
    found = set()
    while pending:
        name = pending.pop() + '.py'
        path = _SOURCE / name
        if name in found or not path.is_file():
            continue
        found.add(name)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module:
                    pending.append(node.module.split('.')[0])
                else:
                    pending.extend(alias.name for alias in node.names)
    return sorted(found | {'__init__.py', 'bot_elo_series.py', 'bot_stream_battles.py'})


def _library_paths():
    from .native_platform import SERVER_CRATES, library_filename
    result = {crate: _SOURCE / 'native' / crate / library_filename(crate)
              for crate in (*SERVER_CRATES, 'rapier_dynamic')}
    for name in ('pybullet', 'solbreaker._support_checks', 'solbreaker._contact_queries'):
        spec = util.find_spec(name)
        result[name] = Path(spec.origin) if spec and spec.origin else None
    return result


def _engine(names=None):
    packages = ('numpy', 'torch', 'pybullet', 'lz4', 'PyYAML')
    # Bind the numerical worker separately from reporting and cache management code.
    worker = ast.dump(ast.parse(inspect.getsource(_play)).body[0])
    return dict(sources={name: _hash(_SOURCE / name) for name in names or _source_names()},
                worker_sha256=sha256(worker.encode()).hexdigest(),
                libraries={k: _hash(p) if p and p.is_file() else None for k, p in _library_paths().items()},
                runtime=[platform.system(), platform.machine(), platform.python_version()],
                packages={name: metadata.version(name) for name in packages},
                environment={key: sha256(value.encode()).hexdigest() for key, value in os.environ.items()
                             if key.startswith(_ENGINE_ENV)})


def _asset_paths(game, cases):
    from .map_catalog import load_map_spec
    from .bot_elo_matches import _equipped, lineup_for
    root = Path(game)
    data = root / 'Data'
    paths = {p for p in (data / 'XML').rglob('*') if p.is_file()}
    paths.update(data / k for k in ('maps.yaml.dvpl', 'version.txt.dvpl'))
    for key in {case['map'] for case in cases}:
        spec = load_map_spec(root, key)
        paths.update(getattr(spec, field) for field in
                     ('geometry_path', 'scene_path', 'heightmap_path', 'lka_path', 'mkm_path', 'effects_path'))
    for nation, tank in {v for case in cases for v in lineup_for(case['seed'], case['lineup'])}:
        definition = _equipped(root, nation, tank).definition
        paths.add(data / '3d/Tanks/Parameters' / nation / (tank + '.yaml.dvpl'))
        for base in (definition.visual_asset, definition.collision_asset):
            paths.update(Path(str(base) + suffix) for suffix in ('.sc2.dvpl', '.scg.dvpl'))
    return sorted(paths)


def _assets_digest(game, names):
    root = Path(game)
    return _digest({name: _hash(root / name) for name in names})


def _entry_hashes(game, cases):
    from .neural_arena import opening_observations
    entries = {}
    for case in cases:
        key = _opening_key(case)
        if key not in entries:
            observation = opening_observations(game, case['map'], case['seed'], case['lineup'],
                                               case['candidate_side'])
            entries[key] = _digest(observation['entry'])
    return entries


def _opening_key(case):
    return f"{case['map']}/{case['seed']}/{case['lineup']}"


def _bound_play(task):
    native_task, expected, names, assets_hash = task
    if _engine(expected['sources']) != expected or _assets_digest(native_task[0], names) != assets_hash:
        raise ValueError('Native evaluation worker differs from pinned simulator or game assets')
    return _play(native_task)


def _pin(root, output, ref, suffix):
    from .connection import atomic_write
    from .neural_training import _artifact
    match = re.fullmatch(r'artifacts/([a-f0-9]{64})\.' + re.escape(suffix), str(ref))
    if not match:
        raise ValueError('Invalid content-addressed evaluation artifact')
    dest = output / ref
    if dest.is_file():
        _artifact(output, ref)
    else:
        data = _artifact(root, ref)
        dest.parent.mkdir(exist_ok=True)
        atomic_write(dest, data)
    return str(dest), match[1]


def _seal(row, provenance):
    row = dict(row, provenance_sha256=provenance)
    return dict(row, receipt_sha256=_digest(row))


def _validate_activity(row, candidate_side, arm, rival, mode):
    from .neural_training import validate_combat_activity

    participant = 'neural' if arm in ('initial', 'trained') else arm
    validate_combat_activity(row.get('combat_supplies'), candidate_side, mode, rival, candidate=participant)
    scores = row.get('teams')
    if not isinstance(scores, dict) or set(scores) != {'1', '2'}:
        raise ValueError('Evaluation receipt is missing its per-team scoring evidence')

    def count(value):
        return type(value) is int and value >= 0

    for score in scores.values():
        if not isinstance(score, dict) or not all(count(score.get(k)) for k in ('shots', 'hits', 'damage', 'kills')):
            raise ValueError('Invalid team score counters in evaluation receipt')

    movement = row.get('movement')
    if arm == 'incumbent':
        if movement != {}:
            raise ValueError('Incumbent movement is not selected from the neural action menu')
        return
    keys = ('decisions_with_alternatives', 'voluntary_holds', 'visible_choices', 'visible_voluntary_holds')
    if not isinstance(movement, dict) or set(movement) != set(keys) or not all(count(n) for n in movement.values()):
        raise ValueError('Invalid movement counters in evaluation receipt')
    decisions, holds, visible, visible_holds = (movement[k] for k in keys)
    if not (visible_holds <= holds <= decisions and visible_holds <= visible <= decisions
            and visible - visible_holds <= decisions - holds):
        raise ValueError('Inconsistent movement counters in evaluation receipt')


def _validate(row, case, arm, rival, model, provenance, entry, *, combat_controller='stock', training_identity=None):
    if not isinstance(row, dict):
        raise ValueError('Invalid evaluation receipt')
    body = {k: v for k, v in row.items() if k != 'receipt_sha256'}
    if row.get('receipt_sha256') != _digest(body) or row.get('provenance_sha256') != provenance:
        raise ValueError('Evaluation receipt checksum or provenance changed')
    if row.get('combat_controller', 'stock') != combat_controller:
        raise ValueError('Evaluation receipt has a different combat controller')
    if training_identity is not None:
        if row.get('training_identity_sha256') != training_identity or 'combat_controller' not in row:
            raise ValueError('Evaluation receipt is missing its training identity or combat controller')
        _validate_activity(row, case['candidate_side'], arm, rival, combat_controller)
    if (_digest(row.get('case')) != _digest(case) or row.get('arm') != arm or row.get('opponent') != rival
            or 'policy_sha256' not in row or row['policy_sha256'] != model):
        raise ValueError('Evaluation receipt belongs to a different case or controller')
    winner, score = row.get('winner'), row.get('score')
    if (type(winner) is not int or winner not in (0, 1, 2) or type(score) not in (int, float)
            or score != (.5 if winner == 0 else float(winner == case['candidate_side']))):
        raise ValueError('Evaluation receipt score does not match its winning side')
    if (not _HEX.fullmatch(str(entry)) or row.get('entry_sha256') != entry or
            any(type(row.get(k)) is not int or row[k] <= 0 for k in ('ticks', 'native_steps'))
            or row['native_steps'] > 14 * row['ticks'] or row.get('reason') not in ('timeout', 'elimination', 'capture')
            or not isinstance(row.get('neural'), dict)):
        raise ValueError('Evaluation receipt has invalid opening, physics or finish evidence')


def _read_run(root):
    """Read one committed PPO or population parent. In-flight proposals are never selectable."""
    from .neural_training import _artifact, read_checkpoint
    try:
        return read_checkpoint(root)
    except ValueError:
        from .neural_population import FORMAT
        state = json.loads((root / 'state.json').read_bytes())
        if not isinstance(state, dict) or state.get('format') != FORMAT:
            raise

    from .neural_population_games import _CADENCE
    from .neural_subspace import MAX_DIMENSIONS

    def integer(value, lo, hi):
        return type(value) is int and lo <= value <= hi

    for key, suffix in [('base', 'policy.npz'), ('model', 'policy.npz'), ('position', 'position.json'),
                        ('capture_routes', 'routes.json')]:
        if not re.fullmatch(r'artifacts/[a-f0-9]{64}\.' + re.escape(suffix), str(state.get(key))):
            raise ValueError('Invalid population checkpoint artifact')
    config, center = state.get('configuration'), state.get('center')
    if not isinstance(config, dict):
        raise ValueError('Invalid population configuration')
    maps, radius = config.get('maps'), config.get('radius')
    if (not integer(config.get('seed'), 0, 2**63-1) or not integer(config.get('dimensions'), 1, MAX_DIMENSIONS)
            or not integer(config.get('pairs'), 1, 32) or not integer(config.get('blocks'), 1, 64)
            or type(radius) not in (int, float) or not 0 < radius <= 100
            or not isinstance(maps, list) or not maps or not all(isinstance(k, str) and k for k in maps)
            or len(set(maps)) != len(maps) or not isinstance(center, list) or len(center) != config['dimensions']
            or not all(type(x) in (int, float) and math.isfinite(x) for x in center)
            or not _HEX.fullmatch(str(state.get('basis_sha256', '')))):
        raise ValueError('Invalid population configuration, subspace or parent coefficients')
    generation, accepted, matches = (state.get(k) for k in ('generation', 'accepted', 'matches'))
    if (type(generation) is not int or generation < 0 or not integer(accepted, 0, generation)
            or type(matches) is not int or matches < generation
            or not isinstance(state.get('opponents'), list) or not state['opponents']
            or state['opponents'][0] != state['base']
            or (not accepted and (any(center) or state['model'] != state['base']))):
        raise ValueError('Invalid committed population progress')
    if generation:
        result = json.loads((root / f'generation-{generation:05}' / 'result.json').read_bytes())
        if (not isinstance(result, dict) or result.get('generation') != generation
                or not isinstance(result.get('chosen'), str) or not isinstance(result.get('weights'), dict)
                or not isinstance(result.get('coefficients'), dict)
                or result['weights'].get(result['chosen']) != state['model']
                or result['coefficients'].get(result['chosen']) != center):
            raise ValueError('Population parent differs from its committed generation')
    elif matches:
        raise ValueError('Unstarted population run has committed games')
    # The population runner permanently retains both the founder and all promoted parents.
    for ref in {state['base'], state['model']}:
        _artifact(root, ref)
    return dict(state, initial_model=state['base'], configuration=dict(config, decision_seconds=_CADENCE))


def _training_identity(state):
    # A growing run changes its current model, but its starting weights and settings stay fixed.
    initial = state.get('initial_model') or state['opponents'][0]
    identity = dict(initial=initial, configuration=state['configuration'])
    if 'combat_controller' in state['configuration']:
        pin = state.get('combat_sources_sha256')
        if not _HEX.fullmatch(str(pin)):
            raise ValueError('Training run is missing its combat controller source fingerprint')
        identity['combat_sources_sha256'] = pin
    elif state.get('combat_sources_sha256') is not None:
        raise ValueError('Training run has a combat source fingerprint without a configured controller')
    if state.get('format') == 'solbreaker-neural-population-v1':
        identity.update(format=state['format'], basis_sha256=state['basis_sha256'])
    return _digest(identity)


def _activity(results):
    """Accumulate observable actions per matchup, preserving the candidate and opponent roles."""
    by_matchup = {}
    for row in results:
        matchup = f"{row['arm']}/{row['opponent']}"
        if matchup not in by_matchup:
            by_matchup[matchup] = dict(movement=Counter(), candidate=Counter(), opponent=Counter())
        counts = by_matchup[matchup]
        counts['movement'].update(row['movement'])
        candidate = row['case']['candidate_side']
        drive = row['neural'].get(str(candidate), {})
        for field in ('visible_drive_ticks', 'visible_move_orders', 'visible_movement_inputs', 'visible_move_distance_m'):
            if field in drive:
                counts['movement'][field] += drive[field]
        for role, team in (('candidate', candidate), ('opponent', 3 - candidate)):
            side = str(team)
            actual = row['combat_supplies'][side]
            counts[role].update(actual['consumable_uses'])
            counts[role]['shell_switches'] += actual['shell_switches']
            counts[role].update({key: row['teams'][side][key] for key in ('shots', 'hits', 'damage', 'kills')})
    return by_matchup


def _bind_inputs(root, output, state, arms):
    path = output / 'checkpoints.json'
    bound = json.loads(path.read_bytes()) if path.exists() else {}
    if not isinstance(bound, dict) or set(bound) - {'trained', 'initial', 'position', 'capture_routes'}:
        raise ValueError('Invalid frozen evaluation checkpoint references')
    result = {}
    for key, suffix in [('position', 'position.json'), ('capture_routes', 'routes.json'),
                        *((arm, 'policy.npz') for arm in arms if arm in ('initial', 'trained'))]:
        if key in ('position', 'capture_routes'):
            ref = state[key]
            if key in bound and bound[key] != ref:
                raise ValueError('Evaluation incumbent differs from the frozen checkpoint')
        elif key in bound:
            ref = bound[key]
            if key == 'initial' and 'base' in state and ref != state['initial_model']:
                raise ValueError('Evaluation initial model differs from the population starting policy')
        else:
            ref = (state.get('initial_model') or state['opponents'][0]) if key == 'initial' else state['model']
        try:
            result[key] = _pin(root, output, ref, suffix)
        except FileNotFoundError:
            # The trainer may commit and collect an unpinned latest checkpoint before the first open.
            if key != 'trained' or key in bound:
                raise
            latest = _read_run(root)
            if _training_identity(latest) != _training_identity(state):
                raise ValueError('Training run changed while freezing its evaluation checkpoint')
            ref = latest['model']
            result[key] = _pin(root, output, ref, suffix)
        bound[key] = ref
    return result, bound



def evaluate(
    game,
    run_dir,
    output,
    *,
    maps,
    seed=719384,
    blocks=None,
    workers=1,
    arms=('incumbent', 'scripted', 'initial', 'trained'),
    combat_controller=None,
    progress=print,
    room_limit=None,
):
    from .neural_training import _worker_environment, combat_controller as configured_controller
    from .bot_stream_battles import _isolated_map

    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('Choose between one and 64 evaluation workers')
    if not arms or len(set(arms)) != len(arms) or any(arm not in _ARMS for arm in arms):
        raise ValueError('Choose unique evaluation controllers')
    root, output = Path(run_dir), Path(output)
    if root.resolve() == output.resolve():
        raise ValueError('Use a separate directory for evaluation results')
    state = _read_run(root)
    training_controller = configured_controller(state['configuration'])
    requested = None if combat_controller is None else configured_controller({'combat_controller': combat_controller})
    training_identity = _training_identity(state)
    if seed == state['configuration']['seed']:
        raise ValueError('Use a dedicated evaluation seed')
    blocks = len(maps) if blocks is None else blocks
    cases = plan_openings(maps, seed, blocks)
    # PPO, evaluation and population openings occupy distinct native seed namespaces.
    for case in cases:
        case['seed'] = case['seed'] | (1 << 32)
    from .map_catalog import load_map_spec

    directory = Path(__file__).parent
    files = (
        'neural_arena.py',
        'neural_ppo.py',
        'bot_ai.py',
        'bot_navigation.py',
        'bot_elo_matches.py',
        'arena.py',
    )
    protocol = dict(
        schema=1,
        cases=cases,
        seed=seed,
        mode='greedy',
        decision_seconds=state['configuration']['decision_seconds'],
        position=state['position'],
        routes=state['capture_routes'],
        geometry={k: _hash(load_map_spec(game, k).geometry_path) for k in maps},
        sources={name: _hash(directory / name) for name in files},
    )
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output), _worker_environment():
        plan = output / 'openings.json'
        pin = output / 'provenance.json'
        saved = json.loads(plan.read_bytes()) if plan.is_file() else None
        if saved is not None and (not isinstance(saved, dict) or saved.get('schema') not in (1, 2)):
            raise ValueError('Unrecognized evaluation opening schema')
        if saved is not None and saved['schema'] == 2 and 'combat_controller' not in saved:
            raise ValueError('Evaluation opening is missing its combat controller')
        frozen_controller = configured_controller(saved) if saved is not None else None
        effective = requested or frozen_controller or training_controller
        if frozen_controller is not None and effective != frozen_controller:
            raise ValueError('Existing evaluation used a different combat controller; choose a new output directory')
        if saved is None or saved['schema'] == 2:
            protocol.update(schema=2, combat_controller=effective)
        if saved is not None and saved != protocol:
            raise ValueError('Existing evaluation directory belongs to another opening or engine')
        existing_receipts = any(output.glob('*-[0-9][0-9][0-9].json'))
        checkpoints_path = output / 'checkpoints.json'
        if existing_receipts and not all(path.is_file() for path in (plan, pin, checkpoints_path)):
            raise ValueError('Existing evaluation receipts are missing their frozen provenance')
        assets, checkpoints = _bind_inputs(root, output, state, arms)
        engine = _engine()
        names = tuple(p.relative_to(game).as_posix() for p in _asset_paths(game, cases))
        assets_hash = _assets_digest(game, names)
        context = dict(schema=protocol['schema'], openings_sha256=_digest(protocol), engine=engine,
                       game_assets_sha256=assets_hash, training_identity_sha256=training_identity)
        if protocol['schema'] == 2:
            context.update(combat_controller=effective, training_combat_controller=training_controller,
                           training_combat_sources_sha256=state.get('combat_sources_sha256'))
        if pin.exists():
            provenance = json.loads(pin.read_bytes())
            if (not isinstance(provenance, dict) or
                    {k: v for k, v in provenance.items() if k != 'entries'} != context):
                raise ValueError('Evaluation simulator, game assets or source training run differ from the frozen provenance')
            entries = provenance.get('entries')
            if (not isinstance(entries, dict) or set(entries) != {_opening_key(case) for case in cases}
                    or any(not _HEX.fullmatch(str(v)) for v in entries.values())):
                raise ValueError('Evaluation has incomplete frozen opening entries')
        else:
            provenance = dict(context, entries=_entry_hashes(game, cases))
            _save(pin, provenance)
        if not plan.exists():
            _save(plan, protocol)
        _save(checkpoints_path, checkpoints)
        fingerprint = _digest(provenance)
        tasks, paths = [], []

        def validate(row, case, arm, rival):
            model = assets.get(arm)
            _validate(row, case, arm, rival, model[1] if model else None, fingerprint,
                      provenance['entries'][_opening_key(case)], combat_controller=effective,
                      training_identity=training_identity if protocol['schema'] == 2 else None)

        for arm in arms:
            for rival in ('stock', 'incumbent'):
                for idx, case in enumerate(cases):
                    path = output / f'{arm}-{rival}-{idx:03}.json'
                    if path.exists():
                        validate(json.loads(path.read_bytes()), case, arm, rival)
                        continue
                    paths.append(path)
                    inputs = (assets['position'], assets['capture_routes'], assets.get(arm))
                    native_task = (str(game), case, arm, rival, inputs, protocol['decision_seconds'], effective)
                    tasks.append((native_task, engine, names, assets_hash))

        def record(idx, row):
            if protocol['schema'] == 2:
                row = dict(row, training_identity_sha256=training_identity)
            row = _seal(row, fingerprint)
            _, case, arm, rival, _, _, _ = tasks[idx][0]
            validate(row, case, arm, rival)
            _save(paths[idx], row)
            if progress:
                progress(f'evaluation {paths[idx].stem} score={row["score"]}')

        if room_limit is not None:
            from .neural_room_scheduler import adaptive_rooms
            adaptive_rooms(_bound_play, tasks, workers, room_limit=room_limit, on_result=record)
        elif workers == 1:
            for i, task in enumerate(tasks):
                record(i, _bound_play(task))
        elif tasks:
            _isolated_map(_bound_play, tasks, workers, on_result=record)
        results, counts, rating_games = [], {}, []
        for arm in arms:
            for rival in ('stock', 'incumbent'):
                tally = Counter()
                for idx, case in enumerate(cases):
                    row = json.loads((output / f'{arm}-{rival}-{idx:03}.json').read_bytes())
                    validate(row, case, arm, rival)
                    score = row['score']
                    tally[{1: 'wins', 0.5: 'draws', 0: 'losses'}[score]] += 1
                    if arm != rival:
                        rating_games.append(GameResult(str(case['block']), arm, rival, score))
                    results.append(row)
                counts[f'{arm}/{rival}'] = {k: tally[k] for k in ('wins', 'draws', 'losses')}
        report = dict(
            matches=len(results),
            counts=counts,
            ladder=rate_ladder(rating_games),
            model=checkpoints.get('trained'),
            initial_model=checkpoints.get('initial'),
            provenance_sha256=fingerprint,
            independent_openings=blocks,
            seed=seed,
            method='Stock fixed at 100. Simultaneous 95% grouped-opening intervals. Incumbent mirror excluded from rating.',
        )
        if protocol['schema'] == 2:
            report.update(training_identity_sha256=training_identity, training_combat_controller=training_controller,
                          training_combat_sources_sha256=state.get('combat_sources_sha256'),
                          combat_controller=effective, activity=_activity(results))
        _save(output / 'evaluation.json', report)
        return report
