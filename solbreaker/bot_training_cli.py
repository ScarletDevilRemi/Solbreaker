"""Local entry points for training, serving and measuring replay-derived bots."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

from .connection import atomic_write


def _encode(document):
    return json.dumps(document, separators=(',', ':'), allow_nan=False).encode()


def _check_outputs(outputs, inputs):
    destinations = [p.resolve() for p in outputs]
    sources = {Path(p).expanduser().resolve() for p in inputs if p is not None}
    if (len(set(destinations)) != len(destinations) or set(destinations) & sources
            or any(dst.exists() and src.exists() and dst.samefile(src)
                   for dst in destinations for src in sources)):
        raise ValueError('Model and report destinations must be distinct from the inputs')
    if any(p.is_symlink() or p.exists() and not p.is_file() for p in outputs):
        raise ValueError('Expected regular files for model and report destinations')


def train_from_replays(manifest, game, output, *, save_demonstrations=False, save_team_activity=False):
    from .bot_demonstrations import extract
    from .bot_reference import summarize
    from .management import default_game
    from .replay_inspector import ReplayError
    from .resource_source import resolve_resource_root
    from .train_bot import matches_from_records, train
    from .train_bot_target import experiment, replay_choices

    with manifest.open('rb') as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError('Replay manifest is too large')
    entries = json.loads(raw)
    if (not isinstance(entries, list) or not 5 <= len(entries) <= 1000
            or not all(isinstance(p, str) and p for p in entries)):
        raise ValueError('Provide a JSON array of five to 1,000 local replay paths')
    paths = [manifest.parent / Path(p).expanduser() for p in entries]
    names = ('movement-policy.json', 'target-policy.json', 'human-reference.json',
             'target-training-report.json', 'training-report.json')
    if save_demonstrations:
        names += ('trajectories.json', 'ally-openings.json')
    if save_team_activity:
        names += ('team-activity.json',)
    _check_outputs([output / name for name in names], [manifest, *paths])
    selection = game or default_game()
    resources = resolve_resource_root(selection) if selection else None
    if (save_demonstrations or save_team_activity) and resources is None:
        raise ValueError('Select installed game resources to resolve recorded teammate vehicle classes')
    try:
        captures = extract(paths)
        matches = matches_from_records(captures['matches'], resources)
        movement, report = train(matches)
        groups, total = {}, Counter()
        for path in paths:
            key, rows, counts = replay_choices(path)
            groups[key] = rows
            total.update(counts)
        target, target_report = experiment(groups, report['split'], dict(total))
        reference = summarize(paths)
        if save_demonstrations or save_team_activity:
            from .bot_team_openings import extract_ally_openings
        if save_demonstrations:
            allies = extract_ally_openings(paths, report['split']['train'], resources)
        if save_team_activity:
            activity = extract_ally_openings(paths, report['split']['train'], resources, full_match=True)
    except (ReplayError, zipfile.BadZipFile, KeyError, TypeError) as exc:
        raise ValueError(f'Could not validate the selected native replays: {exc}') from exc

    movement_data, target_data = _encode(movement.to_dict()), _encode(target.to_dict())
    report['model_sha256'] = hashlib.sha256(movement_data).hexdigest()
    target_report['model_sha256'] = hashlib.sha256(target_data).hexdigest()
    payloads = (movement_data, target_data, _encode(reference), _encode(target_report), _encode(report))
    if save_demonstrations:
        payloads += (_encode(captures), _encode(allies))
    if save_team_activity:
        payloads += (_encode(activity),)
    from .bot_training_output import publish_training
    publish_training(output, dict(zip(names, payloads, strict=True)))
    return dict(matches=len(matches), output_dir=str(output), test=report['test'],
                opponent_choice=target_report.get('reason'), human_reference=reference)


def _load_models(movement_path, target_path, gate_path, opening_path=None, position_path=None, capture_route_path=None):
    movement = target = gate = opening = position = capture_route = None
    if movement_path:
        from .learned_bot import MovementPolicy
        movement = MovementPolicy.load(movement_path)
    if target_path:
        from .bot_target_policy import TargetPolicy
        target = TargetPolicy.load(target_path)
    if gate_path:
        if movement is None:
            raise ValueError('A movement gate requires its matching movement policy')
        from .bot_gate import MovementGate
        gate = MovementGate.load(gate_path, movement)
    if opening_path:
        from .bot_opening import OpeningPolicy
        opening = OpeningPolicy.load(opening_path)
    if position_path:
        from .bot_position_policy import PositionPolicy
        position = PositionPolicy.load(position_path)
    if capture_route_path:
        from .bot_capture_memory import CaptureRoutePolicy
        capture_route = CaptureRoutePolicy.load(capture_route_path)
    return movement, target, gate, opening, position, capture_route


_MODEL_NAMES = ('movement', 'opponent_choice', 'gate', 'opening', 'position', 'capture_route')
_MODEL_ENV = ('SOLBREAKER_BOT_POLICY', 'SOLBREAKER_TARGET_POLICY', 'SOLBREAKER_BOT_GATE',
              'SOLBREAKER_OPENING_POLICY', 'SOLBREAKER_POSITION_POLICY', 'SOLBREAKER_CAPTURE_ROUTE_POLICY')


@contextmanager
def _model_snapshots(paths, *, names=_MODEL_NAMES):
    from .bot_capture_memory import MAX_MODEL_BYTES as CAPTURE_ROUTE_BYTES
    from .bot_training_output import stable_training_sources
    from .learned_bot import MAX_MODEL_BYTES

    fingerprints = {}
    snapshots = []
    with tempfile.TemporaryDirectory(prefix='solbreaker-bot-models-') as temporary:
        with stable_training_sources(paths) as sources:
            limits = dict(movement=MAX_MODEL_BYTES, opponent_choice=8192, gate=4096,
                          opening=4096, position=65536, opponent_position=65536, capture_route=CAPTURE_ROUTE_BYTES,
                          combat_roster=8 << 20)
            for name, path in zip(names, sources, strict=True):
                if not path:
                    snapshots.append(None)
                    continue
                limit = limits[name]
                with Path(path).expanduser().open('rb') as source:
                    raw = source.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError(f'Oversized {name} model')
                snapshot = Path(temporary) / name
                atomic_write(snapshot, raw)
                snapshots.append(snapshot)
                fingerprints[name] = hashlib.sha256(raw).hexdigest()
        yield snapshots, fingerprints


@contextmanager
def serve_combat_roster(path=None, side=None):
    """Pin one frozen combat checkpoint for the lifetime of the server and its room owners."""
    model_key = 'SOLBREAKER_COMBAT_ROSTER_POLICY'
    side_key = 'SOLBREAKER_COMBAT_ROSTER_SIDE'
    previous = {key: os.environ.get(key) for key in (model_key, side_key)}
    source = path if path is not None else previous[model_key]
    selected_side = side if side is not None else previous[side_key]
    if not source:
        if selected_side is not None:
            raise ValueError('A combat roster side requires a combat roster policy')
        yield
        return
    if selected_side is None:
        selected_side = 'both'
    if selected_side not in ('both', '1', '2'):
        raise ValueError('Choose combat roster side both, 1 or 2')
    try:
        from .neural_blitz_combat_ppo import CombatPolicy
    except ImportError as error:
        raise ValueError('Install the neural training dependencies to serve a combat checkpoint') from error
    with _model_snapshots((source,), names=('combat_roster',)) as (files, fingerprints):
        CombatPolicy.load(files[0])
        print(f"Training room combat policy {fingerprints['combat_roster']} (side {selected_side})", file=sys.stderr)
        os.environ.update({model_key: str(files[0]), side_key: selected_side})
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


@contextmanager
def serve_policies(movement_path=None, target_path=None, gate_path=None, opening_path=None, position_path=None,
                   capture_route_path=None, *, match_strategy=None, practice_fittings=False):
    from .bot_match_strategy import MatchStrategy

    key = 'SOLBREAKER_BOT_MATCH_STRATEGY'
    previous = os.environ.get(key)
    selected = previous if match_strategy is None else match_strategy
    if selected and selected not in MatchStrategy.VARIANTS:
        raise ValueError(f'Unknown bot match strategy {selected!r}. Choose from {", ".join(MatchStrategy.VARIANTS)}')
    changes = {}
    if match_strategy is not None:
        changes[key] = match_strategy
    if practice_fittings:
        changes['SOLBREAKER_PRACTICE_FITTINGS'] = '1'
    old = {name: os.environ.get(name) for name in changes}
    with _serve_models(movement_path, target_path, gate_path, opening_path, position_path, capture_route_path):
        os.environ.update(changes)
        try:
            yield
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


@contextmanager
def _serve_models(movement_path, target_path, gate_path, opening_path, position_path, capture_route_path):
    previous = [os.environ.get(key) for key in _MODEL_ENV]
    options = (movement_path, target_path, gate_path, opening_path, position_path, capture_route_path)
    paths = tuple(path if path is not None else inherited for path, inherited in zip(options, previous))
    if not any(paths):
        yield
        return
    # Child arena processes open models by path when a room starts. The files
    # must outlive those workers even if the user's original weights change.
    with _model_snapshots(paths) as (snapshots, _):
        _load_models(*snapshots)
        try:
            for key, path in zip(_MODEL_ENV, snapshots):
                if path is not None:
                    os.environ[key] = str(path)
            yield
        finally:
            for key, path, original in zip(_MODEL_ENV, snapshots, previous):
                if path is not None:
                    if original is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = original


def _evaluate_map(job):
    from .bot_policy_evaluation import evaluate
    game, key, seeds, minutes, models, reference, difficulty = job
    movement, target, gate, opening, position, capture_route, opponent_position = models

    def configure(director, team):
        if target:
            director.set_target_policy(target, (team,))
        if gate:
            gate.attach(director, team)
        if opening:
            opening.attach(director, team)
        if position is not None or opponent_position is not None:
            director.set_position_policy(position, (team,), opponent_policy=opponent_position)
        if capture_route is not None:
            director.set_capture_route_policy(capture_route, (team,))

    def progress(row):
        print(f"Finished {row['map']}, seed {row['seed']}, learned team {row['learned_team']}", file=sys.stderr)

    return evaluate(game, movement, configure=configure, maps=(key,), seeds=seeds, minutes=minutes,
                    progress=progress, check_reference=reference, difficulty=difficulty)


def evaluate_models(args):
    from concurrent.futures import ProcessPoolExecutor
    from .bot_policy_evaluation import DEFAULT_MAPS, DEFAULT_SEEDS, summarize
    from .bot_position_policy import PositionPolicy
    from .resource_source import resolve_resource_root

    opponent_path = getattr(args, 'opponent_position_policy', None)
    paths = (args.movement_policy, args.target_policy, args.movement_gate,
             args.opening_policy, args.position_policy, getattr(args, 'capture_route_policy', None), opponent_path)
    _check_outputs([args.output], paths)
    if not any(paths):
        raise ValueError('Select at least one bot policy to evaluate')
    maps = tuple(args.maps or DEFAULT_MAPS)
    if len(set(maps)) != len(maps) or not 1 <= args.workers <= 16:
        raise ValueError('Supply distinct evaluation maps and one to sixteen workers')
    # Pin the exact bytes once so the reported fingerprints match every worker,
    # including when a training job publishes new weights during evaluation.
    with _model_snapshots(paths, names=(*_MODEL_NAMES, 'opponent_position')) as (snapshots, fingerprints):
        *primary, opponent_snapshot = snapshots
        opponent = PositionPolicy.load(opponent_snapshot) if opponent_snapshot else None
        models = (*_load_models(*primary), opponent)
    game = resolve_resource_root(args.game)
    jobs = [(game, key, args.seeds or DEFAULT_SEEDS, args.minutes, models, i == 0, args.room_difficulty)
            for i, key in enumerate(maps)]
    start = time.perf_counter()
    workers = min(args.workers, len(maps))
    if workers == 1:
        parts = list(map(_evaluate_map, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_evaluate_map, jobs))
    matches = [row for part in parts for row in part['matches']]
    report = dict(protocol=dict(parts[0]['protocol'], maps=maps), models=fingerprints,
                  reference=parts[0]['reference'], matches=matches, summary=summarize(matches),
                  wall_seconds=round(time.perf_counter()-start, 6), concurrent_maps=workers)
    if opponent_path:
        report['protocol']['position_model_roles'] = dict(
            learned='position' if args.position_policy else 'stock', baseline='opponent_position')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, _encode(report))
    return dict(output=str(args.output), summary=report['summary'])


def fit_gate(args):
    from .bot_gate_training import train_gate
    from .resource_source import resolve_resource_root
    gate_file = args.output_dir / 'movement-gate.json'
    metrics_file = args.output_dir / 'gate-training-report.json'
    _check_outputs([gate_file, metrics_file], [args.movement_policy])
    gate, report = train_gate(resolve_resource_root(args.game), args.movement_policy, workers=args.workers)
    gate.save(gate_file)
    atomic_write(metrics_file, _encode(report))
    return dict(gate=str(gate_file), report=str(metrics_file), selected=report['selected'])


def fit_opening(args):
    from .bot_opening_training import train_opening
    from .resource_source import resolve_resource_root
    weights = args.output_dir / 'opening-policy.json'
    metrics_file = args.output_dir / 'opening-training.json'
    _check_outputs([weights, metrics_file], [])
    opening, report = train_opening(resolve_resource_root(args.game), workers=args.workers,
                                   objective=args.training_objective)
    opening.save(weights)
    atomic_write(metrics_file, _encode(report))
    return dict(policy=str(weights), report=str(metrics_file))
