"""Local entry points for training, serving and measuring replay-derived bots."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from .connection import atomic_write


def _encode(document):
    return json.dumps(document, separators=(',', ':'), allow_nan=False).encode()


def _check_outputs(outputs, inputs):
    destinations = [p.resolve() for p in outputs]
    if len(set(destinations)) != len(destinations) or set(destinations).intersection(
            Path(p).resolve() for p in inputs if p is not None):
        raise ValueError('Model and report destinations must be distinct from the inputs')
    if any(p.is_symlink() or p.exists() and not p.is_file() for p in outputs):
        raise ValueError('Expected regular files for model and report destinations')


def train_from_replays(manifest, game, output):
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
    _check_outputs([output / name for name in names], [manifest, *paths])
    selection = game or default_game()
    resources = resolve_resource_root(selection) if selection else None
    try:
        matches = matches_from_records(extract(paths)['matches'], resources)
        movement, report = train(matches)
        groups, total = {}, Counter()
        for path in paths:
            key, rows, counts = replay_choices(path)
            groups[key] = rows
            total.update(counts)
        target, target_report = experiment(groups, report['split'], dict(total))
        reference = summarize(paths)
    except (ReplayError, zipfile.BadZipFile, KeyError, TypeError) as exc:
        raise ValueError(f'Could not validate the selected native replays: {exc}') from exc

    movement_data, target_data = _encode(movement.to_dict()), _encode(target.to_dict())
    report['model_sha256'] = hashlib.sha256(movement_data).hexdigest()
    target_report['model_sha256'] = hashlib.sha256(target_data).hexdigest()
    payloads = (movement_data, target_data, _encode(reference), _encode(target_report), _encode(report))
    output.mkdir(parents=True, exist_ok=True)
    for name, data in zip(names, payloads):
        atomic_write(output / name, data)
    return dict(matches=len(matches), output_dir=str(output), test=report['test'],
                opponent_choice=target_report.get('reason'), human_reference=reference)


def _load_models(movement_path, target_path, gate_path):
    movement = target = gate = None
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
    return movement, target, gate


@contextmanager
def serve_policies(movement_path=None, target_path=None, gate_path=None):
    overrides = {name: str(Path(path).expanduser().resolve()) for name, path in (
        ('SOLBREAKER_BOT_POLICY', movement_path), ('SOLBREAKER_TARGET_POLICY', target_path),
        ('SOLBREAKER_BOT_GATE', gate_path)) if path is not None}
    previous = {key: os.environ.get(key) for key in overrides}
    effective = os.environ | overrides
    _load_models(effective.get('SOLBREAKER_BOT_POLICY'), effective.get('SOLBREAKER_TARGET_POLICY'),
                 effective.get('SOLBREAKER_BOT_GATE'))
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def evaluate_models(args):
    from .bot_policy_evaluation import DEFAULT_MAPS, DEFAULT_SEEDS, evaluate
    from .resource_source import resolve_resource_root

    paths = (args.movement_policy, args.target_policy, args.movement_gate)
    _check_outputs([args.output], paths)
    movement, target, gate = _load_models(*paths)
    if movement is None and target is None:
        raise ValueError('Select a movement or opponent-choice model to evaluate')

    def configure(director, team):
        if target:
            director.set_target_policy(target, (team,))
        if gate:
            gate.attach(director, team)

    def progress(row):
        print(f"Finished {row['map']}, seed {row['seed']}, learned team {row['learned_team']}", file=sys.stderr)

    report = evaluate(resolve_resource_root(args.game), movement, configure=configure,
                      maps=args.maps or DEFAULT_MAPS, seeds=args.seeds or DEFAULT_SEEDS,
                      minutes=args.minutes, progress=progress)
    report['models'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in zip(('movement', 'opponent_choice', 'gate'), paths) if path}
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
