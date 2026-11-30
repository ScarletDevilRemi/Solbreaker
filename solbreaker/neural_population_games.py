"""Play paired greedy native games for population training. Score each win/draw/loss as 1/0.5/0."""
from functools import partial
from hashlib import sha256
from pathlib import Path
import re

from .bot_stream_battles import _isolated_map
from .neural_evaluation import _asset_paths, _assets_digest, _digest, _engine, _entry_hashes, _opening_key, _seal
from .neural_training import _worker_environment, combat_controller as saved_combat_controller, validate_combat_activity
from .resource_source import resolve_resource_root

# PPO and teacher seeds occupy [0, 2**32); all normal greedy evaluation uses [2**32, 2**33).
TRAIN_SEED_START = 1 << 33
TRAIN_SEED_STOP = TRAIN_SEED_START + (1 << 32)
_HASH = re.compile('[0-9a-f]{64}')
_CASE_FIELDS = {'block', 'map', 'seed', 'lineup', 'candidate_side', 'opponent'}
_CADENCE = 4.


def _names(names):
    return (bool(names) and all(isinstance(n, str) and n and n.strip() == n for n in names)
            and len(set(names)) == len(names))


def plan_cases(maps, *, seed, generation, blocks, opponents=('stock', 'incumbent')):
    """Choose a rotating subset of maps. Each opening and opponent is identical for all candidates."""
    maps, opponents = tuple(maps), tuple(opponents)
    if (not _names(maps) or not _names(opponents) or type(seed) is not int or seed < 0
            or type(generation) is not int or generation < 0 or type(blocks) is not int or blocks < 1):
        raise ValueError('Supply unique maps and opponents, nonnegative seed and generation, and positive blocks')
    cases = []
    for block in range(blocks):
        index = generation * blocks + block
        map_key = maps[(index + seed) % len(maps)]
        opponent = opponents[(index + index // len(maps)) % len(opponents)]
        token = f'solbreaker-population-training-v1/{seed}/{generation}/{block}/{map_key}'.encode()
        digest = sha256(token).digest()
        opening = dict(block=block, map=map_key, seed=TRAIN_SEED_START + int.from_bytes(digest[:4], 'big'),
                       lineup=digest[4] % 2, opponent=opponent)
        cases.extend(dict(opening, candidate_side=side) for side in (1, 2))
    _check_cases(cases)
    return cases


def _check_cases(cases):
    pairs = {}
    for row in cases:
        if (not isinstance(row, dict) or row.keys() != _CASE_FIELDS
                or type(row['block']) is not int or row['block'] < 0
                or type(row['seed']) is not int or not TRAIN_SEED_START <= row['seed'] < TRAIN_SEED_STOP
                or type(row['lineup']) is not int or row['lineup'] not in (0, 1)
                or type(row['candidate_side']) is not int or row['candidate_side'] not in (1, 2)
                or not _names([row['map']]) or not _names([row['opponent']])):
            raise ValueError('Invalid population training opening')
        pairs.setdefault(row['block'], []).append(row)
    rooms = set()
    for pair in pairs.values():
        opening = {k: v for k, v in pair[0].items() if k != 'candidate_side'}
        if (len(pair) != 2 or {c['candidate_side'] for c in pair} != {1, 2}
                or {k: v for k, v in pair[1].items() if k != 'candidate_side'} != opening
                or opening['seed'] in rooms):
            raise ValueError('Each population block needs its own seed and both sides of the same room')
        rooms.add(opening['seed'])
    if not pairs:
        raise ValueError('Supply at least one paired training block')


def _read(ref):
    path, digest = ref
    with Path(path).open('rb') as stream:
        raw = stream.read((8 << 20) + 1)
    if len(raw) > 8 << 20 or not isinstance(digest, str) or sha256(raw).hexdigest() != digest:
        raise ValueError('Frozen population asset changed or exceeds its size limit')
    return raw


def _environment(game, cases, position, capture_routes, mode):
    # Compute actual native entries once per paired opening. The roster, gear and pads are
    # independent of the installed controllers and side assignments.
    engine = _engine()
    engine['sources'][Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
    names = tuple(p.relative_to(game).as_posix() for p in _asset_paths(game, cases))
    assets = _assets_digest(game, names)
    entries = _entry_hashes(game, cases)
    pin = _digest(dict(format='solbreaker-population-rooms-v2', combat_controller=mode, cases=cases, engine=engine, assets=assets,
                       entries=entries, position=position[1], capture_routes=capture_routes[1], cadence=_CADENCE))
    return dict(engine=engine, asset_names=names, assets=assets, entries=entries, pin=pin, combat_controller=mode)


def _play(task, *, game, environment, position, capture_routes):
    import torch
    from .bot_capture_memory import CaptureRoutePolicy
    from .bot_elo_matches import PolicySpec
    from .bot_match_strategy import MatchStrategy
    from .bot_position_policy import PositionPolicy
    from .neural_arena import collect_game
    from .neural_ppo import NeuralPolicy

    name, case, policy_ref, rival_ref = task
    if (_engine(environment['engine']['sources']) != environment['engine']
            or _assets_digest(game, environment['asset_names']) != environment['assets']):
        raise ValueError('Population worker differs from its pinned simulator or game resources')
    torch.set_num_threads(1)
    policy = NeuralPolicy.from_bytes(_read(policy_ref))
    rival_name = case['opponent']
    if rival_ref is not None:
        opponent = NeuralPolicy.from_bytes(_read(rival_ref))
        native_rival = 'neural-opponent'
    elif rival_name == 'incumbent':
        opponent = PolicySpec('incumbent', PositionPolicy.from_bytes(_read(position)), MatchStrategy.WIN_SEEKING,
                              capture_route=CaptureRoutePolicy.from_bytes(_read(capture_routes)))
        native_rival = 'incumbent'
    else:
        opponent = native_rival = 'stock'
    side = case['candidate_side']
    mode = saved_combat_controller(environment)
    receipt, _ = collect_game(game, case['map'], case['seed'], case['lineup'], side, policy, opponent,
                              deterministic=True, decision_seconds=_CADENCE, combat_controller=mode)
    native = receipt['native']
    neural = receipt['neural']
    expected_sides = {str(side), str(3-side)} if rival_ref is not None else {str(side)}
    if (set(neural) != expected_sides or receipt['candidate'] != 'neural' or receipt['opponent'] != native_rival
            or any(receipt[k] != case[k] for k in ('map', 'seed', 'lineup', 'candidate_side'))
            or receipt.get('combat_controller') != mode
            or native['physics'] != 'native' or receipt['winner'] != native['winner']
            or len(receipt['entry']) != 14 or _digest(receipt['entry']) != receipt['entry_sha256']):
        raise RuntimeError('Native room controllers, opening or private scorecard were inconsistent')
    # run_game checks each real seat against its expected Tier X build, rack, HP and inventory at tick zero.
    row = dict(candidate=name, case=case, opponent=rival_name, policy_sha256=policy_ref[1],
               combat_controller=mode, combat_supplies=receipt['combat_supplies'],
               opponent_policy_sha256=rival_ref[1] if rival_ref else None, entry_sha256=receipt['entry_sha256'],
               winner=receipt['winner'], score=receipt['candidate_score'], reason=native['finish_reason'],
               ticks=native['ticks'], native_steps=native['native_ground_steps'],
               candidate_decisions=neural[str(side)]['alive_decisions'],
               opponent_decisions=neural[str(3-side)]['alive_decisions'] if rival_ref else 0)
    return _seal(row, environment['pin'])


def validate_receipt(row, *, candidate, case, policy_sha256, opponent_policy_sha256, entry_sha256, provenance_sha256,
                     combat_controller='stock'):
    """Validate either a newly delivered native result or a previously persisted room."""
    if not isinstance(row, dict) or row.get('receipt_sha256') != _digest(
            {k: v for k, v in row.items() if k != 'receipt_sha256'}):
        raise ValueError('Population receipt checksum mismatch')
    if (row.get('provenance_sha256') != provenance_sha256 or row.get('candidate') != candidate
            or row.get('combat_controller') != combat_controller or not isinstance(row.get('combat_supplies'), dict)
            or row.get('opponent') != case['opponent'] or _digest(row.get('case')) != _digest(case)
            or row.get('policy_sha256') != policy_sha256 or row.get('opponent_policy_sha256') != opponent_policy_sha256
            or row.get('entry_sha256') != entry_sha256 or not _HASH.fullmatch(entry_sha256)):
        raise ValueError('Population receipt belongs to a different checkpoint, opening, entry or engine')
    rival = 'neural' if opponent_policy_sha256 is not None else case['opponent']
    validate_combat_activity(row['combat_supplies'], case['candidate_side'], combat_controller, rival)
    winner = row.get('winner')
    ticks, steps = row.get('ticks'), row.get('native_steps')
    decisions, rivals = row.get('candidate_decisions'), row.get('opponent_decisions')
    if (type(winner) is not int or winner not in (0, 1, 2) or type(row.get('score')) not in (float, int)
            or row['score'] != (.5 if winner == 0 else float(winner == case['candidate_side']))
            or type(ticks) is not int or type(steps) is not int or not 0 < steps <= 14*ticks
            or type(decisions) is not int or decisions < 7 or type(rivals) is not int
            or (rivals != 0 if opponent_policy_sha256 is None else rivals < 7)
            or row.get('reason') not in ('timeout', 'elimination', 'capture')):
        raise ValueError('Invalid population outcome, native activity or controller decisions')


def run_population_games(game, candidates, cases, *, position, capture_routes, neural_opponents=None,
                         workers=1, on_result=None, completed=(), combat_controller='stock'):
    """Play missing rooms and return candidate-major, case-minor ordered rows.

    Model and incumbent asset references are (path, expected SHA-256) pairs.
    on_result(row) receives each newly verified result, enabling atomic persistence by the caller.
    Pass previously committed rows through completed on resume.
    """
    cases = list(cases)
    mode = saved_combat_controller({'combat_controller': combat_controller})
    _check_cases(cases)
    if not _names(list(candidates)) or type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('Supply named candidates and between one and 64 workers')
    rivals = dict(neural_opponents or {})
    if ({'stock', 'incumbent'} & rivals.keys() or (rivals and not _names(list(rivals)))
            or {c['opponent'] for c in cases} - rivals.keys() - {'stock', 'incumbent'}):
        raise ValueError('Unknown or ambiguous frozen population opponent')
    for ref in (position, capture_routes, *candidates.values(), *rivals.values()):
        _read(ref)
    game = resolve_resource_root(game).resolve()
    with _worker_environment():
        environment = _environment(game, cases, position, capture_routes, mode)
        tasks = [(name, case, ref, rivals.get(case['opponent'])) for name, ref in candidates.items() for case in cases]
        indexes = {(name, case['block'], case['candidate_side']): i for i, (name, case, _, _) in enumerate(tasks)}
        rows = [None] * len(tasks)

        def accept(index, row):
            name, case, ref, rival = tasks[index]
            validate_receipt(row, candidate=name, case=case, policy_sha256=ref[1],
                             opponent_policy_sha256=rival[1] if rival else None,
                             entry_sha256=environment['entries'][_opening_key(case)], provenance_sha256=environment['pin'],
                             combat_controller=mode)
            if rows[index] is not None:
                raise ValueError('Duplicate population receipt')
            rows[index] = row

        for row in completed:
            case = row.get('case') if isinstance(row, dict) else None
            if not isinstance(case, dict) or not isinstance(row.get('candidate'), str):
                raise ValueError('Unexpected saved population receipt')
            key = (row['candidate'], case.get('block'), case.get('candidate_side'))
            if key not in indexes:
                raise ValueError('Saved population receipt is outside the requested schedule')
            accept(indexes[key], row)
        missing = [index for index, row in enumerate(rows) if row is None]

        def record(slot, row):
            accept(missing[slot], row)
            if on_result is not None:
                on_result(row)

        play = partial(_play, game=game, environment=environment, position=position, capture_routes=capture_routes)
        if workers == 1:
            for slot, index in enumerate(missing):
                record(slot, play(tasks[index]))
        elif missing:
            _isolated_map(play, [tasks[index] for index in missing], min(workers, len(missing)), on_result=record)
        return rows
