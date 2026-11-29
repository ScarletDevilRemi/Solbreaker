"""Run four-game native Encounter opening blocks and rate frozen checkpoints."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from .bot_elo import GameResult, rate_ladder

ENGINE_SOURCES = ('arena.py', 'bot_ai.py', 'bot_policy_evaluation.py', 'bot_elo_matches.py',
                  'bot_position_policy.py', 'bot_orders.py', 'bot_navigation.py')
CAPTURE_ROUTE_SOURCES = ('bot_capture_memory.py', 'bot_ai.py', 'bot_navigation.py', 'map_catalog.py', 'base_capture.py')


def _digest(data):
    return sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def _save(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(_json_bytes(value))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _source(names):
    root = Path(__file__).parent
    return {name: _digest((root / name).read_bytes()) for name in names}


def _checkpoint(name, path, strategy, *, opening_bytes=None, capture_route_bytes=None):
    from .bot_match_strategy import MatchStrategy
    if not name.strip() or name != name.strip():
        raise ValueError('Each checkpoint needs a stable nonempty name')
    if name == 'stock' and (path or strategy or opening_bytes is not None or capture_route_bytes is not None):
        raise ValueError('The stock anchor uses the ordinary simulator bot')
    sources = ['bot_match_strategy.py', 'bot_elo_supplies.py'] if strategy else []
    if strategy in MatchStrategy.FOCUS_VARIANTS:
        sources.append('bot_team_focus.py')
    if strategy in MatchStrategy.PILOT_VARIANTS:
        sources.append('bot_ai.py')
    if strategy == MatchStrategy.ROUTE:
        sources.append('bot_objective_route.py')
    if strategy in MatchStrategy.CORRIDOR_VARIANTS:
        sources.extend(('bot_capture_corridor.py', 'bot_ai.py', 'arena.py'))
    if strategy in MatchStrategy.ACCESS_VARIANTS:
        sources.append('bot_objective_access.py')
    if strategy == MatchStrategy.WIN_SEEKING:
        sources.extend(('bot_win_seeking.py', 'base_capture.py'))
    checkpoint = dict(name=name, position=_digest(path.read_bytes()) if path else None, strategy=strategy)
    if opening_bytes is not None:
        from .bot_opening import OpeningPolicy
        OpeningPolicy.from_bytes(opening_bytes)
        sources.append('bot_opening.py')
        checkpoint['opening'] = _digest(opening_bytes)
    if capture_route_bytes is not None:
        from .bot_capture_memory import CaptureRoutePolicy
        CaptureRoutePolicy.from_bytes(capture_route_bytes)
        sources.extend(CAPTURE_ROUTE_SOURCES)
        checkpoint['capture_route'] = _digest(capture_route_bytes)
    checkpoint['strategy_sources'] = _source(sources)
    return checkpoint


def plan_openings(maps, seed, blocks):
    if not maps or any(not m.strip() or m != m.strip() for m in maps) or len(set(maps)) != len(maps):
        raise ValueError('Supply unique, nonempty map keys')
    if blocks < len(maps) or blocks < 1:
        raise ValueError('The number of opening blocks must cover every supplied map')
    cases = []
    for index in range(blocks):
        key = maps[index % len(maps)]
        digest = sha256(f'solbreaker-elo-v1/{seed}/{index}/{key}'.encode()).digest()
        room_seed = int.from_bytes(digest[:4], 'big')
        for lineup in (0, 1):
            for side in (1, 2):
                cases.append(dict(block=index, map=key, seed=room_seed, lineup=lineup,
                                  candidate_side=side))
    return cases


@contextmanager
def _run_lock(directory):
    # A crash releases the OS lock; completed atomic game receipts remain reusable.
    from .map_cache import _try_lock
    lock = _try_lock(directory / '.elo-series.lock')
    if lock is None:
        raise ValueError('Another Elo series is already running in this directory')
    with lock:
        yield


def _play_one(task):
    from .bot_elo_matches import PolicySpec, run_game
    from .bot_opening import OpeningPolicy
    from .bot_position_policy import PositionPolicy
    if len(task) == 4:
        task = (*task, (None, None))
    if len(task) == 5:
        task = (*task, (None, None))
    game, case, descriptors, blobs, opening_blobs, capture_routes = task
    arms = []
    route_hashes = {}
    teams = (case['candidate_side'], 3 - case['candidate_side'])
    inputs = zip(descriptors, blobs, opening_blobs, capture_routes, teams, strict=True)
    for descriptor, position, opening, route, team in inputs:
        if descriptor.get('opening') != (_digest(opening) if opening is not None else None):
            raise ValueError('Opening model differs from its checkpoint')
        position_policy = PositionPolicy.from_bytes(position) if position is not None else None
        opening_policy = OpeningPolicy.from_bytes(opening) if opening is not None else None
        route_hash = _digest(route) if route is not None else None
        if descriptor.get('capture_route') != route_hash:
            raise ValueError('Capture route model differs from its checkpoint')
        route_policy = None
        if route is not None:
            from .bot_capture_memory import CaptureRoutePolicy
            route_policy = CaptureRoutePolicy.from_bytes(route)
            route_hashes[str(team)] = route_hash
        arms.append(PolicySpec(descriptor['name'], position_policy, descriptor['strategy'],
                               opening_policy, route_policy))
    sources = set(ENGINE_SOURCES)
    for descriptor in descriptors:
        sources.update(descriptor['strategy_sources'])
    hashes = _source(sorted(sources))
    result = run_game(Path(game), case['map'], case['seed'], case['lineup'],
                      case['candidate_side'], *arms)
    result['worker_sources'] = hashes
    if route_hashes:
        result['capture_route_sha256'] = route_hashes
    return result


def _opening_bytes(path):
    if path is None:
        return None
    with Path(path).open('rb') as stream:
        return stream.read(4097)


def _capture_route_bytes(path):
    if path is None:
        return None
    from .bot_capture_memory import MAX_MODEL_BYTES
    with Path(path).open('rb') as stream:
        return stream.read(MAX_MODEL_BYTES + 1)


def _validate(case, result, worker_sources=None, checkpoints=()):
    if worker_sources is not None and result.get('worker_sources') != worker_sources:
        raise ValueError('A worker loaded different game or checkpoint code from the frozen opening')
    side = case['candidate_side']
    routes = {str(team): arm['capture_route'] for team, arm in zip((side, 3 - side), checkpoints)
              if arm.get('capture_route') is not None}
    if result.get('capture_route_sha256', {}) != routes:
        raise ValueError('Worker capture route models differ from their assigned checkpoints')
    if set(result.get('activity', {}).get('capture_route', {})) != set(routes):
        raise ValueError('Worker capture route activity reports different teams')
    for field in ('map', 'seed', 'lineup', 'candidate_side'):
        if case[field] != result[field]:
            raise ValueError(f'Wrong game receipt for {field}')
    winner = result['winner']
    score = .5 if winner == 0 else float(winner == case['candidate_side'])
    native = result['native']
    if (type(winner) is not int or winner not in (0, 1, 2) or result['candidate_score'] != score
            or native['winner'] != winner or native['physics'] != 'native' or native['native_ground_steps'] <= 0):
        raise ValueError('Invalid native outcome or starting configuration')
    entries = result['entry']
    seats = {(row['team'], row['slot']) for row in entries}
    if len(entries) != 14 or seats != {(team, slot) for team in (1, 2) for slot in range(7)}:
        raise ValueError('Expected fourteen distinct starting vehicles')
    kits = {(e['team'], e['slot']): {k:v for k,v in e.items() if k not in ('team','position','yaw')}
            for e in entries}
    if any(kits[1, slot] != kits[2, slot] for slot in range(7)):
        raise ValueError('Opposing seats have different vehicles or equipment')
    raw = json.dumps(entries, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if _digest(raw) != result['entry_sha256']:
        raise ValueError('Starting configuration fingerprint does not match the game receipt')


def _validate_series(report):
    plan = report['protocol']
    cases = plan_openings(plan['maps'], plan['seed'], plan['blocks'])
    if report['format'] != 'solbreaker-elo-series-v1' or plan['cases'] != cases:
        raise ValueError('Unexpected series format or opening assignments')
    for arm in plan['checkpoints']:
        if arm.get('capture_route') is not None:
            sources = arm.get('strategy_sources', {})
            frozen = plan.get('worker_sources', {})
            if any(name not in sources or sources[name] != frozen.get(name) for name in CAPTURE_ROUTE_SOURCES):
                raise ValueError('Capture route checkpoint lacks its frozen worker sources')
    matches = report['matches']
    for i, (case, match) in enumerate(zip(cases, matches, strict=True)):
        _validate(case, match, plan.get('worker_sources'), plan['checkpoints'])
        if [match['candidate'], match['opponent']] != [arm['name'] for arm in plan['checkpoints']]:
            raise ValueError('Receipt reports different checkpoints')
        if i % 2 and match['entry_sha256'] != matches[i - 1]['entry_sha256']:
            raise ValueError('Side swap changed the starting vehicles, loadouts or spawns')
        if i % 4 == 2:
            first, second = ([(e['nation'], e['vehicle']) for e in m['entry'] if e['team'] == 1]
                             for m in (matches[i - 2], match))
            if sum(x != y for x, y in zip(first, second, strict=True)) != 2:
                raise ValueError('The two compositions of an opening must differ in two slots')
    return matches


def ladder(reports):
    games, fingerprints, observed = [], {}, set()
    for report in reports:
        matches = _validate_series(report)
        first, second = report['protocol']['checkpoints']
        for checkpoint in (first, second):
            name = checkpoint['name']
            if fingerprints.setdefault(name, checkpoint) != checkpoint:
                raise ValueError(f'Checkpoint identity changed for {name}')
        if first['name'] == second['name']:
            raise ValueError('Use different checkpoint names')
        for match in matches:
            opening = f"{match['map']}/{match['seed']}"
            teams = (first['name'], second['name'])
            if match['candidate_side'] == 2:
                teams = teams[::-1]
            key = (opening, match['lineup'], teams)
            if key in observed:
                raise ValueError('The same match was supplied twice')
            observed.add(key)
            games.append(GameResult(opening, first['name'], second['name'], match['candidate_score']))
    return rate_ladder(games, anchor='stock', anchor_rating=100.)


def compare_outcomes(baseline, challenger):
    """Count paired W/D/L transitions for different checkpoints facing the same opponent."""
    reference = _validate_series(baseline)
    changed = _validate_series(challenger)
    a, b = baseline['protocol'], challenger['protocol']
    if a['checkpoints'][1] != b['checkpoints'][1] or any(
            a.get(k) != b.get(k) for k in ('cases', 'geometry', 'minutes', 'mode', 'team_size', 'engine', 'runner')):
        raise ValueError('Paired results require the same opponent, rules, geometry and openings')
    labels = {1.: 'win', .5: 'draw', 0.: 'loss'}
    transitions = {old: dict.fromkeys(labels.values(), 0) for old in labels.values()}
    for before, after in zip(reference, changed, strict=True):
        if before['entry_sha256'] != after['entry_sha256']:
            raise ValueError('Paired games must use identical starting vehicles, equipment and spawns')
        transitions[labels[before['candidate_score']]][labels[after['candidate_score']]] += 1
    def totals(matches, name):
        scores = [g['candidate_score'] for g in matches]
        return dict(checkpoint=name, games=len(scores), wins=scores.count(1.), draws=scores.count(.5),
                    losses=scores.count(0.), win_rate=scores.count(1.) / len(scores),
                    draw_rate=scores.count(.5) / len(scores), chess_points=sum(scores))
    return dict(baseline=totals(reference, a['checkpoints'][0]['name']),
                challenger=totals(changed, b['checkpoints'][0]['name']),
                opponent=a['checkpoints'][1]['name'], openings=a['blocks'],
                transitions=transitions)


def play(args):
    from .map_catalog import load_map_spec
    from .bot_elo_matches import __file__ as runner_path
    game = args.game.resolve()
    maps = tuple(args.maps.split(','))
    cases = plan_openings(maps, args.seed, len(maps) if args.blocks is None else args.blocks)
    roles = ('candidate', 'opponent')
    openings = [_opening_bytes(getattr(args, role + '_opening', None)) for role in roles]
    capture_routes = [_capture_route_bytes(getattr(args, role + '_capture_route', None)) for role in roles]
    arms = [_checkpoint(getattr(args, role), getattr(args, role + '_position'),
                        getattr(args, role + '_strategy'), opening_bytes=opening, capture_route_bytes=route)
            for role, opening, route in zip(roles, openings, capture_routes, strict=True)]
    if arms[0]['name'] == arms[1]['name'] or args.jobs < 1:
        raise ValueError('Use distinct checkpoints and at least one worker')
    blobs = [p.read_bytes() if p else None for p in (args.candidate_position, args.opponent_position)]
    if any(blob is not None and _digest(blob) != arm['position'] for arm, blob in zip(arms, blobs)):
        raise ValueError('Position model changed while the checkpoint was being loaded')
    protocol = dict(checkpoints=arms, maps=list(maps), seed=args.seed, blocks=len(cases)//4, cases=cases,
                    minutes=7, mode='Encounter', team_size=7, rating_scale=400, stock_rating=100,
                    geometry={key:_digest(load_map_spec(game,key).geometry_path.read_bytes()) for key in maps},
                    engine=_source(ENGINE_SOURCES),
                    runner=_digest(Path(runner_path).read_bytes()))
    protocol['worker_sources'] = dict(protocol['engine'])
    for arm in arms:
        protocol['worker_sources'].update(arm['strategy_sources'])
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with _run_lock(directory):
        plan = directory / 'openings.json'
        if plan.exists() and json.loads(plan.read_bytes()) != protocol:
            raise ValueError('Existing directory belongs to another checkpoint, opening set or engine revision')
        _save(plan, protocol)
        binding = _digest(_json_bytes(protocol))
        recorded = {}
        pending = []
        for i, case in enumerate(cases):
            path = directory / f'game-{i+1:03d}.json'
            if path.exists():
                receipt = json.loads(path.read_bytes())
                if receipt['protocol_sha256'] != binding:
                    raise ValueError('Cached game belongs to another protocol')
                _validate(case, receipt['game'], protocol['worker_sources'], arms)
                recorded[i] = receipt['game']
            else:
                pending.append(i)
        def record(i, result):
            _validate(cases[i], result, protocol['worker_sources'], arms)
            _save(directory / f'game-{i+1:03d}.json', dict(protocol_sha256=binding, game=result))
            recorded[i] = result
            print(f"{len(recorded)}/{len(cases)}: {result['map']} side {result['candidate_side']} "
                  f"score {result['candidate_score']}", flush=True)
        def task(i):
            return game, cases[i], arms, blobs, openings, capture_routes
        if args.jobs == 1:
            for i in pending:
                record(i, _play_one(task(i)))
        elif pending:
            from .bot_stream_battles import _isolated_map
            _isolated_map(_play_one, [task(i) for i in pending], args.jobs,
                          on_result=lambda index, result: record(pending[index], result))
        report = dict(format='solbreaker-elo-series-v1', protocol=protocol,
                      matches=[recorded[i] for i in range(len(cases))])
        _validate_series(report)
        if 'stock' in (arms[0]['name'], arms[1]['name']):
            report['ladder'] = ladder([report])
        _save(directory / 'series.json', report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    series = commands.add_parser('play', help='Run and resume a frozen four-game-per-opening series')
    series.add_argument('--game', required=True, type=Path)
    series.add_argument('--candidate', required=True)
    series.add_argument('--opponent', default='stock')
    for role in ('candidate', 'opponent'):
        series.add_argument('--'+role+'-position', type=Path)
        series.add_argument('--'+role+'-opening', type=Path, help='fitted model for the first Encounter patrol goal')
        series.add_argument('--'+role+'-capture-route', type=Path, help='fitted Encounter capture-route model')
        series.add_argument('--'+role+'-strategy')
    series.add_argument('--maps', required=True, help='Comma-separated Encounter map keys')
    series.add_argument('--seed', required=True, type=int)
    series.add_argument('--blocks', type=int)
    series.add_argument('--jobs', default=1, type=int)
    series.add_argument('--output', required=True, type=Path)
    fit = commands.add_parser('rate', help='Fit connected checkpoint series against stock at 100')
    fit.add_argument('series', nargs='+', type=Path)
    fit.add_argument('--output', required=True, type=Path)
    compare = commands.add_parser('compare', help='Count paired win/draw/loss changes against a shared opponent')
    compare.add_argument('baseline', type=Path)
    compare.add_argument('challenger', type=Path)
    compare.add_argument('--output', required=True, type=Path)
    args=p.parse_args(argv)
    for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
        os.environ[env]='1'
    os.environ['SOLBREAKER_SIM_WORKERS']='0'
    if args.command=='play':
        play(args)
    else:
        if args.command == 'compare':
            report = compare_outcomes(json.loads(args.baseline.read_bytes()), json.loads(args.challenger.read_bytes()))
        else:
            report = ladder([json.loads(path.read_bytes()) for path in args.series])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _save(args.output, report)


if __name__ == '__main__':
    main()
