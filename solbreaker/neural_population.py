"""Optimize a deployed greedy neural policy using paired, full native game outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from .bot_elo_series import _run_lock, _save
from .neural_training import (DEFAULT_COMBAT_CONTROLLER, _BatchTiming, _artifact, _combat_sources, _store,
                              _verify_combat_sources, combat_controller as saved_combat_controller, read_checkpoint)


FORMAT = 'solbreaker-neural-population-v1'


def _read(path):
    return json.loads(path.read_bytes())


def _propose(center, seed, generation, pairs, radius):
    """Antithetic parameter exploration. The unit direction is shared by both signs."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, generation, 723017]))
    center = np.array(center, dtype=np.float64)
    proposals = {'parent': center.tolist()}
    for i in range(pairs):
        direction = rng.standard_normal(len(center))
        delta = radius * direction / np.linalg.norm(direction)
        for label, sign in (('plus', 1), ('minus', -1)):
            proposals[f'{label}-{i:02}'] = (center + sign * delta).tolist()
    return proposals


def _score(rows):
    counts = Counter(row['score'] for row in rows)
    # Integer units make ties exact. Win utility is 1, draw utility 0.05, loss 0.
    return dict(
        wins=counts[1.0], draws=counts[0.5], losses=counts[0.0], utility_units=20 * counts[1.0] + counts[0.5]
    )


def _choose(scores):
    """Retain the parent on ties. Resolve equally good proposals in deterministic plan order."""
    best = max(scores, key=lambda name: scores[name]['utility_units'])
    return best if scores[best]['utility_units'] > scores['parent']['utility_units'] else 'parent'


def _binding(root, ref):
    _artifact(root, ref)
    return root / ref, Path(ref).name.split('.')[0]


def _initialize(root, game, base, initial, config):
    from .neural_subspace import ActorSubspace
    from .map_catalog import supported_maps

    if (
        type(config['pairs']) != int
        or not 1 <= config['pairs'] <= 32
        or type(config['blocks']) != int
        or not 1 <= config['blocks'] <= 64
        or not np.isfinite(config['radius'])
        or not 0 < config['radius'] <= 100
        or type(config['seed']) != int
        or not 0 <= config['seed'] < 2**63
        or not config['maps']
        or len(set(config['maps'])) != len(config['maps'])
    ):
        raise ValueError('Invalid population size, radius, seed, blocks or map pool')
    missing = set(config['maps']) - set(supported_maps(game))
    if missing:
        raise ValueError('Training maps unavailable in the selected installation: ' + ', '.join(sorted(missing)))
    src = read_checkpoint(base)
    raw = Path(initial).read_bytes() if initial else _artifact(base, src['model'])
    inputs = {key: _artifact(base, src[key]) for key in ('position', 'capture_routes')}
    # Validate the base archive and coefficient dimensionality before creating a run.
    basis = ActorSubspace(raw, seed=config['seed'], dimensions=config['dimensions'])
    # A crash between saving an artifact and committing state.json can safely repeat initialization.
    setup = dict(
        configuration=config,
        base=basis.base_sha256,
        position=src['position'],
        capture_routes=src['capture_routes'],
        game=str(game),
    )
    if 'combat_controller' in config:
        setup['combat_sources_sha256'] = _combat_sources()
    setup_file = root / 'initialization.json'
    if setup_file.exists() and _read(setup_file) != setup:
        raise ValueError('An incomplete initialization belongs to a different configuration or baseline')
    _save(setup_file, setup)
    (root / 'artifacts').mkdir(exist_ok=True)
    model = _store(root, raw, 'policy.npz')
    state = dict(
        format=FORMAT,
        game=str(game),
        configuration=config,
        generation=0,
        matches=0,
        accepted=0,
        center=[0.0] * config['dimensions'],
        base=model,
        model=model,
        opponents=[model],
        basis_sha256=basis.basis_sha256,
    )
    for key, suffix in [('position', 'position.json'), ('capture_routes', 'routes.json')]:
        state[key] = _store(root, inputs[key], suffix)
    if 'combat_sources_sha256' in setup:
        state['combat_sources_sha256'] = setup['combat_sources_sha256']
    _save(root / 'state.json', state)
    return state


def _stage(root, directory, game, candidates, cases, state, opponents, workers):
    from .neural_population_games import run_population_games

    directory.mkdir(exist_ok=True)
    config = state['configuration']
    _verify_combat_sources(config, state.get('combat_sources_sha256'))
    plan = dict(
        cases=cases,
        candidates={k: value[1] for k, value in candidates.items()},
        opponents={k: value[1] for k, value in opponents.items()},
        seed=config['seed'],
    )
    if 'combat_controller' in config:
        plan.update(combat_controller=saved_combat_controller(config), combat_sources_sha256=state['combat_sources_sha256'])
    path = directory / 'plan.json'
    if path.exists() and _read(path) != plan:
        raise ValueError('Population stage inputs differ from the persisted plan')
    if not path.exists():
        _save(path, plan)
    previous = [_read(p) for p in sorted(directory.glob('room-*.json'))]

    def save_room(row):
        index = cases.index(row['case'])
        _save(directory / f'room-{row["candidate"]}-{index:03}.json', row)
        print(
            f'{directory.parent.name}/{directory.name} {row["candidate"]} {index + 1}/{len(cases)} '
            f'{row["case"]["map"]} vs {row["opponent"]} score={row["score"]}',
            flush=True,
        )

    rows = run_population_games(
        game,
        candidates,
        cases,
        position=_binding(root, state['position']),
        capture_routes=_binding(root, state['capture_routes']),
        neural_opponents=opponents,
        combat_controller=saved_combat_controller(config),
        workers=workers,
        completed=previous,
        on_result=save_room,
    )
    return {name: _score([r for r in rows if r['candidate'] == name]) for name in candidates}, len(rows)


def _advance(root, game, state, basis, workers, timing):
    from .neural_population_games import plan_cases

    cfg = state['configuration']
    n = state['generation']
    directory = root / f'generation-{n + 1:05}'
    directory.mkdir(exist_ok=True)
    timing.mark('learning')
    vectors = _propose(state['center'], cfg['seed'], n, cfg['pairs'], cfg['radius'])
    staging = directory / 'proposals'
    (staging / 'artifacts').mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, vec in vectors.items():
        raw = basis.policy_bytes(vec)
        refs[name] = _store(staging, raw, 'policy.npz')
    if refs['parent'] != state['model']:
        raise ValueError('Reconstructed parent differs from the saved checkpoint')
    candidates = {name: _binding(staging, ref) for name, ref in refs.items()}
    fixed = {}
    search_rivals = ('stock', 'incumbent')
    gate_rivals = ('stock', 'incumbent')
    # A frozen opponent participates every third generation. Select only from committed ancestors.
    if n % 3 == 2:
        fixed['frozen'] = _binding(root, state['opponents'][(n // 3) % len(state['opponents'])])
        gate_rivals = ('incumbent', 'frozen')

    def cases(stage, rivals):
        return plan_cases(
            cfg['maps'], seed=cfg['seed'], generation=2 * n + stage, blocks=cfg['blocks'], opponents=rivals
        )

    timing.mark('collection')
    search, matches = _stage(
        root, directory / 'search', game, candidates, cases(0, search_rivals), state, {}, workers
    )
    timing.mark('learning')
    selected = _choose(search)
    gate = {}
    accepted = False
    if selected != 'parent':
        finalists = {name: candidates[name] for name in ('parent', selected)}
        timing.mark('collection')
        gate, extra = _stage(
            root, directory / 'gate', game, finalists, cases(1, gate_rivals), state, fixed, workers
        )
        timing.mark('learning')
        matches += extra
        accepted = gate[selected]['utility_units'] > gate['parent']['utility_units']
    winner = selected if accepted else 'parent'
    if accepted:
        _store(root, _artifact(staging, refs[winner]), 'policy.npz')
    pool = list(state['opponents'])
    if accepted and refs[winner] not in pool:
        pool.append(refs[winner])
    pool = [pool[0], *pool[1:][-7:]]
    timing.mark('other')
    wall = sum(timing.totals.values())
    metrics = dict(
        collection_seconds=timing.totals['collection'],
        learning_seconds=timing.totals['learning'],
        active_wall_seconds=wall,
        complete=timing.complete,
        matches_per_hour=3600 * matches / wall if timing.complete and wall else None,
    )
    report = dict(
        timing=metrics,
        generation=n + 1,
        search=search,
        gate=gate,
        selected=selected,
        accepted=accepted,
        matches=matches,
        weights=refs,
        coefficients=vectors,
        chosen=winner,
    )
    _save(directory / 'result.json', report)
    updated = dict(
        state,
        generation=n + 1,
        matches=state['matches'] + matches,
        center=vectors[winner],
        model=refs[winner],
        opponents=pool,
        accepted=state['accepted'] + accepted,
    )
    _save(root / 'state.json', updated)
    _discard_probes(directory)
    print(
        f'Generation {n + 1}, {matches} native games, selected {selected}, advanced={accepted}, '
        f'total {updated["matches"]}.',
        flush=True,
    )
    return updated


def _discard_probes(directory):
    # Coefficients and digests remain in the report. Every accepted model has a durable copy.
    report = _read(directory / 'result.json')
    for ref in set(report['weights'].values()):
        temp = directory / 'proposals' / ref
        if temp.is_file():
            _artifact(directory / 'proposals', ref)
            temp.unlink()


def run(game, root, *, workers=8, generations=None, base=None, initial=None, config=None, combat_controller=None):
    from .neural_subspace import ActorSubspace
    from .resource_source import resolve_resource_root
    from .neural_training import _worker_environment

    if (
        type(workers) != int
        or not 1 <= workers <= 64
        or (generations is not None and (type(generations) != int or generations < 0))
    ):
        raise ValueError('Choose 1–64 workers and a nonnegative absolute generation target')
    game = Path(resolve_resource_root(game)).resolve()
    root = Path(root).resolve()
    if config is None and not (root / 'state.json').is_file():
        raise ValueError('No committed population run to resume')
    root.mkdir(parents=True, exist_ok=True)
    with _run_lock(root), _worker_environment():
        if config is not None:
            entries = {p.name for p in root.iterdir()} - {'.elo-series.lock'}
            recoverable = 'initialization.json' in entries and entries <= {'initialization.json', 'artifacts'}
            if entries and not recoverable:
                raise ValueError('Start in an empty directory or use resume')
            config = dict(config)
            if combat_controller is not None:
                if 'combat_controller' in config and saved_combat_controller(config) != combat_controller:
                    raise ValueError('Population combat controller conflicts with the requested configuration')
                config['combat_controller'] = combat_controller
            if recoverable:
                saved = _read(root / 'initialization.json')['configuration']
                if 'combat_controller' in config and config['combat_controller'] != saved_combat_controller(saved):
                    raise ValueError('An incomplete initialization uses different combat controls')
                if 'combat_controller' in saved:
                    config['combat_controller'] = saved_combat_controller(saved)
                else:
                    config.pop('combat_controller', None)
            else:
                config.setdefault('combat_controller', DEFAULT_COMBAT_CONTROLLER)
            saved_combat_controller(config)
            state = _initialize(root, game, Path(base), initial, config)
        else:
            state = _read(root / 'state.json')
            if state.get('format') != FORMAT or state['game'] != str(game):
                raise ValueError('Resume requires the same native installation and population run')
        cfg = state['configuration']
        if combat_controller is not None and combat_controller != saved_combat_controller(cfg):
            raise ValueError('Resume requires the saved population combat controller')
        _verify_combat_sources(cfg, state.get('combat_sources_sha256'))
        basis = ActorSubspace(_artifact(root, state['base']), seed=cfg['seed'], dimensions=cfg['dimensions'])
        if basis.basis_sha256 != state['basis_sha256']:
            raise ValueError('The saved subspace cannot be reconstructed on this runtime')
        if state['generation']:
            _discard_probes(root / f'generation-{state["generation"]:05}')
        while generations is None or state['generation'] < generations:
            directory = root / f'generation-{state["generation"] + 1:05}'
            existed = directory.exists()
            directory.mkdir(exist_ok=True)
            timing = _BatchTiming(directory, time.monotonic(), existed)
            try:
                state = _advance(root, game, state, basis, workers, timing)
            finally:
                timing.mark(None)
        return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('train', 'resume'):
        q = sub.add_parser(name)
        q.add_argument('--game', type=Path, required=True)
        q.add_argument('--run', type=Path, required=True)
        q.add_argument('--workers', type=int, default=8)
        q.add_argument('--combat-controller', choices=('stock', 'supplies'),
                       help='New runs default to supplies. Resume keeps the original combat controls.')
        q.add_argument(
            '--generations', type=int, help='Absolute number of completed generations, unlimited if omitted.'
        )
        if name == 'train':
            q.add_argument('--baselines-from', type=Path, required=True)
            q.add_argument('--initial-policy', type=Path)
            q.add_argument('--seed', type=int, required=True)
            q.add_argument('--maps', nargs='+', required=True)
            q.add_argument('--dimensions', type=int, default=24)
            q.add_argument('--pairs', type=int, default=3)
            q.add_argument('--blocks', type=int, default=2)
            q.add_argument('--radius', type=float, required=True)
    args = p.parse_args()
    config = (
        None
        if args.command == 'resume'
        else {
            name: getattr(args, name) for name in ('seed', 'maps', 'dimensions', 'pairs', 'blocks', 'radius')
        }
    )
    try:
        state = run(
            args.game,
            args.run,
            workers=args.workers,
            generations=args.generations,
            base=getattr(args, 'baselines_from', None),
            initial=getattr(args, 'initial_policy', None),
            config=config,
            combat_controller=args.combat_controller,
        )
    except KeyboardInterrupt:
        print('Interrupted. Resume to reuse completed native games.', file=sys.stderr)
        return 130
    print(json.dumps(dict(combat_controller=saved_combat_controller(state['configuration']),
                          **{k: state[k] for k in ('generation', 'matches', 'accepted', 'model')}), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
