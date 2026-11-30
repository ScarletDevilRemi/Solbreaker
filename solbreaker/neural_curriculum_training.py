"""Resume native MAPPO from mixed contact/ordinary starts, then play entirely from spawn."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .bot_elo_series import _run_lock
from .connection import atomic_write
from .neural_contact_curriculum import collect_training_game
from .neural_training import (
    _apply_update,
    _artifact,
    _bounded_trajectory,
    _combat_sources,
    _digest,
    _json,
    _read,
    _save,
    _store,
    _worker_environment,
    validate_combat_activity,
)

FORMAT = 'solbreaker-mixed-start-mappo-v1'
_DEFAULTS = dict(
    maps=['fort', 'rudniki', 'desert_train', 'canyon'],
    seed=1,
    mixed_games=128,
    games_per_update=8,
    epochs=3,
    device='cpu',
    learning_rate=0.0003,
)
CADENCE = 4.0


def _case(config, index):
    limit = config['mixed_games']
    mixed = index < limit
    pair = index // 2 if mixed else (limit + 1) // 2 + (index - limit) // 2
    maps, seed = config['maps'], config['seed']

    def draw(label):
        return int.from_bytes(sha256(f'{FORMAT}/{seed}/{pair}/{label}'.encode()).digest()[:4], 'big')

    return dict(
        index=index,
        start='contact' if mixed and index % 2 else 'cold',
        map=maps[pair % len(maps)],
        seed=seed if pair == 0 else draw('opening'),
        sample_seed=draw('actions'),
        lineup=(pair // (2 * len(maps))) % 2,
        side=1 + ((pair // len(maps) if mixed else index - limit) + seed) % 2,
    )


def _sources():
    folder = Path(__file__).parent
    names = (
        'neural_curriculum_training.py',
        'neural_contact_curriculum.py',
        'neural_training.py',
        'neural_ppo.py',
        'bot_policy_evaluation.py',
    )
    sources = {name: _digest((folder / name).read_bytes()) for name in names}
    return _digest(_json(dict(combat=_combat_sources(), modules=sources)))


def _checkpoint(path):
    with Path(path).open('rb') as stream:
        raw = stream.read((8 << 20) + 1)
    if len(raw) > 8 << 20:
        raise ValueError('Neural checkpoint exceeds the size limit')
    return raw


def _collect(job):
    import torch
    from .neural_ppo import NeuralPolicy

    torch.set_num_threads(1)
    root, folder, plan, case = job
    if plan['sources'] != _sources():
        raise ValueError('Curriculum worker differs from the frozen training sources')
    policies = [
        NeuralPolicy.from_bytes(_artifact(root, plan[role]), device='cpu') for role in ('model', 'opponent')
    ]
    room, trajectory = collect_training_game(
        plan['game'],
        case['map'],
        case['seed'],
        case['lineup'],
        case['side'],
        *policies,
        start=case['start'],
        sample_seed=case['sample_seed'],
    )
    info = dict(
        case=case,
        binding=_digest(_json(plan)),
        winner=room['winner'],
        ticks=room['native']['ticks'],
        native_steps=room['native']['native_ground_steps'],
        seconds=room['native']['seconds'],
        entry_sha256=room['entry_sha256'],
        finish=room['native']['finish_reason'],
        neural=room['neural'],
        curriculum=room['curriculum'],
        combat_supplies=room['combat_supplies'],
        samples=len(trajectory.get('obs', ())),
    )
    _validate(info, trajectory, plan, case)
    with BytesIO() as buf:
        np.savez_compressed(buf, receipt=np.frombuffer(_json(info), dtype=np.uint8), **trajectory)
        atomic_write(folder / f'room-{case["index"]:08}.npz', buf.getvalue())


def _validate(info, trajectory, plan, case):
    from .neural_contact_curriculum import FORMAT as room_format

    evidence = info['curriculum']
    if (
        info['binding'] != _digest(_json(plan))
        or info['case'] != case
        or evidence['format'] != room_format
        or evidence['training_only'] is not True
        or evidence['start'] != case['start']
    ):
        raise ValueError('Saved curriculum room differs from its input plan')
    handoff = evidence['handoff']
    if (
        info['winner'] not in (0, 1, 2)
        or info['ticks'] <= 0
        or not 0 < info['native_steps'] <= 14 * info['ticks']
    ):
        raise ValueError('Invalid native curriculum result')
    validate_combat_activity(info['combat_supplies'], case['side'], 'supplies', 'neural')
    if handoff is None:
        if (
            trajectory
            or info['samples']
            or evidence['eligible']
            or case['start'] != 'contact'
            or evidence['first_personal_contact'] is not None
        ):
            raise ValueError('A missed handoff must contain no learning data')
        return
    if not evidence['eligible'] or not trajectory or info['samples'] != len(trajectory['obs']):
        raise ValueError('A completed handoff requires its on-policy trajectory')
    at = handoff['seconds']
    if case['start'] == 'contact':
        sight = evidence['first_personal_contact']
        if not sight or not sight['observers'] or sight['tick'] != handoff['tick'] or sight['seconds'] != at:
            raise ValueError('Contact start lacks a real personal sighting at handoff')
    elif handoff['tick'] or at:
        raise ValueError('Ordinary spawn trajectory must start at zero')
    data = _bounded_trajectory(trajectory)
    reward = 0.05 if info['winner'] == 0 else float(info['winner'] == case['side'])
    if (
        data['initial_memory'].any()
        or data['rewards'][:-1].any()
        or data['rewards'][-1] != np.float32(reward)
    ):
        raise ValueError('Unexpected initial memory or terminal reward')
    # The observation clock is the original seven-minute arena clock, including warmup.
    frames = len(data['obs'])
    elapsed = at + np.arange(frames) * CADENCE
    seen_seconds = data['obs'][..., 5] * 420.0
    error = np.abs(seen_seconds - elapsed[:, None])
    if (
        np.any(error[data['alive']] > 1 / 60 + 0.001)
        or elapsed[-1] > info['seconds'] + 0.001
        or elapsed[-1] + CADENCE + 0.001 < info['seconds']
    ):
        raise ValueError('Rollout clock disagrees with its native handoff or terminal time')


def train(game, root, *, updates, workers=1, initial=None, opponent=None, **options):
    from .neural_ppo import NeuralPolicy, make_optimizer, optimizer_to_bytes
    from .bot_stream_battles import _isolated_map
    from .map_catalog import load_map_spec

    root = Path(root)
    game = Path(game).resolve()
    if type(updates) is not int or updates <= 0 or type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('Choose a positive cumulative update target and 1–64 workers')
    if set(options) - _DEFAULTS.keys():
        raise ValueError('Unknown curriculum setting')
    options = {k: v for k, v in options.items() if v is not None}
    if 'maps' in options:
        options['maps'] = list(options['maps'])
    if root.resolve().is_relative_to(game):
        raise ValueError('Choose a training output outside the installed game resources')
    root.mkdir(parents=True, exist_ok=True)
    with _run_lock(root), _worker_environment():
        pointer = root / 'state.json'
        state = _read(pointer) if pointer.is_file() else None
        if state is not None and (not isinstance(state, dict) or state.get('format') != FORMAT):
            raise ValueError('Existing output belongs to a different training run')
        config = dict(_DEFAULTS, **options) if state is None else state['configuration']
        if any(config[k] != v for k, v in options.items()):
            raise ValueError('Resume with the original curriculum settings')
        for k, low, high in (
            ('seed', 0, 2**32 - 1),
            ('mixed_games', 0, 2**31),
            ('games_per_update', 1, 128),
            ('epochs', 1, 100),
        ):
            if type(config[k]) is not int or not low <= config[k] <= high:
                raise ValueError(f'Invalid curriculum setting {k}')
        if (
            not config['maps']
            or not all(isinstance(k, str) and k for k in config['maps'])
            or len(set(config['maps'])) != len(config['maps'])
            or not 0 < config['learning_rate'] <= 1
            or config['device'] not in ('cpu', 'cuda', 'mps')
        ):
            raise ValueError('Invalid curriculum maps, optimizer or device')
        geometry = {k: _digest(load_map_spec(game, k).geometry_path.read_bytes()) for k in config['maps']}
        sources = _sources()
        if state is None:
            if initial is None:
                raise ValueError('A new run requires an initial neural checkpoint')
            (root / 'artifacts').mkdir(exist_ok=True)
            learner_raw = _checkpoint(initial)
            policy = NeuralPolicy.from_bytes(learner_raw, device=config['device'])
            opponent_ref = None
            if opponent is not None:
                fixed = _checkpoint(opponent)
                NeuralPolicy.from_bytes(fixed, device='cpu')
                opponent_ref = _store(root, fixed, 'policy.npz')
            model_ref = _store(root, learner_raw, 'policy.npz')
            adam = optimizer_to_bytes(policy, make_optimizer(policy, lr=config['learning_rate']))
            state = dict(
                format=FORMAT,
                training_only=True,
                game=str(game),
                sources=sources,
                geometry=geometry,
                configuration=config,
                initial=model_ref,
                model=model_ref,
                opponent=opponent_ref,
                optimizer=_store(root, adam, 'adam.npz'),
                batches=0,
                updates=0,
                matches=0,
                eligible=0,
            )
            _save(pointer, state)
        elif (
            state.get('format') != FORMAT
            or state['game'] != str(game)
            or state['geometry'] != geometry
            or state['sources'] != sources
        ):
            raise ValueError('Resume requires the original curriculum, game and model implementation')
        for supplied, ref in ((initial, state['initial']), (opponent, state['opponent'])):
            if supplied is not None and (ref is None or _checkpoint(supplied) != _artifact(root, ref)):
                raise ValueError('Supplied checkpoint differs from the frozen run')
        for ref in filter(None, (state['model'], state['optimizer'], state['opponent'])):
            _artifact(root, ref)
        while state['updates'] < updates:
            n = state['batches'] + 1
            folder = root / 'batches' / f'{n:08}'
            folder.mkdir(parents=True, exist_ok=True)
            begin = state['matches']
            cases = [_case(config, i) for i in range(begin, begin + config['games_per_update'])]
            seed = np.random.SeedSequence([config['seed'], n])
            plan = dict(
                game=str(game),
                sources=sources,
                configuration=config,
                geometry=geometry,
                model=state['model'],
                optimizer=state['optimizer'],
                opponent=state['opponent'] or state['model'],
                rng_for_update=np.random.default_rng(seed).bit_generator.state,
                cases=cases,
            )
            plan_path = folder / 'plan.json'
            if plan_path.exists() and _read(plan_path) != plan:
                raise ValueError('Pending curriculum batch differs from the committed checkpoint')
            _save(plan_path, plan)
            pending = [
                (root, folder, plan, case)
                for case in cases
                if not (folder / f'room-{case["index"]:08}.npz').is_file()
            ]
            if pending and workers > 1:
                _isolated_map(_collect, pending, workers)
            else:
                for job in pending:
                    _collect(job)
            games, experiences = [], []
            for c in cases:
                with np.load(folder / f'room-{c["index"]:08}.npz', allow_pickle=False) as saved:
                    info = json.loads(saved['receipt'].tobytes())
                    rows = {k: saved[k] for k in saved.files if k != 'receipt'}
                _validate(info, rows, plan, c)
                games.append(info)
                if rows:
                    experiences.append(rows)
            config_update = dict(config, gamma=0.99, gae_lambda=0.95)
            model, adam, metrics = state['model'], state['optimizer'], {}
            if experiences:
                raw, opt, _, metrics, _ = _apply_update(root, config_update, plan, experiences)
                model, adam = _store(root, raw, 'policy.npz'), _store(root, opt, 'adam.npz')
            outcome = Counter(
                'draw' if g['winner'] == 0 else 'win' if g['winner'] == g['case']['side'] else 'loss'
                for g in games
            )
            result = dict(
                plan_sha256=_digest(_json(plan)),
                model_before=plan['model'],
                model_after=model,
                optimizer_after=adam,
                eligible=len(experiences),
                outcomes=dict(outcome),
                metrics=metrics,
                games=games,
            )
            _save(folder / 'result.json', result)
            state = dict(
                state,
                batches=n,
                updates=state['updates'] + int(bool(experiences)),
                matches=begin + len(games),
                eligible=state['eligible'] + len(experiences),
                model=model,
                optimizer=adam,
            )
            _save(pointer, state)
            print(
                f'Batch {n} saved. {len(experiences)}/{len(games)} rooms supplied learning data. '
                f'Committed PPO updates: {state["updates"]}.',
                flush=True,
            )
    return state


def main(argv=None):
    from .resource_source import resolve_resource_root

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game', required=True, type=Path)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument(
        '--updates', required=True, type=int, help='total committed PPO update target across all invocations'
    )
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--initial', type=Path, help='required for a new run')
    p.add_argument(
        '--opponent', type=Path, help='frozen rival; omit to face the frozen learner at each batch start'
    )
    p.add_argument('--maps', nargs='+')
    p.add_argument('--seed', type=int)
    p.add_argument(
        '--mixed-games', type=int, help='number of attempted games in the alternating cold/contact phase'
    )
    p.add_argument('--games-per-update', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--learning-rate', type=float)
    p.add_argument('--device', choices=('cpu', 'cuda', 'mps'))
    args = vars(p.parse_args(argv))
    try:
        train(resolve_resource_root(args.pop('game')), args.pop('run'), **args)
    except (ValueError, OSError) as error:
        p.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
