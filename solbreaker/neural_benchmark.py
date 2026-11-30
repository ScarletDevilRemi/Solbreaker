"""Portable fixed-batch and end-to-end benchmarks for the native MAPPO trainer."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import time
from zipfile import ZipFile, ZIP_DEFLATED


def hardware(device):
    import torch

    result = dict(
        system=platform.platform(),
        architecture=platform.machine(),
        cpu_count=os.cpu_count(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=device,
        cuda_runtime=torch.version.cuda,
        cpu_threads_per_worker=1,
    )
    if device == 'cuda':
        result['gpu'] = torch.cuda.get_device_name()
    elif platform.system() == 'Darwin':
        import subprocess

        result['processor'] = subprocess.run(
            ['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True, check=False
        ).stdout.strip()
    return result


def benchmark_update(run, *, device, repeats=3):
    from .neural_training import combat_controller, read_checkpoint, replay_update

    if repeats < 1:
        raise ValueError('Use at least one measured repetition')
    root = Path(run)
    state = read_checkpoint(root)
    batch = root / state['last_batch']
    digest = sha256()
    for path in sorted([batch / 'plan.json', *batch.glob('game-*.npz')]):
        digest.update(path.name.encode('ascii'))
        digest.update(sha256(path.read_bytes()).digest())
    replay_update(run, device=device)  # Untimed initialization/warm-up before the measured trials.
    rows = [replay_update(run, device=device) for _ in range(repeats)]
    if read_checkpoint(root) != state:
        raise ValueError('Benchmark a stopped run or a fixed exported batch')
    times = [r['update_seconds'] for r in rows]
    metrics = rows[0]['update_metrics']
    return dict(
        workload='saved native trajectories, repeat exact PPO step from saved Adam and RNG',
        combat_controller=combat_controller(state['configuration']),
        hardware=hardware(device),
        input_batch_sha256=digest.hexdigest(),
        update_seconds=times,
        median_update_seconds=median(times),
        unique_live_decisions_per_second=metrics['active_decisions'] / median(times),
        games=rows[0]['games'],
        epochs=metrics['epochs'],
        team_steps=metrics['team_steps'],
        minibatches=metrics['minibatches'],
        actor_parameters=metrics['actor_parameters'],
        critic_parameters=metrics['critic_parameters'],
        matches_saved_weights=rows[0]['matches_committed_policy'],
        output_policy_sha256=rows[0]['policy_sha256'],
    )


def benchmark_native(game, run, *, workers, device, position=None, capture_routes=None, initial_policy=None):
    from .neural_training import combat_controller, train
    from .bot_elo_series import _save

    root = Path(run)
    begin = time.monotonic()
    state = train(
        game,
        root,
        seed=65821,
        maps=('fort', 'rudniki'),
        workers=workers,
        device=device,
        matches=4,
        games_per_update=2,
        epochs=3,
        combat_controller='stock',
        position_path=position,
        capture_route_path=capture_routes,
        initial_policy=initial_policy,
    )
    elapsed = time.monotonic() - begin
    from .resource_source import resolve_resource_root
    from .map_catalog import load_map_spec
    from .dvpl import read

    resource_root = resolve_resource_root(game)
    geometry = {
        key: sha256(load_map_spec(resource_root, key).geometry_path.read_bytes()).hexdigest()
        for key in state['configuration']['maps']
    }
    receipts = [
        game
        for path in sorted((root / 'batches').glob('*/games.json'))
        for game in json.loads(path.read_bytes())
    ]
    batches = [json.loads(p.read_bytes()) for p in sorted((root / 'batches').glob('*/metrics.json'))]
    if combat_controller(state['configuration']) != 'stock' or any(combat_controller(r) != 'stock' for r in receipts):
        raise ValueError('The portable native benchmark requires the original stock combat controls')
    result = dict(
        workload='4 native Tier X 7v7 matches, two PPO updates, fixed seed 65821',
        combat_controller='stock',
        hardware=hardware(device),
        game_version=read(resource_root / 'Data/version.txt.dvpl').decode().strip(),
        geometry_sha256=geometry,
        entering_rosters=[r['entry_sha256'] for r in receipts],
        native_ticks=sum(r['ticks'] for r in receipts),
        native_steps=sum(r['native_steps'] for r in receipts),
        games=[dict(opening=r['case'], outcome=r['score'], ticks=r['ticks']) for r in receipts],
        requested_workers=workers,
        concurrent_rooms=min(workers, 2),
        training_matches=state['matches'],
        updates=state['updates'],
        outcomes=state['outcomes'],
        initial_weights=state['opponents'][0],
        incumbent_position=state['position'],
        incumbent_routes=state['capture_routes'],
        matches_per_hour=state['matches'] * 3600 / elapsed,
        elapsed_seconds=elapsed,
        collection_wall_seconds=sum(b['collection_wall_seconds'] for b in batches),
        learning_seconds=sum(b['update_seconds'] for b in batches),
        simulation_worker_seconds=sum(b['worker_simulation_seconds'] for b in batches),
        simulated_seconds=sum(b['simulated_game_seconds'] for b in batches),
    )
    _save(root / 'benchmark.json', result)
    return result


def export_batch(run, output):
    """Pack the portable numeric data used by benchmark-update and the frozen baseline assets."""
    from .neural_training import _artifact, _case_path, _last, _read_games
    from .map_cache import _try_lock

    root = Path(run).resolve()
    lock = _try_lock(root / '.neural-training.lock')
    if lock is None:
        raise ValueError('Stop training before exporting a portable batch')
    with lock:
        state, directory, plan = _last(root)
        _read_games(directory, plan)
        members = {root / 'state.json', directory / 'plan.json'}
        members.update(_case_path(directory, case['index']) for case in plan['cases'])
        for index in range(1, state['updates'] + 1):
            metrics = root / 'batches' / f'{index:08}' / 'metrics.json'
            if metrics.is_file():
                members.add(metrics)
        refs = {
            plan['model'],
            plan['optimizer'],
            state['model'],
            state['optimizer'],
            state['position'],
            state['capture_routes'],
            *state['opponents'],
        }
        refs.update(c['opponent_model'] for c in plan['cases'] if c['opponent_model'])
        for ref in refs:
            _artifact(root, ref)
            members.add(root / ref)
        if any(not path.resolve().is_relative_to(root) for path in members):
            raise ValueError('Checkpoint has a file outside the run directory')
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open('xb')
        try:
            with stream, ZipFile(stream, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for path in sorted(members):
                    archive.write(path, Path('saved-run') / path.relative_to(root))
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        return dict(
            archive=str(output), update=state['updates'], sha256=sha256(output.read_bytes()).hexdigest()
        )


def training_status(run):
    from .neural_training import combat_controller, read_checkpoint

    root = Path(run)
    state = read_checkpoint(root)
    if 'timing' in state:
        timings = state['timing']
        return dict(
            matches=state['matches'],
            combat_controller=combat_controller(state['configuration']),
            updates=state['updates'],
            outcomes=state['outcomes'],
            matches_per_hour=timings['matches_per_hour'],
            wall_time_complete=timings['wall_time_complete'],
            measured_batch_wall_seconds=timings['wall_seconds'],
            collection_wall_seconds=timings['collection_wall_seconds'],
            learning_seconds=timings['learning_wall_seconds'],
            simulation_worker_seconds=timings['worker_simulation_seconds'],
            policy=state['model'],
            opponents=len(state['opponents']),
        )
    metrics = [
        json.loads((root / 'batches' / f'{i:08}' / 'metrics.json').read_bytes())
        for i in range(1, state['updates'] + 1)
    ]
    wall = sum(r['batch_wall_seconds'] for r in metrics)
    complete = all(r.get('wall_time_complete', not r['reused_games']) for r in metrics)
    return dict(
        matches=state['matches'],
        combat_controller=combat_controller(state['configuration']),
        updates=state['updates'],
        outcomes=state['outcomes'],
        matches_per_hour=state['matches'] * 3600 / wall if wall and complete else None,
        wall_time_complete=complete,
        measured_batch_wall_seconds=wall,
        collection_wall_seconds=sum(r['collection_wall_seconds'] for r in metrics),
        learning_seconds=sum(r.get('learning_wall_seconds', r['update_seconds']) for r in metrics),
        simulation_worker_seconds=sum(r['worker_simulation_seconds'] for r in metrics),
        reused_receipts=sum(r['reused_games'] for r in metrics),
        policy=state['model'],
        opponents=len(state['opponents']),
    )
