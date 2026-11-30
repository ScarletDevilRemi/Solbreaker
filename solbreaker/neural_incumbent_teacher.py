"""Record observed movement of the frozen Win-seeking team in ordinary native games."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .bot_elo_series import _run_lock, _save
from .connection import atomic_write
from .neural_imitation import motion_label


FORMAT = 'solbreaker-incumbent-motion-v1'
TEACHER = 'win-seeking-observed-movement'
PROJECTION = 'continuous-four-second-motion-v1'
POSITION = '47dd1cf8c0ebb82152e594ae677d8b0a58562be5ca10e4c40114349de4dacb10'
ROUTES = 'a7c660af17cd8cb8939f8cc646dcfa1af3220e68e660cb21594363e62c3fbdcc'
CADENCE = 4
SAMPLE_SECONDS = .25


class Sample(NamedTuple):
    time: float
    x: float
    z: float
    generation: int
    speed: float
    commanded: bool
    eligible: bool


def project(track, goals, mask, speed_limit):
    """Map one complete future path to an unambiguous, previously legal menu option."""
    if len(track) != 17 or any(not s.eligible or s.generation != track[0].generation for s in track):
        return None, 'incomplete_or_disabled'
    if np.count_nonzero(mask) <= 1:
        return None, 'forced_choice'
    path = np.asarray([(s.time, s.x, s.z) for s in track])
    if not np.isfinite(path).all() or not np.allclose(np.diff(path[:, 0]), SAMPLE_SECONDS, atol=1e-6, rtol=0):
        return None, 'discontinuous'
    points = path[:, 1:]
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.max(steps) > SAMPLE_SECONDS * (1.35 * speed_limit + 2):
        return None, 'jump'
    label = motion_label(path.tolist(), track[0].time, goals, mask, CADENCE)
    if label is None:
        return None, 'ambiguous_motion'
    if label == 0:
        # A pivot or a stalled attempt to move does not demonstrate a neural hold.
        if sum(steps) >= 1. or any(s.commanded or abs(s.speed) > .75 for s in track):
            return None, 'active_or_mixed_hold'
    elif min(np.linalg.norm(points[4:] - points[:-4], axis=1)) < .5:
        return None, 'mixed_stop_move'
    return label, 'accepted'


class MovementObserver:
    """Sample after ordinary perception, exactly where a neural actor would read the HUD."""
    def __init__(self, team):
        self.team = team
        self.frames = []
        self.reasons = Counter()
        self.sample_index = 0

    def start(self, director, entries):
        from .neural_arena import _seats
        self.director = director
        arena = director.arena
        self.seats = _seats(arena, self.team)
        self.speed_limits = []
        for eid in self.seats:
            drive = arena.vehicles[eid].definition.drive
            self.speed_limits.append(max(abs(drive.forward), abs(drive.reverse)))
        self.tracks = [[] for _ in self.seats]
        self.sample(arena.started)
        # The built-in minimap callback is post-physics. The native actor reads immediately
        # after perception and before driving. Observe that boundary on this director only.
        original = director._perceive

        def observe(due, now):
            result = original(due, now)
            if now + 1e-8 >= arena.started + self.sample_index * SAMPLE_SECONDS:
                self.sample(now)
            return result

        director._perceive = observe

    def sample(self, now):
        from .neural_arena import observation_batch
        director = self.director
        arena = director.arena
        samples = []
        for eid in self.seats:
            tank = arena.vehicles[eid]
            ai = arena.training_bots[eid]
            x, _, z = tank.pose.position
            eligible = (tank.alive and eid not in arena.disabled_training_bots and
                        not director.traffic.immobilized(tank))
            driving = bool(tank.flags & (ai.FORWARD | ai.REVERSE | ai.LEFT | ai.RIGHT))
            samples.append(Sample(now - arena.started, x, z, tank.generation, tank.speed, driving, eligible))
        for track, sample in zip(self.tracks, samples, strict=True):
            track.append(sample)
        if self.sample_index % round(CADENCE / SAMPLE_SECONDS) == 0:
            if self.frames:
                self._close_window()
            obs, mask, self.goals = observation_batch(director, self.team, now)
            self.frames.append(dict(obs=obs, mask=mask, alive=obs[:, 0].astype(bool),
                                    actions=np.zeros(7, np.int64), label_mask=np.zeros(7, bool)))
            self.tracks = [[s] for s in samples]
        self.sample_index += 1

    def _close_window(self):
        frame = self.frames[-1]
        for i, track in enumerate(self.tracks):
            if not frame['alive'][i]:
                continue
            label, reason = project(track, self.goals[i], frame['mask'][i], self.speed_limits[i])
            self.reasons[reason] += 1
            if label is not None:
                frame['actions'][i] = label
                frame['label_mask'][i] = True

    def rows(self):
        # The final frame has no complete future interval and stays in the recurrent sequence.
        return {k: np.stack([frame[k] for frame in self.frames]) for k in self.frames[0]}


def _record(task):
    from .bot_elo_matches import run_game, PolicySpec
    from .bot_capture_memory import CaptureRoutePolicy
    from .bot_match_strategy import MatchStrategy
    from .bot_position_policy import PositionPolicy
    from .neural_training import _artifact
    from .neural_evaluation import _engine, _assets_digest
    game, output, idx, case, plan_sha, engine, asset_names, asset_digest = task
    if _engine(engine['sources']) != engine or _assets_digest(game, asset_names) != asset_digest:
        raise ValueError('Demonstration worker differs from its pinned native environment')
    position = PositionPolicy.from_bytes(_artifact(output, f'artifacts/{POSITION}.position.json'))
    routes = CaptureRoutePolicy.from_bytes(_artifact(output, f'artifacts/{ROUTES}.routes.json'))
    teacher = PolicySpec('incumbent', position, MatchStrategy.WIN_SEEKING, capture_route=routes)
    observer = MovementObserver(case['side'])
    receipt = run_game(game, case['map'], case['seed'], case['lineup'], case['side'], teacher,
                       PolicySpec('stock'), on_start=observer.start)
    rows = observer.rows()
    native = receipt['native']
    with BytesIO() as buffer:
        np.savez_compressed(buffer, **rows)
        raw = buffer.getvalue()
    atomic_write(output / f'room-{idx:05}.npz', raw)
    result = dict(case=case, plan_sha256=plan_sha, trajectory_sha256=sha256(raw).hexdigest(),
                  entry_sha256=receipt['entry_sha256'], winner=receipt['winner'], score=receipt['candidate_score'],
                  ticks=native['ticks'], native_steps=native['native_ground_steps'], reason=native['finish_reason'],
                  rejection_counts={k: n for k,n in observer.reasons.items() if k != 'accepted'},
                  **_counts(rows))
    _save(output / f'room-{idx:05}.json', result)
    return result


def _counts(rows):
    contact = rows['obs'][:, :, 15] > 0.
    labels = rows['label_mask']
    choices = rows['alive'] & (rows['mask'].sum(axis=2) > 1)
    return dict(frames=len(labels), living_choices=int(choices.sum()), labels=int(labels.sum()),
                contact_choices=int((choices & contact).sum()), contact_labels=int((labels & contact).sum()),
                contact_moving=int((labels & contact & (rows['actions'] != 0)).sum()),
                actions=np.bincount(rows['actions'][labels], minlength=9).tolist(),
                incomplete_terminal_choices=int(choices[-1].sum()))


def _cases(training, validation, games_per_map, seed):
    from .neural_teacher import _schedule
    cases = _schedule(training, validation, games_per_map, seed)
    n_maps = len(training) + len(validation)
    for n, case in enumerate(cases):
        repeat, map_index = divmod(n, n_maps)
        # Four different seeds per map cover both lineups on both sides.
        case['lineup'] = (repeat // 2 + map_index // 2) % 2
        key = f"{FORMAT}/{seed}/{case['map']}/{repeat}"
        case['seed'] = int.from_bytes(sha256(key.encode()).digest()[:4], 'big')
    if len({c['seed'] for c in cases}) != len(cases):
        raise ValueError('Demonstrations require a unique native seed per game')
    return cases


def collect(game, run, output, training, validation, *, games_per_map=4, seed=676031, workers=1, progress=print):
    from .bot_stream_battles import _isolated_map
    from .map_catalog import load_map_spec
    from .neural_arena import SCHEMA
    from .neural_evaluation import _engine, _asset_paths, _assets_digest, _digest, _pin
    from .neural_teacher import _example
    from .neural_training import _worker_environment, read_checkpoint
    from .resource_source import resolve_resource_root
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('Select 1 to 64 independent native game workers')
    game, output, run = Path(resolve_resource_root(game)), Path(output), Path(run)
    cases = _cases(training, validation, games_per_map, seed)
    specs = {k: load_map_spec(game, k) for k in (*training, *validation)}
    geometry = {k: sha256(spec.geometry_path.read_bytes()).hexdigest() for k,spec in specs.items()}
    heights = {k: sha256(spec.heightmap_path.read_bytes()).hexdigest() for k,spec in specs.items()}
    for hashes in (geometry, heights):
        if {hashes[k] for k in training} & {hashes[k] for k in validation}:
            raise ValueError('Separate physical maps are required for training and validation')
    state = read_checkpoint(run)
    if (state['position'], state['capture_routes']) != (f'artifacts/{POSITION}.position.json', f'artifacts/{ROUTES}.routes.json'):
        raise ValueError('Source run must contain the frozen navigation-v1 and capture-memory-v1 weights')
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output), _worker_environment():
        engine = _engine()
        src = Path(__file__).parent
        sources = {k:sha256((src / k).read_bytes()).hexdigest() for k in ('neural_incumbent_teacher.py', 'neural_imitation.py')}
        engine['sources'].update(sources)
        names = tuple(p.relative_to(game).as_posix() for p in _asset_paths(game, cases))
        assets = _assets_digest(game, names)
        plan = dict(format=FORMAT, schema=SCHEMA, teacher=TEACHER, opponent='stock', cadence=CADENCE,
                    projection=PROJECTION, position_sha256=POSITION, capture_routes_sha256=ROUTES,
                    geometry=geometry, heightmaps=heights, cases=cases, seed=seed, sources=sources,
                    engine=engine, game_assets_sha256=assets)
        planfile = output / 'plan.json'
        if planfile.exists() and json.loads(planfile.read_bytes()) != plan:
            raise ValueError('Existing demonstration corpus belongs to another input or schedule')
        if not planfile.exists():
            if any(p.name != '.elo-series.lock' for p in output.iterdir()):
                raise ValueError('Choose an empty directory for a new demonstration corpus')
            _save(planfile, plan)
        _pin(run, output, state['position'], 'position.json')
        _pin(run, output, state['capture_routes'], 'routes.json')
        pin = _digest(plan)
        tasks = []
        results = {}
        for i, case in enumerate(cases):
            if (output / f'room-{i:05}.json').exists():
                rows, receipt = _example(output, i, case, projected=True)
                if receipt.get('plan_sha256') != pin or any(receipt.get(k) != v for k,v in _counts(rows).items()):
                    raise ValueError('Demonstration receipt differs from its plan or recorded labels')
                results[i] = receipt
            else:
                tasks.append((game, output, i, case, pin, engine, names, assets))

        def completed(slot, receipt):
            i = tasks[slot][2]
            results[i] = receipt
            if progress:
                progress(f"Game {i+1}/{len(cases)} {receipt['case']['map']} · {receipt['labels']} labels, "
                         f"{receipt['contact_labels']} with visible contact")

        if workers == 1:
            for j, task in enumerate(tasks):
                completed(j, _record(task))
        elif tasks:
            _isolated_map(_record, tasks, min(workers, len(tasks)), on_result=completed)
        report = dict(plan_sha256=pin, groups={})
        for split in ('train', 'validation'):
            group = [results[i] for i,c in enumerate(cases) if c['split'] == split]
            report['groups'][split] = dict(rooms=len(group), **{
                k:sum(r[k] for r in group) for k in ('frames', 'living_choices', 'labels', 'contact_choices',
                                                      'contact_labels', 'contact_moving', 'ticks', 'native_steps')})
        _save(output / 'collection.json', report)
        return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('game', 'baselines-from', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    for key in ('training-maps', 'validation-maps'):
        p.add_argument('--' + key, nargs='+', required=True)
    p.add_argument('--games-per-map', type=int, default=4)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seed', type=int, default=676031)
    a = p.parse_args(argv)
    report = collect(a.game, a.baselines_from, a.output, a.training_maps, a.validation_maps,
                     games_per_map=a.games_per_map, workers=a.workers, seed=a.seed)
    print(json.dumps(report['groups'], indent=2))


if __name__ == '__main__':
    main()
