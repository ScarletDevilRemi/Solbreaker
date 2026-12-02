"""Record seven private player perspectives from one verified, offline evaluation game."""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from .bot_elo_series import _run_lock, _save
from .connection import atomic_write
from .neural_blitz_combat_eval import FORMAT as EVAL_FORMAT, _play, _sources, _validate
from .neural_evaluation import _asset_paths, _assets_digest, _digest, _engine
from .neural_training import _worker_environment
from .resource_source import resolve_resource_root


FORMAT = 'solbreaker-combat-player-views-v1'
SEATS = tuple(f'seat-{i}.json.gz' for i in range(7))
TERRAIN_SIZE = 65
VERIFICATION_FIELDS = ('receipt_sha256', 'entry_sha256', 'native_steps', 'ticks', 'seconds',
                       'teams', 'winner', 'score', 'finish', 'combat_activity')


def _read(path):
    return json.loads(path.read_bytes())


def _pose(tank, position):
    return [tank.entity_id, *(round(float(x), 3) for x in position),
            round(tank.pose.yaw, 5), round(tank.gun.yaw, 5), round(tank.gun.pitch, 5), tank.health]


def _player_event(kind, actor, target, data, t, shown):
    """Allowlist displayed fields. Never serialize a hidden participant, contact point or payload."""
    if kind == 'shot' and actor in shown:
        return dict(t=t, kind=kind, actor_id=actor, shot_id=data['shot'])
    if kind in ('impact', 'splash', 'health', 'killed') and target in shown:
        event = dict(t=t, kind=kind, actor_id=actor if actor in shown else None, target_id=target)
        if kind in ('impact', 'splash'):
            event['damage'] = int(data['applied_damage'])
            if actor in shown:
                event['shot_id'] = data['shot']
        if kind == 'health':
            event['hp'] = int(data['health'])
        return event
    return None


class _Recorder:
    def __init__(self, side):
        self.side = side
        self.frames = [[] for _ in SEATS]
        self.events = [[] for _ in SEATS]
        self.observed = [{} for _ in SEATS]
        self.accepted = Counter()
        self.ticks = -1

    def start(self, director, entries):
        from .neural_arena import _seats
        arena = self.arena = director.arena
        self.own = _seats(arena, self.side)
        self.rivals = _seats(arena, 3-self.side)
        self.actors = []
        for row in entries:
            ids = self.own if row['team'] == self.side else self.rivals
            self.actors.append(dict(id=ids[row['slot']], **{k:row[k] for k in
                                    ('team','slot','vehicle','nation','max_hp','tier')}))
        self.bounds = list(arena.map_spec.bounds)
        self.capture = dict(position=list(arena.base_capture.point.position), radius=arena.base_capture.point.radius)
        x0, z0, x1, z1 = self.bounds
        self.terrain = [[round(arena.terrain.height(x0+(x1-x0)*i/(TERRAIN_SIZE-1),
                             z0+(z1-z0)*j/(TERRAIN_SIZE-1)), 2)
                         for i in range(TERRAIN_SIZE)] for j in range(TERRAIN_SIZE)]

        perceive = director._perceive
        def observe(due, now):
            result = perceive(due, now)
            for i, eid in enumerate(self.own):
                if eid in due:
                    self.remember(i)
            return result
        director._perceive = observe
        for i in range(len(self.own)):
            self.remember(i)

        emit = arena.emit
        def receive(kind, actor=0, target=0, **data):
            if kind in ('shot','impact','splash','health','killed'):
                self.event(kind, actor, target, data)
            return emit(kind, actor, target, **data)
        arena.emit = receive
        submit = arena._fire_vehicle
        def submit_and_observe(tank, now):
            before = tank.shots
            result = submit(tank, now)
            if tank.team == self.side and tank.shots > before:
                slot = arena.spawn_slots[tank.entity_id][1]
                self.accepted[tank.entity_id] += 1
                self.events[slot].append(dict(t=round(now-arena.started, 6), kind='accepted_submission',
                                              actor_id=tank.entity_id))
            return result
        arena._fire_vehicle = submit_and_observe

        drain = arena.drain_events
        def sample_and_drain():
            if arena.step_count % 6 == 0 or arena.finished_at:
                self.frame()
            return drain()
        arena.drain_events = sample_and_drain
        self.frame()

    def remember(self, i):
        arena = self.arena
        ai = arena.training_bots[self.own[i]]
        # Record personally perceived poses at perception time, never update a rival's
        # x/z or heading from the live world between the observer's own sightings.
        self.observed[i] = {eid:_pose(arena.vehicles[eid], ai.known[eid][0])
                            for eid in ai.visible if eid in ai.known and eid in self.rivals
                            and arena.vehicles[eid].alive}

    def event(self, kind, actor, target, data):
        arena = self.arena
        seconds = data['at'] - arena.started if 'at' in data else arena.step_count * arena.STEP
        for i, eid in enumerate(self.own):
            shown = set(self.own)
            if arena.vehicles[eid].alive:
                shown.update(self.observed[i])
            row = _player_event(kind, actor, target, data, round(seconds, 6), shown)
            if row is not None:
                self.events[i].append(row)

    def frame(self):
        arena = self.arena
        if arena.step_count == self.ticks:
            return
        self.ticks = arena.step_count
        friends = [_pose(arena.vehicles[e], arena.vehicles[e].pose.position) for e in self.own]
        points, blocked = arena.base_capture.view()
        for i, eid in enumerate(self.own):
            seen = self.observed[i] if arena.vehicles[eid].alive else {}
            actors = friends + [seen[e] for e in self.rivals if e in seen]
            self.frames[i].append(dict(t=round(self.ticks*arena.STEP, 6), actors=actors,
                                       base=list(points), blocked=bool(blocked)))

    def finish(self, output, row, receipt, trajectory):
        ticks, seconds = row['ticks'], row['seconds']
        if self.ticks != ticks or abs(self.frames[0][-1]['t'] - seconds) > 1/60 + 1e-6:
            raise ValueError('Player perspectives do not cover the complete native clock')
        activity = row['combat_activity'][str(self.side)]
        slots = receipt['native']['slots'][str(self.side)]
        if sum(self.accepted.values()) != activity['accepted_submissions']:
            raise ValueError('Accepted submission count differs from the native controller')
        files = {}
        for i,eid in enumerate(self.own):
            decisions = []
            for j,t in enumerate(trajectory['timestamps']):
                mask = trajectory['mask'][j,i]
                action = int(trajectory['teacher_actions' if row['arm']=='stock' else 'actions'][j,i])
                if action > 0 and not mask[action]:
                    raise ValueError('Recorded selection outside personal visibility')
                decisions.append(dict(t=round(float(t),6), action=action, alive=bool(trajectory['alive'][j,i]),
                                      visible_slots=[k for k in range(1,8) if mask[k]]))
            own_shots = sum(e['kind']=='shot' and e['actor_id']==eid for e in self.events[i])
            if own_shots != slots[i]['shots']:
                raise ValueError('Native shot events differ from the vehicle scorecard')
            body = dict(format=FORMAT, slot=i, actor_id=eid, frames=self.frames[i], decisions=decisions,
                        events=sorted(self.events[i],key=lambda e:e['t']), final_score=slots[i])
            blob = gzip.compress(json.dumps(body, separators=(',',':'), allow_nan=False).encode(),
                                 compresslevel=6,mtime=0)
            atomic_write(output/SEATS[i],blob)
            files[SEATS[i]] = sha256(blob).hexdigest()
        return files


def _record(evaluation, output, *, arm, case_index, game):
    from . import neural_blitz_combat_room as room
    evaluation, output = Path(evaluation).resolve(strict=True), Path(output).resolve()
    game = resolve_resource_root(game).resolve(strict=True)
    if output.is_relative_to(evaluation) or output.is_relative_to(game):
        raise ValueError('Choose an independent replay output directory')
    plan = _read(evaluation/'plan.json')
    if (plan['format'] != EVAL_FORMAT or plan['opponent'] != 'stock' or not plan['greedy_neural']
            or arm not in plan['arms'] or type(case_index) is not int or not 0 <= case_index < len(plan['cases'])):
        raise ValueError('Expected an explicit sealed arm and case index')
    case = plan['cases'][case_index]
    index = case_index * len(plan['arms']) + plan['arms'].index(arm)
    expected = _read(evaluation/f'room-{index:04}.json')
    pin, model = _digest(plan), plan['models'].get(arm)
    _validate(expected,arm,case,model,pin)
    selection = dict(format=FORMAT, case_index=case_index, arm=arm, case=case, policy_sha256=model,
                     protocol_sha256=pin, receipt_sha256=expected['receipt_sha256'])
    output.mkdir(parents=True, exist_ok=True)
    with _worker_environment(), _run_lock(output):
        marker = output/'selection.json'
        if marker.exists():
            if _read(marker) != selection:
                raise ValueError('Replay directory already selected a different case or checkpoint')
        elif any(p.name != '.elo-series.lock' for p in output.iterdir()):
            raise ValueError('Choose an empty replay directory')
        _save(marker, selection)
        if (output/'manifest.json').is_file():
            saved = _read(output/'manifest.json')
            if (any(saved.get(k)!=v for k,v in selection.items()) or set(saved['files'])!=set(SEATS)
                    or any(sha256((output/k).read_bytes()).hexdigest()!=v for k,v in saved['files'].items())
                    or saved['verification']!={k:expected[k] for k in VERIFICATION_FIELDS}):
                raise ValueError('Existing recording or selection has changed')
            return saved
        if _sources()!=plan['sources'] or _engine()!=plan['engine']:
            raise ValueError('Current native simulator does not match the sealed evaluation')
        names = [p.relative_to(game).as_posix() for p in _asset_paths(game,plan['cases'])]
        if _assets_digest(game,names)!=plan['game_assets_sha256']:
            raise ValueError('Installed game data does not match the sealed evaluation')
        rec = _Recorder(case['candidate_side'])
        run, collect = room.run_game, room.collect_game
        def instrumented(*args, on_start, **kwargs):
            def start(director, entries):
                on_start(director, entries)
                rec.start(director, entries)
            return run(*args, on_start=start, **kwargs)
        collected = []
        def observe(*args, **kwargs):
            result = collect(*args, **kwargs)
            collected.append(result)
            return result
        assets = {arm:(evaluation/f'{model}.npz',model)} if model is not None else {}
        # This function is only dispatched in its own one-room worker. The scoped
        # observers deliver the original calls and return values to the evaluator.
        with patch.object(room,'run_game',instrumented), patch.object(room,'collect_game',observe):
            actual = _play((arm,case),game=game,assets=assets,pin=pin,sources=plan['sources'])
        if actual != expected or len(collected)!=1:
            raise ValueError('Observed room failed exact parity with its sealed full evaluation receipt')
        files = rec.finish(output,actual,*collected[0])
        report = dict(**selection, map=case['map'], actors=rec.actors, bounds=rec.bounds,
                      capture=rec.capture, terrain=rec.terrain, files=files,
                      frame_fields=['id','x','y','z','yaw','turret_yaw','gun_pitch','hp'],
                      clock='Elapsed native battle seconds. 10 Hz poses, exact event times, one-second decisions.',
                      coordinates='Metres. Y up. Hull yaw 0 faces +Z, positive toward +X. Turret yaw and gun pitch local, radians.',
                      visibility='Team minimap and last direct personal sight while visible; dead observer has no rival observations.',
                      actions='0 abstain; 1-7 opponent roster slot plus one. Stock -1 means unknown.',
                      verification={k:actual[k] for k in VERIFICATION_FIELDS})
        _save(output/'manifest.json',report)
        return report


def record_evaluation(evaluation, output, *, arm, case_index=0, game=None):
    """Produce one reusable, digest-verified match with seven filtered seat perspectives."""
    cmd = [sys.executable, '-m', 'solbreaker.neural_blitz_combat_replay',
           '--evaluation',str(evaluation),'--output',str(output),'--arm',arm,'--case-index',str(case_index)]
    if game is not None:
        cmd.extend(('--game',str(game)))
    subprocess.run(cmd,check=True)
    return _read(Path(output)/'manifest.json')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--case-index',type=int,default=0)
    p.add_argument('--game',type=Path,default=os.environ.get('SOLBREAKER_GAME','/Applications/World of Tanks Blitz.app'))
    args=p.parse_args(argv)
    result=_record(**vars(args))
    print(f"Verified seven perspectives against {result['receipt_sha256']}",flush=True)


if __name__=='__main__':
    main()
