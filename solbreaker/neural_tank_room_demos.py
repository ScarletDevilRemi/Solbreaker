"""Collect causal, native Win-seeking driving inputs on the deployed TankRoomView clock."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .bot_elo_series import _run_lock, _save
from .connection import atomic_write
from .neural_incumbent_teacher import POSITION, ROUTES
from .neural_tank_room_view import TankRoomView


FORMAT = 'solbreaker-tank-driving-demonstrations-v1'
AXES = ('drive', 'turn')
ACTION_CLASSES = (('reverse', 'neutral', 'forward'), ('left', 'neutral', 'right'))
MAX_FRAMES = 4201


def load_teacher(archive):
    """The archived position and capture-route heads, each verified against its frozen digest."""
    from .bot_elo_matches import PolicySpec
    from .bot_capture_memory import CaptureRoutePolicy
    from .bot_match_strategy import MatchStrategy
    from .bot_position_policy import PositionPolicy
    from .neural_training import _artifact
    root = Path(archive)
    position = PositionPolicy.from_bytes(_artifact(root, f'artifacts/{POSITION}.position.json'))
    routes = CaptureRoutePolicy.from_bytes(_artifact(root, f'artifacts/{ROUTES}.routes.json'))
    return PolicySpec('win-seeking', position, MatchStrategy.WIN_SEEKING, capture_route=routes)


def _schedule(train, validation, test, seed):
    groups = [('train', k) for k in train] + [('validation', k) for k in validation] + [('test', k) for k in test]
    if (not train or not validation or not test or len({k for _,k in groups}) != len(groups)
            or type(seed) is not int or seed < 0):
        raise ValueError('Use distinct development, validation and test maps and a nonnegative seed')
    return [dict(split=split, map=k, seed=seed+i, lineup=lineup, side=side)
            for i,(split,k) in enumerate(groups)
            for lineup in ((0,1) if split=='train' else (0,))
            for side in (1,2)]


def _labels(flags, valid):
    """Match native longitudinal and steering button semantics, before physical reverse steering."""
    f = np.asarray(flags)
    pairs = np.stack((f & 3, (f >> 2) & 3), axis=-1)
    mask = np.asarray(valid)[...,None] & (pairs != 3)
    # Native bits 1/2 = forward/reverse; 4/8 = left/right.
    drive = np.take([1,2,0,1], pairs[...,0])
    turn = np.take([1,0,2,1], pairs[...,1])
    actions = np.stack((drive,turn),axis=-1).astype(np.int8)
    return np.where(mask, actions, -1).astype(np.int8), mask


def expand_cards(data, indices):
    """Expand the exact observed actor cards on selected frames, keeping unseen slots masked."""
    alive = data['alive'][indices]
    present = np.concatenate((alive[...,None], data['visible'][indices]), axis=-1)
    return (np.where(present,data['model_ids'],-1),
            np.where(present[...,None],data['static'],np.float32(0)),
            present[...,None] & data['known'])


class DrivingObserver:
    def __init__(self, director, team, cards):
        self.view = TankRoomView(director,team,cards)
        self.arena = director.arena
        self.columns = {k:[] for k in ('tick','hud','visible','alive','reset','flags','consumed')}
        self.model_ids = np.full((7,14),-1,np.int64)
        self.static = np.zeros((7,14,24),np.float32)
        self.known = np.zeros((7,14,24),bool)
        self.seen = np.zeros((7,14),bool)
        self.pending = None
        # Observe the same per-room boundary as TankTeamControls without taking
        # a seat or altering stock scheduling. Preserve every original return.
        perceive = director._perceive
        drive = self.arena._drive_vehicles
        def perception(due,now):
            result = perceive(due,now)
            self.view.sample(now)
            tick = self.arena.step_count
            if (tick-1)%6 == 0:
                if self.pending is not None:
                    raise RuntimeError('Missing native driving pass')
                self.pending = (tick,self.view.observe(now))
            return result
        def drive_batch(vehicles,dt,now):
            if self.pending is None:
                return drive(vehicles,dt,now)
            tick,obs = self.pending
            self.pending = None
            flags = np.zeros(7,np.uint8)
            consumed = np.zeros(7,bool)
            seats = {int(eid):i for i,eid in enumerate(obs.entity_ids)}
            original = self.arena._active_control_flags
            def input_flags(tank,t):
                value = original(tank,t)
                i = seats.get(tank.entity_id)
                if i is not None and obs.alive[i]:
                    if not 0 <= value <= 15 or consumed[i] and flags[i] != value:
                        raise RuntimeError('Ambiguous native button input within a drive tick')
                    flags[i] = value
                    consumed[i] = True
                return value
            self.arena._active_control_flags = input_flags
            try:
                result = drive(vehicles,dt,now)
            finally:
                del self.arena._active_control_flags
            self.append(tick,obs,flags,consumed)
            return result
        director._perceive = perception
        self.arena._drive_vehicles = drive_batch

    def append(self,tick,obs,flags,consumed):
        if np.any(obs.public) or np.any(obs.hud[:,24:28]):
            raise RuntimeError('Observation schema changed; update explicit stored channels')
        self._append_observation(tick, obs, flags, consumed)

    def _append_observation(self,tick,obs,flags,consumed):
        present = np.concatenate((obs.alive[:,None],obs.visible),axis=1)
        new = present & ~self.seen
        self.static[new],self.known[new],self.model_ids[new] = obs.static[new],obs.known[new],obs.model_ids[new]
        self.seen |= new
        # Prove that compression is lossless, including slots revealed after a gap.
        if (not np.array_equal(obs.model_ids,np.where(present,self.model_ids,-1)) or
                not np.array_equal(obs.static,np.where(present[...,None],self.static,0.)) or
                not np.array_equal(obs.known,present[...,None]&self.known)):
            raise RuntimeError('Recordings require fixed public cards within this Encounter')
        for key in ('hud','visible','alive','reset'):
            self.columns[key].append(getattr(obs,key))
        for key,value in (('tick',tick),('flags',flags),('consumed',consumed)):
            self.columns[key].append(value)

    def arrays(self):
        if self.pending is not None or not self.columns['tick']:
            raise RuntimeError('Incomplete demonstration tick')
        data = {k:np.stack(v) for k,v in self.columns.items()}
        data['tick'] = data['tick'].astype(np.int32)
        data['actions'], data['label_mask'] = _labels(data['flags'], data['consumed'])
        data.update(model_ids=self.model_ids,static=self.static,known=self.known)
        return data


def _counts(data):
    a,mask = data['actions'],data['label_mask']
    return dict(frames=len(a), living_seat_frames=int(data['alive'].sum()),
                consumed_seat_frames=int(data['consumed'].sum()), labels=int(mask.sum()),
                per_axis={axis:np.bincount(a[...,i][mask[...,i]],minlength=3).tolist()
                          for i,axis in enumerate(AXES)})


def _check(data):
    n = len(data['tick'])
    types = dict(tick=((n,),np.int32),hud=((n,7,48),np.float32),visible=((n,7,13),bool),
                 alive=((n,7),bool),reset=((n,7),bool),flags=((n,7),np.uint8),consumed=((n,7),bool),
                 actions=((n,7,2),np.int8),label_mask=((n,7,2),bool),model_ids=((7,14),np.int64),
                 static=((7,14,24),np.float32),known=((7,14,24),bool))
    if (not 1 <= n <= MAX_FRAMES or set(data) != set(types)
            or any(data[k].shape!=shape or data[k].dtype!=dtype for k,(shape,dtype) in types.items())
            or not np.array_equal(data['tick'],1+6*np.arange(n))
            or not np.isfinite(data['hud']).all() or not np.isfinite(data['static']).all()
            or data['hud'][...,24:28].any() or np.any(data['flags']>15)
            or np.any(data['flags'][~data['consumed']]) or np.any(data['consumed'] & ~data['alive'])
            or np.any(data['reset'] & ~data['alive']) or np.any(data['visible'] & ~data['alive'][...,None])):
        raise ValueError('Invalid native driving demonstration')
    for actual,expected in zip((data['actions'],data['label_mask']),_labels(data['flags'],data['consumed']),strict=True):
        if not np.array_equal(actual,expected):
            raise ValueError('Movement labels disagree with the native button receipt')


def load_room(root,index):
    root = Path(root)
    raw = (root/'plan.json').read_bytes()
    plan = json.loads(raw)
    if plan['format']!=FORMAT or type(index) is not int or not 0<=index<len(plan['cases']):
        raise ValueError('Unknown demo plan or room')
    receipt = json.loads((root/f'room-{index:05d}.json').read_bytes())
    path = root/f'room-{index:05d}.npz'
    if path.stat().st_size > 40<<20:
        raise ValueError('Demonstration archive exceeds bounds')
    blob = path.read_bytes()
    if (receipt['case'] != plan['cases'][index] or receipt['plan_sha256'] != sha256(raw).hexdigest()
            or receipt['trajectory_sha256']!=sha256(blob).hexdigest()
            or receipt['card_schema_sha256']!=plan['card_schema_sha256']):
        raise ValueError('Demonstration receipt differs from its frozen plan or trajectory')
    with ZipFile(BytesIO(blob)) as z:
        if len(z.infolist())!=12 or sum(s.file_size for s in z.infolist()) > 40<<20:
            raise ValueError('Invalid demonstration dimensions')
    with np.load(BytesIO(blob),allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    _check(data)
    if receipt['counts']!=_counts(data):
        raise ValueError('Demonstration label counts changed')
    return receipt,data


def _record(task, observer_type=DrivingObserver, check=_check, counts=_counts):
    from .bot_elo_matches import PolicySpec,run_game
    from .neural_tank_rooms import garage
    game,archive,out,index,case,plan_sha,card_sha=task
    cards=garage(game)
    if cards.sha256!=card_sha:
        raise ValueError('Native garage schema changed')
    observer=None
    def start(director,entries):
        nonlocal observer
        if len(entries)!=14 or any(e['tier']!=10 for e in entries):
            raise ValueError('Expected 14 fully equipped Tier X game seats')
        observer=observer_type(director,case['side'],cards)
    room=run_game(game,case['map'],case['seed'],case['lineup'],case['side'],
                  load_teacher(archive),PolicySpec('stock'),on_start=start)
    rows=observer.arrays()
    check(rows)
    n=room['native']
    if n['physics']!='native' or not n['native_ground_steps']:
        raise RuntimeError('Expected real native driving')
    buf=BytesIO()
    np.savez_compressed(buf,**rows)
    raw=buf.getvalue()
    atomic_write(out/f'room-{index:05d}.npz',raw)
    receipt=dict(case=case,plan_sha256=plan_sha,trajectory_sha256=sha256(raw).hexdigest(),
                 entry_sha256=room['entry_sha256'],card_schema_sha256=card_sha,winner=room['winner'],
                 outcome='draw' if not room['winner'] else 'win' if room['winner']==case['side'] else 'loss',
                 ticks=n['ticks'],native_steps=n['native_ground_steps'],duration_seconds=n['seconds'],
                 finish=n['finish_reason'],team_scores=n['teams'],counts=counts(rows))
    _save(out/f'room-{index:05d}.json',receipt)
    return receipt


def collect(game,archive,output,train,validation,test,*,seed=2026120107,workers=2,controls=False,interval=False):
    from .bot_stream_battles import _isolated_map
    from .map_catalog import load_map_spec
    from .neural_evaluation import _engine
    from .neural_tank_rooms import garage
    from .neural_training import _worker_environment
    from .resource_source import resolve_resource_root
    if controls:
        from . import neural_tank_control_demos as control_demos
        read = control_demos.load_room
        record = control_demos.record_interval if interval else control_demos.record
    elif interval:
        raise ValueError('Interval buttons require the native control demonstration schema')
    else:
        read, record = load_room, _record
    game=Path(resolve_resource_root(game)).resolve()
    archive=Path(archive).resolve()
    out=Path(output).resolve()
    cases=_schedule(train,validation,test,seed)
    if (type(workers) is not int or not 1<=workers<=64 or out.is_relative_to(game)
            or out.is_relative_to(archive)):
        raise ValueError('Choose separate output and a positive bounded worker count')
    load_teacher(archive)
    geometry={k:sha256(load_map_spec(game,k).geometry_path.read_bytes()).hexdigest()
              for k in (*train,*validation,*test)}
    if len(set(geometry.values()))!=len(geometry):
        raise ValueError('Use different physical map geometries across the opening groups')
    out.mkdir(parents=True,exist_ok=True)
    with _worker_environment(),_run_lock(out):
        from .neural_evaluation import _source_names
        sources=set(_source_names()) | {Path(__file__).name,'neural_tank_room_view.py','neural_tank_replays.py'}
        if controls:
            sources.update(control_demos.SOURCES)
        engine=_engine(sorted(sources))
        card_sha=garage(game).sha256
        plan=dict(format=FORMAT,cases=cases,geometry_sha256=geometry,card_schema_sha256=card_sha,
                  teacher='win-seeking',opponent='stock',position_sha256=POSITION,capture_routes_sha256=ROUTES,
                  native_hz=60,observation_hz=10,axes=AXES,classes=ACTION_CLASSES,
                  unsupported_labels=['camera_x','camera_y','target','goal','zoom','fire','ammo','supply'],
                  public_input='TankRoomView immediately after ordinary perception; direct drive/turn keys consumed at the same native tick',
                  engine=engine)
        if controls:
            plan.update(control_demos.PROTOCOL)
            if interval:
                plan.update(control_demos.INTERVAL_PROTOCOL)
        plan=json.loads(json.dumps(plan))
        path=out/'plan.json'
        if path.exists():
            if json.loads(path.read_bytes())!=plan:
                raise ValueError('Demonstration sources or schedule changed; use a new directory')
        else:
            if any(p.name!='.elo-series.lock' for p in out.iterdir()):
                raise ValueError('Expected empty output for new plan')
            _save(path,plan)
        pin=sha256(path.read_bytes()).hexdigest()
        tasks=[];results={}
        for i,case in enumerate(cases):
            if (out/f'room-{i:05d}.json').exists():
                results[i],_=read(out,i)
            else:
                tasks.append((game,archive,out,i,case,pin,card_sha))
        def done(j,r):
            results[tasks[j][3]]=r
            print(f"Finished {len(results)}/{len(cases)} native demonstrations",flush=True)
        if workers==1:
            for j,task in enumerate(tasks):
                done(j,record(task))
        elif tasks:
            _isolated_map(record,tasks,min(len(tasks),workers),on_result=done)
        summary={}
        for split in ('train','validation','test'):
            rows=[r for r in results.values() if r['case']['split']==split]
            summary[split]=dict(rooms=len(rows),outcomes=dict(Counter(r['outcome'] for r in rows)),
                                frames=sum(r['counts']['frames'] for r in rows),
                                labels=sum(r['counts']['labels'] for r in rows))
        _save(out/'summary.json',dict(plan_sha256=pin,groups=summary))
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('game','baselines-from','output'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('training','validation','test'):
        p.add_argument('--'+k+'-maps',nargs='+',required=True)
    p.add_argument('--seed',type=int,default=2026120107)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args(argv)
    print(json.dumps(collect(a.game,a.baselines_from,a.output,a.training_maps,a.validation_maps,a.test_maps,
                             seed=a.seed,workers=a.workers),indent=2))


if __name__=='__main__':
    main()
