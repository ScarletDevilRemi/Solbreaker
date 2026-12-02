"""Paired stationary target practice in a native local room using the frozen game display."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .bot_elo_series import _run_lock, _save, _source
from .bot_scope_cells import CellScope
from .bot_scope_view import ScopeEvidence, group_key, scope_view
from .neural_tank_board_teacher import clear_patch
from .neural_tank_rooms import digest, play


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class RecordedGrades:
    """Only the anonymous grade and its first visible displayed point enter selection."""
    def grade(self, shell, hit):
        result = super().grade(shell, hit)
        self.samples.append((result, tuple(float(x) for x in hit.point), group_key(shell, hit)))
        return result

    def panel(self, arena, bot, ai, target, now):
        self.samples = []
        arena.bot_scope_evidence = self
        if isinstance(self, CellScope):
            view = self.view(arena, bot, ai, target, now)
        else:
            view = scope_view(arena, bot, ai, target, now)
        if view is None:
            return (), {}
        samples = iter(self.samples)
        cells = {}
        for row, values in enumerate(view.panel):
            for col, char in enumerate(values):
                if char == '.':
                    continue
                label, point, group = next(samples)
                if {True:'C', False:'X', None:'?'}[label] != char:
                    raise RuntimeError('Game displayed cell disagrees with recorded grade')
                cells[row, col] = (char, point, group)
        if next(samples, None) is not None:
            raise RuntimeError('Unmatched cell sample in game scope')
        return view.panel, cells


class Coarse(RecordedGrades, ScopeEvidence):
    pass


class Fine(RecordedGrades, CellScope):
    pass


def choices(panel, cells, within_group, incumbent):
    if not cells:
        return None
    groups = sorted({d[2] for d in cells.values() if d[2] is not None}) if within_group else [None]
    pairs = []
    for group in groups:
        options = {}
        for key, char in [('favorable','C'), ('lower','X')]:
            board = tuple(''.join('C' if (r,c) in cells and cells[r,c][0] == char and
                          (group is None or cells[r,c][2] == group) else '.' for c in range(len(row)))
                          for r, row in enumerate(panel))
            patch = clear_patch(board)
            if patch is not None:
                rc = tuple(patch.center)
                options[key] = dict(cell=rc, point=cells[rc][1], area=patch.area)
        if len(options) == 2:
            pairs.append((min(a['area'] for a in options.values()), group or '', options))
        elif not within_group and 'favorable' in options and incumbent is not None:
            options['incumbent'] = dict(cell=None, point=incumbent, area=None)
            return dict(panel=panel, points=options)
    if not pairs:
        return None
    _, _, options = sorted(pairs, key=lambda p:(-p[0],p[1]))[0]
    return dict(panel=panel, points=options)


class Completed(Exception):
    def __init__(self, record):
        self.record = record


class Practice:
    """Only hold, ordinary NPC aim and an ordinary NPC trigger are applied to the room."""
    def __init__(self, coarse, fine, task, scene):
        self.coarse, self.fine = coarse, fine
        self.task, self.expected = task, scene
        self.selected = self.issued = self.projectile = None
        self.receipt = (dict(condition=task[0], arm=task[1], repeat=task[2], initial_state=None)
                        if task is not None else {})
        self.checked = 0
        self.last_pose = None

    def install(self, director, entries):
        self.arena = arena = director.arena
        self.entries = fingerprint(entries)
        self.original = director.step
        self.director = director
        director.step = self.step
        emit = arena.emit

        def observe(kind, actor=0, target=0, **data):
            result = emit(kind, actor, target, **data)
            if self.issued and actor == self.selected[0]:
                if kind == 'shot' and self.projectile is None:
                    self.projectile = data['shot']
                    self.receipt.update(projectile=self.projectile, shot_tick=arena.step_count,
                        shell=data['shell_id'], origin=data['origin'], velocity=data['velocity'])
                if kind in ('impact','shot_end') and self.projectile == data.get('shot'):
                    damage = data.get('applied_damage', 0) if target == self.selected[1] else 0
                    self.receipt.update(outcome=data['result'].outcome if 'result' in data else kind,
                        on_selected=target == self.selected[1], damage=damage, impact_tick=arena.step_count,
                        actual_impact=data.get('point'))
                    raise Completed(self.receipt)
            return result
        arena.emit = observe

    def failure(self, reason):
        return dict(self.receipt, reason=reason, damage=0, projectile=self.projectile,
                    eligible_scans=self.checked)

    def stop(self, reason):
        raise Completed(self.failure(reason))

    def step(self, now):
        a = self.arena
        tick = a.step_count
        targets = self.original(now)
        if self.selected is None:
            if self.expected and tick != self.expected['hold_tick']:
                return targets
            if tick % 30:
                return targets
            for eid,(side,slot) in sorted(a.spawn_slots.items(), key=lambda row:row[1]):
                ai = a.training_bots[eid]
                tid = ai.target_id
                if side != 1 or tid not in ai.visible or not a.vehicles[eid].alive:
                    continue
                bot, target = a.vehicles[eid], a.vehicles[tid]
                if max(abs(bot.speed), abs(target.speed)) > .5:
                    continue
                self.checked += 1
                panel,_ = self.coarse.panel(a,bot,ai,tid,now)
                if not any('C' in row for row in panel) or not any('X' in row for row in panel):
                    continue
                self.selected = (eid, tid)
                self.hold_tick = tick
                self.incumbent = bot.gun.point
                # Hold is sent to every seat, preserving normal public perception.
                self.director._decide = lambda *args: None
                break
            if self.selected is None:
                if self.expected:
                    raise ValueError('Frozen encounter failed to reproduce')
                return targets
        for tank in a.vehicles.values():
            tank.flags = 0
        bot, target = (a.vehicles[e] for e in self.selected)
        if not bot.alive or not target.alive:
            self.stop('seat inactive before requested trigger')
        age = tick - self.hold_tick
        if age == 600:
            self.last_pose = (bot.pose.position,target.pose.position)
        if age == 660:
            movement = [math.dist(p,v.pose.position) for p,v in zip(self.last_pose,(bot,target))]
            ai = a.training_bots[bot.entity_id]
            panels = {}
            for name, source in [('coarse',self.coarse), ('fine',self.fine)]:
                if source is None:
                    continue
                board,cells = source.panel(a,bot,ai,target.entity_id,now)
                panels[name] = choices(board,cells,name=='fine',self.incumbent)
            snap = dict(hold_tick=self.hold_tick, selection_tick=tick, seats=self.selected,
                entries=self.entries, last_second_motion=movement, panels=panels,
                world_hash=fingerprint([(i,v.pose.position,v.pose.yaw,v.pose.roll,v.pose.pitch,v.health,
                    v.shell_id,v.ammo,v.gun.yaw,v.gun.pitch) for i,v in sorted(a.vehicles.items())]),
                random_hash=fingerprint([a.rng.getstate(),a.dispersion_rng.getstate(),a.module_rng.getstate()]))
            snap=json.loads(json.dumps(snap))
            if self.task is None:
                raise Completed(dict(snap, eligible_scans=self.checked))
            if snap != {k:v for k,v in self.expected.items() if k!='eligible_scans'}:
                raise ValueError('Native world state, marks or random streams differ at selection')
            condition, arm, repeat = self.task
            self.receipt = dict(condition=condition,arm=arm,repeat=repeat,initial_state=snap['world_hash'],
                                selected_tick=tick,cell=snap['panels'][condition]['points'][arm]['cell'])
            if max(movement) > .05:
                self.stop('shooter or target moved over 0.05 game units in stationary verification')
            self.point = tuple(snap['panels'][condition]['points'][arm]['point'])
            bot.gun.set_point(self.point, False)
        if self.task is not None and age == 1260:
            self.last_pose = (bot.pose.position,target.pose.position)
        if self.task is not None and age >= 1320 and not self.issued:
            if age > 1500:
                self.stop('ordinary trigger not ready during three-second window')
            movement=[math.dist(p,v.pose.position) for p,v in zip(self.last_pose,(bot,target))]
            if max(movement) > .05:
                self.stop('shooter or target moved after aim selection')
            if (bot.gun.aim_progress < 1 or bot.gun.point != self.point or bot.reload_at or
                    target.entity_id not in a.training_bots[bot.entity_id].visible):
                return {}
            self.issued = tick
            repeat = self.task[2]
            for stream,rng in [('battle',a.rng),('dispersion',a.dispersion_rng),('modules',a.module_rng)]:
                rng.seed(f'solbreaker-local-target-practice-v1/{stream}/{repeat}')
            self.receipt.update(trigger_tick=tick, aim_progress=bot.gun.aim_progress, hold_motion=movement,
                                trigger_random_hash=fingerprint([a.rng.getstate(),a.dispersion_rng.getstate(),a.module_rng.getstate()]))
        if self.issued is not None and tick-self.issued > 300:
            self.stop('native NPC trigger or impact timed out')
        return {bot.entity_id:target} if self.issued and self.projectile is None else {}


def run_one(plan, coarse_path, fine_path, task=None, scene=None):
    source = json.loads(Path(plan).read_bytes())
    case = source['cases'][0]
    if case != dict(map='fort', seed=1724063411, lineup=0, side=1):
        raise ValueError('This diagnostic pins a single existing opening')
    c = Coarse.from_counts(json.loads(Path(coarse_path).read_bytes())['counts'])
    f = Fine(json.loads(Path(fine_path).read_bytes())['groups']) if fine_path else None
    work = Practice(c,f,task,scene)
    try:
        play((source['game_resources'],case,'teacher',source['teacher']),on_start=work.install)
    except Completed as end:
        return end.record
    return work.failure('ordinary game finished before an eligible stationary scene or trial')


def isolated(task):
    run = subprocess.run([sys.executable,'-m',__spec__.name,'--worker'],input=json.dumps(task),
                         text=True,capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr[-2500:])
    return json.loads(run.stdout)


def paired_damage(first, second):
    """Retain both scheduled attempts; a recorded failure contributes zero."""
    if (first['condition'], first['repeat']) != (second['condition'], second['repeat']):
        raise ValueError('Receipts refer to different planned repetitions')
    if (first['initial_state'] is not None and second['initial_state'] is not None and
            first['initial_state'] != second['initial_state']):
        raise ValueError('Receipts observed different initial states')
    if ('trigger_random_hash' in first and 'trigger_random_hash' in second and
            first['trigger_random_hash'] != second['trigger_random_hash']):
        raise ValueError('Receipts observed different paired randomness')
    for row in (first, second):
        if row['initial_state'] is None and not row.get('reason'):
            raise ValueError('An accepted result must verify its initial state')
        if 'damage' not in row and not row.get('reason'):
            raise ValueError('A completed projectile must report its damage')
    return first.get('damage', 0) - second.get('damage', 0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--coarse', required=True)
    parser.add_argument('--fine')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args=parser.parse_args()
    if args.workers < 1:
        parser.error('Choose a positive worker count')
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    spec=dict(format='solbreaker-local-stationary-practice-v1', pairs=16, sample_ticks=30,
        maximum_approach_speed=.5, hold_ticks_before_selection=660, hold_ticks_before_trigger=1320,
        maximum_motion_in_last_second=.05, plan=digest(args.plan), coarse=digest(args.coarse),
        fine=digest(args.fine) if args.fine else None,source=_source(['bot_scope_practice.py','bot_scope_view.py',
        'bot_scope_cells.py','bot_ai.py','arena.py','ballistics.py','neural_tank_rooms.py']))
    inputs=[args.plan,args.coarse,args.fine]
    with _run_lock(out):
        path=out/'protocol.json'
        if path.exists() and json.loads(path.read_bytes())!=spec:
            raise ValueError('Output belongs to another protocol')
        _save(path,spec)
        start=time.monotonic()
        scene=isolated(inputs)
        _save(out/'scene.json',scene)
        print('Scene',json.dumps(scene),flush=True)
        if 'panels' not in scene or max(scene['last_second_motion'])>.05:
            _save(out/'results.json',dict(pairs_planned=16,pairs_completed=0,scene=scene))
            return
        tasks=[(condition,arm,i) for condition,variant in scene['panels'].items() if variant
               for i in range(spec['pairs']) for arm in variant['points']]
        def collect(task):
            name,arm,i=task
            p=out/f'{name}-{arm}-{i:02d}.json'
            if p.exists():
                return json.loads(p.read_bytes())
            value=isolated(inputs+[task,scene])
            _save(p,value)
            return value
        with ThreadPoolExecutor(args.workers) as executor:
            rows=list(executor.map(collect,tasks))
        totals={}
        for name, v in scene['panels'].items():
            if not v:
                totals[name]=dict(available=False)
                continue
            by_arm={arm: [r for r in rows if r.get('condition')==name and r.get('arm')==arm]
                    for arm in v['points']}
            if any(len(values)!=16 for values in by_arm.values()):
                raise RuntimeError('Missing planned repetitions')
            favorable = by_arm['favorable']
            comparison = by_arm['lower' if 'lower' in by_arm else 'incumbent']
            differences = [paired_damage(x, y) for x, y in zip(favorable, comparison, strict=True)]
            totals[name]=dict(available=True, arms={arm:dict(planned=len(vals),
                  accepted=sum(r.get('projectile') is not None for r in vals),
                  direct_selected=sum(bool(r.get('on_selected')) for r in vals),
                  damaging=sum(r.get('damage',0)>0 for r in vals),
                  hp=sum(r.get('damage',0) for r in vals),
                  results=dict(Counter(r.get('reason',r.get('outcome')) for r in vals)))
                  for arm, vals in by_arm.items()}, paired_hp_difference=differences)
        _save(out/'results.json',dict(summary=totals,seconds=time.monotonic()-start,games_requested=len(rows),
                                     interpretation='Repeated shots at one frozen game encounter.'))
        print(json.dumps(totals),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:
        print(json.dumps(run_one(*json.load(sys.stdin)),allow_nan=False))
    else:
        main()
