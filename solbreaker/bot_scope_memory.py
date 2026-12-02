"""Test short-lived personal feedback in ordinary local Blitz games."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from .bot_elo_series import _run_lock, _save
from .bot_scope_cells import observed_region


def turn(a, b):
    return abs(math.remainder(a-b, 2*math.pi))


@dataclass(frozen=True)
class Appearance:
    distance: float
    facing: float
    turret: float
    tilt: float
    roll: float

    def similar(self, other):
        return (abs(self.distance-other.distance) <= max(10.,self.distance*.25) and
                turn(self.facing,other.facing) <= math.radians(30) and
                turn(self.turret,other.turret) <= math.radians(30) and
                turn(self.tilt,other.tilt) <= math.radians(12) and
                turn(self.roll,other.roll) <= math.radians(12))


@dataclass
class Encounter:
    identity: tuple
    appearance: Appearance
    history: list = field(default_factory=list)

    def prior(self, now):
        self.history[:] = [row for row in self.history if now-row[0] <= 20.]
        return tuple(row for row in self.history if row[0] < now)


def baseline(counts, shell_item, group):
    part = group.rsplit(':', 1)[1]
    item = counts.get(f'item:{shell_item}:{part}', (0,0))
    yes, n = item if item[1] >= 12 else counts.get(group, (0,0))
    return (yes+1)/(n+2)


def forecasts(history, group, cell, parent):
    prior = [row for row in history if row[1] == group]
    nearby = [row for row in prior if row[2] == cell]
    def updated(rows):
        return (2*parent+sum(row[3] for row in rows))/(2+len(rows))
    return updated(nearby), updated(prior), len(nearby), len(prior)


class PersonalObserver:
    def __init__(self, counts):
        self.counts = counts
        self.sessions = {}
        self.rows = []
        self.events = Counter()

    def session(self, arena, actor):
        ai = arena.training_bots[actor]
        bot = arena.vehicles[actor]
        entity = ai.target_id
        if entity not in ai.visible or entity not in ai.known or not bot.alive:
            self.sessions.pop(actor, None)
            return None
        target = arena.vehicles.get(entity)
        if target is None or not target.alive or target.team == bot.team:
            self.sessions.pop(actor, None)
            return None
        # These pose fields drive the model drawn for a personally seen vehicle.
        # Identity is local to this live seat and is never serialized.
        a = bot.pose.position
        b = ai.known[entity][0]
        angle = math.atan2(a[0]-b[0], a[2]-b[2])
        appearance = Appearance(math.dist(a,b), target.pose.yaw-angle, target.gun.yaw,
                                target.pose.pitch,target.pose.roll)
        identity = (entity,bot.generation,target.generation,bot.shell_id)
        previous = self.sessions.get(actor)
        if previous is None or previous.identity != identity or not previous.appearance.similar(appearance):
            previous = self.sessions[actor] = Encounter(identity,appearance)
        return previous

    def install(self, director, _entries):
        arena = director.arena
        perceive, decide, emit = director._perceive, director._decide, arena.emit
        pending = {}

        def camera(due, now):
            result = perceive(due,now)
            for actor in due:
                if actor in self.sessions:
                    self.session(arena,actor)
            return result

        def selected(bot, ai, now):
            result = decide(bot,ai,now)
            if bot.entity_id in self.sessions:
                self.session(arena,bot.entity_id)
            return result

        def event(kind, actor=0, target=0, **data):
            result = emit(kind,actor,target,**data)
            now = arena.step_count*arena.STEP
            if kind == 'shot' and actor in arena.training_bots:
                self.events['shots'] += 1
                session = self.session(arena,actor)
                if session is None:
                    return result
                shot_id = data['shot']
                projectile = arena.projectiles[shot_id]
                before_trigger = session.prior(now)

                def first_contact(entity, hit):
                    if entity != session.identity[0] or self.session(arena,actor) is not session:
                        return
                    key = observed_region(arena,actor,entity,projectile.shell,hit)
                    if key:
                        group, cell = key
                        parent = baseline(self.counts,projectile.shell.compact_id,group)
                        values = forecasts(before_trigger,group,cell,parent)
                        pending[shot_id] = session,group,cell,parent,values

                projectile.first_contact_observer = first_contact
            elif kind == 'impact':
                received = pending.pop(data['shot'],None)
                if received is not None:
                    session, group, cell, parent, values = received
                    if (target == session.identity[0] and target in arena.training_bots[actor].visible
                            and self.sessions.get(actor) is session):
                        label = int(data['applied_damage'] > 0)
                        self.rows.append([arena.step_count,group,cell,parent,*values,label])
                        session.history.append((now,group,cell,label))
            elif kind == 'shot_end':
                pending.pop(data['shot'],None)
            return result

        director._perceive, director._decide, arena.emit = camera, selected, event


def collect(game, case, counts):
    from .neural_tank_rooms import play
    observer = PersonalObserver(counts)
    result = play((game,case,'stock',None), on_start=observer.install)
    if result['physics'] != 'native' or result['native_steps'] < 1:
        raise RuntimeError('Missing native game')
    return dict(case=case, events=dict(observer.events), rows=observer.rows,
                entry_sha256=result['entry_sha256'], native_steps=result['native_steps'])


def summarize_block(totals, samples):
    total = totals.sum(axis=0)
    if not total[0]:
        return None
    estimates = total[1:]/total[0]
    sampled = totals[samples].sum(axis=1)
    valid = sampled[:,0] > 0
    intervals = ([list(map(float,np.quantile(sampled[valid,i]/sampled[valid,0],[.025,.975])))
                  for i in (1,2)] if valid.mean() >= .95 else [None,None])
    return dict(contacts=int(total[0]), versus_frozen=float(estimates[0]),
                versus_personal_component=float(estimates[1]), versus_frozen_ci95=intervals[0],
                versus_personal_component_ci95=intervals[1])


def assess(records):
    def aggregate(rows):
        totals = np.zeros(3)
        for _, _, _, baseline_score, memory, component, _, _, label in rows:
            loss = (memory-label)**2
            totals += [1,(baseline_score-label)**2-loss,(component-label)**2-loss]
        return totals

    repeated = [[row for row in record['rows'] if row[6] > 0] for record in records]
    game = np.stack([aggregate(rows) for rows in repeated])
    all_rows = np.stack([aggregate(record['rows']) for record in records])
    maps = sorted({record['case']['map'] for record in records})
    game_maps = [record['case']['map'] for record in records]
    pairs = np.stack([sum(t for t, m in zip(game,game_maps) if m==name) for name in maps])
    rng = np.random.default_rng(6182935)
    games = rng.integers(len(records),size=(10000,len(records)))
    blocks = rng.integers(len(maps),size=(10000,len(maps)))
    by_game = summarize_block(game,games)
    by_map_pair = summarize_block(pairs,blocks)
    supported = bool(by_map_pair and by_game and all(results[key] and results[key][0] > 0
        for results in (by_map_pair,by_game) for key in ('versus_frozen_ci95','versus_personal_component_ci95')))
    visited = [row for rows in repeated for row in rows]
    score_names = ('frozen_component', 'personal_region', 'personal_component')
    brier = {name: sum((row[i]-row[-1])**2 for row in visited)/len(visited)
             for i, name in enumerate(score_names, start=3)} if visited else None
    return dict(shots=sum(r['events']['shots'] for r in records), eligible=sum(len(r['rows']) for r in records),
        repeated=sum(map(len,repeated)), games_with_repeat=sum(bool(rows) for rows in repeated),
        repeated_brier=brier, repeats_with_other_region_history=sum(row[7]>row[6] for row in visited),
        all_eligible_gain=summarize_block(all_rows,games), repeated_gain_by_game=by_game,
        repeated_gain_by_map_pair=by_map_pair, accepted=supported,
        by_game=[dict(case=record['case'],eligible=len(record['rows']),repeated=len(rows),
                 damaging_repeats=sum(row[-1] for row in rows)) for record,rows in zip(records,repeated)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path,help='Original frozen component feedback directory')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--case-index',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    source=json.loads((args.source/'feedback-plan.json').read_bytes())
    evidence=(args.source/'evidence.json').read_bytes()
    data=json.loads(evidence)
    if not (source['game_version_sha256'] == data['game_version_sha256'] ==
            sha256((Path(source['game'])/'Data/version.txt.dvpl').read_bytes()).hexdigest()):
        parser.error('Game version differs from original evidence')
    maps=('fort','rudniki','canyon','desert_train')
    cases=[dict(map=maps[i//2],lineup=(i//2)%2,side=1+i%2,seed=88943170+i) for i in range(8)]
    if {c['seed'] for c in source['cases']} & {c['seed'] for c in cases}:
        parser.error('Fresh game seeds overlap the frozen evidence')
    games=args.output/'games'
    if args.case_index is not None:
        case=cases[args.case_index]
        _save(games/f'{args.case_index:02}.json',collect(source['game'],case,data['counts']))
        return
    games.mkdir(parents=True,exist_ok=True)
    with _run_lock(args.output):
        plan=dict(evidence_sha256=sha256(evidence).hexdigest(),cases=cases,
                  memory='past 20 game seconds, same shell, current continuously visible selected opponent and life',
                  reset='change of facing or turret >30 degrees, pitch/roll >12 degrees, range change >max(10,25%)',
                  predictor='same part and one of six fixed anonymous UI regions, two frozen-baseline pseudo-visits',
                  promotion='positive 95% lower bounds for paired Brier gain over frozen item/component and over part-only personal memory on previously visited cells; report all-contact coverage')
        file=args.output/'plan.json'
        if file.exists() and json.loads(file.read_bytes()) != plan:
            parser.error('Output has another plan')
        _save(file,plan)
        prefix=[sys.executable,'-m','solbreaker.bot_scope_memory','--source',str(args.source),'--output',str(args.output),'--case-index']
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(subprocess.run,[*prefix,str(i)],check=True) for i in range(8) if not (games/f'{i:02}.json').exists()]
            for job in jobs:
                job.result()
        records=[json.loads((games/f'{i:02}.json').read_bytes()) for i in range(8)]
        if [r['case'] for r in records] != cases:
            raise ValueError('Unexpected case receipt')
        report=assess(records)
        _save(args.output/'heldout.json',report)
        print(json.dumps(report))


if __name__ == '__main__':
    main()
