"""Compare frozen Blitz combat policies on matched native 7v7 Encounter openings."""
import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import numpy as np

from .bot_elo_series import _run_lock, _save
from .bot_stream_battles import _isolated_map
from .connection import atomic_write
from .neural_evaluation import _asset_paths, _assets_digest, _digest, _engine
from .neural_training import _worker_environment
from .resource_source import resolve_resource_root


FORMAT = 'solbreaker-blitz-combat-evaluation-v1'
EVAL_SEEDS = (500_000_000, 900_000_000)
COUNTERS = ('damage', 'shots', 'hits', 'kills')
METRICS = ('wins', 'draws', 'losses', 'elimination_wins', 'capture_wins', *COUNTERS,
           'base_occupied_seconds', 'late_damage')
LATE_COUNTS = ('multiple_rows', 'multiple_select', 'multiple_wait', 'multiple_unknown')
PRIORITY_COUNTS = ('distinct_health_rows', 'lowest_visible_chosen', 'higher_visible_chosen',
                   'wait', 'unknown')
ARM_SOURCES = ('neural_blitz_combat_room.py', 'neural_blitz_combat_ppo.py', 'neural_blitz_combat_eval.py')


def plan(maps, seed, lineups=2):
    maps = tuple(maps)
    if (not maps or len(set(maps)) != len(maps) or
            any(not isinstance(m, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', m) for m in maps)
            or type(seed) is not int or not 0 <= seed < 2**63 or type(lineups) is not int or lineups not in (1, 2)):
        raise ValueError('Supply unique map keys, a nonnegative seed, and one or two lineups')
    cases = []
    used = set()
    for m in maps:
        tag = sha256(f'{FORMAT}/{seed}/{m}'.encode()).digest()
        room_seed = EVAL_SEEDS[0] + int.from_bytes(tag[:8], 'big') % (EVAL_SEEDS[1]-EVAL_SEEDS[0])
        if room_seed in used:
            raise ValueError('Opening seed collision; choose a different evaluation seed')
        used.add(room_seed)
        for lineup in range(lineups):
            for side in (1, 2):
                cases.append(dict(map=m, seed=room_seed, lineup=lineup, candidate_side=side))
    return cases


def check_entry(entries, digest):
    if not isinstance(entries, list) or len(entries) != 14 or _digest(entries) != digest:
        raise ValueError('Actual native entry fingerprint is invalid')
    kits = {(r['team'], r['slot']): {k: v for k, v in r.items() if k not in ('team','position','yaw')}
            for r in entries}
    if (set(kits) != {(team,i) for team in (1,2) for i in range(7)}
            or any(kits[1,i] != kits[2,i] or kits[1,i].get('tier') != 10 for i in range(7))):
        raise ValueError('Native teams must have the same verified Tier X build at each slot')


def _sources():
    root = Path(__file__).resolve().parent
    return {name: sha256((root/name).read_bytes()).hexdigest() for name in ARM_SOURCES}


def _late_damage(trajectory, expected):
    stamps = np.asarray(trajectory['timestamps'])
    damage = np.asarray(trajectory['credited_damage'])
    if (damage.ndim != 1 or not len(damage) or stamps.shape != damage.shape
            or not np.isfinite(stamps).all() or not np.isfinite(damage).all()
            or stamps[0] != 0 or not np.all(np.diff(stamps)>0) or np.any(damage<0)
            or not np.array_equal(damage, np.floor(damage)) or damage.sum() != expected):
        raise ValueError('Native interval damage and final team score do not reconcile')
    return int(damage[stamps>=300.].sum())


def _late_choices(trajectory, stock):
    """Describe selected public HUD slots only where alternatives differ in displayed health."""
    from .neural_blitz_combat_room import EGO_FIELDS, SLOT_FIELDS

    obs = np.asarray(trajectory['obs'])
    hp_column = SLOT_FIELDS.index('visible_health_fraction')
    health = obs[:,:,len(EGO_FIELDS)+hp_column::len(SLOT_FIELDS)]
    visible = np.asarray(trajectory['mask'])[:,:,1:]
    labels = np.asarray(trajectory['teacher_actions' if stock else 'actions'])
    multi = ((np.asarray(trajectory['timestamps'])[:,None] >= 300) & trajectory['alive']
             & (visible.sum(axis=2) >= 2))
    low = np.where(visible,health,np.inf).min(axis=2)
    high = np.where(visible,health,-np.inf).max(axis=2)
    usable = multi & (high>low)
    chosen = usable & (labels>0)
    ti,seat = np.nonzero(chosen)
    idx = labels[ti,seat]-1
    if np.any(idx >= visible.shape[2]) or not visible[ti,seat,idx].all():
        raise ValueError('Late selection falls outside the personally visible action menu')
    lowest = int((health[ti,seat,idx]==low[ti,seat]).sum())
    return dict(distinct_health_rows=int(usable.sum()), lowest_visible_chosen=lowest,
                higher_visible_chosen=int(chosen.sum())-lowest, wait=int((usable & (labels==0)).sum()),
                unknown=int((usable & (labels<0)).sum()))


def _play(task, *, game, assets, pin, sources):
    from .neural_blitz_combat_ppo import CombatPolicy
    from .neural_blitz_combat_room import collect_game
    arm, case = task
    if _sources() != sources:
        raise ValueError('Evaluation source changed during the run')
    model_sha = None
    if arm in assets:
        path, model_sha = assets[arm]
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != model_sha:
            raise ValueError('Frozen evaluation checkpoint changed')
        policy = CombatPolicy.from_bytes(raw, device='cpu')
    else:
        policy = 'uniform' if arm == 'uniform' else None
    receipt, trajectory = collect_game(game, case['map'], case['seed'], case['lineup'],
                                      case['candidate_side'], policy, sample_seed=case['seed'],
                                      deterministic=arm != 'uniform', opponent_policy=None)
    if (any(receipt[k] != v for k,v in case.items()) or receipt['native']['physics'] != 'native'
            or receipt['teams'] != receipt['native']['teams']):
        raise ValueError('Native receipt does not belong to its opening')
    check_entry(receipt['entry'], receipt['entry_sha256'])
    native = receipt['native']
    side = str(case['candidate_side'])
    row = dict(arm=arm, case=case, policy_sha256=model_sha, protocol_sha256=pin,
               entry_sha256=receipt['entry_sha256'], winner=receipt['winner'],
               score=receipt['candidate_score'], finish=native['finish_reason'], ticks=native['ticks'],
               native_steps=native['native_ground_steps'], seconds=native['seconds'], teams=receipt['teams'],
               combat_activity=receipt['combat_activity'],
               late_priority=_late_choices(trajectory, arm=='stock'),
               late_damage=_late_damage(trajectory, receipt['teams'][side]['damage']))
    return dict(row, receipt_sha256=_digest(row))


def _validate(row, arm, case, model, pin):
    if (not isinstance(row,dict) or row.get('receipt_sha256') != _digest({k:v for k,v in row.items() if k!='receipt_sha256'})
            or row.get('arm') != arm or row.get('case') != case or row.get('policy_sha256') != model
            or row.get('protocol_sha256') != pin or not re.fullmatch(r'[a-f0-9]{64}',str(row.get('entry_sha256')))):
        raise ValueError('Evaluation receipt failed its checkpoint, case or integrity check')
    winner = row['winner']
    if (type(winner) is not int or winner not in (0,1,2)
            or row['score'] != (.5 if winner == 0 else float(winner == case['candidate_side']))
            or row['finish'] not in ('elimination','capture','timeout')
            or winner == 0 and row['finish'] != 'timeout'
            or any(type(row[k]) is not int or row[k]<=0 for k in ('ticks','native_steps'))
            or not 0 < row['seconds'] <= 421 or set(row['teams']) != {'1','2'}):
        raise ValueError('Inconsistent native outcome or clock')
    for team in row['teams'].values():
        if (any(type(team.get(k)) is not int or team[k]<0 for k in COUNTERS)
                or any(not isinstance(team.get(k), (int,float)) or not math.isfinite(team[k]) or team[k]<0
                       for k in ('base_peak','base_occupied_seconds'))):
            raise ValueError('Missing native team score counters')
    side = str(case['candidate_side'])
    late = row['combat_activity'][side]['late']
    priority = row['late_priority']
    if (any(type(late.get(k)) is not int or late[k] < 0 for k in LATE_COUNTS)
            or late['multiple_rows'] != sum(late[k] for k in LATE_COUNTS[1:])
            or any(type(priority.get(k)) is not int or priority[k]<0 for k in PRIORITY_COUNTS)
            or not sum(priority[k] for k in PRIORITY_COUNTS[1:]) == priority['distinct_health_rows'] <= late['multiple_rows']
            or type(row['late_damage']) is not int or not 0 <= row['late_damage'] <= row['teams'][side]['damage']):
        raise ValueError('Invalid late-game opportunity counters')


def _metrics(row):
    side = str(row['case']['candidate_side'])
    team = row['teams'][side]
    return dict(wins=int(row['score']==1), draws=int(row['score']==.5), losses=int(row['score']==0),
                elimination_wins=int(row['score']==1 and row['finish']=='elimination'),
                capture_wins=int(row['score']==1 and row['finish']=='capture'),
                late_damage=row['late_damage'],
                **{k:team[k] for k in (*COUNTERS,'base_occupied_seconds')})


def summarize(rows, cases, arms):
    """Every schedule entry appears once per arm, with the exact same native starts."""
    positions = {(a,_digest(c)) for c in cases for a in arms}
    by_case = {}
    by_opening = {}
    for row in rows:
        arm, case = row['arm'], row['case']
        key = arm, _digest(case)
        if key not in positions or key in by_case:
            raise ValueError('Duplicate or unknown arm/opening')
        by_case[key] = row
        opening = case['map'],case['seed'],case['lineup']
        if by_opening.setdefault(opening, row['entry_sha256']) != row['entry_sha256']:
            raise ValueError('Compared arms or spawns entered with different vehicles, equipment or map pads')
    if len(by_case) != len(positions):
        raise ValueError('Evaluation is incomplete')
    summary = {}
    for arm in arms:
        group = [by_case[arm,_digest(c)] for c in cases]
        totals = Counter()
        late = Counter()
        priority = Counter()
        for row in group:
            totals.update(_metrics(row))
            counts = row['combat_activity'][str(row['case']['candidate_side'])]['late']
            late.update({k:counts[k] for k in LATE_COUNTS})
            priority.update(row['late_priority'])
        summary[arm] = dict(games=len(group), **{k:totals[k] for k in METRICS},
                            points=totals['wins']+.5*totals['draws'],
                            hit_fraction=totals['hits']/totals['shots'] if totals['shots'] else None,
                            team_damage_per_game=totals['damage']/len(group),
                            finish_reasons=dict(Counter(row['finish'] for row in group)),
                            games_reaching_300s=sum(r['seconds'] >= 300 for r in group),
                            late_multiple_choice=dict(late), late_visible_health_choices=dict(priority))
    paired = {}
    for base in (arm for arm in arms if arm != 'after'):
        deltas = {}
        transitions = Counter()
        names = {0:'L',.5:'D',1:'W'}
        for c in cases:
            key = _digest(c)
            post, prior = by_case['after',key], by_case[base,key]
            a,b = _metrics(post),_metrics(prior)
            block = deltas.setdefault(c['map'],Counter())
            for k in METRICS:
                block[k] += a[k]-b[k]
            transitions[f"{names[prior['score']]}_to_{names[post['score']]}"] += 1
        paired[base] = dict(outcome_transitions=dict(transitions), after_minus_comparator_by_map=deltas)
    return dict(arms=summary, paired=paired, unique_openings=len(by_opening),
                wn8=None, wn8_reason='No version-pinned Blitz expected-stat table and first-spot scorecard.',
                interpretation='Native elimination wins per scheduled game and damage supplement full W/D/L. '
                               'A legitimate capture victory stays a win. Objective occupancy is descriptive. '
                               'Late damage covers ordinary native intervals starting at 300 seconds or later; '
                               'earlier finishes contribute zero. Late choices require two current visible alternatives. '
                               'The health ordering counts only menus with different visible health fractions. '
                               'Stock uses its first eligible submission during the interval, other arms their nomination. '
                               'Unknown stock choices are counted. Choices alone cannot establish optimality.')


def evaluate(game, before, after, output, *, maps, seed, lineups=2, workers=1, scratch=None, middle=None):
    from .neural_blitz_combat_ppo import CombatPolicy
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('Expected 1 to 64 local CPU workers')
    cases = plan(maps, seed, lineups)
    game, output = resolve_resource_root(game).resolve(), Path(output).resolve()
    refs = dict(before=Path(before).resolve(), after=Path(after).resolve())
    if middle is not None:
        refs['middle'] = Path(middle).resolve()
    if scratch is not None:
        refs['scratch'] = Path(scratch).resolve()
    if output.is_relative_to(game) or any(p.is_relative_to(output) for p in refs.values()):
        raise ValueError('Choose an evaluation output separate from inputs')
    output.mkdir(exist_ok=True, parents=True)
    arms = ['stock','uniform',*refs]
    with _worker_environment(), _run_lock(output):
        manifest = output/'plan.json'
        if not manifest.exists() and any(p.name!='.elo-series.lock' for p in output.iterdir()):
            raise ValueError('Use a new evaluation directory')
        inputs = {}
        for key,path in refs.items():
            data = path.read_bytes()
            CombatPolicy.from_bytes(data,device='cpu')
            digest = sha256(data).hexdigest()
            inputs[key] = digest,data
        sources = _sources()
        asset_names = [p.relative_to(game).as_posix() for p in _asset_paths(game,cases)]
        protocol = dict(format=FORMAT,seed=seed,seed_domain=list(EVAL_SEEDS),cases=cases,
                        models={k:v[0] for k,v in inputs.items()}, arms=arms, opponent='stock',
                        greedy_neural=True, sources=sources, engine=_engine(),
                        game_assets_sha256=_assets_digest(game,asset_names))
        pin = _digest(protocol)
        if manifest.exists() and json.loads(manifest.read_bytes()) != protocol:
            raise ValueError('Saved evaluation belongs to a different model, simulator, or case plan')
        _save(manifest,protocol)
        assets = {}
        for k,(digest,data) in inputs.items():
            dest = output/f'{digest}.npz'
            if not dest.exists():
                atomic_write(dest,data)
            if sha256(dest.read_bytes()).hexdigest()!=digest:
                raise ValueError('Corrupt frozen policy in evaluation directory')
            assets[k] = str(dest),digest
        play = partial(_play,game=game,assets=assets,pin=pin,sources=sources)
        tasks = [(arm,case) for case in cases for arm in arms]
        rows = [None]*len(tasks)
        missing = []
        starts = {}
        def record(i,row):
            arm,case = tasks[i]
            _validate(row,arm,case,protocol['models'].get(arm),pin)
            opening = case['map'],case['seed'],case['lineup']
            if starts.setdefault(opening,row['entry_sha256']) != row['entry_sha256']:
                raise ValueError('Starting equipment or map pads changed within a matched comparison')
            rows[i] = row
        for i in range(len(tasks)):
            p=output/f'room-{i:04}.json'
            if p.is_file():
                record(i,json.loads(p.read_bytes()))
            else:
                missing.append(i)
        def complete(slot,row):
            i=missing[slot]
            record(i,row)
            _save(output/f'room-{i:04}.json',row)
            print(f'Completed {i+1}/{len(tasks)}: {tasks[i][0]} {tasks[i][1]["map"]}', flush=True)
        if workers==1:
            for slot, i in enumerate(missing):
                complete(slot, play(tasks[i]))
        elif missing:
            _isolated_map(play,[tasks[i] for i in missing],min(workers,len(missing)),on_result=complete)
        result = dict(protocol_sha256=pin,**summarize(rows,cases,arms))
        _save(output/'results.json',result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('game','before','after','output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--scratch',type=Path)
    parser.add_argument('--middle',type=Path,help='Optional halfway checkpoint from the same training run')
    parser.add_argument('--maps',nargs='+',required=True)
    parser.add_argument('--seed',type=int,required=True,help='Tag for the independent 500M..899,999,999 evaluation range')
    parser.add_argument('--lineups',type=int,choices=(1,2),default=2)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args(argv)
    print(json.dumps(evaluate(**vars(args))['arms'],indent=2))


if __name__ == '__main__':
    main()
