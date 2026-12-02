"""Test a frozen Win-seeking bot's local scope intervention on matched Tier X games."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from .bot_elo import GameResult, rate_ladder
from .bot_elo_series import _run_lock, _save, _source
from .neural_tank_rooms import digest, play, summarize


ARMS = ('control', 'aim_only', 'aim_then_wait')
SCORES = {'win': 1., 'draw': .5, 'loss': 0.}


def read(path):
    return json.loads(path.read_bytes())


def checked_evidence(artifact, cases, game_version_sha256):
    if (artifact.get('format') != 'solbreaker-game-surface-evidence-v1' or not artifact.get('counts')
            or not artifact.get('fit_cases')):
        raise ValueError('Expected a frozen surface calibration with counts and fit cases')
    if artifact.get('game_version_sha256') != game_version_sha256:
        raise ValueError('Calibration and evaluation use different game resource versions')
    fitted = {(case['map'], case['seed']) for case in artifact['fit_cases']}
    if any((case['map'], case['seed']) in fitted for case in cases):
        raise ValueError('Calibration overlaps an evaluation map and seed')
    return artifact['counts']


def terminal_event(shot):
    return next((event for event in shot['impacts'] if event['kind'] in ('impact', 'shot_end')), None)


def hits_selection(event, selection):
    return (selection not in (None, 0) and event['kind'] == 'impact'
            and event['hit'] and event['target'] == selection)


class ContactAudit:
    """Read normal decision and event outputs. None of these records feed the bot."""
    def __init__(self, director, team):
        arena = director.arena
        self.events = {}
        self.engagements = 0
        last_chosen = {}
        slots = {eid: slot for eid, (side, slot) in arena.spawn_slots.items() if side == team}
        decide = director._decide
        emit = arena.emit

        def observed_decide(bot, ai, now):
            result = decide(bot, ai, now)
            if bot.entity_id in slots:
                selected = ai.target_id if ai.target_id in ai.visible else None
                if selected not in (None, 0) and selected != last_chosen.get(bot.entity_id):
                    self.engagements += 1
                last_chosen[bot.entity_id] = selected
            return result

        def observed_event(kind, actor=0, target=0, **data):
            result = emit(kind, actor, target, **data)
            if actor not in slots:
                return result
            if kind == 'shot':
                ai = arena.training_bots[actor]
                selected = ai.target_id if ai.target_id in ai.visible else None
                # Evaluation only. Equality identifies the same simulated hull layout
                # and HP at release, independently of the shooter's new aim point.
                layout = [(eid, v.pose.position, v.pose.yaw, v.pose.pitch, v.pose.roll, v.health)
                          for eid, v in sorted(arena.vehicles.items())]
                layout_hash = hashlib.sha256(json.dumps(layout, allow_nan=False).encode()).hexdigest()
                self.events[data['shot']] = dict(
                    id=data['shot'], tick=arena.step_count, entity=actor, slot=slots[actor], selected=selected,
                    shell=data['shell_id'], origin=list(data['origin']), velocity=list(data['velocity']),
                    hull_layout_sha256=layout_hash, impacts=[])
            elif kind in ('impact', 'splash', 'shot_end') and data['shot'] in self.events:
                shot = self.events[data['shot']]
                if actor != shot['entity']:
                    raise RuntimeError('Native impact shooter disagrees with its projectile')
                resolution = data.get('result')
                shot['impacts'].append(dict(
                    kind=kind, target=target, tick=arena.step_count, point=list(data['point']),
                    outcome=resolution.outcome if resolution is not None else None,
                    hit=resolution is not None and resolution.hit is not None,
                    damage=data.get('applied_damage', 0)))
            return result

        director._decide = observed_decide
        arena.emit = observed_event

    def report(self):
        selected = [shot for shot in self.events.values() if shot['selected'] not in (None, 0)]
        damaging = sum(any(i['target'] == shot['selected'] and i['damage'] > 0 for i in shot['impacts'])
                       for shot in selected)
        return dict(visible_engagements=self.engagements, shots_at_visible_selection=len(selected),
                    damaging_shots_on_visible_selection=damaging, shots=list(self.events.values()))


def play_case(game, archive, case, arm, slots, evidence=None):
    policy = audit = None

    def start(director, entries):
        nonlocal policy, audit
        if arm != 'control':
            from .bot_scope_policy import install_scope_policy
            from .bot_scope_view import ScopeEvidence
            director.arena.bot_scope_evidence = ScopeEvidence.from_counts(evidence)
            policy = install_scope_policy(director, case['side'], arm, slots=slots)
        audit = ContactAudit(director, case['side'])

    start_time = time.monotonic()
    row = play((game, case, 'teacher', archive), on_start=start)
    return dict(arm=arm, game=row, contacts=audit.report(), scope=policy.activity() if policy else None,
                elapsed_seconds=time.monotonic() - start_time)


def isolated_game(*task):
    # Each native physics room owns its process. Stdio also works on Macs where
    # the kernel has exhausted the named semaphores required by ProcessPool.
    result = subprocess.run([sys.executable, '-m', 'solbreaker.bot_scope_evaluation', '--worker'],
                            input=json.dumps(task), text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f'Game worker failed ({result.returncode}): {result.stderr[-2400:]}')
    return json.loads(result.stdout)


def load_openings(plan_path, controls):
    plan = read(plan_path)
    reference = read(controls / 'results.json')
    if (plan['format'] != 'solbreaker-shoot-green-fresh-development-v1' or
            reference['plan_sha256'] != digest(plan_path) or plan['opponent'] != 'stock'):
        raise ValueError('Expected the frozen development schedule and its matching control receipts')
    cases = plan['cases']
    key = lambda case: (case['map'], case['seed'], case['lineup'], case['side'])
    unique = {key(case) for case in cases}
    expected = {(m, s, lineup, side) for m, s, _, _ in unique for lineup in (0, 1) for side in (1, 2)}
    if not cases or len(unique) != len(cases) or expected != unique:
        raise ValueError('Every map/seed needs two lineups and both spawn sides')
    refs = [read(controls / f'game-{i:02}.json') for i in range(1, len(cases)+1)]
    for case, ref in zip(cases, refs, strict=True):
        opening = f"{case['map']}-{case['lineup']}"
        if (ref['case'] != case or ref['roster'] != plan['opening_rosters'][opening] or
                ref['model_sha256'] != plan['teacher']['sha256'] or ref['arm'] != 'teacher' or
                ref['entry_sha256'] != reference['entry_sha256_by_opening'][opening]):
            raise ValueError('Archived native scorecard disagrees with the scheduled opening')
    return plan, refs


def validate(row, reference):
    game = row['game']
    if (game['case'] != reference['case'] or game['entry_sha256'] != reference['entry_sha256'] or
            game['model_sha256'] != reference['model_sha256'] or game['roster'] != reference['roster'] or
            game['physics'] != 'native' or game['native_steps'] <= 0):
        raise RuntimeError('Scheduled native game changed the assignment, loadout, or frozen parent')
    if row['arm'] == 'control' and game != reference:
        raise RuntimeError('Current unmodified control no longer reproduces the original scorecard')
    side = str(game['case']['side'])
    if len(row['contacts']['shots']) != game['teams'][side]['shots']:
        raise RuntimeError('Accepted native shot events disagree with the independent team scorecard')
    if row['scope'] is not None:
        scope = row['scope']
        if scope['mode'] != row['arm'] or scope['team'] != game['case']['side']:
            raise RuntimeError('Scope was assigned to the wrong arm or team')
        issued = {shot['id']:shot for shot in row['contacts']['shots']}
        examples = scope['examples']
        if len(examples) != scope['counts'].get('scope_accepted_shots', 0):
            raise RuntimeError('Scope shot count differs from its projectile records')
        for shot_id, event in examples.items():
            shot = issued.get(int(shot_id))
            if (shot is None or shot['selected'] in (0, None) or
                    event['entity'] not in scope['controlled_entities'] or shot['entity'] != event['entity'] or
                    shot['tick'] != event['shot_tick'] or shot['shell'] != event['shell'] or
                    shot['selected'] != event['target']):
                raise RuntimeError('Accepted shot did not match the scope decision on this seat and tick')
            native = terminal_event(shot)
            reported = event['impact']
            if native is None and reported is None:
                continue
            if (native is None or reported is None or
                    any(reported[k] != native[k] for k in ('kind', 'target', 'point', 'outcome')) or
                    reported['applied_damage'] != native['damage'] or
                    reported['selected_target_hit'] != hits_selection(native, shot['selected'])):
                raise RuntimeError('Scope impact disagrees with the native projectile resolution')


def summary(rows, refs):
    result = {}
    rating = []
    for arm in sorted({r['arm'] for r in rows}):
        games = [r for r in rows if r['arm'] == arm]
        matches = [dict(r['game'], arm=arm) for r in games]
        stats = summarize(matches)[arm]
        counts = Counter()
        outcomes = Counter()
        totals = Counter()
        contact_totals = Counter()
        for row in games:
            game = row['game']
            case = game['case']
            ref = refs[row['index'] - 1]
            score_delta = SCORES[game['outcome']] - SCORES[ref['outcome']]
            outcomes['better' if score_delta > 0 else 'worse' if score_delta < 0 else 'same'] += 1
            team = game['teams'][str(case['side'])]
            totals.update({k:team[k] for k in ('shots','hits','damage','kills')})
            if row['scope']:
                counts.update(row['scope']['counts'])
            for key in ('visible_engagements','shots_at_visible_selection','damaging_shots_on_visible_selection'):
                contact_totals[key] += row['contacts'][key]
            rating.append(GameResult(f"{case['map']}/{case['seed']}", arm, 'stock', SCORES[game['outcome']]))
        result[arm] = dict(**stats, totals=dict(totals), scope_counts=dict(counts),
                           compared_with_control=dict(outcomes), contact_counts=dict(contact_totals),
                           damaging_shots_per_visible_engagement=(
                               contact_totals['damaging_shots_on_visible_selection']/contact_totals['visible_engagements']
                               if contact_totals['visible_engagements'] else None))
    return dict(arms=result, rating=rate_ladder(rating),
                matched_native_shots=matched_shots(rows), contact_definition=(
        'A visible engagement starts when a living seat chooses a personally visible opponent after a gap '
        'or switches its visible selection. Count each accepted projectile once if it deals HP damage '
        'to its selected opponent. Contact and impact records are evaluation only.'), paired=[
            dict(index=r['index'], arm=r['arm'], case=r['game']['case'], outcome=r['game']['outcome'],
                 control_outcome=refs[r['index'] - 1]['outcome'], finish=r['game']['reason'],
                 entry_sha256=r['game']['entry_sha256']) for r in rows])


def matched_shots(rows):
    controls = {r['index']:r for r in rows if r['arm'] == 'control'}
    matches = []
    for row in rows:
        control = controls.get(row['index'])
        if not control or not row['scope']:
            continue
        originals = {s['id']:s for s in control['contacts']['shots']}
        examples = row['scope']['examples']
        for shot in row['contacts']['shots']:
            teaching = examples.get(str(shot['id']))
            if not teaching or not teaching['aim_changed'] or shot['selected'] in (None, 0):
                continue
            old = originals.get(shot['id'])
            keys = ('tick', 'slot', 'selected', 'shell', 'hull_layout_sha256')
            if not old or any(old[k] != shot[k] for k in keys) or old['velocity'] == shot['velocity']:
                continue
            original_hit = terminal_event(old)
            new_hit = terminal_event(shot)
            if original_hit and new_hit and original_hit['point'] != new_hit['point']:
                matches.append(dict(arm=row['arm'], index=row['index'], case=row['game']['case'],
                                    slot=shot['slot'], shot_id=shot['id'], tick=shot['tick'],
                                    hull_layout_sha256=shot['hull_layout_sha256'],
                                    intended_entity=shot['selected'],
                                    original_hit_selected=hits_selection(original_hit, shot['selected']),
                                    changed_hit_selected=hits_selection(new_hit, shot['selected']),
                                    original=original_hit, changed=new_hit, teacher_reason=teaching['reason']))
                break
    return matches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, help='Frozen local game-cue calibration file for challenger arms')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--case-index', type=int, help='Run this one-based plan assignment only')
    parser.add_argument('--seat', type=int, choices=range(7), help='Apply the challenger to this single seat only')
    args = parser.parse_args(argv)
    plan, refs = load_openings(args.plan, args.controls)
    if args.workers < 1 or len(set(args.arms)) != len(args.arms):
        parser.error('Choose a positive worker count and distinct arms')
    if args.case_index is not None and not 1 <= args.case_index <= len(refs):
        parser.error('Case index outside plan')
    indices = [args.case_index] if args.case_index else list(range(1, len(refs)+1))
    sources = ['bot_scope_evaluation.py','neural_tank_rooms.py','bot_ai.py','arena.py',
               'ballistics.py','bot_elo_matches.py']
    evidence = None
    evidence_sha = None
    game_version_sha = digest(Path(plan['game_resources']) / 'Data/version.txt.dvpl')
    if any(arm != 'control' for arm in args.arms):
        if args.evidence is None:
            parser.error('Supply the frozen calibration with --evidence for a challenger match')
        artifact = read(args.evidence)
        try:
            evidence = checked_evidence(artifact, [plan['cases'][i-1] for i in indices], game_version_sha)
        except ValueError as exc:
            parser.error(str(exc))
        evidence_sha = digest(args.evidence)
        sources += ['bot_scope_policy.py','bot_scope_view.py','neural_tank_board_teacher.py']
    spec = dict(format='solbreaker-local-cue-matches-v2', plan_sha256=digest(args.plan),
                control_sha256=[digest(args.controls/f'game-{i:02}.json') for i in indices],
                cases=indices, slots=[args.seat] if args.seat is not None else None,
                arms=args.arms, source_sha256=_source(sources), parent=plan['teacher'],
                evidence_sha256=evidence_sha, game_version_sha256=game_version_sha)
    args.output.mkdir(parents=True, exist_ok=True)
    with _run_lock(args.output):
        path = args.output/'protocol.json'
        if path.exists() and read(path) != spec:
            raise ValueError('Output already contains a different experiment or source revision')
        _save(path, spec)
        start = time.monotonic()
        rows = []
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {}
            for i in indices:
                for arm in args.arms:
                    target = args.output / f'{arm}-{i:02}.json'
                    if target.exists():
                        row = read(target)
                        if row['index'] != i or row['arm'] != arm:
                            raise ValueError('Stored game has the wrong arm or assignment')
                        validate(row, refs[i-1])
                        rows.append(row)
                        continue
                    future = pool.submit(isolated_game, plan['game_resources'], plan['teacher'],
                                         plan['cases'][i-1], arm, spec['slots'], evidence)
                    futures[future] = (i, arm, target)
            for future in as_completed(futures):
                i, arm, path = futures[future]
                row = future.result()
                row = json.loads(json.dumps(dict(row, index=i), allow_nan=False))
                validate(row, refs[i-1])
                _save(path, row)
                rows.append(row)
                counts = row['scope']['counts'] if row['scope'] else {}
                print(f"{arm} {i}/{len(refs)} {row['game']['outcome']} accepted scope shots "
                      f"{counts.get('scope_accepted_shots', 0)} in {row['elapsed_seconds']:.1f}s", flush=True)
        rows.sort(key=lambda r: (r['index'], r['arm']))
        result = summary(rows, refs)
        result.update(protocol_sha256=digest(args.output/'protocol.json'), workers=args.workers,
                      this_invocation_wall_seconds=time.monotonic()-start,
                      total_worker_seconds=sum(row['elapsed_seconds'] for row in rows))
        _save(args.output/'results.json', result)
        print(args.output/'results.json', flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        print(json.dumps(play_case(*json.load(sys.stdin)), allow_nan=False))
    else:
        main()
