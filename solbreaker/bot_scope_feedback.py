"""Fit and check a game-only surface cue from completed local bot battles."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from .bot_elo_series import _run_lock, _save, _source
from .bot_scope_view import ScopeEvidence, group_key, surface_key
from .resource_source import resolve_resource_root


class ContactFeedback:
    """Record the first virtual surface touched, then join its actual HP feedback."""
    def __init__(self):
        self.pending = {}
        self.counts = Counter()
        self.surfaces = Counter()

    def install(self, director, _entries):
        arena = director.arena
        emit = arena.emit

        def observed(kind, actor=0, target=0, **data):
            result = emit(kind, actor, target, **data)
            if kind == 'shot' and actor in arena.training_bots:
                shot_id = data['shot']
                projectile = arena.projectiles[shot_id]
                shell = projectile.shell
                seen = frozenset(arena.training_bots[actor].visible)
                self.counts['shots'] += 1

                def first_contact(entity, hit):
                    self.counts['first_contacts'] += 1
                    other = arena.vehicles[entity]
                    if entity not in seen or other.team == arena.vehicles[actor].team:
                        return
                    item = surface_key(shell, other.definition, hit)
                    group = group_key(shell, hit)
                    if item and group and not hit.external:
                        self.pending[shot_id] = (entity, item, group)

                projectile.first_contact_observer = first_contact
            elif kind == 'impact':
                first = self.pending.pop(data['shot'], None)
                if (first is not None and target == first[0] and arena.vehicles[target].alive
                        and target in arena.training_bots[actor].visible):
                    self.counts['eligible_feedback'] += 1
                    self.surfaces[first[1], first[2], data['applied_damage'] > 0] += 1
            elif kind == 'shot_end':
                self.pending.pop(data['shot'], None)
            return result

        arena.emit = observed


def collect(task):
    from .neural_tank_rooms import play
    game, case = task
    recorder = ContactFeedback()
    result = play((game, case, 'stock', None), on_start=recorder.install)
    if result['physics'] != 'native' or result['native_steps'] <= 0:
        raise RuntimeError('Expected a completed native game')
    rows = [[item, group, positive, count] for (item, group, positive), count
            in sorted(recorder.surfaces.items())]
    return dict(case=case, entry_sha256=result['entry_sha256'], shots=dict(recorder.counts),
                feedback=rows, native_steps=result['native_steps'])


def summarize(records):
    counts = {}
    for record in records:
        for item, group, positive, n in record['feedback']:
            for key in (item, group):
                tally = counts.setdefault(key, [0, 0])
                tally[0] += int(positive)*n
                tally[1] += n
    return counts


def assess(evidence, heldout):
    totals = {name: [0, 0] for name in ('favorable', 'unfavorable', 'unknown')}
    for record in heldout:
        for item, group, positive, n in record['feedback']:
            _, shell_id, part = item.split(':')
            _, kind, _ = group.split(':')
            grade = evidence.grade(SimpleNamespace(compact_id=int(shell_id), kind=kind),
                                   SimpleNamespace(part=part, external=False))
            tally = totals[{True: 'favorable', False: 'unfavorable', None: 'unknown'}[grade]]
            tally[0] += int(positive)*n
            tally[1] += n
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fit-games', type=int, default=24)
    parser.add_argument('--check-games', type=int, default=8)
    parser.add_argument('--seed', type=int, default=65942300)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--case-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.fit_games, args.check_games, args.workers) < 1 or args.seed < 0:
        parser.error('Expected positive game and worker counts and a nonnegative seed')
    game = resolve_resource_root(args.game)
    if args.case_index is not None:
        plan = json.loads((args.output/'feedback-plan.json').read_bytes())
        record = collect((str(game), plan['cases'][args.case_index]))
        _save(args.output/'feedback-games'/f'{args.case_index:03}.json', record)
        return
    cases = [dict(map=('fort', 'rudniki', 'canyon', 'desert_train')[i % 4],
                  seed=args.seed+i, lineup=(i//4) % 2, side=1+i%2)
             for i in range(args.fit_games + args.check_games)]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(format='solbreaker-game-surface-feedback-v2', cases=cases, fit_games=args.fit_games,
                game=str(game), game_version_sha256=sha256((game/'Data/version.txt.dvpl').read_bytes()).hexdigest(),
                source_sha256=_source(['bot_scope_feedback.py', 'bot_scope_view.py', 'ballistics.py',
                                       'arena.py', 'bot_ai.py', 'bot_elo_matches.py', 'neural_tank_rooms.py']),
                teams='stock vs stock', label='actual positive direct HP damage on a living visible opponent')
    with _run_lock(out):
        plan_file = out/'feedback-plan.json'
        if plan_file.exists() and json.loads(plan_file.read_bytes()) != plan:
            parser.error('Output folder already has a different feedback schedule')
        _save(plan_file, plan)
        games = out/'feedback-games'
        games.mkdir(exist_ok=True)
        missing = [(i, case) for i, case in enumerate(cases) if not (games/f'{i:03}.json').exists()]
        # Each isolated Python process owns one native physics world. Ordinary
        # process handles also work on Macs whose named semaphore pool is full.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            command = [sys.executable, '-m', 'solbreaker.bot_scope_feedback', '--game', str(game),
                       '--output', str(out), '--case-index']
            futures = {pool.submit(subprocess.run, [*command, str(i)], check=True): i for i, _ in missing}
            for future in as_completed(futures):
                i = futures[future]
                future.result()
                record = json.loads((games/f'{i:03}.json').read_bytes())
                print(f'Game {i+1}/{len(cases)}: {record["shots"].get("eligible_feedback",0)} observed contacts', flush=True)
        records = [json.loads((games/f'{i:03}.json').read_bytes()) for i in range(len(cases))]
        if [r['case'] for r in records] != cases:
            raise ValueError('Feedback games do not match their scheduled seeds')
        fit = records[:args.fit_games]
        counts = summarize(fit)
        if not counts:
            raise ValueError('There are no eligible training contacts')
        model = dict(format='solbreaker-game-surface-evidence-v1', counts=counts,
                     game_version_sha256=plan['game_version_sha256'], fit_cases=cases[:args.fit_games],
                     fitted_contacts=sum(r['shots'].get('eligible_feedback', 0) for r in fit),
                     feedback_plan_sha256=sha256(plan_file.read_bytes()).hexdigest())
        _save(out/'evidence.json', model)
        check = dict(cases=cases[args.fit_games:], labels='[HP-damaging contacts, total contacts]',
                     outcomes_by_grade=assess(ScopeEvidence.from_counts(counts), records[args.fit_games:]))
        _save(out/'feedback-check.json', check)
        print(json.dumps(check['outcomes_by_grade']), flush=True)


if __name__ == '__main__':
    main()
