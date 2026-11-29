"""Compare two native 7v7 Encounter rooms per independent replay without a final scorecard."""
import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
import math
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from statistics import mean
import zipfile

import numpy as np

from .bot_policy_evaluation import run_match
from .bot_replay_evaluation import _frozen_inputs, _manifest_paths, _position_input, _slot_stats, matched_resources
from .bot_stream_reference import independent_references
from .bot_training_cli import _check_outputs
from .connection import atomic_write
from .replay_inspector import ReplayError
from .resource_source import resolve_resource_root


ARMS = ('stock', 'learned')


def _recorded_route(record):
    """One point per whole battle second, interpolated only within a recorder's live segment."""
    start = record['evidence']['period_start']
    end = record['evidence']['period_end']
    route = {}
    for segment in record['segments']:
        if len(segment) < 2:
            continue
        samples = np.asarray(segment)
        times = samples[:, 0]
        seconds = np.arange(max(0, math.ceil(times[0] - start)), math.floor(min(times[-1], end) - start) + 1)
        for second, x, z in zip(seconds, np.interp(start + seconds, times, samples[:, 1]),
                                np.interp(start + seconds, times, samples[:, 2]), strict=True):
            if second in route:
                raise ValueError('Recorded vehicle lifetimes overlap at a sampled second')
            route[int(second)] = (float(x), float(z))
    return route


def _entry(director, teams, recorder):
    arena = director.arena
    all_seats = {(side, slot) for side in (1, 2) for slot in range(7)}
    if (len(arena.spawn_slots) != 14 or set(arena.spawn_slots.values()) != all_seats
            or set(arena.training_bots) != set(arena.spawn_slots)):
        raise RuntimeError('Native room needs fourteen distinct bot-controlled game seats')
    rows = []
    for entity, (team, slot) in sorted(arena.spawn_slots.items(), key=lambda item: item[1]):
        tank = arena.vehicles[entity]
        compact = int.from_bytes(tank.descriptor[:2], 'little')
        difficulty = arena.training_bots[entity].difficulty
        if (compact != teams[team][slot] or tank.team != team or tank.health != tank.max_health
                or difficulty != ('hard' if entity == recorder else 'normal')):
            raise RuntimeError('Native vehicle, initial health or difficulty differs from the matched seat')
        rows.append(dict(team=team, slot=slot, compact=compact, nation=tank.definition.nation,
                         vehicle=tank.definition.name, difficulty=difficulty, max_hp=tank.max_health,
                         descriptor_sha256=sha256(tank.descriptor).hexdigest(),
                         pose_xz=[tank.pose.position[0], tank.pose.position[2]], shell=tank.shell_id,
                         ammunition=sorted(tank.ammo_by_shell.items())))
    return rows


def _run_arm(game, resources, reference, seed, model):
    team, slot = reference['owner_slot']
    initial, route = [], {}

    def configure(director, side):
        arena = director.arena
        selected = [e for e, seat in arena.spawn_slots.items() if seat == (side, slot)]
        if team != side or len(selected) != 1:
            raise RuntimeError('Missing unique native recorder seat')
        entity, = selected
        arena.training_bots[entity].set_difficulty('hard')
        if model is not None:
            model.attach(director, team, entities={entity})
        orders = director.position_orders
        if ((model is None and orders is not None) or (model is not None and
                (orders is None or orders.teams != {team} or orders.entities != {entity}
                 or orders.policy is not model or orders.opponent_policy is not None))):
            raise RuntimeError('Position model must control exactly its selected recorder')

        tank = arena.vehicles[entity]
        ticks_per_second = round(1 / arena.STEP)
        if not math.isclose(ticks_per_second * arena.STEP, 1.):
            raise RuntimeError('Arena tick rate does not permit whole-second sampling')
        step = arena.step

        def observe(now, **kwargs):
            if arena.started and not initial:
                if arena.step_count:
                    raise RuntimeError('Missed the native room entry boundary')
                initial.extend(_entry(director, reference['teams'], entity))
                route[0] = (tank.pose.position[0], tank.pose.position[2])
            result = step(now, **kwargs)
            if arena.started and tank.alive and arena.step_count % ticks_per_second == 0:
                route[arena.step_count // ticks_per_second] = (tank.pose.position[0], tank.pose.position[2])
            return result

        arena.step = observe

    result = run_match(game, resources, seed, 7, learned_team=team, learned_slot=slot, configure=configure,
                       difficulty='normal', per_slot=True, validate_mirror=False)
    if (len(initial) != 14 or result['physics'] != 'native' or result['native_ground_steps'] <= 0
            or result['policy'] or result['target_policy'] or result['opening_policy']
            or (model is None and result['position_policy'])):
        raise RuntimeError('Native ground simulation or selected controller verification failed')
    for seat in initial:
        final = result['slots'][str(seat['team'])][seat['slot']]
        if (seat['nation'], seat['vehicle'], seat['max_hp']) != (final['nation'], final['vehicle'], final['max_health']):
            raise RuntimeError('Final native scorecard differs from its verified initial vehicle')
    owner = result['slots'][str(team)][slot]
    scores = _slot_stats(result, team, slot, (owner['nation'], owner['vehicle']))
    return dict(**scores, distance_m=owner['distance_m'], finish_reason=result['finish_reason'],
                position_activity=result['position_policy'], seconds=result['seconds'], ticks=result['ticks'],
                native_ground_steps=result['native_ground_steps'], setup_wall_seconds=result['setup_wall_seconds'],
                step_wall_seconds=result['step_wall_seconds'], simulation_speed=result['simulation_speed']), initial, route


def _pair(case, *, game, model, seed_tag):
    group, map_id, reference, observed, source_route = case
    seed = int.from_bytes(sha256(f'{seed_tag}/{group}'.encode()).digest()[:4], 'big')
    side, slot = reference['owner_slot']
    with matched_resources(game, reference, 'recorded', 'recorded') as (resources, details):
        if resources.resources[0].map_id != map_id:
            raise ValueError('Recorded map identity differs from the installed geometry')
        stock, first, route_a = _run_arm(game, resources, reference, seed, None)
        learned, second, route_b = _run_arm(game, resources, reference, seed, model)
        pads = resources.spawn_evidence
    if first != second:
        raise RuntimeError('Paired rooms entered with different vehicles, starting states or difficulties')
    by_seat = {(d['team'], d['slot']): d for d in details}
    seats = [dict(**row, loadout=by_seat[row['team'], row['slot']]) for row in first]
    seconds = sorted(source_route.keys() & route_a.keys() & route_b.keys()) if (
        pads[str(side)]['source'] == 'verified_countdown_scene_pads') else []
    for arm, positions in ((stock, route_a), (learned, route_b)):
        arm['route_error_m'] = mean(math.dist(positions[t], source_route[t]) for t in seconds) if seconds else None
    return dict(group=group, map=reference['map'], seed=seed, recorder=dict(team=side, slot=slot),
                recorded=observed, stock=stock, learned=learned, verified_seats=seats,
                spawn_evidence=pads, live_route_seconds=len(seconds))


def _wdl(outcomes):
    counts = dict.fromkeys(('wins', 'draws', 'losses', 'unknown'), 0)
    for row in outcomes:
        key = 'unknown' if row is None else 'wins' if row['won'] else 'draws' if row['draw'] else 'losses'
        counts[key] += 1
    return counts


def summarize(rows):
    if not rows:
        raise ValueError('Supply at least one independent replay')
    recorded = dict(visible_damage_mean=mean(r['recorded']['visible_damage'] for r in rows),
                    confirmed_shots_mean=mean(r['recorded']['confirmed_shots'] for r in rows),
                    **_wdl(r['recorded']['outcome'] for r in rows))
    summary = dict(matches=len(rows), native_rooms=2 * len(rows), recorded=recorded)
    for arm in ARMS:
        results = [r[arm] for r in rows]
        routes = [r['route_error_m'] for r in results if r['route_error_m'] is not None]
        activity = Counter()
        for result in results:
            activity.update(result['position_activity'])
        summary[arm] = dict(**_wdl(results), mean_damage=mean(r['damage'] for r in results),
                            mean_shots=mean(r['shots'] for r in results),
                            damage_mae_vs_visible=mean(abs(r[arm]['damage'] - r['recorded']['visible_damage']) for r in rows),
                            shots_mae_vs_confirmed=mean(abs(r[arm]['shots'] - r['recorded']['confirmed_shots']) for r in rows),
                            route_games=len(routes), mean_route_error_m=mean(routes) if routes else None,
                            position_activity=dict(activity), native_ground_steps=sum(r['native_ground_steps'] for r in results),
                            simulation_seconds=sum(r['seconds'] for r in results),
                            step_wall_seconds=sum(r['step_wall_seconds'] for r in results))
    return summary


def _send_result(connection, run, case):
    with connection:
        try:
            result = run(case)
        except Exception as exc:
            connection.send((False, f'{type(exc).__name__}: {exc}'))
        else:
            connection.send((True, result))


def _isolated_map(run, cases, jobs, *, on_result=None):
    """Keep each native game pair in its own process, with no shared queue or semaphore."""
    ctx = get_context('spawn')
    active = {}
    rows = [None] * len(cases)
    index = 0
    try:
        while index < len(cases) or active:
            while index < len(cases) and len(active) < jobs:
                receive, send = ctx.Pipe(duplex=False)
                process = ctx.Process(target=_send_result, args=(send, run, cases[index]))
                active[receive] = process, index
                try:
                    process.start()
                finally:
                    send.close()
                index += 1
            for receive in wait(active):
                process, slot = active[receive]
                try:
                    ok, payload = receive.recv()
                except (EOFError, OSError) as exc:
                    process.join()
                    raise RuntimeError(f'Battle worker exited without a result (exit code {process.exitcode})') from exc
                if not ok:
                    raise RuntimeError(f'Battle worker failed: {payload}')
                process.join()
                if process.exitcode:
                    raise RuntimeError(f'Battle worker exited with code {process.exitcode}')
                rows[slot] = payload
                del active[receive]
                receive.close()
                process.close()
                if on_result is not None:
                    on_result(slot, payload)
    finally:
        # Concurrent peers can still be running after a startup error, worker failure or interrupt.
        for receive, (process, _) in active.items():
            receive.close()
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process, _ in active.values():
            if process.pid is not None:
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
    return rows


def evaluate(game, policy, originals, split, independent, *, seed=95021, jobs=1):
    if type(jobs) is not int or jobs < 1:
        raise ValueError('Job count must be a positive integer')
    cases = [(record['id'], record['map_id'], reference, observed, _recorded_route(record))
             for record, reference, observed in independent_references(originals, split, independent)]
    run = partial(_pair, game=game, model=policy, seed_tag=seed)
    cases.sort(key=lambda case: case[0])
    if jobs == 1 or len(cases) < 2:
        rows = list(map(run, cases))
    else:
        rows = _isolated_map(run, cases, jobs)
    return dict(schema='solbreaker-stream-battles-v1', seed=seed, original_games=len(originals),
                scope='One fresh 7v7 Encounter per arm per independent recording with equal weight per game. '
                      'Both arms use identical starting conditions and seed, a hard recorder and thirteen normal bots. '
                      'Only the learned recorder receives the positioning model. Health comes from installed modules. '
                      'Recorded damage covers visible attributed HP losses and shots cover corroborated firing events. '
                      'Recorded outcomes require an explicit end message. Native scorecards cover the full new battle. '
                      'Route error uses matched friendly pads and common live one-second samples in both rooms and the recording.',
                summary=summarize(rows), matches=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, help_text in (
        ('game', 'Game installation or server resources'), ('inputs', 'Original replay manifest from the frozen split'),
        ('report', 'Original training split report'), ('independent-inputs', 'Manifest of distinct Encounter replays to simulate'),
        ('position-policy', 'Frozen minimap position model'), ('position-report', 'Training receipt binding model and split'),
        ('output', 'Destination for the comparison JSON')):
        parser.add_argument('--' + flag, type=Path, required=True, help=help_text)
    parser.add_argument('--seed', type=int, default=95021, help='Seed tag combined with each independent stream digest')
    parser.add_argument('--jobs', type=int, default=1, help='Maximum parallel replay pairs')
    args = parser.parse_args(argv)
    try:
        originals, split, _, _, report_hash = _frozen_inputs(args.inputs, args.report, include_report_digest=True)
        independent = _manifest_paths(args.independent_inputs)
        sources = [args.report, args.inputs, args.independent_inputs, args.position_policy, args.position_report,
                   *originals, *independent]
        _check_outputs([args.output], sources)
        model, model_hash, receipt_hash = _position_input(args.position_policy, args.position_report, args.report,
                                                         split, expected_report_digest=report_hash)
        result = evaluate(resolve_resource_root(args.game), model, originals, split, independent, seed=args.seed, jobs=args.jobs)
        result.update(position_model_sha256=model_hash, position_report_sha256=receipt_hash, split_report_sha256=report_hash)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _check_outputs([args.output], sources)
        atomic_write(args.output, (json.dumps(result, indent=2, allow_nan=False) + '\n').encode())
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, ReplayError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result['summary'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
