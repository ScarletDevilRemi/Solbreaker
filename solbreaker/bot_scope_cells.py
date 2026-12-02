"""Offline study of six anonymous screen regions in the local game's scope.

Regions describe a 5 by 7 display centered on a personally visible contact.
The recorder keeps only an ordinary game's completed contact feedback. The
learned table contains no vehicle identifier, pose, surface material, or mesh.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from .bot_elo_series import _run_lock, _save
from .bot_scope_view import ScopeEvidence, _PANEL_STEP, _SHORT_RANGE, group_key, scope_view


def region(row, col):
    if not (0 <= row < 5 and 0 <= col < 7):
        return None
    band = ('upper' if row < 2 else 'middle' if row == 2 else 'lower')
    return band + ('-inner' if abs(col - 3) <= 1 else '-outer')


def screen_axes(direction):
    right = np.cross([0., 1., 0.], direction)
    length = float(np.linalg.norm(right))
    if length < 1.e-6:
        return None
    right /= length
    return right, np.cross(direction, right)


def surface_cell(direction, anchor, offset, axes=None):
    """Map a visible game decal to the existing scope's nearest pixel center."""
    ahead = float(direction @ offset)
    axes = screen_axes(direction) if axes is None else axes
    if ahead < .1 or axes is None:
        return None
    right, up = axes
    local = offset * (float(direction @ anchor) / ahead) - anchor
    row = math.floor(2.5 - float(local @ up) / _PANEL_STEP)
    col = math.floor(3.5 + float(local @ right) / _PANEL_STEP)
    return region(row, col)


def marker(ai, entity):
    point = ai.visible_points.get(entity)
    if point is None:
        x, y, z = ai.known[entity][0]
        point = (x, y + ai.AIM_HEIGHT, z)
    return point


def observed_region(arena, actor, entity, shell, hit):
    ai = arena.training_bots[actor]
    if (entity not in ai.visible or entity not in ai.known or
            arena.vehicles[actor].team == arena.vehicles[entity].team):
        return None
    group = group_key(shell, hit)
    if hit.external or not group or group.rsplit(':', 1)[1] not in ('hull', 'turret'):
        return None
    origin, direction = map(np.asarray, arena.shot_ray(arena.vehicles[actor]))
    anchor = np.asarray(marker(ai, entity)) - origin
    distance = float(np.linalg.norm(anchor))
    if (not .1 < distance <= min(shell.max_distance, _SHORT_RANGE) or
            float(direction @ anchor) < .98 * distance):
        return None
    offset = np.asarray(hit.point) - origin
    label = surface_cell(direction, anchor, offset)
    if label is None or entity not in arena.world.bodies:
        return None
    # A personally visible tank can still have decals behind cover. Check the
    # visible foreground at contact time; moving/ambiguous contacts abstain.
    excluded = {eid for eid, vehicle in arena.vehicles.items() if
                vehicle.team != arena.vehicles[actor].team and eid not in ai.visible
                and (vehicle.alive or eid not in ai.seen_obstacles)}
    states = {eid: vehicle.movable_armor_state for eid, vehicle in arena.vehicles.items()
              if eid not in excluded and vehicle.movable_armor_state is not None}
    length = float(np.linalg.norm(offset))
    body, point, surfaces = arena.world.shot_path(
        origin, offset / length, length + .35, ignore_entity=actor, ignore_entities=excluded,
        movable_armor_states=states or None)
    if (body != arena.world.bodies[entity] or not surfaces or surfaces[0].external or
            group_key(shell, surfaces[0]) != group or math.dist(hit.point, point) > .35):
        return None
    return group, label


class CellScope(ScopeEvidence):
    """An opt-in local study renderer with frozen region ranks.

    Each room owns a single renderer; acquire and grade are synchronous within
    its game tick. Only the first visible surface reaches grade().
    """
    def __init__(self, model):
        self.model = model
        self.frame = None

    def view(self, arena, bot, ai, entity, now, **options):
        if (entity not in ai.visible or entity not in ai.known or
                arena.bot_scope_evidence is not self):
            return None
        origin, direction = map(np.asarray, arena.shot_ray(bot))
        axes = screen_axes(direction)
        if axes is None:
            return None
        self.frame = origin, direction, np.asarray(marker(ai, entity)) - origin, axes
        try:
            return scope_view(arena, bot, ai, entity, now, **options)
        finally:
            self.frame = None

    def grade(self, shell, hit):
        if self.frame is None or hit.external:
            return None
        group = group_key(shell, hit)
        contrast = self.model.get(group, {}).get('contrast')
        if not contrast:
            return None
        origin, direction, anchor, axes = self.frame
        cell = surface_cell(direction, anchor, np.asarray(hit.point)-origin, axes)
        if cell == contrast['high']:
            return True
        if cell == contrast['low']:
            return False
        return None


class CellFeedback:
    def __init__(self):
        self.tallies = Counter()
        self.shots = Counter()

    def install(self, director, _entries):
        arena = director.arena
        emit = arena.emit
        pending = {}

        def observed(kind, actor=0, target=0, **data):
            result = emit(kind, actor, target, **data)
            if kind == 'shot' and actor in arena.training_bots:
                self.shots['fired'] += 1
                shot = data['shot']
                projectile = arena.projectiles[shot]
                visible = frozenset(arena.training_bots[actor].visible)

                def contacted(entity, hit):
                    self.shots['first_contacts'] += 1
                    if entity in visible:
                        key = observed_region(arena, actor, entity, projectile.shell, hit)
                        if key:
                            pending[shot] = (entity, *key)

                projectile.first_contact_observer = contacted
            elif kind == 'impact':
                first = pending.pop(data['shot'], None)
                if first and target == first[0] and target in arena.training_bots[actor].visible:
                    self.tallies[first[1], first[2], data['applied_damage'] > 0] += 1
                    self.shots['graded_contacts'] += 1
            elif kind == 'shot_end':
                pending.pop(data['shot'], None)
            return result

        arena.emit = observed


def collect(game, case):
    from .neural_tank_rooms import play
    recorder = CellFeedback()
    result = play((game, case, 'stock', None), on_start=recorder.install)
    if result['physics'] != 'native' or result['native_steps'] <= 0:
        raise RuntimeError('Missing native game')
    return dict(case=case, native_steps=result['native_steps'], entry_sha256=result['entry_sha256'],
                shots=dict(recorder.shots), feedback=[[*key, n] for key, n in sorted(recorder.tallies.items())])


def fit_regions(records):
    totals = {}
    for record in records:
        for group, cell, outcome, n in record['feedback']:
            for key in ('all', cell):
                bucket = totals.setdefault(group, {}).setdefault(key, [0, 0])
                bucket[0] += int(outcome)*n
                bucket[1] += n
    estimates = {}
    for group, buckets in totals.items():
        successes, visits = buckets['all']
        parent = (successes+1)/(visits+2)
        cells = {key: (yes+12*parent)/(trials+12) for key, (yes, trials) in buckets.items()
                 if key != 'all' and trials >= 12}
        ranked = sorted(cells, key=lambda cell: (cells[cell], cell))
        contrast = (dict(low=ranked[0], high=ranked[-1]) if len(ranked) >= 2 and
                    cells[ranked[-1]] > cells[ranked[0]] else None)
        estimates[group] = dict(parent=parent, cells=cells, counts=buckets, contrast=contrast)
    return estimates


def score_case(record, model, groups):
    paired = np.zeros(3)
    counts = np.zeros((len(groups), 2, 2))
    supported = 0
    for group, cell, outcome, n in record['feedback']:
        fitted = model.get(group, {})
        parent = fitted.get('parent', .5)
        child = fitted.get('cells', {}).get(cell, parent)
        supported += n * (cell in fitted.get('cells', {}))
        paired += [(parent - outcome)**2*n, (child - outcome)**2*n, n]
        contrast = fitted.get('contrast')
        if contrast and cell in contrast.values():
            arm = int(cell == contrast['high'])
            counts[groups.index(group), arm] += [n*outcome, n]
    return paired, counts, supported


def percentile_interval(scores):
    finite = scores[np.isfinite(scores)]
    return list(map(float, np.quantile(finite, [.025,.975]))) if len(finite) >= .95*len(scores) else None


def contrast_rates(totals, eligible, weights):
    selected = totals[:, eligible]
    with np.errstate(divide='ignore', invalid='ignore'):
        rates = selected[:,:,:,0] / selected[:,:,:,1]
        return ((rates[:,:,1]-rates[:,:,0]) @ weights) / weights.sum()


def evaluate(calibration, heldout):
    model = fit_regions(calibration)
    groups = sorted(model)
    cases = [score_case(record, model, groups) for record in heldout]
    losses = np.stack([c[0] for c in cases])
    counts = np.stack([c[1] for c in cases])
    resamples = np.random.default_rng(75281).integers(0,len(cases),(10000,len(cases)))
    resampled_losses = losses[resamples].sum(axis=1)
    totals = losses.sum(axis=0)
    if totals[2] == 0:
        return model, dict(promotion=False, heldout_contacts=0, reason='No eligible contacts')
    brier = totals[:2]/totals[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        gain_ci = percentile_interval((resampled_losses[:,0]-resampled_losses[:,1])/resampled_losses[:,2])
    strata = counts.sum(axis=0)
    eligible = (strata[:,:,1] >= 10).all(axis=1)
    contrasts = {group: dict(calibration_choice=model[group]['contrast'],
                             low=strata[i,0].astype(int).tolist(), high=strata[i,1].astype(int).tolist(),
                             enough_support=bool(eligible[i]))
                 for i, group in enumerate(groups) if model[group]['contrast']}
    delta, delta_ci = None, None
    if np.any(eligible):
        visits = strata[eligible,:,1]
        weights = visits.prod(axis=1)/visits.sum(axis=1)
        delta = float(contrast_rates(strata[None], eligible, weights)[0])
        delta_ci = percentile_interval(contrast_rates(counts[resamples].sum(axis=1), eligible, weights))
    return model, dict(heldout_contacts=int(totals[2]), calibrated_child_contacts=sum(c[2] for c in cases),
        source_games=len(calibration), heldout_games=len(heldout),
        calibration_contacts=sum(r['shots'].get('graded_contacts',0) for r in calibration),
        parent_brier=float(brier[0]), child_brier=float(brier[1]), paired_brier_gain=float(brier[0]-brier[1]),
        paired_brier_gain_ci95=gain_ci, stratified_high_minus_low=delta,
        stratified_high_minus_low_ci95=delta_ci, by_group=contrasts,
        intervals='10000 whole-game resamples, seed 75281; contrast weighted by harmonic number of visits',
        promotion=bool(gain_ci and gain_ci[0] > 0 and delta_ci and delta_ci[0] > 0))


def verify_replayed_cases(records, directory):
    if not directory.is_dir():
        return None
    for i, record in enumerate(records):
        original = json.loads((directory/f'{i:03}.json').read_bytes())
        if (any(record[key] != original[key] for key in ('case', 'entry_sha256', 'native_steps')) or
                record['shots']['fired'] != original['shots']['shots'] or
                record['shots']['first_contacts'] != original['shots']['first_contacts']):
            raise ValueError(f'Native replay diverged from source schedule at case {i}')
    return len(records)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--case-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = args.source_plan.read_bytes()
    plan = json.loads(source)
    game = plan['game']
    if sha256((Path(game)/'Data/version.txt.dvpl').read_bytes()).hexdigest() != plan['game_version_sha256']:
        parser.error('Game resources changed since the source plan')
    out = args.output
    games = out/'games'
    cases = plan['cases']
    if args.case_index is not None:
        case = cases[args.case_index]
        _save(games/f'{args.case_index:03}.json', collect(game, case))
        return
    if args.workers <= 0 or not 0 < plan['fit_games'] < len(cases):
        parser.error('Invalid worker count or source split')
    games.mkdir(parents=True, exist_ok=True)
    with _run_lock(out):
        specification = dict(source_sha256=sha256(source).hexdigest(), fit_games=plan['fit_games'],
            cases=cases, bins='3 fixed rows bands times center three versus outer four columns',
            support=12, prediction='beta(1,1) component mean; supported child shrunk by 12 parent pseudo-observations',
            contrast='highest versus lowest supported calibration bin within each shell class and component',
            promotion='both positive paired Brier gain and high-minus-low contrast at 95% game-bootstrap lower limit; minimum ten holdout trials per arm per contrast')
        if (out/'plan.json').exists() and json.loads((out/'plan.json').read_bytes()) != specification:
            parser.error('Output already has a different plan')
        _save(out/'plan.json', specification)
        missing = [i for i in range(len(cases)) if not (games/f'{i:03}.json').exists()]
        command = [sys.executable, '-m', 'solbreaker.bot_scope_cells', '--source-plan',
                   str(args.source_plan), '--output', str(out), '--case-index']
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(subprocess.run, [*command, str(idx)], check=True) for idx in missing]
            for future in futures:
                future.result()
        records = [json.loads((games/f'{i:03}.json').read_bytes()) for i in range(len(cases))]
        if [r['case'] for r in records] != cases:
            raise ValueError('Case schedule mismatch')
        fit = plan['fit_games']
        model, check = evaluate(records[:fit], records[fit:])
        check['source_receipts_matched'] = verify_replayed_cases(records, args.source_plan.parent/'feedback-games')
        frozen = dict(format='solbreaker-anonymous-game-screen-regions-v1',
                      fit_cases=cases[:fit], source_plan_sha256=specification['source_sha256'],
                      game_version_sha256=plan['game_version_sha256'], groups=model)
        _save(out/'model.json', frozen)
        _save(out/'heldout.json', check)
        print(json.dumps(check), flush=True)


if __name__ == '__main__':
    run()
