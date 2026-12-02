"""Evaluate frozen Blitz actors on native, headless, side-swapped 7v7 Encounter rooms."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path
import re

import numpy as np
import torch

from .bot_elo_matches import PolicySpec, run_game
from .bot_elo_series import _run_lock, _save
from .neural_tank_policy import FAST_HEADS, TankPolicy
from .resource_source import resolve_resource_root


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class RoomActor:
    """One recurrent state per tank. Slow choices condition the fast logits."""
    def __init__(self, director, team, policy, cards, *, slots=None, drive_only=False, camera_source=None):
        from .neural_tank_controls import TankTeamControls
        from .neural_tank_room_view import TankRoomView

        self.policy = policy
        self.view = TankRoomView(director, team, cards, game_hud=policy.actor.game_hud)
        self.arena = director.arena
        self.camera_source = camera_source
        self.first_tick = None
        self.hidden = self.target = self.goal = None
        self.stats = Counter()
        self.choices = {name:Counter() for name in FAST_HEADS}
        self.choice_hash = hashlib.sha256()
        if drive_only:
            from .neural_tank_drive_controls import StudentDriveControls
            if slots is not None:
                raise ValueError('The stock-combat comparison requires seven controlled drivers')
            self.controls = StudentDriveControls(director, team, self.tick)
        else:
            options = {} if slots is None else {'slots': slots}
            self.controls = TankTeamControls(director, team, self.tick, **options)

    @torch.inference_mode()
    def tick(self, controls, now):
        from .neural_tank_room_view import tank_actor_step

        self.view.sample(now)
        tick = self.arena.step_count
        if self.first_tick is None:
            self.first_tick = tick
        elapsed_ticks = tick - self.first_tick
        if elapsed_ticks % 6:
            return
        obs = self.view.observe(now)
        if tuple(obs.entity_ids) != tuple(controls.entity_ids):
            raise RuntimeError('Observer and executor disagree on native spawn slots')
        alive = np.asarray(obs.alive, dtype=bool)
        if not np.any(alive):
            return
        camera_source = getattr(self, 'camera_source', None)
        if camera_source is not None:
            from .neural_tank_scope import with_seat_frames
            frames = camera_source(self.arena.unique_id, tick, tuple(obs.entity_ids[alive]))
            obs = with_seat_frames(obs, frames, source='live-player', session=self.arena.unique_id, step=tick)
            self.stats['observed_viewports'] += int(obs.hud[:,24].sum())
            self.stats['observed_scope_crops'] += int(obs.hud[:,25].sum())
        elif np.any(obs.hud[:, 24:28]):
            raise RuntimeError('Headless room unexpectedly advertised player-view pixels')
        slow_tick = elapsed_ticks % 60 == 0
        if not slow_tick:
            rows = torch.arange(len(alive))
            slot = (self.target - 1).clamp_min(0)
            valid = torch.as_tensor(obs.visible[:, 6:], dtype=torch.bool)[rows, slot]
            valid &= torch.as_tensor(alive & ~obs.reset, dtype=torch.bool)
            self.target = torch.where(valid, self.target, 0)
        h, targets, goals, fast = tank_actor_step(
            self.policy, obs, self.hidden, slow_target=None if slow_tick else self.target,
            slow_goal=None if slow_tick else self.goal)
        self.hidden = h
        if slow_tick:
            self.target, self.goal = targets.argmax(1), goals.argmax(1)
            self.stats['slow_batches'] += 1
        actions = torch.stack([logits.argmax(1) for logits in fast], dim=1).cpu().numpy()
        controls.apply(actions)
        if camera_source is not None:
            owned = np.zeros(7, dtype=bool)
            # The driving-only comparison owns no trigger or turret controls.
            owned[list(getattr(controls, 'slots', ()))] = True
            scoped_contact = alive & owned & (obs.hud[:,25] > .5) & obs.visible[:,6:].any(axis=1)
            self.stats['scope_contact_decisions'] += int(scoped_contact.sum())
            self.stats['scope_contact_fire_requests'] += int(actions[scoped_contact,FAST_HEADS.index('fire')].sum())
        self.choice_hash.update(np.asarray(tick, dtype='<i8').tobytes())
        self.choice_hash.update(alive.tobytes())
        self.choice_hash.update(actions[alive].astype(np.uint8).tobytes())
        self.stats['fast_batches'] += 1
        self.stats['alive_seat_decisions'] += int(alive.sum())
        self.stats['decisions_with_visible_rival'] += int((alive & obs.visible[:, 6:].any(axis=1)).sum())
        self.stats['selected_rival_decisions'] += int(np.count_nonzero(self.target.cpu().numpy()[alive]))
        for i, name in enumerate(FAST_HEADS):
            self.choices[name].update(actions[alive, i].tolist())

    def activity(self):
        return dict(counts=dict(self.stats), choices={k:dict(v) for k,v in self.choices.items()},
                    action_sha256=self.choice_hash.hexdigest(), execution=self.controls.activity())


@lru_cache(maxsize=1)
def garage(game):
    from .neural_tank_replays import GarageCards
    return GarageCards(game)


@lru_cache(maxsize=8)
def load_policy(path, expected_hash, card_schema):
    if digest(path) != expected_hash:
        raise ValueError('Model file differs from the frozen room protocol')
    model = TankPolicy.load(path, 'cpu', expected_card_schema_sha256=card_schema)
    model.eval()
    return model


def play(task, *, on_start=None):
    torch.set_num_threads(1)
    game, case, arm, asset = task
    controller = None
    candidate = PolicySpec(arm)
    teacher = asset and 'teacher_archive' in asset
    if teacher:
        from .neural_tank_room_demos import load_teacher
        candidate = load_teacher(Path(asset['teacher_archive']))

    def started(director, entries):
        nonlocal controller
        # The engine validates modules, ammo and supplies at native entry. Confirm
        # both teams received the same seven equipped Tier X types in the same slots.
        def kit(row):
            return {k:v for k,v in row.items() if k not in ('team', 'position', 'yaw')}
        kits = {(r['team'],r['slot']):kit(r) for r in entries}
        if len(kits) != 14 or any(kits[1,i] != kits[2,i] or kits[1,i]['tier'] != 10 for i in range(7)):
            raise RuntimeError('Mismatched equipped Tier X seats')
        if asset and not teacher:
            cards = garage(game)
            model = load_policy(asset['path'], asset['sha256'], cards.sha256)
            controller = RoomActor(director, case['side'], model, cards, drive_only=asset.get('drive_only', False))
        if on_start is not None:
            on_start(director, entries)

    report = run_game(Path(game), case['map'], case['seed'], case['lineup'], case['side'],
                      candidate, PolicySpec('stock'), on_start=started)
    native = report['native']
    activity = controller.activity() if controller else None
    if asset and not teacher and (not activity or not activity['counts']['alive_seat_decisions']):
        raise RuntimeError('Native match finished without a policy decision')
    return dict(case=case, arm=arm, model_sha256=asset['sha256'] if asset else None,
                outcome='draw' if not report['winner'] else 'win' if report['winner']==case['side'] else 'loss',
                reason=native['finish_reason'], seconds=native['seconds'], ticks=native['ticks'],
                native_steps=native['native_ground_steps'], physics=native['physics'],
                entry_sha256=report['entry_sha256'], roster=[(r['nation'],r['vehicle']) for r in report['entry'] if r['team']==1],
                teams=native['teams'], slots=native['slots'], actor=activity)


def summarize(games):
    result = {}
    for arm in sorted({g['arm'] for g in games}):
        rows = [g for g in games if g['arm']==arm]
        outcomes = Counter(g['outcome'] for g in rows)
        candidate = [g['teams'][str(g['case']['side'])] for g in rows]
        opponent = [g['teams'][str(3-g['case']['side'])] for g in rows]
        means = {k:sum(t[k] for t in candidate)/len(rows) for k in ('damage','shots','hits','kills','survivors','base_peak')}
        distance = sum(t['distance_m'] for g in rows for t in g['slots'][str(g['case']['side'])])
        result[arm] = dict(games=len(rows), wins=outcomes['win'], draws=outcomes['draw'], losses=outcomes['loss'],
                           mean_team=means, mean_distance_per_tank_m=distance/(7*len(rows)),
                           mean_opponent_damage=sum(t['damage'] for t in opponent)/len(rows),
                           finish_reasons=dict(Counter(g['reason'] for g in rows)),
                           total_native_steps=sum(g['native_steps'] for g in rows))
        actors = [g['actor']['counts'] for g in rows if g.get('actor')]
        if actors:
            result[arm]['visual_evidence'] = {
                field: sum(counts.get(field, 0) for counts in actors)
                for field in ('alive_seat_decisions', 'observed_viewports', 'observed_scope_crops',
                              'scope_contact_decisions', 'scope_contact_fire_requests')
            }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', nargs=2, action='append', metavar=('NAME','ACTOR_NPZ'), required=True)
    parser.add_argument('--maps', nargs='+', default=['fort','rudniki'])
    parser.add_argument('--seed', type=int, default=2026113001)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--with-stock-combat', action='store_true',
                        help='also evaluate each actor driving while the stock controller handles combat')
    parser.add_argument('--teacher-archive', type=Path, help='also evaluate the pinned Win-seeking teacher')
    args = parser.parse_args(argv)
    if args.workers < 1 or args.seed < 0 or len(set(args.maps)) != len(args.maps):
        parser.error('Use positive worker count, nonnegative seed, and distinct maps')
    game = resolve_resource_root(args.game).resolve()
    out = args.output.resolve()
    if out == game or out.is_relative_to(game):
        parser.error('Select an output directory outside game resources')
    models = {}
    for name, path in args.model:
        p = Path(path).resolve()
        if name in ('stock','teacher') or name.endswith('-stock-combat') or name in models or not re.fullmatch('[A-Za-z0-9_-]+',name):
            parser.error('Use distinct model names composed of letters, numbers, underscores and hyphens')
        models[name] = dict(path=str(p), sha256=digest(p))
        if args.with_stock_combat:
            models[name+'-stock-combat'] = dict(models[name], drive_only=True)
    if args.teacher_archive:
        from .neural_incumbent_teacher import POSITION, ROUTES
        from .neural_tank_room_demos import load_teacher
        archive = args.teacher_archive.resolve()
        load_teacher(archive)
        models['teacher'] = dict(teacher_archive=str(archive), position_sha256=POSITION, routes_sha256=ROUTES,
                                 sha256=hashlib.sha256(f'win-seeking/{POSITION}/{ROUTES}'.encode()).hexdigest())
    tasks = []
    for i, map_key in enumerate(args.maps):
        for lineup in (0,1):
            for side in (1,2):
                case = dict(map=map_key, seed=args.seed+i, lineup=lineup, side=side)
                tasks.extend((game, case, arm, asset) for arm, asset in models.items())
                if side == 1:  # The stock mirror is physically identical when only its scoring perspective changes.
                    tasks.append((game,case,'stock',None))
    source = Path(__file__).parent
    modules = ('neural_tank_rooms','neural_tank_room_view','neural_tank_game_hud','neural_tank_controls','neural_tank_policy',
               'bot_ai','arena','bot_elo_matches','bot_policy_evaluation')
    if args.with_stock_combat:
        modules += ('neural_tank_drive_controls',)
    if args.teacher_archive:
        modules += ('neural_tank_room_demos','bot_match_strategy','bot_capture_memory')
    protocol = dict(format='solbreaker-tank-headless-rooms-v1', game=str(game), models=models, maps=args.maps,
                    seed=args.seed, lineups=2, side_swap=True, opponent='stock', deterministic='argmax',
                    fast_hz=10, tactical_hz=1, actual_rgb_frames=0, checkpoints_frozen=True,
                    sources={k:digest(source/(k+'.py')) for k in modules})
    out.mkdir(parents=True,exist_ok=True)
    with _run_lock(out):
        plan = out/'protocol.json'
        if plan.exists() and json.loads(plan.read_bytes()) != protocol:
            raise ValueError('Output belongs to another protocol. Choose a fresh directory.')
        _save(plan,protocol)
        pending, games = [], {}
        for n, task in enumerate(tasks, 1):
            path = out/f'game-{n:03d}.json'
            if path.exists():
                row = json.loads(path.read_bytes())
                if row['arm']!=task[2] or row['case']!=task[1] or row['model_sha256']!=(task[3] or {}).get('sha256'):
                    raise ValueError('Cached game differs from the planned encounter')
                games[n]=row
            else:
                pending.append((n,task))
        def record(n, row):
            games[n]=row
            _save(out/f'game-{n:03d}.json',row)
            print(f"{len(games)}/{len(tasks)} {row['arm']} {row['case']} {row['outcome']}",flush=True)
        if args.workers==1:
            for n,task in pending:
                record(n,play(task))
        elif pending:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures={pool.submit(play,task):n for n,task in pending}
                for future in as_completed(futures):
                    record(futures[future],future.result())
        openings = {}
        for g in games.values():
            k = (g['case']['map'],g['case']['seed'],g['case']['lineup'])
            if openings.setdefault(k,g['entry_sha256'])!=g['entry_sha256']:
                raise RuntimeError('Paired controllers did not enter identical native openings')
        result = dict(protocol_sha256=digest(plan), native_rooms=len(games), independent_opening_blocks=len(args.maps),
                      summary=summarize([games[n] for n in sorted(games)]))
        _save(out/'results.json',result)
        print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
