"""Teacher demonstrations: stock bots in all 14 seats, seen through client-equivalent views.

The teacher is the simulator's stock bot (``bot_ai.BotDirector``). Every seat is
stock-controlled; ``TeacherRecorder`` builds a ``ClientView`` for each seat (what a
client in that seat would receive), observes it exactly as ``BlitzEnv`` observes a
policy seat, and converts what the stock bot did during the following 6-tick step
into our action heads:

=============  ==============================================================
``drive``      most frequent control flags over the step's 6 ticks
``target``     the bot's chosen target, if that enemy is visible to the seat's view
``cell/sub``   the bot's gun aim point, intersected with the target grid plane and
               rounded to the 48x48 pixel (clipped to the grid; ``aim_inside`` says
               whether it was inside)
``lead``       always the zero-lead bin (the stock bot aims at the target's position)
``look``       with no target: the aim direction relative to the hull (16 yaws x 3 pitches)
``fire``       the bot fired during the step
``shell``      the bot selected a shell during the step (slot + 1), else 0
``consumable`` the bot used a consumable during the step (slot + 1), else 0
=============  ==============================================================

The observation at step t is paired with the teacher's behaviour during step t, as
for a policy whose action at t is applied for the next 6 ticks. The fine shading in
the observation follows the target the teacher chose in the previous step, as it would
follow the policy's own previous target choice.

Demonstrations are stored as contiguous windows (``window`` steps every ``period``
steps, phase-shifted per seat) so a recurrent policy can be trained on sequences.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np

from .arena_factory import build_arena
from .client_view import ClientView, MAP_CHANNELS, vehicle_card
from .env import (ACTION_SIZES, DRIVE_FLAGS, LEAD_FORWARD, LEAD_SIDE, LOOK_PITCHES, LOOK_YAWS, SUB,
                  TICKS_PER_STEP, BlitzEnv)
from .shading import GRID, grid_for
from .shading_raster import FINE, RasterShader

HEADS = tuple(ACTION_SIZES)
ZERO_LEAD = (len(LEAD_FORWARD) // 2) * len(LEAD_SIDE) + len(LEAD_SIDE) // 2
DYNAMIC_MAP = (1, 2, 3, 4)            # self, allies, enemies_visible, enemies_last_known
STATIC_MAP = tuple(i for i in range(len(MAP_CHANNELS)) if i not in DYNAMIC_MAP)
INVALID = 255
FLAG_INDEX = {flags: i for i, flags in enumerate(DRIVE_FLAGS)}


def drive_index(flags):
    """Map stock-bot control flags (1 F, 2 B, 4 L, 8 R) to the drive head."""
    flags &= 15
    if flags & 3 == 3:          # forward and back cancel
        flags &= ~3
    if flags & 12 == 12:
        flags &= ~12
    return FLAG_INDEX.get(flags, 0)


def aim_pixel(grid, origin, point, n=FINE):
    """(row, col, inside) of the ray origin->point on the target grid plane."""
    o = np.asarray(origin, float)
    c = np.asarray(grid.center, float)
    normal = c - np.asarray(grid.origin, float)
    normal /= max(np.linalg.norm(normal), 1e-9)
    d = np.asarray(point, float) - o
    denom = float(np.dot(d, normal))
    if denom <= 1e-6:
        return n // 2, n // 2, False
    hit = o + d * (float(np.dot(c - o, normal)) / denom)
    x = float(np.dot(hit - c, grid.right)) / grid.width
    y = float(np.dot(hit - c, grid.up)) / grid.height
    col, row = math.floor((x + .5) * n), math.floor((.5 - y) * n)
    inside = 0 <= col < n and 0 <= row < n
    return min(max(row, 0), n - 1), min(max(col, 0), n - 1), inside


def look_index(own_yaw, origin, point):
    d = np.asarray(point, float) - np.asarray(origin, float)
    yaw = math.atan2(d[0], d[2]) - own_yaw
    step = math.tau / LOOK_YAWS
    yaw_index = int(round((yaw % math.tau) / step)) % LOOK_YAWS
    pitch = math.atan2(d[1], math.hypot(d[0], d[2]))
    pitch_index = int(np.argmin([abs(pitch - p) for p in LOOK_PITCHES]))
    return yaw_index * len(LOOK_PITCHES) + pitch_index


class TeacherRecorder(BlitzEnv):
    """All-stock 7v7 game; ``reset`` -> {seat: obs}; ``step()`` -> (obs, labels, done, info)."""

    def reset(self, seed, map_key, lineup=None, policy_seats=(), learner_seats=(), strategies=None):
        """``learner_seats`` (DAgger): seats driven by ``step(actions)`` instead of the stock
        bot. The stock bot still decides for them every decision tick; its decision is
        recorded as the label and then replaced by the learner's action. ``strategies``
        (e.g. ``{1: 'win-seeking-pilot', 2: 'win-seeking-pilot'}``) makes the teacher a scripted
        strategy bot instead of stock for those teams."""
        if self.match is not None:
            self.match.close()
        self.match = build_arena(self.game, map_key, seed, lineup, (), minutes=self.minutes,
                                 resources=self._map_resources(map_key), strategies=strategies,
                                 **self._variation())
        match, arena = self.match, self.match.arena
        cards = {eid: vehicle_card(*self._loadout(seat)) for seat, eid in match.seats.items()}
        self.seats = sorted(match.seats)
        self.views = {seat: ClientView(match, seat, cards, arena.terrain, match.resources.raster)
                      for seat in self.seats}
        self.shader = RasterShader(arena) if self.shading_enabled else None
        self.targets = {seat: None for seat in self.seats}
        self._enemy_memo = {}
        self._fine_memo = {}
        self.stats = Counter()
        self.learners = {match.seats[seat]: seat for seat in learner_seats}
        self._intent = {}                 # entity -> [flags, point] of the teacher's last decision
        self._teacher_fire = Counter()
        self._learner = {}                # entity -> (flags, point) applied every tick
        if self.learners:
            self._install_learner_hooks()
        return {seat: self._observe(seat) for seat in self.seats}

    def _install_learner_hooks(self):
        arena = self.match.arena
        director = arena.bot_director
        decide = director.step
        fire = arena._fire_vehicle
        learners = self.learners
        self._firing = False

        def step(now):
            due = {eid for eid in learners if arena.step_count % director.DECISION_TICKS == director.phases.get(eid)}
            targets = decide(now)
            for eid in learners:
                bot = arena.vehicles[eid]
                if eid in due or eid not in self._intent:
                    self._intent[eid] = [bot.flags & 15, bot.gun.point]
                applied = self._learner.get(eid)
                if applied is not None and bot.alive:
                    bot.flags = applied[0]
                    if applied[1] is not None:
                        bot.gun.set_point(applied[1], False)
            return targets

        def fire_vehicle(vehicle, now):
            if vehicle.entity_id in learners and not self._firing:
                self._teacher_fire[vehicle.entity_id] += 1      # the teacher would fire here
                return None
            return fire(vehicle, now)

        director.step = step
        arena._fire_vehicle = fire_vehicle

    def _apply_learner(self, seat, action):
        arena = self.match.arena
        eid = self.match.seats[seat]
        own = arena.vehicles[eid]
        if not own.alive or arena.finished_at:
            return
        view = self.views[seat]
        target = int(action.get('target', 0))
        target_entity = view.enemies[target - 1] if target else None
        if target_entity is not None and target_entity in view.visible_enemies():
            point = self.aim_point(own, arena.vehicles[target_entity], int(action.get('cell', 0)),
                                   int(action.get('lead', 0)), int(action.get('sub', 0)))
            self.targets[seat] = target_entity
        else:
            point = self.look_point(own, int(action.get('look', 0)))
            self.targets[seat] = None
        self._learner[eid] = (DRIVE_FLAGS[int(action.get('drive', 0))], point)
        own.flags = self._learner[eid][0]
        own.gun.set_point(point, False)
        if action.get('fire'):
            self._firing = True
            try:
                arena._fire_vehicle(own, arena.simulation_time)
            finally:
                self._firing = False

    def alive(self, seat):
        return self.match.arena.vehicles[self.match.seats[seat]].alive

    def step(self, actions=None, observe=None):
        """Advance one 6-tick step; observe only the seats in ``observe`` (default: all)."""
        match, arena = self.match, self.match.arena
        living = [seat for seat in self.seats if self.alive(seat)]
        flags = {seat: Counter() for seat in living}
        shots, shells, consumables = Counter(), {}, {}
        views = tuple(self.views.values())
        for seat, action in (actions or {}).items():
            if match.seats[seat] in self.learners:
                self._apply_learner(seat, action)
        self._teacher_fire.clear()

        def on_tick(events):
            for view in views:
                view.on_tick(events)
            for event in events:
                if event.kind == 'shot':
                    shots[event.actor] += 1
                elif event.kind == 'shell_selected':
                    shells[event.actor] = event.data.get('shell')
                elif event.kind == 'consumable_used':
                    consumables[event.actor] = event.data.get('ident')
            for seat in living:
                eid = match.seats[seat]
                current = self._intent[eid][0] if eid in self.learners and eid in self._intent else arena.vehicles[eid].flags
                flags[seat][current & 15] += 1

        started = time.perf_counter()
        match.advance(TICKS_PER_STEP, on_tick=on_tick)
        self.timings['ticks'] += time.perf_counter() - started
        labels = {seat: self._label(seat, flags[seat], shots, shells, consumables) for seat in living}
        started = time.perf_counter()
        observations = {seat: self._observe(seat) for seat in (self.seats if observe is None else observe)}
        self.timings['observe'] += time.perf_counter() - started
        self.timings['steps'] += 1
        done = bool(arena.finished_at)
        info = dict(tick=arena.step_count, winner=arena.winner if done else None,
                    finish_reason=arena.finish_reason if done else None)
        return observations, labels, done, info

    def _label(self, seat, flags, shots, shells, consumables):
        match, arena = self.match, self.match.arena
        entity = match.seats[seat]
        own = arena.vehicles[entity]
        view = self.views[seat]
        ai = arena.training_bots.get(entity)
        learner = entity in self.learners
        fired = self._teacher_fire[entity] if learner else shots[entity]
        label = dict(drive=drive_index(flags.most_common(1)[0][0]) if flags else 0, target=0,
                     cell=GRID * GRID // 2, sub=0, lead=ZERO_LEAD, look=0,
                     fire=int(fired > 0), shell=0, consumable=0, aim_inside=0)
        visible = view.visible_enemies() if own.alive else ()
        target = ai.target_id if ai is not None else None
        origin, direction = arena.shot_ray(own)
        point = self._intent[entity][1] if learner and entity in self._intent else own.gun.point
        if point is None:
            point = tuple(np.asarray(origin) + 300. * np.asarray(direction))
        if target is not None and target in visible:
            label['target'] = view.enemies.index(target) + 1
            grid = grid_for(arena, own, arena.vehicles[target])
            row, col, inside = aim_pixel(grid, origin, point)
            label['cell'] = (row // SUB) * GRID + col // SUB
            label['sub'] = (row % SUB) * SUB + col % SUB
            label['aim_inside'] = int(inside)
            if not learner:
                self.targets[seat] = target
        else:
            label['look'] = look_index(own.pose.yaw, origin, point)
            if not learner:
                self.targets[seat] = None
            if target is not None:
                self.stats['teacher_target_not_visible_to_view'] += 1
        if entity in shells and shells[entity] is not None:
            ordered = sorted(own.ammo_by_shell)
            if shells[entity] in ordered:
                label['shell'] = ordered.index(shells[entity]) + 1
        if entity in consumables:
            idents = [c.spec.ident if c is not None else None for c in own.consumables]
            if consumables[entity] in idents:
                label['consumable'] = idents.index(consumables[entity]) + 1
        return label


def _compact(obs):
    """Observation -> compact arrays (see ``expand``)."""
    shading = np.full((FINE, FINE), INVALID, np.uint8)
    if obs['shading_valid']:
        shading = obs['shading'].argmax(0).astype(np.uint8)
    enemy = obs['enemy_shading'].argmax(1).astype(np.uint8)
    enemy[~obs['enemy_shading_valid']] = INVALID
    dynamic = np.clip(np.round(obs['map'][list(DYNAMIC_MAP)] * 255), 0, 255).astype(np.uint8)
    return dict(own=obs['own'].astype(np.float16), allies=obs['allies'].astype(np.float16),
                enemies=obs['enemies'].astype(np.float16), enemy_mask=obs['enemy_mask'].astype(bool),
                local_terrain=obs['local_terrain'].astype(np.float16), map_dynamic=dynamic,
                shading=shading, enemy_shading=enemy)


def recording(step, seat_index, window, period, seats=14):
    return (step + seat_index * period // seats) % period < window


def collect_game(game, map_key, seed, lineup, out_path, *, window=64, period=192, minutes=7,
                 max_steps=None, env=None, learner=None, learner_seats=(), strategy=None):
    """Play one game and write its demonstration windows to ``out_path`` (.npz).

    Without ``learner`` every seat is the teacher: stock, or ``strategy`` (a scripted
    strategy name) on both teams. With ``learner`` (DAgger), the
    seats in ``learner_seats`` are driven by ``learner(step, {seat: obs}) -> {seat: action}``
    and labelled with the teacher's decision in the states the learner reaches; only
    learner seats are recorded then.
    """
    own_env = env is None
    env = env or TeacherRecorder(game, minutes=minutes, cache_resources=False)
    started = time.perf_counter()
    learner_seats = tuple(learner_seats) if learner is not None else ()
    try:
        strategies = {1: strategy, 2: strategy} if strategy else None
        obs = env.reset(seed, map_key, lineup, learner_seats=learner_seats, strategies=strategies)
        seats = env.seats
        index = {seat: i for i, seat in enumerate(seats)}
        static_map = obs[seats[0]]['map'][list(STATIC_MAP)].astype(np.float16)
        rows = {k: [] for k in ('own', 'allies', 'enemies', 'enemy_mask', 'local_terrain', 'map_dynamic',
                                'shading', 'enemy_shading')}
        meta = {k: [] for k in ('seat', 'step', 'window', 'team')}
        labels = {k: [] for k in (*HEADS, 'aim_inside')}
        window_of = {}
        step, done, info = 0, False, {}
        while not done and (max_steps is None or step < max_steps):
            recorded = learner_seats or seats
            pending = {seat: obs[seat] for seat in recorded
                       if seat in obs and env.alive(seat) and recording(step, index[seat], window, period)}
            moves = None
            if learner is not None:
                moves = learner(step, {seat: obs[seat] for seat in learner_seats if seat in obs and env.alive(seat)})
            following = sorted({seat for seat in recorded if recording(step + 1, index[seat], window, period)}
                               | set(learner_seats))
            obs, actions, done, info = env.step(moves, observe=following)
            for seat, o in pending.items():
                if seat not in actions:
                    continue
                key = (seat, (step + index[seat] * period // 14) // period)
                if key not in window_of:
                    window_of[key] = len(window_of)
                for k, v in _compact(o).items():
                    rows[k].append(v)
                meta['seat'].append(index[seat])
                meta['team'].append(seat[0])
                meta['step'].append(step)
                meta['window'].append(window_of[key])
                for k in labels:
                    labels[k].append(actions[seat][k])
            step += 1
        arrays = {k: np.stack(v) if v else np.zeros((0,)) for k, v in rows.items()}
        arrays.update({'meta_' + k: np.asarray(v, np.int32) for k, v in meta.items()})
        arrays.update({'label_' + k: np.asarray(v, np.int16) for k, v in labels.items()})
        arrays['static_map'] = static_map
        summary = dict(map=map_key, seed=seed, lineup={f'{t},{s}': list(v) for (t, s), v in env.match.lineup.items()},
                       steps=step, decisions=len(meta['seat']), windows=len(window_of), window=window,
                       period=period, winner=info.get('winner'), finish_reason=info.get('finish_reason'),
                       seconds=round(time.perf_counter() - started, 1), stats=dict(env.stats),
                       teacher='stock', learner_seats=[list(x) for x in learner_seats])
        arrays['summary'] = np.frombuffer(json.dumps(summary).encode(), np.uint8)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(out_path)
        return summary
    finally:
        if own_env:
            env.close()


def expand(arrays, i=None):
    """Compact arrays (one row or a batch) -> float observation tensors as ``BlitzEnv`` gives."""
    sl = slice(None) if i is None else i
    shading = arrays['shading'][sl]
    enemy = arrays['enemy_shading'][sl]
    return dict(own=arrays['own'][sl].astype(np.float32), allies=arrays['allies'][sl].astype(np.float32),
                enemies=arrays['enemies'][sl].astype(np.float32), enemy_mask=arrays['enemy_mask'][sl],
                local_terrain=arrays['local_terrain'][sl].astype(np.float32),
                map_dynamic=arrays['map_dynamic'][sl].astype(np.float32) / 255.,
                shading=shading, shading_valid=shading[..., 0, 0] != INVALID,
                enemy_shading=enemy, enemy_shading_valid=enemy[..., 0, 0] != INVALID)


def collect_task(game, map_key, seed, out_path, checkpoint=None, learner_team=1, window=64, period=192,
                 strategy=None):
    """One collection game (worker entry point for ``rl.pool``)."""
    learner, seats = None, ()
    if checkpoint:
        from .actor import PolicyActor
        # Same decoding as evaluation: greedy, with the drive head sampled (``evaluate --sample-heads
        # drive``); DAgger round 1 sampled every head.
        learner = PolicyActor.load(checkpoint, 'cpu', greedy=True, seed=seed, sample_heads=('drive',))
        seats = tuple((learner_team, s) for s in range(7))
    summary = collect_game(game, map_key, seed, None, out_path, window=window, period=period,
                           learner=learner, learner_seats=seats, strategy=strategy)
    return {k: summary[k] for k in ('map', 'seed', 'steps', 'decisions', 'winner', 'finish_reason', 'seconds')}


def main(argv=None):
    """Collect teacher (or DAgger) games in recycled, niced worker processes."""
    import argparse
    from .benchmark import CPU_FRACTION, worker_budget
    from .evaluate import TRAIN_MAPS
    from .pool import run_tasks
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument('--game', required=True)
    p.add_argument('--games', type=int, required=True)
    p.add_argument('--maps', nargs='+', default=list(TRAIN_MAPS))
    p.add_argument('--seed', type=int, default=500000)
    p.add_argument('--output', required=True, help='directory of per-game .npz files (resumable)')
    p.add_argument('--workers', type=int)
    p.add_argument('--cpu-fraction', type=float, default=CPU_FRACTION)
    p.add_argument('--window', type=int, default=64)
    p.add_argument('--period', type=int, default=192)
    p.add_argument('--checkpoint', help='DAgger: learner checkpoint driving one team (alternating)')
    p.add_argument('--strategy', help='scripted teacher strategy for both teams (default: stock)')
    args = p.parse_args(argv)
    workers = min(args.workers or worker_budget(args.cpu_fraction), worker_budget(args.cpu_fraction))
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i in range(args.games):
        map_key, seed = args.maps[i % len(args.maps)], args.seed + i
        path = out / f'{map_key}-{seed}.npz'
        if not path.exists():
            tasks.append(dict(game=args.game, map_key=map_key, seed=seed, out_path=str(path),
                              checkpoint=str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
                              learner_team=1 + i % 2, window=args.window, period=args.period,
                              strategy=args.strategy))
    print(json.dumps(dict(games=len(tasks), workers=workers, checkpoint=args.checkpoint, strategy=args.strategy)),
          flush=True)
    for task, result, error in run_tasks('solbreaker.rl.teacher:collect_task', tasks, workers):
        print(json.dumps(result if error is None else dict(error=error, map=task['map_key'], seed=task['seed'])),
              flush=True)


if __name__ == '__main__':
    main()
