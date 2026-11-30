"""Native seven-seat Encounter rollouts for a shared recurrent movement policy.

One actor row contains only that vehicle's HUD, the friendly minimap, its
personally observed opponents, and the movement destinations it can select.
Map X points east and Z points north. The critic receives the seven actor rows.
"""
from collections import Counter, deque
from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from .bot_elo_matches import PolicySpec, run_game
from .bot_orders import Order


OBS_DIM = 130
ACTION_DIM = 9
MEMORY_DIM = 192
TEAM_SIZE = 7
SCHEMA = 'solbreaker-neural-encounter-v1'
COMBAT_CONTROLLERS = ('stock', 'supplies')
DIRECTIONS = ('hold', 'north', 'northeast', 'east', 'southeast',
              'south', 'southwest', 'west', 'northwest')
EGO = ('alive', 'health_fraction', 'speed_over_20', 'yaw_sin', 'yaw_cos',
       'elapsed_fraction', 'flag_dx_over_256', 'flag_dz_over_256',
       'friendly_capture_fraction', 'opposing_capture_fraction', 'contested',
       'inside_flag', 'map_x', 'map_z', 'immobilized', 'visible_count_over_7')
ALLY = ('present', 'dx_over_256', 'dz_over_256', 'health_fraction', 'yaw_sin', 'yaw_cos')
RIVAL = ('visible', 'dx_over_256', 'dz_over_256', 'dy_over_32', 'range_over_350', 'age_over_quarter_second')
OPTION = ('available', 'dx_over_64', 'dz_over_64', 'dy_over_12')
MENU_OFFSET = len(EGO) + 6 * len(ALLY) + 7 * len(RIVAL)


def _reachable(nav, entity, position, blocked):
    """Select distinct nodes reached in a bounded breadth-first traversal of the ordinary directed chassis graph."""
    goals = [None] * ACTION_DIM
    goals[0] = position
    if nav is None:
        return goals
    start = nav.node(position)
    if start is None or start in blocked or not nav.actor_walkable(entity, start):
        return goals
    edges = nav._edges
    chassis = nav.actor_climb_edges.get(entity)
    ranks = [None] * ACTION_DIM
    frontier = deque([(start, 0)])
    visited = {start}
    for _ in range(160):
        if not frontier:
            break
        node, depth = frontier.popleft()
        if node != start:
            point = nav.point(node)
            dx, dz = point[0] - position[0], point[2] - position[2]
            sector = 1 + math.floor(math.atan2(dx, dz) / (math.pi / 4.) + .5) % 8
            angle = (sector - 1) * math.pi / 4.
            target_distance = min(36., nav.cell * 6.)
            rank = ((dx - math.sin(angle) * target_distance) ** 2
                    + (dz - math.cos(angle) * target_distance) ** 2, depth, node)
            if ranks[sector] is None or rank < ranks[sector]:
                goals[sector], ranks[sector] = point, rank
        if depth >= 7:
            continue
        mask = int(edges[node])
        if chassis is not None:
            mask &= int(chassis[node])
        for bit, (dx, dz, _) in enumerate(nav.NEIGHBOURS):
            other = node + nav._offsets[bit]
            if not mask & (1 << bit) or other in visited or other in blocked:
                continue
            if dx and dz and (node + dx in blocked or node + dz * nav.nx in blocked):
                continue
            if nav.actor_walkable(entity, other):
                visited.add(other)
                frontier.append((other, depth + 1))
    return goals


def _seats(arena, team):
    slots = [None] * TEAM_SIZE
    for eid, (side, slot) in arena.spawn_slots.items():
        if side == team:
            if not 0 <= slot < TEAM_SIZE or slots[slot] is not None:
                raise ValueError('Neural Encounter requires seven unique seats on each team')
            slots[slot] = eid
    if None in slots:
        raise ValueError('Neural Encounter requires both full seven-seat rosters')
    return slots


def observation_batch(director, team, now):
    """Return float32 observations, bool availability and float64 XYZ destinations in native seat order.

    Invalid destinations are zero-filled. Dead or disabled seats have only the
    hold mask; their observations are entirely zero. Ally slots follow spawn
    order (omitting self). Visible rivals are sorted by last observed distance.
    """
    if team not in (1, 2):
        raise ValueError('Select team one or two')
    a = director.arena
    nav = director.navigation
    seats = _seats(a, team)
    obs = np.zeros((TEAM_SIZE, OBS_DIM), np.float32)
    masks = np.zeros((TEAM_SIZE, ACTION_DIM), bool)
    goals = np.zeros((TEAM_SIZE, ACTION_DIM, 3), np.float64)
    masks[:, 0] = True
    flag = a.base_capture.point
    scores, contested = a.base_capture.view()
    xmin, zmin, xmax, zmax = a.map_spec.bounds

    for slot, entity in enumerate(seats):
        tank, ai = a.vehicles[entity], a.training_bots.get(entity)
        if ai is None or not tank.alive or entity in a.disabled_training_bots:
            continue
        position = tank.pose.position
        x, y, z = position
        seen = []
        for eid in ai.visible:
            if eid in ai.known:
                point, stamp = ai.known[eid]
                seen.append((math.hypot(point[0]-x, point[2]-z), eid, point, stamp))
        seen.sort()
        obs[slot, :16] = (
            1., tank.health / tank.max_health, tank.speed / 20.,
            math.sin(tank.pose.yaw), math.cos(tank.pose.yaw),
            (now - a.started) / a.battle_seconds, (flag.position[0]-x)/256., (flag.position[2]-z)/256.,
            scores[team-1]/100., scores[2-team]/100., contested, flag.contains(position),
            2.*(x-xmin)/(xmax-xmin)-1., 2.*(z-zmin)/(zmax-zmin)-1.,
            director.traffic.immobilized(tank), len(seen)/7.)
        i = len(EGO)
        for friend in seats:
            if friend == entity:
                continue
            other = a.vehicles[friend]
            if other.alive:
                p = other.pose.position
                obs[slot, i:i+6] = (1., (p[0]-x)/256., (p[2]-z)/256.,
                                    other.health/other.max_health, math.sin(other.pose.yaw), math.cos(other.pose.yaw))
            i += 6
        for distance, _, p, stamp in seen[:TEAM_SIZE]:
            obs[slot, i:i+6] = (1., (p[0]-x)/256., (p[2]-z)/256., (p[1]-y)/32.,
                                distance/350., max(0., now-stamp)/.25)
            i += 6
        blocked = frozenset(cell for cell, until in ai.route_bad_cells.items() if until > now)
        options = _reachable(nav, entity, position, blocked)
        for j, destination in enumerate(options):
            if destination is None:
                continue
            masks[slot, j] = True
            goals[slot, j] = destination
            k = MENU_OFFSET + len(OPTION) * j
            obs[slot, k:k+4] = (1., (destination[0]-x)/64., (destination[2]-z)/64., (destination[1]-y)/12.)
    np.clip(obs, -2., 2., out=obs)
    return obs, masks, goals


class ScriptedPolicy:
    """A deterministic comparator choosing the reachable option closest to the public flag."""
    def act(self, obs, mask, memory, rng, deterministic=False, *, alive=None):
        del rng, deterministic, alive
        options = obs[:, MENU_OFFSET:].reshape(TEAM_SIZE, ACTION_DIM, 4)
        error = obs[:, None, 6:8] * 4. - options[:, :, 1:3]
        distances = np.where(mask, np.sum(error * error, axis=2), np.inf)
        actions = distances.argmin(axis=1)
        actions[obs[:, 11] > .5] = 0
        zeros = np.zeros(TEAM_SIZE, np.float32)
        return actions, zeros, zeros, memory


class TeamController:
    def __init__(self, director, team, policy, rng, deterministic, cadence, *, record):
        self.director, self.team, self.policy = director, team, policy
        self.rng, self.deterministic, self.cadence = rng, deterministic, cadence
        self.record = record
        self.slots = _seats(director.arena, team)
        self.orders = {}
        self.actions = {}
        self.next_decision = director.arena.started
        self.memory = np.zeros((TEAM_SIZE, MEMORY_DIM), np.float32)
        self.frames = []
        self.stats = Counter()
        self.by_action = [0] * ACTION_DIM
        self.visible_origins = {}
        self.visible_displacement = 0.

    def step(self, now):
        if now + 1e-8 < self.next_decision:
            return
        self.next_decision += self.cadence
        obs, mask, goals = observation_batch(self.director, self.team, now)
        alive = obs[:, 0].astype(bool)
        self.memory[~alive] = 0.
        actions, logp, values, memory = self.policy.act(
            obs, mask, self.memory, self.rng, deterministic=self.deterministic, alive=alive)
        actions = np.asarray(actions)
        if (actions.shape != (TEAM_SIZE,) or not np.issubdtype(actions.dtype, np.integer)
                or np.any(actions < 0) or np.any(actions >= ACTION_DIM)
                or not np.all(mask[np.arange(TEAM_SIZE), actions])):
            raise ValueError('Policy selected an unavailable native movement destination')
        logp = np.asarray(logp, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        self.memory = np.asarray(memory, dtype=np.float32).copy()
        if (logp.shape != (TEAM_SIZE,) or self.memory.shape != (TEAM_SIZE, MEMORY_DIM)
                or len(values) not in (1, TEAM_SIZE) or not np.all(np.isfinite(values))
                or not np.all(np.isfinite(logp)) or not np.all(np.isfinite(self.memory))):
            raise ValueError('Policy returned invalid native rollout values or memory')
        living_values = values[alive] if len(values) == TEAM_SIZE else values
        if not len(living_values):
            living_values = values[:1]
        if not np.allclose(living_values, living_values[0], atol=1e-6):
            raise ValueError('Rollout requires a single centralized team value')
        if self.record:
            self.frames.append((obs, mask, actions.astype(np.int64), logp.copy(), alive, living_values[0]))
        self.stats['batches'] += 1
        self.stats['alive_decisions'] += int(alive.sum())
        self.stats['multiple_options'] += int(np.count_nonzero(alive & (mask.sum(axis=1)>1)))
        self.orders.clear()
        self.actions.clear()
        for i, eid in enumerate(self.slots):
            if alive[i]:
                action = int(actions[i])
                self.by_action[action] += 1
                self.actions[eid] = action
                self.orders[eid] = Order('neural_move' if action else 'neural_hold',
                                         tuple(goals[i, action]), 1.)

    def order(self, bot, seen):
        order = self.orders.get(bot.entity_id)
        if order is not None and seen:
            self.stats['visible_order_ticks'] += 1
        return order

    def observe_drive(self, bot, ai):
        eid = bot.entity_id
        if eid not in self.orders or not ai.visible:
            self.visible_origins.pop(eid, None)
            return
        self.stats['visible_drive_ticks'] += 1
        if self.actions[eid]:
            self.stats['visible_move_orders'] += 1
            if bot.flags & (ai.FORWARD | ai.REVERSE):
                self.stats['visible_movement_inputs'] += 1
            position = bot.pose.position
            previous = self.visible_origins.get(eid)
            if previous is not None:
                self.visible_displacement += math.hypot(position[0]-previous[0], position[2]-previous[2])
            self.visible_origins[eid] = position
        else:
            self.visible_origins.pop(eid, None)

    def activity(self):
        return dict(**self.stats, action_counts=self.by_action, visible_move_distance_m=round(self.visible_displacement, 4))

    def trajectory(self, winner):
        obs, mask, actions, logp, alive, values = map(np.stack, zip(*self.frames))
        rewards = np.zeros(len(obs), np.float32)
        rewards[-1] = .05 if winner == 0 else float(winner == self.team)
        done = np.zeros(len(obs), bool)
        done[-1] = True
        return dict(obs=obs, mask=mask, actions=actions, logp=logp, alive=alive,
                    values=values, rewards=rewards, done=done,
                    initial_memory=np.zeros((TEAM_SIZE, MEMORY_DIM), np.float32))


def _participant(player, base, default_name, combat_controller):
    from .bot_match_strategy import MatchStrategy

    if isinstance(player, PolicySpec):
        if base is not None:
            raise ValueError('Specify each nonneural checkpoint only once')
        return player, None
    if isinstance(player, str):
        if player == 'scripted':
            player = ScriptedPolicy()
        elif player == 'stock':
            return base or PolicySpec('stock'), None
        else:
            if player not in MatchStrategy.VARIANTS or base is not None:
                raise ValueError('Unknown or conflicting nonneural checkpoint')
            return PolicySpec(player, tactical=player), None
    if not callable(getattr(player, 'act', None)):
        raise ValueError('Expected a neural policy, scripted policy, or native checkpoint')
    underlying = base or PolicySpec(default_name)
    if underlying.capture_route is not None:
        raise ValueError('A movement policy needs exclusive ownership of its selected driving destination')
    if combat_controller == 'supplies' and underlying.tactical is None:
        underlying = replace(underlying, tactical=MatchStrategy.SUPPLIES_ONLY)
    return underlying, player


def collect_game(game, map_key, seed, lineup, learner_side, learner_policy, opponent='stock', *,
                 sample_seed=0, deterministic=False, decision_seconds=4., learner_base=None, opponent_base=None,
                 combat_controller='stock'):
    """Play a native room with terminal team rewards of 1/.05/0 for win/draw/loss.

    'supplies' enables existing item/shell controls on neural and scripted teams
    that have no explicit tactical strategy. Native opponents keep their supplied specs.
    """
    if not isinstance(combat_controller, str) or combat_controller not in COMBAT_CONTROLLERS:
        raise ValueError('Choose stock or supplies as the combat controller')
    if (isinstance(decision_seconds, bool) or not math.isfinite(decision_seconds)
            or not 1 <= decision_seconds <= 60):
        raise ValueError('Choose a neural decision cadence between one and sixty seconds')
    first, actor = _participant(learner_policy, learner_base, 'neural', combat_controller)
    second, rival = _participant(opponent, opponent_base, 'neural-opponent', combat_controller)
    controllers = {}
    def start(director, entries):
        del entries
        for side, policy in ((learner_side, actor), (3-learner_side, rival)):
            if policy is None:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([sample_seed, side]))
            controller = TeamController(director, side, policy, rng, deterministic, decision_seconds, record=side==learner_side)
            director.neural_teams[side] = controllers[side] = controller
            controller.step(director.arena.started)
    receipt = run_game(Path(game), map_key, seed, lineup, learner_side, first, second, on_start=start)
    receipt['neural'] = {str(side): ctrl.activity() for side, ctrl in controllers.items()}
    receipt['neural_schema'] = SCHEMA
    receipt['combat_controller'] = combat_controller
    activity = receipt['activity']
    receipt['combat_supplies'] = {
        str(team): dict(tactical=spec.tactical, consumable_uses=dict(activity['consumable_uses'][team]),
                        shell_switches=activity['tactical'].get(team, {}).get('shell_switches', 0))
        for team, spec in ((learner_side, first), (3 - learner_side, second))
    }
    return receipt, (controllers[learner_side].trajectory(receipt['winner']) if actor is not None else {})


def opening_observations(game, map_key, seed, lineup, side, *, map_spec=None):
    """Build an ordinary equipped room and return its zero-tick observations. No game is played."""
    class Complete(Exception):
        pass
    result = {}
    def started(director, entries):
        obs, mask, goals = observation_batch(director, side, director.arena.started)
        result.update(entry=entries, obs=obs, mask=mask, goals=goals)
        raise Complete
    try:
        run_game(Path(game), map_key, seed, lineup, side, PolicySpec('first'), PolicySpec('second'),
                 on_start=started, map_spec=map_spec)
    except Complete:
        return result
    raise RuntimeError('Native room did not initialize its first observations')
