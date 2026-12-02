"""Offline Encounter roster-choice environment. This module accepts no client connection.

One action per second by default: abstain or nominate a personally visible game
roster slot. A nomination remains subject to all the ordinary game checks.
Changing the nominated slot can change the stock controller's combat movement.
Abstaining leaves the stock movement and tracking decisions in place.
"""
from collections import Counter
import math

import numpy as np

from .bot_elo_matches import PolicySpec, run_game
from .neural_arena import _seats


TEAM_SIZE = 7
ACTION_DIM = 8
OBS_DIM = 26
SCHEMA = 'solbreaker-offline-blitz-roster-choice-v1'
EGO_FIELDS = ('alive', 'health_fraction', 'reload_clear', 'elapsed_fraction', 'allies_alive_fraction')
SLOT_FIELDS = ('personally_visible', 'visible_health_fraction', 'previous_nomination')
COUNTS = ('stock_submissions', 'passed_submissions', 'suppressed_wait', 'suppressed_stale',
          'accepted_submissions', 'selection_overrides', 'native_shots')


def _participant(policy):
    if isinstance(policy, PolicySpec):
        return policy, None
    if policy is None or isinstance(policy, str) and policy == 'stock':
        return PolicySpec('stock'), None
    if isinstance(policy, str):
        if policy not in ('wait', 'uniform'):
            raise ValueError('Choose stock, wait, uniform, a native checkpoint, or a game policy')
    elif not callable(getattr(policy, 'act', None)):
        raise ValueError('A game policy must provide act')
    return PolicySpec('roster-choice'), policy


def _sample(policy, obs, mask, alive, rng, deterministic):
    if policy is None or isinstance(policy, str) and policy == 'wait':
        return np.zeros(7, np.int64), np.zeros(7, np.float32), 0.
    if isinstance(policy, str):  # frozen uniform baseline, includes abstention
        actions = np.array([rng.choice(np.flatnonzero(row)) for row in mask])
        return actions, -np.log(mask.sum(1)).astype(np.float32), 0.
    action, logp, value = policy.act(obs, mask, alive, rng, deterministic=deterministic)
    action, logp, value = np.asarray(action), np.asarray(logp), np.asarray(value)
    if (action.shape != (7,) or action.dtype.kind not in 'iu' or (action >= 8).any()
            or (action < 0).any() or not mask[np.arange(7), action].all()):
        raise ValueError('Policy selected an unavailable roster slot')
    if (logp.shape != (7,) or not np.isfinite(logp).all() or value.shape != ()
            or not np.isfinite(value)):
        raise ValueError('Policy must return finite log probabilities and a scalar value')
    return action.astype(np.int64), logp.astype(np.float32), float(value)


class Team:
    """Own the categorical callback and its time-aligned evidence for one local team."""

    def __init__(self, director, side, policy, rng, deterministic):
        self.arena = director.arena
        self.side, self.policy = side, policy
        self.rng, self.deterministic = rng, deterministic
        self.seats = _seats(self.arena, side)
        self.rivals = _seats(self.arena, 3-side)
        self.slots = {eid: slot for slot, eid in enumerate(self.seats)}
        self.codes = {eid: slot+1 for slot, eid in enumerate(self.rivals)}
        self.actions = np.zeros(7, np.int64)
        self.frames = []
        self.health = []
        self.damage = []
        self.counts = Counter(dict.fromkeys(COUNTS, 0))
        self.first_submission = None

    def observe(self, elapsed):
        arena = self.arena
        obs = np.zeros((7, OBS_DIM), np.float32)
        mask = np.zeros((7, 8), bool)
        mask[:, 0] = True
        alive = np.array([arena.vehicles[e].alive and e not in arena.disabled_training_bots for e in self.seats])
        allies_alive = sum(arena.vehicles[e].alive for e in self.seats) / 7
        previous = self.actions if self.policy is not None or not self.frames else self.frames[-1]['teacher_actions']
        for i, eid in enumerate(self.seats):
            if not alive[i]:
                continue
            tank, ai = arena.vehicles[eid], arena.training_bots[eid]
            obs[i, :5] = (1, tank.health/tank.max_health, tank.ammo > 0 and not tank.reload_at,
                           min(1., elapsed/arena.battle_seconds), allies_alive)
            for rival in ai.visible:
                code = self.codes.get(rival)
                if code is None or rival not in ai.known:
                    continue
                other = arena.vehicles[rival]
                if not other.alive:
                    continue
                mask[i, code] = True
                start = 5 + 3*(code-1)
                obs[i, start:start+3] = (1, other.health/other.max_health, previous[i] == code)
        return obs, mask, alive

    def sample(self, elapsed):
        obs, mask, alive = self.observe(elapsed)
        actions, logp, value = _sample(self.policy, obs, mask, alive, self.rng, self.deterministic)
        self.actions = actions
        # Passive teacher: first game submission in this interval. A newly visible
        # slot outside the original mask cannot be used as a supervised label.
        teacher = np.where(mask[:, 1:].any(1), 0, -1).astype(np.int8)
        self.frames.append(dict(obs=obs, mask=mask, alive=alive, actions=actions, logp=logp,
                                values=value, timestamps=elapsed, teacher_actions=teacher))
        self.health.append(sum(max(0, self.arena.vehicles[e].health) for e in self.rivals))
        self.damage.append(sum(self.arena.vehicles[e].damage for e in self.seats))

    def nominate(self, bot, ai, stock):
        if self.policy is None:
            return stock
        action = self.actions[self.slots[bot.entity_id]]
        if action:
            eid = self.rivals[action-1]
            if eid in ai.visible and eid in ai.known and self.arena.vehicles[eid].alive:
                self.counts['selection_overrides'] += int(stock != eid)
                return eid
        # Stock may continue ordinary movement and tracking. submission() separately
        # gates every actual game command, including between director decisions.
        return stock

    def submission(self, bot, now, original):
        eid = bot.entity_id
        slot = self.slots[eid]
        ai = self.arena.training_bots[eid]
        target = ai.target_id
        code = self.codes.get(target)
        visible = (code is not None and target in ai.visible and target in ai.known
                   and self.arena.vehicles[target].alive)
        self.counts['stock_submissions'] += 1
        frame = self.frames[-1]
        if self.policy is None and frame['teacher_actions'][slot] == 0:
            frame['teacher_actions'][slot] = code if visible and frame['mask'][slot, code] else -1
        requested = int(self.actions[slot])
        permitted = self.policy is None or bool(requested and visible and requested == code)
        if self.first_submission is None:
            self.first_submission = dict(seconds=round(now-self.arena.started, 6), slot=slot,
                                         roster_action=code, authorized=permitted)
        if not permitted:
            self.counts['suppressed_wait' if not requested else 'suppressed_stale'] += 1
            return None
        self.counts['passed_submissions'] += 1
        before = bot.shots
        result = original(bot, now)
        self.counts['accepted_submissions'] += int(bot.shots > before)
        return result

    def finish(self, receipt):
        native = receipt['teams']
        own, other = native[str(self.side)], native[str(3-self.side)]
        hp = np.asarray([*self.health, other['health']], np.int32)
        credits = np.diff(np.asarray([*self.damage, own['damage']], np.int32))
        if hp[0] != other['initial_health'] or credits.min() < 0 or credits.sum() != own['damage']:
            raise RuntimeError('Native health or credited score timeline failed to reconcile')
        data = {key: np.asarray([row[key] for row in self.frames]) for key in self.frames[0]}
        data['values'] = data['values'].astype(np.float32)
        if self.policy is None:
            labels = data['teacher_actions']
            data['actions'] = np.maximum(labels, 0).astype(np.int64)
        else:
            data['teacher_actions'].fill(-1)
            labels = data['actions']
        data['teacher_valid'] = data['teacher_actions'] >= 0
        data['done'] = np.zeros(len(self.frames), bool)
        data['done'][-1] = True
        sampled = self.policy is not None and not isinstance(self.policy, str) and not self.deterministic
        data.update(credited_damage=credits, enemy_hp_remaining=hp, winner=receipt['winner'],
                    side=self.side, sampled=sampled)
        count = data['mask'][:, :, 1:].sum(2)
        multi_late = (count >= 2) & (data['timestamps'][:, None] >= 300)
        late = dict(multiple_rows=int(multi_late.sum()), multiple_wait=int((multi_late & (labels==0)).sum()),
                    multiple_select=int((multi_late & (labels>0)).sum()),
                    multiple_unknown=int((multi_late & (labels<0)).sum()))
        self.counts['native_shots'] = own['shots']
        stats = dict(**self.counts, sample_rows=int(data['alive'].sum()), opportunity_rows=int((count>0).sum()),
                     multiple_rows=int((count>=2).sum()), wait_choices=int(((count>0) & (labels==0)).sum()),
                     slot_choices=int(((count>0) & (labels>0)).sum()), first_submission=self.first_submission,
                     late=late)
        return stats, data


def collect_game(game, map_key, seed, lineup, side, policy, *, sample_seed=0, deterministic=False,
                 cadence=1., opponent_policy=None):
    """Run a complete native 7v7 game and return its scorecard and candidate arrays.

    Policy.act(obs[7,26], mask[7,8], alive[7], rng, deterministic=...) returns
    actions[7], logp[7], scalar value. Frozen neural opponents always play greedy.
    A stock arm observes the first real stock submission for each seat/interval.
    enemy_hp_remaining[T+1] and credited_damage[T] are post hoc team reward
    evidence, never actor inputs. credited_damage sums to native damage dealt.
    """
    if type(side) is not int or side not in (1, 2) or type(sample_seed) is not int or sample_seed < 0:
        raise ValueError('Choose side 1 or 2 and a nonnegative integer sampling seed')
    if (type(cadence) not in (int, float) or not math.isfinite(cadence) or not .1 <= cadence <= 30
            or not math.isclose(cadence*60, round(cadence*60), abs_tol=1e-8)):
        raise ValueError('Cadence must be 0.1 to 30 seconds on an exact 60 Hz boundary')
    candidate, actor = _participant(policy)
    opponent, rival = _participant(opponent_policy)
    teams = {}

    def start(director, entries):
        arena = director.arena
        if (arena.players or arena.step_count or arena.battle_mode != 'encounter'
                or len(entries) != 14 or set(arena.training_bots) != set(arena.vehicles)):
            raise RuntimeError('Roster choices require a fresh offline all-bot 7v7 Encounter room')
        ticks = round(cadence/arena.STEP)
        last_tick = round(arena.battle_seconds/arena.STEP)
        for team, participant, greedy in ((side, actor, deterministic), (3-side, rival, True)):
            rng = np.random.default_rng(np.random.SeedSequence([sample_seed, team]))
            teams[team] = Team(director, team, participant, rng, greedy)
            teams[team].sample(0.)
        perceive = director._perceive
        choose = director._finisher_target
        submit = arena._fire_vehicle

        def perceive_then_sample(due, now):
            perceive(due, now)
            tick = arena.step_count
            if 0 < tick < last_tick and tick % ticks == 0:
                for team in teams.values():
                    team.sample(tick * arena.STEP)

        def nominate(bot, ai, candidates, chosen, now):
            stock = choose(bot, ai, candidates, chosen, now)
            return teams[bot.team].nominate(bot, ai, stock)

        def gated_submit(bot, now):
            # In this offline Encounter, _training_bot_fire is the only caller
            # of _fire_vehicle. Independently scheduled group effects stay native.
            return teams[bot.team].submission(bot, now, submit)

        director._perceive = perceive_then_sample
        director._finisher_target = nominate
        arena._fire_vehicle = gated_submit

    receipt = run_game(game, map_key, seed, lineup, side, candidate, opponent, on_start=start)
    evidence = {team: controller.finish(receipt) for team, controller in teams.items()}
    outcome = 'draw' if receipt['winner'] == 0 else 'win' if receipt['winner'] == side else 'loss'
    receipt.update(schema=SCHEMA, case=dict(map=map_key, seed=seed, lineup=lineup, side=side), side=side,
                   outcome=outcome, sampled=evidence[side][1]['sampled'],
                   combat_activity={str(t): result[0] for t, result in evidence.items()})
    return receipt, evidence[side][1]
