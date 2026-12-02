"""Deploy a frozen categorical combat policy to NPCs in a real 7v7 Encounter."""
from hashlib import sha256
import os
from pathlib import Path


class _BotSeatView:
    """Present the room's current roster to the checkpoint with non-NPC rows masked."""

    def __init__(self, arena):
        self.arena = arena

    def __getattr__(self, key):
        return getattr(self.arena, key)

    def npc(self, eid):
        arena = self.arena
        return (eid in arena.training_bots and arena.vehicles[eid].account_id is None
                and eid not in arena.bot_director.direct_control_entities)

    @property
    def disabled_training_bots(self):
        excluded = {eid for eid in self.arena.vehicles if not self.npc(eid)}
        return excluded.union(self.arena.disabled_training_bots)


class RoomCombatPolicy:
    def __init__(self, arena, policy, sides, digest):
        from .neural_blitz_combat_room import Team

        self.arena = arena
        self.view = _BotSeatView(arena)
        self.sha256 = digest
        self.teams = {}
        for side in sides:
            if any(tank.team == side and self.view.npc(eid) for eid, tank in arena.vehicles.items()):
                team = Team(arena.bot_director, side, policy, None, True)
                team.arena = self.view
                self.teams[side] = team
        self.last_tick = None
        self.startup_metrics = dict(
            combat_roster_policy_sha256=digest,
            combat_roster_bot_seats={str(side): sum(self.controls(arena.vehicles[eid]) for eid in team.seats)
                                   for side, team in self.teams.items()},
        )

    @property
    def stats(self):
        stats = {}
        for side, team in self.teams.items():
            shots = sum(self.arena.vehicles[eid].shots for eid in team.seats if self.view.npc(eid))
            stats[str(side)] = dict(team.counts, native_shots=shots)
        return stats

    def controls(self, bot):
        return (bot.team in self.teams and self.view.npc(bot.entity_id)
                and bot.entity_id not in self.arena.disabled_training_bots)

    def sample(self, tick):
        from .neural_blitz_combat_room import _sample

        elapsed = tick * self.arena.STEP
        if self.last_tick == tick or elapsed >= self.arena.battle_seconds:
            return
        for team in self.teams.values():
            obs, mask, alive = team.observe(elapsed)
            team.actions, _, _ = _sample(team.policy, obs, mask, alive, None, True)
            # The regular submit gate needs the active decision interval. Live
            # inference retains one frame and collects no after-the-fact rewards.
            team.frames[:] = [dict(mask=mask)]
            team.counts['decisions'] += int(alive.sum())
            team.counts['visible_decisions'] += int(mask[:, 1:].any(axis=1).sum())
            team.counts['selections'] += int((team.actions > 0).sum())
        self.last_tick = tick

    def install(self):
        arena = self.arena
        director = arena.bot_director
        perceive = director._perceive
        choose = director._finisher_target
        fire = arena._fire_vehicle
        ticks_per_second = round(1/arena.STEP)

        def perceive_then_choose(due, now):
            # The frozen evaluator's zero-time decision precedes observation.
            if arena.started and self.last_tick is None:
                self.sample(0)
            result = perceive(due, now)
            if arena.started and arena.step_count % ticks_per_second == 0:
                self.sample(arena.step_count)
            return result

        def nominate(bot, ai, candidates, chosen, now):
            stock = choose(bot, ai, candidates, chosen, now)
            if self.controls(bot) and self.last_tick is not None:
                return self.teams[bot.team].nominate(bot, ai, stock)
            return stock

        def submit(bot, now):
            if self.controls(bot) and self.last_tick is not None:
                return self.teams[bot.team].submission(bot, now, fire)
            # Ordinary player input and the unselected team's stock bots.
            return fire(bot, now)

        director._perceive = perceive_then_choose
        director._finisher_target = nominate
        arena._fire_vehicle = submit


def attach_configured(arena):
    """Called only at real shared-room construction, before the first live tick."""
    path = os.environ.get('SOLBREAKER_COMBAT_ROSTER_POLICY')
    if not path:
        return None
    if (arena.solo or not arena.players or arena.room_mode != 'encounter'
            or arena.battle_mode != 'encounter' or arena.endless or arena.unlimited_lives
            or arena.unlimited_ammo or not arena.training_bots
            or len(arena.spawn_slots) != 14
            or set(arena.spawn_slots.values()) != {(side, slot) for side in (1, 2) for slot in range(7)}):
        return None
    if arena.bot_director is None:
        raise RuntimeError('Expected a built bot director before attaching the room combat policy')
    existing = getattr(arena, 'combat_roster_policy', None)
    if existing is not None:
        return existing
    selection = os.environ.get('SOLBREAKER_COMBAT_ROSTER_SIDE', 'both')
    if selection not in ('both', '1', '2'):
        raise ValueError('Select both, 1 or 2 for the combat roster policy')
    sides = (1, 2) if selection == 'both' else (int(selection),)
    view = _BotSeatView(arena)
    if not any(tank.team in sides and view.npc(eid) for eid, tank in arena.vehicles.items()):
        return None
    from .neural_blitz_combat_ppo import CombatPolicy
    with Path(path).open('rb') as stream:
        raw = stream.read((8 << 20) + 1)
    if len(raw) > (8 << 20):
        raise ValueError('Combat roster policy exceeds the checkpoint size limit')
    controller = RoomCombatPolicy(arena, CombatPolicy.from_bytes(raw, device='cpu'), sides, sha256(raw).hexdigest())
    controller.install()
    arena.combat_roster_policy = controller
    return controller
