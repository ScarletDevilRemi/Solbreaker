"""Headless, seeded 7v7 Tier X Encounter arenas for the stage 0 environment.

This is a minimal port of the room set-up in ``feat/player-view-learning``
(``bot_policy_evaluation.run_match`` and ``bot_elo_matches.run_game``). Only
the steps needed to build and step one game are kept, each re-checked here:

* map resources: ``load_map_spec`` -> ``MapTerrain`` -> ``CollisionScene.prepare``;
* the 14 vehicles: top-configuration Tier X stock recipes (``bot_roster._bot_vehicle``),
  the XML ``defaultPortion`` shell rack (``VehicleDefinition.inventory``), no optional
  devices or provisions, and three consumables;
* policy seats are real arena accounts (``Player`` objects), so every input goes through
  ``battle.dispatch_input``; every other seat is a stock ``TrainingBot`` driven by
  the ``BotDirector``;
* the room clock starts at 10 s and advances one fixed 1/60 s tick per call, with
  ``result_id`` derived from (map, seed) so every arena RNG stream is seeded.

Nothing here imports from the learning branch.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from functools import lru_cache
from hashlib import sha256
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace
import struct

from ..arena import Arena
from ..battle import dispatch_input
from ..bot_ai import BotDirector, TrainingBot
from .module_volumes import configure_scene
from ..bot_roster import BOT_SCENE_FIELDS, TOP, BotVehicle, _bot_vehicle, vehicle_class
from ..collision import CollisionScene
from ..consumables import ConsumableState, resolve_loadout
from ..loadout_effects import apply_definition
from ..map_catalog import load_map_spec
from ..sim_native import runtime_status
from ..terrain import MapTerrain
from ..training_config import RoomBattleSettings

TEAM_SIZE = 7
START_CLOCK = 10.
STEP = Arena.STEP

# Ordinary Tier X research vehicles whose guns carry standard, premium and HE
# shells (the same pools the Elo runs used), so the shell-switch action matters.
MEDIUMS = (('japan', 'ST_B1'), ('ussr', 'Object_140'), ('germany', 'Leopard1'), ('usa', 'M48A1'))
HEAVIES = (('ussr', 'IS-7'), ('ussr', 'IS-4'), ('germany', 'E-100'), ('germany', 'Maus'))
DESTROYERS = (('usa', 'T110E4'), ('usa', 'T110E3'), ('ussr', 'Object268'))
LIGHTS = (('uk', 'GB_Vickers_Light_105'), ('ussr', 'R132_T100LT'))
CONSUMABLES = ('berserk', 'largeRepairkit', 'largeRecoverkit')
# Standard competitive Tier X equipment (one choice per preset slot; every lineup tank
# has the same 9-slot preset). Tank destroyers take the camouflage net instead of optics.
EQUIPMENT = ('rammer', 'improvedBattleCompartment', 'coatedOptics', 'enhancedAimDrives', 'highQualityAssembly',
             'improvedControls', 'aimingStabilizer', 'toolbox', 'perfectEquipment')
TD_EQUIPMENT = EQUIPMENT[:2] + ('camouflageNet',) + EQUIPMENT[3:]
# Provisions: the nation's improved ration, improved fuel and the protective kit
# (safety_set: installable, but its effect is not modelled by the server yet).
NATIONAL_FOOD = ('ration', 'chocolate', 'cocacola', 'ration_japan', 'ration_uk', 'ration_china')

# Client RPC kinds (arena_commands.decode_input).
RPC_READY, RPC_CONTROL, RPC_AIM_POINT, RPC_AIM_ANGLES = 135, 145, 149, 148
RPC_FIRE, RPC_SELECT_SHELL, RPC_CONSUMABLE = 138, 147, 20


def default_lineup(seed):
    """Mirrored seeded draw: 2 mediums, 2 heavies, 1 TD, 1 light, 1 medium per team."""
    if type(seed) is not int or seed < 0:
        raise ValueError('Expected a nonnegative integer seed')

    def order(pool):
        return sorted(pool, key=lambda tank: sha256(
            f'solbreaker-stage0-lineup-v1/{seed}/{tank[0]}/{tank[1]}'.encode()).digest())

    mid, heavy = order(MEDIUMS), order(HEAVIES)
    team = (mid[0], heavy[0], heavy[1], mid[1], order(DESTROYERS)[0], order(LIGHTS)[0], mid[2])
    return {(t, slot): tank for t in (1, 2) for slot, tank in enumerate(team)}


@dataclass(frozen=True)
class Loadout:
    definition: object
    shells: tuple          # (compact id, count, ...) from the XML defaultPortion
    consumables: tuple     # ConsumableSpec x3
    vehicle_class: str | None


@lru_cache(maxsize=64)
def tier_x_loadout(game, nation, name):
    definition = _bot_vehicle(Path(game), nation, name, TOP)
    if definition is None or definition.tier != 10:
        raise ValueError(f'Expected a supported Tier X vehicle: {nation}/{name}')
    shells = tuple(definition.inventory['shells'])
    if sum(shells[1::2]) != definition.weapon.ammo or len(shells) < 2:
        raise ValueError(f'Stock shell rack does not fill the gun: {nation}/{name}')
    loadout = equipment_loadout(Path(game), definition)
    definition = apply_definition(Path(game), definition, loadout)
    specs = tuple(resolve_loadout(Path(game), definition, loadout))
    if any(spec is None for spec in specs):
        raise ValueError(f'Consumables are not available for {nation}/{name}')
    return Loadout(definition, shells, specs, vehicle_class(Path(game), definition))


@lru_cache(maxsize=256)
def any_loadout(game, nation, name):
    """A stock loadout for any tier (replay scenes): top configuration, the XML shell rack, the
    same equipment and consumables as ``tier_x_loadout`` where the vehicle accepts them."""
    definition = _bot_vehicle(Path(game), nation, name, TOP)
    if definition is None:
        raise ValueError(f'Unsupported vehicle: {nation}/{name}')
    shells = tuple(definition.inventory['shells'])
    try:
        loadout = equipment_loadout(Path(game), definition)
        definition = apply_definition(Path(game), definition, loadout)
        specs = tuple(resolve_loadout(Path(game), definition, loadout))
    except (ValueError, KeyError, IndexError):
        specs = (None,)
    if any(spec is None for spec in specs):
        specs = tier_x_loadout(game, *MEDIUMS[0]).consumables
    return Loadout(definition, shells, specs, vehicle_class(Path(game), definition))


def equipment_loadout(game, definition):
    """Equipment, provisions and consumables for one stock Tier X seat."""
    from ..catalog import load_catalog
    from ..loadouts import COMPATIBLE
    catalog = load_catalog(game)
    allowed = {p.tag for p in catalog.provisions if catalog.provision_compatibility(
        p.ident, definition.nation, definition.name, clip=definition.weapon.clip) == COMPATIBLE}
    food = next((tag for tag in NATIONAL_FOOD if tag in allowed), None)
    provisions = tuple(tag for tag in (food, 'improved_fuel', 'safety_set') if tag in allowed)
    provisions += (None,) * (3 - len(provisions))
    devices = TD_EQUIPMENT if vehicle_class(game, definition) == 'AT-SPG' else EQUIPMENT
    return dict(devices=list(devices), unlocked=511, provisions=list(provisions), consumables=list(CONSUMABLES))


class MapResources:
    """Terrain and map collision scene for one map, reusable across seeds in a process."""

    def __init__(self, game, map_key, modules='authored'):
        from .module_volumes import AuthoredVolumes
        self.game = Path(game)
        # Internal module source (engine, ammo rack, fuel, crew): see module_volumes.
        self.modules = AuthoredVolumes() if modules == 'authored' else modules
        self._module_settings = {}
        self.spec = load_map_spec(self.game, map_key)
        self.terrain = MapTerrain(self.game, self.spec)
        if any(len(spawns) < TEAM_SIZE for spawns in self.spec.team_spawns):
            raise ValueError(f'Map {map_key} has fewer than seven spawns per team')
        anchor = tier_x_loadout(self.game, *MEDIUMS[0]).definition
        self.scene = CollisionScene(self.game, anchor, self.spec, terrain=self.terrain)
        self.scene.prepare(self.terrain)
        self._vehicle_scenes = {}

    def vehicle_scene(self, definition):
        scene = self._vehicle_scenes.get(definition)
        if scene is None:
            scene = self.scene.for_vehicle(self.game, definition)
            configure_scene(scene, self.game, self.modules)
            scene.prepare(self.terrain)
            self._vehicle_scenes[definition] = scene
        return scene

    @property
    def raster(self):
        """Static client-local map layers (cover, foliage, water, blocked); built once."""
        raster = getattr(self, '_raster', None)
        if raster is None:
            from .map_raster import MapRaster
            raster = self._raster = MapRaster(self.scene, self.terrain)
        return raster

    def module_settings(self, definition):
        """Internal-module scene fields for a stock bot of this type (same as a policy seat)."""
        settings = self._module_settings.get(definition)
        if settings is None:
            source = SimpleNamespace(definition=definition, armor=SimpleNamespace(health=definition.health))
            configure_scene(source, self.game, self.modules)
            settings = self._module_settings[definition] = {name: getattr(source, name) for name in BOT_SCENE_FIELDS}
        return settings

    def close(self):
        for scene in self._vehicle_scenes.values():
            scene.close()
        self._vehicle_scenes.clear()
        self.scene.close()


def _canonical(value):
    """A deterministic, address-free rendering of event payloads."""
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return [[_canonical(k), _canonical(v)] for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))]
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(v) for v in value), key=repr)
    if is_dataclass(value):
        return [type(value).__name__] + [[f.name, _canonical(getattr(value, f.name))] for f in fields(value)]
    return type(value).__name__


class HeadlessArena:
    """One running game. ``seats`` maps (team, slot) -> entity id."""

    def __init__(self, arena, map_key, seed, seats, accounts, lineup, policy_seats, resources, owns_resources):
        self.arena = arena
        self.map_key, self.seed = map_key, seed
        self.seats = seats
        self.accounts = accounts          # policy seat -> account id
        self.lineup = lineup
        self.policy_seats = policy_seats
        self.resources = resources
        self._owns_resources = owns_resources
        self.entity_seat = {eid: seat for seat, eid in seats.items()}
        self.event_hash = sha256()
        self.event_count = 0
        self.closed = False

    @property
    def now(self):
        return self.arena.simulation_time

    @property
    def tick(self):
        return self.arena.step_count

    @property
    def finished(self):
        return bool(self.arena.finished_at)

    def advance(self, ticks=1, on_tick=None):
        """Run up to ``ticks`` fixed steps (fewer if the game ends). Returns the drained events.

        ``on_tick(events)`` is called after every fixed step with that step's events,
        which is when the server would format and send them to clients.
        """
        arena = self.arena
        drained = []
        for _ in range(ticks):
            if arena.finished_at:
                break
            target = arena.step_count + 1
            arena.step(arena.started + target * STEP)
            if arena.step_count != target:
                raise RuntimeError(f'Fixed tick {target} was skipped')
            events = arena.drain_events()
            for event in events:
                self.event_hash.update(repr((target, event.kind, event.actor, event.target,
                                             _canonical(event.data))).encode())
            self.event_count += len(events)
            drained.extend(events)
            if on_tick is not None:
                on_tick(events)
        return drained

    # -- client input path -------------------------------------------------
    def send(self, seat, kind, body=b''):
        """Deliver one client RPC for a policy seat through ``battle.dispatch_input``."""
        account = self.accounts[seat]
        dispatch_input(self.arena, account, kind, body, now=self.arena.last_tick)

    def send_control(self, seat, flags):
        self.send(seat, RPC_CONTROL, struct.pack('<H', flags & 0xffff))

    def send_aim_point(self, seat, point):
        self.send(seat, RPC_AIM_POINT, struct.pack('<3f', *point))

    def send_aim_angles(self, seat, yaw, pitch):
        self.send(seat, RPC_AIM_ANGLES, struct.pack('<2f', yaw, pitch))

    def send_fire(self, seat):
        self.send(seat, RPC_FIRE)

    def send_select_shell(self, seat, shell_id, setting=0):
        self.send(seat, RPC_SELECT_SHELL, struct.pack('<BI', setting, shell_id))

    def send_consumable(self, seat, ident):
        # Blob: one length byte for a short blob (mercury.read_blob), empty here.
        body = struct.pack('<IH', self.seats[seat], ident) + b'\x00'
        self.send(seat, RPC_CONSUMABLE, body)

    # -- summaries ---------------------------------------------------------
    def state_digest(self):
        rows = []
        for seat in sorted(self.seats):
            v = self.arena.vehicles[self.seats[seat]]
            rows.append((seat, _canonical(tuple(v.pose.position)), repr(v.pose.yaw), v.health, v.alive,
                         v.shots, v.hits, v.damage, v.kills, _canonical(dict(v.ammo_by_shell))))
        arena = self.arena
        rows.append((arena.step_count, arena.winner, arena.finish_reason,
                     _canonical(arena.base_capture.totals) if arena.base_capture else None))
        return sha256(repr(rows).encode()).hexdigest()

    def result(self):
        arena = self.arena
        teams = {}
        for team in (1, 2):
            tanks = [arena.vehicles[eid] for seat, eid in self.seats.items() if seat[0] == team]
            teams[team] = dict(damage=sum(v.damage for v in tanks), kills=sum(v.kills for v in tanks),
                               survivors=sum(v.alive for v in tanks), shots=sum(v.shots for v in tanks))
        return dict(map=self.map_key, seed=self.seed, winner=arena.winner, finish_reason=arena.finish_reason,
                    ticks=arena.step_count, seconds=arena.step_count * STEP, teams=teams,
                    events=self.event_count, event_sha256=self.event_hash.hexdigest(),
                    state_sha256=self.state_digest(),
                    physics=runtime_status(arena.world, arena.drive_workers)['ground_physics'])

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.arena.close()
        finally:
            if self._owns_resources:
                self.resources.close()


def _validate_seats(lineup, policy_seats):
    expected = {(team, slot) for team in (1, 2) for slot in range(TEAM_SIZE)}
    if set(lineup) != expected:
        raise ValueError('Lineup must name a vehicle for all fourteen (team, slot) seats')
    policy = frozenset(policy_seats)
    if not policy <= expected:
        raise ValueError('Unknown policy seat')
    for team in (1, 2):
        slots = sorted(slot for t, slot in policy if t == team)
        # Arena accounts take a team's first spawn slots, so policy seats must be a prefix.
        if slots != list(range(len(slots))):
            raise ValueError('Policy seats must be the first slots of their team (0..k-1)')
    return policy


def build_arena(game, map_key, seed, lineup=None, policy_seats=(), *, minutes=7, resources=None, modules='authored',
                strategies=None, swap_spawns=False, seeded_noise=False, loadouts=None):
    """Construct and start one deterministic game.

    ``lineup`` maps every (team, slot) to (nation, vehicle); ``policy_seats`` are the
    seats driven through the client input path. ``resources`` may be a cached
    ``MapResources`` for the same map (it is then not closed with the game).
    ``modules`` selects the internal module source when ``resources`` is not given:
    ``'authored'`` (default, approximate volumes), ``None`` (no internal modules), or a
    ``module_volumes`` source such as ``ManifestVolumes``.
    ``strategies`` optionally selects a scripted Encounter strategy for the stock bots
    of a team, e.g. ``{1: 'win-seeking-pilot'}`` (see ``solbreaker.bot_match_strategy``);
    the default None leaves every bot stock. The same can be done after construction
    with ``match.arena.bot_director.set_match_strategy(...)``.

    ``swap_spawns``: the map's first spawn set ("allies") normally goes to team 1. True gives
    it to team 2; ``'seeded'`` picks per (map, seed) with probability 1/2, so in a set of
    games each team sees both spawn sets (the live game assigns them either way).
    ``seeded_noise``: stock bots draw aim noise from ``Random(entity_id)``, the same stream in
    every game. True seeds each bot's streams from (map, seed, entity) instead. Both default
    off, which keeps the stock determinism hashes.
    """
    game = Path(game)
    os.environ.setdefault('SOLBREAKER_SIM_WORKERS', '0')   # no timing-dependent drive replicas
    if type(seed) is not int or seed < 0:
        raise ValueError('Expected a nonnegative integer seed')
    lineup = dict(default_lineup(seed) if lineup is None else lineup)
    policy = _validate_seats(lineup, policy_seats)
    # ``loadouts`` (seat -> Loadout) replaces the Tier X stock loadouts (replay scenes only).
    loadouts = loadouts or {seat: tier_x_loadout(game, *tank) for seat, tank in lineup.items()}
    owns = resources is None
    if owns:
        resources = MapResources(game, map_key, modules)
    elif resources.spec.key != map_key:
        raise ValueError('Cached map resources belong to another map')
    swapped = spawns_swapped(map_key, seed) if swap_spawns == 'seeded' else bool(swap_spawns)
    try:
        match = _build(game, map_key, seed, lineup, policy, loadouts, resources, owns, minutes, swapped)
    except BaseException:
        if owns:
            resources.close()
        raise
    match.spawns_swapped = swapped
    if seeded_noise:
        for eid, ai in match.arena.training_bots.items():
            ai.random = random.Random(f'solbreaker-noise/{map_key}/{seed}/{eid}')
            ai.finisher_random = random.Random(f'solbreaker-finisher/{map_key}/{seed}/{eid}')
    if strategies:
        try:
            match.arena.bot_director.set_match_strategy(dict(strategies))
        except BaseException:
            match.close()
            raise
    return match


def spawns_swapped(map_key, seed):
    """Seeded fair coin: does team 1 take the map's second spawn set in this game?"""
    return bool(sha256(f'solbreaker-spawn-swap/{map_key}/{seed}'.encode()).digest()[0] & 1)


def _build(game, map_key, seed, lineup, policy, loadouts, resources, owns, minutes, swapped=False):
    spec, terrain, scene = resources.spec, resources.terrain, resources.scene
    if swapped:
        spec = replace(spec, team_spawns=spec.team_spawns[::-1])
    identity = sha256(f'solbreaker-stage0/{map_key}/{seed}'.encode()).hexdigest()[:32]
    # Policy accounts first (team 1 then team 2, by slot); with none, a host account
    # on (1, 0) is required to start a room and is converted to a stock bot below.
    account_seats = sorted(policy) or [(1, 0)]
    accounts, vehicle_scenes, account_ids = [], {}, {}
    for index, seat in enumerate(account_seats):
        account_id = 1000 + index
        load = loadouts[seat]
        accounts.append(dict(id=account_id, nickname=f'policy_{seat[0]}_{seat[1]}', team=seat[0],
                             shells=load.shells, consumables=load.consumables))
        vehicle_scenes[account_id] = resources.vehicle_scene(load.definition)
        account_ids[seat] = account_id
    bot_seats = [(team, slot) for team in (2, 1) for slot in range(TEAM_SIZE)
                 if (team, slot) not in account_ids]
    roster = tuple(BotVehicle(team, slot, loadouts[(team, slot)].definition, loadouts[(team, slot)].vehicle_class)
                   for team, slot in bot_seats)
    bot_settings = tuple((definition, resources.module_settings(definition))
                         for definition in dict.fromkeys(row.definition for row in roster))
    arena = Arena(accounts, scene.definition.descriptor, terrain, scene, now=START_CLOCK, map_spec=spec,
                  result_id=identity, solo=False, bot_game=game, bot_roster=roster, room_mode='encounter',
                  bot_scene_settings=bot_settings,
                  room_settings=RoomBattleSettings(minutes=minutes), incremental=True,
                  vehicle_scenes=vehicle_scenes)
    try:
        seats = {seat: eid for eid, seat in arena.spawn_slots.items()}
        if set(seats) != set(lineup):
            raise RuntimeError('Arena seats differ from the requested lineup')
        for seat, eid in seats.items():
            tank, load = arena.vehicles[eid], loadouts[seat]
            if tank.definition is not load.definition and tank.definition != load.definition:
                raise RuntimeError(f'Seat {seat} entered with a different vehicle')
            if eid not in arena.training_bots and seat not in account_ids:
                raise RuntimeError(f'Seat {seat} has no controller')
            if seat not in account_ids:
                tank.loadout_shells = load.shells
                arena._configure_ammunition(tank)
                tank.consumables = tuple(ConsumableState(s) for s in load.consumables)
                tank.consumable_clock = arena.epoch
        host = None
        if not policy:
            host = arena.vehicle_for(account_ids[(1, 0)])
            arena.training_bots[host.entity_id] = TrainingBot(
                host.entity_id, 'normal', vehicle_class=loadouts[(1, 0)].vehicle_class)
            arena.bot_director = BotDirector(arena)   # phases/patrols must include the host
        while not arena.advance_build():
            pass
        # pybullet's threaded rayTestBatch (numThreads=2, used for batches of 128+ rays)
        # terminates the process with exit status 255 on this macOS build; see
        # docs/STAGE0_RESULTS.md. Single-threaded batches give identical hits.
        arena.world._ray_threads = 1
        for seat, eid in seats.items():
            tank, load = arena.vehicles[eid], loadouts[seat]
            rack = dict(zip(load.shells[::2], load.shells[1::2], strict=True))
            if (tank.ammo_by_shell != rack or tank.health != load.definition.health
                    or tuple(s.spec for s in tank.consumables) != load.consumables):
                raise RuntimeError(f'Seat {seat} did not enter play with its stock loadout')
        for account in account_ids.values():
            dispatch_input(arena, account, RPC_READY, b'', now=START_CLOCK)
        if not arena.started or arena.step_count:
            raise RuntimeError('Headless room failed to start at the first simulation boundary')
        if host is not None:
            arena.players.pop(host.account_id)
            host.account_id = None
            account_ids = {}
        if arena.base_capture is None:
            raise ValueError(f'Map has no Encounter capture point: {map_key}')
        bots = set(arena.training_bots)
        if bots != {eid for seat, eid in seats.items() if seat not in account_ids}:
            raise RuntimeError('Every non-policy seat must be a stock bot')
        if arena.bot_director is not None and (set(arena.bot_director.phases) != bots):
            raise RuntimeError('A bot has no director schedule')
        if runtime_status(arena.world, arena.drive_workers)['ground_physics'] != 'native':
            raise RuntimeError('Native ground physics is unavailable')
    except BaseException:
        arena.close()
        raise
    return HeadlessArena(arena, map_key, seed, seats, account_ids, lineup, policy, resources, owns)


def play_stock(game, map_key, seed, *, minutes=7, resources=None):
    """Run one all-stock game to completion and return its result row."""
    match = build_arena(game, map_key, seed, minutes=minutes, resources=resources)
    try:
        limit = round(match.arena.battle_seconds / STEP) + 2
        while not match.finished and match.tick < limit:
            match.advance(60)
        if not match.finished:
            raise RuntimeError('Game did not finish within its room clock')
        return match.result()
    finally:
        match.close()
