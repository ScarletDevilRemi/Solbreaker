"""Replayable, side-swapped Tier X Encounter games for comparing local bot policies."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .bot_capture_memory import CaptureRoutePolicy
from .bot_policy_evaluation import EquippedMatch, evaluation_definitions, run_match
from .bot_opening import OpeningPolicy
from .bot_position_policy import PositionPolicy
from .bot_roster import TOP, _bot_vehicle
from .consumables import ConsumableState, resolve_loadout
from .loadout_effects import apply_definition
from .loadouts import COMPATIBLE, load_catalog
from .vehicle_data import VehicleDefinition, initial_ammunition


# These ordinary research vehicles have a single-shot Tier X gun with all three
# ammunition roles and accept Adrenaline. Each opening retains the same role mix.
MEDIUMS = (('japan', 'ST_B1'), ('ussr', 'Object_140'), ('germany', 'Leopard1'), ('usa', 'M48A1'))
HEAVIES = (('ussr', 'IS-7'), ('ussr', 'IS-4'), ('germany', 'E-100'), ('germany', 'Maus'))
DESTROYERS = (('usa', 'T110E4'), ('usa', 'T110E3'), ('ussr', 'Object268'))
LIGHTS = (('uk', 'GB_Vickers_Light_105'), ('ussr', 'R132_T100LT'))
DEVICES = ('rammer', 'protectedModules', 'coatedOptics', 'enhancedAimDrives', 'highQualityAssembly',
           'recycledEngineSpeed', 'aimingStabilizer', 'toolbox', 'equipmentStorageSystem')
CONSUMABLES = ('berserk', 'largeRepairkit', 'largeRecoverkit')


@dataclass(frozen=True)
class PolicySpec:
    """Already-loaded local heads. An empty specification runs the ordinary game AI."""
    name: str
    position: PositionPolicy | None = None
    tactical: str | None = None
    opening: OpeningPolicy | None = None
    capture_route: CaptureRoutePolicy | None = None


def lineup_for(seed, lineup):
    """Stable seeded draw; opening 1 replaces one medium and one heavy in opening 0."""
    if type(lineup) is not int or lineup not in (0, 1) or type(seed) is not int or seed < 0:
        raise ValueError('Expected a nonnegative game seed and a lineup index of 0 or 1')

    def order(pool):
        return sorted(pool, key=lambda tank: sha256(
            f'solbreaker-elo-roster-v1/{seed}/{tank[0]}/{tank[1]}'.encode()).digest())

    mid, heavy = order(MEDIUMS), order(HEAVIES)
    return (mid[0], heavy[0], heavy[1 + lineup], mid[1], order(DESTROYERS)[0],
            order(LIGHTS)[0], mid[2 + lineup])


def _ammunition(weapon):
    """A full 55/35/10 rack using the gun's actual premium-price flag, including HESH."""
    ammo = weapon.ammunition
    supported = {s.compact_id for s in weapon.shells}
    roles = tuple('premium' if s.price_gold else 'he' if s.kind == 'HIGH_EXPLOSIVE' else 'standard'
                  for s in ammo)
    if (len(roles) != 3 or set(roles) != {'standard', 'premium', 'he'} or
            supported != {s.compact_id for s in ammo} or roles[0] != 'standard' or
            weapon.shells[0].compact_id != ammo[0].compact_id):
        raise ValueError('Competitive rack requires supported standard, premium and HE shells')
    weights = {'standard': .55, 'premium': .35, 'he': .10}
    rack = tuple(initial_ammunition(tuple(s.compact_id for s in ammo), weapon.ammo, ammo[0].compact_id,
                                    tuple(weights[role] for role in roles)))
    if min(rack[1::2]) <= 0 or sum(rack[1::2]) != weapon.ammo:
        raise ValueError('Competitive shell allocation did not fill the gun capacity')
    return rack, roles


def _provisions(catalog, definition):
    def compatible(item):
        return catalog.provision_compatibility(item.ident, definition.nation, definition.name,
                                              clip=definition.weapon.clip) == COMPATIBLE

    rations = sorted((float(dict(item.parameters)['bonusValues/crewLevelIncrease']), item.tag)
                     for item in catalog.provisions if item.script == 'Stimulator' and compatible(item))
    if len(rations) < 2 or rations[0][0] == rations[-1][0]:
        raise ValueError(f'Expected two distinct national ration strengths for {definition.name}')
    stock = next(item for item in catalog.provisions if item.tag == 'largeHPStock')
    return (rations[-1][1], 'improved_fuel', stock.tag if compatible(stock) else rations[0][1])


@dataclass(frozen=True)
class _EquippedVehicle:
    definition: VehicleDefinition
    rack: tuple
    roles: tuple
    consumables: tuple
    provisions: tuple

    def presentation(self):
        d = self.definition
        return dict(nation=d.nation, vehicle=d.name, tier=d.tier, descriptor=d.descriptor.hex(),
                    max_hp=d.health, gun=d.gun.name, reload_seconds=d.weapon.reload,
                    devices=list(DEVICES), provisions=list(self.provisions),
                    consumables=[item.tag for item in self.consumables], capacity=d.weapon.ammo,
                    ammunition=[dict(compact_id=s.compact_id, tag=s.tag, role=role, count=n)
                                for s, role, n in zip(d.weapon.ammunition, self.roles, self.rack[1::2], strict=True)])


@lru_cache(maxsize=32)
def _equipped(game, nation, vehicle):
    raw = _bot_vehicle(game, nation, vehicle, TOP)
    if raw is None or raw.tier != 10:
        raise ValueError(f'Expected a supported Tier X game vehicle: {nation}/{vehicle}')
    catalog = load_catalog(game)
    provisions = _provisions(catalog, raw)
    loadout = dict(devices=DEVICES, unlocked=0x1ff, provisions=provisions, consumables=CONSUMABLES)
    definition = apply_definition(game, raw, loadout)
    states = resolve_loadout(game, definition, loadout)
    rack, roles = _ammunition(definition.weapon)
    return _EquippedVehicle(definition, rack, roles, states, provisions)


def describe_lineup(game, seed, lineup):
    """Report the resolved modules, three shell types, consumables and applied passive items."""
    return [_equipped(Path(game), *tank).presentation() for tank in lineup_for(seed, lineup)]


def _policies(director, side, candidate, opponent):
    if candidate.position is not None or opponent.position is not None:
        director.set_position_policy(candidate.position, (side,), opponent_policy=opponent.position)
    specs = ((side, candidate), (3 - side, opponent))
    openings = {team: spec.opening.arm for team, spec in specs if spec.opening is not None}
    if openings:
        director.set_opening_policy(openings, tuple(openings))
    tactics = {team: spec.tactical for team, spec in specs if spec.tactical is not None}
    if tactics:
        director.set_match_strategy(tactics)
    for team, spec in specs:
        if spec.capture_route is not None:
            director.set_capture_route_policy(spec.capture_route, (team,))


def _entry(director, roster):
    arena = director.arena
    if (arena.step_count or not arena.started or set(arena.training_bots) != set(arena.spawn_slots) or
            set(arena.spawn_slots.values()) != {(team, slot) for team in (1, 2) for slot in range(7)}):
        raise RuntimeError('Elo room is missing its fourteen initialized training seats')
    entries = []
    for eid, (team, slot) in sorted(arena.spawn_slots.items(), key=lambda row: row[1]):
        tank = arena.vehicles[eid]
        build = roster[slot]
        expected = build.definition
        rack = dict(zip(build.rack[::2], build.rack[1::2], strict=True))
        if (tank.team != team or arena.training_bots[eid].difficulty != 'normal' or
                tank.definition is not expected and tank.definition != expected or
                tank.health != expected.health or tank.max_health != expected.health or
                tank.descriptor != expected.descriptor or tank.ammo_by_shell != rack or
                tank.shell_id != build.rack[0] or
                tuple(s.spec for s in tank.consumables) != build.consumables or
                any(state.uses for state in tank.consumables)):
            raise RuntimeError(f'Competitive equipment did not enter play on team {team} slot {slot}')
        entries.append(dict(team=team, slot=slot, **build.presentation(),
                            position=list(tank.pose.position), yaw=tank.pose.yaw, selected_shell=tank.shell_id))
    return entries


def run_game(game, map_key, seed, lineup, candidate_side, candidate, opponent, *,
             on_minimap_sample=None, on_capture_members=None, on_start=None, map_spec=None):
    """Play one of the four seven-minute native matches in a paired map/seed block."""
    if type(candidate_side) is not int or candidate_side not in (1, 2):
        raise ValueError('Choose Elo candidate team 1 or 2')
    game = Path(game)
    roster = tuple(_equipped(game, *key) for key in lineup_for(seed, lineup))
    definitions = tuple(build.definition for build in roster)
    by_seat = {(team, slot): (build.rack, build.rack[0]) for team in (1, 2)
               for slot, build in enumerate(roster)}
    entries = []
    live = {}

    def configure(director, side):
        _policies(director, side, candidate, opponent)
        arena = director.arena
        for eid, (_, slot) in arena.spawn_slots.items():
            tank = arena.vehicles[eid]
            tank.consumables = tuple(ConsumableState(spec) for spec in roster[slot].consumables)
            tank.consumable_clock = arena.epoch
        live['orders'] = director.position_orders
        live['opening'] = director.opening_choices
        live['tactics'] = getattr(director, 'match_strategy', None)
        if candidate.capture_route is not None or opponent.capture_route is not None:
            live['capture_routes'] = director.capture_routes
        live['slots'] = dict(arena.spawn_slots)
        live['tanks'] = arena.vehicles

    def started(director):
        entries.extend(_entry(director, roster))
        if on_start is not None:
            on_start(director, entries)

    if map_spec is not None and map_spec.key != map_key:
        raise ValueError('Starting map must match the supplied native geometry')
    with evaluation_definitions(game, map_key, definitions, definitions, spec=map_spec) as resources:
        native = run_match(game, EquippedMatch(resources, by_seat), seed, 7,
                           learned_team=candidate_side, configure=configure, on_start=started,
                           difficulty='normal', per_slot=True, validate_mirror=True,
                           on_minimap_sample=on_minimap_sample, on_capture_members=on_capture_members)
    winner = native['winner']
    if len(entries) != 14 or native['physics'] != 'native' or native['native_ground_steps'] <= 0 or winner not in (0, 1, 2):
        raise RuntimeError('Incomplete native Elo result')
    for row in entries:
        result = native['slots'][str(row['team'])][row['slot']]
        if (row['nation'], row['vehicle'], row['max_hp']) != (result['nation'], result['vehicle'], result['max_health']):
            raise RuntimeError('Native scorecard differs from its entering vehicle')

    orders = live['orders']
    active = sorted(live['slots'][entity] for entity in orders.decisions) if orders is not None else []
    supplies = {1: Counter(), 2: Counter()}
    for tank in live['tanks'].values():
        for state in tank.consumables:
            supplies[tank.team][state.spec.tag] += state.uses
    tactics = live['tactics']
    activity = dict(position=dict(native['position_policy']),
                    opponent_position=dict(native.get('opponent_position_policy', {})),
                    active_position_slots=active, consumable_uses=supplies,
                    tactical={} if tactics is None else tactics.stats)
    opening = live['opening']
    if opening is not None:
        activity['opening'] = {team: dict(arm=arm, **opening.team_stats[team])
                               for team, arm in opening.arms.items()}
    if 'capture_routes' in live:
        activity['capture_route'] = {str(team): dict(controller.stats)
                                     for team, controller in live['capture_routes'].items()}
    fingerprint = sha256(json.dumps(entries, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return dict(map=map_key, seed=seed, lineup=lineup, candidate_side=candidate_side,
                candidate=candidate.name, opponent=opponent.name, winner=winner,
                candidate_score=.5 if winner == 0 else float(winner == candidate_side),
                entry=entries, entry_sha256=fingerprint, teams=native['teams'], activity=activity, native=native)
