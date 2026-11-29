"""Paired, side-swapped movement-policy matches in the normal headless game arena."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import time

from .arena import Arena
from .bot_ai import BotDirector, TrainingBot
from .bot_roster import BotVehicle, stock_vehicle, vehicle_class
from .collision import CollisionScene
from .map_catalog import load_map_spec
from .sim_native import runtime_status
from .terrain import MapTerrain
from .training_config import RoomBattleSettings


DEFAULT_MAPS = ('rudniki', 'fort', 'desert_train')
DEFAULT_SEEDS = (61001, 61002)
DEFAULT_ROSTER = (('japan', 'ST_B1'), ('ussr', 'IS-7'), ('germany', 'E-100'),
                  ('germany', 'Leopard1'), ('usa', 'T110E4'), ('uk', 'GB_Vickers_Light_105'),
                  ('european', 'It08_Progetto_M40_mod65'))


def _load_team(game, roster, *, exact_models):
    definitions = []
    for nation, tank in roster:
        definition = stock_vehicle(game, nation, tank)
        if definition is None and exact_models:
            # The automatic NPC picker excludes manually switched armor. For
            # an explicit historical roster the engine can use its validated
            # initial state, with no controller input to operate the consumable.
            from .armor import battle_geometry_issue, load_battle_vehicle
            candidate = load_battle_vehicle(game, nation, tank)
            control = candidate.armor_states_controller
            values = (candidate.drive.forward, candidate.drive.reverse, candidate.drive.rotation,
                      candidate.health, candidate.weapon.reload)
            if (control is not None and control.default_state.kind != 'health'
                    and candidate.weapon.shells and all(math.isfinite(v) and v > 0 for v in values)
                    and battle_geometry_issue(game, candidate) is None):
                definition = candidate
        if definition is None:
            raise ValueError(f'Missing playable stock bot vehicle: {nation}/{tank}')
        definitions.append(definition)
    return definitions


@contextmanager
def evaluation_map(game, key, roster, *, opponents=None, exact_models=False):
    first = _load_team(game, roster, exact_models=exact_models)
    second = _load_team(game, opponents, exact_models=exact_models) if opponents is not None else first
    with evaluation_definitions(game, key, first, second) as resources:
        yield resources


@dataclass(frozen=True)
class EquippedMatch:
    resources: tuple
    # Only independently verified starting racks, keyed by simulator team/slot.
    ammunition: dict
    spawn_evidence: dict | None = None
    starting_health: dict | None = None  # Verified friendly slot -> (compact vehicle ID, full HP).


@contextmanager
def evaluation_definitions(game, key, first, second, *, spec=None):
    if spec is None:
        spec = load_map_spec(game, key)
    terrain = MapTerrain(game, spec)
    for team, spawns in zip((first, second), spec.team_spawns, strict=True):
        if not 1 <= len(team) <= min(7, len(spawns)):
            raise ValueError('Evaluation roster exceeds the selected map capacity')
    scene = CollisionScene(game, first[0], spec, terrain=terrain)
    try:
        scene.prepare(terrain)
        bots = tuple(BotVehicle(team, slot, d, vehicle_class(game, d))
                     for team, definitions in ((2, second), (1, first))
                     for slot, d in enumerate(definitions) if team == 2 or slot > 0)
        yield spec, terrain, scene, bots
    finally:
        scene.close()


def _position_activity(director):
    activity = {'position_policy': dict(director.position_policy_stats)}
    opponent = getattr(director.position_orders, 'opponent_stats', None)
    if opponent is not None:
        activity['opponent_position_policy'] = dict(opponent)
    return activity


def run_match(game, resources, seed, minutes, policy=None, learned_team=0, configure=None, *,
              validate_mirror=True, per_slot=False, learned_slot=None, tempo_seat=None, difficulty='normal',
              on_start=None, on_minimap_sample=None, on_capture_members=None):
    """One seeded symmetric encounter. Team zero selects the unmodified reference AI."""
    if learned_team not in (0, 1, 2) or not 1 <= minutes <= 60:
        raise ValueError('Select a valid policy team and a finite room duration')
    if tempo_seat is not None and not per_slot:
        raise ValueError('Seat timing requires per-slot evaluation')
    if difficulty not in ('normal', 'hard'):
        raise ValueError('Unknown room difficulty')
    racks = {}
    starting_health = None
    if isinstance(resources, EquippedMatch):
        racks = resources.ammunition
        starting_health = resources.starting_health
        resources = resources.resources
    spec, terrain, scene, bots = resources
    identity = sha256(f'solbreaker-bot-evaluation/{spec.key}/{seed}'.encode()).hexdigest()[:32]
    setup_start = time.perf_counter()
    clock = 10.
    arena = Arena([dict(id=1, nickname='Room host', team=1)], scene.definition.descriptor, terrain, scene,
                  now=clock, map_spec=spec, result_id=identity, solo=False, bot_game=game, bot_roster=bots,
                  room_mode='encounter', room_settings=RoomBattleSettings(minutes=minutes), incremental=True,
                  use_local_bot_policy=False)
    try:
        if racks:
            by_seat = {seat: arena.vehicles[eid] for eid, seat in arena.spawn_slots.items()}
            for seat, (pairs, selected) in racks.items():
                tank = by_seat[seat]
                tank.loadout_shells = pairs
                arena._configure_ammunition(tank)
                if tank.shell_id != selected:
                    raise ValueError('Recorded first shell differs from the configured arena loadout')
        # The room requires a host to start. Enrol its tank in exactly the same
        # director, navigation and combat pipeline as the other map slots.
        host = arena.vehicle_for(1)
        arena.training_bots[host.entity_id] = TrainingBot(host.entity_id, 'normal',
                                                         vehicle_class=vehicle_class(game, host.definition))
        if difficulty != 'normal':
            for controller in arena.training_bots.values():
                controller.set_difficulty(difficulty)
        director = arena.bot_director = BotDirector(arena, use_local_policy=False)
        selected_entities = None
        if learned_slot is not None:
            selected_entities = [eid for eid, seat in arena.spawn_slots.items() if seat == (learned_team, learned_slot)]
            if not selected_entities or learned_team not in (1, 2):
                raise ValueError('Selected policy slot is missing from the game roster')
        if learned_team and policy is not None:
            director.set_movement_policy(policy, (learned_team,), entities=selected_entities)
        if learned_team and configure is not None:
            configure(director, learned_team)
        while not arena.advance_build():
            pass
        if starting_health is not None:
            # Incremental construction has now applied the ordinary modules to every tank.
            # Set the proven initial HP before the first tick, retaining normal damage rules.
            seats = {seat: arena.vehicles[eid] for eid, seat in arena.spawn_slots.items()}
            for seat, (compact, hp) in starting_health.items():
                tank = seats[seat]
                if (int.from_bytes(tank.descriptor[:2], 'little') != compact or type(hp) is not int
                        or not 0 < hp <= 32767 or tank.health != tank.max_health):
                    raise ValueError('Friendly starting HP does not match the initialized game seat')
                tank.health = tank.max_health = hp
        for seat, (pairs, selected) in racks.items():
            # The incremental world builder initializes every net vehicle a
            # second time. Verify what the controller enters the live arena with.
            tank = by_seat[seat]
            expected = dict(zip(pairs[::2], pairs[1::2], strict=True))
            if tank.ammo_by_shell != expected or tank.shell_id != selected:
                raise RuntimeError('Arena initialization changed recorded ammunition')
        arena.ready(1, clock)
        if not arena.started or arena.step_count:
            raise RuntimeError('Headless room failed to start at the first simulation boundary')
        arena.players.pop(1)
        host.account_id = None
        if set(director.phases) != arena.vehicles.keys() or set(director.patrols) != arena.vehicles.keys():
            raise RuntimeError('A room participant has no AI controller or map patrol')
        if arena.base_capture is None:
            raise ValueError(f'Evaluation map does not have an Encounter capture point: {spec.key}')
        teams = {team: [v for v in arena.vehicles.values() if v.team == team] for team in (1, 2)}
        if validate_mirror:
            for first, second in zip(teams[1], teams[2], strict=True):
                if (first.descriptor, first.max_health) != (second.descriptor, second.max_health):
                    raise RuntimeError('Opposing stock vehicle configurations do not match')
        if on_start is not None:
            on_start(director)
        previous_members = {}
        if on_capture_members is not None:
            on_capture_members(arena, 0.)
            previous_members = arena.base_capture.members.copy()
        if on_minimap_sample is not None:
            on_minimap_sample(arena, 0.)
        start = time.perf_counter()
        peaks = [0., 0.]
        occupation_ticks = Counter()
        first_shot, first_damage = {}, {}
        tempo = None
        if tempo_seat is not None:
            from .bot_engagement_tempo import SeatTempo
            tempo = SeatTempo(arena, tempo_seat, clock)
        intervals = round(arena.battle_seconds / arena.STEP)
        for tick in range(1, intervals + 2):
            arena.step(clock + tick * arena.STEP)
            if tick != arena.step_count:
                raise RuntimeError(f'Fixed game tick {tick} was skipped')
            capture = arena.base_capture
            if on_capture_members is not None and capture.members != previous_members:
                on_capture_members(arena, min(tick * arena.STEP, arena.battle_seconds))
                previous_members = capture.members.copy()
            if on_minimap_sample is not None and (tick % 30 == 0 or arena.finished_at):
                on_minimap_sample(arena, min(tick * arena.STEP, arena.battle_seconds))
            if tempo is not None:
                tempo.tick(clock + tick * arena.STEP)
            for team in set(capture.members.values()):
                occupation_ticks[team] += 1
            peaks[0] = max(peaks[0], capture.totals[0])
            peaks[1] = max(peaks[1], capture.totals[1])
            for event in arena.drain_events():
                if event.kind == 'shot':
                    first_shot.setdefault(arena.vehicles[event.actor].team, event.data['at'] - clock)
                    if tempo is not None:
                        tempo.record_shot(event.actor, event.data['at'])
                elif event.kind in ('impact', 'splash') and event.data['applied_damage'] > 0:
                    first_damage.setdefault(arena.vehicles[event.actor].team, event.data['at'] - clock)
            if arena.finished_at:
                break
        wall = time.perf_counter() - start
        if not arena.finished_at:
            raise RuntimeError('Headless encounter did not settle within its room clock')
        stats = runtime_status(arena.world, arena.drive_workers)
        seconds = arena.finished_at - clock
        rows = {}
        for team, tanks in teams.items():
            rows[str(team)] = dict(shots=sum(v.shots for v in tanks), hits=sum(v.hits for v in tanks),
                                   damage=sum(v.damage for v in tanks), kills=sum(v.kills for v in tanks),
                                   survivors=sum(v.alive for v in tanks), health=sum(v.health for v in tanks),
                                   initial_health=sum(v.max_health for v in tanks),
                                   base_peak=round(peaks[team-1], 4),
                                   base_occupied_seconds=round(occupation_ticks[team]*arena.STEP, 4))
        slots = {}
        if per_slot:
            for team, tanks in teams.items():
                result = []
                for tank in sorted(tanks, key=lambda v: arena.spawn_slots[v.entity_id][1]):
                    tally = {key: getattr(tank, key) for key in (
                        'shots', 'hits', 'piercings', 'direct_hits', 'kills', 'damage', 'damage_received',
                        'blocked_damage', 'assisted_damage', 'capture_points', 'defense_points')}
                    result.append(dict(nation=tank.definition.nation, vehicle=tank.definition.name,
                                       health=tank.health, max_health=tank.max_health, survived=tank.alive,
                                       death_seconds=round(tank.death_at-clock, 6) if tank.death_at else None,
                                       distance_m=round(tank.distance, 4), **tally))
                slots[str(team)] = result
        return dict(map=spec.key, seed=seed, learned_team=learned_team, winner=arena.winner,
                    finish_reason=arena.finish_reason, seconds=round(seconds, 6), ticks=arena.step_count,
                    teams=rows, policy=dict(director.movement.stats) if director.movement else {},
                    target_policy=dict(getattr(director, 'target_policy_stats', {})),
                    opening_policy=dict(director.opening_policy_stats),
                    **_position_activity(director),
                    first_shot_seconds={str(t):round(v, 6) for t, v in first_shot.items()},
                    first_damaging_hit_seconds={str(t):round(v, 6) for t, v in first_damage.items()},
                    setup_wall_seconds=round(start - setup_start, 6), step_wall_seconds=round(wall, 6),
                    simulation_speed=round(seconds/wall, 3), physics=stats['ground_physics'],
                    native_ground_steps=stats['native_physics_steps'], **({'slots': slots} if per_slot else {}),
                    **({'seat_tempo': tempo.result(arena.finished_at)} if tempo is not None else {}))
    finally:
        arena.close()


def summarize(matches):
    """Compare two policies within each map/seed, treating a draw as half a point."""
    totals = {name: Counter() for name in ('learned', 'baseline')}
    pairs = {}
    for row in matches:
        side = row['learned_team']
        if side not in (1, 2):
            raise ValueError('Paired matches must specify the learned side')
        pair = pairs.setdefault((row['map'], row['seed']), {})
        if side in pair:
            raise ValueError('Duplicate evaluation side in map/seed pair')
        pair[side] = row
        for team, name in ((side, 'learned'), (3-side, 'baseline')):
            result = 'draws' if not row['winner'] else 'wins' if row['winner'] == team else 'losses'
            totals[name][result] += 1
            totals[name].update(row['teams'][str(team)])
            totals[name]['captures'] += int(row['winner'] == team and row['finish_reason'] == 'capture')
    if not pairs or any(set(rows) != {1, 2} for rows in pairs.values()):
        raise ValueError('Every map and seed needs both side assignments')
    differences = []
    for (key, seed), runs in pairs.items():
        score = sum(1 if row['winner'] == side else -1 if row['winner'] else 0 for side,row in runs.items())
        damage = sum(row['teams'][str(side)]['damage'] - row['teams'][str(3-side)]['damage']
                     for side, row in runs.items())
        differences.append(dict(map=key, seed=seed, mean_score_margin=score / 2, mean_damage_margin=damage / 2))
    for row in totals.values():
        for key in ('wins', 'draws', 'losses', 'captures'):
            row.setdefault(key, 0)
        row['points'] = row['wins'] + row['draws'] / 2
    wall = sum(row['step_wall_seconds'] for row in matches)
    seconds = sum(row['seconds'] for row in matches)
    return dict(matches=len(matches), pairs=len(pairs), learned=dict(totals['learned']),
                baseline=dict(totals['baseline']), pair_differences=differences,
                sim_seconds=round(seconds, 6), step_wall_seconds=round(wall, 6),
                simulation_speed=round(seconds/wall, 3))


def evaluate(game, policy, *, maps=DEFAULT_MAPS, seeds=DEFAULT_SEEDS, minutes=7,
             roster=DEFAULT_ROSTER, configure=None, progress=None, check_reference=True, difficulty='normal'):
    """Use identical seeded game conditions for each pair, assigning the model to either side."""
    game = Path(game)
    maps, seeds, roster = tuple(maps), tuple(seeds), tuple(roster)
    if not maps or len(set(maps)) != len(maps) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Supply distinct evaluation maps and seeds')
    if not roster or any(type(seed) is not int for seed in seeds):
        raise ValueError('Supply a stock roster and integer evaluation seeds')
    if policy is None and configure is None:
        raise ValueError('Supply a movement policy or an explicit alternative game policy')
    matches = []
    reference = None
    before = time.perf_counter()
    for key in maps:
        with evaluation_map(game, key, roster) as resources:
            if check_reference and reference is None:
                controls = [run_match(game, resources, seeds[0], minutes, difficulty=difficulty) for _ in range(2)]
                signals = ('winner', 'finish_reason', 'seconds', 'ticks', 'teams')
                if any(controls[0][field] != controls[1][field] for field in signals):
                    raise RuntimeError('Seeded baseline control matches yielded different game results')
                reference = controls[0]
            for seed in seeds:
                for side in (1, 2):
                    row = run_match(game, resources, seed, minutes, policy, side, configure, difficulty=difficulty)
                    matches.append(row)
                    if progress is not None:
                        progress(row)
    return dict(protocol=dict(mode='encounter', maps=maps, seeds=seeds, minutes=minutes, roster=roster,
                              team_size=len(roster), difficulty=difficulty, fixed_step=Arena.STEP),
                reference=reference, matches=matches, summary=summarize(matches),
                wall_seconds=round(time.perf_counter()-before, 6))
