"""Exercise local account, queue, training-room and result handling with headless players."""
import asyncio
import json
import math
from pathlib import Path
import secrets
import time

from .base import BaseEndpoint, ClientSession
from .multiplayer_accounts import isolated_players
from .training_config import TrainingConfig


def require(condition, message):
    if not condition:
        raise ValueError(f'Multiplayer check failed: {message}')


class LocalTestLobby(BaseEndpoint):
    """Run the server lobby in process. Players consume domain state directly."""

    # No graphical client attaches. The production endpoint checks its game build.
    graphical_battle_blocked = False

    def connection_made(self, transport):
        raise RuntimeError('The test lobby cannot accept network connections')

    def send(self, addr, client, body, acks=(), *, reliable=True):
        pass  # Headless players have no graphical message receiver.


async def wait_for_arena(lobby, session):
    async with asyncio.timeout(90):
        while session.phase in ('battle_queue', 'battle_building'):
            await asyncio.sleep(.01)
    arena = lobby.arenas.get(session.arena_id)
    require(session.phase == 'battle_pending' and arena is not None and not arena.building,
            'the server did not finish preparing the arena')
    return arena


async def check_queue(lobby, players):
    first, second = (lobby.clients[p.id] for p in players)
    for client in (first, second):
        lobby.start_battle(client.account_id, client, map_id=lobby.map_spec.map_id,
                           training=TrainingConfig(mode='bots', allies=0, enemies=1))
        require(client.phase == 'battle_queue', 'the player did not enter the queue')
    lobby.cancel_battle_queue(second.account_id, second)
    arena = await wait_for_arena(lobby, first)
    require(set(arena.players) == {first.account_id} and second.phase == 'account'
            and second.arena_id is None, 'cancellation affected the wrong player')
    require(len(arena.training_bots) == 1 and all(
        arena.vehicles[bot_id].team != arena.vehicle_for(first.account_id).team for bot_id in arena.training_bots),
        'the admitted player did not draw the requested opposing bot')
    lobby.return_to_hangar(first.account_id, first)
    require(first.phase == 'account_pending' and first.arena_id is None,
            'the admitted player did not return to the garage')
    first.phase = 'account'  # A headless player has no garage UI to initialize.
    return {'enqueued': 2, 'cancelled': 1, 'admitted': 1, 'opposing_bots': 1}


def place_opponent(arena, first, second):
    """Use a validated training spawn near the first player for a reproducible duel."""
    x, _, z = first.pose.position
    for tx, tz in sorted(arena.map_spec.team_spawns[0], key=lambda point: math.dist(point, (x, z))):
        if math.hypot(tx - x, tz - z) < 10:
            continue
        pose = arena.world.training_placement(second.entity_id, tx, tz, math.atan2(x - tx, z - tz),
                                              stationary=True)
        if pose is not None:
            arena.world.relocate_training_body(second.entity_id, pose)
            second.pose = pose
            return
    raise ValueError('Multiplayer check failed: no nearby clear training spawn')


async def check_room(lobby, players):
    owner_player, opponent_player = players
    owner, opponent = owner_player.id, opponent_player.id
    created = await owner_player.room('create', {'team': 1, 'bot_counts': [1, 0], 'battle_minutes': 1})
    room_id = created['room']['id']
    joined = await opponent_player.room('join', {'id': room_id, 'team': 2})
    require(joined['account_id'] == opponent and len(joined['room']['members']) == 2,
            'the second player did not join the same room')
    for account in (owner, opponent):
        lobby.native_rooms.refresh_vehicle(account)
    await owner_player.room('ready')
    refused = await owner_player.room('start', expected_status=409)
    require('must be ready' in refused.get('error', ''), 'the unready player was not identified')
    await opponent_player.room('ready')
    admitted = await owner_player.room('start')
    require(admitted['room']['state'] == 'battle', 'the ready room did not enter battle')
    room = lobby.rooms.current(owner)
    arena = await wait_for_arena(lobby, lobby.clients[owner])
    require(set(arena.players) == {owner, opponent} and len(arena.training_bots) == 1,
            'the training arena has the wrong roster')
    require(arena.vehicle_for(owner).team == 1 and arena.vehicle_for(opponent).team == 2,
            'the two players are on the wrong teams')

    # Advance the regular fixed-step simulation clock, including its countdown
    # and match deadline, without making an operator wait a real minute.
    now = time.monotonic()
    for account in arena.players:
        arena.ready(account, now)
    arena.step(arena.prebattle_end)
    require(arena.started, 'the ready players did not start the battle')
    first, second = arena.vehicle_for(owner), arena.vehicle_for(opponent)
    place_opponent(arena, first, second)
    duel_damage = {(first.entity_id, second.entity_id): 0, (second.entity_id, first.entity_id): 0}
    bot_id, = arena.training_bots
    bot = arena.vehicles[bot_id]
    bot_start = bot.pose.position
    bot_distance = 0.
    for frame in range(65 * 60):
        now = arena.started + (frame + 1) * arena.STEP
        arena.step(now)
        if frame % 6 == 0:
            for account, shooter, target in ((owner, first, second), (opponent, second, first)):
                if shooter.alive and target.alive and not duel_damage[shooter.entity_id, target.entity_id]:
                    if shooter.autoaim_target != target.entity_id:
                        arena.autoaim(account, target.entity_id)
                    if shooter.autoaim_target == target.entity_id and arena.aim_hit(shooter)[0] == target.entity_id:
                        arena.fire(account, now=now)
            await asyncio.sleep(0)
        for event in arena.drain_events():
            pair = (event.actor, event.target)
            if event.kind == 'impact' and pair in duel_damage:
                duel_damage[pair] += event.data['applied_damage']
        x, _, z = bot.pose.position
        bot_distance = max(bot_distance, math.hypot(x - bot_start[0], z - bot_start[2]))
        if arena.finished_at:
            break
    require(arena.finished_at and arena.step_count > 0, 'the match did not finish')
    shots = [arena.vehicle_for(account).shots for account in (owner, opponent)]
    require(all(shots), 'both players must fire at least one shot')
    require(all(duel_damage.values()), 'each player must damage the opposing player')
    require(bot_distance > .5 or bot.shots, 'the training bot did not move or fire')
    lobby.flush_arena(arena)
    store = lobby.server.accounts.store
    for account in (owner, opponent):
        report = store.battle_report(account, arena.unique_id)
        require(report and report['account_id'] == account, 'a player has no saved battle report')
    lobby.rooms.sync()
    require(room.battles_count == 1, 'the room did not record exactly one completed battle')
    details = {'players': 2, 'bots': 1, 'map': arena.map_spec.key, 'steps': arena.step_count,
            'finish_reason': arena.finish_reason, 'player_shots': shots,
            'damage_to_opponent': list(duel_damage.values()),
            'bot_displacement_m': round(bot_distance, 2),
            'bot_shots': bot.shots, 'saved_player_reports': 2, 'room_battles': room.battles_count}
    director = arena.bot_director
    if director.movement is not None:
        details['movement_policy'] = dict(director.movement.stats)
    if director.contact_choices is not None:
        details['opponent_choice'] = dict(director.target_policy_stats)
    if director.opening_choices is not None:
        details['opening_policy'] = dict(director.opening_policy_stats)
    if director.position_orders is not None:
        details['position_policy'] = dict(director.position_policy_stats)
    if director.capture_routes:
        details['capture_routes'] = {str(team): dict(routes.stats) for team, routes in director.capture_routes.items()}
    if director.match_strategy is not None:
        strategy = director.match_strategy
        details['bot_match_strategy'] = {
            str(team): {'name': name, 'activity': dict(strategy.stats[team])}
            for team, name in strategy.variants.items()}
    return details


async def run(state: Path):
    manifest = json.loads((Path(state) / 'manifest.json').read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get('game'), str) or not manifest['game']:
        raise ValueError('The prepared server manifest must include the game resources path')
    async with isolated_players(Path(manifest['game']), resource_client=manifest.get('resource_client')) as (server, players):
        lobby = LocalTestLobby(server, arena_owners=False)
        try:
            lobby.matchmaking_enabled = True
            for player in players:
                lobby.clients[player.id] = ClientSession(secrets.token_bytes(8), player.id,
                                                          account_id=player.id, account_created=True)
            queue = await check_queue(lobby, players)
            room = await check_room(lobby, players)
            return {'status': 'passed', 'build': server.manifest['version'],
                    'registered_and_authenticated': len(players), 'queue': queue, 'training_room': room}
        except TimeoutError as error:
            raise ValueError('Multiplayer check timed out while loading a battle') from error
        finally:
            lobby.connection_lost(None)
