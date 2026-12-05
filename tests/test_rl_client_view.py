"""Parity: the client view (implementation b) equals what the real byte stream (a) delivers.

For every policy seat and every fixed tick the test formats exactly what ``battle.py``
would send that player (``event_messages`` for the tick's events, and
``world_motion_messages`` for each new 30 Hz motion frame), decodes the fields the
observation uses, and compares them with ``ClientView.snapshot()`` after every env step:
which vehicles are visible, their poses, when each was last seen, the health and
alive flags the client was told, when each vehicle last fired, its packed turret/gun
angles, its public module state (properties 7-9) and the owner's crew injuries
(Avatar method 16).
"""
import math
import struct
import unittest

import numpy as np

from solbreaker.battle import CREW_DEVICES, _observer_health, event_messages, present_vehicles, world_motion_messages
from solbreaker.rl.env import BlitzEnv, random_action
from tests.rl_support import GAME, requires_game

STEPS = 1500          # 150 s of game time: first contact, spotting changes, damage and kills


class StreamDecoder:
    """Decode the per-player wire stream into the fields the observation uses."""

    def __init__(self, arena, player):
        self.arena, self.player = arena, player
        self.gun_bytes = len(next(iter(arena.vehicles.values())).gun.packed())
        self.state = {}
        for _, v in present_vehicles(arena, player, include_phased=True):
            # spawn_messages encodes each participant with _observer_health.
            self.state[v.entity_id] = dict(visible=False, position=None, yaw=0., seen_at=None,
                                           health=_observer_health(arena, player, v), alive=v.alive, fired_at=None,
                                           gun_packed=None, critical=(), destroyed=(), modifiers=())
        self.injured = set()
        self.frame_tick = None
        self.patterns = {e: struct.pack('<I', e) for e in self.state}

    def on_tick(self, events):
        arena = self.arena
        data = event_messages(arena, self.player, events)
        now = arena.simulation_time
        for entity, wire in self.patterns.items():
            row = self.state[entity]
            start = 0
            prefix = b'\x12' + wire
            while (index := data.find(prefix, start)) >= 0:
                code = data[index + 5] if index + 5 < len(data) else None
                if code == 158 + 3:                       # property 3: health (i16)
                    row['health'] = struct.unpack_from('<h', data, index + 6)[0]
                elif code == 158 + 1 and data[index + 6] == 0:  # property 1: alive = 0
                    row['alive'] = False
                elif code == 59:                          # Vehicle method 0: showShooting
                    row['fired_at'] = now
                elif code in (158 + 7, 158 + 8, 158 + 9):  # modifiers / critical / destroyed vector<u8>
                    count = data[index + 7]
                    devices = tuple(data[index + 8:index + 8 + count])
                    row[{165: 'modifiers', 166: 'critical', 167: 'destroyed'}[code]] = devices
                start = index + 1
        own = self.player.vehicle_id
        prefix = b'\x13' + bytes([59 + 16]) + struct.pack('<I', own)   # Avatar16 showVehicleDamageInfo
        start = 0
        while (index := data.find(prefix, start)) >= 0:
            reason, extra = data[index + 6], data[index + 7]
            if extra in CREW_DEVICES:
                (self.injured.add if reason == 0 else self.injured.discard)(extra)
            start = index + 1
        frame = arena.motion_frame
        if frame is None or frame.tick == self.frame_tick:
            return
        self.frame_tick = frame.tick
        data = world_motion_messages(arena, frame, team=self.player.team)
        sent = set()
        i = 0
        while i < len(data):
            op = data[i]
            if op == 0x15:
                entity, x, y, z, roll, pitch, yaw = struct.unpack_from('<I6f', data, i + 1)
                row = self.state[entity]
                row.update(position=(x, y, z), yaw=yaw, seen_at=frame.at)
                sent.add(entity)
                i += 29
            elif op == 0x12:
                number = data[i + 5] - 158
                if number == 2:
                    entity = struct.unpack_from('<I', data, i + 1)[0]
                    self.state[entity]['gun_packed'] = bytes(data[i + 6:i + 6 + self.gun_bytes])
                i += 6 + (self.gun_bytes if number == 2 else 2 if number == 4 else 0)
                if number not in (2, 4):
                    raise AssertionError(f'Unexpected motion property {number}')
            else:
                raise AssertionError(f'Unexpected motion opcode {op:#x}')
        for entity, row in self.state.items():
            row['visible'] = entity in sent


@requires_game
class ClientViewParityTests(unittest.TestCase):
    def test_view_matches_decoded_stream_every_tick(self):
        env = BlitzEnv(GAME, shading=False)
        seats = [(1, s) for s in range(3)] + [(2, s) for s in range(3)]
        try:
            obs = env.reset(21, 'rudniki', policy_seats=seats)
            arena = env.match.arena
            decoders = {seat: StreamDecoder(arena, arena.players[env.match.accounts[seat]]) for seat in seats}
            original = env.match.advance

            def advance(ticks, on_tick=None):
                def both(events):
                    on_tick(events)
                    for decoder in decoders.values():
                        decoder.on_tick(events)
                return original(ticks, on_tick=both)

            env.match.advance = advance
            rng = np.random.default_rng(4)
            coverage = dict(hidden_enemy_steps=0, visible_enemy_steps=0, reappear=0, deaths=0, fired=0,
                            module_states=0, injuries=0)
            previous = {}
            for step in range(STEPS):
                obs, _, terminated, _, _ = env.step({s: random_action(rng, obs[s]) for s in obs})
                for seat in seats:
                    view = env.views[seat].snapshot()
                    stream = decoders[seat].state
                    self.assertEqual(view.pop('own_injured'), decoders[seat].injured, f'injuries at step {step}')
                    self.assertEqual(set(view), set(stream))
                    for entity, got in view.items():
                        want = stream[entity]
                        where = f'step {step} seat {seat} entity {entity}'
                        for key in ('visible', 'seen_at', 'health', 'alive', 'fired_at', 'gun_packed',
                                    'critical', 'destroyed', 'modifiers'):
                            self.assertEqual(got[key], want[key], f'{key} at {where}')
                        if want['position'] is not None:
                            np.testing.assert_allclose(got['position'], want['position'], rtol=0, atol=1e-3,
                                                       err_msg=where)
                            self.assertLess(abs(math.remainder(got['yaw'] - want['yaw'], math.tau)), 1e-5, where)
                        enemy = arena.vehicles[entity].team != seat[0]
                        if enemy:
                            coverage['visible_enemy_steps' if got['visible'] else 'hidden_enemy_steps'] += 1
                            if got['visible'] and previous.get((seat, entity)) is False:
                                coverage['reappear'] += 1
                            previous[(seat, entity)] = got['visible']
                coverage['module_states'] += sum(bool(r['critical'] or r['destroyed'] or r['modifiers'])
                                                 for d in decoders.values() for r in d.state.values())
                coverage['injuries'] += sum(len(d.injured) for d in decoders.values())
                if terminated['__all__']:
                    break
            coverage['deaths'] = sum(not v.alive for v in arena.vehicles.values())
            coverage['fired'] = sum(v.shots > 0 for v in arena.vehicles.values())
            # The run must exercise the visibility rules, not only the trivial case.
            self.assertGreater(coverage['hidden_enemy_steps'], 0, coverage)
            self.assertGreater(coverage['visible_enemy_steps'], 0, coverage)
            self.assertGreater(coverage['reappear'], 0, coverage)
            self.assertGreater(coverage['fired'], 0, coverage)
            print('parity coverage', coverage)
        finally:
            env.close()

    def test_crew_injury_and_module_damage_reach_the_view_as_on_the_wire(self):
        from solbreaker.rl.client_view import CREW_ROLES, OWN_FEATURES
        env = BlitzEnv(GAME, shading=False)
        try:
            seat = (1, 0)
            env.reset(23, 'rudniki', policy_seats=[seat])
            arena = env.match.arena
            decoder = StreamDecoder(arena, arena.players[env.match.accounts[seat]])
            original = env.match.advance

            def advance(ticks, on_tick=None):
                def both(events):
                    on_tick(events)
                    decoder.on_tick(events)
                return original(ticks, on_tick=both)

            env.match.advance = advance
            tank = arena.vehicles[env.match.seats[seat]]
            crew = arena.crews[tank.entity_id]
            gunner = next(p for p in crew.values() if p.spec.holder == 'gunner')
            self.assertTrue(gunner.injure())
            arena._crew_changed(tank, gunner, 0, arena.simulation_time)
            engine = arena.engines[tank.entity_id]
            engine.damage(engine.health)            # destroy the engine
            arena._module_changed(tank, 31, 1, arena.simulation_time)
            obs, *_ = env.step({})
            view = env.views[seat].snapshot()
            self.assertEqual(view.pop('own_injured'), decoder.injured)
            self.assertEqual(decoder.injured, {gunner.spec.extra_health_index})
            self.assertEqual(view[tank.entity_id]['destroyed'], decoder.state[tank.entity_id]['destroyed'])
            self.assertIn(31, decoder.state[tank.entity_id]['destroyed'])
            own = obs[seat]['own']
            self.assertEqual(own.shape, (OWN_FEATURES,))
            flags = dict(zip(CREW_ROLES, env.views[seat]._own(tank, arena.simulation_time)[-len(CREW_ROLES):]))
            self.assertEqual(flags['gunner'], 1.)
            self.assertEqual(flags['driver'], 0.)
            # A wounded gunner halves turret traverse and aim speed (server rule).
            self.assertEqual(arena._crew_role_factor(tank, 'gunner'), .5)
        finally:
            env.close()

    def test_hidden_enemy_module_damage_and_fire_change_nothing_until_revealed(self):
        # Live client: you do not learn that you damaged an enemy you cannot see. Module,
        # crew and fire state of a concealed enemy is not sent; the reveal carries it.
        env = BlitzEnv(GAME, shading=False)
        try:
            seat = (1, 0)
            env.reset(23, 'rudniki', policy_seats=[seat])
            arena = env.match.arena
            view = env.views[seat]
            decoder = StreamDecoder(arena, arena.players[env.match.accounts[seat]])
            enemy = next(arena.vehicles[e] for e in view.enemies
                         if arena.vehicles[e].mad_unspotted and arena.fires.get(e) is not None)
            entity = enemy.entity_id

            def deliver():
                events, arena.events = arena.events, []
                view.on_events(events)
                decoder.on_tick(events)
                return events

            def assert_parity():
                got, want = view.snapshot()[entity], decoder.state[entity]
                for key in ('visible', 'health', 'alive', 'critical', 'destroyed', 'modifiers'):
                    self.assertEqual(got[key], want[key], key)

            deliver()
            base = view.observation()
            before = dict(view.snapshot()[entity])
            now = arena.simulation_time
            engine = arena.engines[entity]
            engine.damage(engine.health)
            arena._module_changed(enemy, 31, 1, now)
            arena._queue_ignition(enemy, view.entity, now, 'test')
            arena._start_pending_fire(enemy)
            events = deliver()
            kinds = {e.kind for e in events}
            self.assertIn('module_state', kinds)
            self.assertIn('state_modifiers', kinds)
            self.assertTrue(arena._fire_active(enemy))
            after = view.observation()
            for key in base:
                np.testing.assert_array_equal(np.asarray(base[key]), np.asarray(after[key]), err_msg=key)
            for key in ('critical', 'destroyed', 'modifiers'):
                self.assertEqual(view.snapshot()[entity][key], before[key], key)
            assert_parity()
            # Spotted: the reveal brings the current module and fire state.
            arena._set_mad_spotted(enemy, True, now)
            deliver()
            assert_parity()
            self.assertIn(31, decoder.state[entity]['destroyed'])
            self.assertIn(4, decoder.state[entity]['modifiers'])
            # Visible: later changes are sent as before.
            arena.fires[entity].stop(now)
            arena._publish_state_modifiers(enemy)
            deliver()
            assert_parity()
            self.assertNotIn(4, decoder.state[entity]['modifiers'])
        finally:
            env.close()

    def test_observation_never_contains_unspotted_live_pose(self):
        env = BlitzEnv(GAME, shading=False)
        try:
            obs = env.reset(22, 'rudniki', policy_seats=[(1, 0)])
            view = env.views[(1, 0)]
            # At spawn every enemy is unspotted: the enemy tokens must carry no position.
            for entity in view.enemies:
                self.assertFalse(view.known[entity].visible)
                self.assertIsNone(view.known[entity].position)
            self.assertTrue(np.all(obs[(1, 0)]['enemies'][:, 5:13] == 0))
            self.assertFalse(obs[(1, 0)]['enemy_mask'].any())
        finally:
            env.close()

    def test_ally_reload_is_observed_and_enemy_reload_never_is(self):
        # Live client: allied reload timers are shown (team panel / markers, UpdateArena15
        # RELOAD_TIME), enemy reload timers are not.
        env = BlitzEnv(GAME, shading=False)
        try:
            env.reset(23, 'rudniki', policy_seats=[(1, 0)])
            view, arena = env.views[(1, 0)], env.match.arena
            now = arena.simulation_time
            ally, enemy = arena.vehicles[view.allies[0]], arena.vehicles[view.enemies[0]]
            base = view.observation()
            saved = ally.reload_at, enemy.reload_at
            try:
                enemy.reload_at = now + 7.
                changed = view.observation()
                for key in base:
                    np.testing.assert_array_equal(np.asarray(base[key]), np.asarray(changed[key]), err_msg=key)
                ally.reload_at = now + 7.
                self.assertFalse(np.array_equal(view.observation()['allies'], base['allies']))
            finally:
                ally.reload_at, enemy.reload_at = saved
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
