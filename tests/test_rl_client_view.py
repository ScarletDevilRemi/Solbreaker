"""Parity: the client view (implementation b) equals what the real byte stream (a) delivers.

For every policy seat and every fixed tick the test formats exactly what ``battle.py``
would send that player (``event_messages`` for the tick's events, and
``world_motion_messages`` for each new 30 Hz motion frame), decodes the fields the
observation uses, and compares them with ``ClientView.snapshot()`` after every env step:
which vehicles are visible, their poses, when each was last seen, the health and
alive flags the client was told, and when each vehicle last fired.
"""
import math
import struct
import unittest

import numpy as np

from solbreaker.battle import _observer_health, event_messages, present_vehicles, world_motion_messages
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
                                           health=_observer_health(arena, player, v), alive=v.alive, fired_at=None)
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
            coverage = dict(hidden_enemy_steps=0, visible_enemy_steps=0, reappear=0, deaths=0, fired=0)
            previous = {}
            for step in range(STEPS):
                obs, _, terminated, _, _ = env.step({s: random_action(rng, obs[s]) for s in obs})
                for seat in seats:
                    view = env.views[seat].snapshot()
                    stream = decoders[seat].state
                    self.assertEqual(set(view), set(stream))
                    for entity, got in view.items():
                        want = stream[entity]
                        where = f'step {step} seat {seat} entity {entity}'
                        for key in ('visible', 'seen_at', 'health', 'alive', 'fired_at'):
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


if __name__ == '__main__':
    unittest.main()
