"""Regression: a shell hits a track earlier in the same fixed step than a repair kit used on it.

Seen in Win-seeking games (which use repair kits): ``ValueError: Track clock cannot go
backwards`` from ``TrackState.advance`` via ``Arena._track_contact`` (canyon 700003, skit 700054).
"""
from types import SimpleNamespace
import unittest

from tests.rl_support import GAME, requires_game


@requires_game
class TrackClockTests(unittest.TestCase):
    def test_track_hit_timed_before_a_repair_in_the_same_step_lands_after_it(self):
        from solbreaker.ballistics import TrackContact
        from solbreaker.rl.arena_factory import build_arena
        match = build_arena(GAME, 'fort', 3)
        try:
            match.advance(6)
            arena = match.arena
            victim = arena.vehicles[match.seats[(1, 0)]]
            shooter = arena.vehicles[match.seats[(2, 0)]]
            part = sorted(victim.tracks)[0]
            track = victim.tracks[part]
            t0 = arena.module_clock
            arena._repair_tracks(victim, t0 + .05)          # repair kit at its input time
            shell = arena.shell_for(shooter)
            self.assertGreater(shell.damage_devices, 0)
            contact = TrackContact(t0 + .01, 999, shooter.entity_id, victim.entity_id,
                                   SimpleNamespace(part=part), shell, True)
            before = track.health
            arena._track_contact(contact, t0 + .1)          # raised ValueError before the fix
            self.assertLess(track.health, before)
            self.assertGreaterEqual(track.last_time, t0 + .05)
        finally:
            match.close()


if __name__ == '__main__':
    unittest.main()
