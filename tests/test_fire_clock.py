"""Regression: a tank dies from a shell impact earlier in the same fixed step than a repair kit
that already put out its fire.

Seen in DAgger round 2 (desert_train 810034, Win-seeking teacher): ``ValueError: Fire clock cannot
go backwards`` from ``FireState.advance`` via ``Arena._stop_fire(..., 'death')``. The kit stopped
the fire at its input time (133.217 s); the impact in the same step was at 133.206 s.
"""
import unittest

from tests.rl_support import GAME, requires_game


@requires_game
class FireClockTests(unittest.TestCase):
    def test_death_timed_before_a_kit_in_the_same_step_stops_the_fire_at_the_kit_time(self):
        from solbreaker.rl.arena_factory import build_arena
        match = build_arena(GAME, 'fort', 3)
        try:
            match.advance(6)
            arena = match.arena
            victim = next(arena.vehicles[e] for e in match.seats.values() if e in arena.fires)
            shooter = next(e for e in match.seats.values() if arena.vehicles[e].team != victim.team)
            fire = arena.fires[victim.entity_id]
            t0 = arena.module_clock
            arena._queue_ignition(victim, shooter, t0, 'test')
            arena._start_pending_fire(victim)
            self.assertIsNotNone(fire.clock)
            arena._stop_fire(victim, t0 + .05, 'recoverkit')    # repair kit at its input time
            self.assertFalse(fire.active)
            arena._stop_fire(victim, t0 + .01, 'death')         # raised ValueError before the fix
            self.assertEqual(fire.clock, t0 + .05)
        finally:
            match.close()


if __name__ == '__main__':
    unittest.main()
