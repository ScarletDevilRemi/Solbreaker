"""Reward components match the server's own per-tank battle tally."""
import unittest

import numpy as np

from solbreaker.rl.env import REWARD_COMPONENTS, TALLY_FIELDS, BlitzEnv, random_action
from tests.rl_support import GAME, requires_game

STEPS = 1500


@requires_game
class RewardTests(unittest.TestCase):
    def test_components_sum_to_the_server_tally(self):
        env = BlitzEnv(GAME, shading=False)
        try:
            seats = [(1, s) for s in range(7)]
            obs = env.reset(41, 'rudniki', policy_seats=seats)
            rng = np.random.default_rng(41)
            totals = {seat: dict.fromkeys(REWARD_COMPONENTS, 0.) for seat in seats}
            for _ in range(STEPS):
                obs, rewards, terminated, _, info = env.step({s: random_action(rng, obs[s]) for s in obs})
                for seat, row in rewards.items():
                    for name, value in row.items():
                        totals[seat][name] += value
                if terminated['__all__']:
                    break
            tally = info['tally']
            self.assertEqual(len(tally), 14)
            for seat in seats:
                for name in list(TALLY_FIELDS) + ['spotting_assist']:
                    self.assertAlmostEqual(totals[seat][name], tally[seat][name], msg=f'{seat} {name}')
            # Damage dealt across all tanks equals enemy damage received across all tanks
            # (no friendly fire in Encounter, so every received point has an enemy author)
            # up to non-shell damage (ramming / falling) which the server also tallies.
            dealt = {t: sum(r['damage_dealt'] for s, r in tally.items() if s[0] == t) for t in (1, 2)}
            received = {t: sum(r['damage_received'] for s, r in tally.items() if s[0] == t) for t in (1, 2)}
            self.assertLessEqual(dealt[1], received[2])
            self.assertLessEqual(dealt[2], received[1])
            summary = {name: sum(r[name] for r in tally.values()) for name in next(iter(tally.values()))}
            print('tally totals', summary)
            self.assertGreater(summary['damage_dealt'], 0)
            self.assertGreater(summary['spotting_assist'] + summary['tracking_assist'], 0)
        finally:
            env.close()

    def test_tracking_assist_credits_the_tank_that_broke_the_track(self):
        from solbreaker.rl.arena_factory import build_arena
        match = build_arena(GAME, 'rudniki', 42)
        try:
            arena = match.arena
            helper, shooter = (arena.vehicles[match.seats[(1, s)]] for s in (0, 1))
            target = arena.vehicles[match.seats[(2, 0)]]
            at = arena.simulation_time
            part = next(iter(target.tracks))
            target.tracks[part].damage(10 ** 6, at)
            self.assertTrue(target.tracks[part].broken)
            target.track_assist_sources[part] = (helper.entity_id, at)
            dealt = arena._damage_health(target, 100, shooter.entity_id, at, shell_hit=True)
            self.assertGreater(dealt, 0)
            self.assertEqual(helper.assisted_damage, dealt)
            self.assertEqual(shooter.damage, dealt)
        finally:
            match.close()


if __name__ == '__main__':
    unittest.main()
