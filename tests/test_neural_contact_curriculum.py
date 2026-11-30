from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker import neural_contact_curriculum as curriculum
from solbreaker.neural_arena import ACTION_DIM, MEMORY_DIM, OBS_DIM, TEAM_SIZE, collect_game


class Policy:
    def __init__(self):
        self.calls = []

    def act(self, obs, mask, memory, rng, deterministic, *, alive):
        self.calls.append((obs.copy(), memory.copy()))
        actions = rng.integers(0, ACTION_DIM, TEAM_SIZE)
        return actions, np.full(TEAM_SIZE, -.75, np.float32), np.full(TEAM_SIZE, .25, np.float32), memory + 1.


def observations(director, team, now):
    obs = np.zeros((TEAM_SIZE, OBS_DIM), np.float32)
    obs[:, 0] = 1
    obs[:, 5] = now-director.arena.started
    obs[0, 15] = len(director.arena.training_bots[team*10].visible)/7
    mask = np.ones((TEAM_SIZE, ACTION_DIM), dtype=bool)
    goals = np.zeros((TEAM_SIZE, ACTION_DIM, 3))
    goals[:, :, 0] = np.arange(ACTION_DIM)
    return obs, mask, goals


class Fixture:
    def __init__(self, *, contact):
        self.contact = contact
        self.actions = []

    def run(self, game, key, seed, lineup, side, candidate, opponent, *, on_start):
        from solbreaker.bot_match_strategy import MatchStrategy
        self.specs = (candidate.tactical, opponent.tactical)
        slots = {10*team + slot: (team,slot) for team in (1,2) for slot in range(7)}
        vehicles = {e: NS(team=t, entity_id=e, alive=True, shots=0, hits=0, damage=0, kills=0, distance=0)
                    for e, (t,slot) in slots.items()}
        bots = {e: NS(visible=set(), known={}) for e in slots}
        arena = NS(training_bots=bots, vehicles=vehicles, spawn_slots=slots, step_count=0,
                   started=10., disabled_training_bots=set())
        director = NS(arena=arena, neural_teams={})
        on_start(director, [])
        for seconds in (1., 4., 42., 42.1, 43., 46.):
            arena.step_count = round(seconds*60)
            bots[10].known[20] = ((0, 0, 0), arena.started + seconds)
            if self.contact and seconds == 42.:
                bots[10].visible.add(20)
            if seconds == 43.:
                bots[10].visible.clear()
            for t, ctrl in director.neural_teams.items():
                ctrl.step(arena.started + seconds)
            self.actions.append([director.neural_teams[t].order(vehicles[10*t], False) for t in (1,2)])
            vehicles[10].distance += 2
            vehicles[10].shots += 1
        totals = curriculum._scores(arena)
        kinds = {side: candidate.tactical, 3-side: opponent.tactical}
        self.assert_underlying_supplies = all(k == MatchStrategy.SUPPLIES_ONLY for k in kinds.values())
        return dict(winner=1, teams=totals, activity=dict(tactical={}, consumable_uses={1:{}, 2:{}}))


class ContactStartTests(unittest.TestCase):
    def room(self, *, start='contact', contact=True):
        fixture, a, b = Fixture(contact=contact), Policy(), Policy()
        with patch.object(curriculum, 'run_game', fixture.run), patch('solbreaker.neural_arena.observation_batch', observations):
            r, experience = curriculum.collect_training_game('game','fort',1,0,1,a,b,start=start)
        return fixture, a, b, r, experience

    def test_only_actual_contact_releases_both_policies_and_excludes_opening_from_learning(self):
        fixture, a, b, r, experience = self.room()
        self.assertTrue(fixture.assert_underlying_supplies)
        self.assertEqual(fixture.actions[:2], [[None,None],[None,None]])
        self.assertTrue(all(order is not None for row in fixture.actions[2:] for order in row))
        for policy in (a,b):
            self.assertEqual([obs[0,5] for obs,_ in policy.calls], [42.,46.])
            for n, (_, memory) in enumerate(policy.calls):
                np.testing.assert_array_equal(memory,np.full((TEAM_SIZE,MEMORY_DIM),n))
        np.testing.assert_array_equal(experience['obs'][:,0,5],[42.,46.])
        np.testing.assert_array_equal(experience['rewards'],[0.,1.])
        np.testing.assert_array_equal(experience['done'],[False,True])
        proof=r['curriculum']
        self.assertTrue(proof['training_only'] and proof['eligible'])
        self.assertEqual(proof['first_personal_contact']['observers'],[dict(team=1,slot=0,visible_rivals=1)])
        self.assertEqual(proof['handoff']['tick'],2520)
        self.assertEqual(proof['warmup_scores']['1']['shots'],2)
        self.assertEqual(proof['post_handoff_scores']['1']['shots'],4)
        self.assertEqual(r['neural']['2']['batches'],2)

    def test_unseen_opponent_known_from_memory_never_generates_an_on_policy_frame(self):
        fixture,a,b,r,experience = self.room(contact=False)
        self.assertEqual((a.calls,b.calls,experience),([],[],{}))
        self.assertFalse(r['curriculum']['eligible'])
        self.assertIsNone(r['curriculum']['handoff'])
        self.assertEqual(r['curriculum']['post_handoff_scores']['1']['distance'],0)
        self.assertTrue(all(row == [None,None] for row in fixture.actions))

    def test_cold_controls_match_ordinary_collector_on_the_same_schedule(self):
        f, a, b, room, current = self.room(start='cold')
        self.assertEqual(room['curriculum']['handoff']['tick'],0)
        original = Fixture(contact=True)
        with patch('solbreaker.neural_arena.run_game',original.run), patch('solbreaker.neural_arena.observation_batch',observations):
            baseline, expected = collect_game('game','fort',1,0,1,Policy(),Policy(),combat_controller='supplies')
        for key in expected:
            np.testing.assert_array_equal(current[key],expected[key])
        self.assertEqual(room['neural'],baseline['neural'])
        self.assertEqual(room['teams'],baseline['teams'])
        self.assertEqual(room['combat_supplies'],baseline['combat_supplies'])

    def test_handoff_ignores_dead_friendly_or_stale_nonliving_target(self):
        arena = NS(training_bots={10:NS(visible={11,20})}, disabled_training_bots=set(), spawn_slots={10:(1,0)},
                   vehicles={10:NS(team=1,alive=True),11:NS(team=1,alive=True),20:NS(team=2,alive=False)})
        self.assertEqual(curriculum._personal_sight(arena),[])
        arena.vehicles[20].alive=True
        arena.disabled_training_bots.add(10)
        self.assertEqual(curriculum._personal_sight(arena),[])
        arena.disabled_training_bots.clear()
        arena.vehicles[10].alive=False
        self.assertEqual(curriculum._personal_sight(arena),[])


if __name__ == '__main__':
    unittest.main()
