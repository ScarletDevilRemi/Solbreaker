import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from solbreaker import neural_blitz_combat_room as room


class Fixture:
    def __init__(self):
        slots = {10*t+i: (t, i) for t in (1, 2) for i in range(7)}
        self.vehicles = {e: NS(team=t, entity_id=e, alive=True, health=100, max_health=100,
                               ammo=2, reload_at=0., shots=0, damage=0) for e, (t, i) in slots.items()}
        self.bots = {e: NS(visible=set(), known={}, target_id=None) for e in slots}
        self.arena = NS(training_bots=self.bots, vehicles=self.vehicles, spawn_slots=slots,
                        disabled_training_bots=set(), battle_seconds=420, started=10.)
        self.director = NS(arena=self.arena)

    def team(self, policy):
        return room.Team(self.director, 1, policy, np.random.default_rng(11), True)

    def see(self, eid):
        ai = self.bots[10]
        ai.visible.add(eid)
        ai.known[eid] = object()  # Positions are intentionally unreadable.

    def receipt(self):
        def score(side):
            seats = [v for v in self.vehicles.values() if v.team == side]
            return dict(health=sum(v.health for v in seats), initial_health=700,
                        shots=sum(v.shots for v in seats), damage=sum(v.damage for v in seats))
        return dict(teams={str(t): score(t) for t in (1, 2)}, winner=2)


class Choose:
    def act(self, obs, mask, alive, rng, *, deterministic):
        return np.where(mask[:, 2], 2, 0), np.zeros(7), .7


class RosterChoiceTests(unittest.TestCase):
    def test_actor_never_gets_hidden_score_health_shared_sight_or_coordinates(self):
        f = Fixture()
        f.see(23)
        f.bots[10].known[22] = object()
        f.vehicles[22] = object()  # Reads of an unseen opponent would fail.
        f.vehicles[23].health = 35
        f.vehicles[12].alive = False
        f.vehicles[11].reload_at = 99.
        c = f.team('wait')
        obs, mask, alive = c.observe(210.)
        self.assertEqual((obs.shape, mask.shape), ((7, 26), (7, 8)))
        np.testing.assert_array_equal(mask[0], [1, 0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(obs[0, :5], [1, 1, 1, .5, 6/7])
        np.testing.assert_allclose(obs[0, 14:17], [1, .35, 0])
        self.assertFalse(obs[0, 5:14].any())
        self.assertFalse(mask[1, 1:].any())
        self.assertFalse(alive[2])
        self.assertFalse(obs[2].any())
        self.assertEqual(obs[1, 2], 0)

    def test_wait_and_vanished_selection_suppress_valid_native_submissions(self):
        f = Fixture()
        f.see(20)
        f.see(21)
        own, ai = f.vehicles[10], f.bots[10]
        attempts = []
        def attempt(bot, now):
            attempts.append((bot.entity_id, now))
            bot.shots += 1
            return 99
        c = f.team(Choose())
        c.sample(0.)
        self.assertEqual(c.nominate(own, ai, 20), 21)
        ai.target_id = 20
        self.assertIsNone(c.submission(own, 11., attempt))
        ai.target_id = 21
        self.assertEqual(c.submission(own, 12., attempt), 99)
        ai.visible.remove(21)
        self.assertEqual(c.nominate(own, ai, 20), 20)
        self.assertIsNone(c.submission(own, 13., attempt))
        ai.target_id = 20
        w = f.team('wait')
        w.sample(0.)
        self.assertEqual(w.nominate(own, ai, 20), 20)
        self.assertIsNone(w.submission(own, 14., attempt))
        self.assertEqual(attempts, [(10, 12.)])
        self.assertEqual(c.counts['suppressed_stale'], 2)
        self.assertEqual(w.counts['suppressed_wait'], 1)

    def test_passive_teacher_uses_first_actual_command_and_excludes_unoffered_slot(self):
        f = Fixture()
        f.see(20)
        f.see(21)
        c = f.team(None)
        c.sample(0.)
        ai = f.bots[10]
        own = f.vehicles[10]
        ai.target_id = 21
        def accept(bot, now):
            bot.shots += 1
        c.submission(own, 10.5, accept)
        ai.target_id = 20
        c.submission(own, 10.6, accept)
        c.sample(300.)
        self.assertEqual(c.frames[-1]['obs'][0, 10], 1)  # previous slot 1
        f.see(22)
        ai.target_id = 22
        c.submission(own, 310., accept)
        c.sample(320.)
        own.damage = 13
        f.vehicles[20].health -= 13
        stats, data = c.finish(f.receipt())
        np.testing.assert_array_equal(data['teacher_actions'][:, 0], [2, -1, 0])
        self.assertTrue((data['teacher_actions'][:, 1:] == -1).all())
        np.testing.assert_array_equal(data['teacher_valid'][:, 0], [1, 0, 1])
        np.testing.assert_array_equal(data['credited_damage'], [0, 0, 13])
        np.testing.assert_array_equal(data['enemy_hp_remaining'], [700, 700, 700, 687])
        np.testing.assert_array_equal(data['done'], [0, 0, 1])
        self.assertEqual(stats['late'], dict(multiple_rows=2, multiple_select=0, multiple_wait=1, multiple_unknown=1))
        self.assertEqual(stats['passed_submissions'], 3)
        self.assertFalse(data['sampled'])

    def test_rejects_illegal_policy_selection_and_partial_online_rooms(self):
        class Invalid(Choose):
            def act(self, *args, **kwargs):
                return np.full(7, 8), np.zeros(7), .5
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            Fixture().team(Invalid()).sample(0.)
        f = Fixture()
        f.arena.players = {1: object()}
        def run(*args, on_start):
            on_start(f.director, [])
        with patch.object(room, 'run_game', run), self.assertRaisesRegex(RuntimeError, 'offline'):
            room.collect_game('unused', 'fort', 1, 0, 1, None)

    def test_uniform_and_greedy_peer_sampling_contract(self):
        f = Fixture()
        f.see(20)
        f.see(21)
        c = f.team('uniform')
        c.sample(0.)
        _, data = c.finish(f.receipt())
        self.assertFalse(data['sampled'])
        self.assertAlmostEqual(float(data['logp'][0, 0]), -np.log(3), places=6)
        self.assertTrue(np.all(data['actions'][0, 1:] == 0))
        peer = f.team(Choose())
        peer.sample(0.)
        _, data = peer.finish(f.receipt())
        self.assertFalse(data['sampled'])
        self.assertFalse(data['teacher_valid'].any())


if __name__ == '__main__':
    unittest.main()
