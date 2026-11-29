import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker.bot_ai import BotDirector, TrainingBot

from solbreaker.bot_opening import ARMS, OpeningChoices, OpeningPolicy
from solbreaker.bot_opening_training import fit_scores


class OpeningChoicesTests(unittest.TestCase):
    def setUp(self):
        p = lambda x: SimpleNamespace(position=(x, 0., 0.))
        allied = {i:SimpleNamespace(entity_id=i, team=1, pose=p(i*10.)) for i in range(1, 6)}
        enemy = SimpleNamespace(entity_id=11, team=2, pose=p(9.))
        self.arena = SimpleNamespace(started=0., step_count=0, simulation_time=0., battle_mode='encounter',
                                     base_capture=SimpleNamespace(point=p(0.)), vehicles={**allied, 11:enemy})
        self.patrols = {i:((i+100., 1., i+75.), (50., 0., 40.)) for i in self.arena.vehicles}
        self.director = SimpleNamespace(arena=self.arena, patrols=self.patrols)
        self.ai = SimpleNamespace(patrol_index=0)
        self.stock = (51., 0., 41.)

    def test_stock_and_scope(self):
        choice = OpeningChoices(self.director, 'stock', (1,))
        self.assertEqual(choice.goal(1, self.ai, self.stock), self.stock)
        choice = OpeningChoices(self.director, 'circle', (1,))
        self.assertEqual(choice.goal(11, self.ai, self.stock), self.stock)
        self.assertEqual(choice.goal(1, self.ai, self.stock), (0.,0.,0.))
        self.ai.patrol_index = 3
        self.assertEqual(choice.goal(1, self.ai, self.stock), self.stock)
        self.ai.patrol_index = 0
        self.arena.started = 10.
        self.arena.simulation_time = 100.
        self.assertEqual(choice.goal(1, self.ai, self.stock), self.stock)
        self.arena.battle_mode = 'elimination'
        self.assertFalse(OpeningChoices(self.director, 'circle', (1,)).goals)

    def test_independent_sides_keep_their_own_goal_and_query_counts(self):
        choice = OpeningChoices(self.director, {1: 'three_circle', 2: 'circle'}, (1, 2))
        self.assertEqual(choice.team_stats[1], {'configured_seats': 5, 'changed_initial_goals': 3})
        self.assertEqual(choice.team_stats[2], {'configured_seats': 1, 'changed_initial_goals': 1})
        self.arena.started = self.arena.simulation_time = 4.
        self.assertEqual(choice.goal(11, self.ai, self.stock), (0., 0., 0.))
        self.assertEqual(choice.goal(5, self.ai, self.stock), self.stock)
        self.assertEqual(choice.team_stats[1]['live_goal_queries'], 0)
        self.assertEqual(choice.team_stats[2]['live_goal_queries'], 1)
        self.assertEqual(choice.stats['live_goal_queries'], 1)
        with self.assertRaisesRegex(ValueError, 'action or team'):
            OpeningChoices(self.director, {1: 'circle'}, (1, 2))

    def test_one_seat_policy_keeps_the_entire_friendly_roster_as_context(self):
        near = OpeningChoices(self.director, 'three_circle', (1,), entities={5})
        self.assertEqual(near.stats['configured_seats'], 1)
        self.assertFalse(near.goals)
        choice = OpeningChoices(self.director, 'circle', (1,), entities={5})
        self.assertEqual(set(choice.goals), {5})
        buddy = OpeningChoices(self.director, 'teammate_lane', (1,), entities={5})
        self.assertEqual(buddy.goals, {5:self.patrols[4][0]})

    def test_local_server_opt_in_loads_and_control_matches_ignore_it(self):
        self.arena.training_bots = {eid:TrainingBot(eid) for eid in self.arena.vehicles}
        with TemporaryDirectory() as root:
            path = Path(root)/'opening.json'
            OpeningPolicy((0., 1., 0., 0.), 12).save(path)
            options = {'SOLBREAKER_OPENING_POLICY':str(path), 'SOLBREAKER_TARGET_POLICY':'',
                       'SOLBREAKER_BOT_POLICY':'', 'SOLBREAKER_BOT_GATE':''}
            with patch.dict(os.environ, options):
                actual = BotDirector(self.arena)
                self.assertEqual(actual.opening_policy_stats['changed_initial_goals'], 6)
                self.assertIsNone(BotDirector(self.arena, use_local_policy=False).opening_choices)

    def test_nearest_three_and_allied_spawn_lane_use_public_initial_geometry(self):
        choice = OpeningChoices(self.director, 'three_circle', (1,))
        self.assertEqual(set(choice.goals), {1,2,3})
        buddy = OpeningChoices(self.director, 'teammate_lane', (1,))
        self.assertEqual(buddy.goals[1], self.patrols[2][0])
        self.assertEqual(buddy.goals[5], self.patrols[4][0])
        self.assertNotIn(11, buddy.goals)
        # Subsequent movements have no influence on this one-time decision.
        self.arena.vehicles[2].pose.position = (1000., 0., -100.)
        self.assertEqual(buddy.goal(1, self.ai, self.stock), self.patrols[2][0])
        self.arena.started = 3.; self.arena.step_count = 1
        with self.assertRaisesRegex(ValueError, 'before'):
            OpeningChoices(self.director, 'circle', (1,))


def match(side, winner):
    team = dict(base_peak=0., base_occupied_seconds=0., survivors=3, damage=100., initial_health=1000.)
    return dict(map='map', seed=80, learned_team=side, seconds=100., winner=winner,
                teams={'1':team,'2':team.copy()}, finish_reason='elimination', step_wall_seconds=4.)


class OpeningBanditTests(unittest.TestCase):
    def test_an_extra_win_beats_four_draws_only_under_the_win_objective(self):
        def games(outcomes):
            rows = []
            for i, outcome in enumerate(outcomes):
                side = i % 2 + 1
                winner = 0 if outcome == 'D' else side if outcome == 'W' else 3-side
                row = match(side, winner)
                row['seed'] = i // 2
                rows.append(row)
            return rows
        groups = {arm:games('WWDDDD') for arm in ARMS}
        groups['circle'] = games('WWWLLL')
        self.assertEqual(fit_scores(groups, 7)[0].arm, 'circle')
        self.assertEqual(fit_scores(groups, 7, objective='elo-score')[0].arm, 'stock')
        groups = {arm:games('LLLLLL') for arm in ARMS}
        groups['teammate_lane'] = games('DDDDDD')
        self.assertEqual(fit_scores(groups, 7)[0].arm, 'teammate_lane')

    def test_rewards_choose_highest_mean_and_keep_stock_on_exact_tie(self):
        groups = {arm:[match(1,1),match(2,1)] for arm in ARMS}
        groups['teammate_lane'][0]['teams']['1']['damage'] = 1000000
        groups['teammate_lane'][0]['teams']['1']['base_peak'] = 99
        fitted, _ = fit_scores(groups, 7)
        self.assertEqual(fitted.arm, 'stock')
        groups['three_circle'] = [match(1,1), match(2,2)]
        fitted, metrics = fit_scores(groups, 7)
        self.assertEqual(fitted.arm, 'three_circle')
        self.assertEqual(fitted.games_per_arm, 2)
        self.assertEqual(metrics['three_circle']['utility'], 1.)
        groups['circle'][0]['seed'] = 81
        with self.assertRaisesRegex(ValueError, 'both side'):
            fit_scores(groups, 7)

    def test_round_trip_and_document_validation(self):
        policy = OpeningPolicy((0., .2, .3, -.3), 12)
        with TemporaryDirectory() as root:
            path = Path(root) / 'policy.json'
            policy.save(path)
            self.assertEqual(policy, OpeningPolicy.load(path))
            data = json.loads(path.read_text()); data['utilities'][0] = float('inf')
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'rewards'):
                OpeningPolicy.load(path)


if __name__ == '__main__':
    unittest.main()
