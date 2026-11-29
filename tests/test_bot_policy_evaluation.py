import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from solbreaker.bot_ai import BotDirector
from solbreaker.bot_movement import BotMovement
from solbreaker.bot_policy_evaluation import _position_activity, summarize
from solbreaker.learned_bot import MovementPrediction


def vehicle(eid, team, x, z):
    return SimpleNamespace(entity_id=eid, team=team, alive=True, account_id=None, definition=object(), death_at=0.,
                           speed=0., pose=SimpleNamespace(position=(x, 0., z)))


class MovementIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.own = vehicle(10, 1, 0., 0.)
        self.ally = vehicle(11, 1, 10., 0.)
        self.far_ally = vehicle(12, 1, 90., 0.)
        self.enemy = vehicle(20, 2, 1., 0.)
        self.dead_ally = vehicle(13, 1, 3., 0.)
        self.dead_ally.alive = False
        tanks = (self.own, self.ally, self.far_ally, self.enemy, self.dead_ally)
        self.arena = SimpleNamespace(vehicles={v.entity_id:v for v in tanks}, training_bots={10:object(), 20:object()},
                                     STEP=1/60, step_count=0, terrain=SimpleNamespace(
                                         MIN=-50., MAX_X=250., MIN_Z=10., MAX_Z=100., height=lambda x, z: 0.))
        self.policy = Mock()
        self.policy.predict.return_value = MovementPrediction(6., 15., 15., 6., .8, True, 'turn_right')
        self.movement = BotMovement(self.policy, (1,))

    def sample(self, times=range(7)):
        for second in times:
            self.arena.step_count = 60*second + 1
            self.own.pose.position = (0., 0., float(second))
            self.movement.sample(self.arena, ())
            self.arena.step_count += 1
            self.movement.sample(self.arena, ())

    def test_causal_seconds_and_known_teammates_only(self):
        self.sample()
        self.policy.predict.assert_called_once()
        args, kwargs = self.policy.predict.call_args
        self.assertEqual(args[0], [(0., float(s)) for s in range(7)])
        context = kwargs['context']
        self.assertEqual((context.center, context.ally, context.support, context.support_count),
                         ((100., 55.), (10., 0.), (10., 0.), 1))
        self.assertEqual(self.movement.predictions.keys(), {self.own.entity_id})
        self.assertEqual(self.movement.stats['forecast_turn_right'], 1)

    def test_default_and_opt_in_director(self):
        self.arena.training_bots = {}
        with patch.dict(os.environ, {'SOLBREAKER_BOT_POLICY':'local.json'}), patch(
                'solbreaker.learned_bot.MovementPolicy.load', return_value=self.policy) as load:
            director = BotDirector(self.arena, use_local_policy=False)
            self.assertIsNone(director.movement)
            load.assert_not_called()
            director = BotDirector(self.arena)
            self.assertIs(director.movement.policy, self.policy)
            load.assert_called_once_with('local.json')
        with patch.dict(os.environ, {'SOLBREAKER_BOT_POLICY':''}):
            self.assertIsNone(BotDirector(self.arena).movement)

    def test_turn_uses_two_clear_segments_and_never_crosses_a_blocker(self):
        self.sample()
        nav = Mock(cell=2.)
        search = SimpleNamespace(blocked=frozenset((12,)), climb_edges=object())
        waypoint = (0., 0., 16.)
        for answers, changes in (([False], False), ([True, False], False), ([True, True], True)):
            nav.clear.reset_mock()
            nav.clear.side_effect = answers
            result, coast = self.movement.travel(self.own, waypoint, nav, search)
            self.assertEqual(result != waypoint, changes)
            self.assertFalse(coast)
            self.assertEqual(nav.clear.call_count, len(answers))
            for call in nav.clear.call_args_list:
                self.assertEqual(call.kwargs, {'blocked': search.blocked, 'climb_edges': search.climb_edges})
            self.assertLessEqual(abs(result[0] - waypoint[0]), nav.cell)

    def test_braking_spawning_and_respawn_history(self):
        self.policy.predict.return_value = MovementPrediction(0., 1., 1., 0., .1, True, 'brake')
        self.sample()
        point = (0., 0., 16.)
        self.own.speed = 0.
        self.assertEqual(self.movement.travel(self.own, point, None, None), (point, False))
        self.own.speed = 4.
        self.assertEqual(self.movement.travel(self.own, point, None, None), (point, True))
        self.own.death_at = 11.
        self.assertEqual(self.movement.travel(self.own, point, None, None), (point, False))
        self.sample(range(7, 13))
        self.assertEqual(self.policy.predict.call_count, 1)
        self.sample(range(13, 14))
        self.assertEqual(self.policy.predict.call_count, 2)


class PairedEvaluationTests(unittest.TestCase):
    def test_custom_position_controller_publishes_its_own_counts(self):
        director = SimpleNamespace(position_orders=SimpleNamespace(order=Mock()),
                                   position_policy_stats={'decisions':7})
        self.assertEqual(_position_activity(director), {'position_policy':{'decisions':7}})
        director.position_orders.opponent_stats = {}
        self.assertEqual(_position_activity(director), {'position_policy':{'decisions':7},
                                                       'opponent_position_policy':{}})

    @staticmethod
    def match(side, winner, damage):
        return dict(map='one', seed=20, learned_team=side, winner=winner, seconds=240.,
                    finish_reason='capture' if winner else 'timeout', step_wall_seconds=24.,
                    teams={'1': {'damage':damage[0], 'survivors':3}, '2':{'damage':damage[1], 'survivors':2}})

    def test_counts_policy_results_not_spawn_side_results(self):
        a, b = self.match(1, 1, (100,40)), self.match(2, 0, (50,60))
        summary = summarize((a,b))
        self.assertEqual(summary['learned']['points'], 1.5)
        self.assertEqual(summary['baseline']['points'], .5)
        self.assertEqual(summary['learned']['captures'], 1)
        self.assertEqual(summary['learned']['damage'], 160)
        self.assertEqual(summary['pair_differences'][0]['mean_damage_margin'], 35.)
        self.assertEqual(summary['simulation_speed'], 10.)
        for rejected in ((), (a,), (a,a)):
            with self.assertRaises(ValueError):
                summarize(rejected)


if __name__ == '__main__':
    unittest.main()
