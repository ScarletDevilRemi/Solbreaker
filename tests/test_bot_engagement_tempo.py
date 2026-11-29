import unittest
from types import SimpleNamespace

from solbreaker.bot_engagement_tempo import SeatTempo, replay_tempo, shot_times
from solbreaker.bot_policy_evaluation import run_match


class TempoTests(unittest.TestCase):
    def test_one_and_no_launch_do_not_acquire_an_interval(self):
        for times in ([], [9.]):
            result = shot_times(times, 12.)
            self.assertEqual(result['interval_seconds'], [])
            self.assertIsNone(result['median_interval_seconds'])
            self.assertEqual(result['first_shot_seconds'], times[0] if times else None)

    def test_historical_owner_uses_active_period_and_death(self):
        match = dict(shots=[11.5, 14., 16.], evidence=dict(period_start=10., period_end=30., owner_death=20.))
        row = replay_tempo(match, survived=False)
        self.assertEqual((row['alive_seconds'], row['first_shot_seconds'], row['last_shot_seconds']), (10., 1.5, 6.))
        self.assertEqual(row['interval_seconds'], [2.5, 2.])
        self.assertEqual(row['median_interval_seconds'], 2.25)
        with self.assertRaises(ValueError):
            replay_tempo(match, survived=True)
        match['shots'].append(22.)
        with self.assertRaises(ValueError):
            replay_tempo(match, survived=False)

    def test_prior_perception_and_actual_own_exposure_clip_at_death(self):
        bot = SimpleNamespace(entity_id=9, flags=0, death_at=None, alive=True, pose=SimpleNamespace(position=(0.,0.,0.)))
        ai = SimpleNamespace(visible=set(), known={}, FORWARD=1, REVERSE=2, LEFT=4, RIGHT=8)
        traffic = SimpleNamespace(immobilized=lambda vehicle:False, by_entity={})
        arena = SimpleNamespace(vehicles={9:bot}, training_bots={9:ai},
                                spawn_slots={9:(1,3)}, bot_director=SimpleNamespace(traffic=traffic))
        observer = SeatTempo(arena, [1, 3], 10.)
        bot.death_at = 0.  # A living arena vehicle has a zero death timestamp.
        ai.known[55] = object()
        bot.flags = 1
        observer.tick(11.)
        self.assertEqual(observer.result(11.)['alive_seconds'], 1.)
        ai.visible.add(55)
        bot.pose.position = (1.,0.,0.)
        bot.flags = 4
        observer.tick(12.)
        observer.record_shot(12, 11.)
        observer.record_shot(9, 12.)
        bot.death_at, bot.alive = 12.25, False
        observer.tick(13.)
        observer.tick(14.)
        row = observer.result(20.)
        self.assertEqual(row['shots'], 1)
        self.assertEqual(row['first_visible_seconds'], 2.)
        self.assertEqual(row['perception_seconds'], {'none_known':1., 'known_only':1., 'visible':.25})
        self.assertEqual(row['slow_seconds_by_state'], {'no_drive_input':1., 'turn_only_input':.25})
        self.assertEqual(row['alive_seconds'], 2.25)
        with self.assertRaises(ValueError):
            SeatTempo(arena, (1,4), 10.)

    def test_observation_requires_per_slot_output(self):
        with self.assertRaisesRegex(ValueError, 'per-slot'):
            run_match(None, None, 2, 1, tempo_seat=(1,0))
