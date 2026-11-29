from collections import Counter
from types import SimpleNamespace as N
import unittest

from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_match_strategy import MatchStrategy
from solbreaker.bot_orders import Order
from solbreaker.bot_win_seeking import WinSeeking


class WinSeekingTests(unittest.TestCase):
    def setUp(self):
        self.tanks = {i:N(entity_id=i, team=1, kills=0, alive=True, account_id=None,
                          pose=N(position=(0.,0.,50.+i)), consumables=()) for i in range(1,8)}
        # The enemy exposes score and team identity only.
        self.tanks[90] = N(team=2, kills=0)
        self.drivers = {i:N(target_id=None, visible=set()) for i in range(1,8)}
        self.flag = BaseCapture(CapturePoint((0.,0.,0.)))
        self.arena = N(vehicles=self.tanks, training_bots=self.drivers, base_capture=self.flag,
                       battle_mode='encounter', players={}, started=1., finished_at=None, battle_seconds=420.)
        self.counts = Counter()
        self.policy = WinSeeking()

    def test_score_events_delay_stagnation_but_cannot_delay_the_clock_forever(self):
        def state(t): return self.policy.review(self.arena, 1, t, self.counts)
        self.assertEqual(state(1.), 'opening')
        self.tanks[1].kills = 1
        self.assertEqual(state(80.), 'opening')
        self.assertEqual(state(91.), 'opening')
        self.assertEqual(state(126.), 'press')
        self.tanks[2].kills = 1
        self.assertEqual(state(130.), 'press')
        self.assertEqual(self.counts['win_seeking_press'], 1)
        self.policy = WinSeeking()
        self.assertEqual(state(211.), 'press')

    def test_clock_allows_fractional_point_and_distinguishes_an_unwinnable_flag(self):
        self.flag.totals = (35.7, 90.)
        self.tanks[90].kills = 4
        for i in range(2,8): self.tanks[i].alive = False
        self.assertEqual(self.policy.review(self.arena, 1, 401., self.counts), 'press')
        self.assertEqual(self.policy.review(self.arena, 1, 403., self.counts), 'deny')
        self.tanks[1].kills = 4
        self.assertEqual(self.policy.review(self.arena, 1, 404., self.counts), 'finish')

    def test_dedicated_runners_approach_through_contact_and_stay_in_the_circle(self):
        director = N(arena=self.arena,orders=N(home_centers={1:(0.,0.,90.)}))
        p = MatchStrategy(director, {1:MatchStrategy.WIN_SEEKING})
        ordinary = Order('investigate', (20.,0.,50.), 7.)
        def order(i,t):return p.order(self.tanks[i], self.drivers[i], t, ordinary, True)
        self.assertIs(order(1,1.), ordinary)
        self.assertEqual([i for i in self.drivers if order(i,91.).kind=='capture'], [1,2,3])
        self.tanks[2].pose.position=(1.,0.,3.)
        self.assertEqual(order(2,97.).goal,(1.,0.,3.))
        self.flag.blocked=True
        self.assertIs(order(2,98.),ordinary)
        self.flag.blocked=False
        self.tanks[90].kills=4
        for i in range(2,8):self.tanks[i].alive=False
        self.flag.totals=(0.,95.)
        self.assertEqual(order(1,415.).kind,'defend')
        self.flag.totals=(0.,10.)
        self.assertIs(order(1,417.),ordinary)
