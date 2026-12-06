from collections import Counter
from types import SimpleNamespace as N
import unittest

from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_match_strategy import MatchStrategy
from solbreaker.bot_orders import Order
from solbreaker.bot_win_seeking import WinSeeking
from tests.rl_support import GAME, requires_game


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

    def test_unknown_variant_or_team_is_rejected(self):
        director = N(arena=self.arena, orders=N(home_centers={1:(0.,0.,90.)}))
        with self.assertRaises(ValueError):
            MatchStrategy(director, {1: 'capture-support'})
        with self.assertRaises(ValueError):
            MatchStrategy(director, {3: MatchStrategy.WIN_SEEKING})


@requires_game
class HeadlessWinSeekingGameTests(unittest.TestCase):
    """Team 1 on the scripted strategy, team 2 stock, in real headless games."""

    def test_game_runs_to_the_end_and_the_strategy_acts(self):
        from solbreaker.rl import arena_factory as af
        match = af.build_arena(GAME, 'fort', 5001, strategies={1: MatchStrategy.WIN_SEEKING})
        try:
            director = match.arena.bot_director
            strategy = director.match_strategy
            self.assertIsNotNone(strategy)
            self.assertEqual(set(strategy.stats), {1})
            self.assertEqual(set(director.team_focus), {1})
            # Loading-time preparation ran: every team 1 bot was classified.
            counts = strategy.stats[1]
            self.assertEqual(counts['ordinary_circle_reachable'] + counts['ordinary_circle_disconnected'], 7)
            limit = round(match.arena.battle_seconds / af.STEP) + 2
            while not match.finished and match.tick < limit:
                match.advance(60)
            self.assertTrue(match.finished)
            self.assertGreater(sum(n for key, n in counts.items() if key.startswith('win_seeking_')), 0)
            self.assertGreater(counts['focus_multi_contact_decisions'] + counts['pilot_steady_decisions'], 0)
            # Team 2 stays stock: no strategy state on its bots.
            for eid, ai in match.arena.training_bots.items():
                if match.arena.vehicles[eid].team == 2:
                    self.assertIsNone(ai.pilot_contact)
                    self.assertFalse(hasattr(ai, 'shell_feedback'))
        finally:
            match.close()

    def test_strategy_can_be_selected_after_construction_and_cleared(self):
        from solbreaker.rl import arena_factory as af
        match = af.build_arena(GAME, 'fort', 5001)
        try:
            director = match.arena.bot_director
            self.assertIsNone(director.match_strategy)
            director.set_match_strategy({1: MatchStrategy.WIN_SEEKING})
            strategy = director.match_strategy
            counts = strategy.stats[1]
            self.assertEqual(counts['ordinary_circle_reachable'] + counts['ordinary_circle_disconnected'], 7)
            match.advance(600)
            self.assertGreater(strategy.win_seeking[1].next_review, 0.)
            director.set_match_strategy(None)
            self.assertIsNone(director.match_strategy)
            self.assertEqual(director.team_focus, {})
            self.assertTrue(all(ai.pilot_contact is None for ai in match.arena.training_bots.values()))
            match.advance(60)
        finally:
            match.close()


if __name__ == '__main__':
    unittest.main()
