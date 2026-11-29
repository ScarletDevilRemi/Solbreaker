"""Optional HUD team focus and its handoff to the ordinary game controls."""

from collections import Counter
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock

from solbreaker.arena import Arena
from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_ai import BotDirector, DIFFICULTIES, TrainingBot
from solbreaker.bot_elo_series import _checkpoint
from solbreaker.bot_team_focus import TeamFocus
from tests.test_bot_combat import vehicle


class TeamFocusTests(unittest.TestCase):
    def setUp(self):
        self.board = TeamFocus()
        self.stats = Counter()
        self.actors = {10: N(health=1000), 11: N(health=900), 12: N(health=500)}
        self.arena = N(vehicles=self.actors)

    def select(self, actor, visible, chosen, now, eligible=None):
        candidates = [(eid, None) for eid in (visible if eligible is None else eligible)]
        ai = N(visible=set(visible))
        return self.board.choose(self.arena, N(entity_id=actor), ai, candidates, chosen, now, self.stats)

    def test_shared_contacts_are_fresh_personal_and_count_each_reporter_once(self):
        self.assertEqual(self.select(1, [10, 11], 10, 1.0), 10)
        self.assertEqual(self.select(2, [11], 11, 1.03), 11)
        self.assertEqual(self.select(1, [10, 11], 10, 1.08), 11)
        self.assertEqual(self.select(1, [10, 11], 10, 1.29), 10)
        self.select(2, [11], 11, 2.0)
        self.select(2, [], None, 2.05)
        self.assertEqual(self.select(1, [10, 11], 10, 2.08), 10)
        self.assertEqual(self.stats['focus_shared_override_decisions'], 1)

    def test_objective_shortlist_and_hidden_bars_are_respected(self):
        self.actors[13] = N()  # Hidden/remembered contact with no readable HP.
        self.select(2, [11, 12], 11, 2.0)
        self.assertEqual(self.select(1, [10, 11, 12], 10, 2.05, eligible=[10, 13]), 10)
        self.assertEqual(self.select(1, [10, 12], 10, 2.05, eligible=[10, 12, 13]), 12)
        self.assertEqual(self.select(1, [], 13, 2.1, eligible=[10, 13]), 13)
        self.assertNotIn(1, self.board.reports)

    def test_checkpoint_switches_choice_only_for_its_named_encounter_side(self):
        bot = vehicle(1, 1, (0., 0., 0.))
        nearer = vehicle(10, 2, (10., 0., 0.))
        weaker = vehicle(11, 2, (20., 0., 0.))
        nearer.health, weaker.health = 1000, 500
        ai = TrainingBot(1)
        ai.known = {10: (nearer.pose.position, 5.), 11: (weaker.pose.position, 5.)}
        ai.visible = set(ai.known)
        capture = BaseCapture(CapturePoint((20., 0., 0.), radius=4.))
        arena = N(vehicles={1: bot, 10: nearer, 11: weaker}, training_bots={1: ai}, players={}, STEP=Arena.STEP,
                  world=None, base_capture=capture, battle_mode='encounter', started=1., finished_at=None)
        director = BotDirector(arena, use_local_policy=False)
        director.traffic.immobilized = lambda _: True

        def choose(teams, now):
            director.set_match_strategy(teams)
            if director.match_strategy:
                # Movement has separate capture-pressure tests. Run the real
                # director decision through its ordinary target-to-controls handoff.
                director.match_strategy.order = lambda bot, ai, now, ordinary, seen: ordinary
            ai.target_id = None
            director._drive(bot, ai, now)
            return ai.target_id

        self.assertEqual(choose({}, 2.), 10)
        self.assertEqual(choose({1: 'capture-pressure', 2: 'capture-pressure-focus'}, 3.), 10)
        self.assertEqual(choose({1: 'capture-pressure-focus'}, 4.), 11)
        self.assertEqual(director.match_strategy.stats[1]['focus_override_decisions'], 1)
        self.assertEqual(choose({1: 'capture-support-focus'}, 4.), 11)
        self.assertIsNone(ai.pilot_contact)
        for pilot in ('capture-support-pilot', 'combat-pilot', 'scoreboard-pilot'):
            self.assertEqual(choose({1: pilot}, 4.), 11)
            for index in range(1, 12):
                director._drive(bot, ai, 4. + index * director.DECISION_TICKS * arena.STEP)
            self.assertGreater(director.match_strategy.stats[1]['pilot_steady_decisions'], 0)
        director.set_match_strategy({})
        self.assertIsNone(ai.pilot_contact)
        arena.battle_mode = 'supremacy'
        self.assertEqual(choose({1: 'capture-pressure-focus'}, 5.), 10)
        arena.battle_mode = 'encounter'
        # An ordinary capture threat restricts the choice to the visible capper.
        capture.totals = (0., 10.)
        weaker.health, nearer.health = 1000, 1
        self.assertEqual(choose({1: 'capture-pressure-focus'}, 6.), 11)

    def test_focus_choice_still_requires_stock_visibility_reaction_reload_and_cadence(self):
        bot = vehicle(1, 1, (0., 0., 0.))
        bot.mad_cloaked = False
        opponent = vehicle(12, 2, (10., 0., 0.))
        self.assertEqual(self.select(1, [10, 12], 10, 1.), opponent.entity_id)
        ai = TrainingBot(1)
        arena = N(training_bots={1: ai}, started=1., finished_at=None, world=object(),
                  mad_games_mode=False, uprising=None, _fire_vehicle=Mock(),
                  aim_hit=Mock(return_value=(opponent.entity_id, None)))
        fire = lambda at: Arena._training_bot_fire(arena, bot, opponent, at, ai)
        bot.reload_at = 20.
        fire(10.)
        arena.aim_hit.assert_not_called()
        bot.reload_at = 0.
        fire(11.)
        fire(11.1)
        self.assertEqual(arena.aim_hit.call_count, 1)
        arena.aim_hit.return_value = (None, None)
        fire(11.5)
        arena.aim_hit.return_value = (opponent.entity_id, None)
        fire(12.)
        fire(12.25)
        arena._fire_vehicle.assert_not_called()
        fire(12.75)
        arena._fire_vehicle.assert_called_once_with(bot, 12.75)
        bot.ammo = 0
        fire(13.5)
        arena._fire_vehicle.assert_called_once()

    def test_pilot_uses_original_random_cursor_sample_and_only_shortens_input_cadence(self):
        normal, pilot = TrainingBot(1), TrainingBot(1)
        for ai in (normal, pilot):
            ai.visible = {10}
            ai.target_id = 10
        dt = BotDirector.DECISION_TICKS * Arena.STEP
        for tick in range(12):
            now = tick * dt
            pilot.observe_pilot_contact(10, now, now + dt)
            baseline = normal.aim_point(10, (0., 0., 0.), now)
            actual = pilot.aim_point(10, (0., 0., 0.), now)
            self.assertEqual(pilot.aim, normal.aim)
            factor = 1. if now < pilot.profile.reaction_seconds else DIFFICULTIES['hard'].aim_error / normal.profile.aim_error
            for a, b, center in zip(actual, baseline, (0., pilot.AIM_HEIGHT, 0.)):
                self.assertAlmostEqual(a - center, (b - center) * factor)
            self.assertEqual(pilot.random.getstate(), normal.random.getstate())
        self.assertIs(pilot.profile, normal.profile)
        self.assertTrue(pilot.shot_check_due(now))
        for step in (1, 2, 3):
            at = now + step * dt
            pilot.observe_pilot_contact(10, at, at + dt)
            self.assertEqual(pilot.shot_check_due(at), step == 3)
        self.assertFalse(pilot.sight_confirmed(10, True, at))
        # Acquiring the game's physical reticle still starts the full ordinary timer.
        self.assertFalse(pilot.sight_confirmed(10, True, at + 0.3))
        self.assertTrue(pilot.sight_confirmed(10, True, at + 0.61))
        # After sight loss the saved deadline is the ordinary 0.25s deadline.
        pilot.visible.clear()
        self.assertFalse(pilot.shot_check_due(at + 0.16))
        self.assertTrue(pilot.shot_check_due(at + 0.26))
        pilot.visible.add(10)
        pilot.observe_pilot_contact(10, at + 1., at + 1. + dt)
        self.assertFalse(pilot._pilot_steady(10, at + 1.))
        pilot.observe_pilot_contact(11, at + 1.01, at + 1.01 + dt)
        self.assertFalse(pilot._pilot_steady(10, at + 1.01))

    def test_focus_and_pilot_strategy_source_bindings(self):
        for name in ('capture-pressure-focus', 'capture-support-focus', 'capture-support-pilot',
                     'combat-pilot', 'scoreboard-pilot', 'objective-pilot'):
            sources = _checkpoint('candidate', None, name)['strategy_sources']
            self.assertIn('bot_team_focus.py', sources)
            self.assertEqual('bot_ai.py' in sources, name.endswith('-pilot'))
            self.assertEqual('bot_objective_access.py' in sources, name == 'objective-pilot')
