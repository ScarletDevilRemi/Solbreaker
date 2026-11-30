from types import SimpleNamespace as N
import unittest

from solbreaker.arena import Arena
from solbreaker.base_capture import BaseCapture, CapturePoint
from solbreaker.bot_ai import BotDirector
from solbreaker.bot_match_strategy import MatchStrategy
from solbreaker.bot_orders import Order
from solbreaker.consumables import ConsumableSpec, ConsumableState, COOLDOWN, REPAIR, RESTORE
from solbreaker.modules import TrackSpec, TrackState


class StrategyTests(unittest.TestCase):
    def setUp(self):
        point = CapturePoint((0., 0., 0.))
        self.capture = BaseCapture(point)
        self.drivers = {}
        self.tanks = {}
        for i in range(1, 6):
            self.tanks[i] = N(entity_id=i, alive=True, account_id=None, team=1,
                              pose=N(position=(0., 0., i*10.+30.)), consumables=())
            self.drivers[i] = N(target_id=None, visible=set())
        # Hidden enemies expose team identity only. Access to their current
        # position, life, equipment or target would make this fixture fail.
        self.tanks[20] = N(team=2)
        self.arena = N(battle_mode='encounter', base_capture=self.capture, started=10.,
                       finished_at=None, battle_seconds=420., vehicles=self.tanks,
                       training_bots=self.drivers, players={})
        self.director = N(arena=self.arena, orders=N(home_centers={1:(0.,0.,90.)}))
        self.policy = MatchStrategy(self.director,{1:'capture-support'})

    def order(self, i, at, *, stock=None, seen=False):
        return self.policy.order(self.tanks[i], self.drivers[i], at, stock, seen)

    def test_opening_slots_preserve_other_orders_and_replace_stranded_allies(self):
        first = self.order(1, 10.); second = self.order(2, 10.)
        self.assertTrue(all(self.capture.point.contains(v.goal) and v.kind=='capture' for v in (first,second)))
        self.assertNotEqual(first.goal, second.goal)
        patrol = Order('investigate',(100.,0.,0.),5.)
        self.assertIs(self.order(4,10.,stock=patrol),patrol)
        self.assertIsNone(self.order(1,34.,stock=first))
        self.assertEqual(self.policy.stats[1]['stall_handoffs'],2)
        self.assertEqual(set(self.policy.sides[1].roles),{3,4})
        self.tanks[3].pose.position = (0.,0.,5.)
        self.assertEqual(self.order(3,62.).kind,'capture')
        self.assertIn(3,self.policy.sides[1].roles)

    def test_visible_combat_and_positive_or_contested_flag(self):
        self.capture.totals = (14.,0.)
        self.tanks[1].pose.position = (0.,0.,4.)
        self.assertEqual(self.order(1,10.,seen=True).kind,'capture')
        self.assertIsNone(self.order(2,10.,seen=True))
        self.capture.blocked = True
        self.assertIsNone(self.order(1,11.,seen=True))
        self.capture.totals = (0.,80.)
        self.assertEqual(self.order(2,12.,seen=True).kind,'capture')
        self.assertEqual(self.policy.stats[1]['capture_with_contact'],2)

    def test_unselected_team_and_other_mode_do_not_read_or_change_actor_state(self):
        reference = Order('regroup',(0.,0.,10.),2.)
        self.assertIs(self.policy.order(self.tanks[20],None,0.,reference,False),reference)
        self.arena.battle_mode = 'supremacy'
        self.assertIs(self.order(1,20.,stock=reference),reference)
        self.assertFalse(self.policy.sides[1].roles)
        self.assertFalse(self.policy.stats[1])

    def test_equipped_repair_really_restores_a_track_and_honors_cooldown(self):
        arena = Arena([dict(id=1,nickname='Local')], b'', N(height=lambda x,z:0.),now=1.,solo=True)
        self.addCleanup(arena.close)
        arena.ready(1,1.)
        tank=arena.vehicle_for(1)
        policy=MatchStrategy(N(arena=arena),{tank.team:'capture-support'})
        repair=ConsumableState(ConsumableSpec('largeRepairkit',5,1531,0.,75.,action=REPAIR))
        restore=ConsumableState(ConsumableSpec('largeRecoverkit',20,5371,0.,75.,action=RESTORE))
        tank.consumables=(restore,repair)
        track=TrackState(TrackSpec(100.,55.,30.,5.))
        tank.tracks={'chassis_track_L':track}
        original_hp=tank.health
        policy._recovery_item(tank,1.)
        self.assertEqual(repair.uses+restore.uses,0)
        track.damage(100.,2.)
        self.assertTrue(track.broken)
        policy._recovery_item(tank,2.)
        self.assertEqual((track.broken,track.health,tank.health),(False,100.,original_hp))
        self.assertEqual((repair.uses,restore.uses,repair.state_at(3.).state),(1,0,COOLDOWN))
        tank.consumables=(repair,)
        track.damage(100.,3.)
        policy._recovery_item(tank,3.)
        self.assertEqual((track.broken,repair.uses),(True,1))
        self.assertEqual(policy.stats[tank.team]['used_repair'],1)

    def test_pressure_commits_seven_distinct_lanes_through_visible_contacts(self):
        for i in range(6,8):
            self.tanks[i] = N(entity_id=i,alive=True,account_id=None,team=1,
                              pose=N(position=(0.,0.,80.)),consumables=())
            self.drivers[i] = N(target_id=None,visible=set())
        for i in range(1,8):
            self.tanks[i].pose.position = (i*5.,0.,90.)
        for variant in ('capture-pressure','capture-pressure-focus'):
            with self.subTest(variant=variant):
                self.policy = MatchStrategy(self.director,{1:variant})
                goals=[self.order(i,10.,seen=True).goal for i in range(1,8)]
                self.assertEqual(len(set(goals)),7)
                self.assertEqual(sorted(p[0] for p in goals),[p[0] for p in goals])
                self.assertTrue(all(self.capture.point.contains(g) for g in goals))
                self.assertEqual(self.policy.stats[1]['capture_with_contact'],7)
                # An actor that remains outside and goes nowhere can try the
                # other depth in its lane. Crossing allies is unnecessary.
                other=self.order(1,34.,seen=True).goal
                self.assertEqual(goals[0][0],other[0])
                self.assertNotEqual(goals[0][2],other[2])
                self.assertTrue(self.capture.point.contains(other))

    def test_pressure_frees_outer_support_when_three_allies_occupy(self):
        self.policy=MatchStrategy(self.director,{1:'capture-pressure'})
        for i in (1,2,3):
            self.tanks[i].pose.position=(i,0.,1.)
        retreat=Order('regroup',(100.,0.,100.),4.)
        self.assertIs(self.order(5,10.,stock=retreat,seen=True),retreat)
        self.assertEqual(self.order(2,10.,seen=True).kind,'capture')
        self.capture.blocked=True
        self.assertIsNone(self.order(2,11.,seen=True))
        self.assertEqual(self.order(5,11.,seen=True).kind,'capture')

    def test_strategy_selection_is_optional_and_validated(self):
        test = N()
        BotDirector.set_match_strategy(test,{})
        self.assertIsNone(test.match_strategy)
        with self.assertRaises(ValueError):
            BotDirector.set_match_strategy(test,{3:'capture-support'})
        with self.assertRaises(ValueError):
            BotDirector.set_match_strategy(test,{1:'unknown'})

    def test_supplies_only_keeps_stock_orders_and_focus_for_both_sides(self):
        from unittest.mock import patch
        BotDirector.set_match_strategy(self.director, {1: MatchStrategy.SUPPLIES_ONLY})
        self.policy = self.director.match_strategy
        self.assertEqual(self.director.team_focus, {})
        self.assertIsNone(self.policy.corridors)
        ordinary = Order('capture', (0., 0., 10.), 2.)
        with patch.object(self.policy, '_recovery_item') as repair, \
                patch('solbreaker.bot_elo_supplies.apply_combat_supplies') as combat:
            self.assertIs(self.order(1, 11., stock=ordinary, seen=True), ordinary)
            self.assertIsNone(self.order(1, 11.5, seen=False))
            self.assertIs(self.policy.order(self.tanks[20], None, 13., ordinary, True), ordinary)
            repair.assert_called_once_with(self.tanks[1], 11.)
            combat.assert_called_once_with(self.director, self.tanks[1], self.drivers[1], 11., self.policy.stats[1])
        self.assertFalse(self.policy.sides[1].roles)

    def test_support_focus_and_pilot_keep_the_original_capture_assignments(self):
        assignments = {}
        for variant in ('capture-support', 'capture-support-focus', 'capture-support-pilot'):
            self.policy = MatchStrategy(self.director, {1: variant})
            assignments[variant] = [[self.order(i, now, seen=seen) for i in range(1, 6)]
                                    for now, seen in ((10., False), (11., True), (35., False))]
        self.assertEqual(assignments['capture-support'], assignments['capture-support-focus'])
        self.assertEqual(assignments['capture-support'], assignments['capture-support-pilot'])

    def test_combat_pilot_preserves_every_movement_proposal_and_uses_the_supply_controller(self):
        from unittest.mock import patch
        self.policy = MatchStrategy(self.director, {1: 'combat-pilot'})
        self.capture.totals = (0., 75.)
        orders = (None, Order('capture', (2., 0., 0.), 2.), Order('position', (20., 0., 0.), 3.))
        with patch('solbreaker.bot_elo_supplies.apply_combat_supplies') as supplied:
            for clock in (11., 429.):
                for seen in (False, True):
                    for ordinary in orders:
                        self.assertIs(self.order(1, clock, stock=ordinary, seen=seen), ordinary)
        self.assertEqual(supplied.call_count, 2)
        self.assertFalse(self.policy.sides[1].roles)
        self.assertIsNone(self.policy.sides[1].score_at)

    def test_scoreboard_pilot_late_clock_with_tied_public_score_and_short_room(self):
        for tank in self.tanks.values():
            tank.kills = 0
        ordinary = Order('position', (0., 0., 90.), 2.)
        for length, cutoff in ((420., 120.), (90., 30.)):
            self.arena.battle_seconds = length
            policy = self.policy = MatchStrategy(self.director, {1: 'scoreboard-pilot'})
            boundary = self.arena.started + length - cutoff
            self.assertIs(self.order(1, boundary - .001, stock=ordinary), ordinary)
            self.assertFalse(policy.sides[1].roles)
            self.assertEqual(self.order(1, boundary, stock=ordinary).kind, 'capture')
            self.assertIs(self.order(1, boundary + .1, stock=ordinary, seen=True), ordinary)
            self.assertEqual(policy.stats[1]['scoreboard_clock_commit'], 1)
            self.assertEqual(policy.stats[1]['scoreboard_lead_commit'], 0)

    def test_scoreboard_pilot_requires_continuous_lead_then_commits_once_for_the_team(self):
        for tank in self.tanks.values():
            tank.kills = 0
        self.policy = MatchStrategy(self.director, {1: 'scoreboard-pilot'})
        ordinary = Order('regroup', (1., 0., 2.), 4.)
        self.tanks[1].kills = 1
        self.assertIs(self.order(1, 20., stock=ordinary), ordinary)
        self.assertIs(self.order(2, 39.99, stock=ordinary), ordinary)
        self.tanks[20].kills = 1   # The tied scoreboard resets the lead timer.
        self.assertIs(self.order(1, 40., stock=ordinary), ordinary)
        self.tanks[2].kills = 1
        self.assertIs(self.order(1, 45., stock=ordinary), ordinary)
        # The old 2:1 is now 3:2. A tie could have occurred between readings.
        self.tanks[20].kills = 2
        self.tanks[3].kills = 1
        self.assertIs(self.order(2, 60., stock=ordinary), ordinary)
        self.assertIs(self.order(1, 79.999, stock=ordinary), ordinary)
        self.assertEqual(self.order(1, 80., stock=ordinary).kind, 'capture')
        self.tanks[20].kills = 4
        self.assertEqual(self.order(2, 81., stock=ordinary).kind, 'capture')
        self.assertEqual(self.policy.stats[1]['scoreboard_lead_commit'], 1)
        self.assertEqual(self.policy.stats[1]['scoreboard_clock_commit'], 0)
