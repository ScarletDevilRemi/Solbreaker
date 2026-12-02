import math
from types import SimpleNamespace as Obj
import unittest

from solbreaker.bot_scope_memory import Appearance, Encounter, PersonalObserver, assess, baseline, forecasts


class PersonalFeedbackTests(unittest.TestCase):
    def test_firing_snapshot_excludes_stale_same_tick_and_future_labels(self):
        encounter = Encounter((1,2,3,4),Appearance(40,0,0,0,0))
        encounter.history = [(0,'part','near',0),(11,'part','near',1),(25,'part','near',0)]
        frozen = encounter.prior(25.)
        encounter.history.append((26,'part','near',0))
        self.assertEqual(frozen,((11,'part','near',1),))
        self.assertEqual(forecasts(frozen,'part','near',.25),(.5,.5,1,1))
        self.assertEqual(forecasts(frozen,'part','other',.25),(.25,.5,0,1))
        self.assertEqual(forecasts(frozen,'other','near',.25),(.25,.25,0,0))

    def test_live_encounter_resets_and_does_not_share_memory_between_seats(self):
        def vehicle(team):
            return Obj(team=team,alive=True,generation=1,shell_id=4,
                       gun=Obj(yaw=0),pose=Obj(position=(0,0,0),pitch=0,roll=0,yaw=0))
        obs=PersonalObserver({})
        ai=Obj(visible={2},known={2:((0,0,40),0)},target_id=2)
        arena=Obj(training_bots={1:ai,3:ai},vehicles={1:vehicle(1),2:vehicle(2),3:vehicle(1)})
        current=obs.session(arena,1)
        self.assertIsNot(current,obs.session(arena,3))
        self.assertIs(current,obs.session(arena,1))
        for owner,field,change in [(arena.vehicles[2].pose,'yaw',1.),(arena.vehicles[2].gun,'yaw',1.),
                                   (arena.vehicles[2],'generation',2),(arena.vehicles[1],'generation',3),
                                   (arena.vehicles[1],'shell_id',7)]:
            setattr(owner,field,change)
            updated=obs.session(arena,1)
            self.assertIsNot(current,updated)
            current=updated
        ai.visible.clear()
        self.assertIsNone(obs.session(arena,1))
        ai.visible.add(2)
        self.assertIsNot(current,obs.session(arena,1))
        self.assertTrue(Appearance(40,math.pi,0,0,0).similar(Appearance(40,-math.pi+.1,0,0,0)))

    def test_primary_scores_are_matched_on_identical_eligible_repeat_contacts(self):
        # Prior size zero keeps the baseline prediction on first encounters.
        first=[10,'part','near',.5,.5,.5,0,0,1]
        repeated=[30,'part','near',.5,.8,.6,1,2,1]
        games=[dict(case={'map':name},events={'shots':3},rows=[first,repeated]) for name in ('a','b')]*2
        result=assess(games)
        self.assertEqual((result['eligible'],result['repeated']),(8,4))
        self.assertAlmostEqual(result['repeated_gain_by_game']['versus_frozen'],.21)
        self.assertTrue(result['accepted'])
        self.assertEqual(baseline({'item:22:part':[0,2],'group:item:part':[8,10]},22,'group:item:part'),.75)
