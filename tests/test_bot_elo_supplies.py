from collections import Counter
from types import SimpleNamespace as S
from unittest import TestCase
from unittest.mock import Mock

from solbreaker.bot_elo_supplies import ShellFeedback, apply_combat_supplies


class SuppliesTests(TestCase):
    def setUp(self):
        standard=S(compact_id=1,damage=400,penetration=(250,),kind='ARMOR_PIERCING')
        premium=S(compact_id=2,damage=320,penetration=(305,),kind='ARMOR_PIERCING_CR')
        he=S(compact_id=3,damage=620,penetration=(60,),kind='HIGH_EXPLOSIVE')
        self.state=S(spec=S(tag='berserk'),active_until=0.,ready_at=0.)
        self.tank=S(definition=S(weapon=S(shells=(standard,premium,he))),ammo_by_shell={1:10,2:8,3:4},
                    shell_id=1,ammo=10,last_shot_at=3.,burst_pending=False,consumables=(self.state,))
        self.target=S(entity_id=7,health=2000,alive=True)
        self.ai=S(target_id=7,visible={7})
        self.arena=Mock(vehicles={7:self.target})
        self.director=S(arena=self.arena)

    def test_feedback_switches_only_against_observed_opponent_using_owned_rounds(self):
        f=ShellFeedback()
        self.assertEqual(f.choose(self.tank,self.target).compact_id,1)
        f.record(7,1,False)
        self.assertEqual(f.choose(self.tank,self.target).compact_id,2)
        self.assertEqual(f.choose(self.tank,S(entity_id=8,health=2000)).compact_id,1)
        self.tank.ammo_by_shell[2]=0
        self.assertEqual(f.choose(self.tank,self.target).compact_id,1)
        self.tank.ammo_by_shell[1]=0
        self.assertEqual(f.choose(self.tank,self.target).compact_id,3)

    def test_adrenaline_requires_visible_contact_recent_fire_and_ready_item(self):
        stats=Counter()
        apply_combat_supplies(self.director,self.tank,self.ai,3.,stats)
        self.arena._activate_consumable.assert_not_called()
        apply_combat_supplies(self.director,self.tank,self.ai,5.,stats)
        self.arena._activate_consumable.assert_called_once_with(self.tank,self.state,5.)
        self.assertEqual(stats['adrenaline_uses'],1)
        self.state.ready_at=75.
        apply_combat_supplies(self.director,self.tank,self.ai,6.,stats)
        self.ai.visible.clear()
        self.state.ready_at=0.
        apply_combat_supplies(self.director,self.tank,self.ai,7.,stats)
        self.arena._activate_consumable.assert_called_once()
