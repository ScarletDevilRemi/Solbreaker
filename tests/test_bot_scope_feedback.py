from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from solbreaker.bot_scope_feedback import ContactFeedback, assess, summarize
from solbreaker.bot_scope_view import ScopeEvidence


class ContactFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.recorder = ContactFeedback()
        self.shell = NS(kind='ARMOR_PIERCING', compact_id=42)
        self.hull = NS(part='hull', external=False)
        self.projectile = NS(shell=self.shell, first_contact_observer=None)
        self.bot = NS(visible={2})
        self.emit = Mock(return_value='forwarded')
        self.arena = NS(vehicles={i: NS(team=t, definition=None, alive=True) for i, t in
                                  [(1, 1), (2, 2), (3, 2), (4, 1)]},
                        projectiles={7: self.projectile}, training_bots={1: self.bot}, emit=self.emit)
        self.recorder.install(NS(arena=self.arena), [])

    def begin(self, entity=2, hit=None):
        self.assertEqual(self.arena.emit('shot', 1, shot=7), 'forwarded')
        self.projectile.first_contact_observer(entity, hit or self.hull)

    def finish(self, entity=2, damage=100, kind='impact'):
        self.arena.emit(kind, 1, entity, shot=7, applied_damage=damage)

    def test_direct_recognized_once_using_actual_hp_feedback(self):
        self.begin()
        self.finish(damage=0)
        self.finish(damage=100)
        self.assertEqual(self.recorder.counts['eligible_feedback'], 1)
        self.assertEqual(self.recorder.surfaces, {('item:42:hull', 'group:ARMOR_PIERCING:hull', False): 1})
        self.assertEqual(self.emit.call_count, 3)

    def test_excludes_indirect_damage_and_damage_to_other_entity(self):
        self.begin()
        self.finish(kind='splash')
        self.finish(entity=3)
        self.assertFalse(self.recorder.surfaces)
        self.assertFalse(self.recorder.pending)

    def test_requires_own_sighting_at_release_and_feedback(self):
        self.begin(entity=3)
        self.bot.visible.add(3)
        self.finish(entity=3)
        self.begin()
        self.bot.visible.remove(2)
        self.finish()
        self.assertFalse(self.recorder.surfaces)

    def test_projectile_hitting_a_new_wreck_does_not_supply_a_negative_example(self):
        self.begin()
        self.arena.vehicles[2].alive = False
        self.finish(damage=0)
        self.assertFalse(self.recorder.surfaces)
        self.assertFalse(self.recorder.pending)

    def test_external_surfaces_teammates_and_unresolved_contacts_emit_no_example(self):
        self.begin(hit=NS(part='chassis', external=True))
        self.finish()
        self.bot.visible.add(4)
        self.begin(entity=4)
        self.finish(entity=4)
        self.begin()
        self.arena.emit('shot_end', 1, shot=7)
        self.finish()
        self.assertFalse(self.recorder.surfaces)
        self.assertFalse(self.recorder.pending)

    def test_heldout_grades_are_fixed_before_assessment(self):
        rows = [['item:42:hull', 'group:ARMOR_PIERCING:hull', True, 14],
                ['item:42:turret', 'group:ARMOR_PIERCING:turret', False, 15]]
        counts = summarize([{'feedback': rows}])
        evidence = ScopeEvidence.from_counts(counts)
        assessment = assess(evidence, [{'feedback': [
            ['item:42:hull', 'group:ARMOR_PIERCING:hull', False, 28],
            ['item:43:turret', 'group:ARMOR_PIERCING:turret', True, 20],
            ['item:77:gun', 'group:ARMOR_PIERCING:gun', True, 5]]}])
        self.assertEqual(assessment, {'favorable': [0, 28], 'unfavorable': [20, 20], 'unknown': [5, 5]})
        self.assertIs(evidence.grade(self.shell, self.hull), True)
