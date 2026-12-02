"""Evaluation must count projectiles once and verify the intervention's native shooter."""
import importlib.util
from types import SimpleNamespace as Obj
import unittest

if importlib.util.find_spec('torch'):
    from solbreaker.bot_scope_evaluation import ContactAudit, checked_evidence, matched_shots, validate


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch room dependency')
class ScopeAuditTests(unittest.TestCase):
    def test_contacts_end_on_loss_or_switch_and_splash_does_not_duplicate_shots(self):
        bot = Obj(entity_id=100)
        ai = Obj(target_id=200, visible={200, 201})
        arena = Obj(step_count=3, spawn_slots={100:(1, 0), 200:(2, 0)},
                    training_bots={100:ai}, vehicles={100:Obj(health=10, pose=Obj(
                        position=(0,0,0), yaw=0, pitch=0, roll=0))}, emit=lambda *args, **kwargs: None)
        director = Obj(arena=arena, _decide=lambda *args: None)
        audit = ContactAudit(director, 1)
        director._decide(bot, ai, 1)
        director._decide(bot, ai, 2)
        arena.emit('shot', 100, shot=5, shell_id=321, origin=(0,0,0), velocity=(1,0,0))
        for kind in ('impact', 'splash'):
            arena.emit(kind, 100, 200, shot=5, point=(1,0,0),
                       result=Obj(outcome='in_game_hit', hit=object()), applied_damage=1)
        ai.visible.clear()
        director._decide(bot, ai, 3)
        ai.visible.add(200)
        director._decide(bot, ai, 4)
        ai.target_id = 201
        ai.visible.add(201)
        director._decide(bot, ai, 5)
        ai.target_id = 0
        ai.visible.add(0)  # The world sentinel can never become a selected opponent.
        director._decide(bot, ai, 6)
        arena.emit('shot', 100, shot=6, shell_id=321, origin=(0,0,0), velocity=(1,0,0))
        arena.emit('shot_end', 100, 0, shot=6, point=(3,0,0))
        result = audit.report()
        self.assertEqual(result['visible_engagements'], 3)
        self.assertEqual(result['shots_at_visible_selection'], 1)
        self.assertEqual(result['damaging_shots_on_visible_selection'], 1)
        self.assertFalse(result['shots'][1]['impacts'][0]['hit'])

    def test_only_an_accepted_game_shot_on_the_same_entity_and_tick_counts(self):
        scorecard = dict(case={'side':1}, entry_sha256='roster', model_sha256='weights', roster=[],
                         physics='native', native_steps=1, teams={'1':{'shots':1}})
        row = dict(arm='aim_only', game=scorecard, contacts={'shots':[
            dict(id=9, entity=100, selected=200, tick=20, shell=0, impacts=[])]},
            scope=dict(team=1, mode='aim_only', controlled_entities=[100], counts={'scope_accepted_shots':1},
                       examples={'9':dict(entity=100, target=200, shot_tick=20, shell=0, impact=None)}))
        validate(row, scorecard)
        native = row['contacts']['shots'][0]
        example = row['scope']['examples']['9']
        example['entity'] = 101
        with self.assertRaisesRegex(RuntimeError, 'seat and tick'):
            validate(row, scorecard)
        example['entity'] = 100
        for missing in (0, None):
            native['selected'] = example['target'] = missing
            with self.assertRaisesRegex(RuntimeError, 'seat and tick'):
                validate(row, scorecard)
        native['selected'] = example['target'] = 200
        native['impacts'].append(dict(kind='impact', target=0, point=[1,2,3], hit=False, damage=0, outcome='miss'))
        with self.assertRaisesRegex(RuntimeError, 'projectile resolution'):
            validate(row, scorecard)
        example['impact'] = dict(kind='impact', target=0, point=[1,2,3], selected_target_hit=False,
                                 applied_damage=0, outcome='miss')
        validate(row, scorecard)
        clean = example['impact'].copy()
        for field, value in (('target', 200), ('point', [0,0,0]), ('selected_target_hit', True),
                             ('applied_damage', 10), ('outcome', 'penetrated')):
            example['impact'] = dict(clean, **{field:value})
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, 'projectile resolution'):
                validate(row, scorecard)

    def test_same_release_needs_the_same_hull_layout_as_well_as_the_same_slot(self):
        old = dict(id=4, tick=101, slot=1, selected=200, shell=17, hull_layout_sha256='same',
                   velocity=[1,0,0], impacts=[dict(kind='impact', target=200, hit=True, point=[1,0,0], damage=100)])
        new = dict(old, velocity=[1,0,.1], impacts=[dict(kind='impact', target=0, hit=False, point=[1,0,.1], damage=0)])
        control = dict(arm='control', index=1, scope=None, contacts=dict(shots=[old]))
        challenger = dict(arm='aim_only', index=1, scope=dict(
            examples={'4':dict(aim_changed=True, reason='incumbent_timing')}),
            contacts=dict(shots=[new]), game=dict(case={'side':1}))
        match = matched_shots([control,challenger])[0]
        self.assertEqual(match['intended_entity'], 200)
        self.assertTrue(match['original_hit_selected'])
        self.assertFalse(match['changed_hit_selected'])
        self.assertEqual(match['changed']['target'], 0)
        new['hull_layout_sha256'] = 'different'
        self.assertEqual(matched_shots([control,challenger]), [])

    def test_calibration_requires_same_game_version_and_disjoint_map_seed_groups(self):
        counts = {'group:kind:part':[5,12]}
        artifact = dict(format='solbreaker-game-surface-evidence-v1', counts=counts,
                        fit_cases=[dict(map='fort', seed=2, lineup=1, side=1)], game_version_sha256='v1')
        self.assertEqual(checked_evidence(artifact, [dict(map='fort', seed=3)], 'v1'), counts)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            checked_evidence(artifact, [dict(map='fort', seed=2, lineup=0, side=2)], 'v1')
        with self.assertRaisesRegex(ValueError, 'resource versions'):
            checked_evidence(artifact, [dict(map='fort', seed=3)], 'different')


if __name__ == '__main__':
    unittest.main()
