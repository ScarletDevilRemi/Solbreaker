from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock

import numpy as np

from solbreaker.bot_scope_cells import CellScope, evaluate, observed_region, region, surface_cell


class GameScopeCellsTests(unittest.TestCase):
    def test_screen_round_trip_even_when_anchor_is_off_center(self):
        direction = np.array([0., 0., 1.])
        anchor = np.array([1.5, -1.3, 50.])
        for row in range(5):
            for col in range(7):
                offset = (anchor+np.array([.65*(col-3), .65*(2-row), 0.]))*.95
                self.assertEqual(surface_cell(direction, anchor, offset), region(row, col))
        self.assertIsNone(surface_cell(direction, anchor, anchor+[4.,0.,0.]))
        self.assertIsNone(surface_cell(direction, anchor, -anchor))

    def test_contact_decal_must_be_personally_visible_and_first_in_display(self):
        pick = Mock(return_value=(2, (0.,0.,20.), []))
        ai = Obj(visible=set(), known={8:((0.,0.,20.), 2.)}, visible_points={8:(0.,0.,20.)},
                 seen_obstacles=set())
        arena = Obj(training_bots={3:ai}, world=Obj(bodies={3:1,8:2}, shot_path=pick),
                    vehicles={key:Obj(team=team, alive=True, movable_armor_state=None)
                              for key,team in [(3,1),(8,2),(9,2)]},
                    shot_ray=lambda bot: ((0.,0.,0.),(0.,0.,1.)))
        shell = Obj(kind='ARMOR_PIERCING',max_distance=300)
        hit = Obj(point=(0.,0.,20.),part='hull',external=False)
        self.assertIsNone(observed_region(arena,3,8,shell,hit))
        pick.assert_not_called()
        ai.visible.add(8)
        pick.return_value = (2,(0.,0.,20.),[hit])
        self.assertEqual(observed_region(arena,3,8,shell,hit),('group:ARMOR_PIERCING:hull','middle-inner'))
        self.assertEqual(pick.call_args.kwargs['ignore_entities'], {9})
        pick.return_value = (1,(0.,0.,18.),[hit])
        self.assertIsNone(observed_region(arena,3,8,shell,hit))
        pick.return_value = (2,(0.,0.,19.),[hit])
        self.assertIsNone(observed_region(arena,3,8,shell,hit))

    def test_only_calibration_can_choose_the_best_and_worst_region(self):
        def receipt(invert):
            return dict(shots={'graded_contacts':40},feedback=[
                ['group','upper-inner',not invert,20],['group','middle-outer',invert,20]])
        fit=[receipt(False)]*6
        model, good=evaluate(fit,[receipt(False)]*4)
        _, bad=evaluate(fit,[receipt(True)]*4)
        self.assertEqual(model['group']['contrast'], {'high':'upper-inner','low':'middle-outer'})
        self.assertTrue(good['promotion'])
        self.assertFalse(bad['promotion'])
        self.assertLess(bad['stratified_high_minus_low'],0)

    def test_sparse_fine_regions_keep_parent_prediction(self):
        data = dict(shots={'graded_contacts':4}, feedback=[['group','upper-inner',True,4]])
        _, check=evaluate([data], [data])
        self.assertIsNone(check['stratified_high_minus_low'])
        self.assertEqual(check['paired_brier_gain'], 0.)
        self.assertFalse(check['promotion'])

    def test_native_renderer_uses_the_same_region_encoder_as_the_completed_contacts(self):
        scope = CellScope({'group:ARMOR_PIERCING:hull':{'contrast':{'high':'upper-inner', 'low':'lower-inner'}}})
        shell = Obj(kind='ARMOR_PIERCING', max_distance=300.)
        ai = Obj(visible={8}, known={8:((0.,0.,20.), 2.)}, visible_points={8:(0.,0.,20.)},
                 seen_obstacles=set())
        bot = Obj(entity_id=3, team=1, alive=True, movable_armor_state=None)
        other = Obj(entity_id=8, team=2, alive=True, movable_armor_state=None)

        def display(origin, heading, limit, **options):
            point = tuple(origin + heading*(20./heading[2]))
            return 2, point, [Obj(point=point, part='hull', external=False)]

        arena = Obj(vehicles={3:bot, 8:other}, bot_scope_evidence=scope,
                    world=Obj(bodies={3:1,8:2}, shot_path=display, assets_for=lambda entity:Obj(armor=Obj(radius=4.))),
                    shot_ray=lambda tank: ((0.,0.,0.),(0.,0.,1.)),
                    shot_dispersion=lambda tank, now: .01, shell_for=lambda tank:shell)
        view = scope.view(arena,bot,ai,8,1.,reference_point=(0.,-.65,20.))
        self.assertEqual(view.panel,('??CCC??','??CCC??','???????','??XXX??','??XXX??'))
        self.assertEqual(view.reference_kind, 'lower_scoring_surface')
        self.assertGreater(view.aim_point[1],0.)
        self.assertIsNone(scope.frame)
