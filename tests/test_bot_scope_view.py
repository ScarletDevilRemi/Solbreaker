"""The local room's estimated scope must depend only on the first visible part."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock

from solbreaker.bot_scope_view import ScopeEvidence, group_key, scope_view, surface_key


def part(name):
    return Obj(part=name, external=name.startswith(('gun', 'chassis')))


class ScopeViewTests(unittest.TestCase):
    def setUp(self):
        self.shell = Obj(compact_id=22, kind='ARMOR_PIERCING', max_distance=500)
        self.bot = Obj(entity_id=10, team=1, movable_armor_state=None, alive=True)
        self.target = Obj(entity_id=20, team=2, alive=True, movable_armor_state=None)
        self.ai = Obj(visible={20}, visible_points={}, known={20: ((0., -1., 10.), 3.)},
                      seen_obstacles={20}, AIM_HEIGHT=1.)
        self.hull = part('hull')
        self.turret = part('turret_01')
        self.counts = {group_key(self.shell, self.hull): [40, 40],
                       group_key(self.shell, self.turret): [0, 40]}
        self.world = Obj(bodies={10: 2, 20: 3},
                         assets_for=lambda i: Obj(armor=Obj(radius=4.)),
                         shot_path=Mock(side_effect=self.pick))
        hidden = Obj(team=2, alive=True, movable_armor_state=None)
        self.arena = Obj(world=self.world, vehicles={10:self.bot, 20:self.target, 30:hidden},
                         shot_ray=lambda v: ((0., 0., 0.), (0., 0., 1.)),
                         shot_dispersion=lambda v, t: .03, shell_for=lambda v:self.shell,
                         bot_scope_evidence=ScopeEvidence.from_counts(self.counts))

    def pick(self, origin, heading, limit, **kwargs):
        self.assertEqual(kwargs['ignore_entity'], 10)
        self.assertEqual(kwargs['ignore_entities'], {30})
        if heading[0] < -.1:  # an opaque game prop
            return 99, (0., 0., 0.), []
        point = tuple(heading * 10.)
        first = self.hull if heading[0] > 0 else self.turret
        return 3, point, [first, self.hull]

    def test_frozen_feedback_is_pooled_across_opponents_and_abstains_when_sparse(self):
        specific = surface_key(self.shell, Obj(ident=1), self.hull)
        self.assertEqual(specific, surface_key(self.shell, Obj(ident=2), self.hull))
        self.assertIsNone(ScopeEvidence.from_counts({specific:[9,9]}).grade(self.shell,self.hull))
        self.assertIsNone(ScopeEvidence.from_counts({specific:[10,20]}).grade(self.shell,self.hull))
        scores = ScopeEvidence.from_counts({**self.counts, specific:[0,14]})
        self.assertIs(scores.grade(self.shell,self.hull), False)
        self.assertIsNone(scores.grade(self.shell,part('gun_01')))
        with self.assertRaises(ValueError):
            ScopeEvidence.from_counts({specific:[50,49]})

    def test_only_personally_visible_targets_may_supply_panel(self):
        self.ai.visible.clear()
        self.assertIsNone(scope_view(self.arena,self.bot,self.ai,20,3.))
        self.world.shot_path.assert_not_called()
        self.ai.visible.add(20)
        view = scope_view(self.arena,self.bot,self.ai,20,3., reference_point=(0.,0.,10.))
        self.assertEqual(view.panel, ('..XXCCC',)*5)
        self.assertEqual(view.green_cells, 15)
        self.assertGreater(view.aim_point[0], 0)
        self.assertEqual(view.reference_kind, 'lower_scoring_surface')
        self.assertIsNone(view.green_fraction)

    def test_gate_resamples_current_sight_and_includes_unknowns_in_denominator(self):
        a = scope_view(self.arena,self.bot,self.ai,20,3.,gate_only=True)
        self.assertIs(a.center_green, False)
        self.assertEqual((a.green_cells, a.total_cells), (4,13))
        self.world.shot_path.side_effect = lambda *args, **kwargs: (3,(1.,2.,3.),[part('gun_01'), self.hull])
        b = scope_view(self.arena,self.bot,self.ai,20,3.,gate_only=True)
        self.assertIsNone(b.center_green)
        self.assertEqual((b.known_cells, b.total_cells, b.green_fraction), (0,13,0))


if __name__ == '__main__':
    unittest.main()
