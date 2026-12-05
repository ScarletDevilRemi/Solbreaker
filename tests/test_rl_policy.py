"""Actor network shapes, masking and observation boundary; teacher label geometry."""
import math
import unittest

import numpy as np
import torch

from solbreaker.rl.env import ACTION_SIZES, pixel_point
from solbreaker.rl.policy import ACTOR_KEYS, Policy, one_hot_classes, parameter_count
from solbreaker.rl.shading import Grid
from solbreaker.rl import teacher

torch.set_num_threads(1)


def fake_obs(B=2, T=3, mask=None):
    g = torch.Generator().manual_seed(0)
    obs = dict(own=torch.randn(B, T, 52, generator=g), allies=torch.randn(B, T, 6, 30, generator=g),
               enemies=torch.randn(B, T, 7, 43, generator=g),
               enemy_mask=torch.ones(B, T, 7, dtype=torch.bool) if mask is None else mask,
               local_terrain=torch.randn(B, T, 5, 32, 32, generator=g), map=torch.rand(B, T, 10, 32, 32, generator=g),
               shading=torch.randint(0, 5, (B, T, 48, 48), generator=g).to(torch.uint8),
               enemy_shading=torch.randint(0, 5, (B, T, 7, 12, 12), generator=g).to(torch.uint8))
    return obs


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Policy().eval()

    def test_size_and_head_shapes(self):
        self.assertTrue(2e6 <= parameter_count(self.model) <= 4e6)
        out, state = self.model(fake_obs())
        for head, size in ACTION_SIZES.items():
            self.assertEqual(tuple(out[head].shape), (2, 3, size), head)
        self.assertEqual(tuple(state.shape), (1, 2, 512))

    def test_hidden_enemies_cannot_be_targeted(self):
        mask = torch.zeros(2, 3, 7, dtype=torch.bool)
        mask[0, :, 2] = True
        out, _ = self.model(fake_obs(mask=mask))
        p = out['target'].softmax(-1)
        self.assertTrue(torch.all(p[1, :, 1:] == 0))
        self.assertTrue(torch.all(p[0, :, [1, 2, 4, 5, 6, 7]] == 0))
        self.assertTrue(torch.all(p[0, :, 3] > 0))
        self.assertTrue(torch.isfinite(out['cell']).all() and torch.isfinite(out['sub']).all())

    def test_only_actor_observations_are_accepted(self):
        obs = fake_obs()
        obs['privileged'] = torch.zeros(2, 3, 4)
        with self.assertRaises(KeyError):
            self.model(obs)
        self.assertNotIn('privileged_state', ACTOR_KEYS)

    def test_recurrent_state_carries_over(self):
        obs = fake_obs(B=1, T=4)
        full, _ = self.model(obs)
        first, state = self.model({k: v[:, :2] for k, v in obs.items()})
        second, _ = self.model({k: v[:, 2:] for k, v in obs.items()}, state)
        self.assertTrue(torch.allclose(full['drive'][:, 2:], second['drive'], atol=1e-5))

    def test_conditioning_changes_dependent_heads_only(self):
        obs = fake_obs(B=1, T=1)
        a, _ = self.model(obs, target=torch.tensor([[1]]), cell=torch.tensor([[0]]))
        b, _ = self.model(obs, target=torch.tensor([[2]]), cell=torch.tensor([[143]]))
        self.assertTrue(torch.equal(a['drive'], b['drive']))
        self.assertFalse(torch.equal(a['sub'], b['sub']))

    def test_missing_shading_is_all_zero_with_invalid_flag(self):
        x = one_hot_classes(torch.full((2, 4, 4), 255, dtype=torch.uint8))
        self.assertEqual(float(x.sum()), 0.)
        y = one_hot_classes(torch.tensor([[[3]]], dtype=torch.uint8))
        self.assertEqual(y[0, :, 0, 0].tolist(), [0, 0, 0, 1, 0, 1])


class TeacherLabelTests(unittest.TestCase):
    def test_aim_pixel_inverts_pixel_point(self):
        grid = Grid(origin=(0., 1., -100.), center=(3., 2., 0.), right=(1., 0., 0.), up=(0., 1., 0.),
                    width=8., height=4., distance=100.)
        for row, col in ((0, 0), (10, 30), (47, 47), (23, 5)):
            point = pixel_point(grid, row, col)
            r, c, inside = teacher.aim_pixel(grid, grid.origin, point)
            self.assertEqual((r, c, inside), (row, col, True))
        r, c, inside = teacher.aim_pixel(grid, grid.origin, (50., 2., 0.))
        self.assertFalse(inside)
        self.assertEqual(c, 47)

    def test_drive_and_look_indices(self):
        self.assertEqual(teacher.drive_index(1 | 8), 6)        # forward + right
        self.assertEqual(teacher.drive_index(1 | 2 | 4), 3)    # forward and back cancel -> left
        self.assertEqual(teacher.drive_index(0), 0)
        self.assertEqual(teacher.look_index(0., (0, 0, 0), (0, 0, 10)), 1)          # straight ahead, level
        self.assertEqual(teacher.look_index(0., (0, 0, 0), (10, 0, 0)), 4 * 3 + 1)  # 90 deg right
        self.assertEqual(teacher.look_index(math.pi / 2, (0, 0, 0), (10, 0, 0)), 1)
        self.assertEqual(teacher.ZERO_LEAD, 22)

    def test_compact_round_trip(self):
        obs = dict(own=np.ones(52, np.float32), allies=np.zeros((6, 30), np.float32),
                   enemies=np.zeros((7, 43), np.float32), enemy_mask=np.zeros(7, bool),
                   local_terrain=np.zeros((5, 32, 32), np.float32), map=np.zeros((10, 32, 32), np.float32),
                   shading=np.zeros((5, 48, 48), np.float32), shading_valid=np.array(False),
                   enemy_shading=np.zeros((7, 5, 12, 12), np.float32), enemy_shading_valid=np.zeros(7, bool))
        obs['map'][4, 3, 3] = .5
        obs['enemy_shading'][2, 3] = 1.
        obs['enemy_shading_valid'][2] = True
        c = teacher._compact(obs)
        self.assertTrue(np.all(c['shading'] == teacher.INVALID))
        self.assertTrue(np.all(c['enemy_shading'][2] == 3) and np.all(c['enemy_shading'][0] == teacher.INVALID))
        self.assertEqual(c['map_dynamic'][3, 3, 3], 128)
        self.assertNotIn('privileged', ' '.join(c))


if __name__ == '__main__':
    unittest.main()
