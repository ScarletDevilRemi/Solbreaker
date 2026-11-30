from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec('torch'), 'optional neural training dependency')
class TankPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def fixture(self):
        import torch
        from solbreaker.neural_tank_policy import TankPolicy
        rng = torch.Generator().manual_seed(233)
        def rand(*shape):
            return torch.rand(shape, generator=rng)
        n = 2
        hud = rand(n, 48)
        hud[:, 12:24] = (hud[:, 12:24] > .5).float()
        hud[:, :12] = torch.where(hud[:, 12:24].bool(), hud[:, :12], 0.)
        hud[:, 28:] = 0.
        hud[:, 24:28] = 1
        visible = rand(n, 13) > .3
        visible[:, 6:8] = True
        args = [rand(n, 3, 108, 192), rand(n, 2, 3, 72, 72), hud, rand(n, 13, 2) * 2 - 1,
                rand(n, 13, 16), visible, rand(n, 192), torch.randint(762, (n, 14), generator=rng),
                rand(n, 14, 24), rand(n, 14, 24) > .3]
        return TankPolicy(seed=33, card_schema_sha256='c' * 64), args

    def assert_outputs(self, a, b):
        import torch
        for x, y in zip((*a[:3], *a[3]), (*b[:3], *b[3]), strict=True):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=0)

    def test_shared_rgb_and_missing_context_entrypoints(self):
        import torch
        from torch.nn.functional import grid_sample
        policy, args = self.fixture()
        self.assertEqual(sum(p.numel() for p in policy.actor.parameters()), 264334)
        self.assertEqual(sum(p.numel() for p in policy.critic.parameters()), 43489)
        a = policy.actor
        view, crops, hud, xy, public, visible, hidden, ids, cards, known = args
        full = a(*args)
        wf = a.wide(view)
        local = grid_sample(wf, xy[:, :, None], align_corners=False).squeeze(-1).transpose(1, 2)
        detail = a.detail(crops.reshape(-1, 3, 72, 72)).reshape(2, 48)
        h, tokens = a.encode_context(a.global_view(wf), detail, hud, local, public, visible, hidden, ids, cards, known)
        self.assert_outputs(full, (h, *a.action_logits(h, tokens, visible)))
        hud[:, 24:28] = 0
        full = a(*args)
        with patch.object(a.wide, 'forward', side_effect=AssertionError('unexpected CNN')), \
             patch.object(a.detail, 'forward', side_effect=AssertionError('unexpected CNN')):
            h, tokens = a.encode_context(None, None, hud, None, public, visible, hidden, ids, cards, known)
        self.assert_outputs(full, (h, *a.action_logits(h, tokens, visible)))
        self.assertTrue(torch.isfinite(full[0]).all())

    def test_hidden_unknown_masks_owner_and_observed_marker_permutation(self):
        import torch
        policy, args = self.fixture()
        a = policy.actor
        args[5][:] = False
        args[5][:, 6:8] = True
        base = a(*args)
        hidden = ~args[5]
        # Unobserved marker or field payloads cannot affect any action, even with active name weights.
        with torch.no_grad():
            a.model_name.weight.fill_(.3)
        base = a(*args)
        args[7][:, 1:][hidden] = 50000
        args[8][:, 1:][hidden] = float('nan')
        args[8][~args[9]] = float('nan')
        args[3][hidden] = float('nan')
        args[4][hidden] = float('nan')
        args[2][:, :12][~args[2][:, 12:24].bool()] = float('nan')
        args[2][:, 28:] = float('nan')
        self.assert_outputs(base, a(*args))
        self.assertTrue((base[1][:, 3:] < -1e8).all())
        args[8][:, 0] = .7
        self.assertFalse(torch.equal(base[0], a(*args)[0]))
        slow = torch.tensor([1, 1])
        ref = a(*args, slow_target=slow)
        order = torch.tensor([0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 12])
        card_order = torch.cat((torch.tensor([0]), order+1))
        for i in (3, 4, 5):
            args[i] = args[i][:, order]
        for i in (7, 8, 9):
            args[i] = args[i][:, card_order]
        out = a(*args, slow_target=3-slow)
        self.assert_outputs((ref[0], ref[1][:, [0, 2, 1, 3, 4, 5, 6, 7]], ref[2], ref[3]), out)
        args[5][:, 6] = False
        self.assert_outputs(a(*args, slow_target=slow), a(*args, slow_target=slow-1))

    def test_safe_numeric_checkpoint_schema_and_centralized_critic_boundary(self):
        import torch
        from solbreaker.neural_tank_policy import TankPolicy, drop_model_names
        policy, args = self.fixture()
        ids = torch.arange(28).reshape(2, 14).repeat(4, 1, 1)
        dropped = drop_model_names(ids, torch.tensor([True, False]))
        self.assertTrue((dropped[:, 0] == -1).all())
        self.assertTrue(torch.equal(dropped[:, 1], ids[:, 1]))
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'actor-critic.npz'
            policy.save(p)
            loaded = TankPolicy.load(p, expected_card_schema_sha256='c' * 64)
            self.assert_outputs(policy.actor(*args), loaded.actor(*args))
            with self.assertRaisesRegex(ValueError, 'card encoding'):
                TankPolicy.load(p, expected_card_schema_sha256='b' * 64)
            with np.load(p, allow_pickle=False) as source:
                invalid = dict(source)
            invalid['actor.hud.weight'][0, 0] = np.nan
            np.savez(p, **invalid)
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                TankPolicy.load(p)
        history = torch.randn(2, 7, 192, requires_grad=True)
        alive = torch.tensor([[False] * 7, [True] * 7])
        value = policy.critic(history, alive)
        self.assertTrue(torch.isfinite(value).all())
        value.sum().backward()
        self.assertIsNone(history.grad)
