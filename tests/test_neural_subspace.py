import importlib.util
from io import BytesIO
import unittest

import numpy as np

from solbreaker.neural_subspace import ActorSubspace, MAX_DIMENSIONS


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Install neural training dependencies')
class ActorSubspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from solbreaker.neural_ppo import NeuralPolicy
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)
        cls.base = NeuralPolicy(7).to_bytes()

    def test_zero_preserves_original_bytes_even_with_alternate_zip_compression(self):
        with np.load(BytesIO(self.base), allow_pickle=False) as source:
            other = BytesIO()
            np.savez_compressed(other, **source)
        raw = other.getvalue()
        self.assertNotEqual(raw, self.base)
        space = ActorSubspace(raw, seed=114, dimensions=12)
        self.assertEqual(space.policy_bytes(np.zeros(12)), raw)

    def test_seeded_reconstruction_prefix_and_actor_only_delta(self):
        from solbreaker.neural_ppo import NeuralPolicy
        seed = 12
        space = ActorSubspace(self.base, seed=seed, dimensions=8)
        coeff = np.linspace(-.7, .45, 8)
        result = space.policy_bytes(coeff)
        self.assertNotEqual(result, self.base)
        repeat = ActorSubspace(self.base, seed=seed, dimensions=8)
        self.assertEqual(space.basis_sha256, repeat.basis_sha256)
        self.assertEqual(result, repeat.policy_bytes(coeff))
        longer = ActorSubspace(self.base, seed=seed, dimensions=16)
        self.assertEqual(result, longer.policy_bytes(np.r_[coeff, np.zeros(8)]))
        another = ActorSubspace(self.base, seed=seed+1, dimensions=8)
        self.assertNotEqual(result, another.policy_bytes(coeff))
        self.assertEqual(space.policy_bytes(np.zeros(8)), self.base)
        initial = NeuralPolicy.from_bytes(self.base).state_dict()
        candidate = NeuralPolicy.from_bytes(result).state_dict()
        changed = {k for k in initial if not np.array_equal(initial[k].numpy(), candidate[k].numpy())}
        self.assertEqual(changed, {f'actor.{layer}.{field}' for layer in ('intent','action_prior')
                                   for field in ('weight','bias')})

    def test_single_axis_has_rank_one_and_centered_response(self):
        from solbreaker.neural_ppo import NeuralPolicy
        space = ActorSubspace(self.base, seed=27, dimensions=MAX_DIMENSIONS)
        np.testing.assert_array_equal(space._right @ space._right.T, .75*np.eye(MAX_DIMENSIONS))
        coeff = np.zeros(MAX_DIMENSIONS)
        coeff[3] = 1.
        base = NeuralPolicy.from_bytes(self.base).actor
        learned = NeuralPolicy.from_bytes(space.policy_bytes(coeff)).actor
        changed = []
        for name in ('action_prior', 'intent'):
            before, after = getattr(base, name), getattr(learned, name)
            delta = after.weight.detach().numpy().astype('d') - before.weight.detach().numpy()
            bias = after.bias.detach().numpy().astype('d') - before.bias.detach().numpy()
            np.testing.assert_allclose(delta @ space._center + bias, 0., atol=3e-7)
            changed.append(delta)
        singular = np.linalg.svd(np.concatenate(changed), compute_uv=False)
        self.assertGreater(singular[0], 1.)
        self.assertLess(singular[1], singular[0]*1e-6)

    def test_caller_default_precision_does_not_change_basis_or_candidate_bytes(self):
        import torch
        original = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, original)
        expected = ActorSubspace(self.base, seed=13, dimensions=4)
        torch.set_default_dtype(torch.float64)
        actual = ActorSubspace(self.base, seed=13, dimensions=4)
        self.assertEqual(actual.basis_sha256, expected.basis_sha256)
        self.assertEqual(actual.policy_bytes([1., 2., 3., 4.]), expected.policy_bytes([1., 2., 3., 4.]))

    def test_coefficient_input_and_seed_validation(self):
        for kwargs in ({'seed': -1}, {'seed': True}, {'seed': 2**64}, {'dimensions':0},
                       {'dimensions':MAX_DIMENSIONS+1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ActorSubspace(self.base, **kwargs)
        with self.assertRaises(ValueError):
            ActorSubspace(b'invalid')
        space = ActorSubspace(self.base, dimensions=3)
        for bad in ([0, 0], [[0, 0, 0]], [0., np.nan, 1.], [0., np.inf, 0.], [True]*3,
                    ['1']*3, [1j, 0j, 0j], [1e308, 0., 0.]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                space.policy_bytes(bad)


if __name__ == '__main__':
    unittest.main()
