"""A reproducible low-rank search space for the existing recurrent movement actor."""
from hashlib import sha256, shake_256
import math

import numpy as np


FORMAT = 'solbreaker-neural-actor-subspace-v1'
MAX_DIMENSIONS = 64


def _words(seed, key, count):
    # Named, independent streams keep existing directions identical when a search adds axes.
    data = shake_256(f'{FORMAT}/{seed}/{key}'.encode()).digest(8 * count)
    return np.frombuffer(data, dtype='<u8')


def _reference(actor):
    """Center the affine change on the base actor alone; no gameplay data is required."""
    import torch
    from .neural_ppo import ACTION_DIM, OBS_DIM
    with torch.inference_mode():
        obs = torch.zeros(24, 1, OBS_DIM, dtype=torch.float32, device='cpu')
        obs[:, :, 0] = 1.  # One living subject, all other standardized features zero.
        mask = torch.ones(24, 1, ACTION_DIM, dtype=torch.bool, device='cpu')
        _, memory = actor.sequence(obs, mask)
    # A dyadic grid makes tiny platform differences in the synthetic forward pass immaterial.
    return np.rint(memory[0].numpy().astype(np.float64) * 256.) / 256.


class ActorSubspace:
    """Reconstruct ordinary numeric checkpoints from a frozen base and a coefficient vector.

    Each axis is a rank-one change to the vertically stacked final prior and intent
    matrices. The 192-dimensional right factors are mutually orthogonal, have norm
    sqrt(192)/16, and multiply the deviation from a fixed base GRU reference. Adjusting
    the two existing biases implements that centering with no new inference operations.
    `basis_sha256` binds the exact factors and reference for a distributed search.
    """
    def __init__(self, base_bytes, *, seed=0, dimensions=16):
        from .neural_ppo import ACTION_DIM, MEMORY, TOKEN, SCHEMA_VERSION, NeuralPolicy
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError('Choose an unsigned 64-bit subspace seed')
        if type(dimensions) is not int or not 1 <= dimensions <= MAX_DIMENSIONS:
            raise ValueError(f'Choose 1 to {MAX_DIMENSIONS} subspace dimensions')
        if not isinstance(base_bytes, (bytes, bytearray, memoryview)) or memoryview(base_bytes).nbytes > 8 << 20:
            raise ValueError('Expected a bounded numeric neural checkpoint')
        self.seed, self.dimensions = seed, dimensions
        self._base = bytes(base_bytes)
        self.base_sha256 = sha256(self._base).hexdigest()
        model = NeuralPolicy.from_bytes(self._base, device='cpu').float()
        self._arrays = {'schema': np.array([SCHEMA_VERSION], dtype=np.int32),
                        **{k: v.detach().numpy() for k, v in model.state_dict().items()}}
        self._center = _reference(model.actor)

        # Randomly signed/permuted Walsh rows. Each column index occurs three times
        # (192 = 3 * 64), preserving exact orthogonality without a dense QR or BLAS.
        rows = np.argsort(_words(seed, 'rows', MAX_DIMENSIONS), kind='stable')[:dimensions]
        columns = np.argsort(_words(seed, 'columns', MEMORY), kind='stable') % MAX_DIMENSIONS
        signs = np.where(_words(seed, 'signs', MEMORY) & 1, -1., 1.)
        parity = np.array([1. if i.bit_count() % 2 == 0 else -1. for i in range(MAX_DIMENSIONS)])
        self._right = parity[np.bitwise_and(rows[:, None], columns)] * signs / 16.
        self._left = np.empty((dimensions, ACTION_DIM + TOKEN), dtype=np.float64)
        for i in range(dimensions):
            # The nine prior outputs have zero common offset. Random feature contrasts
            # in intent are scaled to offset its existing sqrt(TOKEN) dot-product divisor.
            prior_order = np.argsort(_words(seed, f'prior/{i}', ACTION_DIM), kind='stable')
            self._left[i, :ACTION_DIM] = np.sign(prior_order - ACTION_DIM // 2)
            intent = np.where(_words(seed, f'intent/{i}', TOKEN) & 1, -1., 1.)
            self._left[i, ACTION_DIM:] = math.sqrt(TOKEN) * intent
        source = sha256(f'{FORMAT}/{self.base_sha256}/{seed}/{dimensions}'.encode())
        for array in (self._right, self._left, self._center):
            source.update(array.astype('<f8', copy=False).tobytes())
        self.basis_sha256 = source.hexdigest()

    def policy_bytes(self, coefficients):
        """Materialize an independent checkpoint; zero returns the original input bytes exactly."""
        from .neural_ppo import ACTION_DIM, _pack
        raw = np.asarray(coefficients)
        if raw.shape != (self.dimensions,) or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
            raise ValueError('Expected one finite real coefficient for each subspace dimension')
        if not raw.any():
            return self._base
        # Fixed summation order, independent of BLAS threading. Only two small
        # matrices are materialized, even for the maximum 64 directions.
        with np.errstate(over='ignore', invalid='ignore'):
            delta = np.zeros((self._left.shape[1], self._right.shape[1]), dtype=np.float64)
            for w, left, right in zip(raw.astype(np.float64), self._left, self._right, strict=True):
                if w:
                    delta += w * (left[:, None] * right)
            bias = -np.sum(delta * self._center, axis=1)
            arrays = dict(self._arrays)
            for layer, section in [('action_prior', slice(0, ACTION_DIM)), ('intent', slice(ACTION_DIM, None))]:
                for suffix, change in [('weight', delta), ('bias', bias)]:
                    key = f'actor.{layer}.{suffix}'
                    shifted = (arrays[key] + change[section]).astype(np.float32)
                    if not np.isfinite(shifted).all():
                        raise ValueError('Coefficient vector produces nonfinite actor parameters')
                    arrays[key] = shifted
        return _pack(arrays)
