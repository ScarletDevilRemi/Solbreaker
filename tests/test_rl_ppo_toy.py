"""Known-answer PPO task (``solbreaker.rl.ppo_toy``) and the replay check from ``ppo_diagnose``."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from solbreaker.rl import ppo
from solbreaker.rl.env import REWARD_COMPONENTS
from tests.rl_support import GAME, requires_game


@requires_game
class ToyRolloutTests(unittest.TestCase):
    def test_toy_episode_records_one_seat_with_damage_only_reward_and_replays_its_log_probs(self):
        from solbreaker.rl import ppo_diagnose, ppo_toy
        from solbreaker.rl.policy import Policy
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            init = d / 'init.pt'
            torch.save(dict(model=Policy().state_dict(), fire_threshold=None), init)
            path = d / 'toy.npz'
            summary = ppo_toy.toy_rollout_task(str(GAME), 'rudniki', 11, str(init), str(path), steps=40, chunk=16,
                                               near=True)
            self.assertEqual(summary['steps'], 40)
            self.assertTrue(60 <= summary['target_distance'] <= 150)
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            self.assertEqual(json.loads(arrays['summary'].tobytes())['seed'], 11)
            self.assertTrue((arrays['seat'] == 0).all())
            self.assertEqual(len(arrays['h0']), 3)                              # t = 0, 16, 32
            other = [i for i, c in enumerate(REWARD_COMPONENTS) if c != 'damage_dealt']
            self.assertFalse(arrays['rewards'][:, other].any())
            self.assertFalse(arrays['privileged'][:, [ppo.CAPTURE_OWN, ppo.CAPTURE_ENEMY]].any())
            cfg = ppo.Config(keys=True, chunk=16, chunk_fraction=1., batch_chunks=4)
            batch = ppo.Batch([path], ppo.make_critic(), cfg, torch.device('cpu'), np.random.default_rng(0))
            model = ppo.load_policy(init).eval()
            _, joint, stored = ppo_diagnose.chunk_logp(model, batch)
            self.assertEqual(len(joint), 40)
            # Update-time replay must reproduce act-time log-probs (PPO ratio 1 before any step).
            self.assertLess(float(np.max(np.abs(joint - stored))), .02)


if __name__ == '__main__':
    unittest.main()
