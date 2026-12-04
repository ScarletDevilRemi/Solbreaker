"""``evaluate.run`` called the way PPO's quick evaluation calls it (its own Namespace)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class QuickEloTests(unittest.TestCase):
    def test_ppo_quick_elo_runs_without_an_opponent_argument(self):
        from solbreaker.rl import evaluate, ppo
        seen = []

        def fake_tasks(function, tasks, workers):
            for t in tasks:
                seen.append(t)
                yield t, dict(map=t['map_key'], seed=t['seed'], policy_team=t['policy_team'], winner=0,
                              score=.5, spawns_swapped=False), None

        with tempfile.TemporaryDirectory() as d, mock.patch.object(evaluate, 'run_tasks', fake_tasks), \
                mock.patch.object(evaluate, 'summarize', lambda rows: dict(overall=dict(n=len(rows)))):
            result = ppo.quick_elo('game', Path(d) / 'c.pt', Path(d) / 'e.jsonl', pairs=1, workers=1)
        self.assertEqual(result, dict(n=2))
        self.assertTrue(all(t['opponent'] is None for t in seen))


if __name__ == '__main__':
    unittest.main()
