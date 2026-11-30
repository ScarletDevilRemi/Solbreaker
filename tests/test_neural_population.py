import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker.dvpl import encode
from solbreaker.neural_population import _choose, _propose, _score, run


def installed_game(root):
    game = root / 'game'
    (game / 'Data').mkdir(parents=True)
    (game / 'wotblitz.exe').touch()
    (game / 'Data/maps.yaml.dvpl').write_bytes(encode(
        b'maps:\n  rudniki: {id: 6, avaliableInTrainingRoom: true}\n'
        b'  fort: {id: 8, avaliableInTrainingRoom: true}\n'
    ))
    return game


class PopulationTests(unittest.TestCase):
    def test_unavailable_installed_map_is_rejected_before_committing_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            game = installed_game(root)
            run_dir = root / 'run'
            config = dict(seed=4, dimensions=4, pairs=1, blocks=2, radius=1, maps=['rudniki', 'user_map'])
            with self.assertRaisesRegex(ValueError, 'unavailable in the selected installation: user_map'):
                run(game, run_dir, base=root / 'unread-base', config=config, generations=0)
            self.assertEqual({p.name for p in run_dir.iterdir()}, {'.elo-series.lock'})

    def test_symmetric_proposals_and_terminal_utility(self):
        c = np.array([1.0, 2.0, 3.0])
        proposals = _propose(c, 771, 40, 2, 0.75)
        self.assertEqual(proposals, _propose(c, 771, 40, 2, 0.75))
        for i in range(2):
            plus, minus = (np.array(proposals[f'{sign}-{i:02}']) for sign in ('plus', 'minus'))
            np.testing.assert_allclose(plus + minus, 2 * c)
            self.assertAlmostEqual(np.linalg.norm(plus - c), 0.75)
        draw = _score([{'score': 0.5}] * 4)
        win = _score([{'score': 1.0}] + [{'score': 0.0}] * 3)
        self.assertEqual(draw['utility_units'], 4)
        self.assertEqual(_choose({'parent': draw, 'tie': draw}), 'parent')
        self.assertEqual(_choose({'parent': draw, 'winner': win}), 'winner')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional neural training dependency')
    def test_outcomes_gate_new_weights_and_resume_partly_finished_games(self):
        from solbreaker.neural_population import _read
        from solbreaker.neural_ppo import NeuralPolicy
        from solbreaker.neural_training import _store, _save
        from solbreaker.neural_population_games import plan_cases

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            game = installed_game(root)
            base = root / 'base'
            (base / 'artifacts').mkdir(parents=True)
            model_ref = _store(base, NeuralPolicy(seed=2).to_bytes(), 'policy.npz')
            _save(
                base / 'state.json',
                dict(
                    format='solbreaker-neural-training-v1',
                    model=model_ref,
                    optimizer=_store(base, b'unused optimizer', 'adam.npz'),
                    position=_store(base, b'position', 'position.json'),
                    capture_routes=_store(base, b'routes', 'routes.json'),
                ),
            )
            cfg = dict(seed=4, dimensions=4, pairs=1, blocks=2, radius=0.75, maps=['rudniki', 'fort'])
            first_cases = plan_cases(cfg['maps'], seed=4, generation=0, blocks=2)
            matches = []
            should_interrupt = True

            def rooms(game, candidates, cases, *, on_result, completed, **kwargs):
                nonlocal should_interrupt
                results = list(completed)
                for name in candidates:
                    for case in cases:
                        if any(r['candidate'] == name and r['case'] == case for r in completed):
                            continue
                        score = 1.0 if name == 'plus-00' else 0.5
                        # A candidate who wins the search must also beat its parent on the new cases.
                        if cases != first_cases and 'refuse' in run_dir.name:
                            score = 0.5
                        r = dict(case=case, candidate=name, score=score, opponent=case['opponent'])
                        on_result(r)
                        results.append(r)
                        matches.append((run_dir.name, case['seed'], case['candidate_side'], name))
                        if should_interrupt:
                            should_interrupt = False
                            raise KeyboardInterrupt
                return results

            with patch('solbreaker.neural_population_games.run_population_games', side_effect=rooms):
                run_dir = root / 'interrupted'
                with self.assertRaises(KeyboardInterrupt):
                    run(game, run_dir, base=base, config=cfg, generations=1)
                self.assertEqual(_read(run_dir / 'state.json')['matches'], 0)
                self.assertEqual(_read(run_dir / 'state.json')['configuration']['combat_controller'], 'supplies')
                with self.assertRaisesRegex(ValueError, 'saved population combat controller'):
                    run(game, run_dir, generations=1, combat_controller='stock')
                state = run(game, run_dir, generations=1)
                run_dir = root / 'fresh'
                fresh = run(game, run_dir, base=base, config=cfg, generations=1)
                self.assertEqual(fresh, state)
                self.assertEqual((state['generation'], state['accepted'], state['matches']), (1, 1, 20))
                self.assertNotEqual(state['model'], state['base'])
                self.assertTrue((run_dir / state['model']).exists())
                self.assertFalse(any((run_dir / 'generation-00001/proposals').rglob('*.npz')))
                run_dir = root / 'refuse'
                refused = run(game, run_dir, base=base, config=cfg, generations=1)
                self.assertEqual((refused['accepted'], refused['model']), (0, refused['base']))
                self.assertEqual(len(matches), len(set(matches)))
