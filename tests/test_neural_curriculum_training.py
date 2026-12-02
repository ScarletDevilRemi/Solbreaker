from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker import neural_curriculum_training as training
from solbreaker.neural_contact_curriculum import FORMAT as ROOM_FORMAT


class CurriculumScheduleTests(unittest.TestCase):
    def test_contact_batch_rejects_scripted_prefix_even_when_actions_and_rewards_are_legal(self):
        case = dict(start='contact', side=1)
        plan = dict(cases=[case])
        contact = dict(tick=1200, seconds=20.0, observers=[dict(team=2, slot=3, visible_rivals=1)])
        info = dict(
            binding=training._digest(training._json(plan)),
            case=case,
            winner=0,
            samples=1,
            ticks=1350,
            native_steps=18000,
            seconds=22.5,
            curriculum=dict(
                format=ROOM_FORMAT,
                training_only=True,
                start='contact',
                eligible=True,
                first_personal_contact=contact,
                handoff=dict(tick=1200, seconds=20.0),
            ),
            combat_supplies={
                str(team): dict(tactical='supplies-only', consumable_uses={'berserk': 0}, shell_switches=0)
                for team in (1, 2)
            },
        )
        obs = np.zeros((1, 7, 130), np.float32)
        data = dict(
            obs=obs,
            mask=np.ones((1, 7, 9), bool),
            actions=np.zeros((1, 7), int),
            logp=np.zeros((1, 7), np.float32),
            alive=np.ones((1, 7), bool),
            values=np.zeros(1, np.float32),
            rewards=np.array([0.05], np.float32),
            done=np.ones(1, bool),
            initial_memory=np.zeros((7, 192), np.float32),
        )
        with self.assertRaisesRegex(ValueError, 'handoff or terminal time'):
            training._validate(info, data, plan, case)
        obs[..., 5] = 20.0 / 420.0
        training._validate(info, data, plan, case)

    def test_alternating_openings_then_only_ordinary_spawns_with_reciprocal_sides(self):
        config = dict(maps=['a', 'b'], seed=5, mixed_games=3)
        rows = [training._case(config, i) for i in range(10)]
        self.assertEqual([x['start'] for x in rows], ['cold', 'contact'] + ['cold'] * 8)
        self.assertEqual(
            {k: rows[0][k] for k in ('map', 'seed', 'side', 'sample_seed', 'lineup')},
            {k: rows[1][k] for k in ('map', 'seed', 'side', 'sample_seed', 'lineup')},
        )
        self.assertEqual(rows[3]['seed'], rows[4]['seed'])
        self.assertNotEqual(rows[3]['side'], rows[4]['side'])
        self.assertNotIn(rows[3]['seed'], [rows[0]['seed'], rows[2]['seed']])
        self.assertEqual(rows, [training._case(config, i) for i in range(10)])
        self.assertTrue(
            all(training._case(dict(config, mixed_games=0), i)['start'] == 'cold' for i in range(10))
        )


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional neural learning dependency')
class CurriculumResumeTests(unittest.TestCase):
    def test_partial_batch_resumes_without_duplicate_rooms_and_miss_contributes_no_gradient(self):
        from solbreaker.neural_ppo import NeuralPolicy
        from solbreaker.bot_match_strategy import MatchStrategy

        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            game = home / 'game'
            game.mkdir()
            geo = game / 'map'
            geo.write_bytes(b'geometry')
            initial = home / 'seed.npz'
            initial.write_bytes(NeuralPolicy(seed=7).to_bytes())
            root = home / 'run'
            starts = []

            def game_call(g, key, seed, lineup, side, actor, opponent, *, start, sample_seed):
                starts.append(start)
                if len(starts) == 2:
                    raise RuntimeError('interrupted example')
                # This map's simulated test fixture has no personal exposure.
                cold = start == 'cold'
                handoff = dict(tick=0, seconds=0.0) if cold else None
                audit = {
                    str(t): dict(
                        tactical=MatchStrategy.SUPPLIES_ONLY, consumable_uses={'berserk': 0}, shell_switches=0
                    )
                    for t in (1, 2)
                }
                info = dict(
                    winner=side,
                    native=dict(ticks=360, native_ground_steps=3500, seconds=6.0, finish_reason='capture'),
                    entry_sha256='1' * 64,
                    neural={},
                    combat_supplies=audit,
                    curriculum=dict(
                        format=ROOM_FORMAT,
                        training_only=True,
                        start=start,
                        eligible=cold,
                        first_personal_contact=None,
                        handoff=handoff,
                    ),
                )
                if not cold:
                    return info, {}
                memory = np.zeros((7, 192), np.float32)
                obs = np.zeros((2, 7, 130), np.float32)
                obs[..., 0] = 1.0
                obs[1, :, 5] = 4.0 / 420.0
                mask = np.zeros((2, 7, 9), bool)
                mask[:, :, [0, 3]] = True
                alive = np.ones((2, 7), bool)
                rng = np.random.default_rng(sample_seed)
                actions = []
                logs = []
                values = []
                for t in range(2):
                    a, l, v, memory = actor.act(obs[t], mask[t], memory, rng, alive=alive[t])
                    actions.append(a)
                    logs.append(l)
                    values.append(v[0])
                return info, dict(
                    obs=obs,
                    mask=mask,
                    alive=alive,
                    actions=np.stack(actions),
                    logp=np.stack(logs),
                    values=np.asarray(values),
                    rewards=np.array([0, 1], np.float32),
                    done=np.array([False, True]),
                    initial_memory=np.zeros((7, 192), np.float32),
                )

            options = dict(maps=['fort'], seed=41, mixed_games=2, games_per_update=2, epochs=1)
            with (
                patch('solbreaker.map_catalog.load_map_spec', return_value=NS(geometry_path=geo)),
                patch.object(training, 'collect_training_game', side_effect=game_call),
            ):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    training.train(game, root, updates=1, initial=initial, **options)
                path = root / 'batches/00000001/room-00000000.npz'
                frozen = sha256(path.read_bytes()).hexdigest()
                state = training.train(game, root, updates=1)
                self.assertEqual(starts, ['cold', 'contact', 'contact'])
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), frozen)
                self.assertEqual((state['matches'], state['eligible'], state['updates']), (2, 1, 1))
                self.assertNotEqual(state['model'], state['initial'])
                folder = root / 'batches/00000001'
                first = json.loads((folder / 'result.json').read_bytes())
                self.assertEqual(first['metrics']['trajectories'], 1)
                self.assertEqual(first['games'][1]['samples'], 0)
                with np.load(folder / 'room-00000001.npz', allow_pickle=False) as f:
                    self.assertEqual(f.files, ['receipt'])
                self.assertEqual(training.train(game, root, updates=1), state)
                with self.assertRaisesRegex(ValueError, 'original curriculum settings'):
                    training.train(game, root, updates=2, mixed_games=4)
                following = training.train(game, root, updates=2)
                self.assertEqual(starts[-2:], ['cold', 'cold'])
                self.assertEqual(
                    (following['matches'], following['eligible'], following['updates']), (4, 3, 2)
                )
                plan = json.loads((root / 'batches/00000002/plan.json').read_bytes())
                self.assertEqual(
                    (plan['model'], plan['optimizer'], plan['opponent']),
                    (state['model'], state['optimizer'], state['model']),
                )


if __name__ == '__main__':
    unittest.main()
