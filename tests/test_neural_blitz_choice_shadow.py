from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker import neural_blitz_choice_shadow as shadow


class ShadowChoiceTests(unittest.TestCase):
    def test_records_the_first_stock_choice_before_override_only_on_a_matching_slate(self):
        obs = np.zeros((7, 26), np.float32)
        obs[:, 5:7] = obs[:, 8:10] = 1
        legal = np.zeros((7, 8), bool)
        legal[:, :3] = True
        changed = False

        class Team:
            def __init__(self, *args):
                self.frames = []
                self.codes = {91: 1, 92: 2}
                self.slots = {44: 0}

            def sample(self, elapsed):
                self.frames.append(dict(obs=obs.copy(), mask=legal.copy(), alive=np.ones(7, bool),
                                        timestamps=elapsed))

            def observe(self, elapsed):
                current = obs.copy()
                if changed:
                    current[0, 6] = .5
                return current, legal, None

            def nominate(self, bot, ai, stock):
                return 92

        def game(*args, on_start):
            nonlocal changed
            arena = SimpleNamespace(step_count=0, STEP=1 / 60, battle_seconds=420, started=0,
                                    players=[], _fire_vehicle=lambda *a: False)
            director = SimpleNamespace(arena=arena, _perceive=lambda *a: None,
                                       _finisher_target=lambda bot, ai, candidates, chosen, now: chosen)
            on_start(director, list(range(14)))
            own = SimpleNamespace(team=1, entity_id=44)
            rival = SimpleNamespace(team=2, entity_id=4)
            self.assertEqual(director._finisher_target(rival, None, [], 91, 0), 91)
            self.assertEqual(director._finisher_target(own, None, [], 91, 0), 92)
            self.assertEqual(director._finisher_target(own, None, [], 92, .01), 92)
            arena.step_count = 60
            director._perceive([], 1)
            changed = True
            self.assertEqual(director._finisher_target(own, None, [], 91, 1), 92)
            return dict(entry=[], entry_sha256='fingerprint')

        with (patch.object(shadow, 'Team', Team), patch.object(shadow, 'run_game', game),
              patch.object(shadow, 'check_entry')):
            _, data, counts = shadow.collect_shadow(None, dict(map='map', seed=3, lineup=1, side=1), None)
        self.assertEqual(data['teacher_actions'][:, 0].tolist(), [1, -1])
        self.assertTrue(np.all(data['teacher_actions'][:, 1:] == -1))
        self.assertEqual(counts['multi_option_nominations'], 1)
