from copy import deepcopy
import unittest

from solbreaker.bot_replay_summary import summarize


def example(seed, learned_damage):
    def row(group, partition, human_damage):
        seat = dict(damage=0, shots=4, hits=3, penetrations=1, kills=0, survived=True, won=False, draw=True)
        context = dict(team_damage=2000, damage_rank=2, team_damage_share=.25)
        return dict(group=group, partition=partition, map='example', human=dict(seat, damage=human_damage),
                    stock=dict(seat, damage=50), learned=dict(seat, damage=learned_damage),
                    team_context={arm: dict(context) for arm in ('human', 'stock', 'learned')})

    cards = [row('one', 'test', 500), row('unused', 'train', 999)]
    evidence = [dict(group=r['group'], partition=r['partition'], slots=[2, 4]) for r in cards]
    return dict(schema=2, seed=seed, room_minutes=7, loadouts='recorded', difficulty='hard',
                candidate_difficulty='hard', position_sha256='model', scorecards=cards,
                loadout_evidence=evidence)


class RepeatedScorecardTests(unittest.TestCase):
    def test_each_original_counts_once_and_train_is_excluded(self):
        run = summarize([example(5, 100), example(3, 400)])
        self.assertEqual(run['simulator_seeds'], [3, 5])
        self.assertEqual((run['original_games'], run['room_pairs'], run['simulated_battles']), (1, 2, 4))
        self.assertEqual(run['mean_per_original_game']['human']['damage'], 500)
        self.assertEqual(run['mean_per_original_game']['learned']['damage'], 250)
        self.assertEqual(run['paired_change']['damage'], 200)
        self.assertEqual(run['mean_per_original_game']['stock']['result_points'], .5)

    def test_incompatible_seeds_arms_or_reference_are_rejected(self):
        a, b = example(5, 100), example(9, 200)
        for key, value in [('schema', 1), ('seed', 5), ('difficulty', 'normal'),
                           ('position_sha256', 'another'), ('loadout_evidence', []),
                           ('scorecards', b['scorecards'][1:]), ('scorecards', b['scorecards'] * 2)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([a, dict(b, **{key: value})])
        for key, replacement in [('map', 'another'), ('human', dict(b['scorecards'][0]['human'], hits=4))]:
            different = deepcopy(b)
            different['scorecards'][0][key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([a, different])

    def test_zero_team_damage_keeps_undefined_share(self):
        a, b = example(5, 100), example(9, 200)
        b['scorecards'][0]['team_context']['stock']['team_damage_share'] = None
        run = summarize([a, b])
        self.assertIsNone(run['paired_change']['team_damage_share'])
        self.assertEqual(run['mean_per_original_game']['learned']['team_damage_share'], .25)
