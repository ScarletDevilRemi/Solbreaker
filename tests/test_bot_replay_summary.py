from copy import deepcopy
from hashlib import sha256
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
    def test_recorded_hp_requires_matching_mode_and_evidence_across_seeds(self):
        a, b = example(9,100), example(12,200)
        for run in (a,b):
            run.update(starting_hp='recorded-friendly', starting_hp_evidence=deepcopy(run['loadout_evidence']))
        self.assertEqual(summarize([a,b])['settings']['starting_hp'], 'recorded-friendly')
        for mode in ('modules', None):
            other = deepcopy(b)
            if mode:
                other['starting_hp'] = mode
            else:
                del other['starting_hp']
            with self.assertRaisesRegex(ValueError,'settings'):
                summarize([a,other])
        b['starting_hp_evidence'][0]['slots'][0] = 999
        with self.assertRaisesRegex(ValueError,'evidence'):
            summarize([a,b])

    def test_independent_seeds_pool_only_with_matching_original_provenance(self):
        reports = [example(5, 100), example(9, 400)]
        groups = sorted(row['group'] for row in reports[0]['scorecards'])
        for run in reports:
            run['partition'] = 'independent'
            for row in run['scorecards'] + run['loadout_evidence']:
                row['partition'] = 'independent'
            run['independent_evidence'] = dict(original_matches=10, independent_matches=2,
                    original_split_sha256='frozen-split', training_report_sha256='frozen-report',
                    independent_groups_sha256=sha256('\n'.join(groups).encode()).hexdigest())
        pooled = summarize(reports)
        self.assertEqual(pooled['partition'], 'independent')
        self.assertEqual((pooled['original_games'], pooled['room_pairs']), (2, 4))
        self.assertEqual(pooled['mean_per_original_game']['learned']['damage'], 250)
        self.assertEqual(pooled, summarize(reports, 'independent'))
        for key in ('original_split_sha256', 'training_report_sha256', 'independent_groups_sha256'):
            different = deepcopy(reports[1])
            different['independent_evidence'][key] = 'another'
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([reports[0], different])
        with self.assertRaises(ValueError):
            summarize([reports[0], example(9,400)], 'all')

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
