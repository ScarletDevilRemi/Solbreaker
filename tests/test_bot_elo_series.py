from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from solbreaker.bot_elo_series import _run_lock, ladder, plan_openings


class SeriesTests(unittest.TestCase):
    def series(self):
        cases = plan_openings(['map'], 12, 1)
        plan = dict(maps=['map'],seed=12,blocks=1,cases=cases,
                    checkpoints=[{'name':'candidate'},{'name':'stock'}])
        matches = []
        for c in cases:
            entry = [dict(team=team, slot=slot, nation='a', vehicle=str(slot + 7*c['lineup']*(slot<2)))
                     for team in (1,2) for slot in range(7)]
            digest = sha256(json.dumps(entry,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            matches.append(dict(**c,winner=1,candidate_score=float(c['candidate_side']==1),
                                candidate='candidate',opponent='stock',entry=entry,entry_sha256=digest,
                                native=dict(winner=1,physics='native',native_ground_steps=12)))
        return dict(format='solbreaker-elo-series-v1',protocol=plan,matches=matches)

    def test_balanced_openings_and_rating(self):
        report = self.series()
        rows = ladder([report])['ratings']
        self.assertEqual(rows['candidate']['rating'], 100.)
        self.assertEqual(rows['candidate']['openings'], 1)
        self.assertEqual(rows['candidate']['wins'], 2)
        self.assertEqual(rows['candidate']['losses'], 2)
        self.assertNotEqual(plan_openings(['a','b'],14,2), plan_openings(['a','b'],15,2))

    def test_unfinished_unbalanced_and_repeated_games_cannot_be_rated(self):
        valid = self.series()
        with self.assertRaises(ValueError):
            ladder([valid,valid])
        for field, wrong in (('candidate_score',.5), ('entry_sha256','changed'), ('seed',42)):
            bad=deepcopy(valid)
            bad['matches'][1][field]=wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                ladder([bad])
        incomplete=deepcopy(valid)
        incomplete['matches'].pop()
        with self.assertRaises(ValueError):
            ladder([incomplete])

    def test_worker_directory_lock_releases(self):
        with TemporaryDirectory() as directory:
            with _run_lock(Path(directory)):
                with self.assertRaises(ValueError), _run_lock(Path(directory)):
                    pass
            with _run_lock(Path(directory)):
                pass
