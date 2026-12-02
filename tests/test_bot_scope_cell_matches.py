from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import unittest

if importlib.util.find_spec('torch'):
    from solbreaker.bot_scope_cell_matches import checked_model
    from solbreaker.bot_scope_cells import fit_regions
    from solbreaker.neural_tank_rooms import digest


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch room dependency')
class FrozenRegionMatchesTests(unittest.TestCase):
    def test_region_model_checks_fitted_rows_source_games_build_and_openings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'feedback-plan.json'
            model = root/'model.json'
            version = root/'Data/version.txt.dvpl'
            version.parent.mkdir()
            version.write_bytes(b'study version')
            for name in ('feedback-games','games'):
                (root/name).mkdir()
            source_cases = [dict(map='fort',seed=5)]
            release = digest(version)
            source.write_text(json.dumps(dict(cases=source_cases, fit_games=1,game_version_sha256=release)))
            (root/'plan.json').write_text(json.dumps(dict(cases=source_cases,fit_games=1,source_sha256=digest(source))))
            record = dict(case=source_cases[0], entry_sha256='entry', native_steps=5,
                          feedback=[['group:test:hull','upper-inner',True,13]],
                          shots={'fired':15,'first_contacts':14})
            (root/'games/000.json').write_text(json.dumps(record))
            ordinary = dict(record, shots={'shots':15,'first_contacts':14})
            (root/'feedback-games/000.json').write_text(json.dumps(ordinary))
            groups = fit_regions([record])
            frozen = dict(format='solbreaker-anonymous-game-screen-regions-v1', groups=groups,
                          source_plan_sha256=digest(source), fit_cases=source_cases, game_version_sha256=release)
            model.write_text(json.dumps(frozen))
            plan = dict(game_resources=str(root), cases=[dict(map='mines',seed=5)])
            self.assertEqual(checked_model(model, source, plan), (groups,release))
            with self.assertRaisesRegex(ValueError,'overlaps'):
                checked_model(model,source,dict(plan,cases=source_cases))
            model.write_text(json.dumps(dict(frozen,groups={})))
            with self.assertRaisesRegex(ValueError,'probabilities'):
                checked_model(model,source,plan)
            model.write_text(json.dumps(frozen))
            version.write_bytes(b'changed game')
            with self.assertRaisesRegex(ValueError,'resources'):
                checked_model(model,source,plan)
