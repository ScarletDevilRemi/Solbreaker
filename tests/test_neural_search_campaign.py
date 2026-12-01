import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from solbreaker import neural_search_campaign as campaign


def result(wins, draws, losses, seconds=100, model='artifacts/test.policy.npz'):
    return dict(seconds=seconds, stock=dict(wins=wins, draws=draws, losses=losses), model=model)


class SearchCampaignTests(unittest.TestCase):
    def test_budget_crossing_and_delayed_resume(self):
        state = dict(started=100, deadline=100+86400, evaluations={}, updates=0)
        self.assertIsNone(campaign.scheduled(state, 101))
        state['updates'] = 1
        self.assertEqual(campaign.scheduled(state, 101), 'baseline')
        state['evaluations']['baseline'] = result(3, 7, 6)
        self.assertIsNone(campaign.scheduled(state, 103))
        self.assertEqual(campaign.scheduled(state, 21900), 'quarter')
        self.assertEqual(campaign.scheduled(state, 43301), 'half')
        state['evaluations']['half'] = result(4, 7, 5)
        self.assertIsNone(campaign.scheduled(state, 43302))
        self.assertEqual(campaign.scheduled(state, 86490), 'final')
        state['pending'] = 'quarter'
        self.assertEqual(campaign.scheduled(state, 90000), 'quarter')

    def test_selection_requires_more_wins_and_chess_points(self):
        evaluations = dict(baseline=result(4, 6, 6), half=result(4, 10, 2), final=result(5, 3, 8))
        self.assertIsNone(campaign.choose(evaluations))
        evaluations['quarter'] = result(5, 5, 6)
        self.assertEqual(campaign.choose(evaluations), 'quarter')

    def test_stopped_campaign_resume_preserves_deadline_after_downtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'training').mkdir()
            (root/'training'/'state.json').write_text('{}')
            (root/'plan.json').write_text(json.dumps(dict(format=campaign.FORMAT, hours=24)))
            path = root/'state.json'
            state = dict(plan_sha256=campaign.digest(root/'plan.json'), started=100, deadline=86500,
                         stage='paused', matches=8, updates=1, evaluations={'baseline':result(0, 4, 0)})
            path.write_text(json.dumps(state))
            (root/'stop-request').touch()
            self.assertEqual(campaign.drive(root)['stage'], 'paused')
            self.assertEqual(campaign.read(path)['deadline'], 86500)
            checkpoint = dict(matches=8, updates=1, model='model', outcomes={'wins': 1})
            observed = []

            def stage(root, plan, state, name, persist):
                observed.append(name)
                state['evaluations'][name] = result(0, 4, 0)
                persist(pending=None)

            with (patch.object(campaign, 'record_batch', return_value=None),
                  patch.object(campaign.training, 'read_checkpoint', return_value=checkpoint),
                  patch.object(campaign.training, 'train', side_effect=AssertionError('past deadline')),
                  patch.object(campaign, 'evaluate_stage', side_effect=stage),
                  patch.object(campaign, 'finish', side_effect=lambda root, plan, state, persist: state)):
                state = campaign.drive(root, resume=True)
            self.assertEqual(observed, ['final'])
            self.assertEqual(state['deadline'], 86500)

    def test_evaluations_require_comparable_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            report = dict(counts={'trained/stock':{},'trained/incumbent':{}},
                          ladder={'ratings':{'trained':{'vs_anchor':{}}}}, matches=32,
                          provenance_sha256='changed', model='model')
            state = dict(evaluations={'baseline':dict(provenance='first')}, matches=120)
            plan = dict(game='game', evaluation_maps=['map'], development_seed=2, workers=1)
            with (patch('solbreaker.neural_evaluation.evaluate', return_value=report),
                  self.assertRaisesRegex(ValueError, 'transitive engine')):
                campaign.evaluate_stage(Path(folder), plan, state, 'half', lambda **kw:state.update(kw))

    def test_confirmation_selects_frozen_earlier_checkpoint_and_rejects_more_draws(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = dict(evaluations=dict(baseline=result(4, 5, 7), quarter=result(6, 4, 6, model='quarter'),
                                          final=result(3, 8, 5, model='final')))
            plan = dict(game='game', evaluation_maps=['map'], confirmation_seed=3, workers=1, refs={'founder':'founder'})
            report = dict(counts={'initial/stock':dict(wins=4, draws=8, losses=4),
                                  'trained/stock':dict(wins=3, draws=11, losses=2),
                                  'trained/incumbent':{}, 'initial/incumbent':{}},
                          ladder={'ratings':{arm:{'vs_anchor':{}} for arm in ('initial','trained')}},
                          matches=64, provenance_sha256='new')
            def evaluator(*args, **kwargs):
                self.assertEqual(kwargs['seed'], 3)
                self.assertEqual(campaign.read(root/'confirmation'/'checkpoints.json')['trained'], 'quarter')
                return report
            with (patch('solbreaker.neural_evaluation._pin') as pin,
                  patch('solbreaker.neural_evaluation.evaluate', side_effect=evaluator)):
                campaign.finish(root, plan, state, lambda **kw:state.update(kw))
            pin.assert_called_once_with(root/'evaluation'/'quarter', root/'confirmation', 'quarter', 'policy.npz')
            self.assertFalse(campaign.read(root/'results.json')['confirmed'])
            self.assertEqual(campaign.read(root/'results.json')['retained_model'], 'founder')
            self.assertEqual(state['stage'], 'complete')
