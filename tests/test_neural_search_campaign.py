import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from solbreaker import neural_search_campaign as campaign


def result(wins, draws, losses, seconds=100, model='artifacts/test.policy.npz'):
    return dict(seconds=seconds, stock=dict(wins=wins, draws=draws, losses=losses), model=model)


class SearchCampaignTests(unittest.TestCase):
    def test_invalid_adaptive_options_fail_before_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'campaign'
            for option, invalid in [('target_cpu', [0, -1, 101, float('nan'), float('inf')]),
                                    ('games_per_update', [0, 257, True, 3.5])]:
                for value in invalid:
                    with self.subTest(option=option, value=value), self.assertRaisesRegex(
                            ValueError, 'Target CPU|Games per PPO update'):
                        campaign.prepare(root, root, root, 'unused', 1., 2, 8, **{option: value})
                    self.assertFalse(root.exists())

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


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional Torch training dependencies')
class AdaptiveCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.game = Path(folder.name) / 'game'
        cls.game.mkdir()
        (cls.game / 'wotblitz.exe').touch()
        cls.founder = Path(folder.name).resolve() / 'founder'
        cls.founder_ref = campaign.training.train(cls.game, cls.founder, updates=0)['model']

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'campaign'

    def prepare(self, *, workers=None, **options):
        return campaign.prepare(self.root, self.game, self.founder, self.founder_ref,
                                24., workers, 41, **options)

    def test_legacy_defaults_use_fixed_workers_and_no_probe(self):
        with patch('solbreaker.neural_device_probe.select_learner_device') as probe:
            plan = self.prepare()
        self.assertEqual((plan['workers'], plan['batch']), (6, 8))
        self.assertNotIn('target_cpu_percent', plan)
        self.assertNotIn('learner_device', plan)
        probe.assert_not_called()

    def test_adaptive_defaults_follow_core_budget_and_seal_probe(self):
        calibration = dict(requested='auto', selected_device='mps')
        with (patch('solbreaker.neural_resources.usable_cpus', return_value=12),
              patch('solbreaker.neural_device_probe.select_learner_device', return_value=calibration) as probe):
            plan = self.prepare(target_cpu=80)
        self.assertEqual((plan['workers'], plan['batch'], plan['target_cpu_percent']), (12, 24, 80))
        self.assertEqual(plan['learner_device'], 'mps')
        receipt = self.root / 'learner-device.json'
        self.assertEqual(campaign.read(receipt), calibration)
        self.assertEqual(plan['learner_probe_sha256'], campaign.digest(receipt))
        probe.assert_called_once_with(self.founder, requested='auto', games_per_update=24)

    def test_changed_device_calibration_is_rejected_on_resume(self):
        with patch('solbreaker.neural_device_probe.select_learner_device',
                   return_value={'selected_device': 'cpu'}):
            self.prepare(target_cpu=80, workers=2)
        run = self.root / 'training'
        run.mkdir()
        original = (self.founder / 'state.json').read_bytes()
        (run / 'state.json').write_bytes(original)
        (self.root / 'learner-device.json').write_text('{"selected_device": "mps"}')
        with (patch.object(campaign.training, 'train') as train,
              self.assertRaisesRegex(ValueError, 'calibration changed')):
            campaign.drive(self.root, resume=True)
        train.assert_not_called()
        self.assertEqual((run / 'state.json').read_bytes(), original)

    def test_paused_admission_resumes_committed_weights_and_honors_training_deadline(self):
        with patch('solbreaker.neural_device_probe.select_learner_device',
                   return_value={'selected_device': 'cpu'}) as probe:
            self.prepare(target_cpu=80, workers=2, games_per_update=3, learner_device='cpu')
        probe.assert_called_once_with(self.founder, requested='cpu', games_per_update=3)
        run = self.root / 'training'
        stop = self.root / 'stop-request'
        now = [10_000.]
        events = []

        def starved_scheduler(collect, tasks, workers, *, room_limit, on_result):
            self.assertEqual((len(tasks), workers), (3, 2))
            self.assertEqual(room_limit(0, workers), 0)
            if not events:
                events.append('stop')
                stop.touch()
            else:
                self.assertEqual(events, ['stop'])
                events.append('deadline')
                now[0] = campaign.read(self.root / 'state.json')['deadline'] + 1
            room_limit(0, workers)
            self.fail('Blocked admissions must observe a stop or elapsed training budget')

        def evaluation(game, training, output, *, arms, **kwargs):
            arm, = arms
            events.append(output.name)
            self.assertTrue(callable(kwargs['room_limit']))
            model = campaign.training.read_checkpoint(training)['model']
            return dict(counts={arm+'/stock':dict(wins=0, draws=1, losses=0), arm+'/incumbent':{}},
                        ladder={'ratings':{arm:{'vs_anchor':{}}}}, matches=1,
                        provenance_sha256='same', initial_model=model, model=model)

        with (patch('solbreaker.neural_resources.CpuGovernor') as governor,
              patch('solbreaker.neural_device_probe.select_learner_device',
                    side_effect=AssertionError('a sealed campaign must reuse its device')),
              patch('solbreaker.neural_room_scheduler.adaptive_rooms', side_effect=starved_scheduler),
              patch('solbreaker.neural_evaluation.evaluate', side_effect=evaluation),
              patch.object(campaign, 'time', wraps=campaign.time) as clock):
            governor.return_value.return_value = 0
            governor.return_value.status.return_value = {}
            clock.time.side_effect = lambda: now[0]
            paused = campaign.drive(self.root)
            self.assertEqual(paused['stage'], 'paused')
            self.assertEqual(events, ['stop'])
            persisted = campaign.training.read_checkpoint(run)
            self.assertEqual(persisted['configuration']['device'], 'cpu')
            self.assertEqual(persisted['configuration']['games_per_update'], 3)
            self.assertEqual((persisted['updates'], persisted['matches']), (0, 0))
            self.assertEqual(campaign.read(self.root / 'resources.json')['active_rooms'], 0)
            finished = campaign.drive(self.root, resume=True)

        self.assertEqual(events, ['stop', 'deadline', 'baseline', 'final'])
        self.assertEqual(finished['stage'], 'complete')
        self.assertEqual(finished['deadline'], paused['deadline'])
        self.assertEqual(campaign.training.read_checkpoint(run), persisted)
        self.assertEqual(campaign.read(self.root / 'results.json')['retained_model'], self.founder_ref)
