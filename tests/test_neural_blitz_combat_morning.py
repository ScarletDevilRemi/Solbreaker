import copy
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from solbreaker import neural_blitz_combat_morning as morning
from solbreaker import neural_blitz_combat_night as night
from solbreaker import neural_blitz_combat_train as train
from tests.test_neural_blitz_combat_eval import receipt


class MorningResultsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.run_dir, self.night, self.output = (base/k for k in ('train','night','morning'))
        for p in (self.run_dir,self.night,self.run_dir/'updates',self.run_dir/'artifacts'):
            p.mkdir()
        self.plan = dict(format=train.FORMAT, batch=2, maps=['training_map'], seed=81, game=str(base/'game'))
        train._save(self.run_dir/'plan.json', self.plan)
        refs = [train._store(self.run_dir,bytes([i]),'policy') for i in range(4)]
        for i in range(1,4):
            rooms = []
            for n in (2*i-2,2*i-1):
                c = train._case(self.plan,n,'training')
                case = dict(map=c['map_key'], side=c['side'], lineup=c['lineup'], seed=c['seed'])
                teams = {str(j):dict(damage=100*j) for j in (1,2)}
                rooms.append(dict(case=case, side=c['side'], teams=teams, winner=1, sampled=True,
                                  native=dict(winner=1,seconds=200,teams=teams), behavior_sha256=refs[i-1].split('/')[1].split('.')[0]))
            train._save(self.run_dir/f'updates/{i:06}.json',dict(first_match=2*i-1,last_match=2*i,
                        behavior=refs[i-1],challenger=refs[i],rooms=rooms,wins=1,draws=0,losses=1,simulation_s=8,learning_s=2))
        cases = [morning.evaluation.plan(['alpha','beta'],s,2) for s in (17,18)]
        design = dict(format=night.FORMAT,run=str(self.run_dir),game=self.plan['game'],
                      training_plan_sha256=night._fingerprint(self.run_dir/'plan.json'),
                      roles=dict(before='launch',middle='middle',after='final'),maps=['alpha','beta'],seeds=[17,18],
                      launch=dict(update=1,matches=2,source=refs[1],sha256=Path(refs[1]).name.split('.')[0]),
                      lineups=2,cases_sha256=morning.evaluation._digest(cases))
        train._save(self.night/'night-plan.json',design)
        self.prospective = morning.prepare(self.night,self.output)
        tasks = dict(updates=3,matches=6,last_report='updates/000003.json',model=refs[3])
        frozen = night._pin(self.run_dir,self.night,design,tasks)
        hashes = {k:frozen['checkpoints'][role]['sha256'] for k,role in design['roles'].items()}
        records = {}
        for tag, cohort in zip(design['seeds'],cases,strict=True):
            folder = self.night / f'eval-{tag}'
            folder.mkdir()
            protocol = dict(format=morning.evaluation.FORMAT,cases=cohort,models=hashes,arms=list(morning.ARMS),
                            opponent='stock',greedy_neural=True)
            train._save(folder/'plan.json',protocol)
            pin = morning.evaluation._digest(protocol)
            rows = []
            for c in cohort:
                for arm in morning.ARMS:
                    win = c['map']=='alpha' and arm=='after'
                    r = receipt(arm,c,c['candidate_side'] if win else 0,'elimination' if win else 'timeout',
                                model=hashes.get(arm),pin=pin)
                    train._save(folder/f'room-{len(rows):04}.json',r)
                    rows.append(r)
            result = dict(protocol_sha256=pin,**morning.evaluation.summarize(rows,cohort,morning.ARMS))
            train._save(folder/'results.json',result)
            records[str(tag)] = dict(path=f'eval-{tag}/results.json',result_sha256=night._fingerprint(folder/'results.json'),
                                     arms=result['arms'])
        train._save(self.night/'results.json',dict(format=night.FORMAT,roles=design['roles'],
                    frozen_sha256=night._fingerprint(self.night/'frozen.json'),seeds=records))

    def test_rebuilds_entire_night_and_groups_elo_by_map_seed(self):
        out = morning.audit(self.night,self.prospective)
        self.assertEqual(out['evaluation_games'],80)
        self.assertEqual(out['final_elo']['openings'],4)
        self.assertEqual(out['final_elo']['score'],.75)
        self.assertAlmostEqual(out['final_elo']['rating'],290.84850188786496)
        self.assertEqual(out['arms']['after']['games'],16)
        self.assertEqual(out['training']['since_launch']['games'],4)
        self.assertEqual(out['training']['whole_run']['team_damage'],900)
        self.assertEqual(out['training']['since_launch']['simulation_s'],16)
        self.assertEqual(out['sample']['case'], self.prospective['sample']['case'])
        self.assertEqual(out['final_by_map_side'][0]['final']['wins'],4)
        self.assertIn('[Open the recorded match](sample/index.html)', morning.markdown(out))

    def test_registration_ignores_scores_and_tampered_receipts_fail_closed(self):
        p = self.night/'eval-18/room-0003.json'
        row = morning.read(p)
        row['teams']['1']['damage'] += 1
        train._save(p,row)
        self.assertEqual(morning.prepare(self.night,self.output),self.prospective)
        with self.assertRaisesRegex(ValueError,'integrity'):
            morning.audit(self.night,self.prospective)
        p = self.output/'report-plan.json'
        plan = copy.deepcopy(self.prospective)
        plan['sample']['index'] = 1
        train._save(p,plan)
        with self.assertRaisesRegex(ValueError,'different assessment'):
            morning.prepare(self.night,self.output)

    def test_finalize_records_only_first_case_and_reuses_verified_viewer(self):
        def record(evaluation,output,*,arm,case_index,game):
            self.assertEqual((evaluation.name,arm,case_index),('eval-17','after',0))
            output.mkdir(exist_ok=True)
            expected = morning.read(evaluation/'room-0003.json')
            stub = dict(arm=arm, case=expected['case'], policy_sha256=expected['policy_sha256'],
                        case_index=case_index, receipt_sha256=expected['receipt_sha256'])
            train._save(output/'manifest.json',stub)
            return stub
        def view(recording,*,game):
            (recording/'index.html').write_text('verified fixture')
        with patch('solbreaker.neural_blitz_combat_replay.record_evaluation',side_effect=record), \
             patch('solbreaker.neural_blitz_combat_viewer.build_viewer',side_effect=view) as renderer:
            first = morning.finalize(self.night,self.output)
            self.assertEqual(first,morning.finalize(self.night,self.output))
            renderer.assert_called_once()
            (self.output/'sample/index.html').write_text('edited')
            with self.assertRaisesRegex(ValueError,'published digests'):
                morning.finalize(self.night,self.output)

    def test_notification_uses_literal_argument_only_after_publication_and_deduplicates(self):
        with patch.object(morning.sys,'platform','darwin'), patch.object(morning.subprocess,'run') as call:
            with self.assertRaises(FileNotFoundError):
                morning.notify_macos(self.output)
            call.assert_not_called()
            data = morning.audit(self.night,self.prospective)
            train._save(self.output/'results.json',data)
            (self.output/'README.md').write_text('published')
            first = morning.notify_macos(self.output)
            self.assertEqual(first['status'],'submitted')
            self.assertEqual(first,morning.notify_macos(self.output))
            args = call.call_args.args[0]
            self.assertEqual(args[:4],['/usr/bin/osascript','-l','JavaScript','-e'])
            self.assertIn('displayNotification(argv[0]',args[4])
            self.assertNotIn('8 wins',args[4])
            self.assertIn('8 wins, 8 draws, 0 losses',args[5])
            self.assertIn('Mean team damage',args[5])
            call.assert_called_once()

    def test_local_notification_failure_preserves_report_and_timeout_is_not_repeated(self):
        data = morning.audit(self.night,self.prospective)
        train._save(self.output/'results.json',data)
        (self.output/'README.md').write_text('published')
        sealed = (self.output/'results.json').read_bytes()
        with patch.object(morning.sys,'platform','darwin'), patch.object(morning.subprocess,'run') as call:
            call.side_effect = subprocess.CalledProcessError(1,'osascript',stderr='fixture refusal')
            self.assertEqual(morning.notify_macos(self.output)['status'],'failed')
            self.assertIn('fixture refusal',morning.read(self.output/'notification.json')['error'])
            call.side_effect = subprocess.TimeoutExpired('osascript',10)
            self.assertEqual(morning.notify_macos(self.output)['status'],'unconfirmed')
            self.assertEqual(morning.notify_macos(self.output)['status'],'unconfirmed')
            self.assertEqual(call.call_count,2)
            self.assertEqual((self.output/'results.json').read_bytes(),sealed)
