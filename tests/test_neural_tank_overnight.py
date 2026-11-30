import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from solbreaker import neural_tank_overnight as night


class OvernightTests(unittest.TestCase):
    def test_directory_scan_reconsiders_replaced_and_incomplete_files(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'partial.zip').write_bytes(b'')
            count, _ = night._snapshot(p)
            self.assertEqual(count, 0)
            replay = p/'sample.wotbreplay'
            replay.touch()
            count, original = night._snapshot(p)
            self.assertEqual(count, 1)
            replay.write_bytes(b'complete')
            self.assertNotEqual(original, night._snapshot(p)[1])
            night.main(['scan','--source',str(p/'missing'),'--output',str(p/'result.json')])
            self.assertIn('error', json.loads((p/'result.json').read_text()))

    def test_fixed_epoch_and_handoff_to_new_cohort(self):
        from solbreaker import neural_tank_replays as data_module
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = root/'original'
            initial.mkdir()
            night._write(initial/'summary.json', {'splits':{'train':{'games':10}}})
            state = dict(source=str(root), first_dataset=str(initial), deadline=time.time()+30,
                         game_resources=str(root), min_new_games=2, poll_seconds=1,
                         recorder_check=dict(count=1,folds=[]),
                         cohorts=[dict(data=str(initial), fit=str(root/'first-fit'), archive_count=10, completed=True)])
            def fit(data, directory, *_args, fold=None):
                if fold is not None:
                    directory.mkdir()
                    night._write(directory/'epochs.json', [dict(mode=m,epoch=e,validation={'error':e})
                                         for m in ('full','none') for e in (1,20)])
                else:
                    self.assertEqual(data, root/'data-001')
                    (root/'STOP').touch()
                return 'completed'
            def expand(source, game, output, *, reference_dir, min_new_games):
                self.assertEqual(reference_dir, initial)
                self.assertEqual(min_new_games, 2)
                output.mkdir()
                summary = {'splits':{'train':{'games':12}}}
                night._write(output/'summary.json', summary)
                return summary
            with patch.object(night, '_fit', side_effect=fit), patch.object(data_module,'prepare_expansion'), \
                    patch.object(data_module,'build_dataset', side_effect=expand), \
                    patch.object(night,'_inspect_source',return_value=(12,'new')):
                night.supervise(root,state,(root/'STOP').exists)
            self.assertEqual(state['recorder_check']['folds'],[{'full':{'error':20}, 'none':{'error':20}}])
            self.assertEqual(state['status'],'paused')
            self.assertEqual(len(state['cohorts']),2)
            self.assertTrue(state['cohorts'][-1]['completed'])

    def test_project_inbox_can_supply_additions_while_external_folder_is_unavailable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root/'incoming'
            inbox.mkdir()
            (inbox/'finished.wotbreplay').write_bytes(b'fixture')
            state = dict(min_new_games=1, source=str(root/'absent'), deadline=time.time()+10)
            local = night._inspect_source(root, state, lambda:False)
            self.assertEqual(local['inbox'], str(inbox))
            state['last_inbox_snapshot'] = local['stamp']
            self.assertIn('error', night._inspect_source(root, state, lambda:False))


if __name__=='__main__':
    unittest.main()
