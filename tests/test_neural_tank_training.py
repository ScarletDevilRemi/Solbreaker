import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch training dependency')
class ReplayForecasterTests(unittest.TestCase):
    @staticmethod
    def sequences():
        rng = np.random.default_rng(19)
        for record in range(3):
            n = 32
            hud = rng.normal(size=(n, 48)).astype(np.float32)
            hud[:, 12:24] = 1.
            hud[:, 24:] = 0.
            yield dict(hud=hud, model_ids=np.full((n, 14), record), recording_id=str(record),
                       static=np.ones((n, 14, 24), np.float32), known=np.ones((n, 14, 24), bool),
                       velocity_dxz=hud[:, :2].copy(), target_dxz=hud[:, 1:3].copy(), target_valid=np.ones(n, bool))

    def test_missing_future_and_record_boundaries(self):
        from solbreaker.neural_tank_training import Clips
        segments = list(self.sequences())
        segments[0]['target_valid'][0] = False
        ds = Clips(segments, 8)
        self.assertEqual([len(group) for group in ds.groups], [3, 4, 4])

    def test_zero_offset_starts_at_velocity_and_resume_matches(self):
        import torch
        from solbreaker import neural_tank_training as t
        torch.set_num_threads(1)
        train = t.Clips(self.sequences(), 4)
        actor = t.Forecaster(t.TankPolicy(5))
        stats = t.evaluate(actor, train, 'full', 4)
        self.assertEqual(stats['forecast_m'], stats['velocity_m'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            (data/'manifest.json').write_text('{}')
            (data/'summary.json').write_text(json.dumps({'card_schema_sha256': '2'*64}))
            first, second = root/'resumed', root/'continuous'
            def start(dest):
                t.main(['start','--data',str(data),'--run',str(dest),'--steps','2','--epochs','2',
                        '--batch','4','--window','4','--modes','full','none'])
            with patch('solbreaker.neural_tank_replays.load_sequences', side_effect=lambda *_:self.sequences()):
                orig = t._checkpoint
                def pause(path, model, adam, state, binding):
                    orig(path, model, adam, state, binding)
                    if path.name=='latest.pt' and len(state['history'])==1:
                        (first/'STOP').touch()
                with patch.object(t,'_checkpoint',side_effect=pause):
                    start(first)
                self.assertEqual(json.loads((first/'status.json').read_text())['status'], 'paused')
                t.main(['resume','--run',str(first)])
                start(second)
            a,b = [torch.load(x/'latest.pt', weights_only=True) for x in (first, second)]
            for key in a['model']:
                self.assertTrue(torch.equal(a['model'][key], b['model'][key]), key)
            self.assertEqual(a['progress']['completed'], b['progress']['completed'])
            for key, fields in a['adam']['state'].items():
                for field, value in fields.items():
                    self.assertTrue(torch.equal(value,b['adam']['state'][key][field]))
            self.assertTrue(torch.equal(a['rng'], b['rng']))
            self.assertEqual(len(a['progress']['history']), 4)
            # Mutating a pinned manifest must fail even when derived data files still exist.
            (data/'manifest.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'cohort'):
                t.main(['resume','--run',str(first)])


if __name__=='__main__':
    unittest.main()
