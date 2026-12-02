import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('torch'),
                     'optional player-view training dependencies')
class DisplayShadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make_example(self, root, key, group, *, reverse=False):
        from PIL import Image
        # The colored quarter lies at x=100, y=30. Interchanging x and y samples gray.
        rgb = np.full((125, 160, 3), 118, np.uint8)
        rgb[10:56, 75:136] = (188, 63, 70) if not reverse else (120, 120, 120)
        if reverse:
            rgb[70:122, 5:51] = (179, 65, 79)
        image = root / f'{key}.png'
        Image.fromarray(rgb).save(image)
        pts = [(99, 26, not reverse), (105, 32, not reverse), (28, 95, reverse), (31, 99, reverse),
               (64, 64, None)]
        frame = dict(recording_id=group, time_ms=0, sniper_view=True, image=image.name,
                     sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                     points=[dict(x=x, y=y, present=v) for x, y, v in pts])
        path = root / f'{key}.json'
        path.write_text(json.dumps(dict(format='solbreaker-display-shading-v1', frames=[frame])))
        return path

    def test_shared_convolutions_learn_display_only_and_transfer_with_no_action_labels(self):
        import torch
        from solbreaker.neural_display_shading import read_examples, fit_display_shading, score_display_shading
        from solbreaker.neural_player_policy import PlayerViewPolicy

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = read_examples(self.make_example(root, 'a', 'a' * 64))
            valid = read_examples(self.make_example(root, 'b', 'b' * 64, reverse=True))
            self.assertEqual(train.patches.shape, (4, 17, 17, 3))
            np.testing.assert_array_equal(train.patches[0, 8, 8], [188, 63, 70])
            model = PlayerViewPolicy(seed=11)
            old = {k: v.detach().clone() for k, v in model.state_dict().items()}
            report = fit_display_shading(model, train, validation=valid, epochs=40)
            self.assertNotEqual(report['encoder_sha256_before'], report['encoder_sha256_after'])
            self.assertEqual(model.supervised_heads, ())
            for name, tensor in model.state_dict().items():
                if not name.startswith(('fovea.0.', 'fovea.3.', 'fovea.5.')):
                    self.assertTrue(torch.equal(tensor, old[name]), name)
            for row in [report['training_after'], report['recording_disjoint_validation']]:
                self.assertEqual((row['labelled'], row['unknown'], row['accuracy']), (4, 1, 1.))
                self.assertEqual(row['per_class']['displayed']['correct'], 2)
            dest = root / 'init.npz'
            model.save(dest)
            loaded = PlayerViewPolicy.load(dest)
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded.state_dict()[name]), name)
            self.assertEqual(loaded.supervised_heads, ())
            self.assertEqual(score_display_shading(loaded, valid, report), report['recording_disjoint_validation'])
            with self.assertRaisesRegex(ValueError, 'matching trained'):
                score_display_shading(PlayerViewPolicy(seed=11), valid, report)

    def test_aliases_mask_and_tampering(self):
        from solbreaker.neural_display_shading import read_examples, fit_display_shading
        from solbreaker.neural_player_policy import PlayerViewPolicy

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self.make_example(root, 'input', '1' * 64)
            train = read_examples(path)
            doc = json.loads(path.read_bytes())
            frame = doc['frames'][0]
            frame['recording_id'] = '2' * 64
            path.write_text(json.dumps(doc))
            alias = read_examples(path)
            for dup in (train, alias):
                with self.assertRaisesRegex(ValueError, 'separate original'):
                    fit_display_shading(PlayerViewPolicy(), train, validation=dup)
            frame['points'][0]['present'] = 'true'
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'boolean or null'):
                read_examples(path)
            for p in frame['points']:
                p['present'] = None
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'both displayed and plain'):
                fit_display_shading(PlayerViewPolicy(), read_examples(path))
            frame['sha256'] = '3' * 64
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                read_examples(path)
