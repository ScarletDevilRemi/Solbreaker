from argparse import Namespace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from solbreaker.neural_player_training import inspect, train
from solbreaker.neural_player_view import FORMAT


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('PIL', 'torch')), 'optional neural dependencies')
class PlayerTrainingTests(unittest.TestCase):
    def test_fit_reload_and_split_rejections(self):
        from PIL import Image
        from solbreaker.neural_player_policy import PlayerViewPolicy

        with TemporaryDirectory() as temp:
            root = Path(temp)
            photo = root / 'hud.png'
            Image.new('RGB', (160, 90), (25, 30, 50)).save(photo)
            frame = dict(time_ms=0, image=photo.name, sha256=sha256(photo.read_bytes()).hexdigest())
            segment = dict(source='synthetic', recording_id='0' * 64, frames=[frame])
            clip, validation = root / 'training.json', root / 'validation.json'

            def save(path):
                path.write_text(json.dumps(dict(format=FORMAT, segments=[segment])))

            save(clip)
            self.assertEqual(inspect(clip)['observed_actions']['aim'], 0)
            args = Namespace(manifest=clip, validation=None, output=root / 'actor.npz', initial=None,
                             epochs=1, seed=0, device='cpu', learning_rate=.001)
            with self.assertRaisesRegex(ValueError, 'synchronized action labels'):
                train(args)
            frame['input'] = dict(time_ms=0, turn=1)
            save(clip)
            save(validation)
            args.validation = validation
            with self.assertRaisesRegex(ValueError, 'original recording'):
                train(args)
            segment['recording_id'] = '1' * 64
            save(validation)
            with self.assertRaisesRegex(ValueError, 'identical exported frames'):
                train(args)
            args.validation = None
            train(args)
            self.assertEqual(PlayerViewPolicy.load(args.output).supervised_heads, ('turn',))
            args.initial, args.output = args.output, root / 'continued.npz'
            report = train(args)
            self.assertEqual(report['initial_weights_sha256'], sha256(args.initial.read_bytes()).hexdigest())
