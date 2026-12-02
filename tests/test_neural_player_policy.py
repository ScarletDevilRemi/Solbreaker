import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


def clip(frames=16):
    # A deterministic artificial HUD. The colored panel indicates which anonymous button
    # the synthetic demonstrator used; it contains no game imagery or natural targets.
    choice = np.arange(frames) // 2 % 2
    rgb = np.zeros((frames, 36, 64, 3), np.uint8)
    rgb[choice == 0, :, :32, 0] = 255
    rgb[choice == 1, :, 32:, 1] = 255
    xy = np.zeros((frames, 7, 2), np.float32)
    xy[:, 0] = [.25, .5]
    xy[:, 1] = [.75, .5]
    visible = np.zeros((frames, 7), bool)
    visible[:, :2] = True
    targets = dict(aim_xy=xy[np.arange(frames), choice], target=choice + 1,
                   drive=choice * 2, turn=2 - choice * 2, fire=choice)
    return dict(rgb=rgb, opponent_xy=xy, opponent_visible=visible, **targets,
                **{k + '_valid': np.ones(frames, bool) for k in ('aim', 'target', 'drive', 'turn', 'fire')})


def center_cue_clips(root):
    """Two synthetic 1080p source images with a red checker on opposite sides of the center HUD."""
    from PIL import Image
    from solbreaker.neural_player_view import iter_segments

    segments = []
    yy, xx = np.indices((48, 48))
    glyph = 128 + (2 * ((xx // 2 + yy // 2) % 2) - 1) * 100
    for shift, cursor in [(-32, .25), (32, .75)]:
        pixels = np.full((1080, 1920, 3), 128, np.uint8)
        x = 960 + shift
        pixels[516:564, x - 24:x + 24, 0] = glyph
        path = root / f'cue{shift}.png'
        Image.fromarray(pixels).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = dict(time_ms=0, image=path.name, sha256=digest,
                     input={'time_ms': 0, 'aim_xy': [cursor, .5]})
        segments.append(dict(source='synthetic', recording_id=digest, frames=[frame]))
    manifest = root / 'clips.json'
    manifest.write_text(json.dumps(dict(format='solbreaker-player-view-v1', segments=segments)))
    return list(iter_segments(manifest))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch training dependency')
class PlayerViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_multitask_learning_on_artificial_viewport_and_numeric_checkpoint(self):
        from solbreaker.neural_player_policy import PlayerViewPolicy, evaluate, fit
        policy = PlayerViewPolicy(seed=17)
        data = clip()
        before = evaluate(policy, [data])
        report = fit(policy, lambda: iter([data]), epochs=70, window=16, learning_rate=.003)
        self.assertEqual(len(report), 70)
        after = evaluate(policy, [data])
        self.assertLess(after['heads']['aim']['mean_normalized_screen_distance'], .07)
        for k in ('drive', 'turn', 'target', 'fire'):
            with self.subTest(head=k):
                self.assertEqual(after['heads'][k]['count'], 16)
                self.assertEqual(after['heads'][k]['accuracy'], 1.)
                self.assertLess(after['heads'][k]['loss'], before['heads'][k]['loss'])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.npz'
            policy.save(path)
            loaded = PlayerViewPolicy.load(path)
            self.assertEqual(set(loaded.supervised_heads), {'aim', 'target', 'drive', 'turn', 'fire'})
            pred, memory = loaded.predict(data)
            expected, original_memory = policy.predict(data)
            np.testing.assert_array_equal(memory, original_memory)
            for k, y in expected.items():
                np.testing.assert_array_equal(pred[k], y)
            with np.load(path, allow_pickle=False) as arrays:
                bad = dict(arrays)
            bad['player_view_schema'] += 1
            np.savez(path, **bad)
            with self.assertRaisesRegex(ValueError, 'schema'):
                PlayerViewPolicy.load(path)

    def test_history_is_causal_and_seat_local_hidden_markers_and_input_labels_are_inert(self):
        from solbreaker.neural_player_policy import PlayerViewPolicy
        p = PlayerViewPolicy(seed=5)
        data = clip()
        prefix = {k: a[:7] for k, a in data.items()}
        suffix = {k: a[7:] for k, a in data.items()}
        whole, memory = p.predict(data)
        before, state = p.predict(prefix)
        after, split_memory = p.predict(suffix, state)
        for k in whole:
            np.testing.assert_allclose(np.concatenate([before[k], after[k]]), whole[k], atol=1e-6)
        np.testing.assert_allclose(split_memory, memory, atol=1e-6)
        inert = {k: v.copy() for k, v in data.items()}
        inert['opponent_xy'][:, 2:] = np.nan
        inert['aim_xy'][:] = np.nan
        inert['target'][:] = 999
        inert['sniper_view'] = np.ones(16, bool)  # Unknown HUD mode cannot affect the encoder.
        repeated, _ = p.predict(inert)
        for k in whole:
            np.testing.assert_array_equal(repeated[k], whole[k])
        self.assertTrue(np.isin(repeated['target'], [0, 1, 2]).all())
        for k in ['opponent_xy', 'opponent_visible']:
            del inert[k]
        np.testing.assert_array_equal(p.predict(inert)[0]['target'], 0)

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'install player-view image dependencies')
    def test_center_crop_recovers_a_real_pixel_cue_lost_by_the_full_frame_resize(self):
        from solbreaker.neural_player_policy import PlayerViewPolicy, benchmark_inference, evaluate, fit
        with TemporaryDirectory() as temp:
            clips = center_cue_clips(Path(temp))
        left, right = clips
        np.testing.assert_array_equal(left['rgb'], right['rgb'])
        self.assertFalse(np.array_equal(left['fovea_rgb'], right['fovea_rgb']))
        model = PlayerViewPolicy(seed=19)
        fit(model, clips, epochs=75, learning_rate=.002)
        measured = evaluate(model, clips)
        self.assertEqual(measured['fovea_frames'], 2)
        self.assertLess(measured['heads']['aim']['mean_normalized_screen_distance'], .07)
        self.assertEqual(model.supervised_heads, ('aim',))
        no_fovea = [{k: v for k, v in clip.items() if k != 'fovea_rgb'} for clip in clips]
        np.testing.assert_array_equal(model.predict(no_fovea[0])[0]['aim_xy'],
                                      model.predict(no_fovea[1])[0]['aim_xy'])
        swapped = dict(left, fovea_rgb=right['fovea_rgb'])
        np.testing.assert_array_equal(model.predict(swapped)[0]['aim_xy'], model.predict(right)[0]['aim_xy'])
        benchmark = benchmark_inference(model, left, repeats=2)
        self.assertEqual(benchmark['frames'], 1)
        self.assertEqual(benchmark['parameters'], sum(p.numel() for p in model.parameters()))
        self.assertEqual(set(benchmark['timings']), {'full_view', 'full_view_and_center_crop'})
        self.assertTrue(all(row['median_seconds'] > 0 for row in benchmark['timings'].values()))
        # A legacy RGB-only checkpoint has no crop weights. Loading it preserves the
        # old inference exactly, with or without a newly supplied crop.
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'legacy.npz'
            model.save(path)
            with np.load(path, allow_pickle=False) as data:
                legacy = {k: data[k] for k in data if not k.startswith('fovea.')}
            legacy['player_view_schema'] = np.array([1], np.int32)
            np.savez(path, **legacy)
            old = PlayerViewPolicy.load(path)
            np.testing.assert_array_equal(old.predict(left)[0]['aim_xy'], model.predict(no_fovea[0])[0]['aim_xy'])

    def test_unknown_labels_are_neither_controls_nor_negatives(self):
        from solbreaker.neural_player_policy import PlayerViewPolicy, evaluate, fit
        p = PlayerViewPolicy()
        data = clip()
        data['drive_valid'][:] = False
        data['drive'][:] = 999
        data['aim_valid'][::2] = False
        data['aim_xy'][::2] = np.nan
        row = evaluate(p, [data])['heads']
        self.assertEqual(row['aim']['count'], 8)
        self.assertEqual(row['drive'], {'count': 0, 'accuracy': None, 'loss': None})
        data['target'][0] = 7
        with self.assertRaisesRegex(ValueError, 'visible'):
            evaluate(p, [data])
        blank = {'rgb': data['rgb']}
        self.assertEqual(evaluate(p, [blank])['heads']['target']['count'], 0)
        self.assertEqual(p.supervised_heads, ())
        with self.assertRaisesRegex(ValueError, 'explicitly labeled'):
            fit(p, [blank])
        partial = dict(blank, turn=data['turn'], turn_valid=np.ones(len(data['rgb']), bool))
        fit(p, [partial])
        self.assertEqual(p.supervised_heads, ('turn',))
        with self.assertRaisesRegex(ValueError, 'fresh segment iterator'):
            fit(p, iter([blank]), epochs=2)
