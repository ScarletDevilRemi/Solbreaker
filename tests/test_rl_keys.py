"""Event-based driving: W/A/S/D press and release events, held state, labels and statistics."""
import math
import unittest

import numpy as np
import torch

from solbreaker.rl import keys as K
from solbreaker.rl.env import BACKWARD, DRIVE_FLAGS, FORWARD, LEFT, RIGHT
from tests.rl_support import GAME, requires_game

W, A, S, D = FORWARD, LEFT, BACKWARD, RIGHT


class EventTests(unittest.TestCase):
    def test_events_change_held_keys_and_invalid_events_are_no_ops(self):
        self.assertEqual(K.apply_events(0, dict(key_w=K.PRESS)), W)
        self.assertEqual(K.apply_events(W, dict(key_a=K.PRESS)), W | A)
        self.assertEqual(K.apply_events(W | A, dict(key_a=K.RELEASE, key_d=K.PRESS)), W | D)
        self.assertEqual(K.apply_events(W, dict(key_w=K.PRESS)), W)          # already held
        self.assertEqual(K.apply_events(0, dict(key_s=K.RELEASE)), 0)        # not held
        self.assertEqual(K.apply_events(W | D, {}), W | D)                   # keep by default
        for before in range(16):
            for after in range(16):
                self.assertEqual(K.apply_events(before, K.events_between(before, after)), after)

    def test_drive_classes_map_to_key_flags(self):
        np.testing.assert_array_equal(K.flags_of([0, 1, 2, 3, 4, 5, 6, 7, 8, -1]),
                                      [0, W, S, A, D, W | A, W | D, S | A, S | D, -1])
        np.testing.assert_array_equal(K.held_vector(W | D), [1, 0, 0, 1])

    def test_smoothing_removes_one_step_blips_only(self):
        f = np.array([W, W, W | A, W, W, 0, W, W, A, A, 0, 0], np.int16)
        out = K.smooth_bits(f)
        # A blip at 2 and a W gap at 5 are removed; the two-step A run at 8-9 stays, and the
        # W release at 8 (a long run) stays.
        np.testing.assert_array_equal(out, [W, W, W, W, W, W, W, W, A, A, 0, 0])
        # Unknown steps split runs and are kept.
        np.testing.assert_array_equal(K.smooth_bits(np.array([W, -1, A, W], np.int16)), [W, -1, A, W])

    def test_sequence_labels_are_transitions_from_the_previous_step(self):
        flags = np.array([0, W, W, W | A, W, -1, W], np.int16)
        events, held = K.sequence_labels(flags)
        heads = {h: i for i, h in enumerate(K.KEY_HEADS)}
        self.assertTrue((events[0] == -1).all())
        self.assertEqual(events[1, heads['key_w']], K.PRESS)
        self.assertTrue((events[2] == K.KEEP).all())
        self.assertEqual(events[3, heads['key_a']], K.PRESS)
        self.assertEqual(events[4, heads['key_a']], K.RELEASE)
        self.assertTrue((events[5] == -1).all() and (events[6] == -1).all())
        np.testing.assert_array_equal(held[3], [1, 0, 0, 0])                 # keys held before step 3
        np.testing.assert_array_equal(held[4], [1, 1, 0, 0])

    def test_window_labels_follow_window_and_step_not_file_order(self):
        drive = np.array([0, 1, 1, 5, 0, 1, 1], np.int16)                  # two windows
        window = np.array([0, 0, 0, 0, 1, 1, 1])
        step = np.array([0, 1, 2, 3, 10, 11, 13])                           # gap at 12
        ref_e, ref_h = K.window_labels(drive, window, step)
        perm = np.random.default_rng(1).permutation(len(drive))
        e, h = K.window_labels(drive[perm], window[perm], step[perm])
        np.testing.assert_array_equal(e, ref_e[perm])
        np.testing.assert_array_equal(h, ref_h[perm])
        self.assertTrue((ref_e[6] == -1).all())                              # after the gap
        self.assertEqual(ref_e[5, 0], K.PRESS)
        skipped, _ = K.window_labels(drive, window, step, skip=np.ones(len(drive), bool))
        self.assertTrue((skipped == -1).all())

    def test_event_statistics(self):
        f = np.array([0] * 10 + [W] * 30 + [W | A] * 3 + [W] * 2 + [W | D] * 3 + [W] * 12 + [0] * 10, np.int16)
        st = K.event_stats(f)
        self.assertAlmostEqual(st['minutes'], len(f) * .1 / 60)
        self.assertEqual(st['presses'], dict(w=1, a=1, s=0, d=1))
        self.assertEqual([round(x, 6) for x in st['holds']['w']], [5.])
        self.assertEqual([round(x, 6) for x in st['holds']['a']], [.3])
        self.assertEqual(st['wiggles'], 1)                                   # A then D within 1 s


class PolicyKeyTests(unittest.TestCase):
    def test_key_logits_mask_the_impossible_event(self):
        from solbreaker.rl.policy import Policy
        model = Policy()
        held = torch.tensor([[[1., 0., 0., 1.]]])
        out = model.key_logits(torch.randn(1, 1, 512), held)
        self.assertTrue(torch.isinf(out['key_w'][0, 0, K.PRESS]))
        self.assertTrue(torch.isfinite(out['key_w'][0, 0, K.RELEASE]))
        self.assertTrue(torch.isinf(out['key_a'][0, 0, K.RELEASE]))
        self.assertTrue(torch.isfinite(out['key_a'][0, 0, K.PRESS]))
        p = out['key_a'][0, 0].softmax(-1)
        self.assertGreater(float(p[K.KEEP].detach()), .5)                             # "keep" is the default

    def test_old_checkpoints_load_and_act_as_before(self):
        from solbreaker.rl.policy import Policy
        torch.manual_seed(0)
        model = Policy().eval()
        old = {k: v for k, v in model.state_dict().items() if not k.startswith(('keys_', 'goal_'))}
        fresh = Policy().eval()
        fresh.load_state_dict(old)
        self.assertFalse(fresh.keys_trained)
        B, T = 1, 2
        obs = dict(own=torch.randn(B, T, 52), allies=torch.randn(B, T, 6, 30), enemies=torch.randn(B, T, 7, 43),
                   enemy_mask=torch.ones(B, T, 7, dtype=torch.bool), local_terrain=torch.randn(B, T, 5, 32, 32),
                   map=torch.rand(B, T, 10, 32, 32), shading=torch.full((B, T, 48, 48), 255, dtype=torch.uint8),
                   enemy_shading=torch.full((B, T, 7, 12, 12), 255, dtype=torch.uint8))
        with torch.no_grad():
            a, _ = fresh(obs)
            b, _ = fresh(dict(obs, keys_held=torch.ones(B, T, 4)))
        for k in ('drive', 'fire', 'target'):
            torch.testing.assert_close(a[k], b[k])
        fresh.keys_head_trained.fill_(True)
        again = Policy()
        again.load_state_dict(fresh.state_dict())
        self.assertTrue(again.keys_trained)

    def test_bc_and_ppo_include_key_heads(self):
        from solbreaker.rl import bc, ppo
        B, T = 2, 3
        sizes = dict(drive=9, target=8, cell=144, sub=16, lead=45, look=48, fire=2, shell=4, consumable=4)
        out = {k: torch.zeros(B, T, n) for k, n in sizes.items()}
        out.update({k: torch.zeros(B, T, 3) for k in K.KEY_HEADS})
        y = {k: torch.zeros(B, T, dtype=torch.long) for k in bc.HEADS}
        y.update({k: torch.full((B, T), -1, dtype=torch.long) for k in K.KEY_HEADS})
        y['key_w'][0, 0] = K.PRESS
        total, parts, correct = bc.losses(out, y, torch.ones(B, T, dtype=torch.bool), drive_weight=0.)
        self.assertIn('key_w', parts)
        self.assertNotIn('key_a', parts)
        self.assertEqual(correct['key_w'], (0, 1))
        self.assertEqual(ppo.policy_heads(True)[:4], K.KEY_HEADS)
        self.assertNotIn('drive', ppo.policy_heads(True))
        actions = {k: torch.zeros(B, T, dtype=torch.long) for k in ppo.policy_heads(True)}
        logp, _ = ppo.log_probs(out, actions)
        # 4 key heads + target + fire + shell + consumable + look (no target) at log(1/n) each.
        expected = 4 * math.log(1 / 3) + math.log(1 / 8) + math.log(1 / 2) + 2 * math.log(1 / 4) + math.log(1 / 48)
        self.assertAlmostEqual(float(logp[0, 0]), expected, places=4)

    def test_key_event_weight_raises_the_loss_of_missed_events(self):
        from solbreaker.rl import bc
        B, T = 1, 4
        sizes = dict(drive=9, target=8, cell=144, sub=16, lead=45, look=48, fire=2, shell=4, consumable=4)
        out = {k: torch.zeros(B, T, n) for k, n in sizes.items()}
        out.update({k: torch.tensor([[[3., 0., 0.]] * T]) for k in K.KEY_HEADS})        # confident keep
        y = {k: torch.zeros(B, T, dtype=torch.long) for k in bc.HEADS}
        y.update({k: torch.full((B, T), -1, dtype=torch.long) for k in K.KEY_HEADS})
        y['key_w'][0] = torch.tensor([K.KEEP, K.KEEP, K.KEEP, K.PRESS])
        valid = torch.ones(B, T, dtype=torch.bool)
        _, plain, _ = bc.losses(out, y, valid)
        _, same, _ = bc.losses(out, y, valid, key_event_weight=1., key_loss='focal', focal_gamma=0.)
        _, weighted, _ = bc.losses(out, y, valid, key_event_weight=5.)
        self.assertAlmostEqual(same['key_w'], plain['key_w'], places=5)
        self.assertGreater(weighted['key_w'], 2 * plain['key_w'])

    def test_key_event_metrics_with_one_step_tolerance(self):
        from solbreaker.rl import bc
        p = np.array([.0, .9, .0, .0, .8, .0, .0, .7])
        y = np.array([0, 0, 1, 0, 0, 0, 1, -1])            # last step unlabelled
        m = bc.key_event_metrics([p], [y], threshold=.5)
        self.assertEqual((m['recall'], m['precision']), (0., 0.))
        self.assertEqual(m['recall_pm1'], .5)              # the event at 2 has a prediction at 1
        self.assertEqual(m['precision_pm1'], .5)           # of the predictions at 1 and 4 (7 unlabelled)
        self.assertEqual(m['events'], 2)

    def test_threshold_rule_picks_the_possible_event(self):
        from solbreaker.rl.actor import PolicyActor
        logits = torch.tensor([[[0., float('-inf'), -1.], [0., -3., float('-inf')]]])   # held W; free A
        out = PolicyActor._threshold_event(logits, .2)
        self.assertEqual(out.tolist(), [[K.RELEASE, K.KEEP]])


@requires_game
class EnvKeyTests(unittest.TestCase):
    def test_held_keys_persist_and_go_through_the_control_rpc(self):
        from unittest import mock
        from solbreaker.rl import arena_factory
        from solbreaker.rl.env import BlitzEnv, noop_action
        env = BlitzEnv(GAME, shading=False, enemy_shading=False)
        try:
            obs = env.reset(7, 'holland', policy_seats=[(1, 0)])
            np.testing.assert_array_equal(obs[(1, 0)]['keys_held'], [0, 0, 0, 0])
            tank = env.match.arena.vehicles[env.match.seats[(1, 0)]]
            keep = dict(noop_action(), key_w=K.KEEP, key_a=K.KEEP, key_s=K.KEEP, key_d=K.KEEP)
            sent = []
            real = arena_factory.dispatch_input

            def spy(arena_, account, kind, body, now=None):
                if kind == arena_factory.RPC_CONTROL:
                    sent.append(body)
                return real(arena_, account, kind, body, now)

            with mock.patch.object(arena_factory, 'dispatch_input', spy):
                obs, *_ = env.step({(1, 0): dict(keep, key_w=K.PRESS)})
                start = tank.pose.position
                for _ in range(20):
                    obs, *_ = env.step({(1, 0): keep})
                    self.assertEqual(tank.flags & 15, W)
                np.testing.assert_array_equal(obs[(1, 0)]['keys_held'], [1, 0, 0, 0])
                moved = math.dist((start[0], start[2]), (tank.pose.position[0], tank.pose.position[2]))
                self.assertGreater(moved, 5.)
                obs, *_ = env.step({(1, 0): dict(keep, key_w=K.RELEASE, key_d=K.PRESS)})
                self.assertEqual(tank.flags & 15, D)
                np.testing.assert_array_equal(obs[(1, 0)]['keys_held'], [0, 0, 0, 1])
            self.assertEqual(len(sent), 22)                    # one control RPC per step
        finally:
            env.close()

    def test_drive_class_actions_are_observed_as_held_keys(self):
        from solbreaker.rl.env import BlitzEnv, noop_action
        env = BlitzEnv(GAME, shading=False, enemy_shading=False)
        try:
            env.reset(7, 'holland', policy_seats=[(1, 0)])
            obs, *_ = env.step({(1, 0): dict(noop_action(), drive=6)})          # W + D
            np.testing.assert_array_equal(obs[(1, 0)]['keys_held'], [1, 0, 0, 1])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
