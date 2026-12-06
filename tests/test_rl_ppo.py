"""PPO fine-tuning (``solbreaker.rl.ppo``): returns, distributions, critic input, and a smoke test."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from solbreaker.rl import ppo
from solbreaker.rl.env import ACTION_SIZES, REWARD_COMPONENTS
from tests.rl_support import GAME, requires_game


def _logits(B=2, T=3, seed=0, mask_last=True):
    g = torch.Generator().manual_seed(seed)
    leaves = {k: torch.randn(B, T, n, generator=g, requires_grad=True) for k, n in ACTION_SIZES.items()}
    out = dict(leaves)
    if mask_last:   # an unseen enemy slot: -inf as in Policy.heads
        out['target'] = out['target'].masked_fill(torch.arange(8) == 7, float('-inf'))
    out['_leaves'] = leaves
    return out


def _actions(B=2, T=3, target=1):
    a = {k: torch.zeros(B, T, dtype=torch.long) for k in ACTION_SIZES}
    a['target'][:] = target
    return a


class ReturnsTests(unittest.TestCase):
    def test_gae_matches_a_hand_computation(self):
        r, v, g, lam = np.array([1., 0., 2.]), np.array([.5, .2, .1]), .9, .8
        d2 = 2. - .1
        d1 = 0. + g * .1 - .2
        d0 = 1. + g * .2 - .5
        a2, a1 = d2, d1 + g * lam * d2
        a0 = d0 + g * lam * a1
        adv, ret = ppo.gae(r, v, g, lam)
        np.testing.assert_allclose(adv, [a0, a1, a2], rtol=1e-6)
        np.testing.assert_allclose(ret, adv + v, rtol=1e-6)

    def test_gae_with_lambda_one_and_zero_values_is_the_discounted_return(self):
        adv, _ = ppo.gae(np.array([1., 1., 1.]), np.zeros(3), .5, 1.)
        np.testing.assert_allclose(adv, [1.75, 1.5, 1.])

    def test_outcome_is_credited_to_the_last_step_discounted_by_the_delay(self):
        c = np.zeros((4, len(REWARD_COMPONENTS)), np.float32)
        c[1, REWARD_COMPONENTS.index('damage_dealt')] = 1000.
        c[2, REWARD_COMPONENTS.index('win')] = 1.          # ignored: the outcome is added explicitly
        r = ppo.scalar_rewards(c, -1., 10, .9)
        self.assertAlmostEqual(r[1], ppo.REWARD_WEIGHTS['damage_dealt'] * 1000)
        self.assertEqual(r[2], 0.)
        self.assertAlmostEqual(r[3], -ppo.OUTCOME_WEIGHT * .9 ** 10, places=5)

    def test_capture_shaping_rewards_own_capture_and_penalises_the_enemys(self):
        priv = np.zeros((4, ppo.PRIVILEGED_SIZE), np.float32)
        priv[:, ppo.CAPTURE_OWN] = [0., .1, .1, .3]
        priv[:, ppo.CAPTURE_ENEMY] = [0., 0., .2, .2]
        shaping = ppo.capture_shaping(priv)
        np.testing.assert_allclose(shaping, ppo.CAPTURE_WEIGHT * np.array([.1, -.2, .2, 0.]), atol=1e-6)
        c = np.zeros((4, len(REWARD_COMPONENTS)), np.float32)
        np.testing.assert_allclose(ppo.scalar_rewards(c, 1., 0, .9, privileged=priv)[:3], shaping[:3], atol=1e-6)

    def test_the_policy_learning_rate_follows_the_target_kl(self):
        cfg = ppo.Config(target_kl=.01, lr_min=1e-6, lr_max=1e-4)
        self.assertAlmostEqual(ppo.adapt_lr(3e-5, .001, cfg), 4.5e-5)
        self.assertAlmostEqual(ppo.adapt_lr(3e-5, .05, cfg), 2e-5)
        self.assertEqual(ppo.adapt_lr(3e-5, .01, cfg), 3e-5)
        self.assertEqual(ppo.adapt_lr(9e-5, 0., cfg), 1e-4)
        self.assertEqual(ppo.adapt_lr(3e-5, None, cfg), 3e-5)

    def test_end_time_is_utc(self):
        self.assertEqual(ppo._parse_end('2026-12-03T20:00Z'), 1796328000)

    def test_every_reward_component_has_a_weight(self):
        self.assertEqual(set(ppo.REWARD_WEIGHTS), set(REWARD_COMPONENTS))
        self.assertEqual(ppo.REWARD_WEIGHTS['win'], 0.)


class DistributionTests(unittest.TestCase):
    def test_inactive_heads_do_not_count(self):
        logits = _logits()
        with_target = _actions(target=1)
        lp, _ = ppo.log_probs(logits, with_target)
        # Changing look (inactive with a target) leaves the log-probability unchanged...
        other = dict(with_target, look=torch.full((2, 3), 5, dtype=torch.long))
        torch.testing.assert_close(ppo.log_probs(logits, other)[0], lp)
        # ...changing cell does not.
        other = dict(with_target, cell=torch.full((2, 3), 5, dtype=torch.long))
        self.assertFalse(torch.allclose(ppo.log_probs(logits, other)[0], lp))
        no_target = _actions(target=0)
        other = dict(no_target, cell=torch.full((2, 3), 5, dtype=torch.long))
        torch.testing.assert_close(ppo.log_probs(logits, other)[0], ppo.log_probs(logits, no_target)[0])

    def test_log_prob_is_the_sum_of_the_active_heads(self):
        logits = _logits()
        a = _actions(target=0)
        lp, _ = ppo.log_probs(logits, a)
        expected = sum(torch.log_softmax(logits[k], -1)[..., 0] for k in ACTION_SIZES if k not in ('cell', 'sub', 'lead'))
        torch.testing.assert_close(lp, expected)

    def test_kl_is_zero_against_itself_and_positive_otherwise_with_finite_gradients(self):
        logits = _logits()
        a = _actions(target=2)
        kl = ppo.kl_divergence(logits, {k: v.detach() for k, v in logits.items() if k != '_leaves'}, a)
        torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1e-6, rtol=0)
        ref = _logits(seed=1)
        kl = ppo.kl_divergence(logits, {k: v.detach() for k, v in ref.items() if k != '_leaves'}, a)
        self.assertTrue(bool((kl > 0).all()))
        _, entropy = ppo.log_probs(logits, a)
        (kl.sum() - entropy.sum()).backward()
        for v in logits['_leaves'].values():
            self.assertTrue(bool(torch.isfinite(v.grad).all()))

    def test_head_entropies_cover_only_active_heads(self):
        logits = {k: torch.zeros(1, 2, n) for k, n in ACTION_SIZES.items()}
        a = _actions(B=1, T=2, target=0)
        h = ppo.head_entropies(logits, a, torch.ones(1, 2))
        self.assertNotIn('cell', h)
        self.assertAlmostEqual(h['drive'], float(np.log(9)), places=5)

    def test_ppo_loss_clips_the_ratio(self):
        old = torch.zeros(1, 4)
        valid = torch.ones(1, 4)
        adv = torch.tensor([[1., 1., -1., -1.]])
        logp = torch.log(torch.tensor([[2., .5, 2., .5]]))
        loss, clipped = ppo.ppo_loss(logp, old, adv, valid, .2)
        # min(r A, clip(r) A): 1.2, 0.5, -2.0, -0.8
        self.assertAlmostEqual(float(loss), -(1.2 + .5 - 2. - .8) / 4, places=5)
        self.assertAlmostEqual(float(clipped), 1.)


class CriticInputTests(unittest.TestCase):
    @staticmethod
    def _state():
        rows = {}
        for team in (1, 2):
            for slot in range(7):
                rows[(team, slot)] = dict(position=(team * 100. + slot, 5., slot * 10.), yaw=.1 * slot, speed=3.,
                                          health=1000. - slot, max_health=2000., alive=True, turret_yaw=0.,
                                          gun_pitch=0., reload_left=2., clip=None, ammo={}, shell=1,
                                          spotted_by_enemy=False, damage=100. * slot, kills=0)
        return dict(vehicles=rows, time=60., capture=(10., 30.))

    def test_own_seat_first_then_allies_then_enemies_and_own_capture_first(self):
        state = self._state()
        v = ppo.privileged_vector(state, (2, 3))
        self.assertEqual(v.shape, (ppo.PRIVILEGED_SIZE,))
        F = ppo.VEHICLE_FEATURES
        self.assertEqual(v[0], 0.)                                         # own relative x
        self.assertAlmostEqual(v[6], (1000. - 3) / 2000.)                   # own health fraction
        self.assertAlmostEqual(v[F + 6], 1000. / 2000.)                     # first ally: slot 0
        self.assertAlmostEqual(v[7 * F], (100. - 203.) / 500., places=5)    # first enemy: team 1 slot 0
        np.testing.assert_allclose(v[-3:], [60 / 420, .3, .1], rtol=1e-6)
        self.assertEqual(ppo.seat_order(state['vehicles'], (1, 0))[:2], [(1, 0), (1, 1)])


class TaskTests(unittest.TestCase):
    def test_each_map_seed_is_played_from_both_sides_and_opponents_alternate(self):
        cfg = ppo.Config(games=8)
        tasks = ppo.iteration_tasks('/g', 0, cfg, 'c.pt', '/tmp/x')
        pairs = {}
        for t in tasks:
            pairs.setdefault((t['map_key'], t['seed']), []).append((t['policy_team'], t['opponent']))
        self.assertEqual(len(pairs), 4)
        for sides in pairs.values():
            self.assertEqual(sorted(s for s, _ in sides), [1, 2])
            self.assertEqual(len({o for _, o in sides}), 1)
        self.assertEqual(sorted({o for v in pairs.values() for _, o in v}), sorted(ppo.OPPONENTS))
        later = ppo.iteration_tasks('/g', 1, cfg, 'c.pt', '/tmp/x')
        self.assertFalse({(t['map_key'], t['seed']) for t in later} & set(pairs))

    def test_self_play_joins_the_opponent_rotation_once_the_pool_has_checkpoints(self):
        cfg = ppo.Config(games=12)
        tasks = ppo.iteration_tasks('/g', 0, cfg, 'c.pt', '/tmp/x', pool=['/p/iter0000.pt', '/p/iter0080.pt'])
        kinds = [t['opponent'] for t in tasks[::2]]
        self.assertEqual(kinds[:3], ['stock', 'win-seeking-pilot', '/p/iter0000.pt'])
        self.assertEqual(kinds[5], '/p/iter0080.pt')
        for a, b in zip(tasks[::2], tasks[1::2]):
            self.assertEqual((a['opponent'], {a['policy_team'], b['policy_team']}), (b['opponent'], {1, 2}))

    def test_behaviour_and_training_summaries(self):
        rows = [dict(damage_dealt=100, damage_received=50,
                     behaviour=dict(tank_steps=600, still_fraction=.5, metres_driven=600., first_contact_s=40.,
                                    keys=dict(minutes=1., presses_per_minute=20.))),
                dict(damage_dealt=0, damage_received=50,
                     behaviour=dict(tank_steps=600, still_fraction=1., metres_driven=0., first_contact_s=None,
                                    keys=dict(minutes=1., presses_per_minute=10.)))]
        b = ppo.behaviour_summary(rows)
        self.assertEqual((b['still'], b['presses_per_minute'], b['no_contact'], b['damage_ratio']), (.75, 15., 1, 1.))
        self.assertEqual(b['metres_per_tank_minute'], 300.)
        t = ppo._training_summary([dict(kl=.02, approx_kl=.01, lr=1e-5, entropy=3., head_entropy=dict(key_w=.1)),
                                   dict(kl=.04, approx_kl=.01, lr=1e-5, entropy=3., head_entropy=dict(key_w=.3))])
        self.assertAlmostEqual(t['kl_to_bc'], .03)
        self.assertAlmostEqual(t['head_entropy']['key_w'], .2)

    def test_timeout_is_scored_by_the_remaining_hp_difference(self):
        weighted = lambda own, enemy: ppo.OUTCOME_WEIGHT * ppo.timeout_outcome(own, enemy)
        self.assertAlmostEqual(weighted(.5, .5), -1.)                      # even: mildly negative
        self.assertAlmostEqual(weighted(.6, .3), 1.)                       # clear lead: +1 (cap)
        self.assertAlmostEqual(weighted(.9, .1), 1.)
        self.assertAlmostEqual(weighted(.3, .6), -3.)                      # clear deficit: as a loss
        self.assertAlmostEqual(weighted(.55, .5), -1. + 2 * .05 / .3)
        rows = {(1, 0): dict(health=500, max_health=1000, alive=True), (1, 1): dict(health=300, max_health=1000, alive=False),
                (2, 0): dict(health=1000, max_health=1000, alive=True), (2, 1): dict(health=0, max_health=1000, alive=False)}
        self.assertEqual(ppo.team_hp_fractions(rows, 1), (.25, .5))        # a dead tank counts 0

    def test_opponent_mix_cycle_matches_the_shares(self):
        cycle = ppo.mix_cycle('win-seeking-pilot:10,stock:7,self-play:3')
        self.assertEqual(len(cycle), 20)
        self.assertEqual({k: cycle.count(k) for k in set(cycle)}, {'win-seeking-pilot': 10, 'stock': 7, 'self-play': 3})
        self.assertLessEqual(max(len(r) for r in ''.join('x' if k == 'self-play' else '.' for k in cycle).split('.')), 1)
        cfg = ppo.Config(games=8, opponent_mix='win-seeking-pilot:10,stock:7,self-play:3', timeout_hp=True)
        tasks = [t for it in range(5) for t in ppo.iteration_tasks('/g', it, cfg, 'c.pt', '/tmp/x', pool=['/p/a.pt', '/p/b.pt'])]
        kinds = [('self' if t['opponent'].endswith('.pt') else t['opponent']) for t in tasks[::2]]
        self.assertEqual((kinds.count('win-seeking-pilot'), kinds.count('stock'), kinds.count('self')), (10, 7, 3))
        self.assertEqual({t['opponent'] for t in tasks if t['opponent'].endswith('.pt')}, {'/p/a.pt', '/p/b.pt'})
        self.assertTrue(all(t['timeout_hp'] for t in tasks))
        no_pool = ppo.iteration_tasks('/g', 0, cfg, 'c.pt', '/tmp/x')
        self.assertFalse(any(t['opponent'] == ppo.SELF_PLAY for t in no_pool))


@requires_game
class SmokeTests(unittest.TestCase):
    def test_rollouts_and_a_few_updates_on_a_tiny_game(self):
        from solbreaker.rl.actor import PolicyActor
        from solbreaker.rl.policy import Policy
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            init = d / 'init.pt'
            torch.save(dict(model=Policy().state_dict(), fire_threshold=None), init)
            cfg = ppo.Config(chunk=16, batch_chunks=4, epochs=1, critic_epochs=1, critic_batch=256,
                             chunk_fraction=1., duty=1.)
            paths = []
            for team, opponent in ((1, 'win-seeking-pilot'), (2, 'stock')):
                path = d / f'r{team}.npz'
                summary = ppo.rollout_task(str(GAME), 'fort', 3, str(init), str(path), team, opponent,
                                           chunk=cfg.chunk, max_steps=40)
                self.assertEqual(summary['agent_steps'], 7 * 40)
                paths.append(path)
            with np.load(paths[0]) as z:
                self.assertEqual(z['privileged'].shape, (280, ppo.PRIVILEGED_SIZE))
                self.assertEqual(len(z['h0']), 7 * 3)                       # chunks start at t = 0, 16, 32
                self.assertTrue(np.isfinite(z['logp']).all() and (z['logp'] < 0).all())
            model = ppo.load_policy(init)
            reference = ppo.load_policy(init).eval()
            critic = ppo.make_critic()
            opt = torch.optim.Adam(model.parameters(), lr=1e-4)
            copt = torch.optim.Adam(critic.parameters(), lr=1e-3)
            before = [p.detach().clone() for p in model.parameters()]
            rng = np.random.default_rng(0)
            device = torch.device('cpu')
            stats = ppo.update(model, reference, critic, opt, copt, paths, cfg, device, rng, train_policy=False)
            self.assertNotIn('kl', stats)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, model.parameters())))
            for _ in range(2):
                stats = ppo.update(model, reference, critic, opt, copt, paths, cfg, device, rng)
            self.assertEqual(stats['agent_steps'], 2 * 280)
            self.assertEqual(stats['chunks'], 2 * 7 * 3)
            for k in ('policy_loss', 'kl', 'entropy', 'approx_kl', 'critic_loss', 'lr'):
                self.assertTrue(np.isfinite(stats[k]), k)
            self.assertGreaterEqual(stats['approx_kl'], 0.)
            self.assertIn('drive', stats['head_entropy'])
            self.assertGreater(stats['kl'], 0.)
            self.assertFalse(all(torch.equal(a, b) for a, b in zip(before, model.parameters())))
            out = d / 'ppo.pt'
            ppo.save(out, model, critic, opt, copt, 1, cfg, init, [stats])
            actor = PolicyActor.load(out, greedy=False)
            self.assertIsNone(actor.fire_threshold)

    def test_a_self_play_rollout_records_only_the_learner_team(self):
        from solbreaker.rl.policy import Policy
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            init = d / 'init.pt'
            torch.save(dict(model=Policy().state_dict(), fire_threshold=None), init)
            summary = ppo.rollout_task(str(GAME), 'fort', 3, str(init), str(d / 'r.npz'), 2, str(init),
                                       chunk=16, max_steps=20, keys=True)
        self.assertEqual(summary['agent_steps'], 7 * 20)
        self.assertEqual((summary['opponent'], summary['opponent_checkpoint']), (ppo.SELF_PLAY, 'init.pt'))


if __name__ == '__main__':
    unittest.main()
