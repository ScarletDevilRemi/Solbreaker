from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from solbreaker.bot_ai import BotDirector, TrainingBot
from solbreaker.bot_contacts import ContactChoices
from solbreaker.bot_target_policy import POSITION_AGE, SIGNAL_AGE


class ContactChoiceTests(unittest.TestCase):
    def setUp(self):
        def tank(entity, team):
            return SimpleNamespace(entity_id=entity, team=team, alive=True,
                                   pose=SimpleNamespace(position=(float(entity), 3., -float(entity))))
        self.owner, self.friend = tank(1, 1), tank(2, 1)
        self.a, self.b = tank(3, 2), tank(4, 2)
        self.arena = SimpleNamespace(
            vehicles={v.entity_id: v for v in (self.owner, self.friend, self.a, self.b)},
            training_bots={i: TrainingBot(i) for i in (1, 2, 3)})
        self.ai = self.arena.training_bots[1]
        self.policy = Mock()
        self.policy.choose.return_value = 4
        self.choices = ContactChoices(self.policy, teams=(1,))
        self.candidates = [(v.entity_id, v.pose.position) for v in (self.a, self.b)]
        self.ai.visible.update([3, 4])
        self.sight(10.)

    def sight(self, t):
        self.ai.known = {k: (p, t) for k, p in self.candidates}

    def observe(self, t):
        for vehicle in (self.a, self.b):
            self.choices.observe(self.arena, vehicle, t)

    def choose(self, t, stock=3):
        return self.choices.select(self.arena, self.owner, self.ai, self.candidates, stock, t)

    def test_current_visible_cue_is_private_to_each_observer(self):
        self.observe(10.)
        self.assertEqual(self.choices.recent, {1: {3: 10., 4: 10.}})
        self.assertEqual(self.choose(10.5), 4)
        self.policy.choose.assert_called_once_with((1., -1.), {3: (3., -3.), 4: (4., -4.)},
                                                   allies=[(2., -2.)], experimental=True)
        self.assertEqual(self.choices.stats, {'choices': 1, 'changes': 1})
        self.friend.alive = False
        self.policy.choose.return_value = None
        self.assertEqual(self.choose(10.5), 3)
        self.assertEqual(self.policy.choose.call_args.kwargs['allies'], [])
        self.policy.choose.return_value = 99
        self.assertEqual(self.choose(10.5), 3)

    def test_future_stale_and_hidden_signals_never_enter_memory(self):
        self.observe(10.-.01)
        self.observe(10.+POSITION_AGE+.01)
        self.assertEqual(self.choices.recent, {})
        self.ai.visible = {3}
        self.observe(10.5)
        self.assertEqual(self.choices.recent, {1: {3: 10.5}})
        self.ai.visible.add(4)
        self.sight(11.)
        self.assertEqual(self.choose(11.), 3)
        self.policy.choose.assert_not_called()

    def test_stock_outside_subset_or_expired_is_never_overridden(self):
        self.observe(10.)
        self.assertEqual(self.choose(10., stock=99), 99)
        self.assertEqual(self.choose(9.9), 3)
        self.assertEqual(self.choose(10.+POSITION_AGE+.01), 3)
        self.sight(10.+SIGNAL_AGE+.01)
        self.assertEqual(self.choose(10.+SIGNAL_AGE+.01), 3)
        self.policy.choose.assert_not_called()

    def test_loss_and_reentry_require_another_signal(self):
        self.observe(10.)
        self.choices.clear_unseen(self.owner.entity_id, {3})
        self.sight(10.1)
        self.assertEqual(self.choose(10.1), 3)
        self.policy.choose.assert_not_called()
        self.choices.observe(self.arena, self.b, 10.1)
        self.assertEqual(self.choose(10.1), 4)
        self.b.alive = False
        self.assertEqual(self.choose(10.1), 3)

    def test_default_director_and_explicit_simulation_reference(self):
        with patch.dict('os.environ', {}, clear=True):
            director = BotDirector(self.arena)
            self.assertIsNone(director.contact_choices)
            self.assertEqual(director.target_policy_stats, {})
            director.observe_shot(self.a, 10.)
            director.set_target_policy(self.policy, teams=(1,))
            self.assertIsNotNone(director.contact_choices)
            director.set_target_policy(None)
            self.assertIsNone(director.contact_choices)
            self.assertEqual(director.target_policy_stats, {})
        with patch.dict('os.environ', {'SOLBREAKER_TARGET_POLICY': '/does-not-exist'}):
            self.assertIsNone(BotDirector(self.arena, use_local_policy=False).contact_choices)
