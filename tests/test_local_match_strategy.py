from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker.bot_ai import BotDirector
from solbreaker.bot_match_strategy import MatchStrategy
from solbreaker.bot_training_cli import serve_policies
from solbreaker.cli import main


ENV = 'SOLBREAKER_BOT_MATCH_STRATEGY'


def director(mode='encounter', *, arena_local=True, director_local=True):
    arena = SimpleNamespace(training_bots={}, vehicles={}, battle_mode=mode,
                            use_local_bot_policy=arena_local)
    return BotDirector(arena, use_local_policy=director_local)


class LocalMatchStrategyTests(unittest.TestCase):
    def test_stock_and_evaluation_do_not_inherit_optional_strategy(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(director().match_strategy)
            with serve_policies(match_strategy=MatchStrategy.FOCUS):
                active = director()
                self.assertEqual(active.match_strategy.variants, {1: MatchStrategy.FOCUS, 2: MatchStrategy.FOCUS})
                self.assertEqual(set(active.team_focus), {1, 2})
                self.assertIsNone(director('elimination').match_strategy)
                self.assertIsNone(director(arena_local=False).match_strategy)
                self.assertIsNone(director(director_local=False).match_strategy)
            self.assertNotIn(ENV, os.environ)

    def test_inherited_strategy_validated_before_start_and_restored_after_error(self):
        with patch.dict(os.environ, {ENV: 'unknown-variant'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'Unknown bot match strategy'), serve_policies():
                self.fail('Invalid startup configuration was accepted')
            with self.assertRaises(InterruptedError), serve_policies(match_strategy=MatchStrategy.PRESSURE):
                self.assertEqual(director().match_strategy.variants, {1: MatchStrategy.PRESSURE, 2: MatchStrategy.PRESSURE})
                raise InterruptedError
            self.assertEqual(os.environ[ENV], 'unknown-variant')
            os.environ[ENV] = MatchStrategy.VARIANT
            with serve_policies():
                self.assertEqual(director().match_strategy.variants, {1: MatchStrategy.VARIANT, 2: MatchStrategy.VARIANT})

    def test_both_commands_start_with_explicit_strategy_and_leave_environment_intact(self):
        for command, target in [('serve', 'solbreaker.server.serve_cli'),
                                ('multiplayer-check', 'solbreaker.multiplayer_check.run')]:
            seen = []

            async def observe(*args, **kwargs):
                seen.append(director().match_strategy.variants)
                return {}

            with self.subTest(command=command), patch.dict(os.environ, {}, clear=True), patch(target, observe), \
                    patch('logging.basicConfig'), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                main([command, '--bot-match-strategy', MatchStrategy.PRESSURE])
                self.assertEqual(seen, [{1: MatchStrategy.PRESSURE, 2: MatchStrategy.PRESSURE}])
                self.assertNotIn(ENV, os.environ)
                with self.assertRaises(SystemExit) as error:
                    main([command, '--bot-match-strategy', 'missing'])
                self.assertEqual(error.exception.code, 2)
