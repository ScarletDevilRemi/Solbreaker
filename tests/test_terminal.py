"""The terminal interface uses the same neutral compatibility caption as the GUI."""
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec('textual'), 'Install the TUI profile')
class TerminalTests(unittest.IsolatedAsyncioTestCase):
    async def test_compatible_build_is_visible_and_paths_use_neutral_labels(self):
        from textual.widgets import Label
        from solbreaker import __version__
        from solbreaker.build_info import COMPATIBILITY
        from solbreaker.management import Settings
        from solbreaker.terminal import Terminal
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root/'manager.json'
            Settings(state=str(root/'data'), client=str(root/'client')).save(config)
            app = Terminal(config)
            async with app.run_test(size=(120, 40)):
                self.assertEqual(app.title, f'Solbreaker {__version__}')
                self.assertEqual(app.sub_title, 'macOS 11.22 · Windows 11.21' if sys.platform == 'darwin' else COMPATIBILITY)
                if sys.platform == 'darwin':
                    self.assertTrue(list(app.query('#client-tab')))
                    self.assertTrue(app.query_one('#play').disabled)
                    self.assertTrue(list(app.query('#prepare-server')))
                labels = [str(widget.content) for widget in app.query(Label)]
                self.assertIn('Compatible game folder', labels)
                self.assertIn('Bot capture route model', labels)
                route = str(root/'capture routes.json')
                app.query_one('#field-capture_route_policy').value = route
                app.save_settings()
                self.assertEqual(Settings.load(config).capture_route_policy, route)
                self.assertFalse(any('а' <= char.lower() <= 'я' for text in labels for char in text))
                if sys.platform == 'darwin':
                    self.assertEqual(str(app.query_one('#play').label), 'Open garage')
                    self.assertTrue(any('live battles currently unavailable' in text for text in labels))
            app = Terminal(config, language='ru')
            async with app.run_test(size=(120, 40)):
                labels = [str(widget.content) for widget in app.query(Label)]
                self.assertIn('Папка совместимой сборки', labels)
                if sys.platform == 'darwin':
                    self.assertEqual(str(app.query_one('#play').label), 'Открыть ангар')
