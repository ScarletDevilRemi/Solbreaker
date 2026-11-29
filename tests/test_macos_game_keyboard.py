from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import yaml

from solbreaker import dvpl, macos_game_keyboard as keyboard


class LoginKeyboardTests(TestCase):
    def test_only_login_fields_request_keyboard_editing(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp).resolve()
            donor, stage = parent/'original', parent/'private'
            children = [
                {'name': name, 'components': {'UIChildComponent0': {
                    'prototypePath': '~res:/' + keyboard.FIELD,
                    'eventActions': [['TEXT_CHANGED', event, '_event']]}}}
                for name, event in (('Email', 'MAIL_CHANGED'), ('Password', 'PASSWORD_CHANGED'))]
            documents = {
                keyboard.WELCOME: {'name': 'NewGameScreen', 'components': {
                    'UIVirtualActionEventComponent0': {'virtualKeyAction': 'Escape'}},
                    'children': [{'name': 'OptionButton', 'components': {'UIDataParamsComponent': {
                        'eventActions': [['ON_CLICK_BUTTON', 'LOGIN_PRESSED', '']]}}}]},
                keyboard.ENTRY: {'name': 'EntryScreen', 'components': {
                    'UIShortcutEventComponent': {'shortcuts': 'ENTER_SHORTCUT,Enter'}}, 'children': [
                        {'name': 'Forms', 'children': [
                            {'name': 'SocialButtonsContainer'},
                            {'name': 'WGHeader', 'bindings': [['visible', 'preLoginData.socialNetworks.Empty()']]},
                            {'name': 'OptionalButtons', 'children': [
                                {'name': 'ResetPassword'}, {'name': 'NewAccount'}]}, *children]}]},
                keyboard.FIELD: {'name': 'TextField', 'children': [{'name': 'UITextField',
                    'class': 'UITextField', 'returnPressedEvent': 'KEYBOARD_RETURN',
                    'components': {'Focus': {'focusWithAnimation': True}}}]},
            }
            for root in (donor, stage):
                for relative, control in documents.items():
                    path = root/'Data'/(relative+'.dvpl')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(dvpl.encode(yaml.safe_dump({'Prototypes': [control]}).encode()))
            original = {p: p.read_bytes() for p in donor.rglob('*.dvpl')}
            keyboard.install(stage, donor)

            def prototype(path):
                return yaml.safe_load(dvpl.read(stage/'Data'/(path+'.dvpl')))['Prototypes'][0]

            components = prototype(keyboard.WELCOME)['components']
            self.assertEqual(components['UIShortcutEventComponent']['shortcuts'], 'LOGIN_PRESSED,Enter')
            self.assertEqual(components['UIVirtualActionEventComponent0']['virtualKeyAction'], 'Escape')
            self.assertEqual(prototype(keyboard.FIELD), documents[keyboard.FIELD])
            entry = prototype(keyboard.ENTRY)
            self.assertEqual(entry['components'], documents[keyboard.ENTRY]['components'])
            forms = keyboard._named(entry, 'Forms')
            self.assertNotIn('SocialButtonsContainer', [control['name'] for control in forms['children']])
            self.assertEqual(keyboard._named(entry, 'OptionalButtons')['children'], [{'name': 'NewAccount'}])
            self.assertEqual(keyboard._named(entry, 'WGHeader'), {'name': 'WGHeader', 'visible': True, 'bindings': []})
            for old in children:
                node = keyboard._named(entry, old['name'])
                child = node['components']['UIChildComponent0']
                self.assertEqual(child['eventActions'], old['components']['UIChildComponent0']['eventActions'])
                field = prototype(child['prototypePath'].removeprefix('~res:/'))['children'][0]
                self.assertEqual(field['components']['Focus']['requestFocus'], node['name'] == 'Email')
                self.assertEqual(field['startEditPolicy'], 'WhenFocused')
                self.assertEqual(field['returnPressedEvent'], 'KEYBOARD_RETURN')
            self.assertEqual(original, {p: p.read_bytes() for p in donor.rglob('*.dvpl')})
