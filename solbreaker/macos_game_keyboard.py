"""Keyboard access for the local Mac game's welcome and password-login screens."""
from copy import deepcopy
from pathlib import Path

import yaml

from . import dvpl
from .connection import atomic_write

WELCOME = 'UI/Screens3/PreLogin/NewGame.yaml'
ENTRY = 'UI/Screens3/PreLogin/Entry.yaml'
FIELD = 'UI/Screens3/Common/TextField.yaml'


def _named(root, name):
    controls = [root]
    matches = []
    while controls:
        node = controls.pop()
        if node.get('name') == name:
            matches.append(node)
        controls.extend(node.get('children', ()))
    if len(matches) != 1:
        raise ValueError(f'Expected one native login control named {name}')
    return matches[0]


def install(app_resources: Path, donor_resources: Path):
    """Keep the game's editing, validation, and login events on keyboard input."""
    target = Path(app_resources).resolve(strict=True)
    source = Path(donor_resources).resolve(strict=True)
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError('The keyboard controls require a separate native Mac game copy')
    data = target/'Data'
    def read(relative):
        return yaml.safe_load(dvpl.read(source/'Data'/(relative+'.dvpl')))

    welcome, entry, template = (read(path) for path in (WELCOME, ENTRY, FIELD))
    screen, = welcome['Prototypes']
    login_button = _named(screen, 'OptionButton')['components']['UIDataParamsComponent']
    if ['ON_CLICK_BUTTON', 'LOGIN_PRESSED', ''] not in login_button['eventActions']:
        raise ValueError('Missing native welcome login action')
    screen['components']['UIShortcutEventComponent'] = {'shortcuts': 'LOGIN_PRESSED,Enter'}
    entry_screen, = entry['Prototypes']
    # The private server authenticates local accounts. The stock social sign-in
    # and password reset controls open services that cannot manage these accounts.
    for parent, child in (('Forms', 'SocialButtonsContainer'), ('OptionalButtons', 'ResetPassword')):
        group = _named(entry_screen, parent)
        group['children'].remove(_named(group, child))
    header = _named(entry_screen, 'WGHeader')
    header['bindings'] = [binding for binding in header['bindings'] if binding[0] != 'visible']
    header['visible'] = True
    patches = {WELCOME: welcome, ENTRY: entry}
    for name in ('Email', 'Password'):
        child = _named(entry_screen, name)['components']['UIChildComponent0']
        if child['prototypePath'] != '~res:/' + FIELD:
            raise ValueError(f'Unexpected native login field prototype for {name}')
        path = f'UI/Screens3/PreLogin/Solbreaker{name}Field.yaml'
        child['prototypePath'] = '~res:/' + path
        field_package = deepcopy(template)
        prototype, = field_package['Prototypes']
        field = _named(prototype, 'UITextField')
        if field.get('class') != 'UITextField' or field.get('returnPressedEvent') != 'KEYBOARD_RETURN':
            raise ValueError('Missing native text-field Return action')
        field['startEditPolicy'] = 'WhenFocused'
        field['stopEditPolicy'] = 'WhenFocusLost'
        field['components']['Focus']['requestFocus'] = name == 'Email'
        patches[path] = field_package
    for relative, package in patches.items():
        path = data / (relative + '.dvpl')
        if path.resolve() != path:
            raise ValueError(f'Expected a private native login resource: {relative}')
        atomic_write(path, dvpl.encode(yaml.safe_dump(package, sort_keys=False, allow_unicode=True).encode()))
