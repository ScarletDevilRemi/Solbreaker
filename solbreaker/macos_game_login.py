"""Configure the shipped 11.22 login controls to identify the private server."""
import json
from pathlib import Path
import re

from . import client_registration, dvpl
from .build_info import LEGACY_SERVER_NAME, SERVER_NAME
from .connection import atomic_write

EN = {
    'Login/NewGame/GameButton': 'CREATE LOCAL ACCOUNT',
    'Login/NewGame/LoginButton': 'SOLBREAKER LOGIN',
    'Login/LogInScreen/Header': 'SOLBREAKER LOGIN',
    'Login/LogInScreen/LoginWithWGN': 'Never enter your Wargaming password',
    'Login/LogInScreen/EmailForm/Placeholder': 'Local account email',
    'Login/LogInScreen/Password/Placeholder': 'Local server password',
    'Login/LogInScreen/NewAccount': 'CREATE LOCAL ACCOUNT',
}
RU = {
    'Login/NewGame/GameButton': 'СОЗДАТЬ ЛОКАЛЬНЫЙ АККАУНТ',
    'Login/NewGame/LoginButton': 'ВХОД В SOLBREAKER',
    'Login/LogInScreen/Header': 'ВХОД В SOLBREAKER',
    'Login/LogInScreen/LoginWithWGN': 'Не вводите пароль от Wargaming',
    'Login/LogInScreen/EmailForm/Placeholder': 'Почта локального аккаунта',
    'Login/LogInScreen/Password/Placeholder': 'Пароль локального сервера',
    'Login/LogInScreen/NewAccount': 'СОЗДАТЬ ЛОКАЛЬНЫЙ АККАУНТ',
}


def _labels(raw, labels, server_name):
    # Native locale files are flat, quoted scalar tables. Preserve unrelated
    # bytes, escaping and translations, including added map names.
    labels = {**labels, LEGACY_SERVER_NAME: server_name, SERVER_NAME: server_name}
    pattern = re.compile(r'^"(' + '|'.join(map(re.escape, labels)) + r')": [^\r\n]*', re.MULTILINE)
    found = set()

    def replace(match):
        key = match[1]
        if key in found:
            raise ValueError(f'Duplicate native login label: {key}')
        found.add(key)
        return json.dumps(key) + ': ' + json.dumps(labels[key], ensure_ascii=False)

    result = pattern.sub(replace, raw.decode('utf-8'))
    missing = labels.keys() - found
    if missing - {LEGACY_SERVER_NAME, SERVER_NAME}:
        raise ValueError('The Mac game lacks expected login labels')
    rows = [json.dumps(k) + ': ' + json.dumps(labels[k], ensure_ascii=False) for k in sorted(missing)]
    return (result.rstrip('\r\n') + '\n' + ''.join(row + '\n' for row in rows)).encode()


def install(resources: Path, source: Path, server_name: str):
    data = resources / 'Data'
    # The Mac package exposes the same stock login and account-creation events.
    # Select just those controls, preserving its stock age, country and EULA flows.
    entry = dvpl.read(source / 'Data/UI/Screens3/PreLogin/Entry.yaml.dvpl')
    if b'["ON_CLICK_BUTTON", "NEW_ACCOUNT_PRESSED", ""]' not in entry:
        raise ValueError('The native Mac login screen has no local registration event')
    registration = client_registration.resources(source)
    for relative in (client_registration.PRELOGIN, client_registration.PRELOGIN_ACTIONS, client_registration.FORM):
        path = data / relative
        if path.resolve(strict=True) != path:
            raise ValueError(f'Expected a private native login resource: {relative}')
        atomic_write(path, registration[relative])
    files = sorted((data / 'Strings').glob('*.yaml.dvpl'))
    if not files:
        raise ValueError('The native game has no login locale tables')
    for path in files:
        if path.resolve(strict=True) != path:
            raise ValueError('Expected a private native locale')
        # The project supplies English and Russian UI text. Other shipped
        # languages retain their native controls and use the English safety notice.
        labels = RU if path.name == 'ru.yaml.dvpl' else EN if path.name == 'en.yaml.dvpl' else {
            'Login/LogInScreen/LoginWithWGN': EN['Login/LogInScreen/LoginWithWGN'],
            'Login/NewGame/GameButton': EN['Login/NewGame/GameButton'],
        }
        atomic_write(path, dvpl.encode(_labels(dvpl.read(path), labels, server_name)))
