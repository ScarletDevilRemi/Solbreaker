"""Build a separately signed, sandboxed local game from its owner's Mac app."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import tempfile
import uuid
from xml.parsers.expat import ExpatError

import yaml

from . import dvpl
from .bootstrap import initial_regions
from .build_info import MACOS_PINS
from .client_lock import client_configuration_access
from .connection import (REGIONS, atomic_write, read_connection_profile, regions_config,
                         validate_connection_profile)
from .resource_copy import activate_no_replace
from .resource_source import inspect_server_game
from .setup_progress import report

APP = 'Solbreaker Local Game.app'
RUNTIME = 'macos-native'
CONTENT_VERSION = 6
EXECUTABLE = 'World of Tanks Blitz'
PROFILE = 'SolbreakerConnection.json'
REPLAY_TYPE = 'com.wotblitz.wotbreplay'
CONNECTION_FILES = (*REGIONS, 'server_config_urls.yaml.dvpl', 'loginapp_wot.pubkey.dvpl')
ENTITLEMENTS = {'com.apple.security.' + key: True
                for key in ('app-sandbox', 'network.client', 'network.server', 'files.user-selected.read-only')}
ID_PREFIX = 'org.solbreaker.localgame.'


def _run(args):
    process = subprocess.run(args, capture_output=True, text=True)
    if process.returncode:
        raise ValueError(f'{Path(args[0]).name}: {process.stderr.strip() or process.returncode}')
    return process.stdout


def _encoded(profile):
    return (json.dumps(profile, sort_keys=True, ensure_ascii=True) + '\n').encode()


def _identity(installation, profile, original_name=None):
    if original_name is not None:
        profile = {k: v for k, v in profile.items() if k != 'server_name'}
        if original_name:
            profile['server_name'] = original_name
    digest = hashlib.sha256(_encoded(profile)).hexdigest()
    return f'{ID_PREFIX}i{installation}.p{digest[:24]}'


def _same_connection(first, second):
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    # A server rename does not change routing, trust or the native region.
    return {k: v for k, v in first.items() if k != 'server_name'} == {
        k: v for k, v in second.items() if k != 'server_name'}


def _private_path(root, relative):
    path = root / relative
    if path.resolve(strict=True) != path:
        raise ValueError(f'Expected a private game path: {relative}')
    return path


def _read_state(lab):
    manifest = json.loads(_private_path(lab, 'manifest.json').read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError('Invalid native game manifest')
    installation = manifest.get('installation_id')
    if (manifest.get('runtime') != RUNTIME or not isinstance(installation, str)
            or not re.fullmatch('[0-9a-f]{32}', installation)
            or not isinstance(manifest.get('version'), str)
            or manifest['version'] not in MACOS_PINS
            or manifest.get('exe_sha256') != MACOS_PINS[manifest['version']]):
        raise ValueError('Select a prepared native macOS game client folder')
    app = _private_path(lab, APP)
    profile = read_connection_profile(_private_path(app, 'Contents/Resources/' + PROFILE))
    with _private_path(app, 'Contents/Info.plist').open('rb') as stream:
        info = plistlib.load(stream)
    if (not isinstance(info, dict) or not isinstance(profile, dict)
            or profile.get('game_version') != manifest['version']
            or profile.get('exe_sha256') != manifest['exe_sha256']
            or info.get('CFBundleIdentifier') != _identity(installation, profile, info.get('SolbreakerIdentityName'))
            or info.get('CFBundleExecutable') != EXECUTABLE
            or not _private_path(app, 'Contents/MacOS/' + EXECUTABLE).is_file()):
        raise ValueError('The native game copy does not match its prepared installation')
    return manifest, profile, info


def is_prepared(lab, connection=None):
    """Cheap status for the launcher. Expensive seal checks run during preparation."""
    if not lab:
        return False
    try:
        _, current, info = _read_state(Path(lab).expanduser().resolve(strict=True))
        return connection is None or (info.get('SolbreakerContentVersion') == CONTENT_VERSION
                                      and _same_connection(current, read_connection_profile(connection)))
    except (OSError, ValueError, TypeError, KeyError, ExpatError, plistlib.InvalidFileException):
        return False


def _resource_hashes(app):
    data = _private_path(app, 'Contents/Resources/Data')
    return {name: hashlib.sha256(_private_path(data, name).read_bytes()).hexdigest()
            for name in CONNECTION_FILES}


def _verify_launch(app, identity):
    # Apple verifies the signed Info.plist and code quickly. The protected hashes
    # cover each resource which selects the authentication server or its key.
    _run(['/usr/bin/codesign', '--verify', '--ignore-resources', '--all-architectures',
          f'-R=identifier "{identity}"', app])
    with _private_path(app, 'Contents/Info.plist').open('rb') as stream:
        info = plistlib.load(stream)
    if 'SolbreakerResourceHashes' not in info:
        # First locally prepared copies predate the short connection-only check.
        _run(['/usr/bin/codesign', '--verify', '--strict', '--all-architectures', app])
    elif info['SolbreakerResourceHashes'] != _resource_hashes(app):
        raise ValueError('The prepared native game connection resources have changed')


def _install_resources(resources, donor_resources, server_name, version):
    from . import macos_game_keyboard, macos_game_login, macos_game_map
    macos_game_map.install(resources, donor_resources, version=version)
    macos_game_login.install(resources, donor_resources, server_name, version=version)
    macos_game_keyboard.install(resources, donor_resources)
    menu = Path(__file__).with_name('assets') / 'macos-main-menu.nib'
    atomic_write(_private_path(resources, 'Base.lproj/MainMenu.nib'), menu.read_bytes())


def _seal(app, donor_resources, installation, profile, data, original_name, entitlements_path):
    resources = _private_path(app, 'Contents/Resources')
    locales = regions_config(initial_regions(resources, data.advertise_http), data)
    raw = dvpl.encode(yaml.safe_dump(locales, sort_keys=False, allow_unicode=True).encode())
    for name in REGIONS:
        atomic_write(_private_path(resources, 'Data/' + name), raw)
    urls = dict(Location1=data.advertise_http + '/conf', Location2=data.advertise_http + '/conf')
    atomic_write(_private_path(resources, 'Data/server_config_urls.yaml.dvpl'),
                 dvpl.encode(yaml.safe_dump(urls).encode()))
    atomic_write(_private_path(resources, 'Data/loginapp_wot.pubkey.dvpl'),
                 dvpl.encode(profile['login_public_key'].encode('ascii')))
    atomic_write(resources / PROFILE, _encoded(profile))

    from .build_info import SERVER_NAME
    _install_resources(resources, donor_resources, profile.get('server_name', SERVER_NAME), profile['game_version'])
    path = _private_path(app, 'Contents/Info.plist')
    with path.open('rb') as stream:
        info = plistlib.load(stream)
    identity = _identity(installation, profile, original_name)
    info.update(CFBundleIdentifier=identity, CFBundleName='Solbreaker Local Game',
                CFBundleDisplayName='Solbreaker Local Game', SolbreakerResourceHashes=_resource_hashes(app),
                SolbreakerContentVersion=CONTENT_VERSION, SolbreakerIdentityName=original_name)
    info.pop('CFBundleURLTypes', None)
    # LaunchServices delivers the selected replay to the private game's openFiles:
    # delegate. The installed publisher app remains the owner of the file type.
    info['UTImportedTypeDeclarations'] = [declaration
        for declaration in info.pop('UTExportedTypeDeclarations', [])
        if declaration.get('UTTypeIdentifier') == REPLAY_TYPE]
    info['CFBundleDocumentTypes'] = [dict(CFBundleTypeName='WoT Blitz Replay', CFBundleTypeRole='Viewer',
        LSHandlerRank='Alternate', LSItemContentTypes=[REPLAY_TYPE])]
    atomic_write(path, plistlib.dumps(info))
    entitlements_path.write_bytes(plistlib.dumps(ENTITLEMENTS))
    _run(['/usr/bin/codesign', '--force', '--sign', '-', '--identifier', identity,
          '--entitlements', entitlements_path, app])
    _run(['/usr/bin/codesign', '--verify', '--strict', '--all-architectures', app])


def _source(selection):
    facts = inspect_server_game(selection)
    if facts['version'] not in MACOS_PINS:
        raise ValueError('Select the World of Tanks Blitz 11.21.220 or 11.22.189 Mac app')
    return Path(facts['game']).parent.parent, {'version': facts['version'], 'exe_sha256': facts['exe_sha256']}


def _build(source, pin, destination, installation, profile, *, original_name=''):
    network, _, certificate, _ = validate_connection_profile(profile, dict(pin, http_port=18080, login_port=20016))
    if certificate:
        raise ValueError('The native client requires HTTPS signed by an already trusted CA, or a local HTTP profile')
    report('Copying the game with copy-on-write where supported…')
    _run(['/bin/cp', '-cR', source, destination])
    # Validate the snapshot which will actually be used, including Apple's
    # original resource seal, in case a store update raced the copy.
    report('Verifying the original Mac game…')
    _run(['/usr/bin/codesign', '--verify', '--strict', '--all-architectures',
          '-R=anchor apple generic and identifier "net.wargaming.wotblitz.macos"', destination])
    with _private_path(destination, 'Contents/MacOS/' + EXECUTABLE).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != pin['exe_sha256']:
            raise ValueError('The original game changed during preparation. Retry with the supported build.')
    copied_version = dvpl.read(_private_path(destination, 'Contents/Resources/Data/version.txt.dvpl')).decode().strip()
    if copied_version != pin['version']:
        raise ValueError('The original game resources changed during preparation.')
    report('Configuring and signing the separate Mac game…')
    _seal(destination, source / 'Contents/Resources', installation, profile, network,
          original_name, destination.parent / 'local-entitlements.plist')


def _replace_bundle(staged, current):
    """Swap the complete, verified bundle in one filesystem operation."""
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(os.fsencode(staged), os.fsencode(current), 2):  # RENAME_SWAP
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(current))


def _seed_app_language(identity):
    # Setting this app's preference before its first launch also covers Finder.
    # macOS migrates the preference when it creates the app's sandbox.
    try:
        prefs = plistlib.loads(_run(['/usr/bin/defaults', 'export', identity, '-']).encode())
        if not isinstance(prefs, dict):
            return False
        if 'AppleLanguages' not in prefs:
            _run(['/usr/bin/defaults', 'write', identity, 'AppleLanguages', '-array', 'en'])
    except (OSError, ValueError, plistlib.InvalidFileException, ExpatError):
        return False
    return True


def _configure_locked(lab, profile, *, upgrade=False):
    manifest, current, info = _read_state(lab)
    validate_connection_profile(profile, dict(manifest, http_port=18080, login_port=20016))
    if current == profile and (not upgrade or info.get('SolbreakerContentVersion') == CONTENT_VERSION):
        return False, info['CFBundleIdentifier']
    installation = manifest['installation_id']
    original_name = (info.get('SolbreakerIdentityName', current.get('server_name', ''))
                     if _same_connection(profile, current) else '')
    if _run(['/usr/bin/lsappinfo', 'find', 'bundleid=' + info['CFBundleIdentifier']]).strip():
        raise ValueError('Quit this native game before changing its connection')
    source, pin = _source(manifest['game'])
    with tempfile.TemporaryDirectory(prefix='.solbreaker-client-', dir=lab) as temporary:
        staged = Path(temporary) / APP
        _build(source, pin, staged, installation, profile, original_name=original_name)
        _replace_bundle(staged, lab / APP)
    return True, _identity(installation, profile, original_name)


def prepare(game, destination, profile_path):
    profile = read_connection_profile(profile_path)
    source, pin = _source(game)
    destination = Path(destination).expanduser()
    if destination.is_symlink():
        raise ValueError('Choose a private client directory')
    lab = destination.resolve()
    if source == lab or source in lab.parents or lab in source.parents:
        raise ValueError('The native game copy must be outside the original app')
    if lab.exists():
        if not is_prepared(lab):
            raise ValueError('Choose an absent client folder or an existing prepared native client')
        with client_configuration_access(lab):
            manifest, _, _ = _read_state(lab)
            if pin['version'] != manifest['version']:
                raise ValueError('Choose a separate client folder for this Mac build')
            _, identity = _configure_locked(lab, profile, upgrade=True)
            _seed_app_language(identity)
    else:
        lab.parent.mkdir(parents=True, exist_ok=True)
        installation = uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix='.solbreaker-client-', dir=lab.parent) as temporary:
            stage = Path(temporary) / 'installation'
            stage.mkdir(mode=0o700)
            (stage / 'private').mkdir(mode=0o700)
            _build(source, pin, stage / APP, installation, profile)
            (stage / 'local-entitlements.plist').unlink()
            manifest = dict(pin, runtime=RUNTIME, client_only=True, installation_id=installation,
                            game=str(source / 'Contents/Resources'), client=str(lab / APP))
            atomic_write(stage / 'manifest.json', _encoded(manifest))
            activate_no_replace(stage, lab)
        _seed_app_language(_identity(installation, profile, ''))
    return dict(client=str(lab), application=str(lab / APP), runtime=RUNTIME)


def _requested_profile(path, url):
    if path is not None:
        return read_connection_profile(path)
    if url:
        from .management_tasks import fetch_profile
        return json.loads(fetch_profile(url))
    return None


def prepare_registration(lab):
    lab = Path(lab).expanduser().resolve(strict=True)
    if not is_prepared(lab):
        raise ValueError('Select a prepared native macOS game client folder')
    with client_configuration_access(lab):
        _, current, _ = _read_state(lab)
        changed, identity = _configure_locked(lab, current, upgrade=True)
        _seed_app_language(identity)
    return dict(client=str(lab), runtime=RUNTIME, content_version=CONTENT_VERSION, restart_required=changed)


def connect(lab, *, profile=None, url=None):
    lab = Path(lab).expanduser().resolve(strict=True)
    if not is_prepared(lab):
        raise ValueError('Select a prepared native macOS game client folder')
    selected = _requested_profile(profile, url)
    if selected is None:
        raise ValueError('Select a connection profile')
    with client_configuration_access(lab):
        changed, identity = _configure_locked(lab, selected)
        _seed_app_language(identity)
    return dict(server_id=selected['server_id'], restart_required=changed)


def launch(lab, *, profile=None, url=None, replay=None, refresh_lan=False, windowed=False):
    lab = Path(lab).expanduser().resolve(strict=True)
    if not is_prepared(lab):
        raise ValueError('Select a prepared native macOS game client folder')
    with client_configuration_access(lab):
        selected = _requested_profile(profile, url)
        manifest, current, _ = _read_state(lab)
        if selected is not None and refresh_lan and replay is None:
            from .management_tasks import refresh_lan_profile
            network_settings = dict(manifest, server_id=current['server_id'], http_port=18080, login_port=20016)
            selected = refresh_lan_profile(lab, network_settings, selected, current=current)
        _, identity = _configure_locked(lab, current if selected is None else selected, upgrade=True)
        _verify_launch(lab / APP, identity)
        args = ['/usr/bin/open', '-W', '-a', str(lab / APP)]
        if replay is not None:
            replay = Path(replay).expanduser().resolve(strict=True)
            if not replay.is_file() or replay.suffix.lower() != '.wotbreplay':
                raise ValueError('Select a .wotbreplay file')
            args.append(str(replay))
        if windowed:
            from .macos_window import configure_windowed
            if _run(['/usr/bin/lsappinfo', 'find', 'bundleid=' + identity]).strip():
                raise ValueError('Quit this private game before launching it in a window')
            configure_windowed(_project_directory(identity))
        if not _seed_app_language(identity):
            # Finder uses the app preference. If macOS restricts preference
            # access, this launcher can still supply a process-only default.
            args.extend(['--args', '-AppleLanguages', '(en)'])
        _run(args)
        return 0


def replay_directory(lab):
    """Locate recordings in the active game copy's App Sandbox container."""
    _, _, info = _read_state(Path(lab).expanduser().resolve(strict=True))
    return _project_directory(info['CFBundleIdentifier']) / 'replays'


def _project_directory(identity):
    container = Path.home() / 'Library/Containers' / identity / 'Data'
    return container / 'Library/Application Support' / identity / 'DAVAProject'
