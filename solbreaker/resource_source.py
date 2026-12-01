"""Validate the resource build used by this headless server."""
import hashlib
from pathlib import Path
import plistlib
import re
import stat
from xml.etree import ElementTree as ET
from xml.parsers.expat import ExpatError

from .build_info import BUILD_ID, BUILD_SHA256, MACOS_BUNDLE_VERSIONS, MACOS_PINS, STEAM_DEPOT, VERSION

_VEHICLES = Path('Data/XML/item_defs/vehicles')
_NAME = re.compile(r'[A-Za-z0-9_-]+')


class VehicleCatalogError(ValueError):
    def __init__(self, path, *, unreadable=False):
        message = ('Не удалось прочитать каталог техники. Файл ' if unreadable
                   else 'В выбранной сборке отсутствует файл каталога техники ')
        super().__init__(message + path.as_posix())


def validate_vehicle_catalog(game):
    """Check every listed vehicle definition before copying or starting a server."""
    from lz4.block import LZ4BlockError
    from . import dvpl

    def listing(path):
        try:
            entries = ET.fromstring(dvpl.read(game / path))
        except FileNotFoundError as error:
            raise VehicleCatalogError(path) from error
        except (OSError, ValueError, ET.ParseError, LZ4BlockError) as error:
            raise VehicleCatalogError(path, unreadable=True) from error
        if not len(entries) or any(not _NAME.fullmatch(entry.tag) for entry in entries):
            raise VehicleCatalogError(path, unreadable=True)
        return entries

    for nation in listing(_VEHICLES / 'common/nations.xml.dvpl'):
        country = _VEHICLES / nation.tag
        for vehicle in listing(country / 'list.xml.dvpl'):
            path = country / (vehicle.tag + '.xml.dvpl')
            try:
                info = (game / path).stat()
            except FileNotFoundError as error:
                raise VehicleCatalogError(path) from error
            except OSError as error:
                raise VehicleCatalogError(path, unreadable=True) from error
            if not stat.S_ISREG(info.st_mode) or info.st_size < dvpl.FOOTER.size:
                raise VehicleCatalogError(path, unreadable=True)


def require_depot_folder(game):
    """Give a useful diagnostic for a game app selected in place of the Steam depot."""
    if (game / 'wotblitz.exe').is_file():
        return
    bundle = next((path for path in (game, *game.parents) if path.suffix.lower() == '.app'), None)
    description = 'The selected folder'
    if bundle is not None:
        description = 'The selected macOS app'
        try:
            with (bundle / 'Contents/Info.plist').open('rb') as stream:
                info = plistlib.loads(stream.read(1 << 20))
            build = info.get('CFBundleVersion') if isinstance(info, dict) else None
            if isinstance(build, str) and re.fullmatch(r'[0-9.]{1,40}', build):
                description += f' (build {build})'
        except (OSError, ValueError, ExpatError, plistlib.InvalidFileException):
            pass
    raise ValueError(f'{description} does not contain wotblitz.exe. '
                     f'Select the Steam depot {STEAM_DEPOT} folder for Blitz build {BUILD_ID}.')


def inspect_game(game):
    from . import dvpl

    game = Path(game).expanduser().resolve(strict=True)
    require_depot_folder(game)
    with (game / 'wotblitz.exe').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    version = dvpl.read(game / 'Data/version.txt.dvpl').decode().strip()
    if digest != BUILD_SHA256 or version != VERSION:
        raise ValueError('Solbreaker requires compatible resource build 11.21.0.1235_7376187')
    validate_vehicle_catalog(game)
    return dict(game=str(game), version=version, exe_sha256=digest)


def resolve_resource_root(selection):
    """Return the Data tree's parent for a Windows depot or the supported Mac app."""
    return resource_location(selection)[0]


def resource_location(selection):
    """Resolve a depot or app and return its short Mac bundle version, if present."""
    path = Path(selection).expanduser()
    if (path / 'wotblitz.exe').is_file():
        return path, None
    bundle = path.parent.parent if path.parts[-2:] == ('Contents', 'Resources') else path
    contents = bundle / 'Contents'
    if bundle.suffix.lower() == '.app' and (contents / 'Info.plist').is_file():
        with (contents / 'Info.plist').open('rb') as stream:
            try:
                info = plistlib.loads(stream.read(1 << 20))
            except (ValueError, ExpatError, plistlib.InvalidFileException) as error:
                raise ValueError('Cannot read the game bundle Info.plist') from error
        if (isinstance(info, dict) and info.get('CFBundleIdentifier') == 'net.wargaming.wotblitz.macos'
                and isinstance(info.get('CFBundleVersion'), str)
                and info.get('CFBundleVersion') in MACOS_BUNDLE_VERSIONS
                and info.get('CFBundleExecutable') == 'World of Tanks Blitz'):
            return contents / 'Resources', info['CFBundleVersion']
        raise ValueError('Select the World of Tanks Blitz 11.21.220 or 11.22.189 macOS app or the compatible Steam depot.')
    raise ValueError(f'Select the World of Tanks Blitz 11.21.220 or 11.22.189 macOS app or Steam depot {STEAM_DEPOT}.')


def inspect_server_game(selection):
    from . import dvpl

    game, bundle_version = resource_location(Path(selection).expanduser().resolve(strict=True))
    if bundle_version is None:
        return inspect_game(game)
    executable = game.parent / 'MacOS/World of Tanks Blitz'
    with executable.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    version = dvpl.read(game / 'Data/version.txt.dvpl').decode().strip()
    if MACOS_PINS.get(version) != digest or bundle_version != version.partition('_')[0]:
        raise ValueError('The macOS game executable or resources differ from the pinned Mac builds.')
    validate_vehicle_catalog(game)
    return dict(game=str(game), version=version, exe_sha256=digest)


def validate_snapshot(manifest):
    facts = inspect_server_game(manifest['game'])
    if (manifest['version'], manifest['exe_sha256']) != (facts['version'], facts['exe_sha256']):
        raise ValueError('Server resource build differs from its manifest')


def is_prepared_copy(manifest):
    return (manifest.get('resource_policy') == 'copy'
            and manifest.get('version') == VERSION and manifest.get('exe_sha256') == BUILD_SHA256
            and bool(manifest.get('client_exe_sha256')))


def copied_game(lab, manifest, *, digest=None):
    """Verify the prepared copy before using it without the original game."""
    from . import dvpl
    from .resource_copy import resource_tree_facts

    if not is_prepared_copy(manifest):
        raise ValueError('Expected a full prepared copy of the compatible game')
    game = lab / 'client'
    executable = game / 'wotblitz.exe'
    resource_tree_facts(game)
    if digest is None:
        with executable.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (executable.stat().st_nlink != 1 or digest == BUILD_SHA256
            or digest != manifest['client_exe_sha256']
            or dvpl.read(game / 'Data/version.txt.dvpl').decode().strip() != VERSION):
        raise ValueError('Клиент отличается от подготовленной копии')
    validate_vehicle_catalog(game)
    if not (game / 'Data/maps.yaml.dvpl').is_file():
        raise ValueError('The prepared client is missing its map catalog')
    return game
