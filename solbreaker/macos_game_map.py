"""Install the Proving Ground in a staged native Mac game before code signing."""
import hashlib
import json
from pathlib import Path

from . import dvpl
from .build_info import MACOS_11_21_VERSION, MACOS_VERSION
from .client_ui import LOCAL_MODE_STRINGS, PROVING_GROUND_MAP_NAME, STRINGS_EN, STRINGS_RU
from .connection import atomic_write
from .proving_ground_map import (BUNDLE, COMPILER_VERSION, MACOS_SOURCE_HASHES, MAP_ID, SOURCE_HASHES,
                                 _marked_catalog, _sound_registration, compile_resources)


def _destination(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f'Expected a private map resource: {relative}')
    return path


def install(app_resources: Path, donor_resources: Path, *, version=MACOS_VERSION) -> dict:
    """Compile the pinned native scene and register the map on the private copy."""
    target = Path(app_resources).resolve(strict=True)
    source = Path(donor_resources).resolve(strict=True)
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError('The map installation must be separate from the original app')
    data = _destination(target, 'Data')
    donor = source / 'Data'
    catalog = _destination(data, 'maps.yaml.dvpl')
    sounds = _destination(data, 'sounds.yaml.dvpl')
    catalog_bytes = _marked_catalog(catalog, donor / catalog.name)
    sound_bytes = _sound_registration(sounds, donor / sounds.name)
    donor_hashes = {MACOS_11_21_VERSION: SOURCE_HASHES, MACOS_VERSION: MACOS_SOURCE_HASHES}
    files = compile_resources(BUNDLE.read_bytes(), source, donor_hashes[version])
    hashes = {}
    for relative, raw in files.items():
        path = _destination(data, relative + '.dvpl')
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = dvpl.encode(raw)
        atomic_write(path, encoded)
        hashes[path.relative_to(target).as_posix()] = hashlib.sha256(encoded).hexdigest()
    if sound_bytes is not None:
        atomic_write(sounds, sound_bytes)
    # The published tables are flat quoted YAML mappings. Append a single
    # quoted scalar so the rest of every locale stays byte-for-byte intact.
    key = json.dumps(PROVING_GROUND_MAP_NAME).encode() + b': '
    for locale in _destination(data, 'Strings').glob('*.yaml.dvpl'):
        path = _destination(data, locale.relative_to(data))
        original = dvpl.read(path)
        if original.startswith(key) or b'\n' + key in original:
            continue
        strings = STRINGS_RU if locale.name == 'ru.yaml.dvpl' else STRINGS_EN
        label = LOCAL_MODE_STRINGS[strings][PROVING_GROUND_MAP_NAME]
        newline = b'' if original.endswith(b'\n') else b'\n'
        row = key + json.dumps(label, ensure_ascii=False).encode() + b'\n'
        atomic_write(path, dvpl.encode(original + newline + row))
    if catalog_bytes is not None:
        atomic_write(catalog, catalog_bytes)
    return dict(wire_id=MAP_ID, compiler_version=COMPILER_VERSION, files=hashes)
