"""Set the private game's two persisted fullscreen options while it is stopped."""
import struct

from .connection import atomic_write
from .dava_scene import Archive
from .platform_io import read_regular_file


_EMPTY = b'KA\x01\x00' + struct.pack('<I', 0)
_STRING_FALSE = struct.pack('<I', 5) + b'false'


def _windowed_archive(raw, key, kind):
    reader = Archive(raw)
    if reader.take(4) != _EMPTY[:4]:
        raise ValueError('Unsupported Mac graphics options archive')
    count = reader.number('I')
    if count > len(raw) // 2:
        raise ValueError('Invalid Mac graphics options count')
    replacement = b'\x00' if kind == 1 else _STRING_FALSE
    span = None
    for _ in range(count):
        name = reader.value(reader.number('B'), 1)
        value_kind = reader.number('B')
        start = reader.pos
        value = reader.value(value_kind, 1)
        if name == key:
            if (span is not None or value_kind != kind
                    or value not in ((0, 1) if kind == 1 else ('false', 'true'))):
                raise ValueError('Invalid fullscreen setting in Mac graphics options')
            span = start, reader.pos
    if reader.pos != len(raw):
        raise ValueError('Trailing bytes in Mac graphics options')
    if span is not None:
        start, end = span
        return raw[:start] + replacement + raw[end:]
    key_bytes = key.encode('ascii')
    entry = b'\x04' + struct.pack('<I', len(key_bytes)) + key_bytes + bytes([kind]) + replacement
    return raw[:4] + struct.pack('<I', count + 1) + raw[8:] + entry


def configure_windowed(project):
    """Validate all files before replacing changed ones. A retry completes interrupted writes."""
    cache = project / 'cache'
    if not cache.is_dir():
        raise ValueError('Open and quit this private game once to initialize its Mac graphics preferences')
    files = (
        (project / 'startupOptions.archive', 'fullscreen', 1, True),
        (cache / 'game_options_local_options.dat', 'Fullscreen', 4, True),
        (cache / 'game_options_local_options.dat.bk', 'Fullscreen', 4, False),
    )
    pending = []
    for path, key, kind, primary in files:
        try:
            raw = read_regular_file(path, 4 << 20)
        except FileNotFoundError:
            if not primary:
                continue
            raw = _EMPTY
        updated = _windowed_archive(raw, key, kind)
        if raw != updated:
            pending.append((path, updated))
    for path, updated in pending:
        atomic_write(path, updated)
