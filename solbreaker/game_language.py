"""Seed the game's own Language setting in a prepared client's private profile."""
import os
from pathlib import Path
import struct

from .connection import atomic_write
from .dava_scene import Archive, archive_name_id
from .platform_io import open_private_file


_KEY = 'ManuallySelectedLocalization'
_NAMES = ('game_options_application_data.dat', 'game_options_application_data.dat.bk')
_EMPTY = b'KA\x02\x00' + bytes(8)


def _with_language(raw, language):
    """Set one string while retaining other fields, including nested archives."""
    reader = Archive(raw)
    version = 1 if reader.take(4) == b'KA\x01\x00' else 2
    names_header = b''
    if version == 1:
        def variant(text):
            data = text.encode('utf-8', 'surrogateescape')
            return b'\x04' + struct.pack('<I', len(data)) + data
        key, value = variant(_KEY), variant(language)
    else:
        names = [reader.string(reader.number('H')) for _ in range(reader.number('I'))]
        ids = [reader.number('I') for _ in names]
        reader.strings = dict(zip(ids, names))
        table = dict(zip(names, ids))
        for name in (_KEY, language):
            if name not in table:
                ident = archive_name_id(name)
                if ident in reader.strings:
                    raise ValueError('Game preference string ID collision')
                table[name] = ident
        table = dict(sorted(table.items()))
        entries = [name.encode('utf-8', 'surrogateescape') for name in table]
        names_header = b''.join((struct.pack('<I', len(table)),
                                 b''.join(struct.pack('<H', len(name)) + name for name in entries),
                                 b''.join(struct.pack('<I', ident) for ident in table.values())))
        key = struct.pack('<I', table[_KEY])
        value = struct.pack('<BI', 4, table[language])

    count = reader.number('I')
    start = reader.pos
    for _ in range(count):
        name = reader.value(reader.number('B'), 1) if version == 1 else reader.strings[reader.number('I')]
        offset = reader.pos
        reader.value(reader.number('B'), version)
        if name == _KEY:
            body = raw[start:offset] + value + raw[reader.pos:]
            break
    else:
        body = raw[start:] + key + value
        count += 1
    return raw[:4] + names_header + struct.pack('<I', count) + body


def seed_game_language(documents):
    """Preserve the player's choice, including one recoverable only from the backup.

    Run with the game idle. If its cache uses an unfamiliar format, let the game
    recover it using its own reader, leaving both files intact.
    """
    cache = Path(documents) / 'DAVAProject/cache'
    archives = []
    for name in _NAMES:
        try:
            descriptor = open_private_file(cache, name)
        except FileNotFoundError:
            archives.append((cache / name, None, None))
            continue
        with os.fdopen(descriptor, 'rb') as stream:
            raw = stream.read((4 << 20) + 1)
        if len(raw) > 4 << 20 or len(raw) < 8 or raw[:4] not in (b'KA\x01\x00', b'KA\x02\x00'):
            return
        reader = Archive(raw)
        try:
            language = reader.load().get(_KEY)
        except (KeyError, ValueError, RecursionError):
            return
        if reader.pos != len(raw) or (language is not None and not isinstance(language, str)):
            return
        archives.append((cache / name, raw, language))
    selected = next((language for _, _, language in archives if language), 'en')
    # Recover a missing file from its complete peer, retaining other settings.
    # Build both before writing, so a failed second write is safe to retry.
    remaining = next(((raw, language) for _, raw, language in archives if raw is not None), (_EMPTY, None))
    pending = []
    for path, raw, language in archives:
        if raw is None:
            raw, language = remaining
            pending.append((path, raw if language else _with_language(raw, selected)))
        elif not language:
            pending.append((path, _with_language(raw, selected)))
    for path, updated in pending:
        atomic_write(path, updated)
