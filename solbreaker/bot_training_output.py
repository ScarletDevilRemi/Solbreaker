"""Publish a set of bot-training artifacts to their existing public filenames."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from .connection import atomic_write
from .map_cache import _try_lock

TRAINING_OUTPUTS = frozenset(('movement-policy.json', 'target-policy.json', 'human-reference.json',
                              'target-training-report.json', 'training-report.json',
                              'trajectories.json', 'ally-openings.json', 'team-activity.json',
                              'position-policy.json', 'position-training.json'))
_LOCK = '.solbreaker-bot-training.lock'
_JOURNAL = '.solbreaker-bot-training.transaction'
_STAGE = '.solbreaker-bot-stage-'


@contextmanager
def _publication_lock(output, *, shared=False):
    path = output / _LOCK
    if path.is_symlink() or path.exists() and not path.is_file():
        raise ValueError('Invalid bot training lock file')
    # Use the same OS-backed lock as the map cache. A crashed writer releases
    # the lock; keeping its empty inode avoids unlink/recreate lock races.
    while (stream := _try_lock(path, shared=shared, existing_readonly=shared)) is None:
        time.sleep(.025)
    with stream:
        yield


def _backup(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        # Some Windows volumes and network shares lack hard links.
        shutil.copy2(source, destination)


def _restore(output, stage, previous):
    for name, existed in previous.items():
        if (stage / 'new' / name).exists():
            continue  # This replacement was never installed.
        destination = output / name
        saved = stage / 'prior' / name
        if existed:
            if not saved.is_file() or saved.is_symlink():
                raise ValueError('Missing prior bot training output')
            # Keep the original backup until every output is restored. A second
            # interruption during rollback can repeat the same journal safely.
            if destination.exists() and not destination.is_symlink() and os.path.samefile(destination, saved):
                continue
            replacement = stage / 'restore' / name
            replacement.unlink(missing_ok=True)
            _backup(saved, replacement)
            os.replace(replacement, destination)
        else:
            destination.unlink(missing_ok=True)


def _pending(output):
    journal = output / _JOURNAL
    if not journal.exists() and not journal.is_symlink():
        return
    if journal.is_symlink() or not journal.is_file() or journal.stat().st_size > 4096:
        raise ValueError('Invalid existing bot training transaction')
    state = json.loads(journal.read_bytes())
    if not isinstance(state, dict) or set(state) != {'format', 'stage', 'previous'}:
        raise ValueError('Unrecognized existing bot training transaction')
    name, previous = state['stage'], state['previous']
    if (state['format'] != 'solbreaker-bot-publication-v1' or not isinstance(name, str)
            or not re.fullmatch(re.escape(_STAGE) + '[a-z0-9_]{8,64}', name)
            or not isinstance(previous, dict) or not previous or not previous.keys() <= TRAINING_OUTPUTS
            or any(type(v) is not bool for v in previous.values())):
        raise ValueError('Malformed bot training transaction')
    stage = output / name
    if stage.is_symlink() or not stage.is_dir() or any(
            (stage / child).is_symlink() or not (stage / child).is_dir() for child in ('prior', 'restore', 'new')):
        raise ValueError('Missing bot training transaction stage')
    return stage, previous


def _recover(output):
    pending = _pending(output)
    if pending:
        stage, previous = pending
        _restore(output, stage, previous)
        (output / _JOURNAL).unlink()
        shutil.rmtree(stage)


@contextmanager
def stable_training_sources(paths):
    # Existing arbitrary/read-only model folders need no publication lock.
    sources = [Path(p).expanduser().resolve() if p else None for p in paths]
    managed = sorted({p.parent for p in sources if p and p.name in TRAINING_OUTPUTS and
                      (p.parent / _LOCK).exists()})
    with ExitStack() as locks:
        for directory in managed:
            locks.enter_context(_publication_lock(directory, shared=True))
        for directory in managed:
            pending = _pending(directory)
            if pending is None:
                continue
            # If the writer died mid-transaction, even a read-only consumer
            # can take a coherent snapshot of the last completed generation.
            stage, prior = pending
            for i, path in enumerate(sources):
                if path and path.parent == directory and path.name in prior:
                    if not prior[path.name]:
                        raise ValueError('No completed training generation contains the requested model')
                    sources[i] = stage / 'prior' / path.name
        yield sources


def publish_training(output, documents):
    """Commit one generation or restore the last one on a recoverable failure."""
    output = Path(output)
    if not documents or not documents.keys() <= TRAINING_OUTPUTS:
        raise ValueError('Unexpected bot training output name')
    output.mkdir(parents=True, exist_ok=True)
    with _publication_lock(output):
        _recover(output)
        stage = Path(tempfile.mkdtemp(prefix=_STAGE, dir=output))
        journal = output / _JOURNAL
        try:
            for child in ('prior', 'restore', 'new'):
                (stage / child).mkdir()
            previous = {}
            for name, raw in documents.items():
                destination = output / name
                if destination.is_symlink() or destination.exists() and not destination.is_file():
                    raise ValueError('Expected regular bot training output files')
                atomic_write(stage / 'new' / name, raw)
                previous[name] = destination.exists()
                if previous[name]:
                    _backup(destination, stage / 'prior' / name)
            state = dict(format='solbreaker-bot-publication-v1', stage=stage.name, previous=previous)
            atomic_write(journal, json.dumps(state).encode())
            try:
                for name in documents:
                    os.replace(stage / 'new' / name, output / name)
                journal.unlink()
            except BaseException:
                _restore(output, stage, previous)
                journal.unlink()
                raise
        finally:
            # If rollback itself was interrupted, the journal and backups are
            # retained and recovered under the same lock by the next invocation.
            if not journal.exists():
                shutil.rmtree(stage)
