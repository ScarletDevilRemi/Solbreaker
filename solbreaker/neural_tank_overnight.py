"""Offline Blitz training as finished local replay files arrive."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import time

from .connection import atomic_write
from .map_cache import _try_lock


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, obj):
    atomic_write(path, (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())


def _snapshot(directory):
    # Include size and write time so a previously incomplete archive can be reconsidered.
    members = []
    for path in directory.iterdir():
        if path.suffix.lower() == '.wotbreplay' and path.is_file():
            stat = path.stat()
            members.append((path.name, stat.st_size, stat.st_mtime_ns))
    return len(members), hashlib.sha256(json.dumps(sorted(members)).encode()).hexdigest()


def _nap(seconds, stop):
    until = time.monotonic() + max(seconds, 0.)
    while not stop() and time.monotonic() < until:
        time.sleep(min(1., max(0., until - time.monotonic())))


def _deadline(state):
    # Keep the original finite deadline in the JSON run history.
    return math.inf if state.get('watch', False) else state['deadline']


def _inspect_source(root, state, stop):
    """A macOS folder-permission prompt can block readdir indefinitely. Keep the supervisor responsive."""
    def pending_inbox():
        inbox = root/'incoming'
        count, stamp = _snapshot(inbox)
        state['inbox_archives'] = count
        if count >= state['min_new_games'] and stamp != state.get('last_inbox_snapshot'):
            return dict(inbox=str(inbox), count=count, stamp=stamp)
        return None

    local = pending_inbox()
    if local is not None:
        return local
    output = root/'scan.json'
    until = _deadline(state)
    output.unlink(missing_ok=True)
    child = subprocess.Popen([sys.executable, '-m', 'solbreaker.neural_tank_overnight', 'scan', '--source', state['source'],
                              '--output', str(output)])
    try:
        while child.poll() is None:
            if stop() or time.time() >= until:
                return None
            try:
                child.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                local = pending_inbox()
                if local is not None:
                    return local
                state.update(status='waiting-for-folder-access', checked_at=time.time())
                _write(root/'status.json', state)
        if child.returncode:
            raise RuntimeError('Directory scan failed. See the worker log for the operating-system error.')
        return _read(output)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def _fit(data, run, until, stop, *, fold=None):
    state_file = run / 'status.json'
    if state_file.exists() and _read(state_file)['status'] == 'completed':
        return 'completed'
    run.mkdir(parents=True, exist_ok=True)
    # Adopt the current foreground fit without interrupting it or starting another.
    lock = _try_lock(run / '.training.lock')
    if lock is None:
        _nap(5., stop)
        return 'running'
    lock.close()
    if (run/'config.json').exists():
        args = ['resume']
    else:
        settings = (['--epochs', '48', '--patience', '8'] if fold is None else
                    ['--fold-index', str(fold), '--epochs', '20', '--patience', '20', '--modes', 'full', 'none'])
        args = ['start', '--data', str(data), '--steps', '32', *settings]
    command = [sys.executable, '-u', '-m', 'solbreaker.neural_tank_training', *args, '--run', str(run)]
    if sys.platform == 'darwin' and until == math.inf:
        command = ['/usr/bin/caffeinate', '-i', *command]
    with (run/'fit.log').open('a') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        while process.poll() is None:
            if stop() or time.time() >= until:
                (run/'STOP').touch()
            time.sleep(.5)
    if process.returncode:
        raise RuntimeError(f'Training exited with code {process.returncode}; see {run / "fit.log"}')
    return _read(state_file)['status']


def supervise(root, state, stop):
    from .neural_tank_replays import InsufficientNewGames, build_dataset, prepare_expansion
    source = Path(state['source'])
    until = _deadline(state)
    (root/'incoming').mkdir(mode=0o700, exist_ok=True)
    while not stop() and time.time() < until:
        current = state['cohorts'][-1]
        data = Path(current['data'])
        if not current.get('completed'):
            state['status'] = 'fitting'
            _write(root/'status.json', state)
            outcome = _fit(data, Path(current['fit']), until, stop)
            if outcome == 'running':
                continue
            if outcome == 'completed':
                current['completed'] = True
            elif stop() or time.time() >= until:
                break
            else:
                raise RuntimeError(f'Fit unexpectedly ended with status {outcome}')
        if state.get('recorder_check') and len(state['cohorts']) == 1:
            check = state['recorder_check']
            index = len(check['folds'])
            if index < check['count']:
                fit = root/f'recorder-{index:02d}'
                state.update(status='checking-vehicle-cards-by-recorder', current_fold=index)
                _write(root/'status.json', state)
                outcome = _fit(data, fit, until, stop, fold=index)
                if outcome == 'completed':
                    # Use the prespecified final epoch. Selecting the best on the omitted
                    # recorder would leak its labels into the fold's model selection.
                    metrics = {e['mode']:e['validation'] for e in _read(fit/'epochs.json') if e['epoch'] == 20}
                    if set(metrics) != {'full', 'none'}:
                        raise ValueError('Recorder fold missing a prespecified final result')
                    check['folds'].append(metrics)
                    _write(root/'status.json', state)
                elif outcome != 'running' and not stop() and time.time() < until:
                    raise RuntimeError(f'Recorder check unexpectedly ended with status {outcome}')
                continue
        state.update(status='scanning-replay-folder', checked_at=time.time())
        _write(root/'status.json', state)
        snapshot = _inspect_source(root, state, stop)
        if snapshot is None:
            break
        if isinstance(snapshot, dict) and 'error' in snapshot:
            state.update(status='waiting-for-folder-access', last_scan_error=snapshot['error'])
            _write(root/'status.json', state)
            _nap(min(state['poll_seconds'], until - time.time()), stop)
            continue
        if isinstance(snapshot, dict):
            intake = Path(snapshot['inbox'])
            count, stamp = snapshot['count'], snapshot['stamp']
            stamp_key = 'last_inbox_snapshot'
            enough = True
        else:
            intake = source
            count, stamp = snapshot
            stamp_key = 'last_snapshot'
            enough = count >= current['archive_count'] + state['min_new_games']
            state['visible_archives'] = count
        state.pop('last_scan_error', None)
        state.update(status='waiting-for-replays', checked_at=time.time())
        if enough and stamp != state.get(stamp_key):
            index = len(state['cohorts'])
            output = root / f'data-{index:03d}'
            try:
                prepare_expansion(data, source)
                summary = (_read(output/'summary.json') if output.exists() else
                           build_dataset(intake, state['game_resources'], output, reference_dir=data,
                                         min_new_games=state['min_new_games']))
            except InsufficientNewGames as exc:
                state['last_intake'] = str(exc)
            else:
                have_train = summary['splits']['train']['games'] > _read(data/'summary.json')['splits']['train']['games']
                next_fit = root/f'fit-{index:03d}'
                source_count = count if intake == source else current['archive_count']
                state['cohorts'].append(dict(data=str(output), fit=str(next_fit), archive_count=source_count,
                                             completed=not have_train, added_training_games=have_train))
                state['last_intake'] = 'new eligible cohort' if have_train else 'no additional training games'
                state[stamp_key] = stamp
                _write(root/'status.json', state)
                continue
            state[stamp_key] = stamp
        _write(root/'status.json', state)
        _nap(min(state['poll_seconds'], until - time.time()), stop)
    state.update(status='paused' if stop() else 'time-budget-complete', finished_at=time.time())
    _write(root/'status.json', state)


def _launch_macos(root, *, watch=False):
    """Register a user-session job that exits once, leaving the login configuration untouched."""
    label = 'local.solbreaker.tank.' + hashlib.sha256(os.fsencode(root)).hexdigest()[:16]
    # launchctl kickstart reuses the original program, even if its plist changed.
    # A distinct label keeps a previously registered bounded caffeinate wrapper out of watch mode.
    if watch:
        label += '.watch.v2'
    domain = f'gui/{os.getuid()}'
    service = domain + '/' + label
    plist = root/('worker-watch.plist' if watch else 'worker.plist')
    command = [sys.executable, '-u', '-m', 'solbreaker.neural_tank_overnight', 'resume', '--run', str(root)]
    if watch:
        command.append('--launchd-child')
    else:
        command = ['/usr/bin/caffeinate', '-i', *command]
    spec = dict(Label=label, RunAtLoad=True, KeepAlive=False, WorkingDirectory=str(Path(__file__).resolve().parents[1]),
                ProgramArguments=command,
                StandardOutPath=str(root/'stdout.log'), StandardErrorPath=str(root/'stderr.log'))
    atomic_write(plist, plistlib.dumps(spec))
    known = subprocess.run(['launchctl', 'print', service], capture_output=True)
    if known.returncode == 0:
        subprocess.run(['launchctl', 'kickstart', service], check=True)
    else:
        subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
    print(f'{service} registered. Progress: {root / "status.json"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    scan = sub.add_parser('scan', help='inspect the incoming replay directory in a separate process')
    scan.add_argument('--source', type=Path, required=True)
    scan.add_argument('--output', type=Path, required=True)
    start = sub.add_parser('start')
    start.add_argument('--data', type=Path, required=True)
    start.add_argument('--source', type=Path, required=True)
    start.add_argument('--game-resources', type=Path, required=True)
    start.add_argument('--first-fit', type=Path, help='adopt a fit already using this exact frozen cohort')
    start.add_argument('--hours', type=float, default=8.)
    start.add_argument('--min-new-games', type=int, default=8)
    start.add_argument('--poll-seconds', type=int, default=180)
    resume = sub.add_parser('resume')
    resume.add_argument('--watch', action='store_true',
                        help='watch this run for finished replays until stopped, including on subsequent resumes')
    resume.add_argument('--launchd-child', action='store_true', help=argparse.SUPPRESS)
    for p in (start,resume):
        p.add_argument('--detach', action='store_true', help='run under macOS launchd')
        p.add_argument('--recorder-check', action='store_true',
                       help='compare full vs absent cards at epoch 20 on up to eight omitted training recorders')
    for p in (start, resume, sub.add_parser('status'), sub.add_parser('stop')):
        p.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'scan':
        try:
            snapshot = _snapshot(args.source)
        except (PermissionError, FileNotFoundError) as exc:
            snapshot = {'error': str(exc)}
        _write(args.output, snapshot)
        return
    root = args.run.resolve()
    path = root/'status.json'
    if args.command == 'status':
        print(path.read_text(), end='')
        return
    if args.command == 'stop':
        if not path.exists():
            parser.error('No overnight run found')
        (root/'STOP').touch()
        return
    root.mkdir(parents=True, exist_ok=True)
    if args.detach and sys.platform != 'darwin':
        parser.error('Use your terminal job manager on this platform')
    lock = _try_lock(root/'.worker.lock')
    if lock is None:
        parser.error('An overnight worker already owns this run')
    with lock:
        if args.command == 'start':
            if path.exists():
                parser.error('Run already exists. Use resume or a fresh directory.')
            if not (0 < args.hours <= 168 and args.min_new_games >= 1 and args.poll_seconds > 0):
                parser.error('Supply positive settings and a time budget of at most one week')
            data = args.data.resolve()
            first = args.first_fit.resolve() if args.first_fit else root/'fit-000'
            if (first/'config.json').exists():
                config = _read(first/'config.json')
                if config['manifest_sha256'] != hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest():
                    parser.error('Initial fit is bound to a different replay cohort')
            state = dict(version=1, status='starting', source=str(args.source.resolve()),
                         game_resources=str(args.game_resources.resolve()), first_dataset=str(data),
                         deadline=time.time() + 3600*args.hours, poll_seconds=args.poll_seconds,
                         min_new_games=args.min_new_games, cohorts=[dict(data=str(data),fit=str(first),
                         archive_count=_read(data/'summary.json')['source_files_at_start'])])
            _write(path, state)
        else:
            state = _read(path)
            if args.watch:
                state['watch'] = True
            state.pop('error', None)
            state.pop('finished_at', None)
            # Explicit resume cleared the previous stop before scheduling the watch job.
            # A newer stop can be issued while launchd is starting this child.
            if not args.launchd_child:
                (root/'STOP').unlink(missing_ok=True)
        if args.recorder_check and 'recorder_check' not in state:
            n = _read(Path(state['first_dataset'])/'summary.json')['splits']['train']['recorders']
            if n < 2:
                parser.error('The recorder comparison requires at least two training recorders')
            state['recorder_check'] = dict(count=min(8,n), folds=[])
        _write(path, state)
        if not args.detach:
            def stop(*_):
                (root/'STOP').touch()
            previous = {s:signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
            try:
                supervise(root, state, (root/'STOP').exists)
            except Exception as exc:
                state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                _write(path, state)
                raise
            finally:
                for s, handler in previous.items():
                    signal.signal(s, handler)
            return
    _launch_macos(root, watch=state.get('watch', False))


if __name__ == '__main__':
    main()
