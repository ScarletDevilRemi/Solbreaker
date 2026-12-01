"""Prepare a per-campaign macOS LaunchAgent and supervise its bounded retries."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shlex
import signal
import subprocess
import sys
import tempfile
import threading


RETRY_DELAYS = (30, 120)
MODULE = 'solbreaker.neural_search_campaign'


def label_for(campaign):
    identity = hashlib.sha256(os.fsencode(campaign.resolve())).hexdigest()[:16]
    return f'local.solbreaker.search-campaign.{identity}'


def prepare(engine_root, python, campaign):
    engine_root = engine_root.resolve(strict=True)
    campaign = campaign.resolve(strict=True)
    # Resolving the interpreter symlink can bypass the requested virtual environment.
    python = Path(os.path.abspath(python))
    helper = engine_root / 'tools' / 'launch_search_campaign.py'
    if not campaign.is_dir() or not helper.is_file() or not (engine_root / 'solbreaker/neural_search_campaign.py').is_file():
        raise ValueError('Use an initialized campaign and an engine snapshot containing the campaign and launcher')
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('Expected an executable Python interpreter')
    label = label_for(campaign)
    job = dict(Label=label, RunAtLoad=True, KeepAlive=False, Nice=5, LowPriorityIO=True,
               WorkingDirectory=str(engine_root), ExitTimeOut=120,
               EnvironmentVariables={'PYTHONNOUSERSITE': '1', 'PYTHONPATH': str(engine_root)},
               ProgramArguments=[str(python), '-I', '-u', str(helper), 'supervise', '--campaign', str(campaign)],
               StandardOutPath=str(campaign / 'launcher.stdout.log'),
               StandardErrorPath=str(campaign / 'launcher.stderr.log'))
    path = campaign / 'search-campaign.plist'
    data = plistlib.dumps(job)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'An existing plist has different settings: {path}')
    else:
        with path.open('xb') as handle:
            handle.write(data)
    service = f'gui/{os.getuid()}/{label}'
    print('Bootstrap:', shlex.join(['/bin/launchctl', 'bootstrap', f'gui/{os.getuid()}', str(path)]))
    print('Status:   ', shlex.join(['/bin/launchctl', 'print', service]))
    print('Unload:   ', shlex.join(['/bin/launchctl', 'bootout', service]))
    print('Logs:     ', job['StandardOutPath'], job['StandardErrorPath'], sep=' ')
    return job


def write_status(campaign, **state):
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    with tempfile.NamedTemporaryFile(dir=campaign, mode='w', delete=False) as output:
        path = Path(output.name)
        try:
            json.dump(state, output, indent=2)
            output.write('\n')
            output.flush()
            os.replace(path, campaign / 'launcher-status.json')
        finally:
            path.unlink(missing_ok=True)


def run_attempts(campaign, command, delays=RETRY_DELAYS):
    stopping = threading.Event()
    child = None
    attempt = 0

    def stop(signum, frame):
        stopping.set()
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def state(stage, attempt, **details):
        write_status(campaign, stage=stage, attempt=attempt, max_attempts=1 + len(delays),
                     supervisor_pid=os.getpid(), **details)

    saved = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for index in range(len(delays) + 1):
            if stopping.is_set():
                break
            attempt = index + 1
            try:
                child = subprocess.Popen(command, start_new_session=True)
            except OSError as error:
                print(f'Cannot start campaign: {error}', file=sys.stderr, flush=True)
                code = 1
            else:
                if stopping.is_set():
                    stop(signal.SIGTERM, None)
                state('running', attempt, child_pid=child.pid)
                code = child.wait()
                child = None
            if stopping.is_set():
                break
            if not code or index == len(delays):
                state('exited' if not code else 'failed', attempt, returncode=code)
                return 0 if not code else 1
            state('retry-pending', attempt, returncode=code, delay_seconds=delays[index])
            print(f'Campaign exited with {code}; retrying in {delays[index]} seconds.', file=sys.stderr, flush=True)
            stopping.wait(delays[index])
        state('stopped', attempt)
        return 0
    finally:
        if child is not None and child.poll() is None:
            stop(signal.SIGTERM, None)
            child.wait()
        for sig, old in saved.items():
            signal.signal(sig, old)


def supervise(campaign):
    import fcntl
    campaign = campaign.resolve(strict=True)
    command = ['/usr/bin/caffeinate', '-i', sys.executable, '-u', '-m', MODULE, 'run', '--campaign', str(campaign)]
    with (campaign / '.search-launcher.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_attempts(campaign, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    build = sub.add_parser('prepare', help='write the job plist and print launchctl commands')
    build.add_argument('--engine-root', required=True, type=Path)
    build.add_argument('--python', required=True, type=Path)
    build.add_argument('--campaign', required=True, type=Path)
    run = sub.add_parser('supervise', help='internal LaunchAgent entry')
    run.add_argument('--campaign', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.engine_root, args.python, args.campaign)
        return 0
    return supervise(args.campaign)


if __name__ == '__main__':
    sys.exit(main())
