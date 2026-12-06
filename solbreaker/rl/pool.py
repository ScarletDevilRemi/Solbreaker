"""Run JSON tasks in fresh, niced, single-thread worker processes (one task per process).

``multiprocessing`` pools need POSIX semaphores, and macOS has a system-wide limit of
10 000 that other long-running programs can exhaust (seen 2 December: ``OSError: [Errno
28] No space left on device`` from ``SemLock``). This pool uses plain subprocesses
instead: each task is ``python -m solbreaker.rl.pool run MODULE:FUNCTION JSON`` and its
last stdout line is the JSON result. One process per task also returns all memory after
every game.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .benchmark import NICE, THREAD_ENV

ROOT = Path(__file__).resolve().parents[2]


def run_tasks(function, tasks, workers, *, poll=.5):
    """Yield (task, result or None, error or None) as tasks finish; ``function`` is 'module:name'."""
    pending = list(tasks)
    running = {}
    env = dict(os.environ, PYTHONHASHSEED='0', **THREAD_ENV)
    while pending or running:
        while pending and len(running) < workers:
            task = pending.pop(0)
            cmd = [sys.executable, '-m', 'solbreaker.rl.pool', 'run', function, json.dumps(task)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                                    cwd=ROOT, preexec_fn=lambda: os.nice(NICE))
            running[proc] = task
        time.sleep(poll)
        for proc in [p for p in running if p.poll() is not None]:
            task = running.pop(proc)
            out, err = proc.communicate()
            lines = [line for line in out.splitlines() if line.startswith('{')]
            if proc.returncode == 0 and lines:
                yield task, json.loads(lines[-1]), None
            else:
                tail = [line for line in err.splitlines() if 'pybullet build time' not in line][-5:]
                yield task, None, f'exit {proc.returncode}: ' + ' | '.join(tail)


def _main():
    if len(sys.argv) != 4 or sys.argv[1] != 'run':
        raise SystemExit('usage: python -m solbreaker.rl.pool run module:function JSON')
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    module, name = sys.argv[2].split(':')
    result = getattr(importlib.import_module(module), name)(**json.loads(sys.argv[3]))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    _main()
