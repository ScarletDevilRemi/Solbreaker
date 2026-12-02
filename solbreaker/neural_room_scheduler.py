"""Admit independent native rooms according to a live, coordinator-only CPU budget."""
from multiprocessing import get_context
from multiprocessing.connection import wait
import time

from .bot_stream_battles import _send_result


_POLL_SECONDS = 1.


def adaptive_rooms(run, cases, workers, *, room_limit, on_result):
    """Play each case once, reporting its original index as soon as it completes.

    A falling limit lets already-started games finish. Zero delays admission.
    An exception from the admission policy drains those games and their receipts
    before propagating. A worker failure or an interrupt releases all children.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError('Expected a positive worker cap')
    ctx = get_context('spawn')
    active = {}
    index = 0
    stop = None
    try:
        while index < len(cases) or active:
            if stop is None:
                try:
                    limit = room_limit(len(active), workers)
                    if type(limit) is not int or not 0 <= limit <= workers:
                        raise ValueError('Adaptive room limit is outside the worker cap')
                except Exception as error:
                    stop = error
                    limit = 0
                while index < len(cases) and len(active) < limit:
                    receive, send = ctx.Pipe(duplex=False)
                    process = ctx.Process(target=_send_result, args=(send, run, cases[index]))
                    active[receive] = process, index
                    try:
                        process.start()
                    finally:
                        send.close()
                    index += 1
            if not active:
                if stop is not None:
                    raise stop
                time.sleep(_POLL_SECONDS)
                continue
            for receive in wait(active, timeout=_POLL_SECONDS if stop is None else None):
                process, slot = active[receive]
                try:
                    ok, payload = receive.recv()
                except (EOFError, OSError) as error:
                    process.join()
                    raise RuntimeError(f'Battle worker exited without a result (exit code {process.exitcode})') from error
                process.join()
                if not ok or process.exitcode:
                    raise RuntimeError(f'Battle worker failed: {payload if not ok else process.exitcode}')
                del active[receive]
                receive.close()
                process.close()
                try:
                    on_result(slot, payload)
                except Exception as error:
                    if stop is None:
                        stop = error
        if stop is not None:
            raise stop
    finally:
        for receive, (process, _) in active.items():
            receive.close()
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process, _ in active.values():
            if process.pid is not None:
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
