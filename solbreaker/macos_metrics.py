"""Darwin process counters for the server benchmark."""
import ctypes
from functools import lru_cache
import os
import resource


class _Usage(ctypes.Structure):
    # rusage_info_v0 in sys/resource.h
    _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in
        ('user', 'system', 'package_wakeups', 'interrupt_wakeups', 'pageins',
         'wired', 'resident', 'footprint', 'start', 'exit')]


@lru_cache(maxsize=1)
def _api():
    lib = ctypes.CDLL('/usr/lib/libproc.dylib')
    query = lib.proc_pid_rusage
    query.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_Usage))
    query.restype = ctypes.c_int
    # rusage reports Mach absolute time. Its tick length depends on the CPU.
    timebase = (ctypes.c_uint32 * 2)()
    if ctypes.CDLL(None).mach_timebase_info(ctypes.byref(timebase)) or not timebase[1]:
        raise RuntimeError('Cannot read the Mach clock timebase')
    return query, timebase[0] / timebase[1] / 1e9


def process_usage(pid):
    query, seconds_per_tick = _api()
    usage = _Usage()
    if query(pid, 0, ctypes.byref(usage)):
        return None  # The worker may have exited between samples.
    return usage.resident, (usage.user + usage.system) * seconds_per_tick


def process_memory(pid=None):
    usage = process_usage(os.getpid() if pid is None else pid)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if pid in (None, os.getpid()) else None
    return (usage[0] if usage is not None else None), peak
