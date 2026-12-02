"""Schedule independent native rooms against a target for whole-machine CPU utilization."""
import ctypes
from functools import cache
import math
import os
from pathlib import Path
import sys
import time


def usable_cpus():
    """Logical processors available to the process, respecting affinity and cgroup v2 quotas."""
    count = os.cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    if hasattr(os, 'process_cpu_count'):
        count = min(count, os.process_cpu_count() or count)
    elif sys.platform == 'win32':
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if ctypes.windll.kernel32.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(process_mask),
                                                        ctypes.byref(system_mask)) and process_mask.value:
            count = min(count, process_mask.value.bit_count())
    if sys.platform.startswith('linux'):
        root = Path('/sys/fs/cgroup')
        try:
            group = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                         if line.startswith('0::'))
            current = (root / group.lstrip('/')).resolve()
            # A container may expose its own group as the root of the mount.
            folders = [root, *(p for p in (current, *current.parents) if root in p.parents)]
            for folder in folders:
                try:
                    quota, period = (folder / 'cpu.max').read_text().split()
                except FileNotFoundError:
                    continue
                if quota != 'max' and int(period) > 0:
                    count = min(count, math.ceil(int(quota) / int(period)))
        except (OSError, ValueError, StopIteration):
            pass
    return max(1, count)


@cache
def _mach_host():
    # host_statistics(HOST_CPU_LOAD_INFO) returns user, system, idle and nice
    # ticks aggregated over the host. Keep a single Mach send right per process.
    lib = ctypes.CDLL(None)
    uint = ctypes.c_uint32
    lib.mach_host_self.argtypes = ()
    lib.mach_host_self.restype = uint
    lib.host_statistics.argtypes = (uint, ctypes.c_int, ctypes.POINTER(uint), ctypes.POINTER(uint))
    lib.host_statistics.restype = ctypes.c_int
    return lib, lib.mach_host_self()


def cpu_ticks():
    """Return cumulative (busy, total) CPU ticks; deltas give host-wide utilization."""
    if sys.platform == 'darwin':
        lib, host = _mach_host()
        ticks = (ctypes.c_uint32 * 4)()
        count = ctypes.c_uint32(len(ticks))
        error = lib.host_statistics(host, 3, ticks, ctypes.byref(count))
        if error or count.value != len(ticks):
            raise OSError(f'host_statistics CPU load failed ({error}, count {count.value})')
        total = sum(ticks)
        return total - ticks[2], total
    if sys.platform.startswith('linux'):
        with Path('/proc/stat').open() as file:
            fields = file.readline().split()
        if len(fields) < 5 or fields[0] != 'cpu':
            raise ValueError('No aggregate CPU ticks in /proc/stat')
        # Guest times are already included in user/nice. Include iowait as idle.
        ticks = [int(v) for v in fields[1:9]]
        total = sum(ticks)
        return total - sum(ticks[3:5]), total
    if sys.platform == 'win32':
        if (os.cpu_count() or 1) > 64:
            raise OSError('GetSystemTimes only reports one Windows processor group')
        kernel, user, idle = (ctypes.c_uint64() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise ctypes.WinError()
        total = kernel.value + user.value
        return total - idle.value, total
    raise OSError(f'CPU utilization unavailable on {sys.platform}')


class CpuGovernor:
    """Nonpreemptive admission control. A granted slot runs one room to completion."""

    def __init__(self, target=.80, *, read_ticks=cpu_ticks, clock=time.monotonic, interval=1.,
                 host_cpus=None, available_cpus=None):
        if not math.isfinite(target) or not 0 < target <= 1:
            raise ValueError('CPU target must be a fraction in (0, 1]')
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError('CPU sampling interval must be positive')
        self.target = target
        self.host_cpus = (os.cpu_count() or 1) if host_cpus is None else host_cpus
        self.available_cpus = usable_cpus() if available_cpus is None else available_cpus
        if min(self.host_cpus, self.available_cpus) < 1:
            raise ValueError('CPU counts must be positive')
        self.read_ticks = read_ticks
        self.clock = clock
        self.interval = interval
        self.last_read = None
        self.last_ticks = None
        self.limit = 0
        self.peak_limit = 0
        self.peak_active = 0
        self.utilization = None
        self.min_cpu = None
        self.max_cpu = None
        self.samples = 0
        self.sample_seconds = 0.
        self.busy_seconds = 0.
        self.failures = 0
        self.last_error = None
        self.low_samples = 0
        self.zero_limit_samples = 0

    def __call__(self, active_count, worker_cap):
        if active_count < 0 or worker_cap < 1:
            raise ValueError('Expected nonnegative active rooms and a positive worker cap')
        cap = min(worker_cap, self.available_cpus)
        now = self.clock()
        elapsed = None if self.last_read is None else now - self.last_read
        self.peak_active = max(self.peak_active, active_count)
        if elapsed is not None and elapsed < self.interval:
            return min(self.limit, cap)
        new_window = elapsed is None or elapsed > max(10., 4 * self.interval)
        self.last_read = now
        try:
            busy, total = self.read_ticks()
            previous = self.last_ticks
            self.last_ticks = busy, total
            if previous is None or new_window:
                # Time spent in the learner or asleep is not a room load sample.
                self.limit = min(active_count, cap)
                self.utilization = None
                self.low_samples = 0
                return self.limit
            used, ticks = busy - previous[0], total - previous[1]
            if ticks <= 0 or not 0 <= used <= ticks:
                raise ValueError('Invalid CPU tick delta')
        except (OSError, AttributeError, ValueError) as exc:
            self.failures += 1
            self.last_error = str(exc)
            self.last_ticks = None
            self.utilization = None
            self.low_samples = 0
            self.limit = 1
            return self.limit

        fresh = self.utilization is None
        load = used / ticks
        self.utilization = load
        self.min_cpu = load if self.min_cpu is None else min(self.min_cpu, load)
        self.max_cpu = load if self.max_cpu is None else max(self.max_cpu, load)
        self.last_error = None
        self.samples += 1
        self.sample_seconds += elapsed
        self.busy_seconds += load * elapsed
        gap = self.target - load
        desired = max(0, min(cap, active_count + round(gap * self.host_cpus)))
        band = min(.035, self.target / 4)
        if gap < -band:
            excess_rooms = math.ceil(-gap * self.host_cpus)
            desired = max(0, min(cap, active_count - excess_rooms))
        elif gap > band:
            desired = max(1, desired)

        if fresh or desired <= self.limit:
            self.limit = desired
            self.low_samples = 0
        elif gap > band:
            self.low_samples += 1
            if self.low_samples >= 2:
                self.limit = min(desired, self.limit + 1)
                self.low_samples = 0
        else:
            self.low_samples = 0
        self.peak_limit = max(self.peak_limit, self.limit)
        self.zero_limit_samples += self.limit == 0
        return min(self.limit, cap)

    def status(self):
        age = None if self.last_read is None else self.clock() - self.last_read
        current = self.utilization if age is not None and age <= max(10., 4 * self.interval) else None
        return dict(target_cpu_fraction=self.target, last_cpu_fraction=current, sample_age_seconds=age,
                    mean_cpu_fraction=self.busy_seconds / self.sample_seconds if self.sample_seconds else None,
                    min_cpu_fraction=self.min_cpu, max_cpu_fraction=self.max_cpu,
                    samples=self.samples, measured_seconds=self.sample_seconds, worker_limit=self.limit,
                    peak_worker_limit=self.peak_limit, peak_active_workers=self.peak_active,
                    zero_limit_samples=self.zero_limit_samples, sensor_errors=self.failures,
                    last_error=self.last_error, host_cpus=self.host_cpus, available_cpus=self.available_cpus)
