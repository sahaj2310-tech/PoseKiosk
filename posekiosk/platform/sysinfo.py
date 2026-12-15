"""Process and system measurements without ``psutil`` - standard library and ``ctypes`` only, no elevation.

Replaces the ``psutil`` calls the kiosk needs (``psutil`` is an unsigned binary and is not allowed at run time,
docs/ARCHITECTURE.md section 13.3):

* process memory: working set (resident) and private bytes (commit charge), handle / GDI / USER object counts;
* system memory: total, available, load, commit limit;
* CPU utilisation, whole machine (``GetSystemTimes``) and per logical processor
  (``NtQuerySystemInformation(SystemProcessorPerformanceInformation)``), and of one process;
* process uptime and CPU times, system uptime and boot time;
* power source (AC / battery) and the processor frequency limits reported by the power manager.

:class:`Sampler` is the cheap repeated form for the 1 Hz ``status`` message: it keeps its buffers and its process
handle between calls, opens nothing per call and computes CPU shares from the deltas since the previous call. Any
other process can be watched by pid (the supervisor watching its children); note that a child started through the
venv launcher ``.venv\\Scripts\\python.exe`` is a launcher process whose real interpreter is its own child.

Fail-soft like the rest of :mod:`posekiosk.platform`: failures are logged and give ``None`` / empty values.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

_log = logging.getLogger(__name__)

#: True on Windows; elsewhere every measurement is None.
IS_WINDOWS = sys.platform == "win32"
_MB = 1024.0 * 1024.0

# ----------------------------------------------------------------------------------------------------------- logging
_WARN_LIMIT = 5
_warn_counts: dict[str, int] = {}
_warn_lock = threading.Lock()
_reported_unavailable: set[str] = set()


def _warn(key: str, msg: str, *args: object) -> None:
    with _warn_lock:
        count = _warn_counts.get(key, 0) + 1
        if key in _warn_counts or len(_warn_counts) < 1024:
            _warn_counts[key] = count
    _log.log(logging.WARNING if count <= _WARN_LIMIT else logging.DEBUG, msg, *args)


def _unavailable(what: str) -> None:
    with _warn_lock:
        first = what not in _reported_unavailable
        _reported_unavailable.add(what)
    if first:
        _log.info("%s is not available on this system (%s)", what, sys.platform)


def _failsoft(default: Callable[[], Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # the package contract: never raise into the caller
                _warn(f"exc:{fn.__name__}", "%s failed: %r", fn.__name__, exc)
                return default()

        return wrapper

    return decorate


# ---------------------------------------------------------------------------------------------------- ctypes plumbing
_DWORD = ctypes.c_ulong
_ULONG = ctypes.c_ulong
_BOOL = ctypes.c_int
_HANDLE = ctypes.c_void_p
_SIZE_T = ctypes.c_size_t
_U64 = ctypes.c_uint64
_P64 = ctypes.POINTER(ctypes.c_uint64)


class _ProcessMemoryCounters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS_EX
    _fields_ = [
        ("cb", _DWORD), ("PageFaultCount", _DWORD), ("PeakWorkingSetSize", _SIZE_T), ("WorkingSetSize", _SIZE_T),
        ("QuotaPeakPagedPoolUsage", _SIZE_T), ("QuotaPagedPoolUsage", _SIZE_T),
        ("QuotaPeakNonPagedPoolUsage", _SIZE_T), ("QuotaNonPagedPoolUsage", _SIZE_T), ("PagefileUsage", _SIZE_T),
        ("PeakPagefileUsage", _SIZE_T), ("PrivateUsage", _SIZE_T),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", _DWORD), ("dwMemoryLoad", _DWORD), ("ullTotalPhys", _U64), ("ullAvailPhys", _U64),
        ("ullTotalPageFile", _U64), ("ullAvailPageFile", _U64), ("ullTotalVirtual", _U64), ("ullAvailVirtual", _U64),
        ("ullAvailExtendedVirtual", _U64),
    ]


class _ProcessorPerformance(ctypes.Structure):  # SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, 48 bytes
    _fields_ = [
        ("IdleTime", ctypes.c_int64), ("KernelTime", ctypes.c_int64), ("UserTime", ctypes.c_int64),
        ("DpcTime", ctypes.c_int64), ("InterruptTime", ctypes.c_int64), ("InterruptCount", _ULONG),
    ]


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", _DWORD), ("BatteryFullLifeTime", _DWORD),
    ]


class _ProcessorPowerInformation(ctypes.Structure):
    _fields_ = [
        ("Number", _ULONG), ("MaxMhz", _ULONG), ("CurrentMhz", _ULONG), ("MhzLimit", _ULONG),
        ("MaxIdleState", _ULONG), ("CurrentIdleState", _ULONG),
    ]


_PROTOTYPES: dict[str, tuple[str, Any, tuple[Any, ...]]] = {
    "GetCurrentProcess": ("kernel32", _HANDLE, ()),
    "OpenProcess": ("kernel32", _HANDLE, (_DWORD, _BOOL, _DWORD)),
    "CloseHandle": ("kernel32", _BOOL, (_HANDLE,)),
    "GetExitCodeProcess": ("kernel32", _BOOL, (_HANDLE, ctypes.POINTER(_DWORD))),
    "K32GetProcessMemoryInfo": ("kernel32", _BOOL, (_HANDLE, ctypes.POINTER(_ProcessMemoryCounters), _DWORD)),
    "GetProcessHandleCount": ("kernel32", _BOOL, (_HANDLE, ctypes.POINTER(_DWORD))),
    "GetProcessTimes": ("kernel32", _BOOL, (_HANDLE, _P64, _P64, _P64, _P64)),
    "GetSystemTimes": ("kernel32", _BOOL, (_P64, _P64, _P64)),
    "GetSystemTimePreciseAsFileTime": ("kernel32", None, (_P64,)),
    "GlobalMemoryStatusEx": ("kernel32", _BOOL, (ctypes.POINTER(_MemoryStatusEx),)),
    "GetActiveProcessorCount": ("kernel32", _DWORD, (ctypes.c_ushort,)),
    "GetSystemPowerStatus": ("kernel32", _BOOL, (ctypes.POINTER(_SystemPowerStatus),)),
    "GetTickCount64": ("kernel32", ctypes.c_uint64, ()),
    "NtQuerySystemInformation": ("ntdll", ctypes.c_long,
                                 (ctypes.c_int, ctypes.c_void_p, _ULONG, ctypes.POINTER(_ULONG))),
    "GetGuiResources": ("user32", _DWORD, (_HANDLE, _DWORD)),
    "CallNtPowerInformation": ("powrprof", ctypes.c_long,
                               (ctypes.c_int, ctypes.c_void_p, _ULONG, ctypes.c_void_p, _ULONG)),
}
_dlls: dict[str, Any] = {}
_bound: dict[str, Any] = {}
_bind_lock = threading.Lock()


def _api(name: str) -> Any:
    """The bound function ``name`` (private ``WinDLL`` instances, prototypes from ``_PROTOTYPES``) or None."""
    try:
        return _bound[name]
    except KeyError:
        pass
    with _bind_lock:
        if name in _bound:
            return _bound[name]
        dll_name, restype, argtypes = _PROTOTYPES[name]
        if dll_name not in _dlls:
            lib = None
            if IS_WINDOWS:
                try:
                    lib = ctypes.WinDLL(dll_name, use_last_error=True)
                except OSError as exc:
                    _log.info("%s.dll cannot be loaded: %s", dll_name, exc)
            _dlls[dll_name] = lib
        fn = None
        if _dlls[dll_name] is not None:
            try:
                fn = getattr(_dlls[dll_name], name)
                fn.restype = restype
                fn.argtypes = argtypes
            except AttributeError:
                fn = None
        _bound[name] = fn
        return fn


def _require(*names: str) -> tuple[Any, ...] | None:
    fns = tuple(_api(n) for n in names)
    for n, fn in zip(names, fns, strict=True):
        if fn is None:
            _unavailable(n)
            return None
    return fns


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_VM_READ = 0x0010
_STILL_ACTIVE = 259
_ALL_PROCESSOR_GROUPS = 0xFFFF
_SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION = 8
_PROCESSOR_INFORMATION = 11  # POWER_INFORMATION_LEVEL
_GR_GDIOBJECTS = 0
_GR_USEROBJECTS = 1


def _is_own(pid: int | None) -> bool:
    return pid is None or int(pid) == os.getpid()


def _open_process(pid: int) -> int | None:
    """A query handle on another process, or None (missing, exited, or not ours to read)."""
    fns = _require("OpenProcess")
    if fns is None or isinstance(pid, bool) or int(pid) <= 0:
        return None
    handle = fns[0](_PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ, False, int(pid))
    if not handle:
        handle = fns[0](_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        _warn(f"open:{pid}", "process %s cannot be opened for queries (error %d)", pid, ctypes.get_last_error())
        return None
    return int(handle)


def _close(handle: int | None) -> None:
    close = _api("CloseHandle")
    if close is not None and handle:
        close(handle)


@contextmanager
def _process(pid: int | None) -> Iterator[int | None]:
    """A handle usable for queries on ``pid`` (this process when None), closed afterwards when it was opened."""
    if _is_own(pid):
        fns = _require("GetCurrentProcess")
        yield fns[0]() if fns is not None else None
        return
    handle = _open_process(int(pid))  # type: ignore[arg-type]
    try:
        yield handle
    finally:
        _close(handle)


def _now_filetime() -> int | None:
    fns = _require("GetSystemTimePreciseAsFileTime")
    if fns is None:
        return None
    now = _U64(0)
    fns[0](ctypes.byref(now))
    return int(now.value)


# ------------------------------------------------------------------------------------------------------------- memory
@dataclass(frozen=True, slots=True)
class ProcessMemory:
    """Memory of one process, in bytes."""

    working_set: int  #: resident in physical memory now (what Task Manager calls "Memory")
    peak_working_set: int
    private: int  #: private bytes: committed memory that belongs to this process alone
    peak_private: int
    page_faults: int

    @property
    def working_set_mb(self) -> float:
        """Resident memory in MiB."""
        return self.working_set / _MB

    @property
    def private_mb(self) -> float:
        """Private bytes in MiB."""
        return self.private / _MB

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready copy."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SystemMemory:
    """Physical memory and commit of the machine, in bytes."""

    total: int
    available: int
    load_percent: int  #: Windows' "memory load", 0-100
    commit_limit: int  #: physical memory + page files
    commit_available: int

    @property
    def used(self) -> int:
        """Physical memory in use, bytes."""
        return max(self.total - self.available, 0)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready copy."""
        return asdict(self)


@_failsoft(lambda: None)
def process_memory(pid: int | None = None) -> ProcessMemory | None:
    """Working set and private bytes of this process (default) or of ``pid``; None if it cannot be read."""
    fns = _require("K32GetProcessMemoryInfo")
    if fns is None:
        return None
    with _process(pid) as handle:
        if handle is None:
            return None
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        if not fns[0](handle, ctypes.byref(counters), counters.cb):
            _warn("GetProcessMemoryInfo", "GetProcessMemoryInfo(%s) failed (error %d)", pid or "self",
                  ctypes.get_last_error())
            return None
        return ProcessMemory(
            working_set=int(counters.WorkingSetSize), peak_working_set=int(counters.PeakWorkingSetSize),
            private=int(counters.PrivateUsage), peak_private=int(counters.PeakPagefileUsage),
            page_faults=int(counters.PageFaultCount),
        )


@_failsoft(lambda: None)
def system_memory() -> SystemMemory | None:
    """Physical memory and commit of the machine (``GlobalMemoryStatusEx``), or None."""
    fns = _require("GlobalMemoryStatusEx")
    if fns is None:
        return None
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not fns[0](ctypes.byref(status)):
        _warn("GlobalMemoryStatusEx", "GlobalMemoryStatusEx failed (error %d)", ctypes.get_last_error())
        return None
    return SystemMemory(
        total=int(status.ullTotalPhys), available=int(status.ullAvailPhys), load_percent=int(status.dwMemoryLoad),
        commit_limit=int(status.ullTotalPageFile), commit_available=int(status.ullAvailPageFile),
    )


@_failsoft(lambda: None)
def process_handle_counts(pid: int | None = None) -> dict[str, int] | None:
    """``{"handles", "gdi", "user"}``: kernel handles and GDI / USER objects of a process (leak watch), or None."""
    fns = _require("GetProcessHandleCount", "GetGuiResources")
    if fns is None:
        return None
    with _process(pid) as handle:
        if handle is None:
            return None
        count = _DWORD(0)
        if not fns[0](handle, ctypes.byref(count)):
            _warn("GetProcessHandleCount", "GetProcessHandleCount failed (error %d)", ctypes.get_last_error())
            return None
        return {"handles": int(count.value), "gdi": int(fns[1](handle, _GR_GDIOBJECTS)),
                "user": int(fns[1](handle, _GR_USEROBJECTS))}


# ----------------------------------------------------------------------------------------------------------- CPU, time
@_failsoft(lambda: None)
def cpu_count() -> int | None:
    """Number of logical processors in all processor groups, or None."""
    fns = _require("GetActiveProcessorCount")
    if fns is None:
        return os.cpu_count()
    return int(fns[0](_ALL_PROCESSOR_GROUPS)) or os.cpu_count()


@_failsoft(lambda: None)
def process_cpu_times(pid: int | None = None) -> dict[str, float] | None:
    """``{"user_s", "kernel_s", "uptime_s"}`` of this process (default) or ``pid``, or None."""
    fns = _require("GetProcessTimes")
    if fns is None:
        return None
    with _process(pid) as handle:
        if handle is None:
            return None
        created, exited, kernel, user = _U64(0), _U64(0), _U64(0), _U64(0)
        if not fns[0](handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)):
            _warn("GetProcessTimes", "GetProcessTimes failed (error %d)", ctypes.get_last_error())
            return None
        now = _now_filetime()
        uptime = (now - int(created.value)) / 1e7 if now is not None and created.value else float("nan")
        return {"user_s": user.value / 1e7, "kernel_s": kernel.value / 1e7, "uptime_s": max(uptime, 0.0)}


@_failsoft(lambda: None)
def process_uptime_s(pid: int | None = None) -> float | None:
    """Seconds since this process (default) or ``pid`` was created, or None."""
    times = process_cpu_times(pid)
    return None if times is None else times["uptime_s"]


@_failsoft(lambda: None)
def system_uptime_s() -> float | None:
    """Seconds since Windows started (``GetTickCount64``; includes sleep). After a "shut down" with Fast Startup
    enabled this keeps counting from the previous boot; a restart resets it."""
    fns = _require("GetTickCount64")
    return None if fns is None else fns[0]() / 1000.0


@_failsoft(lambda: None)
def boot_time() -> float | None:
    """When Windows started, as a Unix timestamp (seconds), or None. See :func:`system_uptime_s`."""
    uptime = system_uptime_s()
    return None if uptime is None else time.time() - uptime


def cpu_percent(interval_s: float = 0.1, per_cpu: bool = False) -> float | list[float] | None:
    """CPU utilisation over the next ``interval_s`` seconds (blocks): the machine in percent, or one value per
    logical processor with ``per_cpu=True``. Prefer a :class:`Sampler` for repeated measurements.
    """
    try:
        with Sampler(per_cpu=per_cpu, min_interval_s=0.0) as sampler:
            time.sleep(max(0.02, float(interval_s)))
            result = sampler.sample()
        return list(result.per_cpu_percent) if per_cpu else result.cpu_percent
    except Exception as exc:
        _warn("exc:cpu_percent", "cpu_percent failed: %r", exc)
        return None


@dataclass(frozen=True, slots=True)
class ProcessorFrequency:
    """What the power manager reports for one logical processor (``CallNtPowerInformation``)."""

    number: int
    max_mhz: int  #: rated (base) frequency
    current_mhz: int  #: on recent Intel CPUs this stays at the rated value and does not show turbo
    limit_mhz: int  #: below ``max_mhz`` while the platform limits the processor (thermal or power)

    @property
    def limited(self) -> bool:
        """True while the platform holds this processor below its rated frequency."""
        return 0 < self.limit_mhz < self.max_mhz


@_failsoft(list)
def cpu_frequency() -> list[ProcessorFrequency]:
    """Rated / reported / limit frequency of every logical processor, empty when unavailable."""
    fns = _require("CallNtPowerInformation")
    count = cpu_count()
    if fns is None or not count:
        return []
    buffer = (_ProcessorPowerInformation * count)()
    status = fns[0](_PROCESSOR_INFORMATION, None, 0, buffer, ctypes.sizeof(buffer))
    if status != 0:
        _warn("ProcessorInformation", "CallNtPowerInformation(ProcessorInformation) failed (0x%08x)",
              status & 0xFFFFFFFF)
        return []
    return [ProcessorFrequency(int(p.Number), int(p.MaxMhz), int(p.CurrentMhz), int(p.MhzLimit)) for p in buffer]


# ------------------------------------------------------------------------------------------------------------- power
@dataclass(frozen=True, slots=True)
class PowerSource:
    """Mains / battery state (``GetSystemPowerStatus``)."""

    ac_online: bool | None  #: None when Windows does not know
    battery_present: bool
    battery_percent: int | None  #: None when unknown or no battery
    battery_saver: bool
    battery_seconds_left: int | None

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready copy."""
        return asdict(self)


@_failsoft(lambda: None)
def power_source() -> PowerSource | None:
    """Whether the machine runs on mains power, and its battery state if it has one; None if unknown."""
    fns = _require("GetSystemPowerStatus")
    if fns is None:
        return None
    status = _SystemPowerStatus()
    if not fns[0](ctypes.byref(status)):
        _warn("GetSystemPowerStatus", "GetSystemPowerStatus failed (error %d)", ctypes.get_last_error())
        return None
    present = status.BatteryFlag != 255 and not status.BatteryFlag & 128
    return PowerSource(
        ac_online={0: False, 1: True}.get(int(status.ACLineStatus)),
        battery_present=bool(present),
        battery_percent=int(status.BatteryLifePercent) if present and status.BatteryLifePercent <= 100 else None,
        battery_saver=bool(status.SystemStatusFlag & 1),
        battery_seconds_left=int(status.BatteryLifeTime) if present and status.BatteryLifeTime != 0xFFFFFFFF else None,
    )


# ----------------------------------------------------------------------------------------------------------- sampler
@dataclass(frozen=True, slots=True)
class Sample:
    """One reading of a :class:`Sampler`. CPU figures cover the time since the previous reading."""

    t_mono: float  #: time.monotonic() of the reading
    interval_s: float  #: seconds covered by the CPU figures (since the previous CPU baseline)
    cpu_percent: float | None  #: whole machine, 0-100; None when the interval was too short to measure
    per_cpu_percent: tuple[float, ...]  #: one value per logical processor, 0-100 (empty when not measured)
    process_cpu_percent: float | None  #: the watched process, as a share of the whole machine, 0-100
    process_cpu_cores: float | None  #: the watched process, in busy cores (0 .. logical processors)
    working_set_mb: float | None  #: the watched process, resident memory
    private_mb: float | None  #: the watched process, private bytes
    peak_working_set_mb: float | None
    handles: int | None  #: kernel handles of the watched process
    memory_load_percent: int | None  #: the machine
    available_mb: float | None  #: the machine
    process_uptime_s: float | None
    alive: bool = True  #: False once a watched foreign process has exited

    def status_fields(self) -> dict[str, Any]:
        """Compact, JSON-ready fields for the 1 Hz ``status`` message (``memory_mb`` is the resident set)."""

        def r(value: float | None, digits: int = 1) -> float | None:
            return None if value is None else round(value, digits)

        return {
            "memory_mb": r(self.working_set_mb), "private_mb": r(self.private_mb),
            "cpu_percent": r(self.cpu_percent), "cpu_per_lp": [round(v) for v in self.per_cpu_percent],
            "process_cpu_percent": r(self.process_cpu_percent), "process_cpu_cores": r(self.process_cpu_cores, 2),
            "handles": self.handles, "system_memory_load": self.memory_load_percent,
            "system_available_mb": r(self.available_mb, 0), "uptime_s": r(self.process_uptime_s, 0),
        }


def _share(busy: float, total: float) -> float:
    return min(max(100.0 * busy / total, 0.0), 100.0) if total > 0 else 0.0


class Sampler:
    """Cheap repeated measurement of one process (default: this one) and of the machine.

    ``sample()`` makes a handful of system calls (about 50 microseconds on the kiosk PC with per-processor
    figures), allocates no buffers and opens no handles: everything is prepared once here. A watched foreign
    process is opened once (query rights only) and closed by :meth:`close`. Thread-safe. Usage::

        sampler = Sampler()
        ...
        status.update(sampler.sample().status_fields())    # once a second

    CPU shares need time to accumulate (Windows counts processor time in clock ticks): a call less than
    ``min_interval_s`` after the previous CPU baseline reports the CPU fields as None and keeps the baseline, so the
    next call measures the whole span. Memory and handle figures are read on every call.
    """

    def __init__(self, pid: int | None = None, *, per_cpu: bool = True, min_interval_s: float = 0.05) -> None:
        self.pid = os.getpid() if pid is None else int(pid)
        self.per_cpu = bool(per_cpu)
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._own = _is_own(pid)
        self._handle: int | None = None
        self._n = cpu_count() or 1
        self._counters = _ProcessMemoryCounters()
        self._counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        self._status = _MemoryStatusEx()
        self._status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        self._handle_count = _DWORD(0)
        self._exit_code = _DWORD(0)
        self._ft = [_U64(0) for _ in range(8)]  # idle, kernel, user, created, exited, p_kernel, p_user, now
        self._refs = [ctypes.byref(v) for v in self._ft]
        self._per = (_ProcessorPerformance * self._n)()
        self._per_ret = _ULONG(0)
        self._prev_sys: tuple[int, int] | None = None
        self._prev_per: list[tuple[int, int]] = []
        self._prev_proc: int | None = None
        self._prev_t = time.monotonic()
        try:
            if self._own:
                fns = _require("GetCurrentProcess")
                self._handle = fns[0]() if fns is not None else None
            else:
                self._handle = _open_process(self.pid)
            self._read_cpu(time.monotonic(), force=True)  # baseline for the first sample
        except Exception as exc:
            _warn("exc:Sampler", "Sampler set-up failed: %r", exc)

    def _read_cpu(
        self, now: float, *, force: bool = False
    ) -> tuple[float | None, tuple[float, ...], float | None, float | None]:
        """CPU shares since the previous baseline; moves the baseline unless the span is too short to measure."""
        interval = now - self._prev_t
        if not force and interval < self.min_interval_s:
            return None, (), None, None
        self._prev_t = now
        cpu: float | None = None
        system_times = _api("GetSystemTimes")
        if system_times is not None and system_times(self._refs[0], self._refs[1], self._refs[2]):
            idle, total = self._ft[0].value, self._ft[1].value + self._ft[2].value  # kernel time includes idle
            if self._prev_sys is not None:
                d_total = total - self._prev_sys[1]
                cpu = _share(d_total - (idle - self._prev_sys[0]), d_total) if d_total > 0 else None
            self._prev_sys = (idle, total)
        per: tuple[float, ...] = ()
        query = _api("NtQuerySystemInformation") if self.per_cpu else None
        if query is not None and query(_SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, self._per,
                                       ctypes.sizeof(self._per), ctypes.byref(self._per_ret)) == 0:
            count = min(self._per_ret.value // ctypes.sizeof(_ProcessorPerformance), self._n)
            current = [(int(p.IdleTime), int(p.KernelTime) + int(p.UserTime)) for p in self._per[:count]]
            if len(self._prev_per) == count:
                per = tuple(
                    _share((t - pt) - (i - pi), t - pt)
                    for (i, t), (pi, pt) in zip(current, self._prev_per, strict=True)
                )
            self._prev_per = current
        proc_cores: float | None = None
        proc_percent: float | None = None
        process_times = _api("GetProcessTimes")
        if self._handle is not None and process_times is not None and process_times(
                self._handle, self._refs[3], self._refs[4], self._refs[5], self._refs[6]):
            used = self._ft[5].value + self._ft[6].value
            if self._prev_proc is not None and interval > 0:
                proc_cores = max(used - self._prev_proc, 0) / 1e7 / interval
                proc_percent = min(100.0 * proc_cores / self._n, 100.0)
            self._prev_proc = used
        return cpu, per, proc_percent, proc_cores

    def sample(self) -> Sample:
        """Measure now. Never raises: unreadable values are None."""
        with self._lock:
            now = time.monotonic()
            interval = now - self._prev_t
            try:
                cpu, per, proc_percent, proc_cores = self._read_cpu(now)
            except Exception as exc:
                _warn("exc:Sampler.cpu", "Sampler CPU reading failed: %r", exc)
                cpu, per, proc_percent, proc_cores = None, (), None, None
            ws = private = peak = available = uptime = None
            handles = load = None
            alive = True
            try:
                handle = self._handle
                if handle is not None and not self._own:
                    exit_code = _api("GetExitCodeProcess")
                    if exit_code is not None and exit_code(handle, ctypes.byref(self._exit_code)):
                        alive = self._exit_code.value == _STILL_ACTIVE
                memory_info = _api("K32GetProcessMemoryInfo")
                if handle is not None and alive and memory_info is not None and memory_info(
                        handle, ctypes.byref(self._counters), self._counters.cb):
                    ws = self._counters.WorkingSetSize / _MB
                    private = self._counters.PrivateUsage / _MB
                    peak = self._counters.PeakWorkingSetSize / _MB
                handle_count = _api("GetProcessHandleCount")
                if handle is not None and alive and handle_count is not None and handle_count(
                        handle, ctypes.byref(self._handle_count)):
                    handles = int(self._handle_count.value)
                global_status = _api("GlobalMemoryStatusEx")
                if global_status is not None and global_status(ctypes.byref(self._status)):
                    load = int(self._status.dwMemoryLoad)
                    available = self._status.ullAvailPhys / _MB
                precise_now = _api("GetSystemTimePreciseAsFileTime")
                if handle is not None and precise_now is not None and self._ft[3].value:
                    precise_now(self._refs[7])
                    uptime = max((self._ft[7].value - self._ft[3].value) / 1e7, 0.0)
            except Exception as exc:
                _warn("exc:Sampler.memory", "Sampler memory reading failed: %r", exc)
            return Sample(
                t_mono=now, interval_s=interval, cpu_percent=cpu, per_cpu_percent=per,
                process_cpu_percent=proc_percent if alive else None, process_cpu_cores=proc_cores if alive else None,
                working_set_mb=ws, private_mb=private, peak_working_set_mb=peak, handles=handles,
                memory_load_percent=load, available_mb=available, process_uptime_s=uptime, alive=alive,
            )

    def close(self) -> None:
        """Close the handle on a watched foreign process (idempotent)."""
        with self._lock:
            if self._handle is not None and not self._own:
                _close(self._handle)
            self._handle = None

    def __enter__(self) -> Sampler:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Sampler(pid={self.pid}, per_cpu={self.per_cpu}, logical={self._n})"


@_failsoft(dict)
def snapshot() -> dict[str, Any]:
    """Everything this module can tell about this process and the machine, for the start-up log (read-only)."""
    memory = process_memory()
    system = system_memory()
    power = power_source()
    frequencies = cpu_frequency()
    return {
        "pid": os.getpid(),
        "logical_processors": cpu_count(),
        "process_memory": None if memory is None else memory.as_dict(),
        "process_handles": process_handle_counts(),
        "process_cpu": process_cpu_times(),
        "system_memory": None if system is None else system.as_dict(),
        "system_uptime_s": system_uptime_s(),
        "power": None if power is None else power.as_dict(),
        "cpu_mhz": None if not frequencies else {
            "max": max(f.max_mhz for f in frequencies), "limit": min(f.limit_mhz for f in frequencies),
            "limited": any(f.limited for f in frequencies),
        },
    }


__all__ = [
    "IS_WINDOWS", "ProcessMemory", "SystemMemory", "PowerSource", "ProcessorFrequency", "Sample", "Sampler",
    "process_memory", "system_memory", "process_handle_counts", "cpu_count", "process_cpu_times", "process_uptime_s",
    "system_uptime_s", "boot_time", "cpu_percent", "cpu_frequency", "power_source", "snapshot",
]
