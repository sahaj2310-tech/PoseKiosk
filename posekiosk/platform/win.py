"""Per-process Windows tuning, single-instance guard and window helpers - standard library and ``ctypes`` only.

Everything here acts on the calling process, one of its threads, or a window the caller names, and disappears when
the process exits. Nothing touches the registry, power plans, scheduled tasks or policies (docs/ARCHITECTURE.md
sections 12 and 13.5; the recipes were verified on the kiosk PC without elevation in
``research/notes/R6_win_tuning_probe.py`` and are explained in ``research/notes/R6_windows_kiosk.md`` section 9).

**Fail-soft contract.** No public function raises into the caller. When an API is unavailable (not Windows, an
older build, a missing DLL) or Windows refuses a call (invalid handle, missing privilege), the function writes a log
line and returns ``False`` (actions), ``None`` (queries) or an empty result. Repeated failures of the same call site
are logged at WARNING a few times and then at DEBUG only.

Typical start of a process entry point::

    from posekiosk.platform import win

    guard = win.SingleInstance("engine")
    if guard.already_running:          # another engine runs in this session
        guard.signal("activate")       # tell it, then leave
        raise SystemExit(0)
    guard.listen(on_message)           # later launches can now signal this process
    report = win.tune_process("engine")
    log.info("process tuning: %s", report)

What :func:`tune_process` applies per role (``ROLE_PLANS``; every item can be overridden with a :class:`TuningPlan`):

=============  ========  ========  ========  =================  ============
role           priority  high QoS  timer     keep awake         error boxes
=============  ========  ========  ========  =================  ============
``engine``     HIGH      yes       1 ms      system             suppressed
``app``        HIGH      yes       1 ms      display + system   suppressed
``supervisor`` NORMAL    yes       -         display + system   suppressed
=============  ========  ========  ========  =================  ============

The supervisor stays at NORMAL as R6 recommends: it is idle almost always and must never compete with the engine; it
sets NORMAL explicitly because Task Scheduler starts tasks at BELOW_NORMAL by default, and a BELOW_NORMAL parent
would hand that class down to the children it starts. CPU sets are never applied by default (R6: soft affinity is an
experiment, not a default); :func:`cpu_layout` reports the P/E-core layout in every report. Everything
:func:`tune_process` changes is undone by :func:`restore_process`, which is also registered with :mod:`atexit`.

Thread-level helpers (priority, QoS, MMCSS, CPU sets) act on the *calling* thread; call them from inside the
thread they are meant for (capture, render, audio).
"""
from __future__ import annotations

import atexit
import ctypes
import dataclasses
import functools
import logging
import mmap
import os
import re
import struct
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal

_log = logging.getLogger(__name__)

#: True on Windows; elsewhere every function reports "unavailable" and returns its neutral value.
IS_WINDOWS = sys.platform == "win32"

# ----------------------------------------------------------------------------------------------------------- logging
_WARN_LIMIT = 5
_warn_counts: dict[str, int] = {}
_warn_lock = threading.Lock()
_reported_unavailable: set[str] = set()


def _warn(key: str, msg: str, *args: object) -> None:
    """Log a failure at WARNING the first few times for ``key``, then at DEBUG (call sites may repeat)."""
    with _warn_lock:
        count = _warn_counts.get(key, 0) + 1
        if key in _warn_counts or len(_warn_counts) < 2048:
            _warn_counts[key] = count
    _log.log(logging.WARNING if count <= _WARN_LIMIT else logging.DEBUG, msg, *args)


def _unavailable(what: str) -> bool:
    """Log once that ``what`` cannot be used on this system; returns False for the caller to pass on."""
    with _warn_lock:
        first = what not in _reported_unavailable
        _reported_unavailable.add(what)
    if first:
        _log.info("%s is not available on this system (%s); the call does nothing", what, sys.platform)
    return False


def _failsoft(default: Callable[[], Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: any exception becomes a log line and ``default()`` (the module's no-raise contract)."""

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # the contract: never raise into the caller
                _warn(f"exc:{fn.__name__}", "%s failed: %r", fn.__name__, exc)
                return default()

        return wrapper

    return decorate


# ---------------------------------------------------------------------------------------------------- ctypes plumbing
# Plain ctypes aliases instead of ctypes.wintypes, so the module also imports on other systems (functions are then
# simply unavailable). On Windows c_long / c_ulong are 32 bits wide, as the Windows types are.
_DWORD = ctypes.c_ulong
_ULONG = ctypes.c_ulong
_WORD = ctypes.c_ushort
_BYTE = ctypes.c_ubyte
_BOOL = ctypes.c_int
_INT = ctypes.c_int
_UINT = ctypes.c_uint
_LONG = ctypes.c_long  # also NTSTATUS and HRESULT (checked by hand, never raised)
_HANDLE = ctypes.c_void_p
_LPVOID = ctypes.c_void_p
_LPCWSTR = ctypes.c_wchar_p
_LONG_PTR = ctypes.c_ssize_t
_LPARAM = ctypes.c_ssize_t
_PULONG = ctypes.POINTER(_ULONG)
_PDWORD = ctypes.POINTER(_DWORD)
_PHANDLE = ctypes.POINTER(_HANDLE)

_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_WNDENUMPROC: Any = ctypes.WINFUNCTYPE(_BOOL, _HANDLE, _LPARAM) if IS_WINDOWS else None

_ERROR_ACCESS_DENIED = 5
_ERROR_ALREADY_EXISTS = 183

_WAIT_OBJECT_0 = 0x0
_WAIT_ABANDONED = 0x80
_WAIT_TIMEOUT = 0x102
_INFINITE = 0xFFFFFFFF
_SYNCHRONIZE = 0x00100000
_MUTEX_MODIFY_STATE = 0x0001
_EVENT_MODIFY_STATE = 0x0002


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", _ULONG), ("ControlMask", _ULONG), ("StateMask", _ULONG)]


class _MemoryPriorityInformation(ctypes.Structure):
    _fields_ = [("MemoryPriority", _ULONG)]


class _SystemCpuSetInformation(ctypes.Structure):
    # winnt.h SYSTEM_CPU_SET_INFORMATION (Type == CpuSetInformation), 32 bytes.
    _fields_ = [
        ("Size", _DWORD), ("Type", _DWORD), ("Id", _DWORD), ("Group", _WORD),
        ("LogicalProcessorIndex", _BYTE), ("CoreIndex", _BYTE), ("LastLevelCacheIndex", _BYTE),
        ("NumaNodeIndex", _BYTE), ("EfficiencyClass", _BYTE), ("AllFlags", _BYTE),
        ("SchedulingClass", _BYTE), ("_reserved", _BYTE * 3), ("AllocationTag", ctypes.c_uint64),
    ]


class _ReasonDetailed(ctypes.Structure):
    _fields_ = [
        ("LocalizedReasonModule", _HANDLE), ("LocalizedReasonId", _ULONG),
        ("ReasonStringCount", _ULONG), ("ReasonStrings", ctypes.POINTER(_LPCWSTR)),
    ]


class _Reason(ctypes.Union):
    _fields_ = [("Detailed", _ReasonDetailed), ("SimpleReasonString", _LPCWSTR)]


class _ReasonContext(ctypes.Structure):
    _fields_ = [("Version", _ULONG), ("Flags", _DWORD), ("Reason", _Reason)]


class _ClientId(ctypes.Structure):
    _fields_ = [("UniqueProcess", _HANDLE), ("UniqueThread", _HANDLE)]


class _ThreadBasicInformation(ctypes.Structure):
    _fields_ = [
        ("ExitStatus", _LONG), ("TebBaseAddress", _LPVOID), ("ClientId", _ClientId),
        ("AffinityMask", ctypes.c_size_t), ("Priority", _LONG), ("BasePriority", _LONG),
    ]


class _Guid(ctypes.Structure):
    _fields_ = [("Data1", _DWORD), ("Data2", _WORD), ("Data3", _WORD), ("Data4", _BYTE * 8)]


class _PropertyKey(ctypes.Structure):
    _fields_ = [("fmtid", _Guid), ("pid", _DWORD)]


class _PropVariantValue(ctypes.Union):
    _fields_ = [("boolVal", ctypes.c_short), ("lVal", ctypes.c_long), ("pointer", ctypes.c_void_p),
                ("_align", ctypes.c_uint64 * 2)]


class _PropVariant(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort), ("wReserved1", ctypes.c_ushort), ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort), ("value", _PropVariantValue),
    ]


#: name -> (dll, restype, argtypes). One table, so a function always gets the same prototype.
_PROTOTYPES: dict[str, tuple[str, Any, tuple[Any, ...]]] = {
    # process and thread
    "GetCurrentProcess": ("kernel32", _HANDLE, ()),
    "GetCurrentThread": ("kernel32", _HANDLE, ()),
    "GetCurrentThreadId": ("kernel32", _DWORD, ()),
    "OpenProcess": ("kernel32", _HANDLE, (_DWORD, _BOOL, _DWORD)),
    "CloseHandle": ("kernel32", _BOOL, (_HANDLE,)),
    "GetPriorityClass": ("kernel32", _DWORD, (_HANDLE,)),
    "SetPriorityClass": ("kernel32", _BOOL, (_HANDLE, _DWORD)),
    "GetProcessInformation": ("kernel32", _BOOL, (_HANDLE, _INT, _LPVOID, _DWORD)),
    "SetProcessInformation": ("kernel32", _BOOL, (_HANDLE, _INT, _LPVOID, _DWORD)),
    "GetThreadInformation": ("kernel32", _BOOL, (_HANDLE, _INT, _LPVOID, _DWORD)),
    "SetThreadInformation": ("kernel32", _BOOL, (_HANDLE, _INT, _LPVOID, _DWORD)),
    "GetThreadPriority": ("kernel32", _INT, (_HANDLE,)),
    "SetThreadPriority": ("kernel32", _BOOL, (_HANDLE, _INT)),
    "GetErrorMode": ("kernel32", _UINT, ()),
    "SetErrorMode": ("kernel32", _UINT, (_UINT,)),
    "NtQueryInformationThread": ("ntdll", _LONG, (_HANDLE, _INT, _LPVOID, _ULONG, _PULONG)),
    # CPU sets
    "GetSystemCpuSetInformation": ("kernel32", _BOOL, (_LPVOID, _ULONG, _PULONG, _HANDLE, _ULONG)),
    "SetProcessDefaultCpuSets": ("kernel32", _BOOL, (_HANDLE, _PULONG, _ULONG)),
    "GetProcessDefaultCpuSets": ("kernel32", _BOOL, (_HANDLE, _PULONG, _ULONG, _PULONG)),
    "SetThreadSelectedCpuSets": ("kernel32", _BOOL, (_HANDLE, _PULONG, _ULONG)),
    "GetThreadSelectedCpuSets": ("kernel32", _BOOL, (_HANDLE, _PULONG, _ULONG, _PULONG)),
    # power
    "PowerCreateRequest": ("kernel32", _HANDLE, (ctypes.POINTER(_ReasonContext),)),
    "PowerSetRequest": ("kernel32", _BOOL, (_HANDLE, _INT)),
    "PowerClearRequest": ("kernel32", _BOOL, (_HANDLE, _INT)),
    "SetThreadExecutionState": ("kernel32", _DWORD, (_DWORD,)),
    "CallNtPowerInformation": ("powrprof", _LONG, (_INT, _LPVOID, _ULONG, _LPVOID, _ULONG)),
    # timer
    "timeBeginPeriod": ("winmm", _UINT, (_UINT,)),
    "timeEndPeriod": ("winmm", _UINT, (_UINT,)),
    "NtQueryTimerResolution": ("ntdll", _LONG, (_PULONG, _PULONG, _PULONG)),
    # synchronisation
    "CreateMutexW": ("kernel32", _HANDLE, (_LPVOID, _BOOL, _LPCWSTR)),
    "OpenMutexW": ("kernel32", _HANDLE, (_DWORD, _BOOL, _LPCWSTR)),
    "ReleaseMutex": ("kernel32", _BOOL, (_HANDLE,)),
    "CreateEventW": ("kernel32", _HANDLE, (_LPVOID, _BOOL, _BOOL, _LPCWSTR)),
    "OpenEventW": ("kernel32", _HANDLE, (_DWORD, _BOOL, _LPCWSTR)),
    "SetEvent": ("kernel32", _BOOL, (_HANDLE,)),
    "WaitForSingleObject": ("kernel32", _DWORD, (_HANDLE, _DWORD)),
    "WaitForMultipleObjects": ("kernel32", _DWORD, (_DWORD, _PHANDLE, _BOOL, _DWORD)),
    # MMCSS
    "AvSetMmThreadCharacteristicsW": ("avrt", _HANDLE, (_LPCWSTR, _PDWORD)),
    "AvSetMmThreadPriority": ("avrt", _BOOL, (_HANDLE, _INT)),
    "AvRevertMmThreadCharacteristics": ("avrt", _BOOL, (_HANDLE,)),
    # windows
    "IsWindow": ("user32", _BOOL, (_HANDLE,)),
    "IsWindowVisible": ("user32", _BOOL, (_HANDLE,)),
    "IsIconic": ("user32", _BOOL, (_HANDLE,)),
    "IsHungAppWindow": ("user32", _BOOL, (_HANDLE,)),
    "SetWindowPos": ("user32", _BOOL, (_HANDLE, _HANDLE, _INT, _INT, _INT, _INT, _UINT)),
    "GetWindowLongPtrW": ("user32", _LONG_PTR, (_HANDLE, _INT)),
    "GetWindowThreadProcessId": ("user32", _DWORD, (_HANDLE, _PDWORD)),
    "ShowWindow": ("user32", _BOOL, (_HANDLE, _INT)),
    "SetForegroundWindow": ("user32", _BOOL, (_HANDLE,)),
    "BringWindowToTop": ("user32", _BOOL, (_HANDLE,)),
    "AllowSetForegroundWindow": ("user32", _BOOL, (_DWORD,)),
    "ShowCursor": ("user32", _INT, (_BOOL,)),
    "EnumWindows": ("user32", _BOOL, (_WNDENUMPROC, _LPARAM)),
    # COM property store of a window
    "SHGetPropertyStoreForWindow": ("shell32", _LONG, (_HANDLE, ctypes.POINTER(_Guid), ctypes.POINTER(_LPVOID))),
    "CoInitializeEx": ("ole32", _LONG, (_LPVOID, _DWORD)),
    "CoUninitialize": ("ole32", None, ()),
    "PropVariantClear": ("ole32", _LONG, (ctypes.POINTER(_PropVariant),)),
}

_dlls: dict[str, Any] = {}
_bound: dict[str, Any] = {}
_bind_lock = threading.Lock()


def _dll(name: str) -> Any:
    """A private ``WinDLL`` instance (prototypes never leak into ``ctypes.windll``), or None."""
    if name in _dlls:
        return _dlls[name]
    lib = None
    if IS_WINDOWS:
        try:
            lib = ctypes.WinDLL(name, use_last_error=True)
        except OSError as exc:
            _log.info("%s.dll cannot be loaded: %s", name, exc)
    _dlls[name] = lib
    return lib


def _api(name: str) -> Any:
    """The bound function ``name`` with its prototype from ``_PROTOTYPES``, or None when it does not exist here."""
    try:
        return _bound[name]
    except KeyError:
        pass
    with _bind_lock:
        if name in _bound:
            return _bound[name]
        dll_name, restype, argtypes = _PROTOTYPES[name]
        lib = _dll(dll_name)
        fn = None
        if lib is not None:
            try:
                fn = getattr(lib, name)
                fn.restype = restype
                fn.argtypes = argtypes
            except AttributeError:
                fn = None
        _bound[name] = fn
        return fn


def _require(*names: str) -> tuple[Any, ...] | None:
    """All of the named functions, or None (logged once) when any of them is missing."""
    fns = tuple(_api(n) for n in names)
    for n, fn in zip(names, fns, strict=True):
        if fn is None:
            _unavailable(n)
            return None
    return fns


def _last_error() -> int:
    return ctypes.get_last_error()


def _close(handle: int | None) -> None:
    if not handle or handle == _INVALID_HANDLE_VALUE:
        return
    close = _api("CloseHandle")
    if close is not None:
        close(handle)


def _guid(text: str) -> _Guid:
    u = uuid.UUID(text)
    g = _Guid()
    g.Data1, g.Data2, g.Data3 = u.time_low, u.time_mid, u.time_hi_version
    for i, b in enumerate(u.bytes[8:]):
        g.Data4[i] = b
    return g


def _windows_version() -> str:
    try:
        v = sys.getwindowsversion()  # type: ignore[attr-defined]
        return f"{v.major}.{v.minor}.{v.build}"
    except AttributeError:
        return ""


# ============================================================================================ process-level settings
#: Priority classes accepted by :func:`set_priority_class` (REALTIME is refused and treated as HIGH).
PRIORITY_CLASSES: dict[str, int] = {
    "idle": 0x40, "below_normal": 0x4000, "normal": 0x20, "above_normal": 0x8000, "high": 0x80, "realtime": 0x100,
}
_PRIORITY_NAMES = {v: k for k, v in PRIORITY_CLASSES.items()}

_PROCESS_MEMORY_PRIORITY = 0
_PROCESS_POWER_THROTTLING = 4
_THREAD_POWER_THROTTLING = 3
_THROTTLE_EXECUTION_SPEED = 0x1
_THROTTLE_IGNORE_TIMER_RESOLUTION = 0x4
_HIGH_QOS_MASK = _THROTTLE_EXECUTION_SPEED | _THROTTLE_IGNORE_TIMER_RESOLUTION

SEM_FAILCRITICALERRORS = 0x0001
SEM_NOGPFAULTERRORBOX = 0x0002
SEM_NOOPENFILEERRORBOX = 0x8000

_state_lock = threading.RLock()
#: What this module changed and how to undo it: key -> original value. Filled on the first change only.
_originals: dict[str, Any] = {}
_atexit_registered = False


def _remember(key: str, value: Any) -> None:
    with _state_lock:
        _originals.setdefault(key, value)


def _ensure_atexit() -> None:
    global _atexit_registered
    with _state_lock:
        if not _atexit_registered:
            atexit.register(_restore_at_exit)
            _atexit_registered = True


def _normal_name(name: object) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


@_failsoft(lambda: None)
def get_priority_class() -> str | None:
    """The priority class of this process (``"normal"``, ``"high"``, ...) or None."""
    fns = _require("GetCurrentProcess", "GetPriorityClass")
    if fns is None:
        return None
    value = fns[1](fns[0]())
    if not value:
        _warn("GetPriorityClass", "GetPriorityClass failed (error %d)", _last_error())
        return None
    return _PRIORITY_NAMES.get(value, hex(value))


@_failsoft(lambda: False)
def set_priority_class(name: str) -> bool:
    """Set this process's priority class: ``idle``, ``below_normal``, ``normal``, ``above_normal`` or ``high``.

    ``realtime`` is refused (logged) and HIGH is used instead: without the privilege Windows silently grants HIGH
    anyway, and with it a busy thread could starve the input and disk threads of the whole machine.
    """
    key = _normal_name(name)
    if key == "realtime":
        _warn("realtime", "REALTIME priority class refused for this process; using HIGH")
        key = "high"
    value = PRIORITY_CLASSES.get(key)
    if value is None:
        _warn("priority_name", "unknown priority class %r", name)
        return False
    fns = _require("GetCurrentProcess", "GetPriorityClass", "SetPriorityClass")
    if fns is None:
        return False
    process = fns[0]()
    before = fns[1](process)
    if before:
        _remember("priority", before)
    if not fns[2](process, value):
        _warn("SetPriorityClass", "SetPriorityClass(%s) failed (error %d)", key, _last_error())
        return False
    _ensure_atexit()
    return True


@_failsoft(lambda: None)
def power_throttling_state() -> dict[str, int] | None:
    """This process's power-throttling (EcoQoS) masks: ``{"control_mask", "state_mask"}``, or None.

    ``control_mask`` lists the throttling kinds the process decides itself (0 = Windows decides everything),
    ``state_mask`` which of those are switched on. ``{5, 0}`` = high QoS: no execution-speed throttling and timer
    requests always honoured.
    """
    fns = _require("GetCurrentProcess", "GetProcessInformation")
    if fns is None:
        return None
    state = _PowerThrottlingState(1, 0, 0)
    if not fns[1](fns[0](), _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
        _warn("GetProcessInformation", "GetProcessInformation(ProcessPowerThrottling) failed (error %d)",
              _last_error())
        return None
    return {"control_mask": int(state.ControlMask), "state_mask": int(state.StateMask)}


def _set_power_throttling(control_mask: int, state_mask: int) -> bool:
    fns = _require("GetCurrentProcess", "SetProcessInformation")
    if fns is None:
        return False
    state = _PowerThrottlingState(1, control_mask, state_mask)
    if not fns[1](fns[0](), _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
        _warn("SetProcessInformation", "SetProcessInformation(ProcessPowerThrottling) failed (error %d)",
              _last_error())
        return False
    return True


@_failsoft(lambda: False)
def set_high_qos(enabled: bool = True) -> bool:
    """Opt this process out of power throttling / EcoQoS and timer-resolution throttling (``enabled=True``).

    ``False`` hands both decisions back to Windows (its default). Verified on the kiosk PC: read-back masks 5 / 0.
    """
    before = power_throttling_state()
    if before is not None:
        _remember("power_throttling", (before["control_mask"], before["state_mask"]))
    ok = _set_power_throttling(_HIGH_QOS_MASK if enabled else 0, 0)
    if ok:
        _ensure_atexit()
    return ok


@_failsoft(lambda: None)
def memory_priority() -> int | None:
    """This process's memory priority (5 = normal, the maximum; lower values come from background launches)."""
    fns = _require("GetCurrentProcess", "GetProcessInformation")
    if fns is None:
        return None
    info = _MemoryPriorityInformation(0)
    if not fns[1](fns[0](), _PROCESS_MEMORY_PRIORITY, ctypes.byref(info), ctypes.sizeof(info)):
        _warn("MemoryPriority", "GetProcessInformation(ProcessMemoryPriority) failed (error %d)", _last_error())
        return None
    return int(info.MemoryPriority)


@_failsoft(lambda: None)
def get_error_mode() -> int | None:
    """This process's error mode flags (``SEM_*``), or None."""
    fns = _require("GetErrorMode")
    return int(fns[0]()) if fns is not None else None


@_failsoft(lambda: False)
def suppress_error_dialogs(include_crash_dialog: bool = False) -> bool:
    """Stop Windows from showing blocking message boxes on behalf of this process (and the children it starts).

    Always sets ``SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX`` (what Microsoft recommends for every
    application: no "insert a disk" style boxes that would wait for a visitor to click). ``include_crash_dialog``
    adds ``SEM_NOGPFAULTERRORBOX``, which also skips Windows Error Reporting for a crash - leave it off if WER
    LocalDumps are wanted. Existing flags are kept.
    """
    fns = _require("GetErrorMode", "SetErrorMode")
    if fns is None:
        return False
    before = int(fns[0]())
    _remember("error_mode", before)
    wanted = before | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX
    if include_crash_dialog:
        wanted |= SEM_NOGPFAULTERRORBOX
    fns[1](wanted)
    _ensure_atexit()
    return (int(fns[0]()) & wanted) == wanted


# ---------------------------------------------------------------------------------------------------- timer resolution
_timer_periods: list[int] = []


@_failsoft(lambda: None)
def timer_resolution() -> dict[str, float] | None:
    """System timer resolution in milliseconds: ``{"coarsest_ms", "finest_ms", "current_ms"}``, or None.

    ``current_ms`` is the machine-wide value (the finest request of any process that Windows honours).
    """
    fns = _require("NtQueryTimerResolution")
    if fns is None:
        return None
    coarsest, finest, current = _ULONG(), _ULONG(), _ULONG()
    status = fns[0](ctypes.byref(coarsest), ctypes.byref(finest), ctypes.byref(current))
    if status != 0:
        _warn("NtQueryTimerResolution", "NtQueryTimerResolution failed (status 0x%08x)", status & 0xFFFFFFFF)
        return None
    return {
        "coarsest_ms": coarsest.value / 1e4, "finest_ms": finest.value / 1e4, "current_ms": current.value / 1e4,
    }


@_failsoft(lambda: False)
def request_timer_resolution(ms: int = 1) -> bool:
    """Ask for a ``ms`` millisecond system timer (``timeBeginPeriod``) until :func:`release_timer_resolution`.

    Helps ``Event.wait`` / ``Queue.get(timeout)`` / toolkit timers (15.6 ms -> about 1.5 ms on the kiosk PC);
    ``time.sleep`` is already precise. Requests are per process since Windows 10 2004 and released at exit.
    Asking twice for the same period is a no-op.
    """
    period = int(min(max(int(ms), 1), 16))
    with _state_lock:
        if period in _timer_periods:
            return True
        fns = _require("timeBeginPeriod")
        if fns is None:
            return False
        result = fns[0](period)
        if result != 0:
            _warn("timeBeginPeriod", "timeBeginPeriod(%d) refused (MMRESULT %d)", period, result)
            return False
        _timer_periods.append(period)
    _ensure_atexit()
    return True


@_failsoft(lambda: False)
def release_timer_resolution() -> bool:
    """End every timer request made by :func:`request_timer_resolution` (True also when there was none)."""
    with _state_lock:
        if not _timer_periods:
            return True
        fns = _require("timeEndPeriod")
        if fns is None:
            return False
        ok = True
        while _timer_periods:
            period = _timer_periods.pop()
            if fns[0](period) != 0:
                _warn("timeEndPeriod", "timeEndPeriod(%d) failed", period)
                ok = False
        return ok


# ------------------------------------------------------------------------------------------------------- keep awake
_POWER_REQUEST_DISPLAY = 0
_POWER_REQUEST_SYSTEM = 1
_POWER_REQUEST_CONTEXT_VERSION = 0
_POWER_REQUEST_CONTEXT_SIMPLE_STRING = 0x1
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x1
_ES_DISPLAY_REQUIRED = 0x2
_SYSTEM_EXECUTION_STATE = 16  # POWER_INFORMATION_LEVEL for CallNtPowerInformation

#: Default reason shown by ``powercfg /requests``.
DEFAULT_AWAKE_REASON = "POSEKIOSK kiosk is running: the screen and the system must stay on"


class PowerRequest:
    """A process-scoped power request with a reason string (listed by ``powercfg /requests``).

    Preferred over ``SetThreadExecutionState`` (R6 section 9): it names the reason and does not depend on the
    lifetime of one thread. Windows drops it when the process exits; :meth:`close` releases it earlier.
    """

    def __init__(self, reason: str = DEFAULT_AWAKE_REASON) -> None:
        self.reason = str(reason)[:200] or DEFAULT_AWAKE_REASON
        self.display = False
        self.system = False
        self._handle: int | None = None
        self._context: _ReasonContext | None = None  # kept alive with the handle
        try:
            fns = _require("PowerCreateRequest")
            if fns is None:
                return
            context = _ReasonContext()
            context.Version = _POWER_REQUEST_CONTEXT_VERSION
            context.Flags = _POWER_REQUEST_CONTEXT_SIMPLE_STRING
            context.Reason.SimpleReasonString = self.reason
            handle = fns[0](ctypes.byref(context))
            if not handle or handle == _INVALID_HANDLE_VALUE:
                _warn("PowerCreateRequest", "PowerCreateRequest failed (error %d)", _last_error())
                return
            self._handle, self._context = handle, context
        except Exception as exc:
            _warn("exc:PowerRequest", "PowerRequest could not be created: %r", exc)

    @property
    def valid(self) -> bool:
        """True while the request object exists."""
        return self._handle is not None

    def set(self, *, display: bool, system: bool) -> bool:
        """Hold exactly the named requirements (others are cleared). True if Windows accepted every change."""
        try:
            if self._handle is None:
                return False
            fns = _require("PowerSetRequest", "PowerClearRequest")
            if fns is None:
                return False
            ok = True
            for kind, want, have, label in (
                (_POWER_REQUEST_DISPLAY, display, self.display, "display"),
                (_POWER_REQUEST_SYSTEM, system, self.system, "system"),
            ):
                if want == have:
                    continue
                if not (fns[0] if want else fns[1])(self._handle, kind):
                    _warn(f"PowerRequest:{label}", "power request %s=%s failed (error %d)", label, want, _last_error())
                    ok = False
                    continue
                if label == "display":
                    self.display = want
                else:
                    self.system = want
            return ok
        except Exception as exc:
            _warn("exc:PowerRequest.set", "PowerRequest.set failed: %r", exc)
            return False

    def clear(self) -> bool:
        """Drop every requirement (the request object stays usable)."""
        return self.set(display=False, system=False)

    def close(self) -> None:
        """Clear and release the request. Idempotent."""
        try:
            if self._handle is not None:
                self.clear()
                _close(self._handle)
        except Exception as exc:
            _warn("exc:PowerRequest.close", "PowerRequest.close failed: %r", exc)
        finally:
            self._handle = None
            self._context = None

    def __enter__(self) -> PowerRequest:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"PowerRequest(display={self.display}, system={self.system}, valid={self.valid})"


_awake: PowerRequest | None = None
_awake_fallback_flags = 0  # SetThreadExecutionState flags held when power requests are unavailable


@_failsoft(lambda: False)
def keep_awake(display: bool = True, system: bool = True, reason: str = DEFAULT_AWAKE_REASON) -> bool:
    """Keep the display and/or the system awake while this process runs (released by :func:`release_keep_awake`
    and at exit). Calling again changes what is held.

    Uses a power request with ``reason``; only if that is impossible falls back to ``SetThreadExecutionState``,
    which binds the requirement to the calling thread (then call it from a thread that lives as long as the
    process). Neither stops a screen saver nor vetoes the power button (R6 sections 7.4 and 8.2).
    """
    global _awake, _awake_fallback_flags
    with _state_lock:
        if _awake is None or not _awake.valid:
            _awake = PowerRequest(reason)
        if _awake.valid:
            ok = _awake.set(display=display, system=system)
        else:
            fns = _require("SetThreadExecutionState")
            if fns is None:
                return False
            flags = (_ES_DISPLAY_REQUIRED if display else 0) | (_ES_SYSTEM_REQUIRED if system else 0)
            ok = bool(fns[0](_ES_CONTINUOUS | flags))
            _awake_fallback_flags = flags if ok else 0
            _log.info("keep-awake through SetThreadExecutionState (power requests unavailable): ok=%s", ok)
    _ensure_atexit()
    return ok


@_failsoft(lambda: False)
def release_keep_awake() -> bool:
    """Release what :func:`keep_awake` holds (True also when nothing was held)."""
    global _awake, _awake_fallback_flags
    with _state_lock:
        if _awake is not None:
            _awake.close()
            _awake = None
        if _awake_fallback_flags:
            fns = _require("SetThreadExecutionState")
            if fns is not None:
                fns[0](_ES_CONTINUOUS)
            _awake_fallback_flags = 0
    return True


@_failsoft(lambda: None)
def execution_state() -> int | None:
    """The machine's current execution-state flags (``0x1`` system required, ``0x2`` display required), or None.

    Reflects every process's power requests, so it confirms that :func:`keep_awake` is in force (it may also show
    another program's request, e.g. a playing video).
    """
    fns = _require("CallNtPowerInformation")
    if fns is None:
        return None
    value = _ULONG(0)
    status = fns[0](_SYSTEM_EXECUTION_STATE, None, 0, ctypes.byref(value), ctypes.sizeof(value))
    if status != 0:
        _warn("SystemExecutionState", "CallNtPowerInformation(SystemExecutionState) failed (status 0x%08x)",
              status & 0xFFFFFFFF)
        return None
    return int(value.value)


# ------------------------------------------------------------------------------------------------------------ CPU sets
@dataclass(frozen=True, slots=True)
class CpuSet:
    """One logical processor as Windows describes it to the scheduler (``SYSTEM_CPU_SET_INFORMATION``)."""

    id: int  #: CPU set id (what the CPU-set APIs take; 256.. on the kiosk PC)
    group: int
    logical_index: int  #: logical processor number within the group
    core_index: int
    llc_index: int  #: last-level-cache group
    numa_node: int
    efficiency_class: int  #: higher = faster and less power-efficient (performance cores on a hybrid CPU)
    scheduling_class: int
    parked: bool
    allocated: bool  #: reserved by some process for its exclusive use
    allocated_to_this_process: bool
    realtime: bool


@dataclass(frozen=True, slots=True)
class CpuLayout:
    """The processor layout of this machine. Empty when it cannot be read."""

    sets: tuple[CpuSet, ...] = ()

    @property
    def logical_count(self) -> int:
        """Number of logical processors."""
        return len(self.sets)

    @property
    def core_count(self) -> int:
        """Number of physical cores."""
        return len({(s.group, s.core_index) for s in self.sets})

    @property
    def hybrid(self) -> bool:
        """True when the processors come in more than one efficiency class (P-cores and E-cores)."""
        return len({s.efficiency_class for s in self.sets}) > 1

    @property
    def performance_ids(self) -> tuple[int, ...]:
        """CPU set ids of the fastest efficiency class (every id on a non-hybrid CPU)."""
        if not self.sets:
            return ()
        top = max(s.efficiency_class for s in self.sets)
        return tuple(s.id for s in self.sets if s.efficiency_class == top)

    @property
    def efficiency_ids(self) -> tuple[int, ...]:
        """CPU set ids of every slower efficiency class (empty on a non-hybrid CPU)."""
        if not self.sets:
            return ()
        top = max(s.efficiency_class for s in self.sets)
        return tuple(s.id for s in self.sets if s.efficiency_class != top)

    @property
    def performance_cores(self) -> int:
        """Physical cores in the fastest class."""
        ids = set(self.performance_ids)
        return len({(s.group, s.core_index) for s in self.sets if s.id in ids})

    @property
    def efficiency_cores(self) -> int:
        """Physical cores in the slower classes."""
        ids = set(self.efficiency_ids)
        return len({(s.group, s.core_index) for s in self.sets if s.id in ids})

    def logical_indices(self, ids: Sequence[int]) -> tuple[int, ...]:
        """Logical processor numbers of the given CPU set ids."""
        wanted = set(ids)
        return tuple(s.logical_index for s in self.sets if s.id in wanted)

    def summary(self) -> str:
        """``"4P+4E cores, 8 logical"`` on a hybrid CPU, ``"8 cores, 16 logical"`` otherwise."""
        if not self.sets:
            return "unknown"
        if self.hybrid:
            return f"{self.performance_cores}P+{self.efficiency_cores}E cores, {self.logical_count} logical"
        return f"{self.core_count} cores, {self.logical_count} logical"

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready description for logs and the diagnostics page."""
        return {
            "summary": self.summary(), "logical": self.logical_count, "cores": self.core_count,
            "hybrid": self.hybrid, "performance_ids": list(self.performance_ids),
            "efficiency_ids": list(self.efficiency_ids),
            "performance_lp": list(self.logical_indices(self.performance_ids)),
            "efficiency_lp": list(self.logical_indices(self.efficiency_ids)),
            "parked_lp": [s.logical_index for s in self.sets if s.parked],
        }


@_failsoft(CpuLayout)
def cpu_layout() -> CpuLayout:
    """Read the processor layout (``GetSystemCpuSetInformation``); an empty layout when unavailable."""
    fns = _require("GetSystemCpuSetInformation")
    if fns is None:
        return CpuLayout()
    need = _ULONG(0)
    fns[0](None, 0, ctypes.byref(need), None, 0)
    if need.value == 0:
        _warn("GetSystemCpuSetInformation", "GetSystemCpuSetInformation reported no data (error %d)", _last_error())
        return CpuLayout()
    buffer = (ctypes.c_ubyte * need.value)()
    if not fns[0](buffer, need.value, ctypes.byref(need), None, 0):
        _warn("GetSystemCpuSetInformation", "GetSystemCpuSetInformation failed (error %d)", _last_error())
        return CpuLayout()
    sets: list[CpuSet] = []
    offset = 0
    header = ctypes.sizeof(_SystemCpuSetInformation)
    while offset + 8 <= need.value:
        size, kind = struct.unpack_from("<II", buffer, offset)
        if size == 0:
            break
        if kind == 0 and offset + header <= need.value:  # CpuSetInformation
            info = _SystemCpuSetInformation.from_buffer(buffer, offset)
            flags = int(info.AllFlags)
            sets.append(CpuSet(
                id=int(info.Id), group=int(info.Group), logical_index=int(info.LogicalProcessorIndex),
                core_index=int(info.CoreIndex), llc_index=int(info.LastLevelCacheIndex),
                numa_node=int(info.NumaNodeIndex), efficiency_class=int(info.EfficiencyClass),
                scheduling_class=int(info.SchedulingClass), parked=bool(flags & 0x1), allocated=bool(flags & 0x2),
                allocated_to_this_process=bool(flags & 0x4), realtime=bool(flags & 0x8),
            ))
        offset += size
    return CpuLayout(tuple(sets))


def _cpu_set_array(ids: Sequence[int] | None) -> tuple[Any, int] | None:
    """``(array, count)`` for the CPU-set APIs, or None (logged) when an id is not a CPU set of this machine."""
    if not ids:
        return None, 0
    known = {s.id for s in cpu_layout().sets}
    wanted = [int(i) for i in ids]
    unknown = [i for i in wanted if i not in known]
    if unknown:
        _warn("cpu_set_ids", "not CPU set ids of this machine: %s (known: %s)", unknown, sorted(known))
        return None
    return (_ULONG * len(wanted))(*wanted), len(wanted)


def _read_cpu_sets(getter: Any, handle: int) -> list[int] | None:
    count = _ULONG(0)
    buffer = (_ULONG * 256)()
    if not getter(handle, buffer, 256, ctypes.byref(count)):
        _warn("GetCpuSets", "reading CPU sets failed (error %d)", _last_error())
        return None
    return [int(buffer[i]) for i in range(min(count.value, 256))]


@_failsoft(lambda: None)
def process_cpu_sets() -> list[int] | None:
    """The default CPU sets of this process (empty = no preference, run anywhere), or None."""
    fns = _require("GetCurrentProcess", "GetProcessDefaultCpuSets")
    if fns is None:
        return None
    return _read_cpu_sets(fns[1], fns[0]())


@_failsoft(lambda: False)
def set_process_cpu_sets(ids: Sequence[int] | None) -> bool:
    """Prefer the given CPU set ids for every thread of this process without its own choice (``None`` / empty
    clears the preference). Soft affinity: Windows may still use other processors when these are busy.
    """
    array = _cpu_set_array(ids)
    if array is None:
        return False
    fns = _require("GetCurrentProcess", "SetProcessDefaultCpuSets")
    if fns is None:
        return False
    before = process_cpu_sets()
    if before is not None:
        _remember("cpu_sets", before)
    if not fns[1](fns[0](), array[0], array[1]):
        _warn("SetProcessDefaultCpuSets", "SetProcessDefaultCpuSets(%s) failed (error %d)", ids, _last_error())
        return False
    _ensure_atexit()
    return True


@_failsoft(lambda: None)
def thread_cpu_sets() -> list[int] | None:
    """The CPU sets selected for the calling thread (empty = follows the process default), or None."""
    fns = _require("GetCurrentThread", "GetThreadSelectedCpuSets")
    if fns is None:
        return None
    return _read_cpu_sets(fns[1], fns[0]())


@_failsoft(lambda: False)
def set_thread_cpu_sets(ids: Sequence[int] | None) -> bool:
    """Prefer the given CPU set ids for the calling thread (``None`` / empty clears the preference)."""
    array = _cpu_set_array(ids)
    if array is None:
        return False
    fns = _require("GetCurrentThread", "SetThreadSelectedCpuSets")
    if fns is None:
        return False
    if not fns[1](fns[0](), array[0], array[1]):
        _warn("SetThreadSelectedCpuSets", "SetThreadSelectedCpuSets(%s) failed (error %d)", ids, _last_error())
        return False
    return True


@_failsoft(lambda: False)
def prefer_performance_cores(scope: Literal["thread", "process"] = "thread") -> bool:
    """Prefer the performance cores for the calling thread (default) or the whole process.

    On a CPU without efficiency classes this clears the preference (every core is a performance core). A test
    measure, not a default: OpenVINO has its own core-type hints, and halving the cores can cost throughput (R6).
    """
    layout = cpu_layout()
    ids = layout.performance_ids if layout.hybrid else ()
    if not layout.sets:
        return False
    return set_process_cpu_sets(ids) if scope == "process" else set_thread_cpu_sets(ids)


@_failsoft(lambda: False)
def prefer_efficiency_cores(scope: Literal["thread", "process"] = "thread") -> bool:
    """Prefer the efficiency cores (background work such as logging or database writes). False on a non-hybrid CPU."""
    layout = cpu_layout()
    if not layout.hybrid:
        return False
    ids = layout.efficiency_ids
    return set_process_cpu_sets(ids) if scope == "process" else set_thread_cpu_sets(ids)


# ======================================================================================================= threads
#: Relative thread priority levels accepted by :func:`set_thread_priority`.
THREAD_PRIORITIES: dict[str, int] = {
    "idle": -15, "lowest": -2, "below_normal": -1, "normal": 0, "above_normal": 1, "highest": 2, "time_critical": 15,
}
_THREAD_PRIORITY_ERROR_RETURN = 0x7FFFFFFF


def _thread_level(level: str | int) -> int | None:
    if isinstance(level, bool):
        return None
    if isinstance(level, int):
        return level if level in THREAD_PRIORITIES.values() else None
    return THREAD_PRIORITIES.get(_normal_name(level))


@_failsoft(lambda: None)
def get_thread_priority() -> int | None:
    """The calling thread's relative priority (-15 .. 15, see ``THREAD_PRIORITIES``), or None."""
    fns = _require("GetCurrentThread", "GetThreadPriority")
    if fns is None:
        return None
    value = fns[1](fns[0]())
    if value == _THREAD_PRIORITY_ERROR_RETURN:
        _warn("GetThreadPriority", "GetThreadPriority failed (error %d)", _last_error())
        return None
    return int(value)


@_failsoft(lambda: False)
def set_thread_priority(level: str | int) -> bool:
    """Set the calling thread's priority: ``"above_normal"`` / ``"highest"`` for capture and render threads,
    ``"below_normal"`` for background work. Names or the numeric levels of ``THREAD_PRIORITIES``.
    """
    value = _thread_level(level)
    if value is None:
        _warn("thread_level", "unknown thread priority %r", level)
        return False
    fns = _require("GetCurrentThread", "SetThreadPriority")
    if fns is None:
        return False
    if not fns[1](fns[0](), value):
        _warn("SetThreadPriority", "SetThreadPriority(%s) failed (error %d)", level, _last_error())
        return False
    return True


@contextmanager
def thread_priority(level: str | int) -> Iterator[bool]:
    """``with thread_priority("highest") as ok:`` - raise the calling thread for a block, then restore it."""
    previous = get_thread_priority()
    ok = set_thread_priority(level)
    try:
        yield ok
    finally:
        if ok and previous is not None:
            set_thread_priority(previous)


@_failsoft(lambda: None)
def thread_scheduling_priority() -> dict[str, int] | None:
    """The calling thread's kernel scheduling priority, or None. For diagnostics and tests.

    ``{"current": 1..31, "increment": n}``: ``current`` is the dynamic priority the scheduler uses now (process
    base + thread level + temporary boosts; MMCSS lifts it to 16-26), ``increment`` the thread's base priority
    relative to its process (what ``THREAD_BASIC_INFORMATION.BasePriority`` holds: 0 for a normal thread, 2 at
    ``"highest"``, about 4 under MMCSS "Games" in a HIGH process).
    """
    fns = _require("GetCurrentThread", "NtQueryInformationThread")
    if fns is None:
        return None
    info = _ThreadBasicInformation()
    status = fns[1](fns[0](), 0, ctypes.byref(info), ctypes.sizeof(info), None)
    if status != 0:
        _warn("NtQueryInformationThread", "NtQueryInformationThread failed (status 0x%08x)", status & 0xFFFFFFFF)
        return None
    return {"current": int(info.Priority), "increment": int(info.BasePriority)}


@_failsoft(lambda: False)
def set_thread_high_qos(enabled: bool = True) -> bool:
    """Opt the calling thread out of execution-speed throttling (``enabled=True``) or give the decision back to
    Windows. Usually unnecessary after :func:`set_high_qos`; useful for a thread of a process that is not tuned.
    """
    fns = _require("GetCurrentThread", "SetThreadInformation")
    if fns is None:
        return False
    state = _PowerThrottlingState(1, _THROTTLE_EXECUTION_SPEED if enabled else 0, 0)
    if not fns[1](fns[0](), _THREAD_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
        _warn("SetThreadInformation", "SetThreadInformation(ThreadPowerThrottling) failed (error %d)", _last_error())
        return False
    return True


# ------------------------------------------------------------------------------------------------------------- MMCSS
#: MMCSS tasks registered on Windows 11 (``HKLM\...\Multimedia\SystemProfile\Tasks``; read in R6).
MMCSS_TASKS: tuple[str, ...] = (
    "Audio", "Capture", "DisplayPostProcessing", "Distribution", "Games", "Playback", "Pro Audio", "Window Manager",
)
#: Relative priorities within an MMCSS task (``AVRT_PRIORITY``).
MMCSS_PRIORITIES: dict[str, int] = {"very_low": -2, "low": -1, "normal": 0, "high": 1, "critical": 2}


class MmcssRegistration:
    """Register the calling thread with the Multimedia Class Scheduler for a block::

        with win.MmcssRegistration("Capture") as mm:
            if not mm.active: ...   # degraded: ran without MMCSS

    Measured on the kiosk PC (R6): kernel priority 13 -> Games 17-18, Playback 18, Capture 20, Pro Audio 24, back
    on exit. MMCSS reserves ``SystemResponsiveness`` (20 %) of the CPU for others and drops a thread that exhausts
    its share to priority 1-7, so use it only for short periodic threads (capture callback, present, audio) - never
    for CPU-bound inference. Enter and exit on the same thread.
    """

    def __init__(self, task: str = "Games", priority: str = "normal") -> None:
        self.task = str(task)
        self.priority = _normal_name(priority)
        self.active = False
        self.task_index = 0
        self._handle: int | None = None
        self._thread_id: int | None = None

    def register(self) -> bool:
        """Join the task now. True if the calling thread is registered."""
        try:
            if self._handle is not None:
                return True
            fns = _require("AvSetMmThreadCharacteristicsW", "AvSetMmThreadPriority")
            if fns is None:
                return False
            index = _DWORD(0)
            handle = fns[0](self.task, ctypes.byref(index))
            if not handle:
                _warn(f"mmcss:{self.task}", "MMCSS registration for task %r failed (error %d)", self.task,
                      _last_error())
                return False
            self._handle, self.task_index = handle, int(index.value)
            self._thread_id = threading.get_ident()
            self.active = True
            level = MMCSS_PRIORITIES.get(self.priority)
            if level is None:
                _warn("mmcss_priority", "unknown MMCSS priority %r; keeping normal", self.priority)
            elif level != 0 and not fns[1](handle, level):
                _warn("AvSetMmThreadPriority", "AvSetMmThreadPriority(%s) failed (error %d)", self.priority,
                      _last_error())
            return True
        except Exception as exc:
            _warn("exc:mmcss", "MMCSS registration failed: %r", exc)
            return False

    def revert(self) -> bool:
        """Leave the task (idempotent). True if the thread is no longer registered."""
        try:
            if self._handle is None:
                return True
            if self._thread_id is not None and self._thread_id != threading.get_ident():
                _warn("mmcss_thread", "MMCSS registration reverted from a different thread than it was made on")
            fns = _require("AvRevertMmThreadCharacteristics")
            ok = bool(fns[0](self._handle)) if fns is not None else False
            if not ok:
                _warn("AvRevertMmThreadCharacteristics", "AvRevertMmThreadCharacteristics failed (error %d)",
                      _last_error())
            return ok
        except Exception as exc:
            _warn("exc:mmcss_revert", "MMCSS revert failed: %r", exc)
            return False
        finally:
            self._handle = None
            self.active = False

    def __enter__(self) -> MmcssRegistration:
        self.register()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.revert()


def mmcss_thread(task: str = "Games", priority: str = "normal") -> MmcssRegistration:
    """``with mmcss_thread("Capture"):`` - see :class:`MmcssRegistration`."""
    return MmcssRegistration(task, priority)


# ======================================================================================================= windows
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SW_RESTORE = 9

_IID_IPROPERTYSTORE = "886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"
#: PKEY_EdgeGesture_DisableTouchWhenFullscreen (propsys.h): formatID and property id.
_PKEY_EDGE_GESTURE = ("32CE38B2-2C9A-41B1-9BC5-B3784394AA44", 2)
_VT_I4 = 3
_VT_BOOL = 11
_VT_UI4 = 19
_VT_LPWSTR = 31
_COINIT_APARTMENTTHREADED = 0x2
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106


_POINTER_LIMIT = 1 << (8 * ctypes.sizeof(ctypes.c_void_p))


def _as_hwnd(hwnd: Any) -> int | None:
    """``hwnd`` as a positive pointer-sized int (``int(QWindow.winId())`` works), else None."""
    if isinstance(hwnd, bool):
        return None
    try:
        value = int(hwnd)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if 0 < value < _POINTER_LIMIT else None


def _window(hwnd: Any, what: str) -> int | None:
    """``hwnd`` as an int if it names an existing window, else None (logged)."""
    fns = _require("IsWindow")
    if fns is None:
        return None
    value = _as_hwnd(hwnd)
    if value is None or not fns[0](value):
        _warn(f"hwnd:{what}", "%s: %r is not a window handle", what, hwnd)
        return None
    return value


@_failsoft(lambda: False)
def set_topmost(hwnd: Any, on: bool = True) -> bool:
    """Keep a window above all non-topmost windows (``on=True``) or release it, without activating or moving it.

    True only if the window's state now matches the request: Windows may accept the call and still ignore it when
    the process has no foreground rights at that moment (another application is in front and this process was not
    started by it). The kiosk app owns the foreground, so apply it again after the window has been activated.
    """
    window = _window(hwnd, "set_topmost")
    fns = _require("SetWindowPos", "GetWindowLongPtrW")
    if window is None or fns is None:
        return False
    after = ctypes.c_void_p(_HWND_TOPMOST if on else _HWND_NOTOPMOST)
    if not fns[0](window, after, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE):
        _warn("SetWindowPos", "SetWindowPos(topmost=%s) failed (error %d)", on, _last_error())
        return False
    if bool(fns[1](window, _GWL_EXSTYLE) & _WS_EX_TOPMOST) != bool(on):
        _warn("topmost_ignored", "Windows ignored topmost=%s for window %#x (no foreground rights right now)", on,
              window)
        return False
    return True


@_failsoft(lambda: None)
def is_topmost(hwnd: Any) -> bool | None:
    """True if the window is topmost, None if it is not a window."""
    window = _window(hwnd, "is_topmost")
    fns = _require("GetWindowLongPtrW")
    if window is None or fns is None:
        return None
    return bool(fns[0](window, _GWL_EXSTYLE) & _WS_EX_TOPMOST)


@_failsoft(lambda: False)
def bring_to_front(hwnd: Any) -> bool:
    """Restore a minimised window and ask for the foreground. Windows grants it only to the foreground process or
    one it allowed (a second launch calls :func:`allow_foreground` for the first; :class:`SingleInstance` does).
    """
    window = _window(hwnd, "bring_to_front")
    fns = _require("IsIconic", "ShowWindow", "SetForegroundWindow", "BringWindowToTop")
    if window is None or fns is None:
        return False
    if fns[0](window):
        fns[1](window, _SW_RESTORE)
    ok = bool(fns[2](window))
    fns[3](window)
    if not ok:
        _warn("SetForegroundWindow", "SetForegroundWindow was refused (foreground lock)")
    return ok


@_failsoft(lambda: False)
def allow_foreground(pid: int) -> bool:
    """Let process ``pid`` take the foreground (works only while the calling process may itself set it)."""
    fns = _require("AllowSetForegroundWindow")
    if fns is None:
        return False
    target = int(pid)
    if target <= 0:
        _warn("allow_foreground_pid", "allow_foreground: invalid pid %r", pid)
        return False
    return bool(fns[0](target))


@_failsoft(lambda: None)
def is_window_hung(hwnd: Any) -> bool | None:
    """True if the window has not processed messages for about 5 s (``IsHungAppWindow``); None if not a window.

    A zero-cooperation hang check for the supervisor (R6 section 6), complementary to heartbeats.
    """
    window = _window(hwnd, "is_window_hung")
    fns = _require("IsHungAppWindow")
    if window is None or fns is None:
        return None
    return bool(fns[0](window))


@_failsoft(list)
def process_windows(pid: int | None = None, *, visible_only: bool = True) -> list[int]:
    """Top-level window handles owned by process ``pid`` (default: this process), visible ones only by default."""
    fns = _require("EnumWindows", "GetWindowThreadProcessId", "IsWindowVisible")
    if fns is None:
        return []
    target = os.getpid() if pid is None else int(pid)
    found: list[int] = []
    owner = _DWORD(0)

    def visit(hwnd: int | None, _lparam: int) -> int:
        try:
            if hwnd:
                fns[1](hwnd, ctypes.byref(owner))
                if owner.value == target and (not visible_only or fns[2](hwnd)):
                    found.append(int(hwnd))
        except Exception:  # never let an exception cross the native callback
            pass
        return 1

    callback = _WNDENUMPROC(visit)
    fns[0](callback, 0)
    return found


@_failsoft(lambda: False)
def set_cursor_visible(visible: bool, hwnd: Any = None) -> bool:
    """Show or hide the mouse pointer over the windows of the **calling thread** (call it on the GUI thread).

    Windows keeps a per-thread display counter (``ShowCursor``: shown while it is >= 0). This settles it exactly at
    the boundary - 0 to show, -1 to hide - so repeated calls are idempotent and one call always undoes the other.
    With ``hwnd`` the call is refused (False, logged) unless that window belongs to the calling thread, because the
    counter of another thread cannot be changed from here. In a Qt application
    ``QGuiApplication.setOverrideCursor`` with a blank cursor does the same from Qt's side.
    """
    fns = _require("ShowCursor")
    if fns is None:
        return False
    if hwnd is not None:
        window = _window(hwnd, "set_cursor_visible")
        owner = _require("GetWindowThreadProcessId", "GetCurrentThreadId")
        if window is None or owner is None:
            return False
        if owner[0](window, None) != owner[1]():
            _warn("cursor_thread", "set_cursor_visible: window %#x belongs to another thread; call this on the "
                  "thread that owns it (the GUI thread)", window)
            return False
    show = fns[0]
    target = 0 if visible else -1
    count = int(show(bool(visible)))  # every ShowCursor call moves the counter by one; there is no pure read
    for _ in range(128):
        if count == target:
            return True
        count = int(show(count < target))
    _warn("ShowCursor", "cursor display counter did not settle (now %d)", count)
    return False


def hide_cursor(hwnd: Any = None) -> bool:
    """Hide the mouse pointer over the calling thread's windows (``hwnd``: one of them). See
    :func:`set_cursor_visible`."""
    return set_cursor_visible(False, hwnd)


def show_cursor(hwnd: Any = None) -> bool:
    """Show the mouse pointer over the calling thread's windows (``hwnd``: one of them). See
    :func:`set_cursor_visible`."""
    return set_cursor_visible(True, hwnd)


def _com_call(pointer: int, index: int, restype: Any, *argtypes: Any) -> Any:
    """Method ``index`` of the COM vtable of ``pointer`` as a callable taking ``(pointer, *args)``."""
    vtable = ctypes.cast(ctypes.c_void_p(pointer), ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return prototype(vtable[index])


@contextmanager
def _window_property_store(window: int) -> Iterator[int | None]:
    """The ``IPropertyStore`` of a window (released afterwards), or None."""
    fns = _require("CoInitializeEx", "CoUninitialize", "SHGetPropertyStoreForWindow")
    if fns is None:
        yield None
        return
    hr = int(fns[0](None, _COINIT_APARTMENTTHREADED))
    balance = hr in (0, 1)  # S_OK / S_FALSE must be matched by CoUninitialize; RPC_E_CHANGED_MODE must not
    if hr not in (0, 1, _RPC_E_CHANGED_MODE):
        _warn("CoInitializeEx", "CoInitializeEx failed (0x%08x)", hr & 0xFFFFFFFF)
    store = ctypes.c_void_p()
    iid = _guid(_IID_IPROPERTYSTORE)
    try:
        hr = int(fns[2](window, ctypes.byref(iid), ctypes.byref(store)))
        if hr < 0 or not store.value:
            _warn("SHGetPropertyStoreForWindow", "SHGetPropertyStoreForWindow failed (0x%08x)", hr & 0xFFFFFFFF)
            yield None
            return
        try:
            yield int(store.value)
        finally:
            _com_call(store.value, 2, _ULONG)(store.value)  # IUnknown::Release
    finally:
        if balance:
            fns[1]()


def _edge_gesture_key() -> _PropertyKey:
    key = _PropertyKey()
    key.fmtid = _guid(_PKEY_EDGE_GESTURE[0])
    key.pid = _PKEY_EDGE_GESTURE[1]
    return key


@_failsoft(lambda: False)
def disable_edge_gestures(hwnd: Any, disable: bool = True) -> bool:
    """Stop edge swipes (Action Center, task view, app bar) from invoking system UI while this window is active
    and full-screen (``System.EdgeGesture.DisableTouchWhenFullscreen``). ``disable=False`` allows them again.

    Window-scoped and gone with the window; the machine-wide equivalent is the ``AllowEdgeSwipe`` policy, applied
    only at handover (R6 section 7.3).
    """
    window = _window(hwnd, "disable_edge_gestures")
    if window is None:
        return False
    with _window_property_store(window) as store:
        if store is None:
            return False
        key = _edge_gesture_key()
        value = _PropVariant()
        value.vt = _VT_BOOL
        value.value.boolVal = -1 if disable else 0  # VARIANT_TRUE / VARIANT_FALSE
        set_value = _com_call(store, 6, _LONG, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_PropVariant))
        hr = int(set_value(store, ctypes.byref(key), ctypes.byref(value)))
        if hr < 0:
            _warn("EdgeGesture", "setting the edge-gesture property failed (0x%08x)", hr & 0xFFFFFFFF)
            return False
        return True


@_failsoft(lambda: None)
def edge_gestures_disabled(hwnd: Any) -> bool | None:
    """True if :func:`disable_edge_gestures` is in force for the window, False if not, None if unknown."""
    window = _window(hwnd, "edge_gestures_disabled")
    if window is None:
        return None
    with _window_property_store(window) as store:
        if store is None:
            return None
        key = _edge_gesture_key()
        value = _PropVariant()
        get_value = _com_call(store, 5, _LONG, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_PropVariant))
        hr = int(get_value(store, ctypes.byref(key), ctypes.byref(value)))
        if hr < 0:
            _warn("EdgeGestureGet", "reading the edge-gesture property failed (0x%08x)", hr & 0xFFFFFFFF)
            return None
        try:
            # The shell keeps window properties as text in an atom: a VARIANT_TRUE written comes back as the
            # string "-1" (with S_FALSE), FALSE as "0". Accept the typed forms as well.
            if value.vt == _VT_BOOL:
                return value.value.boolVal != 0
            if value.vt in (_VT_I4, _VT_UI4):
                return value.value.lVal != 0
            if value.vt == _VT_LPWSTR and value.value.pointer:
                text = ctypes.wstring_at(value.value.pointer).strip().lower()
                return text not in ("", "0", "false")
            return False
        finally:
            clear = _api("PropVariantClear")
            if clear is not None:
                clear(ctypes.byref(value))


# ================================================================================================ single instance
_MAILBOX_SIZE = 4096
_MAILBOX_HEADER = struct.Struct("<IIIII")  # magic, version, primary pid, bytes used, message sequence
_MAILBOX_DATA = 64
_MAILBOX_MAGIC = 0x424C4E4F  # "ONLB"
_MAILBOX_VERSION = 1
_MAX_MESSAGE_BYTES = 1024
#: What a later launch says when it has nothing more specific to say.
DEFAULT_MESSAGE = "activate"


def _instance_names(name: str, scope: str) -> tuple[str, str, str, str]:
    clean = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:64] or "posekiosk"
    prefix = "Global\\" if scope == "global" else "Local\\"
    base = f"{prefix}POSEKIOSK.{clean}"
    return clean, base + ".instance", base + ".signal", base + ".mailbox"


def _encode_message(message: str) -> bytes:
    text = " ".join(str(message).split()) or DEFAULT_MESSAGE  # one line, no control characters
    data = text.encode("utf-8")[:_MAX_MESSAGE_BYTES]
    return data.decode("utf-8", "ignore").encode("utf-8")  # never cut a character in half


def _open_mailbox(tagname: str) -> mmap.mmap | None:
    try:
        return mmap.mmap(-1, _MAILBOX_SIZE, tagname=tagname)
    except (OSError, ValueError, TypeError) as exc:
        _warn("mailbox", "single-instance mailbox %s unavailable: %r", tagname, exc)
        return None


def _mailbox_header(box: mmap.mmap) -> tuple[int, int, int, int, int]:
    return _MAILBOX_HEADER.unpack_from(box, 0)


def _pid_alive(pid: int) -> bool:
    """True if process ``pid`` is running (or cannot be checked); False if it does not exist or has exited."""
    fns = _require("OpenProcess", "WaitForSingleObject")
    if fns is None or pid <= 0:
        return fns is None
    handle = fns[0](_SYNCHRONIZE, False, pid)
    if not handle:
        return _last_error() == _ERROR_ACCESS_DENIED  # exists, but not ours to wait on
    try:
        return fns[1](handle, 0) == _WAIT_TIMEOUT
    finally:
        _close(handle)


class SingleInstance:
    """One instance per name and Windows session, with a way for later launches to signal the first one.

    The guard is a named mutex (``Local\\POSEKIOSK.<name>.instance``): it exists exactly as long as the primary
    process holds its handle, so a crash never leaves a stale lock. The primary also owns an auto-reset event
    and a 4 KB shared-memory mailbox; :meth:`signal` (or :func:`signal_instance` from any process) appends a
    one-line UTF-8 message under the mutex, lets the primary take the foreground (``AllowSetForegroundWindow``)
    and sets the event. The primary receives messages on a listener thread (:meth:`listen`) or by polling
    (:meth:`poll_messages`).

    Fail-open: if the operating-system objects cannot be created, ``available`` is False, ``already_running`` is
    False and the process carries on as if it were alone - a kiosk that might run twice is better than one that
    never starts. Decide with ``already_running``, never with ``primary`` alone. Typical second-launch logic::

        guard = SingleInstance("supervisor")
        if guard.already_running and not guard.signal("activate") and not guard.acquire():
            ...  # still not ours: the other instance is alive but did not answer; exit anyway

    ``scope="local"`` (default) is one instance per logon session. ``scope="global"`` spans sessions, but its
    mailbox needs ``SeCreateGlobalPrivilege``; without it the guard still works and signals cannot be confirmed.
    """

    def __init__(self, name: str, *, scope: Literal["local", "global"] = "local", acquire: bool = True) -> None:
        self.scope: Literal["local", "global"] = "global" if scope == "global" else "local"
        self.name, self._mutex_name, self._event_name, self._mailbox_name = _instance_names(name, self.scope)
        self.available = False  #: the guard could be created (False = fail-open)
        self.primary = False  #: this process holds the guard
        self.already_running = False  #: another process holds the guard
        self._mutex: int | None = None
        self._event: int | None = None
        self._stop: int | None = None
        self._mailbox: mmap.mmap | None = None
        self._thread: threading.Thread | None = None
        self._callback: Callable[[str], None] | None = None
        self._queue: deque[str] = deque(maxlen=64)
        self._lock = threading.RLock()
        if acquire:
            self.acquire()

    # ------------------------------------------------------------------ primary side
    def acquire(self) -> bool:
        """Try to become the primary instance. True if this process now holds the guard."""
        try:
            with self._lock:
                if self.primary:
                    return True
                fns = _require("CreateMutexW", "CreateEventW")
                if fns is None:
                    self.available = False
                    return False
                handle = fns[0](None, False, self._mutex_name)
                error = _last_error()
                if not handle:
                    _warn("CreateMutexW", "single-instance guard %s unavailable (error %d); continuing unguarded",
                          self._mutex_name, error)
                    self.available = False
                    return False
                self.available = True
                if error == _ERROR_ALREADY_EXISTS:
                    _close(handle)  # hold nothing: the name must vanish with the primary
                    self.already_running = True
                    self.primary = False
                    _log.info("another instance of %r is running in this session", self.name)
                    return False
                self._mutex = handle
                self.primary = True
                self.already_running = False
                self._open_channel(fns[1])
                atexit.register(self.release)
                _log.info("single-instance guard %r acquired (pid %d)", self.name, os.getpid())
                return True
        except Exception as exc:
            _warn("exc:SingleInstance.acquire", "single-instance guard failed: %r; continuing unguarded", exc)
            return False

    def _open_channel(self, create_event: Any) -> None:
        self._event = create_event(None, False, False, self._event_name) or None  # auto-reset
        if self._event is None:
            _warn("CreateEventW", "single-instance signal event unavailable (error %d)", _last_error())
        self._stop = create_event(None, True, False, None) or None  # manual-reset, unnamed
        self._mailbox = _open_mailbox(self._mailbox_name)
        if self._mailbox is not None:
            _MAILBOX_HEADER.pack_into(self._mailbox, 0, 0, _MAILBOX_VERSION, os.getpid(), 0, 0)
            struct.pack_into("<I", self._mailbox, 0, _MAILBOX_MAGIC)  # magic last: the header is now complete

    def listen(self, callback: Callable[[str], None] | None = None) -> bool:
        """Start a daemon thread that receives messages from later launches (primary only).

        ``callback(message)`` runs on that thread - marshal to the GUI thread yourself (a queued Qt signal).
        Without a callback, messages are queued for :meth:`poll_messages`. True if the listener runs.
        """
        try:
            with self._lock:
                if not self.primary or self._event is None or self._stop is None:
                    return False
                self._callback = callback
                if self._thread is not None and self._thread.is_alive():
                    return True
                if not _require("WaitForMultipleObjects"):
                    return False
                self._thread = threading.Thread(target=self._listen_loop, name=f"posekiosk-instance-{self.name}",
                                                daemon=True)
                self._thread.start()
                return True
        except Exception as exc:
            _warn("exc:SingleInstance.listen", "single-instance listener failed to start: %r", exc)
            return False

    def _listen_loop(self) -> None:
        wait = _api("WaitForMultipleObjects")
        handles = (_HANDLE * 2)(self._event, self._stop)
        failures = 0
        while failures < 5:
            try:
                result = wait(2, handles, False, _INFINITE)
                if result == _WAIT_OBJECT_0:
                    for message in self._take_messages():
                        self._deliver(message)
                    continue
                if result == _WAIT_OBJECT_0 + 1:
                    return
                _warn("instance_wait", "single-instance listener wait failed (result 0x%x, error %d)", result,
                      _last_error())
            except Exception as exc:  # e.g. the guard was released while a message was being read
                _warn("exc:instance_listener", "single-instance listener error: %r", exc)
            failures += 1
            time.sleep(0.5)

    def _deliver(self, message: str) -> None:
        callback = self._callback
        if callback is None:
            self._queue.append(message)
            return
        try:
            callback(message)
        except Exception:
            _log.exception("single-instance message handler failed for %r", message)

    def _take_messages(self) -> list[str]:
        """Drain the mailbox; ``[DEFAULT_MESSAGE]`` when the event fired without a readable message."""
        messages: list[str] = []
        box, mutex = self._mailbox, self._mutex
        fns = _require("WaitForSingleObject", "ReleaseMutex")
        if box is not None and mutex is not None and fns is not None:
            if fns[0](mutex, 1000) in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                try:
                    magic, version, pid, used, sequence = _mailbox_header(box)
                    used = min(used, _MAILBOX_SIZE - _MAILBOX_DATA)
                    raw = box[_MAILBOX_DATA:_MAILBOX_DATA + used]
                    _MAILBOX_HEADER.pack_into(box, 0, magic, version, pid, 0, sequence)
                finally:
                    fns[1](mutex)
                messages = [line.decode("utf-8", "replace") for line in raw.split(b"\n") if line.strip()]
            else:
                _warn("mailbox_lock", "single-instance mailbox lock not obtained")
        return messages or [DEFAULT_MESSAGE]

    def poll_messages(self) -> list[str]:
        """Messages received since the last call, oldest first (primary only; works with or without listener)."""
        try:
            out: list[str] = []
            while self._queue:
                out.append(self._queue.popleft())
            with self._lock:
                listening = self._thread is not None and self._thread.is_alive()
                if self.primary and not listening and self._event is not None:
                    fns = _require("WaitForSingleObject")
                    if fns is not None and fns[0](self._event, 0) == _WAIT_OBJECT_0:
                        out.extend(self._take_messages())
            return out
        except Exception as exc:
            _warn("exc:poll_messages", "poll_messages failed: %r", exc)
            return []

    # ------------------------------------------------------------------ later launches
    def signal(self, message: str = DEFAULT_MESSAGE, timeout_s: float = 2.0) -> bool:
        """Send ``message`` to the primary instance (from a launch that found ``already_running``).

        True once the primary was signalled. False if there is no primary any more (it has just exited: call
        :meth:`acquire` again) or the guard is unavailable.
        """
        if self.primary:
            _warn("signal_self", "signal(): this process is the primary instance of %r", self.name)
            return False
        return signal_instance(self.name, message, scope=self.scope, timeout_s=timeout_s)

    # ------------------------------------------------------------------ teardown
    def release(self) -> None:
        """Give up the guard and stop the listener (idempotent; also registered with :mod:`atexit`)."""
        try:
            with self._lock:
                thread, self._thread = self._thread, None
                stop = self._stop
            if thread is not None and stop is not None:  # outside the lock: a message handler may still need it
                set_event = _api("SetEvent")
                if set_event is not None:
                    set_event(stop)
                if thread is not threading.current_thread():
                    thread.join(timeout=2.0)
            with self._lock:
                if self._mailbox is not None:
                    try:
                        struct.pack_into("<I", self._mailbox, 0, 0)  # late signals see "no primary"
                        self._mailbox.close()
                    except (OSError, ValueError, BufferError):
                        pass
                    self._mailbox = None
                for attr in ("_event", "_stop", "_mutex"):
                    _close(getattr(self, attr))
                    setattr(self, attr, None)
                if self.primary:
                    _log.info("single-instance guard %r released", self.name)
                self.primary = False
            try:
                atexit.unregister(self.release)
            except Exception:
                pass
        except Exception as exc:
            _warn("exc:SingleInstance.release", "single-instance release failed: %r", exc)

    def __enter__(self) -> SingleInstance:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    def __repr__(self) -> str:
        return (f"SingleInstance({self.name!r}, primary={self.primary}, already_running={self.already_running}, "
                f"available={self.available})")


@_failsoft(lambda: False)
def signal_instance(name: str, message: str = DEFAULT_MESSAGE, *, scope: Literal["local", "global"] = "local",
                    timeout_s: float = 2.0) -> bool:
    """Send a one-line message to the running primary instance ``name`` (see :class:`SingleInstance`).

    Usable from any process, guard or no guard (``python -m posekiosk.supervisor --stop`` style commands). True once
    a live primary was signalled. False if no instance of ``name`` runs in this session, if it is shutting down
    (its mailbox is closed or its process has gone), or if it cannot be reached within ``timeout_s`` - the caller
    may then try to become the primary itself.
    """
    _clean, mutex_name, event_name, mailbox_name = _instance_names(name, scope)
    fns = _require("OpenMutexW", "OpenEventW", "SetEvent", "WaitForSingleObject", "ReleaseMutex")
    if fns is None:
        return False
    open_mutex, open_event, set_event, wait, release_mutex = fns
    mutex = open_mutex(_SYNCHRONIZE | _MUTEX_MODIFY_STATE, False, mutex_name)
    if not mutex:
        _log.info("no running instance of %r to signal (error %d)", _clean, _last_error())
        return False
    event: int | None = None
    box: mmap.mmap | None = None
    try:
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while True:  # the primary creates its event and mailbox just after the mutex: allow it a moment
            if event is None:
                event = open_event(_EVENT_MODIFY_STATE, False, event_name) or None
            if box is None:
                box = _open_mailbox(mailbox_name)
            ready = box is not None and _mailbox_header(box)[0] == _MAILBOX_MAGIC
            if (event is not None and ready) or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        if event is None:
            _warn("signal_event", "instance %r runs but cannot be signalled (no event)", _clean)
            return False
        data = _encode_message(message)
        header = _mailbox_header(box) if box is not None else None
        live = header is not None and header[0] == _MAILBOX_MAGIC and _pid_alive(header[2])
        if not live:  # released (magic cleared), crashed, or never finished starting: nobody to answer
            set_event(event)  # harmless if nobody waits
            _log.info("instance %r is not answering (shutting down or without a mailbox)", _clean)
            return False
        if header is not None and box is not None:
            allow_foreground(header[2])  # only effective if this launch is in the foreground itself
            remaining_ms = int(max(0.0, deadline - time.monotonic()) * 1000) + 50
            if wait(mutex, remaining_ms) in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                try:
                    magic, version, pid, used, sequence = _mailbox_header(box)
                    if _MAILBOX_DATA + used + len(data) + 1 <= _MAILBOX_SIZE:
                        start = _MAILBOX_DATA + used
                        box[start:start + len(data) + 1] = data + b"\n"
                        _MAILBOX_HEADER.pack_into(box, 0, magic, version, pid, used + len(data) + 1,
                                                  (sequence + 1) & 0xFFFFFFFF)
                    else:
                        _warn("mailbox_full", "single-instance mailbox of %r is full; message dropped", _clean)
                finally:
                    release_mutex(mutex)
            else:
                _warn("mailbox_lock", "single-instance mailbox of %r is busy; signalling without a message", _clean)
        if not set_event(event):
            _warn("SetEvent", "signalling instance %r failed (error %d)", _clean, _last_error())
            return False
        return True
    finally:
        if box is not None:
            box.close()
        _close(event)
        _close(mutex)


# ================================================================================================ tune_process
Role = Literal["engine", "app", "supervisor"]
CpuPreference = Literal["default", "performance", "efficiency"]


@dataclass(frozen=True, slots=True)
class TuningPlan:
    """What :func:`tune_process` applies. Start from ``ROLE_PLANS[role]`` and ``dataclasses.replace`` fields."""

    priority: str = "high"  #: priority class name, or "keep" to leave it alone
    high_qos: bool = True  #: opt out of power throttling (EcoQoS) and timer-resolution throttling
    timer_ms: int | None = 1  #: system timer period to request; None = leave the timer alone
    keep_display: bool = False  #: power request: display required
    keep_system: bool = True  #: power request: system required
    cpu_sets: CpuPreference = "default"  #: soft core preference for the whole process ("default" = untouched)
    quiet_errors: bool = True  #: no blocking critical-error message boxes (see suppress_error_dialogs)
    reason: str = DEFAULT_AWAKE_REASON  #: reason shown by ``powercfg /requests``


ROLE_PLANS: dict[str, TuningPlan] = {
    "engine": TuningPlan(priority="high", timer_ms=1, keep_display=False, keep_system=True,
                         reason="POSEKIOSK kiosk engine is tracking visitors"),
    "app": TuningPlan(priority="high", timer_ms=1, keep_display=True, keep_system=True,
                      reason="POSEKIOSK kiosk is showing the visitor screen"),
    "supervisor": TuningPlan(priority="normal", timer_ms=None, keep_display=True, keep_system=True,
                             reason="POSEKIOSK kiosk supervisor keeps the kiosk on"),
}


def tune_process(role: Role | str = "engine", plan: TuningPlan | None = None) -> dict[str, Any]:
    """Apply the per-process settings for ``role`` (or an explicit ``plan``) and return a report dict for the log.

    Every step is independent and fail-soft: a refused step is listed in ``report["failed"]`` and the others
    still apply. Calling it again re-applies (only the first call's original values are kept for undo).
    :func:`restore_process` (also run at exit) undoes everything.
    """
    report: dict[str, Any] = {"role": str(role), "pid": os.getpid(), "windows": _windows_version(), "failed": []}
    try:
        chosen = plan if plan is not None else ROLE_PLANS.get(str(role))
        if chosen is None:
            _warn("role", "tune_process: unknown role %r; using the engine plan", role)
            chosen = ROLE_PLANS["engine"]
        report["plan"] = dataclasses.asdict(chosen)
        failed: list[str] = report["failed"]

        def step(name: str, ok: bool, **details: Any) -> None:
            report[name] = {"ok": bool(ok), **details}
            if not ok:
                failed.append(name)

        if _normal_name(chosen.priority) != "keep":
            before = get_priority_class()
            ok = set_priority_class(chosen.priority)
            step("priority", ok, requested=chosen.priority, before=before, after=get_priority_class())
        if chosen.high_qos:
            ok = set_high_qos(True)
            step("high_qos", ok, **(power_throttling_state() or {}))
        if chosen.quiet_errors:
            ok = suppress_error_dialogs()
            mode = get_error_mode()
            step("error_mode", ok, mode=None if mode is None else hex(mode))
        if chosen.timer_ms is not None:
            ok = request_timer_resolution(chosen.timer_ms)
            step("timer", ok, requested_ms=chosen.timer_ms, **(timer_resolution() or {}))
        if chosen.keep_display or chosen.keep_system:
            ok = keep_awake(chosen.keep_display, chosen.keep_system, chosen.reason)
            state = execution_state()
            step("keep_awake", ok, display=chosen.keep_display, system=chosen.keep_system,
                 execution_state=None if state is None else hex(state))
        layout = cpu_layout()
        cpu: dict[str, Any] = {"requested": chosen.cpu_sets, **layout.as_dict()}
        if chosen.cpu_sets == "performance":
            ok = prefer_performance_cores("process")
        elif chosen.cpu_sets == "efficiency":
            ok = prefer_efficiency_cores("process")
        else:
            ok = True
        step("cpu", ok, **cpu, process_cpu_sets=process_cpu_sets())
        report["memory_priority"] = memory_priority()
        report["ok"] = not failed
        _log.info(
            "process tuned as %s: priority=%s high_qos=%s timer_ms=%s keep_awake=%s/%s cpu=%s (%s); failed: %s",
            role, report.get("priority", {}).get("after"), chosen.high_qos, chosen.timer_ms,
            "display" if chosen.keep_display else "-", "system" if chosen.keep_system else "-", chosen.cpu_sets,
            layout.summary(), ", ".join(failed) or "none",
        )
    except Exception as exc:  # the contract: never raise into the caller
        _warn("exc:tune_process", "tune_process failed: %r", exc)
        report["ok"] = False
        report["error"] = repr(exc)
    return report


@_failsoft(lambda: False)
def restore_process() -> bool:
    """Undo every process-level change made through this module: priority class, power throttling, error mode,
    CPU sets, timer requests and keep-awake. True if every undo step succeeded. Also runs at exit.
    """
    with _state_lock:
        originals = dict(_originals)
        _originals.clear()
    ok = True
    if "priority" in originals:
        fns = _require("GetCurrentProcess", "SetPriorityClass")
        ok &= bool(fns and fns[1](fns[0](), originals["priority"]))
    if "power_throttling" in originals:
        ok &= _set_power_throttling(*originals["power_throttling"])
    if "error_mode" in originals:
        fns = _require("SetErrorMode")
        if fns is not None:
            fns[0](originals["error_mode"])
        else:
            ok = False
    if "cpu_sets" in originals:
        fns = _require("GetCurrentProcess", "SetProcessDefaultCpuSets")
        array = _cpu_set_array(originals["cpu_sets"])
        ok &= bool(fns and array is not None and fns[1](fns[0](), array[0], array[1]))
    ok &= release_timer_resolution()
    ok &= release_keep_awake()
    return bool(ok)


def _restore_at_exit() -> None:
    try:
        restore_process()
    except Exception:  # pragma: no cover - interpreter shutdown
        pass


@_failsoft(dict)
def tuning_state() -> dict[str, Any]:
    """The current per-process settings, for the diagnostics page and the health log (read-only)."""
    resolution = timer_resolution()
    state = execution_state()
    mode = get_error_mode()
    return {
        "pid": os.getpid(),
        "windows": _windows_version(),
        "priority": get_priority_class(),
        "power_throttling": power_throttling_state(),
        "memory_priority": memory_priority(),
        "error_mode": None if mode is None else hex(mode),
        "timer_ms_requested": list(_timer_periods),
        "timer": resolution,
        "keep_awake": None if _awake is None else {"display": _awake.display, "system": _awake.system},
        "execution_state": None if state is None else hex(state),
        "process_cpu_sets": process_cpu_sets(),
        "cpu": cpu_layout().as_dict(),
    }


__all__ = [
    "IS_WINDOWS", "PRIORITY_CLASSES", "THREAD_PRIORITIES", "MMCSS_TASKS", "MMCSS_PRIORITIES", "ROLE_PLANS",
    "DEFAULT_AWAKE_REASON", "DEFAULT_MESSAGE", "SEM_FAILCRITICALERRORS", "SEM_NOGPFAULTERRORBOX",
    "SEM_NOOPENFILEERRORBOX", "Role", "CpuPreference", "TuningPlan", "CpuSet", "CpuLayout", "PowerRequest",
    "MmcssRegistration", "SingleInstance",
    # process
    "tune_process", "restore_process", "tuning_state", "get_priority_class", "set_priority_class",
    "power_throttling_state", "set_high_qos", "memory_priority", "get_error_mode", "suppress_error_dialogs",
    "timer_resolution", "request_timer_resolution", "release_timer_resolution", "keep_awake", "release_keep_awake",
    "execution_state", "cpu_layout", "process_cpu_sets", "set_process_cpu_sets", "thread_cpu_sets",
    "set_thread_cpu_sets", "prefer_performance_cores", "prefer_efficiency_cores",
    # threads
    "get_thread_priority", "set_thread_priority", "thread_priority", "thread_scheduling_priority",
    "set_thread_high_qos", "mmcss_thread",
    # windows
    "set_topmost", "is_topmost", "bring_to_front", "allow_foreground", "is_window_hung", "process_windows",
    "set_cursor_visible", "hide_cursor", "show_cursor", "disable_edge_gestures", "edge_gestures_disabled",
    # single instance
    "signal_instance",
]
