"""Process supervision for the POSEKIOSK kiosk (docs/ARCHITECTURE.md section 3).

``python -m posekiosk.supervisor`` is the one process an installation starts. It runs the perception engine
(``python -m posekiosk.engine``) and the application (``python -m posekiosk.app``) as children of the same interpreter and
keeps them alive:

* **Order.** The engine starts first; the application follows once the engine has beaten for the first time (or
  ``app_start_delay_s`` later). Stopping runs the other way round, each child with a time-out, so the camera is
  released last and the application never shows "engine lost" during a planned stop.
* **Exit codes** of a child: ``0`` stops the whole kiosk (an administrator quit), ``10`` asks for a restart (no
  penalty once it ran ``restart_request_min_uptime_s``), ``11`` (the application's event loop ended without a planned
  reason) and anything else are failures. Crashes restart with exponential
  back-off (1, 2, 4 ... s, at most ``backoff_cap_s`` = 30 s), forgotten after ``healthy_reset_s`` = 5 healthy minutes.
  When the engine restarts the application restarts with it (``restart_app_with_engine``).
* **Hangs.** Children beat through :mod:`posekiosk.supervisor.heartbeat`. A child whose beating stops for
  ``watchdog_s`` (``kiosk.watchdog_s``), or that never beats within ``startup_timeout_s``, is killed and restarted
  like a crash. A pause of the supervisor itself (system suspended) is forgiven, never mistaken for a hang.
* **Maintenance.** After ``maintenance_failures`` failures of one child within ``maintenance_window_s`` everything is
  stopped and the calm notice of :mod:`posekiosk.supervisor.maintenance` replaces the application. A full restart is
  tried every ``maintenance_retry_s``; the notice goes once the kiosk has run healthily for ``maintenance_healthy_s``.
* **No orphans.** Every child runs in a Windows Job Object with KILL_ON_JOB_CLOSE, assigned while the process is still
  suspended - so not even the interpreter behind the venv launcher or a first grandchild escapes it. Whatever ends the
  supervisor (an orderly stop, a crash, Task Manager), the kernel closes the job handles and kills every process the
  children started: nothing can keep the camera open. On a normal child exit the rest of its job is killed too.
* **Environment** of a child: a fresh pipe address and key (``POSEKIOSK_IPC_ADDR``, ``POSEKIOSK_IPC_KEY``) for every start of
  the engine/app pair, the data root (``POSEKIOSK_DATA_DIR``), its heartbeat block (``POSEKIOSK_HEARTBEAT``), its role and
  the configuration overrides given to the supervisor. Console output goes to ``log\\<role>.console.log`` (rotated).
* **Stop request.** ``python -m posekiosk.supervisor --stop`` (a named event), the file ``run\\stop`` under the data root,
  Ctrl+C or Ctrl+Break in the supervisor's console, closing that console - all lead to the same orderly shutdown.
* **Health.** ``log\\health.log`` (JSON lines, rotated) and a ``health`` row in the database when :mod:`posekiosk.data`
  imports; ``run\\status.json`` once a second; ``run\\supervisor.json`` exists exactly while a supervisor runs, so
  finding one at start-up is evidence of an unclean exit (and its recorded children are checked for survivors);
  a nightly restart of the children at ``kiosk.nightly_restart_time`` once nobody is taking part.

Dependencies: the standard library and ``ctypes``; ``posekiosk.core`` paths, configuration and logging, ``posekiosk.platform``
(the supervisor's process settings) and ``posekiosk.data`` are used when they import, never required - so the supervisor
starts, and can show its notice, when everything else is broken or blocked.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import IO, Any, Protocol

from . import (
    ENV_DATA_DIR,
    ENV_DATA_ROOT,
    ENV_HEARTBEAT,
    ENV_IPC_ADDR,
    ENV_IPC_KEY,
    ENV_ROLE,
    EXIT_ALREADY_RUNNING,
    EXIT_ERROR,
    EXIT_RESTART,
    EXIT_STOP,
    EXIT_UNEXPECTED_QUIT,
)
from .heartbeat import STATE_SESSION, HeartbeatChannel, HeartbeatMonitor

_WINDOWS = os.name == "nt"
if _WINDOWS:
    import ctypes
    from ctypes import wintypes

_log = logging.getLogger(__name__)

#: The directory that contains ``posekiosk\\`` (children run there, so ``python -m posekiosk.engine`` always resolves).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: The roles the supervisor knows, in start order.
ROLES: tuple[str, ...] = ("engine", "app")
#: Exit code given to processes the supervisor kills.
KILL_EXIT_CODE = 137
STATUS_SCHEMA = "posekiosk.supervisor.status/1"
RUN_SCHEMA = "posekiosk.supervisor.run/1"

#: Names under which posekiosk.app (posekiosk/app/link.py, 2026-11-14) reads the engine pipe; it should read POSEKIOSK_IPC_ADDR /
#: POSEKIOSK_IPC_KEY like the engine. Until it does, the same values are passed under these names too.
_APP_LINK_ALIASES = ("POSEKIOSK_ENGINE_ADDRESS", "POSEKIOSK_ENGINE_AUTHKEY")
# Supervisor-only variables never pass to a child unchanged; the supervisor sets its own values.
_CHILD_PRIVATE_VARS = frozenset({ENV_HEARTBEAT, ENV_IPC_ADDR, ENV_IPC_KEY, ENV_ROLE, *_APP_LINK_ALIASES})


# ============================================================================================================ settings
def child_interpreter() -> str:
    """The supervisor's own interpreter for the children - its console twin when the supervisor runs as pythonw.exe.

    Same installation, same venv; only the subsystem differs. A child started from ``python.exe`` with
    CREATE_NO_WINDOW owns a console without a window, which every console program it starts in turn inherits; a
    ``pythonw.exe`` child has no console, so each such program would open a visible console window on the kiosk.
    """
    executable = Path(sys.executable)
    if _WINDOWS and executable.name.lower() == "pythonw.exe":
        twin = executable.with_name("python.exe")
        if twin.is_file():
            return str(twin)
    return str(executable)


@dataclass(slots=True)
class SupervisorSettings:
    """Every tunable of the supervisor. The defaults are the production values; tests shorten the times."""

    roles: tuple[str, ...] = ROLES
    #: Arguments after the interpreter, per role.
    commands: dict[str, list[str]] = field(
        default_factory=lambda: {"engine": ["-m", "posekiosk.engine"], "app": ["-m", "posekiosk.app"]}
    )
    python: str = field(default_factory=child_interpreter)  #: the supervisor's interpreter (see child_interpreter)
    cwd: str = str(PROJECT_ROOT)
    restart: bool = True  #: False: the first child exit stops everything (--no-restart)
    restart_app_with_engine: bool = True
    tick_s: float = 0.25
    backoff_base_s: float = 1.0
    backoff_cap_s: float = 30.0
    healthy_reset_s: float = 300.0  #: healthy run time after which the back-off starts again from the beginning
    watchdog_s: float = 10.0  #: heartbeat silence that counts as a hang (``kiosk.watchdog_s``)
    startup_timeout_s: float = 120.0  #: longest wait for a child's first beat; 0 = a child need never beat
    app_start_delay_s: float = 5.0  #: longest wait for the engine's first beat before the application starts
    stop_timeout_s: float = 8.0  #: orderly stop: time a child gets to exit before it is killed
    urgent_stop_timeout_s: float = 1.5  #: the same on a second stop request or when the console closes
    kill_timeout_s: float = 3.0
    restart_request_min_uptime_s: float = 5.0  #: an exit with 10 sooner than this counts as a failure
    maintenance_failures: int = 5
    maintenance_window_s: float = 180.0
    maintenance_retry_s: float = 300.0
    maintenance_healthy_s: float = 10.0
    maintenance_screen: bool = True
    maintenance_rotation_deg: int = 0  #: text rotation of the notice (``display.rotation_deg`` when numeric)
    nightly_restart_time: str = "04:00"  #: local HH:MM, "" = never (``kiosk.nightly_restart_time``)
    nightly_idle_s: float = 10.0  #: nobody may have taken part for this long before the nightly restart
    nightly_window_s: float = 3 * 3600.0  #: the nightly restart is given up for the day after this long
    status_interval_s: float = 1.0
    stall_s: float = 5.0  #: a pause of the main loop longer than this forgives heartbeat silence
    console_max_bytes: int = 2 * 1024 * 1024
    console_backups: int = 3
    health_max_bytes: int = 1024 * 1024
    health_backups: int = 5
    health_database: bool = True  #: also write health rows through posekiosk.data when it imports
    close_windows_on_stop: bool = True  #: an orderly stop also posts WM_CLOSE to the child's visible windows
    keep_awake: bool = True  #: hold "display and system required" while the supervisor runs
    #: A crashing child ends at once, without the Windows Error Reporting dialog that would otherwise keep it (and
    #: the camera) until somebody clicks. This also means no WER LocalDumps for children; switch it off when the
    #: provisioning has made WER silent (DontShowUI) and crash dumps are wanted. Native crashes still leave a Python
    #: traceback in the console log either way (PYTHONFAULTHANDLER).
    die_on_unhandled_exception: bool = True

    def validate(self) -> None:
        """Normalise and check the settings; raises ValueError for anything unusable."""
        unknown = [role for role in self.roles if role not in ROLES]
        roles = tuple(role for role in ROLES if role in self.roles)
        if unknown or not roles:
            raise ValueError(f"roles must be a non-empty subset of {ROLES}, got {tuple(self.roles)!r}")
        self.roles = roles
        for role in roles:
            command = self.commands.get(role)
            if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
                raise ValueError(f"the command for {role!r} must be a non-empty list of strings")
        positive = (
            "tick_s", "backoff_base_s", "backoff_cap_s", "watchdog_s", "stop_timeout_s", "urgent_stop_timeout_s",
            "kill_timeout_s", "maintenance_window_s", "maintenance_retry_s", "status_interval_s", "stall_s",
        )
        non_negative = (
            "healthy_reset_s", "startup_timeout_s", "app_start_delay_s", "restart_request_min_uptime_s",
            "maintenance_healthy_s", "nightly_idle_s", "nightly_window_s",
        )
        for name in positive + non_negative:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if value < 0 or (value == 0 and name in positive):
                raise ValueError(f"{name} must be {'positive' if name in positive else 'zero or more'}, got {value}")
        for name in ("maintenance_failures", "console_max_bytes", "console_backups", "health_max_bytes",
                     "health_backups"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
        parse_hhmm(self.nightly_restart_time)
        if self.maintenance_rotation_deg not in (0, 90, 180, 270):
            self.maintenance_rotation_deg = 0


def backoff_delay(failures: int, base_s: float, cap_s: float) -> float:
    """Seconds before the restart that follows failure number ``failures`` (1, 2, ...): ``base * 2**(n-1)``, capped."""
    if failures <= 0:
        return 0.0
    return float(min(cap_s, base_s * 2.0 ** min(failures - 1, 40)))


def parse_hhmm(text: str) -> tuple[int, int] | None:
    """``"04:00"`` -> ``(4, 0)``; ``""`` -> None (disabled). Raises ValueError for anything else."""
    text = (text or "").strip()
    if not text:
        return None
    hours, separator, minutes = text.partition(":")
    if not separator or not hours.isdigit() or not minutes.isdigit() or len(minutes) != 2 or len(hours) > 2:
        raise ValueError(f"expected a local time HH:MM, got {text!r}")
    hour, minute = int(hours), int(minutes)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"expected a local time HH:MM, got {text!r}")
    return hour, minute


def next_nightly(after: datetime, hhmm: str) -> datetime | None:
    """The first moment strictly after ``after`` (local, naive) at the time of day ``hhmm``; None when disabled."""
    parsed = parse_hhmm(hhmm)
    if parsed is None:
        return None
    candidate = after.replace(hour=parsed[0], minute=parsed[1], second=0, microsecond=0)
    if candidate <= after:
        candidate += timedelta(days=1)
    return candidate


def new_ipc_credentials() -> tuple[str, str]:
    """A fresh engine <-> app pipe address and authentication key (hex text, 256 random bits)."""
    token = secrets.token_hex(8)
    if _WINDOWS:
        address = f"\\\\.\\pipe\\posekiosk-ipc-{os.getpid()}-{token}"
    else:
        address = os.path.join("/tmp", f"posekiosk-ipc-{os.getpid()}-{token}.sock")
    return address, secrets.token_hex(32)


def _utc_iso(moment: float | None = None) -> str:
    stamp = datetime.fromtimestamp(time.time() if moment is None else moment, timezone.utc)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"


def _local_stamp() -> bytes:
    now = time.time()
    return (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)) + f".{int(now * 1000) % 1000:03d} ").encode()


# ===================================================================================================== Win32 helpers
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_SUSPEND_RESUME = 0x0800
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_THREAD_SUSPEND_RESUME = 0x0002
_TH32CS_SNAPTHREAD = 0x00000004
_WAIT_OBJECT_0 = 0x0
_WAIT_TIMEOUT = 0x102
_ERROR_FILE_NOT_FOUND = 2
_ERROR_ACCESS_DENIED = 5
_ERROR_ALREADY_EXISTS = 183
_EVENT_MODIFY_STATE = 0x0002
_CREATE_SUSPENDED = 0x00000004
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000
_JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_INFO_BASIC_ACCOUNTING = 1
_JOB_INFO_PROCESS_ID_LIST = 3
_JOB_INFO_EXTENDED_LIMITS = 9
_SEM_FAILCRITICALERRORS = 0x0001
_SEM_NOGPFAULTERRORBOX = 0x0002
_SEM_NOOPENFILEERRORBOX = 0x8000
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002
_WM_CLOSE = 0x0010
_CTRL_CLOSE_EVENT = 2
_CTRL_LOGOFF_EVENT = 5
_CTRL_SHUTDOWN_EVENT = 6

if _WINDOWS:
    _INVALID_HANDLE = ctypes.c_void_p(-1).value

    class _IO_COUNTERS(ctypes.Structure):  # noqa: N801 - Win32 name
        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount",
                         "WriteTransferCount", "OtherTransferCount")
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):  # noqa: N801
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):  # noqa: N801
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):  # noqa: N801
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    class _JOBOBJECT_BASIC_PROCESS_ID_LIST(ctypes.Structure):  # noqa: N801
        _fields_ = [
            ("NumberOfAssignedProcesses", wintypes.DWORD), ("NumberOfProcessIdsInList", wintypes.DWORD),
            ("ProcessIdList", ctypes.c_size_t * 64),
        ]

    class _THREADENTRY32(ctypes.Structure):  # noqa: N801
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD), ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]


class _Kernel32:
    """The kernel32 / user32 / ntdll functions the supervisor uses, with full prototypes (64-bit handles)."""

    def __init__(self) -> None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        w = wintypes
        handle = w.HANDLE
        pointer = ctypes.POINTER

        def fn(dll: Any, name: str, restype: Any, *argtypes: Any) -> Any:
            function = getattr(dll, name)
            function.restype = restype
            function.argtypes = argtypes
            return function

        self.CreateJobObjectW = fn(kernel32, "CreateJobObjectW", handle, w.LPVOID, w.LPCWSTR)
        self.SetInformationJobObject = fn(
            kernel32, "SetInformationJobObject", w.BOOL, handle, ctypes.c_int, w.LPVOID, w.DWORD
        )
        self.QueryInformationJobObject = fn(
            kernel32, "QueryInformationJobObject", w.BOOL, handle, ctypes.c_int, w.LPVOID, w.DWORD, pointer(w.DWORD)
        )
        self.AssignProcessToJobObject = fn(kernel32, "AssignProcessToJobObject", w.BOOL, handle, handle)
        self.TerminateJobObject = fn(kernel32, "TerminateJobObject", w.BOOL, handle, w.UINT)
        self.CloseHandle = fn(kernel32, "CloseHandle", w.BOOL, handle)
        self.OpenProcess = fn(kernel32, "OpenProcess", handle, w.DWORD, w.BOOL, w.DWORD)
        self.TerminateProcess = fn(kernel32, "TerminateProcess", w.BOOL, handle, w.UINT)
        self.WaitForSingleObject = fn(kernel32, "WaitForSingleObject", w.DWORD, handle, w.DWORD)
        self.GetProcessTimes = fn(
            kernel32, "GetProcessTimes", w.BOOL, handle, pointer(w.FILETIME), pointer(w.FILETIME),
            pointer(w.FILETIME), pointer(w.FILETIME),
        )
        self.CreateToolhelp32Snapshot = fn(kernel32, "CreateToolhelp32Snapshot", handle, w.DWORD, w.DWORD)
        self.Thread32First = fn(kernel32, "Thread32First", w.BOOL, handle, pointer(_THREADENTRY32))
        self.Thread32Next = fn(kernel32, "Thread32Next", w.BOOL, handle, pointer(_THREADENTRY32))
        self.OpenThread = fn(kernel32, "OpenThread", handle, w.DWORD, w.BOOL, w.DWORD)
        self.ResumeThread = fn(kernel32, "ResumeThread", w.DWORD, handle)
        self.CreateMutexW = fn(kernel32, "CreateMutexW", handle, w.LPVOID, w.BOOL, w.LPCWSTR)
        self.OpenMutexW = fn(kernel32, "OpenMutexW", handle, w.DWORD, w.BOOL, w.LPCWSTR)
        self.CreateEventW = fn(kernel32, "CreateEventW", handle, w.LPVOID, w.BOOL, w.BOOL, w.LPCWSTR)
        self.OpenEventW = fn(kernel32, "OpenEventW", handle, w.DWORD, w.BOOL, w.LPCWSTR)
        self.SetEvent = fn(kernel32, "SetEvent", w.BOOL, handle)
        self.ResetEvent = fn(kernel32, "ResetEvent", w.BOOL, handle)
        self.SetErrorMode = fn(kernel32, "SetErrorMode", w.UINT, w.UINT)
        self.GetErrorMode = fn(kernel32, "GetErrorMode", w.UINT)
        self.SetThreadExecutionState = fn(kernel32, "SetThreadExecutionState", w.DWORD, w.DWORD)
        self.GetTickCount64 = fn(kernel32, "GetTickCount64", ctypes.c_ulonglong)
        self.HandlerRoutine = ctypes.WINFUNCTYPE(w.BOOL, w.DWORD)
        self.SetConsoleCtrlHandler = fn(kernel32, "SetConsoleCtrlHandler", w.BOOL, self.HandlerRoutine, w.BOOL)
        try:
            ntdll = ctypes.WinDLL("ntdll")
            self.NtResumeProcess: Any = fn(ntdll, "NtResumeProcess", ctypes.c_long, handle)
        except (OSError, AttributeError):
            self.NtResumeProcess = None
        self._user32: Any = None

    def user32(self) -> Any:
        """EnumWindows and friends, loaded on first use (only an orderly stop of a windowed child needs them)."""
        if self._user32 is None:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            w = wintypes
            namespace = type("User32", (), {})()
            namespace.WNDENUMPROC = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
            namespace.EnumWindows = user32.EnumWindows
            namespace.EnumWindows.argtypes = (namespace.WNDENUMPROC, w.LPARAM)
            namespace.EnumWindows.restype = w.BOOL
            namespace.GetWindowThreadProcessId = user32.GetWindowThreadProcessId
            namespace.GetWindowThreadProcessId.argtypes = (w.HWND, ctypes.POINTER(w.DWORD))
            namespace.GetWindowThreadProcessId.restype = w.DWORD
            namespace.IsWindowVisible = user32.IsWindowVisible
            namespace.IsWindowVisible.argtypes = (w.HWND,)
            namespace.IsWindowVisible.restype = w.BOOL
            namespace.PostMessageW = user32.PostMessageW
            namespace.PostMessageW.argtypes = (w.HWND, w.UINT, w.WPARAM, w.LPARAM)
            namespace.PostMessageW.restype = w.BOOL
            self._user32 = namespace
        return self._user32


_kernel32_instance: _Kernel32 | None = None
_kernel32_failed = False
_kernel32_lock = threading.Lock()


def _k32() -> _Kernel32 | None:
    """The Win32 functions, loaded once; None off Windows or when they cannot be loaded."""
    global _kernel32_instance, _kernel32_failed
    if not _WINDOWS:
        return None
    if _kernel32_instance is None and not _kernel32_failed:
        with _kernel32_lock:
            if _kernel32_instance is None and not _kernel32_failed:
                try:
                    _kernel32_instance = _Kernel32()
                except (OSError, AttributeError) as exc:
                    _kernel32_failed = True
                    _log.error("Win32 process functions unavailable (%s); supervision is degraded", exc)
    return _kernel32_instance


def _handle_created(api: _Kernel32, handle: Any) -> int | None:
    creation, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
    if not api.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exited), ctypes.byref(kernel),
                               ctypes.byref(user)):
        return None
    return (creation.dwHighDateTime << 32) | creation.dwLowDateTime


def process_created(pid: int) -> int | None:
    """Creation time of process ``pid`` (a Windows FILETIME integer); with the pid it identifies the process."""
    api = _k32()
    if api is None or not pid or pid <= 0:
        return None
    handle = api.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        return _handle_created(api, handle)
    finally:
        api.CloseHandle(handle)


def pid_alive(pid: int | None, created: int | None = None) -> bool:
    """True while process ``pid`` runs (and, when ``created`` is given, is the process created at that time)."""
    if not pid or int(pid) <= 0:
        return False
    if not _WINDOWS:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return created is None
        return True
    api = _k32()
    if api is None:
        return False
    ctypes.set_last_error(0)
    handle = api.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, int(pid))
    if not handle:
        # It exists but is not ours to open: alive, though it cannot be the process we are asked about.
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED and created is None
    try:
        if api.WaitForSingleObject(handle, 0) != _WAIT_TIMEOUT:
            return False
        return created is None or _handle_created(api, handle) == created
    finally:
        api.CloseHandle(handle)


def kill_pid(pid: int, created: int | None = None) -> bool:
    """Terminate process ``pid`` (only if it is the one created at ``created``, when given). True if it was killed."""
    api = _k32()
    if api is None or not pid or pid <= 0:
        return False
    handle = api.OpenProcess(
        _PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, int(pid)
    )
    if not handle:
        return False
    try:
        if created is not None and _handle_created(api, handle) != created:
            return False
        if api.WaitForSingleObject(handle, 0) != _WAIT_TIMEOUT:
            return False
        killed = bool(api.TerminateProcess(handle, KILL_EXIT_CODE))
        api.WaitForSingleObject(handle, 2000)
        return killed
    finally:
        api.CloseHandle(handle)


def _boot_time() -> float | None:
    """When the operating system started, as a POSIX timestamp."""
    api = _k32()
    if api is None:
        return None
    return time.time() - api.GetTickCount64() / 1000.0


def _resume_process(pid: int) -> bool:
    """Resume every thread of a process that was created suspended."""
    api = _k32()
    if api is None:
        return False
    resumed = 0
    snapshot = api.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if snapshot and snapshot != _INVALID_HANDLE:
        try:
            entry = _THREADENTRY32()
            entry.dwSize = ctypes.sizeof(entry)
            more = api.Thread32First(snapshot, ctypes.byref(entry))
            while more:
                if entry.th32OwnerProcessID == pid:
                    thread = api.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                    if thread:
                        try:
                            if api.ResumeThread(thread) != 0xFFFFFFFF:
                                resumed += 1
                        finally:
                            api.CloseHandle(thread)
                entry.dwSize = ctypes.sizeof(entry)
                more = api.Thread32Next(snapshot, ctypes.byref(entry))
        finally:
            api.CloseHandle(snapshot)
    if resumed:
        return True
    if api.NtResumeProcess is None:
        return False
    process = api.OpenProcess(_PROCESS_SUSPEND_RESUME, False, pid)
    if not process:
        return False
    try:
        return api.NtResumeProcess(process) == 0
    finally:
        api.CloseHandle(process)


class Job:
    """A Windows Job Object that takes every process in it down when it is terminated or closed.

    Limits: KILL_ON_JOB_CLOSE (the supervisor holds the only handle, so its death - however it happens - kills the
    whole tree) and, unless ``die_on_unhandled_exception`` is False, DIE_ON_UNHANDLED_EXCEPTION (a crashing child
    ends at once instead of waiting behind an error dialog). Breakaway is not allowed, so grandchildren stay inside.
    :attr:`ok` is False off Windows or on failure.
    """

    def __init__(self, *, die_on_unhandled_exception: bool = True) -> None:
        self._handle: Any = None
        self._dying: list[Any] = []  # handles of terminated processes, kept until they have really ended
        api = _k32()
        if api is None:
            return
        handle = api.CreateJobObjectW(None, None)
        if not handle:
            _log.error("cannot create a job object (error %d)", ctypes.get_last_error())
            return
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | (
            _JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION if die_on_unhandled_exception else 0
        )
        if not api.SetInformationJobObject(handle, _JOB_INFO_EXTENDED_LIMITS, ctypes.byref(info), ctypes.sizeof(info)):
            _log.error("cannot set the limits of a job object (error %d)", ctypes.get_last_error())
            api.CloseHandle(handle)
            return
        self._handle = handle

    @property
    def ok(self) -> bool:
        """True while the job exists."""
        return self._handle is not None

    def assign(self, pid: int) -> bool:
        """Put process ``pid`` (and so every process it starts from now on) into the job."""
        api = _k32()
        if api is None or self._handle is None:
            return False
        process = api.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED_INFORMATION,
                                  False, int(pid))
        if not process:
            _log.error("cannot open process %d to put it into its job (error %d)", pid, ctypes.get_last_error())
            return False
        try:
            if api.AssignProcessToJobObject(self._handle, process):
                return True
            _log.error("cannot put process %d into its job (error %d)", pid, ctypes.get_last_error())
            return False
        finally:
            api.CloseHandle(process)

    def pids(self) -> list[int]:
        """Ids of the processes currently in the job (up to 64)."""
        api = _k32()
        if api is None or self._handle is None:
            return []
        info = _JOBOBJECT_BASIC_PROCESS_ID_LIST()
        api.QueryInformationJobObject(self._handle, _JOB_INFO_PROCESS_ID_LIST, ctypes.byref(info),
                                      ctypes.sizeof(info), None)
        count = min(int(info.NumberOfProcessIdsInList), 64)
        return [int(info.ProcessIdList[i]) for i in range(count)]

    def active_processes(self) -> int:
        """How many processes in the job are still running."""
        api = _k32()
        if api is None or self._handle is None:
            return 0
        info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
        if not api.QueryInformationJobObject(self._handle, _JOB_INFO_BASIC_ACCOUNTING, ctypes.byref(info),
                                             ctypes.sizeof(info), None):
            return 0
        return int(info.ActiveProcesses)

    def terminate(self, exit_code: int = KILL_EXIT_CODE) -> bool:
        """Kill every process in the job. Termination only starts here: see :meth:`wait_empty`."""
        api = _k32()
        if api is None or self._handle is None:
            return False
        self._watch(api)
        return bool(api.TerminateJobObject(self._handle, int(exit_code) & 0xFFFFFFFF))

    def wait_empty(self, timeout: float) -> bool:
        """Wait until every process of the job has really ended - only then are its handles (the camera) released.

        The job's own accounting is no proof: right after :meth:`terminate` it already lists no process while the
        processes are still being torn down. So each process is waited for through a handle of its own, taken
        before termination. True when all have ended within ``timeout`` seconds.
        """
        api = _k32()
        if api is None:
            return True
        if self._handle is not None:
            self._watch(api)  # processes still listed (not terminated) are waited for as well
        deadline = time.monotonic() + max(0.0, timeout)
        while self._dying:
            remaining_ms = int(max(0.0, deadline - time.monotonic()) * 1000)
            if api.WaitForSingleObject(self._dying[0], remaining_ms) != _WAIT_OBJECT_0:
                return False
            api.CloseHandle(self._dying.pop(0))
        return True

    def close(self) -> None:
        """Release the job; whatever still runs in it is killed (KILL_ON_JOB_CLOSE)."""
        handle, self._handle = self._handle, None
        dying, self._dying = self._dying, []
        api = _k32()
        if api is not None:
            if handle is not None:
                api.CloseHandle(handle)
            for process in dying:
                api.CloseHandle(process)

    def _watch(self, api: _Kernel32) -> None:
        for pid in self.pids():
            process = api.OpenProcess(_SYNCHRONIZE, False, pid)
            if process:
                self._dying.append(process)


def spawn_in_job(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    stdin: Any = subprocess.DEVNULL,
    stdout: Any = None,
    stderr: Any = None,
    die_on_unhandled_exception: bool = True,
) -> tuple[subprocess.Popen[bytes], Job | None]:
    """Start a process that cannot outlive its job: ``(process, job)``; the job is None off Windows or on failure.

    On Windows the process is created suspended, put into a fresh :class:`Job` and only then resumed, so nothing it
    starts (the interpreter behind the venv launcher, any grandchild) can run outside the job, not even for a
    moment. It gets a hidden console of its own (no window, and console control events of the supervisor's console do
    not reach it) in a new process group. Raises OSError if the process cannot be started.
    """
    arguments = [str(a) for a in argv]
    environment = dict(env) if env is not None else None
    if not _WINDOWS:
        process = subprocess.Popen(arguments, env=environment, cwd=cwd, stdin=stdin, stdout=stdout, stderr=stderr,
                                   start_new_session=True)
        return process, None
    job = Job(die_on_unhandled_exception=die_on_unhandled_exception)
    flags = _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW | (_CREATE_SUSPENDED if job.ok else 0)
    process = subprocess.Popen(arguments, env=environment, cwd=cwd, stdin=stdin, stdout=stdout, stderr=stderr,
                               creationflags=flags)
    if not job.ok:
        _log.error("process %d runs without a job object: it could outlive the supervisor", process.pid)
        return process, None
    assigned = job.assign(process.pid)
    if not _resume_process(process.pid):
        job.terminate()
        job.close()
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            process.wait(2.0)
        for stream in (process.stdout, process.stderr, process.stdin):
            if stream is not None:
                with contextlib.suppress(OSError, ValueError):
                    stream.close()
        raise OSError(f"the new process {process.pid} could not be resumed")
    if not assigned:
        job.close()
        _log.error("process %d runs outside its job: it could outlive the supervisor", process.pid)
        return process, None
    return process, job


def _post_close_to_windows(pids: Iterable[int]) -> int:
    """Post WM_CLOSE to the visible top-level windows of ``pids``; returns how many were asked."""
    targets = {int(p) for p in pids if p}
    api = _k32()
    if not targets or api is None:
        return 0
    try:
        user32 = api.user32()
    except (OSError, AttributeError):
        return 0
    posted = 0

    def callback(hwnd: Any, _: Any) -> bool:
        nonlocal posted
        try:
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value in targets and user32.IsWindowVisible(hwnd) and user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0):
                posted += 1
        except Exception:  # noqa: BLE001 - never let an exception cross the C callback boundary
            pass
        return True

    user32.EnumWindows(user32.WNDENUMPROC(callback), 0)
    return posted


# ============================================================================================= instance and stop signal
def object_names(data_root: str | os.PathLike[str]) -> tuple[str, str]:
    """Names of the single-instance mutex and of the stop event for the supervisor of ``data_root``."""
    key = os.path.normcase(os.path.abspath(os.fspath(data_root)))
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:20]
    return f"Local\\posekiosk-supervisor-{digest}", f"Local\\posekiosk-supervisor-stop-{digest}"


class InstanceLock:
    """At most one supervisor per data root (a named mutex held for the supervisor's whole life)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._handle: Any = None

    def acquire(self) -> bool:
        """True when this is the only supervisor for the name (also True where that cannot be checked)."""
        api = _k32()
        if api is None:
            return True
        ctypes.set_last_error(0)
        handle = api.CreateMutexW(None, False, self.name)
        if not handle:
            _log.warning("cannot create the single-instance mutex (error %d); not checked", ctypes.get_last_error())
            return True
        if ctypes.get_last_error() == _ERROR_ALREADY_EXISTS:
            api.CloseHandle(handle)
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        """Let another supervisor start."""
        handle, self._handle = self._handle, None
        api = _k32()
        if handle is not None and api is not None:
            api.CloseHandle(handle)


def supervisor_running(data_root: str | os.PathLike[str]) -> bool | None:
    """Whether a supervisor runs for ``data_root`` in this session (None where that cannot be told)."""
    api = _k32()
    if api is None:
        return None
    mutex_name, _ = object_names(data_root)
    ctypes.set_last_error(0)
    handle = api.OpenMutexW(_SYNCHRONIZE, False, mutex_name)
    if handle:
        api.CloseHandle(handle)
        return True
    error = ctypes.get_last_error()
    if error == _ERROR_FILE_NOT_FOUND:
        return False
    return True if error == _ERROR_ACCESS_DENIED else None


class StopSignal:
    """The ways to ask a running supervisor to stop: an in-process request, a named event, a stop file."""

    def __init__(self, event_name: str | None, stop_file: Path) -> None:
        self.stop_file = stop_file
        self._lock = threading.Lock()
        self._reason: str | None = None
        self._event: Any = None
        api = _k32()
        if api is not None and event_name:
            handle = api.CreateEventW(None, True, False, event_name)
            if handle:
                api.ResetEvent(handle)  # a request made before this supervisor started is not for it
                self._event = handle
            else:
                _log.warning("cannot create the stop event (error %d); use the stop file", ctypes.get_last_error())

    def request(self, reason: str) -> None:
        """Ask for a stop from inside this process."""
        with self._lock:
            if self._reason is None:
                self._reason = reason

    def poll(self) -> str | None:
        """The reason for a stop if one was requested by any of the ways, else None. Consumes the stop file."""
        with self._lock:
            if self._reason is not None:
                return self._reason
        api = _k32()
        if self._event is not None and api is not None and api.WaitForSingleObject(self._event, 0) == _WAIT_OBJECT_0:
            return "stop requested (event)"
        try:
            if self.stop_file.exists():
                with contextlib.suppress(OSError):
                    self.stop_file.unlink()
                return "stop requested (stop file)"
        except OSError:
            pass
        return None

    def close(self) -> None:
        """Release the event."""
        handle, self._event = self._event, None
        api = _k32()
        if handle is not None and api is not None:
            api.CloseHandle(handle)


# ================================================================================================== files and writers
@dataclass(frozen=True, slots=True)
class RunPaths:
    """Where the supervisor writes: everything below the data root."""

    data_root: Path
    run_dir: Path
    log_dir: Path

    @classmethod
    def for_root(cls, data_root: str | os.PathLike[str]) -> RunPaths:
        """The locations for a data root (nothing is created here)."""
        root = Path(os.path.abspath(os.fspath(data_root)))
        return cls(root, root / "run", root / "log")

    @property
    def stop_file(self) -> Path:
        """Creating this file asks the running supervisor to stop."""
        return self.run_dir / "stop"

    @property
    def status_file(self) -> Path:
        """Rewritten about once a second while the supervisor runs."""
        return self.run_dir / "status.json"

    @property
    def run_file(self) -> Path:
        """Exists exactly while a supervisor runs; a left-over one is evidence of an unclean exit."""
        return self.run_dir / "supervisor.json"

    @property
    def health_log(self) -> Path:
        """The rotated health log (JSON lines)."""
        return self.log_dir / "health.log"

    def console_log(self, role: str) -> Path:
        """The rotated console output of a child."""
        return self.log_dir / f"{role}.console.log"


def resolve_data_root(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """The data root, by the rules of :mod:`posekiosk.core.paths` (argument, ``POSEKIOSK_DATA_DIR``, ``<project>\\var``)."""
    try:
        from posekiosk.core.paths import resolve_data_root as resolve

        return Path(resolve(data_dir))
    except Exception:  # noqa: BLE001 - the supervisor must start even if posekiosk.core is broken
        chosen = (os.fspath(data_dir) if data_dir is not None else "") or os.environ.get(ENV_DATA_DIR, "")
        chosen = chosen.strip().strip("\"'")
        if not chosen:
            return PROJECT_ROOT / "var"
        path = Path(os.path.expandvars(os.path.expanduser(chosen)))
        return Path(os.path.normpath(path if path.is_absolute() else PROJECT_ROOT / path))


def write_json(path: Path, data: Any, *, durable: bool = False) -> bool:
    """Replace ``path`` with ``data`` as JSON so that a reader never sees a torn file. Never raises; True on success."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        text = json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text)
            if durable:
                handle.flush()
                with contextlib.suppress(OSError):
                    os.fsync(handle.fileno())
        for attempt in range(4):
            try:
                os.replace(temporary, path)
                return True
            except PermissionError:  # a reader holds the target for a moment
                if attempt == 3:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except (OSError, TypeError, ValueError) as exc:
        _log.debug("cannot write %s: %s", path, exc)
        with contextlib.suppress(OSError):
            os.unlink(temporary)
    return False


def read_json(path: Path, attempts: int = 6) -> dict[str, Any] | None:
    """A JSON object from ``path``, or None if it is missing or unreadable.

    On Windows a file that is being replaced at this very moment cannot be opened for an instant (sharing
    violation): such failures are retried after 5, 10, 20 ... ms.
    """
    delay = 0.005
    for attempt in range(max(1, attempts)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError, UnicodeDecodeError):
            if attempt == attempts - 1:
                return None
            time.sleep(delay)
            delay *= 2.0
    return None


class RotatingFile:
    """An append-only file rotated by size: ``name``, ``name.1`` ... ``name.N``. Thread-safe; never raises.

    When rotation is impossible (another program holds the file open) writing continues in the current file and
    rotation is retried every ``retry_s``; past four times the size limit the file is emptied, so the disk cannot fill.
    """

    def __init__(self, path: Path, max_bytes: int, backups: int, *, retry_s: float = 30.0) -> None:
        self.path = Path(path)
        self.max_bytes = max(1024, int(max_bytes))
        self.backups = max(1, int(backups))
        self.retry_s = float(retry_s)
        self.failures = 0  #: writes that could not be done
        self._lock = threading.Lock()
        self._handle: IO[bytes] | None = None
        self._size = 0
        self._retry_at = 0.0

    def write(self, data: bytes) -> None:
        """Append ``data`` (rotating first when it would not fit)."""
        if not data:
            return
        with self._lock:
            try:
                if self._handle is None:
                    self._open()
                if self._size > 0 and self._size + len(data) > self.max_bytes:
                    self._rotate()
                assert self._handle is not None
                self._handle.write(data)
                self._handle.flush()
                self._size += len(data)
            except (OSError, ValueError, AssertionError):
                self.failures += 1
                self._drop_handle()

    def close(self) -> None:
        """Close the file (a later write opens it again)."""
        with self._lock:
            self._drop_handle()

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "ab")
        self._size = self._handle.tell()

    def _drop_handle(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            with contextlib.suppress(OSError, ValueError):
                handle.close()

    def _rotate(self) -> None:
        now = time.monotonic()
        if now >= self._retry_at:
            self._drop_handle()
            try:
                for index in range(self.backups - 1, 0, -1):
                    older = self.path.with_name(f"{self.path.name}.{index}")
                    if older.exists():
                        os.replace(older, self.path.with_name(f"{self.path.name}.{index + 1}"))
                if self.path.exists():
                    os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
                self._retry_at = 0.0
            except OSError:
                self._retry_at = now + self.retry_s
            self._open()
        if self._handle is not None and self._size > self.max_bytes * 4:
            self._handle.truncate(0)
            self._size = 0
            notice = b"[log emptied: it could not be rotated because another program holds it open]\n"
            self._handle.write(notice)
            self._size += len(notice)


def _stamp_lines(chunk: bytes, at_line_start: bool) -> tuple[bytes, bool]:
    """Prefix every line that starts in ``chunk`` with the local time; returns (text, next chunk starts a line)."""
    prefix = _local_stamp()
    parts = chunk.split(b"\n")
    out = bytearray()
    last = len(parts) - 1
    for index, part in enumerate(parts):
        if index == last and not part:
            break  # the chunk ended with a line break
        if at_line_start:
            out += prefix
        out += part
        if index < last:
            out += b"\n"
            at_line_start = True
        else:
            at_line_start = False
    return bytes(out), at_line_start


class ConsoleCapture(threading.Thread):
    """Copies a child's console output (stdout and stderr through one pipe) into its rotating console log."""

    def __init__(self, role: str, stream: IO[bytes], sink: RotatingFile) -> None:
        super().__init__(name=f"posekiosk-console-{role}", daemon=True)
        self._stream = stream
        self._sink = sink
        self.bytes_read = 0

    def run(self) -> None:
        """Read until every process holding the pipe has gone."""
        at_line_start = True
        try:
            fd = self._stream.fileno()
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                self.bytes_read += len(chunk)
                text, at_line_start = _stamp_lines(chunk, at_line_start)
                self._sink.write(text)
            if not at_line_start:
                self._sink.write(b"\n")
        except (OSError, ValueError):
            pass
        finally:
            with contextlib.suppress(OSError, ValueError):
                self._stream.close()


class HealthRecorder:
    """The health log: one JSON line per life-cycle event, plus a ``health`` row through :mod:`posekiosk.data`.

    ``kind`` is one of the database vocabulary (``posekiosk.data.schema.HEALTH_KINDS``): start, stop, crash, restart,
    degraded, maintenance. Nothing here raises, and a slow or broken database never delays the caller (the store
    queues rows and writes them from its own thread).
    """

    def __init__(
        self,
        log_file: Path | None,
        data_root: Path | None = None,
        *,
        database: bool = True,
        max_bytes: int = 1024 * 1024,
        backups: int = 5,
    ) -> None:
        self._file = RotatingFile(log_file, max_bytes, backups) if log_file is not None else None
        self._data_root = data_root
        self._database = bool(database) and data_root is not None
        self._store: Any = None
        self._record_type: Any = None
        self._lock = threading.Lock()

    def record(self, component: str, kind: str, **data: Any) -> dict[str, Any]:
        """Log one event; returns the entry as written."""
        entry: dict[str, Any] = {"t_utc": _utc_iso(), "component": component, "kind": kind, **data}
        if self._file is not None:
            try:
                line = json.dumps(entry, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
                self._file.write(line.encode("utf-8", "backslashreplace"))
            except (TypeError, ValueError):
                pass
        if self._database:
            self._to_database(component, kind, data)
        return entry

    def close(self, timeout: float = 2.0) -> None:
        """Flush and close the database store (bounded wait) and the log file."""
        with self._lock:
            store, self._store = self._store, None
            self._database = False
        if store is not None:
            try:
                store.close(timeout=timeout)
            except Exception:  # noqa: BLE001
                pass
        if self._file is not None:
            self._file.close()

    def _to_database(self, component: str, kind: str, data: Mapping[str, Any]) -> None:
        try:
            with self._lock:
                if not self._database:
                    return
                if self._store is None:
                    from posekiosk.data.store import DataStore, HealthRecord

                    self._store = DataStore(self._data_root)
                    self._record_type = HealthRecord
                store, record_type = self._store, self._record_type
            store.add_health(record_type(component=component, kind=kind, data=dict(data) or None))
        except Exception as exc:  # noqa: BLE001 - the database is optional for the supervisor
            with self._lock:
                self._database = False
            _log.warning("health rows are not written to the database (%s: %s)", type(exc).__name__, exc)


# =========================================================================================================== the core
class ScreenLike(Protocol):
    """What the supervisor needs from a maintenance notice."""

    def show(self) -> bool: ...

    def hide(self, timeout: float = ...) -> bool: ...


_STOPPED, _WAITING, _RUNNING, _STOPPING = "stopped", "waiting", "running", "stopping"


@dataclass(slots=True)
class _Launch:
    """One start of one child process."""

    process: subprocess.Popen[bytes]
    job: Job | None
    channel: HeartbeatChannel | None
    monitor: HeartbeatMonitor | None
    capture: ConsoleCapture | None
    started: float
    started_utc: str
    number: int
    reason: str
    created: int | None = None
    end_reason: str | None = None  #: why the supervisor is ending it ("hang"), None while it runs freely
    end_detail: str = ""
    kill_at: float | None = None  #: when an orderly stop turns into a kill
    killed_at: float | None = None
    pids_recorded: bool = False


@dataclass(slots=True)
class _Child:
    """The supervised life of one role across its process starts."""

    role: str
    argv: list[str]
    state: str = _STOPPED
    launch: _Launch | None = None
    next_start: float | None = None
    needs_engine: bool = False
    start_reason: str = "start"
    stop_reason: str = ""
    stop_then: str = "hold"
    failures: deque[float] = field(default_factory=deque)  #: recent failure times (maintenance window)
    consecutive: int = 0  #: failures since the last healthy stretch (drives the back-off)
    starts: int = 0
    crashes: int = 0
    hangs: int = 0
    last_exit: dict[str, Any] | None = None
    healthy_since: float | None = None
    processes: list[list[int]] = field(default_factory=list)  #: [pid, created] of the job's processes


@dataclass(slots=True)
class _Maintenance:
    since: float
    since_utc: str
    role: str
    reason: str
    next_retry: float
    probing: bool = False
    healthy_since: float | None = None
    retries: int = 0


class Supervisor:
    """Runs and watches the engine and the application until it is asked to stop. See the module docstring.

    ``run()`` blocks and returns the supervisor's exit code. Everything else is safe to call from other threads:
    :meth:`request_stop`, :meth:`snapshot`, :meth:`journal`, :meth:`wait`. ``health`` and ``screen_factory`` replace
    the health log and the maintenance notice (tests); ``config_env`` holds ``POSEKIOSK_CFG__...`` variables for the
    children; ``clock`` (monotonic seconds) and ``wall_clock`` (local time) exist for tests.
    """

    def __init__(
        self,
        settings: SupervisorSettings,
        paths: RunPaths,
        *,
        health: HealthRecorder | None = None,
        screen_factory: Callable[[], ScreenLike] | None = None,
        config_env: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.paths = paths
        self._health = health if health is not None else HealthRecorder(
            paths.health_log, paths.data_root, database=settings.health_database,
            max_bytes=settings.health_max_bytes, backups=settings.health_backups,
        )
        self._screen_factory = screen_factory if screen_factory is not None else self._default_screen
        self._config_env = {str(k): str(v) for k, v in (config_env or {}).items()}
        self._clock = clock
        self._wall = wall_clock
        self._roles = tuple(settings.roles)
        self._children = {role: _Child(role, list(settings.commands[role])) for role in self._roles}
        self._consoles = {
            role: RotatingFile(paths.console_log(role), settings.console_max_bytes, settings.console_backups)
            for role in self._roles
        }
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._done = threading.Event()
        self._journal_entries: deque[dict[str, Any]] = deque(maxlen=1000)
        self._stop_reason: str | None = None
        self._urgent = False
        self._stopping = False
        self._exit_code: int | None = None
        self._state = "created"
        self._stop_queue: list[tuple[str, str, str]] = []
        self._after_stop: Callable[[float], None] | None = None
        self._maintenance: _Maintenance | None = None
        self._maintenance_entries = 0
        self._screen: ScreenLike | None = None
        self._ipc: tuple[str, str] | None = None
        self._ipc_generation = 0
        self._signal: StopSignal | None = None
        self._instance: InstanceLock | None = None
        self._own_created: int | None = None
        self._started = 0.0
        self._started_utc = ""
        self._last_tick = 0.0
        self._last_status = -math.inf
        self._last_session = 0.0
        self._nightly_due: datetime | None = None
        self._nightly_last: str | None = None
        self._tick_errors = 0
        self._snapshot: dict[str, Any] = {}
        self._ran = False

    # ------------------------------------------------------------------ public, thread-safe
    def request_stop(self, reason: str = "requested", *, urgent: bool = False) -> None:
        """Ask for the orderly shutdown. A second request (or ``urgent``) shortens every child's stop time-out."""
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            else:
                urgent = True
            if urgent:
                self._urgent = True
        self._wake.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until :meth:`run` has finished; True if it has."""
        return self._done.wait(timeout)

    def snapshot(self) -> dict[str, Any]:
        """The latest status (the same content as ``status.json``)."""
        return self._snapshot

    def journal(self) -> list[dict[str, Any]]:
        """Everything the supervisor did, oldest first (bounded)."""
        with self._lock:
            return list(self._journal_entries)

    @property
    def state(self) -> str:
        """created, starting, running, maintenance, stopping or stopped."""
        if self._state == "running" and self._maintenance is not None:
            return "maintenance"
        return self._state

    # ------------------------------------------------------------------ run
    def run(self) -> int:
        """Supervise until a stop is requested; returns the exit code (0 after an orderly stop)."""
        if self._ran:
            raise RuntimeError("a Supervisor runs only once")
        self._ran = True
        mutex_name, event_name = object_names(self.paths.data_root)
        self._instance = InstanceLock(mutex_name)
        if not self._instance.acquire():
            _log.error("another supervisor already runs for %s; not starting a second one", self.paths.data_root)
            self._instance = None
            self._state = "stopped"
            self._done.set()
            return EXIT_ALREADY_RUNNING
        clean = False
        try:
            self._start_up(event_name)
            reason = self._loop()
            self._shut_down(reason)
            clean = True
            return self._exit_code if self._exit_code is not None else EXIT_STOP
        except Exception:
            _log.critical("the supervisor failed; every child is being killed", exc_info=True)
            self._exit_code = EXIT_ERROR
            return EXIT_ERROR
        finally:
            self._finish(clean)

    def _start_up(self, event_name: str) -> None:
        now = self._clock()
        self._state = "starting"
        self._started = now
        self._last_tick = now
        self._last_session = now
        self._started_utc = _utc_iso()
        self._own_created = process_created(os.getpid())
        with contextlib.suppress(OSError):
            self.paths.run_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            self.paths.stop_file.unlink()  # a stop request left from before this start is not for us
        self._signal = StopSignal(event_name, self.paths.stop_file)
        evidence = self._inspect_previous_run()
        if evidence is not None:
            self._health.record("supervisor", evidence.pop("kind"), **evidence)
        self._write_run_file()
        self._health.record(
            "supervisor", "start", pid=os.getpid(), roles=list(self._roles), data_root=str(self.paths.data_root),
            python=self.settings.python, previous_exit="unclean" if evidence is not None else "clean",
        )
        _log.info("supervisor started (pid %d) for %s: %s", os.getpid(), self.paths.data_root, ", ".join(self._roles))
        self._journal_add("supervisor", "start", pid=os.getpid())
        try:
            self._nightly_due = next_nightly(self._wall(), self.settings.nightly_restart_time)
        except ValueError:
            self._nightly_due = None
        self._keep_awake(True)
        self._state = "running"
        for role in self._roles:
            self._schedule_start(self._children[role], now, 0.0, "start", needs_engine=self._app_needs_engine(role))

    def _loop(self) -> str:
        while True:
            reason = self._poll_stop()
            if reason is not None:
                return reason
            try:
                self._tick(self._clock())
            except Exception:
                self._tick_errors += 1
                if self._tick_errors <= 5 or self._tick_errors % 100 == 0:
                    _log.exception("supervision step failed (%d so far); carrying on", self._tick_errors)
            self._wake.wait(self.settings.tick_s)
            self._wake.clear()

    def _poll_stop(self) -> str | None:
        with self._lock:
            if self._stop_reason is not None:
                return self._stop_reason
        reason = self._signal.poll() if self._signal is not None else None
        if reason is not None:
            with self._lock:
                if self._stop_reason is None:
                    self._stop_reason = reason
        return reason

    def _tick(self, now: float) -> None:
        gap = now - self._last_tick
        self._last_tick = now
        if gap > self.settings.stall_s:
            _log.warning("supervision paused for %.1f s (system suspended or overloaded); heartbeat silence forgiven",
                         gap)
            self._journal_add("supervisor", "stall", seconds=round(gap, 3))
            for child in self._children.values():
                if child.launch is not None and child.launch.monitor is not None:
                    child.launch.monitor.forgive(now)
        for role in self._roles:
            self._poll_child(self._children[role], now)
        self._process_stop_queue(now)
        self._maintenance_tick(now)
        self._start_due(now)
        self._note_activity(now)
        self._nightly_tick(now)
        if now - self._last_status >= self.settings.status_interval_s:
            self._write_status(now)

    # ------------------------------------------------------------------ one child
    def _poll_child(self, child: _Child, now: float) -> None:
        launch = child.launch
        if launch is None:
            return
        if launch.monitor is not None:
            try:
                launch.monitor.poll(now)
            except (OSError, ValueError, TypeError) as exc:
                _log.debug("heartbeat of %s unreadable: %s", child.role, exc)
        code = launch.process.poll()
        if code is not None:
            self._on_exit(child, launch, code, now)
            return
        if not launch.pids_recorded and (
            (launch.monitor is not None and launch.monitor.has_beaten) or now - launch.started > 2.0
        ):
            launch.pids_recorded = True
            pids = launch.job.pids() if launch.job is not None else [launch.process.pid]
            child.processes = [[pid, process_created(pid) or 0] for pid in pids]
            self._write_run_file()
        if child.state == _STOPPING or launch.end_reason is not None:
            if launch.killed_at is None and launch.kill_at is not None and now >= launch.kill_at:
                self._kill(child, launch, now, "it did not exit within its stop time-out")
            elif launch.killed_at is not None and now - launch.killed_at > self.settings.kill_timeout_s:
                launch.killed_at = now  # try again, and say so (once per kill time-out)
                _log.error("%s (pid %d) is still alive after being killed", child.role, launch.process.pid)
                with contextlib.suppress(OSError):
                    launch.process.kill()
            return
        verdict = self._hang_verdict(launch, now)
        if verdict is not None:
            launch.end_reason = "hang"
            launch.end_detail = verdict
            child.hangs += 1
            self._journal_add(child.role, "hang", detail=verdict)
            _log.error("%s is not responding (%s); killing it", child.role, verdict)
            self._kill(child, launch, now, verdict)
            return
        if self._is_healthy(child, now):
            if child.healthy_since is None:
                child.healthy_since = now
            elif (child.consecutive or child.failures) and now - child.healthy_since >= self.settings.healthy_reset_s:
                child.consecutive = 0
                child.failures.clear()
                self._journal_add(child.role, "backoff_reset")
                _log.info("%s ran healthily for %.0f s: restart back-off reset", child.role, now - child.healthy_since)
        else:
            child.healthy_since = None

    def _hang_verdict(self, launch: _Launch, now: float) -> str | None:
        monitor = launch.monitor
        if monitor is None:
            return None
        if monitor.has_beaten:
            silence = monitor.silence(now)
            if silence is not None and silence[1] > self.settings.watchdog_s:
                return f"no heartbeat from {silence[0]!r} for {silence[1]:.1f} s"
            return None
        limit = self.settings.startup_timeout_s
        if limit > 0 and now - launch.started > limit:
            return f"no heartbeat within {limit:g} s of the start"
        return None

    def _is_healthy(self, child: _Child, now: float) -> bool:
        launch = child.launch
        if child.state != _RUNNING or launch is None or launch.end_reason is not None:
            return False
        monitor = launch.monitor
        if monitor is None:
            return True
        if monitor.has_beaten:
            silence = monitor.silence(now)
            return silence is None or silence[1] <= self.settings.watchdog_s
        return self.settings.startup_timeout_s <= 0  # beats are expected: not healthy before the first one

    def _kill(self, child: _Child, launch: _Launch, now: float, why: str) -> None:
        launch.killed_at = now
        self._journal_add(child.role, "kill", reason=why, pid=launch.process.pid)
        _log.warning("killing %s (pid %d): %s", child.role, launch.process.pid, why)
        killed = launch.job.terminate(KILL_EXIT_CODE) if launch.job is not None else False
        if not killed:
            with contextlib.suppress(OSError):
                launch.process.kill()

    def _on_exit(self, child: _Child, launch: _Launch, code: int, now: float) -> None:
        role = child.role
        uptime = now - launch.started
        self._close_launch(role, launch)
        child.launch = None
        killed = launch.killed_at is not None
        self._consoles[role].write(
            f"===== {role} #{launch.number} exited with code {code} after {uptime:.1f} s =====\n".encode()
        )
        exit_info: dict[str, Any] = {
            "code": code, "uptime_s": round(uptime, 3), "utc": _utc_iso(), "killed": killed, "attempt": launch.number,
        }
        if child.state == _STOPPING:
            exit_info["reason"] = f"stopped: {child.stop_reason}"
            child.last_exit = exit_info
            self._journal_add(role, "exit", code=code, reason="stopped", killed=killed)
            self._health.record(role, "stop", reason=child.stop_reason, exit_code=code, killed=killed,
                                uptime_s=round(uptime, 3))
            _log.info("%s stopped (%s), exit code %d%s", role, child.stop_reason, code, ", killed" if killed else "")
            if child.stop_then == "start" and not self._stopping:
                self._schedule_start(child, now, 0.0, child.stop_reason, needs_engine=self._app_needs_engine(role))
            else:
                child.state = _STOPPED
                child.next_start = None
            return
        if launch.end_reason == "hang":
            exit_info["reason"] = "hang"
            child.last_exit = exit_info
            self._journal_add(role, "exit", code=code, reason="hang", killed=killed)
            self._failed(child, now, "hang", launch.end_detail, code, uptime)
            return
        if self._stopping:
            exit_info["reason"] = "exited during shutdown"
            child.last_exit = exit_info
            child.state = _STOPPED
            self._journal_add(role, "exit", code=code, reason="during shutdown")
            self._health.record(role, "stop", reason="exited during shutdown", exit_code=code,
                                uptime_s=round(uptime, 3))
            return
        if code == EXIT_STOP:
            exit_info["reason"] = "kiosk stop requested"
            child.last_exit = exit_info
            child.state = _STOPPED
            self._journal_add(role, "exit", code=code, reason="kiosk stop requested")
            self._health.record(role, "stop", reason="exit code 0: stop the kiosk", exit_code=code,
                                uptime_s=round(uptime, 3))
            _log.info("%s exited with code 0: the kiosk stops", role)
            self._request_kiosk_stop(f"{role} exited with code 0", EXIT_STOP)
            return
        if code == EXIT_RESTART and uptime >= self.settings.restart_request_min_uptime_s and self.settings.restart:
            exit_info["reason"] = "restart requested"
            child.last_exit = exit_info
            self._journal_add(role, "exit", code=code, reason="restart requested")
            self._health.record(role, "stop", reason="restart requested", exit_code=code, uptime_s=round(uptime, 3))
            _log.info("%s asked to be restarted (exit code %d)", role, code)
            if self._maintenance is not None and not self._maintenance.probing:
                child.state = _STOPPED
                return
            self._schedule_start(child, now, 0.0, "restart requested", needs_engine=False)
            if role == "engine":
                self._couple_app(now, "engine restart")
            return
        if code == EXIT_RESTART:
            reason = "restart requested too early"
        elif code == EXIT_UNEXPECTED_QUIT:
            reason = "unexpected quit"  # its window was closed by something else: restart it, never stop the kiosk
        else:
            reason = "crash"
        exit_info["reason"] = reason
        child.last_exit = exit_info
        self._journal_add(role, "exit", code=code, reason=reason)
        self._failed(child, now, reason, f"exit code {code}", code, uptime)

    def _failed(self, child: _Child, now: float, reason: str, detail: str, code: int | None, uptime: float) -> None:
        role = child.role
        child.crashes += 1
        child.consecutive += 1
        child.healthy_since = None
        child.failures.append(now)
        while child.failures and now - child.failures[0] > self.settings.maintenance_window_s:
            child.failures.popleft()
        self._journal_add(role, "failure", reason=reason, detail=detail, code=code)
        self._health.record(role, "crash", reason=reason, detail=detail, exit_code=code, uptime_s=round(uptime, 3),
                            consecutive=child.consecutive)
        _log.error("%s failed after %.1f s: %s (%s)", role, uptime, reason, detail)
        child.state = _STOPPED
        child.next_start = None
        if self._stopping:
            return
        if not self.settings.restart:
            self._request_kiosk_stop(f"{role} failed ({reason}) and restarting is off",
                                     code if isinstance(code, int) and code != EXIT_STOP else EXIT_ERROR)
            return
        maintenance = self._maintenance
        if maintenance is not None:
            if maintenance.probing:
                self._probe_failed(now, role, reason)
            return
        if len(child.failures) >= self.settings.maintenance_failures:
            self._enter_maintenance(now, role, reason)
            return
        delay = backoff_delay(child.consecutive, self.settings.backoff_base_s, self.settings.backoff_cap_s)
        self._schedule_start(child, now, delay, f"restart after {reason}", needs_engine=False)
        if role == "engine":
            self._couple_app(now, "engine restart")

    def _couple_app(self, now: float, reason: str) -> None:
        """The engine is restarting: restart the application after it (when configured)."""
        app = self._children.get("app")
        if app is None or not self.settings.restart_app_with_engine:
            return
        if app.state == _RUNNING:
            self._stop_child(app, now, reason, "start")
        elif app.state == _STOPPING:
            if app.stop_then != "hold":
                app.stop_then = "start"
        elif app.state == _WAITING:
            app.needs_engine = True

    def _schedule_start(self, child: _Child, now: float, delay: float, reason: str, *, needs_engine: bool) -> None:
        child.state = _WAITING
        child.next_start = now + max(0.0, delay)
        child.needs_engine = needs_engine
        child.start_reason = reason
        if delay > 0:
            self._journal_add(child.role, "backoff", delay_s=round(delay, 3))
            _log.info("%s starts again in %.1f s", child.role, delay)

    def _app_needs_engine(self, role: str) -> bool:
        return role == "app" and "engine" in self._children

    def _start_due(self, now: float) -> None:
        if self._stopping or self._stop_queue:
            return
        if self._maintenance is not None and not self._maintenance.probing:
            return
        for role in self._roles:
            child = self._children[role]
            if child.state != _WAITING or (child.next_start is not None and now < child.next_start):
                continue
            if role == "engine":
                app = self._children.get("app")
                if app is not None and app.state == _STOPPING:
                    continue  # the old application goes first, so that the new pair gets fresh credentials
            if child.needs_engine:
                engine = self._children.get("engine")
                if engine is not None:
                    engine_launch = engine.launch
                    if engine.state != _RUNNING or engine_launch is None:
                        continue
                    ready = (engine_launch.monitor is not None and engine_launch.monitor.has_beaten) or (
                        now - engine_launch.started >= self.settings.app_start_delay_s
                    )
                    if not ready:
                        continue
            self._spawn(child, now)

    def _spawn(self, child: _Child, now: float) -> None:
        role = child.role
        app = self._children.get("app")
        if self._ipc is None or (role == "engine" and (app is None or app.state not in (_RUNNING, _STOPPING))):
            self._ipc = new_ipc_credentials()  # a new engine/app pair: new pipe, new key
            self._ipc_generation += 1
        number = child.starts + 1
        child.starts = number
        reason = child.start_reason
        channel: HeartbeatChannel | None
        try:
            channel = HeartbeatChannel(role)
        except (OSError, ValueError) as exc:
            channel = None
            _log.error("no heartbeat channel for %s (%s): it cannot be watched for hangs", role, exc)
        argv = [self.settings.python, *child.argv]
        sink = self._consoles[role]
        try:
            process, job = spawn_in_job(
                argv, env=self._child_env(role, channel), cwd=self.settings.cwd, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                die_on_unhandled_exception=self.settings.die_on_unhandled_exception,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if channel is not None:
                channel.close()
            sink.write(f"===== {role} #{number} could not be started: {exc} =====\n".encode())
            self._journal_add(role, "spawn_failed", error=str(exc))
            self._failed(child, now, "spawn failed", str(exc), None, 0.0)
            return
        started = self._clock()  # uptime and the start-up time-out count from the moment the process exists
        capture: ConsoleCapture | None = None
        if process.stdout is not None:
            capture = ConsoleCapture(role, process.stdout, sink)
            capture.start()
        sink.write(f"===== {role} #{number} started, pid {process.pid} ({reason}) =====\n".encode())
        child.launch = _Launch(
            process=process, job=job, channel=channel,
            monitor=HeartbeatMonitor(channel, self._clock) if channel is not None else None, capture=capture,
            started=started, started_utc=_utc_iso(), number=number, reason=reason,
            created=process_created(process.pid),
        )
        child.processes = [[process.pid, child.launch.created or 0]]
        child.state = _RUNNING
        child.next_start = None
        child.needs_engine = False
        child.healthy_since = None
        kind = "restart" if reason.startswith("restart after") else "start"
        self._health.record(role, kind, pid=process.pid, attempt=number, reason=reason, ipc=self._ipc_generation)
        self._journal_add(role, "spawn", at=started, pid=process.pid, created=child.launch.created, attempt=number,
                          reason=reason, ipc=self._ipc_generation)
        _log.info("started %s: pid %d, attempt %d (%s)", role, process.pid, number, reason)
        self._write_run_file()

    def _child_env(self, role: str, channel: HeartbeatChannel | None) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key.upper() not in _CHILD_PRIVATE_VARS}
        env.update(self._config_env)
        env[ENV_DATA_DIR] = str(self.paths.data_root)
        env[ENV_DATA_ROOT] = str(self.paths.data_root)
        env[ENV_ROLE] = role
        if self._ipc is not None:
            env[ENV_IPC_ADDR], env[ENV_IPC_KEY] = self._ipc
            env[_APP_LINK_ALIASES[0]], env[_APP_LINK_ALIASES[1]] = self._ipc
        if channel is not None:
            env[ENV_HEARTBEAT] = channel.name
        env.setdefault("PYTHONIOENCODING", "utf-8:backslashreplace")  # Korean text must never crash a print
        env.setdefault("PYTHONUNBUFFERED", "1")  # the console log is current when a child dies
        env.setdefault("PYTHONFAULTHANDLER", "1")  # native crashes leave a Python traceback in the console log
        return env

    def _close_launch(self, role: str, launch: _Launch) -> None:
        if launch.job is not None:
            launch.job.terminate(KILL_EXIT_CODE)  # stragglers (grandchildren) go with their parent
            # Bounded wait until they are really gone, so that the next start finds the camera free.
            if not launch.job.wait_empty(min(self.settings.kill_timeout_s, 2.0)):
                _log.warning("processes of %s #%d are still terminating", role, launch.number)
            launch.job.close()
        if launch.channel is not None:
            launch.channel.close()
        if launch.capture is not None and launch.capture.is_alive():
            launch.capture.join(0.5)

    def _stop_child(self, child: _Child, now: float, reason: str, then: str) -> None:
        """Ask a child to exit in order; ``then`` = "hold" (stay stopped) or "start" (start again afterwards)."""
        launch = child.launch
        if child.state == _RUNNING and launch is not None:
            child.state = _STOPPING
            child.stop_reason = reason
            child.stop_then = then
            timeout = self.settings.urgent_stop_timeout_s if self._urgent else self.settings.stop_timeout_s
            launch.kill_at = now + timeout
            if launch.channel is not None:
                launch.channel.request_stop()
            if self.settings.close_windows_on_stop:
                pids = launch.job.pids() if launch.job is not None else [launch.process.pid]
                _post_close_to_windows(pids)
            self._journal_add(child.role, "stop_request", reason=reason, then=then)
            _log.info("asking %s to stop (%s)", child.role, reason)
        elif child.state == _STOPPING:
            if then == "hold":
                child.stop_then = "hold"
        elif child.state == _WAITING and then == "hold":
            child.state = _STOPPED
            child.next_start = None

    def _process_stop_queue(self, now: float) -> None:
        while self._stop_queue:
            role, reason, then = self._stop_queue[0]
            child = self._children[role]
            if child.state == _RUNNING:
                self._stop_child(child, now, reason, then)
                return
            if child.state == _STOPPING:
                if then == "hold":
                    child.stop_then = "hold"
                return
            if then == "hold" and child.state == _WAITING:
                child.state = _STOPPED
                child.next_start = None
            self._stop_queue.pop(0)
        if self._after_stop is not None:
            action, self._after_stop = self._after_stop, None
            action(now)

    def _stop_all(self, now: float, reason: str, after: Callable[[float], None] | None = None) -> None:
        """Stop every child in reverse start order (application first), then call ``after``."""
        self._stop_queue = [(role, reason, "hold") for role in reversed(self._roles)]
        self._after_stop = after
        self._process_stop_queue(now)

    def _start_all(self, now: float, reason: str) -> None:
        for role in self._roles:
            self._schedule_start(self._children[role], now, 0.0, reason, needs_engine=self._app_needs_engine(role))

    def _request_kiosk_stop(self, reason: str, code: int) -> None:
        if self._exit_code is None:
            self._exit_code = code
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
        self._wake.set()

    # ------------------------------------------------------------------ maintenance
    def _enter_maintenance(self, now: float, role: str, reason: str) -> None:
        self._maintenance_entries += 1
        child = self._children[role]
        self._maintenance = _Maintenance(
            since=now, since_utc=_utc_iso(), role=role, reason=reason, next_retry=now + self.settings.maintenance_retry_s
        )
        self._stop_all(now, "maintenance")
        self._show_screen()
        _log.error("maintenance: %s failed %d times within %.0f s (%s); everything stops, next attempt in %.0f s",
                   role, len(child.failures), self.settings.maintenance_window_s, reason,
                   self.settings.maintenance_retry_s)
        self._journal_add("supervisor", "maintenance_enter", trigger=role, reason=reason)
        self._health.record("supervisor", "maintenance", state="entered", role=role, reason=reason,
                            failures=len(child.failures), retry_s=self.settings.maintenance_retry_s)

    def _maintenance_tick(self, now: float) -> None:
        maintenance = self._maintenance
        if maintenance is None or self._stopping:
            return
        if not maintenance.probing:
            if self._stop_queue or now < maintenance.next_retry:
                return
            if any(child.state in (_RUNNING, _STOPPING) for child in self._children.values()):
                return
            maintenance.probing = True
            maintenance.healthy_since = None
            maintenance.retries += 1
            for child in self._children.values():
                child.failures.clear()
                child.consecutive = 0
            self._journal_add("supervisor", "maintenance_retry", attempt=maintenance.retries)
            self._health.record("supervisor", "maintenance", state="retry", attempt=maintenance.retries)
            _log.info("maintenance: trying a full restart (attempt %d)", maintenance.retries)
            self._start_all(now, "maintenance retry")
            return
        if all(self._is_healthy(child, now) for child in self._children.values()):
            if maintenance.healthy_since is None:
                maintenance.healthy_since = now
            elif now - maintenance.healthy_since >= self.settings.maintenance_healthy_s:
                self._leave_maintenance(now)
        else:
            maintenance.healthy_since = None

    def _probe_failed(self, now: float, role: str, reason: str) -> None:
        maintenance = self._maintenance
        if maintenance is None:
            return
        maintenance.probing = False
        maintenance.healthy_since = None
        maintenance.next_retry = now + self.settings.maintenance_retry_s
        self._stop_all(now, "maintenance")
        self._journal_add("supervisor", "maintenance_retry_failed", trigger=role, reason=reason)
        self._health.record("supervisor", "maintenance", state="retry_failed", role=role, reason=reason,
                            attempt=maintenance.retries)
        _log.error("maintenance: the restart failed (%s: %s); next attempt in %.0f s", role, reason,
                   self.settings.maintenance_retry_s)

    def _leave_maintenance(self, now: float) -> None:
        maintenance, self._maintenance = self._maintenance, None
        if maintenance is None:
            return
        duration = now - maintenance.since
        for child in self._children.values():
            child.consecutive = 0
        self._hide_screen()
        self._journal_add("supervisor", "maintenance_leave", duration_s=round(duration, 3))
        self._health.record("supervisor", "maintenance", state="left", duration_s=round(duration, 3),
                            retries=maintenance.retries)
        _log.info("maintenance over after %.0f s: the kiosk runs again", duration)

    def _default_screen(self) -> ScreenLike:
        from .maintenance import MaintenanceScreen

        return MaintenanceScreen(rotation_deg=self.settings.maintenance_rotation_deg)

    def _show_screen(self) -> None:
        if not self.settings.maintenance_screen or "app" not in self._children:
            return
        try:
            if self._screen is None:
                self._screen = self._screen_factory()
            if not self._screen.show():
                _log.warning("the maintenance notice cannot be shown here")
        except Exception as exc:  # noqa: BLE001 - the notice is a nicety; supervision goes on without it
            _log.error("the maintenance notice failed: %s", exc)

    def _hide_screen(self) -> None:
        if self._screen is None:
            return
        try:
            self._screen.hide(3.0)
        except Exception as exc:  # noqa: BLE001
            _log.error("the maintenance notice could not be removed: %s", exc)

    # ------------------------------------------------------------------ nightly restart
    def _note_activity(self, now: float) -> None:
        for child in self._children.values():
            launch = child.launch
            if launch is not None and launch.monitor is not None and launch.monitor.activity() == STATE_SESSION:
                self._last_session = now
                return

    def _nightly_tick(self, now: float) -> None:
        due = self._nightly_due
        if due is None or self._stopping or self._maintenance is not None or self._stop_queue:
            return
        wall = self._wall()
        if wall < due:
            return
        late = (wall - due).total_seconds()
        if late > self.settings.nightly_window_s:
            _log.warning("nightly restart of %s given up: somebody was taking part the whole time", due.isoformat())
            self._journal_add("supervisor", "nightly_skipped", due=due.isoformat())
            self._nightly_due = next_nightly(wall, self.settings.nightly_restart_time)
            return
        if now - self._last_session < self.settings.nightly_idle_s:
            return  # a visitor is (or just was) taking part: wait
        self._nightly_due = next_nightly(wall, self.settings.nightly_restart_time)
        if not any(child.state == _RUNNING for child in self._children.values()):
            return
        self._nightly_last = wall.isoformat(timespec="seconds")
        _log.info("nightly restart of the children (due %s)", due.isoformat(timespec="minutes"))
        self._journal_add("supervisor", "nightly_restart", due=due.isoformat())
        self._stop_all(now, "nightly restart", lambda t: self._start_all(t, "nightly restart"))

    # ------------------------------------------------------------------ shutdown
    def _shut_down(self, reason: str) -> None:
        self._stopping = True
        self._state = "stopping"
        self._stop_queue = []
        self._after_stop = None
        _log.info("stopping the kiosk: %s", reason)
        self._journal_add("supervisor", "stopping", reason=reason)
        for child in self._children.values():
            if child.state == _WAITING:
                child.state = _STOPPED
                child.next_start = None
        for role in reversed(self._roles):
            child = self._children[role]
            if child.launch is None:
                child.state = _STOPPED
                continue
            self._stop_child(child, self._clock(), reason, "hold")
            limit = max(self.settings.stop_timeout_s, self.settings.urgent_stop_timeout_s)
            deadline = self._clock() + limit + self.settings.kill_timeout_s * 2 + 1.0
            while child.launch is not None:
                now = self._clock()
                launch = child.launch
                if self._urgent and launch.kill_at is not None:
                    launch.kill_at = min(launch.kill_at, now + self.settings.urgent_stop_timeout_s)
                for other in self._roles:
                    self._poll_child(self._children[other], now)
                if child.launch is None:
                    break
                if now > deadline:
                    _log.error("%s survived its stop and its kill; leaving it to its job", role)
                    self._abandon(child)
                    break
                if now - self._last_status >= self.settings.status_interval_s:
                    self._write_status(now)
                self._wake.wait(min(self.settings.tick_s, 0.05))
                self._wake.clear()
        self._hide_screen()
        self._state = "stopped"
        self._journal_add("supervisor", "stopped", reason=reason)
        self._health.record("supervisor", "stop", reason=reason, exit_code=self._exit_code or EXIT_STOP,
                            uptime_s=round(self._clock() - self._started, 3))
        _log.info("kiosk stopped (%s)", reason)

    def _abandon(self, child: _Child) -> None:
        launch, child.launch = child.launch, None
        child.state = _STOPPED
        if launch is not None:
            if launch.job is not None:
                launch.job.close()
            if launch.channel is not None:
                launch.channel.close()

    def _kill_everything(self) -> None:
        for child in self._children.values():
            launch, child.launch = child.launch, None
            if launch is None:
                continue
            if launch.job is not None:
                launch.job.terminate(KILL_EXIT_CODE)
                launch.job.wait_empty(1.0)
                launch.job.close()
            with contextlib.suppress(OSError):
                launch.process.kill()
            if launch.channel is not None:
                launch.channel.close()
            child.state = _STOPPED

    def _finish(self, clean: bool) -> None:
        try:
            if not clean:
                self._kill_everything()
                self._hide_screen()
                self._state = "stopped"
            self._keep_awake(False)
            self._write_status(self._clock())
            if clean:
                with contextlib.suppress(OSError):
                    self.paths.run_file.unlink()
            with contextlib.suppress(OSError):
                self.paths.stop_file.unlink()
        finally:
            if self._signal is not None:
                self._signal.close()
            if self._instance is not None:
                self._instance.release()
            self._health.close()
            for sink in self._consoles.values():
                sink.close()
            self._done.set()

    # ------------------------------------------------------------------ files
    def _inspect_previous_run(self) -> dict[str, Any] | None:
        """Read a left-over run file: evidence of an unclean exit. Survivors of that run are killed."""
        previous = read_json(self.paths.run_file)
        if previous is None:
            if self.paths.run_file.exists():
                return {"kind": "crash", "evidence": "unreadable run file of an earlier supervisor"}
            return None
        survivors: list[int] = []
        for info in (previous.get("children") or {}).values():
            for item in (info or {}).get("processes") or []:
                try:
                    pid, created = int(item[0]), int(item[1]) or None
                except (TypeError, ValueError, IndexError):
                    continue
                if created is not None and pid_alive(pid, created) and kill_pid(pid, created):
                    survivors.append(pid)
        started = previous.get("started_utc")
        boot = _boot_time()
        before_boot = False
        if isinstance(started, str) and boot is not None:
            try:
                before_boot = datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp() < boot
            except ValueError:
                before_boot = False
        evidence: dict[str, Any] = {
            "kind": "stop" if before_boot else "crash",
            "evidence": "run file of an earlier supervisor was still present",
            "cause": "the system restarted or lost power while the kiosk ran" if before_boot
            else "the supervisor ended without its orderly shutdown",
            "unclean": True,
            "previous_pid": previous.get("pid"),
            "previous_started_utc": started,
            "survivors_killed": survivors,
        }
        _log.warning("the previous supervisor (pid %s, started %s) did not exit cleanly: %s%s",
                     previous.get("pid"), started, evidence["cause"],
                     f"; killed {len(survivors)} surviving process(es)" if survivors else "")
        return evidence

    def _write_run_file(self) -> None:
        children: dict[str, Any] = {}
        for role, child in self._children.items():
            if child.launch is not None:
                children[role] = {"pid": child.launch.process.pid, "processes": child.processes}
        write_json(self.paths.run_file, {
            "schema": RUN_SCHEMA, "pid": os.getpid(), "created": self._own_created, "started_utc": self._started_utc,
            "data_root": str(self.paths.data_root), "children": children,
        }, durable=True)

    def _write_status(self, now: float) -> None:
        self._last_status = now
        try:
            snapshot = self._build_snapshot(now)
        except Exception:  # noqa: BLE001 - the status file is a report, never a reason to stop supervising
            _log.debug("status snapshot failed", exc_info=True)
            return
        self._snapshot = snapshot
        write_json(self.paths.status_file, snapshot)

    def _build_snapshot(self, now: float) -> dict[str, Any]:
        children: dict[str, Any] = {}
        kiosk_state = "idle"
        for role in self._roles:
            child = self._children[role]
            launch = child.launch
            state = child.state
            if state == _RUNNING and launch is not None and launch.monitor is not None and not launch.monitor.has_beaten:
                state = "starting"
            info: dict[str, Any] = {
                "state": state,
                "attempts": child.starts,
                "crashes": child.crashes,
                "hangs": child.hangs,
                "consecutive_failures": child.consecutive,
                "recent_failures": len(child.failures),
                "last_exit": child.last_exit,
                "next_start_in_s": None if child.state != _WAITING or child.next_start is None
                else round(max(0.0, child.next_start - now), 3),
                "waiting_for_engine": child.state == _WAITING and child.needs_engine,
            }
            if launch is not None:
                info.update({
                    "pid": launch.process.pid,
                    "processes": launch.job.pids() if launch.job is not None else [launch.process.pid],
                    "attempt": launch.number,
                    "started_utc": launch.started_utc,
                    "uptime_s": round(now - launch.started, 3),
                    "start_reason": launch.reason,
                    "heartbeat": launch.monitor.describe(now) if launch.monitor is not None else None,
                })
                if launch.monitor is not None and launch.monitor.activity() == STATE_SESSION:
                    kiosk_state = "session"
            children[role] = info
        maintenance = self._maintenance
        with self._lock:
            events = list(self._journal_entries)[-20:]
            stop_reason = self._stop_reason
        return {
            "schema": STATUS_SCHEMA,
            "pid": os.getpid(),
            "created": self._own_created,
            "state": self.state,
            "started_utc": self._started_utc,
            "updated_utc": _utc_iso(),
            "uptime_s": round(now - self._started, 3),
            "data_root": str(self.paths.data_root),
            "python": self.settings.python,
            "kiosk_state": kiosk_state,
            "stop_requested": stop_reason,
            "children": children,
            "maintenance": {
                "active": maintenance is not None,
                "entries": self._maintenance_entries,
                "since_utc": maintenance.since_utc if maintenance else None,
                "trigger": f"{maintenance.role}: {maintenance.reason}" if maintenance else None,
                "retrying": bool(maintenance and maintenance.probing),
                "retries": maintenance.retries if maintenance else 0,
                "next_retry_in_s": round(max(0.0, maintenance.next_retry - now), 3)
                if maintenance and not maintenance.probing else None,
            },
            "nightly_restart": {
                "time": self.settings.nightly_restart_time or None,
                "next_local": self._nightly_due.isoformat(timespec="minutes") if self._nightly_due else None,
                "last_local": self._nightly_last,
            },
            "events": [{k: v for k, v in entry.items() if k != "t"} for entry in events],
        }

    def _journal_add(self, role: str, event: str, *, at: float | None = None, **details: Any) -> None:
        entry = {"t": self._clock() if at is None else at, "utc": _utc_iso(), "role": role, "event": event, **details}
        with self._lock:
            self._journal_entries.append(entry)

    def _keep_awake(self, on: bool) -> None:
        if not self.settings.keep_awake:
            return
        api = _k32()
        if api is not None:
            flags = _ES_CONTINUOUS | ((_ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED) if on else 0)
            api.SetThreadExecutionState(flags)


# ================================================================================================== command line
@dataclass(slots=True)
class _Extras:
    config_env: dict[str, str] = field(default_factory=dict)
    log_level: str = "INFO"
    log_max_bytes: int = 5 * 1024 * 1024
    log_backups: int = 5
    config_issues: list[str] = field(default_factory=list)


def build_parser() -> argparse.ArgumentParser:
    """The command line of ``python -m posekiosk.supervisor``."""
    parser = argparse.ArgumentParser(
        prog="python -m posekiosk.supervisor",
        description="Run the POSEKIOSK kiosk: start the engine and the application and keep them running.",
    )
    try:
        from posekiosk.core.config import add_cli_arguments

        add_cli_arguments(parser)
    except Exception:  # noqa: BLE001 - the same two options, without the configuration module
        parser.add_argument("--data-dir", metavar="DIR", default=None,
                            help="folder for everything the kiosk writes (default: var, or POSEKIOSK_DATA_DIR)")
        parser.add_argument("--set", dest="config_overrides", action="append", default=[], metavar="KEY=VALUE",
                            help="override one setting for this run (repeatable)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stop", action="store_true", help="ask the running supervisor to stop the kiosk and wait")
    action.add_argument("--status", action="store_true",
                        help="print the running supervisor's status as JSON (exit 0 if one runs, 1 if not)")
    action.add_argument("--dry-run", action="store_true", help="print what would be started; start nothing")
    parser.add_argument("--only", choices=ROLES, help="supervise only this child")
    parser.add_argument("--no-restart", action="store_true",
                        help="do not restart: the first child exit stops everything (the exit code is passed on)")
    parser.add_argument("--no-maintenance-screen", action="store_true",
                        help="never cover the screen with the maintenance notice (development)")
    parser.add_argument("--timeout", type=float, default=60.0, metavar="S", help="--stop: seconds to wait (60)")
    parser.add_argument("--child", action="append", default=[], metavar='ROLE=["ARG", ...]',
                        help="replace a child's arguments after the interpreter, as a JSON list (development, tests)")
    parser.add_argument("--tuning", action="append", default=[], metavar="NAME=VALUE",
                        help="override a supervisor setting such as stop_timeout_s=3 (development, tests)")
    return parser


def apply_tuning(settings: SupervisorSettings, name: str, text: str) -> None:
    """Set one :class:`SupervisorSettings` field from text; raises ValueError for an unknown name or bad value."""
    names = {f.name for f in dataclasses.fields(SupervisorSettings)}
    name = name.strip()
    if name not in names or name in ("roles", "commands"):
        raise ValueError(f"unknown tuning {name!r}")
    current = getattr(settings, name)
    text = text.strip()
    value: Any
    if isinstance(current, bool):
        if text.lower() in ("1", "true", "yes", "on"):
            value = True
        elif text.lower() in ("0", "false", "no", "off"):
            value = False
        else:
            raise ValueError(f"{name} expects true or false, got {text!r}")
    elif isinstance(current, int):
        value = int(text)
    elif isinstance(current, float):
        value = float(text)
    else:
        value = text
    setattr(settings, name, value)


def settings_from_arguments(args: argparse.Namespace, paths: RunPaths) -> tuple[SupervisorSettings, _Extras]:
    """Supervisor settings from the configuration (``kiosk.*``, ``logging.*``) and the command line."""
    settings = SupervisorSettings()
    extras = _Extras()
    overrides = list(getattr(args, "config_overrides", None) or [])
    try:
        from posekiosk.core.config import Config, overrides_to_environ

        # Built like Config.load, but without the Paths accessors, which create the data root (--dry-run writes
        # nothing).
        config = Config(
            defaults_file=PROJECT_ROOT / "config" / "default.json", user_file=paths.data_root / "config.json",
            environ=os.environ, cli=overrides,
        )
        settings.watchdog_s = float(config.get("kiosk.watchdog_s"))
        settings.nightly_restart_time = str(config.get("kiosk.nightly_restart_time"))
        rotation = config.get("display.rotation_deg")
        settings.maintenance_rotation_deg = rotation if isinstance(rotation, int) else 0
        extras.log_level = str(config.get("logging.level"))
        extras.log_max_bytes = int(config.get("logging.max_file_mb")) * 1024 * 1024
        extras.log_backups = int(config.get("logging.backup_count"))
        extras.config_issues = [f"({i.source}) {i.key or '-'}: {i.problem}" for i in config.issues]
        pairs = {}
        for entry in overrides:
            key, separator, value = str(entry).partition("=")
            if separator and key.strip():
                pairs[key.strip()] = value
        extras.config_env = overrides_to_environ(pairs)
    except Exception as exc:  # noqa: BLE001 - run on the built-in values when the configuration cannot be read
        extras.config_issues.append(f"configuration not loaded ({type(exc).__name__}: {exc}); built-in values used")
    if args.only:
        settings.roles = (args.only,)
    if args.no_restart:
        settings.restart = False
    if args.no_maintenance_screen:
        settings.maintenance_screen = False
    for item in args.child:
        role, separator, text = str(item).partition("=")
        role = role.strip()
        if not separator or role not in ROLES:
            raise ValueError(f"--child expects ROLE=JSON-LIST with ROLE in {ROLES}, got {item!r}")
        try:
            argv = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"--child {role}: not a JSON list ({exc})") from None
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            raise ValueError(f"--child {role}: expected a non-empty JSON list of strings")
        settings.commands[role] = argv
    for item in args.tuning:
        name, separator, text = str(item).partition("=")
        if not separator:
            raise ValueError(f"--tuning expects NAME=VALUE, got {item!r}")
        apply_tuning(settings, name, text)
    settings.validate()
    return settings, extras


def request_stop(data_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Ask the supervisor of ``data_root`` to stop (named event; stop file when the event is not reachable)."""
    paths = RunPaths.for_root(data_root)
    running = supervisor_running(paths.data_root)
    _, event_name = object_names(paths.data_root)
    event_set = False
    api = _k32()
    if api is not None:
        handle = api.OpenEventW(_EVENT_MODIFY_STATE | _SYNCHRONIZE, False, event_name)
        if handle:
            try:
                event_set = bool(api.SetEvent(handle))
            finally:
                api.CloseHandle(handle)
    file_written = False
    if not event_set:  # e.g. a supervisor in another session: the file reaches it
        try:
            paths.run_dir.mkdir(parents=True, exist_ok=True)
            paths.stop_file.write_text(_utc_iso() + "\n", encoding="utf-8")
            file_written = True
        except OSError as exc:
            _log.error("cannot write the stop file %s: %s", paths.stop_file, exc)
    return {"running": running, "event": event_set, "file": file_written}


def supervisor_alive(paths: RunPaths) -> bool:
    """Whether a supervisor runs for these paths: the mutex of this session, else the process named in the status
    file (pid and creation time), which also finds a supervisor in another Windows session."""
    if supervisor_running(paths.data_root):
        return True
    status = read_json(paths.status_file)
    if not status or status.get("state") == "stopped":
        return False
    return pid_alive(status.get("pid"), status.get("created"))


def stop_command(paths: RunPaths, timeout: float, out: IO[str] | None = None) -> int:
    """``--stop``: request the stop and wait for the supervisor to exit. 0 when it is gone (or never ran)."""
    stream = out if out is not None else sys.stdout
    request_stop(paths.data_root)
    if not supervisor_alive(paths):
        _write(stream, f"no supervisor is running for {paths.data_root}\n")
        return 0
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        if not supervisor_alive(paths):
            _write(stream, "the kiosk has stopped\n")
            return 0
        time.sleep(0.1)
    _write(stream, f"the supervisor is still running after {timeout:g} s\n")
    return 1


def status_command(paths: RunPaths, out: IO[str] | None = None) -> int:
    """``--status``: print the status file and whether the supervisor really runs. 0 if it runs, 1 if not."""
    stream = out if out is not None else sys.stdout
    status = read_json(paths.status_file)
    running = supervisor_alive(paths)
    age = None
    with contextlib.suppress(OSError):
        age = round(time.time() - paths.status_file.stat().st_mtime, 3)
    report = {
        "running": bool(running), "data_root": str(paths.data_root), "status_file": str(paths.status_file),
        "status_age_s": age, "status": status,
    }
    _write(stream, json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    return 0 if running else 1


def dry_run(settings: SupervisorSettings, paths: RunPaths, extras: _Extras | None = None,
            out: IO[str] | None = None) -> int:
    """``--dry-run``: print the plan as JSON; start and write nothing."""
    stream = out if out is not None else sys.stdout
    extras = extras or _Extras()
    environment = {
        ENV_DATA_DIR: str(paths.data_root), ENV_DATA_ROOT: str(paths.data_root),
        ENV_IPC_ADDR: "<fresh for every start of the engine/app pair>",
        ENV_IPC_KEY: "<fresh for every start of the engine/app pair; secret>",
        _APP_LINK_ALIASES[0]: f"<same as {ENV_IPC_ADDR}>", _APP_LINK_ALIASES[1]: f"<same as {ENV_IPC_KEY}>",
        ENV_HEARTBEAT: "<per process start>", ENV_ROLE: "<role>", **extras.config_env,
    }
    plan = {
        "data_root": str(paths.data_root),
        "log_dir": str(paths.log_dir),
        "run_dir": str(paths.run_dir),
        "already_running": supervisor_running(paths.data_root),
        "children": [
            {"role": role, "argv": [settings.python, *settings.commands[role]], "cwd": settings.cwd,
             "console_log": str(paths.console_log(role))}
            for role in settings.roles
        ],
        "environment": environment,
        "settings": {k: v for k, v in dataclasses.asdict(settings).items() if k not in ("commands", "python", "cwd")},
        "config_issues": extras.config_issues,
    }
    _write(stream, json.dumps(plan, indent=2, ensure_ascii=True) + "\n")
    return 0


def _write(stream: IO[str] | None, text: str) -> None:
    if stream is None:
        return
    with contextlib.suppress(OSError, ValueError):
        stream.write(text)
        stream.flush()


def _configure_logging(paths: RunPaths, extras: _Extras) -> Callable[[], None]:
    """Set up the supervisor's own log; returns the function that takes it down again."""
    try:
        from posekiosk.core import logging_setup

        logging_setup.configure_logging(
            "supervisor", paths.log_dir, extras.log_level, max_bytes=extras.log_max_bytes,
            backup_count=extras.log_backups, fault_log=True,
        )
        return logging_setup.shutdown_logging
    except Exception:  # noqa: BLE001 - fall back to the standard library alone
        return _fallback_logging(paths, extras)


def _apply_log_settings(extras: _Extras) -> None:
    """The configured level and rotation, once the configuration has been read (logging started on defaults)."""
    try:
        from posekiosk.core import logging_setup

        logging_setup.set_level(extras.log_level)
        logging_setup.set_rotation(extras.log_max_bytes, extras.log_backups)
    except Exception:  # noqa: BLE001
        logging.getLogger().setLevel(extras.log_level if extras.log_level in ("DEBUG", "INFO", "WARNING", "ERROR")
                                     else logging.INFO)


def _fallback_logging(paths: RunPaths, extras: _Extras) -> Callable[[], None]:
    """Rotating file (and stderr) logging with the standard library only."""
    import logging.handlers

    root = logging.getLogger()
    handlers: list[logging.Handler] = []
    try:
        paths.log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(
            paths.log_dir / "supervisor.log", maxBytes=extras.log_max_bytes, backupCount=extras.log_backups,
            encoding="utf-8",
        ))
    except OSError:
        pass
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s supervisor %(name)s: %(message)s"))
        root.addHandler(handler)
    root.setLevel(logging.INFO)

    def undo() -> None:
        for handler in handlers:
            root.removeHandler(handler)
            handler.close()

    return undo


def _set_error_mode(crash_dialogs_off: bool) -> None:
    """No modal error boxes in this process or its children (inherited): a dialog must never block a restart."""
    api = _k32()
    if api is not None:
        wanted = _SEM_FAILCRITICALERRORS | _SEM_NOOPENFILEERRORBOX | (_SEM_NOGPFAULTERRORBOX if crash_dialogs_off else 0)
        api.SetErrorMode(int(api.GetErrorMode()) | wanted)


def apply_platform_settings(settings: SupervisorSettings) -> dict[str, Any]:
    """The supervisor's own process settings (docs/ARCHITECTURE.md section 3), through :mod:`posekiosk.platform`.

    ``tune_process("supervisor")``: normal priority, a process-wide power request that keeps the display and the
    system on (so the maintenance notice is never dark), no blocking critical-error boxes. Where the platform module
    cannot be imported the error mode is set directly and ``settings.keep_awake`` stays in charge. Never raises;
    returns the platform report (empty without it).
    """
    report: dict[str, Any] = {}
    try:
        from posekiosk.platform import win

        report = dict(win.tune_process("supervisor"))
        if settings.die_on_unhandled_exception:
            win.suppress_error_dialogs(include_crash_dialog=True)
        if (report.get("keep_awake") or {}).get("ok"):
            settings.keep_awake = False  # the process-wide power request already holds it
        return report
    except Exception as exc:  # noqa: BLE001 - written in parallel / may be broken: fall back to the essentials
        _log.info("posekiosk.platform not usable (%s: %s); applying the essentials directly", type(exc).__name__, exc)
    with contextlib.suppress(Exception):
        _set_error_mode(settings.die_on_unhandled_exception)
    return report


_console_handler_ref: Any = None


def _install_stop_handlers(supervisor: Supervisor) -> None:
    """Ctrl+C / Ctrl+Break / SIGTERM request the orderly stop; closing the console hurries it."""

    def on_signal(signum: int, frame: Any) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        supervisor.request_stop(f"signal {name}")

    for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
        number = getattr(signal, name, None)
        if number is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(number, on_signal)
    api = _k32()
    if api is None:
        return

    def on_console_event(event: int) -> bool:
        if event in (_CTRL_CLOSE_EVENT, _CTRL_LOGOFF_EVENT, _CTRL_SHUTDOWN_EVENT):
            supervisor.request_stop("console closed", urgent=True)
            supervisor.wait(4.0)  # Windows ends the process about 5 s after this event
            return True
        return False  # Ctrl+C and Ctrl+Break go on to Python's own handler (the signals above)

    global _console_handler_ref
    try:
        handler = api.HandlerRoutine(on_console_event)
        if api.SetConsoleCtrlHandler(handler, True):
            _console_handler_ref = handler  # must outlive the registration
    except OSError:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m posekiosk.supervisor``; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = RunPaths.for_root(resolve_data_root(args.data_dir))
    if args.status:
        return status_command(paths)
    if args.stop:
        return stop_command(paths, args.timeout)
    if args.dry_run:
        try:
            settings, extras = settings_from_arguments(args, paths)
        except ValueError as exc:
            parser.error(str(exc))
        return dry_run(settings, paths, extras)
    # Logging first (on defaults), so that what the configuration finds wrong lands in the supervisor's log.
    undo_logging = _configure_logging(paths, _Extras())
    try:
        try:
            settings, extras = settings_from_arguments(args, paths)
        except ValueError as exc:
            parser.error(str(exc))
        _apply_log_settings(extras)
        for issue in extras.config_issues:
            _log.warning("configuration: %s", issue)
        apply_platform_settings(settings)
        supervisor = Supervisor(settings, paths, config_env=extras.config_env)
        _install_stop_handlers(supervisor)
        return supervisor.run()
    finally:
        undo_logging()


__all__ = [
    "PROJECT_ROOT", "ROLES", "KILL_EXIT_CODE", "child_interpreter", "SupervisorSettings", "Supervisor", "RunPaths", "Job",
    "HealthRecorder", "RotatingFile", "ConsoleCapture", "InstanceLock", "StopSignal", "ScreenLike", "backoff_delay",
    "parse_hhmm", "next_nightly", "new_ipc_credentials", "spawn_in_job", "pid_alive", "kill_pid", "process_created",
    "object_names", "supervisor_running", "supervisor_alive", "request_stop", "resolve_data_root", "write_json",
    "read_json",
    "build_parser", "apply_tuning", "settings_from_arguments", "apply_platform_settings", "stop_command",
    "status_command", "dry_run", "main",
]
