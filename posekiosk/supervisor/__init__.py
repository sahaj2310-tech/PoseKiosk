"""Process supervision of the kiosk (docs/ARCHITECTURE.md section 3): ``python -m posekiosk.supervisor``.

* :mod:`posekiosk.supervisor.supervisor` - the supervisor itself and its command line.
* :mod:`posekiosk.supervisor.heartbeat` - the child-side ``beat()`` call and the supervisor-side reader.
* :mod:`posekiosk.supervisor.maintenance` - the calm full-screen notice shown while the kiosk cannot be kept running.

The names below are the contract between the supervisor and the processes it starts (the engine and the
application). Importing this package loads nothing but :mod:`os`, so a child can use it freely.

Exit codes of a child process::

    0   EXIT_STOP      the whole kiosk is to stop (an administrator quit); the supervisor stops everything and exits 0.
                       The application returns it only for the administrator's "exit to desktop", the end of the
                       Windows session (sign-out / shutdown / restart) and after the supervisor's own stop request
                       (when the code no longer matters)
    10  EXIT_RESTART   restart me (no back-off penalty once the process has run for a few seconds)
    11  EXIT_UNEXPECTED_QUIT   the application's event loop ended without a planned reason (its last window was closed
                       by something else than the administrator): a failure like a crash - restarted with back-off,
                       never a stop of the kiosk (with run_kiosk.ps1 -OnStop SignOut a 0 would sign Windows out)
    any other value    crash: restart with exponential back-off, maintenance screen after repeated failures

Environment a supervised child receives::

    POSEKIOSK_DATA_DIR   the data root (also POSEKIOSK_DATA_ROOT, the name posekiosk.data.store reads)
    POSEKIOSK_IPC_ADDR   engine <-> app pipe address (multiprocessing.connection, family AF_PIPE on Windows)
    POSEKIOSK_IPC_KEY    its authentication key (hex text; authkey = its ASCII bytes; fresh for every start of the pair)
    POSEKIOSK_HEARTBEAT  the heartbeat block of this process (see posekiosk.supervisor.heartbeat)
    POSEKIOSK_ROLE       "engine" or "app"
    POSEKIOSK_ENGINE_ADDRESS, POSEKIOSK_ENGINE_AUTHKEY   the same pipe and key under the names posekiosk.app reads today
                     (a compatibility alias until the application reads POSEKIOSK_IPC_ADDR / POSEKIOSK_IPC_KEY)
    POSEKIOSK_CFG__...   the configuration overrides given to the supervisor with --set
    PYTHONIOENCODING=utf-8, PYTHONUNBUFFERED=1, PYTHONFAULTHANDLER=1 unless already set

A supervised child should call ``heartbeat.beat(role, {"fps": ..., "state": "idle" | "session"})`` from its main
loop (it is killed as hung otherwise: after ``startup_timeout_s`` = 120 s without any beat, or ``kiosk.watchdog_s``
of silence once it has beaten) and exit soon after ``beat`` returns True (an orderly stop: it is killed after
``stop_timeout_s`` = 8 s).
"""
from __future__ import annotations

import os

#: Child exit code: stop the whole kiosk (also the supervisor's own exit code after an orderly stop).
EXIT_STOP = 0
#: Child exit code: restart this process.
EXIT_RESTART = 10
#: Child exit code: the application's event loop ended without a planned reason (e.g. its window was closed); a failure.
EXIT_UNEXPECTED_QUIT = 11
#: Supervisor exit code: it failed (an unexpected error; children were killed).
EXIT_ERROR = 1
#: Supervisor exit code: another supervisor already runs for the same data root.
EXIT_ALREADY_RUNNING = 3

ENV_DATA_DIR = "POSEKIOSK_DATA_DIR"
#: The data root under the name :mod:`posekiosk.data.store` reads (it differs from :mod:`posekiosk.core.paths`).
ENV_DATA_ROOT = "POSEKIOSK_DATA_ROOT"
ENV_IPC_ADDR = "POSEKIOSK_IPC_ADDR"
ENV_IPC_KEY = "POSEKIOSK_IPC_KEY"
ENV_HEARTBEAT = "POSEKIOSK_HEARTBEAT"
ENV_ROLE = "POSEKIOSK_ROLE"


def is_supervised() -> bool:
    """True when this process was started by the supervisor (it then has a heartbeat block to beat into)."""
    return bool(os.environ.get(ENV_HEARTBEAT, "").strip())


def ipc_endpoint() -> tuple[str, bytes] | None:
    """The engine <-> app pipe the supervisor chose: ``(address, authkey)``, or None when not supervised.

    The engine listens with ``multiprocessing.connection.Listener(address, authkey=authkey)`` and the application
    connects with ``Client(address, authkey=authkey)``. The key is the ASCII bytes of ``POSEKIOSK_IPC_KEY``; both are
    fresh whenever the supervisor (re)starts the engine together with the application.
    """
    address = os.environ.get(ENV_IPC_ADDR, "").strip()
    key = os.environ.get(ENV_IPC_KEY, "").strip()
    if not address or not key:
        return None
    return address, key.encode("ascii", "ignore")


__all__ = [
    "EXIT_STOP", "EXIT_RESTART", "EXIT_UNEXPECTED_QUIT",
    "EXIT_ERROR", "EXIT_ALREADY_RUNNING", "ENV_DATA_DIR", "ENV_DATA_ROOT", "ENV_IPC_ADDR",
    "ENV_IPC_KEY", "ENV_HEARTBEAT", "ENV_ROLE", "is_supervised", "ipc_endpoint",
]
