"""Logging for the kiosk processes (docs/ARCHITECTURE.md section 12).

Every process calls :func:`configure_logging` once, as early as possible::

    setup = configure_logging("engine", paths.log_dir, fault_log=True)   # INFO until the configuration is known
    config = load_config(paths, cli=args.config_overrides)               # its findings already land in the log file
    set_level(config.get("logging.level"))
    set_rotation(config.get("logging.max_file_mb") * 1024 * 1024, config.get("logging.backup_count"))
    config.subscribe(lambda key, old, new: set_level(new), "logging.level")   # an administrator may change it

What it sets up:

* one size-rotated UTF-8 file per process, ``<log_dir>\\<process>.log`` (plus ``.1`` ... ``.N``);
* one line per record, ``2026-11-14 10:21:33.123 WARNING  engine posekiosk.perception.capture: message``; line breaks
  inside a message are escaped, a traceback follows its record as lines that start with ``"    | "``;
* a concise console copy on stderr, only when stderr is a terminal (development) unless asked for explicitly;
* hooks for uncaught exceptions in the main thread, in other threads and in destructors: the exception is written
  to the log with its traceback and then handed to the previous hook, so Python still prints it;
* protection against log floods: :func:`log_limited` / :class:`RateLimiter` for call sites that are known to repeat
  (a camera error at 30 Hz), and a :class:`FloodGuard` on the handlers that throttles any call site that runs away.

Nothing here raises into the application: when the log directory cannot be used the process logs to stderr, a
failed rotation keeps writing to the current file, and a full disk costs the lost lines and nothing else.
"""
from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import time
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any

DEFAULT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 5

_log = logging.getLogger(__name__)
_uncaught = logging.getLogger("posekiosk.uncaught")
_CONTINUATION = "    | "
_MAX_MESSAGE_CHARS = 8000  # one record cannot blow the size budget of a log file
_MAX_DETAIL_LINES = 300
_UNCAUGHT_MARK = {"posekiosk_uncaught": True}
_FAULT_LOG_LIMIT = 4 * 1024 * 1024
_FAULT_LOG_ROTATE = 1024 * 1024


# ----------------------------------------------------------------------------------------------------------- formatter
class OneLineFormatter(logging.Formatter):
    """``timestamp level process module: message`` on one line (local time, milliseconds).

    The concise form is for a console: time of day only, one-letter level, module without the ``posekiosk.`` prefix.
    """

    def __init__(self, process_name: str, *, concise: bool = False) -> None:
        super().__init__()
        self.process_name = process_name
        self.concise = concise

    def format(self, record: logging.LogRecord) -> str:
        """Render one record; never raises because of a bad format string or bad arguments."""
        try:
            message = record.getMessage()
        except Exception:
            message = f"{record.msg!r} (arguments could not be formatted: {record.args!r})"
        if len(message) > _MAX_MESSAGE_CHARS:
            message = f"{message[:_MAX_MESSAGE_CHARS]} ... [{len(message) - _MAX_MESSAGE_CHARS} more characters cut]"
        if "\n" in message or "\r" in message:
            message = message.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r")
        moment = time.localtime(record.created)
        millis = int(record.msecs) % 1000
        if self.concise:
            name = record.name[len("posekiosk."):] if record.name.startswith("posekiosk.") else record.name
            head = (
                f"{time.strftime('%H:%M:%S', moment)}.{millis:03d} {record.levelname[:1]} "
                f"{self.process_name} {name}: {message}"
            )
        else:
            head = (
                f"{time.strftime('%Y-%m-%d %H:%M:%S', moment)}.{millis:03d} {record.levelname:<8} "
                f"{self.process_name} {record.name}: {message}"
            )
        detail: list[str] = []
        try:
            if record.exc_info and not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
            if record.exc_text:
                detail.extend(record.exc_text.splitlines())
            if record.stack_info:
                detail.extend(self.formatStack(record.stack_info).splitlines())
        except Exception:
            detail.append("(traceback could not be formatted)")
        if not detail:
            return head
        if len(detail) > _MAX_DETAIL_LINES:  # keep both ends: where it started and where it failed
            cut = len(detail) - _MAX_DETAIL_LINES
            half = _MAX_DETAIL_LINES // 2
            detail = [*detail[:half], f"... [{cut} lines cut]", *detail[-half:]]
        return head + "".join(f"\n{_CONTINUATION}{line}" for line in detail)


# ------------------------------------------------------------------------------------------------------- file handler
class SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """Size-rotated UTF-8 log file that keeps working when rotation or writing fails.

    On Windows a log file cannot be renamed while another program holds it open (someone following the log, a
    virus scanner). The standard handler then loses every record until the file is released. This one keeps
    appending to the current file, tries the rotation again every ``retry_s`` seconds, and if the file meanwhile
    grows past ``hard_limit_factor`` times the rotation size it is shortened in place to its newest part, so the
    disk cannot fill. Write errors (disk full) are reported on stderr at most once a minute instead of once per
    record.
    """

    def __init__(
        self,
        filename: str | os.PathLike[str],
        max_bytes: int = DEFAULT_MAX_BYTES,
        backup_count: int = DEFAULT_BACKUP_COUNT,
        *,
        retry_s: float = 30.0,
        hard_limit_factor: int = 4,
    ) -> None:
        super().__init__(
            filename, mode="a", maxBytes=max(int(max_bytes), 1024), backupCount=max(int(backup_count), 1),
            encoding="utf-8", delay=False, errors="backslashreplace",
        )
        self.retry_s = float(retry_s)
        self.hard_limit = self.maxBytes * max(int(hard_limit_factor), 2)
        self.rollover_failures = 0  #: rotations that could not be done
        self.truncations = 0  #: times the file was shortened because rotation stayed blocked
        self.write_failures = 0  #: records that could not be written
        self._blocked_until = 0.0
        self._next_complaint = 0.0

    def shouldRollover(self, record: logging.LogRecord) -> bool:  # noqa: N802 (name fixed by the base class)
        """As in the base class, except that a blocked rotation is not retried on every record."""
        if self._blocked_until and time.monotonic() < self._blocked_until:
            return False
        return bool(super().shouldRollover(record))

    def doRollover(self) -> None:  # noqa: N802
        """Rotate; if that is impossible right now, carry on in the current file."""
        try:
            super().doRollover()
            self._blocked_until = 0.0
            return
        except OSError as exc:
            problem = exc
        self.rollover_failures += 1
        self._blocked_until = time.monotonic() + self.retry_s
        if self.stream is None:
            self.stream = self._open()
        try:
            size = self.stream.tell()
        except (OSError, ValueError):
            size = 0
        if size >= self.hard_limit:
            self.stream.close()
            self.stream = None
            try:
                self._keep_newest(self.maxBytes // 2)
                self.truncations += 1
            except OSError:
                pass
            self.stream = self._open()
            self._note(logging.WARNING, f"log shortened to its newest part: rotation stayed blocked ({problem})")
        elif self.rollover_failures == 1:
            self._note(logging.WARNING, f"log rotation is blocked, continuing in this file ({problem})")

    def _keep_newest(self, keep_bytes: int) -> None:
        """Rewrite the (closed) log file with only its last ``keep_bytes``, starting at a line boundary."""
        with open(self.baseFilename, "rb") as source:
            source.seek(0, os.SEEK_END)
            source.seek(max(0, source.tell() - keep_bytes))
            tail = source.read()
        first_break = tail.find(b"\n")
        with open(self.baseFilename, "wb") as target:
            target.write(tail[first_break + 1:] if first_break >= 0 else b"")

    def handleError(self, record: logging.LogRecord) -> None:  # noqa: N802
        """Count a record that could not be written; tell stderr at most once a minute. Never raises."""
        self.write_failures += 1
        now = time.monotonic()
        if now < self._next_complaint:
            return
        self._next_complaint = now + 60.0
        try:
            stream = sys.stderr
            if stream is not None:
                stream.write(
                    f"posekiosk logging: cannot write to {self.baseFilename}: {sys.exception()!r} "
                    f"({self.write_failures} record(s) lost so far)\n"
                )
        except Exception:
            pass

    def _note(self, level: int, text: str) -> None:
        try:
            record = logging.LogRecord(__name__, level, __file__, 0, text, None, None)
            if self.stream is not None:
                self.stream.write(self.format(record) + self.terminator)
                self.stream.flush()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------- throttling
class RateLimiter:
    """Decides whether a repeating message may be logged again. Thread-safe.

    Each key is let through once, then held back until ``interval_s`` has passed; the next message that gets
    through knows how many were held back. Memory is bounded: beyond ``max_keys`` the oldest keys are forgotten.
    """

    def __init__(
        self, interval_s: float = 10.0, *, max_keys: int = 1024, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.interval_s = float(interval_s)
        self._max_keys = max(int(max_keys), 1)
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[Hashable, list[float]] = {}  # key -> [time of the next allowed message, held back so far]

    def check(self, key: Hashable, interval_s: float | None = None) -> tuple[bool, int]:
        """``(may log now, number held back since the last one that got through)``."""
        wait = self.interval_s if interval_s is None else float(interval_s)
        now = self._clock()
        with self._lock:
            entry = self._state.get(key)
            if entry is None:
                while len(self._state) >= self._max_keys:
                    del self._state[next(iter(self._state))]
                self._state[key] = [now + wait, 0.0]
                return True, 0
            if now < entry[0]:
                entry[1] += 1.0
                return False, int(entry[1])
            held_back = int(entry[1])
            entry[0], entry[1] = now + wait, 0.0
            return True, held_back

    def log(
        self,
        logger: logging.Logger,
        level: int,
        msg: str,
        *args: object,
        key: Hashable | None = None,
        interval_s: float | None = None,
        **kwargs: Any,
    ) -> bool:
        """Log through ``logger`` unless the same key was logged less than the interval ago. True if it was logged.

        The key defaults to (logger, level, format string), so changing arguments do not defeat the limit. A message
        that follows held-back ones ends with ``(+N similar not logged)``.
        """
        try:
            if not logger.isEnabledFor(level):
                return False
            allowed, held_back = self.check((logger.name, level, msg) if key is None else key, interval_s)
            if not allowed:
                return False
            kwargs["stacklevel"] = int(kwargs.get("stacklevel", 1)) + 1
            if held_back:
                values: Any = args[0] if len(args) == 1 and isinstance(args[0], Mapping) and args[0] else args
                try:
                    text = msg % values if values else msg
                except Exception:
                    text = f"{msg} {args!r}"
                logger.log(level, "%s (+%d similar not logged)", text, held_back, **kwargs)
            else:
                logger.log(level, msg, *args, **kwargs)
            return True
        except Exception:  # a logging helper must never be the reason a frame loop dies
            return False

    def reset(self, key: Hashable | None = None) -> None:
        """Forget one key, or all of them, so that the next message is logged at once."""
        with self._lock:
            if key is None:
                self._state.clear()
            else:
                self._state.pop(key, None)


_default_limiter = RateLimiter()


def log_limited(
    logger: logging.Logger,
    level: int,
    msg: str,
    *args: object,
    interval_s: float = 10.0,
    key: Hashable | None = None,
    **kwargs: Any,
) -> bool:
    """Log a message that may repeat rapidly at most once per ``interval_s`` seconds. True if it was logged.

    ``log_limited(log, logging.ERROR, "camera read failed: %s", exc)`` writes the first failure at once and after
    that one line per interval, each saying how many were skipped - 30 failures a second become six lines a minute.
    """
    kwargs["stacklevel"] = int(kwargs.get("stacklevel", 1)) + 1
    return _default_limiter.log(logger, level, msg, *args, key=key, interval_s=interval_s, **kwargs)


class FloodGuard(logging.Filter):
    """Safety net on the handlers: no single call site can flood the log. Thread-safe.

    Every call site (logger, level, file and line) may write ``burst`` records freely; after that one record per
    ``interval_s`` gets through and the rest are counted. The next record that gets through says how many were
    dropped. With the defaults a line of code that logs steadily up to twice a second (a 1 Hz status line) is never
    touched, while an exception inside a 30 Hz loop is cut to two records a second after its first hundred. DEBUG
    records are never throttled. Use :func:`log_limited` where repetition is expected and should be much rarer
    still; this guard is for the repetition nobody expected.
    """

    def __init__(
        self, burst: int = 100, interval_s: float = 0.5, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        super().__init__()
        self.burst = max(int(burst), 1)
        self.interval_s = max(float(interval_s), 1e-3)
        self._clock = clock
        self._lock = threading.Lock()
        self._sites: dict[tuple[str, int, str, int], list[float]] = {}  # call site -> [tokens, refill time, dropped]

    def filter(self, record: logging.LogRecord) -> bool:
        """True if the record may be written. The decision is taken once per record and shared by all handlers."""
        try:
            decision = record.__dict__.get("_posekiosk_flood")
            if decision is None:
                decision = self._decide(record)
                record.__dict__["_posekiosk_flood"] = decision
            return bool(decision)
        except Exception:
            return True

    def _decide(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.INFO:
            return True
        site = (record.name, record.levelno, record.pathname, record.lineno)
        now = self._clock()
        with self._lock:
            state = self._sites.get(site)
            if state is None:
                if len(self._sites) >= 4096:
                    self._sites.clear()
                state = self._sites[site] = [float(self.burst), now, 0.0]
            state[0] = min(float(self.burst), state[0] + (now - state[1]) / self.interval_s)
            state[1] = now
            if state[0] < 1.0:
                state[2] += 1.0
                return False
            state[0] -= 1.0
            dropped, state[2] = int(state[2]), 0.0
        if dropped:
            try:
                text = record.getMessage()
            except Exception:
                return True
            record.msg = f"{text} [flood guard: {dropped} similar record(s) dropped]"
            record.args = None
        return True


# ------------------------------------------------------------------------------------------------------------- set-up
@dataclass(frozen=True, slots=True)
class LoggingSetup:
    """What :func:`configure_logging` put in place."""

    process_name: str
    level: int
    log_file: Path | None  #: None when the log directory could not be used (logging then goes to stderr)
    console: bool  #: a console copy is written to stderr
    fault_file: Path | None  #: where native crash dumps go, if the fault log was requested


class _FaultLog:
    """Python tracebacks of all threads when the process dies in native code (driver, inference runtime, Qt).

    The dump is written by the C runtime straight into the file, so its size cannot be limited from the logging
    side; a small watcher thread switches the dumps off if the file grows past a limit.
    """

    def __init__(self, path: Path, process_name: str) -> None:
        self.path = path
        try:
            if path.stat().st_size > _FAULT_LOG_ROTATE:
                os.replace(path, path.with_name(path.name + ".1"))
        except OSError:
            pass
        self._file = open(path, "a", encoding="utf-8", errors="backslashreplace")
        try:
            self._file.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {process_name} pid {os.getpid()} started ---\n")
            self._file.flush()
            faulthandler.enable(file=self._file, all_threads=True)
        except BaseException:
            self._file.close()
            raise
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="posekiosk-fault-log", daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        while not self._stop.wait(30.0):
            try:
                size = os.fstat(self._file.fileno()).st_size
            except (OSError, ValueError):
                return
            if size > _FAULT_LOG_LIMIT:
                faulthandler.disable()
                _log.error("fault log %s passed %d bytes; crash dumps are off until the next start", self.path, size)
                return

    def close(self) -> None:
        self._stop.set()
        try:
            faulthandler.disable()
            self._file.close()
        except (OSError, ValueError):
            pass
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)


class _State:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.handlers: list[logging.Handler] = []
        self.setup: LoggingSetup | None = None
        self.previous_level: int | None = None
        self.hooks = False
        self.previous_excepthook: Callable[..., Any] | None = None
        self.previous_thread_hook: Callable[..., Any] | None = None
        self.previous_unraisable: Callable[..., Any] | None = None
        self.captured_warnings = False
        self.fault: _FaultLog | None = None


_state = _State()


def configure_logging(
    process_name: str,
    log_dir: str | os.PathLike[str] | None,
    level: int | str = logging.INFO,
    *,
    console: bool | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
    install_hooks: bool = True,
    capture_warnings: bool = True,
    flood_guard: bool = True,
    fault_log: bool = False,
) -> LoggingSetup:
    """Set up logging for this process. Safe to call again (the previous set-up is replaced). Never raises.

    ``process_name`` names the file (``<log_dir>\\<process_name>.log``) and appears in every record. ``log_dir`` may
    be ``None`` for console-only logging. ``console``: ``True`` / ``False``, or ``None`` to copy records to stderr
    only when it is a terminal. ``max_bytes`` and ``backup_count`` bound the disk space per process to about
    ``max_bytes * (backup_count + 1)``. ``install_hooks`` logs uncaught exceptions (all threads) and passes them
    on. ``capture_warnings`` routes the ``warnings`` module into the log. ``flood_guard`` throttles runaway call
    sites. ``fault_log`` additionally writes native-crash tracebacks to ``<process_name>.crash.log``; it redirects
    the process-wide ``faulthandler``, so switch it on in the real entry points, not in tests.
    """
    name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(process_name)) or "posekiosk"
    numeric = parse_level(level)
    with _state.lock:
        _remove_handlers()
        root = logging.getLogger()
        if _state.previous_level is None:
            _state.previous_level = root.level
        guard = FloodGuard() if flood_guard else None
        handlers: list[logging.Handler] = []
        log_file: Path | None = None
        file_problem: Exception | None = None
        if log_dir is not None:
            try:
                directory = Path(log_dir)
                directory.mkdir(parents=True, exist_ok=True)
                file_handler = SafeRotatingFileHandler(directory / f"{name}.log", max_bytes, backup_count)
                file_handler.setFormatter(OneLineFormatter(name))
                handlers.append(file_handler)
                log_file = Path(file_handler.baseFilename)
            except (OSError, ValueError) as exc:
                file_problem = exc
        # Console copy: as asked; by default only on a terminal, or when there is no log file to write to.
        want_console = (_stderr_is_terminal() or log_dir is None) if console is None else bool(console)
        use_console = sys.stderr is not None and (want_console or (log_dir is not None and log_file is None))
        if use_console:
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setFormatter(OneLineFormatter(name, concise=True))
            console_handler.addFilter(_not_uncaught)  # the previous exception hook already prints those
            handlers.append(console_handler)
        for handler in handlers:
            if guard is not None:
                handler.addFilter(guard)
            root.addHandler(handler)
        root.setLevel(numeric)
        _state.handlers = handlers
        if install_hooks:
            _install_hooks()
        if capture_warnings and not _state.captured_warnings:
            logging.captureWarnings(True)
            _state.captured_warnings = True
        fault_file: Path | None = None
        if fault_log and log_file is not None:
            try:
                _state.fault = _FaultLog(log_file.with_name(f"{name}.crash.log"), name)
                fault_file = _state.fault.path
            except (OSError, RuntimeError, ValueError) as exc:
                _log.warning("native crash dumps are not available: %s", exc)
        _state.setup = LoggingSetup(name, numeric, log_file, use_console, fault_file)
        if file_problem is not None:
            _log.error("cannot write log files in %s (%s); logging to stderr only", log_dir, file_problem)
        _log.info(
            "logging started: process=%s pid=%d python=%s level=%s utc_offset=%s file=%s",
            name, os.getpid(), sys.version.split()[0], logging.getLevelName(numeric), time.strftime("%z"),
            log_file or "-",
        )
        return _state.setup


def set_level(level: int | str) -> int:
    """Change the level of everything that is logged (after the configuration has been read). Returns the level."""
    numeric = parse_level(level)
    with _state.lock:
        logging.getLogger().setLevel(numeric)
        if _state.setup is not None:
            _state.setup = replace(_state.setup, level=numeric)
    return numeric


def set_rotation(max_bytes: int, backup_count: int) -> None:
    """Change the size and number of rotated files of the running set-up (after the configuration has been read).

    Files beyond a reduced ``backup_count`` are deleted, so the disk budget shrinks at once.
    """
    with _state.lock:
        for handler in _state.handlers:
            if not isinstance(handler, SafeRotatingFileHandler):
                continue
            handler.acquire()
            try:
                factor = max(handler.hard_limit // max(handler.maxBytes, 1), 2)
                previous = handler.backupCount
                handler.maxBytes = max(int(max_bytes), 1024)
                handler.backupCount = max(int(backup_count), 1)
                handler.hard_limit = handler.maxBytes * factor
            finally:
                handler.release()
            for number in range(handler.backupCount + 1, previous + 1):
                try:
                    os.remove(f"{handler.baseFilename}.{number}")
                except OSError:
                    pass


def parse_level(level: int | str) -> int:
    """``"debug"`` / ``"INFO"`` / ``30`` / ``"30"`` as a logging level number; anything unusable means INFO."""
    if isinstance(level, bool):
        return logging.INFO
    if isinstance(level, int):
        return level if 0 < level <= logging.CRITICAL else logging.INFO  # a slip must not silence the log
    text = str(level).strip().upper()
    if text.isascii() and text.isdigit():
        return int(text) if 0 < int(text) <= logging.CRITICAL else logging.INFO
    known = logging.getLevelNamesMapping().get(text)
    return known if isinstance(known, int) and 0 < known <= logging.CRITICAL else logging.INFO


def current_setup() -> LoggingSetup | None:
    """The set-up made by the last :func:`configure_logging`, or None."""
    return _state.setup


def shutdown_logging() -> None:
    """Undo :func:`configure_logging`: close the handlers, give back the hooks and the previous root level.

    For tests and for an orderly end of a process; a process that simply exits does not need it.
    """
    with _state.lock:
        _remove_handlers()
        _uninstall_hooks()
        if _state.captured_warnings:
            logging.captureWarnings(False)
            _state.captured_warnings = False
        if _state.previous_level is not None:
            logging.getLogger().setLevel(_state.previous_level)
            _state.previous_level = None
        _state.setup = None


# --------------------------------------------------------------------------------------------------- exception hooks
def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
    try:
        if issubclass(exc_type, KeyboardInterrupt):
            _uncaught.info("stopped from the keyboard")
        else:
            _uncaught.critical(
                "uncaught exception: %s", _describe(exc_type, exc), exc_info=(exc_type, exc, tb), extra=_UNCAUGHT_MARK
            )
    except Exception:
        pass
    (_state.previous_excepthook or sys.__excepthook__)(exc_type, exc, tb)


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    try:
        if not issubclass(args.exc_type, SystemExit):
            value = args.exc_value if args.exc_value is not None else args.exc_type()
            _uncaught.critical(
                "uncaught exception in thread %s: %s",
                args.thread.name if args.thread is not None else "?", _describe(args.exc_type, value),
                exc_info=(args.exc_type, value, args.exc_traceback), extra=_UNCAUGHT_MARK,
            )
    except Exception:
        pass
    (_state.previous_thread_hook or threading.__excepthook__)(args)


def _unraisablehook(unraisable: Any) -> None:
    try:
        exc = unraisable.exc_value
        if exc is not None:
            _uncaught.error(
                "exception ignored %s %s: %s",
                unraisable.err_msg or "in", _safe_repr(unraisable.object), _describe(type(exc), exc),
                exc_info=(type(exc), exc, unraisable.exc_traceback), extra=_UNCAUGHT_MARK,
            )
    except Exception:
        pass
    (_state.previous_unraisable or sys.__unraisablehook__)(unraisable)


def _install_hooks() -> None:
    if _state.hooks:
        return
    _state.previous_excepthook, sys.excepthook = sys.excepthook, _excepthook
    _state.previous_thread_hook, threading.excepthook = threading.excepthook, _thread_excepthook
    _state.previous_unraisable, sys.unraisablehook = sys.unraisablehook, _unraisablehook
    _state.hooks = True


def _uninstall_hooks() -> None:
    if not _state.hooks:
        return
    if sys.excepthook is _excepthook:
        sys.excepthook = _state.previous_excepthook or sys.__excepthook__
    if threading.excepthook is _thread_excepthook:
        threading.excepthook = _state.previous_thread_hook or threading.__excepthook__
    if sys.unraisablehook is _unraisablehook:
        sys.unraisablehook = _state.previous_unraisable or sys.__unraisablehook__
    _state.previous_excepthook = _state.previous_thread_hook = _state.previous_unraisable = None
    _state.hooks = False


# ------------------------------------------------------------------------------------------------------------- private
def _remove_handlers() -> None:
    root = logging.getLogger()
    for handler in _state.handlers:
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    _state.handlers = []
    if _state.fault is not None:
        _state.fault.close()
        _state.fault = None


def _stderr_is_terminal() -> bool:
    try:
        return sys.stderr is not None and bool(sys.stderr.isatty())
    except Exception:
        return False


def _not_uncaught(record: logging.LogRecord) -> bool:
    return not getattr(record, "posekiosk_uncaught", False)


def _describe(exc_type: type[BaseException], exc: BaseException | None) -> str:
    try:
        return f"{exc_type.__name__}: {exc}"
    except Exception:
        return getattr(exc_type, "__name__", "exception")


def _safe_repr(value: object) -> str:
    try:
        text = repr(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    return text if len(text) <= 120 else text[:117] + "..."


__all__ = [
    "DEFAULT_MAX_BYTES", "DEFAULT_BACKUP_COUNT", "FloodGuard", "LoggingSetup", "OneLineFormatter", "RateLimiter",
    "SafeRotatingFileHandler", "configure_logging", "current_setup", "log_limited", "parse_level", "set_level",
    "set_rotation", "shutdown_logging",
]
