"""Process logging: one-line UTF-8 records, bounded rotating files, uncaught-exception hooks, flood protection."""
from __future__ import annotations

import faulthandler
import logging
import re
import subprocess
import sys
import threading
import types
import warnings
from pathlib import Path

import pytest

from posekiosk.core.logging_setup import (
    FloodGuard,
    OneLineFormatter,
    RateLimiter,
    SafeRotatingFileHandler,
    configure_logging,
    current_setup,
    log_limited,
    parse_level,
    set_level,
    set_rotation,
    shutdown_logging,
)
from posekiosk.core.paths import PROJECT_ROOT

LINE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} (DEBUG|INFO|WARNING|ERROR|CRITICAL) +(\S+) (\S+): (.*)$")
WINDOWS = sys.platform == "win32"


@pytest.fixture(autouse=True)
def restore_logging():
    """Whatever a test configures is taken down again, including the root level."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    shutdown_logging()
    root.setLevel(level)
    assert [h for h in root.handlers if isinstance(h, SafeRotatingFileHandler)] == []
    assert len(root.handlers) == len(handlers)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Collector(logging.Handler):
    """Keeps formatted messages in memory."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    @property
    def messages(self) -> list[str]:
        return [record.getMessage() for record in self.records]


def private_logger(name: str, *handlers: logging.Handler) -> logging.Logger:
    """A logger that is not part of the global tree, so a test cannot leak into another."""
    logger = logging.Logger(name, logging.DEBUG)
    for handler in handlers:
        logger.addHandler(handler)
    return logger


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def fields(line: str) -> tuple[str, str, str, str]:
    """(level, process, module, message) of a record line; fails the test if the line is not a record."""
    match = LINE.match(line)
    assert match is not None, line
    return match.group(1), match.group(2), match.group(3), match.group(4)


# ------------------------------------------------------------------------------------------------------------ records
def test_records_are_single_lines_with_time_level_process_module(tmp_path):
    setup = configure_logging("engine", tmp_path / "log", "INFO", console=False)
    assert setup.log_file == tmp_path / "log" / "engine.log" and setup.console is False and setup.level == logging.INFO
    assert current_setup() == setup
    log = logging.getLogger("posekiosk.perception.capture")
    log.info("camera opened: %s at %d fps", "USB 카메라", 30)
    log.warning("two\nlines\r\nand a third")
    log.debug("not written at INFO")
    logging.getLogger("thirdparty.lib").error("from a library")
    shutdown_logging()

    lines = read_lines(tmp_path / "log" / "engine.log")
    parsed = [fields(line) for line in lines]  # every line is a complete record
    assert ("INFO", "engine", "posekiosk.perception.capture", "camera opened: USB 카메라 at 30 fps") in parsed
    assert ("WARNING", "engine", "posekiosk.perception.capture", "two\\nlines\\nand a third") in parsed
    assert ("ERROR", "engine", "thirdparty.lib", "from a library") in parsed
    assert not any("not written" in line for line in lines)
    assert any("logging started: process=engine" in line for line in lines)  # every start is visible in the file
    assert "USB 카메라".encode("utf-8") in (tmp_path / "log" / "engine.log").read_bytes()


def test_a_traceback_follows_its_record_as_marked_lines(tmp_path):
    configure_logging("app", tmp_path, console=False)
    try:
        raise ValueError("bad value\nsecond line")
    except ValueError:
        logging.getLogger("posekiosk.app.session").exception("step failed")
    shutdown_logging()
    lines = read_lines(tmp_path / "app.log")
    index = next(i for i, line in enumerate(lines) if line.endswith("posekiosk.app.session: step failed"))
    assert fields(lines[index])[0] == "ERROR"
    detail = lines[index + 1:]
    assert detail and all(line.startswith("    | ") for line in detail)
    assert detail[0] == "    | Traceback (most recent call last):"
    assert any("ValueError: bad value" in line for line in detail)
    # every line of the file is either a record or a marked continuation: nothing can be mistaken for a record
    assert all(LINE.match(line) or line.startswith("    | ") for line in lines)


def test_bad_format_arguments_do_not_lose_the_record(tmp_path):
    # (a private logger: pytest's own capture handler deliberately fails a test on a bad format string)
    handler = SafeRotatingFileHandler(tmp_path / "app.log")
    handler.setFormatter(OneLineFormatter("app"))
    log = private_logger("posekiosk.app", handler)
    log.warning("needs %d numbers %d", "only one")
    log.warning("the next record is fine")
    handler.close()
    lines = read_lines(tmp_path / "app.log")
    assert len(lines) == 2 and all(LINE.match(line) for line in lines) and handler.write_failures == 0
    assert "needs %d numbers %d" in lines[0] and "only one" in lines[0]


def test_one_record_cannot_blow_the_size_budget(tmp_path):
    handler = SafeRotatingFileHandler(tmp_path / "app.log")
    handler.setFormatter(OneLineFormatter("app"))
    log = private_logger("posekiosk.app", handler)
    log.info("huge %s", "x" * 1_000_000)

    def descend(depth: int) -> None:
        if depth == 0:
            raise RuntimeError("deep")
        and_again(depth)

    def and_again(depth: int) -> None:  # two alternating frames, so the traceback cannot be folded by Python itself
        descend(depth - 1)

    try:
        descend(120)
    except RuntimeError:
        log.exception("deep failure")
    handler.close()
    lines = read_lines(tmp_path / "app.log")
    assert len(lines[0]) < 9000 and lines[0].endswith("more characters cut]")
    detail = [line for line in lines if line.startswith("    | ")]
    assert len(detail) <= 301 and any("lines cut]" in line for line in detail)
    assert detail[0].endswith("Traceback (most recent call last):") and detail[-1].endswith("RuntimeError: deep")


def test_console_copy_is_concise(tmp_path, capsys):
    setup = configure_logging("engine", tmp_path, "DEBUG", console=True)
    assert setup.console is True
    logging.getLogger("posekiosk.core.config").debug("loaded %d settings", 66)
    shutdown_logging()
    console = capsys.readouterr().err.splitlines()
    assert any(re.match(r"^\d\d:\d\d:\d\d\.\d{3} D engine core\.config: loaded 66 settings$", line) for line in console)
    assert any("DEBUG" in line and "posekiosk.core.config: loaded 66 settings" in line for line in read_lines(tmp_path / "engine.log"))


def test_console_only_when_there_is_no_directory(capsys):
    setup = configure_logging("tool", None)
    assert setup.log_file is None and setup.console is True
    logging.getLogger("posekiosk.tool").info("hello")
    shutdown_logging()
    assert "I tool tool: hello" in capsys.readouterr().err


def test_no_console_copy_by_default_when_stderr_is_not_a_terminal(tmp_path, capsys):
    setup = configure_logging("engine", tmp_path)  # under pytest stderr is captured, hence not a terminal
    assert setup.console is False
    logging.getLogger("posekiosk.x").warning("file only")
    shutdown_logging()
    assert "file only" not in capsys.readouterr().err


def test_an_unusable_log_directory_degrades_to_stderr(tmp_path, capsys):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    setup = configure_logging("engine", blocker / "log", console=False)
    assert setup.log_file is None and setup.console is True
    logging.getLogger("posekiosk.engine").warning("still heard")
    shutdown_logging()
    err = capsys.readouterr().err
    assert "cannot write log files" in err and "still heard" in err


def test_configuring_again_replaces_the_previous_setup(tmp_path):
    configure_logging("first", tmp_path, console=False)
    configure_logging("second", tmp_path, console=False)
    ours = [h for h in logging.getLogger().handlers if isinstance(h, SafeRotatingFileHandler)]
    assert len(ours) == 1 and Path(ours[0].baseFilename).name == "second.log"
    logging.getLogger("posekiosk.x").info("where does this go")
    shutdown_logging()
    assert any("where does this go" in line for line in read_lines(tmp_path / "second.log"))
    assert not any("where does this go" in line for line in read_lines(tmp_path / "first.log"))


def test_process_name_cannot_escape_the_log_directory(tmp_path):
    setup = configure_logging("..\\..\\evil/name", tmp_path, console=False)
    assert setup.log_file is not None and setup.log_file.parent == tmp_path
    assert setup.process_name == ".._.._evil_name"


def test_levels():
    assert parse_level("debug") == logging.DEBUG and parse_level(" Warning ") == logging.WARNING
    assert parse_level(logging.ERROR) == logging.ERROR and parse_level("ERROR") == logging.ERROR
    assert parse_level("nonsense") == logging.INFO and parse_level(-5) == logging.INFO and parse_level(True) == logging.INFO
    assert parse_level("NOTSET") == logging.INFO and parse_level(0) == logging.INFO
    assert parse_level("10") == logging.DEBUG and parse_level("999") == logging.INFO


def test_set_level_after_the_configuration_is_known(tmp_path):
    configure_logging("engine", tmp_path, "INFO", console=False)
    log = logging.getLogger("posekiosk.engine")
    log.debug("first debug")
    assert set_level("DEBUG") == logging.DEBUG
    now = current_setup()
    assert now is not None and now.level == logging.DEBUG
    log.debug("second debug")
    shutdown_logging()
    text = (tmp_path / "engine.log").read_text(encoding="utf-8")
    assert "second debug" in text and "first debug" not in text


def test_rotation_limits_can_follow_the_configuration(tmp_path):
    configure_logging("engine", tmp_path, console=False, max_bytes=2048, backup_count=4, flood_guard=False)
    log = logging.getLogger("posekiosk.engine")
    for number in range(200):
        log.info("frame %04d %s", number, "x" * 60)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [
        "engine.log", "engine.log.1", "engine.log.2", "engine.log.3", "engine.log.4"]
    set_rotation(max_bytes=4096, backup_count=2)  # what the configuration says, once it has been read
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["engine.log", "engine.log.1", "engine.log.2"]
    for number in range(200, 600):
        log.info("frame %04d %s", number, "x" * 60)
    shutdown_logging()
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["engine.log", "engine.log.1", "engine.log.2"]
    sizes = [entry.stat().st_size for entry in tmp_path.iterdir()]
    assert max(sizes) <= 4096 and max(sizes) > 2048  # the new size is in force
    set_rotation(1, 1)  # harmless when nothing is configured


def test_a_data_folder_with_korean_characters(tmp_path):
    folder = tmp_path / "키오스크 데이터" / "로그"
    setup = configure_logging("엔진", folder, console=False)
    assert setup.log_file == folder / "엔진.log"
    logging.getLogger("posekiosk.engine").info("카메라 연결됨")
    shutdown_logging()
    assert fields(read_lines(folder / "엔진.log")[-1]) == ("INFO", "엔진", "posekiosk.engine", "카메라 연결됨")


def test_python_warnings_reach_the_log(tmp_path):
    configure_logging("engine", tmp_path, console=False)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("careful now", RuntimeWarning, stacklevel=1)
    shutdown_logging()
    lines = [line for line in read_lines(tmp_path / "engine.log") if "careful now" in line]
    assert len(lines) == 1 and fields(lines[0])[:3] == ("WARNING", "engine", "py.warnings")


# ----------------------------------------------------------------------------------------------------------- rotation
def test_rotation_bounds_the_disk_space(tmp_path):
    configure_logging("engine", tmp_path, console=False, max_bytes=2048, backup_count=2, flood_guard=False)
    log = logging.getLogger("posekiosk.engine")
    for number in range(400):
        log.info("frame %04d %s", number, "x" * 60)
    shutdown_logging()
    files = sorted(entry.name for entry in tmp_path.iterdir())
    assert files == ["engine.log", "engine.log.1", "engine.log.2"]
    assert all(entry.stat().st_size <= 2048 for entry in tmp_path.iterdir())
    newest = read_lines(tmp_path / "engine.log")
    assert "frame 0399" in newest[-1] and all(LINE.match(line) for line in newest)


def test_blocked_rotation_loses_no_records(tmp_path):
    path = tmp_path / "engine.log"
    handler = SafeRotatingFileHandler(path, max_bytes=1024, backup_count=2, retry_s=0.0, hard_limit_factor=100)
    handler.setFormatter(OneLineFormatter("engine"))
    log = private_logger("rotation", handler)
    for number in range(5):
        log.info("early %02d %s", number, "x" * 40)
    with open(path, "rb"):  # another program has the log open: on Windows it cannot be renamed now
        for number in range(40):
            log.info("blocked %02d %s", number, "x" * 40)
        if WINDOWS:
            assert handler.rollover_failures > 0 and not (tmp_path / "engine.log.1").exists()
            text = path.read_text(encoding="utf-8")
            assert all(f"blocked {number:02d} " in text for number in range(40)) and "early 00 " in text
            assert "log rotation is blocked" in text
    for number in range(40):
        log.info("later %02d %s", number, "x" * 40)
    handler.close()
    assert (tmp_path / "engine.log.1").exists()  # rotation resumed once the file was released
    assert handler.write_failures == 0
    assert "later 39 " in path.read_text(encoding="utf-8")


@pytest.mark.skipif(not WINDOWS, reason="renaming an open file only fails on Windows")
def test_a_log_that_cannot_rotate_still_cannot_fill_the_disk(tmp_path):
    path = tmp_path / "engine.log"
    handler = SafeRotatingFileHandler(path, max_bytes=1024, backup_count=1, retry_s=0.0, hard_limit_factor=3)
    handler.setFormatter(OneLineFormatter("engine"))
    log = private_logger("rotation", handler)
    log.info("first")
    with open(path, "rb"):
        for number in range(600):
            log.info("flood %03d %s", number, "x" * 60)
            assert path.stat().st_size <= handler.hard_limit + 512
        assert handler.truncations >= 1
    handler.close()
    lines = read_lines(path)
    text = "\n".join(lines)
    # the newest records survive, the oldest are gone, the file says what happened, and every line is whole
    assert "flood 599 " in text and "log shortened" in text and "flood 000 " not in text
    assert all(LINE.match(line) for line in lines)


def test_write_errors_are_counted_not_raised(tmp_path, capsys):
    handler = SafeRotatingFileHandler(tmp_path / "engine.log", max_bytes=4096, backup_count=1)
    handler.setFormatter(OneLineFormatter("engine"))
    log = private_logger("writes", handler)

    class Full:
        def write(self, text: str) -> int:
            raise OSError(28, "No space left on device")

        def flush(self) -> None:
            pass

        def tell(self) -> int:
            return 10

        def close(self) -> None:
            pass

    real_stream, handler.stream = handler.stream, Full()  # type: ignore[assignment]
    for _ in range(50):
        log.error("cannot be written")
    handler.stream = real_stream
    handler.close()
    assert handler.write_failures == 50
    err = capsys.readouterr().err
    assert err.count("posekiosk logging: cannot write") == 1  # one complaint a minute, not one per record


# -------------------------------------------------------------------------------------------------------------- hooks
def test_uncaught_exception_is_logged_and_still_shown(tmp_path, monkeypatch):
    shown: list[tuple] = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc_info: shown.append(exc_info))  # stands in for Python's own hook
    configure_logging("app", tmp_path, console=False)
    try:
        raise ValueError("boom")
    except ValueError as exc:
        exc_info = (type(exc), exc, exc.__traceback__)
    sys.excepthook(*exc_info)
    shutdown_logging()

    lines = read_lines(tmp_path / "app.log")
    index = next(i for i, line in enumerate(lines) if "uncaught exception: ValueError: boom" in line)
    assert fields(lines[index])[:3] == ("CRITICAL", "app", "posekiosk.uncaught")
    assert lines[index + 1] == "    | Traceback (most recent call last):"
    assert any("test_uncaught_exception_is_logged_and_still_shown" in line for line in lines[index + 1:])
    assert shown == [exc_info]  # the traceback is not swallowed: the previous hook got it unchanged
    assert not sys.excepthook(*exc_info) and len(shown) == 2  # after shutdown the previous hook is back in place


def test_uncaught_exception_is_not_printed_twice_on_the_console(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "excepthook", lambda *exc_info: sys.stderr.write("TRACEBACK FROM PYTHON\n"))
    configure_logging("app", tmp_path, console=True)
    sys.excepthook(RuntimeError, RuntimeError("once"), None)
    shutdown_logging()
    err = capsys.readouterr().err
    assert err.count("TRACEBACK FROM PYTHON") == 1 and "uncaught exception" not in err
    assert "uncaught exception: RuntimeError: once" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_keyboard_interrupt_is_not_reported_as_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", lambda *exc_info: None)
    configure_logging("app", tmp_path, console=False)
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    shutdown_logging()
    text = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "stopped from the keyboard" in text and "CRITICAL" not in text


def test_exception_in_a_thread_is_logged_and_still_shown(tmp_path, monkeypatch):
    shown: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", shown.append)
    configure_logging("engine", tmp_path, console=False)

    def work() -> None:
        raise RuntimeError("thread boom")

    thread = threading.Thread(target=work, name="capture-7")
    thread.start()
    thread.join(timeout=10)
    quiet = threading.Thread(target=lambda: sys.exit(0), name="leaves-quietly")
    quiet.start()
    quiet.join(timeout=10)
    shutdown_logging()

    lines = read_lines(tmp_path / "engine.log")
    index = next(i for i, line in enumerate(lines) if "uncaught exception in thread capture-7: RuntimeError: thread boom" in line)
    assert fields(lines[index])[0] == "CRITICAL"
    assert any("in work" in line for line in lines[index + 1:])
    assert not any("leaves-quietly" in line for line in lines)  # SystemExit in a thread is not an error
    assert [args.exc_type for args in shown] == [RuntimeError, SystemExit]


def test_exception_in_a_destructor_is_logged(tmp_path, monkeypatch):
    shown: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", shown.append)
    configure_logging("engine", tmp_path, console=False)
    try:
        raise OSError("device gone")
    except OSError as exc:
        event = types.SimpleNamespace(exc_type=OSError, exc_value=exc, exc_traceback=exc.__traceback__,
                                      err_msg=None, object=test_exception_in_a_destructor_is_logged)
    sys.unraisablehook(event)  # type: ignore[arg-type]  # the interpreter passes an object with exactly these fields
    shutdown_logging()
    text = (tmp_path / "engine.log").read_text(encoding="utf-8")
    assert "exception ignored in" in text and "OSError: device gone" in text and shown == [event]


def test_hooks_are_restored_and_not_stacked(tmp_path):
    before = (sys.excepthook, threading.excepthook, sys.unraisablehook)
    configure_logging("a", tmp_path, console=False)
    installed = (sys.excepthook, threading.excepthook, sys.unraisablehook)
    configure_logging("b", tmp_path, console=False)
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == installed
    assert all(new is not old for new, old in zip(installed, before))
    shutdown_logging()
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == before
    shutdown_logging()  # harmless twice

    configure_logging("c", tmp_path, console=False, install_hooks=False)
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == before


def test_fault_log_is_opt_in(tmp_path):
    was_enabled = faulthandler.is_enabled()
    setup = configure_logging("engine", tmp_path, console=False)
    assert setup.fault_file is None and not (tmp_path / "engine.crash.log").exists()
    assert faulthandler.is_enabled() == was_enabled  # the process-wide fault handler is left alone unless asked


def test_fault_log_in_a_process_of_its_own(tmp_path):
    # In a child process, because the fault handler is process-wide and pytest uses it too.
    script = (
        "import faulthandler, sys, threading\n"
        "from posekiosk.core.logging_setup import configure_logging, shutdown_logging\n"
        "setup = configure_logging('engine', sys.argv[1], console=False, fault_log=True)\n"
        "assert faulthandler.is_enabled() and setup.fault_file is not None\n"
        "assert setup.fault_file.name == 'engine.crash.log' and setup.fault_file.parent == setup.log_file.parent\n"
        "setup = configure_logging('engine', sys.argv[1], console=False, fault_log=True)  # again: no second watcher\n"
        "assert sum(thread.name == 'posekiosk-fault-log' for thread in threading.enumerate()) == 1\n"
        "shutdown_logging()\n"
        "assert not faulthandler.is_enabled()\n"
        "assert not any(thread.name == 'posekiosk-fault-log' for thread in threading.enumerate())\n"
        "sys.stdout.write('done')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0 and result.stdout == "done", result.stderr
    headers = [line for line in read_lines(tmp_path / "engine.crash.log") if line.startswith("--- ")]
    assert len(headers) == 2 and all(" engine pid " in line and line.endswith("started ---") for line in headers)


# ---------------------------------------------------------------------------------------------------------- throttling
def test_rate_limiter_decisions():
    clock = FakeClock()
    limiter = RateLimiter(10.0, clock=clock)
    assert limiter.check("camera") == (True, 0)
    assert limiter.check("camera") == (False, 1) and limiter.check("camera") == (False, 2)
    assert limiter.check("other") == (True, 0)  # keys are independent
    clock.now += 9.75
    assert limiter.check("camera") == (False, 3)
    clock.now += 0.25
    assert limiter.check("camera") == (True, 3)  # through again, and it knows what was held back
    assert limiter.check("camera") == (False, 1)
    assert limiter.check("fast", interval_s=1.0) == (True, 0)
    clock.now += 1.0
    assert limiter.check("fast", interval_s=1.0) == (True, 0)
    limiter.reset("camera")
    assert limiter.check("camera") == (True, 0)
    limiter.reset()
    assert limiter.check("other") == (True, 0)


def test_rate_limiter_memory_is_bounded():
    limiter = RateLimiter(10.0, max_keys=8, clock=FakeClock())
    for number in range(1000):
        assert limiter.check(("track", number)) == (True, 0)
    assert limiter.check(("track", 999)) == (False, 1)  # recent keys are still known
    assert limiter.check(("track", 992)) == (False, 1)
    assert limiter.check(("track", 991)) == (True, 0)  # older ones were forgotten: only max_keys are remembered


def test_a_camera_error_at_30_hz_becomes_a_few_lines_a_minute():
    clock = FakeClock()
    limiter = RateLimiter(10.0, clock=clock)
    collector = Collector()
    log = private_logger("posekiosk.perception.capture", collector)
    logged = 0
    for frame in range(30 * 60):  # one minute of failures at camera rate
        clock.now = 1000.0 + frame / 30.0
        logged += limiter.log(log, logging.ERROR, "camera read failed: %s (frame %d)", "timeout", frame)
    assert logged == len(collector.records) == 6
    assert collector.messages[0] == "camera read failed: timeout (frame 0)"
    assert collector.messages[1] == "camera read failed: timeout (frame 300) (+299 similar not logged)"
    assert all(record.levelno == logging.ERROR for record in collector.records)
    # the record still points at the code that reported the problem, not at the helper
    assert {record.funcName for record in collector.records} == {"test_a_camera_error_at_30_hz_becomes_a_few_lines_a_minute"}
    # a different message is not held back by the first one
    assert limiter.log(log, logging.ERROR, "camera reopened") is True
    # a disabled level costs nothing and counts nothing
    quiet = private_logger("quiet", collector)
    quiet.setLevel(logging.ERROR)
    assert limiter.log(quiet, logging.INFO, "not interesting") is False


def test_log_limited_helper():
    collector = Collector()
    log = private_logger("posekiosk.test.limited", collector)
    assert log_limited(log, logging.WARNING, "unique message %s for this test", "a", interval_s=60.0) is True
    assert log_limited(log, logging.WARNING, "unique message %s for this test", "b", interval_s=60.0) is False
    assert log_limited(log, logging.WARNING, "unique message %s for this test", "c", interval_s=60.0, key="own key") is True
    assert log_limited(log, logging.WARNING, "bad arguments %d", "x", interval_s=60.0) is True  # never raises
    first_two = [record.getMessage() for record in collector.records[:2]]
    assert first_two == ["unique message a for this test", "unique message c for this test"]
    assert collector.records[0].funcName == "test_log_limited_helper" and len(collector.records) == 3


def test_limited_logging_keeps_exception_details():
    clock = FakeClock()
    limiter = RateLimiter(5.0, clock=clock)
    collector = Collector()
    log = private_logger("posekiosk.test.exc", collector)
    for _ in range(3):
        try:
            raise OSError("usb unplugged")
        except OSError:
            limiter.log(log, logging.ERROR, "capture failed with %(what)s", {"what": "an error"}, exc_info=True)
        clock.now += 5.0
    assert collector.messages == ["capture failed with an error"] * 3
    assert all(record.exc_info and record.exc_info[0] is OSError for record in collector.records)


def test_flood_guard_throttles_a_runaway_call_site():
    clock = FakeClock()
    guard = FloodGuard(burst=5, interval_s=2.0, clock=clock)
    collector = Collector()
    collector.addFilter(guard)
    second = Collector()
    second.addFilter(guard)  # the same guard on two handlers decides once per record
    log = private_logger("posekiosk.runaway", collector, second)

    def fail(number: int) -> None:
        log.error("exception in the frame loop %d", number)  # the one call site that runs away

    for number in range(100):  # 100 records, no time passes
        fail(number)
    assert collector.messages == [f"exception in the frame loop {n}" for n in range(5)] == second.messages
    log.error("another call site is not affected")
    for number in range(100):
        log.debug("debug output is never throttled %d", number)
    assert len(collector.records) == 106

    clock.now += 2.0  # one more record may pass, and it reports the gap
    for number in range(100, 103):
        fail(number)
    assert collector.messages[-1] == "exception in the frame loop 100 [flood guard: 95 similar record(s) dropped]"
    assert second.messages[-1] == collector.messages[-1] and len(collector.records) == 107

    clock.now += 1000.0  # after a long quiet time the full burst is available again, and no more
    for number in range(200, 300):
        fail(number)
    assert len(collector.records) == 107 + 5


def test_flood_guard_leaves_a_steady_status_line_alone():
    clock = FakeClock()
    guard = FloodGuard(clock=clock)  # the defaults used by configure_logging
    collector = Collector()
    collector.addFilter(guard)
    log = private_logger("posekiosk.supervisor.health", collector)
    for second in range(4 * 3600):  # a status line once a second for four hours, from one line of code
        clock.now = 1000.0 + second
        log.info("health: fps=%d", 30)
    assert len(collector.records) == 4 * 3600
    assert not any("flood guard" in record.getMessage() for record in collector.records[-100:])

    def runaway(number: int) -> None:
        log.error("frame %d failed", number)

    for frame in range(30 * 600):  # ten minutes of an error at camera rate
        clock.now = 20_000.0 + frame / 30.0
        runaway(frame)
    errors = [record for record in collector.records if record.levelno == logging.ERROR]
    assert 100 + 2 * 600 - 5 <= len(errors) <= 100 + 2 * 600 + 5  # the first hundred, then two a second


def test_flood_guard_in_the_configured_log(tmp_path):
    configure_logging("engine", tmp_path, console=False)
    log = logging.getLogger("posekiosk.engine.pipeline")
    for number in range(1000):
        log.error("unexpected failure %d", number)
    shutdown_logging()
    written = [line for line in read_lines(tmp_path / "engine.log") if "unexpected failure" in line]
    assert len(written) in (100, 101)  # the default burst (one more if the loop was stalled for seconds); 900 cost nothing
