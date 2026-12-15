"""Tests for posekiosk.platform.win: real calls on this PC, every one per-process and self-reverting.

Nothing here changes machine state: priority class, QoS, timer requests, power requests and CPU sets belong to the
pytest process and are restored by each test (and by the process exit at the latest); the window tests use a hidden
window of their own that is never shown or activated. Exact-hardware assertions (4 P-cores + 4 E-cores) hold for the
kiosk PC (GMKtec K17, Core Ultra 5 226V); run with ``POSEKIOSK_TEST_HW=any`` on other machines.
"""
from __future__ import annotations

import ctypes
import dataclasses
import json
import logging
import os
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from posekiosk.platform import win

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows platform layer")

ROOT = Path(__file__).resolve().parents[2]
HW = os.environ.get("POSEKIOSK_TEST_HW", "dev").strip().lower()
ON_KIOSK_PC = HW in ("dev", "kiosk")


# ------------------------------------------------------------------------------------------------------------ helpers
def _name(tag: str) -> str:
    """A single-instance name unique to this test run (deterministic: pid + tag)."""
    return f"pytest-{os.getpid()}-{tag}"


def _in_thread(fn: Callable[[], Any]) -> Any:
    """Run ``fn`` in a fresh thread (so thread-level changes never touch the main test thread) and return its value."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the test thread
            box["error"] = exc

    thread = threading.Thread(target=run, name="platform-test")
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "helper thread hung"
    if "error" in box:
        raise box["error"]
    return box["value"]


def _run_child(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args], cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )


@pytest.fixture(autouse=True)
def _fresh_log_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test sees first-time warnings (the module logs a repeating failure at WARNING only a few times)."""
    monkeypatch.setattr(win, "_warn_counts", {})
    monkeypatch.setattr(win, "_reported_unavailable", set())


@pytest.fixture
def restore() -> Iterator[None]:
    """Undo all process-level tuning after the test and check that the pytest process is back where it was."""
    priority = win.get_priority_class()
    throttling = win.power_throttling_state()
    error_mode = win.get_error_mode()
    cpu_sets = win.process_cpu_sets()
    try:
        yield
    finally:
        assert win.restore_process()
        assert win.get_priority_class() == priority
        assert win.power_throttling_state() == throttling
        assert win.get_error_mode() == error_mode
        assert win.process_cpu_sets() == cpu_sets
        assert win.tuning_state()["timer_ms_requested"] == []
        assert win.tuning_state()["keep_awake"] is None


@pytest.fixture
def hidden_window() -> Iterator[int]:
    """A never-shown, non-activating popup window owned by the test thread."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    create = user32.CreateWindowExW
    create.restype = ctypes.c_void_p
    create.argtypes = [ctypes.c_ulong, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    destroy = user32.DestroyWindow
    destroy.argtypes = [ctypes.c_void_p]
    destroy.restype = ctypes.c_int
    ws_popup, ws_ex_toolwindow, ws_ex_noactivate = 0x80000000, 0x00000080, 0x08000000
    hwnd = create(ws_ex_toolwindow | ws_ex_noactivate, "STATIC", "posekiosk platform test", ws_popup, 0, 0, 16, 16,
                  None, None, None, None)
    assert hwnd, f"CreateWindowExW failed ({ctypes.get_last_error()})"
    try:
        yield int(hwnd)
    finally:
        destroy(hwnd)


def _show_cursor_raw() -> Callable[[bool], int]:
    fn = ctypes.WinDLL("user32").ShowCursor
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    return lambda show: int(fn(1 if show else 0))


# ----------------------------------------------------------------------------------------------------------- imports
def test_platform_package_imports_with_only_the_standard_library() -> None:
    """The supervisor must start even when Smart App Control refuses NumPy: no third-party import at all."""
    code = r"""
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"numpy", "PySide6", "shiboken6", "openvino", "comtypes", "psutil", "cv2", "scipy"}:
            raise ImportError("blocked: " + name)
        return None
sys.meta_path.insert(0, Block())
from posekiosk.platform import displays, sysinfo, win
print("ok", win.IS_WINDOWS, displays.IS_WINDOWS, sysinfo.IS_WINDOWS)
"""
    done = _run_child(code)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split() == ["ok", "True", "True", "True"]


# --------------------------------------------------------------------------------------------------- single instance
def test_single_instance_guard_and_messages_in_one_process() -> None:
    name = _name("guard")
    received: list[str] = []
    arrived = threading.Event()
    first = win.SingleInstance(name)
    try:
        assert first.available and first.primary and not first.already_running
        assert first.listen(lambda message: (received.append(message), arrived.set()))
        second = win.SingleInstance(name)
        assert second.available and second.already_running and not second.primary
        assert second.signal("show admin")
        assert arrived.wait(5.0)
        assert received == ["show admin"]
        arrived.clear()
        assert win.signal_instance(name, "안녕하세요\nkiosk")  # one line, UTF-8 intact
        assert arrived.wait(5.0)
        assert received[-1] == "안녕하세요 kiosk"
        arrived.clear()
        assert win.signal_instance(name, "x" * 5000)  # cut to 1024 bytes
        assert arrived.wait(5.0)
        assert received[-1] == "x" * 1024
        assert not first.signal("to myself")  # the primary has nobody to signal
    finally:
        first.release()
    assert not first.primary
    third = win.SingleInstance(name)  # the name died with the primary's handle
    try:
        assert third.primary and not third.already_running
    finally:
        third.release()


def test_single_instance_polling_without_a_listener() -> None:
    name = _name("poll")
    with win.SingleInstance(name) as primary:
        assert primary.primary
        assert primary.poll_messages() == []
        assert win.signal_instance(name, "one")
        assert win.signal_instance(name, "two")
        assert primary.poll_messages() == ["one", "two"]
        assert primary.poll_messages() == []
        for _ in range(8):  # more than the 4 KB mailbox holds: extra messages are dropped, never an error
            assert win.signal_instance(name, "y" * 1000)
        messages = primary.poll_messages()
        assert 1 <= len(messages) <= 4 and all(m == "y" * 1000 for m in messages)


def test_signal_without_a_running_instance_is_false() -> None:
    started = time.perf_counter()
    assert win.signal_instance(_name("nobody")) is False
    assert time.perf_counter() - started < 1.0


def test_signal_is_refused_by_an_instance_that_is_going_away() -> None:
    """A launch racing a primary that exits must not report success (it should try to become primary)."""
    name = _name("closing")
    with win.SingleInstance(name) as primary:
        box = primary._mailbox
        assert box is not None
        magic, version, pid, used, sequence = struct.unpack_from("<IIIII", box, 0)
        assert pid == os.getpid()
        struct.pack_into("<IIIII", box, 0, magic, version, 999_999, used, sequence)  # a pid that cannot exist
        assert win.signal_instance(name, "to a dead primary", timeout_s=0.2) is False
        struct.pack_into("<IIIII", box, 0, 0, version, pid, used, sequence)  # what release() does first
        assert win.signal_instance(name, "to a closing primary", timeout_s=0.2) is False
        struct.pack_into("<IIIII", box, 0, magic, version, pid, used, sequence)
        assert win.signal_instance(name, "alive again")
        assert primary.poll_messages() == ["alive again"]


def test_single_instance_across_processes() -> None:
    name = _name("cross")
    child = r"""
import sys
from posekiosk.platform import win
guard = win.SingleInstance(sys.argv[1])
if guard.already_running:
    sys.exit(3 if guard.signal(sys.argv[2]) else 4)
guard.release()
sys.exit(0 if guard.available else 5)
"""
    received: list[str] = []
    arrived = threading.Event()
    with win.SingleInstance(name) as primary:
        primary.listen(lambda message: (received.append(message), arrived.set()))
        done = _run_child(child, name, "hello from a second launch")
        assert done.returncode == 3, done.stderr[-2000:]
        assert arrived.wait(5.0)
        assert received == ["hello from a second launch"]
    done = _run_child(child, name, "nobody listens")
    assert done.returncode == 0, done.stderr[-2000:]  # the child became the primary itself


# ----------------------------------------------------------------------------------------------------- tune_process
def test_tune_engine_applies_and_restores(restore: None) -> None:
    before_state = win.execution_state() or 0
    report = win.tune_process("engine")
    json.dumps(report)  # the report goes into the log as JSON
    assert report["ok"], report
    assert report["failed"] == []
    assert report["priority"]["after"] == "high" == win.get_priority_class()
    assert report["high_qos"]["control_mask"] == 5 and report["high_qos"]["state_mask"] == 0
    assert win.power_throttling_state() == {"control_mask": 5, "state_mask": 0}
    assert report["timer"]["requested_ms"] == 1
    assert report["timer"]["current_ms"] <= 1.0 + 1e-6
    assert win.timer_resolution()["current_ms"] <= 1.0 + 1e-6
    assert report["keep_awake"]["system"] and not report["keep_awake"]["display"]
    assert (win.execution_state() or 0) & 0x1
    assert report["error_mode"]["ok"]
    assert report["cpu"]["requested"] == "default" and report["cpu"]["process_cpu_sets"] == []
    assert report["memory_priority"] == 5
    assert win.restore_process()
    assert ((win.execution_state() or 0) & ~before_state) & 0x3 == 0  # nothing of ours is held any more


def test_tune_app_holds_display_and_system(restore: None) -> None:
    report = win.tune_process("app")
    assert report["ok"], report
    assert report["keep_awake"]["display"] and report["keep_awake"]["system"]
    assert (win.execution_state() or 0) & 0x3 == 0x3


def test_tune_supervisor_stays_normal_and_needs_no_timer(restore: None) -> None:
    report = win.tune_process("supervisor")
    assert report["ok"], report
    assert report["priority"]["after"] == "normal"
    assert "timer" not in report
    assert win.tuning_state()["timer_ms_requested"] == []
    assert (win.execution_state() or 0) & 0x3 == 0x3


def test_tune_with_a_custom_plan_prefers_performance_cores(restore: None) -> None:
    plan = dataclasses.replace(win.ROLE_PLANS["engine"], priority="keep", timer_ms=None, keep_system=False,
                               cpu_sets="performance", quiet_errors=False)
    report = win.tune_process("engine", plan)
    assert report["ok"], report
    assert "priority" not in report and "timer" not in report and "keep_awake" not in report
    layout = win.cpu_layout()
    expected = list(layout.performance_ids) if layout.hybrid else []
    assert report["cpu"]["process_cpu_sets"] == expected == win.process_cpu_sets()


def test_tune_unknown_role_uses_the_engine_plan(restore: None, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.win"):
        report = win.tune_process("bogus-role")
    assert report["plan"] == dataclasses.asdict(win.ROLE_PLANS["engine"])
    assert any("unknown role" in r.getMessage() for r in caplog.records)


def test_exit_cleanup_runs_at_interpreter_exit() -> None:
    child = r"""
import atexit, json
from posekiosk.platform import win
def after_cleanup():   # registered before tune_process, so it runs after the module's own exit handler
    state = win.tuning_state()
    print(json.dumps({"priority": state["priority"], "timer": state["timer_ms_requested"],
                      "awake": state["keep_awake"], "throttling": state["power_throttling"]}))
atexit.register(after_cleanup)
report = win.tune_process("app")
print(json.dumps({"ok": report["ok"], "priority": report["priority"]["after"]}))
"""
    done = _run_child(child)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    assert lines[0] == {"ok": True, "priority": "high"}
    assert lines[1] == {"priority": "normal", "timer": [], "awake": None,
                        "throttling": {"control_mask": 0, "state_mask": 0}}


# --------------------------------------------------------------------------------------------- process-level pieces
def test_priority_class_helpers(restore: None, caplog: pytest.LogCaptureFixture) -> None:
    assert win.set_priority_class("above_normal")
    assert win.get_priority_class() == "above_normal"
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.win"):
        assert win.set_priority_class("realtime")  # refused: HIGH instead
    assert win.get_priority_class() == "high"
    assert any("REALTIME" in r.getMessage() for r in caplog.records)
    assert win.set_priority_class("no-such-class") is False


def test_timer_resolution_request_and_release() -> None:
    resolution = win.timer_resolution()
    assert resolution is not None
    assert 0.0 < resolution["finest_ms"] <= resolution["current_ms"] <= resolution["coarsest_ms"] <= 20.0
    try:
        assert win.request_timer_resolution(1)
        assert win.request_timer_resolution(1)  # the same period is not stacked
        assert win.tuning_state()["timer_ms_requested"] == [1]
        assert win.timer_resolution()["current_ms"] <= 1.0 + 1e-6
    finally:
        assert win.release_timer_resolution()
    assert win.tuning_state()["timer_ms_requested"] == []
    assert win.release_timer_resolution()  # nothing held: still fine


def test_power_request_object_is_scoped() -> None:
    before = win.execution_state() or 0
    with win.PowerRequest("POSEKIOSK pytest: power request scope") as request:
        assert request.valid
        assert request.set(display=False, system=True)
        assert (win.execution_state() or 0) & 0x1
        assert request.clear()
    assert not request.valid
    assert ((win.execution_state() or 0) & ~before) & 0x3 == 0


def test_cpu_layout_reports_performance_and_efficiency_cores() -> None:
    layout = win.cpu_layout()
    assert layout.logical_count == (os.cpu_count() or 0) > 0
    assert set(layout.performance_ids) | set(layout.efficiency_ids) == {s.id for s in layout.sets}
    assert not set(layout.performance_ids) & set(layout.efficiency_ids)
    json.dumps(layout.as_dict())
    if ON_KIOSK_PC:
        assert layout.logical_count == 8 and layout.core_count == 8
        assert layout.hybrid
        assert layout.performance_cores == 4 and layout.efficiency_cores == 4
        assert layout.summary() == "4P+4E cores, 8 logical"
        # Lunar Lake: the P-cores are logical processors 0-3 and form the faster efficiency class.
        assert sorted(layout.logical_indices(layout.performance_ids)) == [0, 1, 2, 3]
        assert sorted(layout.logical_indices(layout.efficiency_ids)) == [4, 5, 6, 7]


def test_process_and_thread_cpu_sets_round_trip(restore: None) -> None:
    layout = win.cpu_layout()
    if not layout.hybrid:
        pytest.skip("needs a hybrid CPU")
    assert win.set_process_cpu_sets(layout.performance_ids)
    assert win.process_cpu_sets() == list(layout.performance_ids)
    assert win.set_process_cpu_sets(None)
    assert win.process_cpu_sets() == []

    def in_thread() -> tuple[Any, ...]:
        steps = (win.prefer_performance_cores(), win.thread_cpu_sets(), win.prefer_efficiency_cores(),
                 win.thread_cpu_sets(), win.set_thread_cpu_sets(None), win.thread_cpu_sets())
        return steps

    steps = _in_thread(in_thread)
    assert steps == (True, list(layout.performance_ids), True, list(layout.efficiency_ids), True, [])


def test_unknown_cpu_set_ids_are_refused(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.win"):
        assert win.set_process_cpu_sets([999_999]) is False
        assert win.set_thread_cpu_sets([-1]) is False
    assert win.process_cpu_sets() == []
    assert any("not CPU set ids" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------------------ threads
def test_thread_priority_helpers_in_a_helper_thread() -> None:
    def body() -> dict[str, Any]:
        out: dict[str, Any] = {"start": win.get_thread_priority(), "sched0": win.thread_scheduling_priority()}
        out["set"] = win.set_thread_priority("above_normal")
        out["after_set"] = win.get_thread_priority()
        with win.thread_priority("highest") as ok:
            out["ctx_ok"] = ok
            out["inside"] = win.get_thread_priority()
            out["sched_inside"] = win.thread_scheduling_priority()
        out["after_ctx"] = win.get_thread_priority()
        out["bad"] = win.set_thread_priority("warp-speed")
        out["bad_int"] = win.set_thread_priority(7)
        out["qos_on"] = win.set_thread_high_qos(True)
        out["qos_off"] = win.set_thread_high_qos(False)
        return out

    out = _in_thread(body)
    assert out["start"] == 0 and out["sched0"]["increment"] == 0
    assert out["set"] and out["after_set"] == 1
    assert out["ctx_ok"] and out["inside"] == 2 and out["sched_inside"]["increment"] == 2
    assert out["after_ctx"] == 1
    assert out["bad"] is False and out["bad_int"] is False
    assert out["qos_on"] and out["qos_off"]


def test_mmcss_registration_raises_and_reverts_the_thread() -> None:
    def body() -> dict[str, Any]:
        out: dict[str, Any] = {"before": win.thread_scheduling_priority()}
        with win.mmcss_thread("Games", "high") as registration:
            out["active"] = registration.active
            out["index"] = registration.task_index
            out["inside"] = win.thread_scheduling_priority()
        out["after"] = win.thread_scheduling_priority()
        out["still_active"] = registration.active
        with win.MmcssRegistration("No Such Task") as missing:
            out["missing_active"] = missing.active
        return out

    out = _in_thread(body)
    assert out["active"] and not out["still_active"]
    assert out["inside"]["current"] >= 16  # MMCSS runs registered threads in the real-time range
    assert out["inside"]["current"] > out["before"]["current"]
    assert out["after"]["increment"] == out["before"]["increment"]
    assert out["missing_active"] is False


# ------------------------------------------------------------------------------------------------------------ windows
def test_topmost_round_trip_on_a_hidden_window(hidden_window: int) -> None:
    assert win.is_topmost(hidden_window) is False
    applied = win.set_topmost(hidden_window, True)
    assert win.is_topmost(hidden_window) is applied  # the return value tells the truth either way
    if not applied:  # seen once: the user had another application in front, so this process had no z-order rights
        pytest.skip("Windows ignored topmost: this test process has no foreground rights at the moment")
    assert win.set_topmost(hidden_window, False)
    assert win.is_topmost(hidden_window) is False


def test_edge_gesture_property_round_trip(hidden_window: int) -> None:
    get_prop = ctypes.WinDLL("user32").GetPropW
    get_prop.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    get_prop.restype = ctypes.c_void_p
    window_property = "{32CE38B2-2C9A-41B1-9BC5-B3784394AA44} 2"  # what the shell's edge-gesture code reads
    assert get_prop(hidden_window, window_property) is None
    assert win.edge_gestures_disabled(hidden_window) is False
    assert win.disable_edge_gestures(hidden_window)
    assert get_prop(hidden_window, window_property)
    assert win.edge_gestures_disabled(hidden_window) is True
    assert win.disable_edge_gestures(hidden_window, False)
    assert win.edge_gestures_disabled(hidden_window) is False


def test_window_queries(hidden_window: int) -> None:
    assert hidden_window in win.process_windows(visible_only=False)
    assert hidden_window not in win.process_windows()  # never shown
    user32 = ctypes.WinDLL("user32")
    message = (ctypes.c_byte * 64)()  # MSG buffer; PM_NOREMOVE: this thread counts as pumping messages
    user32.PeekMessageW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    user32.PeekMessageW(message, None, 0, 0, 0)
    assert win.is_window_hung(hidden_window) is False
    assert win.process_windows(999_999, visible_only=False) == []


def test_cursor_counter_settles_at_the_boundary_and_is_restored(hidden_window: int,
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    raw = _show_cursor_raw()

    def peek() -> int:  # ShowCursor has no pure read: step up and back down
        count = raw(True) - 1
        raw(False)
        return count

    start = peek()
    try:
        assert win.hide_cursor()
        assert peek() == -1
        assert win.hide_cursor(hidden_window)  # idempotent; the window belongs to this thread
        assert peek() == -1
        assert win.show_cursor()
        assert peek() == 0
        assert win.show_cursor(hidden_window)
        assert peek() == 0
        with caplog.at_level(logging.WARNING, logger="posekiosk.platform.win"):
            assert _in_thread(lambda: win.hide_cursor(hidden_window)) is False  # another thread's window
        assert any("belongs to another thread" in r.getMessage() for r in caplog.records)
        assert peek() == 0
    finally:
        count = peek()
        while count < start:
            count = raw(True)
        while count > start:
            count = raw(False)
    assert peek() == start


# ---------------------------------------------------------------------------------------------- failures are swallowed
@pytest.mark.parametrize("bad", [0, -5, None, "not-a-handle", 0xDEADBEEF, object(), 1 << 70])
def test_invalid_window_handles_are_swallowed(bad: Any, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.win"):
        assert win.set_topmost(bad) is False
        assert win.is_topmost(bad) is None
        assert win.bring_to_front(bad) is False
        assert win.disable_edge_gestures(bad) is False
        assert win.edge_gestures_disabled(bad) is None
        assert win.is_window_hung(bad) is None
        if bad is not None:  # None means "no window" for the cursor helpers
            assert win.hide_cursor(bad) is False and win.show_cursor(bad) is False
    assert any("not a window handle" in r.getMessage() for r in caplog.records)


def test_invalid_pids_are_swallowed() -> None:
    assert win.allow_foreground(-1) is False
    assert win.allow_foreground(0) is False
    assert win.process_windows(-3) == []


def test_unavailable_apis_degrade_to_logged_no_ops(monkeypatch: pytest.MonkeyPatch,
                                                   caplog: pytest.LogCaptureFixture) -> None:
    """Simulate an older or non-Windows system: every API lookup fails."""
    monkeypatch.setattr(win, "_api", lambda name: None)
    calls: list[tuple[Callable[..., Any], tuple[Any, ...], Any]] = [
        (win.set_priority_class, ("high",), False), (win.get_priority_class, (), None),
        (win.set_high_qos, (), False), (win.power_throttling_state, (), None),
        (win.request_timer_resolution, (1,), False), (win.timer_resolution, (), None),
        (win.keep_awake, (), False), (win.execution_state, (), None),
        (win.set_process_cpu_sets, ([256],), False), (win.process_cpu_sets, (), None),
        (win.set_thread_priority, ("highest",), False), (win.get_thread_priority, (), None),
        (win.thread_scheduling_priority, (), None), (win.set_thread_high_qos, (), False),
        (win.suppress_error_dialogs, (), False), (win.memory_priority, (), None),
        (win.set_topmost, (1,), False), (win.is_topmost, (1,), None), (win.hide_cursor, (), False),
        (win.disable_edge_gestures, (1,), False), (win.allow_foreground, (4,), False),
        (win.process_windows, (), []), (win.signal_instance, ("x",), False),
        (win.prefer_performance_cores, (), False),
    ]
    with caplog.at_level(logging.INFO, logger="posekiosk.platform.win"):
        for fn, args, expected in calls:
            assert fn(*args) == expected, fn.__name__
        assert win.cpu_layout().sets == ()
        with win.mmcss_thread() as registration:
            assert registration.active is False
        guard = win.SingleInstance("unavailable")
        assert not guard.available and not guard.primary and not guard.already_running  # fail-open
        report = win.tune_process("engine")
        assert report["ok"] is False and "priority" in report["failed"]
        assert win.restore_process()  # nothing to undo
    assert any("not available" in r.getMessage() for r in caplog.records)


def test_exceptions_inside_calls_are_swallowed(monkeypatch: pytest.MonkeyPatch,
                                               caplog: pytest.LogCaptureFixture) -> None:
    def boom(name: str) -> Any:
        raise RuntimeError(f"simulated failure in {name}")

    monkeypatch.setattr(win, "_api", boom)
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.win"):
        assert win.set_priority_class("high") is False
        assert win.cpu_layout().sets == ()
        assert win.set_topmost(1) is False
        state = win.tuning_state()
        assert state["priority"] is None and state["timer"] is None and state["cpu"]["logical"] == 0
        report = win.tune_process("app")
        assert report["ok"] is False
        guard = win.SingleInstance("boom")
        assert not guard.primary and not guard.already_running
        guard.release()
    assert any("simulated failure" in r.getMessage() for r in caplog.records)
