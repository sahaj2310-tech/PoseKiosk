"""The application under a supervisor's heartbeat block (defects 1 and 3 of the 2026-11-15 stability run).

1. The shipped application never beat, so the supervisor killed it as hung 120 s after every start. Now a GUI-thread
   timer beats every 250 ms (state idle / session) - and stops beating while the GUI thread is blocked, so a real
   hang is still caught - and an orderly-stop request ends the event loop with code 0.
3. Any end of the event loop with code 0 stopped the whole kiosk (and with ``run_kiosk.ps1 -OnStop SignOut`` signed
   Windows out). Now only planned exits keep their code: the administrator's "exit to desktop" (0), the supervisor's
   stop request, the memory safety net (10). A window closed by anything else exits with EXIT_UNEXPECTED_QUIT (11),
   which the supervisor restarts. Without a supervisor nothing changes. A Windows sign-out / shutdown / restart
   (WM_QUERYENDSESSION + WM_ENDSESSION) is a planned exit with 0, not a failure.

The application runs in a child process (offscreen, software scene graph, simulator); the test holds the supervisor's
side of the heartbeat block (:class:`posekiosk.supervisor.heartbeat.HeartbeatChannel`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from posekiosk.supervisor import EXIT_UNEXPECTED_QUIT
from posekiosk.supervisor.heartbeat import HeartbeatChannel, HeartbeatMonitor

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="named shared memory of the supervisor (Windows)")

DRIVER = r"""
import json, os, sys, threading, time
threading.Timer(90, lambda: os._exit(9)).start()          # watchdog: never hang the test run
if sys.argv[2] != "-":
    os.environ["POSEKIOSK_HEARTBEAT"], os.environ["POSEKIOSK_ROLE"] = sys.argv[2], "app"
scenario = sys.argv[3]
from PySide6.QtCore import QTimer
from posekiosk.app.application import AppContext, Options

ctx = AppContext(Options(sim="attract", preview="400x1150", mute=True, configure_logging=False,
                         data_dir=sys.argv[1])).build()

def say(text):
    print(text, flush=True)

def block():
    say("BLOCK_START")
    time.sleep(3.0)  # the GUI thread is stuck (as in a hang)
    say("BLOCK_END")

if scenario == "block":
    QTimer.singleShot(2500, block)
elif scenario == "close":
    QTimer.singleShot(2500, lambda: ctx.window.close())  # Alt+F4 / another program's WM_CLOSE / automation
elif scenario == "admin":
    QTimer.singleShot(2500, ctx.admin._exit_to_desktop_now)  # what Admin.exitToDesktop() runs after its 250 ms
elif scenario in ("endsession", "vetoed"):
    # What Windows sends every top-level window on a sign-out / shutdown / restart (windows platform only).
    import ctypes
    u32 = ctypes.WinDLL("user32")
    u32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
    u32.SendMessageW.restype = ctypes.c_ssize_t
    WM_QUERYENDSESSION, WM_ENDSESSION, ENDSESSION_LOGOFF = 0x0011, 0x0016, 0x80000000

    def end_session():
        hwnd = int(ctx.window.winId())
        say("QUERY %d" % u32.SendMessageW(hwnd, WM_QUERYENDSESSION, 0, ENDSESSION_LOGOFF))
        ending = 1 if scenario == "endsession" else 0  # 0: another program vetoed the sign-out
        u32.SendMessageW(hwnd, WM_ENDSESSION, ending, ENDSESSION_LOGOFF)
        if not ending:
            QTimer.singleShot(1000, lambda: ctx.window.close())  # later, an unrelated close
    QTimer.singleShot(2500, end_session)
QTimer.singleShot(0, lambda: say("LOOP"))
code = ctx.exec()
report = {"code": code, "planned": ctx.planned_exit, "beats": ctx.beats, "timer": ctx._beat_timer is not None}
ctx.shutdown()
ctx.release()
say("REPORT " + json.dumps(report))
os._exit(code)
"""


class Child:
    """The application child process plus a reader that timestamps its output lines."""

    def __init__(self, tmp_path: Path, channel: str, scenario: str, platform: str = "offscreen") -> None:
        env = dict(os.environ, QT_QPA_PLATFORM=platform, QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
                   QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
        for key in ("POSEKIOSK_HEARTBEAT", "POSEKIOSK_ROLE"):
            env.pop(key, None)
        self.proc = subprocess.Popen([sys.executable, "-c", DRIVER, str(tmp_path), channel, scenario], cwd=str(ROOT),
                                     env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     encoding="utf-8", errors="replace")
        self.lines: list[tuple[float, str]] = []
        self.err: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: self.err.extend(self.proc.stderr), daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append((time.monotonic(), line.rstrip("\n")))

    def seen(self, text: str) -> float | None:
        return next((t for t, line in self.lines if line.startswith(text)), None)

    def wait_line(self, text: str, timeout: float = 60.0) -> float:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            t = self.seen(text)
            if t is not None:
                return t
            if self.proc.poll() is not None and self.seen(text) is None:
                time.sleep(0.2)
                if self.seen(text) is None:
                    break
            time.sleep(0.02)
        raise AssertionError(f"no {text!r} from the child (exit {self.proc.poll()}):\n"
                             + "\n".join(line for _, line in self.lines[-20:]) + "\n" + "".join(self.err[-40:]))

    def report(self, timeout: float = 30.0) -> tuple[int, dict]:
        code = self.proc.wait(timeout)
        time.sleep(0.2)
        lines = [line for _, line in self.lines if line.startswith("REPORT ")]
        assert lines, f"exit {code}\n" + "".join(self.err[-60:])
        return code, json.loads(lines[-1][len("REPORT "):])

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)


def test_the_app_beats_from_its_gui_thread_stops_while_blocked_and_honours_a_stop_request(tmp_path):
    with HeartbeatChannel("app") as channel:
        monitor = HeartbeatMonitor(channel)
        child = Child(tmp_path, channel.name, "block")
        try:
            child.wait_line("LOOP")
            samples: list[tuple[float, int]] = []
            longest = [0.0]  # the longest silence the supervisor's monitor saw

            def sample() -> int:
                now = time.monotonic()
                monitor.poll(now)
                record = monitor.records.get("app")
                beats = record.beats if record is not None else 0
                samples.append((now, beats))
                silence = monitor.silence(now)
                if silence is not None:
                    longest[0] = max(longest[0], silence[1])
                return beats

            deadline = time.monotonic() + 30
            while sample() < 3 and time.monotonic() < deadline:
                time.sleep(0.05)
            record = monitor.records["app"]
            assert record.state == "idle" and (record.extra or {}).get("mode") == "attract"
            deadline = time.monotonic() + 30
            while child.seen("BLOCK_END") is None and time.monotonic() < deadline:
                sample()
                time.sleep(0.05)
            start = child.wait_line("BLOCK_START")
            end = child.wait_line("BLOCK_END", timeout=1)
            while time.monotonic() < end + 1.5:
                sample()
                time.sleep(0.05)
            during = [b for t, b in samples if start + 0.6 < t < end - 0.1]
            after = [b for t, b in samples if t > end + 0.6]
            assert during and len(set(during)) == 1, "the heartbeat went on while the GUI thread was blocked"
            assert after and after[-1] > during[-1], "the heartbeat did not resume after the block"
            # The supervisor saw the silence (its watchdog would act at kiosk.watchdog_s); outside it, beats come
            # every 250 ms.
            assert longest[0] >= 2.5 and end - start >= 2.9
            beats_after = [b for t, b in samples if t > end + 0.3]
            assert beats_after[-1] - beats_after[0] >= 2
            # An orderly stop: the event loop ends with 0 within a beat or two.
            t_stop = time.monotonic()
            channel.request_stop()
            code, report = child.report()
            assert code == 0 and report["code"] == 0 and report["timer"]
            assert report["planned"] == [0, "supervisor stop request"]
            assert time.monotonic() - t_stop < 10.0
        finally:
            child.kill()


@pytest.mark.parametrize("supervised", [True, False])
def test_a_window_closed_by_something_else_restarts_the_app_instead_of_stopping_the_kiosk(tmp_path, supervised):
    with HeartbeatChannel("app") as channel:
        child = Child(tmp_path, channel.name if supervised else "-", "close")
        try:
            code, report = child.report(timeout=60)
        finally:
            child.kill()
    assert report["planned"] is None
    if supervised:
        assert code == report["code"] == EXIT_UNEXPECTED_QUIT == 11 and report["timer"] and report["beats"] > 0
    else:
        assert code == report["code"] == 0 and not report["timer"] and report["beats"] == 0  # unchanged outside


def test_the_administrators_exit_to_desktop_is_the_one_exit_with_code_0(tmp_path):
    with HeartbeatChannel("app") as channel:
        child = Child(tmp_path, channel.name, "admin")
        try:
            code, report = child.report(timeout=60)
        finally:
            child.kill()
    assert code == report["code"] == 0
    assert report["planned"] == [0, "administrator: exit to desktop"]


@pytest.mark.parametrize("scenario", ["endsession", "vetoed"])
def test_a_windows_sign_out_is_a_planned_stop_not_an_unexpected_quit(tmp_path, scenario):
    """Review of the stability fixes: Qt answers WM_ENDSESSION(TRUE) with aboutToQuit + quit(), so the event loop
    returned an unplanned 0 that became EXIT_UNEXPECTED_QUIT (11) - a booked failure and a restart in the middle of
    the sign-out. Now a session end is a planned exit with 0 (the kiosk stops with the session, as before the
    stability fixes). A sign-out vetoed by another program leaves the app running, and a later unrelated close is
    still an unexpected quit. Real window messages: runs on the windows platform (a window shows for a few seconds)."""
    with HeartbeatChannel("app") as channel:
        child = Child(tmp_path, channel.name, scenario, platform="windows")
        try:
            child.wait_line("QUERY")
            code, report = child.report(timeout=60)
        finally:
            child.kill()
    assert any(line == "QUERY 1" for _, line in child.lines)  # the app never vetoes a sign-out
    if scenario == "endsession":
        assert code == report["code"] == 0 and report["planned"] == [0, "Windows session ending"]
    else:
        assert code == report["code"] == EXIT_UNEXPECTED_QUIT and report["planned"] is None


def test_session_ending_needs_the_query_and_a_shown_window(monkeypatch):
    from types import SimpleNamespace

    from posekiosk.app.application import AppContext, Options

    ctx = AppContext(Options())
    fake = {"window": SimpleNamespace(isVisible=lambda: True)}
    monkeypatch.setattr(AppContext, "window", property(lambda self: fake["window"]))
    assert not ctx.session_ending()  # no WM_QUERYENDSESSION
    ctx._on_session_query(None)
    assert ctx.session_ending()
    fake["window"] = SimpleNamespace(isVisible=lambda: False)
    assert not ctx.session_ending()  # the window was closed first: an unrelated close
    fake["window"] = None
    assert not ctx.session_ending()

    """The supervisor's nightly restart waits for ``idle``: bystanders on the join screen are idle, a visit, the admin
    area and the Pose Studio are a session."""
    from types import SimpleNamespace

    from posekiosk.app.application import AppContext, Options

    ctx = AppContext(Options())
    assert ctx.activity() == "idle"  # (no kiosk yet)
    for mode, players, want in (("attract", 0, "idle"), ("join", 0, "idle"), ("goodbye", 0, "idle"),
                                ("offline", 0, "idle"), ("attract", 1, "session"), ("menu", 1, "session"),
                                ("course", 1, "session"), ("results", 0, "session"), ("admin", 0, "session"),
                                ("studio", 0, "session")):
        ctx.kiosk = SimpleNamespace(mode=mode, playerCount=players)
        assert ctx.activity() == want, (mode, players)


def test_exit_status_rules_without_a_window(monkeypatch):
    """The mapping itself: planned exits keep their code, an unplanned 0 under a supervisor becomes 11 unless the
    supervisor asked for the stop, other codes pass, and outside a supervisor nothing changes."""
    from types import SimpleNamespace

    from posekiosk.app.application import AppContext, Options
    from posekiosk.supervisor import EXIT_RESTART, heartbeat

    state = {"supervised": True, "stop": False}
    monkeypatch.setattr(heartbeat, "supervised", lambda: state["supervised"])
    monkeypatch.setattr(heartbeat, "stop_requested", lambda: state["stop"])
    ctx = AppContext(Options())
    assert ctx.exit_status(0) == EXIT_UNEXPECTED_QUIT and ctx.exit_code == EXIT_UNEXPECTED_QUIT
    assert ctx.exit_status(3) == 3
    state["stop"] = True
    assert ctx.exit_status(0) == 0  # the supervisor's own stop (its WM_CLOSE may arrive before the next beat)
    state.update(supervised=False, stop=False)
    assert ctx.exit_status(0) == 0
    state["supervised"] = True
    exits: list[int] = []
    ctx.app = SimpleNamespace(exit=exits.append)
    ctx.request_exit(EXIT_RESTART, "memory safety net")
    ctx.request_exit(0, "a later request")  # the first request wins
    assert exits == [EXIT_RESTART, EXIT_RESTART] and ctx.exit_status(0) == EXIT_RESTART
