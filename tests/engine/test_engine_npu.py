"""The engine's side of an NPU loss, without hardware: the pose models run on a fake OpenVINO core
(tests/perception/fake_ov.py) whose NPU can be made to fail in the middle of a frame.

What must hold (R_npu_study 8.4): the frame is still served (standby), the loss is reported once (event, status,
npu_state.json, health row), the engine restarts (exit 10) only at an idle attract moment and only while fewer than
perception.npu_max_losses_per_day losses happened in 24 h - so there is no restart loop - and an engine that finds
that many losses starts without the NPU (quarantine) and takes it back once the quarantine is over. A previous engine
that died while it used the NPU (an abort the guard could not catch) counts as a loss - once per incident, and not when
Windows itself ended it (restart, power cut, sign-out). Console events end the engine in order.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import replace

import pytest

from posekiosk.core.config import Config
from posekiosk.engine import npu as npu_mod
from posekiosk.engine import pipeline
from posekiosk.perception import blazepose as B
from tests.perception.fake_ov import FakeCore, nv12_frame, patch_graph_builders

W, H = 640, 360


class FrameSource:
    def __init__(self) -> None:
        self.n = 0

    def latest(self, after_id: int = 0, timeout: float = 0.1):
        self.n += 1
        f = nv12_frame(W, H)
        f.frame_id, f.t_capture_ns = self.n, time.monotonic_ns()
        return f

    def describe(self) -> dict:
        return {"ok": True, "device": "fake", "fps": 30.0}


@pytest.fixture()
def make_engine(monkeypatch, tmp_path):
    """``make_engine(core=None, settings=None) -> (engine, core, events, health)``; engines are closed afterwards."""
    patch_graph_builders(monkeypatch)
    made = []

    def make(core: FakeCore | None = None, settings: dict | None = None):
        core = core or FakeCore()
        # (no model cache: it would be a real OpenVINO core)
        monkeypatch.setattr(pipeline, "BlazePose", lambda cfg: B.BlazePose(replace(cfg, cache_dir=None), core=core))
        cfg = pipeline.EngineConfig(address=rf"\\.\pipe\posekiosk-npu-test-{os.getpid()}-{secrets.token_hex(4)}",
                                    authkey=b"test", data_dir=tmp_path, settings=Config(cli=settings or {}))
        eng = pipeline.Engine(cfg, source=FrameSource())
        events, health = [], []
        eng._event = lambda kind, slot, t_ns, data, record=True: events.append((kind, data))
        eng._health_row = lambda kind, data: health.append((kind, data))
        made.append(eng)
        return eng, core, events, health

    yield make
    for eng in made:
        eng.server.close()
        if eng.ring is not None:
            eng.ring.close()


def _run_frames(eng, n: int) -> None:
    for _ in range(n):
        eng.process(eng.source.latest())
        eng._check_npu()


def test_a_loss_mid_frame_is_reported_once_and_restarts_only_when_idle(make_engine, monkeypatch):
    eng, core, events, health = make_engine()
    _run_frames(eng, 3)
    assert eng.status_fields()["devices"]["pose"] == "NPU" and eng.status_fields()["npu"]["state"] == "active"
    core.npu.fail_after(1, "raise")
    fields = eng.process(eng.source.latest())  # the frame is still served (by the standby)
    # (the fake network's "people" are not person-like - floor quality 0.02-0.1 - so they stay candidates of the
    # tracker's admission gate and are not in fields["people"]; what matters is that their landmarks were served)
    assert fields["frame_id"] and any(t.hits > 0 and t.misses == 0 for t in eng.tracker.tracks)
    eng._check_npu()
    eng._check_npu()
    kinds = [k for k, _ in events if k == "engine_degraded"]
    assert kinds == ["engine_degraded"] and health and health[0][0] == "degraded"
    data = dict(events)["engine_degraded"]
    assert data["reason"] == "npu_lost" and data["restart_when_idle"] and data["losses_24h"] == 1
    assert data["devices"]["pose"] == "GPU (fused)"
    status = eng.status_fields()
    assert status["devices"]["pose"] == "GPU (fused)" and status["devices"]["detector"] == "GPU (fused)"
    assert any(d.startswith("npu_lost") for d in status["devices"]["degraded"])
    assert status["npu"]["state"] == "lost" and status["npu"]["restart_pending"]
    book = json.loads((eng.data_dir / "run" / npu_mod.STATE_FILE).read_text(encoding="utf-8"))
    assert len(book["losses"]) == 1
    # not idle yet: a player is engaged / the mode is not attract -> no restart
    eng.mode = "play"
    eng._npu_idle_actions(time.monotonic() + 100)
    assert not eng._stop
    eng.mode = "attract"
    t = time.monotonic()
    eng._npu_idle_actions(t)
    eng._npu_idle_actions(t + npu_mod.RESTART_IDLE_S - 1)
    assert not eng._stop  # attract, but not for long enough
    eng._npu_idle_actions(t + npu_mod.RESTART_IDLE_S + 0.1)
    assert eng._stop and eng._restart  # exit code 10 at the next idle attract moment
    _run_frames(eng, 2)
    assert core.npu.calls_after_loss == 0


def test_the_second_loss_in_a_day_does_not_restart_and_the_next_start_is_quarantined(make_engine):
    eng, core, events, _ = make_engine()
    book = npu_mod.NpuLossBook(eng.data_dir / "run" / npu_mod.STATE_FILE)
    book.record("an earlier loss today")
    _run_frames(eng, 2)
    core.npu.fail_after(1, "timeout")
    _run_frames(eng, 1)
    data = dict(events)["engine_degraded"]
    assert data["losses_24h"] == 2 and not data["restart_when_idle"] and data["quarantined_from_next_start"]
    eng._npu_idle_actions(time.monotonic())
    eng._npu_idle_actions(time.monotonic() + 3600)
    assert not eng._stop  # no restart loop: the standby keeps running
    eng.ring.close()  # (the frame ring's name is per process and engine instance)
    eng.ring = None
    # the next engine (e.g. after the nightly restart) does not touch the NPU at all
    eng2, core2, _, _ = make_engine(FakeCore())
    assert core2.npu_compiles() == []
    _run_frames(eng2, 2)
    status = eng2.status_fields()
    assert status["devices"]["pose"] == "GPU (fused)" and status["devices"]["detector"] == "GPU (fused)"
    assert any(d.startswith("npu_quarantined") for d in status["devices"]["degraded"])
    assert status["npu"]["state"] == "quarantined" and status["npu"]["quarantined"]
    assert eng2.hello_fields()["pose"]["npu"]["state"] == "quarantined"


def test_quarantine_ends_when_the_oldest_loss_is_a_day_old(make_engine, tmp_path):
    path = tmp_path / "run" / npu_mod.STATE_FILE
    now = time.time()
    clock = [now - npu_mod.LOSS_WINDOW_S + 60.0]
    book = npu_mod.NpuLossBook(path, clock=lambda: clock[0])
    book.record("old")
    clock[0] = now - 3600.0
    book.record("recent")
    # two losses in the window: quarantined until the older one is a day old (60 s from now)
    assert npu_mod.NpuLossBook(path).quarantine_until(2) == pytest.approx(now + 60.0, abs=1.0)
    assert npu_mod.NpuLossBook(path).quarantine_until(3) is None
    later = npu_mod.NpuLossBook(path, clock=lambda: now + 120.0)  # the old loss has left the window
    assert later.quarantine_until(2) is None and len(later.recent()) == 1


def test_restart_on_loss_off_keeps_the_standby_and_frees_the_dead_npu_when_nobody_is_there(make_engine):
    eng, core, events, _ = make_engine(settings={"perception.npu_restart_on_loss": False})
    _run_frames(eng, 2)
    core.npu.fail_after(1, "raise")
    _run_frames(eng, 1)
    assert not dict(events)["engine_degraded"]["restart_when_idle"]
    assert eng.pose.npu_status()["graveyard"] > 0
    eng.tracker.tracks = []  # nobody in view
    t = time.monotonic()
    eng._npu_idle_actions(t)
    eng._npu_idle_actions(t + npu_mod.RESTART_IDLE_S + 1)
    assert not eng._stop and eng.pose.npu_status()["graveyard"] == 0
    assert core.npu.calls_after_loss == 0


@pytest.fixture()
def windows(monkeypatch):
    """This "Windows": sign-in ``1:42``, started an hour ago (``windows["signin"]`` / ``["boot"]`` can be changed)."""
    state = {"signin": "1:42", "boot": time.time() - 3600.0}
    monkeypatch.setattr(npu_mod, "windows_signin", lambda: state["signin"])
    monkeypatch.setattr(npu_mod, "boot_unix", lambda: state["boot"])
    return state


def _leave_mark(path, **mark) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"losses": [], "running": dict({"pid": 999999}, **mark)}), "utf-8")


def test_an_engine_that_died_while_using_the_npu_counts_as_a_loss(make_engine, tmp_path, windows):
    path = tmp_path / "run" / npu_mod.STATE_FILE
    now = time.time()
    _leave_mark(path, t_unix=now - 3000, t_alive=now - 40, signin="1:42")  # same sign-in: an abort or a hang kill
    eng, core, _, _ = make_engine()
    book = json.loads(path.read_text(encoding="utf-8"))
    assert book["running"] is None and len(book["losses"]) == 1 and "orderly exit" in book["losses"][0]["reason"]
    assert book["losses"][0]["t_unix"] == pytest.approx(now - 40, abs=1.0)  # dated at its last sign of life
    assert eng.pose.stage_devices()["pose"] == "NPU"  # one loss is below the limit: the NPU is still used


@pytest.mark.parametrize("case", ["sign-out", "restart", "restart, mark of an older engine"])
def test_a_mark_left_by_a_restart_power_cut_or_sign_out_is_not_an_npu_loss(make_engine, tmp_path, windows, case):
    """The nightly ``shutdown /r /f``, a power cut or a sign-out end the engine without its ``finally``: that is the
    end of the Windows session, not an NPU loss (review: one phantom loss every morning, quarantine on ordinary days)."""
    path = tmp_path / "run" / npu_mod.STATE_FILE
    now = time.time()
    for _ in range(3):  # three mornings in a row
        if case == "sign-out":
            _leave_mark(path, t_unix=now - 600, t_alive=now - 60, signin="1:41")
        elif case == "restart":
            _leave_mark(path, t_unix=now - 7200, t_alive=now - 3700, signin="1:41")
        else:
            _leave_mark(path, t_unix=now - 7200)  # (written before the sign-in was recorded)
        eng, core, _, _ = make_engine(FakeCore())
        book = json.loads(path.read_text(encoding="utf-8"))
        assert book["losses"] == [] and book["running"] is None
        assert eng.pose.stage_devices()["pose"] == "NPU" and eng.npu_fields()["state"] == "active"
    assert npu_mod.NpuLossBook(path).ended_with_windows({"t_unix": now - 7200, "signin": "1:41"}) == \
        "the PC restarted or lost power while it ran"
    assert "sign-out" in npu_mod.NpuLossBook(path).ended_with_windows({"t_unix": now - 60, "signin": "1:41"})
    assert npu_mod.NpuLossBook(path).ended_with_windows({"t_unix": now - 60, "signin": "1:42"}) is None


def test_a_booked_loss_clears_the_mark_so_the_end_of_that_process_is_not_a_second_loss(make_engine, tmp_path,
                                                                                       windows):
    """One NPU incident counts once, also when the process then ends without its ``finally`` (killed, hung, or the PC
    restarted while it ran on the standby)."""
    path = tmp_path / "run" / npu_mod.STATE_FILE
    eng, core, events, _ = make_engine(settings={"perception.npu_restart_on_loss": False})
    eng.npu_book.mark_running()  # as run() does while the NPU is active
    eng._npu_marked = True
    _run_frames(eng, 2)
    core.npu.fail_after(1, "raise")
    _run_frames(eng, 1)
    book = json.loads(path.read_text(encoding="utf-8"))
    assert len(book["losses"]) == 1 and book["running"] is None and not eng._npu_marked
    # the process is killed now (no finally); the next engine in the same sign-in finds no mark
    eng.ring.close()
    eng.ring = None
    eng2, _, _, _ = make_engine(FakeCore())
    book = json.loads(path.read_text(encoding="utf-8"))
    assert len(book["losses"]) == 1 and eng2.npu_fields()["state"] == "active" and not eng2.npu_fields()["quarantined"]


def test_the_npu_start_up_is_inside_the_mark(monkeypatch, tmp_path, windows):
    """An abort during the NPU self-tests at start-up (before run()) counts too; an orderly start clears the mark."""
    patch_graph_builders(monkeypatch)
    path = tmp_path / "run" / npu_mod.STATE_FILE
    seen = []

    def blazepose(cfg):
        seen.append(json.loads(path.read_text(encoding="utf-8"))["running"])
        return B.BlazePose(replace(cfg, cache_dir=None), core=FakeCore())

    monkeypatch.setattr(pipeline, "BlazePose", blazepose)
    cfg = pipeline.EngineConfig(address=rf"\\.\pipe\posekiosk-npu-test-{os.getpid()}-{secrets.token_hex(4)}",
                                authkey=b"test", data_dir=tmp_path, settings=Config(cli={}))
    eng = pipeline.Engine(cfg, source=FrameSource())
    try:
        assert seen and seen[0]["pid"] == os.getpid() and seen[0]["signin"] == "1:42"
        assert json.loads(path.read_text(encoding="utf-8"))["running"] is None
    finally:
        eng.server.close()


def test_the_mark_is_refreshed_about_once_a_minute(make_engine, tmp_path, windows, monkeypatch):
    path = tmp_path / "run" / npu_mod.STATE_FILE
    eng, core, _, _ = make_engine()
    eng.npu_book.mark_running()
    eng._npu_marked = True
    later = time.time() + 120.0
    monkeypatch.setattr(pipeline, "_wall_time", lambda: later)
    eng._log_npu_minute(time.monotonic() + 30.0)
    assert json.loads(path.read_text(encoding="utf-8"))["running"]["t_alive"] < later - 60
    eng._log_npu_minute(time.monotonic() + 61.0)
    assert json.loads(path.read_text(encoding="utf-8"))["running"]["t_alive"] == pytest.approx(later)


def _quarantined(make_engine, tmp_path, monkeypatch, settings=None):
    """An engine started in quarantine: two losses, the older one 50 s from leaving the 24-hour window."""
    now = time.time()
    wall = [now]
    monkeypatch.setattr(pipeline, "_wall_time", lambda: wall[0])
    path = tmp_path / "run" / npu_mod.STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"losses": [{"t_unix": now - npu_mod.LOSS_WINDOW_S + 50.0, "reason": "old"},
                                           {"t_unix": now - 3600.0, "reason": "recent"}], "running": None}), "utf-8")
    eng, core, _, _ = make_engine(settings=settings)
    _run_frames(eng, 2)
    st = eng.status_fields()
    assert st["npu"]["state"] == "quarantined" and st["npu"]["quarantined"] and st["devices"]["pose"] == "GPU (fused)"
    assert core.npu_compiles() == []
    return eng, wall, path


def test_a_running_engine_takes_the_npu_back_when_its_quarantine_ends(make_engine, tmp_path, monkeypatch):
    eng, wall, _ = _quarantined(make_engine, tmp_path, monkeypatch)
    eng.mode = "attract"
    m = time.monotonic()
    eng._npu_idle_actions(m)
    eng._npu_idle_actions(m + 20.0)
    assert eng.npu_fields()["quarantined"] and not eng._stop  # 50 s left
    wall[0] += 60.0  # the older loss has left the window
    eng._npu_idle_actions(m + 21.0)
    npu = eng.npu_fields()
    assert not npu["quarantined"] and npu["state"] == "unused" and npu["restart_pending"] and npu["losses_24h"] == 1
    degraded = eng.status_fields()["devices"]["degraded"]
    assert "npu_quarantine_over: restart pending" in degraded and not any(d.startswith("npu_quarantined") for d in degraded)
    assert not eng._stop
    eng.mode = "play"
    eng._npu_idle_actions(m + 100.0)
    assert not eng._stop  # only at an idle attract moment
    eng.mode = "attract"
    eng._npu_idle_actions(m + 101.0)
    eng._npu_idle_actions(m + 101.0 + npu_mod.RESTART_IDLE_S + 0.5)
    assert eng._stop and eng._restart  # exit 10: the next start uses the NPU


def test_a_quarantine_that_ends_without_restart_on_loss_waits_for_the_next_start(make_engine, tmp_path, monkeypatch):
    eng, wall, _ = _quarantined(make_engine, tmp_path, monkeypatch, {"perception.npu_restart_on_loss": False})
    wall[0] += 60.0
    m = time.monotonic()
    eng._npu_idle_actions(m)
    eng._npu_idle_actions(m + 3600.0)
    npu = eng.npu_fields()
    assert not eng._stop and not npu["quarantined"] and npu["state"] == "unused" and not npu["restart_pending"]


def test_deleting_the_npu_history_ends_a_quarantine_at_the_next_check(make_engine, tmp_path, monkeypatch):
    eng, wall, path = _quarantined(make_engine, tmp_path, monkeypatch)
    path.unlink()
    m = time.monotonic()
    eng._npu_idle_actions(m)
    assert eng.npu_fields()["quarantined"]  # read again once a minute
    eng._npu_idle_actions(m + pipeline.QUARANTINE_CHECK_S + 1.0)
    assert not eng.npu_fields()["quarantined"] and eng.npu_fields()["restart_pending"]


@pytest.mark.parametrize("event", [1, 2])  # CTRL_BREAK, CTRL_CLOSE
def test_a_console_event_stops_the_engine_in_order_and_clears_the_mark(make_engine, tmp_path, windows, event):
    import threading

    from posekiosk.engine.__main__ import ConsoleStop

    path = tmp_path / "run" / npu_mod.STATE_FILE
    eng, core, _, _ = make_engine()
    console = ConsoleStop(eng.npu_book, wait_s=20.0)
    assert console.handle(0) is False  # Ctrl+C: Python's KeyboardInterrupt (the loop's finally runs)
    console.attach(eng)
    result = []
    th = threading.Thread(target=lambda: result.append(eng.run()), daemon=True)
    th.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20 and not (path.exists() and json.loads(path.read_text("utf-8"))["running"]):
        time.sleep(0.02)
    assert json.loads(path.read_text("utf-8"))["running"]["pid"] == os.getpid()
    assert console.handle(event) is True
    if event == 2:
        assert eng.stopped.is_set()  # a close waits for the orderly end (Windows ends the process afterwards)
    th.join(20)
    assert result == [0] and json.loads(path.read_text("utf-8"))["running"] is None
    assert json.loads(path.read_text("utf-8"))["losses"] == []


def test_a_console_event_before_the_engine_exists_stops_it_once_built(make_engine, tmp_path, windows):
    from posekiosk.engine.__main__ import ConsoleStop

    book = npu_mod.NpuLossBook(tmp_path / "run" / npu_mod.STATE_FILE)
    console = ConsoleStop(book, wait_s=0.1)
    assert console.handle(1) is True and console.requested
    eng, _, _, _ = make_engine()
    console.attach(eng)
    assert eng._stop


def test_run_marks_and_clears_the_running_flag(make_engine):
    eng, core, _, _ = make_engine()
    path = eng.data_dir / "run" / npu_mod.STATE_FILE
    seen = []
    real_latest = eng.source.latest

    def latest(after_id=0, timeout=0.1):
        seen.append(json.loads(path.read_text(encoding="utf-8"))["running"])
        eng._stop = True
        return real_latest()

    eng.source.latest = latest
    assert eng.run() == 0
    assert seen and seen[0]["pid"] == os.getpid()
    assert json.loads(path.read_text(encoding="utf-8"))["running"] is None


def test_without_npu_picks_the_next_device_of_the_setting():
    assert npu_mod.without_npu("NPU", ["NPU", "CPU", "GPU"]) == "CPU"
    assert npu_mod.without_npu("NPU", ["NPU"]) == "GPU"
    assert npu_mod.without_npu("GPU", ["NPU", "GPU"]) == "GPU"


# ------------------------------------------------------------------------------- unclean ends: inside an NPU call?
_INFLIGHT_CHILD = r"""
import os, sys, time
from posekiosk.engine.npu import NpuInflight
flag = NpuInflight(sys.argv[1])
flag.enter("start_async"); flag.leave()
flag.enter("wait")
if sys.argv[2] == "outside":
    flag.leave()
print("ready", os.getpid(), flush=True)
time.sleep(60)  # killed here: no finally, no orderly exit
"""


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_the_in_flight_flag_survives_the_death_of_its_process(tmp_path, where):
    """The flag is a memory-mapped file: what a killed process last wrote is what the next engine reads."""
    import subprocess
    import sys

    path = tmp_path / "run" / npu_mod.INFLIGHT_FILE
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    child = subprocess.Popen([sys.executable, "-c", _INFLIGHT_CHILD, str(path), where], cwd=root,
                             stdout=subprocess.PIPE, text=True, env=dict(os.environ, PYTHONPATH=root))
    try:
        word, pid = child.stdout.readline().split()
        assert word == "ready"
        os.kill(int(pid), 9)  # TerminateProcess of the interpreter: as the supervisor kills a hung engine
        child.wait(10)
    finally:
        if child.poll() is None:
            child.kill()
    flag = npu_mod.NpuInflight.read(path)
    assert flag is not None and flag["pid"] == int(pid) and flag["calls"] == 2
    assert flag["in_flight"] is (where == "inside") and flag["what"] == "wait"


def _leave_flag(tmp_path, pid: int, in_flight: bool, what: str = "wait") -> None:
    flag = npu_mod.NpuInflight(tmp_path / "run" / npu_mod.INFLIGHT_FILE)
    flag._pid = pid  # (as written by that process)
    flag.enter(what)
    if not in_flight:
        flag.leave()
    flag.close()


@pytest.mark.parametrize("case", ["outside", "inside", "other pid", "no flag"])
def test_an_unclean_end_counts_only_inside_an_npu_call(make_engine, tmp_path, windows, case):
    """2026-11-15 stability run: an engine killed on purpose (between NPU calls) was booked as NPU loss 1 of 2, and one
    transient watchdog timeout then quarantined the NPU for the day. Only an end inside an NPU call is an NPU loss; an
    end without in-flight information still counts (the safe side)."""
    path = tmp_path / "run" / npu_mod.STATE_FILE
    now = time.time()
    _leave_mark(path, t_unix=now - 3000, t_alive=now - 40, signin="1:42")  # same sign-in, pid 999999
    if case == "outside":
        _leave_flag(tmp_path, 999999, in_flight=False)
    elif case == "inside":
        _leave_flag(tmp_path, 999999, in_flight=True, what="get_output_tensor")
    elif case == "other pid":
        _leave_flag(tmp_path, 4242, in_flight=False)
    unclean = npu_mod.NpuLossBook(path).take_unclean_exit()
    book = json.loads(path.read_text(encoding="utf-8"))
    assert book["running"] is None
    if case == "outside":
        assert not unclean["counted"] and "outside every NPU call" in unclean["cause"] and book["losses"] == []
    else:
        assert unclean["counted"] and len(book["losses"]) == 1
        reason = book["losses"][0]["reason"]
        assert ("inside an NPU call (get_output_tensor" in reason) if case == "inside" else ("orderly exit" in reason)
    # an engine started now creates its own flag (its pid, nothing in flight) and uses the NPU
    eng, core, _, _ = make_engine()
    flag = npu_mod.NpuInflight.read(tmp_path / "run" / npu_mod.INFLIGHT_FILE)
    assert flag["pid"] == os.getpid() and eng.npu_fields()["state"] in ("active", "unused")
    _run_frames(eng, 2)
    flag = npu_mod.NpuInflight.read(tmp_path / "run" / npu_mod.INFLIGHT_FILE)
    assert flag["calls"] > 10 and not flag["in_flight"]  # every NPU call entered and left
    assert eng.status_fields()["devices"]["pose"] == "NPU"


def test_the_windows_rule_still_wins_over_an_npu_call_in_flight(tmp_path, windows):
    """A forced shutdown (restart, power cut, sign-out) is never an NPU loss, also inside an NPU call."""
    path = tmp_path / "run" / npu_mod.STATE_FILE
    now = time.time()
    _leave_mark(path, t_unix=now - 600, t_alive=now - 60, signin="1:41")  # another sign-in
    _leave_flag(tmp_path, 999999, in_flight=True)
    unclean = npu_mod.NpuLossBook(path).take_unclean_exit()
    assert not unclean["counted"] and "sign-out" in unclean["cause"]
    assert json.loads(path.read_text(encoding="utf-8"))["losses"] == []


def test_one_crash_plus_one_transient_stall_no_longer_quarantines_the_npu(make_engine, tmp_path, windows):
    """The run's sequence: an engine killed between NPU calls, then a single request answering after the watchdog.
    Neither is a loss now: the next start uses the NPU and no restart is pending."""
    path = tmp_path / "run" / npu_mod.STATE_FILE
    now = time.time()
    _leave_mark(path, t_unix=now - 3000, t_alive=now - 40, signin="1:42")
    _leave_flag(tmp_path, 999999, in_flight=False)
    eng, core, events, _ = make_engine()
    _run_frames(eng, 2)
    core.npu.fail_after(1, "stall")
    _run_frames(eng, 2)
    npu = eng.npu_fields()
    assert npu["state"] == "active" and npu["losses_24h"] == 0 and npu["late"] == 1 and not npu["restart_pending"]
    assert not [k for k, _ in events if k == "engine_degraded"]
    assert json.loads(path.read_text(encoding="utf-8"))["losses"] == []
