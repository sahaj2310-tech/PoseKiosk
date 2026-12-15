"""Heartbeat channel: child-side beats are cheap, never raise, never tear; the supervisor side judges silence."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from posekiosk.supervisor import ENV_HEARTBEAT, heartbeat
from posekiosk.supervisor.heartbeat import MAX_COMPONENTS, HeartbeatChannel, HeartbeatMonitor

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def channel():
    """A fresh block with this test process attached as the 'child'; detached again afterwards."""
    block = HeartbeatChannel("engine")
    assert heartbeat.connect(block.name)
    yield block
    heartbeat.disconnect()
    block.close()


def _by_name(block: HeartbeatChannel) -> dict[str, heartbeat.BeatRecord]:
    return {record.component: record for record in block.read()}


def test_beat_round_trip_with_payload(channel):
    assert heartbeat.supervised()
    assert heartbeat.beat("engine", {"fps": 29.5, "state": "session", "people": 2}) is False
    record = _by_name(channel)["engine"]
    assert record.beats == 1 and record.pid == os.getpid() and not record.retired
    assert record.fps == pytest.approx(29.5) and record.state == "session" and record.extra == {"people": 2}
    # Values stay until a later beat carries the key again; keyword fields work too.
    heartbeat.beat("engine", fps=12)
    record = _by_name(channel)["engine"]
    assert record.beats == 2 and record.fps == pytest.approx(12.0) and record.state == "session"


def test_unsupervised_beat_is_a_cheap_no_op():
    heartbeat.disconnect()
    assert heartbeat.supervised() is False
    assert heartbeat.beat("engine", {"fps": 1.0}) is False
    assert heartbeat.stop_requested() is False
    heartbeat.retire("engine")  # nothing to do, nothing raised
    started = time.perf_counter()
    for _ in range(10_000):
        heartbeat.beat("engine")
    assert (time.perf_counter() - started) / 10_000 < 20e-6


def test_beat_never_raises_on_bad_input(channel):
    class Hostile:
        def __str__(self) -> str:
            raise RuntimeError("no text for you")

    assert heartbeat.beat(["unhashable"]) is False  # type: ignore[arg-type]
    assert heartbeat.beat("engine", 42) is False  # type: ignore[arg-type]
    assert heartbeat.beat("engine", {"fps": "fast", "state": "세션", "blob": "x" * 500}) is False
    record = _by_name(channel)["engine"]
    assert record.fps is None and record.state == "??" and record.extra is None  # non-ASCII -> '?', blob dropped
    # A payload that cannot even be turned into text still counts as a beat.
    assert heartbeat.beat("engine", {"fps": 5, "extra": Hostile()}) is False
    assert heartbeat.beat(None, {"state": Hostile()}) is False
    assert heartbeat.beat() is False
    records = _by_name(channel)
    assert records["engine"].beats == 2 and records["engine"].fps == 5.0
    assert records["main"].beats == 2 and records["main"].state == "?"


def test_beat_costs_microseconds(channel):
    payload = {"fps": 30.0, "state": "idle"}
    heartbeat.beat("engine", payload)
    count = 20_000
    started = time.perf_counter()
    for _ in range(count):
        heartbeat.beat("engine", payload)
    mean = (time.perf_counter() - started) / count
    assert mean < 50e-6, f"{mean * 1e6:.1f} us per beat"


def test_stop_request_reaches_the_child(channel):
    heartbeat.beat("engine")
    assert not channel.stop_requested()
    channel.request_stop()
    assert channel.stop_requested()
    assert heartbeat.beat("engine") is True
    assert heartbeat.stop_requested() is True


def test_component_slots_are_bounded(channel):
    for index in range(MAX_COMPONENTS + 3):
        assert heartbeat.beat(f"loop{index}") is False
    names = {record.component for record in channel.read()}
    assert names == {f"loop{index}" for index in range(MAX_COMPONENTS)}


def test_monitor_judges_silence_with_its_own_clock(channel):
    monitor = HeartbeatMonitor(channel)
    monitor.poll(100.0)
    assert not monitor.has_beaten and monitor.silence(100.0) is None
    heartbeat.beat("engine", {"fps": 30.0, "state": "idle"})
    heartbeat.beat("engine.capture")
    monitor.poll(101.0)
    assert monitor.has_beaten and monitor.first_beat == 101.0
    heartbeat.beat("engine")  # only the main loop beats from here on
    monitor.poll(103.0)
    assert monitor.silence(103.0) == ("engine.capture", pytest.approx(2.0))
    heartbeat.retire("engine.capture")  # a loop that ends on purpose is no longer watched
    monitor.poll(104.0)
    name, age = monitor.silence(104.0)
    assert name == "engine" and age == pytest.approx(1.0)
    monitor.forgive(110.0)  # the supervisor itself was paused: silence counts from now
    assert monitor.silence(110.5)[1] == pytest.approx(0.5)
    assert monitor.activity() == "idle" and monitor.fps("engine") == pytest.approx(30.0)
    heartbeat.beat("engine", {"state": "session"})
    monitor.poll(111.0)
    assert monitor.activity() == "session"
    described = monitor.describe(111.0)
    assert described["beating"] and described["components"]["engine.capture"]["retired"] is True
    assert described["pids"] == [os.getpid()]


def test_reader_never_sees_a_torn_record(channel):
    """A writer thread hammers one slot with self-consistent records; every read must be consistent."""
    stop = threading.Event()

    def writer() -> None:
        value = 0
        while not stop.is_set():
            value += 1
            heartbeat.beat("engine", {"fps": float(value), "k": value})

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        checked = 0
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            for record in channel.read():
                if record.extra is not None:
                    assert record.fps == float(record.extra["k"])
                    checked += 1
        assert checked > 100
    finally:
        stop.set()
        thread.join(2.0)


def test_unknown_block_name_means_unsupervised():
    assert heartbeat.connect("Local\\posekiosk-hb-test-does-not-exist" if os.name == "nt" else "/nonexistent/hb") is False
    assert heartbeat.beat("engine") is False
    heartbeat.disconnect()


def test_beats_cross_process_boundaries():
    with HeartbeatChannel("app") as block:
        code = (
            "import os, sys\n"
            "from posekiosk.supervisor import heartbeat\n"
            "assert heartbeat.beat(None, {'fps': 60, 'state': 'session'}) is False\n"
            "print(os.getpid())\n"
        )
        env = dict(os.environ, **{ENV_HEARTBEAT: block.name, "POSEKIOSK_ROLE": "app"})
        done = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(ROOT), capture_output=True, text=True,
                              timeout=30)
        assert done.returncode == 0, done.stderr
        record = _by_name(block)["app"]  # component defaulted to the role
        assert record.pid == int(done.stdout.strip()) and record.state == "session" and record.fps == 60.0
        block.request_stop()
        code = "from posekiosk.supervisor import heartbeat\nraise SystemExit(0 if heartbeat.beat('app') else 1)\n"
        done = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(ROOT), timeout=30)
        assert done.returncode == 0  # the child saw the stop request
