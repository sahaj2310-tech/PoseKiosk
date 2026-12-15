"""Tests for posekiosk.platform.sysinfo: real, read-only measurements on this PC.

Exact-hardware assertions (8 logical processors, about 16 GB of memory, mains power, no battery) hold for the kiosk
PC (GMKtec K17); run with ``POSEKIOSK_TEST_HW=any`` on other machines. The leak test runs the samplers 20 000 times and
checks that the process neither gains handles nor memory.
"""
from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import subprocess
import sys
import time
from typing import Any

import pytest

from posekiosk.platform import sysinfo
from posekiosk.platform.sysinfo import Sampler

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows platform layer")

HW = os.environ.get("POSEKIOSK_TEST_HW", "dev").strip().lower()
ON_KIOSK_PC = HW in ("dev", "kiosk")
MB = 1024 * 1024
GIB = 1024 * MB


@pytest.fixture(autouse=True)
def _fresh_log_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysinfo, "_warn_counts", {})
    monkeypatch.setattr(sysinfo, "_reported_unavailable", set())


def _spin(seconds: float) -> int:
    """Keep this thread busy for ``seconds`` (deterministic CPU load for the process figures)."""
    end = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < end:
        n += 1
    return n


# ------------------------------------------------------------------------------------------------------- one-shots
def test_struct_layouts_match_the_windows_headers() -> None:
    assert ctypes.sizeof(sysinfo._ProcessMemoryCounters) == 80
    assert ctypes.sizeof(sysinfo._MemoryStatusEx) == 64
    assert ctypes.sizeof(sysinfo._ProcessorPerformance) == 48
    assert ctypes.sizeof(sysinfo._SystemPowerStatus) == 12
    assert ctypes.sizeof(sysinfo._ProcessorPowerInformation) == 24


def test_process_memory_of_this_process() -> None:
    memory = sysinfo.process_memory()
    assert memory is not None
    assert 5 * MB < memory.working_set < 4 * GIB
    assert MB < memory.private < 4 * GIB
    assert memory.peak_working_set >= memory.working_set and memory.peak_private >= memory.private
    assert memory.page_faults > 0
    assert memory.working_set_mb == pytest.approx(memory.working_set / MB)
    assert sysinfo.process_memory(os.getpid()) is not None
    json.dumps(memory.as_dict())


def test_another_process_can_be_watched() -> None:
    parent = os.getppid()
    memory = sysinfo.process_memory(parent)
    counts = sysinfo.process_handle_counts(parent)
    times = sysinfo.process_cpu_times(parent)
    assert memory is not None and memory.working_set > 0
    assert counts is not None and counts["handles"] > 0
    assert times is not None and times["uptime_s"] >= (sysinfo.process_uptime_s() or 0.0)  # the parent came first


@pytest.mark.parametrize("pid", [999_999, 0, -4])  # Windows pids are multiples of 4: 999 999 never exists
def test_invalid_pids_give_none(pid: int) -> None:
    assert sysinfo.process_memory(pid) is None
    assert sysinfo.process_handle_counts(pid) is None
    assert sysinfo.process_cpu_times(pid) is None
    assert sysinfo.process_uptime_s(pid) is None
    sample = Sampler(pid).sample()
    assert sample.working_set_mb is None and sample.handles is None and sample.process_cpu_cores is None
    assert sample.memory_load_percent is not None  # the machine figures still work


def test_system_memory() -> None:
    memory = sysinfo.system_memory()
    assert memory is not None
    assert 0 < memory.available <= memory.total
    assert 0 <= memory.load_percent <= 100
    assert memory.commit_limit >= memory.total * 0.9 and 0 < memory.commit_available <= memory.commit_limit
    assert memory.used == memory.total - memory.available
    if ON_KIOSK_PC:
        assert 15 * GIB <= memory.total <= 16 * GIB  # 16 GB LPDDR5X; a little is reserved by the firmware


def test_processors() -> None:
    count = sysinfo.cpu_count()
    assert count == os.cpu_count()
    frequencies = sysinfo.cpu_frequency()
    assert [f.number for f in frequencies] == list(range(count or 0))
    assert all(f.max_mhz > 0 and f.current_mhz > 0 and f.limit_mhz > 0 for f in frequencies)
    if ON_KIOSK_PC:
        assert count == 8


def test_uptimes_and_boot_time() -> None:
    system = sysinfo.system_uptime_s()
    process = sysinfo.process_uptime_s()
    times = sysinfo.process_cpu_times()
    boot = sysinfo.boot_time()
    assert system is not None and process is not None and times is not None and boot is not None
    assert 0.0 < process < system
    assert times["user_s"] >= 0.0 and times["kernel_s"] >= 0.0 and times["user_s"] + times["kernel_s"] > 0.0
    assert boot < time.time()
    assert abs((time.time() - boot) - (sysinfo.system_uptime_s() or 0.0)) < 5.0


def test_power_source() -> None:
    power = sysinfo.power_source()
    assert power is not None
    json.dumps(power.as_dict())
    if ON_KIOSK_PC:  # a mains-powered mini PC
        assert power.ac_online is True
        assert not power.battery_present and power.battery_percent is None and not power.battery_saver


def test_snapshot_is_json_ready() -> None:
    snap = sysinfo.snapshot()
    json.dumps(snap)
    assert snap["pid"] == os.getpid() and snap["logical_processors"] == os.cpu_count()
    assert snap["process_memory"]["working_set"] > 0 and snap["process_handles"]["handles"] > 0


def test_cpu_percent_one_shot() -> None:
    overall = sysinfo.cpu_percent(0.06)
    per_cpu = sysinfo.cpu_percent(0.06, per_cpu=True)
    assert overall is not None and 0.0 <= overall <= 100.0
    assert isinstance(per_cpu, list) and len(per_cpu) == os.cpu_count()
    assert all(0.0 <= v <= 100.0 for v in per_cpu)


# --------------------------------------------------------------------------------------------------------- sampler
def test_sampler_measures_this_process() -> None:
    sampler = Sampler()
    _spin(0.2)
    sample = sampler.sample()
    assert sample.interval_s >= 0.2
    assert sample.cpu_percent is not None and 0.0 <= sample.cpu_percent <= 100.0
    assert len(sample.per_cpu_percent) == os.cpu_count()
    assert all(0.0 <= v <= 100.0 for v in sample.per_cpu_percent)
    assert sample.process_cpu_cores is not None and 0.2 <= sample.process_cpu_cores <= (os.cpu_count() or 1)
    assert sample.process_cpu_percent == pytest.approx(100.0 * sample.process_cpu_cores / (os.cpu_count() or 1))
    assert sample.working_set_mb is not None and sample.working_set_mb > 5
    assert sample.private_mb is not None and sample.private_mb > 1
    assert sample.handles is not None and sample.handles > 10
    assert sample.memory_load_percent is not None and 0 <= sample.memory_load_percent <= 100
    assert sample.available_mb is not None and sample.available_mb > 0
    assert sample.process_uptime_s is not None and sample.process_uptime_s > 0.2
    assert sample.alive
    fields = sample.status_fields()
    json.dumps(fields)
    assert fields["memory_mb"] == round(sample.working_set_mb, 1)
    assert len(fields["cpu_per_lp"]) == os.cpu_count()


def test_sampler_keeps_its_baseline_for_too_short_intervals() -> None:
    sampler = Sampler(min_interval_s=0.05)
    quick = sampler.sample()
    assert quick.cpu_percent is None and quick.per_cpu_percent == () and quick.process_cpu_cores is None
    assert quick.working_set_mb is not None  # memory is read on every call
    time.sleep(0.06)
    later = sampler.sample()
    assert later.cpu_percent is not None and later.interval_s >= 0.06  # measured from the original baseline
    assert sampler.sample().cpu_percent is None
    without_per_cpu = Sampler(per_cpu=False, min_interval_s=0.0)
    time.sleep(0.02)
    assert without_per_cpu.sample().per_cpu_percent == ()


def test_sampler_follows_a_child_process_until_it_exits() -> None:
    interpreter = getattr(sys, "_base_executable", sys.executable)  # no venv launcher in between
    child = subprocess.Popen(
        [interpreter, "-I", "-c", "import sys; print('ready', flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "ready"
        with Sampler(child.pid) as sampler:
            first = sampler.sample()
            assert first.alive and first.working_set_mb is not None and first.working_set_mb > 1
            assert first.process_uptime_s is not None and first.process_uptime_s >= 0.0
            assert child.stdin is not None
            child.stdin.close()  # the child reads EOF and exits normally
            child.wait(30)
            gone = sampler.sample()
            assert not gone.alive
            assert gone.working_set_mb is None and gone.handles is None and gone.process_cpu_cores is None
        assert sampler.sample().working_set_mb is None  # closed sampler: still no exception
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(30)


def test_samplers_leak_neither_handles_nor_memory() -> None:
    """20 000 samples (plus the one-shot functions) must leave the handle count and private bytes unchanged."""
    own = Sampler(min_interval_s=0.0)  # every call takes every reading
    other = Sampler(os.getppid(), min_interval_s=0.0)
    parent = os.getppid()

    def one_shots() -> None:
        sysinfo.process_memory()
        sysinfo.system_memory()
        sysinfo.process_handle_counts()
        sysinfo.process_cpu_times()
        sysinfo.power_source()
        sysinfo.system_uptime_s()

    for _ in range(500):  # warm-up: lazily bound functions, allocator pools
        own.sample()
        other.sample()
        one_shots()
    sysinfo.cpu_frequency()
    sysinfo.process_memory(parent)
    gc.collect()
    handles_before = sysinfo.process_handle_counts()
    private_before = sysinfo.process_memory()
    assert handles_before is not None and private_before is not None

    for _ in range(20_000):
        own.sample()
    for _ in range(5_000):
        other.sample()
    for _ in range(2_000):
        one_shots()
    for _ in range(300):
        sysinfo.cpu_frequency()
        sysinfo.process_memory(parent)  # opens and closes a handle on another process each time
        sysinfo.process_handle_counts(parent)

    gc.collect()
    handles_after = sysinfo.process_handle_counts()
    private_after = sysinfo.process_memory()
    other.close()
    assert handles_after is not None and private_after is not None
    assert handles_after["handles"] - handles_before["handles"] <= 2, (handles_before, handles_after)
    assert handles_after["gdi"] == handles_before["gdi"] and handles_after["user"] == handles_before["user"]
    assert private_after.private - private_before.private < 2 * MB, (private_before, private_after)


# ---------------------------------------------------------------------------------------------- failures swallowed
def test_exceptions_inside_calls_are_swallowed(monkeypatch: pytest.MonkeyPatch,
                                               caplog: pytest.LogCaptureFixture) -> None:
    def boom(name: str) -> Any:
        raise RuntimeError(f"simulated failure in {name}")

    monkeypatch.setattr(sysinfo, "_api", boom)
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.sysinfo"):
        assert sysinfo.process_memory() is None
        assert sysinfo.system_memory() is None
        assert sysinfo.process_handle_counts() is None
        assert sysinfo.power_source() is None
        assert sysinfo.system_uptime_s() is None
        assert sysinfo.cpu_frequency() == []
        sample = Sampler().sample()
        assert sample.cpu_percent is None and sample.working_set_mb is None and sample.memory_load_percent is None
        assert isinstance(sysinfo.snapshot(), dict)
        assert sysinfo.cpu_percent(0.02) is None
    assert any("simulated failure" in r.getMessage() for r in caplog.records)


def test_unavailable_apis_give_none(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(sysinfo, "_api", lambda name: None)
    with caplog.at_level(logging.INFO, logger="posekiosk.platform.sysinfo"):
        assert sysinfo.process_memory() is None
        assert sysinfo.system_memory() is None
        assert sysinfo.power_source() is None
        assert sysinfo.cpu_count() == os.cpu_count()  # falls back to the standard library
        sample = Sampler().sample()
        assert sample.working_set_mb is None and sample.cpu_percent is None
        json.dumps(sample.status_fields())
    assert any("not available" in r.getMessage() for r in caplog.records)
