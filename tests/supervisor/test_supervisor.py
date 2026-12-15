"""Supervisor behaviour with fake children run through the real interpreter (tests/supervisor/fake_child.py).

Covered: start and stop order, crash restart with back-off, engine/app coupling, hang and start-up time-out
detection, Job Object kills with no orphan (verified by pid and creation time), maintenance entry and exit, stop
requests (file, named event, Ctrl+Break), status file, nightly restart, unclean-exit evidence, the command line, the
run-time import purity, and the maintenance window itself. Every test cleans up all processes, even on failure.
"""
from __future__ import annotations

import ctypes
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from posekiosk.supervisor import EXIT_ALREADY_RUNNING, EXIT_STOP, EXIT_UNEXPECTED_QUIT
from posekiosk.supervisor.supervisor import (
    ConsoleCapture,
    RotatingFile,
    RunPaths,
    Supervisor,
    SupervisorSettings,
    apply_tuning,
    backoff_delay,
    child_interpreter,
    kill_pid,
    next_nightly,
    parse_hhmm,
    pid_alive,
    process_created,
    read_json,
    request_stop,
    status_command,
    supervisor_running,
    write_json,
)

WINDOWS = sys.platform == "win32"
pytestmark = pytest.mark.skipif(not WINDOWS, reason="the supervisor relies on Windows job objects and named objects")
ROOT = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).with_name("fake_child.py")
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200

#: Production timings shrunk so that every scenario completes in a few seconds.
FAST: dict[str, Any] = dict(
    tick_s=0.02, backoff_base_s=0.05, backoff_cap_s=0.4, healthy_reset_s=60.0, watchdog_s=2.0,
    startup_timeout_s=8.0, app_start_delay_s=3.0, stop_timeout_s=1.5, urgent_stop_timeout_s=0.3, kill_timeout_s=1.0,
    restart_request_min_uptime_s=0.2, maintenance_failures=3, maintenance_window_s=30.0, maintenance_retry_s=0.5,
    maintenance_healthy_s=0.4, maintenance_screen=False, nightly_restart_time="", status_interval_s=0.05, stall_s=5.0,
    health_database=False, keep_awake=False, close_windows_on_stop=True,
)

Identity = tuple[int, int]


def wait_for(predicate: Callable[[], Any], timeout: float = 8.0, what: str = "the condition") -> Any:
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout} s waiting for {what}")
        time.sleep(0.02)


def events(supervisor: Supervisor, role: str | None = None, event: str | None = None) -> list[dict[str, Any]]:
    return [
        entry for entry in supervisor.journal()
        if (role is None or entry["role"] == role) and (event is None or entry["event"] == event)
    ]


def running(supervisor: Supervisor, *roles: str) -> bool:
    """True when every role is up and beating (the status shows "starting" before the first beat)."""
    children = supervisor.snapshot().get("children") or {}
    return all((children.get(role) or {}).get("state") == "running" for role in roles)


class RecordingScreen:
    """Stands in for the maintenance notice."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def show(self) -> bool:
        self.calls.append("show")
        return True

    def hide(self, timeout: float = 3.0) -> bool:
        self.calls.append("hide")
        return True


class Harness:
    """Fake children, supervisors in background threads, and a clean-up that leaves no process behind."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "data"
        self.paths = RunPaths.for_root(self.root)
        self.fixtures = tmp_path / "fx"
        self.fixtures.mkdir()
        self.runs: list[tuple[Supervisor, threading.Thread, list[int]]] = []
        self.processes: list[subprocess.Popen[Any]] = []

    # ------------------------------------------------------------------ children
    def fake(self, role: str, *extra: str, lifetime: float = 20.0) -> list[str]:
        return [
            str(FAKE), "--role", role, "--lifetime", str(lifetime), "--pid-file", str(self.fixtures / f"{role}.pids"),
            "--events", str(self.fixtures / f"{role}.events"), "--env-file", str(self.fixtures / f"{role}.env"),
            *extra,
        ]

    def behaviour(self, role: str, **behaviour: Any) -> list[str]:
        path = self.fixtures / f"{role}.behaviour.json"
        path.write_text(json.dumps(behaviour), encoding="utf-8")
        return ["--behaviour-file", str(path)]

    def started(self, role: str, count: int = 1) -> bool:
        """True once ``count`` starts of ``role`` have read their behaviour (they write their pid right after)."""
        return len(self.identities(f"{role}.pids")) >= count

    def settings(self, engine: list[str] | None = None, app: list[str] | None = None, **overrides: Any
                 ) -> SupervisorSettings:
        commands = {role: command for role, command in (("engine", engine), ("app", app)) if command is not None}
        values = {**FAST, **overrides}
        return SupervisorSettings(roles=tuple(commands), commands=commands, **values)

    # ------------------------------------------------------------------ supervisors
    def start(self, settings: SupervisorSettings, **kwargs: Any) -> Supervisor:
        supervisor = Supervisor(settings, self.paths, **kwargs)
        result: list[int] = []
        thread = threading.Thread(target=lambda: result.append(supervisor.run()), daemon=True)
        thread.start()
        self.runs.append((supervisor, thread, result))
        return supervisor

    def _run_of(self, supervisor: Supervisor) -> tuple[threading.Thread, list[int]]:
        for candidate, thread, result in self.runs:
            if candidate is supervisor:
                return thread, result
        raise AssertionError("unknown supervisor")

    def finish(self, supervisor: Supervisor, timeout: float = 15.0) -> int:
        """Request the orderly stop and return what run() returned."""
        supervisor.request_stop("test finished")
        return self.exit_code(supervisor, timeout)

    def exit_code(self, supervisor: Supervisor, timeout: float = 15.0) -> int:
        """Wait for run() to return on its own and return its exit code."""
        thread, result = self._run_of(supervisor)
        thread.join(timeout)
        assert not thread.is_alive(), "the supervisor did not stop in time"
        return result[0]

    # ------------------------------------------------------------------ evidence
    def identities(self, name: str) -> list[Identity]:
        """(pid, creation time) of every start recorded in ``<fixtures>/<name>`` (pid files, grandchild files)."""
        path = self.fixtures / name
        if not path.exists():
            return []
        found = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                found.append((int(parts[0]), int(parts[1])))
        return found

    def every_identity(self) -> list[Identity]:
        found: list[Identity] = []
        for path in self.fixtures.iterdir():
            if path.suffix in (".pids", ".gc", ".launcher"):
                found += self.identities(path.name)
        for supervisor, _, _ in self.runs:
            found += [(e["pid"], e["created"]) for e in events(supervisor, event="spawn") if e.get("created")]
        return found

    def health(self) -> list[dict[str, Any]]:
        if not self.paths.health_log.exists():
            return []
        return [json.loads(line) for line in self.paths.health_log.read_text(encoding="utf-8").splitlines() if line]

    def environments(self, role: str) -> list[dict[str, str]]:
        path = self.fixtures / f"{role}.env"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def cleanup(self) -> list[Identity]:
        for supervisor, _, _ in self.runs:
            supervisor.request_stop("test clean-up", urgent=True)
        for _, thread, _ in self.runs:
            thread.join(15.0)
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                with_timeout(process.wait, 5)
        survivors = [identity for identity in self.every_identity() if pid_alive(*identity)]
        for pid, created in survivors:
            kill_pid(pid, created)
        return survivors


def with_timeout(function: Callable[..., Any], timeout: float) -> Any:
    try:
        return function(timeout)
    except subprocess.TimeoutExpired:
        return None


@pytest.fixture()
def harness(tmp_path: Path):
    h = Harness(tmp_path)
    yield h
    survivors = h.cleanup()
    assert not survivors, f"processes outlived the test: {survivors}"


# ===================================================================================================== start and stop
def test_engine_starts_first_and_stops_last(harness):
    settings = harness.settings(engine=harness.fake("engine"), app=harness.fake("app", "--print", "2"))
    supervisor = harness.start(settings, config_env={"POSEKIOSK_CFG__CAMERA__ROTATION_DEG": "90"})
    wait_for(lambda: running(supervisor, "engine", "app"), what="both children beating")
    spawns = events(supervisor, event="spawn")
    assert [e["role"] for e in spawns] == ["engine", "app"]
    assert spawns[1]["t"] - spawns[0]["t"] < FAST["app_start_delay_s"]  # the engine's first beat released the app

    assert harness.finish(supervisor) == EXIT_STOP
    order = [(e["role"], e["event"]) for e in supervisor.journal() if e["event"] in ("stop_request", "exit")]
    assert order == [("app", "stop_request"), ("app", "exit"), ("engine", "stop_request"), ("engine", "exit")]
    assert all(not e["killed"] for e in events(supervisor, event="exit"))  # both left in order, nobody was killed

    # What the children received.
    engine_env, app_env = harness.environments("engine")[0], harness.environments("app")[0]
    assert engine_env["POSEKIOSK_DATA_DIR"] == app_env["POSEKIOSK_DATA_DIR"] == str(harness.root)
    assert engine_env["POSEKIOSK_DATA_ROOT"] == str(harness.root)
    assert engine_env["POSEKIOSK_ROLE"] == "engine" and app_env["POSEKIOSK_ROLE"] == "app"
    pair = (engine_env["POSEKIOSK_IPC_ADDR"], engine_env["POSEKIOSK_IPC_KEY"])
    assert pair == (app_env["POSEKIOSK_IPC_ADDR"], app_env["POSEKIOSK_IPC_KEY"])  # one pipe and key per engine/app pair
    assert engine_env["POSEKIOSK_IPC_ADDR"].startswith("\\\\.\\pipe\\posekiosk-ipc-")
    assert re.fullmatch(r"[0-9a-f]{64}", engine_env["POSEKIOSK_IPC_KEY"])
    # posekiosk.app currently reads the pipe under other names: the same values are passed there as well.
    assert (app_env["POSEKIOSK_ENGINE_ADDRESS"], app_env["POSEKIOSK_ENGINE_AUTHKEY"]) == pair
    assert engine_env["POSEKIOSK_HEARTBEAT"] != app_env["POSEKIOSK_HEARTBEAT"]
    assert engine_env["POSEKIOSK_CFG__CAMERA__ROTATION_DEG"] == "90"
    assert engine_env["PYTHONIOENCODING"].startswith("utf-8")

    # What it left behind: no run file (clean exit), a final status, console output, health rows.
    assert not harness.paths.run_file.exists()
    assert read_json(harness.paths.status_file)["state"] == "stopped"
    console = harness.paths.console_log("app").read_text(encoding="utf-8")
    assert re.search(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} app stdout line 1$", console, re.MULTILINE)
    assert "app stderr line 1" in console and "===== app #1 exited with code 0" in console
    rows = [(row["component"], row["kind"]) for row in harness.health()]
    assert rows[0] == ("supervisor", "start") and rows[-1] == ("supervisor", "stop")
    assert ("engine", "start") in rows and ("app", "stop") in rows and ("engine", "stop") in rows


def test_child_exit_zero_stops_the_whole_kiosk(harness):
    app = harness.fake("app", "--mode", "exit", "--after", "0.3", "--code", "0")
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app))
    assert harness.exit_code(supervisor) == EXIT_STOP
    assert [e["reason"] for e in events(supervisor, "app", "exit")] == ["kiosk stop requested"]
    assert [e["reason"] for e in events(supervisor, "engine", "exit")] == ["stopped"]
    assert len(events(supervisor, "app", "spawn")) == 1


def test_no_restart_passes_the_exit_code_on(harness):
    app = harness.fake("app", "--mode", "exit", "--after", "0.3", "--code", "7")
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app, restart=False))
    assert harness.exit_code(supervisor) == 7
    assert len(events(supervisor, "app", "spawn")) == 1
    assert [e["reason"] for e in events(supervisor, "engine", "exit")] == ["stopped"]


def test_a_single_role_can_be_supervised_alone(harness):
    supervisor = harness.start(harness.settings(engine=harness.fake("engine")))
    wait_for(lambda: running(supervisor, "engine"), what="the engine")
    assert set(supervisor.snapshot()["children"]) == {"engine"}
    assert harness.finish(supervisor) == EXIT_STOP
    assert {e["role"] for e in events(supervisor, event="spawn")} == {"engine"}


def test_a_second_supervisor_for_the_same_data_root_is_refused(harness):
    supervisor = harness.start(harness.settings(engine=harness.fake("engine")))
    wait_for(lambda: running(supervisor, "engine"), what="the engine")
    second = Supervisor(harness.settings(engine=harness.fake("engine")), harness.paths)
    assert second.run() == EXIT_ALREADY_RUNNING
    assert len(harness.identities("engine.pids")) == 1
    assert harness.finish(supervisor) == EXIT_STOP


# ========================================================================================================== restarts
def test_crashing_child_restarts_with_exponential_backoff(harness):
    app = harness.fake("app", "--mode", "crash", "--after", "0.05")
    settings = harness.settings(engine=harness.fake("engine"), app=app, backoff_base_s=0.1, backoff_cap_s=0.4,
                                maintenance_failures=50)
    supervisor = harness.start(settings)
    wait_for(lambda: len(events(supervisor, "app", "spawn")) >= 5, timeout=12, what="five application starts")
    delays = [e["delay_s"] for e in events(supervisor, "app", "backoff")][:4]
    assert delays == [0.1, 0.2, 0.4, 0.4]  # doubling, capped
    exits, spawns = events(supervisor, "app", "exit"), events(supervisor, "app", "spawn")
    for exit_event, spawn_event, delay in zip(exits, spawns[1:], delays):
        assert spawn_event["t"] - exit_event["t"] >= delay - 0.03
        assert exit_event["reason"] == "crash" and exit_event["code"] == 1
    assert len(events(supervisor, "engine", "spawn")) == 1  # an application crash leaves the engine alone
    assert harness.finish(supervisor) == EXIT_STOP

    crashes = [r for r in harness.health() if r["component"] == "app" and r["kind"] == "crash"]
    assert crashes and crashes[0]["exit_code"] == 1 and crashes[0]["reason"] == "crash"
    assert [r for r in harness.health() if r["component"] == "app" and r["kind"] == "restart"]
    assert "simulated crash" in harness.paths.console_log("app").read_text(encoding="utf-8")


def test_engine_restart_restarts_the_app_after_it_with_fresh_credentials(harness):
    engine = harness.fake("engine", *harness.behaviour("engine", mode="exit", after=0.5, code=5))
    supervisor = harness.start(harness.settings(engine=engine, app=harness.fake("app")))
    wait_for(lambda: harness.started("engine") and events(supervisor, "app", "spawn"), what="the first pair")
    harness.behaviour("engine", mode="run")  # the next engine start behaves
    wait_for(lambda: len(events(supervisor, "app", "spawn")) == 2 and running(supervisor, "engine", "app"),
             timeout=10, what="the pair to run again")
    engine_spawns, app_spawns = events(supervisor, "engine", "spawn"), events(supervisor, "app", "spawn")
    assert len(engine_spawns) == 2
    stop = events(supervisor, "app", "stop_request")[0]
    app_exit = events(supervisor, "app", "exit")[0]
    assert stop["reason"] == "engine restart" and app_exit["reason"] == "stopped"
    assert app_exit["t"] < engine_spawns[1]["t"] < app_spawns[1]["t"]  # old app gone, then engine, then app
    assert engine_spawns[1]["ipc"] == app_spawns[1]["ipc"] == app_spawns[0]["ipc"] + 1
    first, second = harness.environments("app")
    assert first["POSEKIOSK_IPC_KEY"] != second["POSEKIOSK_IPC_KEY"]
    assert first["POSEKIOSK_IPC_ADDR"] != second["POSEKIOSK_IPC_ADDR"]
    assert harness.environments("engine")[1]["POSEKIOSK_IPC_KEY"] == second["POSEKIOSK_IPC_KEY"]
    assert supervisor.snapshot()["children"]["app"]["crashes"] == 0
    assert harness.finish(supervisor) == EXIT_STOP


def test_engine_restart_can_leave_the_app_running(harness):
    engine = harness.fake("engine", *harness.behaviour("engine", mode="exit", after=0.5, code=5))
    settings = harness.settings(engine=engine, app=harness.fake("app"), restart_app_with_engine=False)
    supervisor = harness.start(settings)
    wait_for(lambda: harness.started("engine") and events(supervisor, "app", "spawn"), what="the first pair")
    harness.behaviour("engine", mode="run")
    wait_for(lambda: len(events(supervisor, "engine", "spawn")) == 2 and running(supervisor, "engine"), timeout=10,
             what="the engine to run again")
    assert len(events(supervisor, "app", "spawn")) == 1 and not events(supervisor, "app", "stop_request")
    assert events(supervisor, "engine", "spawn")[1]["ipc"] == events(supervisor, "app", "spawn")[0]["ipc"]
    assert harness.finish(supervisor) == EXIT_STOP


def test_restart_request_restarts_at_once_without_penalty(harness):
    app = harness.fake("app", *harness.behaviour("app", mode="restart", after=0.4))
    settings = harness.settings(engine=harness.fake("engine"), app=app, backoff_base_s=2.0)
    supervisor = harness.start(settings)
    wait_for(lambda: harness.started("app"), what="the first application start")
    harness.behaviour("app", mode="run")
    wait_for(lambda: len(events(supervisor, "app", "spawn")) == 2 and running(supervisor, "app"),
             what="the restarted application")
    restart = events(supervisor, "app", "spawn")[1]
    assert restart["reason"] == "restart requested"
    assert restart["t"] - events(supervisor, "app", "exit")[0]["t"] < 1.0  # no back-off (it would be 2 s)
    assert not events(supervisor, "app", "backoff") and not events(supervisor, "app", "failure")
    assert len(events(supervisor, "engine", "spawn")) == 1
    assert harness.finish(supervisor) == EXIT_STOP


def test_restart_request_right_after_start_counts_as_a_failure(harness):
    app = harness.fake("app", *harness.behaviour("app", mode="restart", after=0.0))
    settings = harness.settings(engine=harness.fake("engine"), app=app, restart_request_min_uptime_s=5.0,
                                backoff_base_s=0.5, backoff_cap_s=2.0)
    supervisor = harness.start(settings)
    wait_for(lambda: harness.started("app"), what="the first application start")
    harness.behaviour("app", mode="run")
    wait_for(lambda: events(supervisor, "app", "backoff"), what="the back-off after the failure")
    assert events(supervisor, "app", "failure")[0]["reason"] == "restart requested too early"
    assert events(supervisor, "app", "backoff")[0]["delay_s"] == 0.5
    wait_for(lambda: running(supervisor, "app"), what="the application to run")
    assert harness.finish(supervisor) == EXIT_STOP


# ============================================================================================================== hangs
def test_hung_child_is_killed_and_restarted(harness):
    app = harness.fake("app", *harness.behaviour("app", mode="hang", after=0.3))
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app, watchdog_s=0.5))
    wait_for(lambda: harness.started("app"), what="the first application start")
    harness.behaviour("app", mode="run")
    hang = wait_for(lambda: events(supervisor, "app", "hang"), what="the hang to be noticed")[0]
    assert hang["detail"].startswith("no heartbeat from 'app' for")
    wait_for(lambda: len(events(supervisor, "app", "spawn")) == 2 and running(supervisor, "app"),
             what="the restarted application")
    exit_event = events(supervisor, "app", "exit")[0]
    assert exit_event["reason"] == "hang" and exit_event["killed"] is True
    hung_process = harness.identities("app.pids")[0]
    assert not pid_alive(*hung_process)
    assert events(supervisor, "app", "kill")[0]["t"] >= hang["t"]
    assert len(events(supervisor, "engine", "spawn")) == 1
    rows = [r for r in harness.health() if r["component"] == "app" and r["kind"] == "crash"]
    assert rows and rows[0]["reason"] == "hang"
    assert harness.finish(supervisor) == EXIT_STOP


def test_child_that_never_beats_is_killed_after_the_startup_timeout(harness):
    app = harness.fake("app", *harness.behaviour("app", mode="nobeat"))
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app, startup_timeout_s=0.8))
    wait_for(lambda: harness.started("app"), what="the first application start")
    harness.behaviour("app", mode="run")
    hang = wait_for(lambda: events(supervisor, "app", "hang"), what="the start-up time-out")[0]
    assert hang["detail"] == "no heartbeat within 0.8 s of the start"
    assert hang["t"] - events(supervisor, "app", "spawn")[0]["t"] >= 0.8
    wait_for(lambda: running(supervisor, "app"), what="the restarted application")
    assert harness.finish(supervisor) == EXIT_STOP


# ===================================================================================================== job objects
def test_unresponsive_child_and_all_grandchildren_die_with_their_jobs(harness):
    engine = harness.fake("engine", "--grandchild", str(harness.fixtures / "engine.gc"))
    app = harness.fake("app", "--mode", "ignore", "--grandchild", str(harness.fixtures / "app.gc"))
    supervisor = harness.start(harness.settings(engine=engine, app=app, stop_timeout_s=0.8))
    wait_for(lambda: running(supervisor, "engine", "app") and len(harness.identities("engine.gc")) == 1
             and len(harness.identities("app.gc")) == 1, what="children and grandchildren")
    processes = [
        *harness.identities("engine.pids"), *harness.identities("app.pids"),
        *harness.identities("engine.gc"), *harness.identities("engine.gc.launcher"),
        *harness.identities("app.gc"), *harness.identities("app.gc.launcher"),
        *[(e["pid"], e["created"]) for e in events(supervisor, event="spawn")],  # the venv launchers
    ]
    assert len(processes) == 8 and all(pid_alive(*identity) for identity in processes)
    assert harness.finish(supervisor) == EXIT_STOP
    assert [identity for identity in processes if pid_alive(*identity)] == []
    app_exit, engine_exit = events(supervisor, "app", "exit")[0], events(supervisor, "engine", "exit")[0]
    assert app_exit["killed"] is True and events(supervisor, "app", "kill")  # it ignored the stop request
    assert engine_exit["killed"] is False  # the engine left in order; its grandchild went with its job


def test_grandchild_dies_when_its_parent_exits_on_its_own(harness):
    app = harness.fake("app", *harness.behaviour("app", mode="exit", after=0.4, code=4),
                       "--grandchild", str(harness.fixtures / "app.gc"))
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app))
    grandchild = wait_for(lambda: harness.identities("app.gc"), what="the grandchild")[0]
    harness.behaviour("app", mode="run", grandchild=None)
    wait_for(lambda: events(supervisor, "app", "exit"), what="the application to exit")
    wait_for(lambda: not pid_alive(*grandchild), timeout=3, what="the grandchild to die with the job")
    assert harness.finish(supervisor) == EXIT_STOP


# ======================================================================================================= maintenance
def test_repeated_failures_enter_maintenance_and_a_healthy_retry_leaves_it(harness):
    screen = RecordingScreen()
    app = harness.fake("app", *harness.behaviour("app", mode="crash", after=0.0))
    settings = harness.settings(engine=harness.fake("engine"), app=app, maintenance_screen=True,
                                maintenance_retry_s=0.6, maintenance_healthy_s=0.4)
    supervisor = harness.start(settings, screen_factory=lambda: screen)
    wait_for(lambda: events(supervisor, "supervisor", "maintenance_enter"), timeout=10, what="maintenance")
    assert screen.calls == ["show"]
    wait_for(lambda: supervisor.snapshot().get("state") == "maintenance" and all(
        child["state"] == "stopped" for child in supervisor.snapshot()["children"].values()),
        what="everything stopped under the notice")
    assert len(events(supervisor, "app", "failure")) == 3

    # The first retry still fails: maintenance goes on, the notice stays.
    wait_for(lambda: events(supervisor, "supervisor", "maintenance_retry_failed"), timeout=10, what="a failed retry")
    assert screen.calls == ["show"]
    harness.behaviour("app", mode="run")
    wait_for(lambda: events(supervisor, "supervisor", "maintenance_leave"), timeout=10, what="maintenance to end")
    assert screen.calls == ["show", "hide"]
    wait_for(lambda: supervisor.snapshot()["state"] == "running" and running(supervisor, "engine", "app"),
             what="the kiosk to run again")
    states = [r["state"] for r in harness.health() if r["component"] == "supervisor" and r["kind"] == "maintenance"]
    assert states == ["entered", "retry", "retry_failed", "retry", "left"]
    assert harness.finish(supervisor) == EXIT_STOP


# ===================================================================================================== stop requests
def test_stop_file_requests_an_orderly_stop(harness):
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=harness.fake("app")))
    wait_for(lambda: running(supervisor, "engine", "app"), what="both children")
    harness.paths.stop_file.write_text("stop", encoding="utf-8")
    assert harness.exit_code(supervisor) == EXIT_STOP
    assert events(supervisor, "supervisor", "stopping")[0]["reason"] == "stop requested (stop file)"
    assert not harness.paths.stop_file.exists()


def test_stop_event_requests_an_orderly_stop(harness):
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=harness.fake("app")))
    wait_for(lambda: running(supervisor, "engine", "app"), what="both children")
    assert supervisor_running(harness.root) is True
    outcome = request_stop(harness.root)
    assert outcome["event"] is True and outcome["file"] is False
    assert harness.exit_code(supervisor) == EXIT_STOP
    assert events(supervisor, "supervisor", "stopping")[0]["reason"] == "stop requested (event)"
    assert supervisor_running(harness.root) is False


def test_stale_stop_file_does_not_stop_a_new_supervisor(harness):
    harness.paths.run_dir.mkdir(parents=True)
    harness.paths.stop_file.write_text("left over", encoding="utf-8")
    supervisor = harness.start(harness.settings(engine=harness.fake("engine")))
    wait_for(lambda: running(supervisor, "engine"), what="the engine")
    time.sleep(0.2)
    assert supervisor.state == "running"
    assert harness.finish(supervisor) == EXIT_STOP


# ===================================================================================================== status, health
def test_status_file_is_rewritten_while_running(harness):
    app = harness.fake("app", "--state", "session", "--fps", "24")
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app))
    wait_for(lambda: running(supervisor, "engine", "app"), what="both children")
    first = read_json(harness.paths.status_file)
    wait_for(lambda: read_json(harness.paths.status_file)["updated_utc"] != first["updated_utc"],
             what="a newer status")
    status = read_json(harness.paths.status_file)
    assert status["schema"] == "posekiosk.supervisor.status/1" and status["pid"] == os.getpid()
    assert status["state"] == "running" and status["kiosk_state"] == "session"
    app_status = status["children"]["app"]
    assert app_status["heartbeat"]["state"] == "session" and app_status["heartbeat"]["fps"] == 24.0
    assert app_status["pid"] in app_status["processes"]
    assert app_status["heartbeat"]["pids"] == [harness.identities("app.pids")[0][0]]
    out = io.StringIO()
    assert status_command(harness.paths, out) == 0
    assert json.loads(out.getvalue())["running"] is True
    assert harness.finish(supervisor) == EXIT_STOP
    out = io.StringIO()
    assert status_command(harness.paths, out) == 1
    report = json.loads(out.getvalue())
    assert report["running"] is False and report["status"]["state"] == "stopped"


def test_health_rows_reach_the_database(harness):
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), health_database=True))
    wait_for(lambda: running(supervisor, "engine"), what="the engine")
    assert harness.finish(supervisor) == EXIT_STOP
    database = sqlite3.connect(harness.root / "posekiosk.sqlite")
    try:
        rows = database.execute("SELECT component, kind FROM health ORDER BY id").fetchall()
    finally:
        database.close()
    assert rows[0] == ("supervisor", "start") and rows[-1] == ("supervisor", "stop")
    assert ("engine", "start") in rows and ("engine", "stop") in rows


def test_left_over_run_file_is_reported_and_its_survivors_are_killed(harness):
    survivor = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], creationflags=CREATE_NO_WINDOW)
    harness.processes.append(survivor)
    created = wait_for(lambda: process_created(survivor.pid), what="the stand-in survivor")
    started = (datetime.now(timezone.utc) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    harness.paths.run_dir.mkdir(parents=True)
    write_json(harness.paths.run_file, {
        "schema": "posekiosk.supervisor.run/1", "pid": 4, "created": 1, "started_utc": started,
        "children": {"engine": {"pid": survivor.pid, "processes": [[survivor.pid, created]]}},
    })
    supervisor = harness.start(harness.settings(engine=harness.fake("engine")))
    wait_for(lambda: running(supervisor, "engine"), what="the engine")
    assert survivor.wait(5) is not None
    evidence = [r for r in harness.health() if r.get("unclean")]
    assert len(evidence) == 1 and evidence[0]["kind"] == "crash"
    assert evidence[0]["survivors_killed"] == [survivor.pid] and evidence[0]["previous_pid"] == 4
    start = [r for r in harness.health() if r["component"] == "supervisor" and r["kind"] == "start"][0]
    assert start["previous_exit"] == "unclean"
    assert harness.finish(supervisor) == EXIT_STOP
    assert not harness.paths.run_file.exists()


def test_nightly_restart_waits_until_nobody_takes_part(harness):
    clock = {"now": datetime(2026, 11, 14, 3, 59, 58)}
    state_file = harness.fixtures / "app.state"
    state_file.write_text("session", encoding="utf-8")
    settings = harness.settings(engine=harness.fake("engine"), app=harness.fake("app", "--state-file", str(state_file)),
                                nightly_restart_time="04:00", nightly_idle_s=0.3)
    supervisor = harness.start(settings, wall_clock=lambda: clock["now"])
    wait_for(lambda: running(supervisor, "engine", "app") and supervisor.snapshot()["kiosk_state"] == "session",
             what="a session")
    assert supervisor.snapshot()["nightly_restart"]["next_local"] == "2026-11-14T04:00"
    clock["now"] = datetime(2026, 11, 14, 4, 0, 1)
    time.sleep(0.6)
    assert not events(supervisor, "supervisor", "nightly_restart")  # due, but a visitor is taking part
    assert len(events(supervisor, "app", "spawn")) == 1
    state_file.write_text("idle", encoding="utf-8")
    wait_for(lambda: events(supervisor, "supervisor", "nightly_restart"), what="the nightly restart")
    wait_for(lambda: len(events(supervisor, "app", "spawn")) == 2 and running(supervisor, "engine", "app"),
             what="both children to run again")
    sequence = [(e["role"], e["event"]) for e in supervisor.journal() if e["event"] in ("stop_request", "spawn")]
    assert sequence[2:] == [("app", "stop_request"), ("engine", "stop_request"), ("engine", "spawn"),
                            ("app", "spawn")]
    assert events(supervisor, "app", "spawn")[1]["reason"] == "nightly restart"
    assert supervisor.snapshot()["nightly_restart"]["next_local"] == "2026-11-15T04:00"
    app_rows = [(r["kind"], r.get("reason")) for r in harness.health() if r["component"] == "app"]
    assert ("stop", "nightly restart") in app_rows and ("start", "nightly restart") in app_rows
    assert not [kind for kind, _ in app_rows if kind in ("crash", "restart")]  # planned, not a fault
    assert harness.finish(supervisor) == EXIT_STOP


# ========================================================================================================= small parts
def test_backoff_and_schedule_helpers():
    assert [backoff_delay(n, 1.0, 30.0) for n in range(8)] == [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert parse_hhmm("04:00") == (4, 0) and parse_hhmm(" ") is None
    for bad in ("4", "24:00", "04:60", "4:5", "ab:cd", "123:00"):
        with pytest.raises(ValueError):
            parse_hhmm(bad)
    assert next_nightly(datetime(2026, 11, 14, 3, 0), "04:00") == datetime(2026, 11, 14, 4, 0)
    assert next_nightly(datetime(2026, 11, 14, 4, 0), "04:00") == datetime(2026, 11, 15, 4, 0)  # strictly after
    assert next_nightly(datetime(2026, 11, 14, 23, 59), "") is None


def test_settings_validation_and_tuning():
    settings = SupervisorSettings()
    apply_tuning(settings, "stop_timeout_s", "2.5")
    apply_tuning(settings, "restart", "off")
    apply_tuning(settings, "maintenance_failures", "7")
    apply_tuning(settings, "nightly_restart_time", "")
    assert (settings.stop_timeout_s, settings.restart, settings.maintenance_failures) == (2.5, False, 7)
    settings.validate()
    for name, value in (("no_such_setting", "1"), ("restart", "maybe"), ("commands", "[]")):
        with pytest.raises(ValueError):
            apply_tuning(settings, name, value)
    for bad in (dict(roles=("camera",)), dict(watchdog_s=0), dict(nightly_restart_time="25:00"),
                dict(maintenance_failures=0), dict(commands={"engine": []})):
        with pytest.raises(ValueError):
            SupervisorSettings(**bad).validate()
    ordered = SupervisorSettings(roles=("app", "engine"))
    ordered.validate()
    assert ordered.roles == ("engine", "app")


def test_children_get_the_console_twin_of_pythonw(tmp_path, monkeypatch):
    windowless, console = tmp_path / "pythonw.exe", tmp_path / "python.exe"
    windowless.write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(windowless))
    assert child_interpreter() == str(windowless)  # no twin: keep what runs the supervisor
    console.write_bytes(b"")
    assert child_interpreter() == str(console)
    monkeypatch.setattr(sys, "executable", str(console))
    assert child_interpreter() == str(console)


def test_rotating_file_bounds_disk_use(tmp_path):
    log = RotatingFile(tmp_path / "x.log", max_bytes=1024, backups=2)
    for index in range(200):
        log.write(f"line {index:04d} {'x' * 40}\n".encode())
    log.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.log", "x.log.1", "x.log.2"]
    assert all(p.stat().st_size <= 1024 for p in tmp_path.iterdir())
    assert "line 0199" in (tmp_path / "x.log").read_text(encoding="utf-8")


def test_console_capture_stamps_every_line(tmp_path):
    read_fd, write_fd = os.pipe()
    sink = RotatingFile(tmp_path / "c.log", 1 << 20, 2)
    capture = ConsoleCapture("app", open(read_fd, "rb", buffering=0), sink)
    capture.start()
    os.write(write_fd, b"first line\nsecond ")
    os.write(write_fd, b"half\r\nno line break at the end")
    os.close(write_fd)
    capture.join(5)
    sink.close()
    assert not capture.is_alive() and capture.bytes_read == 48
    lines = (tmp_path / "c.log").read_bytes().split(b"\n")
    stamp = rb"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} "
    assert re.fullmatch(stamp + rb"first line", lines[0])
    assert re.fullmatch(stamp + rb"second half\r", lines[1])
    assert re.fullmatch(stamp + rb"no line break at the end", lines[2])


# ====================================================================================================== command line
def _cli(harness: Harness, *args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "posekiosk.supervisor", "--data-dir", str(harness.root), *args], cwd=str(ROOT),
        capture_output=True, text=True, timeout=timeout, creationflags=CREATE_NO_WINDOW,
    )


def _cli_command(harness: Harness, *, engine_extra: tuple[str, ...] = ()) -> list[str]:
    """``python -m posekiosk.supervisor`` with fake children and the FAST timings."""
    command = [
        sys.executable, "-m", "posekiosk.supervisor", "--data-dir", str(harness.root), "--no-maintenance-screen",
        "--child", "engine=" + json.dumps(harness.fake("engine", *engine_extra)),
        "--child", "app=" + json.dumps(harness.fake("app")),
    ]
    for name, value in FAST.items():
        if name != "maintenance_screen":
            command += ["--tuning", f"{name}={str(value).lower() if isinstance(value, bool) else value}"]
    return command


def _start_cli_supervisor(harness: Harness, *, engine_extra: tuple[str, ...] = ()) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(
        _cli_command(harness, engine_extra=engine_extra), cwd=str(ROOT), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
    )
    harness.processes.append(process)
    return process


def _cli_running(harness: Harness) -> bool:
    status = read_json(harness.paths.status_file) or {}
    children = status.get("children") or {}
    return status.get("state") == "running" and all(
        (children.get(role) or {}).get("state") == "running" for role in ("engine", "app"))


def test_command_line_runs_reports_and_stops_the_kiosk(harness):
    process = _start_cli_supervisor(harness)
    wait_for(lambda: _cli_running(harness), timeout=20, what="the kiosk to run")
    status = _cli(harness, "--status")
    assert status.returncode == 0 and json.loads(status.stdout)["running"] is True
    stop = _cli(harness, "--stop", "--timeout", "20")
    assert stop.returncode == 0, stop.stdout + stop.stderr
    assert process.wait(10) == EXIT_STOP
    status = _cli(harness, "--status")
    assert status.returncode == 1 and json.loads(status.stdout)["running"] is False
    assert (harness.paths.log_dir / "supervisor.log").exists() and not harness.paths.run_file.exists()
    stopped = _cli(harness, "--stop")  # nothing left to stop
    assert stopped.returncode == 0 and "no supervisor is running" in stopped.stdout


def test_supervisor_runs_windowless_under_pythonw(harness):
    """The installed kiosk starts the supervisor with pythonw.exe: no console, no stdout. Children get python.exe
    (a console without a window, inherited by whatever they start)."""
    windowless = Path(sys.executable).with_name("pythonw.exe")
    if not windowless.is_file():
        pytest.skip("no pythonw.exe next to the interpreter")
    command = [str(windowless), *_cli_command(harness)[1:]]
    process = subprocess.Popen(command, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    harness.processes.append(process)
    wait_for(lambda: _cli_running(harness), timeout=20, what="the kiosk to run under pythonw")
    for role in ("engine", "app"):
        assert Path(harness.environments(role)[0]["sys.executable"]).name.lower() == "python.exe"
    stop = _cli(harness, "--stop", "--timeout", "20")
    assert stop.returncode == 0, stop.stdout + stop.stderr
    assert process.wait(10) == EXIT_STOP
    assert [r["component"] for r in harness.health() if r["kind"] == "stop"] == ["app", "engine", "supervisor"]


def test_killing_the_supervisor_kills_every_child(harness):
    _start_cli_supervisor(harness, engine_extra=("--grandchild", str(harness.fixtures / "engine.gc")))
    wait_for(lambda: _cli_running(harness) and harness.identities("engine.gc"), timeout=20, what="the kiosk to run")
    status = read_json(harness.paths.status_file)
    processes = [*harness.identities("engine.pids"), *harness.identities("app.pids"),
                 *harness.identities("engine.gc"), *harness.identities("engine.gc.launcher")]
    assert len(processes) == 4 and all(pid_alive(*identity) for identity in processes)
    assert kill_pid(status["pid"], status["created"])  # as Task Manager would: no clean-up code runs
    wait_for(lambda: not any(pid_alive(*identity) for identity in processes), timeout=5,
             what="every child to die with the supervisor's job handles")
    # The run file stayed behind, so the next supervisor reports the unclean exit.
    assert harness.paths.run_file.exists()
    supervisor = harness.start(harness.settings(engine=harness.fake("engine")))
    wait_for(lambda: running(supervisor, "engine"), what="the engine")
    evidence = [r for r in harness.health() if r.get("unclean")]
    assert len(evidence) == 1 and evidence[0]["previous_pid"] == status["pid"] and evidence[0]["kind"] == "crash"
    assert harness.finish(supervisor) == EXIT_STOP


def test_dry_run_starts_and_writes_nothing(harness):
    done = _cli(harness, "--dry-run", "--only", "engine", "--set", "camera.rotation_deg=90")
    assert done.returncode == 0, done.stderr
    plan = json.loads(done.stdout)
    assert [child["role"] for child in plan["children"]] == ["engine"]
    assert plan["children"][0]["argv"][1:] == ["-m", "posekiosk.engine"]
    assert plan["environment"]["POSEKIOSK_DATA_DIR"] == str(harness.root)
    assert plan["environment"]["POSEKIOSK_CFG__CAMERA__ROTATION_DEG"] == "90"
    assert "secret" in plan["environment"]["POSEKIOSK_IPC_KEY"]
    assert plan["settings"]["watchdog_s"] == 10.0  # kiosk.watchdog_s from the configuration
    assert not harness.root.exists()


_CTRL_BREAK_HELPER = r"""
import json, os, signal, subprocess, sys, time
command, status_file = json.loads(sys.argv[1]), sys.argv[2]
supervisor = subprocess.Popen(command, creationflags=0x200)  # this (windowless) console, a new process group
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        status = json.load(open(status_file, encoding="utf-8"))
        if status.get("state") == "running" and all(c.get("state") == "running" for c in status["children"].values()):
            break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(0.05)
os.kill(supervisor.pid, signal.CTRL_BREAK_EVENT)
try:
    print("EXIT", supervisor.wait(20))
except subprocess.TimeoutExpired:
    supervisor.kill()
    print("EXIT timeout")
"""


def test_ctrl_break_stops_the_supervisor_in_order(harness):
    # A helper with a console of its own (CREATE_NO_WINDOW: a console without a window) runs the supervisor in that
    # console and presses Ctrl+Break there, whatever kind of console this test process has.
    done = subprocess.run(
        [sys.executable, "-c", _CTRL_BREAK_HELPER, json.dumps(_cli_command(harness)), str(harness.paths.status_file)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=90, creationflags=CREATE_NO_WINDOW,
    )
    assert f"EXIT {EXIT_STOP}" in done.stdout, done.stdout + done.stderr
    stop = [r for r in harness.health() if r["component"] == "supervisor" and r["kind"] == "stop"][-1]
    assert stop["reason"] == "signal SIGBREAK"
    assert [r["component"] for r in harness.health() if r["kind"] == "stop"][:2] == ["app", "engine"]


def test_supervisor_never_loads_the_numeric_or_gui_stack(tmp_path):
    code = (
        "import io, sys\n"
        "from pathlib import Path\n"
        "from posekiosk.supervisor import heartbeat, maintenance, supervisor\n"
        "root = Path(sys.argv[1])\n"
        "supervisor.main(['--dry-run', '--data-dir', str(root)])\n"
        "health = supervisor.HealthRecorder(root / 'health.log', root, database=True)\n"
        "health.record('supervisor', 'start')\n"
        "health.close()\n"
        "settings = supervisor.SupervisorSettings()\n"
        "report = supervisor.apply_platform_settings(settings)  # posekiosk.platform, in this throwaway process only\n"
        "print('PLATFORM:', report.get('role'), settings.keep_awake)\n"
        "heavy = {'numpy', 'PySide6', 'openvino', 'cv2', 'scipy', 'psutil', 'PIL', 'numba', 'mediapipe'}\n"
        "print('LOADED:' + ','.join(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))\n"
    )
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "data")], cwd=str(ROOT), capture_output=True,
                          text=True, timeout=60, creationflags=CREATE_NO_WINDOW)
    assert done.returncode == 0, done.stderr[-2000:]
    loaded = [line for line in done.stdout.splitlines() if line.startswith("LOADED:")]
    assert loaded == ["LOADED:"], loaded
    platform = [line for line in done.stdout.splitlines() if line.startswith("PLATFORM:")]
    # With posekiosk.platform the supervisor is tuned as "supervisor" and its power request replaces keep_awake.
    assert platform in (["PLATFORM: supervisor False"], ["PLATFORM: None True"]), platform


# ================================================================================================ the maintenance notice
def test_maintenance_window_is_created_off_screen_and_destroyed():
    from posekiosk.supervisor.maintenance import MaintenanceScreen

    user32 = ctypes.WinDLL("user32")
    user32.IsWindow.argtypes = [ctypes.c_void_p]
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    screen = MaintenanceScreen(rect=(-30000, -30000, 640, 360), topmost=False)
    try:
        assert screen.show() and screen.wait_ready(5)
        windows = screen.windows
        assert windows and all(user32.IsWindow(hwnd) for hwnd in windows)
        assert user32.GetForegroundWindow() not in windows  # it never takes the focus
        assert screen.visible
    finally:
        assert screen.hide(5)
    assert not screen.visible and not any(user32.IsWindow(hwnd) for hwnd in windows)


def test_maintenance_notice_draws_its_message():
    from posekiosk.supervisor.maintenance import BACKGROUND_RGB, MaintenanceScreen

    width, height = 320, 180
    image = MaintenanceScreen().render_bmp(width, height)
    assert image[:2] == b"BM" and len(image) == 54 + width * height * 4
    pixels = image[54:]
    red, green, blue = BACKGROUND_RGB
    assert pixels[:3] == bytes((blue, green, red))  # a corner is plain background
    bright = sum(1 for offset in range(0, len(pixels), 4) if pixels[offset + 2] > 150)
    assert bright > 100  # light text was drawn on the dark background


# ====================================================================== 2026-11-16: the stability run's findings
def test_an_unexpected_quit_restarts_the_app_and_never_stops_the_kiosk(harness):
    """Exit code 11 (EXIT_UNEXPECTED_QUIT: the application's window was closed by something else than the
    administrator) is a failure: the application restarts, the kiosk keeps running (with run_kiosk.ps1 -OnStop
    SignOut a 0 would have signed Windows out - the 22:50:47 incident of the 2026-11-15 run)."""
    app = harness.fake("app", *harness.behaviour("app", mode="exit", after=0.3, code=EXIT_UNEXPECTED_QUIT))
    supervisor = harness.start(harness.settings(engine=harness.fake("engine"), app=app))
    wait_for(lambda: harness.started("app"), what="the first application start")
    harness.behaviour("app", mode="run")
    wait_for(lambda: len(events(supervisor, "app", "spawn")) == 2 and running(supervisor, "app"),
             what="the restarted application")
    assert events(supervisor, "app", "exit")[0]["reason"] == "unexpected quit"
    assert events(supervisor, "app", "failure")[0]["reason"] == "unexpected quit"
    assert supervisor.state == "running" and len(events(supervisor, "engine", "spawn")) == 1
    rows = [r for r in harness.health() if r["component"] == "app" and r["kind"] == "crash"]
    assert rows and rows[0]["exit_code"] == EXIT_UNEXPECTED_QUIT and rows[0]["reason"] == "unexpected quit"
    assert harness.finish(supervisor) == EXIT_STOP


def test_the_backoff_starts_again_after_a_healthy_stretch(harness):
    """A child that beats is healthy; after ``healthy_reset_s`` of it the back-off is forgotten, so the next crash
    restarts after the base delay again (the shipped app never beat, so its back-off never reset)."""
    app = harness.fake("app", *harness.behaviour("app", mode="crash", after=0.05))
    settings = harness.settings(engine=harness.fake("engine"), app=app, backoff_base_s=0.2, backoff_cap_s=3.0,
                                healthy_reset_s=0.8, maintenance_failures=50)
    supervisor = harness.start(settings)
    wait_for(lambda: len(events(supervisor, "app", "failure")) >= 2, timeout=12, what="two crashes")
    harness.behaviour("app", mode="run")
    wait_for(lambda: events(supervisor, "app", "backoff_reset"), timeout=15, what="the back-off reset")
    delays = [e["delay_s"] for e in events(supervisor, "app", "backoff")]
    assert delays[:2] == [0.2, 0.4]
    wait_for(lambda: supervisor.snapshot()["children"]["app"]["consecutive_failures"] == 0,
             what="the status to show the reset")  # (the status file follows the journal within status_interval_s)
    count = len(delays)
    pid, created = harness.identities("app.pids")[-1]
    assert kill_pid(pid, created)  # a crash of the healthy application
    wait_for(lambda: len(events(supervisor, "app", "backoff")) > count, what="the back-off after the new crash")
    assert events(supervisor, "app", "backoff")[-1]["delay_s"] == 0.2  # from the beginning again
    wait_for(lambda: running(supervisor, "app"), what="the application to run again")
    assert harness.finish(supervisor) == EXIT_STOP
