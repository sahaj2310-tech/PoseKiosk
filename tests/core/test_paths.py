"""File locations: one writable data root, built-in locations read-only, nothing written anywhere else."""
from __future__ import annotations

import logging
import os
import threading

import pytest

from posekiosk.core import paths as paths_module
from posekiosk.core.paths import (
    ENV_DATA_DIR,
    PROJECT_ROOT,
    Paths,
    atomic_write_bytes,
    atomic_write_text,
    ensure_dir,
    get_paths,
    interprocess_lock,
    read_bytes_retry,
    resolve_data_root,
    set_paths,
)


def test_project_root_is_the_repository():
    assert (PROJECT_ROOT / "posekiosk" / "core" / "paths.py").is_file()
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_data_root_precedence(tmp_path):
    project = tmp_path / "project"
    # default: <project>\var
    assert resolve_data_root(project_root=project, environ={}) == project / "var"
    # the environment variable overrides the default, an explicit argument overrides both
    env = {ENV_DATA_DIR: str(tmp_path / "from_env")}
    assert resolve_data_root(project_root=project, environ=env) == tmp_path / "from_env"
    assert resolve_data_root(tmp_path / "explicit", project_root=project, environ=env) == tmp_path / "explicit"
    assert resolve_data_root(str(tmp_path / "explicit"), project_root=project, environ=env) == tmp_path / "explicit"
    # blank values are ignored; quotes pasted around a path are removed
    assert resolve_data_root("  ", project_root=project, environ={ENV_DATA_DIR: " "}) == project / "var"
    assert resolve_data_root(project_root=project, environ={ENV_DATA_DIR: f'"{tmp_path / "quoted"}"'}) == tmp_path / "quoted"
    # a relative override is relative to the project root, never to the current directory
    assert resolve_data_root("data/kiosk", project_root=project, environ={}) == project / "data" / "kiosk"
    assert resolve_data_root(project_root=project, environ={ENV_DATA_DIR: "elsewhere"}) == project / "elsewhere"
    # resolving is pure: nothing was created
    assert not project.exists()


def test_default_resolution_reads_the_process_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "env_root"))
    assert Paths.resolve().data_root == tmp_path / "env_root"
    assert Paths.resolve().project_root == PROJECT_ROOT
    monkeypatch.delenv(ENV_DATA_DIR)
    assert Paths.resolve().data_root == PROJECT_ROOT / "var"
    assert not (tmp_path / "env_root").exists()


def test_accessors_create_on_demand_inside_the_data_root_only(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    paths = Paths.resolve(tmp_path / "data", project_root=project)
    data = tmp_path / "data"
    assert paths.data_root == data and not data.exists()

    # describe() is for logs and diagnostics and creates nothing
    described = paths.describe()
    assert described["log_dir"] == str(data / "log") and described["config_file"] == str(data / "config.json")
    assert not data.exists()

    # directories appear when asked for
    assert paths.log_dir == data / "log" and paths.log_dir.is_dir()
    assert paths.model_cache_dir == data / "cache" / "openvino" and paths.model_cache_dir.is_dir()
    assert paths.user_library_dir == data / "library" and paths.user_library_dir.is_dir()
    assert paths.recordings_dir == data / "recordings" and paths.recordings_dir.is_dir()
    assert paths.exports_dir == data / "exports" and paths.exports_dir.is_dir()
    assert paths.state_dir == data / "state" and paths.state_dir.is_dir()
    assert paths.data_dir == data

    # file accessors create the parent directory, never the file
    assert paths.config_file == data / "config.json" and not paths.config_file.exists()
    assert paths.database_file == data / "posekiosk.sqlite" and not paths.database_file.exists()
    assert paths.admin_lock_file == data / "state" / "admin_lock.json" and not paths.admin_lock_file.exists()

    # built-in locations live in the project root and are never created
    assert paths.default_config_file == project / "config" / "default.json"
    assert paths.builtin_library_dir == project / "library"
    assert paths.models_dir == project / "models"
    assert list(project.iterdir()) == []
    assert {entry.name for entry in tmp_path.iterdir()} == {"project", "data"}
    assert {entry.name for entry in data.iterdir()} == {"log", "cache", "library", "recordings", "exports", "state"}


def test_a_data_root_with_korean_characters_and_spaces(tmp_path):
    paths = Paths.resolve(environ={ENV_DATA_DIR: str(tmp_path / "키오스크 데이터")}, project_root=tmp_path)
    assert paths.log_dir == tmp_path / "키오스크 데이터" / "log" and paths.log_dir.is_dir()
    atomic_write_text(paths.data_file("state", "상태.json"), "{}")
    assert (tmp_path / "키오스크 데이터" / "state" / "상태.json").read_text(encoding="utf-8") == "{}"


def test_accessor_recreates_a_directory_that_was_deleted(tmp_path):
    paths = Paths.resolve(tmp_path / "data", project_root=tmp_path)
    paths.exports_dir.rmdir()
    assert paths.exports_dir.is_dir()


def test_generic_accessors_cannot_leave_the_data_root(tmp_path):
    paths = Paths.resolve(tmp_path / "data", project_root=tmp_path)
    assert paths.data_subdir("cache", "openvino", "build-1").is_dir()
    target = paths.data_file("state", "supervisor.json")
    assert target == tmp_path / "data" / "state" / "supervisor.json" and target.parent.is_dir() and not target.exists()
    for bad in ("..", "", ".", "a/b", "a\\b", "C:", "name:stream"):
        with pytest.raises(ValueError):
            paths.data_subdir(bad)
        with pytest.raises(ValueError):
            paths.data_file("state", bad)
    with pytest.raises(ValueError):
        paths.data_file()


def test_accessors_never_raise_and_report_once(tmp_path, caplog):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    paths = Paths.resolve(blocker, project_root=tmp_path)
    with caplog.at_level(logging.ERROR, logger="posekiosk.core.paths"):
        assert paths.log_dir == blocker / "log"
        assert paths.log_dir == blocker / "log"
        assert paths.config_file == blocker / "config.json"
    complaints = [record.getMessage() for record in caplog.records if "cannot create directory" in record.getMessage()]
    assert len(complaints) == 2  # once for ...\log, once for the data root itself; the repeat was silent
    assert blocker.read_text(encoding="utf-8") == "x"


def test_process_wide_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(paths_module, "_default_paths", None)  # restored afterwards whatever happens
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path / "env_root"))
    first = get_paths()
    assert first.data_root == tmp_path / "env_root" and get_paths() is first
    mine = Paths.resolve(tmp_path / "mine")
    set_paths(mine)
    assert get_paths() is mine
    set_paths(None)
    assert get_paths().data_root == tmp_path / "env_root"


def test_paths_are_immutable_values(tmp_path):
    a = Paths.resolve(tmp_path / "data", project_root=tmp_path)
    b = Paths.resolve(tmp_path / "data", project_root=tmp_path)
    assert a == b and hash(a) == hash(b)
    with pytest.raises(AttributeError):
        a.data_root = tmp_path  # type: ignore[misc]


def test_ensure_dir(tmp_path):
    assert ensure_dir(tmp_path / "a" / "b").is_dir()
    assert ensure_dir(str(tmp_path / "a" / "b")) == tmp_path / "a" / "b"


def test_atomic_write_creates_replaces_and_leaves_no_litter(tmp_path):
    target = tmp_path / "deep" / "er" / "state.json"
    atomic_write_text(target, "첫 번째\n")
    assert target.read_bytes() == "첫 번째\n".encode("utf-8")
    atomic_write_bytes(target, b"second")
    assert target.read_bytes() == b"second"
    assert [entry.name for entry in target.parent.iterdir()] == ["state.json"]


def test_atomic_write_failure_keeps_the_old_file(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")

    def refuse(source, destination):
        raise PermissionError("held open by another program")

    monkeypatch.setattr(paths_module.os, "replace", refuse)
    monkeypatch.setattr(paths_module.time, "sleep", lambda seconds: None)
    with pytest.raises(PermissionError):
        atomic_write_text(target, "new")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["state.json"]  # the temporary file was removed


def test_reading_waits_out_a_file_that_is_busy_for_a_moment(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_bytes(b"content")
    naps: list[float] = []
    monkeypatch.setattr(paths_module.time, "sleep", naps.append)
    real_read = paths_module.Path.read_bytes
    busy = {"times": 2}

    def sometimes_busy(self):
        if busy["times"] > 0:
            busy["times"] -= 1
            raise PermissionError(13, "being used by another process")
        return real_read(self)

    monkeypatch.setattr(paths_module.Path, "read_bytes", sometimes_busy)
    assert read_bytes_retry(target) == b"content" and naps == [0.01, 0.02]
    busy["times"] = 10_000
    naps.clear()
    with pytest.raises(PermissionError):
        read_bytes_retry(target, attempts=4)
    assert naps == [0.01, 0.02, 0.04]  # three waits between four attempts, then the error is the caller's
    busy["times"] = 0
    naps.clear()
    with pytest.raises(FileNotFoundError):
        read_bytes_retry(tmp_path / "missing.json")
    assert naps == []  # a file that is not there is not waited for


def test_interprocess_lock_excludes_a_second_holder(tmp_path):
    target = tmp_path / "state" / "shared.json"
    with interprocess_lock(target) as first:
        assert first is True
        assert (tmp_path / "state" / "shared.json.lock").is_file() and not target.exists()
        with interprocess_lock(target, timeout_s=0.05) as second:  # what another process would experience
            assert second is False  # not obtained - but the block still runs, unprotected
    with interprocess_lock(target, timeout_s=0.05) as third:
        assert third is True  # released with the first block
    assert [entry.name for entry in (tmp_path / "state").iterdir()] == ["shared.json.lock"]


def test_interprocess_lock_is_released_when_the_block_fails(tmp_path):
    target = tmp_path / "shared.json"
    with pytest.raises(RuntimeError):
        with interprocess_lock(target):
            raise RuntimeError("the work failed")
    with interprocess_lock(target, timeout_s=0.05) as held:
        assert held is True


def test_interprocess_lock_never_stops_the_work(tmp_path):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    ran = []
    with interprocess_lock(blocker / "shared.json", timeout_s=0.05) as held:  # the lock file cannot even be created
        ran.append(held)
    assert ran == [False]


def test_interprocess_lock_serialises_threads(tmp_path):
    target = tmp_path / "counter.txt"
    target.write_text("0", encoding="utf-8")
    held_flags: list[bool] = []

    def add_one_repeatedly() -> None:
        for _ in range(20):
            with interprocess_lock(target, timeout_s=30.0) as held:
                held_flags.append(held)
                target.write_text(str(int(target.read_text(encoding="utf-8")) + 1), encoding="utf-8")

    threads = [threading.Thread(target=add_one_repeatedly) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert all(held_flags) and len(held_flags) == 60
    assert target.read_text(encoding="utf-8") == "60"  # no read-modify-write was interleaved


def test_atomic_write_waits_out_a_short_lock(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")
    real_replace = os.replace
    attempts: list[int] = []

    def busy_twice(source, destination):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("busy")
        real_replace(source, destination)

    monkeypatch.setattr(paths_module.os, "replace", busy_twice)
    monkeypatch.setattr(paths_module.time, "sleep", lambda seconds: None)
    atomic_write_text(target, "new")
    monkeypatch.undo()
    assert len(attempts) == 3 and target.read_text(encoding="utf-8") == "new"
