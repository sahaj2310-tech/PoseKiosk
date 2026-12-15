"""The data store: schema and migrations, round trips, the batch writer, failure handling, privacy, purge and wipe."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from posekiosk.data import (
    AttemptRecord,
    CalibrationRecord,
    DataStore,
    EventRecord,
    HealthRecord,
    LatencyHistogram,
    MeasurementRecord,
    ParticipantRecord,
    PerfAggregator,
    PerfSample,
    RepRecord,
    SessionRecord,
    SurveyRecord,
    TraceRecord,
    decode_trace,
    reports,
    schema,
)
from posekiosk.data import store as store_module

from . import KST, fill_reference_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOV_14 = datetime(2026, 11, 14, 3, 0, tzinfo=timezone.utc)


# ============================================================================================================== fixtures
@pytest.fixture(autouse=True)
def no_swallowed_exceptions(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """The public API never raises by design, so a traceback in the log is the only sign of a bug: fail on it."""
    store_module._gate._seen.clear()  # log lines are rate-limited per process; every test starts with a clean slate
    yield
    crashes = [r for r in caplog.get_records("call") if r.exc_info and r.name.startswith("posekiosk.data")]
    assert not crashes, f"unexpected internal error: {crashes[0].getMessage()}"


@pytest.fixture
def make_store(tmp_path: Path) -> Iterator[Callable[..., DataStore]]:
    """Factory for stores under ``tmp_path/var`` with short timings; every store is closed at the end of the test."""
    made: list[DataStore] = []

    def factory(root: Path | None = None, **options: Any) -> DataStore:
        options.setdefault("flush_interval_s", 0.01)
        options.setdefault("busy_timeout_s", 0.05)
        options.setdefault("retry_min_s", 0.02)
        options.setdefault("retry_max_s", 0.05)
        store = DataStore(root if root is not None else tmp_path / "var", **options)
        made.append(store)
        return store

    yield factory
    for store in made:
        store.close(timeout=2.0)


def raw(path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Query the database file directly, bypassing the store."""
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def moved_aside(root: Path, label: str) -> list[Path]:
    """Database files the store moved aside with the given label (without their WAL companions)."""
    pattern = re.compile(rf"posekiosk\.sqlite\.{label}-\d{{8}}T\d{{6}}Z(-\d+)?")
    return sorted(p for p in root.iterdir() if pattern.fullmatch(p.name))


def damage_last_pages(path: Path, pages: int = 4) -> None:
    """Overwrite the start of the last pages of a database file (table data; the header and schema stay intact)."""
    data = bytearray(path.read_bytes())
    count = len(data) // 4096
    for page in range(count - pages, count):
        data[page * 4096 : page * 4096 + 128] = b"\xff" * 128
    path.write_bytes(bytes(data))


def fill_perf(store: DataStore, rows: int = 400) -> None:
    for i in range(rows):
        store.add_perf_sample(PerfSample(
            fps_pipeline=20.0 + i % 10, stage_ms={"total": 30.0, "pose": 20.0}, devices={"pose": "GPU"},
            t_utc=f"2026-11-10T01:{i // 60:02d}:{i % 60:02d}Z", interval_s=5.0))


# ================================================================================================= schema and migrations
def test_nothing_is_touched_until_the_first_write(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    assert not store.root.exists()
    assert store.rows("session") == [] and store.count("perf_sample") == 0 and store.latest_calibration() is None
    assert store.flush() and store.close()
    assert not store.root.exists(), "reading, flushing and closing must not create anything"
    assert store.stats().state == "idle"

    store.add_health(HealthRecord("app", "start"))
    assert store.flush()
    assert store.path.is_file() and store.path.parent == store.root
    assert store.stats().state == "open" and store.stats().written == 1


def test_new_database_matches_the_documented_schema(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    store.add_health(HealthRecord("app", "start"))
    assert store.flush()
    assert store.pragmas() == {  # WAL, synchronous=NORMAL (1), foreign keys on, deleted content overwritten
        "journal_mode": "wal", "synchronous": 1, "foreign_keys": 1, "secure_delete": 1,
        "user_version": schema.SCHEMA_VERSION,
    }
    conn = sqlite3.connect(store.path)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == set(schema.TABLES)
        for name, spec in schema.TABLES.items():
            info = conn.execute(f"PRAGMA table_info({name})").fetchall()
            assert [row[1] for row in info] == list(spec.column_names), name
            assert [row[2] for row in info] == [column.type for column in spec.columns], name
            key = [row[1] for row in sorted((row for row in info if row[5]), key=lambda row: row[5])]
            assert key == list(spec.key), name
            assert all(column.doc.strip() for column in spec.columns), f"{name}: every column is documented"
        assert schema.verify(conn) == []
        assert schema.user_version(conn) == schema.SCHEMA_VERSION == max(schema.MIGRATIONS)
    finally:
        conn.close()
    assert store.get_meta("created_utc") is not None
    assert {row["table"] for row in schema.data_dictionary()} == set(schema.TABLES)


def test_schema_has_no_place_for_personal_data() -> None:
    """Privacy by construction: no column could hold a name, a contact detail or an image."""
    forbidden = ("name", "email", "phone", "address", "birth", "image", "photo", "picture", "video", "face", "pixel",
                 "jpeg", "png")
    for table in schema.TABLES.values():
        for column in table.columns:
            assert not any(word in column.name for word in forbidden), f"{table.name}.{column.name}"
            if column.type == "BLOB":
                assert table.name == "trace" and column.name in ("xy", "conf")  # numeric keypoint arrays only
    assert schema.TABLES["participant"].column_names == (
        "id", "session_id", "slot", "joined_utc", "stature_m", "proportions", "declared_group", "details")
    assert set(schema.PARTICIPANT_TABLES) == {t.name for t in schema.TABLES.values() if t.participant_data}


def test_migration_from_schema_version_1(make_store: Callable[..., DataStore], tmp_path: Path) -> None:
    root = tmp_path / "var"
    root.mkdir()
    conn = sqlite3.connect(root / schema.DB_FILENAME, isolation_level=None)
    assert schema.migrate(conn, target=1) == (0, 1)
    assert "health" not in {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert "interval_s" not in schema.table_columns(conn, "perf_sample")
    conn.execute("INSERT INTO session (id, started_utc, mode, language, engine) VALUES "
                 "('sOLD', '2026-10-01T00:00:00.000Z', 'course', 'ko', '{\"pose\":\"GPU\"}')")
    conn.execute("INSERT INTO perf_sample (t_utc, fps_camera, fps_pipeline, people) VALUES "
                 "('2026-10-01T00:00:05.000Z', 30, 24.5, 1)")
    conn.execute("INSERT INTO event (session_id, t_utc, kind) VALUES ('sOLD', '2026-10-01T00:00:06.000Z', 'cannot_see')")
    conn.execute("INSERT INTO survey (session_id, t_utc, rating) VALUES ('sOLD', '2026-10-01T00:05:00.000Z', 4)")
    conn.close()

    store = make_store(root)
    old = store.rows("session")  # a read is enough to bring an existing file up to date
    assert raw(store.path, "PRAGMA user_version") == [(schema.SCHEMA_VERSION,)]
    assert len(old) == 1 and old[0]["id"] == "sOLD" and old[0]["engine"] == {"pose": "GPU"}
    sample = store.rows("perf_sample")[0]
    assert sample["fps_pipeline"] == 24.5 and sample["interval_s"] is None and sample["latency_hist"] is None
    assert store.rows("event")[0]["attempt_id"] is None and store.rows("survey")[0]["participant_id"] is None

    # the old rows take part in new features, and the new tables and columns are usable
    aid = store.save_attempt(AttemptRecord(session_id="sOLD", exercise_id="side_bend", score=0.5, passed=False,
                                           outcome="completed", cannot_see_count=1))
    store.add_health(HealthRecord("app", "start"))
    assert store.end_session("sOLD", "completed") and store.flush()
    assert store.rows("attempt")[0]["id"] == aid and store.rows("attempt")[0]["outcome"] == "completed"
    assert store.count("health") == 1 and store.rows("session")[0]["end_reason"] == "completed"
    assert reports.throughput(store)["samples"] == 1 and reports.satisfaction(store)["mean"] == 4.0
    assert store.stats().recoveries == 0


def test_migration_steps_are_atomic_and_repeatable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path, isolation_level=None)
    other = sqlite3.connect(path, isolation_level=None)
    try:
        assert schema.migrate(conn) == (0, schema.SCHEMA_VERSION)
        assert schema.migrate(conn) == (schema.SCHEMA_VERSION, schema.SCHEMA_VERSION)
        assert schema.migrate(other) == (schema.SCHEMA_VERSION, schema.SCHEMA_VERSION)  # a second process finds it done
        with pytest.raises(ValueError):
            schema.migrate(conn, target=schema.SCHEMA_VERSION + 1)
        conn.execute("PRAGMA user_version = 99")  # written by a newer build: left alone, still usable
        assert schema.migrate(conn) == (99, 99) and schema.verify(conn) == []
    finally:
        conn.close()
        other.close()

    # a step that fails half-way leaves the database exactly as it was
    broken = sqlite3.connect(tmp_path / "y.sqlite", isolation_level=None)
    try:
        schema.migrate(broken, target=1)
        monkeypatch.setitem(schema.MIGRATIONS, 2, schema.MIGRATIONS[2][:6] + ("CREATE TABLE oops (",))
        with pytest.raises(sqlite3.OperationalError):
            schema.migrate(broken)
        assert schema.user_version(broken) == 1 and not broken.in_transaction
        assert "outcome" not in schema.table_columns(broken, "attempt")  # the first statements were rolled back
        monkeypatch.undo()
        assert schema.migrate(broken) == (1, schema.SCHEMA_VERSION) and schema.verify(broken) == []
    finally:
        broken.close()


def test_database_from_a_newer_build_is_used_if_it_has_what_we_need(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    store.add_health(HealthRecord("app", "start"))
    assert store.close()
    conn = sqlite3.connect(store.path)
    conn.execute("ALTER TABLE session ADD COLUMN something_new TEXT")
    conn.execute("CREATE TABLE future_table (id INTEGER PRIMARY KEY)")
    conn.execute("PRAGMA user_version = 7")
    conn.commit()
    conn.close()

    again = make_store()
    sid = again.save_session(SessionRecord(mode="course"))
    assert again.flush() and again.rows("session")[0]["id"] == sid
    assert raw(again.path, "PRAGMA user_version") == [(7,)] and again.stats().recoveries == 0
    assert moved_aside(again.root, "incompatible") == []


@pytest.mark.parametrize("version", [0, 99])
def test_foreign_database_layout_is_moved_aside(make_store: Callable[..., DataStore], tmp_path: Path, version: int) -> None:
    root = tmp_path / "var"
    root.mkdir()
    conn = sqlite3.connect(root / schema.DB_FILENAME)
    conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY, note TEXT)")  # same name, different table
    conn.execute("INSERT INTO session VALUES ('theirs', 'keep me')")
    conn.execute(f"PRAGMA user_version = {version}")
    conn.commit()
    conn.close()

    store = make_store(root)
    sid = store.save_session(SessionRecord(mode="course"))
    assert store.flush()
    copies = moved_aside(root, "incompatible")
    assert len(copies) == 1 and raw(copies[0], "SELECT note FROM session") == [("keep me",)]
    assert [row["id"] for row in store.rows("session")] == [sid]
    incident = store.rows("health")[0]
    assert (incident["component"], incident["kind"]) == ("data", "degraded")
    assert incident["data"]["reason"] == "database_incompatible" and incident["data"]["moved_to"] == copies[0].name


# ============================================================================================================ round trips
def test_round_trip_of_every_record_type(make_store: Callable[..., DataStore]) -> None:
    store = make_store(traces_enabled=True)
    session = SessionRecord(
        mode="duel", language="ko", app_version="1.2.3", engine={"pose": "GPU", "model": "m-256"},
        camera={"device": "e-CAM83", "mode": "1920x1080@30 MJPG"}, started_utc="2026-11-14T10:00:00+09:00",
        details={"course": "목 스트레칭", "level": 2})
    sid = store.save_session(session)
    pid = store.save_participant(ParticipantRecord(
        session_id=sid, slot=1, stature_m=1.62, proportions={"leg_to_stature": 0.47, "arm_to_stature": 0.44},
        declared_group="teen", joined_utc="2026-11-14T01:00:01Z", details={"calibrated": True}))
    attempt = AttemptRecord(
        session_id=sid, participant_id=pid, exercise_id="neck_side_tilt", exercise_hash="sha256:abc", side="both",
        started_utc="2026-11-14T01:00:10Z", ended_utc="2026-11-14T01:01:10Z", duration_s=60.0, score=0.83,
        personal_score=0.91, passed=True, repetitions=2, repetitions_target=2, peak_reach=1.04, hold_s=5.0,
        hold_required_s=5.0, asymmetry=0.12, mean_coverage=0.88, cannot_see_count=1, alpha=0.9, outcome="completed",
        details={"legs": [{"reach": 0.9}, {"reach": 1.0}]})
    aid = store.save_attempt(attempt, reps=[
        RepRecord(attempt_id="ignored", index=0, side="left", score=0.8, reach=0.9, form=0.85, hold_s=5.0,
                  duration_s=9.5, t_utc="2026-11-14T01:00:30Z"),
        RepRecord(attempt_id="ignored", index=0, side="right", score=0.9, reach=1.0, form=0.95, hold_s=5.0,
                  duration_s=9.0, t_utc="2026-11-14T01:00:45Z"),
    ])
    assert store.add_rep(RepRecord(attempt_id=aid, index=1, score=0.7, t_utc="2026-11-14T01:01:00Z"))
    assert store.add_event(EventRecord(kind="cannot_see", session_id=sid, slot=1, attempt_id=aid,
                                       data={"elements": ["l_forearm"]}, t_utc="2026-11-14T01:00:20Z"))
    assert store.add_perf_sample(PerfSample(
        fps_camera=30.0, fps_pipeline=24.5, stage_ms={"decode": 4.0, "pose": 18.5, "total": 31.0}, ms_p95_total=44.0,
        dropped=3, people=2, devices={"pose": "GPU", "detector": "NPU", "degraded": []}, memory_mb=612.5,
        interval_s=5.0, engaged=2, camera_ok=True, mode="play", fps_present=24.0, latency_ms_p50=48.0,
        latency_ms_p95=71.0, latency_ms_max=93.5, latency_n=120, latency_hist={"bin_ms": 2.0, "counts": {"24": 120}},
        t_utc="2026-11-14T01:00:05Z"))
    assert store.add_survey(SurveyRecord(rating=5, session_id=sid, participant_id=pid, answers={"again": "네"},
                                         t_utc="2026-11-14T01:05:00Z"))
    assert store.add_calibration(CalibrationRecord(camera={"f": 912.3, "pitch": 0.21, "height_m": 1.9},
                                                   diagnostics={"rms_px": 2.4, "samples": 48}, applied=True,
                                                   t_utc="2026-11-14T00:30:00Z"))
    assert store.add_health(HealthRecord("engine", "restart", {"exit_code": 10}, t_utc="2026-11-14T00:20:00Z"))
    assert store.add_measurement(MeasurementRecord(key="joint_accuracy", value=0.931, n=15000,
                                                   method="PCK@0.2 reference-torso", details={"ci95": [0.92, 0.94]},
                                                   t_utc="2026-11-13T00:00:00Z"))
    xy = np.arange(12 * 3 * 2, dtype=np.float32).reshape(12, 3, 2)
    tid = store.add_trace(TraceRecord(session_id=sid, attempt_id=aid, participant_id=pid, xy=xy, source_hz=5.0,
                                      landmarks=["nose", "l_wrist", "r_wrist"], image_size=(1920, 1080),
                                      t_utc="2026-11-14T01:00:10Z"))
    assert store.end_session(sid, "completed", ended_utc="2026-11-14T01:05:00Z")
    assert store.flush()
    assert store.stats().rejected == 0 and store.stats().dropped == 0

    assert session.id == sid and attempt.id == aid  # the ids are written back for the next save
    assert store.rows("session") == [{
        "id": sid, "started_utc": "2026-11-14T01:00:00.000Z", "ended_utc": "2026-11-14T01:05:00.000Z",
        "duration_s": 300.0, "mode": "duel", "language": "ko", "participant_count": 1, "app_version": "1.2.3",
        "engine": {"pose": "GPU", "model": "m-256"}, "camera": {"device": "e-CAM83", "mode": "1920x1080@30 MJPG"},
        "end_reason": "completed", "details": {"course": "목 스트레칭", "level": 2},
    }]
    assert store.rows("participant") == [{
        "id": pid, "session_id": sid, "slot": 1, "joined_utc": "2026-11-14T01:00:01.000Z", "stature_m": 1.62,
        "proportions": {"leg_to_stature": 0.47, "arm_to_stature": 0.44}, "declared_group": "teen",
        "details": {"calibrated": True},
    }]
    assert store.rows("attempt") == [{
        "id": aid, "session_id": sid, "participant_id": pid, "exercise_id": "neck_side_tilt",
        "exercise_hash": "sha256:abc", "side": "both", "started_utc": "2026-11-14T01:00:10.000Z",
        "ended_utc": "2026-11-14T01:01:10.000Z", "duration_s": 60.0, "score": 0.83, "personal_score": 0.91,
        "passed": 1, "repetitions": 2, "peak_reach": 1.04, "hold_s": 5.0, "hold_required_s": 5.0, "asymmetry": 0.12,
        "mean_coverage": 0.88, "alpha": 0.9, "details": {"legs": [{"reach": 0.9}, {"reach": 1.0}]},
        "repetitions_target": 2, "cannot_see_count": 1, "outcome": "completed",
    }]
    assert store.rows("rep") == [
        {"attempt_id": aid, "idx": 0, "side": "left", "score": 0.8, "reach": 0.9, "form": 0.85, "hold_s": 5.0,
         "duration_s": 9.5, "t_utc": "2026-11-14T01:00:30.000Z"},
        {"attempt_id": aid, "idx": 0, "side": "right", "score": 0.9, "reach": 1.0, "form": 0.95, "hold_s": 5.0,
         "duration_s": 9.0, "t_utc": "2026-11-14T01:00:45.000Z"},
        {"attempt_id": aid, "idx": 1, "side": "none", "score": 0.7, "reach": None, "form": None, "hold_s": None,
         "duration_s": None, "t_utc": "2026-11-14T01:01:00.000Z"},
    ]
    assert store.rows("event") == [{
        "id": 1, "session_id": sid, "t_utc": "2026-11-14T01:00:20.000Z", "kind": "cannot_see",
        "data": {"elements": ["l_forearm"]}, "slot": 1, "attempt_id": aid,
    }]
    assert store.rows("perf_sample") == [{
        "id": 1, "t_utc": "2026-11-14T01:00:05.000Z", "fps_camera": 30.0, "fps_pipeline": 24.5,
        "stage_ms": {"decode": 4.0, "pose": 18.5, "total": 31.0}, "ms_p95_total": 44.0, "dropped": 3, "people": 2,
        "devices": {"pose": "GPU", "detector": "NPU", "degraded": []}, "memory_mb": 612.5, "interval_s": 5.0,
        "engaged": 2, "camera_ok": 1, "mode": "play", "fps_present": 24.0, "latency_ms_p50": 48.0,
        "latency_ms_p95": 71.0, "latency_ms_max": 93.5, "latency_n": 120,
        "latency_hist": {"bin_ms": 2.0, "counts": {"24": 120}},
        # schema 3: no monotonic stamp for a row with an explicit wall time; no hand-over / start-up figures given
        "t_mono": None, "handover_ms_p50": None, "handover_ms_p95": None, "handover_hist": None,
        "latency_excluded": None,
    }]
    assert store.rows("survey") == [{
        "id": 1, "session_id": sid, "t_utc": "2026-11-14T01:05:00.000Z", "rating": 5, "answers": {"again": "네"},
        "participant_id": pid,
    }]
    assert store.rows("calibration") == [{
        "id": 1, "t_utc": "2026-11-14T00:30:00.000Z", "camera": {"f": 912.3, "pitch": 0.21, "height_m": 1.9},
        "diagnostics": {"rms_px": 2.4, "samples": 48}, "applied": 1,
    }]
    assert store.latest_calibration() == store.rows("calibration")[0]
    assert store.rows("health") == [{
        "id": 1, "t_utc": "2026-11-14T00:20:00.000Z", "component": "engine", "kind": "restart",
        "data": {"exit_code": 10},
    }]
    assert store.rows("measurement") == [{
        "id": 1, "t_utc": "2026-11-13T00:00:00.000Z", "key": "joint_accuracy", "value": 0.931, "n": 15000,
        "method": "PCK@0.2 reference-torso", "details": {"ci95": [0.92, 0.94]},
    }]
    trace = store.rows("trace")[0]
    assert (trace["id"], trace["session_id"], trace["attempt_id"], trace["participant_id"]) == (tid, sid, aid, pid)
    assert trace["landmarks"] == ["nose", "l_wrist", "r_wrist"] and (trace["width_px"], trace["height_px"]) == (1920, 1080)
    decoded = decode_trace(trace)
    assert decoded is not None and np.array_equal(decoded[0], xy) and decoded[1] is None
    # Korean text is stored as text, not as escapes
    assert "목 스트레칭" in raw(store.path, "SELECT details FROM session")[0][0]


def test_readers_filter_sort_and_never_raise(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    ids = fill_reference_data(store)
    assert store.flush()
    assert [s["id"] for s in store.rows("session")] == [ids[k] for k in ("s1", "s2", "s3", "s4", "s5")]
    assert [s["id"] for s in store.rows("session", newest_first=True, limit=2)] == [ids["s5"], ids["s4"]]
    assert [s["id"] for s in store.rows("session", "2026-11-11", "2026-11-11", tz=KST)] == [ids["s3"], ids["s4"]]
    assert len(store.rows("attempt", where={"session_id": ids["s2"], "exercise_id": "side_bend"})) == 2
    assert len(store.rows("attempt", where={"participant_id": None})) == 1  # None matches empty cells
    assert len(store.rows("attempt", where={"no_such_column": 1})) == 9  # unknown conditions are ignored
    assert len(store.rows("participant", date(2026, 11, 10), date(2026, 11, 10), tz=KST)) == 3  # by their session
    assert store.count("survey") == 7 and store.count("no_such_table") == 0
    assert store.rows("no_such_table") == [] and store.rows("session; DROP TABLE session") == []
    assert store.query("SELECT nonsense FROM nowhere") == [] and store.query("DELETE FROM session") == []
    assert store.count("session") == 5, "the read connection cannot modify anything"
    assert store.query("SELECT COUNT(*) AS n FROM rep WHERE attempt_id = ?", ("x",)) == [{"n": 0}]

    # undecodable JSON comes back as the stored text instead of failing the read
    conn = sqlite3.connect(store.path)
    conn.execute("UPDATE session SET details = '{not json' WHERE id = ?", (ids["s1"],))
    conn.commit()
    conn.close()
    assert store.rows("session", where={"id": ids["s1"]})[0]["details"] == "{not json"


def test_ids_are_random_tokens(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    sessions = {store.save_session(SessionRecord(mode="course")) for _ in range(50)}
    assert len(sessions) == 50 and all(re.fullmatch(r"s[0-9a-f]{16}", sid) for sid in sessions)
    sid = next(iter(sessions))
    assert re.fullmatch(r"p[0-9a-f]{16}", store.save_participant(ParticipantRecord(session_id=sid)))
    assert re.fullmatch(r"a[0-9a-f]{16}", store.save_attempt(AttemptRecord(session_id=sid, exercise_id="x")))
    # a caller may bring its own token; anything that is not a plain token is replaced
    assert store.save_session(SessionRecord(mode="course", id="run-7_b")) == "run-7_b"
    replaced = store.save_session(SessionRecord(mode="course", id="Kim Minsu <kim@example.com>"))
    assert re.fullmatch(r"s[0-9a-f]{16}", replaced)
    assert store.flush() and store.count("session") == 52 and store.stats().rejected == 0


def test_saving_again_fills_in_and_never_moves_the_start(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    session = SessionRecord(mode="course", language="ko", started_utc="2026-11-14T01:00:00Z", engine={"pose": "GPU"})
    sid = store.save_session(session)
    attempt = AttemptRecord(session_id=sid, exercise_id="side_bend", started_utc="2026-11-14T01:00:10Z")
    aid = store.save_attempt(attempt)
    assert store.flush()
    assert store.rows("attempt")[0]["ended_utc"] is None and store.rows("attempt")[0]["score"] is None

    attempt.score, attempt.passed, attempt.outcome = 0.72, True, "completed"
    attempt.ended_utc, attempt.started_utc = "2026-11-14T01:00:50Z", "2026-11-14T03:33:33Z"  # a wrong, later start
    assert store.save_attempt(attempt) == aid
    # a different object for the same session: only what it knows is updated
    store.save_session(SessionRecord(mode="course", id=sid, language=None, participant_count=2,
                                     started_utc="2026-11-14T09:09:09Z"))
    assert store.flush()
    stored = store.rows("attempt")[0]
    assert stored["started_utc"] == "2026-11-14T01:00:10.000Z" and stored["ended_utc"] == "2026-11-14T01:00:50.000Z"
    assert (stored["score"], stored["passed"], stored["outcome"]) == (0.72, 1, "completed")
    kept = store.rows("session")[0]
    assert kept["started_utc"] == "2026-11-14T01:00:00.000Z" and kept["language"] == "ko"
    assert kept["engine"] == {"pose": "GPU"} and kept["participant_count"] == 2
    assert store.count("session") == 1 and store.count("attempt") == 1


def test_end_session_counts_participants_and_the_first_end_wins(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    sid = store.save_session(SessionRecord(mode="duel", started_utc="2026-11-14T01:00:00Z"))
    store.save_participant(ParticipantRecord(session_id=sid, slot=0))
    store.save_participant(ParticipantRecord(session_id=sid, slot=1))
    assert store.end_session(sid, "timeout", ended_utc="2026-11-14T01:02:00Z")
    assert store.end_session(sid, "completed", ended_utc="2026-11-14T01:09:00Z")  # late duplicate: ignored
    other = store.save_session(SessionRecord(mode="course", started_utc="2026-11-14T02:00:00Z"))
    assert store.end_session(other, participant_count=3, duration_s=42.0)
    assert store.end_session("s0000000000000000")  # queued, then refused: no such session
    assert not store.end_session("not an id")
    assert store.flush()
    first, second = store.rows("session")
    assert (first["end_reason"], first["ended_utc"], first["participant_count"]) == ("timeout", "2026-11-14T01:02:00.000Z", 2)
    assert first["duration_s"] == 120.0  # no monotonic start known for an explicit start time: wall-clock difference
    assert (second["end_reason"], second["participant_count"], second["duration_s"]) == ("completed", 3, 42.0)
    assert store.stats().rejected == 1


def test_durations_come_from_the_monotonic_clock(make_store: Callable[..., DataStore], monkeypatch: pytest.MonkeyPatch) -> None:
    shift = [0.0]
    fake = types.SimpleNamespace(monotonic=lambda: time.monotonic() + shift[0], sleep=time.sleep)
    monkeypatch.setattr(store_module, "time", fake)
    store = make_store()
    sid = store.save_session(SessionRecord(mode="course"))
    attempt = AttemptRecord(session_id=sid, exercise_id="side_bend")
    store.save_attempt(attempt)
    shift[0] += 90.0  # 90 s pass on the monotonic clock while the wall clock stands still
    attempt.score = 0.5
    store.save_attempt(attempt)
    shift[0] += 30.0
    store.end_session(sid)
    assert store.flush()
    session, stored = store.rows("session")[0], store.rows("attempt")[0]
    assert stored["duration_s"] == pytest.approx(90.0, abs=1.0) and session["duration_s"] == pytest.approx(120.0, abs=1.0)
    began, finished = schema.parse_utc(session["started_utc"]), schema.parse_utc(session["ended_utc"])
    assert began is not None and finished is not None and finished - began < timedelta(seconds=5)


def test_unusable_values_are_refused_not_invented(make_store: Callable[..., DataStore], caplog: pytest.LogCaptureFixture) -> None:
    store = make_store()
    sid = store.save_session(SessionRecord(mode=" Course ", language="KO", end_reason=None))
    odd = store.save_session(SessionRecord(mode="karaoke"))  # unknown word: stored as given, with a warning
    nameless = store.save_session(SessionRecord(mode=None))  # type: ignore[arg-type]
    store.save_participant(ParticipantRecord(session_id=sid, stature_m=17.0, declared_group="adult"))
    aid = store.save_attempt(AttemptRecord(
        session_id=sid, exercise_id="side_bend", score=83, personal_score=1.0000004,
        passed=np.bool_(True),  # type: ignore[arg-type]
        mean_coverage=float("nan"), peak_reach=np.float32(0.5),  # type: ignore[arg-type]
        repetitions=2.0,  # type: ignore[arg-type]
        hold_s=-1.0, asymmetry="wide",  # type: ignore[arg-type]
        outcome="completed"))
    store.add_rep(RepRecord(attempt_id=aid, index=0, score=-0.2, reach=0.4))
    assert not store.add_rep(RepRecord(attempt_id=aid, index=-1))
    assert not store.add_survey(SurveyRecord(rating=0, session_id=sid))
    assert not store.add_survey(SurveyRecord(rating=6, session_id=sid))
    assert not store.add_survey(SurveyRecord(rating=4.5, session_id=sid))  # type: ignore[arg-type]
    assert store.add_survey(SurveyRecord(rating="5", session_id=sid))  # type: ignore[arg-type]
    assert not store.add_event(EventRecord(kind="Something Odd!"))
    assert not store.add_event(EventRecord(kind=""))
    assert not store.add_health(HealthRecord("", "start"))
    assert not store.add_measurement(MeasurementRecord(key="joint_accuracy", value=float("nan")))
    assert store.add_perf_sample(PerfSample(fps_pipeline=-3.0, fps_camera=float("inf"), people=1.5, dropped="x",  # type: ignore[arg-type]
                                            t_utc="not a time"))
    assert store.flush()

    by_id = {row["id"]: row for row in store.rows("session")}
    assert (by_id[sid]["mode"], by_id[sid]["language"]) == ("course", "ko")
    assert by_id[odd]["mode"] == "karaoke" and by_id[nameless]["mode"] == "unknown"
    assert store.rows("participant")[0]["stature_m"] is None and store.rows("participant")[0]["declared_group"] == "adult"
    attempt = store.rows("attempt")[0]
    assert attempt["score"] is None, "83 is a percentage passed by mistake; storing 1.0 would invent a result"
    assert attempt["personal_score"] == 1.0 and attempt["passed"] == 1 and attempt["mean_coverage"] is None
    assert attempt["peak_reach"] == 0.5 and attempt["repetitions"] == 2
    assert attempt["hold_s"] is None and attempt["asymmetry"] is None
    assert store.rows("rep")[0]["score"] is None and store.rows("rep")[0]["reach"] == 0.4
    assert [row["rating"] for row in store.rows("survey")] == [5]
    sample = store.rows("perf_sample")[0]
    assert sample["fps_pipeline"] is None and sample["fps_camera"] is None and sample["people"] is None
    assert schema.parse_utc(sample["t_utc"]) is not None  # an unusable time falls back to now
    assert store.stats().rejected == 0
    assert "karaoke" in caplog.text and "attempt.score" in caplog.text


def test_constraint_violations_cost_one_row_not_the_batch(make_store: Callable[..., DataStore]) -> None:
    store = make_store(flush_interval_s=30.0)  # everything below goes into one transaction
    sid = store.save_session(SessionRecord(mode="course"))
    store.save_attempt(AttemptRecord(session_id="s0000000000000000", exercise_id="x"))  # no such session
    store.save_participant(ParticipantRecord(session_id="s0000000000000000"))
    store.add_event(EventRecord(kind="player_joined", session_id="s0000000000000000"))
    store.add_rep(RepRecord(attempt_id="a0000000000000000", index=0))
    pid = store.save_participant(ParticipantRecord(session_id=sid))
    store.add_event(EventRecord(kind="player_joined", session_id=sid))
    assert store.flush()
    stats = store.stats()
    assert (stats.written, stats.rejected, stats.dropped) == (3, 4, 0)
    assert [row["id"] for row in store.rows("participant")] == [pid]
    assert store.count("attempt") == 0 and store.count("rep") == 0 and store.count("event") == 1


# ===================================================================================================== privacy guards
def test_privacy_guards_on_free_form_fields(make_store: Callable[..., DataStore], caplog: pytest.LogCaptureFixture) -> None:
    store = make_store()
    sid = store.save_session(SessionRecord(mode="course", details={
        "snapshot": b"\x89PNG\r\n\x1a\n" + bytes(100),  # binary payloads never ride along
        "when": datetime(2026, 11, 14, 10, 0, tzinfo=KST), "path": Path("library") / "x.json",
        "array": np.arange(3), "scalar": np.float32(0.5), "bad": float("inf"), "set": {1},
    }))
    huge = store.save_session(SessionRecord(mode="course", details={"keypoints": [[1.5, 2.5]] * 20_000}))
    store.save_participant(ParticipantRecord(session_id=sid, declared_group="Kim Minsu, class 3-2"))
    store.save_participant(ParticipantRecord(session_id=sid, slot=1, declared_group=" Teen "))
    assert store.flush()
    details = {row["id"]: row["details"] for row in store.rows("session")}
    assert details[sid] == {
        "snapshot": None, "when": "2026-11-14T01:00:00.000Z", "path": str(Path("library") / "x.json"),
        "array": [0, 1, 2], "scalar": 0.5, "bad": None, "set": [1],
    }
    assert details[huge]["omitted"] == "too_large" and details[huge]["chars"] > store_module.MAX_JSON_CHARS
    assert {row["slot"]: row["declared_group"] for row in store.rows("participant")} == {0: None, 1: "teen"}
    assert store.close()
    assert b"PNG" not in store.path.read_bytes() and b"Minsu" not in store.path.read_bytes()
    # the refused text is not quoted in the log either
    assert "participant.declared_group" in caplog.text and "Minsu" not in caplog.text


def test_keypoint_traces_are_off_unless_enabled(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    assert store.traces_enabled is False
    sid = store.save_session(SessionRecord(mode="course"))
    xy = np.zeros((30, 4, 2), dtype=np.float32)
    assert store.add_trace(TraceRecord(session_id=sid, xy=xy, source_hz=30.0)) is None
    assert store.flush() and store.count("trace") == 0 and store.count("event") == 0

    assert store.set_traces_enabled(True) and store.traces_enabled
    assert store.add_trace(TraceRecord(session_id=sid, xy=xy, source_hz=30.0)) is not None
    assert store.set_traces_enabled(False)
    assert store.add_trace(TraceRecord(session_id=sid, xy=xy, source_hz=30.0)) is None
    assert store.flush() and store.count("trace") == 1
    switches = [(e["kind"], e["data"]["enabled"]) for e in store.rows("event")]
    assert switches == [("trace_recording", True), ("trace_recording", False)]  # the switch leaves an audit trail
    assert store.delete_traces().rows == {"trace": 1} and store.count("trace") == 0


def test_traces_are_stored_down_sampled_as_numbers_only(make_store: Callable[..., DataStore]) -> None:
    store = make_store(traces_enabled=True, trace_hz=5.0)
    sid = store.save_session(SessionRecord(mode="course"))
    frames, landmarks = 31, 4
    xy = (np.arange(frames * landmarks * 2, dtype=np.float32) / 8.0).reshape(frames, landmarks, 2)
    xy[6, 2] = np.nan  # an undetected landmark in a frame that is kept
    conf = np.linspace(0.0, 1.0, frames * landmarks, dtype=np.float32).reshape(frames, landmarks)
    tid = store.add_trace(TraceRecord(session_id=sid, xy=xy, conf=conf, source_hz=30.0))
    assert store.add_trace(TraceRecord(session_id=sid, xy=np.zeros((5, 4, 3)), source_hz=30.0)) is None  # wrong shape
    assert store.add_trace(TraceRecord(session_id=sid, xy="a picture", source_hz=30.0)) is None
    assert store.add_trace(TraceRecord(session_id=sid, xy=xy, source_hz=0.0)) is None
    assert store.flush()
    (row,) = store.rows("trace")
    assert row["id"] == tid and row["hz"] == 5.0  # every 6th frame of 30 Hz
    assert (row["n_frames"], row["n_landmarks"]) == (6, 4)
    assert isinstance(row["xy"], bytes) and len(row["xy"]) == 6 * 4 * 2 * 4 and len(row["conf"]) == 6 * 4
    decoded = decode_trace(row)
    assert decoded is not None
    stored_xy, stored_conf = decoded
    assert np.array_equal(stored_xy, xy[::6], equal_nan=True) and stored_xy.dtype == np.float32
    assert np.allclose(stored_conf, conf[::6], atol=0.5 / 255.0 + 1e-6)
    assert decode_trace({"n_frames": 6, "n_landmarks": 4, "xy": b"short", "conf": None}) is None


def test_data_layer_does_not_load_numpy() -> None:
    """The supervisor logs health events through this package and must stay free of the numeric stack."""
    code = "import sys, posekiosk.data; sys.exit(1 if 'numpy' in sys.modules else 0)"
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode(errors="replace")


# ======================================================================================================== batch writer
def test_callers_never_wait_for_the_disk_and_close_flushes(make_store: Callable[..., DataStore]) -> None:
    store = make_store(flush_interval_s=60.0)  # the writer would sit on the batch for a minute
    sid = store.save_session(SessionRecord(mode="course"))
    for index in range(200):
        assert store.add_perf_sample(PerfSample(fps_pipeline=20.0 + index % 5))
    store.end_session(sid, "completed")
    assert store.stats().queued == 202 and store.stats().written == 0
    assert not store.path.exists(), "no call so far may have touched the disk"

    assert store.close(timeout=5.0)
    assert raw(store.path, "SELECT COUNT(*) FROM perf_sample") == [(200,)]
    assert raw(store.path, "SELECT end_reason FROM session") == [("completed",)]
    wal = Path(f"{store.path}-wal")
    assert not wal.exists() or wal.stat().st_size == 0, "close checkpoints the write-ahead log"
    stats = store.stats()
    assert (stats.state, stats.queued, stats.written) == ("closed", 0, 202)

    # closing is not the end: the next write starts the writer again
    store.add_health(HealthRecord("app", "stop"))
    assert store.flush() and store.count("health") == 1 and store.close()


def test_large_bursts_are_written_in_several_batches(make_store: Callable[..., DataStore]) -> None:
    store = make_store(max_batch=16, flush_interval_s=30.0)
    for index in range(100):
        store.add_event(EventRecord(kind="rep_complete", data={"i": index}))
    assert store.flush()
    assert [row["data"]["i"] for row in store.rows("event")] == list(range(100)), "order is preserved"


def test_consecutive_samples_get_their_interval(make_store: Callable[..., DataStore], monkeypatch: pytest.MonkeyPatch) -> None:
    shift = [0.0]
    monkeypatch.setattr(store_module, "time", types.SimpleNamespace(
        monotonic=lambda: time.monotonic() + shift[0], sleep=time.sleep))
    store = make_store()
    store.add_perf_sample(PerfSample(fps_pipeline=20.0))
    shift[0] += 5.0
    store.add_perf_sample(PerfSample(fps_pipeline=21.0))
    shift[0] += 500.0  # the application was paused: not a window length
    store.add_perf_sample(PerfSample(fps_pipeline=22.0))
    store.add_perf_sample(PerfSample(fps_pipeline=23.0, interval_s=4.0))
    assert store.flush()
    intervals = [row["interval_s"] for row in store.rows("perf_sample")]
    assert intervals[0] is None and intervals[1] == pytest.approx(5.0, abs=0.5)
    assert intervals[2] is None and intervals[3] == 4.0


def test_readers_and_a_second_writer_work_concurrently(make_store: Callable[..., DataStore]) -> None:
    """The app writes, the admin view reads, and the supervisor logs health rows through its own store."""
    app, supervisor = make_store(), make_store()
    problems: list[BaseException] = []
    stop = threading.Event()

    def read_loop() -> None:
        try:
            while not stop.is_set():
                app.rows("event", limit=5, newest_first=True)
                reports.reliability(app)
        except BaseException as exc:  # noqa: BLE001
            problems.append(exc)

    reader = threading.Thread(target=read_loop)
    reader.start()
    try:
        for index in range(150):
            assert app.add_event(EventRecord(kind="rep_complete", data={"i": index}))
            if index % 3 == 0:
                assert supervisor.add_health(HealthRecord("supervisor", "start", {"i": index}))
            if index % 50 == 0:
                assert app.flush() and supervisor.flush()
    finally:
        stop.set()
        reader.join(10.0)
    assert app.flush(10.0) and supervisor.flush(10.0) and not problems
    assert app.count("event") == 150 and app.count("health") == 50
    assert app.stats().rejected == 0 and supervisor.stats().rejected == 0


def test_readonly_store_reads_and_never_writes(make_store: Callable[..., DataStore], tmp_path: Path) -> None:
    writer = make_store()
    fill_reference_data(writer)
    assert writer.close()
    before = writer.path.read_bytes()

    viewer = make_store(readonly=True)
    assert viewer.readonly and viewer.count("session") == 5
    assert viewer.save_session(SessionRecord(mode="course")).startswith("s")  # accepted, but goes nowhere
    assert not viewer.add_health(HealthRecord("app", "start")) and not viewer.end_session("s1")
    assert not viewer.purge(0).ok and not viewer.wipe_participant_data().ok and viewer.pragmas() == {}
    assert viewer.flush() and viewer.close()
    assert viewer.count("session") == 5 and writer.path.read_bytes() == before

    nothing = make_store(tmp_path / "missing", readonly=True)
    assert nothing.rows("session") == [] and not (tmp_path / "missing").exists()


# ==================================================================================================== failure handling
def test_locked_database_keeps_rows_in_memory_and_writes_them_later(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    store.add_health(HealthRecord("app", "start"))
    assert store.flush()
    holder = sqlite3.connect(store.path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")  # another connection holds the write lock
    try:
        started = time.perf_counter()
        for index in range(20):
            assert store.add_event(EventRecord(kind="player_joined", data={"i": index}))
        assert time.perf_counter() - started < 1.0, "writes return at once even though nothing can be committed"
        assert store.flush(timeout=0.3) is False  # says so instead of raising or hanging
        stats = store.stats()
        assert (stats.state, stats.queued, stats.dropped) == ("locked", 20, 0) and "locked" in (stats.last_error or "")
        assert store.query("SELECT COUNT(*) AS n FROM health", flush=False) == [{"n": 1}]  # readers are not blocked
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert store.flush(timeout=5.0)
    assert [row["data"]["i"] for row in store.rows("event")] == list(range(20)), "nothing lost, nothing written twice"
    assert store.stats().state == "open" and store.stats().recoveries == 0
    assert moved_aside(store.root, "corrupt") == [] and not store.pending_path.exists()


def test_queue_is_bounded_while_the_database_is_unavailable(make_store: Callable[..., DataStore]) -> None:
    store = make_store(max_batch=2, max_queue=6)
    store.add_health(HealthRecord("app", "start"))
    assert store.flush()
    holder = sqlite3.connect(store.path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        accepted = [store.add_event(EventRecord(kind="player_joined", data={"i": index})) for index in range(40)]
        dropped = store.stats().dropped
        assert dropped >= 30 and sum(accepted) + dropped == 40
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert store.flush(timeout=5.0)
    kept = [row["data"]["i"] for row in store.rows("event")]
    assert kept == [index for index, ok in enumerate(accepted) if ok]


def test_rows_that_cannot_be_written_before_close_are_parked_and_replayed(make_store: Callable[..., DataStore]) -> None:
    store = make_store(traces_enabled=True)
    sid = store.save_session(SessionRecord(mode="duel", started_utc="2026-11-14T01:00:00Z"))
    assert store.flush()
    holder = sqlite3.connect(store.path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        pid = store.save_participant(ParticipantRecord(session_id=sid, details={"note": "한글"}))
        store.add_event(EventRecord(kind="player_joined", session_id=sid))
        xy = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
        tid = store.add_trace(TraceRecord(session_id=sid, xy=xy, source_hz=5.0))
        store.end_session(sid, "completed", ended_utc="2026-11-14T01:03:00Z")
        assert store.close(timeout=0.2) is False
        assert store.stats().parked == 4 and store.stats().dropped == 0
        lines = store.pending_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 4 and all(json.loads(line)["t"] in schema.TABLES for line in lines)
        with open(store.pending_path, "a", encoding="utf-8") as journal:  # damaged or hostile lines are skipped
            journal.write("this is not json\n")
            journal.write(json.dumps({"k": "insert", "t": "sqlite_master", "c": ["sql"], "v": ["DROP TABLE session"]}) + "\n")
            journal.write(json.dumps({"k": "insert", "t": "event", "c": ["kind) VALUES (1); --"], "v": ["x"]}) + "\n")
            journal.write(json.dumps({"k": "exec", "t": "event", "c": ["kind"], "v": ["x"]}) + "\n")
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    again = make_store()
    again.add_health(HealthRecord("app", "start"))  # the next start: the first write opens the database
    assert again.flush()
    assert not again.pending_path.exists()
    assert [row["id"] for row in again.rows("participant")] == [pid]
    assert again.rows("participant")[0]["details"] == {"note": "한글"}
    session = again.rows("session")[0]
    assert (session["end_reason"], session["duration_s"], session["participant_count"]) == ("completed", 180.0, 1)
    assert again.count("event") == 1
    (trace,) = again.rows("trace")
    replayed = decode_trace(trace)
    assert trace["id"] == tid and replayed is not None and np.array_equal(replayed[0], xy)
    assert again.stats().written == 5 and again.stats().rejected == 0


def test_read_only_database_is_moved_aside_and_a_fresh_one_started(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    old = store.save_session(SessionRecord(mode="course"))
    assert store.close()
    os.chmod(store.path, stat.S_IREAD)
    try:
        again = make_store()
        assert again.add_event(EventRecord(kind="player_joined", data={"after": "recovery"}))
        assert again.flush(timeout=5.0)
        (copy,) = moved_aside(again.root, "readonly")
        assert again.stats().recoveries == 1 and again.stats().state == "open"
        assert again.count("session") == 0 and again.rows("event")[0]["data"] == {"after": "recovery"}
        (incident,) = again.rows("health")
        assert (incident["component"], incident["kind"]) == ("data", "degraded")
        assert incident["data"]["reason"] == "database_readonly" and incident["data"]["moved_to"] == copy.name
        assert "readonly" in incident["data"]["error"]
        untouched = sqlite3.connect(f"{copy.as_uri()}?immutable=1", uri=True)
        try:
            assert untouched.execute("SELECT id FROM session").fetchall() == [(old,)]  # kept for manual recovery
        finally:
            untouched.close()
        assert again.close()
    finally:
        for path in store.root.iterdir():
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def test_file_that_is_not_a_database_is_moved_aside(make_store: Callable[..., DataStore], tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "var"
    root.mkdir()
    garbage = b"power failed half-way through a write " * 300
    (root / schema.DB_FILENAME).write_bytes(garbage)

    store = make_store(root)
    assert store.rows("session") == [] and store.count("event") == 0  # reading it fails softly
    sid = store.save_session(SessionRecord(mode="course"))
    assert store.flush(timeout=5.0)
    (copy,) = moved_aside(root, "corrupt")
    assert copy.read_bytes() == garbage
    assert [row["id"] for row in store.rows("session")] == [sid]
    (incident,) = store.rows("health")
    assert incident["data"]["reason"] == "database_corrupt" and incident["data"]["moved_to"] == copy.name
    assert store.stats().recoveries == 1 and store.stats().written == 1
    assert "moved aside" in caplog.text
    assert reports.reliability(store)["data_recoveries"] == 1


def test_damaged_pages_found_by_the_writer(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    fill_perf(store)
    assert store.close()
    damage_last_pages(store.path)

    again = make_store()
    assert again.add_perf_sample(PerfSample(fps_pipeline=11.0, t_utc="2026-11-10T02:00:00Z"))
    assert again.flush(timeout=5.0)
    (copy,) = moved_aside(again.root, "corrupt")
    assert [row["fps_pipeline"] for row in again.rows("perf_sample")] == [11.0], "the row that hit the damage is kept"
    assert again.rows("health")[0]["data"] == {
        "reason": "database_corrupt", "moved_to": copy.name, "error": "DatabaseError: database disk image is malformed"}
    assert again.stats().recoveries == 1 and again.stats().dropped == 0


def test_damaged_pages_found_by_a_reader(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    fill_perf(store)
    assert store.close()
    damage_last_pages(store.path)

    again = make_store()
    assert again.rows("perf_sample") == [], "the failed read returns nothing instead of raising"
    assert again.flush(timeout=5.0)  # the writer has checked the file and moved it aside
    (copy,) = moved_aside(again.root, "corrupt")
    assert again.stats().recoveries == 1
    (incident,) = again.rows("health")  # on record at once, before any other row is written
    assert incident["data"]["reason"] == "database_corrupt" and incident["data"]["moved_to"] == copy.name
    assert "integrity check failed" in incident["data"]["error"]


def test_damage_after_an_unclean_shutdown_is_found_at_start(make_store: Callable[..., DataStore]) -> None:
    store = make_store()
    fill_perf(store)
    assert store.close()
    damage_last_pages(store.path)
    Path(f"{store.path}-wal").write_bytes(b"\0" * 64)  # a left-over write-ahead log: the last run did not close

    again = make_store()
    again.add_health(HealthRecord("app", "start"))
    assert again.flush(timeout=5.0)
    assert len(moved_aside(again.root, "corrupt")) == 1 and again.count("perf_sample") == 0
    assert sorted((h["component"], h["kind"]) for h in again.rows("health")) == [("app", "start"), ("data", "degraded")]
    assert "integrity check failed" in (again.stats().last_error or "")


def test_unusable_data_root_never_raises(tmp_path: Path, make_store: Callable[..., DataStore], caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    store = make_store(blocker / "var")
    sid = store.save_session(SessionRecord(mode="course"))
    assert sid.startswith("s") and store.add_event(EventRecord(kind="player_joined", session_id=sid))
    assert store.flush(timeout=0.2) is False
    assert store.rows("session") == [] and store.count("event") == 0 and reports.kpi_summary(store)
    stats = store.stats()
    assert (stats.state, stats.queued, stats.written) == ("unavailable", 2, 0) and stats.last_error
    assert not store.purge(30, wait_s=0.1).ok and not store.wipe_participant_data(wait_s=0.1).ok
    assert store.close(timeout=0.2) is False  # nowhere to write and nowhere to park: the rows are lost, and counted
    assert store.stats().dropped == 2 and blocker.read_text() == "x"
    assert "cannot open" in caplog.text and "could not be parked" in caplog.text


# ====================================================================================================== purge and wipe
def test_purge_removes_old_sessions_with_everything_that_belongs_to_them(make_store: Callable[..., DataStore]) -> None:
    store = make_store(traces_enabled=True, clock=lambda: NOV_14)

    def session(start: str) -> str:
        sid = store.save_session(SessionRecord(mode="course", started_utc=start, end_reason="completed"))
        pid = store.save_participant(ParticipantRecord(session_id=sid))
        aid = store.save_attempt(AttemptRecord(session_id=sid, participant_id=pid, exercise_id="side_bend",
                                               started_utc=start, score=0.5),
                                 reps=[RepRecord(attempt_id="", index=0), RepRecord(attempt_id="", index=1)])
        store.add_event(EventRecord(kind="player_joined", session_id=sid, t_utc="2026-11-13T00:00:00Z"))  # late event
        store.add_survey(SurveyRecord(rating=4, session_id=sid))
        store.add_trace(TraceRecord(session_id=sid, attempt_id=aid, xy=np.zeros((2, 2, 2)), source_hz=5.0))
        return sid

    old, recent = session("2026-09-01T00:00:00Z"), session("2026-11-10T00:00:00Z")
    for moment in ("2026-09-01T00:00:00Z", "2026-11-10T00:00:00Z"):
        store.add_event(EventRecord(kind="person_entered", t_utc=moment))
        store.add_survey(SurveyRecord(rating=3, t_utc=moment))
        store.add_perf_sample(PerfSample(fps_pipeline=20.0, t_utc=moment))
        store.add_health(HealthRecord("app", "start", t_utc=moment))
        store.add_measurement(MeasurementRecord(key="joint_accuracy", value=0.9, t_utc=moment))
    store.add_calibration(CalibrationRecord(camera={"f": 880}, applied=False, t_utc="2026-08-01T00:00:00Z"))
    store.add_calibration(CalibrationRecord(camera={"f": 900}, applied=True, t_utc="2026-09-01T00:00:00Z"))
    assert store.flush()

    # files that hold visitor-derived data, old and new, next to things that are none of the store's business
    old_time = datetime(2026, 9, 2, tzinfo=timezone.utc).timestamp()
    new_time = datetime(2026, 11, 12, tzinfo=timezone.utc).timestamp()
    exports = store.exports_dir
    for name, stamp in (("20260902-090000", old_time), ("20261112-090000", new_time), ("20260902-090000-2", old_time)):
        (exports / name).mkdir(parents=True)
        (exports / name / "session.csv").write_text("id\n")
        os.utime(exports / name, (stamp, stamp))
    (exports / "holiday-photos").mkdir()
    os.utime(exports / "holiday-photos", (old_time, old_time))
    copies = [store.root / "posekiosk.sqlite.corrupt-20260902T000000Z", store.root / "posekiosk.sqlite.corrupt-20260902T000000Z-wal",
              store.root / "posekiosk.sqlite.readonly-20261112T000000Z", store.root / "posekiosk.sqlite.backup"]
    for path, stamp in zip(copies, (old_time, old_time, new_time, old_time)):
        path.write_bytes(b"x")
        os.utime(path, (stamp, stamp))

    result = store.purge(older_than_days=30)  # everything that started before 2026-10-15 03:00 UTC
    assert result.ok and result.error is None
    assert result.rows == {"trace": 1, "rep": 2, "attempt": 1, "survey": 2, "event": 2, "participant": 1, "session": 1}
    assert result.files == ["exports/20260902-090000", "exports/20260902-090000-2",
                            "posekiosk.sqlite.corrupt-20260902T000000Z", "posekiosk.sqlite.corrupt-20260902T000000Z-wal"]
    assert [row["id"] for row in store.rows("session")] == [recent] and old != recent
    assert store.count("participant") == 1 and store.count("attempt") == 1 and store.count("rep") == 2
    assert store.count("trace") == 1 and store.count("survey") == 2 and store.count("event") == 2
    # operational rows are kept unless a limit for them is given
    assert store.count("perf_sample") == 2 and store.count("calibration") == 2 and store.count("measurement") == 2
    assert sorted(p.name for p in exports.iterdir()) == ["20261112-090000", "holiday-photos"]
    assert copies[2].exists() and copies[3].exists() and not copies[0].exists()
    assert store.get_meta("last_purge_utc") == "2026-11-14T03:00:00.000Z"
    log = [h for h in store.rows("health") if h["kind"] == "maintenance"]
    assert len(log) == 1 and log[0]["data"]["action"] == "purge" and log[0]["data"]["rows"]["session"] == 1

    again = store.purge(30, operational_days=30)
    assert again.ok and again.rows == {"perf_sample": 1, "health": 1, "calibration": 1} and again.files == []
    in_use = store.latest_calibration()
    assert in_use is not None and in_use["camera"] == {"f": 900}, "the calibration in use is kept however old it is"
    assert store.count("measurement") == 2, "externally measured values are never purged"
    assert store.purge(-1).error and store.purge("soon").error  # type: ignore[arg-type]
    assert store.purge(30).rows == {}  # nothing left to do


def test_retention_is_enforced_automatically_when_configured(make_store: Callable[..., DataStore]) -> None:
    first = make_store(clock=lambda: NOV_14)
    for start in ("2026-09-01T00:00:00Z", "2026-11-10T00:00:00Z"):
        first.save_session(SessionRecord(mode="course", started_utc=start))
    assert first.close() and first.count("session") == 2

    kiosk = make_store(retention_days=30, clock=lambda: NOV_14)
    kiosk.add_health(HealthRecord("app", "start"))  # the day's first write
    assert kiosk.flush()
    assert [row["started_utc"] for row in kiosk.rows("session")] == ["2026-11-10T00:00:00.000Z"]
    assert kiosk.get_meta("last_purge_utc") == "2026-11-14T03:00:00.000Z"


def test_wipe_removes_all_participant_data_and_its_copies(make_store: Callable[..., DataStore]) -> None:
    store = make_store(traces_enabled=True)
    ids = fill_reference_data(store)
    store.save_session(SessionRecord(mode="course", details={"marker": "ZZ-WIPE-MARKER-12345"}))
    store.add_trace(TraceRecord(session_id=ids["s1"], xy=np.full((4, 3, 2), 7.0), source_hz=5.0))
    store.add_calibration(CalibrationRecord(camera={"f": 900}, applied=True))
    assert store.flush()
    assert b"ZZ-WIPE-MARKER-12345" in store.path.read_bytes() + Path(f"{store.path}-wal").read_bytes()
    (store.exports_dir / "20261110-120000").mkdir(parents=True)
    (store.exports_dir / "20261110-120000" / "participant.csv").write_text("id\n")
    (store.exports_dir / "keep.txt").write_text("not an export")
    store.pending_path.write_text("")
    copy = store.root / "posekiosk.sqlite.readonly-20261101T000000Z"
    copy.write_bytes(b"old participant data")
    os.chmod(copy, stat.S_IREAD)

    result = store.wipe_participant_data()
    assert result.ok
    assert result.rows == {"trace": 1, "attempt": 9, "survey": 7, "event": 7, "participant": 5, "session": 6}
    assert result.files == ["exports/20261110-120000", "posekiosk.pending.jsonl", copy.name]
    for table in schema.PARTICIPANT_TABLES:
        assert store.count(table) == 0, table
    assert store.count("perf_sample") == 11 and store.count("measurement") == 2 and store.count("calibration") == 1
    assert [p.name for p in store.exports_dir.iterdir()] == ["keep.txt"] and not copy.exists()
    assert store.get_meta("last_wipe_utc") is not None
    entry = [h for h in store.rows("health") if h["kind"] == "maintenance"][-1]
    assert entry["component"] == "data" and entry["data"]["action"] == "wipe" and entry["data"]["rows"]["session"] == 6
    assert reports.participation(store)["sessions"] == 0 and reports.satisfaction(store)["count"] == 0

    assert store.close()  # the content is gone from the files, not just from the tables
    wal = Path(f"{store.path}-wal")
    leftovers = store.path.read_bytes() + (wal.read_bytes() if wal.exists() else b"")
    assert b"ZZ-WIPE-MARKER-12345" not in leftovers and "목 스트레칭".encode() not in leftovers

    # the store keeps working, and a full reset also clears the operational tables
    sid = store.save_session(SessionRecord(mode="course"))
    assert store.flush() and [row["id"] for row in store.rows("session")] == [sid]
    everything = store.wipe_participant_data(everything=True)
    assert everything.ok and everything.rows["perf_sample"] == 11 and everything.rows["session"] == 1
    assert store.count("perf_sample") == 0 and store.count("measurement") == 0 and store.count("calibration") == 0
    assert [h["data"]["action"] for h in store.rows("health")] == ["wipe"]  # only the record of the wipe itself


# ==================================================================================================== measuring helpers
def test_latency_histogram() -> None:
    histogram = LatencyHistogram()
    assert histogram.n == 0 and histogram.percentile(50) is None and histogram.max_ms is None and histogram.to_json() is None
    for value, count in ((41.0, 50), (60.5, 40), (91.9, 8), (120.0, 2)):  # bins 20, 30, 45, 60 of 2 ms
        histogram.add(value, count)
    histogram.add(-5.0)
    histogram.add(float("nan"))
    histogram.add(float("inf"))
    assert histogram.n == 100 and histogram.max_ms == 120.0
    assert histogram.percentile(50) == pytest.approx(42.0)  # rank 50 = last frame of bin 20 -> its upper edge
    assert histogram.percentile(95) == pytest.approx(91.25)  # (45 + 5/8) * 2
    assert histogram.percentile(99) == pytest.approx(121.0) and histogram.percentile(0) == pytest.approx(40.0)
    stored = histogram.to_json()
    assert stored == {"bin_ms": 2.0, "counts": {"20": 50, "30": 40, "45": 8, "60": 2}}

    pooled = LatencyHistogram()
    assert pooled.merge(stored) and pooled.merge(json.dumps(stored)) and pooled.merge(histogram)
    assert pooled.n == 300 and pooled.percentile(95) == pytest.approx(91.25)
    assert pooled.merge({"bin_ms": 10.0, "counts": {"4": 300}})  # 40-50 ms in 10 ms bins: re-binned by centre (45 ms)
    assert pooled.n == 600 and pooled.percentile(50) == pytest.approx((22 + 150 / 300) * 2.0)
    for unusable in (None, "", "{broken", {"counts": [1, 2]}, {"bin_ms": 0, "counts": {"1": 1}},
                     {"bin_ms": 2, "counts": {"x": 1}}, {"bin_ms": 2, "counts": {"1": -4}}, 17):
        assert pooled.merge(unusable) is False  # type: ignore[arg-type]
    assert pooled.n == 600
    capped = LatencyHistogram(limit_ms=100.0)
    capped.add(5000.0)
    assert capped.to_json() == {"bin_ms": 2.0, "counts": {"50": 1}} and capped.max_ms == 5000.0
    pooled.clear()
    assert pooled.n == 0


def test_perf_aggregator_turns_status_messages_into_one_sample_per_period() -> None:
    now = [100.0]
    perf = PerfAggregator(period_s=5.0, clock=lambda: now[0])
    assert perf.poll() is None
    for second in range(5):  # five status messages, one per second, and twenty presented frames each
        now[0] += 1.0
        perf.add_status({
            "fps_camera": 30.0, "fps_pipeline": 24.0 + second, "ms": {"pose": 20.0 + second, "total": 30.0},
            "ms_p95_total": 40.0 + second, "dropped": second, "people": [2, 2, 1 if second < 3 else 2],
            "camera": {"ok": True, "device": "e-CAM83"}, "devices": {"pose": "GPU"}, "memory_mb": 500.0 + second,
            "mode": "play",
        })
        for _ in range(20):
            perf.add_presentation(41.0)
        if second < 4:
            assert perf.poll() is None, "the period has not elapsed yet"
    perf.add_presentation(95.0)
    sample = perf.poll()
    assert sample is not None
    assert sample.fps_pipeline == 26.0 and sample.fps_camera == 30.0  # mean of the per-second rates
    assert sample.stage_ms == {"pose": 22.0, "total": 30.0}  # median of the per-second medians
    assert sample.ms_p95_total == 44.0  # the worst second
    assert (sample.people, sample.engaged, sample.camera_ok, sample.mode) == (2, 2, True, "play")
    assert (sample.dropped, sample.memory_mb, sample.devices) == (4, 504.0, {"pose": "GPU"})
    assert sample.interval_s == 5.0 and sample.latency_n == 101 and sample.fps_present == pytest.approx(20.2)
    assert sample.latency_ms_p50 == pytest.approx((20 + 50.5 / 100) * 2.0)
    assert sample.latency_ms_p95 == pytest.approx((20 + 95.95 / 100) * 2.0) and sample.latency_ms_max == 95.0
    assert sample.latency_hist == {"bin_ms": 2.0, "counts": {"20": 100, "47": 1}}

    now[0] += 6.0
    assert perf.poll() is None, "a window in which nothing arrived produces no row (the gap is the evidence)"
    now[0] += 5.0
    perf.add_status({"fps_pipeline": 0.0, "camera": {"ok": True}})
    perf.add_status({"fps_pipeline": 0.0, "camera": {"ok": False}, "people": "garbage", "ms": "garbage"})
    perf.add_status({"fps_pipeline": "fast", "ms_p95_total": None})
    perf.add_status(None)  # type: ignore[arg-type]
    lost = perf.poll()
    assert lost is not None and lost.camera_ok is False and lost.fps_pipeline == 0.0 and lost.latency_hist is None
    assert perf.poll(force=True) is None


def test_records_from_engine_messages(make_store: Callable[..., DataStore]) -> None:
    sample = PerfSample.from_status({
        "fps_camera": 29.97, "fps_pipeline": 24.2, "ms": {"total": 31.0}, "ms_p95_total": 45.5, "dropped": 7,
        "devices": {"pose": "GPU"}, "camera": {"ok": True}, "people": {"in_view": 3, "in_zone": 2, "engaged": 1},
        "memory_mb": 640.0,
    }, interval_s=5.0)
    assert (sample.fps_pipeline, sample.people, sample.engaged, sample.camera_ok) == (24.2, 3, 1, True)
    assert PerfSample.from_status({"people": "3 / 2 / 1"}).people == 3 and PerfSample.from_status({"people": 2}).people == 2
    assert PerfSample.from_status({}).fps_pipeline is None and PerfSample.from_status({"people": None}).engaged is None

    event = EventRecord.from_engine({"kind": "cannot_see", "slot": 1, "t_ns": 123456789, "data": {"elements": ["trunk"]}},
                                    session_id="s1")
    assert (event.kind, event.slot, event.session_id, event.data) == ("cannot_see", 1, "s1", {"elements": ["trunk"]})
    assert EventRecord.from_engine({"kind": "camera_lost", "slot": -1}).slot is None

    store = make_store()
    assert store.add_perf_sample(sample) and store.add_event(EventRecord.from_engine({"kind": "camera_lost"}))
    assert not store.add_event(EventRecord.from_engine({}))
    assert store.flush() and store.rows("perf_sample")[0]["people"] == 3 and store.rows("event")[0]["kind"] == "camera_lost"


# ================================================================================================================== time
def test_timestamps_and_ranges() -> None:
    assert schema.utc_iso(datetime(2026, 11, 14, 10, 0, 0, 250_999, tzinfo=KST)) == "2026-11-14T01:00:00.250Z"
    assert schema.utc_iso("2026-11-14T10:00:00+09:00") == "2026-11-14T01:00:00.000Z"
    assert schema.utc_iso("2026-11-14T01:00:00Z") == schema.utc_iso("2026-11-14 01:00:00") == "2026-11-14T01:00:00.000Z"
    assert schema.utc_iso(1794618123.25) == "2026-11-14T01:02:03.250Z"
    assert schema.parse_utc(schema.utc_iso()) is not None and len(schema.utc_iso()) == 24
    assert schema.utc_iso(datetime(2026, 11, 14, 12, 0)) == schema.utc_iso(datetime(2026, 11, 14, 12, 0).astimezone())
    for unusable in ("yesterday", True, [2026], b"2026"):
        with pytest.raises(ValueError):
            schema.utc_iso(unusable)  # type: ignore[arg-type]
    assert schema.parse_utc("2026-11-14T01:00:00.250Z") == datetime(2026, 11, 14, 1, 0, 0, 250_000, tzinfo=timezone.utc)
    assert schema.parse_utc("garbage") is None and schema.parse_utc(None) is None and schema.parse_utc("") is None
    assert sorted(["2026-11-14T01:00:00.250Z", "2026-11-14T00:59:59.999Z"])[0].startswith("2026-11-14T00")

    day = ("2026-11-09T15:00:00.000Z", "2026-11-11T15:00:00.000Z")  # two Korean days in UTC
    assert schema.resolve_range(date(2026, 11, 10), date(2026, 11, 11), KST) == day
    assert schema.resolve_range("2026-11-10", "2026-11-11", KST) == day
    assert schema.resolve_range(datetime(2026, 11, 10), datetime(2026, 11, 12), KST) == day  # naive = local time
    assert schema.resolve_range(datetime(2026, 11, 9, 15, tzinfo=timezone.utc), "2026-11-12T00:00:00+09:00", KST) == day
    assert schema.resolve_range(None, None, KST) == (None, None)
    assert schema.resolve_range("soon", 5, KST) == (None, None)  # type: ignore[arg-type]
    assert schema.resolve_range("2026-11-10", None, KST) == (day[0], None)
    assert re.fullmatch(r"[+-]\d\d:\d\d", schema.utc_offset()) and schema.utc_offset(KST) == "+09:00"
    assert schema.utc_offset(timezone(-timedelta(hours=3, minutes=30))) == "-03:30"


def test_range_filter_builds_sql_from_the_schema_only() -> None:
    lo, hi = "2026-11-09T15:00:00.000Z", "2026-11-11T15:00:00.000Z"
    assert schema.range_filter("perf_sample", lo, hi) == ("t_utc >= ? AND t_utc < ?", [lo, hi])
    assert schema.range_filter("session", lo, None) == ("started_utc >= ?", [lo])
    assert schema.range_filter("attempt", None, hi) == ("session_id IN (SELECT id FROM session WHERE started_utc < ?)", [hi])
    sql, params = schema.range_filter("rep", lo, hi)
    assert sql.startswith("attempt_id IN (SELECT id FROM attempt WHERE session_id IN (SELECT id FROM session")
    assert params == [lo, hi]
    sql, params = schema.range_filter("event", lo, hi)
    assert "session_id IS NULL AND t_utc >= ? AND t_utc < ?" in sql and params == [lo, hi, lo, hi]
    for table in schema.TABLES:
        assert schema.range_filter(table, None, None) == ("1", [])
        assert schema.order_by(table) and "DESC" in schema.order_by(table, newest_first=True)
    with pytest.raises(ValueError):
        schema.range_filter("session; DROP TABLE session", lo, hi)
    with pytest.raises(ValueError):
        schema.order_by("nope")
