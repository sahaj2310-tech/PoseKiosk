"""Exports: the CSV files open and parse (also in Excel's encoding), ranges are respected, the KPI report is complete."""
from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from posekiosk.data import (
    AttemptRecord,
    DataStore,
    EventRecord,
    ParticipantRecord,
    SessionRecord,
    SurveyRecord,
    TraceRecord,
    export,
    reports,
    schema,
)
from posekiosk.data import store as store_module

from . import KST, RANGE, fill_reference_data

BOM = b"\xef\xbb\xbf"
NOON = datetime(2026, 11, 14, 12, 0, 0, tzinfo=KST)
CSV_FILES = {f"{table}.csv" for table in schema.TABLES} | {"trace_frames.csv", "columns.csv"}


@pytest.fixture(autouse=True)
def no_swallowed_exceptions(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Exports never raise by design, so a traceback in the log is the only sign of a bug: fail on it."""
    store_module._gate._seen.clear()
    yield
    crashes = [r for r in caplog.get_records("call") if r.exc_info and r.name.startswith("posekiosk.data")]
    assert not crashes, f"unexpected internal error: {crashes[0].getMessage()}"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[DataStore]:
    data = DataStore(tmp_path / "var", flush_interval_s=0.01, traces_enabled=True)
    yield data
    data.close(timeout=2.0)


@pytest.fixture
def reference(store: DataStore) -> DataStore:
    fill_reference_data(store)
    assert store.flush()
    return store


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read an exported file the way a spreadsheet program does: UTF-8 with a byte-order mark."""
    assert path.read_bytes().startswith(BOM), f"{path.name} must start with a UTF-8 byte-order mark"
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def header(path: Path) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


def exported(store: DataStore, *bounds: str, now: datetime = NOON) -> tuple[export.ExportResult, Path]:
    """Run an export that has to succeed; return the result and its folder."""
    result = export.export(store, *bounds, tz=KST, now=now)
    assert result.ok and result.errors == [] and result.directory is not None, result.errors
    assert result.report == result.directory / "kpi_report.md" and result.report.is_file()
    return result, result.directory


# ================================================================================================================= files
@pytest.mark.parametrize("database", ["missing", "empty"])
def test_export_without_data_still_writes_every_file(store: DataStore, database: str) -> None:
    if database == "empty":
        assert store.pragmas()
    result, folder = exported(store)
    assert folder == store.exports_dir / "20261114-120000" and folder.is_dir()
    assert set(result.files) == CSV_FILES
    assert {p.name for p in folder.iterdir()} == CSV_FILES | {"kpi_report.md", "manifest.json"}
    for table, spec in schema.TABLES.items():
        expected = [c for c in spec.column_names if c not in spec.blob_columns]
        assert header(folder / f"{table}.csv") == expected
        assert result.files[f"{table}.csv"] == (1 if (table, database) == ("meta", "empty") else 0)
    assert header(folder / "trace_frames.csv") == ["trace_id", "frame", "t_s"]
    report = (folder / "kpi_report.md").read_text(encoding="utf-8")
    assert report.count("INSUFFICIENT DATA") >= 5 and "No attempts were recorded" in report
    if database == "missing":
        assert not store.path.exists(), "exporting must not create a database"


def test_exported_files_open_and_parse(reference: DataStore) -> None:
    result, folder = exported(reference)  # no range: everything
    counts = {"meta": 1, "session": 5, "participant": 5, "attempt": 9, "rep": 0, "event": 7, "perf_sample": 11,
              "survey": 7, "calibration": 0, "health": 1, "measurement": 2, "trace": 0}
    for table, expected in counts.items():
        rows = read_csv(folder / f"{table}.csv")
        assert len(rows) == expected == result.files[f"{table}.csv"] == reference.count(table), table
        spec = schema.TABLES[table]
        for row in rows:
            assert list(row) == [c for c in spec.column_names if c not in spec.blob_columns]
            for name in spec.json_columns:
                if row[name]:
                    json.loads(row[name])  # JSON columns are valid JSON text

    sessions = read_csv(folder / "session.csv")
    assert json.loads(sessions[0]["details"]) == {"course": "목 스트레칭"}  # Korean text survives
    assert "목 스트레칭".encode("utf-8") in (folder / "session.csv").read_bytes()
    assert [s["mode"] for s in sessions] == ["course", "duel", "course", "game", "quiz"]
    assert sessions[0]["started_utc"] == "2026-11-10T01:00:00.000Z" and sessions[3]["ended_utc"] == ""
    assert float(sessions[0]["duration_s"]) == 300.0 and sessions[3]["duration_s"] == ""
    assert all(re.fullmatch(r"s[0-9a-f]{16}", s["id"]) for s in sessions)

    # the numbers in the report can be reproduced from the files
    samples = [r for r in read_csv(folder / "perf_sample.csv") if r["t_utc"] < "2026-11-11"]
    rates = [float(r["fps_pipeline"]) for r in samples]
    assert float(np.median(rates)) == 22.0 and float(np.percentile(rates, 1)) == pytest.approx(8.36)
    assert sum(float(r["interval_s"]) for r in samples if float(r["fps_pipeline"]) >= 15) / 55 == pytest.approx(35 / 55)
    ratings = [int(r["rating"]) for r in read_csv(folder / "survey.csv")]
    assert sorted(ratings) == [1, 1, 3, 4, 5, 5, 5]
    scores = {r["exercise_id"]: [] for r in read_csv(folder / "attempt.csv")}
    for row in read_csv(folder / "attempt.csv"):
        if row["score"]:
            scores[row["exercise_id"]].append(float(row["score"]))
    assert sorted(scores["neck_side_tilt"]) == [0.6, 0.75, 0.9]

    # no dangling references: every child row points at an exported parent
    session_ids = {s["id"] for s in sessions}
    participants = read_csv(folder / "participant.csv")
    attempts = read_csv(folder / "attempt.csv")
    assert {p["session_id"] for p in participants} <= session_ids and {a["session_id"] for a in attempts} <= session_ids
    assert {a["participant_id"] for a in attempts if a["participant_id"]} <= {p["id"] for p in participants}

    dictionary = read_csv(folder / "columns.csv")
    assert len(dictionary) == sum(len(t.columns) for t in schema.TABLES.values()) == result.files["columns.csv"]
    assert {(d["table"], d["column"]) for d in dictionary} >= {("session", "end_reason"), ("perf_sample", "latency_hist")}
    assert all(d["description"] for d in dictionary)

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"] == result.files and manifest["errors"] == [] and manifest["report"] == "kpi_report.md"
    assert manifest["schema_version"] == schema.SCHEMA_VERSION and manifest["database"] == "posekiosk.sqlite"
    assert manifest["range"] == {"start_utc": None, "end_utc": None, "utc_offset": "+09:00"}
    assert reference.count("session") == 5, "exporting changes nothing"


def test_export_of_a_date_range_contains_whole_sessions_only(reference: DataStore) -> None:
    result, folder = exported(reference, *RANGE)
    assert {name: rows for name, rows in result.files.items() if name not in ("columns.csv", "meta.csv")} == {
        "session.csv": 4, "participant.csv": 4, "attempt.csv": 8, "rep.csv": 0,
        "event.csv": 6,  # five session events and the one event without a session inside the two days
        "perf_sample.csv": 10, "survey.csv": 5, "calibration.csv": 0, "health.csv": 1,
        "measurement.csv": 0,  # both measurements were taken outside the two days
        "trace.csv": 0, "trace_frames.csv": 0,
    }
    assert [s["mode"] for s in read_csv(folder / "session.csv")] == ["course", "duel", "course", "game"]
    assert all(r["t_utc"].startswith("2026-11-10") for r in read_csv(folder / "perf_sample.csv"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["range"] == {"start_utc": "2026-11-09T15:00:00.000Z", "end_utc": "2026-11-11T15:00:00.000Z",
                                 "utc_offset": "+09:00"}

    one_day, second_folder = exported(reference, "2026-11-11", "2026-11-11")
    assert second_folder.name == "20261114-120000-2", "a second export in the same second gets its own folder"
    assert one_day.files["session.csv"] == 2 and one_day.files["attempt.csv"] == 2 and one_day.files["survey.csv"] == 1
    assert one_day.files["perf_sample.csv"] == 0
    assert sorted(p.name for p in reference.exports_dir.iterdir()) == ["20261114-120000", "20261114-120000-2"]


def test_traces_are_exported_as_numbers(store: DataStore) -> None:
    sid = store.save_session(SessionRecord(mode="course", started_utc="2026-11-10T01:00:00Z"))
    xy = np.array([[[10.0, 20.0], [30.5, 40.25]], [[11.0, 21.0], [np.nan, np.nan]], [[12.0, 22.0], [32.5, 42.25]]],
                  dtype=np.float32)
    conf = np.array([[1.0, 0.5], [0.8, 0.0], [0.6, 0.2]], dtype=np.float32)
    wide = store.add_trace(TraceRecord(session_id=sid, xy=xy, conf=conf, source_hz=5.0, landmarks=["nose", "pelvis"],
                                       image_size=(1920, 1080), t_utc="2026-11-10T01:00:10Z"))
    narrow = store.add_trace(TraceRecord(session_id=sid, xy=np.array([[[1.0, 2.0]]]), source_hz=5.0,
                                         t_utc="2026-11-10T01:00:20Z"))
    assert store.flush()
    result, folder = exported(store)
    assert result.files["trace.csv"] == 2 and result.files["trace_frames.csv"] == 4

    traces = read_csv(folder / "trace.csv")
    assert [t["id"] for t in traces] == [wide, narrow] and "xy" not in traces[0] and "conf" not in traces[0]
    assert (traces[0]["hz"], traces[0]["n_frames"], traces[0]["n_landmarks"]) == ("5.0", "3", "2")
    assert json.loads(traces[0]["landmarks"]) == ["nose", "pelvis"] and traces[0]["width_px"] == "1920"
    frames = read_csv(folder / "trace_frames.csv")
    assert list(frames[0]) == ["trace_id", "frame", "t_s", "x0", "y0", "c0", "x1", "y1", "c1"]
    assert frames[0] == {"trace_id": wide, "frame": "0", "t_s": "0.0", "x0": "10.0", "y0": "20.0", "c0": "1.0",
                         "x1": "30.5", "y1": "40.25", "c1": "0.502"}
    assert frames[1] == {"trace_id": wide, "frame": "1", "t_s": "0.2", "x0": "11.0", "y0": "21.0", "c0": "0.8",
                         "x1": "", "y1": "", "c1": "0.0"}
    assert frames[3] == {"trace_id": narrow, "frame": "0", "t_s": "0.0", "x0": "1.0", "y0": "2.0", "c0": "",
                         "x1": "", "y1": "", "c1": ""}
    assert b"\x00\x00" not in (folder / "trace_frames.csv").read_bytes()  # text, not packed arrays


def test_spreadsheet_formula_guard(store: DataStore) -> None:
    sid = store.save_session(SessionRecord(mode="course", started_utc="2026-11-10T01:00:00Z", app_version="=1+1"))
    store.save_attempt(AttemptRecord(session_id=sid, exercise_id="=HYPERLINK(\"http://x\")", exercise_hash="@sum",
                                     started_utc="2026-11-10T01:00:10Z", asymmetry=-0.25, score=0.5))
    store.save_attempt(AttemptRecord(session_id=sid, exercise_id="-minus", started_utc="2026-11-10T01:00:20Z"))
    assert store.flush()
    _, folder = exported(store)
    session = read_csv(folder / "session.csv")[0]
    first, second = read_csv(folder / "attempt.csv")
    assert session["app_version"] == "'=1+1"
    assert first["exercise_id"] == "'=HYPERLINK(\"http://x\")" and first["exercise_hash"] == "'@sum"
    assert second["exercise_id"] == "'-minus"
    assert first["asymmetry"] == "-0.25", "numbers are left alone"
    raw_text = (folder / "attempt.csv").read_text(encoding="utf-8-sig")
    assert "\n=" not in raw_text and ",=" not in raw_text and ",@" not in raw_text


# ============================================================================================================ KPI report
def test_kpi_report_is_a_self_contained_document(reference: DataStore, caplog: pytest.LogCaptureFixture) -> None:
    _, folder = exported(reference, *RANGE)
    text = (folder / "kpi_report.md").read_text(encoding="utf-8")
    assert not text.startswith("﻿") and text.endswith("\n")
    lines = text.splitlines()
    assert lines[0] == "# PoseKiosk - KPI report"
    assert "- Period: 2026-11-10 00:00 to 2026-11-12 00:00 (exclusive) (UTC+09:00)" in lines
    assert [line for line in lines if line.startswith("## ")] == [
        "## 1. KPI summary", "## 2. Throughput", "## 3. Response latency (frame arrival to presentation)",
        "## 4. Participation", "## 5. Exercise outcomes", "## 6. Satisfaction", "## 7. Reliability",
        "## 8. Values measured outside the kiosk", "## 9. How the numbers are computed"]

    # the five deck KPIs, each with measured value, target and verdict (the hand-computed figures of the data set)
    assert "| Throughput (실시간 처리 속도) | 18.0 FPS | ≥ 15 FPS | INSUFFICIENT DATA | 8 |" in lines
    assert "| Joint recognition accuracy (관절 인식 정확도) | 93.1 % | ≥ 90 % | PASS | 15 000 |" in lines
    assert "| Response latency (응답 지연) | 91.2 ms | ≤ 100 ms | INSUFFICIENT DATA | 4 |" in lines
    assert "| Simultaneous people (동시 인식 인원) | 2 | ≥ 2 | PASS | 4 |" in lines
    assert "| User satisfaction (참여자 만족도) | 4.40 / 5 | ≥ 4.5 / 5 | INSUFFICIENT DATA | 5 |" in lines
    assert "- Throughput floor: 1 % low 8.3 FPS against the 10 FPS floor." in lines

    # supporting tables
    assert "| All windows | 10 | 55 s | 22.0 | 8.4 | 19.6 | 63.6 % | 81.8 % |" in lines
    assert "| At least one person in view | 8 | 45 s | 18.0 | 8.3 | 17.3 | 55.6 % | 77.8 % |" in lines
    assert "| Two or more people | 3 | 15 s | 20.0 | 16.1 | 20.0 | 100.0 % | 100.0 % |" in lines
    assert "| All windows | 5 | 200 | 22.0 | 62.0 | 92.0 | 121.5 | histogram |" in lines
    assert "| At least one person in view | 4 | 100 | 42.0 | 91.2 | 121.0 | 121.5 | histogram |" in lines
    # the hand-over measure, the start-up frames left out and the windows of the earlier measure (review 2026-11-16:
    # reports.latency returned them, the export showed none)
    assert "| Hand-over (to the application, before drawing) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |" in lines
    assert "- Engine start-up frames left out of both (captured while the engine prepared its models): 0." in lines
    assert any(line.startswith("- 5 of the windows above were recorded before the frame swap was timed")
               for line in lines)
    assert any(line.startswith("- Steps of the wall clock not booked as interruptions") and line.endswith(": 0.")
               for line in lines)
    assert "| course | 2 | 2 | 1 | 50.0 % | 3 min 30 s |" in lines and "| game | 1 | 1 | 0 | 0.0 % | n/a |" in lines
    assert "| 2026-11-10 | 2 | 3 |" in lines and "| 2026-11-11 | 2 | 2 |" in lines
    assert "| neck_side_tilt | 4 | 3 | 66.7 % | 75.0 % | 75.0 % | 83.3 % | 0.200 | 50.0 % |" in lines
    assert "| side_bend | 4 | 4 | 50.0 % | 65.0 % | 60.0 % | 75.0 % | n/a | 50.0 % |" in lines
    assert "| All exercises | 8 | 7 | 57.1 % | 69.3 % | 70.0 % | 78.6 % | 0.200 | 50.0 % |" in lines
    assert "| neck_side_tilt | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 1 |" in lines
    assert "- Answers: 5; mean 4.40 / 5 (target 4.5 / 5); median 5.0." in lines
    assert "| Answers | 0 | 0 | 1 | 1 | 3 |" in lines
    assert "- Uptime: 100.00 % (50 s up of 50 s operating time; 10 heartbeats)." in lines
    assert any(line.startswith("| joint_accuracy | 0.9310 | 15 000 | PCK@0.2 reference-torso |") for line in lines)

    # it explains itself: what was measured, how, and what the verdicts mean
    for phrase in ("stores no images, no video and no names", "PERCENTILE.INC", "1 % low", "frame arrival",
                   "INSUFFICIENT DATA means", "at least 120 windows", "at least 10 answers", "20 s apart", "30 min"):
        assert phrase in text, phrase
    # Markdown tables are well formed: every row of a table has as many cells as its header
    width = 0
    for line in lines:
        if line.startswith("|"):
            cells = line.count("|") - line.count("\\|")
            width = width or cells
            assert cells == width, line
        else:
            width = 0

    path = reference.root / "exports" / "standalone.md"
    assert export.write_kpi_report(reference, path, *RANGE, tz=KST)
    assert path.read_text(encoding="utf-8").splitlines()[6:] == lines[6:]  # identical apart from the generation time
    assert export.write_kpi_report(reference, reference.root / "no" / "such" / "folder" / "x.md") is False
    assert "could not be written" in caplog.text
    caplog.clear()  # the traceback of the refused path is the expected one


def test_report_renders_from_partial_or_empty_dictionaries(store: DataStore) -> None:
    assert export.render_kpi_report({}).startswith("# PoseKiosk - KPI report")
    assert "all recorded data" in export.render_kpi_report({"range": {}})
    full = reports.full_report(store, "2026-11-10", None, tz=KST)
    text = export.render_kpi_report(json.loads(json.dumps(full)))  # as it comes back from a JSON round trip
    assert "- Period: 2026-11-10 00:00 to the last record (UTC+09:00)" in text and text.count("n/a") > 20
    del full["kpi"], full["reliability"], full["exercises"]
    assert "## 7. Reliability" in export.render_kpi_report(full)


# ============================================================================================================= robustness
def test_one_unwritable_file_does_not_cost_the_others(
    store: DataStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sid = store.save_session(SessionRecord(mode="course", started_utc="2026-11-10T01:00:00Z"))
    store.save_participant(ParticipantRecord(session_id=sid))
    store.add_survey(SurveyRecord(rating=4, session_id=sid))
    store.add_event(EventRecord(kind="player_joined", session_id=sid))
    assert store.flush()
    write_table = export._write_table

    def disk_full_for_surveys(conn: object, table: str, lo: object, hi: object, path: Path) -> int:
        if table == "survey":
            raise OSError("disk full")
        return write_table(conn, table, lo, hi, path)  # type: ignore[arg-type]

    monkeypatch.setattr(export, "_write_table", disk_full_for_surveys)
    result = export.export(store, tz=KST, now=NOON)
    assert not result.ok and result.errors == ["survey.csv: OSError: disk full"]
    folder = result.directory
    assert folder is not None and result.report is not None and "survey.csv" not in result.files
    assert result.files["session.csv"] == 1 and result.files["participant.csv"] == 1 and result.files["event.csv"] == 1
    assert len(read_csv(folder / "event.csv")) == 1
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["errors"] == ["survey.csv: OSError: disk full"]
    assert "could not export survey.csv" in caplog.text
    caplog.clear()  # the traceback of the simulated failure is the expected one


def test_export_never_raises_when_the_folder_cannot_be_created(store: DataStore, caplog: pytest.LogCaptureFixture) -> None:
    store.save_session(SessionRecord(mode="course"))
    assert store.flush()
    store.exports_dir.write_text("a file where the folder should be")
    result = export.export(store, tz=KST, now=NOON)
    assert not result.ok and result.directory is None and result.report is None and result.files == {}
    assert len(result.errors) == 1 and "export folder" in result.errors[0]
    assert "export could not start" in caplog.text
    caplog.clear()  # the traceback of the refused folder is the expected one
