"""Reports: every figure against hand-computed values on a small synthetic data set; empty and partial data."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from posekiosk.data import (
    AttemptRecord,
    DataStore,
    EventRecord,
    HealthRecord,
    MeasurementRecord,
    ParticipantRecord,
    PerfSample,
    SessionRecord,
    SurveyRecord,
    reports,
    schema,
)
from posekiosk.data import store as store_module

from . import EXPECTED, KST, RANGE, assert_matches, fill_reference_data

KPIS = ["throughput_fps", "joint_accuracy", "latency_ms", "simultaneous_people", "satisfaction"]
NO_FPS = {"samples": 0, "duration_s": 0.0, "fps_median": None, "fps_low_1pct": None, "fps_mean": None,
          "fps_min": None, "fps_max": None, "share_ge_15": None, "share_ge_10": None}
NO_LATENCY = {"samples": 0, "frames": None, "median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None,
              "method": None}


@pytest.fixture(autouse=True)
def no_swallowed_exceptions(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Reports never raise by design, so a traceback in the log is the only sign of a bug: fail on it."""
    store_module._gate._seen.clear()
    yield
    crashes = [r for r in caplog.get_records("call") if r.exc_info and r.name.startswith("posekiosk.data")]
    assert not crashes, f"unexpected internal error: {crashes[0].getMessage()}"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[DataStore]:
    data = DataStore(tmp_path / "var", flush_interval_s=0.01)
    yield data
    data.close(timeout=2.0)


@pytest.fixture
def reference(store: DataStore) -> DataStore:
    fill_reference_data(store)
    assert store.flush()
    return store


def at(seconds: float) -> str:
    """A timestamp ``seconds`` after 2026-11-12 00:00 UTC."""
    return schema.utc_iso(datetime(2026, 11, 12, tzinfo=timezone.utc) + timedelta(seconds=seconds))


# ============================================================================================================ statistics
def test_percentile_is_linear_interpolation_between_order_statistics() -> None:
    assert reports.percentile([], 50) is None
    assert reports.percentile([7.0], 1) == 7.0
    assert reports.percentile([1, 2, 3, 4], 50) == 2.5
    assert reports.percentile([3, 1, 2], 0) == 1.0 and reports.percentile([3, 1, 2], 100) == 3.0
    assert reports.percentile([3, 1, 2], 250) == 3.0 and reports.percentile([3, 1, 2], -5) == 1.0
    assert reports.percentile([8, 12, 14, 16, 20, 24, 26, 28, 30, 30], 1) == pytest.approx(8.36)
    values = [((i * 37) % 101) / 3.0 for i in range(57)]
    for q in (1, 5, 25, 50, 75, 95, 99):  # the same answer as NumPy and as Excel's PERCENTILE.INC
        assert reports.percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


# ============================================================================================================ empty data
@pytest.mark.parametrize("database", ["missing", "empty"])
def test_every_report_works_without_data(store: DataStore, database: str) -> None:
    if database == "empty":
        assert store.pragmas()["user_version"] == schema.SCHEMA_VERSION  # creates the file with its tables, no rows
    assert_matches(reports.throughput(store), {
        **NO_FPS, "with_people": NO_FPS, "with_two_or_more": NO_FPS, "fps_camera_median": None,
        "processed_share": None, "fps_present_median": None, "people_max": None, "target_fps": 15.0, "floor_fps": 10.0,
    })
    assert_matches(reports.latency(store), {
        **NO_LATENCY, "with_people": NO_LATENCY, "target_ms": 100.0,
        "processing": {"samples": 0, "median_ms": None, "p95_ms": None, "stages_ms": {}},
    })
    assert reports.participation(store) == {
        "sessions": 0, "participants": 0, "completed": 0, "completion_rate": None, "mean_duration_s": None,
        "median_duration_s": None, "total_duration_s": 0.0, "max_participants": None, "sessions_with_two_or_more": 0,
        "days_active": 0, "sessions_per_active_day": None, "by_mode": {}, "by_day": [], "by_language": {},
        "by_end_reason": {},
    }
    outcomes = reports.exercise_outcomes(store)
    assert outcomes["attempts"] == 0 and outcomes["exercises"] == []
    assert_matches(outcomes["overall"], {
        "attempts": 0, "graded": 0, "passed": 0, "pass_rate": None, "mean_reach": None, "cannot_see": 0,
        "cannot_see_rate": None, "outcomes": {},
        "score": {"n": 0, "mean": None, "median": None, "stdev": None, "min": None, "p25": None, "p75": None,
                  "max": None, "histogram": [0] * 10},
    })
    assert reports.satisfaction(store) == {
        "count": 0, "mean": None, "median": None, "stdev": None, "ci95": None,
        "distribution": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}, "share_4_or_5": None, "target": 4.5, "meets_target": None,
    }
    assert_matches(reports.reliability(store), {
        "heartbeats": 0, "first_utc": None, "last_utc": None, "operating_s": 0.0, "up_s": 0.0, "down_s": 0.0,
        "uptime": None, "longest_run_s": 0.0, "runs": 0, "outages": 0, "planned_stops": 0, "power_offs": 0,
        "starts": 0, "stops": 0, "crashes": 0, "restarts": 0, "camera_faults": 0, "degraded": 0,
        "data_recoveries": 0, "by_component": {},
    })
    assert reports.measurements(store) == {}

    kpi = reports.kpi_summary(store)
    assert list(kpi) == KPIS
    for entry in kpi.values():
        assert entry["status"] == reports.INSUFFICIENT and entry["measured"] is None and entry["n"] == 0
        assert entry["label"] and entry["label_ko"] and entry["basis"] and entry["comparison"] in (">=", "<=")
    assert [entry["target"] for entry in kpi.values()] == [15.0, 0.9, 100.0, 2.0, 4.5]

    full = reports.full_report(store, *RANGE, tz=KST)
    assert set(full) == {"range", "generated_utc", "schema_version", "criteria", "kpi", "throughput", "latency",
                         "participation", "exercises", "satisfaction", "reliability", "measurements"}
    assert full["range"] == {"start_utc": "2026-11-09T15:00:00.000Z", "end_utc": "2026-11-11T15:00:00.000Z",
                             "utc_offset": "+09:00"}
    assert json.loads(json.dumps(full))["kpi"]["satisfaction"]["status"] == "insufficient-data"
    if database == "missing":
        assert not store.root.exists(), "reporting must not create a database"


# ====================================================================================================== reference data
def test_throughput(reference: DataStore) -> None:
    fps = reports.throughput(reference, *RANGE, tz=KST)
    assert_matches(fps, EXPECTED["fps_all"])
    assert_matches(fps["with_people"], EXPECTED["fps_people"])
    assert_matches(fps["with_two_or_more"], EXPECTED["fps_two"])
    assert_matches(fps, {"fps_camera_median": 30.0, "processed_share": EXPECTED["processed_share"],
                         "fps_present_median": None, "people_max": 2, "target_fps": 15.0, "floor_fps": 10.0})


def test_latency_over_all_presented_frames(reference: DataStore) -> None:
    lat = reports.latency(reference, *RANGE, tz=KST)
    assert_matches(lat, EXPECTED["latency_all"])
    assert_matches(lat["with_people"], EXPECTED["latency_people"])
    assert_matches(lat["processing"], EXPECTED["processing"])
    assert lat["target_ms"] == 100.0


def test_participation(reference: DataStore) -> None:
    assert reports.participation(reference, *RANGE, tz=KST) == EXPECTED["participation"]
    # the same UTC instants fall on different calendar days elsewhere: in UTC all four sessions start on 10/11 Nov,
    # but S3 (15:30 UTC) stays on the 10th
    utc = reports.participation(reference, "2026-11-10", "2026-11-11", tz=timezone.utc)
    assert utc["by_day"] == [{"date": "2026-11-10", "sessions": 3, "participants": 4},
                             {"date": "2026-11-11", "sessions": 1, "participants": 1}]


def test_exercise_outcomes(reference: DataStore) -> None:
    outcomes = reports.exercise_outcomes(reference, *RANGE, tz=KST)
    assert outcomes["attempts"] == 8
    assert [block["exercise_id"] for block in outcomes["exercises"]] == ["neck_side_tilt", "side_bend"]
    neck, bend = outcomes["exercises"]
    assert_matches(neck, EXPECTED["neck_side_tilt"])
    assert_matches(bend, EXPECTED["side_bend"])
    overall, expected = outcomes["overall"], EXPECTED["overall"]
    assert "exercise_id" not in overall
    assert_matches(overall, {key: expected[key] for key in ("attempts", "graded", "passed", "pass_rate", "cannot_see",
                                                            "cannot_see_rate")})
    assert overall["score"]["mean"] == pytest.approx(expected["score_mean"])
    assert overall["score"]["median"] == pytest.approx(expected["score_median"])
    assert overall["score"]["histogram"] == [0, 0, 0, 0, 1, 1, 1, 2, 0, 2] and sum(overall["score"]["histogram"]) == 7
    assert overall["outcomes"] == {"abandoned": 1, "completed": 7}


def test_satisfaction(reference: DataStore) -> None:
    survey = reports.satisfaction(reference, *RANGE, tz=KST)
    assert_matches(survey, EXPECTED["satisfaction"])
    assert reports.satisfaction(reference, *RANGE, tz=KST, target=4.0)["meets_target"] is True


def test_reliability_of_an_uneventful_run(reference: DataStore) -> None:
    rel = reports.reliability(reference, *RANGE, tz=KST)
    assert_matches(rel, EXPECTED["reliability"])
    assert rel["first_utc"] == "2026-11-10T01:00:05.000Z" and rel["last_utc"] == "2026-11-10T01:00:55.000Z"
    assert rel["by_component"] == {"app": {"start": 1}}


def test_kpi_summary(reference: DataStore) -> None:
    kpi = reports.kpi_summary(reference, *RANGE, tz=KST)
    assert list(kpi) == KPIS
    assert_matches({key: entry["measured"] for key, entry in kpi.items()}, {
        "throughput_fps": 18.0, "joint_accuracy": 0.931, "latency_ms": 91.25, "simultaneous_people": 2.0,
        "satisfaction": 4.4,
    })
    assert {key: (entry["target"], entry["comparison"], entry["unit"]) for key, entry in kpi.items()} == {
        "throughput_fps": (15.0, ">=", "FPS"), "joint_accuracy": (0.9, ">=", "fraction"),
        "latency_ms": (100.0, "<=", "ms"), "simultaneous_people": (2.0, ">=", "people"),
        "satisfaction": (4.5, ">=", "/ 5"),
    }
    assert {key: entry["n"] for key, entry in kpi.items()} == {
        "throughput_fps": 8, "joint_accuracy": 15000, "latency_ms": 4, "simultaneous_people": 4, "satisfaction": 5}
    # 8 windows and 5 answers are too little to judge by the default thresholds (120 windows, 10 answers)
    assert {key: entry["status"] for key, entry in kpi.items()} == {
        "throughput_fps": "insufficient-data", "joint_accuracy": "pass", "latency_ms": "insufficient-data",
        "simultaneous_people": "pass", "satisfaction": "insufficient-data"}

    judged = reports.kpi_summary(reference, *RANGE, tz=KST, min_perf_samples=4, min_survey_responses=5)
    assert {key: entry["status"] for key, entry in judged.items()} == {
        "throughput_fps": "fail",  # the median of 18 FPS clears 15, but the 1 % low of 8.28 is under the 10 FPS floor
        "joint_accuracy": "pass",  # 93.1 % >= 90 %
        "latency_ms": "pass",  # p95 of 91.25 ms <= 100 ms
        "simultaneous_people": "pass",  # the duel session had two participants
        "satisfaction": "fail",  # 4.4 < 4.5
    }
    detail = judged["throughput_fps"]["detail"]
    assert detail["scope"] == "with_people" and detail["fps_low_1pct"] == pytest.approx(8.28) and detail["floor_fps"] == 10.0
    assert detail["with_two_or_more"]["fps_median"] == 20.0
    assert judged["latency_ms"]["detail"]["method"] == "histogram" and judged["latency_ms"]["detail"]["frames"] == 100
    assert judged["joint_accuracy"]["detail"]["method"] == "PCK@0.2 reference-torso"
    assert judged["simultaneous_people"]["detail"] == {
        "sessions_with_two_or_more": 1, "duel_sessions": 1, "fps_median_with_two_or_more": 20.0,
        "samples_with_two_or_more": 3}
    assert judged["satisfaction"]["detail"]["distribution"] == {1: 0, 2: 0, 3: 1, 4: 1, 5: 3}

    moved = reports.kpi_summary(reference, *RANGE, tz=KST, min_perf_samples=4, min_survey_responses=5, targets={
        "throughput_floor_fps": 8.0, "joint_accuracy": 0.95, "latency_ms": 90.0, "simultaneous_people": 3,
        "satisfaction": 4.4, "not_a_kpi": 1.0})
    assert {key: entry["status"] for key, entry in moved.items()} == {
        "throughput_fps": "pass", "joint_accuracy": "fail", "latency_ms": "fail", "simultaneous_people": "fail",
        "satisfaction": "pass"}
    assert moved["satisfaction"]["target"] == 4.4 and moved["throughput_fps"]["detail"]["floor_fps"] == 8.0

    full = reports.full_report(reference, *RANGE, tz=KST, min_perf_samples=4, min_survey_responses=5)
    assert full["kpi"] == judged and full["criteria"]["min_perf_samples"] == 4
    assert full["participation"] == EXPECTED["participation"] and full["measurements"]["joint_accuracy"]["value"] == 0.931
    assert json.loads(json.dumps(full, ensure_ascii=False))["kpi"]["throughput_fps"]["label_ko"] == "실시간 처리 속도"


def test_date_ranges(reference: DataStore) -> None:
    # no range: the rows of 20 Nov count too
    assert reports.throughput(reference)["samples"] == 11 and reports.throughput(reference)["fps_min"] == 1.0
    assert reports.participation(reference, tz=KST)["sessions"] == 5
    everyone = reports.satisfaction(reference)
    assert everyone["count"] == 7 and everyone["mean"] == pytest.approx(24 / 7)
    assert reports.exercise_outcomes(reference)["attempts"] == 9
    # the newest measurement known at the end of the range is used: 0.931 until 25 Nov, 0.95 afterwards
    assert reports.measurements(reference)["joint_accuracy"]["value"] == 0.95
    assert reports.measurements(reference, "2026-11-24", tz=KST)["joint_accuracy"]["value"] == 0.931
    assert reports.measurements(reference, "2026-11-08", tz=KST) == {}
    assert reports.kpi_summary(reference, "2026-11-01", "2026-11-08", tz=KST)["joint_accuracy"]["status"] == "insufficient-data"

    # 11 Nov (Korean time) alone: sessions S3 and S4 with what belongs to them
    day = ("2026-11-11", "2026-11-11")
    assert reports.participation(reference, *day, tz=KST)["by_day"] == [{"date": "2026-11-11", "sessions": 2, "participants": 2}]
    outcomes = reports.exercise_outcomes(reference, *day, tz=KST)
    assert [(b["exercise_id"], b["attempts"], b["graded"]) for b in outcomes["exercises"]] == [
        ("neck_side_tilt", 1, 0), ("side_bend", 1, 1)]
    assert reports.satisfaction(reference, *day, tz=KST)["distribution"] == {1: 0, 2: 0, 3: 1, 4: 0, 5: 0}
    assert reports.throughput(reference, *day, tz=KST)["samples"] == 0
    assert reports.reliability(reference, *day, tz=KST)["heartbeats"] == 0

    # instants: 10:00:00 to 10:00:30 Korean time, end exclusive -> the windows at :05 :10 :15 :20 :25
    start, end = datetime(2026, 11, 10, 10, 0, 0, tzinfo=KST), datetime(2026, 11, 10, 10, 0, 30, tzinfo=KST)
    fps = reports.throughput(reference, start, end)
    assert fps["samples"] == 5 and fps["fps_median"] == 28.0 and fps["duration_s"] == 25.0
    assert reports.reliability(reference, start, end)["up_s"] == 20.0


def test_readonly_copy_gives_the_same_numbers(reference: DataStore) -> None:
    assert reference.close()
    before = reference.path.read_bytes()
    viewer = DataStore(reference.root, readonly=True)
    assert reports.full_report(viewer, *RANGE, tz=KST)["kpi"] == reports.kpi_summary(reference, *RANGE, tz=KST)
    assert reports.exercise_outcomes(viewer, *RANGE, tz=KST) == reports.exercise_outcomes(reference, *RANGE, tz=KST)
    assert reference.path.read_bytes() == before


# ================================================================================================= latency by windows
def test_latency_from_window_figures_when_histograms_are_missing(store: DataStore) -> None:
    for index, (p50, p95) in enumerate([(40.0, 70.0), (50.0, 80.0), (60.0, 120.0)]):
        store.add_perf_sample(PerfSample(t_utc=at(5 * index), interval_s=5, fps_pipeline=25.0, people=1,
                                         latency_ms_p50=p50, latency_ms_p95=p95, latency_ms_max=p95 + 10,
                                         latency_n=100, ms_p95_total=30.0))
    store.add_perf_sample(PerfSample(t_utc=at(15), interval_s=5, fps_pipeline=25.0, people=1))  # no presentation timing
    assert store.flush()
    # median of the window medians 40 50 60; 95th percentile of the window p95s 70 80 120:
    # position 2 * 0.95 = 1.9 -> 80 + 0.9 * 40 = 116
    expected = {"samples": 3, "frames": 300, "median_ms": 50.0, "p95_ms": 116.0, "p99_ms": None, "max_ms": 130.0,
                "method": "windows"}
    lat = reports.latency(store)
    assert_matches(lat, expected)
    assert_matches(lat["with_people"], expected)
    kpi = reports.kpi_summary(store, min_perf_samples=3)["latency_ms"]
    assert (kpi["measured"], kpi["status"], kpi["n"]) == (116.0, "fail", 3) and "errs high" in kpi["basis"]

    # one window with a histogram does not make the estimate exact: its own percentiles join the window figures.
    # 100 frames in the 50-52 ms bin: median (25 + 50/100) * 2 = 51, p95 (25 + 95/100) * 2 = 51.9
    store.add_perf_sample(PerfSample(t_utc=at(20), interval_s=5, fps_pipeline=25.0, people=0,
                                     latency_hist={"bin_ms": 2.0, "counts": {"25": 100}}))
    assert store.flush()
    lat = reports.latency(store)
    # medians 40 50 51 60 -> 50.5; p95s 51.9 70 80 120: position 3 * 0.95 = 2.85 -> 80 + 0.85 * 40 = 114
    assert_matches(lat, {"samples": 4, "frames": 400, "median_ms": 50.5, "p95_ms": 114.0, "method": "windows"})
    assert_matches(lat["with_people"], expected)


# ============================================================================================================ reliability
def test_reliability_timeline(store: DataStore) -> None:
    beats: list[tuple[int, dict[str, Any]]] = [
        (0, {}), (5, {}), (10, {}), (15, {}),  # 15 s up
        (75, {}), (80, {}), (85, {}),  # a 60 s hole (crash at 20 s, restart at 70 s), then 10 s up
        (90, {"camera_ok": False}), (95, {"camera_ok": False}),  # camera lost at 86 s: 10 s down
        (100, {}), (105, {}), (110, {}),  # camera back at 99 s: 15 s up
        *[(t, {}) for t in range(1000, 1041, 5)],  # stopped at 112 s, started again: 40 s up
        (5040, {}), (5045, {}),  # 4000 s without a stop: switched off; then 5 s up
        (5050, {"fps_pipeline": 0.0}),  # frames stopped: 5 s down
    ]
    for second, options in beats:
        store.add_perf_sample(PerfSample(t_utc=at(second), interval_s=5, fps_pipeline=options.get("fps_pipeline", 25.0),
                                         camera_ok=options.get("camera_ok")))
    for second, component, kind in [(0, "app", "start"), (20, "engine", "crash"), (70, "engine", "restart"),
                                    (86, "camera", "camera_lost"), (99, "camera", "camera_restored"),
                                    (112, "app", "stop"), (999, "app", "start"), (1001, "data", "degraded")]:
        store.add_health(HealthRecord(component, kind, t_utc=at(second)))
    for second in (86, 87):  # the engine reported the loss twice
        store.add_event(EventRecord(kind="camera_lost", t_utc=at(second)))
    assert store.flush()

    rel = reports.reliability(store)
    assert_matches(rel, {
        "heartbeats": 24, "first_utc": at(0), "last_utc": at(5050),
        "up_s": 85.0,  # 15 + 10 + 15 + 40 + 5
        "down_s": 75.0,  # 60 + 10 + 5
        "operating_s": 160.0, "uptime": 85 / 160, "longest_run_s": 40.0, "runs": 5, "outages": 3,
        "planned_stops": 1, "power_offs": 1, "starts": 2, "stops": 1, "crashes": 1, "restarts": 1,
        "camera_faults": 2, "degraded": 1, "data_recoveries": 1, "max_gap_s": 20.0, "off_gap_s": 1800.0,
        "by_component": {"app": {"start": 2, "stop": 1}, "camera": {"camera_lost": 1, "camera_restored": 1},
                         "data": {"degraded": 1}, "engine": {"crash": 1, "restart": 1}},
    })

    # other thresholds: 100 s still counts as connected, and only 5000 s as switched off.
    # The 60 s hole stays down (a crash was logged in it); the 4000 s hole is now an outage.
    loose = reports.reliability(store, max_gap_s=100.0, off_gap_s=5000.0)
    assert_matches(loose, {"up_s": 85.0, "down_s": 4075.0, "uptime": 85 / 4160, "outages": 4, "planned_stops": 1,
                           "power_offs": 0, "longest_run_s": 40.0})

    # a range: only the fourth run
    run = reports.reliability(store, datetime(2026, 11, 12, 0, 16, 40, tzinfo=timezone.utc),
                              datetime(2026, 11, 12, 0, 17, 21, tzinfo=timezone.utc))
    assert_matches(run, {"heartbeats": 9, "up_s": 40.0, "down_s": 0.0, "uptime": 1.0, "runs": 1, "starts": 0,
                         "degraded": 1, "camera_faults": 0})


def test_a_wall_clock_step_is_not_an_interruption(store: DataStore) -> None:
    """Stability run 2026-11-15, defect 8: a Windows time sync stepped the clock +28.7 s; the heartbeats 5 s apart on
    the monotonic clock looked 33.7 s apart on the wall clock and were booked as an outage. Gaps are now measured on
    the monotonic clock (perf_sample.t_mono) when it agrees with the wall clock to within CLOCK_STEP_MAX_S."""
    mono0 = 50_000.0  # seconds since Windows started
    for k in range(12):  # 60 s of heartbeats every 5 s; the wall clock jumps +28.7 s after the 6th
        wall = 5.0 * k + (28.7 if k >= 6 else 0.0)
        store.add_perf_sample(PerfSample(t_utc=at(wall), t_mono=mono0 + 5.0 * k, interval_s=5, fps_pipeline=30.0))
    # a backward step of 12 s later (rows out of wall order are measured on the monotonic clock too)
    for k in range(12, 16):
        wall = 5.0 * k + 28.7 - 12.0
        store.add_perf_sample(PerfSample(t_utc=at(wall), t_mono=mono0 + 5.0 * k, interval_s=5, fps_pipeline=30.0))
    assert store.flush()
    rel = reports.reliability(store)
    assert_matches(rel, {"heartbeats": 16, "outages": 0, "down_s": 0.0, "uptime": 1.0, "runs": 1, "clock_steps": 1})
    assert rel["up_s"] == pytest.approx(75.0, abs=0.01)  # 15 intervals of 5 s, whatever the wall clock did


def test_a_real_gap_and_a_restart_of_windows_are_still_interruptions(store: DataStore) -> None:
    """The monotonic clock does not hide real outages: a 60 s hole on both clocks is down; after a restart of Windows
    (the monotonic clock started over) the wall clock decides; rows without a stamp (schema 2) use the wall clock."""
    beats = [(0, 1000.0), (5, 1005.0), (10, 1010.0),  # 10 s up
             (70, 1070.0), (75, 1075.0),  # a 60 s hole on both clocks (the app hung): down; then 5 s up
             (130, 20.0), (135, 25.0),  # Windows restarted (monotonic small again), 55 s later: down; then 5 s up
             (140, None), (145, None)]  # rows of an older build: wall clock, 10 s up
    for wall, mono in beats:
        store.add_perf_sample(PerfSample(t_utc=at(wall), t_mono=mono, interval_s=5, fps_pipeline=30.0))
    assert store.flush()
    rel = reports.reliability(store)
    assert_matches(rel, {"heartbeats": 9, "up_s": 30.0, "down_s": 115.0, "outages": 2, "clock_steps": 0})


def test_a_quick_restart_of_windows_after_a_short_boot_is_measured_on_the_wall_clock(store: DataStore) -> None:
    """Review of 2026-11-16: the first boot ran 100 s, Windows restarted and the app wrote again at 200 s of the new
    boot, 265 s later on the wall clock. The monotonic clock had not gone back (200 >= 100) and the clocks differed by
    less than CLOCK_STEP_MAX_S, so the gap was measured as 100 s and counted as a clock step. The new boot started
    (wall less monotonic: 165 s) after the last heartbeat of the old one (100 s): the wall clock decides."""
    for wall, mono in ((90, 90.0), (95, 95.0), (100, 100.0),  # boot 1 started at wall 0
                       (365, 200.0), (370, 205.0)):  # boot 2 started at wall 165
        store.add_perf_sample(PerfSample(t_utc=at(wall), t_mono=mono, interval_s=5, fps_pipeline=30.0))
    assert store.flush()
    rel = reports.reliability(store)
    assert_matches(rel, {"heartbeats": 5, "up_s": 15.0, "down_s": 265.0, "outages": 1, "clock_steps": 0})


def test_latency_windows_of_the_earlier_measure_are_counted(store: DataStore) -> None:
    """Review of 2026-11-16: rows written before schema 3 hold the hand-over figure under latency_*; a range across
    the upgrade pools it with the frame-swap figure. The report says how many windows hold the earlier measure."""
    store.add_perf_sample(PerfSample(t_utc=at(0), interval_s=5, latency_ms_p50=14.0, latency_ms_p95=20.0,
                                     latency_n=150))  # schema 2: no monotonic stamp, no hand-over figures
    store.add_perf_sample(PerfSample(t_utc=at(5), t_mono=100.0, interval_s=5, latency_ms_p50=20.0,
                                     latency_ms_p95=27.0, latency_n=150, handover_ms_p50=14.0, handover_ms_p95=20.0,
                                     latency_excluded=1))
    store.add_perf_sample(PerfSample(t_utc=at(10), t_mono=105.0, interval_s=5))  # no presentation timing at all
    assert store.flush()
    lat = reports.latency(store)
    assert lat["samples"] == 2 and lat["handover_windows"] == 1 and lat["excluded_frames"] == 1
    assert lat["handover"]["samples"] == 1


def test_a_live_heartbeat_gets_its_monotonic_stamp(store: DataStore) -> None:
    import time as _time

    before = _time.monotonic()
    store.add_perf_sample(PerfSample(fps_pipeline=30.0))  # the application's own rows: stamped when stored
    store.add_perf_sample(PerfSample(t_utc=at(0), fps_pipeline=30.0))  # an explicit wall time: no stamp
    assert store.flush()
    live, explicit = sorted(store.rows("perf_sample"), key=lambda r: r["t_utc"] == at(0))
    assert before <= live["t_mono"] <= _time.monotonic() and explicit["t_mono"] is None


# ========================================================================================================== partial data
def test_partial_data(store: DataStore) -> None:
    # performance windows without window length, people count or presentation timing
    for index, fps in enumerate([20.0, 10.0, 30.0]):
        store.add_perf_sample(PerfSample(t_utc=at(5 * index), fps_pipeline=fps, ms_p95_total=40.0 + index))
    store.add_perf_sample(PerfSample(t_utc=at(15), fps_camera=30.0))  # a heartbeat without a processing rate
    # a session nobody finished, an attempt without a result, an attempt on a session without participants
    sid = store.save_session(SessionRecord(mode="course", started_utc=at(0)))
    store.save_attempt(AttemptRecord(session_id=sid, exercise_id="side_bend", started_utc=at(1)))
    assert store.flush()

    fps = reports.throughput(store)
    # 20 10 30 with the default 5 s windows: median 20; 1 % low 10 + 0.02 * 10 = 10.2; 10 of 15 s at >= 15 FPS
    assert_matches(fps, {"samples": 3, "duration_s": 15.0, "fps_median": 20.0, "fps_low_1pct": 10.2, "fps_mean": 20.0,
                         "share_ge_15": 10 / 15, "share_ge_10": 1.0, "people_max": None, "fps_camera_median": None,
                         "processed_share": None, "with_people": NO_FPS})
    kpi = reports.kpi_summary(store, min_perf_samples=3)
    assert kpi["throughput_fps"]["status"] == "pass" and kpi["throughput_fps"]["detail"]["scope"] == "all"
    assert kpi["latency_ms"]["status"] == "insufficient-data" and kpi["latency_ms"]["measured"] is None
    assert "not recorded" in kpi["latency_ms"]["basis"] and "41.9 ms" in kpi["latency_ms"]["basis"]  # 41 + 0.9 * 1
    # one session with neither participant rows nor a count: nothing on record about how many people took part
    assert kpi["simultaneous_people"]["status"] == "insufficient-data" and kpi["simultaneous_people"]["measured"] == 0.0
    assert kpi["satisfaction"]["status"] == "insufficient-data" and kpi["joint_accuracy"]["status"] == "insufficient-data"

    assert reports.reliability(store)["heartbeats"] == 4 and reports.reliability(store)["up_s"] == 15.0
    people = reports.participation(store)
    assert_matches(people, {"sessions": 1, "participants": 0, "completed": 0, "completion_rate": 0.0,
                            "mean_duration_s": None, "by_end_reason": {"unknown": 1}})
    (block,) = reports.exercise_outcomes(store)["exercises"]
    assert_matches(block, {"attempts": 1, "graded": 0, "pass_rate": None, "cannot_see_rate": 0.0, "mean_reach": None,
                           "outcomes": {"unknown": 1}})

    # window lengths known for some rows only: the others get the median of the known ones (here 5 s)
    store.add_perf_sample(PerfSample(t_utc=at(20), fps_pipeline=40.0, interval_s=4.0))
    store.add_perf_sample(PerfSample(t_utc=at(25), fps_pipeline=40.0, interval_s=6.0))
    assert store.flush()
    assert reports.throughput(store)["duration_s"] == pytest.approx(3 * 5.0 + 4.0 + 6.0)


def test_simultaneous_people_verdicts(store: DataStore) -> None:
    solo = store.save_session(SessionRecord(mode="course", started_utc=at(0), participant_count=1))
    assert store.flush()
    entry = reports.kpi_summary(store)["simultaneous_people"]
    assert (entry["measured"], entry["status"]) == (1.0, "insufficient-data") and "no duel session" in entry["basis"]

    duel = store.save_session(SessionRecord(mode="duel", started_utc=at(100)))
    store.save_participant(ParticipantRecord(session_id=duel, slot=0))
    assert store.flush()
    entry = reports.kpi_summary(store)["simultaneous_people"]
    assert (entry["measured"], entry["status"], entry["n"]) == (1.0, "fail", 2)  # a duel with a single player on record

    store.save_participant(ParticipantRecord(session_id=duel, slot=1))
    assert store.flush()
    entry = reports.kpi_summary(store)["simultaneous_people"]
    assert (entry["measured"], entry["status"]) == (2.0, "pass") and solo != duel


def test_joint_accuracy_comes_from_recorded_measurements(store: DataStore) -> None:
    assert reports.kpi_summary(store)["joint_accuracy"]["status"] == "insufficient-data"
    store.add_measurement(MeasurementRecord(key="joint_accuracy", value=88.0, n=900, method="PCK@0.2", t_utc=at(0)))
    assert store.flush()
    entry = reports.kpi_summary(store)["joint_accuracy"]  # recorded as a percentage: read as 0.88
    assert (entry["measured"], entry["status"], entry["n"]) == (0.88, "fail", 900) and "PCK@0.2" in entry["basis"]
    store.add_measurement(MeasurementRecord(key="joint_accuracy", value=0.90, t_utc=at(10)))
    store.add_measurement(MeasurementRecord(key="latency_glass_to_glass_ms", value=142.0, n=100, t_utc=at(20)))
    assert store.flush()
    entry = reports.kpi_summary(store)["joint_accuracy"]
    assert (entry["measured"], entry["status"], entry["n"]) == (0.9, "pass", 0)
    assert list(reports.measurements(store)) == ["joint_accuracy", "latency_glass_to_glass_ms"]
    store.add_measurement(MeasurementRecord(key="joint_accuracy", value=250.0, t_utc=at(30)))  # not an accuracy
    assert store.flush()
    assert reports.kpi_summary(store)["joint_accuracy"]["status"] == "insufficient-data"


def test_satisfaction_needs_enough_answers(store: DataStore) -> None:
    for index, rating in enumerate([5, 5, 5, 5, 4, 5, 4, 5, 5]):
        store.add_survey(SurveyRecord(rating=rating, t_utc=at(index)))
    assert store.flush()
    entry = reports.kpi_summary(store)["satisfaction"]  # 43 / 9 = 4.78 from nine answers: one short of ten
    assert entry["measured"] == pytest.approx(43 / 9) and entry["status"] == "insufficient-data" and entry["n"] == 9
    store.add_survey(SurveyRecord(rating=2, t_utc=at(60)))
    assert store.flush()
    entry = reports.kpi_summary(store)["satisfaction"]  # 45 / 10 = 4.5: exactly on target
    assert (entry["measured"], entry["status"], entry["n"]) == (4.5, "pass", 10)
    assert reports.satisfaction(store)["ci95"][0] < 4.5 < reports.satisfaction(store)["ci95"][1]


# ============================================================================================================= robustness
def test_reports_survive_unreadable_cells_and_a_failing_store(
    reference: DataStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    conn = sqlite3.connect(reference.path)
    conn.execute("UPDATE perf_sample SET latency_hist = 'garbage', stage_ms = '[1, 2' WHERE id = 1")
    conn.execute("UPDATE perf_sample SET latency_hist = '{\"bin_ms\": \"wide\", \"counts\": {\"x\": 1}}' WHERE id = 3")
    conn.execute("UPDATE perf_sample SET t_utc = 'garbage', fps_pipeline = 'fast', interval_s = -4 WHERE id = 2")
    conn.execute("UPDATE session SET started_utc = 'garbage', duration_s = 'long', participant_count = 'many' "
                 "WHERE mode = 'quiz'")
    conn.execute("UPDATE attempt SET score = 'high', passed = NULL, hold_required_s = 0 WHERE exercise_id = 'side_bend'")
    conn.execute("UPDATE measurement SET value = 'good'")
    conn.commit()
    conn.close()

    full = reports.full_report(reference, tz=KST)
    assert json.dumps(full)
    assert full["throughput"]["samples"] == 10  # the row with a text rate is skipped
    assert full["latency"]["samples"] == 3 and full["latency"]["method"] == "histogram"  # two histograms unreadable
    assert full["participation"]["sessions"] == 5 and {"date": "unknown", "sessions": 1, "participants": 1} in full["participation"]["by_day"]
    assert full["exercises"]["exercises"][1]["score"]["n"] == 0 and full["exercises"]["exercises"][1]["graded"] == 0
    assert full["measurements"] == {} and full["kpi"]["joint_accuracy"]["status"] == "insufficient-data"
    assert full["reliability"]["heartbeats"] == 10

    def broken(**_: Any) -> Any:
        raise RuntimeError("the admin view must survive this")

    monkeypatch.setattr(reference, "reading", broken)
    assert reports.throughput(reference)["samples"] == 0
    assert reports.kpi_summary(reference)["satisfaction"]["status"] == "insufficient-data"
    assert "report failed" in caplog.text
    caplog.clear()  # the two tracebacks above are the expected ones
