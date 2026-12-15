"""Tests of the local data layer, and the small synthetic data set whose report values were worked out by hand.

The data set is two local days (Korean time, UTC+9) of a kiosk that had four sessions, eight attempts on two
exercises, five survey answers and ten performance windows, plus a few rows outside the two days that every
range-limited figure must ignore. ``EXPECTED`` holds the figures computed by hand from the values written in
:func:`fill_reference_data`; the derivations are in the comments next to them.
"""
from __future__ import annotations

from datetime import timedelta, timezone
from typing import Any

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
)

KST = timezone(timedelta(hours=9))
#: The two local days of the reference data: 2026-11-10 00:00 KST .. 2026-11-12 00:00 KST (exclusive).
RANGE = ("2026-11-10", "2026-11-11")

#: fps_pipeline, window seconds, people in view - one tuple per performance window, 5 s apart from 01:00:05 UTC
#: (the last window is 10 s long).
PERF = [(30, 5, 0), (30, 5, 0), (28, 5, 1), (26, 5, 1), (24, 5, 2), (20, 5, 2), (16, 5, 2), (14, 5, 1), (12, 5, 1), (8, 10, 1)]
#: Presentation-latency histograms (2 ms bins: index -> frames) of the windows that carry one, by window index.
LATENCY = {0: {10: 100}, 2: {20: 50}, 3: {30: 40}, 4: {45: 8}, 5: {60: 2}}


def fill_reference_data(store: DataStore) -> dict[str, str]:
    """Write the reference data set into ``store`` and return the ids of its sessions (``s1`` .. ``s5``)."""
    d10, d11 = "2026-11-10T", "2026-11-11T"

    # ---- sessions: S1, S2 on 10 Nov (KST); S3 starts 15:30 UTC = 00:30 KST on 11 Nov; S4 never ended; S5 is outside
    s1 = store.save_session(SessionRecord(mode="course", language="ko", started_utc=d10 + "01:00:00Z",
                                          ended_utc=d10 + "01:05:00Z", duration_s=300.0, end_reason="completed",
                                          engine={"pose": "GPU"}, details={"course": "목 스트레칭"}))
    s2 = store.save_session(SessionRecord(mode="duel", language="ko", started_utc=d10 + "02:00:00Z",
                                          ended_utc=d10 + "02:04:00Z", duration_s=240.0, end_reason="completed"))
    s3 = store.save_session(SessionRecord(mode="course", language="en", started_utc=d10 + "15:30:00Z",
                                          ended_utc=d10 + "15:32:00Z", duration_s=120.0, end_reason="abandoned",
                                          participant_count=1))
    s4 = store.save_session(SessionRecord(mode="game", language="ko", started_utc=d11 + "03:00:00Z"))
    s5 = store.save_session(SessionRecord(mode="quiz", language="ko", started_utc="2026-11-20T00:00:00Z",
                                          ended_utc="2026-11-20T00:01:00Z", duration_s=60.0, end_reason="completed"))

    # ---- participants: S3 has no participant row (its participant_count of 1 stands in)
    p1 = store.save_participant(ParticipantRecord(session_id=s1, slot=0, stature_m=1.62,
                                                  proportions={"leg_to_stature": 0.47}, joined_utc=d10 + "01:00:00Z"))
    p2 = store.save_participant(ParticipantRecord(session_id=s2, slot=0, stature_m=1.75, joined_utc=d10 + "02:00:00Z"))
    p3 = store.save_participant(ParticipantRecord(session_id=s2, slot=1, stature_m=1.58, joined_utc=d10 + "02:00:01Z"))
    p4 = store.save_participant(ParticipantRecord(session_id=s4, slot=0, joined_utc=d11 + "03:00:00Z"))
    p5 = store.save_participant(ParticipantRecord(session_id=s5, slot=0, joined_utc="2026-11-20T00:00:00Z"))

    # ---- attempts on neck_side_tilt
    store.save_attempt(AttemptRecord(
        session_id=s1, participant_id=p1, exercise_id="neck_side_tilt", exercise_hash="h1", side="both",
        started_utc=d10 + "01:00:10Z", ended_utc=d10 + "01:01:10Z", duration_s=60.0, score=0.90, personal_score=0.95,
        passed=True, repetitions=2, repetitions_target=2, peak_reach=1.0, hold_s=5.0, hold_required_s=5.0,
        asymmetry=0.10, mean_coverage=0.9, cannot_see_count=0, alpha=1.0, outcome="completed"))
    store.save_attempt(AttemptRecord(
        session_id=s2, participant_id=p2, exercise_id="neck_side_tilt", started_utc=d10 + "02:00:10Z",
        ended_utc=d10 + "02:01:00Z", duration_s=50.0, score=0.60, personal_score=0.70, passed=False, peak_reach=0.7,
        hold_s=2.5, hold_required_s=5.0, asymmetry=0.30, mean_coverage=0.8, cannot_see_count=2, outcome="completed"))
    a3 = store.save_attempt(AttemptRecord(
        session_id=s2, participant_id=p3, exercise_id="neck_side_tilt", started_utc=d10 + "02:00:10Z",
        ended_utc=d10 + "02:01:05Z", duration_s=55.0, score=0.75, passed=True, peak_reach=0.8, asymmetry=0.20,
        outcome="completed"))
    store.save_attempt(AttemptRecord(  # the visitor walked away: no result at all
        session_id=s4, participant_id=p4, exercise_id="neck_side_tilt", started_utc=d11 + "03:00:10Z",
        outcome="abandoned"))
    # ---- attempts on side_bend
    store.save_attempt(AttemptRecord(
        session_id=s1, participant_id=p1, exercise_id="side_bend", started_utc=d10 + "01:02:00Z",
        ended_utc=d10 + "01:02:40Z", duration_s=40.0, score=0.40, passed=False, peak_reach=0.5, mean_coverage=0.6,
        outcome="completed"))
    store.save_attempt(AttemptRecord(
        session_id=s3, exercise_id="side_bend", started_utc=d10 + "15:30:10Z", ended_utc=d10 + "15:30:40Z",
        duration_s=30.0, score=1.0, passed=True, peak_reach=1.0, outcome="completed"))
    store.save_attempt(AttemptRecord(
        session_id=s2, participant_id=p2, exercise_id="side_bend", started_utc=d10 + "02:02:00Z",
        ended_utc=d10 + "02:02:30Z", duration_s=30.0, score=0.50, passed=False, peak_reach=0.6, outcome="completed"))
    store.save_attempt(AttemptRecord(
        session_id=s2, participant_id=p3, exercise_id="side_bend", started_utc=d10 + "02:02:00Z",
        ended_utc=d10 + "02:02:30Z", duration_s=30.0, score=0.70, passed=True, peak_reach=0.9, outcome="completed"))
    store.save_attempt(AttemptRecord(  # outside the range
        session_id=s5, participant_id=p5, exercise_id="side_bend", started_utc="2026-11-20T00:00:10Z",
        ended_utc="2026-11-20T00:00:40Z", duration_s=30.0, score=0.10, passed=False, cannot_see_count=5,
        outcome="completed"))

    # ---- "cannot see" events: tied to an attempt, or only naming session and player slot
    store.add_event(EventRecord(kind="cannot_see", session_id=s2, attempt_id=a3, slot=1, t_utc=d10 + "02:00:30Z"))
    store.add_event(EventRecord(kind="cannot_see", session_id=s1, slot=0, t_utc=d10 + "01:02:20Z"))  # inside S1 side_bend
    store.add_event(EventRecord(kind="cannot_see", session_id=s1, slot=0, t_utc=d10 + "01:04:00Z"))  # inside no attempt
    store.add_event(EventRecord(kind="cannot_see", session_id=s2, slot=1, t_utc=d10 + "02:02:10Z"))  # player 1 only
    store.add_event(EventRecord(kind="player_joined", session_id=s1, slot=0, t_utc=d10 + "01:00:00Z"))
    store.add_event(EventRecord(kind="person_entered", t_utc=d10 + "00:59:50Z", data={"track": 7}))
    store.add_event(EventRecord(kind="person_entered", t_utc="2026-11-20T00:00:00Z"))  # outside the range

    # ---- surveys: 5, 5, 4, 3 in sessions, one 5 without a session; two answers outside the range
    store.add_survey(SurveyRecord(rating=5, session_id=s1, participant_id=p1, t_utc=d10 + "01:05:00Z",
                                  answers={"again": "네"}))
    store.add_survey(SurveyRecord(rating=5, session_id=s2, participant_id=p2, t_utc=d10 + "02:04:00Z"))
    store.add_survey(SurveyRecord(rating=4, session_id=s2, participant_id=p3, t_utc=d10 + "02:04:01Z"))
    store.add_survey(SurveyRecord(rating=3, session_id=s3, t_utc=d10 + "15:32:00Z"))
    store.add_survey(SurveyRecord(rating=5, t_utc=d10 + "05:00:00Z"))
    store.add_survey(SurveyRecord(rating=1, session_id=s5, t_utc="2026-11-20T00:01:00Z"))
    store.add_survey(SurveyRecord(rating=1, t_utc="2026-11-20T00:02:00Z"))

    # ---- performance windows (also the heartbeat): 01:00:05, :10 ... :45, then :55
    second = 5
    for index, (fps, interval, people) in enumerate(PERF):
        counts = LATENCY.get(index)
        store.add_perf_sample(PerfSample(
            t_utc=f"{d10}01:00:{second:02d}Z", interval_s=interval, fps_camera=30.0, fps_pipeline=fps, people=people,
            stage_ms={"total": 30.0 + index, "pose": 20.0}, ms_p95_total=40.0 + 2 * index, memory_mb=512.0,
            devices={"pose": "GPU", "detector": "NPU"},
            latency_hist=None if counts is None else {"bin_ms": 2.0, "counts": {str(k): v for k, v in counts.items()}},
            latency_ms_max=121.5 if index == 5 else None,
        ))
        second += 5 if index < 8 else 10
    store.add_perf_sample(PerfSample(t_utc="2026-11-20T00:00:05Z", interval_s=5, fps_pipeline=1.0, people=1))  # outside

    # ---- joint accuracy from the offline validation: one value before the range, a newer one after it
    store.add_measurement(MeasurementRecord(key="joint_accuracy", value=0.931, n=15000,
                                            method="PCK@0.2 reference-torso", t_utc="2026-11-09T03:00:00Z"))
    store.add_measurement(MeasurementRecord(key="joint_accuracy", value=0.95, n=16000, method="PCK@0.2 reference-torso",
                                            t_utc="2026-11-25T03:00:00Z"))
    store.add_health(HealthRecord("app", "start", t_utc=d10 + "00:59:00Z"))
    return {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}


#: Hand-computed figures for ``RANGE`` in ``KST``.
EXPECTED = {
    # ---- throughput. All windows, sorted: 8 12 14 16 20 24 26 28 30 30.
    #   median = (20 + 24) / 2 = 22;  1 % low: position 9 * 0.01 = 0.09 -> 8 + 0.09 * (12 - 8) = 8.36
    #   time = 9 * 5 + 10 = 55 s;  mean = ((30+30+28+26+24+20+16+14+12) * 5 + 8 * 10) / 55 = 1080 / 55
    #   >= 15 FPS: 30 30 28 26 24 20 16 -> 35 s / 55;  >= 10 FPS: also 14 12 -> 45 s / 55
    "fps_all": {"samples": 10, "duration_s": 55.0, "fps_median": 22.0, "fps_low_1pct": 8.36,
                "fps_mean": 1080 / 55, "fps_min": 8.0, "fps_max": 30.0, "share_ge_15": 35 / 55, "share_ge_10": 45 / 55},
    #   with people (windows 2..9), sorted: 8 12 14 16 20 24 26 28 -> median (16 + 20) / 2 = 18
    #   1 % low: 7 * 0.01 = 0.07 -> 8 + 0.07 * 4 = 8.28;  time = 7 * 5 + 10 = 45
    #   mean = ((28+26+24+20+16+14+12) * 5 + 80) / 45 = 780 / 45;  >= 15: 5 windows = 25 / 45;  >= 10: 35 / 45
    "fps_people": {"samples": 8, "duration_s": 45.0, "fps_median": 18.0, "fps_low_1pct": 8.28,
                   "fps_mean": 780 / 45, "fps_min": 8.0, "fps_max": 28.0, "share_ge_15": 25 / 45, "share_ge_10": 35 / 45},
    #   two or more (windows 4, 5, 6): 24 20 16 -> median 20;  1 % low: 2 * 0.01 = 0.02 -> 16 + 0.02 * 4 = 16.08
    "fps_two": {"samples": 3, "duration_s": 15.0, "fps_median": 20.0, "fps_low_1pct": 16.08, "fps_mean": 20.0,
                "fps_min": 16.0, "fps_max": 24.0, "share_ge_15": 1.0, "share_ge_10": 1.0},
    #   camera delivers 30 FPS throughout: processed share = 1080 / (30 * 55)
    "processed_share": 1080 / 1650,

    # ---- latency, 2 ms bins. With people: bins 20 (50 frames), 30 (40), 45 (8), 60 (2); 100 frames.
    #   median: rank 50 is the last frame of bin 20 -> (20 + 50/50) * 2 = 42
    #   p95: rank 95, 90 frames lie below bin 45 -> (45 + 5/8) * 2 = 91.25;  p99: rank 99 -> (60 + 1/2) * 2 = 121
    "latency_people": {"samples": 4, "frames": 100, "median_ms": 42.0, "p95_ms": 91.25, "p99_ms": 121.0,
                       "max_ms": 121.5, "method": "histogram"},
    #   all windows add bin 10 (100 frames); 200 frames. median: rank 100 -> (10 + 100/100) * 2 = 22
    #   p95: rank 190, 150 below bin 30 -> (30 + 40/40) * 2 = 62;  p99: rank 198, 190 below bin 45 -> (45 + 8/8) * 2 = 92
    "latency_all": {"samples": 5, "frames": 200, "median_ms": 22.0, "p95_ms": 62.0, "p99_ms": 92.0,
                    "max_ms": 121.5, "method": "histogram"},
    #   engine side: totals 30..39 -> median 34.5;  p95 values 40, 42 .. 58: position 9 * 0.95 = 8.55 -> 56 + 0.55 * 2
    "processing": {"samples": 10, "median_ms": 34.5, "p95_ms": 57.1, "stages_ms": {"pose": 20.0, "total": 34.5}},

    # ---- participation: S1 (1 person), S2 (2), S3 (count 1, no rows), S4 (1); durations 300, 240, 120 (S4 has none)
    "participation": {
        "sessions": 4, "participants": 5, "completed": 2, "completion_rate": 0.5, "mean_duration_s": 220.0,
        "median_duration_s": 240.0, "total_duration_s": 660.0, "max_participants": 2, "sessions_with_two_or_more": 1,
        "days_active": 2, "sessions_per_active_day": 2.0,
        "by_mode": {
            "course": {"sessions": 2, "participants": 2, "completed": 1, "completion_rate": 0.5, "mean_duration_s": 210.0},
            "duel": {"sessions": 1, "participants": 2, "completed": 1, "completion_rate": 1.0, "mean_duration_s": 240.0},
            "game": {"sessions": 1, "participants": 1, "completed": 0, "completion_rate": 0.0, "mean_duration_s": None},
        },
        "by_day": [{"date": "2026-11-10", "sessions": 2, "participants": 3},
                   {"date": "2026-11-11", "sessions": 2, "participants": 2}],
        "by_language": {"en": 1, "ko": 3},
        "by_end_reason": {"abandoned": 1, "completed": 2, "unknown": 1},
    },

    # ---- neck_side_tilt: scores 0.90 0.60 0.75 (+ one abandoned attempt without a result)
    #   pass rate 2 of 3 graded;  mean 0.75, median 0.75, stdev sqrt((0.15^2 + 0.15^2) / 2) = 0.15
    #   p25: position 0.5 between 0.60 and 0.75 = 0.675;  p75: 0.825;  bands: 0.6 -> 6, 0.75 -> 7, 0.9 -> 9
    #   cannot see: the attempt that counted 2, and the one with a tied event -> 2 of 4
    "neck_side_tilt": {
        "attempts": 4, "graded": 3, "passed": 2, "pass_rate": 2 / 3,
        "score": {"n": 3, "mean": 0.75, "median": 0.75, "stdev": 0.15, "min": 0.6, "p25": 0.675, "p75": 0.825,
                  "max": 0.9, "histogram": [0, 0, 0, 0, 0, 0, 1, 1, 0, 1]},
        "mean_personal_score": 0.825, "mean_reach": 2.5 / 3, "mean_asymmetry": 0.2, "mean_coverage": 0.85,
        "cannot_see": 2, "cannot_see_rate": 0.5, "mean_duration_s": 55.0, "mean_hold_completion": 0.75,
        "outcomes": {"abandoned": 1, "completed": 3},
    },
    # ---- side_bend: scores 0.40 1.00 0.50 0.70 -> mean 0.65, median 0.60
    #   stdev: squared deviations 0.0625 + 0.1225 + 0.0225 + 0.0025 = 0.21, / 3 = 0.07 -> sqrt = 0.264575
    #   p25: position 0.75 between 0.40 and 0.50 = 0.475;  p75: position 2.25 -> 0.70 + 0.25 * 0.30 = 0.775
    #   cannot see: S1 attempt (session event inside its time, same player) and S2 player 1 (event names slot 1;
    #   player 0's simultaneous attempt is not flagged) -> 2 of 4
    "side_bend": {
        "attempts": 4, "graded": 4, "passed": 2, "pass_rate": 0.5,
        "score": {"n": 4, "mean": 0.65, "median": 0.6, "stdev": 0.07 ** 0.5, "min": 0.4, "p25": 0.475, "p75": 0.775,
                  "max": 1.0, "histogram": [0, 0, 0, 0, 1, 1, 0, 1, 0, 1]},
        "mean_personal_score": None, "mean_reach": 0.75, "mean_asymmetry": None, "mean_coverage": 0.6,
        "cannot_see": 2, "cannot_see_rate": 0.5, "mean_duration_s": 32.5, "mean_hold_completion": None,
        "outcomes": {"completed": 4},
    },
    #   overall: 8 attempts, 7 graded, 4 passed; scores sum to 4.85 -> mean 4.85 / 7; sorted median is 0.70
    "overall": {"attempts": 8, "graded": 7, "passed": 4, "pass_rate": 4 / 7, "score_mean": 4.85 / 7,
                "score_median": 0.7, "cannot_see": 4, "cannot_see_rate": 0.5},

    # ---- satisfaction: 5 5 4 3 5 -> mean 4.4, median 5; squared deviations 0.36*3 + 0.16 + 1.96 = 3.2, / 4 = 0.8
    #   95 % interval: 4.4 -+ 1.96 * sqrt(0.8) / sqrt(5) = 4.4 -+ 0.784 -> [3.616, 5.184 clipped to 5]
    "satisfaction": {"count": 5, "mean": 4.4, "median": 5.0, "stdev": 0.8 ** 0.5, "ci95": [3.616, 5.0],
                     "distribution": {1: 0, 2: 0, 3: 1, 4: 1, 5: 3}, "share_4_or_5": 0.8, "target": 4.5,
                     "meets_target": False},

    # ---- reliability: ten heartbeats, 8 gaps of 5 s and one of 10 s, all healthy -> 50 s up, nothing down
    "reliability": {"heartbeats": 10, "operating_s": 50.0, "up_s": 50.0, "down_s": 0.0, "uptime": 1.0,
                    "longest_run_s": 50.0, "runs": 1, "outages": 0, "planned_stops": 0, "power_offs": 0, "starts": 1,
                    "crashes": 0, "restarts": 0, "camera_faults": 0},
}

def assert_matches(actual: Any, expected: Any, where: str = "value") -> None:
    """Compare a report (or part of one) with expected figures: floats approximately, everything else exactly.

    Dictionaries are compared on the keys of ``expected`` only, so a test can state just the figures it derived.
    """
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: expected a mapping, got {actual!r}"
        for key, value in expected.items():
            assert key in actual, f"{where}: key {key!r} is missing"
            assert_matches(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), f"{where}: {actual!r} != {expected!r}"
        for index, (got, want) in enumerate(zip(actual, expected)):
            assert_matches(got, want, f"{where}[{index}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-9), f"{where}: {actual!r} != {expected!r}"
    else:
        assert actual == expected and type(actual) is type(expected), f"{where}: {actual!r} != {expected!r}"


__all__ = ["KST", "RANGE", "PERF", "LATENCY", "EXPECTED", "fill_reference_data", "assert_matches"]
