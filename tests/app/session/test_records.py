"""What a visit stores (posekiosk.app.session.records.VisitRecorder over a real posekiosk.data.DataStore in a temp folder):
session, anonymous participants, attempts with their repetitions from the engine's exercise summary, events, the
survey answer, performance samples with the presentation latency, today's Pose Wall board - and nothing personal."""
from __future__ import annotations

import time

import pytest

from posekiosk.app.session.flow import Player
from posekiosk.app.session.records import VisitRecorder, attempt_fields, reps_from_summary
from posekiosk.data import DataStore
from posekiosk.scoring.runner import ExerciseSummary, LegResult, RepResult


def _leg(rep: int, index: int, kind: str, side: str, score: float, returning: bool = False) -> LegResult:
    return LegResult(rep=rep, index=index, kind=kind, side=side, start="neutral", goal="left", weight=0.5 if returning else 1.0,
                     returning=returning, completed=True, timed_out=False, duration_s=2.5, reach=0.9, form=0.8,
                     quality=score, hold_completion=0.8 if kind == "hold" else 1.0, steadiness=1.0, tempo=1.0,
                     travel_s=2.0, credit_s=8.0 if kind == "hold" else 0.0, score=score, score_abs=score)


def summary() -> dict:
    legs = [_leg(0, 0, "move", "left", 0.9), _leg(0, 1, "hold", "left", 0.8), _leg(0, 2, "move", "left", 1.0, True),
            _leg(0, 3, "move", "right", 0.7), _leg(0, 4, "hold", "right", 0.6), _leg(0, 5, "move", "right", 1.0, True)]
    s = ExerciseSummary(exercise_id="neck_side_tilt", done=True, score=0.74, score_abs=0.7, passed=True, reps_counted=1,
                        reps_total=1, alternating=True, side_scores={"left": 0.86, "right": 0.66},
                        side_scores_abs={"left": 0.8, "right": 0.62}, asymmetry=0.23, alphas={"neutral>left": 0.9},
                        duration_s=31.5, reps=[RepResult(index=0, counted=True, score=0.74, score_abs=0.7,
                                                         duration_s=31.5, legs=legs)])
    return s.to_dict()


def test_summary_fields_and_reps():
    f = attempt_fields(summary())
    assert f["score"] == pytest.approx(0.7) and f["personal_score"] == pytest.approx(0.74) and f["passed"]
    assert f["repetitions"] == 1 and f["repetitions_target"] == 1 and f["side"] == "both"
    assert f["asymmetry"] == pytest.approx(0.23) and f["alpha"] == pytest.approx(0.9) and f["duration_s"] == 31.5
    assert f["hold_s"] == pytest.approx(16.0) and f["hold_required_s"] == pytest.approx(20.0)
    reps = reps_from_summary(summary())
    assert [(r.index, r.side) for r in reps] == [(0, "left"), (0, "right")]
    left = reps[0]
    assert left.score == pytest.approx((0.9 + 0.8 + 0.5) / 2.5) and left.reach == pytest.approx(0.9)
    assert left.hold_s == pytest.approx(8.0) and left.duration_s == pytest.approx(7.5)
    assert attempt_fields(None) == {} and reps_from_summary({"reps": "x"}) == []


def test_a_visit_is_stored_end_to_end(tmp_path):
    store = DataStore(tmp_path)
    rec = VisitRecorder(store, engine_info=lambda: ({"engine": "sim"}, {"device": "cam"}), perf_period_s=0.05)
    sid = rec.start_visit("course", "ko", [Player(slot=0, track_id=3, stature=1.68, proportions={"signature": [1.0]})])
    assert sid and rec.visit_id == sid
    rec.add_player(Player(slot=1, track_id=4, stature=5.0))  # an impossible stature is left out, not refused
    rec.event("player_joined", 0, {"track_id": 3})
    rec.event("language", None, {"to": "en"})
    rec.attempt(0, "neck_side_tilt", summary(), "completed", {"index": 0, "stars": 2, "mean_coverage": 0.8,
                                                             "cannot_see": 1})
    rec.attempt(1, "standing_side_bend", None, "skipped", {"index": 1})
    rec.attempt(0, "pose_wall", None, "completed", {"points": 700, "nick": [3, 4]})
    rec.survey(5, 0)
    rec.status({"fps_camera": 30.0, "fps_pipeline": 29.5, "ms": {"total": 21.0}, "ms_p95_total": 27.0,
                "people": {"in_view": 2, "engaged": 1}, "camera": {"ok": True}})
    for ms in (12.0, 15.0, 30.0):
        rec.presented(ms)
    time.sleep(0.12)
    rec.poll()
    rec.poll(force=True)  # the window just closed holds nothing: no second row
    rec.end_visit("completed", "en")
    assert rec.visit_id == ""
    assert store.flush(5.0)
    sessions = store.rows("session")
    assert len(sessions) == 1
    s = sessions[0]
    assert s["mode"] == "course" and s["language"] == "en" and s["end_reason"] == "completed"
    assert s["participant_count"] == 2 and s["duration_s"] >= 0 and s["engine"] == {"engine": "sim"}
    assert s["details"] == {"languages": ["ko", "en"]}
    parts = store.rows("participant")
    assert sorted((p["slot"], p["stature_m"]) for p in parts) == [(0, 1.68), (1, None)]
    attempts = {a["exercise_id"]: a for a in store.rows("attempt")}
    a = attempts["neck_side_tilt"]
    assert a["score"] == pytest.approx(0.7) and a["personal_score"] == pytest.approx(0.74) and a["passed"] == 1
    assert a["outcome"] == "completed" and a["mean_coverage"] == pytest.approx(0.8) and a["cannot_see_count"] == 1
    assert a["details"]["stars"] == 2 and a["details"]["side_scores"] == {"left": 0.86, "right": 0.66}
    assert attempts["standing_side_bend"]["outcome"] == "skipped"
    assert attempts["pose_wall"]["details"]["points"] == 700
    reps = store.rows("rep")
    assert sorted(r["side"] for r in reps) == ["left", "right"] and all(r["attempt_id"] == a["id"] for r in reps)
    assert {e["kind"] for e in store.rows("event")} == {"player_joined", "language"}
    survey = store.rows("survey")
    assert len(survey) == 1 and survey[0]["rating"] == 5 and survey[0]["session_id"] == sid
    perf = store.rows("perf_sample")
    assert len(perf) == 1 and perf[0]["fps_camera"] == pytest.approx(30.0) and perf[0]["latency_n"] == 3
    assert 10.0 <= perf[0]["latency_ms_p50"] <= 20.0
    # nothing personal anywhere: no names, no images; nicknames only as two small indices
    text = repr(store.rows("participant")) + repr(store.rows("attempt"))
    assert "nick" in text and "image" not in text
    store.close()


def test_rows_outside_a_visit_and_closing(tmp_path):
    store = DataStore(tmp_path)
    rec = VisitRecorder(store)
    rec.attempt(0, "x", None, "completed")  # no visit: not stored
    rec.event("idle_timeout", None, {"mode": "menu"})  # events may stand alone
    rec.survey(9)  # not a rating: refused quietly
    rec.start_visit("duel", "ko", [])
    rec.close(2.0)  # an open visit ends as "shutdown"
    reader = DataStore(tmp_path, readonly=True)
    assert reader.count("attempt") == 0 and reader.count("survey") == 0
    assert [e["kind"] for e in reader.rows("event")] == ["idle_timeout"]
    assert reader.rows("session")[0]["end_reason"] == "shutdown"


def test_wall_board_reads_today_in_the_background(tmp_path):
    store = DataStore(tmp_path)
    first = VisitRecorder(store)
    first.start_visit("game", "ko", [Player(slot=0, track_id=1)])
    first.attempt(0, "pose_wall", None, "completed", {"points": 800, "nick": [1, 2]})
    first.end_visit("completed", "ko")
    assert store.flush(5.0)
    second = VisitRecorder(store)
    second.load_board_async()
    deadline = time.monotonic() + 5
    while not second.wall_board() and time.monotonic() < deadline:
        time.sleep(0.02)
    second.add_wall_score(950, [5, 6])
    assert [e["score"] for e in second.wall_board()] == [950, 800]
    store.close()


def test_without_a_store_nothing_breaks():
    rec = VisitRecorder(None)
    rec.start_visit("course", "ko", [Player(slot=0)])
    rec.attempt(0, "x", summary(), "completed")
    rec.presented(10.0)
    rec.poll(force=True)
    rec.close()
    assert rec.counts["attempt"] == 0 and rec.counts["session"] == 1
