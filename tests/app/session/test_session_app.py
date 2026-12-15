"""The whole visitor flow in the real application against the simulator, headless, in child processes (offscreen
platform, software scene graph, muted, faster than real time):

* the tour: course -> duel -> Pose Wall loops, each attract -> approach -> join -> menu -> notice -> play -> results ->
  survey -> goodbye; a language switch in the menu; no Qt warning; data rows for sessions, anonymous participants,
  attempts with repetitions, events, survey answers and performance samples with the presentation latency;
* a visitor who walks away in the middle of an exercise: the session pauses, then ends as "abandoned".
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
#: The body quiz has its own screen from the games package; until it exists courses run without quizzes.
QUIZ_SCREEN = ROOT / "posekiosk" / "app" / "qml" / "screens" / "QuizScreen.qml"

PRELUDE = r"""
import json, os, sys, threading, time
threading.Timer(float(sys.argv[2]), lambda: os._exit(9)).start()      # watchdog: never hang the test run
from PySide6.QtCore import QCoreApplication, QEventLoop
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until is not None else True

def rows(data_dir):
    from posekiosk.data import DataStore
    st = DataStore(data_dir, readonly=True)
    out = {t: st.rows(t) for t in ("session", "participant", "attempt", "rep", "event", "survey", "perf_sample")}
    return json.loads(json.dumps(out, default=str))
"""

TOUR = PRELUDE + r"""
ctx = AppContext(Options(sim="tour", preview="400x1150", mute=True, speed=5.0, configure_logging=False,
                         data_dir=sys.argv[1])).build()
k = ctx.kiosk
state = {"loops": 0, "last": k.mode, "stages": [], "switched": False, "lang_seen": set()}

def on_mode():
    if state["last"] == "goodbye" and k.mode == "attract":
        state["loops"] += 1
    state["last"] = k.mode

def on_stage():
    key = k.mode + "/" + k.session.stage
    if not state["stages"] or state["stages"][-1] != key:
        state["stages"].append(key)
    # loop 2 (the duel): the visitor switches the language in the menu, the rest of that visit runs in English
    if k.mode == "menu" and state["loops"] == 1 and not state["switched"]:
        state["switched"] = True
        k.choose("language")
    if k.mode in ("results", "goodbye"):
        state["lang_seen"].add(k.language)

k.modeChanged.connect(on_mode)
k.session.changed.connect(on_stage)
done = spin(float(sys.argv[2]) - 25, lambda: state["loops"] >= 3)
report = {"done": done, "loops": state["loops"], "modes": ctx.modes_seen, "stages": state["stages"],
          "langs": sorted(state["lang_seen"]), "extensions": ctx.extensions, "fallback_ui": ctx.fallback_ui,
          "library": [e["id"] for e in k.exercises][:30], "visit": ctx.session.visitId}
ctx.shutdown()
ctx.release()
report["rows"] = rows(sys.argv[1])
report["qt_warnings"] = qt_messages
report["qt_counts"] = qt_message_counts
report["threads"] = [t.name for t in threading.enumerate() if t.name.startswith("posekiosk")]
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""

LEAVE = PRELUDE + r"""
ctx = AppContext(Options(sim="course", preview="400x1150", mute=True, speed=3.0, configure_logging=False,
                         data_dir=sys.argv[1])).build()
k, sim = ctx.kiosk, ctx.sim
report = {"fallback_ui": ctx.fallback_ui}
report["live"] = spin(60, lambda: k.mode == "course" and k.session.stage == "live")
sim._director.update = lambda t: None                       # the script lets go of the visitor ...
for v in sim.visitors:
    v.runner = None
    v.walk_to(3.4, -2.6)                                     # ... who walks out of the zone mid-exercise
report["paused"] = spin(20, lambda: k.session.paused)
report["leaving"] = k.session.leaving
report["ended"] = spin(30, lambda: k.mode in ("goodbye", "attract"))
report["mode"] = k.mode
spin(1.5)
ctx.shutdown()
ctx.release()
report["rows"] = rows(sys.argv[1])
report["qt_warnings"] = qt_messages
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


def _run(driver: str, tmp_path: Path, watchdog_s: float) -> dict:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", driver, str(tmp_path), str(watchdog_s)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=watchdog_s + 30)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
    return json.loads(lines[-1][len("REPORT "):])


def test_tour_course_duel_wall_with_data(tmp_path):
    r = _run(TOUR, tmp_path, 200.0)
    assert not r["fallback_ui"] and "posekiosk.app.session" in r["extensions"]
    assert r["done"] and r["loops"] >= 3, (r["loops"], r["modes"][-12:])
    for mode in ("attract", "approach", "join", "menu", "notice", "course", "duel", "wall", "results", "survey",
                 "goodbye"):
        assert mode in r["modes"], (mode, r["modes"])
    stages = set(r["stages"])
    for stage in ("notice/measure", "course/intro", "course/ready", "course/live", "course/result", "duel/count",
                  "duel/live", "duel/verdict", "results/show", "survey/ask", "survey/thanks", "goodbye/bye"):
        assert stage in stages, (stage, sorted(stages))
    assert "en" in r["langs"] and "ko" in r["langs"]
    assert r["qt_warnings"] == [], r["qt_warnings"]
    assert r["qt_counts"]["critical"] == 0 and r["qt_counts"]["fatal"] == 0
    assert r["threads"] == []
    rows = r["rows"]
    sessions = rows["session"]
    assert sorted(s["mode"] for s in sessions)[:3] == ["course", "duel", "game"], sessions
    assert all(s["end_reason"] == "completed" and s["duration_s"] > 0 for s in sessions)
    assert any(s["language"] == "en" for s in sessions) and any(s["language"] == "ko" for s in sessions)
    assert len(rows["participant"]) >= 4  # one, two (the duel), one
    assert all(p["slot"] in (0, 1) and (p["stature_m"] is None or 1.0 < p["stature_m"] < 2.2)
               for p in rows["participant"])
    course = next(s["id"] for s in sessions if s["mode"] == "course")
    course_attempts = [a for a in rows["attempt"] if a["session_id"] == course]
    assert len(course_attempts) >= 2 and all(a["exercise_id"] in r["library"] for a in course_attempts)
    assert any(a["outcome"] == "completed" and a["score"] is not None for a in course_attempts)
    assert rows["rep"], "repetitions of the course exercises"
    duel = next(s["id"] for s in sessions if s["mode"] == "duel")
    assert len([a for a in rows["attempt"] if a["session_id"] == duel]) >= 4  # both players, two rounds or more
    game = next(s["id"] for s in sessions if s["mode"] == "game")
    assert any(a["exercise_id"] == "pose_wall" for a in rows["attempt"] if a["session_id"] == game)
    assert len(rows["survey"]) >= 3 and all(1 <= s["rating"] <= 5 for s in rows["survey"])
    kinds = {e["kind"] for e in rows["event"]}
    assert {"player_joined", "language", "course_start", "exercise_complete", "duel_end"} <= kinds, kinds
    if QUIZ_SCREEN.is_file():  # the third course exercise is followed by a quiz round (Games.startQuiz)
        assert "quiz" in r["modes"] and "quiz_start" in kinds, (r["modes"], kinds)
        assert "quiz_answer" in kinds or "quiz_timeout" in kinds, kinds
    perf = rows["perf_sample"]
    assert perf and any((p["latency_n"] or 0) > 0 for p in perf)
    latencies = [p["latency_ms_p50"] for p in perf if p["latency_ms_p50"] is not None]
    assert latencies and min(latencies) < 100.0  # capture -> hand-over to the screen, the 100 ms KPI's app part


def test_walking_away_mid_exercise_pauses_then_ends_the_visit(tmp_path):
    r = _run(LEAVE, tmp_path, 120.0)
    assert not r["fallback_ui"] and r["live"]
    assert r["paused"] and 0 < r["leaving"] <= 10
    assert r["ended"], r["mode"]
    assert r["qt_warnings"] == [], r["qt_warnings"]
    sessions = r["rows"]["session"]
    assert len(sessions) == 1 and sessions[0]["mode"] == "course" and sessions[0]["end_reason"] == "abandoned"
    kinds = [e["kind"] for e in r["rows"]["event"]]
    assert "paused" in kinds and "left_zone" in kinds
