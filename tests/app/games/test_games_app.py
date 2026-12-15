"""The games in the real application against the simulator, headless, in child processes (offscreen platform,
software scene graph, muted, 4x speed), each run checking that the screens load and play without a single Qt warning:

* the Pose Wall from the menu to the results (Games runs it: inline exercises, walls, the game over, the board);
* a course with a body quiz after the first exercise (QuizScreen: the simulated visitor answers by striking a pose),
  back to the course afterwards - on the tower and on a landscape screen;
* a duel to its results on a landscape screen (DuelScreen's arena band: rings, clock, round dots, verdict).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

DRIVER = r"""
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

scenario, preview, quiz_every, want = sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
ctx = AppContext(Options(sim=scenario, preview=preview, mute=True, speed=4.0, configure_logging=False,
                         data_dir=sys.argv[1])).build()
k = ctx.kiosk
games = getattr(ctx, "games", None)
flow = getattr(getattr(ctx, "session", None), "flow", None)
if quiz_every and flow is not None:
    flow.cfg.quiz_every = quiz_every
rep = {"games": games is not None, "fallback_ui": ctx.fallback_ui, "wall": [], "quiz": [], "phases": [],
       "stages": [], "sources": []}
if games is not None:
    games.wallFinished.connect(lambda r: rep["wall"].append(dict(r)))
    games.quizFinished.connect(lambda r: rep["quiz"].append(dict(r)))

def watch():
    key = k.mode + "/" + k.session.stage
    if not rep["stages"] or rep["stages"][-1] != key:
        rep["stages"].append(key)
    src = k.session.wallSource
    if src and src not in rep["sources"]:
        rep["sources"].append(src)
    if games is not None:
        for name in ("wall", "quiz"):
            st = getattr(games, name)
            if st.property("active"):
                ph = name + ":" + st.property("phase")
                if not rep["phases"] or rep["phases"][-1] != ph:
                    rep["phases"].append(ph)

def finished():
    watch()
    if want == "wall":
        return bool(rep["wall"]) and k.mode == "results"
    if want == "quiz":
        return bool(rep["quiz"]) and k.mode == "course" and k.session.stage in ("intro", "ready", "live")
    if want == "duel":
        return k.mode == "results"
    return False

rep["done"] = spin(float(sys.argv[2]) - 20, finished)
spin(1.0)
rep["modes"] = ctx.modes_seen
recorder = getattr(getattr(ctx, "session", None), "recorder", None)
rep["board"] = recorder.wall_board() if recorder is not None else None
ctx.shutdown()
ctx.release()
rep["qt_warnings"] = qt_messages
rep["qt_counts"] = qt_message_counts
print("REPORT " + json.dumps(rep, ensure_ascii=False, default=str))
sys.stdout.flush()
os._exit(0)
"""


def _run(tmp_path: Path, scenario: str, preview: str, want: str, quiz_every: int = 0, watchdog_s: float = 110.0):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), str(watchdog_s), scenario, preview,
                           str(quiz_every), want], cwd=str(ROOT), env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=watchdog_s + 30)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
    rep = json.loads(lines[-1][len("REPORT "):])
    assert rep["games"] and not rep["fallback_ui"]
    assert rep["qt_warnings"] == [], rep["qt_warnings"]
    assert rep["qt_counts"]["critical"] == 0 and rep["qt_counts"]["fatal"] == 0
    return rep


def test_pose_wall_runs_from_the_menu_to_the_results(tmp_path):
    rep = _run(tmp_path, "wall", "400x1150", "wall")
    assert rep["done"], (rep["stages"][-10:], rep["phases"][-10:])
    assert "games" in rep["sources"]
    phases = set(rep["phases"])
    assert {"wall:intro", "wall:approach", "wall:result", "wall:gameover"} <= phases, rep["phases"]
    res = rep["wall"][0]
    assert res["kind"] == "wall" and res["walls"] >= 3 and res["misses"] == 3
    assert res["score"] >= 0 and res["rank"] >= (1 if res["score"] > 0 else 0)
    assert "results/show" in rep["stages"]
    # One board, kept in the database: the run is on the session's board and, read back from the stored attempts
    # after the application closed, on today's board (no file of the games' own any more).
    assert not (tmp_path / "games" / "wall_board.json").exists()
    if res["score"] > 0:
        assert [e["score"] for e in rep["board"]] == [res["score"]], rep["board"]
        from posekiosk.app.session.board import WallBoard
        from posekiosk.data import DataStore

        store = DataStore(tmp_path, readonly=True)
        try:
            board = WallBoard()
            board.load(store)
            assert [e["score"] for e in board.entries()] == [res["score"]]
        finally:
            store.close(2.0)


@pytest.mark.parametrize("preview", ["400x1150", "720x405"])
def test_a_body_quiz_between_course_exercises(tmp_path, preview):
    rep = _run(tmp_path, "course", preview, "quiz", quiz_every=1)
    assert rep["done"], (rep["stages"][-10:], rep["phases"][-10:])
    assert "quiz" in rep["modes"]
    assert {"quiz:intro", "quiz:ask", "quiz:reveal"} <= set(rep["phases"]), rep["phases"]
    res = rep["quiz"][0]
    assert res["kind"] == "quiz" and res["question"] and res["via"] in ("pose", "cursor", "timeout")
    i = rep["stages"].index("quiz/quiz") if "quiz/quiz" in rep["stages"] else -1
    assert i > 0 and any(s.startswith("course/") for s in rep["stages"][i + 1:]), rep["stages"]


def test_a_duel_on_a_landscape_screen(tmp_path):
    rep = _run(tmp_path, "duel", "720x405", "duel")
    assert rep["done"], rep["stages"][-10:]
    assert {"duel/count", "duel/live", "duel/verdict"} <= set(rep["stages"]), rep["stages"]
