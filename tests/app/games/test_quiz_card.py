"""The body quiz's answer cards show their answer pose (APP_CONTRACT 7.4, frontend pass V1).

A card's mannequin demonstrates its pose once when the question appears (standing -> the pose, 1.4 s) and then stays
in it: a figure that went back to standing on a loop contradicted its label about a third of the time, and visitors
answer by copying the card. Measured in the real application against the simulator (headless child process,
offscreen platform, software scene graph): the visitor does not answer, so the question is held for its whole time;
every 40 ms each card's figure is compared with its answer pose.

* after its demonstration each card is in its answer pose >= 95 % of the samples (it is 100 % by design);
* once posed a card costs nothing: the figure's path timer is stopped and its pose does not change again (no
  ``MannequinItem`` ticks, no rebuilds of the pose) while the question is held and through the reveal.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

DRIVER = r"""
import json, math, os, sys, threading, time
threading.Timer(float(sys.argv[2]), lambda: os._exit(9)).start()      # watchdog: never hang the test run
import numpy as np
from PySide6.QtCore import QCoreApplication, QEventLoop
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages
from posekiosk.app.items.mannequin import MannequinItem, spec_to_quat

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        if until is not None and until():
            return True
        time.sleep(0.003)
    return bool(until()) if until is not None else True

def plain(v):
    tv = getattr(v, "toVariant", None)
    return tv() if callable(tv) else v

ctx = AppContext(Options(sim="course", preview="400x1150", mute=True, speed=float(sys.argv[3]),
                         configure_logging=False, data_dir=sys.argv[1])).build()
k, games, sim = ctx.kiosk, ctx.games, ctx.sim
ctx.session.flow.cfg.quiz_every = 1
sim._director._strike = lambda v, t: None          # the visitor never answers: the question is held to its end
q = games.quiz
rep = {"fallback_ui": ctx.fallback_ui}
rep["quiz"] = spin(150, lambda: k.mode == "quiz" and q.property("phase") == "intro")

def figures():
    # The Python items themselves, found by QML's own JavaScript (a Python walk of childItems() can meet stale
    # wrappers of destroyed items and miss whole subtrees).
    from tests.app.session.qml_probe import find
    out = []
    for it in find(ctx, "quizCardFigure"):
        try:
            if isinstance(it, MannequinItem) and it.isVisible():
                out.append(it)
        except RuntimeError:
            continue
    return out

cards = []
spin(0.2)
for fig in figures():
    card = {"fig": fig, "samples": [], "changes": 0, "played": False, "t_posed": None, "after_posed": 0,
            "timer_after": []}
    fig.poseChanged.connect(lambda c=card: c.__setitem__("changes", c["changes"] + 1))
    cards.append(card)
rep["cards"] = len(cards)
t0 = time.monotonic()
while time.monotonic() - t0 < 60 and k.mode == "quiz" and q.property("phase") in ("intro", "ask", "reveal"):
    spin(0.04)
    now = time.monotonic() - t0
    for c in cards:
        fig = c["fig"]
        try:
            spec = plain(fig.parentItem().property("spec")) or {}
            want = spec_to_quat(spec)
            have = fig.quaternions()
        except RuntimeError:
            continue
        dot = np.abs(np.sum(np.asarray(want, np.float64) * np.asarray(have, np.float64), axis=1))
        err = float(np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))).max())
        posed = err < 1.5
        playing = bool(fig.property("playing"))
        c["played"] = c["played"] or playing
        ticks = int(getattr(fig, "tick_count", 0))
        if posed and c["played"] and not playing and c["t_posed"] is None:  # the demonstration has ended
            c["t_posed"] = now
            c["after_posed"] = c["changes"]
            c["ticks_posed"] = ticks
        if c["t_posed"] is not None:
            c["samples"].append(posed)
            c["timer_after"].append(bool(fig._timer.isActive()))
            c["ticks_after"] = ticks - c["ticks_posed"]
    rep.setdefault("phases", [])
    ph = q.property("phase")
    if not rep["phases"] or rep["phases"][-1] != ph:
        rep["phases"].append(ph)
rep["result"] = [{"played": c["played"], "t_posed": c["t_posed"], "n": len(c["samples"]),
                  "share": (sum(c["samples"]) / len(c["samples"])) if c["samples"] else 0.0,
                  "changes_after": c["changes"] - c["after_posed"], "timer_active": sum(c["timer_after"]),
                  "ticks_after": c.get("ticks_after", 0)}
                 for c in cards]
ctx.shutdown()
ctx.release()
rep["qt_warnings"] = qt_messages
rep["qt_counts"] = qt_message_counts
print("REPORT " + json.dumps(rep, ensure_ascii=False, default=str))
sys.stdout.flush()
os._exit(0)
"""


def _run(tmp_path: Path, speed: float = 3.0, watchdog_s: float = 200.0) -> dict:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), str(watchdog_s), str(speed)], cwd=str(ROOT),
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=watchdog_s + 30)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
    return json.loads(lines[-1][len("REPORT "):])


def test_quiz_cards_hold_their_answer_pose(tmp_path):
    rep = _run(tmp_path)
    assert not rep["fallback_ui"] and rep["quiz"], rep
    assert rep["cards"] == 2, rep
    assert {"ask", "reveal"} <= set(rep["phases"]), rep["phases"]
    for card in rep["result"]:
        assert card["played"], card  # the move was demonstrated once
        assert card["t_posed"] is not None and card["t_posed"] < 3.5, card  # delay (<= 0.73 s) + 1.4 s, CPU slack
        assert card["n"] > 60, card
        assert card["share"] >= 0.95, card
        # Once posed: no tick (MannequinItem.tick_count stands still, no wake-up timer) and no new pose.
        assert card["changes_after"] == 0 and card["timer_active"] == 0 and card["ticks_after"] == 0, card
    assert rep["qt_warnings"] == [], rep["qt_warnings"]
