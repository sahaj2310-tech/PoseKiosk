"""Whole-application checks, each in a headless child process (offscreen platform, software scene graph, muted):

* every screen and stage loads without a single Qt / QML warning, and a language switch at run time changes every
  visible string (no Hangul left anywhere in English, and back again);
* an engine outage - the simulator's connection dropped, then the engine hanging with the pipe open - shows the
  offline screen after the grace time and recovers by itself when the engine is back.

The children use the real application (posekiosk.app.application.AppContext) against the simulator.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_PRELUDE = r"""
import json, os, re, sys, threading, time
threading.Timer(float(sys.argv[2]), lambda: os._exit(9)).start()      # watchdog: never hang the test run
from PySide6.QtCore import QCoreApplication, QEventLoop
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

HANGUL = re.compile("[ᄀ-ᇿ㄰-㆏가-힣]")

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until is not None else True

def visible_texts(item, opacity=1.0, out=None):
    out = [] if out is None else out
    try:
        if not item.isVisible():
            return out
        opacity *= item.opacity()
        if opacity < 0.05:
            return out
        if item.inherits("QQuickText"):  # also QML types built on Text (Label, ...)
            text = item.property("text")
            if isinstance(text, str) and text.strip():
                out.append(text.strip())
        for child in item.childItems():
            visible_texts(child, opacity, out)
    except RuntimeError:
        pass
    return out
"""

SCREENS_DRIVER = _PRELUDE + r"""
ctx = AppContext(Options(sim="course", preview="400x1150", mute=True, speed=0.05, configure_logging=False,
                         data_dir=sys.argv[1])).build()
k = ctx.kiosk
s = k.session
spin(10, lambda: k.exercises and k.player0.present)
k._ticker.stop()  # freeze the visitor flow: every screen stays where it is put
course_results = {"kind": "course", "total": 0.82, "stars": 2, "balance": "left", "encourage": "mid",
                  "exercises": [{"id": "neck_side_tilt", "name": {"ko": "목 옆으로 기울이기", "en": "Neck side tilt"},
                                 "score": 0.82, "stars": 2}],
                  "regions": [{"key": "neck", "value": 0.82}]}
steps = [("attract", None, None), ("approach", None, None), ("join", None, None), ("menu", None, None),
         ("notice", None, None), ("course", "intro", None), ("course", "ready", None), ("course", "live", None),
         ("course", "result", None), ("duel", "intro", None), ("duel", "count", None), ("duel", "live", None),
         ("duel", "verdict", None), ("wall", "intro", None), ("wall", "wall", None), ("wall", "verdict", None),
         ("wall", "gameover", None), ("results", None, course_results),
         ("results", None, {"kind": "duel", "wins": [2, 1], "winner": 0, "names": ["", ""]}),
         ("results", None, {"kind": "wall", "score": 700, "best": 4, "top": [{"score": 700, "name": "x"}]}),
         ("survey", None, None), ("goodbye", None, None), ("offline", None, None), ("admin", None, None)]
report = {"steps": [], "fallback_ui": ctx.fallback_ui}
for mode, stage, results in steps:
    k.go(mode)
    if stage is not None:
        k._stage(stage, 4.0)
        if mode == "duel" and stage == "verdict":
            s.set(roundWinner=0, wins=[1, 0], means=[0.8, 0.6])
        if mode == "wall" and stage == "verdict":
            s.set(wallLast="pass")
    if results is not None:
        s.set(results=results)
    spin(0.9)
    win = ctx.window
    from PySide6.QtCore import QObject
    stage_item = win.findChild(QObject, "mirrorStage")
    want = stage_item.property("want")
    view = stage_item.childItems()[0]
    # screens are built asynchronously, then the mirror glides for 560 ms: give a loaded machine some slack
    spin(3.0, lambda: want.width() <= 1 or (round(view.width()), round(view.height())) == (round(want.width()), round(want.height())))
    mirror = {"wanted": want.width() > 1, "opacity": round(stage_item.opacity(), 3),
              "size": [round(view.width()), round(view.height())], "want": [round(want.width()), round(want.height())]}
    ko = visible_texts(win.contentItem())
    k.setLanguage("en")
    spin(0.5)
    en = visible_texts(win.contentItem())
    k.setLanguage("ko")
    spin(0.5)
    back = visible_texts(win.contentItem())
    # The language switch names the other language in that language ("한국어" in English mode): that one is intended.
    other = ctx.i18n.tl("en", "app.other_language_name")
    # Before anyone has joined, nobody has chosen a language: those screens show their lines in both languages (the
    # other one smaller under the current one).
    allowed = {other}
    if mode in ("attract", "approach", "join"):
        ko_table = ctx.i18n.catalogues.tables["ko"]
        allowed |= {v for key, v in ko_table.items() if key.startswith((mode + ".", "session." + mode + "."))}
    report["steps"].append({"mode": mode, "stage": stage, "kind": (results or {}).get("kind"), "mirror": mirror,
                            "ko": ko, "en": en, "back": back,
                            "hangul_en": [t for t in en if HANGUL.search(t) and t not in allowed]})
report["qt_warnings"] = qt_messages
report["qt_counts"] = qt_message_counts
ctx.shutdown()
ctx.release()
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""

OUTAGE_DRIVER = _PRELUDE + r"""
ctx = AppContext(Options(sim="course", preview="400x1150", mute=True, speed=1.0, configure_logging=False,
                         data_dir=sys.argv[1])).build()
k, link, sim = ctx.kiosk, ctx.link, ctx.sim
report = {"modes": [], "fallback_ui": ctx.fallback_ui}
k.modeChanged.connect(lambda: report["modes"].append(k.mode))
report["first_frames"] = spin(10, lambda: link.stats["frames"] > 30)
# 1. the engine process dies for 3 s: the pipe closes at once
sim.kill(3.0, "drop")
t0 = time.monotonic()
report["drop_offline"] = spin(6, lambda: k.mode == "offline")
report["drop_offline_after_s"] = round(time.monotonic() - t0, 2)
report["drop_recovered"] = spin(10, lambda: k.mode != "offline" and k.engineConnected)
report["drop_recovered_after_s"] = round(time.monotonic() - t0, 2)
n = link.stats["frames"]
report["frames_after_drop"] = spin(5, lambda: link.stats["frames"] > n + 30)
report["video_after_drop"] = k.videoFrames
# 2. the engine hangs for 7 s with the pipe open: the link notices the silence and reconnects
sim.kill(7.0, "stall")
t1 = time.monotonic()
report["stall_offline"] = spin(10, lambda: k.mode == "offline")
report["stall_offline_after_s"] = round(time.monotonic() - t1, 2)
report["stall_recovered"] = spin(10, lambda: k.mode != "offline" and k.engineConnected)
n = link.stats["frames"]
report["frames_after_stall"] = spin(5, lambda: link.stats["frames"] > n + 30)
report["stats"] = dict(link.stats)
report["qt_warnings"] = qt_messages
ctx.shutdown()
ctx.release()
report["threads"] = [t.name for t in threading.enumerate() if t.name.startswith("posekiosk")]
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


TOUR_DRIVER = _PRELUDE + r"""
import logging
records = []

class Collect(logging.Handler):
    def emit(self, record):
        if record.levelno >= logging.WARNING:
            records.append(f"{record.levelname} {record.name}: {record.getMessage()}")

logging.getLogger().addHandler(Collect())
logging.getLogger().setLevel(logging.INFO)
ctx = AppContext(Options(sim="tour", preview="400x1150", mute=True, speed=4.0, configure_logging=False,
                         data_dir=sys.argv[1])).build()
k = ctx.kiosk
loops = {"n": 0, "last": k.mode}

def on_mode():
    if loops["last"] == "goodbye" and k.mode == "attract":
        loops["n"] += 1
    loops["last"] = k.mode

k.modeChanged.connect(on_mode)
done = spin(150, lambda: loops["n"] >= 3)
t1 = time.monotonic()
ctx.shutdown()
ctx.release()
report = {"done": done, "loops": loops["n"], "modes": ctx.modes_seen, "records": records,
          "qt_warnings": qt_messages, "qt_counts": qt_message_counts, "shutdown_s": round(time.monotonic() - t1, 2),
          "threads": [t.name for t in threading.enumerate() if t.name.startswith("posekiosk")],
          "fallback_ui": ctx.fallback_ui}
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


CELLS_DRIVER = _PRELUDE + r"""
from PySide6.QtCore import QMetaObject, QObject
from PySide6.QtQml import QQmlEngine, QQmlExpression

ctx = AppContext(Options(sim="duel", preview="1337x3840", mute=True, speed=1.0, configure_logging=False,
                         data_dir=sys.argv[1], show=False, rotate="0")).build()
ctx.window.show()  # offscreen platform: laid out and rendered as on the kiosk
k = ctx.kiosk
report = {"fallback_ui": ctx.fallback_ui}
report["two"] = spin(30, lambda: k.mode == "duel" and k.player0.present and k.player1.present)
win = ctx.window
stage = win.findChild(QObject, "mirrorStage")
screen = stage.property("screen")

def ev(obj, expr):
    value = QQmlExpression(QQmlEngine.contextForObject(obj), obj, expr).evaluate()
    return value[0] if isinstance(value, tuple) else value

def item_named(name):
    stack = [win.contentItem()]
    while stack:
        it = stack.pop()
        if it.objectName() == name:
            return it
        stack.extend(it.childItems())
    return None

def rect(r):
    return [r.x(), r.y(), r.width(), r.height()]

def drawn_heights(view_of):
    out = {}
    for slot, p in ((0, k.player0), (1, k.player1)):
        out[slot] = p.bbox.height() * float(view_of(slot).property("pixelScale"))
    return out

def snap(view):
    QMetaObject.invokeMethod(view, "snap")

# 1. shared picture
screen.setProperty("mirrorSplit", "")
spin(1.2)
shared = win.findChild(QObject, "sharedPicture")
snap(item_named("sharedPictureView"))
spin(0.3)
report["shared"] = drawn_heights(lambda s: item_named("sharedPictureView"))
# 2. columns
screen.setProperty("mirrorSplit", "columns")
spin(1.5)
cells = [item_named("cellPicture0"), item_named("cellPicture1")]
for i in range(2):
    snap(item_named(f"cellPicture{i}View"))
spin(0.3)
slots = json.loads(ev(stage, "JSON.stringify(_slots)"))
report["slots"] = slots
report["published"] = json.loads(ev(stage, "JSON.stringify(MirrorMap.cells.map(c => [c.slot, c.rect.x, c.rect.y, c.rect.width, c.rect.height]))"))
report["stage"] = [stage.x(), stage.y(), stage.width(), stage.height()]
report["gap"] = float(screen.property("cellGap"))
report["screen_slots"] = json.loads(ev(screen, "JSON.stringify(cellSlots)"))
report["cells"] = drawn_heights(lambda s: item_named(f"cellPicture{slots.index(s)}View"))
report["cell_views"] = []
for i, c in enumerate(cells):
    view = item_named(f"cellPicture{i}View")
    slot = slots[i]
    p, r = (k.player0, k.runner0) if slot == 0 else (k.player1, k.runner1)
    report["cell_views"].append({"slot": slot, "source": rect(view.property("sourceRect")), "bbox": rect(p.bbox),
                                 "ghost": rect(r.ghostBox), "ghost_shown": bool(screen.property("showGhost")),
                                 "headroom": float(screen.property("headroom")),
                                 "image": [k.sourceWidth, k.sourceHeight], "size": [c.width(), c.height()]})
# 3. one pixel copy per engine frame, whatever the number of pictures
feed = next(iter(k._feeds.values()))
n0, f0 = feed._count, k._video_frames
spin(2.0)
report["copies"] = feed._count - n0
report["frames"] = k._video_frames - f0
report["sinks"] = feed.sink_count()
report["allocations"] = feed.allocations
report["qt_warnings"] = qt_messages
ctx.shutdown()
ctx.release()
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


def test_split_mirror_gives_each_player_a_cell(tmp_path):
    """Duel cells (S2): with mirrorSplit 'columns' MirrorMap.cells holds two rects of (mirror width - gap) / 2 at full
    height; each cell frames its player's body and goal pose (bbox united with ghostBox) with the headroom above;
    each player is drawn at least 2x taller than in the shared picture; the video is copied once per engine frame."""
    r = _run(CELLS_DRIVER, tmp_path, 120.0)
    assert not r["fallback_ui"] and r["two"], r
    assert r["qt_warnings"] == [], r["qt_warnings"]
    sx, sy, sw, sh = r["stage"]
    cw = (sw - r["gap"]) / 2
    assert len(r["published"]) == 2 and [c[0] for c in r["published"]] == r["slots"] == r["screen_slots"], r
    for i, (_slot, x, y, w, h) in enumerate(r["published"]):
        assert abs(w - cw) < 0.5 and abs(h - sh) < 0.5 and abs(y - sy) < 0.5, r["published"]
        assert abs(x - (sx + i * (cw + r["gap"]))) < 0.5, r["published"]
    for cell in r["cell_views"]:
        bx, by, bw, bh = cell["bbox"]
        x0, y0, x1, y1 = bx, by, bx + bw, by + bh
        gx, gy, gw, gh = cell["ghost"]
        if cell["ghost_shown"] and gw > 1 and gh > 1:
            x0, y0, x1, y1 = min(x0, gx), min(y0, gy), max(x1, gx + gw), max(y1, gy + gh)
        y0 -= cell["headroom"] * (y1 - y0)
        iw, ih = cell["image"]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(iw, x1), min(ih, y1)  # the camera cannot show more
        sx0, sy0, sw0, sh0 = cell["source"]
        assert sx0 <= x0 + 2 and sy0 <= y0 + 2 and sx0 + sw0 >= x1 - 2 and sy0 + sh0 >= y1 - 2, cell
        # At least twice as tall as in the shared picture - unless the cell is already at its zoom limit: its crop is
        # as narrow as the framed box with its 12 % margins allows, or as tall as the camera image (the simulator's
        # two visitors stand close together and fill 70 % of a 540-pixel-tall image, so the shared picture is itself
        # height-limited there).
        need_w = (x1 - x0) * 1.24
        at_limit = sw0 <= need_w * 1.06 or sh0 >= cell["image"][1] - 1
        slot = str(cell["slot"])
        assert r["cells"][slot] >= 2.0 * r["shared"][slot] or at_limit, (cell, r["cells"], r["shared"])
    assert r["frames"] > 8 and r["copies"] == r["frames"], (r["copies"], r["frames"])
    assert r["sinks"] >= 3 and r["allocations"] <= 3, (r["sinks"], r["allocations"])


def test_full_tour_runs_clean(tmp_path):
    """All three loops of the simulated tour (course, duel, wall) with no warning, no error and a clean stop."""
    report = _run(TOUR_DRIVER, tmp_path, 180.0)
    assert not report["fallback_ui"] and report["done"], report["modes"]
    for mode in ("attract", "approach", "join", "menu", "notice", "course", "duel", "wall", "results", "survey",
                 "goodbye"):
        assert mode in report["modes"], (mode, report["modes"])
    assert report["qt_warnings"] == [], report["qt_warnings"]
    assert report["qt_counts"]["critical"] == 0 and report["qt_counts"]["fatal"] == 0
    assert report["records"] == [], report["records"]
    assert report["shutdown_s"] < 5.0 and report["threads"] == []


def _run(driver: str, tmp_path: Path, watchdog_s: float) -> dict:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", driver, str(tmp_path), str(watchdog_s)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=watchdog_s + 30)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}"
    return json.loads(lines[-1][len("REPORT "):])


def test_every_screen_loads_cleanly_and_follows_a_language_switch(tmp_path):
    report = _run(SCREENS_DRIVER, tmp_path, 120.0)
    assert not report["fallback_ui"]
    assert report["qt_warnings"] == [], report["qt_warnings"]
    assert report["qt_counts"]["critical"] == 0 and report["qt_counts"]["fatal"] == 0
    for step in report["steps"]:
        where = f"{step['mode']}/{step['stage'] or step['kind'] or '-'}"
        # A screen that asks for the shared mirror gets it at the size it asked for (also after a screen without one).
        m = step["mirror"]
        if m["wanted"]:
            assert m["opacity"] > 0.4 and m["size"] == m["want"], f"{where}: mirror {m}"
        assert step["ko"], f"{where}: nothing visible"
        assert step["hangul_en"] == [], f"{where}: Korean text left after switching to English: {step['hangul_en']}"
        assert step["en"] != step["ko"], f"{where}: the language switch changed nothing"
        assert any(_hangul(t) for t in step["ko"]), f"{where}: no Korean text in Korean mode"
        assert any(_hangul(t) for t in step["back"]), f"{where}: no Korean after switching back"


def _hangul(text: str) -> bool:
    return any("가" <= ch <= "힣" for ch in text)


def test_engine_outage_shows_offline_and_recovers(tmp_path):
    report = _run(OUTAGE_DRIVER, tmp_path, 90.0)
    assert not report["fallback_ui"] and report["first_frames"]
    # dropped connection: offline after the 2 s grace time, back once the engine accepts connections again
    assert report["drop_offline"] and 1.5 <= report["drop_offline_after_s"] <= 4.0, report
    assert report["drop_recovered"] and report["frames_after_drop"], report
    # hung engine with the pipe still open: the link's liveness check drops it, then the same recovery
    assert report["stall_offline"] and report["stall_recovered"] and report["frames_after_stall"], report
    assert report["stats"]["stalls"] >= 1 and report["stats"]["connects"] >= 3, report["stats"]
    assert "offline" in report["modes"] and report["modes"][-1] != "offline", report["modes"]
    assert report["qt_warnings"] == [], report["qt_warnings"]
    assert report["threads"] == []
