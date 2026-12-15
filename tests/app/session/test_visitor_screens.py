"""The visitor screens of the frontend product pass (V4, V6, V7, V8), checked in the real application against the
simulator in headless child processes, plus static checks of their keys and helpers:

* every catalogue key the visitor screens name exists in Korean and in English (core + session + games catalogues);
* the duel's tug split follows the difference of the means: 0.46 for (0.00, 0.04), 0.5 for a tie;
* the join screen's tap hint exists only on a kiosk with a touch screen (``Shell.hasTouch``), and there it stays at
  least 3 s after the zone empties;
* every instruction a visitor must act on (V8: the menu hint, the join and approach lines, the quiz's how-to lines,
  the wall's rules, the duel's labels, the body check's caption, the survey's skip, the touch hint) renders at least
  72 px in Korean and 80 px in English, through a whole tour (course with a quiz, duel, Pose Wall).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCREENS = ROOT / "posekiosk" / "app" / "qml" / "screens"
VISITOR_QML = [SCREENS / f"{n}.qml" for n in (
    "AttractScreen", "ApproachScreen", "JoinScreen", "MenuScreen", "NoticeScreen", "CourseScreen", "DuelScreen",
    "WallScreen", "QuizScreen", "ResultsScreen", "SurveyScreen", "GoodbyeScreen", "OfflineScreen", "Plinth", "Coach")]
VISITOR_QML += sorted((ROOT / "posekiosk" / "app" / "session" / "qml").glob("*.qml"))
VISITOR_QML += sorted((ROOT / "posekiosk" / "app" / "games" / "qml").glob("*.qml"))
CATALOGUES = [ROOT / "posekiosk" / "app" / "i18n", ROOT / "posekiosk" / "app" / "session" / "i18n",
              ROOT / "posekiosk" / "app" / "games" / "i18n"]


def _flat(d: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            out.update(_flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def _catalogue(lang: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for d in CATALOGUES:
        out.update(_flat(json.loads((d / f"{lang}.json").read_text(encoding="utf-8"))))
    return out


#: Literal keys in QML: key: "a.b", I18n.t("a.b" ...), tr("a.b" ...), tl(..., "a.b").
_KEY_RE = re.compile(r"""(?:\bkey:\s*|I18n\.t\(\s*|\btr\(\s*|I18n\.has\(\s*)"([a-z_]+(?:\.[a-z0-9_]+)+)"\s*[,)\n]""")
_COND_RE = re.compile(r"""\?\s*"([a-z_]+(?:\.[a-z0-9_]+)+)"\s*:\s*"([a-z_]+(?:\.[a-z0-9_]+)+)\"""")


def test_every_key_the_visitor_screens_name_exists_in_both_languages():
    ko, en = _catalogue("ko"), _catalogue("en")
    assert set(ko) == set(en), sorted(set(ko) ^ set(en))[:20]
    used: set[str] = set()
    for path in VISITOR_QML:
        text = path.read_text(encoding="utf-8")
        used |= {m.group(1) for m in _KEY_RE.finditer(text)}
        for m in _COND_RE.finditer(text):
            used |= {m.group(1), m.group(2)}
    used = {k for k in used if not k.endswith((".", "_"))}  # a prefix completed at run time
    assert len(used) > 60, len(used)
    missing = sorted(k for k in used if k not in ko or k not in en)
    assert missing == [], missing
    # The exercise lines (session.ex_short.<id>) cover every exercise of the library, in plain 해요체.
    ids = [p.name[: -len(".exercise.json")] for p in (ROOT / "library").glob("*.exercise.json")]
    for ex_id in ids:
        line = ko.get(f"session.ex_short.{ex_id}", "")
        assert line.endswith("요") and en.get(f"session.ex_short.{ex_id}"), ex_id


def test_the_tug_split_follows_the_difference():
    from PySide6.QtQml import QJSEngine

    from .. import qt_app

    qt_app()
    js = (ROOT / "posekiosk" / "app" / "session" / "qml" / "hud.js").read_text(encoding="utf-8")
    engine = QJSEngine()
    engine.evaluate(js.replace(".pragma library", ""))
    split = engine.globalObject().property("tugSplit")
    assert abs(split.call([0.00, 0.04]).toNumber() - 0.46) < 1e-9
    assert split.call([0.5, 0.5]).toNumber() == 0.5
    assert split.call([1.0, 0.0]).toNumber() == 1.0 and split.call([0.0, 0.9]).toNumber() == 0.0
    wrap = engine.globalObject().property("wrapRad")
    assert abs(wrap.call([3.5 * 3.141592653589793]).toNumber() + 0.5 * 3.141592653589793) < 1e-9


DRIVER = r"""
import json, os, sys, threading, time
threading.Timer(float(sys.argv[2]), lambda: os._exit(9)).start()      # watchdog: never hang the test run
from PySide6.QtCore import QCoreApplication, QEventLoop
import posekiosk.app.application as application
mode, lang, touch = sys.argv[3], sys.argv[4], sys.argv[5] == "1"
application._touch_screen_present = lambda: touch
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages
from tests.app.session.qml_probe import probe

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        if until is not None and until():
            return True
        time.sleep(0.003)
    return bool(until()) if until is not None else True

rep = {}
if mode == "touch":
    ctx = AppContext(Options(sim="attract", preview="400x1150", mute=True, speed=1.0, lang=lang,
                             configure_logging=False, data_dir=sys.argv[1])).build()
    k, sim = ctx.kiosk, ctx.sim
    sim._director.update = lambda t: None
    v = sim.spawn(0.7, -2.5)                     # in the zone, off the footprints (no hands-free start)
    rep["join"] = spin(20, lambda: k.mode == "join")
    spin(1.2)
    def pill():
        recs = [r for r in probe(ctx, ["joinTouch"]) if r["visible"]]
        return recs[0] if recs else None
    first = pill()
    rep["shell_has_touch"] = bool(ctx.shell.property("hasTouch"))
    rep["pill_visible"] = bool(first and first["opacity"] > 0.9)
    sim._remove(v)                               # the zone empties (whoever walks up to tap leaves it)
    t0 = time.monotonic()
    shown = 0.0
    while time.monotonic() - t0 < 4.5:
        spin(0.05)
        p = pill()
        if p is not None and p["opacity"] > 0.9:
            shown = time.monotonic() - t0
    rep["shown_after_empty"] = round(shown, 2)
else:
    names = sys.argv[6].split(",")
    ctx = AppContext(Options(sim="tour", preview="400x1150", mute=True, speed=4.0, lang=lang,
                             configure_logging=False, data_dir=sys.argv[1])).build()
    k = ctx.kiosk
    ctx.session.flow.cfg.quiz_every = 1
    sizes, texts = {}, {}
    state = {"loops": 0, "last": k.mode}
    def on_mode():
        if state["last"] == "goodbye" and k.mode == "attract":
            state["loops"] += 1
        state["last"] = k.mode
    k.modeChanged.connect(on_mode)
    def sample():
        for rec in probe(ctx, names):
            if rec["effective"] < 0.5:
                continue
            for t in rec["texts"]:
                if t["name"] == "biSecondary":  # the other language's line, smaller by design
                    continue
                name = rec["name"]
                if name not in sizes or t["px"] < sizes[name]:
                    sizes[name], texts[name] = t["px"], t["text"]
        return state["loops"] >= 3
    t0 = time.monotonic()
    while time.monotonic() - t0 < float(sys.argv[2]) - 30 and not sample():
        spin(0.25)
    rep.update(sizes=sizes, texts=texts, loops=state["loops"], modes=ctx.modes_seen)
ctx.shutdown()
ctx.release()
rep["qt_warnings"] = qt_messages
print("REPORT " + json.dumps(rep, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


def _run(tmp_path: Path, mode: str, lang: str, touch: bool = False, names: tuple[str, ...] = (),
         watchdog_s: float = 120.0) -> dict:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), str(watchdog_s), mode, lang,
                           "1" if touch else "0", ",".join(names)], cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=watchdog_s + 30)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
    return json.loads(lines[-1][len("REPORT "):])


@pytest.mark.parametrize("touch", [False, True])
def test_the_tap_hint_needs_a_touch_screen_and_outlasts_the_empty_zone(tmp_path, touch):
    rep = _run(tmp_path, "touch", "ko", touch=touch)
    assert rep["join"] and rep["shell_has_touch"] == touch
    assert rep["pill_visible"] == touch
    if touch:
        assert rep["shown_after_empty"] >= 2.9, rep
    else:
        assert rep["shown_after_empty"] == 0.0
    assert rep["qt_warnings"] == [], rep["qt_warnings"]


#: Instructions a visitor must act on (V8), by objectName.
INSTRUCTIONS = ("menuHint", "joinGestureSub", "approachSub", "quizHow", "quizHowPose", "quizHowPoint", "wallRule",
                "duelReach", "noticeBadge", "surveySkip")


@pytest.mark.parametrize("lang,floor", [("ko", 72), ("en", 80)])
def test_instructions_are_at_least_the_instruction_size(tmp_path, lang, floor):
    rep = _run(tmp_path, "sizes", lang, names=INSTRUCTIONS, watchdog_s=330.0)
    seen = rep["sizes"]
    small = {k: (v, rep["texts"][k]) for k, v in seen.items() if v < floor - 0.5}
    assert small == {}, small
    # what the tour shows of them (the approach screen is passed through too quickly to be sure of)
    assert {"menuHint", "joinGestureSub", "quizHow", "quizHowPoint", "wallRule", "duelReach", "noticeBadge",
            "surveySkip"} <= set(seen), sorted(seen)
    assert rep["qt_warnings"] == [], rep["qt_warnings"]
