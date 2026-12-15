"""The administrator area in the real application, headless (offscreen platform, software scene graph, muted), against
the simulator: the PIN pad opens it, every page loads without a single Qt / QML warning on the tower and on a
landscape monitor, every visible string follows the language (no Hangul left in English), the main actions work end
to end (zone, setting, calibration, library, KPI report, test recording), and leaving returns to attract, locked.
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
import json, logging, os, re, sys, threading, time
threading.Timer(float(sys.argv[3]), lambda: os._exit(9)).start()
from pathlib import Path
from posekiosk.core.security import hash_pin
data = Path(sys.argv[1])
(data / "config.json").write_text(json.dumps({"app": {"admin_pin_hash": hash_pin("2468", iterations=1000),
                                                       "admin_pin_must_change": False}}), encoding="utf-8")
from PySide6.QtCore import Q_RETURN_ARG, QCoreApplication, QEventLoop, QMetaObject, Qt, QUrl
from PySide6.QtQml import QQmlComponent
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

HANGUL = re.compile("[ᄀ-ᇿ㄰-㆏가-힣]")

# The visible strings are collected on the QML side: with PySide6 6.12 the Python wrappers of QML-created items
# (the content item, findChild results) can go stale after a few page switches although the items are alive, so a
# Python-side tree walk would silently see nothing. Only this probe item, owned by Python, crosses the boundary.
PROBE = b'''
import QtQuick
Item {
    function walk(item, opacity, out) {
        if (!item || !item.visible)
            return
        opacity *= item.opacity
        if (opacity < 0.05)
            return
        if (typeof item.text === "string" && item.truncated !== undefined && item.text.trim().length)
            out.push(item.text.trim())
        for (let i = 0; i < item.children.length; i++)
            walk(item.children[i], opacity, out)
    }
    function collect() { const out = []; walk(parent, 1.0, out); return JSON.stringify(out) }
}
'''

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until is not None else True

def visible_texts():
    raw = QMetaObject.invokeMethod(probe, "collect", Qt.ConnectionType.DirectConnection, Q_RETURN_ARG("QVariant"))
    return json.loads(raw) if isinstance(raw, str) else []

class Capture(logging.Handler):
    # mode switches (the visitor flow may move on from attract at once: the tour has people in the zone) and any
    # Python warning raised anywhere in the application while the administrator works
    def __init__(self):
        super().__init__(logging.INFO)
        self.modes, self.problems = [], []
    def emit(self, record):
        message = record.getMessage()
        if record.levelno >= logging.WARNING:
            self.problems.append(f"{record.name}: {message}")
        elif record.name == "posekiosk.app.state" and message.startswith("mode "):
            self.modes.append(message[5:])

capture = Capture()
logging.getLogger("posekiosk").addHandler(capture)
logging.getLogger("posekiosk.app.state").setLevel(logging.INFO)

ctx = AppContext(Options(sim="tour", preview=sys.argv[2], mute=True, speed=1.0, configure_logging=False,
                         data_dir=str(data))).build()
k, adm = ctx.kiosk, ctx.admin
component = QQmlComponent(ctx.engine)
component.setData(PROBE, QUrl.fromLocalFile(str(data / "probe.qml")))
probe = component.create()
assert probe is not None, component.errorString()
probe.setParentItem(ctx.window.contentItem())
report = {"fallback_ui": ctx.fallback_ui, "pages": {}, "actions": {}}
spin(8, lambda: k.exercises and k.engineConnected)
k.go("admin")
spin(4.0, lambda: any("PIN" in t for t in visible_texts()))  # after the cross-fade
report["pin_stage"] = adm.pin.stage
report["pin_texts"] = visible_texts()
for d in "1111":
    adm.pin.press(d)
adm.pin.submit()
spin(5, lambda: adm.pin.message == "admin.pin.wrong")
report["wrong"] = [adm.pin.stage, adm.pin.message, adm.pin.args.get("n")]
for d in "2468":
    adm.pin.press(d)
adm.pin.submit()
report["unlocked"] = spin(10, lambda: adm.unlocked)
report["kiosk_unlocked"] = k.adminUnlocked
other = ctx.i18n.tl("en", "app.other_language_name")
for page in ("dashboard", "camera", "zone", "library", "courses", "settings", "data", "diagnostics"):
    adm.setPage(page)
    spin(2.5 if page in ("library", "data", "dashboard") else 1.5)
    ko = visible_texts()
    k.setLanguage("en")
    spin(0.6)
    en = visible_texts()
    k.setLanguage("ko")
    spin(0.4)
    report["pages"][page] = {"ko": len(ko), "en": len(en), "ko_hangul": sum(1 for t in ko if HANGUL.search(t)),
                             "hangul_in_en": [t for t in en if HANGUL.search(t) and t != other],
                             "changed": ko != en, "mode": k.mode, "unlocked": adm.unlocked, "page": adm.page}
# ---- actions
a = report["actions"]
adm.setPage("zone"); spin(0.5)
adm.zone.preset("one")
adm.zone.apply()
spin(3, lambda: not adm.zone.applying)
a["zone"] = [ctx.config.get("zone.x_max"), ctx.config.get("zone.distance_max"), dict(k.zone), adm.zone.dirty]
adm.settings.setValue("scoring.difficulty_scale", 1.2)
a["setting"] = [ctx.config.get("scoring.difficulty_scale"), adm.settings.message.get("key")]
adm.setPage("camera"); spin(0.5)
adm.camera.calibStart()
spin(6, lambda: adm.camera.wizard.get("progress", {}).get("samples", 0) > 0)
a["calib"] = [adm.camera.wizard.get("stage"), adm.camera.wizard.get("progress", {}).get("samples", 0)]
adm.camera.calibCancel()
a["calib_after_cancel"] = adm.camera.wizard.get("stage")
adm.setPage("library"); spin(2.5, lambda: adm.library.items)
a["library"] = [len(adm.library.items), bool(adm.library.preview.get("goal") is not None)]
adm.setPage("data"); spin(4, lambda: adm.data.kpis)
a["kpis"] = [r["status"] for r in adm.data.kpis]
adm.setPage("diagnostics"); spin(0.5)
adm.diag.recordStart(False)
spin(3, lambda: adm.diag.recording.get("active"))
path = adm.diag.recording.get("path", "")
spin(0.8)
adm.diag.recordStop()
spin(3, lambda: not adm.diag.recording.get("active"))
a["recording"] = [bool(path) and Path(path).is_dir(), adm.diag.recording.get("lastPath") == path]
# ---- leaving: back to attract, locked; the PIN pad comes back next time
seen = len(capture.modes)
adm.leave()
spin(1.0)
report["after_leave"] = [capture.modes[seen:seen + 1], adm.unlocked, k.adminUnlocked]
k.go("admin")
spin(0.8)
report["reopen_stage"] = adm.pin.stage
# ---- the Pose Studio (and its photo picker) without the PIN: any way in leads back to the PIN pad
k.go("attract")
spin(0.3)
k.go("studio")
spin(1.0, lambda: k.mode == "admin")
report["studio_locked"] = [k.mode, adm.unlocked, k.adminUnlocked, adm.pin.stage]
k.go("attract")
spin(0.3)
report["qt_warnings"] = qt_messages
report["qt_counts"] = qt_message_counts
report["log_problems"] = capture.problems
ctx.shutdown()
ctx.release()
report["threads"] = [t.name for t in threading.enumerate() if t.name.startswith("posekiosk")]
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


def _run(tmp_path: Path, size: str) -> dict:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), size, "150"], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}"
    return json.loads(lines[-1][len("REPORT "):])


ZONE_DRIVER = r"""
import json, sys
from tests.app.admin.drive import boot, report
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

app = boot(sys.argv[1], size="1337x3840")
adm = app.admin
app.spin(4.0, lambda: app.kiosk.exercises)
app.unlock()
adm.setPage("zone")
app.spin(2.5)
SCROLL = r'''(function (reset) {
    function tn(o) { const s = String(o); const i = s.indexOf("("); return i > 0 ? s.substring(0, i) : s }
    function walk(it) {
        if (!it || !it.visible) return null
        if (tn(it).indexOf("QQuickFlickable") === 0 && it.contentHeight > it.height + 50) return it
        for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i]); if (r) return r }
        return null
    }
    const f = walk(contentItem)
    if (!f) return -1
    if (reset) f.contentY = 0
    return f.contentY
})(%s)'''
device = QTest.createTouchDevice()

def zone():
    z = adm.zone.draft
    return {k: round(float(z[k]), 3) for k in ("xMin", "xMax", "dMin", "dMax")}

def gesture(kind, x, y, dx, dy):
    steps = 12
    if kind == "mouse":
        QTest.mousePress(app.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(int(x), int(y)))
        app.spin(0.05)
        for i in range(1, steps + 1):
            QTest.mouseMove(app.window, QPoint(int(x + dx * i / steps), int(y + dy * i / steps)))
            app.spin(0.03)
        QTest.mouseRelease(app.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                           QPoint(int(x + dx), int(y + dy)))
    else:
        QTest.touchEvent(app.window, device).press(0, QPoint(int(x), int(y)), app.window).commit()
        app.spin(0.05)
        for i in range(1, steps + 1):
            QTest.touchEvent(app.window, device).move(0, QPoint(int(x + dx * i / steps), int(y + dy * i / steps)),
                                                      app.window).commit()
            app.spin(0.03)
        QTest.touchEvent(app.window, device).release(0, QPoint(int(x + dx), int(y + dy)), app.window).commit()
    app.spin(0.6)

MOVES = {"left": (-120, 0), "right": (120, 0), "near": (0, -80), "far": (0, 120), "near_left": (-90, -70),
         "near_right": (90, -70), "far_left": (-90, 110), "far_right": (90, 110)}
out = {"handles": [], "body": []}
for kind in ("mouse", "touch"):
    for h, (dx, dy) in MOVES.items():
        app.js(SCROLL % "true")
        adm.zone.revert()
        app.spin(0.5)
        info = app.find("zoneHandle_" + h)
        before = zone()
        gesture(kind, info["x"], info["y"], dx, dy)
        after = zone()
        out["handles"].append({"kind": kind, "handle": h, "found": bool(info),
                               "changed": sorted(k for k in before if abs(after[k] - before[k]) > 1e-6),
                               "scroll": app.js(SCROLL % "false")})
    # the body: a press well inside the zone moves the whole rectangle
    app.js(SCROLL % "true")
    adm.zone.revert()
    app.spin(0.5)
    a, b = app.find("zoneHandle_near_left"), app.find("zoneHandle_far_right")
    before = zone()
    gesture(kind, (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2, 100, 60)
    after = zone()
    out["body"].append({"kind": kind, "changed": sorted(k for k in before if abs(after[k] - before[k]) > 1e-6),
                        "width_kept": abs((after["xMax"] - after["xMin"]) - (before["xMax"] - before["xMin"])) < 1e-6,
                        "depth_kept": abs((after["dMax"] - after["dMin"]) - (before["dMax"] - before["dMin"])) < 1e-6})
adm.zone.revert()
app.close()
report(out)
"""

EXPECTED_EDGES = {"left": ["xMax"], "right": ["xMin"], "near": ["dMin"], "far": ["dMax"],
                  "near_left": ["dMin", "xMax"], "near_right": ["dMin", "xMin"], "far_left": ["dMax", "xMax"],
                  "far_right": ["dMax", "xMin"]}


def test_zone_map_handles_resize_and_the_body_moves(tmp_path):
    """Each of the 8 play-zone handles, dragged by mouse and by touch from the centre of its drawn pill, changes only
    its own edge(s) (on the mirrored map the screen's left edge is the visitor's left, x max) and never scrolls the
    page; a drag inside the zone moves the whole rectangle and keeps its size."""
    from tests.app.admin.drive import run_driver

    r = run_driver(ZONE_DRIVER, tmp_path)
    assert len(r["handles"]) == 16
    for h in r["handles"]:
        assert h["found"], h
        assert h["changed"] == EXPECTED_EDGES[h["handle"]], h
        assert h["scroll"] in (0, -1), h
    for b in r["body"]:
        assert b["changed"] == ["dMax", "dMin", "xMax", "xMin"] and b["width_kept"] and b["depth_kept"], b
    assert r["qt_warnings"] == [], r["qt_warnings"]


@pytest.mark.parametrize("size", ["400x1150", "1600x900"], ids=["tower", "landscape"])
def test_admin_area_end_to_end(tmp_path, size):
    r = _run(tmp_path, size)
    assert not r["fallback_ui"]
    assert r["qt_warnings"] == [], r["qt_warnings"]
    assert r["qt_counts"]["critical"] == 0 and r["qt_counts"]["fatal"] == 0
    # no Python warning anywhere in the application, except the ones the deliberate wrong PIN and the locked studio
    # must cause
    expected = ("wrong administrator PIN", "Pose Studio was opened while the admin area is locked")
    assert [p for p in r["log_problems"] if not any(e in p for e in expected)] == [], r["log_problems"]
    assert len(r["log_problems"]) == 2, r["log_problems"]
    # entry
    assert r["pin_stage"] == "enter" and any("PIN" in t for t in r["pin_texts"]), r["pin_texts"]
    assert r["wrong"] == ["enter", "admin.pin.wrong", 4]
    assert r["unlocked"] and r["kiosk_unlocked"]
    # pages: content in Korean, all of it switches to English
    for page, p in r["pages"].items():
        assert p["ko"] > 5 and p["ko_hangul"] > 3, (page, p["mode"], p["unlocked"], p["page"], p)
        assert p["changed"], page
        assert p["hangul_in_en"] == [], (page, p["hangul_in_en"])
    # actions
    a = r["actions"]
    x_max, d_max, kiosk_zone, dirty = a["zone"]
    assert x_max == pytest.approx(0.7) and d_max == pytest.approx(3.0) and not dirty
    assert kiosk_zone["xMax"] == pytest.approx(0.7) and kiosk_zone["zMin"] == pytest.approx(-3.0)
    assert a["setting"] == [pytest.approx(1.2), "admin.set.msg.saved"]
    assert a["calib"][0] == "collecting" and a["calib_after_cancel"] == "idle"
    assert a["library"][0] > 3 and a["library"][1]
    assert len(a["kpis"]) == 5 and set(a["kpis"]) <= {"pass", "fail", "insufficient"}
    assert a["recording"] == [True, True]
    # leaving
    assert r["after_leave"] == [["admin -> attract"], False, False]
    assert r["reopen_stage"] == "enter"
    assert r["studio_locked"] == ["admin", False, False, "enter"]
    assert r["threads"] == [], r["threads"]
