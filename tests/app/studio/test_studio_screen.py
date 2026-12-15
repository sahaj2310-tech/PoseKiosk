"""The Pose Studio inside the real application, headless: the studio screen loads with no QML warning, every studio QML
file compiles on its own, and one complete exercise is authored end to end against the simulator - new exercise ->
two key poses shaped by dragging handles, snapping and angles -> timeline (move / hold, repetitions, sides) -> compile
report from the simulator -> play preview -> "capture my pose" -> "try it" with the real runner -> save with version
history -> reopen from the library, identical -> the earlier-versions sheet -> a pose from a photo through the
simulator's ``pose_from_image`` (the photo sheet fits its content; nothing is written next to the photo).

The application runs in a child process (QML type registration and the QGuiApplication are process-wide) on the
offscreen platform with the software scene graph, muted.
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
threading.Timer(150, lambda: os._exit(9)).start()          # watchdog: never hang the test run
sys.path.insert(0, sys.argv[2])
import numpy as np
from PySide6.QtCore import QCoreApplication, QPointF
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

ctx = AppContext(Options(sim="studio", preview="1337x3840", mute=True, configure_logging=False, show=False,
                         rotate="0", mode="studio", data_dir=sys.argv[1])).build()
report = {"fallback_ui": ctx.fallback_ui, "steps": []}

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return bool(until()) if until is not None else True

def find(name):
    stack = [ctx.window.contentItem()]
    while stack:
        it = stack.pop()
        if it.objectName() == name:
            return it
        stack.extend(it.childItems())
    return None

def step(name, ok, **extra):
    report["steps"].append(dict(name=name, ok=bool(ok), **extra))

from posekiosk.app import studio as studio_pkg
from posekiosk.kinematics import ik
from posekiosk.core.skeleton_def import JOINT_INDEX
S = studio_pkg.controller
K = ctx.kiosk
step("registered", S is not None and getattr(ctx, "studio", None) is S)

# every studio QML file compiles on its own
sys.path.insert(0, os.path.join(sys.argv[2], "tests", "app", "studio"))
from PySide6.QtCore import QUrl
from PySide6.QtQml import QQmlComponent
qml_dir = os.path.join(sys.argv[2], "posekiosk", "app", "studio", "qml")
errors = {}
for name in sorted(os.listdir(qml_dir)):
    if name.endswith(".qml"):
        comp = QQmlComponent(ctx.engine, QUrl.fromLocalFile(os.path.join(qml_dir, name)))
        if comp.errors():
            errors[name] = [e.toString() for e in comp.errors()]
step("qml_compiles", not errors, errors=errors)

spin(1.5)
step("screen", find("studioRoot") is not None and find("studioFigure") is not None and K.mode == "studio")
stage = find("studioFigure")

# ---------------------------------------------------------------- new exercise, key pose 1
S.newExercise("hold")
spin(0.3)
step("new", S.hasDocument and S.beatCount == 3 and S.selectedBeat == 1 and not S.dirty)

def drag(handle, dx, dy):
    p = stage.handlePositions[handle]
    stage.handlePressed.emit(handle)
    for k in np.linspace(0.0, 1.0, 8):
        o, d = stage.pointer_ray(QPointF(p.x() + k * dx, p.y() + k * dy))
        stage.handleDragged.emit(handle, o, d)
        spin(0.02)
    stage.handleReleased.emit(handle)
    spin(0.05)

S.selectHandle("l_wrist")
drag("l_wrist", 0.0, -420.0)            # raise the left hand
q = S.document().pose().quat
lw = ik.body_frames(S.document().pose()).pos[JOINT_INDEX["l_wrist"]]
step("drag_hand", lw[1] > 0.75 and np.allclose(q[JOINT_INDEX["r_shoulder"]], (1, 0, 0, 0)) and len(S.document().history) == 1)
S.selectHandle("r_wrist")
S.snapHand("hip")
S.setAngle("neck", "lateral", 20.0)
step("pose1", S.canUndo and S.dirty)

# ---------------------------------------------------------------- key pose 2 and the timeline
S.addBeat()                              # a copy of pose 1 as the next key
S.selectHandle("chest")
drag("chest", 160.0, 40.0)              # bend the trunk sideways
S.setMoveSeconds(2, 2.5)
S.setHoldSeconds(2, 4)
S.addReturn()
S.setRepetitions(2)
S.setSides("alternate")
step("timeline", S.beatCount == 4 and S.repetitions == 2 and S.sides == "alternate"
     and S.beats[2]["holdS"] == 4 and S.beats[3]["returns"])

# ---------------------------------------------------------------- compile report from the simulator
ok = spin(10.0, lambda: S.report.get("state") == "ready")
rep = S.report
step("report", ok and rep.get("ok") and not rep.get("nominal") and len(rep.get("elements", [])) > 0,
     facing=rep.get("facingDeg"), warnings=[w.get("variant") for w in rep.get("warnings", [])])

# ---------------------------------------------------------------- play preview
S.play()
spin(0.8)
step("play", S.playing and S.playBeat >= 0)
S.stopPlay()

# ---------------------------------------------------------------- capture my pose (the simulated admin's pose)
spin(0.5)
S.selectBeat(1)
before = S.document().pose().quat.copy()
S.startCapture()
S.capture()
ok = spin(8.0, lambda: S.captureState in ("idle", "error"))
step("capture", ok and S.captureState == "idle" and not np.allclose(S.document().pose().quat, before),
     state=S.captureState, msg=S.captureMessage)
S.undo()                                 # back to the hand-made pose 1
step("capture_undo", np.allclose(S.document().pose().quat, before, atol=1e-6))

# ---------------------------------------------------------------- try it on the live mirror
S.tryIt()
ok = spin(15.0, lambda: S.tryState == "running" and K.runner0.active)
spin(1.0)
step("try", ok and S.trying and K.mode == "studio", state=S.tryState, score=float(K.runner0.score))
S.stopTry()
spin(0.3)
step("try_back", not S.trying and not K.runner0.active or not S.trying)

# ---------------------------------------------------------------- save, then reopen
S.setName("ko", "옆으로 손 뻗기")
S.setName("en", "Side reach")
S.setCategory("trunk")
S.setAbout("ko", "옆구리를 늘려요.")
S.setAbout("en", "Stretches the side of the trunk.")
S.setCue("start", "ko", "천천히 시작해요")
S.setCue("start", "en", "Start slowly")
state = S.document().state
ok = S.save() and spin(8.0, lambda: not S.saving)
path = os.path.join(sys.argv[1], "library", "side_reach.exercise.json")
step("save", ok and S.isSaved and not S.dirty and os.path.isfile(path), error=S.saveError, id=S.exerciseId)
S.setHoldSeconds(2, 6)
S.save()
spin(8.0, lambda: not S.saving)
hist = os.path.join(sys.argv[1], "library", ".history", "side_reach")
step("history", os.path.isdir(hist) and len(os.listdir(hist)) == 1)

S.closeDocument()
step("closed", not S.hasDocument and S.homeVisible)
S.openExercise("side_reach")
spin(0.3)
d = S.document().state
same = [b.key for b in d.beats] == [b.key for b in state.beats] and d.sides == "alternate" and d.repetitions == 2
poses_close = all(float(np.abs(d.key_pose(k).quat - state.key_pose(k).quat).max()) < 2e-3 or
                  float(np.abs(d.key_pose(k).quat + state.key_pose(k).quat).max()) < 2e-3 for k, _ in state.keys)
step("reopen", same and poses_close and S.beats[2]["holdS"] == 6 and S.nameEn == "Side reach" and S.isSaved,
     beats=[b["key"] for b in S.beats])
with open(path, encoding="utf-8") as fh:
    doc = json.load(fh)
step("file", doc["id"] == "side_reach" and doc["sides"] == "alternate" and doc["cues"]["start"]["ko"] == "천천히 시작해요")

# ---------------------------------------------------------------- the earlier versions and a pose from a photo
root = find("studioRoot")
root.setProperty("versionsFor", S.exerciseId)
root.setProperty("versionsOpen", True)
ok = spin(5.0, lambda: not S.versionsLoading and len(S.versions) == 1)
spin(0.5)
step("versions_sheet", ok and find("restoreButton") is not None, versions=len(S.versions))
root.setProperty("versionsOpen", False)
spin(0.5)
from PySide6.QtGui import QColor, QImage, QPainter
pics = os.environ["POSEKIOSK_PHOTO_DIRS"]
img = QImage(300, 400, QImage.Format.Format_RGB32)
img.fill(QColor(40, 60, 80))
painter = QPainter(img)
painter.fillRect(100, 60, 100, 300, QColor(220, 180, 150))
painter.end()
img.save(os.path.join(pics, "me.png"))
root.setProperty("photoOpen", True)
ok = spin(5.0, lambda: len(S.photoFiles) == 1)
beats = S.beatCount
S.importPhoto(os.path.join(pics, "me.png"))
ok2 = spin(10.0, lambda: S.photoState in ("done", "error"))
spin(0.8)
frame = find("photoSheet").property("frame")
preview = S.photoState == "done" and S.beatCount == beats  # the pose is shown first, not added
used = S.usePhoto() and S.beatCount == beats + 1
step("photo_sheet", ok and ok2 and preview and used
     and 600 <= frame.height() and 400 <= frame.y() and frame.y() + frame.height() <= 3000,
     state=S.photoState, msg=S.photoMessage, frame_y=frame.y(), frame_h=frame.height())
root.setProperty("photoOpen", False)
spin(0.5)
step("photo_nothing_kept", sorted(os.listdir(pics)) == ["me.png"])

# switching the language re-renders without warnings
K.setLanguage("en")
spin(0.5)
K.setLanguage("ko")
spin(0.5)

report["qt_warnings"] = qt_messages
report["qt_counts"] = qt_message_counts
ctx.shutdown()
ctx.release()
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


LEAVE_DRIVER = r"""
import json, os, sys, threading, time
threading.Timer(150, lambda: os._exit(9)).start()
sys.path.insert(0, sys.argv[2])
from pathlib import Path
from posekiosk.core.security import hash_pin
data = Path(sys.argv[1])
(data / "config.json").write_text(json.dumps({"app": {"admin_pin_hash": hash_pin("2468", iterations=1000),
                                                       "admin_pin_must_change": False}}), encoding="utf-8")
from PySide6.QtCore import QCoreApplication, QEventLoop, QPoint, Qt
from PySide6.QtQml import QQmlExpression
from PySide6.QtTest import QTest
from posekiosk.app.application import AppContext, Options, qt_messages

ctx = AppContext(Options(sim="studio", preview="1337x3840", mute=True, configure_logging=False, show=False,
                         rotate="0", data_dir=str(data), lang=sys.argv[3])).build()
ctx.window.show()
ctx.window.requestActivate()
report = {"steps": []}

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until is not None else True

def js(code):
    e = QQmlExpression(ctx.engine.rootContext(), ctx.window, code)
    v = e.evaluate()
    if e.hasError():
        report.setdefault("js_errors", []).append(e.error().toString())
    return v[0] if isinstance(v, tuple) else v

FIND = r'''(function (name) {
    function walk(it) {
        if (!it) return null
        if (it.objectName === name && it.visible) return it
        for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i]); if (r) return r }
        return null
    }
    function home() {
        function w(it) { if (!it) return null; if (it.objectName === "homeSheet") return it
                         for (let i = 0; i < it.children.length; i++) { const r = w(it.children[i]); if (r) return r }
                         return null }
        return w(contentItem)
    }
    const h = home()
    const it = h ? walk(h) : null
    if (!it) return "{}"
    const p = it.mapToItem(null, it.width / 2, it.height / 2)
    return JSON.stringify({ x: p.x, y: p.y, text: String(it.text || ""), frameY: h.frame.y,
                            frameB: h.frame.y + h.frame.height })
})(%r)'''

from posekiosk.app import studio as studio_pkg
S, K, A = studio_pkg.controller, ctx.kiosk, ctx.admin
spin(3.0)
K.go("admin")
spin(1.0)
for d in "2468":
    A.pin.press(d)
A.pin.submit()
spin(10, lambda: A.unlocked)

def enter():
    S.open("")
    A.openStudio()
    return spin(3.0, lambda: K.mode == "studio" and S.homeVisible) and spin(0.6)

ok = enter()
info = json.loads(js(FIND % "sheetClose"))
report["start"] = {"mode": K.mode, "hasDoc": S.hasDocument, "home": S.homeVisible, "button": info}
QTest.mouseClick(ctx.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                 QPoint(int(info.get("x", 0)), int(info.get("y", 0))))
report["steps"].append(["back_button", ok and spin(2.0, lambda: K.mode == "admin"), K.mode])
ok = enter()
QTest.keyClick(ctx.window, Qt.Key.Key_Escape)
report["steps"].append(["escape", ok and spin(2.0, lambda: K.mode == "admin"), K.mode])
ok = enter()
QTest.mouseClick(ctx.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                 QPoint(668, int(info.get("frameY", 400)) // 2))
report["steps"].append(["backdrop", ok and spin(2.0, lambda: K.mode == "admin"), K.mode])
# with a document open, the same button only closes the sheet (back to the open exercise)
S.openExercise("standing_side_bend")
A.openStudio()
spin(1.5)
S.showHome()
spin(0.8)
doc_info = json.loads(js(FIND % "sheetClose"))
QTest.keyClick(ctx.window, Qt.Key.Key_Escape)
spin(0.8)
report["steps"].append(["escape_with_document", K.mode == "studio" and not S.homeVisible and S.hasDocument
                        and doc_info.get("text", "") != info.get("text", ""), K.mode])
report["qt_warnings"] = qt_messages
ctx.shutdown()
ctx.release()
print("REPORT " + json.dumps(report, ensure_ascii=False))
sys.stdout.flush()
os._exit(0)
"""


def _run_driver(driver: str, tmp_path: Path, *args: str, timeout: int = 180) -> dict:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT),
               PYTHONIOENCODING="utf-8", QT_ENABLE_HIGHDPI_SCALING="0", QSG_RENDER_LOOP="basic")
    done = subprocess.run([sys.executable, "-c", driver, str(tmp_path), str(ROOT), *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-4000:]}"
    return json.loads(lines[-1][len("REPORT "):])


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_the_start_sheet_always_leads_back_to_the_admin_area(tmp_path, lang):
    """Studio.open('') shows the start sheet with nothing open: its labelled back button, Escape and a tap on the
    dimmed backdrop all return to the administrator area (kiosk mode 'admin'); with a document open they only close
    the sheet."""
    r = _run_driver(LEAVE_DRIVER, tmp_path, lang)
    start = r["start"]
    assert start["mode"] == "studio" and not start["hasDoc"] and start["home"], start
    expected = {"ko": "관리자 화면으로", "en": "Back to admin"}[lang]
    assert start["button"].get("text") == expected, (start, r.get("js_errors"))
    assert 400 <= start["button"]["frameY"] and start["button"]["frameB"] <= 3000, start
    failed = [s for s in r["steps"] if not s[1]]
    assert not failed, r["steps"]
    assert not r.get("js_errors"), r.get("js_errors")
    assert r["qt_warnings"] == [], r["qt_warnings"]


IDLE_DRIVER = r"""
import json, os, sys, time
from pathlib import Path
from tests.app.admin.drive import boot, report
from posekiosk.app import studio as studio_pkg

app = boot(sys.argv[1], sim="studio", size="1337x3840", lang=sys.argv[3], overrides=["app.admin_idle_timeout_s=30"])
S, K, A = studio_pkg.controller, app.kiosk, app.admin
app.spin(3.0)
app.unlock()
out = {"limit": A._idle_limit}
S.openExercise("standing_side_bend")
A.openStudio()
app.spin(2.0, lambda: K.mode == "studio")
# clean studio: the closing-soon pill shows its countdown; "keep working" resets it
A._last_input = time.monotonic() - 20          # 10 s left of 30
app.spin(2.5, lambda: A.idleLeft >= 0)
app.spin(0.5)
pill = app.find("studioIdlePill")
stay = app.find("studioIdleStay")
out["clean_pill"] = [A.idleLeft, bool(pill), 400 <= pill.get("y", 0) <= 3000, stay.get("text", "")]
app.click(stay["x"], stay["y"])
app.spin(1.5)
out["after_stay"] = [A.idleLeft, bool(app.find("studioIdlePill")), K.mode]
# dirty studio: well past 30 s the area stays open (it waits up to 10 minutes) ...
S.mirrorFlip()
app.spin(0.3)
A._last_input = time.monotonic() - 45
app.spin(2.5)
out["dirty_wait"] = [K.mode, A.unlocked, S.dirty, A.idleLeft]
# ... and when it finally closes, a recovery copy of the unsaved exercise is kept
A._last_input = time.monotonic() - 700
app.spin(3.0, lambda: not A.unlocked)
rec = Path(sys.argv[1]) / "library" / ".recovery"
files = sorted(p.name for p in rec.glob("*.json")) if rec.is_dir() else []
out["dirty_closed"] = [A.unlocked, K.mode not in ("admin", "studio"), S.dirty, files]
if files:
    out["recovery_ok"] = json.loads((rec / files[0]).read_text(encoding="utf-8")).get("id") == "standing_side_bend"
app.close()
report(out)
"""


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_the_studio_warns_before_the_admin_idle_close(tmp_path, lang):
    """app.admin_idle_timeout_s = 30: with a clean exercise the closing-soon pill shows in the studio at idleLeft <= 15
    and 'Keep working' resets the countdown; with unsaved changes the area stays open past 30 s, and when it finally
    closes a recovery copy is kept (the document also stays open in memory)."""
    from tests.app.admin.drive import run_driver

    r = run_driver(IDLE_DRIVER, tmp_path, lang)
    assert r["limit"] == 30
    left, pill, in_band, stay_text = r["clean_pill"]
    assert 0 <= left <= 15 and pill and in_band, r["clean_pill"]
    assert stay_text == {"ko": "계속하기", "en": "Keep working"}[lang]
    assert r["after_stay"] == [-1, False, "studio"], r["after_stay"]
    assert r["dirty_wait"] == ["studio", True, True, -1], r["dirty_wait"]
    unlocked, left_area, dirty, files = r["dirty_closed"]
    assert not unlocked and left_area and dirty and len(files) == 1, r["dirty_closed"]
    assert r.get("recovery_ok"), r
    assert r["qt_warnings"] == [], r["qt_warnings"]


NAMES_DRIVER = r"""
import json, sys
from tests.app.admin.drive import boot, report
from posekiosk.app import studio as studio_pkg
from posekiosk.app.studio import library

app = boot(sys.argv[1], sim="studio", size="1337x3840", lang=sys.argv[3], mode="studio")
S, K = studio_pkg.controller, app.kiosk
app.spin(2.0)
NAME_JS = r'''(function () {
    function find(it) { if (!it) return null; if (it.objectName === "studioName" && it.visible) return it
        for (let i = 0; i < it.children.length; i++) { const r = find(it.children[i]); if (r) return r } return null }
    const n = find(contentItem)
    if (!n) return "{}"
    const p = n.mapToItem(null, 0, 0)
    return JSON.stringify({ text: n.text, truncated: n.truncated, lines: n.lineCount, px: n.font.pixelSize, y: p.y })
})()'''
# every visible studio button (ToolButton: it has `tooltip` and `iconSize`) must have a name: its text or tooltip
A11Y_JS = r'''(function () {
    const out = []
    function walk(it, op) {
        if (!it || !it.visible) return
        op *= it.opacity
        if (op < 0.05) return
        if (it.tooltip !== undefined && it.iconSize !== undefined && it.autoRepeat !== undefined) {
            const name = String(it.text || "") || String(it.tooltip || "")
            if (!name.trim()) out.push(String(it.icon) + "@" + Math.round(it.mapToItem(null, 0, 0).y))
        }
        for (let i = 0; i < it.children.length; i++) walk(it.children[i], op)
    }
    walk(contentItem, 1)
    return JSON.stringify(out)
})()'''
out = {"names": [], "unnamed": {}}
out["unnamed"]["home"] = json.loads(app.js(A11Y_JS))
for e in library.list_entries():
    if not e.builtin:
        continue
    S.openExercise(e.id)
    S.hideHome()
    app.spin(0.35)
    info = json.loads(app.js(NAME_JS))
    out["names"].append(dict(info, id=e.id))
S.selectHandle("l_wrist")
app.spin(0.8)
out["unnamed"]["edit"] = json.loads(app.js(A11Y_JS))
root = None
app.js('''(function () { function f(it) { if (!it) return null; if (it.objectName === "studioRoot") return it
    for (let i = 0; i < it.children.length; i++) { const r = f(it.children[i]); if (r) return r } return null }
    f(contentItem).numbersOpen = true })()''')
app.spin(1.2)
out["unnamed"]["numbers"] = json.loads(app.js(A11Y_JS))
app.close()
report(out)
"""


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_studio_header_names_fit_and_every_button_has_a_name(tmp_path, lang):
    """The 18 built-in exercise names are never cut in the tower header (one line at 66, or two lines at 48), the
    name sits in the reach band, and no visible studio button lacks an accessible name (text or tooltip)."""
    from tests.app.admin.drive import run_driver

    r = run_driver(NAMES_DRIVER, tmp_path, lang)
    assert len(r["names"]) >= 18, len(r["names"])
    for n in r["names"]:
        assert n.get("text") and not n["truncated"], n
        assert (n["px"] == 66 and n["lines"] == 1) or (n["px"] == 48 and n["lines"] <= 2), n
        assert n["y"] >= 330, n
    assert r["unnamed"] == {"home": [], "edit": [], "numbers": []}, r["unnamed"]
    assert r["qt_warnings"] == [], r["qt_warnings"]


def test_studio_type_is_never_below_the_operator_caption_size():
    """No literal font.pixelSize below 36 (Adm.caption) in the studio's QML (A15)."""
    import re

    small = []
    for path in sorted((ROOT / "posekiosk" / "app" / "studio" / "qml").glob("*.qml")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = re.search(r"font\.pixelSize:\s*(\d+(?:\.\d+)?)\s*(?://.*)?$", line)
            if m and float(m.group(1)) < 36:
                small.append(f"{path.name}:{n}: {line.strip()}")
    assert not small, small



def test_studio_authors_an_exercise_end_to_end_headless(tmp_path):
    pictures = tmp_path / "Pictures"  # the photo picker's only folder (no real photos)
    pictures.mkdir()
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT),
               PYTHONIOENCODING="utf-8", POSEKIOSK_PHOTO_DIRS=str(pictures))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path), str(ROOT)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=200)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-4000:]}"
    report = json.loads(lines[-1][len("REPORT "):])
    assert not report["fallback_ui"]
    failed = [s for s in report["steps"] if not s["ok"]]
    assert not failed, json.dumps(failed, ensure_ascii=False, indent=1)
    names = [s["name"] for s in report["steps"]]
    assert names[-1] == "photo_nothing_kept" and "file" in names and "try" in names and "report" in names
    assert "versions_sheet" in names and "photo_sheet" in names
    assert report["qt_warnings"] == [], report["qt_warnings"]
    assert report["qt_counts"]["critical"] == 0 and report["qt_counts"]["fatal"] == 0
