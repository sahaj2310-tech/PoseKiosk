"""Tests for the Posekiosk QML component library (posekiosk/app/qml/Posekiosk, docs/APP_CONTRACT.md section 3).

The Qt part runs in one child process (this file executed with ``--child``) on the offscreen platform with the software
scene graph, so it needs no GPU, opens nothing on screen and cannot disturb benchmarks; the child instantiates every
component in one QML engine, changes their properties while they animate, and reports per check as JSON:

* every component instantiates with no QML warning (binding loops, type errors, unknown properties ...);
* property changes animate without binding loops;
* DwellTile emits chosen() after the dwell time with a simulated HandCursor - not before - and on a tap;
* KioskCanvas reports the right aspect class and scale for 1337x3840, 1080x1920 and 2560x1440 parents (fixed and
  reflowed surfaces, and rotation);
* MirrorView frames the target with the panel's aspect, honours the 0.6 panel-widths-per-second speed limit and
  letterboxes when the camera cannot provide enough image;
* Theme carries the contract's tokens.

Static checks (no Qt): icon SVG files match the QML path table, no literal user text and no forbidden modules in QML.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
QML_DIR = ROOT / "posekiosk" / "app" / "qml"
MODULE_DIR = QML_DIR / "Posekiosk"
ICON_DIR = ROOT / "posekiosk" / "app" / "assets" / "icons"
FONT_DIR = ROOT / "posekiosk" / "app" / "assets" / "fonts"

CONTRACT_COMPONENTS = (
    "KioskCanvas", "MirrorView", "ScoreRing", "HoldRing", "PhaseBar", "CueBanner", "FacingHint", "VisibilityHint",
    "HandCursor", "DwellTile", "ZoneMap", "PlayerBadge", "TopBar", "StarRow", "Wordmark", "PillButton", "Panel",
    "Countdown", "Toast",
)
HELPER_COMPONENTS = ("Icon", "ThemedText", "DwellArea", "RingArc", "ProgressOutline", "Halo", "ProgressBadge")

# QML snippet (properties inside the component) and the property changes applied while it runs.
SCENES: dict[str, tuple[str, dict[str, Any]]] = {
    "KioskCanvas": ("width: 600; height: 900; Rectangle { width: 400; height: 400 }", {"rotationDeg": 90, "reflow": True}),
    "MirrorView": ("width: 600; height: 900; targetRect: Qt.rect(700, 200, 400, 800)",
                   {"targetRect": ("rect", 1200, 100, 300, 900), "dimOutside": True, "mirrored": False}),
    "ScoreRing": ("width: 500; height: 500; value: 0.3", {"value": 0.93, "known": False}),
    "HoldRing": ("width: 500; height: 500; progress: 0.2; secondsLeft: 8; totalSeconds: 10", {"progress": 1.0, "secondsLeft": 0}),
    "PhaseBar": ("width: 1200; legs: 3; current: 0; phase: 0.3; reps: 1; repsTotal: 5",
                 {"current": 1, "phase": 0.8, "reps": 3, "legs": [{"kind": "move"}, {"kind": "hold"}]}),
    "CueBanner": ("width: 1200; text: 'cue one'; direction: 'up'", {"text": "cue two", "direction": "turn_left"}),
    "FacingHint": ("width: 800; height: 900; radians: false; heading: 10; target: -60", {"heading": -55, "target": 80}),
    "VisibilityHint": ("width: 1000; height: 400; reasonKey: 'visibility.step_back'", {"reasonKey": "visibility.turn_front"}),
    "HandCursor": ("x: 100; y: 100; active: true", {"x": 300, "dwell": 0.5, "active": False}),
    "DwellTile": ("width: 1100; height: 400; title: 'T'; subtitle: 'S'; icon: 'person'; badge: 'B'", {"enabled": False, "width": 520}),
    "ZoneMap": ("width: 1200; height: 800; people: [{trackId: 1, slot: 0, engaged: true, inZone: true, x: 0.2, z: 2.2}]; target: ({x: 0, z: 2})",
                {"people": [{"trackId": 1, "slot": 0, "engaged": True, "inZone": True, "x": -0.4, "z": 2.0},
                            {"trackId": 5, "slot": -1, "engaged": False, "inZone": False, "x": 1.5, "z": 3.3}],
                 "mirrored": False}),
    "PlayerBadge": ("slot: 0; nickname: 'N'", {"slot": 1, "active": False}),
    "TopBar": ("width: 1337; title: 'T'; step: 0; steps: 5", {"title": "U", "step": 3}),
    "StarRow": ("value: 1; count: 3", {"value": 3, "count": 5, "interactive": True}),
    "Wordmark": ("showTagline: true", {"size": 104}),
    "PillButton": ("text: 'Go'; icon: 'arrow'; kind: 'solid'", {"kind": "ghost", "text": ""}),
    "Panel": ("width: 600; height: 300; accent: Theme.aqua; Text { text: 'x' }", {"accentStrength": 0.2}),
    "Countdown": ("width: 400; height: 400; seconds: 2", {"seconds": 1}),
    "Toast": ("width: 1000; text: 'hello'; Component.onCompleted: show('hi', 'success')", {"kind": "warning"}),
    "Icon": ("name: 'star'; size: 96", {"angle": 90, "flipped": True, "name": "turn"}),
    "ThemedText": ("text: 'x'; level: 'lg'", {"level": "numeral", "tabular": True}),
    "DwellArea": ("width: 300; height: 200", {"dwellMs": 600}),
    "RingArc": ("width: 300; height: 300; progress: 0.3", {"progress": 1.0, "glow": False}),
    "ProgressOutline": ("width: 300; height: 200; progress: 0.3", {"progress": 0.95}),
    "Halo": ("width: 300; height: 200", {"strength": 0.3, "spread": 60}),
    "ProgressBadge": ("progress: 0.3; caption: 'cap'; glyph: 'person'", {"progress": 0.9, "done": True, "glyph": "camera"}),
}
# Forms of components added in the frontend product pass (S7), each rendered while it animates.
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    "PhaseBarTime": ("PhaseBar { width: 1200; legs: 3; current: 1; phase: 0.4; timeProgress: 0.3 }",
                     {"timeProgress": 0.8, "frozen": True, "phase": 0.9}),
    "VisibilityHintCompact": ("VisibilityHint { compact: true; width: 900; reasonKey: 'visibility.step_back' }",
                              {"text": "phrase override", "reasonKey": "visibility.turn_front"}),
    "ScoreRingCompact": ("ScoreRing { compact: true; value: 0.4; holdSeconds: 3 }",
                         {"value": 0.9, "holdSeconds": -1, "known": False}),
    "ZoneMapYou": ("ZoneMap { width: 1200; height: 800; youTrackId: 4; people: [{trackId: 4, slot: -1, engaged: false, "
                   "inZone: true, x: 0.2, z: 2.2}]; target: ({x: 0, z: 2}) }", {"youTrackId": -1}),
    "CueBannerTwoLines": ("CueBanner { width: 900; height: 176; text: 'a rather long coaching cue that needs two lines "
                          "to be read at all'; direction: 'up' }", {"maxLines": 1}),
    "WordmarkCentred": ("Wordmark { width: 900; align: 'center'; showTagline: true; size: 104 }", {"align": "right"}),
}


# =========================================================================================================== child
def _child(out_path: str) -> int:  # pragma: no cover - executed in the subprocess
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_QUICK_BACKEND"] = "software"
    os.environ["QT_QPA_FONTDIR"] = str(FONT_DIR)
    os.environ["QML_DISABLE_DISK_CACHE"] = "1"

    from PySide6.QtCore import QMetaObject, QObject, QPointF, QRectF, QUrl, qInstallMessageHandler, Qt, QtMsgType
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlComponent, QQmlEngine
    from PySide6.QtQuick import QQuickItem, QQuickWindow
    from PySide6.QtTest import QTest

    messages: list[str] = []

    def handler(mode: QtMsgType, _ctx: Any, text: str) -> None:
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            messages.append(text)

    qInstallMessageHandler(handler)
    app = QGuiApplication([sys.argv[0]])
    spec = importlib.util.spec_from_file_location("gallery_run", pathlib.Path(__file__).with_name("gallery_run.py"))
    gallery_run = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gallery_run)
    natives = gallery_run.register_standins("ko")

    engine = QQmlEngine()
    engine.addImportPath(str(QML_DIR))
    window = QQuickWindow()
    window.resize(1400, 1400)
    window.show()
    keep: list[Any] = []
    results: dict[str, Any] = {}

    def wait(seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.004)

    def create(qml: str, name: str) -> QObject | None:
        comp = QQmlComponent(engine)
        comp.setData(("import QtQuick\nimport Posekiosk\n" + qml).encode("utf-8"), QUrl(f"file:///{name}.qml"))
        obj = comp.create()
        if obj is None:
            messages.extend(e.toString() for e in comp.errors())
            return None
        if isinstance(obj, QQuickItem):
            obj.setParentItem(window.contentItem())
        keep.extend((comp, obj))
        return obj

    def convert(value: Any) -> Any:
        if isinstance(value, tuple) and value and value[0] == "rect":
            return QRectF(*value[1:])
        return value

    # ------------------------------------------------------------------------------ every component, animated
    created: dict[str, Any] = {}
    for name, (body, _changes) in SCENES.items():
        before = len(messages)
        obj = create(f"{name} {{ {body} }}", f"scene_{name}")
        created[name] = obj
        results[name] = {"created": obj is not None, "warnings": messages[before:]}
    wait(0.45)
    for name, (_body, changes) in SCENES.items():
        obj = created[name]
        if obj is None:
            continue
        for prop, value in changes.items():
            obj.setProperty(prop, convert(value))
    wait(0.9)
    # Attribute warnings to components by file name (warnings raised after creation carry the component's URL).
    for msg in messages:
        for name in SCENES:
            if f"/{name}.qml" in msg or f"scene_{name}.qml" in msg:
                if msg not in results[name]["warnings"]:
                    results[name]["warnings"].append(msg)
    results["_all_warnings"] = list(messages)
    for obj in list(created.values()):
        if isinstance(obj, QQuickItem):
            obj.setVisible(False)

    # ------------------------------------------------------------------------------ S7 forms, animated
    before = len(messages)
    made = {}
    for name, (qml, _changes) in VARIANTS.items():
        made[name] = create(qml, f"variant_{name}")
    wait(0.4)
    for name, (_qml, changes) in VARIANTS.items():
        if made[name] is not None:
            for prop, value in changes.items():
                made[name].setProperty(prop, value)
    wait(0.8)
    results["variants"] = {"created": {n: o is not None for n, o in made.items()}, "warnings": messages[before:]}
    cue = made.get("CueBannerTwoLines")
    if cue is not None:
        cue.setProperty("maxLines", 2)
        wait(1.6)
        results["variants"]["cue_height"] = [cue.property("contentHeight"), cue.height()]
    for obj in made.values():
        if isinstance(obj, QQuickItem):
            obj.setVisible(False)

    # ------------------------------------------------------------------------------ DwellTile born at width 0
    before = len(messages)
    tile = create("DwellTile { width: 0; height: 400; title: 'A title'; subtitle: 'Sub'; icon: 'person' }", "tile0")
    wait(0.2)
    tile.setProperty("width", 1217)
    wait(0.6)
    inside = []
    stack = [tile]
    while stack:
        it = stack.pop()
        stack.extend(it.childItems())
        if it.inherits("QQuickText") and it.isVisible() and (it.property("text") or "").strip():
            r = it.mapRectToItem(tile, QRectF(0, 0, it.width(), it.height()))
            inside.append([r.x(), r.y(), r.width(), r.height()])
    results["tile0"] = {"texts": inside, "size": [tile.width(), tile.height()], "warnings": messages[before:]}
    tile.setVisible(False)

    # ------------------------------------------------------------------------------ Wordmark: dot on the baseline
    mark = create("Wordmark { size: 160; showTagline: true }", "wordmark")
    wait(0.3)
    dot = mark.findChild(QQuickItem, "wordmarkDot")
    tag = mark.findChild(QQuickItem, "wordmarkTagline")
    word = dot.parentItem().childItems()[0] if dot is not None else None
    results["wordmark"] = {
        "dot_bottom": dot.mapToItem(mark, QPointF(0, dot.height())).y() if dot is not None else None,
        "baseline": (word.mapToItem(mark, QPointF(0, 0)).y() + word.property("baselineOffset")) if word is not None else None,
        "tagline_px": tag.property("font").pixelSize() if tag is not None else None,
    }
    mark.setVisible(False)

    # ------------------------------------------------------------------------------ contrast tokens, normal and high
    tokens = create("""QtObject {
        property string edge: String(Theme.edge)
        property string muted: String(Theme.muted)
        property string ink: String(Theme.ink)
        property real glassAlpha: Theme.glassTop.a
        property real halo: Theme.haloScale
        property string contrast: Theme.contrast
        property int textSm: Theme.textSm
        property int textMd: Theme.textMd
        property real icon48: Theme.iconStroke(48)
        property real icon200: Theme.iconStroke(200)
    }""", "tokens")
    keys = ("edge", "muted", "ink", "glassAlpha", "halo", "contrast", "textSm", "textMd", "icon48", "icon200")
    results["contrast_normal"] = {k: tokens.property(k) for k in keys}
    natives["Shell"].setContrast("high")
    app.processEvents()
    results["contrast_high"] = {k: tokens.property(k) for k in keys}
    natives["Shell"].setContrast("normal")
    natives["I18n"].setLanguage("en")
    app.processEvents()
    results["type_en"] = {k: tokens.property(k) for k in ("textSm", "textMd")}
    natives["I18n"].setLanguage("ko")
    app.processEvents()

    # ------------------------------------------------------------------------------ a long toast on a narrow column
    before = len(messages)
    long_text = "자세를 가져왔어요 · 깊이와 가려진 팔다리를 확인해 주세요"
    # 1217: the studio's toast on the tower (the canvas width less the side margins)
    toast = create(f"Toast {{ width: 1217; Component.onCompleted: show('{long_text}', 'success') }}", "toast_long")
    wait(0.8)
    label = toast.findChild(QQuickItem, "toastText") if toast is not None else None
    pill = toast.childItems()[-1] if toast is not None and toast.childItems() else None
    results["toast_long"] = {
        "lines": label.property("lineCount") if label is not None else None,
        "truncated": label.property("truncated") if label is not None else None,
        "label_width": label.width() if label is not None else None,
        "label_natural": label.implicitWidth() if label is not None else None,
        "toast": [toast.width(), toast.height()] if toast is not None else None,
        "pill": [pill.width(), pill.height()] if pill is not None else None,
        "warnings": messages[before:],
    }
    if toast is not None:
        toast.setVisible(False)

    # ------------------------------------------------------------------------------ theme tokens
    theme = create("""QtObject {
        property var colours: [Theme.ink, Theme.panel, Theme.line, Theme.text, Theme.muted, Theme.aqua, Theme.coral,
                               Theme.amber, Theme.violet, Theme.danger].map(c => String(c))
        property var sizes: [Theme.textSm, Theme.textMd, Theme.textLg, Theme.textXl, Theme.numeral, Theme.regular,
                             Theme.semibold, Theme.black, Theme.radius, Theme.stroke, Theme.gap, Theme.tileMinW,
                             Theme.tileMinH, Theme.zoneA, Theme.zoneB, Theme.zoneC, Theme.canvasWidth, Theme.canvasHeight,
                             Theme.fast, Theme.normal, Theme.slow, Theme.easing]
        property var derived: [String(Theme.scoreColor(0)), String(Theme.scoreColor(1)), String(Theme.playerColor(0)),
                               String(Theme.playerColor(1)), String(Theme.scoreColor(0.6))]
        property string family: Theme.fontFamily
        property string tr: Theme.tr("visibility.title")
    }""", "theme")
    def plain(value: Any) -> Any:
        return value.toVariant() if hasattr(value, "toVariant") else value

    results["theme"] = {k: plain(theme.property(k)) for k in ("colours", "sizes", "derived", "family", "tr")} if theme else None
    if theme is not None:
        natives["I18n"].setLanguage("en")
        app.processEvents()
        results["theme"]["tr_en"] = theme.property("tr")
        natives["I18n"].setLanguage("ko")

    # ------------------------------------------------------------------------------ KioskCanvas classes and scale
    canvas_results = []
    for w, h, rot, auto, reflow in ((1337, 3840, 0, False, False), (1080, 1920, 0, False, False), (2560, 1440, 0, False, False),
                                    (1337, 3840, 0, False, True), (1080, 1920, 0, False, True), (2560, 1440, 0, False, True),
                                    (3840, 1337, 90, False, False), (3840, 1337, 0, True, False)):
        holder = create(f"Item {{ width: {w}; height: {h}; property Item canvas: c; KioskCanvas {{ id: c; rotationDeg: {rot}; "
                        f"autoRotate: {str(auto).lower()}; reflow: {str(reflow).lower()} }} }}", f"canvas_{w}_{h}_{rot}_{auto}_{reflow}")
        app.processEvents()
        c = holder.property("canvas")
        canvas_results.append({"size": [w, h], "rotation": rot, "auto": auto, "reflow": reflow,
                               "aspectClass": c.property("aspectClass"), "scaleFactor": c.property("scaleFactor"),
                               "surface": [c.property("surfaceWidth"), c.property("surfaceHeight")],
                               "effectiveRotation": c.property("effectiveRotation")})
        holder.setVisible(False)
    results["canvas"] = canvas_results

    # ------------------------------------------------------------------------------ DwellTile timing + tap
    before = len(messages)
    scene = create("""Item {
        width: 1400; height: 1400
        property int chosenCount: 0
        property int tapCount: 0
        property Item cursor: hand
        property Item tile: tile
        property Item countdown: cd
        property int finishedCount: 0
        DwellTile { id: tile; x: 100; y: 100; width: 600; height: 400; title: "t"; onChosen: parent.chosenCount++ }
        DwellTile { id: tile2; x: 100; y: 700; width: 600; height: 400; title: "u"; onChosen: parent.tapCount++ }
        HandCursor { id: hand; x: 1200; y: 1300; active: true }
        Countdown { id: cd; x: 800; y: 700; width: 300; height: 300; seconds: 1; onFinished: parent.finishedCount++ }
    }""", "dwell_scene")
    audio = natives["Audio"]
    audio.history.clear()
    wait(0.2)
    QMetaObject.invokeMethod(scene.property("countdown"), "start")
    hand = scene.property("cursor")
    t0 = time.perf_counter()
    hand.setProperty("x", 400)
    hand.setProperty("y", 300)
    samples = []
    while time.perf_counter() - t0 < 2.2:
        app.processEvents()
        samples.append((time.perf_counter() - t0, scene.property("chosenCount"), scene.property("tile").property("progress")))
        time.sleep(0.004)
    first = next((t for t, n, _p in samples if n > 0), None)
    at_08 = max((n for t, n, _p in samples if t <= 0.8), default=0)
    hand.setProperty("x", 1200)
    wait(0.5)
    progress_after_leave = scene.property("tile").property("progress")
    # Tap the second tile with the mouse.
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPointF(400, 900).toPoint())
    wait(0.3)
    results["dwell"] = {
        "first_chosen_s": first, "chosen_by_0_8s": at_08, "chosen_total": scene.property("chosenCount"),
        "progress_mid": next((p for t, _n, p in samples if t >= 0.6), None), "progress_after_leave": progress_after_leave,
        "taps": scene.property("tapCount"), "tones": list(audio.history), "countdown_finished": scene.property("finishedCount"),
        "warnings": messages[before:],
    }
    scene.setVisible(False)

    # ------------------------------------------------------------------------------ MirrorView framing
    before = len(messages)
    mirror = create("MirrorView { width: 600; height: 1000; fallbackSourceSize: Qt.size(1920, 1080); "
                    "targetRect: Qt.rect(300, 200, 300, 800) }", "mirror_scene")
    wait(0.3)
    QMetaObject.invokeMethod(mirror, "snap")
    app.processEvents()
    snap_rect = mirror.property("sourceRect")
    mirror.setProperty("targetRect", QRectF(1400, 200, 300, 800))
    track = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.8:
        app.processEvents()
        r = mirror.property("sourceRect")
        track.append((time.perf_counter() - t0, r.x() + r.width() / 2, r.width()))
        time.sleep(0.004)
    # Speed over windows of >= 0.5 s: samples are a few ms apart while the animation ticks every ~16 ms, so a short window
    speeds = []
    j = 0
    for i, (ta, ca, wa) in enumerate(track):
        # can contain one extra tick at each end.
        while j < len(track) and track[j][0] < ta + 0.5:
            j += 1
        if j >= len(track):
            break
        tb, cb, _wb = track[j]
        speeds.append(abs(cb - ca) / wa / (tb - ta))
    # A body as tall as the whole image: full height at the panel's aspect, no letterbox needed.
    mirror.setProperty("targetRect", QRectF(800, 0, 500, 1080))
    QMetaObject.invokeMethod(mirror, "snap")
    app.processEvents()
    tall = mirror.property("contentRect")
    tall_src = mirror.property("sourceRect")
    # Two people with arms out, wider than the panel's aspect allows: the whole width is kept and the view letterboxes.
    mirror.setProperty("targetRect", QRectF(110, 40, 1700, 1000))
    QMetaObject.invokeMethod(mirror, "snap")
    app.processEvents()
    wide = mirror.property("contentRect")
    wide_src = mirror.property("sourceRect")
    results["mirror"] = {
        "snap": [snap_rect.x(), snap_rect.y(), snap_rect.width(), snap_rect.height()],
        "max_speed_widths_per_s": max(speeds) if speeds else None,
        "moved_px": track[-1][1] - track[0][1] if track else 0,
        "tall_content": [tall.x(), tall.y(), tall.width(), tall.height()],
        "tall_source": [tall_src.x(), tall_src.y(), tall_src.width(), tall_src.height()],
        "wide_content": [wide.x(), wide.y(), wide.width(), wide.height()],
        "wide_source": [wide_src.x(), wide_src.y(), wide_src.width(), wide_src.height()],
        "panel": [600, 1000],
        "warnings": messages[before:],
    }

    # ------------------------------------------------------------------------------ shut down cleanly
    window.close()
    for obj in reversed(keep):
        if isinstance(obj, QObject):
            obj.deleteLater()
    app.processEvents()
    del window
    keep.clear()
    del engine
    app.processEvents()
    pathlib.Path(out_path).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


# ============================================================================================================ parent
@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("qml") / "report.json"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--child", str(out)],
                          cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, f"child failed ({done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CONTRACT_COMPONENTS + HELPER_COMPONENTS)
def test_component_instantiates_and_animates_without_warnings(report: dict[str, Any], name: str) -> None:
    entry = report[name]
    assert entry["created"], f"{name} failed to load: {entry['warnings']}"
    assert not entry["warnings"], f"{name} produced QML warnings:\n  " + "\n  ".join(entry["warnings"])


def test_no_qml_warnings_at_all(report: dict[str, Any]) -> None:
    assert not report["_all_warnings"], "\n".join(report["_all_warnings"])


def test_product_pass_forms_render_without_warnings(report: dict[str, Any]) -> None:
    """S7: ProgressBadge, PhaseBar.timeProgress / frozen, VisibilityHint.compact, ScoreRing.compact,
    ZoneMap.youTrackId, a two-line CueBanner and a centred Wordmark render offscreen with no warnings."""
    v = report["variants"]
    assert all(v["created"].values()), v
    assert not v["warnings"], v["warnings"]
    content, height = v["cue_height"]
    assert content > height, "a cue that needs two lines grows the pill instead of shrinking the text"


def test_dwell_tile_born_at_width_zero_keeps_its_text_inside(report: dict[str, Any]) -> None:
    """A tile created at width 0 and then set to 1217 (a Loader sizing it late) keeps its text inside: one y binding
    instead of anchors switched at run time (the old anchors kept the compact layout's bottom anchor)."""
    t = report["tile0"]
    assert not t["warnings"], t["warnings"]
    w, h = t["size"]
    assert w == 1217 and t["texts"]
    for x, y, tw, th in t["texts"]:
        assert x >= -1 and y >= -1 and x + tw <= w + 1 and y + th <= h + 1, (t["texts"], t["size"])


def test_wordmark_dot_sits_on_the_baseline_and_the_tagline_is_readable(report: dict[str, Any]) -> None:
    m = report["wordmark"]
    assert m["dot_bottom"] == pytest.approx(m["baseline"], abs=1.0), m
    assert m["tagline_px"] >= 54, m  # Theme.textSm (Korean)


def _wcag(c1: str, c2: str) -> float:
    def lum(h: str) -> float:
        h = h.lstrip("#")[-6:]
        lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
               for v in (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    a, b = sorted((lum(c1), lum(c2)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def test_contrast_tokens_in_normal_and_high_mode(report: dict[str, Any]) -> None:
    """S5: Theme.edge >= 3:1 on ink and on glass; high contrast brightens muted (#E2DEFF) and edge (#A9A1F5), makes glass
    opaque and switches glows off; English gets the larger small sizes (60 / 80); Icon strokes stay within 2.5..4 grid
    units."""
    n, h = report["contrast_normal"], report["contrast_high"]
    assert n["contrast"] == "normal" and h["contrast"] == "high"
    assert n["edge"].lower() == "#7a6c55" and _wcag(n["edge"], n["ink"]) >= 3.0
    assert _wcag(n["edge"], "#221E29") >= 3.0  # the top of a glass card (Theme.glassTop, opaque)
    assert h["edge"].lower() == "#b4a486" and h["muted"].lower() == "#e1d8c8"
    assert _wcag(h["muted"], h["ink"]) > _wcag(n["muted"], n["ink"]) >= 4.5
    assert h["glassAlpha"] == pytest.approx(1.0) and n["glassAlpha"] < 1.0
    assert h["halo"] == 0 and n["halo"] == 1
    assert (n["textSm"], n["textMd"]) == (54, 72) and tuple(report["type_en"].values()) == (60, 80)
    assert n["icon48"] == pytest.approx(4.0) and n["icon200"] == pytest.approx(2.5)


def test_a_long_toast_takes_two_lines_instead_of_being_cut(report: dict[str, Any]) -> None:
    """A message wider than a narrow tower column wraps onto a second line and the pill grows to hold it."""
    t = report["toast_long"]
    assert not t["warnings"], t["warnings"]
    assert t["lines"] == 2 and not t["truncated"], t
    assert t["pill"][0] <= t["toast"][0] + 0.5 and t["pill"][1] > t["toast"][1], t


def test_every_contract_component_is_declared_in_qmldir() -> None:
    qmldir = (MODULE_DIR / "qmldir").read_text(encoding="utf-8")
    assert qmldir.splitlines()[0].strip() == "module Posekiosk"
    assert re.search(r"^singleton Theme 1\.0 Theme\.qml$", qmldir, re.MULTILINE)
    for name in CONTRACT_COMPONENTS + HELPER_COMPONENTS:
        assert re.search(rf"^{name} 1\.0 {name}\.qml$", qmldir, re.MULTILINE), name
        assert (MODULE_DIR / f"{name}.qml").is_file(), name


def test_theme_tokens_match_the_contract(report: dict[str, Any]) -> None:
    theme = report["theme"]
    assert theme is not None
    assert [c.lower() for c in theme["colours"]] == ["#09080d", "#131119", "#2a2531", "#f7f2e8", "#bdb2a0", "#e2c285",
                                                     "#e7a0b0", "#d08a55", "#c8b6f2", "#e5484d"]
    out_cubic = 6  # QEasingCurve.OutCubic
    assert theme["sizes"] == [54, 72, 104, 160, 320, 400, 600, 800, 48, 6, 80, 520, 360, 460, 2520, 3320, 1337, 3840,
                              160, 280, 420, out_cubic]
    score0, score1, p1, p2, mid = (c.lower() for c in theme["derived"])
    assert score0 == "#d08a55" and score1 == "#e2c285"
    assert p1 == "#e2c285" and p2 == "#e7a0b0"
    assert mid not in (score0, score1)
    assert theme["family"] == "Pretendard"
    assert theme["tr"] == "잘 안 보여요" and theme["tr_en"] == "I can't see you well"


def test_dwell_tile_selects_after_the_dwell_time_and_not_before(report: dict[str, Any]) -> None:
    dwell = report["dwell"]
    assert not dwell["warnings"], dwell["warnings"]
    assert dwell["chosen_by_0_8s"] == 0, "chose too early"
    assert dwell["first_chosen_s"] is not None, "never chose"
    assert 1.1 <= dwell["first_chosen_s"] <= 1.9, dwell["first_chosen_s"]
    assert dwell["chosen_total"] == 1, "a resting cursor must not repeat the selection"
    assert 0.3 < dwell["progress_mid"] < 0.8
    assert dwell["progress_after_leave"] < 0.05, "progress drains after the cursor leaves"
    assert dwell["taps"] == 1, "a mouse / touch tap selects at once"
    assert "select" in dwell["tones"] and "tick" in dwell["tones"], dwell["tones"]
    assert dwell["countdown_finished"] == 1


@pytest.mark.parametrize("index, expected_class, expected_scale, expected_surface", [
    (0, "tower", 1.0, (1337, 3840)),
    (1, "portrait", 0.5, (1337, 3840)),
    (2, "landscape", 0.375, (1337, 3840)),
    (3, "tower", 1.0, (1337, 3840)),
    (4, "portrait", 1080 / 1337, (1337, 1920 * 1337 / 1080)),
    (5, "landscape", 1440 / 2160, (3840, 2160)),
    (6, "tower", 1.0, (1337, 3840)),
    (7, "tower", 1.0, (1337, 3840)),
])
def test_kiosk_canvas_aspect_class_and_scale(report: dict[str, Any], index: int, expected_class: str,
                                            expected_scale: float, expected_surface: tuple[float, float]) -> None:
    entry = report["canvas"][index]
    assert entry["aspectClass"] == expected_class, entry
    assert entry["scaleFactor"] == pytest.approx(expected_scale, rel=1e-6), entry
    assert entry["surface"] == pytest.approx(list(expected_surface), rel=1e-6), entry
    if entry["rotation"] == 90 or entry["auto"]:
        assert entry["effectiveRotation"] == 90


def test_mirror_view_frames_with_margin_aspect_and_speed_limit(report: dict[str, Any]) -> None:
    mirror = report["mirror"]
    assert not mirror["warnings"], mirror["warnings"]
    x, y, w, h = mirror["snap"]
    panel_w, panel_h = mirror["panel"]
    # Target (300, 200, 300, 800) with 12 % margin on each side, panel aspect kept, inside the 1920 x 1080 image.
    assert w / h == pytest.approx(panel_w / panel_h, rel=1e-3)
    assert x <= 300 - 0.12 * 300 + 1e-6 and x + w >= 600 + 0.12 * 300 - 1e-6
    assert y <= 200 - 0.12 * 800 + 1e-6 and y + h >= 1000 + 0.0  # bottom margin may be clipped by the image edge
    assert x >= 0 and y >= 0 and x + w <= 1920 + 1e-6 and y + h <= 1080 + 1e-6
    # Easing toward a far target never exceeds 0.6 panel widths per second (small tolerance for frame timing).
    assert mirror["moved_px"] > 50
    assert mirror["max_speed_widths_per_s"] <= 0.6 * 1.05
    # A body as tall as the image: the whole image height, at the panel's aspect, filling the panel.
    assert mirror["tall_source"][3] == pytest.approx(1080, rel=1e-6)
    assert mirror["tall_content"] == pytest.approx([0, 0, panel_w, panel_h], abs=1e-3)
    # Too wide for the panel's aspect: the full image width is kept and the view letterboxes above and below.
    sx, sy, sw, sh = mirror["wide_source"]
    assert sw == pytest.approx(1920, rel=1e-6) and sx == pytest.approx(0, abs=1e-6)
    lx, ly, lw, lh = mirror["wide_content"]
    assert lw == pytest.approx(panel_w, rel=1e-3) and lh < panel_h and ly > 0


# ------------------------------------------------------------------------------------------------------- static
def _icon_table() -> dict[str, str]:
    src = (MODULE_DIR / "Icons.js").read_text(encoding="utf-8")
    body = src[src.index("var paths = {") + len("var paths = "): src.index("\n}\n") + 2]
    body = re.sub(r'"\s*\n\s*\+\s*"', "", body)
    return json.loads(body)


def test_icon_svgs_match_the_qml_path_table() -> None:
    table = _icon_table()
    required = {"hand_raised", "arrow", "turn", "step_back", "eye_off", "star", "check", "language", "exit", "camera",
                "person", "persons", "game", "footprints", "stretch", "duel", "wall"}
    assert required <= set(table)
    for name, d in table.items():
        svg = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
        assert 'viewBox="0 0 48 48"' in svg and 'stroke-width="2.5"' in svg, name
        assert re.search(r'<path d="([^"]*)"', svg).group(1) == d, f"{name}.svg differs from Icons.js"


def test_no_literal_user_text_in_components() -> None:
    """Components take text from properties or Theme.tr(key); only symbols may appear as literals."""
    offenders = []
    for path in MODULE_DIR.glob("*.qml"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = re.search(r'\btext:\s*"([^"]*)"', line)
            if m and not m.group(1).startswith("#") and re.search(r"[A-Za-z가-힣]", m.group(1)):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
            if "qsTr(" in line:
                offenders.append(f"{path.name}:{lineno}: qsTr (use Theme.tr / I18n.t)")
    assert not offenders, "\n".join(offenders)


def test_no_forbidden_qml_modules_or_canvas_items() -> None:
    forbidden = re.compile(r"^\s*import\s+(QtQuick3D|QtGraphs|QtCharts|QtDataVisualization|QtQuick\.VirtualKeyboard|"
                           r"QtQuick\.Timeline|Qt\.labs\.lottieqt|QtLottie|QtCanvasPainter|Qt3D)\b", re.MULTILINE)
    canvas = re.compile(r"^\s*(Canvas|Canvas2D|QQuickPaintedItem)\s*\{", re.MULTILINE)
    for path in list(MODULE_DIR.glob("*.qml")) + list((QML_DIR / "dev").glob("*.qml")):
        text = path.read_text(encoding="utf-8")
        assert not forbidden.search(text), path.name
        assert not canvas.search(text), path.name


def test_components_do_not_hardcode_fonts_or_screen_sizes() -> None:
    for path in MODULE_DIR.glob("*.qml"):
        if path.name == "Theme.qml":
            continue
        text = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))  # code only, not comments
        assert not re.search(r'font\.family:\s*"', text), f"{path.name} hard-codes a font family"
        assert "Screen." not in text, f"{path.name} reads the screen size"
        assert not re.search(r"\b(1337|3840)\b", text), f"{path.name} hard-codes the canvas size (use Theme)"


if __name__ == "__main__" and "--child" in sys.argv:
    sys.exit(_child(sys.argv[sys.argv.index("--child") + 1]))
