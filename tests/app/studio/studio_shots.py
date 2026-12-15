"""Render the Pose Studio in its main states to PNG files (development / visual-review tool, not collected by pytest).

The real application runs against the simulator's ``studio`` scenario (one administrator in front of the camera) with
a window that is never shown; ``grabWindow()`` renders it offscreen through Direct3D 11 (the software scene graph
does not draw the mannequin's geometry nodes), so nothing appears on the screen. Every picture is taken at full canvas
resolution (one canvas unit = one pixel on the tower) and optionally scaled down.

    python tests/app/studio/studio_shots.py                         # tower, every scene, var/shots/studio/
    python tests/app/studio/studio_shots.py --aspect landscape --scenes edit,report
    python tests/app/studio/studio_shots.py --lang en --scale 0.5
    python tests/app/studio/studio_shots.py --scenes photo,versions  # import from a photo (made-up pictures), versions
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
import tempfile
import time
from collections.abc import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SHOTS = ROOT / "var" / "shots" / "studio"
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440)}
SCENES = ("home", "edit", "numbers", "drag", "report", "play", "capture", "try", "save", "rename", "presets", "new",
          "lunge", "fold", "showme", "limit", "photo", "versions")


def _sample_photos(folder: pathlib.Path) -> list[pathlib.Path]:
    """A few made-up pictures for the photo picker (a figure-like shape on a plain background; no real photo)."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QColor, QImage, QPainter

    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (bg, fg) in enumerate(((("#2b3a4a"), "#e0b48c"), ("#3d3426", "#c8a07a"), ("#24323a", "#d9b896"),
                                  ("#33283a", "#e6c2a0"))):
        img = QImage(900, 1200, QImage.Format.Format_RGB32)
        img.fill(QColor(bg))
        p = QPainter(img)
        p.setBrush(QColor(fg))
        p.setPen(QColor(fg))
        p.drawEllipse(QRect(390, 120 + 20 * i, 120, 140))
        p.drawRect(QRect(370, 270 + 20 * i, 160, 380))
        p.drawRect(QRect(230 + 30 * i, 280, 120, 50))
        p.drawRect(QRect(540, 280 - 40 * i, 140, 50))
        p.drawRect(QRect(380, 650, 60, 420))
        p.drawRect(QRect(470, 650, 60, 420))
        p.end()
        path = folder / f"pose_{i + 1}.jpg"
        img.save(str(path))
        out.append(path)
    return out

log = logging.getLogger("posekiosk.studio_shots")


def find_item(root, name: str):
    """The first item below ``root`` whose objectName is ``name`` (depth first), or None."""
    stack = [root]
    while stack:
        it = stack.pop()
        try:
            if it.objectName() == name:
                return it
            stack.extend(reversed(it.childItems()))
        except RuntimeError:
            continue
    return None


def _walk(root):
    """Every item below ``root`` (depth first)."""
    stack = [root] if root is not None else []
    while stack:
        it = stack.pop()
        try:
            yield it
            stack.extend(reversed(it.childItems()))
        except RuntimeError:
            continue


def refresh_shapes(item) -> None:
    """Make every QtQuick.Shapes Shape below ``item`` rebuild its geometry. A window that is never shown builds a
    temporary scene graph per grab, and a Shape keeps no geometry across that teardown; switching its renderer type
    away and back creates a new renderer that processes every path again (hiding / showing it does not)."""
    geometry, curve = 1, 4  # QQuickShape::GeometryRenderer, QQuickShape::CurveRenderer
    stack = [item]
    while stack:
        it = stack.pop()
        try:
            if it.metaObject().className().startswith("QQuickShape"):
                it.setProperty("preferredRendererType", geometry)
                it.setProperty("preferredRendererType", curve)
            stack.extend(it.childItems())
        except RuntimeError:
            continue


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aspect", choices=tuple(ASPECTS), default="tower")
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=pathlib.Path, default=SHOTS)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--exercise", default="standing_side_bend")
    args = ap.parse_args(argv)

    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    os.environ.setdefault("QT_FORCE_STDERR_LOGGING", "1")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QPointF, Qt, QTimer
    from PySide6.QtGui import QGuiApplication, QMouseEvent

    from posekiosk.app.application import AppContext, Options, qt_messages

    w, h = ASPECTS[args.aspect]
    data_dir = tempfile.mkdtemp(prefix="studio_shots_")
    photos_dir = pathlib.Path(data_dir) / "Pictures"
    os.environ["POSEKIOSK_PHOTO_DIRS"] = str(photos_dir)  # the picker shows only this folder (no real photos)
    ctx = AppContext(Options(sim="studio", preview=f"{w}x{h}", mute=True, lang=args.lang, configure_logging=False,
                             show=False, rotate="0", mode="studio", data_dir=data_dir)).build()
    if ctx.fallback_ui:
        print("Main.qml failed to load:", *[m for _, m in qt_messages], sep="\n  ")
        return 2
    from posekiosk.app import studio as studio_pkg

    studio = studio_pkg.controller

    class _Win:  # the window wrapper is looked up afresh every time (see AppContext.window)
        def __getattr__(self, name):
            return getattr(ctx.window, name)

    win = _Win()
    args.out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    ctx.kiosk.modeChanged.connect(lambda: log.info("kiosk mode -> %s", ctx.kiosk.mode))
    wanted = [s.strip() for s in args.scenes.split(",") if s.strip()]

    def root_item():
        return find_item(win.contentItem(), "studioRoot")

    def figure():
        return find_item(win.contentItem(), "studioFigure")

    def settle(frames: int = 30) -> None:
        """Render throw-away frames: a window that is never shown only advances its animations (Behaviors,
        transitions) when it renders - one animation tick per frame - so without these the picture would catch them
        half way. 30 frames cover the 520 ms view turns."""
        for _ in range(frames):
            refresh_shapes(win.contentItem())
            win.grabWindow()
            QGuiApplication.processEvents()

    def grab(name: str) -> None:
        settle()
        ctx.kiosk.refreshVideo()
        refresh_shapes(win.contentItem())
        image = win.grabWindow()
        image.setDevicePixelRatio(1.0)
        if args.scale != 1.0:
            image = image.scaled(int(image.width() * args.scale), int(image.height() * args.scale),
                                 Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        path = args.out / f"{args.prefix}{args.aspect}_{args.lang}_{name}.png"
        image.save(str(path))
        written.append(str(path))
        log.info("shot %s", path.name)

    def mouse(kind: str, x: float, y: float) -> None:
        """A synthetic mouse event at window coordinates."""
        types = {"press": QMouseEvent.Type.MouseButtonPress, "move": QMouseEvent.Type.MouseMove,
                 "release": QMouseEvent.Type.MouseButtonRelease}
        buttons = Qt.MouseButton.NoButton if kind == "release" else Qt.MouseButton.LeftButton
        p = QPointF(x, y)
        ev = QMouseEvent(types[kind], p, p, p, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)
        QGuiApplication.sendEvent(ctx.window, ev)

    def handle_window_pos(name: str) -> tuple[float, float] | None:
        fig = figure()
        if fig is None:
            return None
        p = fig.handlePositions.get(name)
        if p is None:
            return None
        g = fig.mapToScene(p)
        return float(g.x()), float(g.y())

    def set_root(prop: str, value) -> None:
        r = root_item()
        if r is not None:
            r.setProperty(prop, value)

    steps: list[tuple[float, Callable[[], None]]] = []

    def add(delay: float, fn: Callable[[], None]) -> None:
        steps.append((delay, fn))

    def scene(name: str) -> bool:
        return name in wanted

    add(1.5, lambda: None)
    if scene("home"):
        add(0.1, lambda: set_root("homeOpen", True))
        add(1.6, lambda: grab("home"))
        add(0.1, lambda: set_root("homeOpen", False))
    add(0.1, lambda: studio.openExercise(args.exercise))
    add(0.2, lambda: set_root("homeOpen", False))
    if scene("edit"):
        add(0.1, lambda: studio.selectHandle("l_wrist"))
        add(1.8, lambda: grab("edit"))
    if scene("numbers"):
        def scroll_numbers() -> None:
            flick = find_item(win.contentItem(), "numbersFlick")
            if flick is not None:
                flick.setProperty("contentY", max(0.0, flick.property("contentHeight") - flick.height()))

        add(0.1, lambda: (studio.selectHandle("r_wrist"), set_root("numbersOpen", True)))
        add(1.4, lambda: grab("numbers"))
        add(0.1, scroll_numbers)
        add(0.6, lambda: grab("numbers_more"))
        add(0.1, lambda: set_root("numbersOpen", False))
    if scene("drag"):
        state: dict[str, tuple[float, float]] = {}

        drag_to = (150.0, -260.0)  # window units the hand travels: up and toward the screen's right, inside the stage

        def press() -> None:
            studio.selectBeat(1)
            settle()  # the press must hit the handle where it is drawn now
            p = handle_window_pos("r_wrist")
            if p is not None:
                state["p"] = p
                mouse("press", *p)

        def move(k: float) -> Callable[[], None]:
            def go() -> None:
                if "p" in state:
                    x, y = state["p"]
                    mouse("move", x + drag_to[0] * k, y + drag_to[1] * k)
            return go

        add(0.3, press)
        for i in range(1, 9):
            add(0.05, move(i / 8))
        add(0.4, lambda: grab("drag"))
        add(0.05, lambda: mouse("release", state["p"][0] + drag_to[0], state["p"][1] + drag_to[1]) if "p" in state else None)
        add(0.6, lambda: studio.undo())
    if scene("report"):
        add(0.1, lambda: studio.selectBeat(1))
        add(2.5, lambda: grab("report"))
    if scene("play"):
        add(0.1, lambda: studio.play())
        add(2.3, lambda: grab("play"))
        add(0.1, lambda: studio.stopPlay())
    if scene("capture"):
        add(0.1, lambda: studio.startCapture())
        add(1.2, lambda: grab("capture"))
        add(0.1, lambda: studio.cancelCapture())
    if scene("try"):
        add(0.4, lambda: studio.tryIt())
        add(6.0, lambda: grab("try"))
        add(0.1, lambda: studio.stopTry())
        add(0.8, lambda: None)
    if scene("save"):
        add(0.1, lambda: set_root("saveOpen", True))
        add(1.2, lambda: grab("save"))
        add(0.1, lambda: set_root("saveOpen", False))
    if scene("rename"):
        add(0.3, lambda: (studio.selectBeat(1), set_root("renameOpen", True)))
        add(1.2, lambda: grab("rename"))
        add(0.1, lambda: set_root("renameOpen", False))
    if scene("presets"):
        def open_presets() -> None:
            r = root_item()
            pop = find_item(r, "") if r is None else None
            # The preset menu opens from its tool button: find it by its label text.
            for it in _walk(r):
                if it.metaObject().className().startswith("ToolButton") and it.property("icon") == "presets":
                    it.clicked.emit()
                    break

        add(0.3, open_presets)
        add(1.0, lambda: grab("presets"))
    if scene("new"):
        add(0.6, lambda: studio.newFromPreset("sides", "arms_up"))
        add(0.1, lambda: studio.selectHandle("pelvis"))
        add(2.2, lambda: grab("new"))
    if scene("lunge"):
        def three_quarter() -> None:
            stage = find_item(win.contentItem(), "studioFigure")
            if stage is not None:
                stage.parentItem().parentItem().setView("three_quarter")

        add(0.6, lambda: studio.newFromPreset("hold", "lunge"))
        add(0.2, three_quarter)
        add(0.1, lambda: studio.selectHandle("pelvis"))
        add(2.6, lambda: grab("lunge"))
    if scene("fold"):
        add(0.6, lambda: studio.newFromPreset("hold", "fold"))
        add(2.6, lambda: grab("fold"))
    if scene("showme"):
        add(0.6, lambda: studio.newFromPreset("hold", "fold"))
        add(2.6, lambda: studio.showWarning(0))
        add(0.25, lambda: grab("showme"))
    if scene("limit"):
        reach: dict[str, tuple[float, float]] = {}

        def press_limit() -> None:
            studio.newFromPreset("hold", "rest")
            studio.selectBeat(1)
            settle()
            p = handle_window_pos("l_wrist")
            if p is not None:
                reach["p"] = p
                mouse("press", *p)

        add(0.6, press_limit)
        for i in range(1, 7):
            add(0.05, lambda i=i: mouse("move", reach["p"][0] + 70 * i, reach["p"][1] - 40 * i) if "p" in reach else None)
        add(0.3, lambda: grab("limit"))
        add(0.05, lambda: mouse("release", reach["p"][0] + 420, reach["p"][1] - 240) if "p" in reach else None)
    if scene("photo"):
        made: list[pathlib.Path] = []
        add(0.2, lambda: made.extend(_sample_photos(photos_dir)))
        add(0.3, lambda: (studio.openExercise(args.exercise), set_root("homeOpen", False)))
        add(0.3, lambda: set_root("photoOpen", True))
        add(1.8, lambda: grab("photo_pick"))

        def choose(i: int) -> None:  # what a click on the i-th photo does
            sheet = find_item(win.contentItem(), "photoSheet")
            if sheet is not None and len(made) > i:
                sheet.setProperty("chosen", str(made[i]))
                sheet.setProperty("chosenUrl", made[i].resolve().as_uri())

        add(0.1, lambda: choose(1))
        add(1.0, lambda: grab("photo_chosen"))
        add(0.1, lambda: studio.importPhoto(str(made[1])) if len(made) > 1 else None)
        add(2.5, lambda: grab("photo_done"))
        add(0.1, lambda: set_root("photoOpen", False))
        add(1.0, lambda: grab("photo_pose"))
    if scene("versions"):
        def save_as(name: str) -> Callable[[], None]:
            return lambda: (studio.setName("en", name), studio.save())

        add(0.3, lambda: (studio.openExercise(args.exercise), set_root("homeOpen", False)))
        for i, name in enumerate(("Side bend (first)", "Side bend (longer hold)", "Side bend (today)")):
            add(0.6, save_as(name))
        add(1.0, lambda: (set_root("versionsFor", studio.exerciseId), set_root("versionsOpen", True)))
        add(2.0, lambda: grab("versions"))
        add(0.1, lambda: set_root("versionsOpen", False))

    t0 = time.monotonic()

    def run(i: int = 0) -> None:
        if i >= len(steps):
            QTimer.singleShot(200, ctx.app.quit)
            return
        delay, fn = steps[i]

        def fire() -> None:
            try:
                fn()
            except Exception:  # noqa: BLE001 - keep going, report at the end
                log.exception("step %d failed", i)
            run(i + 1)

        QTimer.singleShot(int(delay * 1000), fire)

    QTimer.singleShot(0, run)
    QTimer.singleShot(300_000, ctx.app.quit)  # safety net: never outlive five minutes
    code = ctx.exec()
    ctx.shutdown()
    ctx.release()
    print("SUMMARY " + json.dumps({"exit": code, "pictures": written, "seconds": round(time.monotonic() - t0, 1),
                                   "qt_warnings": qt_messages}, ensure_ascii=False))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
