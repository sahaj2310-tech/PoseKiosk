"""Walk a simulated scenario of the real application and report cut-off or clipped elements at every mode and stage.

Development / visual-review tool (not collected by pytest), the automated half of a layout review: screenshots show
what a person sees, this lists what a person can miss. At every mode and stage (and a few moments inside long stages)
the QtQuick item tree of the window (shown on the offscreen platform, so that it is laid out as on the kiosk) is
checked for

* **cut off by a clip** - a visible element that sticks out of its nearest clipping ancestor (the mirror clips its
  overlays: a ring around a head near the edge of the picture lost its right half);
* **off the canvas** - a visible element partly outside the window (the 1337 x 3840 tower);
* **truncated text** - text that was elided or does not fit its width without wrapping;
* **overflow at the minimum size** - fitted text (``fontSizeMode`` other than FixedSize) whose line (or, wrapped, whose
  longest word) is wider than its box even at ``minimumPixelSize``: Qt then draws it at the minimum and it runs out
  of its box (the English body-check banner, ``notice.stand``, did). Unwrapped fitted text also counts when its
  ``contentWidth`` exceeds the box.

The tour walk also checks the join screen on the landscape surface (2560 x 1440, the development monitor's layout):
when join is first reached the window is re-sized to landscape for one check, then back to the tower.

Inside lists and flickables the content scrolls under the scroller's clip by design, so only its texts and its own
inner clips are checked there; fully transparent elements, the backdrop, the video plane and the hand cursor are
skipped. Output: one JSON line per finding and a summary (``var/shots/<prefix>clip_<lang>.json``).

Examples (from the project root, venv interpreter)::

    python tests/app/clip_check.py                         # tour, tower, Korean
    python tests/app/clip_check.py --lang en --loops 3
    python tests/app/clip_check.py --scenario join --max-seconds 30
    python tests/app/clip_check.py --walk admin --lang en  # the PIN pad, every admin page, the studio's sheets
    python tests/app/clip_check.py --scenario wall          # the Pose Wall to its game over, results, survey

Inside the games the check also follows the game's own phase (the quiz's reveal, the wall's game-over card).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHOTS = ROOT / "var" / "shots"
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440)}
EXTRA = {("course", "live"): (3.5, 9.0), ("duel", "live"): (3.0,), ("wall", "games:approach"): (1.5, 3.0),
         ("wall", "games:gameover"): (1.5, 3.0), ("quiz", "quiz:ask"): (3.0,), ("join", "join"): (1.5, 3.0, 4.5),
         ("attract", "idle"): (6.0,)}
#: Element classes whose content scrolls or is drawn outside by design.
SCROLLERS = ("QQuickFlickable", "QQuickListView", "QQuickGridView", "QQuickPathView")
#: Subtrees larger than their frame on purpose: the backdrop's light pools, the mirror's image plane (the whole camera
#: frame, cropped by the mirror) and the hand cursor, which follows the hand to the canvas edge (only the transparent
#: rim of its soft halo can pass it: the ring and the dot stay on the canvas while the hotspot does).
DESIGNED = ("Backdrop", "QQuickVideoOutput", "HandCursor")
#: Subtrees (by objectName) that reach past their clip by design: the bystander dimming's rings around the target box.
DESIGNED_NAMES = ("mirrorDim",)
TOLERANCE = 3.0  #: canvas units an element may stick out (antialiasing, glows)


def enum_property(item, name: str) -> int:
    """An enum property of a QML item as an int (PySide6 has no converter for QQuickText's enums: read it through
    a QML expression)."""
    from PySide6.QtQml import QQmlEngine, QQmlExpression

    ctx = QQmlEngine.contextForObject(item)
    if ctx is None:
        return -1
    value = QQmlExpression(ctx, item, f"Number({name})").evaluate()
    value = value[0] if isinstance(value, tuple) else value
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def overflow_at_minimum(item) -> float:
    """How far fitted text (fontSizeMode other than FixedSize) sticks out of its width at its minimumPixelSize: the
    whole line when it does not wrap (or its contentWidth, whichever is wider), the longest word when it wraps.
    0 when it fits, or for fixed-size text."""
    from PySide6.QtGui import QFontMetricsF

    try:
        mode = enum_property(item, "fontSizeMode")
        if mode <= 0:  # Text.FixedSize (or unknown)
            return 0.0
        text = item.property("text")
        width = float(item.width())
        if not isinstance(text, str) or not text.strip() or width <= 1:
            return 0.0
        font = item.property("font")
        min_px = int(item.property("minimumPixelSize") or 0)
        if min_px > 0:
            font.setPixelSize(min_px)
        metrics = QFontMetricsF(font)
        wrap = enum_property(item, "wrapMode")
        lines = text.split("\n")
        if wrap == 0:  # Text.NoWrap
            need = max(metrics.horizontalAdvance(line) for line in lines)
            need = max(need, float(item.property("contentWidth") or 0.0))
        else:
            need = max((metrics.horizontalAdvance(word) for line in lines for word in line.split()), default=0.0)
        return max(0.0, need - width)
    except (RuntimeError, TypeError, ValueError):
        return 0.0

log = logging.getLogger("posekiosk.clip_check")


def describe(item) -> str:
    name = item.objectName() or ""
    cls = item.metaObject().className()
    text = item.property("text")
    label = f"{cls}" + (f"#{name}" if name else "")
    if isinstance(text, str) and text:
        label += f" '{text[:40]}'"
    parent = item.parentItem()
    trail = []
    while parent is not None and len(trail) < 3:
        pname = parent.objectName() or parent.metaObject().className().split("_QML")[0]
        trail.append(pname)
        parent = parent.parentItem()
    return label + " < " + " < ".join(trail)


def effective_opacity(item) -> float:
    o = 1.0
    it = item
    while it is not None:
        try:
            if not it.isVisible():
                return 0.0
            o *= float(it.opacity())
        except RuntimeError:
            return 0.0
        it = it.parentItem()
    return o


def in_transition(window) -> bool:
    """A screen is still rising into place (ScreenHost's cross-fade lifts the incoming screen for ~0.5 s; under CPU
    load the check can land inside it, and the whole screen then looks shifted by a few units)."""
    stack = [window.contentItem()]
    while stack:
        item = stack.pop()
        try:
            if item.inherits("QQuickLoader"):  # also QML types built on Loader (ScreenHost's ScreenLoader)
                lift = item.property("lift")
                if isinstance(lift, (int, float)) and abs(float(lift)) > 0.5:
                    return True
            stack.extend(item.childItems())
        except RuntimeError:
            continue
    return False


def check(window, width: int, height: int) -> list[dict]:
    from PySide6.QtCore import QRectF

    found: list[dict] = []
    canvas = QRectF(0, 0, width, height)
    stack = [(window.contentItem(), None, False)]
    while stack:
        item, clip_rect, in_scroller = stack.pop()
        try:
            cls = item.metaObject().className()
            visible = item.isVisible()
        except RuntimeError:
            continue
        if not visible or cls.startswith(DESIGNED):
            continue
        try:
            if item.objectName() in DESIGNED_NAMES:
                continue
        except RuntimeError:
            continue
        try:  # the image plane holds the video output: the mirror crops it by design
            if any(c.metaObject().className().startswith("QQuickVideoOutput") for c in item.childItems()):
                continue
        except RuntimeError:
            continue
        w, h = float(item.width()), float(item.height())
        rect = item.mapRectToScene(QRectF(0, 0, w, h)) if w > 0 and h > 0 else None
        is_scroller = cls.startswith(SCROLLERS)
        scroller = in_scroller or is_scroller
        if rect is not None and effective_opacity(item) > 0.05 and w > 1 and h > 1:
            # Inside scrolling content the scroller's own clip and the canvas edge cut by design (the content
            # scrolls); clips within the content and the text itself are still checked.
            if clip_rect is not None and rect.intersects(clip_rect):
                out = max(clip_rect.left() - rect.left(), rect.right() - clip_rect.right(),
                          clip_rect.top() - rect.top(), rect.bottom() - clip_rect.bottom())
                if out > TOLERANCE and "Video" not in cls:
                    found.append({"kind": "clipped", "by": round(out, 1), "item": describe(item),
                                  "rect": [round(v) for v in (rect.x(), rect.y(), rect.width(), rect.height())]})
            if not in_scroller and rect.intersects(canvas):
                out = max(-rect.left(), rect.right() - width, -rect.top(), rect.bottom() - height)
                if out > TOLERANCE:
                    found.append({"kind": "off_canvas", "by": round(out, 1), "item": describe(item),
                                  "rect": [round(v) for v in (rect.x(), rect.y(), rect.width(), rect.height())]})
            # inherits(): QML types built on Text (screens/Label.qml, ...) have class names like "Label_QMLTYPE_12"
            if item.inherits("QQuickText"):
                text = item.property("text")
                if isinstance(text, str) and text.strip():
                    if bool(item.property("truncated")):
                        found.append({"kind": "truncated", "item": describe(item)})
                    else:
                        # wrapped, elided and fitted text all stay within the width: wider content overflows it
                        content = float(item.property("contentWidth") or 0.0)
                        explicit = bool(item.property("width")) and w > 1
                        if explicit and content > w + TOLERANCE:
                            found.append({"kind": "overflow", "by": round(content - w, 1), "item": describe(item)})
                        else:
                            over = overflow_at_minimum(item)
                            if over > TOLERANCE:
                                found.append({"kind": "overflow_at_min", "by": round(over, 1), "item": describe(item),
                                              "min_px": item.property("minimumPixelSize")})
        child_clip = clip_rect
        try:
            if is_scroller:
                child_clip = None  # the content scrolls under the scroller's clip by design
            elif item.clip() and rect is not None:
                child_clip = rect if clip_rect is None else rect.intersected(clip_rect)
        except RuntimeError:
            pass
        for child in item.childItems():
            stack.append((child, child_clip, scroller))
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="tour")
    ap.add_argument("--aspect", choices=tuple(ASPECTS), default="tower")
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=480.0)
    ap.add_argument("--settle", type=float, default=1.2)
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--out", type=pathlib.Path, default=SHOTS)
    ap.add_argument("--walk", choices=("tour", "admin"), default="tour",
                    help="tour: the visitor screens of the scenario; admin: every admin page, then the studio")
    ap.add_argument("--no-landscape-join", dest="landscape_join", action="store_false",
                    help="skip the check of the join screen on the landscape surface")
    args = ap.parse_args(argv)
    if args.walk == "admin":
        return walk_admin(args)

    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_QUICK_BACKEND"] = "software"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QTimer

    from posekiosk.app.application import AppContext, Options

    w, h = ASPECTS[args.aspect]
    ctx = AppContext(Options(sim=args.scenario, preview=f"{w}x{h}", mute=True, speed=args.speed, lang=args.lang,
                             seed=args.seed, configure_logging=False, show=False, rotate="0", mode=args.mode)).build()
    # Shown (offscreen) so that it renders: rows, columns and layouts are only arranged in the render loop's polish
    # step, and a never-shown window keeps them at their first state (a cue banner's label sat on its arrow badge).
    ctx.window.show()
    kiosk = ctx.kiosk
    session = kiosk.session
    games = getattr(ctx, "games", None)
    state = {"loops": 0, "seen": set(), "findings": {}, "checks": 0, "size": (w, h), "landscape_join": False}

    def resize(size: tuple[int, int]) -> None:
        state["size"] = size
        state["relayout_until"] = time.monotonic() + 0.9  # the mirror glides to its new place in 560 ms
        win = ctx.window  # a shown window: its content item follows the resize
        if win is not None:
            win.resize(*size)

    def key() -> tuple[str, str]:
        """Mode and stage; inside the games also the game's own phase (the quiz's reveal, the wall's game over)."""
        sub = ""
        if games is not None and kiosk.mode in ("wall", "quiz"):
            sub = str((games.wall if kiosk.mode == "wall" else games.quiz).get("phase") or "")
        return kiosk.mode, session.stage + (f":{sub}" if sub else "")

    def run_check(tag: tuple[str, str], suffix: str = "", tries: int = 8) -> None:
        if key() != tag or ctx.window is None:
            return
        if (state["size"] != (w, h)) != ("landscape" in suffix):  # a tower check while landscape is up, or v.v.
            return
        if time.monotonic() < state.get("relayout_until", 0.0):  # the surface was just re-sized: let it settle
            if tries > 0:
                QTimer.singleShot(250, lambda: run_check(tag, suffix, tries - 1))
            return
        if tries > 0 and in_transition(ctx.window):  # check the screen once it has settled
            QTimer.singleShot(250, lambda: run_check(tag, suffix, tries - 1))
            return
        state["checks"] += 1
        state.setdefault("checked", []).append(f"{tag[0]}/{tag[1]}{suffix}")
        cw, ch = state["size"]
        for f in check(ctx.window, cw, ch):
            sig = (tag[0] + suffix if "landscape" in suffix else tag[0], f["kind"], f["item"])
            if sig not in state["findings"]:
                state["findings"][sig] = dict(f, mode=tag[0], stage=tag[1] + suffix)
                print(json.dumps(state["findings"][sig], ensure_ascii=False), flush=True)

    def landscape_join(tag: tuple[str, str]) -> None:
        """The join screen once on the landscape surface (development monitor), then back to the tower."""
        if key() != tag or state["landscape_join"] or args.aspect != "tower":
            return
        state["landscape_join"] = True
        resize(ASPECTS["landscape"])
        QTimer.singleShot(1100, lambda: run_check(tag, "[landscape]"))
        QTimer.singleShot(1300, lambda: resize(ASPECTS["tower"]))

    def schedule(tag: tuple[str, str]) -> None:
        QTimer.singleShot(int(args.settle * 1000), lambda: run_check(tag))
        for i, at in enumerate(EXTRA.get(tag, ())):
            QTimer.singleShot(int(at / args.speed * 1000), lambda i=i: run_check(tag, f"+{i + 1}"))
        if tag[0] == "join" and args.landscape_join:
            QTimer.singleShot(150, lambda: landscape_join(tag))

    last = {"key": ("", "")}

    def changed() -> None:
        k = key()
        if k == last["key"]:
            return
        if last["key"][0] == "goodbye" and k[0] == "attract":
            state["loops"] += 1
            if state["loops"] >= args.loops:
                QTimer.singleShot(400, ctx.app.quit)
        last["key"] = k
        if (k, state["loops"]) not in state["seen"]:
            state["seen"].add((k, state["loops"]))
            schedule(k)

    kiosk.modeChanged.connect(changed)
    session.changed.connect(changed)
    if games is not None:
        games.wall.phaseChanged.connect(changed)
        games.quiz.phaseChanged.connect(changed)
    QTimer.singleShot(int(args.max_seconds * 1000), ctx.app.quit)
    QTimer.singleShot(300, changed)
    t0 = time.monotonic()
    code = ctx.exec()
    ctx.shutdown()
    ctx.release()
    args.out.mkdir(parents=True, exist_ok=True)
    findings = list(state["findings"].values())
    (args.out / f"{args.prefix}clip_{args.lang}.json").write_text(json.dumps(findings, ensure_ascii=False, indent=1),
                                                                  encoding="utf-8")
    print("SUMMARY " + json.dumps({"exit": code, "checks": state["checks"], "findings": len(findings),
                                   "loops": state["loops"], "seconds": round(time.monotonic() - t0, 1),
                                   "checked": sorted(set(state.get("checked", [])))}))
    return 0 if code == 0 else 1


def walk_admin(args) -> int:
    """Every page of the administrator area (unlocked with a seeded PIN), then the Pose Studio with its sheets."""
    import importlib.util
    import tempfile

    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_QUICK_BACKEND"] = "software"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("admin_shots", ROOT / "tests" / "app" / "admin" / "admin_shots.py")
    shots = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(shots)
    data_dir = pathlib.Path(tempfile.mkdtemp(prefix="clip_admin_"))
    shots.seed(data_dir)
    os.environ["POSEKIOSK_PHOTO_DIRS"] = str(data_dir)

    from PySide6.QtCore import QCoreApplication, QEventLoop

    from posekiosk.app.application import AppContext, Options

    w, h = ASPECTS[args.aspect]
    ctx = AppContext(Options(sim="tour", preview=f"{w}x{h}", mute=True, lang=args.lang, configure_logging=False,
                             show=False, rotate="0", data_dir=str(data_dir))).build()
    ctx.window.show()
    kiosk, admin = ctx.kiosk, ctx.admin
    findings: dict[tuple, dict] = {}

    def spin(seconds: float, until=None) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            if until is not None and until():
                return True
            time.sleep(0.005)
        return bool(until()) if until is not None else True

    def run_check(tag: str) -> None:
        spin(3.0, lambda: not in_transition(ctx.window))
        for f in check(ctx.window, w, h):
            sig = (tag, f["kind"], f["item"])
            if sig not in findings:
                findings[sig] = dict(f, mode="admin", stage=tag)
                print(json.dumps(findings[sig], ensure_ascii=False), flush=True)

    spin(4.0, lambda: bool(kiosk.exercises))
    kiosk.go("admin")
    spin(1.5)
    run_check("pin")  # the locked area: the PIN pad
    for d in shots.PIN:
        admin.pin.press(d)
    admin.pin.submit()
    spin(10, lambda: admin.unlocked)
    for page in shots.PAGES:
        admin.setPage(page)
        spin(2.0)
        run_check(page)
    studio = ctx.studio
    if studio is not None:
        admin.openStudio()
        studio.openExercise("standing_side_bend")
        spin(2.0)
        run_check("studio")

        def root():
            stack = [ctx.window.contentItem()]
            while stack:
                it = stack.pop()
                if it.objectName() == "studioRoot":
                    return it
                stack.extend(it.childItems())
            return None

        for sheet in ("homeOpen", "saveOpen", "photoOpen", "versionsOpen"):
            r = root()
            if r is None:
                break
            if sheet == "homeOpen":
                studio.showHome()
            else:
                r.setProperty(sheet, True)
            spin(1.5)
            run_check(f"studio:{sheet}")
            if sheet == "homeOpen":
                studio.hideHome()
            else:
                r.setProperty(sheet, False)
            spin(0.6)
    ctx.shutdown()
    ctx.release()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.prefix}clip_admin_{args.lang}.json").write_text(
        json.dumps(list(findings.values()), ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps({"walk": "admin", "findings": len(findings)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
