"""Walk a simulated scenario of the real application and render screenshots at every mode and stage.

Development / visual-review tool (not collected by pytest). The application runs exactly as ``python -m posekiosk.app
--sim <scenario>`` would, but its window is never shown: ``grabWindow()`` then renders the scene offscreen through
Direct3D 11 (or the software backend with ``--software``), so nothing appears on the screen and the GPU only works
when a picture is taken. Pictures go to ``var/shots/<prefix>NN_<mode>[_<stage>].png`` at a reduced scale (``--full``
also keeps the full 1337 x 3840 picture), plus a full-detail crop of the mirror zone for checking overlay alignment.

``--geometry`` writes ``<prefix>geometry.json``: for every picture the mirror's cells, each player's body, head and
goal-pose (ghost) boxes and height on the panel (MirrorMap), the canvas rectangles of the named visitor HUD items
(badges, rings, cue, target card ...), and on the Pose Wall each opening's centre against its player's centre - the
numbers the frontend acceptance checks read.

Examples (from the project root, venv interpreter)::

    python tests/app/tour_shots.py                              # tour, tower 1337 x 3840, all three loops
    python tests/app/tour_shots.py --loops 1 --speed 2          # course loop only, faster
    python tests/app/tour_shots.py --aspect landscape --loops 1 --prefix land_
    python tests/app/tour_shots.py --scenario duel --max-seconds 40 --prefix duel_
    python tests/app/tour_shots.py --scenario wall --players 2 --phase-shots --geometry --prefix wall2_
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
#: Window sizes per aspect class (pixels = canvas units with high-DPI scaling off).
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440)}
#: Extra pictures inside long stages: (mode, stage) -> flow seconds after the stage began.
EXTRA = {("course", "live"): (3.5, 8.0, 13.0), ("duel", "live"): (3.0,), ("wall", "wall"): (2.5,),
         ("attract", "idle"): (6.0,)}
#: objectNames of the visitor HUD items whose canvas rectangles the geometry log records.
HUD_NAMES = ("duelRingLabel", "duelReach", "duelClockUnit", "duelTug", "targetCardFigure", "courseRing", "courseCue",
             "courseVisibility", "courseVisibilityPill", "courseTurnCue", "courseCoach", "courseFacing", "courseStuck",
             "courseTurn", "noticeBadge",
             "noticeBanner", "joinTitle", "joinGestureLabel", "joinGestureSub", "joinTouch", "stillOutline",
             "stillLine", "approachTitle", "approachHint", "approachSub", "attractLine", "attractSub",
             "resultsTieRow", "quizCardFigure", "wallView", "playerBadge0", "playerBadge1")

log = logging.getLogger("posekiosk.tour_shots")


def refresh_shapes(item) -> int:
    """Mark every QtQuick.Shapes Shape below ``item`` dirty (toggling ``asynchronous`` re-processes all its paths).
    Returns how many were touched."""
    n = 0
    stack = [item]
    while stack:
        it = stack.pop()
        try:
            if it.metaObject().className().startswith("QQuickShape"):
                it.setProperty("asynchronous", True)
                it.setProperty("asynchronous", False)
                n += 1
            stack.extend(it.childItems())
        except RuntimeError:
            continue
    return n


def _probe_module():
    """tests/app/session/qml_probe.py, loaded by file path (importing the tests.app package would switch Qt to the
    offscreen platform)."""
    import importlib.util

    mod = sys.modules.get("posekiosk_qml_probe")
    if mod is None:
        spec = importlib.util.spec_from_file_location("posekiosk_qml_probe", ROOT / "tests" / "app" / "session" / "qml_probe.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        sys.modules["posekiosk_qml_probe"] = mod
    return mod


def geometry(ctx) -> dict:
    """Mirror cells, player boxes, HUD item rectangles and Pose Wall openings, canvas units (see the docstring).

    Read through QML's own JavaScript (``qml_probe``): walking the items from Python meets stale wrappers of destroyed
    items and silently misses whole subtrees."""
    qp = _probe_module()
    recs = qp.probe(ctx, list(HUD_NAMES) + ["cellPicture0", "cellPicture1"], ["cellSlot", "showing", "contentHeight"])
    items: dict[str, list] = {}
    cells: list[dict] = []
    for r in recs:
        rect = [round(r["x"], 1), round(r["y"], 1), round(r["w"], 1), round(r["h"], 1)]
        if r["name"].startswith("cellPicture"):
            if r["effective"] > 0.5:
                cells.append({"slot": int(r.get("cellSlot", -1)), "rect": rect})
            continue
        if r["effective"] <= 0.05 or r.get("showing") is False:  # a CueBanner without a cue shows nothing
            continue
        if r.get("showing") and r.get("contentHeight") is not None:  # the cue pill as drawn (it grows upward)
            ch = float(r["contentHeight"])
            rect = [rect[0], round(rect[1] + rect[3] - ch, 1), rect[2], round(ch, 1)]
        items.setdefault(r["name"], []).append(rect)
    out: dict = {"hud": items, "cells": sorted(cells, key=lambda c: (c["rect"][1], c["rect"][0]))}
    sc = qp.scene(ctx)
    players = []
    for p in sc.get("players") or []:
        slot = int(p["slot"])
        pl = ctx.kiosk.property(f"player{slot}")
        if pl is None or not pl.property("present"):
            continue
        b, h, g = ([round(float(v), 1) for v in p[k]] for k in ("body", "head", "ghost"))
        # Height on the panel: from the head's top (or the body box's) to the body box's bottom (the feet).
        top = min(b[1], h[1]) if h[3] > 0 else b[1]
        players.append({"slot": slot, "body": b, "head": h, "ghost": g,
                        "height": round(b[1] + b[3] - top, 1) if b[3] > 0 else 0.0})
    out["players"] = players
    # Pose Wall: each opening's centre (the ghost's centroid through the wall's latched mapping, scaled about the
    # cell's focus) against its player's body centre, in canvas units.
    games = getattr(ctx, "games", None)
    walls = sc.get("walls") or []
    if games is not None and walls:
        import numpy as np

        openings = games.openings()
        bodies = {p["slot"]: p["body"] for p in players}
        rows = []
        for wv in walls:
            slot = int(wv["cellSlot"])
            mx, my, mw, mh = (float(v) for v in wv["map"])
            fx, fy = (float(v) for v in wv["focus"])
            s, w, h = float(wv["s"]), float(wv["w"]), float(wv["h"])
            sx, sy, sw, _sh = (float(v) for v in wv["scene"])
            for oslot, (xy, conf) in sorted(openings.items()):
                if slot >= 0 and oslot != slot:
                    continue
                c = np.asarray(conf, dtype=np.float64)
                pts = np.asarray(xy, dtype=np.float64)
                if c.sum() <= 0 or mw <= 0 or w <= 0:
                    continue
                px, py = (pts * c[:, None]).sum(axis=0) / c.sum()
                ix = (mx + mw - px) / mw * w if wv["mirrored"] else (px - mx) / mw * w
                cx = fx + (ix - fx) * s
                scene_x = sx + cx * (sw / w)
                body = bodies.get(oslot)
                bc = body[0] + body[2] / 2 if body and body[2] > 0 else None
                rows.append({"cell_slot": slot, "slot": oslot, "scale": round(s, 3), "opening_x": round(scene_x, 1),
                             "player_x": round(bc, 1) if bc is not None else None, "cell_w": round(sw, 1),
                             "off_share": round(abs(scene_x - bc) / sw, 3) if bc is not None and sw > 0 else None})
        out["wall"] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="tour")
    ap.add_argument("--aspect", choices=tuple(ASPECTS), default="tower")
    ap.add_argument("--speed", type=float, default=1.5, help="flow and simulator speed factor")
    ap.add_argument("--loops", type=int, default=3, help="tour loops to walk (1 = course, 2 = + duel, 3 = + wall)")
    ap.add_argument("--max-seconds", type=float, default=420.0)
    ap.add_argument("--scale", type=float, default=0.45, help="scale of the overview pictures")
    ap.add_argument("--settle", type=float, default=1.1, help="real seconds after a change before the picture")
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="tour_")
    ap.add_argument("--out", type=pathlib.Path, default=SHOTS)
    ap.add_argument("--software", action="store_true", help="offscreen platform + software scene graph")
    ap.add_argument("--no-crops", action="store_true")
    ap.add_argument("--full", action="store_true", help="also keep the full-size picture (<name>_full.png)")
    ap.add_argument("--mode", default=None, help="start in this kiosk mode (e.g. admin)")
    ap.add_argument("--kill-at", type=float, default=None, metavar="S",
                    help="simulate an engine outage S real seconds after the start (shows the offline screen)")
    ap.add_argument("--kill-for", type=float, default=8.0, metavar="S", help="length of that outage")
    ap.add_argument("--players", type=int, default=0, choices=(0, 1, 2),
                    help="wall / course scenario: this many joined players (2 = side by side, as in the duel)")
    ap.add_argument("--phase-shots", action="store_true", help="also a picture on every Pose Wall / quiz phase")
    ap.add_argument("--every", type=float, default=0.0, metavar="S",
                    help="also a picture every S real seconds in the play modes (course, duel, wall, quiz)")
    ap.add_argument("--geometry", action="store_true", help="write <prefix>geometry.json (see the docstring)")
    ap.add_argument("--only", default="", help="comma list of modes: take pictures only in these")
    ap.add_argument("--course", default="", help="comma list of exercise ids: the course the visitors are offered")
    args = ap.parse_args(argv)

    os.environ.setdefault("QSG_RENDER_LOOP", "basic")  # grabs on the GUI thread (see application._environment)
    os.environ.setdefault("QT_FORCE_STDERR_LOGGING", "1")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"  # one canvas unit = one pixel on the tower
    if args.software:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_QUICK_BACKEND"] = "software"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QRect, Qt, QTimer

    from posekiosk.app import sim as simmod
    from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

    if args.players == 2 and args.scenario in ("wall", "course"):
        play = "wall" if args.scenario == "wall" else "course"

        def _run_two(self, t):  # two joined players side by side, as in the duel scenario
            if self.stage == "init":
                self.actors.append(self.sim.spawn(0.42, -2.6, engaged_slot=0, stature=1.74))
                self.actors.append(self.sim.spawn(-0.42, -2.6, engaged_slot=1, stature=1.58))
                self.go("play", t)
            self._behave_session(t, play)
        setattr(simmod._Director, f"_run_{args.scenario}", _run_two)

    w, h = ASPECTS[args.aspect]
    ctx = AppContext(Options(sim=args.scenario, preview=f"{w}x{h}", mute=True, speed=args.speed, lang=args.lang,
                             seed=args.seed, configure_logging=False, show=False, rotate="0", mode=args.mode)).build()
    kiosk = ctx.kiosk
    session = kiosk.session
    games = getattr(ctx, "games", None)
    if args.course and getattr(ctx, "session", None) is not None:
        from posekiosk.app.session.library import Course

        items = [i for i in args.course.split(",") if i]

        def offer_course() -> None:  # (again after every library rebuild)
            lib = ctx.session.lib
            known = [i for i in items if lib.has(i)]
            if known and not any(c.id == "shots" for c in lib.courses):
                lib.courses.insert(0, Course(id="shots", name={"ko": "촬영 코스", "en": "Shot course"}, exercises=known,
                                             default=True))
            ctx.session.flow.cfg.course_ids = ("shots",)

        ctx.session.libraryChanged.connect(offer_course)
        offer_course()
    if ctx.fallback_ui:
        print("Main.qml failed to load:", *[m for _, m in qt_messages], sep="\n  ")
        ctx.shutdown()
        ctx.release()
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    only = {m for m in args.only.split(",") if m}
    state = {"n": 0, "seen": set(), "loops": 0, "t0": time.monotonic(), "written": [], "errors": 0, "geo": []}

    def key() -> tuple[str, str]:
        stage = session.stage
        if args.phase_shots and games is not None and kiosk.mode in ("wall", "quiz"):
            st = games.wall if kiosk.mode == "wall" else games.quiz
            phase = str(st.property("phase") or "")
            stage = f"{stage}-{phase}" if phase else stage
        return kiosk.mode, stage

    def grab(tag: tuple[str, str], suffix: str = "") -> None:
        if key() != tag:
            return
        if only and tag[0] not in only:
            return
        win = ctx.window
        if win is None:
            return
        t = time.perf_counter()
        # The window is never exposed, so it only renders when grabbed, and every grab builds a temporary scene graph
        # and tears it down again: the rebuilt video node needs the current frame again, and vector Shapes must be
        # told to re-process their paths (they keep no geometry across the teardown).
        kiosk.refreshVideo()
        try:  # in QML's own JavaScript: a Python walk of the items misses subtrees behind stale wrappers
            _probe_module().refresh_shapes(ctx)
        except Exception:  # noqa: BLE001 - fall back to the Python walk
            refresh_shapes(win.contentItem())
        image = win.grabWindow()
        ms = (time.perf_counter() - t) * 1000
        image.setDevicePixelRatio(1.0)
        mode, stage = tag
        name = f"{args.prefix}{state['n']:02d}_{mode}" + (f"_{stage}" if stage and stage != mode else "") + suffix
        state["n"] += 1
        small = image.scaled(int(image.width() * args.scale), int(image.height() * args.scale),
                             Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        path = args.out / f"{name}.png"
        small.save(str(path))
        if args.full:
            image.save(str(args.out / f"{name}_full.png"))
        state["written"].append(str(path))
        if not args.no_crops and args.aspect == "tower" and mode in ("join", "notice", "course", "duel", "wall"):
            crop = image.copy(QRect(0, 460, image.width(), 2060))
            crop = crop.scaled(int(crop.width() * 0.6), int(crop.height() * 0.6), Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
            crop.save(str(args.out / f"{name}_mirror.png"))
        if args.geometry:
            try:
                state["geo"].append({"shot": name, "mode": mode, "stage": stage, "language": kiosk.language,
                                     **geometry(ctx)})
            except Exception as exc:  # noqa: BLE001 - a broken measurement must not stop the walk
                log.warning("geometry of %s failed: %s", name, exc)
        log.info("shot %s (%.0f ms grab)", path.name, ms)

    def schedule(tag: tuple[str, str]) -> None:
        dur = float(session.stageDuration)
        settle = args.settle if dur <= 0 else min(args.settle, 0.6 * dur / args.speed)
        QTimer.singleShot(int(settle * 1000), lambda: grab(tag))
        for i, at in enumerate(EXTRA.get((tag[0], tag[1].split("-")[0]), ())):
            QTimer.singleShot(int(at / args.speed * 1000), lambda i=i: grab(tag, f"_{chr(98 + i)}"))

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

    def periodic() -> None:
        k = key()
        if k[0] in ("course", "duel", "wall", "quiz"):
            grab(k, f"_t{int(time.monotonic() - state['t0'])}")
        QTimer.singleShot(int(args.every * 1000), periodic)

    kiosk.modeChanged.connect(changed)
    session.changed.connect(changed)
    if args.phase_shots and games is not None:
        games.wall.phaseChanged.connect(changed)
        games.quiz.phaseChanged.connect(changed)
    if args.every > 0:
        QTimer.singleShot(int(args.every * 1000), periodic)
    if args.kill_at is not None and ctx.sim is not None:
        QTimer.singleShot(int(args.kill_at * 1000), lambda: ctx.sim.kill(args.kill_for, "drop"))
    QTimer.singleShot(int(args.max_seconds * 1000), ctx.app.quit)
    QTimer.singleShot(300, changed)
    code = ctx.exec()
    ctx.shutdown()
    ctx.release()
    if args.geometry:
        (args.out / f"{args.prefix}geometry.json").write_text(json.dumps(state["geo"], ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
    summary = {"exit": code, "pictures": len(state["written"]), "modes": ctx.modes_seen, "loops": state["loops"],
               "seconds": round(time.monotonic() - state["t0"], 1), "qt_warnings": qt_messages,
               "qt_counts": qt_message_counts}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
