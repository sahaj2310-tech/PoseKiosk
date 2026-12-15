"""Screenshots of the games in the real application (development / visual-review tool, not collected by pytest).

Runs the app against the simulator with a never-shown window (Direct3D 11 offscreen through ``grabWindow``, like
``tests/app/tour_shots.py``) and grabs a picture whenever the Pose Wall or the body quiz enters a new phase, plus a few
moments inside long phases (the wall's approach, the quiz's question). Duel screens are grabbed on stage changes.

    python tests/app/games/game_shots.py --scenario wall                 # var/shots/games_*.png
    python tests/app/games/game_shots.py --scenario course --speed 3     # the quiz after the third exercise
    python tests/app/games/game_shots.py --scenario duel --aspect landscape --prefix duel_land_
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
SHOTS = ROOT / "var" / "shots"
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440)}
log = logging.getLogger("posekiosk.game_shots")


def refresh_shapes(item) -> None:
    stack = [item]
    while stack:
        it = stack.pop()
        try:
            if it.metaObject().className().startswith("QQuickShape"):
                it.setProperty("asynchronous", True)
                it.setProperty("asynchronous", False)
            stack.extend(it.childItems())
        except RuntimeError:
            continue


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="wall")
    ap.add_argument("--aspect", choices=tuple(ASPECTS), default="tower")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--max-seconds", type=float, default=90.0)
    ap.add_argument("--scale", type=float, default=0.45)
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="games_")
    ap.add_argument("--out", type=pathlib.Path, default=SHOTS)
    ap.add_argument("--limit", type=int, default=40, help="stop after this many pictures")
    ap.add_argument("--extra", default="0.35,0.8", help="approach progress values to grab inside a wall")
    ap.add_argument("--quiz-every", type=int, default=0, help="course: a quiz after every n-th exercise (0 = default)")
    args = ap.parse_args(argv)
    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QTimer, Qt

    from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

    w, h = ASPECTS[args.aspect]
    ctx = AppContext(Options(sim=args.scenario, preview=f"{w}x{h}", mute=True, speed=args.speed, lang=args.lang,
                             seed=args.seed, configure_logging=False, show=False, rotate="0")).build()
    games = getattr(ctx, "games", None)
    kiosk = ctx.kiosk
    flow = getattr(getattr(ctx, "session", None), "flow", None)
    if args.quiz_every > 0 and flow is not None:
        flow.cfg.quiz_every = args.quiz_every
    args.out.mkdir(parents=True, exist_ok=True)
    state = {"n": 0, "seen": set(), "t0": time.monotonic(), "written": []}
    extras = [float(v) for v in args.extra.split(",") if v.strip()]

    def grab(tag: str) -> None:
        if state["n"] >= args.limit:
            QTimer.singleShot(200, ctx.app.quit)
            return
        win = ctx.window
        if win is None:
            return
        kiosk.refreshVideo()
        refresh_shapes(win.contentItem())
        image = win.grabWindow()
        image.setDevicePixelRatio(1.0)
        small = image.scaled(int(image.width() * args.scale), int(image.height() * args.scale),
                             Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        path = args.out / f"{args.prefix}{state['n']:02d}_{tag}.png"
        state["n"] += 1
        small.save(str(path))
        state["written"].append(str(path))
        log.info("shot %s", path.name)

    def later(seconds: float, tag: str) -> None:
        QTimer.singleShot(int(seconds * 1000), lambda: grab(tag))

    def poll() -> None:
        mode = kiosk.mode
        stage = kiosk.session.stage
        key = None
        if games is not None and games.active == "wall":
            wst = games.wall
            phase = wst.property("phase")
            idx = int(wst.property("index"))
            key = ("wall", phase, idx if phase in ("approach", "result") else -1)
            if key not in state["seen"]:
                state["seen"].add(key)
                later(0.35 if phase != "gameover" else 1.6, f"wall_{phase}_{max(idx, 0)}")
            if phase == "approach" and idx <= 1:
                p = float(wst.property("progress"))
                for e in extras:
                    k2 = ("wall_p", idx, e)
                    if p >= e and k2 not in state["seen"]:
                        state["seen"].add(k2)
                        grab(f"wall_approach_{idx}_p{int(e * 100)}")
        elif games is not None and games.active == "quiz":
            q = games.quiz
            phase = q.property("phase")
            key = ("quiz", phase, str(q.property("question").get("id", "")))
            if key not in state["seen"]:
                state["seen"].add(key)
                later(0.5 if phase != "ask" else 1.2, f"quiz_{phase}")
                if phase == "ask":
                    later(4.5 / max(args.speed, 0.1), "quiz_ask_b")
                if phase == "reveal":
                    later(2.0 / max(args.speed, 0.1), "quiz_reveal_b")
        else:
            key = ("mode", mode, stage)
            if key not in state["seen"] and mode in ("duel", "wall", "quiz", "results", "course"):
                state["seen"].add(key)
                later(0.9 / max(args.speed, 0.1) if mode != "duel" else 0.6, f"{mode}_{stage or 'x'}")
                if mode == "duel" and stage == "live":
                    later(3.0 / max(args.speed, 0.1), "duel_live_b")
        if mode == "results" and ("done",) not in state["seen"]:
            state["seen"].add(("done",))
            QTimer.singleShot(3000, ctx.app.quit)

    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(poll)
    timer.start()
    QTimer.singleShot(int(args.max_seconds * 1000), ctx.app.quit)
    code = ctx.exec()
    ctx.shutdown()
    ctx.release()
    print("SUMMARY " + json.dumps({"exit": code, "pictures": len(state["written"]), "modes": ctx.modes_seen,
                                   "seconds": round(time.monotonic() - state["t0"], 1), "qt_warnings": qt_messages,
                                   "qt_counts": qt_message_counts}, ensure_ascii=False))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
