"""Render the administrator area page by page (development / visual review; not collected by pytest).

The real application runs against the simulator in a throw-away data folder seeded with a day of plausible kiosk
records and a known PIN (2468). Pictures go to ``var/shots/<prefix><aspect>_NN_<page>.png``.

The window is shown, but fully transparent, input-transparent, unfocusable and at the bottom of the z-order, so
nothing appears on the desktop. A window that is never shown would be cheaper, but every ``grabWindow()`` of a
never-exposed window builds a temporary scene graph and tears it down again, and Qt Quick Shapes that existed during
an earlier grab come back empty (measured: icons and the floor overlay vanish from the second grab on). An exposed
window keeps its scene graph, so every grab is complete.

Examples (project root, venv interpreter)::

    python tests/app/admin/admin_shots.py                       # tower and landscape, every page
    python tests/app/admin/admin_shots.py --aspect landscape --pages dashboard camera
    python tests/app/admin/admin_shots.py --calibrate           # also walk the calibration wizard
    python tests/app/admin/admin_shots.py --lang en --prefix adm_en_
    python tests/app/admin/admin_shots.py --software            # offscreen platform: no window on the desktop at all

With ``--software`` the window lives on Qt's offscreen platform with the software scene graph (the admin area uses no
shader effects, so the pictures match the GPU rendering apart from anti-aliasing details).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta

ROOT = pathlib.Path(__file__).resolve().parents[3]
SHOTS = ROOT / "var" / "shots"
ASPECTS = {"tower": (1337, 3840), "landscape": (2560, 1440), "portrait": (1080, 1920)}
PAGES = ("dashboard", "camera", "zone", "library", "courses", "settings", "data", "diagnostics")
PIN = "2468"


def seed(data_dir: pathlib.Path) -> None:
    """A known PIN and a day of kiosk records (sessions, surveys, performance windows, health entries)."""
    from posekiosk.core.security import hash_pin
    from posekiosk.data import (AttemptRecord, DataStore, HealthRecord, ParticipantRecord, PerfSample, SessionRecord,
                            SurveyRecord)

    (data_dir / "config.json").write_text(json.dumps({"app": {
        "admin_pin_hash": hash_pin(PIN, iterations=1000), "admin_pin_must_change": False}}), encoding="utf-8")
    rng = random.Random(7)
    now = datetime.now(UTC)
    start = now - timedelta(hours=3)
    store = DataStore(data_dir)
    t = start
    for i in range(23):
        mode = rng.choice(["course", "course", "duel", "game"])
        dur = rng.uniform(90, 300)
        sid = store.save_session(SessionRecord(mode=mode, language=rng.choice(["ko", "ko", "en"]),
                                               started_utc=t, ended_utc=t + timedelta(seconds=dur), duration_s=dur,
                                               end_reason="completed" if rng.random() < 0.8 else "abandoned"))
        for slot in range(2 if mode == "duel" else 1):
            pid = store.save_participant(ParticipantRecord(session_id=sid, slot=slot, stature_m=rng.uniform(1.5, 1.85),
                                                           joined_utc=t))
            score = rng.uniform(0.5, 0.97)
            store.save_attempt(AttemptRecord(session_id=sid, participant_id=pid, exercise_id="neck_side_tilt",
                                             started_utc=t, ended_utc=t + timedelta(seconds=40), duration_s=40,
                                             score=score, passed=score > 0.7, outcome="completed"))
            store.add_survey(SurveyRecord(rating=rng.choice([5, 5, 5, 4, 4, 3]), session_id=sid, participant_id=pid,
                                          t_utc=t + timedelta(seconds=dur)))
        t += timedelta(seconds=dur + rng.uniform(60, 400))
    # Pose Wall runs within the last half hour (today's board on the Data page is read from them)
    for i, points in enumerate((900, 450, 1500, 600, 1250, 300)):
        t_run = now - timedelta(minutes=30 - 4 * i)
        sid = store.save_session(SessionRecord(mode="game", language="ko", started_utc=t_run, duration_s=70,
                                               ended_utc=t_run + timedelta(seconds=70), end_reason="completed"))
        pid = store.save_participant(ParticipantRecord(session_id=sid, slot=0, stature_m=1.7, joined_utc=t_run))
        store.save_attempt(AttemptRecord(session_id=sid, participant_id=pid, exercise_id="pose_wall", started_utc=t_run,
                                         ended_utc=t_run + timedelta(seconds=60), duration_s=60, outcome="completed",
                                         details={"points": points, "best_streak": 2 + i, "passes": 4 + i, "misses": 3,
                                                  "nick": [(3 * i + 1) % 12, (5 * i + 2) % 12]}))
    w = start
    for i in range(160):
        fps = rng.gauss(26.5, 1.6)
        store.add_perf_sample(PerfSample(fps_camera=30.0, fps_pipeline=fps, ms_p95_total=rng.gauss(31, 3), people=1,
                                         engaged=1, interval_s=5.0, camera_ok=True, t_utc=w,
                                         latency_ms_p50=rng.gauss(62, 4), latency_ms_p95=rng.gauss(78, 5),
                                         latency_n=150))
        w += timedelta(seconds=5)
    store.add_health(HealthRecord("supervisor", "start", t_utc=start - timedelta(minutes=5)))
    store.add_health(HealthRecord("engine", "start", t_utc=start - timedelta(minutes=4)))
    store.add_health(HealthRecord("app", "start", t_utc=start - timedelta(minutes=4)))
    store.add_health(HealthRecord("camera", "camera_lost", {"reason": "USB reset"}, t_utc=start + timedelta(minutes=50)))
    store.add_health(HealthRecord("camera", "camera_restored", t_utc=start + timedelta(minutes=50, seconds=4)))
    store.close()


def hide_window(win) -> None:
    """Show the window for rendering without anything appearing on the desktop (see the module docstring)."""
    from PySide6.QtCore import Qt

    win.setFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus
                 | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowStaysOnBottomHint)
    win.setOpacity(0.0)
    win.setPosition(0, 0)
    win.show()


SCROLL_JS = """(function (fraction) {
    let n = 0
    function walk(item) {
        if (!item || !item.visible)
            return
        if (item.flickableDirection !== undefined && item.contentHeight > item.height + 200) {
            item.contentY = (item.contentHeight - item.height) * fraction
            n++
        }
        for (let i = 0; i < item.children.length; i++)
            walk(item.children[i])
    }
    walk(contentItem)
    return n
})(%r)"""


def scroll_pages(ctx, fraction: float) -> None:
    """Scroll every long Flickable on screen to ``fraction`` of its length.

    The walk runs as a QML expression scoped to the window: Python wrappers of QML-created items (the content item,
    findChild results, even a helper item parented into the scene) can go stale after page switches with PySide6
    6.12, so nothing here holds one.
    """
    from PySide6.QtQml import QQmlExpression

    expression = QQmlExpression(ctx.engine.rootContext(), ctx.window, SCROLL_JS % float(fraction))
    expression.evaluate()
    if expression.hasError():
        print("scroll failed:", expression.error().toString(), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aspect", choices=(*ASPECTS, "both"), default="both")
    ap.add_argument("--pages", nargs="*", default=list(PAGES))
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--prefix", default="admin_")
    ap.add_argument("--calibrate", action="store_true", help="also walk the calibration wizard")
    ap.add_argument("--pin-only", action="store_true")
    ap.add_argument("--software", action="store_true")
    ap.add_argument("--scroll", type=float, default=0.0, help="scroll each page by this fraction before the shot")
    args = ap.parse_args(argv)
    aspects = list(ASPECTS)[:2] if args.aspect == "both" else [args.aspect]
    if len(aspects) > 1:
        code = 0
        for a in aspects:
            sub = [sys.executable, __file__, "--aspect", a, "--lang", args.lang, "--scale", str(args.scale),
                   "--prefix", args.prefix, "--pages", *args.pages]
            if args.calibrate:
                sub.append("--calibrate")
            if args.software:
                sub.append("--software")
            if args.scroll > 0:
                sub += ["--scroll", str(args.scroll)]
            import subprocess

            code |= subprocess.call(sub)
        return code

    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    if args.software:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_QUICK_BACKEND"] = "software"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import threading

    threading.Timer(75, lambda: os._exit(9)).start()  # never leave a window behind (keep --pages lists short)
    data_dir = pathlib.Path(tempfile.mkdtemp(prefix="admin_shots_"))
    seed(data_dir)

    from PySide6.QtCore import QCoreApplication, QEventLoop, Qt

    from posekiosk.app.application import AppContext, Options, qt_messages

    def spin(seconds: float, until=None) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            if until is not None and until():
                return True
            time.sleep(0.005)
        return bool(until()) if until is not None else True

    w, h = ASPECTS[aspects[0]]
    ctx = AppContext(Options(sim="tour", preview=f"{w}x{h}", mute=True, configure_logging=False, show=False,
                             rotate="0", data_dir=str(data_dir), lang=args.lang)).build()
    kiosk, admin = ctx.kiosk, ctx.admin
    SHOTS.mkdir(parents=True, exist_ok=True)

    if args.software:
        ctx.window.show()  # offscreen platform: exposed for the scene graph, nothing appears on the desktop
    else:
        hide_window(ctx.window)

    def grab(tag: str, page: str = "") -> None:
        """Save the window as ``<prefix><aspect>_NN_<tag>.png``; NN is the page's place in the navigation (00 = PIN),
        so that pictures from several short runs sort in the order of the admin area."""
        win = ctx.window
        image = win.grabWindow()
        image.setDevicePixelRatio(1.0)
        small = image.scaled(int(image.width() * args.scale), int(image.height() * args.scale),
                             Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        number = PAGES.index(page) + 1 if page in PAGES else 0
        path = SHOTS / f"{args.prefix}{aspects[0]}_{number:02d}_{tag}.png"
        small.save(str(path))
        print("shot", path.name, flush=True)

    spin(4.0, lambda: kiosk.exercises and kiosk.people)
    spin(1.5)
    kiosk.go("admin")
    spin(1.0)
    for d in PIN[:2]:
        admin.pin.press(d)
    spin(0.6)
    grab("pin")
    if args.pin_only:
        ctx.shutdown()
        ctx.release()
        os._exit(0)
    for d in PIN[2:]:
        admin.pin.press(d)
    admin.pin.submit()
    spin(10, lambda: admin.unlocked)
    spin(1.0)
    for page in args.pages:
        admin.setPage(page)
        spin(2.0 if page in ("dashboard", "data", "library") else 1.2)
        if args.scroll > 0:
            scroll_pages(ctx, args.scroll)
            spin(0.6)
        grab(page, page)
        if page == "camera" and args.calibrate:
            admin.camera.calibStart()
            spin(9.0)
            grab("calib_collecting", page)
            spin(14.0, lambda: admin.camera.wizard.get("progress", {}).get("ready"))
            admin.camera.calibApply("", "", "")
            spin(20.0, lambda: admin.camera.wizard.get("stage") in ("result", "failed"))
            spin(1.0)
            grab("calib_result", page)
    for level, text in qt_messages:
        print("QT", level, text, flush=True)
    ctx.shutdown()
    ctx.release()
    os._exit(0)


if __name__ == "__main__":
    try:
        exit_code = main()
    except BaseException:  # noqa: BLE001 - a failed run must not leave its window (and the app threads) behind
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    sys.exit(exit_code)
