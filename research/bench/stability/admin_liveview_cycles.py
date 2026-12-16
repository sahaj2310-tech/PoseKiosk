"""Enter / leave the administrator pages that show the live picture, many times (defect 2 of the 2026-11-15 run).

    python research/bench/stability/admin_liveview_cycles.py --cycles 200 [--size 668x1920] [--dwell 0.6]

Not collected by pytest. Builds the real application (:class:`posekiosk.app.application.AppContext`) against the built-in
simulator (its frames carry pixels, so every ``AdmLiveView`` gets video and four skeletons), shows a framed window with
the default graphics (Direct3D 11, threaded render loop - the render thread is where the access violation happened),
unlocks the administrator area and then, per cycle:

    dashboard -> camera -> zone -> library -> leave the area (attract) -> back in (PIN)

each page held ``--dwell`` seconds, so every ``AdmLiveView`` is built, rendered with frames and skeletons, and torn
down again; the camera page's calibration wizard is started and cancelled every fifth cycle. One progress line per
cycle; ``RESULT {...}`` at the end (exit code 0). A native crash ends the process with 0xC0000005 (faulthandler
prints the Python stacks of every thread to stderr). Writes into a fresh data folder (``--data-dir``, default a
temporary one); stores no camera images.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
PIN = "2468"
PAGES = ("dashboard", "camera", "zone", "library")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycles", type=int, default=200)
    ap.add_argument("--size", default="668x1920", help="preview window size (default: half the tower canvas)")
    ap.add_argument("--dwell", type=float, default=0.6, help="seconds each page stays")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--software", action="store_true", help="software scene graph (the crash needs the default)")
    args = ap.parse_args(argv)
    faulthandler.enable(all_threads=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    data = pathlib.Path(args.data_dir or tempfile.mkdtemp(prefix="posekiosk-adm-cycles-"))
    data.mkdir(parents=True, exist_ok=True)
    from posekiosk.core.security import hash_pin

    cfg = data / "config.json"
    if not cfg.exists():
        cfg.write_text(json.dumps({"app": {"admin_pin_hash": hash_pin(PIN, iterations=1000),
                                           "admin_pin_must_change": False}}), encoding="utf-8")

    from PySide6.QtCore import QTimer

    from posekiosk.app.application import AppContext, Options, qt_message_counts

    ctx = AppContext(Options(sim="attract", preview=args.size, mute=True, rotate="0", data_dir=str(data),
                             software=args.software, configure_logging=False)).build()
    kiosk, admin = ctx.kiosk, ctx.admin
    t0 = time.monotonic()
    state = {"cycle": 0, "pages": 0, "enter": 0, "calib": 0, "error": None}

    def wait(seconds: float, until=None):
        return float(seconds), until

    def unlock():
        kiosk.go("admin")
        yield wait(0.5)
        if not admin.unlocked:
            for d in PIN:
                admin.pin.press(d)
            admin.pin.submit()
            yield wait(10, lambda: admin.unlocked)
        if not admin.unlocked:
            raise RuntimeError("the admin area did not unlock")
        state["enter"] += 1

    def walk():
        yield wait(30, lambda: kiosk.engineConnected)
        yield wait(1.0)
        for cycle in range(args.cycles):
            state["cycle"] = cycle + 1
            yield from unlock()
            for page in PAGES:
                admin.setPage(page)
                state["pages"] += 1
                yield wait(args.dwell)
                if page == "camera" and cycle % 5 == 4:
                    admin.camera.calibStart()
                    yield wait(args.dwell * 2)
                    admin.camera.calibCancel()
                    state["calib"] += 1
                    yield wait(args.dwell)
            admin.setPage("dashboard")  # leave the area from a live page: the whole area is torn down with it
            yield wait(args.dwell)
            admin.leave()
            yield wait(0.5)
            if dict(admin.get("pending") or {}):
                admin.resolvePending("discard")
            yield wait(5, lambda: kiosk.mode not in ("admin", "studio"))
            yield wait(args.dwell)
            print(f"cycle {cycle + 1}/{args.cycles} ok after {time.monotonic() - t0:.0f} s (mode {kiosk.mode})",
                  flush=True)

    script = walk()
    pending = {"until": None, "end": 0.0}

    def tick() -> None:
        until = pending["until"]
        try:
            if time.monotonic() < pending["end"] and not (until is not None and until()):
                return
        except Exception:  # noqa: BLE001 - a condition on a vanished object
            pass
        try:
            seconds, until = next(script)
        except StopIteration:
            ctx.request_exit(0, "admin cycles done") if hasattr(ctx, "request_exit") else ctx.app.exit(0)
            return
        except Exception as exc:  # noqa: BLE001
            state["error"] = f"{type(exc).__name__}: {exc}"
            ctx.app.exit(3)
            return
        pending["until"], pending["end"] = until, time.monotonic() + seconds

    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(tick)
    timer.start()
    code = ctx.exec()
    timer.stop()
    result = {"code": code, "cycles_done": state["cycle"] if state["error"] is None else state["cycle"] - 1,
              "cycles": args.cycles, "pages_shown": state["pages"], "admin_entries": state["enter"],
              "calibrations": state["calib"], "seconds": round(time.monotonic() - t0, 1), "error": state["error"],
              "qt_warnings": qt_message_counts.get("warning", 0), "qt_critical": qt_message_counts.get("critical", 0),
              "pid": os.getpid()}
    ctx.shutdown()
    ctx.release()
    print("RESULT " + json.dumps(result), flush=True)
    return 0 if state["error"] is None and code in (0, None) else 1


if __name__ == "__main__":
    sys.exit(main())
