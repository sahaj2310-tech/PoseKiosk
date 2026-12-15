"""Frame pacing of the GUI thread: does the application keep up with a 30 fps engine without stalling?

Development / measurement tool (not collected by pytest). Runs the real application in a small visible preview window
(GPU: Direct3D 11, the default threaded render loop, vsync) against the simulator at 30 fps, for about ten seconds,
and measures on the GUI thread only - nothing is connected to a render-thread signal (R7 7.4):

* the intervals between ``Kiosk.frameAdvanced`` emissions, received by a ``@Slot`` of a GUI-thread QObject through
  ``Qt.QueuedConnection`` (so the time includes the event-loop latency of the GUI thread);
* the time spent inside the frame handler (``Kiosk._on_frame``: pixels, video push, players, runners, overlays);
* the lateness of a 5 ms GUI-thread timer (event-loop stalls of any origin);
* frames the link coalesced because the GUI had not consumed the previous one.

Usage (from the project root, venv interpreter)::

    python tests/app/pacing_probe.py                 # course scenario, ~10 s, prints a JSON summary
    python tests/app/pacing_probe.py --scenario duel --seconds 8
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _dist(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {}
    v = sorted(values_ms)

    def q(p: float) -> float:
        return round(v[min(len(v) - 1, int(round(p * (len(v) - 1))))], 2)

    return {"n": len(v), "mean": round(statistics.fmean(v), 2), "median": q(0.5), "p95": q(0.95), "p99": q(0.99),
            "max": round(v[-1], 2), "min": round(v[0], 2)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="course")
    ap.add_argument("--seconds", type=float, default=8.0, help="measured seconds (after a 1.5 s warm-up)")
    ap.add_argument("--speed", type=float, default=2.0, help="flow speed (the simulator still sends 30 fps)")
    ap.add_argument("--preview", default="", help="window size WxH (default: tower aspect fitted to the monitor)")
    args = ap.parse_args(argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QObject, Qt, QTimer, Slot

    from posekiosk.app import state
    from posekiosk.app.application import AppContext, Options, qt_messages

    handler_ms: list[float] = []
    original = state.Kiosk._on_frame

    @Slot(object, object)
    def timed_on_frame(self, fields, arrays):  # noqa: ANN001 - same signature as Kiosk._on_frame
        t = time.perf_counter()
        original(self, fields, arrays)
        handler_ms.append((time.perf_counter() - t) * 1000.0)

    state.Kiosk._on_frame = timed_on_frame  # wraps the frame handler for this measurement run only

    warmup = 1.5
    ctx = AppContext(Options(sim=args.scenario, preview=args.preview, mute=True, speed=args.speed,
                             configure_logging=False, rotate="0", exit_after=warmup + args.seconds + 0.3)).build()

    class Probe(QObject):
        def __init__(self) -> None:
            super().__init__()
            self.t_frames: list[float] = []
            self.lateness: list[float] = []
            self._last_tick = 0.0
            self.recording = False

        @Slot()
        def on_frame(self) -> None:
            if self.recording:
                self.t_frames.append(time.perf_counter())

        @Slot()
        def on_tick(self) -> None:
            now = time.perf_counter()
            if self.recording and self._last_tick:
                self.lateness.append(max(0.0, (now - self._last_tick) * 1000.0 - 5.0))
            self._last_tick = now

    probe = Probe()
    ctx.kiosk.frameAdvanced.connect(probe.on_frame, Qt.ConnectionType.QueuedConnection)
    ticker = QTimer()
    ticker.setTimerType(Qt.TimerType.PreciseTimer)
    ticker.setInterval(5)
    ticker.timeout.connect(probe.on_tick)
    ticker.start()
    stats0: dict[str, int] = {}

    def start() -> None:
        probe.recording = True
        handler_ms.clear()
        stats0.update(ctx.link.stats)

    QTimer.singleShot(int(warmup * 1000), start)
    code = ctx.exec()
    probe.recording = False
    ticker.stop()
    stats1 = dict(ctx.link.stats)
    modes = list(ctx.modes_seen)
    stage = ctx.kiosk.session.stage
    ctx.shutdown()
    ctx.release()

    t = probe.t_frames
    intervals = [(b - a) * 1000.0 for a, b in zip(t, t[1:])]
    summary = {
        "scenario": args.scenario, "seconds": args.seconds, "exit": code, "modes": modes, "last_stage": stage,
        "frames_received": stats1["frames"] - stats0.get("frames", 0),
        "frames_coalesced": stats1["coalesced"] - stats0.get("coalesced", 0),
        "frame_advanced_interval_ms": _dist(intervals),
        "intervals_over_50ms": sum(1 for i in intervals if i > 50.0),
        "intervals_over_100ms": sum(1 for i in intervals if i > 100.0),
        "frame_handler_ms": _dist(handler_ms),
        "gui_timer_lateness_ms": _dist(probe.lateness),
        "qt_warnings": [m for _, m in qt_messages],
    }
    print("PACING " + json.dumps(summary, ensure_ascii=False))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
