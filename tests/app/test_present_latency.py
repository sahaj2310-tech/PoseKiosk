"""The latency KPI is timed at the frame swap (docs/KPI_PROTOCOL.md section 3; posekiosk.app.present).

Until 2026-11-16 the application measured frame arrival to the moment its GUI thread took the frame's result, before
anything was drawn. Now the KPI figure (``perf_sample.latency_*``) runs to the ``QQuickWindow.frameSwapped`` that
presented the frame; the hand-over figure is kept alongside (``perf_sample.handover_*``); frames the engine flags as
start-up frames (``warmup``) are left out of both and counted (``perf_sample.latency_excluded``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from posekiosk.app.present import SwapTimer

ROOT = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self) -> None:
        self.ns = 0

    def __call__(self) -> int:
        return self.ns

    def at_ms(self, ms: float) -> None:
        self.ns = int(ms * 1e6)


def test_a_frame_is_timed_from_arrival_to_the_swap_that_showed_it():
    clock = Clock()
    timer = SwapTimer(clock)
    timer.handed(1, int(100e6))  # arrived at 100 ms, handed to the scene
    clock.at_ms(118)
    timer.on_sync()  # the scene graph copies the state ...
    clock.at_ms(131)
    timer.on_swap()  # ... and presents it
    assert timer.take() == [(1, pytest.approx(31.0), False)]
    assert timer.take() == []


def test_frames_never_shown_are_not_counted():
    clock = Clock()
    timer = SwapTimer(clock)
    timer.handed(1, int(100e6))
    timer.handed(2, int(133e6))  # replaced before any synchronisation: frame 1 was never on the screen
    clock.at_ms(150)
    timer.on_sync()
    timer.on_swap()
    assert [(f, round(ms)) for f, ms, _ in timer.take()] == [(2, 17)]
    timer.handed(3, int(166e6))
    timer.on_sync()  # synchronised, but nothing had to be drawn: no swap ...
    clock.at_ms(400)
    timer.on_sync()  # ... before the next render (an animation): frame 3 is not counted 234 ms late
    timer.on_swap()
    assert timer.take() == []
    timer.on_swap()  # a swap with nothing synchronised (a render for another reason)
    assert timer.take() == [] and timer.swaps == 3 and timer.presented == 1


def test_start_up_frames_are_marked():
    clock = Clock()
    timer = SwapTimer(clock)
    timer.handed(1, int(10e6), warmup=True)
    clock.at_ms(2950)
    timer.on_sync()
    timer.on_swap()
    assert timer.take() == [(1, pytest.approx(2940.0), True)]


def test_the_aggregator_keeps_both_measures_and_the_left_out_frames():
    from posekiosk.data import PerfAggregator

    t = [0.0]
    agg = PerfAggregator(5.0, clock=lambda: t[0])
    for ms in (20.0, 22.0, 24.0):
        agg.add_presentation(ms)
    for ms in (12.0, 13.0, 14.0, 15.0):
        agg.add_handover(ms)
    agg.add_excluded()
    t[0] = 5.0
    s = agg.poll()
    assert s.latency_n == 3 and 20.0 <= s.latency_ms_p50 <= 24.0
    assert s.handover_hist["counts"] and 12.0 <= s.handover_ms_p50 <= 16.0 and s.latency_excluded == 1
    assert s.fps_present == pytest.approx(3 / 5.0)  # presented = swapped frames


DRIVER = r"""
import json, os, sys, threading, time
threading.Timer(150, lambda: os._exit(9)).start()
from pathlib import Path
data = Path(sys.argv[1])
from PySide6.QtCore import QCoreApplication, QEventLoop
from posekiosk.app.application import AppContext, Options

def spin(seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until is not None else True

ctx = AppContext(Options(sim="tour", preview="400x1150", mute=True, speed=1.0, configure_logging=False,
                         data_dir=str(data), overrides=["audio.volume.master=0.6", "audio.volume.speech=0.5",
                                                        "audio.volume.effects=0.5"])).build()
k = ctx.kiosk
rec = ctx.session.recorder
spin(10, lambda: k.engineConnected and k.swap.presented > 30)
# an engine start-up frame (flagged "warmup"): left out of both figures, counted
fields = {"frame_id": 10**6, "t_capture_ns": time.monotonic_ns() - 2_900_000_000, "t_done_ns": time.monotonic_ns(),
          "mode": "attract", "people": [], "runners": [], "warmup": True}
k._on_frame(fields, {})
spin(1.0)
rec.poll(force=True)
store = rec.store
store.flush()
rows = store.rows("perf_sample")
out = {"swap_timed": ctx.swap_timed, "timer": k.swap.describe(),
       "latency_n": sum(r["latency_n"] or 0 for r in rows),
       "latency_max": max((r["latency_ms_max"] or 0) for r in rows) if rows else None,
       "handover_rows": sum(1 for r in rows if r["handover_hist"]),
       "excluded": sum(r["latency_excluded"] or 0 for r in rows),
       "t_mono": all(r["t_mono"] is not None for r in rows), "rows": len(rows),
       "present_ms": k.status.property("presentMs"),
       "speech_volume": ctx.audio.speech_volume, "effects_volume": ctx.audio.effects_volume}
ctx.shutdown()
ctx.release()
print("REPORT " + json.dumps(out))
sys.stdout.flush()
os._exit(0)
"""


def test_the_running_app_times_frame_swaps_and_stores_both_measures(tmp_path):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path)], cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=180)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}"
    r = json.loads(lines[-1][len("REPORT "):])
    assert r["swap_timed"] and r["timer"]["attached"]
    assert r["timer"]["presented"] > 30 and r["latency_n"] > 30
    assert 0.0 < r["latency_max"] < 1000.0  # the start-up frame is not in it
    assert r["handover_rows"] >= 1 and r["excluded"] == 1
    assert r["t_mono"] and r["rows"] >= 1 and r["present_ms"] > 0.0
    # (item 3: speech starts at speech x master, effects at effects x master)
    assert r["speech_volume"] == pytest.approx(0.3) and r["effects_volume"] == pytest.approx(0.3)
