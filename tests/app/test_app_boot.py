"""The whole application boots headless against the simulator's tour, walks attract -> join -> menu -> course,
receives frames, updates players and runners, and shuts down cleanly without a single Qt warning.

The app runs in a child process (QML type registration and the QGuiApplication are process-wide), with the offscreen
platform and the software scene graph, muted, and with the flow and simulator at 4x speed so the walk takes seconds.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DRIVER = r"""
import json, os, sys, threading, time
threading.Timer(80, lambda: os._exit(9)).start()          # watchdog: never hang the test run
from PySide6.QtCore import QTimer
from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

ctx = AppContext(Options(sim="tour", preview="400x1150", mute=True, speed=4.0, configure_logging=False,
                         data_dir=sys.argv[1])).build()
report = {"modes": [], "frames": 0, "video": 0, "players": 0, "runner_active": False, "runner_score": 0.0,
          "exercise": "", "people_max": 0, "fallback_ui": ctx.fallback_ui}
t0 = time.monotonic()

def poll():
    k = ctx.kiosk
    report["frames"] = ctx.link.stats["frames"]
    report["video"] = k.videoFrames
    report["players"] = max(report["players"], k.playerCount)
    report["people_max"] = max(report["people_max"], len(k.people))
    r = k.runner0
    if r.active:
        report["runner_active"] = True
        report["runner_score"] = max(report["runner_score"], r.score)
        report["exercise"] = r.exerciseId
    if (k.mode == "course" and report["runner_active"]) or time.monotonic() - t0 > 60:
        ctx.app.quit()
    else:
        QTimer.singleShot(50, poll)

QTimer.singleShot(50, poll)
code = ctx.exec()
t1 = time.monotonic()
ctx.shutdown()
ctx.release()
report["modes"] = ctx.modes_seen
report["shutdown_s"] = time.monotonic() - t1
report["exit"] = code
report["qt_warnings"] = qt_messages
report["qt_counts"] = qt_message_counts
report["threads"] = [t.name for t in threading.enumerate() if t.name.startswith("posekiosk")]
print("REPORT " + json.dumps(report))
sys.stdout.flush()
os._exit(0)
"""


def _ordered(seq: list[str], wanted: list[str]) -> bool:
    it = iter(seq)
    return all(any(m == w for m in it) for w in wanted)


def test_app_boots_runs_the_tour_and_shuts_down_cleanly(tmp_path):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}"
    report = json.loads(lines[-1][len("REPORT "):])

    assert report["exit"] == 0 and not report["fallback_ui"]
    assert _ordered(report["modes"], ["attract", "join", "menu", "notice", "course"]), report["modes"]
    assert report["frames"] > 100 and report["video"] > 50  # pixels fetched from the ring and pushed to the feed
    assert report["players"] >= 1 and report["people_max"] >= 1
    assert report["runner_active"] and report["exercise"] and 0.0 <= report["runner_score"] <= 1.0
    assert report["qt_warnings"] == [], report["qt_warnings"]
    assert report["qt_counts"]["critical"] == 0 and report["qt_counts"]["fatal"] == 0
    assert report["shutdown_s"] < 5.0 and report["threads"] == []


def test_memory_safety_net_restarts_only_when_nobody_takes_part(monkeypatch):
    """S9: with private bytes over app.restart_private_mb (1500 by default) and nobody taking part (attract, approach
    or join for a while, no player, nobody engaged or raising a hand), the app ends its event loop with the
    supervisor's EXIT_RESTART (10); never during a visit, never under the limit. Bystanders in view no longer hold it
    back for ever (2026-11-15 stability run: people stood in view all night, so the net could never fire); somebody in
    the zone holds it back for MEMORY_ZONE_IDLE_S (a visitor reading the join prompt). The memory reading is mocked."""
    from types import SimpleNamespace

    from posekiosk.app import application
    from posekiosk.app.application import AppContext, Options
    from posekiosk.supervisor import EXIT_RESTART

    exits: list[int] = []
    ctx = AppContext(Options())
    ctx.app = SimpleNamespace(exit=exits.append)
    clock = {"t": 100.0}
    ctx.kiosk = SimpleNamespace(mode="attract", people=[], playerCount=0, now=lambda: clock["t"], _mode_since=0.0,
                                _speed=1.0)
    assert not ctx.check_memory(1400.0) and exits == []  # under the limit
    ctx.kiosk.mode = "course"
    assert not ctx.check_memory(2400.0) and exits == []  # a visit is on
    for mode in ("menu", "admin", "studio", "results", "goodbye"):
        ctx.kiosk.mode = mode
        assert not ctx.check_memory(2400.0) and exits == []
    ctx.kiosk.mode, ctx.kiosk.people = "join", [{"trackId": 3, "engaged": True, "joinProgress": 1.0}]
    assert not ctx.check_memory(2400.0) and exits == []  # someone is engaged
    ctx.kiosk.people = [{"trackId": 3, "engaged": False, "joinProgress": 0.4}]
    assert not ctx.check_memory(2400.0) and exits == []  # someone is raising a hand to join
    ctx.kiosk.playerCount, ctx.kiosk.people = 1, []
    assert not ctx.check_memory(2400.0) and exits == []  # a player
    ctx.kiosk.playerCount, ctx.kiosk.mode, ctx.kiosk._mode_since = 0, "attract", 95.0
    assert not ctx.check_memory(2400.0) and exits == []  # attract only for 5 s
    ctx.kiosk._mode_since = 0.0
    ctx.kiosk.people = [{"trackId": 3, "engaged": False, "joinProgress": 0.0}, {"trackId": 4}]
    for mode in ("attract", "approach", "join"):  # bystanders only: the net fires (mode stable for MEMORY_IDLE_S)
        ctx.kiosk.mode = mode
        assert ctx.memory_restart_due(2400.0)
    # Somebody in the zone who has not raised a hand yet (reading the join prompt): held back for MEMORY_ZONE_IDLE_S.
    ctx.kiosk.people = [{"trackId": 3, "engaged": False, "joinProgress": 0.0, "inZone": True}, {"trackId": 4}]
    for mode in ("approach", "join"):
        ctx.kiosk.mode, ctx.kiosk._mode_since = mode, clock["t"] - application.MEMORY_ZONE_IDLE_S + 5.0
        assert application.MEMORY_ZONE_IDLE_S > application.MEMORY_IDLE_S + 5.0
        assert not ctx.memory_restart_due(2400.0), mode
        ctx.kiosk._mode_since = clock["t"] - application.MEMORY_ZONE_IDLE_S
        assert ctx.memory_restart_due(2400.0), mode  # a bystander who stays in the zone does not hold it for ever
    ctx.kiosk.mode, ctx.kiosk.people, ctx.kiosk._mode_since = "attract", [], 0.0
    monkeypatch.setattr("posekiosk.platform.sysinfo.process_memory",
                        lambda pid=None: SimpleNamespace(private_mb=1600.0))
    assert ctx.check_memory() and exits == [EXIT_RESTART] and ctx.exit_code == EXIT_RESTART == 10
    ctx.config = SimpleNamespace(get=lambda key: 0 if key == "app.restart_private_mb" else None)
    assert not ctx.memory_restart_due(99999.0)  # 0 switches the net off
    assert application.MEMORY_CHECK_S > 0
