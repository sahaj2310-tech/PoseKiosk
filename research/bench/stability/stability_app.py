"""Stability-run application child: the real kiosk application, driven through the visitor flow in a loop.

The supervisor starts this script instead of ``python -m posekiosk.app`` (``--child app=[...]``). It builds the same
:class:`posekiosk.app.application.AppContext` the kiosk builds - engine pipe and key from the supervisor's environment,
data folder POSEKIOSK_DATA_DIR, the app's own logging into ``<data>\\log\\app.log`` - and then, inside the application's
event loop, walks the visitor phases of ``tests/app/engine_walk.py`` over and over with idle attract periods in between:
course (a few exercises, then quit), course to the end (results, survey), the body quiz, duel, Pose Wall with one and
with two players, Pose Studio open / capture / try / close, the administrator area (every page; the calibration wizard
started and cancelled every other time).

Differences to the kiosk, all deliberate (docs in research/results/stability/<date>/report.md):

* a 1337 x 3840 window (high-DPI scaling off, one canvas unit = one pixel as on the tower), not frameless full screen,
  so the desktop of the shared PC stays usable; the process gets the kiosk's ``tune_process("app")`` (high priority,
  1 ms timer), which ``application`` only applies in full screen;
* **heartbeat**: until 2026-11-16 the product application never called ``posekiosk.supervisor.heartbeat.beat`` (the
  supervisor killed it as hung 120 s after every start - see the 2026-11-15 report) and this driver beat for it from a
  GUI-thread timer every 250 ms. Since then ``AppContext`` beats itself (the same GUI-thread timer) and the driver only
  lets the supervisor's WM_CLOSE through once a stop is requested; ``--no-beat`` still disables the driver's own beat;
* ``--memprobe``: after every phase (back on attract) tracemalloc, Python object, PySide wrapper and QObject counts,
  as deltas per phase and per cycle, into ``memprobe.jsonl`` (defect 4 of the 2026-11-15 run);
* speech volume 0 (``audio.volume.speech`` is not wired to the speech engine) and effects at master volume 0 through
  the data folder's config.json: the audio paths run, silently, at night;
* visitors join by touch (``Kiosk.choose("engage")``): a still replay frame cannot raise a hand.

Measurements, one JSON line per 30 s window in ``--out``/app_windows.jsonl (read by monitor.py): GUI frame intervals
(``QQuickWindow.afterAnimating``, GUI thread), GUI-thread timer lateness, engine status (fps, per-stage ms, NPU state),
per-frame latency (capture -> engine done, capture -> GUI receipt), link statistics, Qt / Python warnings, phase.
Histograms (sparse, 1-ms bins) let the analysis merge windows exactly. Phase events go to driver_events.jsonl.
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
PIN = "2468"
PHASES = ("visitor", "duel", "wall", "studio", "quiz", "wall2", "admin", "course_full")
ADMIN_PAGES = ("dashboard", "camera", "zone", "library", "courses", "settings", "data", "diagnostics")
IDLE_S = (45.0, 120.0, 75.0)  #: idle attract periods between phases, in turn
PHASE_LIMIT_S = 300.0  #: a phase that takes longer is abandoned (noted) and the kiosk sent back to attract


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def hist(values: list[float], cap: int) -> dict[str, int]:
    """Sparse 1-ms histogram; values >= cap go to bin ``cap``."""
    out: dict[str, int] = {}
    for v in values:
        b = str(min(int(v), cap))
        out[b] = out.get(b, 0) + 1
    return out


class Collector(logging.Handler):
    """Counts WARNING-or-worse records of the application's own loggers (not Qt, counted separately)."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.count = 0
        self.recent: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("posekiosk.stability") or record.name == "posekiosk.qt":
            return
        self.count += 1
        self.recent.append(f"{record.levelname} {record.name}: {record.getMessage()}"[:300])
        del self.recent[:-20]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True, help="results folder (app_windows.jsonl etc.)")
    ap.add_argument("--size", default="1337x3840")
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--live-seconds", type=float, default=8.0)
    ap.add_argument("--exercise", default="standing_side_bend")
    ap.add_argument("--no-beat", action="store_true", help="do not beat for the app (shows the product as shipped)")
    ap.add_argument("--phases", default=",".join(PHASES), help="comma-separated phases to cycle through")
    ap.add_argument("--admin-pages", default=",".join(ADMIN_PAGES),
                    help="comma-separated administrator pages of the admin phase")
    ap.add_argument("--idle", default=None, help="comma-separated idle seconds between phases (default 45,120,75)")
    ap.add_argument("--no-probe", action="store_true",
                    help="no measurement hooks on the window and the link (isolates the product from this driver)")
    ap.add_argument("--memprobe", action="store_true",
                    help="tracemalloc + object / wrapper / QObject counts after every phase into memprobe.jsonl "
                         "(slow; give the supervisor --tuning watchdog_s=120)")
    ap.add_argument("--observe", action="store_true",
                    help="drive nothing (no phases, no touches, no language switch): idle attract only, every mode "
                         "change and every change of the people count logged to driver_events.jsonl (the empty-room "
                         "phantom check on the real camera, 8-hour soak of 2026-11-16)")
    args = ap.parse_args(argv)
    phases = tuple(p for p in args.phases.split(",") if p)
    admin_pages = tuple(p for p in args.admin_pages.split(",") if p)
    idle_s = tuple(float(x) for x in args.idle.split(",")) if args.idle else IDLE_S
    try:  # operator overrides during a run (read at every start of this child): {"admin_pages": [...]}
        overrides = json.loads((args.out / "driver_overrides.json").read_text(encoding="utf-8"))
        if isinstance(overrides.get("admin_pages"), list):
            admin_pages = tuple(str(p) for p in overrides["admin_pages"])
        if isinstance(overrides.get("phases"), list) and overrides["phases"]:
            phases = tuple(str(p) for p in overrides["phases"] if str(p) in PHASES)
    except (OSError, ValueError, AttributeError):
        overrides = {}

    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    windows_path = out / "app_windows.jsonl"
    events_path = out / "driver_events.jsonl"
    state_path = out / "driver_state.json"
    t_process = time.monotonic()

    from PySide6.QtCore import QObject, QTimer, Slot

    from posekiosk.app.application import AppContext, Options, qt_message_counts
    from posekiosk.supervisor import heartbeat

    log = logging.getLogger("posekiosk.stability")
    ctx = AppContext(Options(preview=args.size, mute=False, rotate="0", show=True)).build()
    collector = Collector()
    logging.getLogger().addHandler(collector)
    kiosk, session = ctx.kiosk, ctx.kiosk.session
    try:  # the kiosk's process settings (application applies them only in full screen)
        from posekiosk.platform import win as winplat

        winplat.tune_process("app")
        ctx._tuned = True
    except Exception:  # noqa: BLE001
        log.warning("tune_process(app) failed", exc_info=True)
    if ctx.audio is not None:
        ctx.audio._speech_volume = 0.0  # silent speech (see the module docstring)
    want_w, want_h = (int(v) for v in args.size.lower().split("x"))
    win = ctx.window
    if win is not None and (win.width(), win.height()) != (want_w, want_h):
        # Windows clamps a framed window to the monitor (1440 px here); a frameless one keeps the tower's 1337 x 3840
        # (it runs off the bottom of the monitor; the whole canvas is still rendered every frame).
        from PySide6.QtCore import QRect, Qt

        geo = win.screen().geometry()
        win.setFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
        win.setGeometry(QRect(geo.x() + max(0, (geo.width() - want_w) // 2), geo.y(), want_w, want_h))
        win.show()
    # The PC is shared tonight: a stray key or click from another session's automation must not reach this window
    # (in preview mode Escape quits the application with exit code 0, which the supervisor takes for an administrator's
    # stop - observed once at 22:50:47). No focus, no input, and a close request is refused and logged.
    from PySide6.QtCore import QEvent, QObject as _QObject, Qt as _Qt

    if win is not None:
        win.setFlags(win.flags() | _Qt.WindowType.WindowTransparentForInput | _Qt.WindowType.WindowDoesNotAcceptFocus)
        win.setTitle("POSEKIOSK stability run - do not close")
        win.show()

    class CloseGuard(_QObject):
        allow = False  #: set once the supervisor asked for an orderly stop (its WM_CLOSE must then work)

        def eventFilter(self, obj, event):  # noqa: N802 - Qt API
            if event.type() == QEvent.Type.Close and not self.allow:
                event.ignore()
                emit(events_path, {"kind": "close_blocked"})
                return True
            return False

    close_guard = CloseGuard()
    if win is not None:
        win.installEventFilter(close_guard)

    def emit(path: pathlib.Path, record: dict) -> None:
        record = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "t_unix": round(time.time(), 2), **record}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    try:
        persisted = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        persisted = {}
    st = {"phase_index": int(persisted.get("phase_index", 0)), "cycle": int(persisted.get("cycle", 0)),
          "phase": "start", "phase_t0": time.monotonic(), "notes": [], "failed": 0}
    skipped = None
    if persisted.get("in_phase"):  # the previous process ended inside this phase: do not walk into it again at once
        skipped = persisted["in_phase"]
        st["phase_index"] += 1
        if st["phase_index"] % max(1, len(phases)) == 0:
            st["cycle"] += 1
    win = ctx.window
    emit(events_path, {"kind": "app_start", "pid": os.getpid(), "window": [win.width(), win.height()] if win else None,
                       "content": [win.contentItem().width(), win.contentItem().height()] if win else None,
                       "screen": win.screen().name() if win and win.screen() else None,
                       "resume_phase_index": st["phase_index"], "cycle": st["cycle"], "beat": not args.no_beat,
                       "skipped_after_end_in": skipped, "admin_pages": list(admin_pages), "overrides": overrides})

    # ------------------------------------------------------------------ measurements
    class Probe(QObject):
        def __init__(self) -> None:
            super().__init__()
            self.last_anim: float | None = None
            self.frame_ms: list[float] = []
            self.last_tick: float | None = None
            self.late_ms: list[float] = []
            self.status: list[dict] = []
            self.lat_engine: list[float] = []
            self.lat_gui: list[float] = []

        @Slot()
        def on_animating(self) -> None:  # GUI thread (threaded render loop: before the scene-graph sync)
            t = time.perf_counter()
            if self.last_anim is not None:
                self.frame_ms.append((t - self.last_anim) * 1e3)
            self.last_anim = t

        @Slot(object)
        def on_status(self, fields) -> None:
            if isinstance(fields, dict):
                self.status.append(fields)

        @Slot(object, object)
        def on_frame(self, fields, _arrays) -> None:
            try:
                tc = int(fields.get("t_capture_ns") or 0)
                td = int(fields.get("t_done_ns") or 0)
            except (TypeError, ValueError, AttributeError):
                return
            if tc > 0:
                now = time.monotonic_ns()
                self.lat_gui.append((now - tc) / 1e6)
                if td >= tc:
                    self.lat_engine.append((td - tc) / 1e6)

    probe = Probe()
    if not args.no_probe:
        if win is not None:
            win.afterAnimating.connect(probe.on_animating)
        ctx.link.statusReceived.connect(probe.on_status)
        ctx.link.frameReceived.connect(probe.on_frame)
    counters = {"link": dict(ctx.link.stats), "qt_warning": qt_message_counts.get("warning", 0),
                "qt_critical": qt_message_counts.get("critical", 0) + qt_message_counts.get("fatal", 0),
                "py": 0, "failed": 0, "connected_drops": 0, "was_connected": False}

    def on_connected(value: bool) -> None:
        if not value and counters["was_connected"]:
            counters["connected_drops"] += 1
        counters["was_connected"] = bool(value)

    ctx.link.connectedChanged.connect(on_connected)

    def on_reply(_msg_id: int, ok: bool, _data) -> None:
        if not ok:
            st["failed"] += 1

    kiosk.commandReplied.connect(on_reply)

    def write_window() -> None:
        s = probe.status
        fps = [float(x.get("fps_pipeline") or 0.0) for x in s]
        ms = [x.get("ms") or {} for x in s]

        def mean_of(key: str) -> float | None:
            vals = [float(m[key]) for m in ms if isinstance(m, dict) and m.get(key) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        last = s[-1] if s else {}
        npu = last.get("npu") or {}
        dev = last.get("devices") or {}
        p95 = [float(x["ms_p95_total"]) for x in s if x.get("ms_p95_total") is not None]
        frames = probe.frame_ms
        link_now = dict(ctx.link.stats)
        link_prev = counters["link"]
        counters["link"] = link_now
        qt_w = qt_message_counts.get("warning", 0)
        qt_c = qt_message_counts.get("critical", 0) + qt_message_counts.get("fatal", 0)
        rec = {
            "kind": "window", "cycle": st["cycle"], "phase": st["phase"],
            "phase_s": round(time.monotonic() - st["phase_t0"], 1), "mode": kiosk.mode, "stage": session.stage,
            "players": kiosk.playerCount, "people_in_view": len(kiosk.people or []),
            "connected": int(bool(kiosk.engineConnected)), "app_uptime_s": round(time.monotonic() - t_process, 1),
            "status_n": len(s), "eng_fps_mean": round(sum(fps) / len(fps), 2) if fps else None,
            "eng_fps_min": round(min(fps), 2) if fps else None, "eng_ms_total": mean_of("total"),
            "eng_ms_p95_max": round(max(p95), 2) if p95 else None, "eng_ms_pose": mean_of("pose"),
            "eng_ms_landmarks": mean_of("landmarks"), "eng_ms_detect": mean_of("detect"),
            "eng_ms_runners": mean_of("runners"), "eng_ms_publish": mean_of("publish"),
            "eng_memory_mb": last.get("memory_mb"), "eng_dropped": last.get("dropped"),
            "npu_state": npu.get("state"), "npu_detector": dev.get("detector"), "npu_pose": dev.get("pose"),
            "npu_crop": dev.get("crop"), "npu_degraded": dev.get("degraded"),
            "npu_inferences": npu.get("inferences"), "npu_timeouts": npu.get("timeouts"),
            "npu_wait_p50": npu.get("wait_ms_p50"), "npu_wait_p99": npu.get("wait_ms_p99"),
            "npu_losses_24h": npu.get("losses_24h"), "npu_quarantined": npu.get("quarantined"),
            "npu_restart_pending": npu.get("restart_pending"), "npu_graveyard": npu.get("graveyard"),
            "lat_engine_p50": pct(probe.lat_engine, 0.5), "lat_engine_p95": pct(probe.lat_engine, 0.95),
            "lat_engine_max": round(max(probe.lat_engine), 2) if probe.lat_engine else None,
            "lat_gui_p50": pct(probe.lat_gui, 0.5), "lat_gui_p95": pct(probe.lat_gui, 0.95),
            "lat_gui_max": round(max(probe.lat_gui), 2) if probe.lat_gui else None,
            "frames_n": len(frames), "frame_p50": pct(frames, 0.5), "frame_p95": pct(frames, 0.95),
            "frame_p99": pct(frames, 0.99), "frame_max": round(max(frames), 1) if frames else None,
            "frames_gt50": sum(1 for v in frames if v > 50), "frames_gt100": sum(1 for v in frames if v > 100),
            "frames_gt250": sum(1 for v in frames if v > 250), "frames_gt1000": sum(1 for v in frames if v > 1000),
            "gui_late_max": round(max(probe.late_ms), 1) if probe.late_ms else None,
            "gui_late_gt200": sum(1 for v in probe.late_ms if v > 200),
            "link_frames": link_now.get("frames", 0) - link_prev.get("frames", 0),
            "link_coalesced": link_now.get("coalesced", 0) - link_prev.get("coalesced", 0),
            "link_stalls": link_now.get("stalls", 0) - link_prev.get("stalls", 0),
            "link_connects": link_now.get("connects", 0) - link_prev.get("connects", 0),
            "link_drops": counters["connected_drops"],
            "qt_warning": qt_w - counters["qt_warning"], "qt_critical": qt_c - counters["qt_critical"],
            "py_warnings": collector.count - counters["py"], "failed_replies": st["failed"] - counters["failed"],
            "h_frame": hist(frames, 1000), "h_lat_engine": hist(probe.lat_engine, 500),
            "h_lat_gui": hist(probe.lat_gui, 500), "h_late": hist(probe.late_ms, 1000),
        }
        counters.update(qt_warning=qt_w, qt_critical=qt_c, py=collector.count, failed=st["failed"])
        counters["connected_drops"] = 0
        probe.frame_ms, probe.late_ms, probe.status, probe.lat_engine, probe.lat_gui = [], [], [], [], []
        if collector.recent:
            rec["warnings_recent"] = list(collector.recent)
            collector.recent.clear()
        emit(windows_path, rec)

    # ------------------------------------------------------------------ the walk (generators, as engine_walk.py)
    def wait(seconds: float, until=None):
        return float(seconds), until

    def note(text: str) -> None:
        log.info("stability: %s", text)
        st["notes"].append(text)

    def mode_is(*modes: str):
        return lambda: kiosk.mode in modes

    def join(players: int = 1):
        for _ in range(12):
            if kiosk.playerCount >= players:
                return
            kiosk.choose("engage")
            yield wait(1.5, lambda: kiosk.playerCount >= players)
        if kiosk.playerCount < players:
            note(f"touch join failed: {kiosk.playerCount} of {players} player(s)")

    def to_attract():
        if kiosk.mode in ("admin", "studio"):
            if kiosk.mode == "studio":
                ctx.studio.exit()
                yield wait(3, mode_is("admin"))
            ctx.admin.leave()
            yield wait(1.0)
            if dict(ctx.admin.get("pending") or {}):
                ctx.admin.resolvePending("discard")
            yield wait(5, mode_is("attract", "approach", "join"))
        if kiosk.mode not in ("attract", "approach", "join"):
            kiosk.choose("quit")
            yield wait(12, mode_is("attract", "approach", "join"))
        if kiosk.mode not in ("attract", "approach", "join"):
            note(f"to_attract: still {kiosk.mode}/{session.stage}; forcing attract")
            kiosk.go("attract")
            yield wait(5, mode_is("attract", "approach", "join"))
        yield wait(1.5)

    def start_course():
        yield from join(1)
        yield wait(6, mode_is("menu"))
        yield wait(1.0)
        kiosk.choose("course")
        yield wait(1.5)
        if kiosk.mode == "menu" and session.stage == "courses":
            choices = list(session.courseChoices or [])
            kiosk.choose(f"course:{choices[0]['id'] if choices else ''}")
        yield wait(25, lambda: kiosk.mode == "course" and session.stage == "intro")

    def phase_visitor():
        yield from start_course()
        yield wait(15, lambda: session.stage == "ready")
        yield wait(10, lambda: session.stage == "live")
        yield wait(args.live_seconds)
        index = session.exerciseIndex
        kiosk.choose("skip")
        yield wait(8, lambda: session.stage == "result")
        yield wait(15, lambda: session.exerciseIndex != index or kiosk.mode != "course")
        yield wait(10, lambda: session.stage == "live")
        yield wait(args.live_seconds)
        kiosk.choose("quit")
        yield wait(6, mode_is("goodbye"))
        yield wait(12, mode_is("attract", "approach", "join"))

    def phase_course_full():
        """A course to its end: each exercise live for a while, then skipped; quiz, results and survey answered."""
        yield from start_course()
        t0 = time.monotonic()
        live_since = None
        while time.monotonic() - t0 < 240:
            m, stg = kiosk.mode, session.stage
            if m == "course":
                if stg == "live":
                    live_since = live_since or time.monotonic()
                    if time.monotonic() - live_since > 12:
                        kiosk.choose("skip")
                        live_since = None
                        yield wait(2.0)
                        continue
                else:
                    live_since = None
            elif m == "results":
                yield wait(4.0)
                if kiosk.mode == "results":
                    kiosk.choose("next")
            elif m == "survey":
                yield wait(2.0)
                if kiosk.mode == "survey" and session.stage == "ask":
                    kiosk.choose("star5")
            elif m in ("goodbye", "attract", "approach", "join"):
                break
            yield wait(0.5)
        note(f"course_full ended in {kiosk.mode}/{session.stage} after {time.monotonic() - t0:.0f} s")

    def phase_quiz():
        yield from start_course()
        for _ in range(3):
            yield wait(10, lambda: kiosk.mode != "course" or session.stage == "intro")
            if kiosk.mode != "course":
                break
            yield wait(0.6)
            kiosk.choose("skip")
            yield wait(1.0)
        yield wait(10, mode_is("quiz"))
        note(f"quiz: mode={kiosk.mode} stage={session.stage}")
        yield wait(12.0)

    def phase_duel():
        yield from join(1)
        yield wait(6, mode_is("menu"))
        yield wait(1.0)
        kiosk.choose("duel")
        yield wait(1.5)
        yield from join(2)
        yield wait(10, mode_is("notice", "duel"))
        yield wait(25, lambda: kiosk.mode == "duel" and session.stage in ("intro", "count", "live"))
        yield wait(12, lambda: session.stage == "live")
        yield wait(15, lambda: session.stage == "verdict")
        note(f"duel: reached {kiosk.mode}/{session.stage}")
        yield wait(3.0)

    def phase_wall():
        yield from join(1)
        yield wait(6, mode_is("menu"))
        yield wait(1.0)
        kiosk.choose("wall")
        yield wait(20, mode_is("wall"))
        yield wait(20.0)

    def phase_wall2():
        yield from join(2)
        yield wait(6, mode_is("menu"))
        yield wait(1.0)
        kiosk.choose("wall")
        yield wait(20, mode_is("wall"))
        wall_state = ctx.games.wall
        yield wait(8, lambda: wall_state.get("phase") == "intro")
        yield wait(8, lambda: wall_state.get("phase") == "approach")
        yield wait(8, lambda: bool(wall_state.get("judging")))
        yield wait(8, lambda: wall_state.get("phase") == "result")
        note(f"wall2: players={kiosk.playerCount} phase={wall_state.get('phase')} split={wall_state.get('split')}")
        yield wait(8, lambda: wall_state.get("phase") == "approach")
        yield wait(3.0)

    def unlock_admin():
        admin = ctx.admin
        kiosk.go("admin")
        yield wait(1.5)
        if not admin.unlocked:
            for d in PIN:
                admin.pin.press(d)
            admin.pin.submit()
            yield wait(10, lambda: admin.unlocked)
        if not admin.unlocked:
            note("admin did not unlock")

    def phase_studio():
        yield from unlock_admin()
        studio, admin = ctx.studio, ctx.admin
        studio.open(args.exercise)
        admin.openStudio()
        yield wait(8, mode_is("studio"))
        yield wait(4.0)
        studio.capture()
        yield wait(12, lambda: studio.captureState in ("idle", "error"))
        note(f"studio capture: {studio.captureState} {studio.captureMessage}")
        yield wait(1.0)
        studio.tryIt()
        yield wait(15, lambda: studio.tryState == "running")
        yield wait(6.0)
        studio.stopTry()
        yield wait(2.0)
        studio.closeDocument()
        yield wait(1.0)
        studio.exit()
        yield wait(4, mode_is("admin"))
        admin.leave()
        yield wait(1.0)
        if dict(admin.get("pending") or {}):
            admin.resolvePending("discard")
        yield wait(5, mode_is("attract", "approach", "join"))

    def phase_admin():
        yield from unlock_admin()
        admin = ctx.admin
        for page in admin_pages:
            admin.setPage(page)
            yield wait(2.5)
        if st["cycle"] % 2 == 0 and "camera" in admin_pages:
            cam = admin.camera
            admin.setPage("camera")
            yield wait(1.5)
            cam.calibStart()
            yield wait(12, lambda: (cam.get("wizard").get("progress") or {}).get("samples", 0) > 0)
            yield wait(2.0)
            note(f"calibration: stage={dict(cam.get('wizard')).get('stage')}")
            cam.calibCancel()
            yield wait(1.5)
        admin.leave()
        yield wait(1.0)
        if dict(admin.get("pending") or {}):
            admin.resolvePending("discard")
        yield wait(5, mode_is("attract", "approach", "join"))

    # ------------------------------------------------------------------ memory probe (--memprobe)
    mem: dict = {"last": None, "cycle": None}

    def memprobe(phase: str) -> None:
        """Growth attributable to the phase that just ended (vs the previous phase end) and, at the end of a cycle,
        to the whole cycle: Python allocations by line (tracemalloc), Python objects by type, PySide wrappers by
        type, QObjects under the window by class, private bytes."""
        import collections
        import gc
        import tracemalloc

        import shiboken6

        t0 = time.perf_counter()
        if ctx.engine is not None:
            ctx.engine.collectGarbage()  # the JavaScript heap too: what remains after both collectors is kept
        gc.collect()
        snap = tracemalloc.take_snapshot().filter_traces(
            (tracemalloc.Filter(False, tracemalloc.__file__),
             tracemalloc.Filter(False, "<frozen importlib._bootstrap>")))
        types = collections.Counter(type(o).__name__ for o in gc.get_objects())
        wrappers = collections.Counter(type(o).__name__ for o in shiboken6.getAllValidWrappers())
        # Items of the scene by class, through childItems() only: PySide's findChildren() ties the wrappers it returns
        # to the (temporary) window wrapper, and when that goes they are invalidated although the objects live on -
        # a first version of this probe "deleted" the mirror's QVideoSink that way.
        qobjects: collections.Counter = collections.Counter()
        w = ctx.window
        if w is not None:
            stack = [w.contentItem()]
            while stack:
                it = stack.pop()
                try:
                    qobjects[it.metaObject().className()] += 1
                    stack.extend(it.childItems())
                except RuntimeError:
                    pass
            del stack
        try:
            from posekiosk.platform.sysinfo import process_memory

            private = round(float(process_memory().private_mb), 1)
        except Exception:  # noqa: BLE001
            private = None
        state = (snap, types, wrappers, qobjects, private)

        def delta(a: collections.Counter, b: collections.Counter, n: int = 12) -> list:
            d = collections.Counter(a)
            d.subtract(b)
            return [(k, v) for k, v in d.most_common(n) if v > 0]

        def diff(base, label: str) -> dict:
            bsnap, btypes, bwrap, bq, bpriv = base
            lines = snap.compare_to(bsnap, "lineno")[:15]
            grown = None if private is None or bpriv is None else round(private - bpriv, 1)
            return {"label": label, "private_mb_delta": grown,
                    "traced_kb_delta": round(sum(s.size_diff for s in snap.compare_to(bsnap, "filename")) / 1024, 1),
                    "lines": [(str(s.traceback), round(s.size_diff / 1024, 1), s.count_diff) for s in lines],
                    "types": delta(types, btypes), "wrappers": delta(wrappers, bwrap), "qobjects": delta(qobjects, bq)}

        rec: dict = {"kind": "memprobe", "phase": phase, "cycle": st["cycle"], "private_mb": private,
                     "traced_mb": round(sum(s.size for s in snap.statistics("filename")) / 2**20, 1),
                     "objects": sum(types.values()), "wrappers_n": sum(wrappers.values()),
                     "qobjects_n": sum(qobjects.values())}
        if mem["last"] is not None:
            rec["phase_delta"] = diff(mem["last"], f"after {phase}")
        if phase == phases[-1]:
            if mem["cycle"] is not None:
                rec["cycle_delta"] = diff(mem["cycle"], f"cycle {st['cycle']}")
            mem["cycle"] = state
        mem["last"] = state
        rec["probe_s"] = round(time.perf_counter() - t0, 2)
        emit(out / "memprobe.jsonl", rec)

    runners = {"visitor": phase_visitor, "duel": phase_duel, "wall": phase_wall, "studio": phase_studio,
               "quiz": phase_quiz, "wall2": phase_wall2, "admin": phase_admin, "course_full": phase_course_full}

    def persist(in_phase: str | None = None) -> None:
        try:
            state_path.write_text(json.dumps({"phase_index": st["phase_index"], "cycle": st["cycle"],
                                              "in_phase": in_phase}), encoding="utf-8")
        except OSError:
            pass

    def walk():
        yield wait(60, lambda: kiosk.engineConnected and kiosk.people and kiosk.exercises)
        yield wait(3.0)
        if args.memprobe:
            import tracemalloc

            tracemalloc.start(1)
        w = ctx.window
        emit(events_path, {"kind": "ready", "connected": bool(kiosk.engineConnected), "people": len(kiosk.people or []),
                           "exercises": len(kiosk.exercises or []), "mode": kiosk.mode,
                           "window": [w.x(), w.y(), w.width(), w.height()] if w else None,
                           "content": [w.contentItem().width(), w.contentItem().height()] if w else None})
        if args.observe:  # hands off: the kiosk is left alone on attract (mode / people changes go to the events)
            st["phase"], st["phase_t0"] = "observe", time.monotonic()
            while True:
                yield wait(3600.0)
        while True:
            name = phases[st["phase_index"] % len(phases)]
            st["phase"], st["phase_t0"], st["notes"] = name, time.monotonic(), []
            modes: list[str] = []
            st["modes"] = modes
            emit(events_path, {"kind": "phase_start", "phase": name, "cycle": st["cycle"]})
            persist(in_phase=name)
            ok, error = True, None
            try:
                yield from to_attract()
                gen = runners[name]()
                t0 = time.monotonic()
                for step in gen:
                    if time.monotonic() - t0 > PHASE_LIMIT_S:
                        ok, error = False, "phase time limit"
                        break
                    yield step
            except Exception as exc:  # noqa: BLE001 - note it and go on with the next phase
                ok, error = False, f"{type(exc).__name__}: {exc}"
                log.exception("stability phase %s failed", name)
            dur = time.monotonic() - st["phase_t0"]
            emit(events_path, {"kind": "phase_end", "phase": name, "cycle": st["cycle"], "ok": ok, "error": error,
                               "seconds": round(dur, 1), "modes": modes, "notes": st["notes"],
                               "end_mode": kiosk.mode, "end_stage": session.stage})
            if args.memprobe:
                yield from to_attract()  # measured on attract, where a phase's screens are gone
                yield wait(2.0)
                try:
                    memprobe(name)
                except Exception:  # noqa: BLE001
                    log.exception("stability: memprobe failed")
            st["phase_index"] += 1
            if st["phase_index"] % len(phases) == 0:
                st["cycle"] += 1
            persist()
            st["phase"], st["phase_t0"] = "idle", time.monotonic()
            try:
                yield from to_attract()
            except Exception:  # noqa: BLE001
                log.exception("stability: to_attract failed")
            idle = idle_s[st["phase_index"] % len(idle_s)]
            if st["phase_index"] % 5 == 0:  # the language switch re-renders every text
                kiosk.choose("language")
                yield wait(3.0)
                kiosk.choose("language")
            yield wait(idle)

    def on_mode() -> None:
        if args.observe:
            emit(events_path, {"kind": "mode", "mode": kiosk.mode, "stage": session.stage,
                               "players": kiosk.playerCount, "people": len(kiosk.people or [])})
        modes = st.get("modes")
        if isinstance(modes, list) and (not modes or modes[-1] != kiosk.mode):
            modes.append(kiosk.mode)

    kiosk.modeChanged.connect(on_mode)
    seen = {"people": 0}

    def on_people() -> None:  # --observe: a person (or a phantom) the app was told about
        n = len(kiosk.people or [])
        if n != seen["people"]:
            seen["people"] = n
            emit(events_path, {"kind": "people", "people": n, "mode": kiosk.mode, "players": kiosk.playerCount})

    if args.observe:
        kiosk.peopleChanged.connect(on_people)

    script = walk()
    pending = {"until": None, "end": 0.0}

    def tick() -> None:
        t = time.perf_counter()
        if probe.last_tick is not None:
            probe.late_ms.append(max(0.0, (t - probe.last_tick) * 1e3 - 50.0))
        probe.last_tick = t
        until = pending["until"]
        try:
            if time.monotonic() < pending["end"] and not (until is not None and until()):
                return
        except Exception:  # noqa: BLE001 - a condition on a vanished object: go on
            pass
        try:
            seconds, until = next(script)
        except StopIteration:
            return
        except Exception:  # noqa: BLE001
            log.exception("stability walk failed; it stops here (the application keeps running)")
            pending["end"] = float("inf")
            return
        pending["until"], pending["end"] = until, time.monotonic() + seconds

    product_beats = getattr(ctx, "_beat_timer", None) is not None  # posekiosk.app beats itself since 2026-11-16

    def beat() -> None:
        if args.no_beat:
            return
        if product_beats:  # the application beats and honours the stop request itself; only let its WM_CLOSE in
            if heartbeat.stop_requested() and not close_guard.allow:
                log.info("stability: the supervisor asked the application to stop")
                close_guard.allow = True
            return
        state = "session" if kiosk.playerCount else "idle"
        if heartbeat.beat("app", fps=0.0, state=state) or heartbeat.stop_requested():
            if not close_guard.allow:
                log.info("stability: the supervisor asked the application to stop")
            close_guard.allow = True
            # exit(), not quit(): Qt 6's quit() first closes every window and gives up when one refuses
            ctx.app.exit(0)

    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(tick)
    timer.start()
    beat_timer = QTimer()
    beat_timer.setInterval(250)
    beat_timer.timeout.connect(beat)
    beat_timer.start()
    window_timer = QTimer()
    window_timer.setInterval(int(args.window_s * 1000))
    window_timer.timeout.connect(write_window)
    window_timer.start()
    beat()
    code = ctx.exec()
    timer.stop()
    beat_timer.stop()
    window_timer.stop()
    try:
        write_window()
    except Exception:  # noqa: BLE001
        pass
    emit(events_path, {"kind": "app_exit", "code": code, "pid": os.getpid(), "exit_code_attr": ctx.exit_code})
    heartbeat.retire("app")
    ctx.shutdown()
    ctx.release()
    return code


if __name__ == "__main__":
    sys.exit(main())
