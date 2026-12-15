"""The engine process: camera → perception → tracking → people → exercise runners → app.

One pipeline thread runs the per-frame loop; the camera has its own capture thread; the IPC server accepts and
receives commands in threads of its own. Everything the app needs per frame goes out in one ``frame`` message whose
``frame_id`` names the pixels in the shared-memory frame ring, so the app can always draw video and overlays from the
same instant.

The app may go away (restart, crash) while the engine runs on. Its replies belong to its connection: commands still
queued from a connection a newer one replaced, and pending ``capture_pose`` requests, are dropped. What it started ends
once it has been gone for ``APP_GONE_S`` (the delay after which the app itself shows "offline"): exercise runners,
pose identification and calibration collection stop without results (logged); people stay tracked and players stay
engaged, so a restarted app sees them in its first frames. A reconnection within ``APP_GONE_S`` keeps everything.
"""
from __future__ import annotations

import json
import logging
import math
import os
import pathlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core import protocol
from ..core.camera import CameraModel
from ..core.config import Config
from ..core.frames import FrameRing
from ..core.skeleton_def import LANDMARK_NAMES, NUM_LANDMARKS, NUM_SEGMENTS, SEGMENT_NAMES
from ..core.types import CompiledExercise
from ..perception.blazepose import BlazePose, BlazePoseConfig, is_npu
from ..perception.capture import CameraConfig, CameraSource
from ..perception.imaging import Frame
from . import npu as npu_book
from .library import Library, default_library
from .posefit import canonical_world as _canonical_world  # kept under its old name for callers of this module
from .server import EngineServer
from .tracker import Tracker, TrackerParams, Zone

log = logging.getLogger(__name__)
ROOT = pathlib.Path(__file__).resolve().parents[2]
ENGINE_VERSION = "0.2.0"
#: Seconds without an app after which what it started ends (= posekiosk.app.state.OFFLINE_AFTER_S: the app shows
#: "offline" and its visit ends after the same time, so a shorter outage is invisible to both).
APP_GONE_S = 2.0
#: Interval of ``calibration_progress`` events while calibrating (and one at once when a sample is accepted).
CALIB_PROGRESS_S = 0.5
#: How often an engine running in NPU quarantine reads npu_state.json again (also notices it was deleted).
QUARANTINE_CHECK_S = 60.0


def _wall_time() -> float:
    """Unix time of the NPU bookkeeping (replaced in tests)."""
    return time.time()


@dataclass(slots=True)
class EngineConfig:
    address: str = r"\\.\pipe\posekiosk-engine"
    authkey: bytes = b"posekiosk-dev"
    data_dir: pathlib.Path = ROOT / "var"
    model_dir: pathlib.Path = ROOT / "models" / "ov"
    variant: str = "full"
    #: first choices of perception.devices.pose / .detector; NPU stages get their crops from the GPU (or CPU) and the
    #: fused GPU graphs as a warm standby (posekiosk.perception.blazepose)
    landmark_device: str = "NPU"
    detector_device: str = "NPU"
    camera: CameraConfig = field(default_factory=CameraConfig)
    hfov_deg: float = 90.0  #: used until the camera is calibrated (dev camera: ~90 deg)
    camera_height_m: float = 1.9
    camera_pitch_deg: float = 15.0
    max_people: int = 4
    status_interval_s: float = 1.0
    #: the kiosk settings (``posekiosk.core.config.Config``): zone, scoring thresholds, strictness, hold override, camera
    #: choices. None: the built-in defaults, in memory only (tests).
    settings: Config | None = None


def camera_config_from_settings(settings: Config, base: CameraConfig | None = None) -> CameraConfig:
    """The capture settings of ``settings``: camera.device, preferred_modes, rotation_deg, and the controls the camera
    gets in every session once frames flow - power_line_hz as the UVC ``PowerlineFrequency`` control (0 leaves the
    driver's own setting alone), backlight_compensation as ``BacklightCompensation`` (-1 leaves it alone) and
    exposure_lock (held by ``posekiosk.perception.capture.ExposureHold``; off sets exposure and white balance back to
    automatic). Controls written with ``set_camera {controls}`` stay in ``base``."""
    cam = base if base is not None else CameraConfig()
    dev = str(settings.get("camera.device") or "").strip()
    cam.device = None if dev.lower() in ("", "auto") else (int(dev) if dev.isdigit() else dev)
    cam.preferred_modes = [str(m) for m in settings.get("camera.preferred_modes") or []]
    first = next((m for m in cam.preferred_modes if m), None)
    if first:
        from ..perception.capture import parse_mode_preference

        pref = parse_mode_preference(first)
        if pref is not None:
            cam.target_size = (pref[0], pref[1])
            if pref[2]:
                cam.target_fps = pref[2]
    cam.rotation_deg = int(settings.get("camera.rotation_deg")) % 360
    hz = int(settings.get("camera.power_line_hz") or 0)
    controls = dict(cam.controls)
    if hz in (50, 60):
        controls["PowerlineFrequency"] = (1 if hz == 50 else 2, False)  # UVC: 1 = 50 Hz, 2 = 60 Hz
    else:
        controls.pop("PowerlineFrequency", None)
    backlight = int(settings.get("camera.backlight_compensation"))
    own = dict(getattr(cam, "settings_controls", None) or {})
    if backlight in (0, 1):
        controls["BacklightCompensation"] = own["BacklightCompensation"] = (backlight, False)
    else:
        # -1: the driver's own value. A value this setting wrote before is no longer written in later sessions; one
        # written with set_camera is left as it is.
        mine = own.pop("BacklightCompensation", None)
        if mine is not None and controls.get("BacklightCompensation") == mine:
            controls.pop("BacklightCompensation", None)
    cam.controls = controls
    if hasattr(cam, "settings_controls"):
        cam.settings_controls = own
    cam.exposure_lock = bool(settings.get("camera.exposure_lock"))
    return cam


def _takes_arrays(handler):
    """Mark a ``_cmd_*`` handler that is called as ``handler(args, arrays)`` (the command's arrays, maybe empty)."""
    handler.takes_arrays = True
    return handler


class Engine:
    def __init__(self, cfg: EngineConfig, source: object | None = None) -> None:
        self.cfg = cfg
        self.settings: Config = cfg.settings if cfg.settings is not None else Config()
        self.data_dir = pathlib.Path(cfg.data_dir)
        (self.data_dir / "run").mkdir(parents=True, exist_ok=True)
        self.npu_book = npu_book.NpuLossBook(self.data_dir / "run" / npu_book.STATE_FILE, clock=lambda: _wall_time())
        self._npu_marked = False  #: npu_state.json says "running with the NPU" (cleared by an orderly exit)
        self.pose = self._make_pose(cfg)
        self.source = source if source is not None else CameraSource(cfg.camera)
        self.camera_model: CameraModel | None = None
        self.tracker: Tracker | None = None
        self.library: Library = default_library(ROOT, self.data_dir / "library")
        self.runners: dict[int, object] = {}
        self.identifiers: dict[int, object] = {}
        self.ring: FrameRing | None = None
        self._ring_serial = 0
        self.mode = "attract"
        self.server = EngineServer(cfg.address, cfg.authkey, on_connect=self._on_connect)
        self._hello_pending = True
        self._stop = False
        self._restart = False
        self._last_status = 0.0
        self._t_frames: deque[float] = deque(maxlen=90)
        self._ms_total: deque[float] = deque(maxlen=90)
        self._ms_stage: dict[str, deque[float]] = {k: deque(maxlen=90) for k in ("pose", "runners", "publish")}
        self._dropped = 0
        self._last_frame_id = 0
        #: Monotonic time when the first frame after preparing the models for a frame size was done; frames captured
        #: before it carry ``warmup`` (start-up self-test and first inferences, protocol.FRAME_FIELDS). None: not yet.
        self._ready_ns: int | None = None
        self._calib = None
        self._calibrating = False
        self._calib_next_progress = 0.0  #: monotonic time of the next calibration_progress event
        self._captures: list[dict] = []  #: pending "capture my pose" requests (studio), answered when complete
        self._fit_lock = threading.Lock()  #: mannequin fits of the studio run on worker threads, one at a time
        self._link_generation = 0  #: the app connection whose commands are being handled (EngineServer.generation)
        self._app_gone_handled = False  #: what the app started was already ended for the current outage
        self.screen = ""  #: the app screen behind the current mode (set_mode's "screen"), for status and recordings
        self.wanted_players = 1  #: participants the current app mode wants (set_players); reset by release_players
        self.recorder = None  #: an administrator test recording in progress (posekiosk.engine.recorder.Recorder)
        self._camera_reinit = False  #: re-decide the camera model with the next frame (another camera was chosen)
        self.calibration_note = ""  #: why a stored calibration was not used, for the admin page
        self._npu_loss_handled = False  #: the NPU loss of this process was reported (once)
        self._npu_restart_wanted = False  #: restart (exit 10) at the next idle attract moment to get the NPU back
        self._quarantine_over = False  #: this run started in NPU quarantine, which has ended since
        self._quarantine_next_check = time.monotonic() + QUARANTINE_CHECK_S
        self._idle_since: float | None = None  #: monotonic time since when the kiosk has been idle in attract
        self._npu_log_t = time.monotonic()
        self._npu_log_counts = (0, 0)
        self._health_threads: list[threading.Thread] = []
        self.stopped = threading.Event()  #: set when run() has finished its orderly exit

    # ------------------------------------------------------------------------------------------------ set-up
    def _make_pose(self, cfg: EngineConfig) -> BlazePose:
        """The pose models on the configured devices, unless the NPU is quarantined (posekiosk.engine.npu)."""
        s = self.settings
        detector, landmarks = cfg.detector_device, cfg.landmark_device
        limit = int(s.get("perception.npu_max_losses_per_day"))
        unclean = self.npu_book.take_unclean_exit()
        if unclean is not None and unclean["counted"]:
            log.error("counted as an NPU loss: %s", unclean["cause"])
        elif unclean is not None:
            log.warning("the previous engine (pid %s) used the NPU when it ended: not an NPU loss, %s",
                        unclean.get("pid"), unclean["cause"])
        until = self.npu_book.quarantine_until(limit) if (is_npu(detector) or is_npu(landmarks)) else None
        if until is not None:
            detector = npu_book.without_npu(detector, s.get("perception.devices.detector"))
            landmarks = npu_book.without_npu(landmarks, s.get("perception.devices.pose"))
            log.warning("NPU quarantined until %s: %d NPU losses in the last 24 h (perception.npu_max_losses_per_day "
                        "%d); detector on %s, pose on %s", time.strftime("%Y-%m-%d %H:%M", time.localtime(until)),
                        len(self.npu_book.recent()), limit, detector, landmarks)
        # The NPU self-tests at start-up can abort the process too: they are inside the mark (cleared right after).
        uses_npu = is_npu(detector) or is_npu(landmarks)
        # Every call into the NPU plugin is flagged in run\npu_inflight.bin (read above, for the previous engine), so
        # that the next start counts an unclean end of this one only when it happened inside an NPU call.
        self.npu_inflight = npu_book.NpuInflight(self.npu_book.inflight_path) if uses_npu else None
        if uses_npu:
            self.npu_book.mark_running()
        try:
            pose = BlazePose(BlazePoseConfig(
                model_dir=cfg.model_dir, variant=cfg.variant, landmark_device=landmarks, detector_device=detector,
                cache_dir=self.data_dir / "ov_cache", max_people=cfg.max_people,
                npu_crop_device=str(s.get("perception.npu_crop_device")),
                npu_watchdog_ms=float(s.get("perception.npu_watchdog_ms")), npu_inflight=self.npu_inflight))
        finally:
            if uses_npu:
                self.npu_book.clear_running()
        self.npu_quarantined_until = until
        if until is not None:
            pose.degrade(f"npu_quarantined: {len(self.npu_book.recent())} NPU losses in 24 h, until "
                         f"{time.strftime('%m-%d %H:%M', time.localtime(until))}")
        return pose

    def npu_fields(self) -> dict:
        """NPU state for status and hello: the perception layer's counters plus the engine's loss bookkeeping."""
        out = self.pose.npu_status()
        limit = int(self.settings.get("perception.npu_max_losses_per_day"))
        quarantined = self.npu_quarantined_until is not None and not self._quarantine_over
        out.update(losses_24h=len(self.npu_book.recent()), max_losses_per_day=limit, quarantined=quarantined,
                   restart_pending=self._npu_restart_wanted)
        if quarantined:
            out["state"] = "quarantined"
        return out

    def _check_npu(self) -> None:
        """Report an NPU loss once (event, log, health row, npu_state.json) and decide whether to restart for it."""
        lost = self.pose.npu_lost
        if lost is None or self._npu_loss_handled:
            return
        self._npu_loss_handled = True
        count = self.npu_book.record(str(lost.get("reason")))
        if self._npu_marked:  # booked; the process no longer uses the NPU, so its end cannot count a second time
            self.npu_book.clear_running()
            self._npu_marked = False
        limit = int(self.settings.get("perception.npu_max_losses_per_day"))
        quarantine = count >= limit
        restart = bool(self.settings.get("perception.npu_restart_on_loss")) and not quarantine
        self._npu_restart_wanted = restart
        devices = self.pose.stage_devices()
        data = {"reason": "npu_lost", "detail": str(lost.get("reason"))[:300], "where": lost.get("where"),
                "devices": devices, "losses_24h": count, "max_losses_per_day": limit,
                "restart_when_idle": restart, "quarantined_from_next_start": quarantine}
        if restart:
            log.error("NPU lost (%s); running on %s / %s; the engine restarts at the next idle attract moment to get "
                      "the NPU back (loss %d of %d allowed in 24 h)", lost.get("reason"), devices.get("detector"),
                      devices.get("pose"), count, limit)
        else:
            log.error("NPU lost (%s); running on %s / %s for the rest of this run, no restart for it (%s)",
                      lost.get("reason"), devices.get("detector"), devices.get("pose"),
                      f"{count} losses in 24 h: quarantined from the next start" if quarantine
                      else "perception.npu_restart_on_loss is off")
        self._event("engine_degraded", None, time.monotonic_ns(), data)
        self._health_row("degraded", data)

    def _health_row(self, kind: str, data: dict) -> None:
        """A ``health`` row (component engine) through posekiosk.data, written on a worker so the loop never waits."""
        def work() -> None:
            try:
                from ..data.store import DataStore, HealthRecord

                store = DataStore(self.data_dir)
                store.add_health(HealthRecord(component="engine", kind=kind, data=_jsonable(data)))
                store.close(timeout=3.0)
            except Exception as exc:  # noqa: BLE001 - the database is optional for the engine
                log.warning("health row not written: %s", exc)

        th = threading.Thread(target=work, name="engine-health", daemon=True)
        th.start()
        self._health_threads.append(th)

    def _update_idle(self, now: float) -> float:
        """Seconds the kiosk has been idle: mode attract, nobody engaged, nothing running for the app."""
        busy = (self.mode != "attract" or bool(self.runners) or bool(self.identifiers) or self._calibrating
                or bool(self._captures) or self.recorder is not None
                or bool(self.tracker and any(t.engaged for t in self.tracker.tracks)))
        if busy:
            self._idle_since = None
            return 0.0
        if self._idle_since is None:
            self._idle_since = now
        return now - self._idle_since

    def _npu_idle_actions(self, now: float) -> None:
        """After an NPU loss, at an idle attract moment: restart (exit 10) to regain the NPU, or - when no restart is
        planned - release the dead NPU objects while nobody is in view. In NPU quarantine: see ``_quarantine_actions``."""
        if self.pose.npu_lost is None:
            self._quarantine_actions(now)
            return
        idle = self._update_idle(now)
        if idle < npu_book.RESTART_IDLE_S:
            return
        if self._npu_restart_wanted:
            if not self._stop:
                log.warning("restarting the engine to get the NPU back (idle in attract for %.0f s)", idle)
                self._restart = True
                self._stop = True
            return
        if self.pose.npu_status()["graveyard"] and not (self.tracker and self.tracker.tracks):
            seconds = self.pose.release_graveyard()
            if seconds is not None:
                log.info("released the dead NPU objects in %.2f s", seconds)

    def _quarantine_actions(self, now: float) -> None:
        """A run started in NPU quarantine: once it is over (the oldest loss has left the 24-hour window, the limit was
        raised, or npu_state.json was deleted), restart (exit 10) at the next idle attract moment to use the NPU
        again - with ``perception.npu_restart_on_loss``; without it the NPU is used from the next start."""
        if self.npu_quarantined_until is None or self._stop:
            return
        if not self._quarantine_over:
            if _wall_time() < self.npu_quarantined_until and now < self._quarantine_next_check:
                return
            self._quarantine_next_check = now + QUARANTINE_CHECK_S
            until = self.npu_book.quarantine_until(int(self.settings.get("perception.npu_max_losses_per_day")))
            if until is not None:
                self.npu_quarantined_until = until
                return
            self._quarantine_over = True
            self._npu_restart_wanted = bool(self.settings.get("perception.npu_restart_on_loss"))
            self.pose.degraded[:] = [r for r in self.pose.degraded if not r.startswith("npu_quarantined")]
            self.pose.degrade("npu_quarantine_over: " + ("restart pending" if self._npu_restart_wanted
                                                         else "the NPU is used from the next engine start"))
            log.warning("NPU quarantine over (%d NPU losses in the last 24 h): %s", len(self.npu_book.recent()),
                        "the engine restarts at the next idle attract moment to use the NPU again"
                        if self._npu_restart_wanted else "perception.npu_restart_on_loss is off; the NPU is used from "
                        "the next engine start")
        if not self._npu_restart_wanted:
            return
        idle = self._update_idle(now)
        if idle >= npu_book.RESTART_IDLE_S:
            log.warning("restarting the engine to use the NPU again (quarantine over; idle in attract for %.0f s)", idle)
            self._restart = True
            self._stop = True

    def _log_npu_minute(self, now: float) -> None:
        if now - self._npu_log_t < 60.0:
            return
        g = self.pose.guard
        n, t = g.inferences - self._npu_log_counts[0], g.timeouts - self._npu_log_counts[1]
        self._npu_log_counts = (g.inferences, g.timeouts)
        span, self._npu_log_t = now - self._npu_log_t, now
        if self._npu_marked:
            self.npu_book.touch_running()  # a loss booked for an unclean end is dated within a minute of it
        if n or t or self.pose.npu_lost:
            st = self.pose.npu_status()
            log.info("NPU %s: %d inferences in the last %.0f s (%.0f/s), wait p50 %s / p99 %s ms, watchdog timeouts %d",
                     st["state"], n, span, n / max(span, 1e-6), st["wait_ms_p50"], st["wait_ms_p99"], t)
    def _log_tracker_minute(self, now: float) -> None:
        """Once a minute, when they moved: the tracker's admission-gate counts (posekiosk.engine.tracker), so a log shows
        how many would-be people (phantoms) the gate kept from the app."""
        if self.tracker is None or now - getattr(self, "_gate_log_t", 0.0) < 60.0:
            return
        counts = dict(self.tracker.gate_counts)
        reasons = dict(self.tracker.gate_reasons)
        last = getattr(self, "_gate_log_counts", None)
        last_reasons = getattr(self, "_gate_log_reasons", {})
        span = now - getattr(self, "_gate_log_t", now)
        self._gate_log_t, self._gate_log_counts, self._gate_log_reasons = now, counts, reasons
        if last is None or counts == last:
            return
        d = {k: counts[k] - last.get(k, 0) for k in counts}
        why = {k: v - last_reasons.get(k, 0) for k, v in reasons.items() if v - last_reasons.get(k, 0)}
        log.info("tracker in the last %.0f s: %d tracks started, %d confirmed as people, %d dropped unconfirmed, "
                 "%d frames with a degenerate body box; candidate frames failing the gate: %s", span, d["started"],
                 d["confirmed"], d["dropped"], d["degenerate"],
                 ", ".join(f"{k} {v}" for k, v in sorted(why.items())) or "none")

    def _calibration_path(self) -> pathlib.Path:
        return self.data_dir / "calibration.json"

    def _rotation(self) -> int:
        return int(getattr(getattr(self.source, "cfg", None), "rotation_deg", 0) or 0) % 360

    def _device_name(self) -> str:
        try:
            return str(self.source.describe().get("device") or "")
        except Exception:  # noqa: BLE001
            return ""

    def _zone_from_settings(self) -> Zone:
        s = self.settings
        return Zone(float(s.get("zone.x_min")), float(s.get("zone.x_max")), float(s.get("zone.distance_min")),
                    float(s.get("zone.distance_max")))

    def _initial_camera(self, width: int, height: int) -> CameraModel:
        """The stored calibration when it belongs to this camera, rotation and orientation; else a nominal model."""
        path = self._calibration_path()
        self.calibration_note = ""
        if path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                cam = CameraModel.from_dict(d)
                device = self._device_name()
                if int(d.get("rotation_deg", 0)) % 360 != self._rotation():
                    self.calibration_note = "the camera was rotated after calibration"
                elif d.get("device") and device and d["device"] != device:
                    self.calibration_note = f"calibrated for another camera ({d['device']})"
                elif (cam.width >= cam.height) != (width >= height):
                    self.calibration_note = "the image orientation changed after calibration"
                else:
                    if (cam.width, cam.height) != (width, height):
                        cam = cam.scaled(width, height)
                    return cam
                log.warning("not using the stored calibration: %s", self.calibration_note)
            except Exception as exc:  # noqa: BLE001
                self.calibration_note = "the stored calibration could not be read"
                log.warning("ignoring unreadable calibration: %s", exc)
        hfov = self.cfg.hfov_deg  # field of view across the camera's long side
        if width < height:  # camera mounted on its side: the image's horizontal axis is the sensor's short side
            hfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) * 0.5) * width / height))
        return CameraModel.from_fov(width, height, hfov, self.cfg.camera_height_m, self.cfg.camera_pitch_deg)

    def _ensure_frame_size(self, frame: Frame) -> None:
        if (self.ring is not None and not self._camera_reinit
                and (self.ring.width, self.ring.height) == (frame.width, frame.height * 3 // 2)):
            return
        self._camera_reinit = False
        if self.ring is None or (self.ring.width, self.ring.height) != (frame.width, frame.height * 3 // 2):
            if self.ring is not None:
                self.ring.close()
            self._ring_serial += 1
            self.ring = FrameRing.create(f"posekiosk_frames_{os.getpid()}_{self._ring_serial}", frame.width,
                                         frame.height * 3 // 2, channels=1, slots=4)
            self.pose.prepare_for(frame.width, frame.height)
            self._ready_ns = None  # frames captured until this first one is done are warm-up frames
        # (the ring's name for the log line; a camera re-init at the same frame size keeps the ring - a3c57bb raised
        # NameError here on a rotation 0 <-> 180 or a camera switch at the same size)
        name = f"posekiosk_frames_{os.getpid()}_{self._ring_serial}"
        cam = self._initial_camera(frame.width, frame.height)
        if self.tracker is None:
            self.camera_model = cam
            self.tracker = Tracker(self.pose, cam, TrackerParams(max_tracks=self.cfg.max_people),
                                   self._zone_from_settings())
            self.tracker.wanted_players = self.wanted_players
        else:
            self._apply_camera(cam)
        self._hello_pending = True
        log.info("frame size %dx%d; ring %s; camera hfov %.1f deg", frame.width, frame.height, name,
                 math.degrees(self.camera_model.hfov))

    def _on_connect(self) -> None:
        self._hello_pending = True

    def hello_fields(self) -> dict:
        return {
            "protocol": protocol.PROTOCOL_VERSION, "engine_version": ENGINE_VERSION,
            "frame_ring": None if self.ring is None else dict(self.ring.describe(), format="nv12",
                                                               image_width=self.ring.width,
                                                               image_height=self.ring.height * 2 // 3),
            "camera": None if self.camera_model is None else self.camera_model.to_dict(),
            "landmarks": list(LANDMARK_NAMES), "segments": list(SEGMENT_NAMES),
            "library": self.library.describe(), "courses": self.library.courses, "mode": self.mode,
            "zone": None if self.tracker is None else self.tracker.zone.to_dict(),
            "pose": dict(self.pose.describe(), npu=self.npu_fields()),
            #: light-to-arrival delay of the camera; the app predicts overlays forward by this plus its own latency
            "camera_delay_ms": float(getattr(getattr(self.source, "cfg", None), "delay_ms", 110.0)),
            "camera_status": self.source.describe() if hasattr(self.source, "describe") else {},
            "calibration_note": self.calibration_note,
            "wanted_players": self.wanted_players,
        }

    # ------------------------------------------------------------------------------------------------ main loop
    def _beat(self) -> None:
        """Heartbeat to the supervisor (no-op when unsupervised); honours its orderly stop request."""
        try:
            from ..supervisor import heartbeat
        except Exception:  # noqa: BLE001 - running without the supervisor package
            return
        engaged = bool(self.tracker and any(t.engaged for t in self.tracker.tracks))
        fps = 0.0
        if len(self._t_frames) >= 2:
            span = self._t_frames[-1] - self._t_frames[0]
            fps = (len(self._t_frames) - 1) / span if span > 0 else 0.0
        if heartbeat.beat("engine", fps=round(fps, 1), state="session" if engaged else "idle") or heartbeat.stop_requested():
            log.info("supervisor asked the engine to stop")
            self._stop = True

    def run(self) -> int:
        """Run until a ``shutdown`` command; returns the process exit code (0 stop, 10 restart)."""
        if hasattr(self.source, "start"):
            self.source.start()
        last_beat = 0.0
        if self.pose.npu_status()["state"] == "active":
            self.npu_book.mark_running()  # an end without the finally below (same Windows sign-in) is an NPU loss
            self._npu_marked = True
        try:
            while not self._stop:
                if time.monotonic() - last_beat >= 0.25:
                    last_beat = time.monotonic()
                    self._beat()
                generation = self._watch_link(time.monotonic())
                for cmd in self.server.poll_commands(generation=generation):
                    self._handle(cmd)
                frame = self.source.latest(after_id=self._last_frame_id, timeout=0.1)
                now = time.monotonic()
                if frame is not None:
                    if self._last_frame_id and frame.frame_id > self._last_frame_id + 1:
                        self._dropped += frame.frame_id - self._last_frame_id - 1
                    self._last_frame_id = frame.frame_id
                    self.process(frame)
                self._check_npu()  # also an NPU lost while a command (a photo) ran or at start-up
                if self._hello_pending and self.server.connected and self.ring is not None:
                    self._hello_pending = False
                    self.server.send_msg(protocol.MSG_HELLO, self.hello_fields())
                if now - self._last_status >= self.cfg.status_interval_s:
                    self._last_status = now
                    self.server.send_msg(protocol.MSG_STATUS, self.status_fields())
                self._npu_idle_actions(now)
                self._log_npu_minute(now)
                self._log_tracker_minute(now)
        finally:
            try:
                if self._npu_marked:
                    self.npu_book.clear_running()
                    self._npu_marked = False
                for th in self._health_threads:
                    th.join(timeout=5.0)
                try:
                    from ..supervisor import heartbeat

                    heartbeat.retire("engine")  # a planned exit is not a hang
                except Exception:  # noqa: BLE001
                    pass
                if self.recorder is not None:
                    try:
                        self.recorder.stop("the engine stopped", timeout=5.0)
                    except Exception:  # noqa: BLE001
                        log.exception("could not close the recording")
                    self.recorder = None
                if hasattr(self.source, "stop"):
                    self.source.stop()
                self.server.close()
                if self.ring is not None:
                    self.ring.close()
            finally:
                self.stopped.set()
        return 10 if self._restart else 0

    def request_stop(self, reason: str) -> None:
        """Ask the loop to end in order, from any thread; ``stopped`` is set once its ``finally`` has run."""
        if not self._stop:
            log.info("stopping: %s", reason)
        self._stop = True

    def process(self, frame: Frame) -> dict:
        """Process one frame and send its message. Returns the frame fields (useful for tests)."""
        t0 = time.perf_counter()
        self._ensure_frame_size(frame)
        assert self.tracker is not None and self.ring is not None and self.camera_model is not None
        t_s = frame.t_capture_ns * 1e-9
        self.tracker.wanted_players = self.wanted_players  # what the app asked for (set_players), e.g. 2 in a duel
        # While calibrating, the camera model is the thing in doubt: people are admitted on their body alone, so that a
        # badly wrong model (no usable floor position) still gives the calibration its samples.
        self.tracker.calibrating = bool(self._calibrating and self._calib is not None)
        tracks = self.tracker.update(frame, t_s)
        t1 = time.perf_counter()
        if self._calibrating and self._calib is not None:
            self._calibration_step(tracks, t_s, frame.t_capture_ns)
        # exercise runners and pose identification for engaged players
        runner_fields: list[dict] = []
        runner_arrays: list[dict] = []
        for tr in self.tracker.players():
            runner = self.runners.get(tr.slot)
            if runner is not None:
                sync_runner_scale(runner, tr)
                state = runner.update(tr.obs, tr.root_w, t_s)
                fields = state.to_fields()
                fields["slot"] = tr.slot
                runner_fields.append(fields)
                runner_arrays.append(state.arrays())
                for ev in state.events:
                    self._event(ev, tr.slot, frame.t_capture_ns, {"exercise_id": state.exercise_id})
                if state.done:
                    summary = runner.summary()
                    self._event("exercise_complete", tr.slot, frame.t_capture_ns, summary.to_dict())
                    del self.runners[tr.slot]
            ident = self.identifiers.get(tr.slot)
            if ident is not None and tr.obs is not None:
                try:
                    ranking = ident.identify(tr.obs, self.camera_model, tr.root_w, ident_headings())
                    self._event("identify_result", tr.slot, frame.t_capture_ns, ranking.to_dict(), record=False)
                except Exception as exc:  # noqa: BLE001
                    log.debug("identify failed: %s", exc)
        if self._captures:
            self._advance_captures(t_s)
        for kind, slot, data in self.tracker.events:
            if kind == "player_left" and slot in self.runners:
                del self.runners[slot]
            self._event(kind, slot, frame.t_capture_ns, data)
        t2 = time.perf_counter()
        # publish pixels and the frame message
        self.ring.publish(np.asarray(frame.data).reshape(frame.height * 3 // 2, frame.width, 1), frame.frame_id,
                          frame.t_capture_ns)
        people = self.tracker.people()  # confirmed tracks only: candidates never reach the app (tracker docstring)
        xy = np.stack([t.obs.xy for t in people]) if people else np.zeros((0, NUM_LANDMARKS, 2), np.float32)
        conf = np.stack([t.obs.conf for t in people]) if people else np.zeros((0, NUM_LANDMARKS), np.float32)
        fields = {
            "frame_id": frame.frame_id, "t_capture_ns": frame.t_capture_ns, "t_done_ns": time.monotonic_ns(),
            "mode": self.mode, "people": [t.to_dict() for t in people], "runners": runner_fields,
        }
        if self._ready_ns is None or frame.t_capture_ns < self._ready_ns:
            fields["warmup"] = True
        xy_s = np.stack([t.xy_s if t.xy_s is not None else t.obs.xy for t in people]) if people else xy
        vxy = np.stack([t.vxy if t.vxy is not None else np.zeros_like(t.obs.xy) for t in people]) if people else xy
        arrays: dict[str, np.ndarray] = {"xy": xy.astype(np.float32), "conf": conf.astype(np.float32),
                                         "xy_s": xy_s.astype(np.float32), "vxy": vxy.astype(np.float32)}
        if runner_arrays:
            for key in ("ghost_xy", "ghost_depth", "seg_closeness", "seg_active", "seg_z"):
                arrays[key] = np.stack([a[key] for a in runner_arrays])
        else:
            arrays.update({"ghost_xy": np.zeros((0, NUM_LANDMARKS, 2), np.float32),
                           "ghost_depth": np.zeros((0, NUM_LANDMARKS), np.float32),
                           "seg_closeness": np.zeros((0, NUM_SEGMENTS), np.float32),
                           "seg_active": np.zeros((0, NUM_SEGMENTS), np.uint8),
                           "seg_z": np.zeros((0, NUM_SEGMENTS), np.float32)})
        self.server.send_msg(protocol.MSG_FRAME, fields, arrays)
        rec = self.recorder
        if rec is not None:
            rec.frame(fields, arrays, frame)
            if rec.finished.is_set():  # ended by its own time or size limit (or a disk error)
                self.recorder = None
                self.server.send_msg(protocol.MSG_EVENT, {"kind": "recording_stopped", "slot": None,
                                                          "t_ns": frame.t_capture_ns, "data": rec.summary()})
        t3 = time.perf_counter()
        if self._ready_ns is None:
            self._ready_ns = time.monotonic_ns()
        self._t_frames.append(time.monotonic())
        self._ms_stage["pose"].append((t1 - t0) * 1e3)
        self._ms_stage["runners"].append((t2 - t1) * 1e3)
        self._ms_stage["publish"].append((t3 - t2) * 1e3)
        self._ms_total.append((time.monotonic_ns() - frame.t_capture_ns) / 1e6)
        return fields

    # ------------------------------------------------------------------------------------------------ status
    def status_fields(self) -> dict:
        def med(q):
            return round(float(np.median(q)), 2) if q else None

        fps = 0.0
        if len(self._t_frames) >= 2:
            span = self._t_frames[-1] - self._t_frames[0]
            fps = (len(self._t_frames) - 1) / span if span > 0 else 0.0
        cam = self.source.describe() if hasattr(self.source, "describe") else {}
        tracks = [t for t in self.tracker.tracks if t.confirmed] if self.tracker is not None else []
        timing = getattr(self.pose, "timing", {})
        return {
            "fps_camera": cam.get("fps", 0.0), "fps_pipeline": round(fps, 2),
            # pose = the whole tracker update; landmarks / detect = the network calls inside it (detect: frames with
            # a detection only)
            "ms": {k: med(v) for k, v in self._ms_stage.items()} | {"total": med(self._ms_total)}
            | {k: med(timing.get(k)) for k in ("landmarks", "detect") if timing.get(k)},
            "ms_p95_total": round(float(np.percentile(self._ms_total, 95)), 2) if self._ms_total else None,
            "dropped": self._dropped, "devices": self.pose.stage_devices(), "npu": self.npu_fields(), "camera": cam,
            "people": {"in_view": len(tracks), "in_zone": sum(t.in_zone for t in tracks),
                       "engaged": sum(t.engaged for t in tracks)},
            "memory_mb": _memory_mb(), "mode": self.mode, "connected": self.server.connected,
            "library_problems": self.library.problems,
            "screen": self.screen, "wanted_players": self.wanted_players,
            "calibrated": bool(self.camera_model is not None and self.camera_model.calibrated),
            "calibration_note": self.calibration_note,
            "recording": None if self.recorder is None else self.recorder.summary(),
        }

    # ------------------------------------------------------------------------------------------------ commands
    def _event(self, kind: str, slot: int | None, t_ns: int, data: dict, record: bool = True) -> None:
        fields = {"kind": kind, "slot": slot, "t_ns": t_ns, "data": data}
        self.server.send_msg(protocol.MSG_EVENT, fields)
        if record and self.recorder is not None:
            self.recorder.event(fields)

    def _reply(self, cmd: dict, ok: bool = True, data: dict | None = None, error: str | None = None) -> None:
        """Answer ``cmd`` on the connection it came from (never to a client that connected since)."""
        self.server.send(protocol.reply(int(cmd.get("id", 0)), ok, data, error), connection=cmd.get("connection"))

    def _handle(self, cmd: dict) -> None:
        """Run one command and reply. Handlers marked with :func:`_takes_arrays` also get the command's arrays."""
        name = cmd.get("cmd")
        args = cmd.get("args") or {}
        arrays = cmd.get("arrays") or {}
        try:
            handler = getattr(self, f"_cmd_{name}", None)
            if handler is None:
                self._reply(cmd, False, error=f"unknown command {name!r}")
                return
            if name == "capture_pose":
                self._cmd_capture_pose(args, cmd)  # answered later, when the capture window has passed
                return
            if name == "pose_from_image":
                self._cmd_pose_from_image(args, arrays, cmd)  # answered once the mannequin is fitted (a worker)
                return
            if getattr(handler, "takes_arrays", False):
                data = handler(args, arrays)
            else:
                if arrays:
                    log.debug("command %s: arrays %s ignored", name, sorted(arrays))
                data = handler(args)
            self._reply(cmd, True, data or {})
        except Exception as exc:  # noqa: BLE001 - a bad command must never stop the engine
            log.exception("command %s failed", name)
            self._reply(cmd, False, error=str(exc)[:300])

    # ------------------------------------------------------------------------------------------------ the app link
    def _watch_link(self, now: float) -> int:
        """Follow the app's connection (module docstring); returns the connection whose commands to handle now."""
        srv = self.server
        generation = int(getattr(srv, "generation", 0))
        if generation != self._link_generation:
            first = self._link_generation == 0
            self._link_generation = generation
            if self._captures:  # their replies would reach the new client under ids it never used
                log.info("dropped %d pending capture_pose request(s) of the previous app connection",
                         len(self._captures))
                self._captures = []
            gap = getattr(srv, "last_gap_s", None)
            if not first and not self._app_gone_handled:
                if gap is not None and gap >= APP_GONE_S:  # the loop was busy while the app was away and came back
                    self._on_app_gone(gap)
                elif self.runners or self.identifiers or self._calibrating:
                    log.info("the app reconnected after %.1f s; runners and sessions kept", gap or 0.0)
            self._app_gone_handled = False
            return generation
        lost = getattr(srv, "lost_at", None)
        if lost is not None and not srv.connected and not self._app_gone_handled and now - lost >= APP_GONE_S:
            self._on_app_gone(now - lost)
        return generation

    def _on_app_gone(self, seconds: float) -> None:
        """The app has been away for ``APP_GONE_S``: what it started ends without results (nobody would receive
        them). People stay tracked and players stay engaged."""
        self._app_gone_handled = True
        runners = {slot: str(getattr(getattr(r, "exercise", None), "id", "?")) for slot, r in self.runners.items()}
        identify = sorted(self.identifiers)
        calibrating = self._calibrating
        self.runners.clear()
        self.identifiers.clear()
        self._captures = []
        self._calibrating = False
        self._calib = None
        players = len(self.tracker.players()) if self.tracker is not None else 0
        if runners or identify or calibrating:
            log.info("the app has been gone for %.1f s: stopped %d runner(s) %s, %d identification(s)%s without "
                     "results; %d player(s) stay engaged", seconds, len(runners), runners, len(identify),
                     ", camera calibration" if calibrating else "", players)
        else:
            log.info("the app has been gone for %.1f s; nothing was running (%d player(s) stay engaged)", seconds,
                     players)

    def _cmd_ping(self, args: dict) -> dict:
        return {"t_ns": time.monotonic_ns()}

    def _cmd_shutdown(self, args: dict) -> dict:
        self._stop = True
        self._restart = bool(args.get("restart", False))
        return {}

    def _cmd_get_status(self, args: dict) -> dict:
        return self.status_fields()

    def _cmd_set_mode(self, args: dict) -> dict:
        self.mode = str(args.get("mode", "attract"))
        self.screen = str(args.get("screen", "") or "")
        return {"mode": self.mode}

    def _cmd_set_players(self, args: dict) -> dict:
        self.wanted_players = max(1, min(int(args.get("count", 1)), int(self.cfg.max_people)))
        if self.tracker is not None:
            self.tracker.wanted_players = self.wanted_players
        return {"count": self.wanted_players}

    def _cmd_release_players(self, args: dict) -> dict:
        self.runners.clear()
        self.identifiers.clear()
        self.wanted_players = 1  # the next session starts with one player until the app asks for more
        if self.tracker is not None:
            self.tracker.release_players()
            self.tracker.wanted_players = 1
        return {}

    def _cmd_engage(self, args: dict) -> dict:
        ok = self.tracker.engage(int(args["track_id"])) if self.tracker is not None else False
        return {"ok": ok}

    def _cmd_set_zone(self, args: dict) -> dict:
        if self.tracker is not None:
            self.tracker.zone = Zone(float(args["x_min"]), float(args["x_max"]), float(args["z_min"]), float(args["z_max"]))
        return {}

    def _cmd_reload_library(self, args: dict) -> dict:
        return {"exercises": self.library.reload(), "problems": self.library.problems}

    def _cmd_start_exercise(self, args: dict) -> dict:
        from ..scoring.runner import ExerciseRunner

        slot = int(args.get("slot", 0))
        if self.tracker is None or self.camera_model is None:
            raise RuntimeError("no camera frames yet")
        tr = self.tracker.track_by_slot(slot)
        if tr is None:
            raise RuntimeError(f"no player in slot {slot}")
        if isinstance(args.get("exercise"), dict):  # studio "try it": an unsaved exercise sent inline
            from ..posekit.compiler import compile_exercise

            compiled = compile_exercise(args["exercise"], self.camera_model)
        else:
            compiled = self.library.compiled(str(args["exercise_id"]), self.camera_model)
            if compiled is None:
                raise RuntimeError(f"exercise {args['exercise_id']!r} is not available")
        compiled = self._with_overrides(compiled, args.get("options"))
        runner = ExerciseRunner(compiled, tr.body.scale, self.camera_model, self._runner_params(args.get("options")))
        runner._posekiosk_body_version = tr.body.version
        self.runners[slot] = runner
        hold = runner.params.hold_time_scale
        # legs, leg_count, reps, hold_scale, seconds, facing_deg, facing_range_deg, sides_distinguishable - built by
        # the function the app's simulators use too (protocol.exercise_plan_fields)
        return {"exercise_id": compiled.id, **protocol.exercise_plan_fields(compiled, hold),
                "adapt_range": runner.params.adapt_range, "tolerance_scale": runner.params.tolerance_scale}

    def _runner_params(self, options: dict | None) -> object:
        """Runner parameters from the settings, adjusted by the options of one ``start_exercise``.

        ``options.difficulty_scale`` multiplies the administrator's strictness (``scoring.difficulty_scale``);
        ``options.adapt_range`` can switch range adaptation off for one exercise (a duel compares absolute scores) but
        cannot switch it on when the administrator has turned it off.
        """
        from ..scoring.runner import RunnerParams

        s, o = self.settings, dict(options or {})
        scale = float(s.get("scoring.difficulty_scale")) * float(o.get("difficulty_scale", 1.0) or 1.0)
        theta_in = float(s.get("scoring.theta_in"))
        if s.get("content.hold_seconds_override") is not None:
            hold = 1.0  # the administrator fixed every hold's length; no scale applies on top of it
        else:
            hold = float(s.get("scoring.hold_scale")) * float(o.get("hold_scale", 1.0) or 1.0)
        return RunnerParams(
            theta_in=theta_in, theta_out=min(float(s.get("scoring.theta_out")), theta_in - 0.01),
            t_enter_s=float(s.get("scoring.enter_s")), t_grace_s=float(s.get("scoring.grace_s")),
            t_freeze_s=float(s.get("scoring.gate_freeze_s")), kappa=float(s.get("scoring.drain_rate")),
            tolerance_scale=min(max(scale, 0.25), 4.0),
            adapt_range=bool(s.get("scoring.adapt_range")) and bool(o.get("adapt_range", True)),
            hold_time_scale=min(max(hold, 0.1), 4.0),
        )

    def _with_overrides(self, compiled: object, options: dict | None = None) -> object:
        """A copy of the (cached) compiled exercise with the session's overrides; the cache entry is never changed.

        ``content.hold_seconds_override`` makes every hold last that long. ``options.repetitions`` (a course item's
        shortening, 1..20) replaces the authored repetition count.
        """
        from dataclasses import replace

        seconds = self.settings.get("content.hold_seconds_override")
        if seconds is not None:
            cycle = [replace(p, seconds=float(seconds)) if p.kind == "hold" else p for p in compiled.cycle]
            compiled = replace(compiled, cycle=cycle)
        reps = dict(options or {}).get("repetitions")
        if reps is not None:
            compiled = replace(compiled, repetitions=min(max(int(reps), 1), 20))
        return compiled

    def _cmd_preview_exercise(self, args: dict) -> dict:
        """Studio: compile an unsaved exercise against the current camera and report what the compiler found."""
        from ..posekit.compiler import compile_report

        if self.camera_model is None:
            raise RuntimeError("no camera frames yet")
        report = compile_report(args["exercise"], self.camera_model)
        c = report.compiled
        return {
            "compiled": {
                "id": c.id, "facing_deg": round(math.degrees(c.facing), 1),
                "facing_range_deg": [round(math.degrees(v), 1) for v in c.facing_range],
                "legs": leg_plan_rows(c),
                "poses": sorted(c.poses), "repetitions": c.repetitions, "pass_score": c.pass_score,
                "sides_distinguishable": bool(c.sides_distinguishable),
            },
            "warnings": [{"code": w.code, "ko": w.ko, "en": w.en, "key": w.key, "start": w.start, "goal": w.goal}
                         for w in report.warnings],
            "view": _jsonable(report.view),
            "camera": report.camera.to_dict(),
        }

    def _cmd_capture_pose(self, args: dict, cmd: dict) -> None:
        """Studio "capture my pose": average ~1 s of the person's metric landmarks, then fit the mannequin."""
        if self.tracker is None:
            self._reply(cmd, False, error="no camera frames yet")
            return
        slot = args.get("slot")
        track = self.tracker.track_by_slot(int(slot)) if slot is not None else None
        if track is None:  # admin capture: the most confident person in view
            live = [t for t in self.tracker.people() if t.landmarks is not None]
            track = max(live, key=lambda t: float(t.landmarks.score), default=None)
        if track is None:
            self._reply(cmd, False, error="nobody in view")
            return
        self._captures.append({"cmd": cmd, "track_id": track.id, "frames": [], "weights": [],
                               "seconds": float(args.get("seconds", 1.0)), "t0": None})

    def _advance_captures(self, t_s: float) -> None:
        from ..perception.layouts import BLAZEPOSE_TO_CANONICAL
        from .posefit import fit_reply

        done = []
        for cap in self._captures:
            track = next((t for t in self.tracker.tracks if t.id == cap["track_id"]), None) if self.tracker else None
            if track is None:
                self._reply(cap["cmd"], False, error="the person left the camera view")
                done.append(cap)
                continue
            if cap["t0"] is None:
                cap["t0"] = t_s
            if track.landmarks is not None and track.misses == 0:
                pts, w = _canonical_world(track.landmarks, BLAZEPOSE_TO_CANONICAL)
                cap["frames"].append(pts)
                cap["weights"].append(w)
            if t_s - cap["t0"] < cap["seconds"]:
                continue
            done.append(cap)
            if len(cap["frames"]) < 5:
                self._reply(cap["cmd"], False, error="not enough clear frames; please hold still in view")
                continue
            stack = np.stack(cap["frames"])
            seen = np.isfinite(stack).all(axis=(0, 2))  # landmarks the model provides (head top, neck... it does not)
            pts = np.full(stack.shape[1:], np.nan, dtype=np.float32)
            pts[seen] = np.median(stack[:, seen], axis=0)
            weights = np.median(np.stack(cap["weights"]), axis=0) * seen
            # The world landmarks carry their own metric scale; the fit estimates stature from them rather than
            # mixing in the visitor's image-based body scale (which depends on the camera calibration).
            size = None if self.camera_model is None else (self.camera_model.width, self.camera_model.height)
            xy = np.array(track.landmarks.xy, dtype=np.float32, copy=True) if track.landmarks is not None else None
            extra = {"frames": len(cap["frames"]), "track_id": track.id}

            def fit(pts=pts, weights=weights, xy=xy, size=size, extra=extra) -> dict:
                return dict(fit_reply(pts, weights, xy=xy, image_size=size, source="camera"), **extra)

            self._fit_in_background(cap["cmd"], fit, "capture_pose")  # the camera loop does not wait for the fit
        self._captures = [c for c in self._captures if c not in done]

    @_takes_arrays
    def _cmd_pose_from_image(self, args: dict, arrays: dict, cmd: dict | None = None) -> dict | None:
        """Studio "import from a photo": the mannequin fitted to the largest, most central person in ``arrays.image``
        (uint8 H x W x 3 RGB, longest side <= protocol.MAX_IMAGE_SIDE; never stored).

        The models run here, between two camera frames, on the ones already loaded (posekiosk.engine.posefit.image_person:
        about 5-40 ms). The mannequin fit that follows takes 0.1-0.25 s of pure NumPy; with ``cmd`` (a command from the
        app) it runs on a worker thread, which answers ``cmd`` when done, so the camera loop does not stall for it
        (measured: 190-200 ms without a frame while it ran here). Without ``cmd`` the reply is returned."""
        from .posefit import check_image, image_person

        image = check_image(arrays.get("image"), protocol.MAX_IMAGE_SIDE)
        reply, fit = image_person(self.pose, image, mirror=bool(args.get("mirror", False)),
                                  max_people=int(self.cfg.max_people))
        if cmd is None:
            return fit() if fit is not None else reply
        if fit is None:
            self._reply(cmd, True, reply)
        else:  # the worker gets what the reply needs, not the command with its photo
            self._fit_in_background({"id": cmd.get("id", 0), "connection": cmd.get("connection")}, fit,
                                    "pose_from_image")
        return None

    def _fit_in_background(self, cmd: dict, fit, what: str) -> None:
        """Run ``fit()`` (a mannequin fit: pure NumPy) on a worker thread and answer ``cmd`` with its result. Fits run
        one at a time; the reply goes to the connection ``cmd`` came from, or nowhere if that app has gone."""

        def work() -> None:
            with self._fit_lock:
                try:
                    data = fit()
                except Exception as exc:  # noqa: BLE001 - reported to the app like any failed command
                    log.exception("%s: the mannequin fit failed", what)
                    self._reply(cmd, False, error=str(exc)[:300])
                    return
            self._reply(cmd, True, data)

        threading.Thread(target=work, name=f"engine-fit-{what}", daemon=True).start()

    def _cmd_stop_exercise(self, args: dict) -> dict:
        slot = args.get("slot")
        slots = list(self.runners) if slot is None else [int(slot)]
        out = {}
        for s in slots:
            runner = self.runners.pop(s, None)
            if runner is not None:
                out[str(s)] = runner.summary().to_dict()
        return {"summary": out or None}

    def _cmd_start_identify(self, args: dict) -> dict:
        from ..scoring.identify import PoseIdentifier

        slot = int(args.get("slot", 0))
        tr = self.tracker.track_by_slot(slot) if self.tracker is not None else None
        if tr is None or self.camera_model is None:
            raise RuntimeError(f"no player in slot {slot}")
        candidates = {}
        for item in args.get("candidates", []):
            ex_id, _, key = str(item).partition("#")
            compiled = self.library.compiled(ex_id, self.camera_model)
            if compiled is None:
                continue
            keys = [key] if key else [k for k in compiled.poses if "~" not in k]
            for k in keys:
                if k in compiled.poses:
                    candidates[f"{ex_id}#{k}"] = compiled.poses[k]
        self.identifiers[slot] = PoseIdentifier(candidates, tr.body.scale)
        return {"candidates": sorted(candidates)}

    def _cmd_stop_identify(self, args: dict) -> dict:
        slot = args.get("slot")
        if slot is None:
            self.identifiers.clear()
        else:
            self.identifiers.pop(int(slot), None)
        return {}

    def _calibration_step(self, tracks: list, t_s: float, t_ns: int) -> None:
        """While calibrating: offer every person seen in this frame, and report progress about twice a second and
        whenever a sample was accepted (``calibration_progress``, posekiosk.core.protocol.EVENT_FIELDS)."""
        accepted = False
        for tr in tracks:
            # only this frame's observations: a track that missed the frame still holds an older one, which would
            # look perfectly still at the new time stamp
            if tr.obs is not None and tr.misses == 0 and tr.confirmed:
                accepted = self._calib.offer(tr.obs, tr.id, t_s) or accepted
        now = time.monotonic()
        if accepted or now >= self._calib_next_progress:
            self._calib_next_progress = now + CALIB_PROGRESS_S
            self._event("calibration_progress", None, t_ns, self._calib.progress())

    def _cmd_calibrate_camera(self, args: dict) -> dict:
        from ..geometry import calibration as C

        action = args.get("action", "start")
        if self.camera_model is None:
            raise RuntimeError("no camera frames yet")
        if action == "start":
            self._calib = C.CalibrationAccumulator((self.camera_model.width, self.camera_model.height))
            self._calibrating = True
            self._calib_next_progress = 0.0  # the first progress goes out with the next frame
            return {}
        if action == "cancel":
            self._calibrating = False
            return {}
        if action == "reset":
            self._calibration_path().unlink(missing_ok=True)
            self._calibrating = False
            self.camera_model = self._initial_camera(self.camera_model.width, self.camera_model.height)
            self._apply_camera(self.camera_model)
            return {"camera": self.camera_model.to_dict()}
        if action == "apply":
            if self._calib is None:
                raise RuntimeError("calibration was not started")
            kwargs = {k: args[k] for k in ("known_height_m", "known_hfov_deg", "known_stature_m") if args.get(k)}
            cam, diag = self._calib.estimate(**kwargs)
            self._calibrating = False
            if not diag.success:  # too few samples or no convergence: the estimate is the prior camera, keep ours
                log.warning("camera calibration not applied: %s", diag.message)
                return {"camera": cam.to_dict(), "diagnostics": _jsonable(diag), "applied": False}
            cam.calibrated = True
            # tagged with the camera and rotation it belongs to: another camera or rotation must not inherit it
            stored = dict(cam.to_dict(), rotation_deg=self._rotation(), device=self._device_name())
            self._calibration_path().write_text(json.dumps(stored, indent=1), encoding="utf-8")
            self.calibration_note = ""
            self._apply_camera(cam)
            return {"camera": cam.to_dict(), "diagnostics": _jsonable(diag), "applied": True}
        raise ValueError(f"unknown calibration action {action!r}")

    def _apply_camera(self, cam: CameraModel) -> None:
        self.camera_model = cam
        if self.tracker is not None:
            self.tracker.set_camera(cam)
        for runner in self.runners.values():
            runner.set_camera(cam)
        self._hello_pending = True

    def _cmd_set_camera(self, args: dict) -> dict:
        """Choose the camera, its mode and rotation, or write controls. Choices are saved in the settings.

        ``device``: "auto", an index or part of the name (``camera_status.devices`` lists them); ``mode``: a mode label
        from ``camera_status.modes`` or "WxH[@FPS][:FOURCC]"; ``rotation_deg``: 0/90/180/270 clockwise;
        ``controls``: {name: value | [value, auto]}. A new device or mode reopens the camera (about a second without
        frames); a rotation applies from the next frame. Either makes a stored calibration inapplicable until the
        camera is calibrated again (``calibration_note`` says why).
        """
        cam_cfg = getattr(self.source, "cfg", None)
        persist: dict = {}
        reopen = False
        if "rotation_deg" in args:
            rot = int(args["rotation_deg"]) % 360
            if rot not in (0, 90, 180, 270):
                raise ValueError("rotation_deg must be 0, 90, 180 or 270")
            if cam_cfg is not None and int(getattr(cam_cfg, "rotation_deg", 0)) % 360 != rot:
                cam_cfg.rotation_deg = rot
                self._camera_reinit = True
            persist["camera.rotation_deg"] = rot
        if "device" in args:
            dev = args["device"]
            text = "auto" if dev in (None, "", "auto") else str(dev)
            if isinstance(self.source, CameraSource):
                self.source.cfg.device = None if text == "auto" else (int(text) if text.isdigit() else text)
                self.source.cfg.mode_label = None  # mode labels belong to one camera
                reopen = True
            persist["camera.device"] = text
        if "mode" in args:
            mode = args["mode"]
            label = mode.get("label") if isinstance(mode, dict) else mode
            if isinstance(self.source, CameraSource):
                from ..perception.capture import parse_mode_preference

                if label and parse_mode_preference(label) is not None and " " not in str(label):
                    self.source.cfg.mode_label = None
                    self.source.cfg.preferred_modes = [str(label)] + [m for m in self.source.cfg.preferred_modes
                                                                     if m != label]
                    persist["camera.preferred_modes"] = list(self.source.cfg.preferred_modes)[:8]
                else:
                    self.source.cfg.mode_label = str(label) if label else None  # this session only
                reopen = True
        if "controls" in args and hasattr(self.source, "set_control"):
            for name, spec in dict(args["controls"]).items():
                value, auto = (spec, False) if not isinstance(spec, (list, tuple)) else (spec[0], bool(spec[1]))
                self.source.set_control(name, int(value), auto)
        if reopen:
            self._reopen_camera()
        if persist and bool(args.get("persist", True)):
            self.settings.update(persist)
        return {"camera": None if self.camera_model is None else self.camera_model.to_dict(),
                "camera_status": self.source.describe() if hasattr(self.source, "describe") else {},
                "calibration_note": self.calibration_note}

    def _reopen_camera(self) -> None:
        """Close and reopen the camera with its (changed) configuration; the camera model is decided again."""
        if not isinstance(self.source, CameraSource):
            return
        cfg = self.source.cfg
        self.source.stop()
        self.source = CameraSource(cfg).start()
        self._last_frame_id = 0
        self._camera_reinit = True

    def _cmd_set_config(self, args: dict) -> dict:
        """Apply a setting changed elsewhere: ``{'path': 'dotted.key', 'value': v}`` (this process only, unless
        ``persist`` is true), or ``{'reload': true}`` to re-read the settings file after the app saved it."""
        if args.get("reload"):
            changed = list(self.settings.reload())
        else:
            key = str(args["path"])
            self.settings.set(key, args.get("value"), persist=bool(args.get("persist", False)))
            changed = [key]
        self._apply_settings(changed)
        return {"changed": changed}

    def _apply_settings(self, keys: list[str]) -> None:
        """Bring the running engine in line with changed settings. Scoring settings apply to the next exercise."""
        if any(k == "zone" or k.startswith("zone.") for k in keys) and self.tracker is not None:
            self.tracker.zone = self._zone_from_settings()
        cam_keys = [k for k in keys if k == "camera" or k.startswith("camera.")]
        if cam_keys and isinstance(self.source, CameraSource):
            before = (self.source.cfg.device, tuple(self.source.cfg.preferred_modes), self.source.cfg.rotation_deg)
            controls_before = dict(self.source.cfg.controls)
            camera_config_from_settings(self.settings, self.source.cfg)
            after = (self.source.cfg.device, tuple(self.source.cfg.preferred_modes), self.source.cfg.rotation_deg)
            if after[2] != before[2]:
                self._camera_reinit = True
            for name, spec in self.source.cfg.controls.items():
                if controls_before.get(name) != spec:
                    self.source.set_control(name, int(spec[0]), bool(spec[1]))
            if any(k in ("camera", "camera.exposure_lock") for k in cam_keys):
                self.source.set_exposure_lock(bool(self.source.cfg.exposure_lock))  # also: try a refused lock again
            if after[:2] != before[:2]:
                self._reopen_camera()
        if any(k.startswith("perception.") for k in keys):
            log.info("perception settings take effect at the next engine start (perception.npu_restart_on_loss and "
                     "npu_max_losses_per_day at the next NPU loss or quarantine check)")

    def _cmd_record(self, args: dict) -> dict:
        """Administrator test recording (see ``posekiosk.engine.recorder``): start / stop / status."""
        from .recorder import Recorder

        action = str(args.get("action", "start"))
        if action == "status":
            return {"recording": None if self.recorder is None else self.recorder.summary()}
        if action == "stop":
            rec, self.recorder = self.recorder, None
            if rec is None:
                return {"path": None, "recording": None}
            summary = rec.stop("stopped by the administrator", timeout=5.0)
            return {"path": summary["path"], "recording": summary}
        if action != "start":
            raise ValueError(f"unknown record action {action!r}")
        if self.recorder is not None and self.recorder.active:
            raise RuntimeError("a recording is already running")
        meta = {"engine_version": ENGINE_VERSION, "note": str(args.get("note", ""))[:200],
                "camera": None if self.camera_model is None else self.camera_model.to_dict(),
                "camera_status": self.source.describe() if hasattr(self.source, "describe") else {},
                "pose": self.pose.describe(), "landmarks": list(LANDMARK_NAMES), "segments": list(SEGMENT_NAMES),
                "image": None if self.ring is None else [self.ring.width, self.ring.height * 2 // 3]}
        self.recorder = Recorder(self.data_dir / "recordings", frames=bool(args.get("frames", False)),
                                 frame_every=min(max(int(args.get("frame_every", 15)), 1), 300),
                                 max_seconds=min(max(float(args.get("max_seconds", 300.0)), 1.0), 3600.0),
                                 meta=meta)
        return {"path": str(self.recorder.path), "recording": self.recorder.summary()}


def _canonical_world(pl: object, table: dict) -> tuple[np.ndarray, np.ndarray]:
    """BlazePose world landmarks → canonical landmarks in the body frame, facing the camera removed.

    BlazePose world coordinates are metres, hip-centred, image-aligned: +x image right (the person's left when they face
    the camera), +y down, +z farther. Body frame: +X the person's left, +Y up, +Z the person's forward. The person's
    yaw (from the hip line) is removed so that a captured pose is stored facing forward.
    """
    from ..core.skeleton_def import BASE_LANDMARK_NAMES, NUM_LANDMARKS as N

    pts = np.full((N, 3), np.nan, dtype=np.float32)
    w = np.zeros(N, dtype=np.float32)
    world = np.asarray(pl.world, dtype=np.float32)
    conf = np.asarray(pl.visibility, dtype=np.float32) * np.asarray(pl.presence, dtype=np.float32)
    for name, src in table.items():
        i = BASE_LANDMARK_NAMES.index(name)
        a, b = (src, src) if isinstance(src, int) else src
        p = 0.5 * (world[a] + world[b])
        pts[i] = (p[0], -p[1], -p[2])
        w[i] = min(conf[a], conf[b])
    li, ri = BASE_LANDMARK_NAMES.index("l_hip"), BASE_LANDMARK_NAMES.index("r_hip")
    hip = pts[li] - pts[ri]
    if np.all(np.isfinite(hip)) and float(np.hypot(hip[0], hip[2])) > 1e-3:
        yaw = math.atan2(float(hip[2]), float(hip[0]))  # angle of the hip line out of the +X axis, about +Y
        c, s = math.cos(yaw), math.sin(yaw)
        x, z = pts[:, 0].copy(), pts[:, 2].copy()
        pts[:, 0] = c * x + s * z
        pts[:, 2] = -s * x + c * z
    return pts, w


def sync_runner_scale(runner: object, track: object) -> bool:
    """Give a player's exercise runner the track's current body scale when the body estimator published a new version
    (``BodyEstimator.version``) since the runner last took one. Also after a tracker identity swap: the estimator then
    starts over (``person_changed``) and the runner continues the exercise with the default 1.70 m scale until the new
    person is learnt; slot, engagement and the hand cursor stay as they are (no event reaches the app). Returns True
    when the scale was handed over."""
    version = track.body.version
    if version == getattr(runner, "_posekiosk_body_version", -1):
        return False
    runner.set_scale(track.body.scale)
    runner._posekiosk_body_version = version
    return True


def ident_headings() -> np.ndarray:
    from ..scoring.matcher import heading_grid

    return heading_grid(0.0, 40.0, 10.0)


def leg_plan_rows(compiled: CompiledExercise, hold_scale: float = 1.0) -> list[dict]:
    """The cycle of a compiled exercise as plain rows for the app (``posekiosk.core.protocol.leg_plan_rows``, shared with
    the app's simulators)."""
    return protocol.leg_plan_rows(compiled, hold_scale)


def _jsonable(obj: object) -> object:
    """Plain JSON values; NaN and infinities (also inside NumPy scalars and arrays) become None."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _jsonable(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _memory_mb() -> float | None:
    try:
        from ..platform import sysinfo  # written by the platform workflow; optional

        return round(sysinfo.process_memory()["working_set_mb"], 1)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        get_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if get_info(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / 2**20, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


__all__ = ["EngineConfig", "Engine", "ENGINE_VERSION"]
