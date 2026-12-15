"""Simulator support for the administrator area (APP_CONTRACT 7: the package that needs a command adds it).

:class:`posekiosk.app.sim.SimulatedEngine` calls into this module (all on the simulator thread):

* :func:`handles` / :func:`handle` answer ``calibrate_camera``, ``record``, ``set_camera``, ``set_zone`` and
  ``reload_library`` like the engine would;
* :func:`step` runs once per simulated frame: while calibrating it offers every visible person to the **real**
  :class:`posekiosk.geometry.calibration.CalibrationAccumulator` (synthetic observations of the simulated visitors),
  walks one visitor to the near and the far floor marker and to both sides, and emits ``calibration_progress``
  events; while recording it writes the message stream (people and runners, never pixels unless frames were
  explicitly allowed);
* :func:`hello_fields` adds what an engine reports in ``hello`` beyond the basics (``pose``: devices, NPU state and
  self-test reports; the calibrated camera; the course and pools of ``courses.json`` after a library reload);
* :func:`status_fields` adds the camera's modes and controls, and the engine's ``devices`` and ``npu`` blocks with the
  engine's keys (:func:`processors`; ``POSEKIOSK_SIM_NPU`` = lost | quarantined | unused stages an NPU fallback), to
  ``status``.

Every function swallows its own errors (logged): a fault here must never stop the simulated engine.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)

COMMANDS = ("calibrate_camera", "record", "set_camera", "set_zone", "reload_library")
PROGRESS_EVERY_S = 0.5
#: Where the simulated visitor goes during a calibration: (x, marker, seconds to stand still there); the markers are
#: those the admin's guidance names for this camera (posekiosk.app.admin.calibration.marker_distances).
CHOREOGRAPHY: tuple[tuple[float, str, float], ...] = (
    (0.0, "near", 2.2), (-0.5, "near", 1.6), (0.5, "near", 1.6),     # the near marker and beside it
    (0.05, "far", 2.2), (-0.7, "far", 1.6), (0.7, "far", 1.6),       # the far marker and beside it
    (0.0, "mid", 1.6), (0.0, "mid", 0.0),                            # the middle, then stay
)
#: Simulated pose devices and self-test reports, in the shape of ``BlazePose.describe()`` (``devices`` and ``npu`` are
#: filled in by :func:`processors`, as the engine fills them from ``stage_devices()`` and ``npu_fields()``).
SIM_POSE = {
    "variant": "full",
    "devices": {"detector": "SIM", "pose": "SIM", "crop": "SIM", "standby": "SIM (fused)", "degraded": []},
    "fused_landmarks": {"960x540": "SIM"},
    "fused_detector": {"960x540": "SIM"},
    "selftest": {
        "detector": {"attempts": [{"device": "SIM", "cache": False, "rel_err": [0.0012, 0.0008], "ok": True}]},
        "landmarks": {"attempts": [{"device": "SIM", "cache": False, "rel_err": [0.0021, 0.0017, 0.0009],
                                    "ok": True}]},
    },
}
#: Environment switch that stages the NPU states of the engine's status for the admin dashboard (default ``active``,
#: the delivered settings: both networks on the NPU, crops cut on the GPU, the fused GPU graphs standing by).
NPU_DEMO_ENV = "POSEKIOSK_SIM_NPU"
NPU_DEMO_STATES = ("active", "lost", "quarantined", "unused")
SIM_WATCHDOG_MS = 500.0  #: the default perception.npu_watchdog_ms
SIM_MAX_LOSSES = 2  #: the default perception.npu_max_losses_per_day


def npu_demo_state() -> str:
    """The NPU state the simulator stages (``POSEKIOSK_SIM_NPU``: active | lost | quarantined | unused)."""
    value = os.environ.get(NPU_DEMO_ENV, "").strip().lower()
    return value if value in NPU_DEMO_STATES else "active"


def processors(sim: Any, state: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(devices, npu)`` with exactly the keys the engine sends in its status and ``hello.pose``
    (``BlazePose.stage_devices()``, ``Engine.npu_fields()``, protocol.STATUS_FIELDS), every device called "SIM":

    * ``active`` - both stages on the NPU (``crop`` and ``standby`` present only then);
    * ``lost`` - the NPU stopped answering a minute after the start, both stages run on the fused standby, the
      engine restarts when idle (loss 1 of 2);
    * ``quarantined`` - started without the NPU after 2 losses in 24 h;
    * ``unused`` - neither stage on the NPU: both failed their NPU self-test at the start (the reasons the engine adds).
    """
    state = state if state in NPU_DEMO_STATES else npu_demo_state()
    t = float(getattr(sim, "t", 0.0))
    frames = int(getattr(sim, "frame_index", 0))
    npu: dict[str, Any] = {
        "state": state, "watchdog_ms": SIM_WATCHDOG_MS, "inferences": 0, "timeouts": 0, "late": 0, "wait_ms_p50": None,
        "wait_ms_p99": None, "lost": None, "graveyard": 0, "losses_24h": 0, "max_losses_per_day": SIM_MAX_LOSSES,
        "quarantined": False, "restart_pending": False,
    }
    if state == "active":
        devices: dict[str, Any] = {"detector": "SIM", "pose": "SIM", "crop": "SIM", "standby": "SIM (fused)",
                                   "degraded": []}
        npu.update(inferences=2 * frames, wait_ms_p50=3.1, wait_ms_p99=9.8)
        return devices, npu
    fused = {"detector": "SIM (fused)", "pose": "SIM (fused)"}
    if state == "lost":
        reason = f"infer timed out after {SIM_WATCHDOG_MS:.0f} ms (watchdog) [simulated]"
        started = _dt.datetime.now().timestamp() - t
        npu.update(inferences=min(2 * frames, 3600), timeouts=1, wait_ms_p50=3.1, wait_ms_p99=11.2, graveyard=2,
                   lost={"t_unix": round(started + min(t, 60.0), 3), "reason": reason, "where": "pose",
                         "timeout": True},
                   losses_24h=1, restart_pending=True)
        return dict(fused, degraded=[f"npu_lost: {reason}"]), npu
    if state == "quarantined":
        until = (_dt.datetime.now() + _dt.timedelta(hours=20)).strftime("%m-%d %H:%M")
        npu.update(losses_24h=SIM_MAX_LOSSES, quarantined=True)
        return dict(fused, degraded=[f"npu_quarantined: {SIM_MAX_LOSSES} NPU losses in 24 h, until {until}"]), npu
    return dict(fused, degraded=["npu_selftest_failed: detector", "npu_selftest_failed: pose"]), npu


class SimAdmin:
    """Admin-related state of one simulated engine."""

    def __init__(self, sim: Any) -> None:
        self.acc: Any = None
        self.calibrating = False
        self.next_progress = 0.0
        self.actor: Any = None
        self.phase = -1
        self.phase_since: float | None = None
        self.model: dict[str, Any] | None = None
        self.courses: dict[str, Any] | None = None
        self.resend_hello = False
        self.controls: dict[str, dict[str, Any]] = {"PowerlineFrequency": {"value": 2, "auto": False}}
        self.rotation = 0
        self.preferred_mode = ""
        self.record_dir: Path | None = None
        self.record_file: Any = None
        self.record_frames = False
        self.record_next_frame = 0.0
        self.record_count = 0
        self.record_started = 0.0
        self.record_until = 0.0


def _state(sim: Any, create: bool = True) -> SimAdmin | None:
    state = getattr(sim, "_admin_sim", None)
    if state is None and create:
        state = SimAdmin(sim)
        sim._admin_sim = state
    return state


# ---------------------------------------------------------------------------------------------------- commands
def handles(cmd: str, args: dict[str, Any]) -> bool:
    return cmd in COMMANDS


def handle(sim: Any, msg_id: int, cmd: str, args: dict[str, Any]) -> list[bytes]:
    """Answer one admin command with an encoded reply."""
    from ...core import protocol

    try:
        data = _COMMANDS[cmd](sim, _state(sim), dict(args or {}))
    except (KeyError, ValueError, TypeError, RuntimeError) as exc:
        return [protocol.reply(msg_id, ok=False, error=str(exc))]
    except Exception as exc:  # noqa: BLE001 - never let a fault here stop the simulator
        _log.exception("simulated admin command %s failed", cmd)
        return [protocol.reply(msg_id, ok=False, error=f"{type(exc).__name__}: {exc}")]
    return [protocol.reply(msg_id, ok=True, data=_jsonable(data))]


def _calibrate(sim: Any, st: SimAdmin, args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action", "start"))
    if action == "start":
        from ...geometry.calibration import CalibrationAccumulator

        st.acc = CalibrationAccumulator((int(sim.opt.width), int(sim.opt.height)))
        st.calibrating = True
        st.next_progress = sim.t
        st.actor = None
        st.phase = -1
        st.phase_since = None
        return {}
    if action == "cancel":
        st.calibrating = False
        _release_actor(st)
        return {}
    if action == "reset":
        st.calibrating = False
        st.acc = None
        st.model = None
        st.resend_hello = True
        _release_actor(st)
        return {"camera": sim.camera.to_dict()}
    if action == "apply":
        if st.acc is None:
            raise RuntimeError("calibration was not started")
        known = {k: float(args[k]) for k in ("known_height_m", "known_hfov_deg", "known_stature_m")
                 if args.get(k) not in (None, "")}
        cam, diag = st.acc.estimate(**known)
        st.calibrating = False
        _release_actor(st)
        if not diag.success:  # like the engine: a failed estimate (the prior camera) is neither stored nor used
            return {"camera": cam.to_dict(), "diagnostics": _diagnostics(diag), "applied": False}
        cam.calibrated = True
        st.model = cam.to_dict()
        st.resend_hello = True
        return {"camera": cam.to_dict(), "diagnostics": _diagnostics(diag), "applied": True}
    raise ValueError(f"unknown calibration action {action!r}")


def _record(sim: Any, st: SimAdmin, args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action", "start"))
    if action == "start":
        _close_recording(st)
        from ...core.paths import get_paths

        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = get_paths().recordings_dir / f"sim-{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        st.record_dir = folder
        st.record_file = open(folder / "messages.jsonl", "w", encoding="utf-8")  # noqa: SIM115 - closed on stop
        st.record_frames = bool(args.get("frames", False))
        st.record_next_frame = sim.t
        st.record_count = 0
        st.record_started = sim.t
        st.record_until = sim.t + min(max(float(args.get("max_seconds", 300.0)), 1.0), 3600.0)
        st.record_file.write(json.dumps({"type": "recording", "engine": "posekiosk-sim", "frames": st.record_frames,
                                         "started": stamp}) + "\n")
        return {"path": str(folder)}
    if action == "stop":
        path = str(st.record_dir) if st.record_dir else ""
        _close_recording(st)
        return {"path": path}
    raise ValueError(f"unknown record action {action!r}")


def _set_camera(sim: Any, st: SimAdmin, args: dict[str, Any]) -> dict[str, Any]:
    if "rotation_deg" in args:
        rot = int(args["rotation_deg"]) % 360
        if rot not in (0, 90, 180, 270):
            raise ValueError("rotation must be 0, 90, 180 or 270")
        st.rotation = rot
    controls = args.get("controls")
    if isinstance(controls, dict):
        for name, spec in controls.items():
            value, auto = (spec, False) if not isinstance(spec, (list, tuple)) else (spec[0], bool(spec[1]))
            st.controls[str(name)] = {"value": int(value), "auto": auto}
    mode = args.get("mode")
    if isinstance(mode, dict) and mode.get("label"):
        st.preferred_mode = str(mode["label"])
    return {"camera": st.model or sim.camera.to_dict()}


def _set_zone(sim: Any, st: SimAdmin, args: dict[str, Any]) -> dict[str, Any]:
    """Like the engine: ``z_min`` / ``z_max`` are distances from the kiosk (positive); the older world-z spelling
    (negative) is still accepted. The simulator keeps its zone in world z (``SimOptions.zone``)."""
    z0, z1 = float(args["z_min"]), float(args["z_max"])
    if z0 >= 0 and z1 >= 0:
        z0, z1 = -z1, -z0
    zone = (float(args["x_min"]), float(args["x_max"]), z0, z1)
    if not (zone[0] < zone[1] and zone[2] < zone[3]):
        raise ValueError("zone edges are not ordered")
    sim.opt.zone = zone
    if getattr(sim, "renderer", None) is not None:
        try:  # redraw the zone outline on the simulated floor
            sim.renderer = type(sim.renderer)(sim.camera, zone)
        except Exception:  # noqa: BLE001
            _log.debug("simulated floor not redrawn", exc_info=True)
    return {}


def _reload_library(sim: Any, st: SimAdmin, args: dict[str, Any]) -> dict[str, Any]:
    try:
        from ...core.paths import get_paths

        path = get_paths().user_library_dir / "courses.json"
        st.courses = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError) as exc:
        _log.warning("simulator: courses.json unreadable: %s", exc)
        st.courses = None
    st.resend_hello = True
    return {"exercises": list(sim.library), "problems": []}


_COMMANDS = {"calibrate_camera": _calibrate, "record": _record, "set_camera": _set_camera, "set_zone": _set_zone,
             "reload_library": _reload_library}


# --------------------------------------------------------------------------------------------------- per frame
def step(sim: Any, t: float) -> list[bytes]:
    """Called once per simulated frame; returns extra messages to send (a fresh ``hello``)."""
    st = _state(sim, create=False)
    if st is None:
        return []
    out: list[bytes] = []
    try:
        if st.calibrating and st.acc is not None:
            _calibration_step(sim, st, t)
        if st.record_file is not None:
            _record_step(sim, st, t)
        if st.resend_hello:
            st.resend_hello = False
            out.append(sim.hello())
    except Exception:  # noqa: BLE001 - never stop the simulator
        _log.exception("simulated admin step failed")
        st.calibrating = False
    return out


def _calibration_step(sim: Any, st: SimAdmin, t: float) -> None:
    from ...core.skeleton_def import NUM_BASE_LANDMARKS
    from ...kinematics.fk import fill_derived_observation
    from ...scoring.synth import synth_observation

    for v in sim.visitors:
        if not v.seen or v.gone:
            continue
        obs = synth_observation(v.quat, v.scale, sim.camera, v.root, v.heading, noise_px=sim.opt.noise_px, conf=0.92,
                                rng=sim.rng, frame_id=sim.frame_index, t_capture_ns=int(t * 1e9))
        outside = ((obs.xy[:, 0] < 0) | (obs.xy[:, 0] >= sim.opt.width) | (obs.xy[:, 1] < 0)
                   | (obs.xy[:, 1] >= sim.opt.height))
        obs.conf[:NUM_BASE_LANDMARKS][outside[:NUM_BASE_LANDMARKS]] = 0.0
        fill_derived_observation(obs)
        st.acc.offer(obs, int(v.track_id), t)
    _choreography(sim, st, t)
    if t >= st.next_progress:
        st.next_progress = t + PROGRESS_EVERY_S
        cov = st.acc.coverage()
        sim._pending_events.append(("calibration_progress", -1, {
            "samples": int(cov.n_samples), "needed": int(st.acc.min_samples), "persons": int(cov.n_persons),
            "size_ratio": round(float(cov.size_ratio), 3), "target_ratio": float(st.acc.min_size_ratio),
            "lateral_span": round(float(cov.lateral_span), 3), "depth_bins": int(cov.depth_bins),
            "ready": bool(cov.ready),
        }))


def _choreography(sim: Any, st: SimAdmin, t: float) -> None:
    """Walk one visitor over the floor markers so the simulated calibration has depth and lateral spread."""
    if st.actor is None or st.actor.gone or st.actor not in sim.visitors:
        seen = [v for v in sim.visitors if v.seen and not v.gone]
        st.actor = min(seen, key=lambda v: (not v.engaged, abs(float(v.root[0])))) if seen else None
        if st.actor is None:
            if sim.visitors:
                return
            st.actor = sim.spawn(0.0, -2.4)
        st.phase = -1
        st.phase_since = None
    v = st.actor
    if v.target is not None:
        return  # still walking
    if st.phase_since is None:
        st.phase_since = t
    hold = CHOREOGRAPHY[st.phase][2] if 0 <= st.phase < len(CHOREOGRAPHY) else 0.5
    if t - st.phase_since < hold or st.phase >= len(CHOREOGRAPHY) - 1:
        return
    st.phase += 1
    st.phase_since = None
    from .calibration import marker_distances

    near, far = marker_distances(sim.camera)
    x, marker, _ = CHOREOGRAPHY[st.phase]
    z = -{"near": near, "far": far}.get(marker, 0.5 * (near + far))
    v.point(None)
    v.walk_to(x, z)


def _release_actor(st: SimAdmin) -> None:
    st.actor = None
    st.phase = -1
    st.phase_since = None


def _record_step(sim: Any, st: SimAdmin, t: float) -> None:
    if t >= st.record_until:  # the time limit: end it like the engine does
        path = str(st.record_dir) if st.record_dir else ""
        _close_recording(st)
        sim._pending_events.append(("recording_stopped", -1, {
            "path": path, "seconds": round(t - st.record_started, 1), "frames_written": 0, "bytes": 0, "dropped": 0,
            "reason": "time limit"}))
        return
    people = [{"track_id": int(v.track_id), "slot": int(v.slot), "engaged": bool(v.engaged),
               "root_w": [round(float(c), 3) for c in v.root], "heading": round(float(v.heading), 3)}
              for v in sim.visitors if v.seen and not v.gone]
    st.record_file.write(json.dumps({"t": round(t, 3), "frame": int(sim.frame_index), "people": people}) + "\n")
    st.record_count += 1
    if st.record_frames and t >= st.record_next_frame and st.record_dir is not None:
        st.record_next_frame = t + 0.5
        frame = sim._recent.get(sim.frame_index - 1)
        if frame is not None:
            np.save(st.record_dir / f"frame_{sim.frame_index:06d}.npy", frame)


def _close_recording(st: SimAdmin) -> None:
    if st.record_file is not None:
        try:
            st.record_file.close()
        except OSError:
            pass
    st.record_file = None


# ------------------------------------------------------------------------------------------- hello and status
def hello_fields(sim: Any) -> dict[str, Any]:
    st = _state(sim, create=False)
    pose = json.loads(json.dumps(SIM_POSE))
    try:
        pose["devices"], pose["npu"] = processors(sim)
    except Exception:  # noqa: BLE001
        _log.debug("simulated processors failed", exc_info=True)
    out: dict[str, Any] = {"pose": pose}
    if st is None:
        return out
    try:
        if st.model:
            out["camera"] = dict(st.model)
        if isinstance(st.courses, dict):
            known = set(sim.library)
            for key in ("course", "duel", "wall"):
                ids = [str(i) for i in st.courses.get(key) or [] if str(i) in known]
                if ids:
                    out[key] = ids
            out["courses"] = st.courses
    except Exception:  # noqa: BLE001
        _log.debug("simulated hello extras failed", exc_info=True)
    return out


def status_fields(sim: Any, fields: dict[str, Any]) -> None:
    try:
        fields["devices"], fields["npu"] = processors(sim)
    except Exception:  # noqa: BLE001
        _log.debug("simulated processors failed", exc_info=True)
    try:
        st = _state(sim, create=False)
        cam = fields.setdefault("camera", {})
        w, h, fps = int(sim.opt.width), int(sim.opt.height), float(sim.opt.fps)
        cam.setdefault("modes", [f"NV12 {w}x{h}@{fps:g} s0", f"MJPG 1920x1080@{fps:g} s0",
                                 f"MJPG 1280x720@{fps:g} s0", "YUY2 640x480@15 s0"])
        cam["mode"] = f"NV12 {w}x{h}@{fps:g} s0"
        cam.setdefault("fps", round(fps, 2))
        cam.setdefault("frames", int(sim.frame_index))
        cam.setdefault("repeats_ratio", 0.0)
        cam.setdefault("reconnects", 0)
        cam.setdefault("error", "")
        cam.setdefault("devices", [str(cam.get("device") or "Simulated camera")])
        cam["controls"] = dict(st.controls) if st is not None else {"PowerlineFrequency": {"value": 2, "auto": False}}
        if st is not None:
            cam["rotation_deg"] = st.rotation
            cam["calibrating"] = bool(st.calibrating)
    except Exception:  # noqa: BLE001
        _log.debug("simulated status extras failed", exc_info=True)


# --------------------------------------------------------------------------------------------------------- helpers
def _diagnostics(diag: Any) -> dict[str, Any]:
    out = {}
    for name in getattr(diag, "__dataclass_fields__", {}):
        if name in ("covariance", "sample_weight", "inlier"):
            continue
        out[name] = getattr(diag, name)
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def install() -> bool:
    """Nothing to install: :mod:`posekiosk.app.sim` imports this module on demand. Kept so ``register`` can probe it."""
    return True


__all__ = ["handles", "handle", "step", "hello_fields", "status_fields", "processors", "npu_demo_state", "SimAdmin",
           "COMMANDS", "NPU_DEMO_ENV", "NPU_DEMO_STATES"]
