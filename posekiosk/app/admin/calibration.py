"""Camera calibration from the admin area: the guided wizard, diagnostics in plain words, and the floor grid.

Pure Python + NumPy (no Qt), unit-tested on its own.

**Wizard** (:class:`CalibrationWizard`). The engine collects samples of upright, still people while calibrating
(``calibrate_camera {action: start}``) and estimates the camera on ``apply`` (docs/ARCHITECTURE.md 13.2,
:mod:`posekiosk.geometry.calibration`). The wizard turns that into steps an operator can follow::

    idle --start--> starting --reply ok--> collecting (near -> far -> sides) --apply--> applying --> result
      ^                 |                        |                                          |  (failed)
      +--- cancel / reply refused ---------------+------------------- again / done ----------+

Progress comes from ``calibration_progress`` events (``{samples, needed, persons, size_ratio, target_ratio,
lateral_span, ready}``); the guidance moves on by itself once the near marker has samples and once the depth spread is
large enough. An engine that does not report progress can still be calibrated: the operator steps through by hand and
applies when done. The result of ``apply`` arrives in the reply (``{camera, diagnostics, applied}``) or in a later
``calibration_done`` event with the same fields. ``applied: false`` (too few samples, no convergence) means the engine
kept its camera: the result is shown as failed, and the app keeps its camera model too.

**Diagnostics** (:func:`diagnose`). The estimator reports residuals, conditioning and identifiability as numbers and
English sentences; :func:`diagnose` maps the numbers to a verdict and to catalogue keys an operator understands
("everyone stood at about the same distance - ask one person to stand near, then far").

**Floor grid** (:func:`floor_grid`). A metre grid on the floor projected through the camera model into image pixels,
so the operator can judge the fit on the live picture: with a good calibration the lines lie flat on the real floor and
the play-zone outline matches the marks on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...core.camera import CameraModel

STAGES: tuple[str, ...] = ("idle", "starting", "collecting", "applying", "result", "failed")
#: Guidance steps while collecting.
STEPS: tuple[str, ...] = ("near", "far", "sides")
#: Distances of the floor markers the guidance names (metres from the kiosk).
NEAR_MARKER_M = 1.6
FAR_MARKER_M = 3.4
#: Defaults of posekiosk.geometry.calibration.CalibrationAccumulator (used until the engine reports its own).
DEFAULT_NEEDED = 6
DEFAULT_TARGET_RATIO = 1.3
#: Seconds after ``start`` without any progress event after which the engine is taken not to report progress.
PROGRESS_GRACE_S = 4.0

# Limits for the optional known values (wide enough for any plausible kiosk, narrow enough to catch typos).
KNOWN_LIMITS: dict[str, tuple[float, float]] = {
    "height_m": (0.3, 4.0),
    "hfov_deg": (20.0, 170.0),
    "stature_m": (1.0, 2.3),
}

Command = tuple[str, dict[str, Any]]


@dataclass
class Progress:
    samples: int = 0
    needed: int = DEFAULT_NEEDED
    persons: int = 0
    size_ratio: float = 1.0
    target_ratio: float = DEFAULT_TARGET_RATIO
    lateral_span: float = 0.0
    ready: bool = False

    def to_dict(self) -> dict[str, Any]:
        depth = 0.0 if self.target_ratio <= 1.0 else (self.size_ratio - 1.0) / (self.target_ratio - 1.0)
        return {"samples": self.samples, "needed": self.needed, "persons": self.persons,
                "sizeRatio": round(self.size_ratio, 3), "targetRatio": round(self.target_ratio, 3),
                "lateralSpan": round(self.lateral_span, 3), "ready": self.ready,
                "sampleFraction": round(min(1.0, self.samples / max(1, self.needed)), 3),
                "depthFraction": round(max(0.0, min(1.0, depth)), 3),
                "sideFraction": round(max(0.0, min(1.0, self.lateral_span / 0.5)), 3)}


@dataclass
class CalibrationWizard:
    """State of the calibration wizard. Methods return the engine command to send (or None)."""

    stage: str = "idle"
    step: int = 0
    progress: Progress = field(default_factory=Progress)
    progress_supported: bool | None = None  #: None until known
    started_at: float = 0.0
    error: str = ""  #: catalogue key of the last failure
    error_detail: str = ""  #: the engine's own words (shown small)
    result: dict[str, Any] = field(default_factory=dict)  #: {camera, diagnostics, verdict, notes}
    known: dict[str, float] = field(default_factory=dict)
    near_m: float = NEAR_MARKER_M  #: floor markers for the guidance (see :func:`marker_distances`)
    far_m: float = FAR_MARKER_M

    # ------------------------------------------------------------------ actions
    def start(self, now: float = 0.0) -> Command | None:
        if self.stage in ("starting", "collecting", "applying"):
            return None
        self.stage = "starting"
        self.step = 0
        self.progress = Progress()
        self.progress_supported = None
        self.started_at = now
        self.error = self.error_detail = ""
        self.result = {}
        return ("calibrate_camera", {"action": "start"})

    def cancel(self) -> Command | None:
        if self.stage not in ("starting", "collecting", "applying", "failed", "result"):
            return None
        busy = self.stage in ("starting", "collecting")
        self.stage = "idle"
        self.step = 0
        self.error = self.error_detail = ""
        return ("calibrate_camera", {"action": "cancel"}) if busy else None

    def reset(self) -> Command:
        """Forget the calibration (the engine returns to its nominal camera)."""
        self.stage = "idle"
        self.step = 0
        self.result = {}
        self.error = self.error_detail = ""
        return ("calibrate_camera", {"action": "reset"})

    def next_step(self) -> bool:
        if self.stage != "collecting" or self.step >= len(STEPS) - 1:
            return False
        self.step += 1
        return True

    def previous_step(self) -> bool:
        if self.stage != "collecting" or self.step <= 0:
            return False
        self.step -= 1
        return True

    def apply(self, height_m: Any = None, hfov_deg: Any = None, stature_m: Any = None) -> Command | str:
        """The apply command, or the catalogue key of the problem with a known value."""
        if self.stage != "collecting":
            return "admin.calib.err.not_collecting"
        known: dict[str, float] = {}
        for name, raw in (("height_m", height_m), ("hfov_deg", hfov_deg), ("stature_m", stature_m)):
            value = parse_number(raw)
            if value is None:
                if raw not in (None, "") and str(raw).strip():
                    return f"admin.calib.err.{name}"
                continue
            lo, hi = KNOWN_LIMITS[name]
            if not lo <= value <= hi:
                return f"admin.calib.err.{name}"
            known[name] = value
        self.known = known
        self.stage = "applying"
        args: dict[str, Any] = {"action": "apply"}
        for name, value in known.items():
            args[f"known_{name}"] = value
        return ("calibrate_camera", args)

    def again(self) -> None:
        """Back to the start page after a result or a failure."""
        self.stage = "idle"
        self.step = 0
        self.error = self.error_detail = ""

    # ------------------------------------------------------------------ engine answers
    def on_reply(self, action: str, ok: bool, data: Any) -> None:
        data = data if isinstance(data, dict) else {}
        if action == "start":
            if self.stage != "starting":
                return
            if ok:
                self.stage = "collecting"
            else:
                self._fail("admin.calib.err.start", data)
        elif action == "apply":
            if self.stage != "applying":
                return
            if not ok:
                self._fail("admin.calib.err.apply", data)
            elif isinstance(data.get("camera"), dict):
                self._finish(data)
            # else: the result follows as a calibration_done event
        elif action == "reset" and not ok:
            self._fail("admin.calib.err.reset", data)

    def on_event(self, kind: str, data: Any, now: float = 0.0) -> bool:
        """``calibration_progress`` / ``calibration_done``. Returns True when the state changed."""
        data = data if isinstance(data, dict) else {}
        if kind == "calibration_progress" and self.stage in ("starting", "collecting"):
            if self.stage == "starting":
                self.stage = "collecting"
            self.progress_supported = True
            p = self.progress
            p.samples = int(_num(data.get("samples"), p.samples))
            p.needed = max(1, int(_num(data.get("needed"), p.needed)))
            p.persons = int(_num(data.get("persons"), p.persons))
            p.size_ratio = float(_num(data.get("size_ratio"), p.size_ratio))
            p.target_ratio = float(_num(data.get("target_ratio"), p.target_ratio))
            p.lateral_span = float(_num(data.get("lateral_span"), p.lateral_span))
            p.ready = bool(data.get("ready", p.ready))
            self._advance()
            return True
        if kind == "calibration_done" and self.stage == "applying":
            if isinstance(data.get("camera"), dict):
                self._finish(data)
            else:
                self._fail("admin.calib.err.apply", data)
            return True
        return False

    def tick(self, now: float) -> bool:
        """Notice an engine that never reports progress."""
        if self.stage == "collecting" and self.progress_supported is None and now - self.started_at > PROGRESS_GRACE_S:
            self.progress_supported = False
            return True
        return False

    def guidance(self) -> str:
        """Catalogue key of the instruction for the current step."""
        if self.stage != "collecting":
            return ""
        if self.progress.ready and self.step >= 1:
            return "admin.calib.guide.ready"
        return f"admin.calib.guide.{STEPS[self.step]}"

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "step": self.step, "stepName": STEPS[self.step], "steps": len(STEPS),
                "progress": self.progress.to_dict(), "progressSupported": self.progress_supported is not False,
                "guidance": self.guidance(), "error": self.error, "errorDetail": self.error_detail,
                "result": dict(self.result), "nearM": self.near_m, "farM": self.far_m}

    # ------------------------------------------------------------------ internals
    def _advance(self) -> None:
        p = self.progress
        if self.step == 0 and p.samples >= 3:
            self.step = 1
        if self.step == 1 and p.size_ratio >= p.target_ratio:
            self.step = 2

    def _finish(self, data: dict[str, Any]) -> None:
        diag = data.get("diagnostics") if isinstance(data.get("diagnostics"), dict) else {}
        # The engine says whether it adopted the estimate (``applied``; an older engine always did). A refused
        # estimate is the prior camera, not a calibration: the verdict is "failed" whatever the numbers say.
        applied = bool(data.get("applied", True))
        verdict, notes = diagnose(diag if applied else dict(diag, success=False))
        camera = dict(data["camera"])
        self.result = {"camera": camera, "summary": camera_summary(camera), "diagnostics": _plain(diag),
                       "verdict": verdict, "notes": notes, "numbers": diagnostic_numbers(diag), "applied": applied}
        self.stage = "result"

    def _fail(self, key: str, data: dict[str, Any]) -> None:
        self.stage = "failed"
        self.error = key
        detail = data.get("error") if isinstance(data, dict) else None
        self.error_detail = str(detail)[:300] if detail else ""


# ------------------------------------------------------------------------------------------------- diagnostics
def diagnose(diag: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Verdict (``good`` | ``usable`` | ``poor`` | ``failed``) and plain-word notes for a calibration result.

    Notes are ``{"key": "admin.calib.note.<code>", "args": {...}, "level": "ok" | "warn" | "bad"}``; the codes follow
    the estimator's own checks (posekiosk.geometry.calibration.CalibrationDiagnostics and CalibrationPriors).
    """
    notes: list[dict[str, Any]] = []

    def note(code: str, level: str, **args: Any) -> None:
        notes.append({"key": f"admin.calib.note.{code}", "args": args, "level": level})

    if not diag:
        note("no_diagnostics", "warn")
        return "usable", notes
    success = bool(diag.get("success", True))
    identifiable = bool(diag.get("identifiable", success))
    rms = _num(diag.get("rms_px"), math.nan)
    noise = _num(diag.get("noise_scale"), math.nan)
    cond = _num(diag.get("condition_number"), math.nan)
    depth_ratio = _num(diag.get("depth_ratio"), math.nan)
    person_ratio = _num(diag.get("person_depth_ratio"), math.nan)
    sig_fov = _num(diag.get("sigma_hfov_deg"), math.nan)
    sig_pitch = _num(diag.get("sigma_pitch_deg"), math.nan)
    inliers = int(_num(diag.get("n_inliers"), 0))
    used = int(_num(diag.get("n_used"), inliers))
    pitch = _num(diag.get("pitch_deg"), math.nan)
    if not success:
        if "n_used" in diag and used < 3:  # the estimator needs three usable poses; with fewer it gives up
            note("few_samples", "bad", n=used)
        else:
            note("not_converged", "bad")
        return "failed", notes
    if inliers and inliers < 3:
        note("few_samples", "bad", n=inliers)
    if math.isfinite(depth_ratio) and depth_ratio < 1.25:
        note("one_depth", "bad", ratio=round(depth_ratio, 2))
    elif math.isfinite(person_ratio) and person_ratio < 1.25:
        note("one_depth_person", "warn", ratio=round(person_ratio, 2))
    if math.isfinite(sig_fov) and sig_fov > 8.0:
        if math.isfinite(pitch) and abs(pitch) < 4.0:
            note("level_camera", "bad")
        else:
            note("fov_unknown", "bad", sigma=round(sig_fov, 1))
    elif math.isfinite(sig_fov) and sig_fov > 4.0:
        note("fov_loose", "warn", sigma=round(sig_fov, 1))
    if math.isfinite(sig_pitch) and sig_pitch > 5.0:
        note("pitch_unknown", "bad", sigma=round(sig_pitch, 1))
    elif math.isfinite(sig_pitch) and sig_pitch > 2.5:
        note("pitch_loose", "warn", sigma=round(sig_pitch, 1))
    if math.isfinite(cond) and cond > 1e3:
        note("ill_conditioned", "warn")
    if math.isfinite(noise) and noise > 2.5:
        note("poor_fit", "warn", times=round(noise, 1))
    if bool(diag.get("scale_assumed", False)):
        note("scale_assumed", "warn")
    bad = any(n["level"] == "bad" for n in notes) or not identifiable
    if not identifiable and not any(n["level"] == "bad" for n in notes):
        note("not_identifiable", "bad")
    if bad:
        return "poor", notes
    if math.isfinite(rms):
        note("residual", "ok" if rms <= 4.0 else "warn", px=round(rms, 1))
    warn = any(n["level"] == "warn" for n in notes)
    if not warn:
        note("all_good", "ok", n=used or inliers)
    return ("usable" if warn else "good"), notes


def diagnostic_numbers(diag: dict[str, Any]) -> list[dict[str, Any]]:
    """The few numbers worth showing, already rounded: ``[{key, value, unit}]`` (key = catalogue key)."""
    out = []
    for name, key, digits, unit in (
        ("rms_px", "admin.calib.num.residual", 1, "px"),
        ("condition_number", "admin.calib.num.conditioning", 0, ""),
        ("depth_ratio", "admin.calib.num.depth_ratio", 2, "x"),
        ("n_inliers", "admin.calib.num.samples", 0, ""),
        ("sigma_hfov_deg", "admin.calib.num.sigma_fov", 1, "deg"),
        ("sigma_pitch_deg", "admin.calib.num.sigma_pitch", 1, "deg"),
    ):
        value = _num(diag.get(name), math.nan)
        if math.isfinite(value):
            out.append({"key": key, "value": round(value, digits) if digits else int(round(value)), "unit": unit})
    return out


def camera_summary(camera: dict[str, Any]) -> dict[str, Any]:
    """Field of view, tilt and lens height of a ``CameraModel.to_dict()`` (rounded for display)."""
    try:
        cam = CameraModel.from_dict(camera)
    except (KeyError, TypeError, ValueError):
        return {}
    return {"hfovDeg": round(math.degrees(cam.hfov), 1), "vfovDeg": round(math.degrees(cam.vfov), 1),
            "pitchDeg": round(math.degrees(cam.pitch), 1), "rollDeg": round(math.degrees(cam.roll), 1),
            "heightM": round(cam.height_m, 2), "width": cam.width, "height": cam.height,
            "calibrated": bool(cam.calibrated)}


def camera_config_values(camera: dict[str, Any]) -> dict[str, Any]:
    """The ``geometry.*`` configuration values for a calibrated camera (validated ranges of the schema)."""
    s = camera_summary(camera)
    if not s:
        return {}
    cam = CameraModel.from_dict(camera)
    return {
        "geometry.hfov_deg": float(min(170.0, max(20.0, s["hfovDeg"]))),
        "geometry.height_m": float(min(4.0, max(0.2, s["heightM"]))),
        "geometry.pitch_deg": float(min(89.0, max(-45.0, s["pitchDeg"]))),
        "geometry.roll_deg": float(min(45.0, max(-45.0, s["rollDeg"]))),
        "geometry.k1": float(min(1.0, max(-1.0, cam.k1))),
        "geometry.calibrated": True,
    }


# ------------------------------------------------------------------------------------------------- floor grid
def floor_grid(
    camera: dict[str, Any] | CameraModel | None,
    *,
    x_extent: float = 2.5,
    d_range: tuple[float, float] = (0.5, 6.0),
    step: float = 0.5,
    samples: int = 24,
    zone: tuple[float, float, float, float] | None = None,
    margin: float = 0.3,
) -> dict[str, Any]:
    """A floor grid projected into the image of ``camera`` (image pixels, unmirrored).

    Lines run across (constant distance) every ``step`` metres from ``d_range[0]`` to ``d_range[1]`` and along
    (constant lateral position) from ``-x_extent`` to ``x_extent``. Whole metres are "major". Polylines are cut where
    they leave the field in front of the camera or wander more than ``margin`` image sizes outside the picture.
    ``zone`` (x_min, x_max, d_min, d_max) adds the play-zone outline. Returns ``{width, height, minor: [[[u, v], ...]],
    major: [...], zone: [...], labels: [{text_m, u, v}], horizon_v}``; empty lists when there is no camera.
    """
    empty: dict[str, Any] = {"width": 0, "height": 0, "minor": [], "major": [], "zone": [], "labels": [],
                             "horizon_v": None}
    cam = _camera(camera)
    if cam is None:
        return empty
    w, h = float(cam.width), float(cam.height)
    lo_u, hi_u = -margin * w, (1.0 + margin) * w
    lo_v, hi_v = -margin * h, (1.0 + margin) * h

    def project(points: np.ndarray) -> list[list[list[float]]]:
        uv, depth = cam.project(points)
        ok = (depth > 0.05) & (uv[:, 0] >= lo_u) & (uv[:, 0] <= hi_u) & (uv[:, 1] >= lo_v) & (uv[:, 1] <= hi_v)
        ok &= np.all(np.isfinite(uv), axis=1)
        runs: list[list[list[float]]] = []
        current: list[list[float]] = []
        for good, (u, v) in zip(ok, uv, strict=True):
            if good:
                current.append([round(float(u), 1), round(float(v), 1)])
            elif current:
                if len(current) >= 2:
                    runs.append(current)
                current = []
        if len(current) >= 2:
            runs.append(current)
        return runs

    d0, d1 = d_range
    minor: list[list[list[float]]] = []
    major: list[list[list[float]]] = []
    labels: list[dict[str, Any]] = []
    t = np.linspace(0.0, 1.0, max(2, int(samples)))
    # lines across the floor (constant distance)
    n_d = int(round((d1 - d0) / step))
    for i in range(n_d + 1):
        d = d0 + i * step
        pts = np.stack([-x_extent + 2 * x_extent * t, np.zeros_like(t), np.full_like(t, -d)], axis=1)
        runs = project(pts.astype(np.float32))
        whole = abs(d - round(d)) < 1e-6
        (major if whole else minor).extend(runs)
        if whole and runs:
            # label at the left-most visible end of the line, as the operator sees it in the (mirrored) mirror
            u, v = max((p for run in runs for p in run), key=lambda p: p[0])
            labels.append({"metres": int(round(d)), "u": u, "v": v})
    # lines along the floor (constant lateral position)
    n_x = int(round(2 * x_extent / step))
    for i in range(n_x + 1):
        x = -x_extent + i * step
        pts = np.stack([np.full_like(t, x), np.zeros_like(t), -(d0 + (d1 - d0) * t)], axis=1)
        runs = project(pts.astype(np.float32))
        whole = abs(x - round(x)) < 1e-6
        (major if whole else minor).extend(runs)
    zone_runs: list[list[list[float]]] = []
    if zone is not None:
        x0, x1, zd0, zd1 = (float(v) for v in zone)
        k = max(2, int(samples))
        edge = np.linspace(0.0, 1.0, k)
        outline = np.concatenate([
            np.stack([x0 + (x1 - x0) * edge, np.zeros(k), np.full(k, -zd0)], axis=1),
            np.stack([np.full(k, x1), np.zeros(k), -(zd0 + (zd1 - zd0) * edge)], axis=1),
            np.stack([x1 - (x1 - x0) * edge, np.zeros(k), np.full(k, -zd1)], axis=1),
            np.stack([np.full(k, x0), np.zeros(k), -(zd1 - (zd1 - zd0) * edge)], axis=1),
        ]).astype(np.float32)
        zone_runs = project(outline)
    # horizon: the image row of points far away on the floor straight ahead
    far, depth = cam.project(np.array([[0.0, 0.0, -1000.0]], dtype=np.float32))
    horizon = float(far[0, 1]) if float(depth[0]) > 0 and math.isfinite(float(far[0, 1])) else None
    return {"width": int(cam.width), "height": int(cam.height), "minor": minor, "major": major, "zone": zone_runs,
            "labels": labels, "horizon_v": None if horizon is None else round(horizon, 1)}


def marker_distances(camera: dict[str, Any] | CameraModel | None) -> tuple[float, float]:
    """Where to put the near and far floor markers (metres from the kiosk) for this camera.

    Near: just beyond the closest floor point the camera still sees at the bottom of the picture (a person's feet must
    be in view), at least :data:`NEAR_MARKER_M`. Far: clearly farther, so that the same person appears at clearly
    different sizes (the calibration needs a size ratio of about 1.3), at least :data:`FAR_MARKER_M`.
    """
    cam = _camera(camera)
    near = NEAR_MARKER_M
    if cam is not None:
        hit = floor_point_of_pixel(cam, cam.width * 0.5, cam.height * 0.96)
        if hit is not None and math.isfinite(hit[1]):
            near = max(NEAR_MARKER_M, hit[1] + 0.35)
    near = round(min(near, 4.0), 1)
    far = round(min(max(FAR_MARKER_M, near * 1.6, near + 1.3), 6.0), 1)
    return near, far


def floor_point_of_pixel(camera: dict[str, Any] | CameraModel, u: float, v: float) -> tuple[float, float] | None:
    """Where on the floor (x, distance) the pixel ``(u, v)`` looks; None above the horizon."""
    cam = _camera(camera)
    if cam is None:
        return None
    p, ok = cam.floor_point(np.array([u, v], dtype=np.float32))
    if not bool(ok):
        return None
    return float(p[0]), float(-p[2])


# ------------------------------------------------------------------------------------------------- helpers
def _camera(camera: dict[str, Any] | CameraModel | None) -> CameraModel | None:
    if camera is None:
        return None
    if isinstance(camera, CameraModel):
        return camera
    try:
        return CameraModel.from_dict(camera)
    except (KeyError, TypeError, ValueError):
        return None


def parse_number(raw: Any) -> float | None:
    """A number typed by the operator (``"1,95"`` and ``" 2.1 "`` included), or None."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip().replace(",", ".")
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    return value if math.isfinite(value) else None


def _num(value: Any, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _plain(value: Any) -> Any:
    """JSON-like copy with non-finite numbers replaced by None (QML cannot show NaN usefully)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


__all__ = ["CalibrationWizard", "Progress", "STAGES", "STEPS", "diagnose", "diagnostic_numbers", "camera_summary",
           "camera_config_values", "floor_grid", "floor_point_of_pixel", "marker_distances", "parse_number",
           "KNOWN_LIMITS", "NEAR_MARKER_M", "FAR_MARKER_M"]
