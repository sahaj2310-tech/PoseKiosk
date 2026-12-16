"""Shared code of the body-scale-v2 experiments (research tooling, not product code).

The product's estimator (``posekiosk.engine.body.BodyEstimator``) and the frozen first version
(``research/bench/body_scale/legacy_body_v1.py`` with the floor locator of its time, ``legacy_floor_v1.py``) are driven
exactly as ``posekiosk.engine.tracker.Tracker._apply`` drives them: per frame ``PersonLocator.update(obs, camera,
body.scale, t)``, then ``body.observe(obs, camera, location.depth_m, location.stature_m)`` when the location is valid.
The v2 tracker additionally passes ``root_w`` and ``t_s`` and starts the locator over when the estimator reports another
person (``person_changed``); pipeline ``v2kw`` reproduces that call, pipeline ``v2`` the bare call the patent harnesses
make, and pipeline ``v2z`` the product's full input: the tracker's call on observations that also carry BlazePose's
learned relative depth (``z_rel``, here the true relative depth plus 6 cm of i.i.d. error per landmark).

What lives here:

* synthetic visitors: ``E2_harness.make_scale`` (adult or about-6-year-old child proportions, 3 % individual jitter;
  see research/bench/experiments/E2_harness.py for the sources) and the E6 child model (``E6_common.CHILD``);
* the geometry of ``posekiosk.scoring.synth`` (``world_landmarks`` + ``CameraModel.project``), BlazePose's landmark
  availability (no head top, no small toes), an idealised sensor (no framing loss: the E2 convention; :func:`frame`
  applies the product's framing, landmarks outside the image at 10 % confidence) and a stated
  pixel-noise model: i.i.d. Gaussian per frame (sigma in px), or heavy tails (Student-t with 3 degrees of freedom at
  the same variance plus 3 % of landmarks displaced uniformly by up to 15 % of the image stature, the E6 heavy-tails
  model);
* motion: the E2 join sequence, a 3 s standing check (E6), and a natural walk-up (gait, then standing with sway,
  the join gesture, head and arm movements, small turns).
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "research" / "bench" / "patent"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import legacy_body_v1  # noqa: E402
import legacy_floor_v1  # noqa: E402
from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.rot import q_from_axis_angle, qmul, qnormalize  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    JOINT_INDEX,
    JOINT_NAMES,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale, Observation, Pose  # noqa: E402
from posekiosk.engine import body as body_v2  # noqa: E402
from posekiosk.geometry.floor import PersonLocator  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks  # noqa: E402
from posekiosk.kinematics.poseops import interpolate  # noqa: E402
from posekiosk.scoring.synth import world_landmarks  # noqa: E402

L = LANDMARK_INDEX
J = JOINT_INDEX
NB = NUM_BASE_LANDMARKS
RESULTS = ROOT / "research" / "results" / "body_scale_v2"
NOT_PROVIDED = np.array([L["head_top"], L["l_small_toe"], L["r_small_toe"]], dtype=np.intp)
#: Segments compared between the estimated and the true BodyScale (E2's ``ratio_*`` columns).
SEGMENTS = ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "trunk", "shoulder_line", "pelvis_line", "neck",
            "ear_line", "face")
SEG_IDX = np.array([SEGMENT_NAMES.index(s) for s in SEGMENTS], dtype=np.intp)
ESTIMATORS = ("legacy", "v2", "v2kw", "v2z")


def set_low_priority() -> None:
    try:
        import ctypes
        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    except Exception:  # noqa: BLE001 - not Windows
        pass


# ------------------------------------------------------------------------------------------------------------ bodies
def make_body(stature: float, profile: str, rng: np.random.Generator, jitter: float = 0.03) -> BodyScale:
    """``adult`` / ``child`` / ``child5``: E2's proportion profiles; ``child_e6``: E6's child model."""
    if profile == "child_e6":
        import E6_common as E6

        return E6.make_scale(stature, E6.visitor_factors(1.0, rng, jitter))
    import E2_harness as H

    return H.make_scale(stature, profile, jitter, rng)


def segment_lengths(scale: BodyScale) -> np.ndarray:
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    return np.linalg.norm(lm[SEGMENT_CHILD] - lm[SEGMENT_PARENT], axis=-1)[SEG_IDX]


def camera(pitch_deg: float, height_m: float = 1.9, hfov_deg: float = 75.0, width: int = 1920,
           height: int = 1080) -> CameraModel:
    """The kiosk camera (product nominal 1.9 m, 20 deg down, 75 deg, 1080p) at another pitch or height."""
    cam = CameraModel.from_fov(width, height, hfov_deg=hfov_deg, height_m=height_m, pitch_deg=pitch_deg)
    cam.calibrated = True
    return cam


def portrait_camera(pitch_deg: float, height_m: float = 1.9) -> CameraModel:
    """The same kiosk camera mounted sideways: frames rotated to portrait (1080 x 1920), same focal length."""
    f = 960.0 / math.tan(math.radians(37.5))
    return camera(pitch_deg, height_m, hfov_deg=2.0 * math.degrees(math.atan(540.0 / f)), width=1080, height=1920)


# ------------------------------------------------------------------------------------------------------------- noise
@dataclass(slots=True)
class Noise:
    """Pixel noise of the synthetic pose network: ``sigma_px`` i.i.d. per frame and landmark (Gaussian or t3 at the
    same variance), or ``sigma_rel`` x the person's image stature; plus ``outlier_p`` gross errors of up to
    ``outlier_frac`` x image stature. The observation reports ``max(sigma, 1 px)``."""

    sigma_px: float = 0.0
    sigma_rel: float = 0.0
    tails: str = "gauss"
    outlier_p: float = 0.0
    outlier_frac: float = 0.15
    static_share: float = 0.0  #: share of the variance that is fixed per visitor (E2 enrolment: 0.5)

    @property
    def label(self) -> str:
        base = f"{self.sigma_px:g} px" if self.sigma_rel == 0 else f"{100 * self.sigma_rel:g} % of height"
        if self.tails == "t3" or self.outlier_p > 0:
            base += " t3" if self.tails == "t3" else ""
            base += f" +{100 * self.outlier_p:g} % outliers" if self.outlier_p > 0 else ""
        return base


NOISES = {"0px": Noise(0.0), "2px": Noise(2.0), "5px": Noise(5.0), "heavy": Noise(5.0, tails="t3", outlier_p=0.03)}


#: Learned relative depth given to the ``v2z`` pipeline: true camera depth relative to the pelvis plus i.i.d. Gaussian
#: error per landmark (E2's ``DepthModel`` default, 6 cm), drawn from its own random stream.
Z_SIGMA_M = 0.06


def observe(lm_w: np.ndarray, cam: CameraModel, stature: float, rng: np.random.Generator, noise: Noise,
            static: np.ndarray | None, t_s: float, frame: int, zrng: np.random.Generator | None = None) -> Observation:
    """One synthetic observation of world landmarks ``lm_w`` (idealised sensor: nothing is lost at the frame edge).

    With ``zrng`` the observation also carries a learned relative depth (``z_rel``, error ``Z_SIGMA_M``); only the
    ``v2z`` pipeline sees it (:meth:`Pipeline.step` hides it from the others)."""
    uv, depth = cam.project(lm_w)
    pel = float(depth[L["pelvis"]])
    h_px = cam.f * stature / max(pel, 0.3)
    sigma = noise.sigma_px if noise.sigma_rel == 0 else noise.sigma_rel * h_px
    obs = Observation.empty()
    obs.xy[:] = uv
    if sigma > 0:
        fresh = sigma * math.sqrt(1.0 - noise.static_share)
        if noise.tails == "t3":
            e = rng.standard_t(3, size=(NB, 2)) / math.sqrt(3.0) * fresh
        else:
            e = rng.normal(size=(NB, 2)) * fresh
        if static is not None:
            e = e + static
        obs.xy[:NB] += e.astype(np.float32)
    if noise.outlier_p > 0:
        hit = rng.random(NB) < noise.outlier_p
        if hit.any():
            obs.xy[:NB][hit] += (rng.uniform(-1.0, 1.0, size=(int(hit.sum()), 2)) * noise.outlier_frac * h_px).astype(
                np.float32)
    obs.conf[:NB] = 1.0
    obs.conf[:NB][depth[:NB] <= 0.05] = 0.0
    obs.conf[NOT_PROVIDED] = 0.0
    obs.sigma_px[:] = max(sigma, 1.0)
    vis = obs.conf[:NB] > 0
    pts = obs.xy[:NB][vis]
    obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    obs.t_capture_ns = int(round(t_s * 1e9))
    obs.frame_id = frame
    if zrng is not None:  # relative to the hip centre, as BlazePose's world landmarks
        hip = 0.5 * float(depth[L["l_hip"]] + depth[L["r_hip"]])
        obs.z_rel = (depth - hip + zrng.normal(0.0, Z_SIGMA_M, size=depth.shape)).astype(np.float32)
    return fill_derived_observation(obs)


def frame(obs: Observation, cam: CameraModel) -> Observation:
    """The product's framing (``posekiosk.perception.layouts``): landmarks outside the image keep their position but only
    10 % of their confidence - below the estimator's and the locator's thresholds. Modifies and returns ``obs``."""
    x, y = obs.xy[:NB, 0], obs.xy[:NB, 1]
    out = (x < 0) | (x > cam.width) | (y < 0) | (y > cam.height)
    if out.any():
        obs.conf[:NB] = np.where(out, 0.1 * obs.conf[:NB], obs.conf[:NB])
        vis = obs.conf[:NB] > 0.2
        if vis.any():
            pts = obs.xy[:NB][vis]
            obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        fill_derived_observation(obs)
    return obs


def static_noise(rng: np.random.Generator, noise: Noise, cam: CameraModel, stature: float, distance: float) -> np.ndarray | None:
    if noise.static_share <= 0:
        return None
    sigma = noise.sigma_px if noise.sigma_rel == 0 else noise.sigma_rel * cam.f * stature / max(distance, 0.3)
    return (rng.normal(size=(NB, 2)) * sigma * math.sqrt(noise.static_share)).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ motion
_X = np.array([1.0, 0.0, 0.0], np.float32)
_Y = np.array([0.0, 1.0, 0.0], np.float32)
_Z = np.array([0.0, 0.0, 1.0], np.float32)
_ARTIC = np.array([n not in ("head_top", "l_hand_tip", "r_hand_tip", "l_toe", "r_toe", "pelvis") for n in JOINT_NAMES])


def rot(q: np.ndarray, joint: str, axis: np.ndarray, angle: float) -> None:
    """Apply a local rotation (radians) to one joint of the pose ``q`` in place (after its current rotation)."""
    j = J[joint]
    q[j] = qnormalize(qmul(q[j], q_from_axis_angle(axis, np.float32(angle))))


def perturb(q: np.ndarray, sd_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Every articulated joint rotated about a random axis by N(0, sd) (E2's ``perturb_pose``)."""
    out = np.asarray(q, np.float32).copy()
    if sd_deg <= 0:
        return out
    idx = np.flatnonzero(_ARTIC)
    axes = rng.normal(size=(idx.size, 3)).astype(np.float32)
    ang = np.radians(rng.normal(0.0, sd_deg, size=idx.size)).astype(np.float32)
    out[idx] = qnormalize(qmul(out[idx], q_from_axis_angle(axes, ang)))
    return out


def join_sequence(n_frames: int = 90) -> list[np.ndarray]:
    """E2's join sequence (``E2_harness.enrolment_quats``): 1/3 neutral, 1/3 raising the right hand overhead (165 deg
    abduction, reached half-way through), 1/3 neutral."""
    rest = Pose.rest().quat
    up = Pose.rest().quat.copy()
    up[J["r_shoulder"]] = q_from_axis_angle(_Z, -math.radians(165.0))
    third = n_frames // 3
    out = []
    for i in range(n_frames):
        if i < third or i >= 2 * third:
            out.append(rest)
        else:
            out.append(interpolate(rest, up, min(1.0, (i - third) / max(third / 2.0, 1.0))))
    return out


@dataclass
class Frame:
    t: float
    quat: np.ndarray
    root: np.ndarray
    heading: float
    phase: str


def _smooth_noise(rng: np.random.Generator, n: int, dt: float, tau: float, sd: float) -> np.ndarray:
    """Ornstein-Uhlenbeck process sampled at ``dt``: correlation time ``tau``, stationary sd ``sd``."""
    a = math.exp(-dt / tau)
    out = np.empty(n)
    x = rng.normal(0.0, sd)
    for i in range(n):
        x = a * x + math.sqrt(1.0 - a * a) * rng.normal(0.0, sd)
        out[i] = x
    return out


def walkup_sequence(rng: np.random.Generator, fps: float = 15.0, stop_distance: float = 2.5, lateral: float = 0.0,
                    start_distance: float = 4.5, speed: float = 1.0, stand_s: float = 8.0,
                    join: bool = True, gestures: bool = True, sway_deg: float = 2.0) -> list[Frame]:
    """A visitor walks up to the kiosk and then stands and moves naturally.

    Walking (from ``start_distance`` to ``stop_distance`` at ``speed`` m/s, facing the kiosk): stride frequency
    0.9 Hz, hip flexion +-22 deg, knee flexion up to 55 deg in swing, arm swing +-18 deg in counter-phase with
    15-35 deg of elbow flexion, pelvis yaw +-5 deg. A 0.6 s deceleration blends into standing. Standing: postural
    sway (every articulated joint, Ornstein-Uhlenbeck, sd 2 deg, 1.5 s), heading wander (sd 4 deg), at 1.2 s the join
    gesture (right hand overhead: 0.7 s up, 0.8 s hold, 0.6 s down), at about 4 s a head turn of 25-40 deg held for
    1 s, at about 5.5 s one arm lifted forward-sideways (shoulder 40-70 deg) for 1 s, and at about 7 s a body turn of
    10-20 deg held for 1 s.
    """
    dt = 1.0 / fps
    frames: list[Frame] = []
    walk_dist = max(start_distance - stop_distance, 0.0)
    t_walk = walk_dist / speed
    n_walk = int(round(t_walk * fps))
    stride_hz = 0.9
    for i in range(n_walk):
        t = i * dt
        d = start_distance - speed * t
        ph = 2.0 * math.pi * stride_hz * t
        q = Pose.rest().quat.copy()
        decel = min(1.0, (t_walk - t) / 0.6)  # amplitude fades over the last 0.6 s
        hip = math.radians(22.0) * math.sin(ph) * decel
        rot(q, "l_hip", _X, -hip)
        rot(q, "r_hip", _X, hip)
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            swing = max(0.0, -sgn * math.sin(ph + 0.6))  # knee bends while the leg swings forward
            rot(q, f"{side}_knee", _X, math.radians(55.0) * swing * decel)
            rot(q, f"{side}_shoulder", _X, sgn * math.radians(18.0) * math.sin(ph) * decel)
            rot(q, f"{side}_elbow", _X, -math.radians(15.0 + 20.0 * max(0.0, sgn * math.sin(ph))) * decel)
        rot(q, "pelvis", _Y, math.radians(5.0) * math.sin(ph) * decel)
        frames.append(Frame(t, q, np.array([lateral, 0.0, -d], np.float32), 0.0, "walk"))
    n_stand = int(round(stand_s * fps))
    sway = [_smooth_noise(rng, n_stand, dt, 1.5, math.radians(sway_deg)) for _ in range(int(_ARTIC.sum()) * 3)]
    heading_wander = _smooth_noise(rng, n_stand, dt, 2.0, math.radians(4.0))
    idx = np.flatnonzero(_ARTIC)
    head_turn = math.radians(float(rng.uniform(25.0, 40.0))) * (1 if rng.random() < 0.5 else -1)
    arm_side = "l" if rng.random() < 0.5 else "r"
    arm_lift = math.radians(float(rng.uniform(40.0, 70.0)))
    body_turn = math.radians(float(rng.uniform(10.0, 20.0))) * (1 if rng.random() < 0.5 else -1)
    t0 = n_walk * dt
    for k in range(n_stand):
        ts = k * dt
        q = Pose.rest().quat.copy()
        # postural sway
        for n, j in enumerate(idx):
            for a, axis in enumerate((_X, _Y, _Z)):
                q[j] = qnormalize(qmul(q[j], q_from_axis_angle(axis, np.float32(sway[3 * n + a][k]))))
        # join gesture
        if join:
            up = 0.0
            if 1.2 <= ts < 1.9:
                up = (ts - 1.2) / 0.7
            elif 1.9 <= ts < 2.7:
                up = 1.0
            elif 2.7 <= ts < 3.3:
                up = 1.0 - (ts - 2.7) / 0.6
            if up > 0:
                rot(q, "r_shoulder", _Z, -math.radians(165.0) * up)
        # head turn
        w = _bump(ts, 4.0, 0.4, 1.0) if gestures in (True, "head") else 0.0
        if w > 0:
            rot(q, "head", _Y, head_turn * w)
        # arm lifted forward-sideways
        w = _bump(ts, 5.5, 0.4, 1.0) if gestures in (True, "arm") else 0.0
        if w > 0:
            sgn = 1.0 if arm_side == "l" else -1.0
            rot(q, f"{arm_side}_shoulder", _X, -arm_lift * w * 0.7)
            rot(q, f"{arm_side}_shoulder", _Z, sgn * arm_lift * w * 0.7)
        # body turn
        w = _bump(ts, 7.0, 0.5, 1.0) if gestures in (True, "body") else 0.0
        heading = float(heading_wander[k]) + body_turn * w
        frames.append(Frame(t0 + ts, q, np.array([lateral, 0.0, -stop_distance], np.float32), heading, "stand"))
    return frames


def _bump(t: float, start: float, ramp: float, hold: float) -> float:
    """0 -> 1 over ``ramp`` from ``start``, hold, back to 0 over ``ramp``."""
    if t < start or t > start + 2 * ramp + hold:
        return 0.0
    if t < start + ramp:
        return (t - start) / ramp
    if t < start + ramp + hold:
        return 1.0
    return 1.0 - (t - start - ramp - hold) / ramp


# --------------------------------------------------------------------------------------------------------- pipelines
class Pipeline:
    """Locator + body estimator of one track, called as the tracker calls them."""

    def __init__(self, kind: str, params=None) -> None:
        self.kind = kind
        # the first version is the product of ffafbec: its estimator with its floor locator (v2 changed both)
        self.loc = legacy_floor_v1.PersonLocator() if kind == "legacy" else PersonLocator()
        self.body = legacy_body_v1.BodyEstimator() if kind == "legacy" else body_v2.BodyEstimator(params)
        self.last = None
        self.seconds = 0.0
        self.calls = 0

    def step(self, obs: Observation, cam: CameraModel, t: float) -> bool:
        import time

        z_rel = obs.z_rel
        if self.kind != "v2z":  # only the v2z pipeline sees the learned relative depth
            obs.z_rel = None
        try:
            loc = self.loc.update(obs, cam, self.body.scale, t)
            if not loc.valid:
                return False
            self.last = loc
            t0 = time.perf_counter()
            if self.kind in ("v2kw", "v2z"):
                changed = self.body.observe(obs, cam, loc.depth_m, loc.stature_m, root_w=loc.root_w, t_s=t)
            else:
                changed = self.body.observe(obs, cam, loc.depth_m, loc.stature_m)
            self.seconds += time.perf_counter() - t0
            self.calls += 1
            if getattr(self.body, "person_changed", False):  # as the tracker does: another person, another stature
                self.loc.reset()
            return changed
        finally:
            obs.z_rel = z_rel


# ------------------------------------------------------------------------------------------------------- provenance
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def provenance() -> dict:
    files = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or not (name.startswith("posekiosk") or name in ("legacy_body_v1", "common", "E2_harness", "E6_common")):
            continue
        p = Path(f)
        try:
            rel = p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            rel = str(p)
        files[rel] = sha256(p)
    return {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "files_sha256": files}


def dump_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    path.write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")


__all__ = [n for n in dir() if not n.startswith("_")]
_ = field  # re-exported for scripts
