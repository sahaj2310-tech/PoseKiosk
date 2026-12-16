"""Shared harness of patent experiments E2 (personalisation and calibration) and E3 (matcher ablations).

Research code, not product code. POSEKIOSK's method is always run through the product modules (``posekiosk.*``); nothing of
the matcher, grade, runner, compiler, floor locator or body estimator is re-implemented here. What lives here:

* synthetic visitors: body scales with adult (Drillis & Contini, the product's default skeleton) or child proportions
  (section "Proportions" below), natural pose variability, partial poses (product ``interpolate``);
* the observation model: ``posekiosk.scoring.synth.synth_observation`` for the geometry, then a stated keypoint-noise
  model (Gaussian / Student-t / outliers), BlazePose's landmark availability, and an optional learned relative depth
  (``z_rel``) with a stated depth-error model;
* the engine's body-scale estimation, driven exactly as ``posekiosk.engine.tracker.Tracker._apply`` drives it
  (``PersonLocator.update`` then ``BodyEstimator.observe`` per frame) over a short enrolment sequence;
* POSEKIOSK scoring through ``posekiosk.scoring.runner.ExerciseRunner`` (one-leg copy of a compiled exercise, fed the same
  frame three times so that its heading window converges; the live score of the last frame is recorded);
* the baselines: Lindera-style view-bank matching (EP4053736B1 as described in research/notes/P4 section 2 row 5 and
  re-read from the EPO text for this experiment), plain 2D joint angles, and learned 3D lifting + 3D joint angles.

Proportions
-----------
Adult: the canonical skeleton's fractions of stature (Drillis & Contini 1966 as tabulated by Winter; see
``posekiosk/core/skeleton_def.py``). Child (about 6 years): relative factors applied to those fractions, then the figure
is rescaled so that its standing height equals the requested stature:

* upper arm 0.94 - NHANES 2003-2006 (McDowell et al., National Health Statistics Reports No. 10, 2008), upper arm
  length / stature: age 6 boys 25.0 / 120.6 = 0.207 (girls 24.6 / 119.0 = 0.207) against 20-29 y men 39.2 / 177.6 =
  0.221 (women 35.7 / 163.2 = 0.219) -> 0.94 (Tables 7, 9, 11, 24, 25, 26). Forearm assumed equal.
* thigh and shin 0.94 - NHANES upper leg length / stature at age 8 is 0.235 (boys 30.8 / 131.1) against 0.244 for
  20-29 y men (Tables 36, 38): factor 0.96 at age 8; extrapolated to age 6 with the known pre-pubertal decline of the
  sitting-height ratio (legs grow faster than the trunk until puberty: Bogin & Varela-Silva 2010; Fredriks et al.
  2005). Assumption: 0.94 for both segments.
* skull (head joint to vertex, and the face landmarks) 1.30 - head circumference about 51 cm at 5-6 y against 56-57 cm
  in adults while stature is 0.63-0.68 of adult (WHO Child Growth Standards; adult anthropometric surveys): relative
  factor 1.3-1.4. Approximate; the sensitivity profile ``child5`` uses 1.40.
* shoulder and hip width 0.95, neck, hand and foot 1.0: assumptions (no verified paediatric source in this session).
* trunk: whatever keeps the standing height equal to the stature (comes out at about 0.98-1.0).

Every visitor also gets an individual proportion jitter (each group factor x exp(N(0, 0.03^2)), stated assumption:
the coefficient of variation of adult segment-length/stature ratios is a few per cent).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.rot import q_from_axis_angle, qmul, qnormalize, rot_y  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    JOINT_INDEX,
    JOINT_NAMES,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
    NUM_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale, CompiledExercise, LegPlan, Observation, Pose  # noqa: E402
from posekiosk.engine.body import BodyEstimator  # noqa: E402
from posekiosk.geometry.floor import PersonLocator  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks  # noqa: E402
from posekiosk.kinematics.poseops import interpolate  # noqa: E402
from posekiosk.posekit.compiler import CompileReport, compile_report  # noqa: E402
from posekiosk.posekit.io import load_exercise  # noqa: E402
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams, RunnerState  # noqa: E402
from posekiosk.scoring.synth import synth_observation, world_landmarks  # noqa: E402

LIBRARY_DIR = ROOT / "library"
RESULTS_DIR = ROOT / "research" / "results" / "patent"
#: POSEKIOSK_PATENT_RUN: a dated re-run sub-folder of E2 / E3 (e.g. final_4f5ab85); unset = the first run
RUN = __import__("os").environ.get("POSEKIOSK_PATENT_RUN", "")


def exp_dir(name: str) -> Path:
    """Result folder of experiment ``name`` ("E2", "E3") for this run."""
    return RESULTS_DIR / name / RUN
L = LANDMARK_INDEX
NB = NUM_BASE_LANDMARKS

# ------------------------------------------------------------------------------------------------------------ process
PRIORITY_STATUS: dict = {}


def setup_process() -> None:
    """Below-normal priority (the PC is shared). Thread counts are set by each script before NumPy is imported.

    Note: the untyped one-liner ``ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),
    0x4000)`` fails silently on 64-bit Python (the pseudo-handle -1 is passed as a 32-bit int: return 0,
    ERROR_INVALID_HANDLE); it is called first as instructed, then repeated with typed signatures, which works.
    """
    try:
        import ctypes
        from ctypes import wintypes

        PRIORITY_STATUS["untyped_call_returned"] = int(
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000))
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass.restype = wintypes.BOOL
        k.GetPriorityClass.argtypes = (wintypes.HANDLE,)
        k.GetPriorityClass.restype = wintypes.DWORD
        h = k.GetCurrentProcess()
        PRIORITY_STATUS["typed_call_returned"] = int(k.SetPriorityClass(h, 0x4000))
        PRIORITY_STATUS["priority_class"] = hex(int(k.GetPriorityClass(h)))
    except Exception as exc:  # pragma: no cover - non-Windows
        PRIORITY_STATUS["error"] = repr(exc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def posekiosk_files_used() -> dict[str, str]:
    """SHA-256 of every ``posekiosk`` source file imported by this process (there is no git history to point to)."""
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if not (name == "posekiosk" or name.startswith("posekiosk.")):
            continue
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f)
        try:
            rel = p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            rel = str(p)
        out[rel] = sha256_file(p)
    return out


def environment() -> dict:
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
           "processor": platform.processor()}
    try:
        import openvino

        env["openvino"] = openvino.__version__
    except Exception as exc:  # noqa: BLE001
        env["openvino"] = f"not importable ({exc.__class__.__name__})"
    return env


def library_snapshot(directory: Path = LIBRARY_DIR) -> tuple[list[Path], dict[str, dict]]:
    """Library files with SHA-256 and modification time (to prove what was used)."""
    files = sorted(directory.glob("*.exercise.json"))
    info = {}
    for p in files + [directory / "courses.json"]:
        if p.exists():
            st = p.stat()
            info[p.name] = {"sha256": sha256_file(p), "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                            "bytes": st.st_size}
    return files, info


def library_quiet_minutes(directory: Path = LIBRARY_DIR) -> float:
    """Minutes since the most recent modification of any file in ``library``."""
    latest = max(p.stat().st_mtime for p in directory.iterdir() if p.is_file())
    return (time.time() - latest) / 60.0


# ------------------------------------------------------------------------------------------------------------- camera
def kiosk_camera(pitch_deg: float = 20.0, height_m: float = 1.9, hfov_deg: float = 75.0,
                 width: int = 1920, height: int = 1080) -> CameraModel:
    """The kiosk camera (product nominal: 1.9 m, 20 deg down, 75 deg wide, 1080p) at another pitch or height."""
    return CameraModel.from_fov(width, height, hfov_deg=hfov_deg, height_m=height_m, pitch_deg=pitch_deg)


# ------------------------------------------------------------------------------------------------------------- bodies
GROUP_JOINTS: dict[str, tuple[str, ...]] = {
    "trunk": ("spine", "chest", "neck"),
    "neck": ("head",),
    "skull": ("head_top",),
    "shoulder": ("l_clavicle", "l_shoulder", "r_clavicle", "r_shoulder"),
    "upper_arm": ("l_elbow", "r_elbow"),
    "forearm": ("l_wrist", "r_wrist"),
    "hand": ("l_hand_tip", "r_hand_tip"),
    "hip": ("l_hip", "r_hip"),
    "thigh": ("l_knee", "r_knee"),
    "shin": ("l_ankle", "r_ankle"),
    "foot": ("l_toe", "r_toe"),
}
GROUP_LANDMARKS: dict[str, tuple[str, ...]] = {
    "skull": ("nose", "l_eye", "r_eye", "l_ear", "r_ear"),
    "trunk": ("neck",),
    "hand": ("l_hand", "r_hand"),
    "foot": ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe"),
}
GROUPS = tuple(GROUP_JOINTS)
PROFILES: dict[str, dict[str, float]] = {
    "adult": {},
    # about 6 years (see the module docstring for the sources of each factor)
    "child": {"upper_arm": 0.94, "forearm": 0.94, "thigh": 0.94, "shin": 0.94, "skull": 1.30, "shoulder": 0.95,
              "hip": 0.95},
    # sensitivity: about 5 years, more extreme
    "child5": {"upper_arm": 0.93, "forearm": 0.93, "thigh": 0.91, "shin": 0.91, "skull": 1.40, "shoulder": 0.93,
               "hip": 0.93},
}


def make_scale(stature_m: float, profile: str = "adult", jitter: float = 0.0,
               rng: np.random.Generator | None = None) -> BodyScale:
    """A visitor's body scale: proportion profile x individual jitter, rescaled to the exact standing height."""
    factors = {g: float(PROFILES[profile].get(g, 1.0)) for g in GROUPS}
    if jitter > 0.0:
        rng = rng or np.random.default_rng(0)
        for g in GROUPS:
            factors[g] *= float(np.exp(np.clip(rng.normal(0.0, jitter), -2.5 * jitter, 2.5 * jitter)))
    js = np.ones(NUM_JOINTS, dtype=np.float64)
    ls = np.ones(NB, dtype=np.float64)
    for g, joints in GROUP_JOINTS.items():
        for j in joints:
            js[JOINT_INDEX[j]] = factors[g]
    for g, names in GROUP_LANDMARKS.items():
        for n in names:
            ls[L[n]] = factors[g]
    scale = BodyScale(float(stature_m), (js * stature_m).astype(np.float32), (ls * stature_m).astype(np.float32))
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    actual = float(lm[L["head_top"], 1])
    k = stature_m / actual
    return BodyScale(float(stature_m), (scale.joint_scale * k).astype(np.float32),
                     (scale.landmark_scale * k).astype(np.float32))


def segment_lengths(scale: BodyScale) -> np.ndarray:
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    return np.linalg.norm(lm[SEGMENT_CHILD] - lm[SEGMENT_PARENT], axis=-1)


# ---------------------------------------------------------------------------------------------------------- poses
_ARTICULATED = np.array([n not in ("head_top", "l_hand_tip", "r_hand_tip", "l_toe", "r_toe", "pelvis")
                         for n in JOINT_NAMES])


def perturb_pose(quat: np.ndarray, sigma_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Natural variability of a performance: every articulated joint (not the root, not end joints) gets an extra
    rotation about a uniformly random axis by an angle ~ N(0, sigma)."""
    q = np.asarray(quat, dtype=np.float32).copy()
    if sigma_deg <= 0.0:
        return q
    idx = np.flatnonzero(_ARTICULATED)
    axes = rng.normal(size=(idx.size, 3)).astype(np.float32)
    ang = np.radians(rng.normal(0.0, sigma_deg, size=idx.size)).astype(np.float32)
    dq = q_from_axis_angle(axes, ang)
    q[idx] = qnormalize(qmul(q[idx], dq))
    return q


def partial_pose(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    """Per-joint slerp between two key poses (product ``posekiosk.kinematics.poseops.interpolate``)."""
    return interpolate(np.asarray(q0, dtype=np.float32), np.asarray(q1, dtype=np.float32), float(u))


# ---------------------------------------------------------------------------------------------------- observations
#: Canonical landmarks BlazePose does not provide (``posekiosk.perception.layouts.BLAZEPOSE_TO_CANONICAL``).
NOT_PROVIDED = ("head_top", "l_small_toe", "r_small_toe")
_NOT_PROVIDED_IDX = np.array([L[n] for n in NOT_PROVIDED], dtype=np.intp)


@dataclass(slots=True)
class NoiseModel:
    """Keypoint noise as a fraction of the person's image height (top-down detectors err in proportion to the crop)."""

    sigma_rel: float = 0.007  #: standard deviation / person height in pixels (product ViewParams.noise_frac)
    kind: str = "gauss"  #: gauss | t3 (Student-t, 3 dof, same variance) | outlier
    outlier_p: float = 0.05  #: share of landmarks hit by a gross error (kind == "outlier")
    outlier_k: float = 15.0  #: gross error magnitude in sigmas
    report: float = 1.0  #: reported sigma_px = report x true sigma (1 = the detector knows its noise)
    static_share: float = 0.5  #: share of the variance that is static over an enrolment sequence (the rest is jitter)

    def draw(self, rng: np.random.Generator, n: int, sigma_px: float) -> np.ndarray:
        if self.kind == "t3":
            e = rng.standard_t(3, size=(n, 2)) / math.sqrt(3.0)
        else:
            e = rng.normal(size=(n, 2))
        e = e * sigma_px
        if self.kind == "outlier":
            hit = rng.random(n) < self.outlier_p
            if hit.any():
                ang = rng.uniform(0.0, 2.0 * math.pi, size=int(hit.sum()))
                e[hit] += self.outlier_k * sigma_px * np.stack((np.cos(ang), np.sin(ang)), axis=-1)
        return e.astype(np.float32)


@dataclass(slots=True)
class DepthModel:
    """A learned relative depth (what a 3D pose network reports): true camera depth relative to the hip centre,
    compressed by ``compress`` and corrupted by i.i.d. Gaussian noise ``sigma_m`` per landmark."""

    sigma_m: float = 0.06
    compress: float = 1.0


def person_px_height(camera: CameraModel, scale: BodyScale, root_w: np.ndarray, heading: float, quat: np.ndarray) -> float:
    world = world_landmarks(quat, scale, root_w, heading)
    _, depth = camera.project(world)
    hip = 0.5 * (depth[L["l_hip"]] + depth[L["r_hip"]])
    return float(camera.f * scale.stature_m / max(float(hip), 0.3))


def observe(quat: np.ndarray, scale: BodyScale, camera: CameraModel, root_w: np.ndarray, heading: float,
            rng: np.random.Generator, noise: NoiseModel, depth: DepthModel | None = None,
            static: np.ndarray | None = None, jitter_only: bool = False) -> tuple[Observation, dict]:
    """One synthetic frame of a visitor: product geometry, then the stated noise and availability model.

    The geometry is exactly that of ``posekiosk.scoring.synth.synth_observation`` (``world_landmarks`` + ``camera.project``;
    :func:`check_observe_matches_synth` verifies it); it is computed once here because the truth (camera depth) is
    needed too. Returns the observation and the noise-free truth (``uv``, camera ``depth``, ``world``).
    ``static`` (float32[NB, 2], pixels) is added on top of fresh noise; with ``jitter_only`` the fresh noise carries
    only the jitter share of the variance (enrolment sequences).
    """
    world = world_landmarks(quat, scale, root_w, heading)
    uv, dep = camera.project(world)
    hip = 0.5 * (dep[L["l_hip"]] + dep[L["r_hip"]])
    h_px = float(camera.f * scale.stature_m / max(float(hip), 0.3))
    sigma = noise.sigma_rel * h_px
    fresh_sigma = sigma * (math.sqrt(1.0 - noise.static_share) if jitter_only else 1.0)
    e = noise.draw(rng, NB, fresh_sigma)
    if static is not None:
        e = e + static
    obs = Observation.empty()
    obs.xy[:] = uv
    obs.xy[:NB] += e
    obs.conf[:NB] = 1.0
    obs.conf[:NB][dep[:NB] <= 0.05] = 0.0
    obs.conf[_NOT_PROVIDED_IDX] = 0.0
    obs.sigma_px[:] = noise.report * sigma
    vis = obs.conf[:NB] > 0
    pts = obs.xy[:NB][vis]
    obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    if depth is not None:
        rel = (dep - hip) * depth.compress
        obs.z_rel = (rel + rng.normal(0.0, depth.sigma_m, size=rel.shape)).astype(np.float32)
    fill_derived_observation(obs)
    return obs, {"uv": uv, "depth": dep, "sigma_px": sigma, "world": world, "hip_depth": float(hip)}


def with_depth_cue(obs: Observation, truth: dict, depth: DepthModel, rng: np.random.Generator) -> Observation:
    """A copy of ``obs`` carrying a learned relative depth drawn from ``depth`` (derived midpoints filled)."""
    rel = (truth["depth"] - truth["hip_depth"]) * depth.compress
    z = (rel + rng.normal(0.0, depth.sigma_m, size=rel.shape)).astype(np.float32)
    out = replace(obs, xy=obs.xy.copy(), conf=obs.conf.copy(), sigma_px=obs.sigma_px.copy(), bbox=obs.bbox.copy(), z_rel=z)
    return fill_derived_observation(out)


def check_observe_matches_synth() -> float:
    """Max pixel difference between :func:`observe` without noise and the product's ``synth_observation``."""
    cam = kiosk_camera()
    scale = make_scale(1.62, "child", 0.0)
    q = Pose.rest().quat.copy()
    q[JOINT_INDEX["l_shoulder"]] = q_from_axis_angle(np.array([1.0, 0.0, 0.0], np.float32), -1.0)
    root = np.array([0.2, 0.0, -2.3], np.float32)
    ref = synth_observation(q, scale, cam, root, 0.4)
    mine, _ = observe(q, scale, cam, root, 0.4, np.random.default_rng(0), NoiseModel(sigma_rel=0.0))
    ok = ref.conf > 0
    return float(np.abs(ref.xy[ok] - mine.xy[ok]).max())


# ------------------------------------------------------------------------------------------------------- library
@dataclass(slots=True)
class Leg:
    """One forward (non-returning) move of a library exercise."""

    exercise: str
    start: str
    goal: str
    plan: LegPlan

    @property
    def key(self) -> str:
        return f"{self.exercise}:{self.start}>{self.goal}"


def load_library(files: Sequence[Path]) -> dict:
    return {ex.id: ex for ex in (load_exercise(p) for p in files)}


def forward_legs(compiled: CompiledExercise) -> list[Leg]:
    """Distinct non-returning move legs of the authored side (``none`` / ``left``)."""
    out: list[Leg] = []
    seen = set()
    for lp in compiled.cycle:
        if lp.kind != "move" or lp.returning or lp.side not in ("none", "left"):
            continue
        if (lp.start, lp.goal) in seen:
            continue
        seen.add((lp.start, lp.goal))
        out.append(Leg(compiled.id, lp.start, lp.goal, lp))
    return out


class CompileCache:
    """Compile every exercise once per camera, as the product does after a (re-)calibration."""

    def __init__(self, exercises: dict) -> None:
        self.exercises = exercises
        self._cache: dict[tuple, CompileReport] = {}

    @staticmethod
    def key(cam: CameraModel) -> tuple:
        return (cam.width, cam.height, round(cam.f, 4), round(cam.height_m, 4), round(cam.pitch, 6), round(cam.roll, 6))

    def report(self, cam: CameraModel, ex_id: str) -> CompileReport:
        k = (self.key(cam), ex_id)
        if k not in self._cache:
            self._cache[k] = compile_report(self.exercises[ex_id], cam)
        return self._cache[k]

    def reports(self, cam: CameraModel) -> dict[str, CompileReport]:
        return {i: self.report(cam, i) for i in self.exercises}

    def compiled(self, cam: CameraModel, ex_id: str) -> CompiledExercise:
        return self.report(cam, ex_id).compiled


def one_leg(compiled: CompiledExercise, leg: Leg) -> CompiledExercise:
    """The compiled exercise reduced to one move leg (what the runner evaluates while that leg is current)."""
    return replace(compiled, cycle=[leg.plan], repetitions=1)


# ------------------------------------------------------------------------------------------------------- POSEKIOSK
FRAMES_PER_SCORE = 2
FRAME_DT = 1.0 / 30.0


class PosekioskScorer:
    """Live score of the product runner for one leg, one body scale and one camera.

    The same observation is fed twice at 30 fps: the first frame sweeps all headings (5 deg window around the
    recommended facing plus 20 deg far headings), the second refines the heading window around the first fit (what
    happens within 0.07 s of a visitor holding a pose; a pilot measured a mean change of 0.005 in the live score from a
    third identical frame). The leg cannot complete in that time (t_enter 0.3 s), so the recorded live score is the
    score of the leg's goal (or of the safe overshoot beyond it).
    """

    def __init__(self, compiled_leg: CompiledExercise, scale: BodyScale, camera: CameraModel,
                 params: RunnerParams | None = None) -> None:
        self.runner = ExerciseRunner(compiled_leg, scale, camera, params)

    def score(self, obs: Observation, root_w: np.ndarray) -> RunnerState:
        r = self.runner
        r.reset()
        st = None
        for k in range(FRAMES_PER_SCORE):
            st = r.update(obs, root_w, k * FRAME_DT)
        assert st is not None
        return st


# --------------------------------------------------------------------------------------------- engine body scale
def enrolment_quats(n_frames: int = 90) -> list[np.ndarray]:
    """Join sequence: 1 s neutral standing, 1 s raising the right hand overhead (the join gesture), 1 s neutral."""
    rest = Pose.rest().quat
    up = Pose.rest().quat.copy()
    up[JOINT_INDEX["r_shoulder"]] = q_from_axis_angle(np.array([0.0, 0.0, 1.0], np.float32), -math.radians(165.0))
    out = []
    third = n_frames // 3
    for i in range(n_frames):
        if i < third or i >= 2 * third:
            out.append(rest)
        else:
            k = i - third
            w = min(1.0, k / max(third / 2.0, 1.0))
            out.append(interpolate(rest, up, w))
    return out


@dataclass(slots=True)
class Enrolment:
    scale: BodyScale
    root_w: np.ndarray
    stature_m: float
    depth_m: float
    evidence: float
    valid: bool


def enrol(true_scale: BodyScale, camera: CameraModel, root_w: np.ndarray, rng: np.random.Generator,
          noise: NoiseModel, n_frames: int = 90, heading: float = 0.0) -> Enrolment:
    """Body scale and floor position as the engine learns them while the visitor joins.

    Per frame exactly what ``Tracker._apply`` does: ``PersonLocator.update(obs, camera, body.scale, t)``, then
    ``BodyEstimator.observe(obs, camera, location.depth_m, location.stature_m, root_w=location.root_w, t_s=t)`` when
    the location is valid, and the locator starts over when the estimator reports another person (``person_changed``).
    (Re-run on the final code, 2026-11-15: the body-scale v2 tracker call; the first runs made the bare call
    ``observe(obs, camera, depth, stature)`` of the first estimator.) The keypoint noise has a static part (same in
    every frame of the sequence) and a jitter part.
    """
    loc = PersonLocator()
    body = BodyEstimator()
    h_px = person_px_height(camera, true_scale, root_w, heading, Pose.rest().quat)
    static = noise.draw(rng, NB, noise.sigma_rel * h_px * math.sqrt(noise.static_share))
    last = None
    for i, q in enumerate(enrolment_quats(n_frames)):
        obs, _ = observe(q, true_scale, camera, root_w, heading, rng, noise, static=static, jitter_only=True)
        t = i * FRAME_DT
        obs.t_capture_ns = int(t * 1e9)
        loc_r = loc.update(obs, camera, body.scale, t)
        if loc_r.valid:
            body.observe(obs, camera, loc_r.depth_m, loc_r.stature_m, root_w=loc_r.root_w, t_s=t)
            if body.person_changed:  # = Tracker._apply: another person took over the track, its stature too
                loc.reset()
            last = loc_r
    if last is None:
        return Enrolment(BodyScale.default(1.70), np.asarray(root_w, np.float32).copy(), math.nan, math.nan, 0.0, False)
    return Enrolment(body.scale.copy(), np.asarray(last.root_w, dtype=np.float32).copy(), float(last.stature_m),
                     float(last.depth_m), float(body.evidence), True)


# ================================================================================================ baselines
# ---- Lindera-style view-bank matching (EP4053736B1) -----------------------------------------------------------
#: Joints of the comparison: the BlazePose / OpenPose-style body joints the patent lists (nose, neck, shoulders,
#: elbows, wrists, hips with mid-hip, knees, ankles, toes, heels; eyes and ears as in its FIG. 3).
LIN_NAMES = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "shoulder_mid", "l_shoulder", "r_shoulder", "l_elbow",
             "r_elbow", "l_wrist", "r_wrist", "hip_mid", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
             "l_heel", "r_heel", "l_big_toe", "r_big_toe")
LIN_IDX = np.array([L[n] for n in LIN_NAMES], dtype=np.intp)
LIN_HIP = LIN_NAMES.index("hip_mid")
TRAINER_STATURE = 1.75

LIN_R = np.array([2.0, 2.5, 3.0, 4.0, 6.0, 10.0])
LIN_THETA = np.radians(np.arange(45.0, 135.0 + 1e-6, 7.5))
LIN_PHI = np.radians(np.arange(0.0, 360.0, 7.5))


def lin_normalise(xy: np.ndarray, mode: str = "height") -> np.ndarray:
    """Centre on the mid-hip and divide by the 2D skeleton height (patent [0042]-[0043], claim 11).

    ``mode="height"``: vertical extent of the 2D skeleton (literal). ``mode="rms"``: RMS distance from the mid-hip
    (a pose-robust scale; the more favourable reading when "height" is ambiguous - chosen on the calibration set).
    """
    rel = xy - xy[..., LIN_HIP:LIN_HIP + 1, :]
    if mode == "height":
        s = xy[..., :, 1].max(axis=-1) - xy[..., :, 1].min(axis=-1)
    else:
        s = np.sqrt(np.mean(np.sum(rel * rel, axis=-1), axis=-1))
    return rel / np.maximum(s, 1e-9)[..., None, None]


def _sphere_cameras(r: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres ``[V, 3]`` and rotations ``[V, 3, 3]`` (columns = camera x right, y down, z forward) of virtual cameras
    on spheres around the origin, looking at it; theta = polar angle from +Y (90 deg = level), phi about +Y from +Z."""
    rr, tt, pp = np.meshgrid(r, theta, phi, indexing="ij")
    rr, tt, pp = rr.ravel(), tt.ravel(), pp.ravel()
    c = np.stack((rr * np.sin(tt) * np.sin(pp), rr * np.cos(tt), rr * np.sin(tt) * np.cos(pp)), axis=-1)
    z = -c / rr[:, None]
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    y = np.cross(z, x)
    rot = np.stack((x, y, z), axis=-1)
    return c, rot


def _project_views(points: np.ndarray, centres: np.ndarray, rots: np.ndarray) -> np.ndarray:
    rel = points[None, :, :] - centres[:, None, :]
    pc = np.einsum("vji,vkj->vki", rots, rel)
    return pc[..., :2] / np.maximum(pc[..., 2:3], 1e-6)


class ViewBank:
    """2D projections of one trainer pose on virtual spheres (pelvis at the centre), normalised."""

    def __init__(self, landmarks_b: np.ndarray, mode: str) -> None:
        pts = np.asarray(landmarks_b, dtype=np.float64)[LIN_IDX]
        self.points = pts - pts[LIN_HIP]
        self.mode = mode
        self.centres, self.rots = _sphere_cameras(LIN_R, LIN_THETA, LIN_PHI)
        self.params = np.stack(np.meshgrid(LIN_R, LIN_THETA, LIN_PHI, indexing="ij"), axis=-1).reshape(-1, 3)
        self.bank = lin_normalise(_project_views(self.points, self.centres, self.rots), mode).astype(np.float32)

    def views(self, params: np.ndarray) -> np.ndarray:
        c, rot = _sphere_cameras_list(params)
        return lin_normalise(_project_views(self.points, c, rot), self.mode)

    def nearest(self, y: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Nearest view by mean joint distance (patent [0016]): coarse bank (7.5 deg, 6 radii), then a 1 deg x 1 deg
        x 5-radius refinement over +-4 deg around the best coarse view (the patent's 1 deg resolution, [0010], [0038]).
        Returns (view parameters (r, theta, phi), mean and max per-joint distance at that view)."""
        d = np.linalg.norm(self.bank - y[None].astype(np.float32), axis=-1).mean(axis=-1)
        b = int(np.argmin(d))
        r0, t0, p0 = self.params[b]
        rs = np.clip(r0 * np.array([0.85, 0.93, 1.0, 1.08, 1.18]), 1.5, 12.0)
        ts = np.clip(t0 + np.radians(np.arange(-4.0, 4.01, 1.0)), math.radians(45.0), math.radians(135.0))
        ps = p0 + np.radians(np.arange(-4.0, 4.01, 1.0))
        grid = np.stack(np.meshgrid(rs, ts, ps, indexing="ij"), axis=-1).reshape(-1, 3)
        proj = self.views(grid)
        dist = np.linalg.norm(proj - y[None], axis=-1)
        k = int(np.argmin(dist.mean(axis=-1)))
        return grid[k], float(dist[k].mean()), float(dist[k].max())

    def at(self, params: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """(mean, max) per-joint distance of ``y`` to this pose seen from one fixed view."""
        proj = self.views(np.asarray(params, dtype=np.float64).reshape(1, 3))[0]
        return lin_distances(proj, y)


def _sphere_cameras_list(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rr, tt, pp = params[:, 0], params[:, 1], params[:, 2]
    c = np.stack((rr * np.sin(tt) * np.sin(pp), rr * np.cos(tt), rr * np.sin(tt) * np.cos(pp)), axis=-1)
    z = -c / rr[:, None]
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    y = np.cross(z, x)
    return c, np.stack((x, y, z), axis=-1)


def lin_user(obs: Observation, mode: str) -> np.ndarray:
    return lin_normalise(np.asarray(obs.xy, dtype=np.float64)[LIN_IDX], mode)


def lin_distances(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(mean, max) per-joint Euclidean distance of two normalised skeletons."""
    d = np.linalg.norm(a - b, axis=-1)
    return float(d.mean()), float(d.max())


def lin_calibrated(target_b: np.ndarray, camera: CameraModel, root_w: np.ndarray, y: np.ndarray, mode: str,
                   coarse_step: float = 5.0) -> tuple[float, float, float]:
    """Trainer (or personalised) pose projected through the real camera at the visitor's floor point, heading searched
    (5 deg, then 1 deg); returns (mean, max, heading). This is Lindera + calibration (+ personalisation)."""
    tb = np.asarray(target_b, dtype=np.float32)[LIN_IDX]

    def proj(headings: np.ndarray) -> np.ndarray:
        world = np.einsum("hij,lj->hli", rot_y(headings.astype(np.float32)), tb) + np.asarray(root_w, np.float32)
        uv, _ = camera.project(world)
        return lin_normalise(uv.astype(np.float64), mode)

    hs = np.radians(np.arange(0.0, 360.0, coarse_step))
    d = np.linalg.norm(proj(hs) - y[None], axis=-1).mean(axis=-1)
    h0 = hs[int(np.argmin(d))]
    hf = h0 + np.radians(np.arange(-4.0, 4.01, 1.0))
    p = proj(hf)
    dist = np.linalg.norm(p - y[None], axis=-1)
    k = int(np.argmin(dist.mean(axis=-1)))
    return float(dist[k].mean()), float(dist[k].max()), float(hf[k])


# ---- joint angles (2D plain, 3D lifted) ---------------------------------------------------------------------------
ANGLE_NAMES = ("l_elbow", "r_elbow", "l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "torso_lean",
               "neck", "head_roll")
_TRIPLETS = {
    "l_elbow": ("l_shoulder", "l_elbow", "l_wrist"), "r_elbow": ("r_shoulder", "r_elbow", "r_wrist"),
    "l_shoulder": ("l_elbow", "l_shoulder", "l_hip"), "r_shoulder": ("r_elbow", "r_shoulder", "r_hip"),
    "l_hip": ("l_shoulder", "l_hip", "l_knee"), "r_hip": ("r_shoulder", "r_hip", "r_knee"),
    "l_knee": ("l_hip", "l_knee", "l_ankle"), "r_knee": ("r_hip", "r_knee", "r_ankle"),
}
SIGNED_2D = np.array([n in ("torso_lean", "neck", "head_roll") for n in ANGLE_NAMES])


def _ang3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    c = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _ang2_signed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))


def angles_2d(xy: np.ndarray) -> np.ndarray:
    """The plain 2D angle set (degrees) from image keypoints ``[L, 2]``: eight three-point limb angles (as in the
    company's earlier app) plus signed torso lean (against the image vertical), neck (trunk to neck) and head roll
    (shoulder line to ear line)."""
    p = np.asarray(xy, dtype=np.float64)
    out = np.empty(len(ANGLE_NAMES))
    for i, n in enumerate(ANGLE_NAMES[:8]):
        a, b, c = _TRIPLETS[n]
        out[i] = _ang3(p[L[a]] - p[L[b]], p[L[c]] - p[L[b]])
    trunk = p[L["shoulder_mid"]] - p[L["hip_mid"]]
    out[8] = _ang2_signed(np.array([0.0, -1.0]), trunk)
    out[9] = _ang2_signed(trunk, p[L["ear_mid"]] - p[L["shoulder_mid"]])
    out[10] = _ang2_signed(p[L["l_shoulder"]] - p[L["r_shoulder"]], p[L["l_ear"]] - p[L["r_ear"]])
    return out


def angles_3d(pts: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The same angle set in 3D (unsigned) from points ``[L, 3]``; ``up`` is the gravity-up direction in that frame."""
    p = np.asarray(pts, dtype=np.float64)
    out = np.empty(len(ANGLE_NAMES))
    for i, n in enumerate(ANGLE_NAMES[:8]):
        a, b, c = _TRIPLETS[n]
        out[i] = _ang3(p[L[a]] - p[L[b]], p[L[c]] - p[L[b]])
    trunk = p[L["shoulder_mid"]] - p[L["hip_mid"]]
    out[8] = _ang3(np.asarray(up, dtype=np.float64), trunk)
    out[9] = _ang3(trunk, p[L["ear_mid"]] - p[L["shoulder_mid"]])
    out[10] = _ang3(p[L["l_shoulder"]] - p[L["r_shoulder"]], p[L["l_ear"]] - p[L["r_ear"]])
    return out


def angle_diff(a: np.ndarray, b: np.ndarray, signed: np.ndarray) -> np.ndarray:
    d = a - b
    return np.where(signed, (d + 180.0) % 360.0 - 180.0, d)


def lifted_points(xy: np.ndarray, z_rel: np.ndarray, hip_depth: float, camera: CameraModel) -> np.ndarray:
    """A learned lifter's 3D output in camera coordinates: the noisy 2D keypoints back-projected at the true hip depth
    plus the lifter's relative depth ``z_rel`` (true relative depth x compression + N(0, sigma) per landmark, see
    :func:`with_depth_cue`). Favourable to the baseline: the lifter knows the absolute distance and its x, y follow the
    2D keypoints exactly, so its only errors are the 2D noise and the stated depth error."""
    z = float(hip_depth) + np.asarray(z_rel, dtype=np.float64)
    xn = (np.asarray(xy, dtype=np.float64)[:, 0] - camera.cx) / camera.f
    yn = (np.asarray(xy, dtype=np.float64)[:, 1] - camera.cy) / camera.f
    return np.stack((xn * z, yn * z, z), axis=-1)


def camera_up(camera: CameraModel) -> np.ndarray:
    """Gravity-up in camera coordinates (requires the calibrated pitch: favourable to the 3D baseline)."""
    return np.asarray(camera.r_wc, dtype=np.float64).T @ np.array([0.0, 1.0, 0.0])


# ========================================================================================================= statistics
def bootstrap_ci(values: np.ndarray, stat: Callable[[np.ndarray], float], n_boot: int, rng: np.random.Generator,
                 strata: np.ndarray | None = None, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI; resampling within ``strata`` when given."""
    values = np.asarray(values)
    n = values.shape[0]
    if n == 0:
        return (math.nan, math.nan)
    stats = np.empty(n_boot)
    if strata is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        for b in range(n_boot):
            stats[b] = stat(values[idx[b]])
    else:
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        for b in range(n_boot):
            pick = np.concatenate([g[rng.integers(0, g.size, size=g.size)] for g in groups])
            stats[b] = stat(values[pick])
    return float(np.nanpercentile(stats, 100 * alpha / 2)), float(np.nanpercentile(stats, 100 * (1 - alpha / 2)))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC: P(pos > neg) + 0.5 P(tie); NaNs are dropped."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return math.nan
    if pos.size * neg.size <= 4_000_000:
        d = pos[:, None] - neg[None, :]
        return float(np.mean((d > 0) + 0.5 * (d == 0)))
    allv = np.concatenate((pos, neg))
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg_rank = cum - 0.5 * (counts - 1)
    rp = avg_rank[inv[: pos.size]].sum()
    return float((rp - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def strat_boot_mean(values: np.ndarray, strata: np.ndarray, n_boot: int, rng: np.random.Generator,
                    alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of ``values`` with a percentile bootstrap CI that resamples within each stratum (vectorised)."""
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(values)
    values, strata = values[ok], np.asarray(strata)[ok]
    if values.size == 0:
        return (math.nan, math.nan, math.nan)
    total = np.zeros(n_boot)
    for s in np.unique(strata):
        v = values[strata == s]
        idx = rng.integers(0, v.size, size=(n_boot, v.size))
        total += v[idx].sum(axis=1)
    boot = total / values.size
    return (float(values.mean()), float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2))))


def stable_hash(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def cohen_h(p1: float, p2: float) -> float:
    return float(2.0 * math.asin(math.sqrt(min(max(p1, 0.0), 1.0))) - 2.0 * math.asin(math.sqrt(min(max(p2, 0.0), 1.0))))


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta P(a > b) - P(a < b) = 2 AUC - 1."""
    v = auc(a, b)
    return float(2.0 * v - 1.0) if math.isfinite(v) else math.nan


# ============================================================================================================ output
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def dump_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=1, default=default, ensure_ascii=False), encoding="utf-8")


__all__ = [name for name in dir() if not name.startswith("_")]
