"""Shared harness of patent experiment E1 (view planning), research/notes/P4_prior_art_round2.md section 4.3.

Everything POSEKIOSK does is called from the product package (``import posekiosk.*``); nothing of the method is
re-implemented here. This module only provides what an experiment needs around the product:

* run hygiene: process priority, thread caps, library freshness check, SHA-256 of every file used, versions;
* the camera grid of the experiment (``CameraModel.from_fov``);
* the plane-of-motion rule (a *baseline*, not POSEKIOSK's method): PCA of the authored displacement field;
* synthetic visitors (stature, child / adult proportions) and a synthetic keypoint model layered on top of
  ``posekiosk.scoring.synth.synth_observation`` (exact projection) and ``posekiosk.kinematics.body_volume`` (ground-truth
  self-occlusion of the synthetic body);
* statistics: AUC (Mann-Whitney), Spearman, percentile bootstrap.

IMPORTANT: scripts must set the process priority and the BLAS thread variables *before* importing numpy, i.e. before
importing this module (see the top of ``E1_viewplan.py`` / ``E1_grading.py``).
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.rot import q_from_axis_angle, qmul, rot_y  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    BASE_LANDMARK_NAMES,
    END_JOINTS,
    JOINT_INDEX,
    JOINT_NAMES,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
)
from posekiosk.core.types import BodyScale, Observation, Pose  # noqa: E402
from posekiosk.kinematics.body_volume import DEFAULT_SOFTNESS, body_primitives, landmark_visibility  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, grounded_joints, pose_landmarks  # noqa: E402
from posekiosk.kinematics.poseops import interpolate  # noqa: E402
from posekiosk.perception.layouts import BLAZEPOSE_TO_CANONICAL  # noqa: E402
from posekiosk.scoring.synth import synth_observation  # noqa: E402

LIB_DIR = ROOT / "library"
RESULTS_DIR = ROOT / "research" / "results" / "patent" / "E1" / os.environ.get("POSEKIOSK_PATENT_RUN", "")
DATE = "2026-11-14"
SEED = 20261114


# ------------------------------------------------------------------------------------------------- run hygiene
def low_priority() -> None:
    """Below-normal priority (the PC is shared with agents building the UI). Idempotent."""
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:  # pragma: no cover - non-Windows
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_snapshot() -> dict[str, dict[str, Any]]:
    """Every file in library/ with its SHA-256, size and modification time."""
    out = {}
    for p in sorted(LIB_DIR.iterdir()):
        if p.is_file():
            st = p.stat()
            out[p.name] = {"sha256": sha256_file(p), "bytes": st.st_size,
                           "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
                           "age_s": round(time.time() - st.st_mtime, 1)}
    return out


def wait_library_stable(min_age_s: float = 600.0, poll_s: float = 30.0, max_wait_s: float = 3600.0,
                        log=print) -> dict[str, dict[str, Any]]:
    """Block until no file in library/ changed during the last ``min_age_s`` seconds (the library is being finalised
    by another agent). Returns the snapshot that was found stable."""
    t0 = time.time()
    while True:
        newest = max((p.stat().st_mtime for p in LIB_DIR.iterdir() if p.is_file()), default=0.0)
        age = time.time() - newest
        if age >= min_age_s:
            return library_snapshot()
        if time.time() - t0 > max_wait_s:
            raise RuntimeError(f"library/ still changing after {max_wait_s:.0f} s (newest file {age:.0f} s old)")
        wait = min(poll_s, min_age_s - age + 1.0)
        log(f"library/ changed {age:.0f} s ago; waiting {wait:.0f} s for it to be stable for {min_age_s:.0f} s")
        time.sleep(wait)


def posekiosk_file_hashes() -> dict[str, str]:
    """SHA-256 of every posekiosk/ source file loaded in this process (there is no git history to cite)."""
    out = {}
    pkg = ROOT / "posekiosk"
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        try:
            rel = p.relative_to(ROOT)
        except ValueError:
            continue
        if pkg in p.parents and p.suffix == ".py":
            out[str(rel).replace("\\", "/")] = sha256_file(p)
    return out


def file_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(p.resolve().relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in paths}


def env_info() -> dict[str, Any]:
    def ver(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except Exception:
            return "not installed"
    return {
        "date": DATE, "python": sys.version.split()[0], "implementation": platform.python_implementation(),
        "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "numpy": np.__version__, "scipy": ver("scipy"), "openvino": ver("openvino"), "matplotlib": ver("matplotlib"),
        "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "priority": "BELOW_NORMAL_PRIORITY_CLASS (0x4000)",
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ------------------------------------------------------------------------------------------------------ cameras
@dataclass(frozen=True)
class CamSpec:
    """One installation: lens height, pitch, horizontal field of view; ``dist_m`` = nominal visitor distance the
    exercise is compiled for (``ViewParams.distance_m``)."""

    kind: str  #: "kiosk" or "level"
    height_m: float
    pitch_deg: float
    hfov_deg: float
    dist_m: float
    width: int = 1920  #: the default capture mode (config camera.preferred_modes), landscape, rotation 0
    height: int = 1080

    def camera(self) -> CameraModel:
        return CameraModel.from_fov(self.width, self.height, hfov_deg=self.hfov_deg, height_m=self.height_m,
                                    pitch_deg=self.pitch_deg)

    @property
    def label(self) -> str:
        return f"{self.kind}_h{self.height_m:.1f}_p{self.pitch_deg:.0f}_f{self.hfov_deg:.0f}_d{self.dist_m:.1f}"


def camera_grid(quick: bool = False) -> list[CamSpec]:
    """The grid of the task: kiosk (1.8/2.0/2.2 m x 15/20/25/28 deg x 2.0/2.5/3.0 m x 70/90 deg) + level camera."""
    if quick:
        hs, ps, ds, fs = (2.0,), (15.0, 25.0), (2.5,), (90.0,)
    else:
        hs, ps, ds, fs = (1.8, 2.0, 2.2), (15.0, 20.0, 25.0, 28.0), (2.0, 2.5, 3.0), (70.0, 90.0)
    out = [CamSpec("kiosk", h, p, f, d) for f in fs for d in ds for h in hs for p in ps]
    out += [CamSpec("level", 1.3, 0.0, f, d) for f in fs for d in ds]
    return out


#: The camera the grading experiment uses ("this camera"): 2.0 m, 25 deg down, 90 deg wide (see README for why 90).
MAIN_CAM = CamSpec("kiosk", 2.0, 25.0, 90.0, 2.5)
#: Two further kiosk installations for robustness of the grading result.
ALT_CAMS = (CamSpec("kiosk", 2.2, 28.0, 90.0, 2.5), CamSpec("kiosk", 1.8, 15.0, 90.0, 2.5))
#: The chest-height level camera whose recommendation is also tried on the kiosk camera.
LEVEL_CAM = CamSpec("level", 1.3, 0.0, 90.0, 2.5)


def framing(cam: CameraModel, dist_m: float, stature_m: float) -> dict[str, float]:
    """Image rows of the head top and the feet of a neutral visitor of ``stature_m`` facing the camera at ``dist_m``:
    the view planner ignores image bounds, so the experiment reports them."""
    scale = BodyScale.default(stature_m)
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    world = lm + np.array([0.0, 0.0, -dist_m], dtype=np.float32)
    uv, _ = cam.project(world)
    top = float(uv[LANDMARK_INDEX["head_top"], 1])
    feet = float(max(uv[LANDMARK_INDEX[n], 1] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe")))
    return {"v_head_top": top, "v_feet": feet, "in_frame": bool(top >= 0.0 and feet <= cam.height)}


# ------------------------------------------------------------------------------------------------------ library
def library_paths() -> list[Path]:
    return sorted(LIB_DIR.glob("*.exercise.json"))


def deck_ids() -> dict[str, str]:
    """Exercise id -> deck id (E01-E13 or '-') from library/README.md's table."""
    out: dict[str, str] = {}
    readme = LIB_DIR / "README.md"
    if not readme.exists():
        return out
    for line in readme.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) > 3 and parts[1] and parts[2] and (parts[2].startswith("E") or parts[2] == "-") \
                and not parts[1].startswith("id") and not parts[1].startswith("---"):
            out[parts[1]] = parts[2]
    return out


def wrap_deg(a: float | np.ndarray) -> float | np.ndarray:
    """Wrap degrees into (-180, 180]."""
    w = (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0
    w = np.where(w <= -180.0 + 1e-9, 180.0, w)
    return float(w) if np.ndim(w) == 0 else w


def ang_diff_deg(a: float, b: float) -> float:
    return abs(float(wrap_deg(a - b)))


def axial_diff_deg(a: float, b: float) -> float:
    """Difference of two headings when ``b`` is only defined up to 180 deg (a plane normal has no sign)."""
    return min(ang_diff_deg(a, b), ang_diff_deg(a, b + 180.0))


def interp_circular(headings_rad: np.ndarray, values: np.ndarray, psi_rad: float) -> float:
    """Linear interpolation of a quantity sampled on a full-circle heading grid."""
    h = np.asarray(headings_rad, dtype=np.float64)
    order = np.argsort(np.mod(h, 2 * np.pi))
    hh = np.mod(h[order], 2 * np.pi)
    vv = np.asarray(values, dtype=np.float64)[order]
    hh = np.concatenate((hh, hh[:1] + 2 * np.pi))
    vv = np.concatenate((vv, vv[:1]))
    return float(np.interp(np.mod(psi_rad, 2 * np.pi), hh, vv))


# ---------------------------------------------------------------------------------------------- plane-of-motion rule
@dataclass
class MotionPlane:
    """The plane-of-motion baseline for one leg (computed from the authored poses, unit stature)."""

    normal_b: np.ndarray  #: unit normal in the body frame (least-variance axis of the displacement field)
    eigvals: np.ndarray  #: descending eigenvalues of the displacement second-moment matrix
    planarity: float  #: lambda3 / lambda2 (0 = perfectly planar motion)
    verticality: float  #: |n_y| (1 = horizontal motion plane, the rule cannot be met by turning)
    n_moving: int  #: landmarks that move more than ``move_thresh`` stature
    psi_a_deg: float  #: heading that puts the camera axis along the normal, screen side (|psi| <= 90)
    psi_b_deg: float  #: the other sign of the normal (psi_a + 180)


def leg_motion_plane(start_q: np.ndarray, goal_q: np.ndarray, samples=(0.25, 0.5, 0.75, 1.0),
                     move_thresh: float = 0.02) -> MotionPlane:
    """PCA of the authored baseline -> goal displacement of the moving landmarks (normal = least-variance axis).

    Displacements of every base landmark that moves more than ``move_thresh`` stature are taken at several points of
    the per-joint slerp path (posekiosk.kinematics.poseops.interpolate), so that a single rotating limb spans its plane
    (with the end point only, a hinge motion would give a rank-1 field). Uncentred second moment: the rule concerns the
    directions of motion, not their spread.
    """
    u = np.concatenate(([0.0], np.asarray(samples, dtype=np.float32))).astype(np.float32)
    quats = interpolate(start_q, goal_q, u)  # [T, J, 4]
    lm, _ = pose_landmarks(quats)  # unit stature, grounded, [T, L, 3]
    base = lm[0, :NUM_BASE_LANDMARKS]
    disp = lm[1:, :NUM_BASE_LANDMARKS] - base[None]
    moving = np.linalg.norm(disp[-1], axis=-1) > move_thresh
    if not moving.any():
        moving = np.linalg.norm(disp[-1], axis=-1) >= np.max(np.linalg.norm(disp[-1], axis=-1))
    d = disp[:, moving].reshape(-1, 3).astype(np.float64)
    m = d.T @ d
    w, v = np.linalg.eigh(m)  # ascending
    n = v[:, 0]
    if n[2] < 0 or (abs(n[2]) < 1e-9 and n[0] < 0):
        n = -n
    psi1 = math.degrees(math.atan2(-n[0], n[2]))
    cands = [float(wrap_deg(psi1)), float(wrap_deg(psi1 + 180.0))]
    # Screen side first; exactly side-on (both |psi| = 90): the positive one (turned toward the visitor's left).
    cands.sort(key=lambda p: (round(abs(p), 6), -p))
    lam = w[::-1]
    return MotionPlane(normal_b=n, eigvals=lam, planarity=float(lam[2] / max(lam[1], 1e-12)),
                       verticality=float(abs(n[1])), n_moving=int(moving.sum()), psi_a_deg=cands[0], psi_b_deg=cands[1])


def leg_rotation_axis(start_q: np.ndarray, goal_q: np.ndarray, min_deg: float = 10.0) -> MotionPlane:
    """Second reading of the plane rule: the plane in which the moving *segments* rotate (Sword's "target plane" of a
    monitored member), i.e. the plane perpendicular to the dominant segment rotation axis.

    For every canonical segment (posekiosk.core.skeleton_def) that turns more than ``min_deg`` between the authored
    baseline and goal (unit stature, product FK), its rotation axis ``a = d0 x d1 / |d0 x d1|`` is weighted by the
    squared rotation angle; the principal eigenvector of ``sum w a a^T`` is the normal. ``planarity`` here is
    lambda2 / lambda1 of that matrix (0 = every segment turns about the same axis)."""
    from posekiosk.core.skeleton_def import SEGMENT_CHILD, SEGMENT_PARENT
    lm0, _ = pose_landmarks(np.asarray(start_q, np.float32))
    lm1, _ = pose_landmarks(np.asarray(goal_q, np.float32))
    d0 = (lm0[SEGMENT_CHILD] - lm0[SEGMENT_PARENT]).astype(np.float64)
    d1 = (lm1[SEGMENT_CHILD] - lm1[SEGMENT_PARENT]).astype(np.float64)
    d0 /= np.maximum(np.linalg.norm(d0, axis=-1, keepdims=True), 1e-12)
    d1 /= np.maximum(np.linalg.norm(d1, axis=-1, keepdims=True), 1e-12)
    ax = np.cross(d0, d1)
    s = np.linalg.norm(ax, axis=-1)
    theta = np.arctan2(s, np.sum(d0 * d1, axis=-1))
    sel = (theta > math.radians(min_deg)) & (s > 1e-9)
    if not sel.any():
        sel = theta >= theta.max()
    a = ax[sel] / np.maximum(s[sel], 1e-12)[:, None]
    w = theta[sel] ** 2
    m = (w[:, None, None] * a[:, :, None] * a[:, None, :]).sum(axis=0)
    lam, vec = np.linalg.eigh(m)  # ascending
    n = vec[:, -1]
    if n[2] < 0 or (abs(n[2]) < 1e-9 and n[0] < 0):
        n = -n
    psi1 = math.degrees(math.atan2(-n[0], n[2]))
    cands = [float(wrap_deg(psi1)), float(wrap_deg(psi1 + 180.0))]
    cands.sort(key=lambda p: (round(abs(p), 6), -p))
    lam = lam[::-1]
    return MotionPlane(normal_b=n, eigvals=lam, planarity=float(lam[1] / max(lam[0], 1e-12)),
                       verticality=float(abs(n[1])), n_moving=int(sel.sum()), psi_a_deg=cands[0], psi_b_deg=cands[1])


def anatomical_plane(normal_b: np.ndarray) -> str:
    """Nearest anatomical plane of a motion-plane normal: sagittal (normal ~ left-right), frontal (~ forward) or
    transverse (~ vertical)."""
    k = int(np.argmax(np.abs(np.asarray(normal_b, dtype=np.float64))))
    return ("sagittal", "transverse", "frontal")[k]


def plane_angle_deg(normal_b: np.ndarray, psi_deg: float, pitch_deg: float) -> float:
    """Angle between the motion plane (body normal turned by heading ``psi``) and the image plane of a camera
    pitched ``pitch_deg`` down (docs/ARCHITECTURE.md section 4 frames): Sword EP4383194A1 [0053] asks <= 45 deg,
    preferably <= 20 deg."""
    n_w = rot_y(np.float32(math.radians(psi_deg))).astype(np.float64) @ np.asarray(normal_b, dtype=np.float64)
    th = math.radians(pitch_deg)
    z_c = np.array([0.0, -math.sin(th), -math.cos(th)])
    return math.degrees(math.acos(min(1.0, abs(float(n_w @ z_c)))))


def sword_intervals(normal_b: np.ndarray, pitch_deg: float, limit_deg: float, step: float = 1.0) -> list[float]:
    """Headings (deg, 1-deg grid) where the plane angle is within ``limit_deg``."""
    return [float(p) for p in np.arange(-180.0, 180.0, step) if plane_angle_deg(normal_b, float(p), pitch_deg) <= limit_deg]


# --------------------------------------------------------------------------------------------------- visitors
#: Joint -> proportion group (joint_scale multiplies the joint's rest offset from its parent).
_JOINT_GROUP = {
    "pelvis": "root", "spine": "trunk", "chest": "trunk", "neck": "trunk", "head": "trunk", "head_top": "head",
    "l_clavicle": "trunk", "r_clavicle": "trunk", "l_shoulder": "shoulder", "r_shoulder": "shoulder",
    "l_elbow": "arm", "r_elbow": "arm", "l_wrist": "arm", "r_wrist": "arm", "l_hand_tip": "arm", "r_hand_tip": "arm",
    "l_hip": "hipw", "r_hip": "hipw", "l_knee": "leg", "r_knee": "leg", "l_ankle": "leg", "r_ankle": "leg",
    "l_toe": "foot", "r_toe": "foot",
}
#: Base landmark -> proportion group of its offset from the host joint (zero offsets: "root").
_LM_GROUP = {n: "root" for n in BASE_LANDMARK_NAMES}
_LM_GROUP.update({n: "head" for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear")})
_LM_GROUP.update({"neck": "trunk", "l_hand": "arm", "r_hand": "arm"})
_LM_GROUP.update({f"{s}_{n}": "foot" for s in ("l", "r") for n in ("heel", "big_toe", "small_toe")})
#: Group factors of a young child (c = 1, about 1.10-1.20 m) relative to the adult default table, before the stature is
#: renormalised: head about 1/6 of stature instead of 1/7.5 (Bogin & Varela-Silva 2010; R9 7.3), legs shorter
#: (hip height ~0.49 instead of 0.53), narrower shoulders (Wisner et al. 2006: shoulder width biased ~16 %).
CHILD_FACTORS = {"head": 1.30, "leg": 0.92, "arm": 0.97, "shoulder": 0.90, "hipw": 0.95, "trunk": 1.0, "foot": 1.0,
                 "root": 1.0}
INDIVIDUAL_SD = 0.03  #: individual variation of every group factor (adults and children), clipped to +-2.5 SD


def body_scale(stature_m: float, factors: dict[str, float]) -> BodyScale:
    """A BodyScale whose rest pose stands exactly ``stature_m`` tall, with per-group proportion factors."""
    js = np.array([factors[_JOINT_GROUP[n]] for n in JOINT_NAMES], dtype=np.float32)
    ls = np.array([factors[_LM_GROUP[n]] for n in BASE_LANDMARK_NAMES], dtype=np.float32)
    unit = BodyScale(1.0, js.copy(), ls.copy())
    lm, _ = pose_landmarks(Pose.rest().quat, unit)
    h1 = float(lm[LANDMARK_INDEX["head_top"], 1])
    k = stature_m / h1
    return BodyScale(float(stature_m), (js * k).astype(np.float32), (ls * k).astype(np.float32))


@dataclass
class Visitor:
    idx: int
    stature: float
    childness: float  #: 0 adult proportions ... 1 young child
    factors: dict[str, float]
    scale: BodyScale  #: the visitor's true body scale
    dist: float  #: metres in front of the camera
    x: float  #: lateral offset (m)
    psi_jitter_deg: float  #: how far the visitor stands from the heading they were asked for
    side_flip: bool  #: alternate-sides exercises: which side this visitor's trials use first (balance)


def make_visitors(n: int, seed: int = SEED, stature=(1.10, 1.95), dist=(2.0, 3.0), x_half=0.25,
                  heading_sd_deg: float = 7.5) -> list[Visitor]:
    rng = np.random.default_rng([seed, 1])
    out = []
    for i in range(n):
        h = float(rng.uniform(*stature))
        c = float(np.clip((1.50 - h) / 0.40, 0.0, 1.0))
        f = {}
        for g, child in CHILD_FACTORS.items():
            base = 1.0 + c * (child - 1.0)
            ind = 1.0 if g == "root" else float(np.clip(rng.normal(1.0, INDIVIDUAL_SD), 1 - 2.5 * INDIVIDUAL_SD,
                                                           1 + 2.5 * INDIVIDUAL_SD))
            f[g] = base * ind
        out.append(Visitor(i, h, c, f, body_scale(h, f), float(rng.uniform(*dist)), float(rng.uniform(-x_half, x_half)),
                           float(rng.normal(0.0, heading_sd_deg)), bool(i % 2)))
    return out


def scaled(scale: BodyScale, k: float) -> BodyScale:
    """The same proportions, every length multiplied by ``k`` (a stature error)."""
    return BodyScale(scale.stature_m * k, scale.joint_scale * k, scale.landmark_scale * k,
                     None if scale.landmark_offset is None else scale.landmark_offset * k)


# ------------------------------------------------------------------------------------------------ performances
_ARTICULATED = np.array([n not in END_JOINTS for n in JOINT_NAMES], dtype=bool)


def perform(start_q: np.ndarray, goal_q: np.ndarray, u: float, rng: np.random.Generator,
            pose_sd_deg: float) -> np.ndarray:
    """The pose a visitor holds at fraction ``u`` of the leg (per-joint slerp, posekiosk.kinematics.poseops.interpolate),
    with performance variability: every articulated joint turned by a random small rotation (axis-angle vector with
    i.i.d. N(0, pose_sd) components)."""
    q = interpolate(start_q, goal_q, float(u)).astype(np.float32)
    if pose_sd_deg > 0.0:
        rv = rng.normal(0.0, math.radians(pose_sd_deg), size=(NUM_JOINTS, 3)).astype(np.float32)
        ang = np.linalg.norm(rv, axis=-1)
        dq = q_from_axis_angle(np.where(ang[:, None] > 1e-9, rv, np.array([1.0, 0.0, 0.0], np.float32)), ang)
        q = np.where(_ARTICULATED[:, None], qmul(q, dq), q).astype(np.float32)
    return q


# --------------------------------------------------------------------------------------------- keypoint model
#: Canonical landmarks the deployed pose network (BlazePose GHUM via posekiosk.perception.layouts) provides.
_PROVIDED = np.zeros(NUM_BASE_LANDMARKS, dtype=bool)
for _n in BLAZEPOSE_TO_CANONICAL:
    _PROVIDED[LANDMARK_INDEX[_n]] = True


@dataclass(frozen=True)
class ObsModel:
    """Synthetic keypoint model (every number is an assumption; see the README's assumption list)."""

    noise_frac: float = 0.007  #: landmark SD as a share of the person's image height (the compiler's nominal noise)
    dist: str = "gauss"  #: "gauss" or "t3" (Student t, 3 d.o.f., scaled to the same SD)
    outlier_p: float = 0.0  #: probability that a landmark is a gross outlier
    outlier_frac: float = 0.10  #: outlier displacement up to this share of the person's image height
    occlusion: bool = True  #: ground-truth self-occlusion lowers confidence and raises noise
    conf_vis: float = 0.95  #: confidence of a fully visible landmark
    conf_hid: float = 0.30  #: confidence of a fully hidden one (pose networks still guess it)
    hid_noise_gain: float = 2.0  #: SD multiplier 1 + gain * (1 - visibility): 3x for a hidden landmark
    out_conf: float = 0.1  #: landmarks outside the image: confidence x 0.1 (as posekiosk.perception.layouts does)
    zrel_sd_m: float | None = 0.10  #: noise of the model's relative depth cue (None = no depth cue at all)
    blazepose: bool = True  #: only the landmarks BlazePose provides (head_top, neck, small toes: confidence 0)


@dataclass
class Draws:
    """The random numbers of one observation, drawn once and reused at every heading (common random numbers)."""

    e: np.ndarray  #: [Lb, 2] unit-variance noise
    outlier: np.ndarray  #: [Lb] bool
    out_vec: np.ndarray  #: [Lb, 2] outlier displacement in units of the person's image height
    z: np.ndarray  #: [Lb] unit normal draws of the depth-cue noise


def draws(rng: np.random.Generator, model: ObsModel) -> Draws:
    if model.dist == "t3":
        e = rng.standard_t(3, size=(NUM_BASE_LANDMARKS, 2)) / math.sqrt(3.0)
    else:
        e = rng.standard_normal(size=(NUM_BASE_LANDMARKS, 2))
    outlier = rng.random(NUM_BASE_LANDMARKS) < model.outlier_p
    ang = rng.uniform(0.0, 2 * math.pi, NUM_BASE_LANDMARKS)
    mag = rng.uniform(0.5, 1.0, NUM_BASE_LANDMARKS) * model.outlier_frac
    out_vec = np.stack((np.cos(ang), np.sin(ang)), axis=-1) * mag[:, None]
    z = rng.standard_normal(NUM_BASE_LANDMARKS)
    return Draws(e.astype(np.float32), outlier, out_vec.astype(np.float32), z.astype(np.float32))


def true_visibility(quat: np.ndarray, scale: BodyScale, cam: CameraModel, root_w: np.ndarray,
                    psis_rad: np.ndarray) -> np.ndarray:
    """Ground-truth self-occlusion of the synthetic body (posekiosk.kinematics.body_volume capsules built from the true
    joints and landmarks) seen from the camera at each heading: ``[H, NUM_LANDMARKS]``."""
    joints, _, lm = grounded_joints(quat, scale)
    prims = body_primitives(joints, lm, scale)
    rel = (cam.centre_w - np.asarray(root_w, dtype=np.float32)).astype(np.float64)
    r = rot_y(np.asarray(psis_rad, dtype=np.float32)).astype(np.float64)  # [H, 3, 3] body -> world
    eyes = np.einsum("hji,j->hi", r, rel)  # camera centre in the body frame, per heading
    return landmark_visibility(lm, prims, eyes, softness=DEFAULT_SOFTNESS * scale.stature_m)


@dataclass
class PoseBatch:
    """P poses of one visitor seen at H headings: landmarks, projections and ground-truth visibility."""

    lm_b: np.ndarray  #: [P, L, 3] grounded landmarks (body frame, metres)
    uv: np.ndarray  #: [P, H, L, 2]
    depth: np.ndarray  #: [P, H, L]
    vis: np.ndarray  #: [P, H, L] ground-truth visibility (body_volume capsules of the true body)
    psis: np.ndarray  #: [H] radians


def pose_batch(quats: np.ndarray, scale: BodyScale, cam: CameraModel, root_w: np.ndarray,
               psis_rad: np.ndarray) -> PoseBatch:
    """Batched forward kinematics (posekiosk.kinematics.fk.grounded_joints), placement at the floor point under each
    heading (the rigid transform of posekiosk.scoring.synth.world_landmarks), projection (CameraModel.project) and
    ground-truth occlusion (posekiosk.kinematics.body_volume.landmark_visibility) for ``quats [P, J, 4]``."""
    quats = np.asarray(quats, dtype=np.float32)
    psis = np.atleast_1d(np.asarray(psis_rad, dtype=np.float32))
    joints, _, lm = grounded_joints(quats, scale)  # [P, J, 3], [P, L, 3]
    r = rot_y(psis)  # [H, 3, 3] body -> world
    root = np.asarray(root_w, dtype=np.float32)
    world = np.einsum("hij,plj->phli", r, lm) + root  # [P, H, L, 3]
    uv, depth = cam.project(world)
    prims = body_primitives(joints, lm, scale)
    caps = type(prims)(prims.p0[:, None], prims.p1[:, None], prims.radius)
    rel = (cam.centre_w - root).astype(np.float64)
    eyes = np.einsum("hji,j->hi", r.astype(np.float64), rel)[None]  # [1, H, 3] camera centre in B per heading
    vis = landmark_visibility(lm[:, None], caps, eyes, softness=DEFAULT_SOFTNESS * scale.stature_m)  # [P, H, L]
    return PoseBatch(lm, uv, depth, vis, psis)


def observe_from(uv: np.ndarray, depth: np.ndarray, vis: np.ndarray | None, scale: BodyScale, cam: CameraModel,
                 root_w: np.ndarray, d: Draws, model: ObsModel) -> Observation:
    """The keypoint model applied to one exact projection (``uv [L, 2]``, ``depth [L]``): the same Observation
    ``synth_observation(..., noise_px=0, conf=1, with_depth=True)`` builds (checked by :func:`selftest_projection`),
    then noise, confidence, occlusion, image bounds, the BlazePose layout and the noisy depth cue."""
    n = NUM_BASE_LANDMARKS
    obs = Observation.empty()
    obs.xy[:] = uv
    obs.conf[:n] = np.where(depth[:n] <= 0.05, 0.0, 1.0)
    pelvis_w = np.asarray(root_w, dtype=np.float32) + np.array([0.0, 0.53 * scale.stature_m, 0.0], np.float32)
    _, zp = cam.project(pelvis_w)
    img_h = cam.f * scale.stature_m / max(float(zp), 0.3)
    sigma0 = max(1.0, model.noise_frac * img_h)
    v = np.ones(n, dtype=np.float32) if (vis is None or not model.occlusion) else np.asarray(vis[:n], np.float32)
    sig = (sigma0 * (1.0 + model.hid_noise_gain * (1.0 - v))).astype(np.float32) if model.occlusion \
        else np.full(n, sigma0, np.float32)
    xy = uv[:n] + sig[:, None] * d.e
    if model.outlier_p > 0.0:
        xy = np.where(d.outlier[:, None], xy + d.out_vec * img_h, xy)
    conf = (model.conf_vis * v + model.conf_hid * (1.0 - v)) if model.occlusion else np.full(n, model.conf_vis)
    conf = np.where(obs.conf[:n] > 0.0, conf, 0.0)
    outside = (xy[:, 0] < 0) | (xy[:, 0] > cam.width) | (xy[:, 1] < 0) | (xy[:, 1] > cam.height)
    conf = np.where(outside, model.out_conf * conf, conf)
    if model.blazepose:
        conf = np.where(_PROVIDED, conf, 0.0)
    obs.xy[:n] = xy.astype(np.float32)
    obs.conf[:n] = conf.astype(np.float32)
    obs.sigma_px[:n] = sig
    if model.zrel_sd_m is not None:
        hip = 0.5 * (depth[LANDMARK_INDEX["l_hip"]] + depth[LANDMARK_INDEX["r_hip"]])
        z = (depth - hip).astype(np.float32)
        z[:n] = z[:n] + float(model.zrel_sd_m) * d.z
        obs.z_rel = z
    pts = obs.xy[:n][obs.conf[:n] > 0.2]
    if len(pts):
        obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    return fill_derived_observation(obs)


def selftest_projection(cam: CameraModel) -> float:
    """Max pixel difference between the batched projection used here and posekiosk.scoring.synth.synth_observation."""
    from posekiosk.core.rot import q_from_axis_angle as qa
    q = Pose.rest().quat.copy()
    q[JOINT_INDEX["l_shoulder"]] = qa(np.array([0.0, 0.0, 1.0], np.float32), 1.2)
    q[JOINT_INDEX["r_hip"]] = qa(np.array([1.0, 0.0, 0.0], np.float32), -0.7)
    scale = body_scale(1.33, {**CHILD_FACTORS})
    root = np.array([0.1, 0.0, -2.4], np.float32)
    psi = 0.6
    ref = synth_observation(q, scale, cam, root, psi, noise_px=0.0, conf=1.0, with_depth=True)
    pb = pose_batch(q[None], scale, cam, root, np.array([psi]))
    mine = observe_from(pb.uv[0, 0], pb.depth[0, 0], None, scale, cam, root,
                        Draws(np.zeros((NUM_BASE_LANDMARKS, 2), np.float32), np.zeros(NUM_BASE_LANDMARKS, bool),
                              np.zeros((NUM_BASE_LANDMARKS, 2), np.float32), np.zeros(NUM_BASE_LANDMARKS, np.float32)),
                        ObsModel(noise_frac=0.0, occlusion=False, blazepose=False, zrel_sd_m=0.0, conf_vis=1.0))
    err = float(np.max(np.abs(ref.xy - mine.xy)))
    err = max(err, float(np.max(np.abs(ref.z_rel - mine.z_rel))) * 1000.0)
    vis1 = true_visibility(q, scale, cam, root, np.array([psi]))[0]
    err = max(err, float(np.max(np.abs(vis1 - pb.vis[0, 0]))) * 1000.0)
    return err


def observe(quat: np.ndarray, scale: BodyScale, cam: CameraModel, root_w: np.ndarray, psi_rad: float,
            vis: np.ndarray | None, d: Draws, model: ObsModel) -> Observation:
    """One synthetic pose-network output: exact projection by posekiosk.scoring.synth.synth_observation, then the keypoint
    model above (noise, confidence, occlusion, image bounds, BlazePose layout, noisy depth cue)."""
    obs = synth_observation(quat, scale, cam, root_w, psi_rad, noise_px=0.0, sigma_px=1.0, conf=1.0,
                            with_depth=model.zrel_sd_m is not None)
    n = NUM_BASE_LANDMARKS
    # Person image height at the pelvis depth -> nominal SD (the compiler's definition of nominal noise).
    pelvis_w = np.asarray(root_w, dtype=np.float32) + np.array([0.0, 0.53 * scale.stature_m, 0.0], np.float32)
    _, zp = cam.project(pelvis_w)
    img_h = cam.f * scale.stature_m / max(float(zp), 0.3)
    sigma0 = max(1.0, model.noise_frac * img_h)
    v = np.ones(n, dtype=np.float32) if (vis is None or not model.occlusion) else np.asarray(vis[:n], np.float32)
    sig = sigma0 * (1.0 + model.hid_noise_gain * (1.0 - v)) if model.occlusion else np.full(n, sigma0, np.float32)
    xy = obs.xy[:n] + sig[:, None] * d.e
    if model.outlier_p > 0.0:
        xy = np.where(d.outlier[:, None], xy + d.out_vec * img_h, xy)
    conf = (model.conf_vis * v + model.conf_hid * (1.0 - v)) if model.occlusion else np.full(n, model.conf_vis)
    conf = np.where(obs.conf[:n] > 0.0, conf, 0.0)  # behind the camera
    outside = (xy[:, 0] < 0) | (xy[:, 0] > cam.width) | (xy[:, 1] < 0) | (xy[:, 1] > cam.height)
    conf = np.where(outside, model.out_conf * conf, conf)
    if model.blazepose:
        conf = np.where(_PROVIDED, conf, 0.0)
    obs.xy[:n] = xy.astype(np.float32)
    obs.conf[:n] = conf.astype(np.float32)
    obs.sigma_px[:n] = sig.astype(np.float32)
    if obs.z_rel is not None:
        obs.z_rel[:n] = obs.z_rel[:n] + float(model.zrel_sd_m) * d.z
    vis_pts = obs.xy[:n][obs.conf[:n] > 0.2]
    if len(vis_pts):
        obs.bbox[:] = (vis_pts[:, 0].min(), vis_pts[:, 1].min(), vis_pts[:, 0].max(), vis_pts[:, 1].max())
    return fill_derived_observation(obs)


# ------------------------------------------------------------------------------------------------------- stats
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(pos == neg) (Mann-Whitney U / (n1 n2))."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate((pos, neg)))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def auc_rows(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Row-wise AUC of ``pos [B, n1]`` against ``neg [B, n2]``."""
    from scipy.stats import rankdata
    n1, n2 = pos.shape[1], neg.shape[1]
    r = rankdata(np.concatenate((pos, neg), axis=1), axis=1)
    return (r[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n2)


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlation of ``x [B, m]`` and ``y [B, m]`` (average ranks for ties)."""
    from scipy.stats import rankdata
    rx = rankdata(x, axis=1)
    ry = rankdata(y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
    return np.where(den > 0, (rx * ry).sum(axis=1) / np.maximum(den, 1e-12), np.nan)


def boot_indices(n: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng([seed, 99]).integers(0, n, size=(b, n))


def ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


__all__ = [n for n in dir() if not n.startswith("_")]
