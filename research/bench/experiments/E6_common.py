"""Shared harness code of patent experiment E6 (pose wall and pose quiz): research tooling, not product code.

Everything that is *POSEKIOSK's method* (compiler, view planning, matcher, grade, runner, identification, floor locator,
body-scale estimator, wall judging) is imported from ``posekiosk.*`` and called unchanged. This module only provides what
the experiment itself needs around it:

* process hygiene for a shared PC (below-normal priority, at most two BLAS threads) - done at import time, *before*
  NumPy is imported, so every E6 script must import this module first;
* the synthetic world: visitor bodies with adult or child proportions, execution variability, partial poses, a
  keypoint noise model (Gaussian or heavy-tailed, outliers, occlusion, out-of-frame handling as in
  ``posekiosk.perception.layouts``) and silhouettes of ``posekiosk.kinematics.body_volume`` capsules projected through the
  camera (for the IoU baselines);
* statistics (cluster bootstrap, Mann-Whitney AUC, Wilson intervals) and the lab-record helpers (SHA-256 of every
  ``posekiosk`` file used and of every library file read, environment versions).
"""
from __future__ import annotations

import ctypes
import os
import sys

# ---------------------------------------------------------------------------------------------- process hygiene
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"


def set_low_priority() -> None:
    """Below-normal priority class for this process (shared PC; agents are building the UI)."""
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:  # noqa: BLE001 - not Windows
        pass


set_low_priority()

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.rot import q_from_axis_angle, qmul, qnormalize, qslerp, rot_y  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    END_JOINTS,
    JOINT_INDEX,
    JOINT_NAMES,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
    NUM_LANDMARKS,
)
from posekiosk.core.types import BodyScale, Observation, Pose  # noqa: E402
from posekiosk.kinematics.body_volume import body_primitives, landmark_visibility  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, grounded_joints, pose_landmarks  # noqa: E402

LIB_DIR = ROOT / "library"
RESULTS_DIR = ROOT / "research" / "results" / "patent" / "E6" / os.environ.get("POSEKIOSK_PATENT_RUN", "")
QUIZ_BANK = ROOT / "posekiosk" / "app" / "games" / "data" / "quiz_bank.json"
MASTER_SEED = 20261114

# ------------------------------------------------------------------------------------------------------ cameras
#: Kiosk camera family (task brief: mounted 1.8-2.2 m high, pitched 15-28 deg down). Intrinsics are the product's
#: nominal ones (``posekiosk.posekit.compiler.nominal_camera``: 1920x1080, 75 deg horizontal field of view, landscape).
CAMERA_CONFIGS: tuple[tuple[float, float], ...] = ((1.8, 15.0), (1.9, 20.0), (2.0, 24.0), (2.2, 28.0))


def kiosk_camera(height_m: float, pitch_deg: float, width: int = 1920, height: int = 1080, hfov: float = 75.0) -> CameraModel:
    cam = CameraModel.from_fov(width, height, hfov_deg=hfov, height_m=height_m, pitch_deg=pitch_deg)
    cam.calibrated = True
    return cam


# -------------------------------------------------------------------------------------------------- body model
#: Child proportions relative to an adult of the *same stature* (multiplicative factors on segment groups).
#: Chosen to match commonly reported paediatric anthropometry for about 6-8 years: sitting-height / stature about
#: 0.55 versus about 0.52 in adults (e.g. Fredriks et al. 2005, Arch Dis Child), head height about 1/6 of stature
#: versus about 1/7.5 in adults, arm length a few per cent shorter relative to stature. The trunk factor is solved so
#: that the stature is exact. ``STRONG_CHILD`` exaggerates the differences (about 4-5 years) for a sensitivity run.
CHILD = {"head": 1.22, "upper_neck": 0.90, "legs": 0.935, "foot": 1.00, "arms": 0.96, "shoulders": 1.00, "hips": 1.00}
STRONG_CHILD = {"head": 1.32, "upper_neck": 0.88, "legs": 0.90, "foot": 1.00, "arms": 0.94, "shoulders": 0.98, "hips": 0.98}
ADULT = {k: 1.0 for k in CHILD}

# Unit-stature vertical chain of the canonical skeleton (posekiosk/core/skeleton_def.py): sole->ankle 0.039 (foot
# landmarks), shin 0.246 + thigh 0.245 (legs), pelvis->spine->chest->neck 0.295 (trunk), neck->head 0.06 (upper neck),
# head->head_top 0.115 (head).
_CHAIN = {"foot": 0.039, "legs": 0.491, "trunk": 0.295, "upper_neck": 0.060, "head": 0.115}

_J = JOINT_INDEX
_L = LANDMARK_INDEX
_JOINT_GROUP = {
    "spine": "trunk", "chest": "trunk", "neck": "trunk", "l_clavicle": "trunk", "r_clavicle": "trunk",
    "head": "upper_neck", "head_top": "head",
    "l_shoulder": "shoulders", "r_shoulder": "shoulders",
    "l_elbow": "arms", "l_wrist": "arms", "l_hand_tip": "arms", "r_elbow": "arms", "r_wrist": "arms", "r_hand_tip": "arms",
    "l_hip": "hips", "r_hip": "hips",
    "l_knee": "legs", "l_ankle": "legs", "r_knee": "legs", "r_ankle": "legs",
    "l_toe": "foot", "r_toe": "foot",
}
_LANDMARK_GROUP = {
    "nose": "head", "l_eye": "head", "r_eye": "head", "l_ear": "head", "r_ear": "head",
    "neck": "trunk", "l_hand": "arms", "r_hand": "arms",
    "l_heel": "foot", "r_heel": "foot", "l_big_toe": "foot", "r_big_toe": "foot", "l_small_toe": "foot",
    "r_small_toe": "foot",
}


def model_stature(scale: BodyScale) -> float:
    """Head-top height above the lowest sole landmark in neutral standing (product FK)."""
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    return float(lm[_L["head_top"], 1] - lm[:NUM_BASE_LANDMARKS, 1].min())


def make_scale(stature: float, factors: dict[str, float]) -> BodyScale:
    """A ``BodyScale`` of stature ``stature`` whose segment groups are ``factors`` times the adult default; the trunk
    factor is solved so that the stature is exact (then verified with the product FK and corrected)."""
    f = dict(ADULT)
    f.update(factors)
    rest = 1.0 - (_CHAIN["foot"] * f["foot"] + _CHAIN["legs"] * f["legs"] + _CHAIN["upper_neck"] * f["upper_neck"]
                  + _CHAIN["head"] * f["head"])
    f["trunk"] = rest / _CHAIN["trunk"]
    s = BodyScale.default(stature)
    for name, group in _JOINT_GROUP.items():
        s.joint_scale[_J[name]] = stature * f[group]
    for name, group in _LANDMARK_GROUP.items():
        s.landmark_scale[_L[name]] = stature * f[group]
    k = stature / model_stature(s)
    s.joint_scale *= k
    s.landmark_scale *= k
    return s


def visitor_factors(childness: float, rng: np.random.Generator, indiv_sd: float = 0.03,
                    child: dict[str, float] | None = None) -> dict[str, float]:
    """Group factors for a visitor: log-interpolation adult -> child by ``childness`` (0..1), times individual
    variation ``exp(N(0, indiv_sd))`` per group (left and right alike)."""
    c = child or CHILD
    out = {}
    for g in ADULT:
        base = math.exp((1.0 - childness) * 0.0 + childness * math.log(c[g]))
        out[g] = base * math.exp(rng.normal(0.0, indiv_sd)) if indiv_sd > 0 else base
    return out


# ---------------------------------------------------------------------------------------------- pose helpers
_ARTICULATED = np.array([n not in END_JOINTS for n in JOINT_NAMES], dtype=bool)


def perturb(quat: np.ndarray, rng: np.random.Generator, sd_deg: float) -> np.ndarray:
    """Execution variability: every articulated joint (pelvis included) is rotated in its local frame by a random
    axis and an angle ~ N(0, sd_deg)."""
    q = np.array(quat, dtype=np.float32)
    if sd_deg <= 0:
        return q
    n = NUM_JOINTS
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    ang = np.radians(rng.normal(0.0, sd_deg, size=n))
    dq = q_from_axis_angle(axes.astype(np.float32), ang.astype(np.float32))
    out = qnormalize(qmul(q, dq))
    out[~_ARTICULATED] = q[~_ARTICULATED]
    return out.astype(np.float32)


def partial(quat: np.ndarray, u: float, start: np.ndarray | None = None) -> np.ndarray:
    """Per-joint slerp from ``start`` (rest by default) toward ``quat``, ``u`` of the way."""
    q0 = Pose.rest().quat if start is None else np.asarray(start, np.float32)
    return qslerp(q0, np.asarray(quat, np.float32), float(u)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ noise model
@dataclass(slots=True)
class NoiseModel:
    """Keypoint noise of the synthetic pose network.

    sigma = max(min_px, frac x image stature) per landmark (the product's nominal is frac 0.007, about 6 px for 1.70 m
    at 2.5 m: ``posekiosk.posekit.viewplan.ViewParams.noise_frac``); occluded landmarks get ``1 + occl_gain (1 - vis)``
    times the noise and confidence ``conf_floor + (1 - conf_floor) vis``; landmarks outside the image get 0.1 x the
    confidence (the product's convention, ``posekiosk.perception.layouts.blazepose_observation``); ``tails = "t3"`` draws
    Student-t (3 dof) errors with the same variance; ``outlier_p`` of the landmarks per frame jump by up to
    ``outlier_frac`` of the image stature. The observation reports the nominal sigma (the network does not know
    about its outliers).
    """

    frac: float = 0.007
    min_px: float = 1.5
    tails: str = "gauss"
    outlier_p: float = 0.0
    outlier_frac: float = 0.15
    occl_gain: float = 1.5
    conf_floor: float = 0.3
    occlusion: bool = True


def world_pose(quat: np.ndarray, scale: BodyScale, root_w: np.ndarray, heading: float) -> tuple[np.ndarray, np.ndarray]:
    """World landmarks ``[L, 3]`` and world joint positions ``[J, 3]`` of a grounded pose (product FK)."""
    jp_b, _, lm_b = grounded_joints(np.asarray(quat, np.float32), scale)
    r = rot_y(float(heading)).astype(np.float32)
    return lm_b @ r.T + root_w, jp_b @ r.T + root_w


def occlusion_visibility(lm_w: np.ndarray, jp_w: np.ndarray, scale: BodyScale, camera: CameraModel,
                         radius_gain: float = 1.2, softness_gain: float = 2.0) -> np.ndarray:
    """Landmark visibility in the synthetic world. Uses the product's capsule body and ray test
    (``posekiosk.kinematics.body_volume``) but with capsules ``radius_gain`` thicker and silhouettes ``softness_gain``
    softer than the compiler's own model, so POSEKIOSK's compile-time occlusion prediction is not handed the truth."""
    prims = body_primitives(jp_w, lm_w, scale)
    prims = prims._replace(radius=(np.asarray(prims.radius) * radius_gain).astype(np.float32))
    soft = 0.012 * scale.stature_m * softness_gain
    return landmark_visibility(lm_w, prims, np.asarray(camera.centre_w, np.float64), softness=soft)


def make_observation(lm_w: np.ndarray, camera: CameraModel, stature: float, rng: np.random.Generator,
                     nm: NoiseModel, vis: np.ndarray | None = None) -> Observation:
    """One synthetic pose-network output for world landmarks ``lm_w`` (see :class:`NoiseModel`)."""
    nb = NUM_BASE_LANDMARKS
    uv, depth = camera.project(lm_w)
    pel = _L["pelvis"]
    h_px = camera.f * stature / max(float(depth[pel]), 0.3)
    sig0 = max(nm.min_px, nm.frac * h_px)
    v = np.ones(nb, np.float32) if (vis is None or not nm.occlusion) else np.clip(vis[:nb], 0.0, 1.0)
    sig = sig0 * (1.0 + nm.occl_gain * (1.0 - v))
    if nm.tails == "t3":
        e = rng.standard_t(3, size=(nb, 2)) / math.sqrt(3.0)
    else:
        e = rng.normal(size=(nb, 2))
    xy = uv[:nb] + e * sig[:, None]
    if nm.outlier_p > 0.0:
        m = rng.random(nb) < nm.outlier_p
        k = int(m.sum())
        if k:
            xy[m] += rng.uniform(-1.0, 1.0, size=(k, 2)) * nm.outlier_frac * h_px
    conf = nm.conf_floor + (1.0 - nm.conf_floor) * v
    outside = (xy[:, 0] < 0) | (xy[:, 0] > camera.width) | (xy[:, 1] < 0) | (xy[:, 1] > camera.height)
    conf = np.where(outside, 0.1 * conf, conf)
    conf = np.where(depth[:nb] <= 0.05, 0.0, conf)
    obs = Observation.empty()
    obs.xy[:nb] = xy
    obs.conf[:nb] = conf
    obs.sigma_px[:nb] = sig
    ok = conf > 0.2
    if np.any(ok):
        pts = xy[ok]
        obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    return fill_derived_observation(obs)


def out_of_frame_share(lm_w: np.ndarray, camera: CameraModel) -> float:
    """Share of base landmarks whose true projection lies outside the image."""
    uv, depth = camera.project(lm_w[:NUM_BASE_LANDMARKS])
    out = (uv[:, 0] < 0) | (uv[:, 0] > camera.width) | (uv[:, 1] < 0) | (uv[:, 1] > camera.height) | (depth <= 0.05)
    return float(out.mean())


# ------------------------------------------------------------------------------------------------- silhouettes
@dataclass(slots=True)
class Caps2D:
    """Projected capsules: tapered 2D capsules a -> b with radii ra -> rb (pixels)."""

    a: np.ndarray
    b: np.ndarray
    ra: np.ndarray
    rb: np.ndarray

    def bbox(self) -> tuple[float, float, float, float]:
        r = np.maximum(self.ra, self.rb)
        lo = np.minimum(self.a, self.b) - r[:, None]
        hi = np.maximum(self.a, self.b) + r[:, None]
        return float(lo[:, 0].min()), float(lo[:, 1].min()), float(hi[:, 0].max()), float(hi[:, 1].max())


def silhouette_caps(quat: np.ndarray, scale: BodyScale, root_w: np.ndarray, heading: float, camera: CameraModel) -> Caps2D:
    """The body-volume capsules (``posekiosk.kinematics.body_volume.body_primitives``) of a grounded pose, placed at
    ``root_w`` with ``heading`` and projected through ``camera``: each capsule's axis end points are projected and its
    radius is scaled by f / depth at each end (tapered 2D capsule; the standard approximation of a projected capsule)."""
    lm_w, jp_w = world_pose(quat, scale, root_w, heading)
    prims = body_primitives(jp_w, lm_w, scale)
    uv0, z0 = camera.project(prims.p0)
    uv1, z1 = camera.project(prims.p1)
    r = np.asarray(prims.radius, np.float32)
    ra = camera.f * r / np.maximum(z0, 0.05)
    rb = camera.f * r / np.maximum(z1, 0.05)
    keep = (z0 > 0.05) & (z1 > 0.05)
    return Caps2D(uv0[keep], uv1[keep], ra[keep], rb[keep])


def _inside(px: np.ndarray, caps: Caps2D) -> np.ndarray:
    """bool[N]: grid points ``px [N, 2]`` inside the union of tapered capsules."""
    a, b = caps.a[None, :, :], caps.b[None, :, :]
    d = b - a
    ll = np.maximum((d * d).sum(-1), 1e-9)
    p = px[:, None, :]
    t = np.clip(((p - a) * d).sum(-1) / ll, 0.0, 1.0)
    q = a + t[..., None] * d
    dist2 = ((p - q) ** 2).sum(-1)
    rad = caps.ra[None, :] + t * (caps.rb - caps.ra)[None, :]
    return np.any(dist2 <= rad * rad, axis=1)


def iou_many(player: Caps2D, templates: list[Caps2D], camera: CameraModel, cells_per_stature: float, stature_px: float) -> list[float]:
    """IoU of the player's silhouette with each template, on a common pixel grid restricted to the image (what the
    camera cannot see does not count for either mask). Grid cell = ``stature_px / cells_per_stature`` pixels."""
    boxes = [player.bbox()] + [t.bbox() for t in templates]
    x0 = max(0.0, min(b[0] for b in boxes))
    y0 = max(0.0, min(b[1] for b in boxes))
    x1 = min(float(camera.width), max(b[2] for b in boxes))
    y1 = min(float(camera.height), max(b[3] for b in boxes))
    if x1 <= x0 or y1 <= y0:
        return [0.0 for _ in templates]
    c = max(1.0, stature_px / cells_per_stature)
    xs = np.arange(x0 + 0.5 * c, x1, c, dtype=np.float32)
    ys = np.arange(y0 + 0.5 * c, y1, c, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack((gx.ravel(), gy.ravel()), axis=1)
    pm = _inside(pts, player)
    out = []
    for t in templates:
        tm = _inside(pts, t)
        union = int(np.count_nonzero(pm | tm))
        out.append(float(np.count_nonzero(pm & tm)) / union if union else 0.0)
    return out


# ------------------------------------------------------------------------------------------------- statistics
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC = P(score_pos > score_neg) + 0.5 P(tie)."""
    pos = np.asarray(pos, np.float64)
    neg = np.sort(np.asarray(neg, np.float64))
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    left = np.searchsorted(neg, pos, "left")
    right = np.searchsorted(neg, pos, "right")
    return float((left + 0.5 * (right - left)).sum() / (pos.size * neg.size))


def boot_weights(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    """``float32[n_boot, n_clusters]``: how often each cluster is drawn in each bootstrap replicate (resampling
    clusters with replacement = multinomial counts). Row 0 is NOT special; point estimates use weight 1."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot).astype(np.float32)


def weighted_auc(pos: np.ndarray, pos_c: np.ndarray, neg: np.ndarray, neg_c: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUC for every row of cluster weights ``w [B, n_clusters]`` (trials inherit their cluster's weight).
    ``pos_c`` / ``neg_c`` are the cluster indices of the positive / negative trials."""
    order = np.argsort(neg, kind="mergesort")
    ns = neg[order]
    nc = neg_c[order]
    left = np.searchsorted(ns, pos, "left")
    right = np.searchsorted(ns, pos, "right")
    wn = w[:, nc]
    cum = np.concatenate((np.zeros((w.shape[0], 1), np.float64), np.cumsum(wn, axis=1, dtype=np.float64)), axis=1)
    less = cum[:, left]
    tie = cum[:, right] - less
    wp = w[:, pos_c].astype(np.float64)
    num = (wp * (less + 0.5 * tie)).sum(axis=1)
    den = wp.sum(axis=1) * wn.sum(axis=1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def ci(est: float, reps: np.ndarray) -> tuple[float, float, float]:
    """(estimate, 2.5th, 97.5th percentile) of bootstrap replicates (NaN replicates dropped)."""
    r = np.asarray(reps, np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return (float(est), float("nan"), float("nan"))
    lo, hi = np.percentile(r, [2.5, 97.5])
    return (float(est), float(lo), float(hi))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap(ids: np.ndarray, stat, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and 95 % percentile interval of ``stat(index_array)`` under resampling of clusters ``ids``."""
    ids = np.asarray(ids)
    uniq, inv = np.unique(ids, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(uniq.size)]
    rng = np.random.default_rng(seed)
    est = stat(np.arange(ids.size))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([members[k] for k in pick])
        v = stat(idx)
        if v == v:
            vals.append(v)
    if not vals:
        return est, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    r = spearmanr(np.asarray(x, np.float64), np.asarray(y, np.float64)).statistic
    return float(r)


def kendall(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau

    return float(kendalltau(np.asarray(x, np.float64), np.asarray(y, np.float64)).statistic)


def cohens_h(p1: float, p2: float) -> float:
    return float(2 * math.asin(math.sqrt(min(max(p1, 0.0), 1.0))) - 2 * math.asin(math.sqrt(min(max(p2, 0.0), 1.0))))


# ------------------------------------------------------------------------------------------------- lab record
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def posekiosk_files_used() -> dict[str, str]:
    """SHA-256 of every ``posekiosk`` module file imported by this process (relative path -> digest)."""
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or not (name == "posekiosk" or name.startswith("posekiosk.")):
            continue
        p = Path(f).resolve()
        try:
            out[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256(p)
        except (OSError, ValueError):
            continue
    return out


def snapshot_sources() -> dict[str, str]:
    """SHA-256 of every ``posekiosk`` source/data file and every library file now (taken at the start of a run)."""
    out = {}
    for pattern in ("posekiosk/**/*.py", "posekiosk/**/*.json", "library/*.json"):
        for p in ROOT.glob(pattern):
            if "__pycache__" in p.parts:
                continue
            out[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256(p)
    return out


def provenance(start: dict[str, str], t_start: float) -> dict:
    """Hashes of the ``posekiosk`` files this process imported, compared with the snapshot taken at the start of the run:
    any imported file whose content changed while the run was going is listed (other agents edit the tree)."""
    used = posekiosk_files_used()
    changed = sorted(f for f, h in used.items() if start.get(f) not in (None, h))
    lib_changed = sorted(f for f, h in start.items() if f.startswith("library/") and (ROOT / f).exists() and sha256(ROOT / f) != h)
    return {"posekiosk_sha256_at_start": {f: start.get(f, "") for f in used}, "posekiosk_changed_during_run": changed,
            "library_changed_during_run": lib_changed,
            "run_started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
            "run_ended": time.strftime("%Y-%m-%d %H:%M:%S")}


def library_record(paths: list[Path], ids: dict[str, str] | None = None) -> list[dict[str, str]]:
    rows = []
    for p in sorted(paths):
        rows.append({"file": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(p),
                     "id": (ids or {}).get(str(p), ""), "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))})
    return rows


def library_quiet_minutes(directory: Path = LIB_DIR) -> float:
    """Minutes since the most recent modification of any file in ``library/``."""
    newest = max(p.stat().st_mtime for p in directory.iterdir() if p.is_file())
    return (time.time() - newest) / 60.0


def environment() -> dict[str, str]:
    import importlib.metadata as md

    def ver(pkg: str) -> str:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return "not installed"

    return {
        "python": sys.version.split()[0], "implementation": platform.python_implementation(),
        "numpy": np.__version__, "scipy": ver("scipy"), "openvino": ver("openvino") + " (installed, not used by E6)",
        "platform": platform.platform(), "processor": platform.processor(), "executable": sys.executable,
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def seeds_for(*key: int) -> np.random.Generator:
    """A generator for one unit of work, independent of worker scheduling."""
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, *[int(k) for k in key]]))


__all__ = [n for n in dir() if not n.startswith("_")]
