"""Shared harness of patent experiments E4 (baseline-corrected achievement) and E5 (coverage gate).

research/notes/P4_prior_art_round2.md section 4.3 defines both experiments; section 3.3 (claim C) says what they must
show. Everything POSEKIOSK does is called from the product package (``import posekiosk.*``); nothing of the method is
re-implemented here. The harness only provides what an experiment needs *around* the product:

* run hygiene: library freshness check, SHA-256 of every file used, interpreter / package versions;
* the camera grid (``posekiosk.core.camera.CameraModel``) and the library compiled for each camera
  (``posekiosk.posekit.compiler.compile_report``);
* synthetic visitors: stature, per-visitor limb-proportion jitter (``posekiosk.core.types.BodyScale``), partial poses by
  per-joint slerp (``posekiosk.core.rot.qslerp``, the same interpolation the runner uses for its path samples), exact
  projection by ``posekiosk.scoring.synth.synth_observation`` and a keypoint model layered on top of it (pixel noise,
  BlazePose layout, image-edge truncation by the product's own rule, self-occlusion by
  ``posekiosk.kinematics.body_volume`` line-of-sight tests on the *actual* synthetic body);
* driving the product scorer: one ``posekiosk.scoring.runner.ExerciseRunner`` per visitor, measured with the runner's own
  per-frame measurement ``ExerciseRunner._measure`` (matcher + heading search + grade of the goal and overshoot
  samples), and ``posekiosk.scoring.grade.grade`` for the ablations (see ``ablation_grades``);
* the prior-art similarity scores used as baselines (bone-direction cosine, COCO OKS, Move Mirror cosine) - these are
  *baselines*, implemented here from their published definitions (research/notes/R3_scoring_science.md 2.2, 2.4);
* statistics: percentile bootstrap, AUC (Mann-Whitney) with stratified bootstrap, Spearman.

Ablation switches (documented in the READMEs):

* ``gate off``: ``GradeParams(gate_lo=-2, gate_hi=-1)`` - a parameter of the product grade; the smoothstep is then 1
  for every coverage and ``can_see`` is always true. No code is changed.
* ``baseline term off`` (``no_baseline_term``): a context manager that wraps ``posekiosk.scoring.grade._power_mean`` so
  that its *second* call inside one ``grade()`` call - the evidence-weighted power mean of the baseline closeness,
  ``A_0`` in docs/ARCHITECTURE.md 9.3 - returns 0. ``grade()`` then reports ``A = clip(A_raw)``. The wrapper asserts
  that ``grade()`` made exactly 0 or 2 calls, so a change of the product code cannot silently mis-attribute the term.
* ``kernel only``: additionally ``beta = 1`` (closeness = precision kernel; the range ramp, which is also measured
  from the baseline, is removed). This is POSEKIOSK's matcher with a plain kernel score and no baseline anywhere in the
  achievement.

IMPORTANT: scripts must set the process priority and the BLAS thread variables *before* importing numpy, i.e. before
importing this module (see the top of ``E4_baseline_correction.py`` / ``E5_coverage_gate.py``).
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import posekiosk.scoring.grade as grade_mod  # noqa: E402
from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.rot import qslerp, rot_y  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    BASE_LANDMARK_NAMES,
    JOINT_INDEX,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_CHILD,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale, CompiledExercise, LegPlan, Observation, Pose  # noqa: E402
from posekiosk.kinematics.body_volume import DEFAULT_SOFTNESS, body_primitives, landmark_visibility  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, grounded_joints, pose_landmarks  # noqa: E402
from posekiosk.perception.layouts import BLAZEPOSE_TO_CANONICAL  # noqa: E402
from posekiosk.posekit.compiler import CompileReport, compile_report, nominal_camera  # noqa: E402
from posekiosk.posekit.io import exercise_from_dict, load_exercise  # noqa: E402
from posekiosk.posekit.schema import Exercise  # noqa: E402
from posekiosk.scoring.grade import Grade, GradeParams, grade  # noqa: E402
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams, _heading_in_range, _LegRun  # noqa: E402
from posekiosk.scoring.synth import synth_observation  # noqa: E402

LIB_DIR = ROOT / "library"
RESULTS_ROOT = ROOT / "research" / "results" / "patent"
DATE = "2026-11-14"
MASTER_SEED = 20261114

# ------------------------------------------------------------------------------------------------ frozen design constants
#: Keypoint noise: standard deviation as a fraction of the person's image height (stature in pixels at the person's
#: camera depth). 0.007 is the compiler's own nominal landmark noise (posekiosk.posekit.viewplan.ViewParams.noise_frac),
#: about 6 px for a 1.70 m visitor 2.5 m from a 1080p camera with a 75 deg field of view.
NOISE_FRAC = 0.007
#: Statures of the synthetic visitors (m). Default (adult) proportions scaled to the stature, then jittered.
STATURES: tuple[float, ...] = (1.45, 1.60, 1.75, 1.90)
#: Standard deviation of the per-visitor length factor of each limb group (clipped to +-2.5 SD).
PROPORTION_JITTER = 0.04
#: Pass line of the product (RunnerParams.theta_in = 0.70; every library file has "pass": 0.7).
PASS = 0.70
#: Matcher's minimum confidence (MatchParams.min_conf); the baselines use the same mask.
MIN_CONF = 0.15
#: Frame interval of the runner calls (12 fps, as research/library_check/simulate.py).
DT = 1.0 / 12.0

#: The camera grid. Intrinsics are those of the compiler's nominal camera (1080p sensor, 75 deg across the long side,
#: f = 1251 px); P* are mounted in portrait (as on a portrait totem), L19_20 is the compiler's nominal_camera()
#: (landscape 1920 x 1080, 1.9 m, 20 deg down). Heights and pitches span the brief's 1.8-2.2 m and 15-28 deg.
_F75 = 0.5 * 1920.0 / math.tan(math.radians(37.5))


def _portrait(height_m: float, pitch_deg: float) -> CameraModel:
    return CameraModel(width=1080, height=1920, f=_F75, cx=540.0, cy=960.0, height_m=height_m,
                       pitch=math.radians(pitch_deg))


CAMERAS: dict[str, CameraModel] = {
    "P18_15": _portrait(1.8, 15.0),
    "P20_20": _portrait(2.0, 20.0),
    "P22_28": _portrait(2.2, 28.0),
    "L19_20": nominal_camera(),
}

#: Canonical landmarks a BlazePose layout provides (posekiosk.perception.layouts.BLAZEPOSE_TO_CANONICAL); the others
#: (head_top, neck, small toes) have confidence 0 in the deployed system and therefore in every synthetic observation.
PROVIDED = np.zeros(NUM_BASE_LANDMARKS, dtype=bool)
for _name in BLAZEPOSE_TO_CANONICAL:
    PROVIDED[LANDMARK_INDEX[_name]] = True

#: COCO-17 keypoints mapped to canonical landmarks, with the COCO per-keypoint sigmas (pycocotools cocoeval.py, as
#: quoted in research/notes/R3_scoring_science.md section 2.2).
COCO17: tuple[str, ...] = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
    "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
)
COCO_IDX = np.array([LANDMARK_INDEX[n] for n in COCO17], dtype=np.intp)
COCO_SIGMAS = np.array([.026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087,
                        .089, .089], dtype=np.float64)

#: Limb groups whose length is jittered per visitor (joints whose rest offsets scale with that length; the same
#: grouping as posekiosk.engine.body.SEGMENT_JOINTS, plus trunk and head).
_JITTER_GROUPS: dict[str, tuple[str, ...]] = {
    "upper_arm": ("l_elbow", "r_elbow"),
    "forearm": ("l_wrist", "l_hand_tip", "r_wrist", "r_hand_tip"),
    "thigh": ("l_knee", "r_knee"),
    "shin": ("l_ankle", "l_toe", "r_ankle", "r_toe"),
    "shoulders": ("l_clavicle", "l_shoulder", "r_clavicle", "r_shoulder"),
    "hips": ("l_hip", "r_hip"),
    "trunk": ("spine", "chest", "neck"),
    "head": ("head", "head_top"),
}

_TINY = 1e-9


# ===================================================================================================== run hygiene
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_state() -> list[dict[str, Any]]:
    """Every file of ``library/`` with size, modification time and SHA-256."""
    out = []
    for p in sorted(LIB_DIR.iterdir()):
        if p.is_file():
            st = p.stat()
            out.append({"file": p.name, "bytes": st.st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                        time.localtime(st.st_mtime)), "mtime_epoch": st.st_mtime, "sha256": sha256_file(p)})
    return out


def wait_library_stable(min_age_s: float = 600.0, poll_s: float = 30.0, max_wait_s: float = 3600.0,
                        log: Callable[[str], None] = print) -> dict[str, Any]:
    """Block until no file in ``library/`` changed during the last ``min_age_s`` seconds (the task's 10-minute rule)."""
    t0 = time.time()
    while True:
        files = [p for p in LIB_DIR.iterdir() if p.is_file()]
        newest = max(p.stat().st_mtime for p in files)
        age = time.time() - newest
        if age >= min_age_s:
            return {"waited_s": round(time.time() - t0, 1), "newest_change_age_s": round(age, 1),
                    "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        if time.time() - t0 > max_wait_s:
            raise RuntimeError(f"library/ still changing after {max_wait_s:.0f} s; giving up")
        wait = min(poll_s, min_age_s - age + 1.0)
        log(f"library/ changed {age:.0f} s ago (< {min_age_s:.0f} s): waiting {wait:.0f} s")
        time.sleep(wait)


def posekiosk_file_hashes() -> dict[str, str]:
    """SHA-256 of every ``posekiosk`` source file loaded by this process (there is no git history to cite)."""
    out: dict[str, str] = {}
    root = (ROOT / "posekiosk").resolve()
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        out["posekiosk/" + rel.as_posix()] = sha256_file(p)
    return dict(sorted(out.items()))


def posekiosk_snapshot() -> dict[str, dict[str, Any]]:
    """SHA-256 and modification time of every loaded ``posekiosk`` source file. Take one right after the imports (before
    any simulation) and one at the end: other agents edit the product while experiments run, and a module is executed
    as it was when it was imported, not as it is when the run ends."""
    out: dict[str, dict[str, Any]] = {}
    for rel in posekiosk_file_hashes():
        p = ROOT / rel
        st = p.stat()
        out[rel] = {"sha256": sha256_file(p), "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}
    return out


def snapshot_changes(start: dict[str, dict[str, Any]], end: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Files whose content differs between two snapshots (``start`` = what the run executed, for modules loaded by
    then), or that were first loaded during the run."""
    out = []
    for rel, e in end.items():
        s = start.get(rel)
        if s is None:
            out.append({"file": rel, "change": "first loaded during the run", "end_sha256": e["sha256"]})
        elif s["sha256"] != e["sha256"]:
            out.append({"file": rel, "change": "modified during the run", "start_sha256": s["sha256"],
                        "end_sha256": e["sha256"], "end_mtime": e["mtime"]})
    return out


def harness_file_hashes(paths: Iterable[Path]) -> dict[str, str]:
    return {Path(p).name: sha256_file(Path(p)) for p in paths}


def environment() -> dict[str, Any]:
    def ver(pkg: str) -> str:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "not installed"

    return {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "executable": sys.executable,
        "numpy": np.__version__,
        "openvino": ver("openvino") + " (installed; not imported by this experiment - no camera, no inference)",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


# ===================================================================================================== library
@dataclass(slots=True)
class LibraryItem:
    ex: Exercise
    path: Path | None  #: None for a harness-authored probe
    sha256: str
    probe: bool = False


def load_library(only: Sequence[str] = ()) -> list[LibraryItem]:
    """Load and validate (``posekiosk.posekit.io.load_exercise``) every ``library/*.exercise.json``."""
    wanted = set(only)
    out = []
    for p in sorted(LIB_DIR.glob("*.exercise.json")):
        ex = load_exercise(p)
        if wanted and ex.id not in wanted:
            continue
        out.append(LibraryItem(ex=ex, path=p, sha256=sha256_file(p)))
    return out


#: Supplementary probe, NOT part of the library: research/notes/P4 section 3.3 expects wrist stretches to get a high
#: plain-similarity score at rest, and the library has no wrist exercise. A one-sided wrist flexion with the arm held
#: forward (the classic wrist-extensor stretch without the assisting hand), authored here, validated and compiled by
#: the product exactly like a library file. Only the hand segment moves.
PROBE_WRIST: dict[str, Any] = {
    "schema": "posekiosk.exercise/1",
    "id": "probe_wrist_flexion",
    "name": {"ko": "손목 굽히기 (실험용 탐침)", "en": "Wrist flexion (experiment probe)"},
    "category": "shoulder",
    "difficulty": 1,
    "about": {"ko": "특허 실험 E4 전용 탐침 운동", "en": "Probe exercise for patent experiment E4 only"},
    "facing": "auto",
    "keyframes": {
        "reach": {"pose": {"l_shoulder": {"flexion": 90}}},
        "flex": {"pose": {"l_shoulder": {"flexion": 90}, "l_wrist": {"flexion": 70}}},
    },
    "timeline": [
        {"move": ["reach", "flex"], "seconds": 2},
        {"hold": "flex", "seconds": 10},
        {"move": ["flex", "reach"], "seconds": 2},
    ],
    "sides": "alternate",
    "repetitions": 1,
    "scoring": {"importance": "auto", "dead_deg": "auto", "tolerance_deg": "auto", "relations": "auto",
                "critical": [], "safe_overshoot": 0.15, "difficulty_scale": 1, "pass": 0.7},
    "cues": {"start": {"ko": "팔을 앞으로 뻗으세요", "en": "Reach forward"}},
}


def load_probe() -> LibraryItem:
    ex = exercise_from_dict(PROBE_WRIST)
    blob = json.dumps(PROBE_WRIST, sort_keys=True).encode("utf-8")
    return LibraryItem(ex=ex, path=None, sha256=hashlib.sha256(blob).hexdigest(), probe=True)


def compile_items(items: Sequence[LibraryItem], camera: CameraModel) -> dict[str, CompileReport]:
    """Compile every item for ``camera`` with the product compiler (the product recompiles per calibrated camera)."""
    return {it.ex.id: compile_report(it.ex, camera) for it in items}


@dataclass(slots=True)
class LegRef:
    """One distinct (baseline, goal) pair of a compiled cycle, with the index of its first leg in the cycle."""

    exercise: str
    index: int  #: index of the first cycle leg with this pair
    plan: LegPlan
    returning: bool
    leg_id: str  #: "<start>><goal>"


def distinct_legs(compiled: CompiledExercise, report: CompileReport | None = None) -> list[LegRef]:
    """Distinct moving (baseline, goal) pairs in cycle order (holds share the pair of the move into them)."""
    moving = None
    if report is not None:
        moving = {(lv.start, lv.goal) for lv in report.view.legs if lv.moves}
    seen: dict[tuple[str, str], LegRef] = {}
    for i, lp in enumerate(compiled.cycle):
        pair = (lp.start, lp.goal)
        if pair in seen:
            continue
        if moving is not None and pair not in moving:
            continue
        seen[pair] = LegRef(exercise=compiled.id, index=i, plan=lp, returning=bool(lp.returning),
                            leg_id=f"{lp.start}>{lp.goal}")
    return list(seen.values())


def leg_view_info(report: CompileReport, leg: LegRef) -> dict[str, Any]:
    """Compile-time facts of a leg at the recommended facing (for interpretation, not for scoring)."""
    plan = report.view
    h = plan.facing_index
    lv = next((x for x in plan.legs if (x.start, x.goal) == (leg.plan.start, leg.plan.goal)), None)
    if lv is None:
        return {}
    act = lv.active
    exc = np.degrees(lv.excursion)
    ratio, element = lv.distinguishability(h)
    w = np.where(act, lv.importance * lv.salience, 0.0)
    return {
        "n_active_segments": int(act.sum()),
        "n_active_relations": int(lv.rel_active.sum()),
        "max_active_excursion_deg": float(exc[act].max()) if act.any() else 0.0,
        "weighted_active_excursion_deg": float((w * exc).sum() / w.sum()) if w.sum() > 0 else 0.0,
        "omega_leg_at_facing": float(lv.omega[h]),
        "distinguishability_ratio": float(ratio),
        "distinguishability_element": element,
        "active_segments": [SEGMENT_NAMES[s] for s in np.flatnonzero(act)],
    }


# ===================================================================================================== visitors
def rng_for(*keys: int) -> np.random.Generator:
    """Independent, order-free random stream for one trial (``SeedSequence`` of the master seed and the trial keys)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([MASTER_SEED, *[int(k) for k in keys]])))


def make_scale(stature: float, rng: np.random.Generator, jitter: float = PROPORTION_JITTER) -> BodyScale:
    """Default proportions at ``stature`` with every limb group's length multiplied by ``1 + N(0, jitter)``."""
    s = BodyScale.default(float(stature))
    js = s.joint_scale.astype(np.float64).copy()
    for joints in _JITTER_GROUPS.values():
        f = 1.0 + float(np.clip(rng.normal(0.0, jitter), -2.5 * jitter, 2.5 * jitter)) if jitter > 0 else 1.0
        for j in joints:
            js[JOINT_INDEX[j]] *= f
    s.joint_scale = js.astype(np.float32)
    lm, _ = pose_landmarks(Pose.rest().quat, s)
    s.stature_m = float(lm[LANDMARK_INDEX["head_top"], 1])  # the stature the floor locator would measure
    return s


def pose_at(q0: np.ndarray, q1: np.ndarray, u: float, gamma: np.ndarray | None = None) -> np.ndarray:
    """Partial pose: per-joint slerp from ``q0`` to ``q1`` (the runner's path); ``gamma`` gives each joint its own
    progress ``u ** gamma_j`` (non-uniform timing, sensitivity check)."""
    if gamma is None:
        t = np.float32(u)
        return qslerp(q0, q1, t).astype(np.float32)
    t = np.power(np.float32(max(u, 0.0)), gamma.astype(np.float32))
    return qslerp(q0, q1, t).astype(np.float32)


def person_depth(camera: CameraModel, root: np.ndarray, stature: float) -> float:
    """Camera depth of the visitor's hip centre (used to express pixel noise as a share of the person's size)."""
    p = np.asarray(root, dtype=np.float32) + np.array([0.0, 0.53 * stature, 0.0], dtype=np.float32)
    return float(camera.to_camera(p)[2])


def person_px(camera: CameraModel, root: np.ndarray, stature: float) -> float:
    """The visitor's stature in pixels at their camera depth."""
    return float(camera.f * stature / max(person_depth(camera, root, stature), 0.2))


def projected(q: np.ndarray, scale: BodyScale, camera: CameraModel, root: np.ndarray, heading: float) -> np.ndarray:
    """Noise-free image positions ``[NUM_LANDMARKS, 2]`` of a pose (product ``synth_observation``)."""
    return synth_observation(q, scale, camera, root, heading).xy.copy()


def in_frame(xy: np.ndarray, camera: CameraModel, margin_frac: float = 0.01, idx: np.ndarray | None = None) -> bool:
    m = margin_frac * max(camera.width, camera.height)
    pts = xy[:NUM_BASE_LANDMARKS][PROVIDED] if idx is None else xy[idx]
    return bool(np.all((pts[:, 0] >= m) & (pts[:, 0] <= camera.width - m) & (pts[:, 1] >= m)
                       & (pts[:, 1] <= camera.height - m)))


def actual_visibility(q: np.ndarray, scale: BodyScale, camera: CameraModel, root: np.ndarray,
                      heading: float) -> np.ndarray:
    """Line-of-sight visibility ``[NUM_LANDMARKS]`` of the synthetic body as it actually stands (product
    ``posekiosk.kinematics.body_volume``: capsules of *this* body, eye = the camera centre in *this* body's frame)."""
    pos, _, lm = grounded_joints(q, scale)
    prims = body_primitives(pos, lm, scale)
    eye_b = rot_y(float(heading)).T.astype(np.float64) @ (camera.centre_w.astype(np.float64)
                                                          - np.asarray(root, dtype=np.float64))
    return landmark_visibility(lm, prims, eye_b, softness=DEFAULT_SOFTNESS * scale.stature_m)


@dataclass(slots=True)
class NoiseModel:
    """Synthetic keypoint error. ``frac`` is the noise SD as a share of the person's image height."""

    frac: float = NOISE_FRAC
    kind: str = "gauss"  #: gauss | t3 (Student t, 3 dof, scaled to the same SD) | outlier
    outlier_p: float = 0.05  #: kind == outlier: share of landmarks displaced ...
    outlier_k: float = 8.0  #: ... by this many SDs (uniform direction)
    claim: float = 1.0  #: reported sigma_px / true SD (1 = calibrated uncertainty)
    bias_frac: float = 0.0  #: per-visitor systematic offset of every landmark (SD, share of image height), fixed


def unit_noise(rng: np.random.Generator, kind: str, n: int = NUM_BASE_LANDMARKS,
               outlier_p: float = 0.05, outlier_k: float = 8.0) -> np.ndarray:
    """``[n, 2]`` noise with unit standard deviation per axis."""
    if kind == "t3":
        z = rng.standard_t(3.0, size=(n, 2)) / math.sqrt(3.0)  # var(t3) = 3
    else:
        z = rng.normal(0.0, 1.0, size=(n, 2))
    if kind == "outlier":
        hit = rng.random(n) < outlier_p
        ang = rng.uniform(0.0, 2.0 * math.pi, size=n)
        z = np.where(hit[:, None], outlier_k * np.stack((np.cos(ang), np.sin(ang)), axis=1), z)
    return z.astype(np.float32)


def observation(q: np.ndarray, scale: BodyScale, camera: CameraModel, root: np.ndarray, heading: float,
                sigma_px: float, noise: np.ndarray | None, claim: float = 1.0,
                edge_rule: bool = True) -> Observation:
    """A BlazePose-like observation of the synthetic visitor.

    Exact projection by the product's ``synth_observation``; then ``noise * sigma_px`` pixels are added to the base
    landmarks, landmarks the BlazePose layout does not provide get confidence 0, and (``edge_rule``) landmarks outside
    the image get 10 % of their confidence, the rule of ``posekiosk.perception.layouts.blazepose_observation``. The reported
    ``sigma_px`` is ``claim * sigma_px``.
    """
    obs = synth_observation(q, scale, camera, root, heading, noise_px=0.0, sigma_px=float(claim * sigma_px))
    if noise is not None:
        obs.xy[:NUM_BASE_LANDMARKS] += (sigma_px * noise).astype(np.float32)
    obs.conf[:NUM_BASE_LANDMARKS][~PROVIDED] = 0.0
    if edge_rule:
        x, y = obs.xy[:NUM_BASE_LANDMARKS, 0], obs.xy[:NUM_BASE_LANDMARKS, 1]
        outside = (x < 0) | (x > camera.width) | (y < 0) | (y > camera.height)
        obs.conf[:NUM_BASE_LANDMARKS] = np.where(outside, 0.1 * obs.conf[:NUM_BASE_LANDMARKS],
                                                 obs.conf[:NUM_BASE_LANDMARKS])
    fill_derived_observation(obs)
    return obs


def refill(obs: Observation) -> Observation:
    """Recompute derived midpoints after base landmarks were edited."""
    return fill_derived_observation(obs)


# ===================================================================================================== product scorer
#: Gate off: the switch never withholds - neither on the coverage nor on the reported shares (scoring v2 fix 1 made the
#: gate a withhold / show switch that also needs ``see_measured`` / ``see_constraints`` of what the view shows clearly).
NOGATE = GradeParams(gate_lo=-2.0, gate_hi=-1.0, see_measured=0.0, see_constraints=0.0)


@contextlib.contextmanager
def no_baseline_term():
    """Ablation: inside the block, ``posekiosk.scoring.grade.grade`` runs with its baseline value ``A_0`` forced to 0.

    ``grade()`` evaluates ``_power_mean`` exactly three times when the leg has active elements - first the achieved
    closeness ``A_raw``, then the closeness of the baseline pose itself ``A_0``, then the progress (share of the range;
    runner v2) (posekiosk/scoring/grade.py, "achievement" block) - and never otherwise. The wrapper returns 0 for the second
    call of every three. ``calls`` lets the caller assert the count.
    """
    orig = grade_mod._power_mean
    state = {"n": 0}

    def patched(values: np.ndarray, weights: np.ndarray, power: float) -> float:
        state["n"] += 1
        if state["n"] % 3 == 2:  # A_0 (A_raw, A_0, then the progress mean)
            return 0.0
        return orig(values, weights, power)

    grade_mod._power_mean = patched
    try:
        yield state
    finally:
        grade_mod._power_mean = orig


@dataclass(slots=True)
class PosekioskResult:
    score: float  #: product live score (gate x achievement x compliance; best of goal and overshoot samples)
    achievement: float
    compliance: float
    coverage: float
    gate: float
    can_see: bool
    critical: bool
    heading: float  #: fitted heading of the last frame (rad)
    heading_s: float  #: the runner's smoothed heading (rad)
    facing_ok: bool  #: the runner would NOT show a facing cue
    fit: float
    goal: Grade  #: product grade at the goal sample
    active: np.ndarray
    extra: dict[str, float] = field(default_factory=dict)


class Visitor:
    """One synthetic visitor in front of one camera, scored by one ``ExerciseRunner`` (product)."""

    def __init__(self, compiled: CompiledExercise, scale_runner: BodyScale, camera: CameraModel,
                 params: RunnerParams | None = None) -> None:
        self.compiled = compiled
        self.camera = camera
        self.params = params or RunnerParams(prebuild=False)
        self.runner = ExerciseRunner(compiled, scale_runner, camera, self.params)

    def evaluate(self, leg: LegRef, frames: Sequence[Observation], root: np.ndarray,
                 ablations: bool | Sequence[str] = True) -> PosekioskResult:
        """Feed ``frames`` (static visitor) to the runner's per-frame measurement and return the last frame's grade.

        The runner is reset first (fresh heading state: the first frame sweeps all headings, later frames search a
        window around the fitted heading, exactly as on a live kiosk). The leg is ``leg.plan``; arming, hold credit
        and the leg automaton are temporal logic outside this static measurement.
        """
        r = self.runner
        plan = leg.plan
        cache = r._cache(plan)
        r.reset()
        run = _LegRun(plan=plan, index=leg.index, rep=0, t_start=0.0, timeout=1e9, need=0.0)
        frame = None
        for k, obs in enumerate(frames):
            # (no mirror path: the sides are told apart, or the experiment grades the side it asks for)
            frame = r._measure(obs, np.asarray(root, dtype=np.float32), cache, None, run, k * DT, DT if k else 0.0)
        assert frame is not None
        h = frame.h
        best = frame.best
        g_goal = grade(frame.grid, cache.spec, cache.leg, cache.i_goal, h)
        ex = self.compiled
        facing_ok = _heading_in_range(r._heading_s, float(ex.facing_range[0]), float(ex.facing_range[1]),
                                      math.radians(r.params.facing_tolerance_deg))
        t_fit = int(np.argmax(frame.grid.objective[:, h]))
        res = PosekioskResult(
            score=float(best.score), achievement=float(best.achievement), compliance=float(best.compliance),
            coverage=float(best.coverage), gate=float(best.gate), can_see=bool(best.can_see),
            critical=bool(best.critical_failed), heading=float(frame.grid.headings[h]), heading_s=float(r._heading_s),
            facing_ok=bool(facing_ok), fit=float(frame.grid.fit[t_fit, h]), goal=g_goal, active=g_goal.active.copy(),
        )
        if ablations:
            which = ("nogate", "nobc", "kernel") if ablations is True else tuple(ablations)
            res.extra.update(ablation_grades(frame.grid, cache, h, which))
        return res


def ablation_grades(grid, cache, h: int, which: Sequence[str] = ("nogate", "nobc", "kernel")) -> dict[str, float]:
    """Product ``grade()`` at the goal sample with one switch at a time (see the module docstring)."""
    leg = cache.leg
    out: dict[str, float] = {}
    if "nogate" in which:
        g = grade(grid, cache.spec, replace(leg, params=replace(
            leg.params, gate_lo=NOGATE.gate_lo, gate_hi=NOGATE.gate_hi, see_measured=NOGATE.see_measured,
            see_constraints=NOGATE.see_constraints)), cache.i_goal, h)
        out["nogate"] = float(g.score)
        out["nogate_A"] = float(g.achievement)
    if "nobc" in which:
        with no_baseline_term() as st:
            g = grade(grid, cache.spec, leg, cache.i_goal, h)
            assert st["n"] in (0, 3), st
        out["nobc"] = float(g.score)
        out["nobc_A"] = float(g.achievement)
    if "kernel" in which:
        with no_baseline_term() as st:
            g = grade(grid, cache.spec, replace(leg, params=replace(leg.params, beta=1.0)), cache.i_goal, h)
            assert st["n"] in (0, 3), st
        out["kernel"] = float(g.score)
    return out


# ===================================================================================================== baselines
def _seg_vectors(xy: np.ndarray) -> np.ndarray:
    return xy[SEGMENT_CHILD] - xy[SEGMENT_PARENT]


def cos2d(obs: Observation, ref_xy: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Plain bone-direction similarity in the image (R3 2.4: mean over bones of u_b . u_hat_b), confidence-weighted
    (Move Mirror's weighting) over the canonical segments whose two ends are observed; clipped to [0, 1]."""
    v = _seg_vectors(obs.xy).astype(np.float64)
    r = _seg_vectors(ref_xy).astype(np.float64)
    nv = np.linalg.norm(v, axis=1)
    nr = np.linalg.norm(r, axis=1)
    cp, cc = obs.conf[SEGMENT_PARENT], obs.conf[SEGMENT_CHILD]
    ok = (cp >= MIN_CONF) & (cc >= MIN_CONF) & (nv > 1.0) & (nr > 1.0)
    if mask is not None:
        ok &= mask
    w = np.sqrt(cp * cc) * ok
    if w.sum() <= _TINY:
        return 0.0
    cos = np.sum(v * r, axis=1) / np.maximum(nv * nr, _TINY)
    return float(np.clip((w * cos).sum() / w.sum(), 0.0, 1.0))


def cos3d(lm_perf: np.ndarray, lm_goal: np.ndarray, mask: np.ndarray | None = None) -> float:
    """The same on 3D bone directions in the body frame with perfect (oracle) lifting - an upper bound for any
    lift-then-compare method (no lifting error, no heading error)."""
    v = _seg_vectors(lm_perf).astype(np.float64)
    r = _seg_vectors(lm_goal).astype(np.float64)
    cos = np.sum(v * r, axis=1) / np.maximum(np.linalg.norm(v, axis=1) * np.linalg.norm(r, axis=1), _TINY)
    w = np.ones(NUM_SEGMENTS) if mask is None else mask.astype(np.float64)
    if w.sum() <= _TINY:
        return 0.0
    return float(np.clip((w * cos).sum() / w.sum(), 0.0, 1.0))


def coco_area(ref_xy: np.ndarray) -> float:
    """Tight bounding-box area of the 17 reference keypoints (R3 2.2 / 9: COCO uses the segment area; we have no
    masks, so the tight keypoint box is used, as R3 recommends for this kiosk)."""
    p = ref_xy[COCO_IDX]
    return float(max((p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min()), 1.0))


def oks(obs: Observation, ref_xy: np.ndarray, area: float, kp_mask: np.ndarray | None = None) -> float:
    """COCO object keypoint similarity (pycocotools cocoeval.py): mean over the labelled reference keypoints of
    exp(-d^2 / (2 s^2 k^2)), k = 2 sigma, s^2 = area. Every reference keypoint is labelled; ``kp_mask`` restricts
    the mean to a subset (the 'moving keypoints' variant)."""
    d2 = np.sum((obs.xy[COCO_IDX].astype(np.float64) - ref_xy[COCO_IDX]) ** 2, axis=1)
    e = d2 / ((2.0 * COCO_SIGMAS) ** 2) / (area + np.spacing(1)) / 2.0
    sim = np.exp(-e)
    if kp_mask is not None:
        if not kp_mask.any():
            return float(sim.mean())
        sim = sim[kp_mask]
    return float(sim.mean())


def movemirror(obs: Observation, ref_xy: np.ndarray) -> float:
    """Move Mirror (TensorFlow blog 2018, R3 2.4): 17 keypoints cropped and scaled by their bounding box, flattened to
    a 34-vector, L2-normalised, cosine similarity."""
    def vec(p: np.ndarray) -> np.ndarray:
        p = p[COCO_IDX].astype(np.float64)
        mn = p.min(axis=0)
        size = max(float((p.max(axis=0) - mn).max()), _TINY)
        v = ((p - mn) / size).ravel()
        return v / max(float(np.linalg.norm(v)), _TINY)

    return float(np.clip(np.dot(vec(obs.xy), vec(ref_xy)), 0.0, 1.0))


def kappa(s: float, s0: float) -> float:
    """POSEKIOSK's baseline correction formula (claim C3) applied to any score: (s - s0) / (1 - s0), clipped."""
    if s0 >= 1.0 - 1e-9:
        return 0.0
    return float(np.clip((s - s0) / (1.0 - s0), 0.0, 1.0))


def moving_keypoints(base_lm: np.ndarray, goal_lm: np.ndarray, stature: float, frac: float = 0.03) -> np.ndarray:
    """COCO keypoints whose 3D displacement between baseline and goal is at least ``frac`` of stature (the prior-art
    'major joints' selection by movement amount, ETRI US12629561B2 / KDDI JP7060549B2)."""
    d = np.linalg.norm(goal_lm[COCO_IDX] - base_lm[COCO_IDX], axis=1)
    return d >= frac * stature


def self_check(item: LibraryItem, camera_name: str = "P20_20") -> dict[str, float]:
    """Harness validation, run before every experiment: noise-free observations of the first forward leg must give
    every baseline exactly 1 at the goal (oracle reference), the product ~0 at the baseline and ~1 at the goal, and the
    ablation wrapper must leave ``grade()`` unchanged outside its block."""
    camera = CAMERAS[camera_name]
    rep = compile_report(item.ex, camera)
    compiled = rep.compiled
    leg = next(lg for lg in distinct_legs(compiled, rep) if not lg.returning)
    scale = make_scale(1.70, rng_for(999, 1), 0.0)
    root = np.array([0.0, 0.0, -2.5], dtype=np.float32)
    heading = float(compiled.facing)
    q0 = np.asarray(compiled.poses[leg.plan.start].pose.quat, dtype=np.float32)
    q1 = np.asarray(compiled.poses[leg.plan.goal].pose.quat, dtype=np.float32)
    ref = projected(q1, scale, camera, root, heading)
    vis = Visitor(compiled, scale, camera)
    out = {}
    for name, q in (("rest", q0), ("goal", q1)):
        obs = observation(q, scale, camera, root, heading, 6.0, None)
        res = vis.evaluate(leg, [obs, obs], root)
        out[f"posekiosk_{name}"] = res.score
        out[f"cos2d_{name}"] = cos2d(obs, ref)
        out[f"oks17_{name}"] = oks(obs, ref, coco_area(ref))
        out[f"movemirror_{name}"] = movemirror(obs, ref)
    g1 = grade(*_last_grid(vis, leg, root, scale, camera, heading, q1))
    out["grade_unpatched_after_ablation"] = float(g1.score)
    assert abs(out["cos2d_goal"] - 1.0) < 1e-6 and abs(out["oks17_goal"] - 1.0) < 1e-6, out
    assert abs(out["movemirror_goal"] - 1.0) < 1e-6, out
    assert out["posekiosk_rest"] < 0.02 and out["posekiosk_goal"] > 0.95, out
    assert grade_mod._power_mean.__name__ == "_power_mean", "ablation wrapper leaked"
    return out


def _last_grid(vis: Visitor, leg: LegRef, root, scale, camera, heading, q):
    obs = observation(q, scale, camera, root, heading, 6.0, None)
    r = vis.runner
    cache = r._cache(leg.plan)
    r.reset()
    run = _LegRun(plan=leg.plan, index=leg.index, rep=0, t_start=0.0, timeout=1e9, need=0.0)
    frame = r._measure(obs, np.asarray(root, dtype=np.float32), cache, None, run, 0.0, 0.0)
    with no_baseline_term():
        grade(frame.grid, cache.spec, cache.leg, cache.i_goal, frame.h)
    return frame.grid, cache.spec, cache.leg, cache.i_goal, frame.h


# ===================================================================================================== statistics
def boot_ci(x: np.ndarray, stat: Callable[[np.ndarray], float] = np.mean, n_boot: int = 2000, seed: int = 0,
            alpha: float = 0.05, chunk: int = 250) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap CI of ``stat`` over the rows of ``x`` (1-D or 2-D)."""
    x = np.asarray(x)
    n = x.shape[0]
    if n == 0:
        return (float("nan"),) * 3
    est = float(stat(x))
    rng = np.random.default_rng(seed)
    vals = []
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        if stat is np.mean and x.ndim == 1:
            vals.append(x[idx].mean(axis=1))
        else:
            vals.append(np.array([stat(x[i]) for i in idx]))
        done += b
    v = np.concatenate(vals)
    lo, hi = np.nanpercentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate((pos, neg))
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size, dtype=np.float64)
    # average (1-based) ranks, ties sharing the mean of their ranks
    _, inv, counts = np.unique(allv[order], return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    ranks[order] = (cum - (counts - 1) / 2.0)[inv]
    rp = ranks[: pos.size].sum()
    return float((rp - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def auc_ci(pos: np.ndarray, neg: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUC with a stratified percentile bootstrap CI (positives and negatives resampled separately)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    est = auc(pos, neg)
    if not np.isfinite(est):
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = auc(pos[rng.integers(0, pos.size, pos.size)], neg[rng.integers(0, neg.size, neg.size)])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        r = np.empty(a.size)
        _, inv, counts = np.unique(a[order], return_inverse=True, return_counts=True)
        cum = np.cumsum(counts)
        r[order] = (cum - (counts - 1) / 2.0)[inv]
        return r

    rx, ry = rank(x), rank(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def fmt_ci(t: tuple[float, float, float], digits: int = 3) -> str:
    est, lo, hi = t
    if not np.isfinite(est):
        return "n/a"
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# ===================================================================================================== output
def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def read_csv(path: Path, strings: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Rows written by :func:`write_csv`; columns not named in ``strings`` are parsed as numbers."""
    keep = set(strings)
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row: dict[str, Any] = {}
            for k, v in r.items():
                if k in keep:
                    row[k] = v
                else:
                    try:
                        x = float(v)
                        row[k] = int(x) if x.is_integer() and "." not in v and "e" not in v.lower() else x
                    except ValueError:
                        row[k] = v
            out.append(row)
    return out


def write_json(path: Path, obj: Any) -> None:
    def default(o: Any) -> Any:
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default), encoding="utf-8")


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


