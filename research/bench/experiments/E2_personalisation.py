"""Patent experiment E2 (research/notes/P4_prior_art_round2.md section 4.3): personalisation and calibration.

Question (claim B; examiner's combination Lindera EP4053736B1 + personalisation + camera parameters): does POSEKIOSK's
personalised, calibrated reprojection matcher + grade separate "goal reached" from "not reached" equally well for
children and adults, short and tall visitors, at every camera pitch, distance and heading - and how do a Lindera-style
view-bank matcher, plain 2D joint angles and learned 3D lifting + 3D angles do on the *same* observations?

Run:  python research/bench/experiments/E2_personalisation.py [--quick] [--analyse-only] [--no-wait]

Outputs in research/results/experiments/E2/ (``--quick`` writes to E2/quick/): observations.csv (one row per synthetic
observation, every method's statistic), visitors.csv (enrolment diagnostics), summary_conditions.csv, random_design.csv,
parity.json, thresholds.json, run_record.json (environment, SHA-256 of every posekiosk file and library file used, timings),
tables.md and figures. README.md (the lab record) is written by hand from these.

Methods (all on the same observation)
-------------------------------------
* ``posekiosk_true``  product ExerciseRunner (matcher + grade) with the visitor's true body scale and floor point;
* ``posekiosk_est``   the same with the body scale and floor point the engine learns during the join gesture
                  (PersonLocator + BodyEstimator driven as Tracker._apply drives them);
* ``posekiosk_stat``  the engine's stature with default proportions (BodyEstimator personalisation off);
* ``posekiosk_cue``   posekiosk_est plus a learned relative depth (sigma 6 cm) as BlazePose provides one;
* ``L0``  Lindera: trainer (adult 1.75 m) 3D joints projected on view spheres (r 2-10 m, theta 45-135 deg, phi 0-360,
          pelvis-centred, camera aimed at the pelvis), height-normalised, nearest view per frame by mean per-joint
          Euclidean distance, then the per-joint distances at that view ([0010], [0016], [0020], [0036]-[0043], [0050]);
* ``L1``  Lindera with the view fixed once from the visitor's own start pose (stronger variant);
* ``L2``  Lindera + calibration: the trainer projected through the real camera at the visitor's true floor point,
          heading searched (oracle calibration - the examiner's "Lindera + Huawei [0039]");
* ``L3``  L2 with the visitor's true proportions ("Lindera + Joyfun/KETI personalisation + Huawei" - the obvious
          combination, Euclidean metric);
* ``A0``  plain 2D joint angles against the trainer's angles in a reference photo from a level tripod camera (1.2 m,
          3 m) at the recommended facing; ``A1`` the same with the reference rendered in situ through the kiosk camera;
* ``D3`` / ``D6`` / ``D10`` learned 3D lifting (true 3D + depth noise 3 / 6 / 10 cm per landmark) + 3D joint angles
          against the authored pose's angles; ``D6c`` with 30 % depth compression.

For each baseline family two statistics are recorded (Lindera: mean / max per-joint distance; angles: max / RMS over
the angles the leg moves); the primary one is chosen on the calibration set only (higher mean per-leg AUC goal vs
half-way). Lindera's "height" normalisation is chosen the same way in phase 0 (bounding-box height vs RMS radius).
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402

H.setup_process()

from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.fk import pose_landmarks  # noqa: E402

BASE_SEED = 20261114
REF = dict(stature=1.75, profile="adult", pitch=20.0, cam_h=1.9, distance=2.5, dpsi=0.0)
LEVEL_CAMERA = dict(pitch=0.0, cam_h=1.2)  # tripod camera of the A0 reference photo
LEVEL_DISTANCE = 3.0
D_VARIANTS = {"D3": (0.03, 1.0), "D6": (0.06, 1.0), "D10": (0.10, 1.0), "D6c": (0.06, 0.7)}
CLASSES = (("base", 0.0), ("half", 0.5), ("goal", 1.0))
FAMILIES = {
    "L0": ("L0_mean", "L0_max"), "L1": ("L1_mean", "L1_max"), "L2": ("L2_mean", "L2_max"), "L3": ("L3_mean", "L3_max"),
    "A0": ("A0_max", "A0_rms"), "A1": ("A1_max", "A1_rms"),
    "D3": ("D3_max", "D3_rms"), "D6": ("D6_max", "D6_rms"), "D10": ("D10_max", "D10_rms"), "D6c": ("D6c_max", "D6c_rms"),
}
POSEKIOSK = ("posekiosk_true", "posekiosk_est", "posekiosk_stat", "posekiosk_cue")
POSEKIOSK_VARIANTS = ("cam:pitch+5", "cam:pitch-5", "cam:height+0.1", "cam:focal+5%", "scale:stature+10%",
                  "scale:stature-10%", "scale:segments8%")
LABELS = {
    "posekiosk_true": "POSEKIOSK (true scale)", "posekiosk_est": "POSEKIOSK (engine-estimated scale)",
    "posekiosk_stat": "POSEKIOSK (engine stature, default proportions)", "posekiosk_cue": "POSEKIOSK est. + depth cue 6 cm",
    "posekiosk_true@0.70": "POSEKIOSK true, product threshold 0.70", "posekiosk_est@0.70": "POSEKIOSK est., product threshold 0.70",
    "L0": "Lindera (nearest view per frame)", "L1": "Lindera (view locked on start pose)",
    "L2": "Lindera + calibrated camera", "L3": "Lindera + calibration + own proportions",
    "A0": "2D angles (tripod reference)", "A1": "2D angles (in-situ reference)",
    "D3": "3D lift 3 cm + 3D angles", "D6": "3D lift 6 cm + 3D angles", "D10": "3D lift 10 cm + 3D angles",
    "D6c": "3D lift 6 cm, 30% compressed",
    "cam:pitch+5": "POSEKIOSK true, model pitch +5 deg", "cam:pitch-5": "POSEKIOSK true, model pitch -5 deg",
    "cam:height+0.1": "POSEKIOSK true, model height +0.10 m", "cam:focal+5%": "POSEKIOSK true, model focal +5%",
    "scale:stature+10%": "POSEKIOSK, scale +10%", "scale:stature-10%": "POSEKIOSK, scale -10%",
    "scale:segments8%": "POSEKIOSK, segments +-8% random",
}
MAIN_METHODS = ("posekiosk_true", "posekiosk_est", "posekiosk_stat", "posekiosk_cue", "posekiosk_true@0.70", "posekiosk_est@0.70", "L0", "L1",
                "L2", "L3", "A0", "A1", "D3", "D6", "D10", "D6c")


# ======================================================================================================== conditions
@dataclass
class Condition:
    name: str
    group: str
    stature: float
    profile: str
    pitch: float
    cam_h: float
    distance: float
    dpsi: float  #: degrees from the compiled recommended facing
    seeds: list[int]
    lateral: float = 0.0
    noise: H.NoiseModel = field(default_factory=H.NoiseModel)
    enrol_noise: H.NoiseModel | None = None
    pose_sigma: float = 3.0
    jitter: float = 0.03
    extra: bool = True  #: also posekiosk_stat / posekiosk_cue
    legs: list[str] | None = None  #: subset of leg keys (random design)
    leg_dpsi: dict[str, float] | None = None
    posekiosk_variants: bool = False  #: sensitivity of POSEKIOSK to mis-calibration and mis-scaling

    def seed_for(self, seed: int) -> np.random.SeedSequence:
        return np.random.SeedSequence([BASE_SEED, H.stable_hash(self.name), int(seed)])


def build_conditions(quick: bool) -> list[Condition]:
    n_eval = 2 if quick else 10
    n_cal = 8 if quick else 40
    n_sens = 1 if quick else 5
    statures = [1.10, 1.25, 1.40, 1.55, 1.70, 1.85, 1.95] if not quick else [1.10, 1.40, 1.85]
    conds: list[Condition] = []
    ev = list(range(100, 100 + n_eval))
    conds.append(Condition("calib", "calib", seeds=list(range(n_cal)), **REF))
    conds.append(Condition("ref", "ref", seeds=ev, **REF))
    for prof in ("adult", "child"):
        for st in statures:
            c = dict(REF, stature=st, profile=prof)
            conds.append(Condition(f"body:{prof}:{st:.2f}", "body", seeds=ev, **c))
    bodies = [("adult", 1.75), ("child", 1.25)]
    for prof, st in bodies:
        for p in ([0.0, 10.0, 28.0] if not quick else [0.0, 28.0]):
            conds.append(Condition(f"pitch:{prof}:{st:.2f}:{p:g}", "pitch", seeds=ev, extra=False,
                                   **dict(REF, stature=st, profile=prof, pitch=p)))
        for d in ([1.5, 2.0, 3.0] if not quick else [1.5, 3.0]):
            conds.append(Condition(f"dist:{prof}:{st:.2f}:{d:g}", "distance", seeds=ev, extra=False,
                                   **dict(REF, stature=st, profile=prof, distance=d)))
        for a in ([-60.0, -30.0, 30.0, 60.0] if not quick else [-60.0, 60.0]):
            conds.append(Condition(f"head:{prof}:{st:.2f}:{a:+g}", "heading", seeds=ev, extra=False,
                                   **dict(REF, stature=st, profile=prof, dpsi=a)))
    # sensitivity of the assumptions that matter (two bodies, fewer seeds)
    sens = {
        "noise_lo": dict(noise=H.NoiseModel(sigma_rel=0.0035)),
        "noise_hi": dict(noise=H.NoiseModel(sigma_rel=0.014)),
        "t3": dict(noise=H.NoiseModel(kind="t3")),
        "outlier": dict(noise=H.NoiseModel(kind="outlier")),
        "sigma_under": dict(noise=H.NoiseModel(report=0.5)),
        "pose0": dict(pose_sigma=0.0),
        "pose6": dict(pose_sigma=6.0),
        "jitter0": dict(jitter=0.0),
        "enrol_alljitter": dict(enrol_noise=H.NoiseModel(static_share=0.0)),
        "enrol_allstatic": dict(enrol_noise=H.NoiseModel(static_share=1.0)),
    }
    ss = list(range(500, 500 + n_sens))
    for key, kw in sens.items():
        for prof, st in bodies:
            conds.append(Condition(f"sens:{key}:{prof}:{st:.2f}", "sens", seeds=ss, extra=False,
                                   **dict(REF, stature=st, profile=prof), **kw))
    for st in (1.15, 1.25):
        conds.append(Condition(f"sens:child5:child5:{st:.2f}", "sens", seeds=ss, extra=False,
                               **dict(REF, stature=st, profile="child5")))
    for prof, st in bodies:
        conds.append(Condition(f"sens:posekiosk_variants:{prof}:{st:.2f}", "sens_posekiosk", seeds=ss, extra=False,
                               posekiosk_variants=True, **dict(REF, stature=st, profile=prof)))
    return conds


def random_conditions(quick: bool, leg_keys: list[str]) -> list[Condition]:
    """Random design over the whole space (realistic population: child proportions 1.10-1.60 m, adult 1.40-1.95 m)."""
    n = 6 if quick else 50
    rng = np.random.default_rng([BASE_SEED, 7])
    out = []
    for i in range(n):
        prof = "child" if rng.random() < 0.5 else "adult"
        st = float(rng.uniform(1.10, 1.60) if prof == "child" else rng.uniform(1.40, 1.95))
        legs = [str(x) for x in rng.choice(leg_keys, size=min(8, len(leg_keys)), replace=False)]
        out.append(Condition(
            f"rand:{i:03d}", "random", stature=round(st, 3), profile=prof, pitch=round(float(rng.uniform(0.0, 28.0)), 2),
            cam_h=round(float(rng.uniform(1.8, 2.2)), 3), distance=round(float(rng.uniform(1.5, 3.0)), 3), dpsi=0.0,
            seeds=[1000 + i], lateral=round(float(rng.uniform(-0.4, 0.4)), 3), legs=legs, extra=False,
            leg_dpsi={k: round(float(rng.uniform(-60.0, 60.0)), 1) for k in legs}))
    return out


# ========================================================================================================= contexts
class LegContexts:
    """Per-leg data that do not depend on the visitor: trainer poses, view banks, reference angles."""

    def __init__(self, cache: H.CompileCache, lin_mode: str) -> None:
        self.cache = cache
        self.lin_mode = lin_mode
        self.trainer = BodyScale.default(H.TRAINER_STATURE)
        self.level = H.kiosk_camera(LEVEL_CAMERA["pitch"], LEVEL_CAMERA["cam_h"])
        self._banks: dict[str, tuple] = {}
        self._cam: dict[tuple, dict] = {}

    def banks(self, leg: H.Leg, comp) -> tuple:
        if leg.key not in self._banks:
            q0 = comp.poses[leg.start].pose.quat
            q1 = comp.poses[leg.goal].pose.quat
            lm0, _ = pose_landmarks(q0, self.trainer)
            lm1, _ = pose_landmarks(q1, self.trainer)
            u0, _ = pose_landmarks(q0)
            u1, _ = pose_landmarks(q1)
            up = np.array([0.0, 1.0, 0.0])
            d0, d1 = H.angles_3d(u0, up), H.angles_3d(u1, up)
            rel3 = np.abs(d1 - d0) >= 10.0
            if not rel3.any():
                rel3[:] = True
            self._banks[leg.key] = (H.ViewBank(lm0, self.lin_mode), H.ViewBank(lm1, self.lin_mode), lm1, d1, rel3)
        return self._banks[leg.key]

    def camera_refs(self, leg: H.Leg, comp, cam) -> dict:
        key = (leg.key, H.CompileCache.key(cam))
        if key not in self._cam:
            q0 = comp.poses[leg.start].pose.quat
            q1 = comp.poses[leg.goal].pose.quat
            psi = float(comp.facing)
            refs = {}
            for tag, camera, dist in (("A0", self.level, LEVEL_DISTANCE), ("A1", cam, REF["distance"])):
                root = np.array([0.0, 0.0, -dist], dtype=np.float32)
                a = []
                for q in (q0, q1):
                    lm, _ = pose_landmarks(q, self.trainer)
                    uv, _ = camera.project(lm @ H.rot_y(psi).T + root)
                    a.append(H.angles_2d(uv))
                rel = np.abs(H.angle_diff(a[1], a[0], H.SIGNED_2D)) >= 10.0
                if not rel.any():
                    rel[:] = True
                refs[tag] = (a[1], rel)
            refs["up"] = H.camera_up(cam)
            self._cam[key] = refs
        return self._cam[key]


# ============================================================================================================ trials
def miscalibrated(cam, kind: str):
    """Camera models with a stated calibration error (POSEKIOSK sensitivity)."""
    if kind == "pitch+5":
        return H.kiosk_camera(math.degrees(cam.pitch) + 5.0, cam.height_m)
    if kind == "pitch-5":
        return H.kiosk_camera(math.degrees(cam.pitch) - 5.0, cam.height_m)
    if kind == "height+0.1":
        return H.kiosk_camera(math.degrees(cam.pitch), cam.height_m + 0.1)
    if kind == "focal+5%":
        return replace(cam, f=cam.f * 1.05)
    raise ValueError(kind)


def misscaled(scale: BodyScale, kind: str, rng: np.random.Generator) -> BodyScale:
    if kind == "stature+10%":
        return BodyScale(scale.stature_m * 1.1, scale.joint_scale * 1.1, scale.landmark_scale * 1.1)
    if kind == "stature-10%":
        return BodyScale(scale.stature_m * 0.9, scale.joint_scale * 0.9, scale.landmark_scale * 0.9)
    if kind == "segments8%":
        k = np.exp(rng.normal(0.0, 0.08, size=scale.joint_scale.shape)).astype(np.float32)
        return BodyScale(scale.stature_m, scale.joint_scale * k, scale.landmark_scale.copy())
    raise ValueError(kind)


def posekiosk_fields(prefix: str, st) -> dict:
    return {prefix: float(st.score), f"{prefix}_cov": float(st.coverage), f"{prefix}_see": int(bool(st.can_see)),
            f"{prefix}_ach": float(st.achievement)}


def run_condition(cond: Condition, cache: H.CompileCache, ctx: LegContexts, all_legs: dict[str, H.Leg],
                  rows: list[dict], visitors: list[dict]) -> None:
    cam = H.kiosk_camera(cond.pitch, cond.cam_h)
    leg_keys = cond.legs if cond.legs is not None else list(all_legs)
    mis_cams = {v: miscalibrated(cam, v[4:]) for v in POSEKIOSK_VARIANTS if v.startswith("cam:")} if cond.posekiosk_variants else {}
    for seed in cond.seeds:
        ss = cond.seed_for(seed)
        rng_body, rng_enrol, rng_obs, rng_z, rng_misc = (np.random.default_rng(s) for s in ss.spawn(5))
        scale_true = H.make_scale(cond.stature, cond.profile, cond.jitter, rng_body)
        root = np.array([cond.lateral, 0.0, -cond.distance], dtype=np.float32)
        t0 = time.perf_counter()
        en = H.enrol(scale_true, cam, root, rng_enrol, cond.enrol_noise or cond.noise)
        t_enrol = time.perf_counter() - t0
        scale_est = en.scale if en.valid else BodyScale.default(1.70)
        root_est = en.root_w if en.valid else root
        scale_stat = BodyScale.default(en.stature_m if (en.valid and math.isfinite(en.stature_m)) else 1.70)
        tl = H.segment_lengths(scale_true)
        el = H.segment_lengths(scale_est)
        vrec = {"cond": cond.name, "group": cond.group, "seed": seed, "profile": cond.profile, "stature": cond.stature,
                "pitch": cond.pitch, "cam_h": cond.cam_h, "distance": cond.distance, "valid": int(en.valid),
                "stature_est": en.stature_m, "stature_err_m": en.stature_m - cond.stature,
                "root_err_m": float(np.linalg.norm(root_est - root)), "evidence": en.evidence, "enrol_s": t_enrol}
        for n in ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "trunk", "shoulder_line", "pelvis_line", "neck",
                  "ear_line", "face"):
            i = H.SEGMENT_NAMES.index(n)
            vrec[f"ratio_{n}"] = float(el[i] / tl[i])
        visitors.append(vrec)
        scale_mis = {v: misscaled(scale_true, v[6:], rng_misc) for v in POSEKIOSK_VARIANTS if v.startswith("scale:")} \
            if cond.posekiosk_variants else {}

        for key in leg_keys:
            leg = all_legs[key]
            comp = cache.compiled(cam, leg.exercise)
            one = H.one_leg(comp, leg)
            q0 = comp.poses[leg.start].pose.quat
            q1 = comp.poses[leg.goal].pose.quat
            dpsi = cond.leg_dpsi[key] if cond.leg_dpsi else cond.dpsi
            psi = float(comp.facing) + math.radians(dpsi)
            bank0, bank1, lm_trainer_goal, d_ref, rel3 = ctx.banks(leg, comp)
            refs = ctx.camera_refs(leg, comp, cam)
            scorers = {"posekiosk_true": (H.PosekioskScorer(one, scale_true, cam), root),
                       "posekiosk_est": (H.PosekioskScorer(one, scale_est, cam), root_est)}
            if cond.extra:
                scorers["posekiosk_stat"] = (H.PosekioskScorer(one, scale_stat, cam), root_est)
            for v, mc in mis_cams.items():
                # the product compiles and scores with the camera it believes in
                scorers[v] = (H.PosekioskScorer(H.one_leg(cache.compiled(mc, leg.exercise), leg), scale_true, mc), root)
            for v, sc in scale_mis.items():
                scorers[v] = (H.PosekioskScorer(one, sc, cam), root)
            # Lindera view lock (L1): one frame of the visitor in the leg's start pose
            cal_obs, _ = H.observe(H.perturb_pose(q0, cond.pose_sigma, rng_obs), scale_true, cam, root, psi, rng_obs,
                                   cond.noise)
            v_lock, _, _ = bank0.nearest(H.lin_user(cal_obs, ctx.lin_mode))
            lm_visitor_goal, _ = pose_landmarks(q1, scale_true)
            for cls, u in CLASSES:
                q = H.perturb_pose(H.partial_pose(q0, q1, u), cond.pose_sigma, rng_obs)
                obs, truth = H.observe(q, scale_true, cam, root, psi, rng_obs, cond.noise)
                rec = {"cond": cond.name, "group": cond.group, "seed": seed, "leg": key, "exercise": leg.exercise,
                       "cls": cls, "u": u, "profile": cond.profile, "stature": cond.stature, "pitch": cond.pitch,
                       "cam_h": cond.cam_h, "distance": cond.distance, "lateral": cond.lateral, "dpsi": dpsi,
                       "facing": math.degrees(float(comp.facing))}
                for name, (sc, r) in scorers.items():
                    st = sc.score(obs, r)
                    rec.update(posekiosk_fields(name, st))
                    if name == "posekiosk_true":
                        rec["posekiosk_true_herr"] = math.degrees(math.atan2(math.sin(st.heading - psi), math.cos(st.heading - psi)))
                zs = {tag: H.with_depth_cue(obs, truth, H.DepthModel(sz, cz), rng_z) for tag, (sz, cz) in D_VARIANTS.items()}
                if cond.extra:
                    rec.update(posekiosk_fields("posekiosk_cue", scorers["posekiosk_est"][0].score(zs["D6"], root_est)))
                # Lindera family
                y = H.lin_user(obs, ctx.lin_mode)
                _, rec["L0_mean"], rec["L0_max"] = bank1.nearest(y)
                rec["L1_mean"], rec["L1_max"] = bank1.at(v_lock, y)
                rec["L2_mean"], rec["L2_max"], _ = H.lin_calibrated(lm_trainer_goal, cam, root, y, ctx.lin_mode)
                rec["L3_mean"], rec["L3_max"], _ = H.lin_calibrated(lm_visitor_goal, cam, root, y, ctx.lin_mode)
                # 2D angles
                a = H.angles_2d(obs.xy)
                for tag in ("A0", "A1"):
                    ref, rel = refs[tag]
                    d = np.abs(H.angle_diff(a, ref, H.SIGNED_2D))[rel]
                    rec[f"{tag}_max"], rec[f"{tag}_rms"] = float(d.max()), float(np.sqrt(np.mean(d * d)))
                # learned lifting + 3D angles
                for tag, zobs in zs.items():
                    pts = H.lifted_points(obs.xy, zobs.z_rel, truth["hip_depth"], cam)
                    d = np.abs(H.angles_3d(pts, refs["up"]) - d_ref)[rel3]
                    rec[f"{tag}_max"], rec[f"{tag}_rms"] = float(d.max()), float(np.sqrt(np.mean(d * d)))
                rows.append(rec)


def choose_lindera_mode(cache: H.CompileCache, all_legs: dict[str, H.Leg], quick: bool) -> tuple[str, dict]:
    """Phase 0 (reference condition, its own seeds): which reading of the patent's "height" normalisation is better
    for Lindera (higher mean per-leg AUC goal vs half-way)."""
    cam = H.kiosk_camera(REF["pitch"], REF["cam_h"])
    root = np.array([0.0, 0.0, -REF["distance"]], dtype=np.float32)
    trainer = BodyScale.default(H.TRAINER_STATURE)
    n = 3 if quick else 10
    scores: dict[str, dict[str, dict[str, list]]] = {m: {} for m in ("height", "rms")}
    for key, leg in all_legs.items():
        comp = cache.compiled(cam, leg.exercise)
        q0, q1 = comp.poses[leg.start].pose.quat, comp.poses[leg.goal].pose.quat
        lm1, _ = pose_landmarks(q1, trainer)
        banks = {m: H.ViewBank(lm1, m) for m in scores}
        for s in range(n):
            rng = np.random.default_rng([BASE_SEED, 99, s, H.stable_hash(key)])
            scale = H.make_scale(REF["stature"], "adult", 0.03, rng)
            obs_by = {}
            for cls, u in CLASSES[1:]:
                q = H.perturb_pose(H.partial_pose(q0, q1, u), 3.0, rng)
                obs_by[cls], _ = H.observe(q, scale, cam, root, float(comp.facing), rng, H.NoiseModel())
            for m, bank in banks.items():
                for cls, obs in obs_by.items():
                    _, dm, _ = bank.nearest(H.lin_user(obs, m))
                    scores[m].setdefault(key, {}).setdefault(cls, []).append(dm)
    res = {}
    for m, per_leg in scores.items():
        aucs = [H.auc(-np.array(v["goal"]), -np.array(v["half"])) for v in per_leg.values()]
        res[m] = float(np.nanmean(aucs))
    return max(res, key=res.get), res


# ========================================================================================================== analysis
def column(rows: list[dict], col: str) -> np.ndarray:
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        v = r.get(col)
        if v not in (None, ""):
            out[i] = float(v)
    return out


def goal_likeness(rows: list[dict], col: str) -> np.ndarray:
    v = column(rows, col)
    return v if (col.startswith("posekiosk") or ":" in col) else -v


def choose_statistics(rows: list[dict]) -> dict:
    """Primary statistic per baseline family, from the calibration set only (higher mean per-leg AUC goal vs half)."""
    cal = [r for r in rows if r["cond"] == "calib"]
    legs = np.array([r["leg"] for r in cal])
    cls = np.array([r["cls"] for r in cal])
    choice, detail = {}, {}
    for fam, stats in FAMILIES.items():
        best, best_auc = None, -1.0
        for s in stats:
            g = goal_likeness(cal, s)
            a = mean_leg_auc(g, legs, cls == "goal", cls == "half")
            detail[s] = a
            if a > best_auc:
                best, best_auc = s, a
        choice[fam] = best
    return {"choice": choice, "calibration_auc_goal_vs_half": detail}


def method_columns(choice: dict) -> dict[str, str]:
    cols = {m: m for m in POSEKIOSK}
    cols.update({"posekiosk_true@0.70": "posekiosk_true", "posekiosk_est@0.70": "posekiosk_est"})
    cols.update(choice)
    cols.update({v: v for v in POSEKIOSK_VARIANTS})
    return cols


def thresholds(rows: list[dict], cols: dict[str, str], far: float = 0.05) -> dict:
    """Per-leg pass thresholds on the calibration set: op A = FAR on the start pose, op B = FAR on half-way poses.

    Also the per-leg anchors (median goal-likeness of calibration goals and start poses) for a common 0-1 scale.
    POSEKIOSK's mis-calibration / mis-scaling variants use POSEKIOSK-true's thresholds (the product keeps its pass rule);
    "@0.70" is the product's own in-pose threshold (theta_in) for both operating points."""
    cal = [r for r in rows if r["cond"] == "calib"]
    legs = np.array([r["leg"] for r in cal])
    cls = np.array([r["cls"] for r in cal])
    out: dict[str, dict] = {}
    for m, c in cols.items():
        if m in POSEKIOSK_VARIANTS or "@" in m:
            continue
        g = goal_likeness(cal, c)
        if not np.isfinite(g).any():
            continue
        out[m] = {}
        for lg in np.unique(legs):
            sel = legs == lg
            gb, gh, gg = g[sel & (cls == "base")], g[sel & (cls == "half")], g[sel & (cls == "goal")]
            out[m][str(lg)] = {"A": float(np.quantile(gb, 1.0 - far)), "B": float(np.quantile(gh, 1.0 - far)),
                               "goal_med": float(np.median(gg)), "base_med": float(np.median(gb))}
    for v in POSEKIOSK_VARIANTS:
        out[v] = out["posekiosk_true"]
    out["posekiosk_true@0.70"] = {lg: dict(t, A=0.70, B=0.70) for lg, t in out["posekiosk_true"].items()}
    out["posekiosk_est@0.70"] = {lg: dict(t, A=0.70, B=0.70) for lg, t in out["posekiosk_est"].items()}
    return out


def per_row_arrays(rows: list[dict], cols: dict[str, str], thr: dict) -> dict[str, dict[str, np.ndarray]]:
    """For every method: goal-likeness, accept flags at op A and op B (NaN where not evaluated), anchored 0-1 scale."""
    legs = [r["leg"] for r in rows]
    res = {}
    for m, t in thr.items():
        g = goal_likeness(rows, cols[m])
        if not np.isfinite(g).any():
            continue
        ta = np.array([t[lg]["A"] for lg in legs])
        tb = np.array([t[lg]["B"] for lg in legs])
        gm = np.array([t[lg]["goal_med"] for lg in legs])
        bm = np.array([t[lg]["base_med"] for lg in legs])
        fin = np.isfinite(g)
        res[m] = {"g": g, "accA": np.where(fin, (g > ta).astype(float), np.nan),
                  "accB": np.where(fin, (g > tb).astype(float), np.nan),
                  "scaled": (g - bm) / np.where(np.abs(gm - bm) > 1e-9, gm - bm, np.nan)}
    return res


def mean_leg_auc(g: np.ndarray, legs: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    vals = [H.auc(g[(legs == lg) & pos], g[(legs == lg) & neg]) for lg in np.unique(legs)]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.mean(vals)) if vals else math.nan


def leg_auc_ci(g, legs, pos, neg, rng, n_boot) -> tuple[float, float, float]:
    """Mean per-leg AUC with a bootstrap CI (positives and negatives resampled within each leg, vectorised through
    multinomial weights on the pairwise comparison matrix)."""
    point, boot, n_ok = [], np.zeros(n_boot), 0
    for lg in np.unique(legs):
        p = g[(legs == lg) & pos]
        n = g[(legs == lg) & neg]
        p, n = p[np.isfinite(p)], n[np.isfinite(n)]
        if not (p.size and n.size):
            continue
        c = (p[:, None] > n[None, :]) + 0.5 * (p[:, None] == n[None, :])
        point.append(float(c.mean()))
        wp = rng.multinomial(p.size, np.full(p.size, 1.0 / p.size), size=n_boot)
        wn = rng.multinomial(n.size, np.full(n.size, 1.0 / n.size), size=n_boot)
        boot += np.einsum("bi,ij,bj->b", wp, c, wn) / (p.size * n.size)
        n_ok += 1
    if not n_ok:
        return (math.nan, math.nan, math.nan)
    boot /= n_ok
    return float(np.mean(point)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarise_subset(idx: np.ndarray, rows: list[dict], arrays: dict, n_boot: int, rng, meta: dict) -> list[dict]:
    legs = np.array([rows[i]["leg"] for i in idx])
    cls = np.array([rows[i]["cls"] for i in idx])
    goal, base, half = cls == "goal", cls == "base", cls == "half"
    out = []
    for m, a in arrays.items():
        g = a["g"][idx]
        if not np.isfinite(g).any():
            continue
        rec = dict(meta, method=m, n_goal=int((goal & np.isfinite(g)).sum()))
        for tag, vals, mask in (("FA_A", a["accA"][idx], base), ("FR_A", 1.0 - a["accA"][idx], goal),
                                ("FA_half_B", a["accB"][idx], half), ("FR_B", 1.0 - a["accB"][idx], goal),
                                ("FA_base_B", a["accB"][idx], base)):
            rec[tag], rec[tag + "_lo"], rec[tag + "_hi"] = H.strat_boot_mean(vals[mask], legs[mask], n_boot, rng)
        nb = max(200, n_boot // 5)
        rec["AUC_gb"], rec["AUC_gb_lo"], rec["AUC_gb_hi"] = leg_auc_ci(g, legs, goal, base, rng, nb)
        rec["AUC_gh"], rec["AUC_gh_lo"], rec["AUC_gh_hi"] = leg_auc_ci(g, legs, goal, half, rng, nb)
        sc = a["scaled"][idx]  # medians: the per-leg anchoring explodes where a method barely separates goal and start
        rec["scaled_goal"] = float(np.nanmedian(sc[goal]))
        rec["scaled_half"] = float(np.nanmedian(sc[half]))
        rec["scaled_base"] = float(np.nanmedian(sc[base]))
        if m in POSEKIOSK or m in POSEKIOSK_VARIANTS:
            see = column([rows[i] for i in idx], f"{m}_see")
            rec["withheld_goal"] = float(np.nanmean(1.0 - see[goal]))
            rec["withheld_base"] = float(np.nanmean(1.0 - see[base]))
            rec["raw_goal_mean"] = float(np.nanmean(g[goal]))
            rec["raw_half_mean"] = float(np.nanmean(g[half]))
            rec["raw_base_mean"] = float(np.nanmean(g[base]))
        out.append(rec)
    return out


def summarise(rows: list[dict], arrays: dict, n_boot: int) -> list[dict]:
    rng = np.random.default_rng([BASE_SEED, 3])
    by_cond: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r["group"] in ("calib", "random"):
            continue
        by_cond.setdefault(r["cond"], []).append(i)
    out = []
    for c, ix in by_cond.items():
        r0 = rows[ix[0]]
        meta = {k: r0[k] for k in ("cond", "group", "profile", "stature", "pitch", "cam_h", "distance", "dpsi")}
        out += summarise_subset(np.array(ix), rows, arrays, n_boot, rng, meta)
    return out


def random_design(rows: list[dict], arrays: dict, n_boot: int) -> list[dict]:
    """Pooled random-design results, binned by one factor at a time."""
    rng = np.random.default_rng([BASE_SEED, 5])
    ix = np.array([i for i, r in enumerate(rows) if r["group"] == "random"])
    if ix.size == 0:
        return []
    st = np.array([float(rows[i]["stature"]) for i in ix])
    prof = np.array([rows[i]["profile"] for i in ix])
    pitch = np.array([float(rows[i]["pitch"]) for i in ix])
    dist = np.array([float(rows[i]["distance"]) for i in ix])
    dpsi = np.abs(np.array([float(rows[i]["dpsi"]) for i in ix]))
    bins = {"all": np.ones(ix.size, bool)}
    for p in ("child", "adult"):
        for lo, hi in ((1.10, 1.30), (1.30, 1.50), (1.50, 1.70), (1.70, 1.96)):
            m = (prof == p) & (st >= lo) & (st < hi)
            if m.sum() >= 30:
                bins[f"{p} {lo:.2f}-{min(hi, 1.95):.2f} m"] = m
    for lo, hi in ((0, 7), (7, 14), (14, 21), (21, 28.01)):
        bins[f"pitch {lo}-{min(hi, 28):g} deg"] = (pitch >= lo) & (pitch < hi)
    for lo, hi in ((1.5, 2.0), (2.0, 2.5), (2.5, 3.01)):
        bins[f"distance {lo}-{min(hi, 3.0):g} m"] = (dist >= lo) & (dist < hi)
    for lo, hi in ((0, 20), (20, 40), (40, 60.01)):
        bins[f"|heading offset| {lo}-{min(hi, 60):g} deg"] = (dpsi >= lo) & (dpsi < hi)
    out = []
    for name, m in bins.items():
        if m.sum() < 30:
            continue
        out += summarise_subset(ix[m], rows, arrays, n_boot, rng, {"bin": name, "n_obs": int(m.sum())})
    return out


def parity(rows: list[dict], arrays: dict, n_boot: int) -> list[dict]:
    """Child minus adult in the body sweep (same statures for both profiles), and the spread across bodies."""
    rng = np.random.default_rng([BASE_SEED, 4])
    body = np.array([r["group"] == "body" for r in rows])
    prof = np.array([r["profile"] for r in rows])
    stat = np.array([float(r["stature"]) for r in rows])
    cls = np.array([r["cls"] for r in rows])
    legs = np.array([r["leg"] for r in rows])
    goal = cls == "goal"
    out = []
    for m, a in arrays.items():
        fr = 1.0 - a["accB"]
        sel_c = body & goal & (prof == "child") & np.isfinite(fr)
        sel_a = body & goal & (prof == "adult") & np.isfinite(fr)
        if not (sel_c.any() and sel_a.any()):
            continue
        frc, fra = float(fr[sel_c].mean()), float(fr[sel_a].mean())
        strata_c = np.array([f"{s}|{l}" for s, l in zip(stat[sel_c], legs[sel_c])])
        strata_a = np.array([f"{s}|{l}" for s, l in zip(stat[sel_a], legs[sel_a])])
        _, clo, chi = H.strat_boot_mean(fr[sel_c], strata_c, n_boot, np.random.default_rng([BASE_SEED, 41]))
        # bootstrap of the gap: independent stratified resamples of both groups
        bc = _boot_means(fr[sel_c], strata_c, n_boot, rng)
        ba = _boot_means(fr[sel_a], strata_a, n_boot, rng)
        gap = bc - ba
        rec = {"method": m, "FR_B_child": frc, "FR_B_adult": fra, "FR_B_gap": frc - fra,
               "FR_B_gap_lo": float(np.percentile(gap, 2.5)), "FR_B_gap_hi": float(np.percentile(gap, 97.5)),
               "cohen_h": H.cohen_h(frc, fra),
               "scaled_goal_child": float(np.nanmedian(a["scaled"][sel_c])),
               "scaled_goal_adult": float(np.nanmedian(a["scaled"][sel_a])),
               "cliffs_delta_goal": H.cliffs_delta(a["g"][sel_c], a["g"][sel_a])}
        bands = {}
        for p in ("adult", "child"):
            for s in np.unique(stat[body & (prof == p)]):
                sel = body & goal & (prof == p) & (stat == s) & np.isfinite(fr)
                bands[f"{p}:{s:.2f}"] = float(fr[sel].mean())
        rec["FR_B_by_body"] = bands
        rec["FR_B_spread"] = float(max(bands.values()) - min(bands.values()))
        # stature effect within the adult profile and within the child profile: smallest minus largest stature
        for p in ("adult", "child"):
            ss = sorted(s for s in np.unique(stat[body & (prof == p)]))
            if len(ss) >= 2:
                rec[f"FR_B_small_minus_tall_{p}"] = bands[f"{p}:{ss[0]:.2f}"] - bands[f"{p}:{ss[-1]:.2f}"]
        out.append(rec)
    return out


def _boot_means(values: np.ndarray, strata: np.ndarray, n_boot: int, rng) -> np.ndarray:
    total = np.zeros(n_boot)
    for s in np.unique(strata):
        v = values[strata == s]
        total += v[rng.integers(0, v.size, size=(n_boot, v.size))].sum(axis=1)
    return total / values.size


PER_LEG_METHODS = ("posekiosk_true", "posekiosk_est", "L0", "L3", "A1", "D3", "D6")


def per_leg(rows: list[dict], arrays: dict) -> list[dict]:
    """Body sweep, per leg: goal false-reject rate (op B) for child and adult proportions, for a few methods."""
    grp = np.array([r["group"] for r in rows])
    prof = np.array([r["profile"] for r in rows])
    cls = np.array([r["cls"] for r in rows])
    legs = np.array([r["leg"] for r in rows])
    sel = (grp == "body") & (cls == "goal")
    out = []
    for lg in sorted(np.unique(legs[sel])):
        rec = {"leg": str(lg)}
        for m in PER_LEG_METHODS:
            if m not in arrays:
                continue
            fr = 1.0 - arrays[m]["accB"]
            for p in ("child", "adult"):
                s = sel & (legs == lg) & (prof == p)
                rec[f"{m}|{p}"] = float(np.nanmean(fr[s]))
        out.append(rec)
    return out


def visitor_summary(visitors: list[dict]) -> list[dict]:
    out = []
    groups: dict[str, list[dict]] = {}
    for v in visitors:
        if v["group"] in ("calib", "ref", "body"):
            groups.setdefault(v["profile"], []).append(v)
    for prof, vs in groups.items():
        rec = {"profile": prof, "n": len(vs)}
        for k in ("stature_err_m", "root_err_m", "ratio_l_upper_arm", "ratio_l_forearm", "ratio_l_thigh", "ratio_l_shin",
                  "ratio_trunk", "ratio_shoulder_line", "ratio_pelvis_line", "ratio_neck", "ratio_ear_line", "ratio_face"):
            vals = np.array([float(v[k]) for v in vs])
            rec[k + "_mean"] = float(np.nanmean(vals))
            rec[k + "_sd"] = float(np.nanstd(vals))
        out.append(rec)
    return out


# ========================================================================================================== figures
COLORS = {"adult": "#2a78d6", "child": "#eb6834"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _is_ref_level(s: dict) -> bool:
    return (abs(float(s["pitch"]) - REF["pitch"]) < 1e-6 and abs(float(s["distance"]) - REF["distance"]) < 1e-6
            and abs(float(s["dpsi"])) < 1e-6 and abs(float(s["cam_h"]) - REF["cam_h"]) < 1e-6)


def figures(summary: list[dict], out_dir: Path, methods: list[str]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    made = []
    n = len(methods)
    ncol = 4
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    ymax = max(0.25, min(1.0, 1.15 * max((s["FR_B_hi"] for s in summary if s["group"] == "body" and s["method"] in methods),
                                         default=0.5)))
    for ax, m in zip(axes.flat, methods):
        _style(ax)
        ends = {}
        for prof in ("adult", "child"):
            pts = sorted((float(s["stature"]), s["FR_B"], s["FR_B_lo"], s["FR_B_hi"]) for s in summary
                         if s["group"] == "body" and s["method"] == m and s["profile"] == prof)
            if not pts:
                continue
            x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
            lo = np.array([p[2] for p in pts]); hi = np.array([p[3] for p in pts])
            ax.fill_between(x, lo, hi, color=COLORS[prof], alpha=0.15, linewidth=0)
            ax.plot(x, y, color=COLORS[prof], linewidth=2, marker="o", markersize=4, label=prof)
            ends[prof] = (x[-1], y[-1])
        if len(ends) == 2:  # direct labels at the line ends, pushed apart when the lines end close together
            (xa, ya), (xc, yc) = ends["adult"], ends["child"]
            gap = 0.06 * ymax
            if abs(ya - yc) < gap:
                mid = 0.5 * (ya + yc)
                ya, yc = (mid - gap / 2, mid + gap / 2) if ends["child"][1] >= ends["adult"][1] else (mid + gap / 2, mid - gap / 2)
            ax.annotate("adult", (xa, ya), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
            ax.annotate("child", (xc, yc), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
        ax.set_title(LABELS[m], fontsize=8.5, color=INK, loc="left")
        ax.set_ylim(-0.01, ymax)
        ax.set_xlim(1.05, 2.08)
        ax.set_xlabel("stature (m)", fontsize=8, color=INK2)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    for r in range(nrow):
        axes[r, 0].set_ylabel("goal rejected (op B)", fontsize=8, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("E2 - correct goal performances rejected, by stature and proportions (threshold: 5% false accept of "
                 "half-way poses at the adult 1.75 m reference; bands = 95% bootstrap CI)", fontsize=9, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = out_dir / "fig1_fr_vs_stature.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    sweeps = [("pitch", "pitch", "camera pitch (deg)"), ("distance", "distance", "distance (m)"),
              ("heading", "dpsi", "heading offset from the recommended facing (deg)")]
    show = [m for m in ("posekiosk_true", "posekiosk_est", "L0", "L1", "L3", "A1", "D3", "D6") if m in methods]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for row, (prof, st) in enumerate((("adult", 1.75), ("child", 1.25))):
        for col, (grp, key, xlabel) in enumerate(sweeps):
            ax = axes[row, col]
            _style(ax)
            for k, m in enumerate(show):
                pts = sorted({(float(s[key]), s["AUC_gh"]) for s in summary
                              if s["method"] == m and s["profile"] == prof and abs(float(s["stature"]) - st) < 1e-6
                              and (s["group"] == grp or (s["group"] in ("ref", "body") and _is_ref_level(s)))})
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[k % 8], linewidth=1.6, marker="o",
                            markersize=3.5, label=LABELS[m])
            ax.set_title(f"{prof} {st:.2f} m", fontsize=9, color=INK, loc="left")
            ax.set_xlabel(xlabel, fontsize=8, color=INK2)
            ax.set_ylim(0.45, 1.01)
        axes[row, 0].set_ylabel("AUC goal vs half-way", fontsize=8, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("E2 - separating the goal from half-way poses across camera pitch, distance and heading "
                 "(mean per-leg AUC)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    p = out_dir / "fig2_auc_camera_sweeps.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)
    return made


def figure_heading_fr(summary: list[dict], out_dir: Path) -> list[str]:
    """Heading sweep (adult 1.75 m): goal false rejects (op B) and start-pose false accepts (op A) per method, plus the
    share of goal performances POSEKIOSK withholds ("cannot see") - the trade-off the coverage gate makes."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    show = [("posekiosk_true", SERIES[0]), ("L0", SERIES[2]), ("L3", SERIES[5]), ("A1", SERIES[7]), ("D3", SERIES[6])]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    fig.patch.set_facecolor(SURFACE)

    def pts(m, key):
        out = []
        for s in summary:
            if s["method"] != m or s["profile"] != "adult" or abs(float(s["stature"]) - 1.75) > 1e-6:
                continue
            if s["group"] == "heading" or (s["group"] == "ref"):
                out.append((float(s["dpsi"]), s[key]))
        return sorted(out)

    for ax, key, title in ((axes[0], "FR_B", "correct goals not accepted (op B)"),
                           (axes[1], "FA_A", "start pose accepted (op A)")):
        _style(ax)
        for m, col in show:
            p = pts(m, key)
            ax.plot([a for a, _ in p], [b for _, b in p], color=col, linewidth=1.8, marker="o", markersize=3.5, label=LABELS[m])
        if key == "FR_B":
            p = pts("posekiosk_true", "withheld_goal")
            ax.plot([a for a, _ in p], [b for _, b in p], color=SERIES[1], linewidth=1.4, marker="s", markersize=3.5,
                    label="POSEKIOSK (true scale): share withheld as 'cannot see'")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("heading offset from the recommended facing (deg)", fontsize=8, color=INK2)
        ax.set_ylim(-0.01, 0.6)
    axes[0].set_ylabel("share of trials (adult 1.75 m)", fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle("E2 - heading robustness: POSEKIOSK withholds instead of guessing; view-bank and calibrated Euclidean "
                 "matchers keep accepting but also accept the start pose", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    p = out_dir / "fig3_heading_tradeoff.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return [p.name]


# ============================================================================================================ tables
def pct(v):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}"


def pct_ci(s, k):
    v = s.get(k)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{100 * v:.1f} [{100 * s[k + '_lo']:.1f}, {100 * s[k + '_hi']:.1f}]"


def tables_md(summary: list[dict], par: list[dict], rand: list[dict], vis: list[dict], choice: dict,
              thr_note: str, methods: list[str], legs: list[dict] | None = None) -> str:
    L: list[str] = ["# E2 generated tables", "", thr_note, ""]

    def find(cond, m):
        return next((x for x in summary if x["cond"] == cond and x["method"] == m), None)

    def grid(title, conds, fn, meths=methods):
        L.append(f"### {title}")
        L.append("")
        L.append("| method | " + " | ".join(c[0] for c in conds) + " |")
        L.append("|---|" + "---|" * len(conds))
        for m in meths:
            cells = [fn(find(cname, m)) if find(cname, m) else "-" for _, cname in conds]
            if all(c == "-" for c in cells):
                continue
            L.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
        L.append("")

    L.append("## 1. Reference condition (adult 1.75 m, recommended facing, 2.5 m, pitch 20 deg; evaluation seeds)")
    L.append("")
    L.append("| method | FA start % (op A) | FR goal % (op A) | FA half-way % (op B) | FR goal % (op B) | AUC goal vs start | AUC goal vs half | anchored score goal / half / start | withheld at goal % |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        s = find("ref", m)
        if not s:
            continue
        L.append(f"| {LABELS[m]} | {pct_ci(s, 'FA_A')} | {pct_ci(s, 'FR_A')} | {pct_ci(s, 'FA_half_B')} | {pct_ci(s, 'FR_B')} | "
                 f"{s['AUC_gb']:.3f} [{s['AUC_gb_lo']:.3f}, {s['AUC_gb_hi']:.3f}] | {s['AUC_gh']:.3f} [{s['AUC_gh_lo']:.3f}, {s['AUC_gh_hi']:.3f}] | "
                 f"{s['scaled_goal']:.2f} / {s['scaled_half']:.2f} / {s['scaled_base']:.2f} | {pct(s.get('withheld_goal'))} |")
    L.append("")
    statures = sorted({float(s["stature"]) for s in summary if s["group"] == "body"})
    L.append("## 2. Body sweep (reference camera): goal false-reject % at op B [95% CI]")
    L.append("")
    for prof in ("adult", "child"):
        conds = [(f"{st:.2f} m", f"body:{prof}:{st:.2f}") for st in statures]
        grid(f"{prof} proportions", conds, lambda s: pct_ci(s, "FR_B"))
    L.append("## 3. Body sweep: false accept of the start pose % at op A")
    L.append("")
    for prof in ("adult", "child"):
        conds = [(f"{st:.2f} m", f"body:{prof}:{st:.2f}") for st in statures]
        grid(f"{prof} proportions", conds, lambda s: pct(s["FA_A"]))
    L.append("## 4. Body sweep: AUC goal vs half-way (mean per leg)")
    L.append("")
    for prof in ("adult", "child"):
        conds = [(f"{st:.2f} m", f"body:{prof}:{st:.2f}") for st in statures]
        grid(f"{prof} proportions", conds, lambda s: f"{s['AUC_gh']:.3f}")
    L.append("## 5. Parity (body sweep): child minus adult proportions over the same seven statures")
    L.append("")
    L.append("| method | FR goal child % | FR goal adult % | gap pp [95% CI] | Cohen's h | anchored goal score child / adult | Cliff's delta child vs adult goal | spread of FR over all bodies (pp) | FR smallest minus tallest stature, adult proportions (pp) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        p = next((x for x in par if x["method"] == m), None)
        if p is None:
            continue
        L.append(f"| {LABELS[m]} | {pct(p['FR_B_child'])} | {pct(p['FR_B_adult'])} | {100 * p['FR_B_gap']:+.1f} "
                 f"[{100 * p['FR_B_gap_lo']:+.1f}, {100 * p['FR_B_gap_hi']:+.1f}] | {p['cohen_h']:+.2f} | "
                 f"{p['scaled_goal_child']:.2f} / {p['scaled_goal_adult']:.2f} | {p['cliffs_delta_goal']:+.2f} | "
                 f"{100 * p['FR_B_spread']:.1f} | {100 * p.get('FR_B_small_minus_tall_adult', math.nan):+.1f} |")
    L.append("")
    L.append("## 6. Camera sweeps: goal FR % (op B) / start FA % (op A) / AUC goal vs half")
    L.append("")
    for grp, key in (("pitch", "pitch"), ("distance", "distance"), ("heading", "dpsi")):
        for prof, st in (("adult", 1.75), ("child", 1.25)):
            cs = sorted({(float(s[key]), s["cond"]) for s in summary if s["group"] == grp and s["profile"] == prof
                         and abs(float(s["stature"]) - st) < 1e-6})
            refc = "ref" if prof == "adult" else f"body:child:{st:.2f}"
            cs = sorted(cs + [(float(REF[key]), refc)])
            conds = [(f"{v:g}", c) for v, c in cs]
            grid(f"{grp}, {prof} {st:.2f} m", conds,
                 lambda s: f"{pct(s['FR_B'])} / {pct(s['FA_A'])} / {s['AUC_gh']:.2f}")
    L.append("## 7. Random design (realistic population and installations), pooled; FR goal % op B / FA start % op A / AUC goal vs half")
    L.append("")
    bins = list(dict.fromkeys(r["bin"] for r in rand))
    if bins:
        L.append("| method | " + " | ".join(bins) + " |")
        L.append("|---|" + "---|" * len(bins))
        for m in methods:
            cells = []
            for b in bins:
                s = next((x for x in rand if x["bin"] == b and x["method"] == m), None)
                cells.append(f"{pct(s['FR_B'])} / {pct(s['FA_A'])} / {s['AUC_gh']:.2f}" if s else "-")
            if all(c == "-" for c in cells):
                continue
            L.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("## 8. Sensitivity (5 visitors x all legs each): FR goal % op B / FA start % op A / AUC goal vs half")
    L.append("")
    sens = list(dict.fromkeys(s["cond"] for s in summary if s["group"] == "sens"))
    if sens:
        conds = [(c.replace("sens:", ""), c) for c in sens]
        grid("assumption checks", conds, lambda s: f"{pct(s['FR_B'])} / {pct(s['FA_A'])} / {s['AUC_gh']:.2f}")
    so = list(dict.fromkeys(s["cond"] for s in summary if s["group"] == "sens_posekiosk"))
    if so:
        conds = [(c.replace("sens:posekiosk_variants:", ""), c) for c in so]
        grid("POSEKIOSK with a mis-calibrated camera model or a mis-estimated body scale (thresholds of POSEKIOSK true)",
             conds, lambda s: f"{pct(s['FR_B'])} / {pct(s['FA_A'])} / {s['AUC_gh']:.2f}",
             meths=["posekiosk_true"] + list(POSEKIOSK_VARIANTS))
    L.append("## 9. Engine body-scale estimation after the join gesture (estimated / true length)")
    L.append("")
    if vis:
        keys = [k for k in vis[0] if k.endswith("_mean")]
        L.append("| profile | n | " + " | ".join(k.replace("_mean", "") for k in keys) + " |")
        L.append("|---|---|" + "---|" * len(keys))
        for v in vis:
            L.append(f"| {v['profile']} | {v['n']} | " + " | ".join(f"{v[k]:.3f} +- {v[k.replace('_mean', '_sd')]:.3f}" for k in keys) + " |")
        L.append("")
    if legs:
        L.append("## 10. Body sweep per leg: goal false-reject % at op B, child / adult proportions (7 statures x 10 visitors each)")
        L.append("")
        ms = [m for m in PER_LEG_METHODS if f"{m}|child" in legs[0]]
        L.append("| leg | " + " | ".join(LABELS[m] for m in ms) + " |")
        L.append("|---|" + "---|" * len(ms))
        for r in legs:
            L.append(f"| {r['leg']} | " + " | ".join(f"{100 * r[m + '|child']:.0f} / {100 * r[m + '|adult']:.0f}" for m in ms) + " |")
        L.append("")
    L.append("Primary statistic chosen per baseline family on the calibration set: " +
             ", ".join(f"{k}={v}" for k, v in choice.items()))
    return "\n".join(L)


# ============================================================================================================== main
def wait_for_quiet_library(minutes: float, no_wait: bool) -> float:
    q = H.library_quiet_minutes()
    while q < minutes and not no_wait:
        print(f"library changed {q:.1f} min ago; waiting for {minutes:.0f} quiet minutes ...", flush=True)
        time.sleep(60)
        q = H.library_quiet_minutes()
    return q


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 personalisation and calibration")
    ap.add_argument("--quick", action="store_true", help="reduced grid (< 2 minutes)")
    ap.add_argument("--analyse-only", action="store_true", help="re-run the analysis on an existing observations.csv")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for a quiet library")
    ap.add_argument("--boot", type=int, default=0, help="bootstrap resamples (default 1000, quick 200)")
    args = ap.parse_args()
    out_dir = H.exp_dir("E2") / ("quick" if args.quick else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_boot = args.boot or (200 if args.quick else 1000)
    t_start = time.time()
    record: dict = {"experiment": "E2", "date": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": args.quick,
                    "base_seed": BASE_SEED, "argv": sys.argv}

    if not args.analyse_only:
        quiet = wait_for_quiet_library(10.0, args.no_wait or args.quick)
        record["library_quiet_minutes_at_start"] = round(quiet, 1)
        record["posekiosk_files_sha256_at_start"] = H.posekiosk_files_used()  # what this process imported
        files, lib_info = H.library_snapshot()
        record["library"] = lib_info
        exercises = H.load_library(files)
        record["exercise_ids"] = sorted(exercises)
        cache = H.CompileCache(exercises)
        cam_ref = H.kiosk_camera(REF["pitch"], REF["cam_h"])
        all_legs: dict[str, H.Leg] = {}
        for ex_id in sorted(exercises):
            for lg in H.forward_legs(cache.compiled(cam_ref, ex_id)):
                all_legs[lg.key] = lg
        if args.quick:
            keep = ["neck_side_tilt:neutral>left", "standing_side_bend:hips>left", "forward_lunge_hold:neutral>left",
                    "overhead_reach:neutral>up", "clasp_push_forward:pull>push", "standing_knee_hug:neutral>left"]
            all_legs = {k: v for k, v in all_legs.items() if k in keep}
        record["legs"] = list(all_legs)
        record["recommended_facing_deg"] = {k: math.degrees(float(cache.compiled(cam_ref, v.exercise).facing))
                                            for k, v in all_legs.items()}
        record["observe_matches_synth_max_px"] = H.check_observe_matches_synth()
        t0 = time.time()
        lin_mode, lin_auc = choose_lindera_mode(cache, all_legs, args.quick)
        record["lindera_normalisation"] = {"chosen": lin_mode, "phase0_auc_goal_vs_half": lin_auc,
                                           "seconds": round(time.time() - t0, 1)}
        print(f"phase 0: Lindera normalisation {lin_mode} {lin_auc}", flush=True)
        ctx = LegContexts(cache, lin_mode)
        conds = build_conditions(args.quick) + random_conditions(args.quick, list(all_legs))
        rows: list[dict] = []
        visitors: list[dict] = []
        timing = {}
        for i, cond in enumerate(conds):
            t0 = time.time()
            run_condition(cond, cache, ctx, all_legs, rows, visitors)
            timing[cond.name] = round(time.time() - t0, 2)
            if i % 5 == 0 or i == len(conds) - 1:
                print(f"[{i + 1}/{len(conds)}] {cond.name}: {timing[cond.name]:.1f} s, rows {len(rows)}, "
                      f"elapsed {time.time() - t_start:.0f} s", flush=True)
        record["condition_seconds"] = timing
        record["n_observations"] = len(rows)
        H.write_csv(out_dir / "observations.csv", rows)
        H.write_csv(out_dir / "visitors.csv", visitors)
        _, lib_after = H.library_snapshot()
        record["library_unchanged_during_run"] = lib_after == lib_info
        record["posekiosk_files_sha256"] = H.posekiosk_files_used()
        start_hashes = record["posekiosk_files_sha256_at_start"]
        record["posekiosk_files_changed_on_disk_during_run"] = sorted(
            k for k in set(start_hashes) | set(record["posekiosk_files_sha256"])
            if start_hashes.get(k) != record["posekiosk_files_sha256"].get(k))
        record["environment"] = H.environment()
        record["simulation_seconds"] = round(time.time() - t_start, 1)
    else:
        rows = H.read_csv(out_dir / "observations.csv")
        visitors = H.read_csv(out_dir / "visitors.csv")
        prev = out_dir / "run_record.json"
        if prev.exists():
            record = json.loads(prev.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- analysis
    t0 = time.time()
    stats = choose_statistics(rows)
    choice = stats["choice"]
    cols = method_columns(choice)
    thr = thresholds(rows, cols)
    arrays = per_row_arrays(rows, cols, thr)
    summary = summarise(rows, arrays, n_boot)
    eval_ix = [i for i, r in enumerate(rows) if r["group"] != "calib"]
    eval_rows = [rows[i] for i in eval_ix]
    eval_arrays = {m: {k: v[eval_ix] for k, v in a.items()} for m, a in arrays.items()}
    par = parity(eval_rows, eval_arrays, n_boot)
    rand = random_design(rows, arrays, n_boot)
    vis = visitor_summary(visitors)
    legs_tab = per_leg(eval_rows, eval_arrays)
    methods = [m for m in MAIN_METHODS if m in arrays]
    H.write_csv(out_dir / "summary_conditions.csv", summary)
    H.write_csv(out_dir / "random_design.csv", rand)
    H.write_csv(out_dir / "per_leg_body_sweep.csv", legs_tab)
    H.dump_json(out_dir / "parity.json", par)
    H.dump_json(out_dir / "visitor_summary.json", vis)
    H.dump_json(out_dir / "thresholds.json", {"statistics": stats, "per_leg": thr})
    n_cal = len({r["seed"] for r in rows if r["cond"] == "calib"})
    thr_note = (f"Thresholds per leg and method from the calibration set (adult 1.75 m, recommended facing, 2.5 m, "
                f"pitch 20 deg; {n_cal} visitors x {len({r['leg'] for r in rows})} legs): op A = 5 % false accept of "
                "the start pose, op B = 5 % false accept of half-way poses. FR = correct goal performances not "
                "accepted (for POSEKIOSK this includes withholding by the coverage gate, reported separately). "
                "Anchored score (median over observations): per leg, 1 = the method's median at the calibration goals, "
                "0 = its median at the calibration start poses.")
    md = tables_md(summary, par, rand, vis, choice, thr_note, methods, legs_tab)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    record["figures"] = figures(summary, out_dir, [m for m in ("posekiosk_true", "posekiosk_est", "posekiosk_stat", "L0", "L1", "L2",
                                                                 "L3", "A0", "A1", "D3", "D6", "D10") if m in arrays])
    record["figures"] += figure_heading_fr(summary, out_dir)
    record["analysis_seconds"] = round(time.time() - t0, 1)
    record["n_boot"] = n_boot
    record["statistics_choice"] = stats
    record["process_priority_this_invocation"] = H.PRIORITY_STATUS
    H.dump_json(out_dir / "run_record.json", record)
    print(md[:4000])
    print(f"done in {time.time() - t_start:.0f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
