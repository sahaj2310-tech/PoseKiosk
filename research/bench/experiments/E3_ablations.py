"""Patent experiment E3 (research/notes/P4_prior_art_round2.md section 4.3): ablations of the product matcher.

Claims addressed: draft claim 3 (per-segment error minimised over the unobservable depth sign) and claim 4 (keypoint
uncertainty propagated into the in-plane and tilt components, each attenuated before the tolerance is applied); the
examiner's argument that Sword EP4383194A1 already resolves the depth sign (by heuristics, [0027]-[0038]) and that
Harmonix / ETRI already weight by confidence.

Ablations (implemented in this harness; product code untouched):
* (a) **sign resolved instead of minimised.** The literal wording "use the target's sign" is the identity: the
  matcher's minimum over the two signs *is* the error obtained by giving the observed segment the target's depth sign
  (``acos(cos a cos b cos dphi + sin a sin b)`` with a, b >= 0). This script verifies that numerically (an oracle cue
  that always reports the target's own depths changes nothing) and then tests the meaningful alternative a single-
  camera competitor would use: the observed segment's sign is *decided* by a learned relative depth (``z_rel``,
  depth error 3 / 6 / 10 cm per landmark, or exact = oracle) and the error is computed with that sign. Implemented with
  product parameters only: ``MatchParams(depth_cue_gain=1, depth_cue_min_tilt=0)`` turns the product's soft depth-cue
  arbitration into a hard decision.
* (b) **no noise shrinkage.** ``posekiosk.scoring.matcher._compare_segments`` is wrapped so that ``err_eff = err`` (the
  component attenuation is removed; the evidence values ``k_phi``, ``k_theta`` that weight elements and coverage are
  left as they are). Relations keep their own scalar attenuation.
* (c) both.
Reference variants: ``P`` = product (minimum over the sign, attenuation on, no depth cue); ``P+cue`` = product with the
learned depth cue at 6 cm (its shipped soft arbitration: gain 0.6, only for clearly tilted segments).

Parts
-----
* E3-A (segment level, ``match_grid`` at the true heading): a straight left arm raised forward (shoulder flexion
  0-80 deg) seen at headings 0-90 deg by four cameras; correct performances and their depth twins (the arm mirrored
  through the plane normal to the line of sight, which projects identically). False penalty = upper-arm kernel score
  < 0.5 on a correct performance; twin accepted = kernel >= 0.5 on the twin.
* E3-B (exercise level, product ``ExerciseRunner``): every forward leg of the library at heading offsets -60..+60 deg
  and four noise levels; goal and start poses. Live score mean / SD, false reject of correct goals at the product's
  in-pose threshold 0.70, false accept of the start pose, between-heading SD, and per-segment closeness of active
  segments binned by how far they leave the image plane.

Run:  python research/bench/experiments/E3_ablations.py [--quick]
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402

H.setup_process()

import posekiosk.scoring.matcher as M  # noqa: E402
from posekiosk.core.rot import q_from_axis_angle, q_from_two_vectors, rot_y  # noqa: E402
from posekiosk.core.skeleton_def import SEGMENT_INDEX, SEGMENT_NAMES  # noqa: E402
from posekiosk.core.types import BodyScale, Pose  # noqa: E402
from posekiosk.kinematics.fk import pose_landmarks  # noqa: E402
from posekiosk.scoring.matcher import MatchParams, TargetSpec, match_grid  # noqa: E402
from posekiosk.scoring.runner import RunnerParams  # noqa: E402

BASE_SEED = 20261115
_ORIGINAL_COMPARE = M._compare_segments


# ============================================================================================================ ablations
def _compare_no_shrink(*args, **kwargs):
    """Ablation (b): the product comparison with the noise attenuation removed (err_eff = err)."""
    res = _ORIGINAL_COMPARE(*args, **kwargs)
    return replace(res, err_eff=res.err)


@contextlib.contextmanager
def no_shrink(active: bool):
    if not active:
        yield
        return
    M._compare_segments = _compare_no_shrink
    try:
        yield
    finally:
        M._compare_segments = _ORIGINAL_COMPARE


HARD = MatchParams(depth_cue_gain=1.0, depth_cue_min_tilt=0.0)
#: name -> (MatchParams, depth model for z_rel or None, "oracle"/"target", no-shrink patch)
VARIANTS = {
    "P": (MatchParams(), None, False),
    "P+cue6": (MatchParams(), H.DepthModel(0.06), False),
    "A:cue3": (HARD, H.DepthModel(0.03), False),
    "A:cue6": (HARD, H.DepthModel(0.06), False),
    "A:cue10": (HARD, H.DepthModel(0.10), False),
    "A:oracle": (HARD, H.DepthModel(0.0), False),
    "A:target_sign": (HARD, "target", False),
    "B:no_shrink": (MatchParams(), None, True),
    "C:cue6+no_shrink": (HARD, H.DepthModel(0.06), True),
}
LABELS = {
    "P": "product (min over sign, attenuation)", "P+cue6": "product + learned depth cue 6 cm (soft, shipped)",
    "A:cue3": "(a) sign decided by depth cue 3 cm", "A:cue6": "(a) sign decided by depth cue 6 cm",
    "A:cue10": "(a) sign decided by depth cue 10 cm", "A:oracle": "(a) sign decided by exact depth (oracle)",
    "A:target_sign": "(a, literal) observed sign := goal target's sign", "B:no_shrink": "(b) no noise attenuation",
    "C:cue6+no_shrink": "(c) = (a) cue 6 cm + (b)",
}


def with_target_depths(obs, target_world, camera):
    """An observation whose 'learned' relative depth is the *target's* own (the literal reading of ablation (a))."""
    _, dep = camera.project(target_world)
    hip = 0.5 * (dep[H.L["l_hip"]] + dep[H.L["r_hip"]])
    out = replace(obs, xy=obs.xy.copy(), conf=obs.conf.copy(), sigma_px=obs.sigma_px.copy(), bbox=obs.bbox.copy(),
                  z_rel=(dep - hip).astype(np.float32))
    return H.fill_derived_observation(out)


# =============================================================================================================== E3-A
CAMERAS_A = {"kiosk 1.9 m / 20 deg": (20.0, 1.9), "kiosk 1.9 m / 28 deg": (28.0, 1.9), "high level 1.9 m / 0 deg": (0.0, 1.9),
             "chest level 1.3 m / 0 deg": (0.0, 1.3)}
X_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float32)


def arm_pose(flexion_deg: float) -> np.ndarray:
    q = Pose.rest().quat.copy()
    q[H.JOINT_INDEX["l_shoulder"]] = q_from_axis_angle(X_AXIS, -math.radians(flexion_deg))
    return q


def twin_pose(q_target: np.ndarray, scale: BodyScale, camera, root, heading: float) -> np.ndarray:
    """The straight arm mirrored through the plane normal to the camera->shoulder ray: projects (almost) like the
    target, but points the other way in depth (the matcher test's construction, test_matcher.py)."""
    lm, _ = pose_landmarks(q_target, scale)
    r = rot_y(np.float32(heading))
    sh_w = lm[H.L["l_shoulder"]] @ r.T + root
    el_w = lm[H.L["l_elbow"]] @ r.T + root
    d = el_w - sh_w
    d = d / np.linalg.norm(d)
    ray = sh_w - camera.centre_w
    ray = ray / np.linalg.norm(ray)
    m_w = d - 2.0 * float(d @ ray) * ray
    m_b = m_w @ r  # world -> body
    q = Pose.rest().quat.copy()
    q[H.JOINT_INDEX["l_shoulder"]] = q_from_two_vectors(np.array([0.0, -1.0, 0.0], np.float32), m_b.astype(np.float32))
    return q


def segment_tilt_deg(landmarks_b: np.ndarray, camera, root, heading: float, seg: int) -> float:
    w = landmarks_b @ rot_y(np.float32(heading)).T + root
    pc = camera.to_camera(w)
    d = pc[H.SEGMENT_CHILD[seg]] - pc[H.SEGMENT_PARENT[seg]]
    return float(math.degrees(math.asin(min(1.0, abs(float(d[2])) / max(float(np.linalg.norm(d)), 1e-9)))))


def run_part_a(quick: bool) -> list[dict]:
    scale = BodyScale.default(1.75)
    root = np.array([0.0, 0.0, -2.5], dtype=np.float32)
    flexions = [0.0, 20.0, 40.0, 60.0, 80.0] if not quick else [0.0, 40.0, 80.0]
    headings = [0.0, 30.0, 60.0, 90.0] if not quick else [0.0, 60.0]
    noises = [0.0035, 0.007, 0.014] if not quick else [0.007]
    n_trials = 4 if quick else 60
    spec = TargetSpec.uniform(tol_deg=5.0, falloff_deg=10.0)  # compiler group defaults for limbs (dead 5, tau 10)
    ua, fa = SEGMENT_INDEX["l_upper_arm"], SEGMENT_INDEX["l_forearm"]
    rows = []
    for cam_name, (pitch, h) in (CAMERAS_A.items() if not quick else list(CAMERAS_A.items())[:2]):
        cam = H.kiosk_camera(pitch, h)
        for flex in flexions:
            q_t = arm_pose(flex)
            target_b, _ = pose_landmarks(q_t, scale)
            for hd in headings:
                psi = math.radians(hd)
                tilt = segment_tilt_deg(target_b, cam, root, psi, ua)
                q_twin = twin_pose(q_t, scale, cam, root, psi)
                twin_b, _ = pose_landmarks(q_twin, scale)
                twin_sep = math.degrees(math.acos(np.clip(np.dot(
                    (target_b[H.L["l_elbow"]] - target_b[H.L["l_shoulder"]]) / np.linalg.norm(target_b[H.L["l_elbow"]] - target_b[H.L["l_shoulder"]]),
                    (twin_b[H.L["l_elbow"]] - twin_b[H.L["l_shoulder"]]) / np.linalg.norm(twin_b[H.L["l_elbow"]] - twin_b[H.L["l_shoulder"]])), -1, 1)))
                target_world = target_b @ rot_y(np.float32(psi)).T + root
                for nz in noises:
                    noise = H.NoiseModel(sigma_rel=nz)
                    ss = np.random.SeedSequence([BASE_SEED, H.stable_hash(f"{cam_name}|{flex}|{hd}|{nz}")])
                    rng_o, rng_z = (np.random.default_rng(s) for s in ss.spawn(2))
                    for trial in range(n_trials):
                        for cls, qq in (("correct", q_t), ("twin", q_twin)):
                            qp = H.perturb_pose(qq, 3.0, rng_o)
                            obs, truth = H.observe(qp, scale, cam, root, psi, rng_o, noise)
                            rec = {"camera": cam_name, "flexion": flex, "heading": hd, "noise": nz, "trial": trial,
                                   "cls": cls, "tilt_ua": tilt, "twin_sep_deg": twin_sep}
                            for vname, (mp, dm, ns) in VARIANTS.items():
                                if dm is None:
                                    o = obs
                                elif dm == "target":
                                    o = with_target_depths(obs, target_world, cam)
                                else:
                                    o = H.with_depth_cue(obs, truth, dm, rng_z)
                                with no_shrink(ns):
                                    g = match_grid(target_b, spec, o, cam, root, np.array([psi], np.float32), 1.75, mp)
                                rec[f"{vname}|score"] = float(g.seg_score[0, 0, ua])
                                rec[f"{vname}|err"] = math.degrees(float(g.seg_err_eff[0, 0, ua]))
                                rec[f"{vname}|score_fa"] = float(g.seg_score[0, 0, fa])
                            rows.append(rec)
    return rows


# =============================================================================================================== E3-B
RUNNER_VARIANTS = ("P", "P+cue6", "A:cue6", "A:target_sign", "B:no_shrink", "C:cue6+no_shrink")


def run_part_b(quick: bool, cache: H.CompileCache, legs: dict[str, H.Leg]) -> tuple[list[dict], list[dict]]:
    cam = H.kiosk_camera(20.0, 1.9)
    root = np.array([0.0, 0.0, -2.5], dtype=np.float32)
    for lg in legs.values():  # compile before any ablation patch is active
        cache.compiled(cam, lg.exercise)
    dpsis = [-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0] if not quick else [-60.0, 0.0, 60.0]
    noises = [0.0035, 0.007, 0.014, 0.021] if not quick else [0.007, 0.021]
    n_seeds = 2 if quick else 6
    rows, segs = [], []
    for key, leg in legs.items():
        comp = cache.compiled(cam, leg.exercise)
        one = H.one_leg(comp, leg)
        q0 = comp.poses[leg.start].pose.quat
        q1 = comp.poses[leg.goal].pose.quat
        for seed in range(n_seeds):
            ss = np.random.SeedSequence([BASE_SEED, H.stable_hash(key), seed])
            rng_b, rng_o, rng_z = (np.random.default_rng(s) for s in ss.spawn(3))
            scale = H.make_scale(1.75, "adult", 0.03, rng_b)
            target_goal_b, _ = pose_landmarks(q1, scale)
            scorers = {}
            for v in RUNNER_VARIANTS:
                mp = VARIANTS[v][0]
                scorers[v] = H.PosekioskScorer(one, scale, cam, RunnerParams(match=mp))
            for dp in dpsis:
                psi = float(comp.facing) + math.radians(dp)
                tilts = np.array([segment_tilt_deg(target_goal_b, cam, root, psi, s) for s in range(len(SEGMENT_NAMES))])
                target_world = target_goal_b @ rot_y(np.float32(psi)).T + root
                for nz in noises:
                    noise = H.NoiseModel(sigma_rel=nz)
                    for cls, u in (("base", 0.0), ("half", 0.5), ("goal", 1.0)):
                        q = H.perturb_pose(H.partial_pose(q0, q1, u), 3.0, rng_o)
                        obs, truth = H.observe(q, scale, cam, root, psi, rng_o, noise)
                        rec = {"leg": key, "seed": seed, "dpsi": dp, "noise": nz, "cls": cls,
                               "facing": math.degrees(float(comp.facing))}
                        for v in RUNNER_VARIANTS:
                            _, dm, ns = VARIANTS[v]
                            if dm is None:
                                o = obs
                            elif dm == "target":
                                o = with_target_depths(obs, target_world, cam)
                            else:
                                o = H.with_depth_cue(obs, truth, dm, rng_z)
                            with no_shrink(ns):
                                st = scorers[v].score(o, root)
                            rec[f"{v}|score"] = float(st.score)
                            rec[f"{v}|cov"] = float(st.coverage)
                            rec[f"{v}|see"] = int(bool(st.can_see))
                            if cls == "goal":
                                for s in np.flatnonzero(st.seg_active):
                                    segs.append({"leg": key, "seed": seed, "dpsi": dp, "noise": nz, "variant": v,
                                                 "segment": SEGMENT_NAMES[s], "tilt": float(tilts[s]),
                                                 "closeness": float(st.seg_closeness[s]), "z": float(st.seg_z[s])})
                        rows.append(rec)
    return rows, segs


# ============================================================================================================ analysis
TILT_BINS = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 90.01))
#: Tilts are rounded to this many decimals (deg) before binning. Fix of the verification of 2026-11-14: 10 of the 80
#: part-A cells have a target tilt of exactly 20 or 60 deg (a hanging arm under a 20-deg pitch; a 60-deg forward raise
#: at a level camera; ...). In float32 they land about 1e-5 deg on either side of the bin edge, while the 6-digit CSV
#: rounds them onto it, so a fresh run and a ``--reuse-a`` run binned 3,600 observations differently (and part B's
#: segment table would change if re-analysed from its CSV: 1,352 of 28,368 product segments sit on an edge). With the
#: rounding both paths put an edge value in the upper bin ([lo, hi)).
TILT_DECIMALS = 3


def tilt_values(values) -> np.ndarray:
    return np.round(np.array([float(x) for x in values], dtype=np.float64), TILT_DECIMALS)


def analyse_a(rows: list[dict], n_boot: int) -> list[dict]:
    rng = np.random.default_rng([BASE_SEED, 1])
    tilt = tilt_values(r["tilt_ua"] for r in rows)
    cls = np.array([r["cls"] for r in rows])
    cam = np.array([r["camera"] for r in rows])
    strata = np.array([f"{r['camera']}|{r['flexion']}|{r['heading']}" for r in rows])
    scores = {v: np.array([float(r[f"{v}|score"]) for r in rows]) for v in VARIANTS}
    errors = {v: np.array([float(r[f"{v}|err"]) for r in rows]) for v in VARIANTS}
    out = []
    for cam_name in ["all"] + sorted(set(cam)):
        for lo, hi in TILT_BINS:
            sel_t = (tilt >= lo) & (tilt < hi) & ((cam == cam_name) if cam_name != "all" else True)
            for v in VARIANTS:
                sc, er = scores[v], errors[v]
                ok = sel_t & (cls == "correct")
                tw = sel_t & (cls == "twin")
                if ok.sum() < 20:
                    continue
                pen, plo, phi = H.strat_boot_mean((sc[ok] < 0.5).astype(float), strata[ok], n_boot, rng)
                acc, alo, ahi = H.strat_boot_mean((sc[tw] >= 0.5).astype(float), strata[tw], n_boot, rng)
                out.append({"camera": cam_name, "tilt_bin": f"{lo}-{min(hi, 90):g}", "variant": v, "n_correct": int(ok.sum()),
                            "false_penalty": pen, "false_penalty_lo": plo, "false_penalty_hi": phi,
                            "err_correct_median_deg": float(np.median(er[ok])),
                            "err_correct_p90_deg": float(np.percentile(er[ok], 90)),
                            "twin_accept": acc, "twin_accept_lo": alo, "twin_accept_hi": ahi,
                            "err_twin_median_deg": float(np.median(er[tw])) if tw.any() else math.nan,
                            "auc_correct_vs_twin": H.auc(sc[ok], sc[tw])})
    return out


def mean_leg_auc(sc: np.ndarray, legs: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    vals = [H.auc(sc[pos & (legs == lg)], sc[neg & (legs == lg)]) for lg in np.unique(legs)]
    vals = [x for x in vals if math.isfinite(x)]
    return float(np.mean(vals)) if vals else math.nan


def analyse_b(rows: list[dict], segs: list[dict], n_boot: int) -> dict:
    rng = np.random.default_rng([BASE_SEED, 2])
    legs = np.array([r["leg"] for r in rows])
    cls = np.array([r["cls"] for r in rows])
    dpsi = np.array([float(r["dpsi"]) for r in rows])
    noise = np.array([float(r["noise"]) for r in rows])
    goal, base, half = cls == "goal", cls == "base", cls == "half"
    nominal = (np.abs(dpsi) < 1e-6) & (np.abs(noise - 0.007) < 1e-9)
    res = {"overall": [], "by_noise": [], "by_heading": [], "segments": [], "variance": [], "matched": []}
    for v in RUNNER_VARIANTS:
        sc = np.array([float(r[f"{v}|score"]) for r in rows])
        see = np.array([float(r[f"{v}|see"]) for r in rows])
        # Matched operating point: one threshold per variant = 95th percentile of its half-way scores at the nominal
        # condition (recommended facing, 0.7 % noise), so every variant falsely accepts 5 % of half-way poses there.
        if half.any():
            thr = float(np.quantile(sc[half & nominal], 0.95)) if (half & nominal).any() else math.nan
            m_rec = {"variant": v, "threshold_matched": thr,
                     "auc_goal_vs_half": mean_leg_auc(sc, legs, goal, half),
                     "auc_goal_vs_half_nominal": mean_leg_auc(sc, legs, goal & nominal, half & nominal)}
            for nz in np.unique(noise):
                s = noise == nz
                m_rec[f"auc_gh@{nz:g}"] = mean_leg_auc(sc, legs, goal & s, half & s)
                fr, lo, hi = H.strat_boot_mean((sc[goal & s] <= thr).astype(float), legs[goal & s], n_boot, rng)
                m_rec[f"FR_matched@{nz:g}"], m_rec[f"FR_matched_lo@{nz:g}"], m_rec[f"FR_matched_hi@{nz:g}"] = fr, lo, hi
                m_rec[f"FA_half_matched@{nz:g}"] = float((sc[half & s] > thr).mean())
            for d in np.unique(dpsi):
                s = dpsi == d
                m_rec[f"auc_gh@{d:+g}deg"] = mean_leg_auc(sc, legs, goal & s, half & s)
                m_rec[f"FR_matched@{d:+g}deg"] = float((sc[goal & s] <= thr).mean())
            fr, lo, hi = H.strat_boot_mean((sc[goal] <= thr).astype(float), legs[goal], n_boot, rng)
            m_rec["FR_matched_all"], m_rec["FR_matched_all_lo"], m_rec["FR_matched_all_hi"] = fr, lo, hi
            m_rec["FA_half_matched_all"] = float((sc[half] > thr).mean())
            res["matched"].append(m_rec)
        fr, frl, frh = H.strat_boot_mean((sc[goal] < 0.70).astype(float), legs[goal], n_boot, rng)
        fa, fal, fah = H.strat_boot_mean((sc[base] >= 0.70).astype(float), legs[base], n_boot, rng)
        mg, mgl, mgh = H.strat_boot_mean(sc[goal], legs[goal], n_boot, rng)
        res["overall"].append({"variant": v, "goal_mean": mg, "goal_mean_lo": mgl, "goal_mean_hi": mgh,
                               "FR@0.70": fr, "FR_lo": frl, "FR_hi": frh, "FA@0.70": fa, "FA_lo": fal, "FA_hi": fah,
                               "base_mean": float(sc[base].mean()), "withheld_goal": float(1.0 - see[goal].mean()),
                               "auc_goal_vs_base": float(np.mean([H.auc(sc[goal & (legs == lg)], sc[base & (legs == lg)])
                                                                  for lg in np.unique(legs)]))})
        for nz in np.unique(noise):
            s = goal & (noise == nz)
            fr, frl, frh = H.strat_boot_mean((sc[s] < 0.70).astype(float), legs[s], n_boot, rng)
            # within-cell SD: per (leg, heading) the SD over seeds, averaged
            sds = [np.std(sc[s & (legs == lg) & (dpsi == d)], ddof=1) for lg in np.unique(legs) for d in np.unique(dpsi)
                   if (s & (legs == lg) & (dpsi == d)).sum() >= 2]
            sb = base & (noise == nz)
            fa = float((sc[sb] >= 0.70).mean())
            res["by_noise"].append({"variant": v, "noise": float(nz), "goal_mean": float(sc[s].mean()), "FR@0.70": fr,
                                    "FR_lo": frl, "FR_hi": frh, "FA@0.70": fa, "within_cell_sd": float(np.mean(sds)),
                                    "base_mean": float(sc[sb].mean())})
        for d in np.unique(dpsi):
            s = goal & (dpsi == d)
            fr, frl, frh = H.strat_boot_mean((sc[s] < 0.70).astype(float), legs[s], n_boot, rng)
            res["by_heading"].append({"variant": v, "dpsi": float(d), "goal_mean": float(sc[s].mean()), "FR@0.70": fr,
                                      "FR_lo": frl, "FR_hi": frh, "withheld": float(1.0 - see[s].mean()),
                                      "FA@0.70": float((sc[base & (dpsi == d)] >= 0.70).mean())})
        # between-heading SD of the mean goal score (per leg and noise level), averaged over legs
        bh = []
        for nz in np.unique(noise):
            per_leg = []
            for lg in np.unique(legs):
                means = [sc[goal & (legs == lg) & (noise == nz) & (dpsi == d)].mean() for d in np.unique(dpsi)]
                per_leg.append(np.std(means, ddof=1))
            bh.append({"variant": v, "noise": float(nz), "between_heading_sd": float(np.mean(per_leg)),
                       "between_heading_sd_max_leg": float(np.max(per_leg))})
        res["variance"] += bh
    seg_v = np.array([s["variant"] for s in segs])
    seg_t = tilt_values(s["tilt"] for s in segs)
    seg_c = np.array([float(s["closeness"]) for s in segs])
    seg_leg = np.array([s["leg"] for s in segs])
    for v in RUNNER_VARIANTS:
        for lo, hi in TILT_BINS:
            s = (seg_v == v) & (seg_t >= lo) & (seg_t < hi)
            if s.sum() < 20:
                continue
            pen, plo, phi = H.strat_boot_mean((seg_c[s] < 0.5).astype(float), seg_leg[s], n_boot, rng)
            res["segments"].append({"variant": v, "tilt_bin": f"{lo}-{min(hi, 90):g}", "n": int(s.sum()),
                                    "closeness_mean": float(seg_c[s].mean()), "penalised(<0.5)": pen,
                                    "pen_lo": plo, "pen_hi": phi})
    return res


def paired_risk_difference(rows: list[dict], key_a: str, key_b: str, mask: np.ndarray, threshold: float, below: bool,
                           strata: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    a = np.array([float(r[key_a]) for r in rows])[mask]
    b = np.array([float(r[key_b]) for r in rows])[mask]
    fa = (a < threshold) if below else (a >= threshold)
    fb = (b < threshold) if below else (b >= threshold)
    d = fa.astype(float) - fb.astype(float)
    return H.strat_boot_mean(d, strata[mask], n_boot, rng)


# =============================================================================================================== tables
def tables(a_res: list[dict], b_res: dict, rd: list[dict], identity: dict) -> str:
    L = ["# E3 generated tables", ""]
    L.append("## Identity check of the literal ablation (a): an oracle 'learned depth' equal to the target's own depths")
    L.append("")
    L.append(f"Max |score difference| product vs 'observed sign := target sign': segment level {identity['a_max_abs_diff']:.3g}, "
             f"exercise level {identity['b_max_abs_diff']:.3g} over {identity['n']} observations.")
    L.append("")
    L.append("## E3-A: straight arm raised forward, upper-arm segment, all four cameras pooled (60 trials per cell)")
    L.append("")
    L.append("False penalty = kernel score < 0.5 on a correct performance; twin accepted = kernel >= 0.5 on the depth twin.")
    L.append("")
    bins = [f"{lo}-{min(hi, 90):g}" for lo, hi in TILT_BINS]
    for what, key in (("false penalty % on correct performances", "false_penalty"), ("depth twin accepted %", "twin_accept")):
        L.append(f"### {what}, by out-of-plane tilt of the target segment (deg)")
        L.append("")
        L.append("| variant | " + " | ".join(bins) + " |")
        L.append("|---|" + "---|" * len(bins))
        for v in VARIANTS:
            cells = []
            for b in bins:
                r = next((x for x in a_res if x["camera"] == "all" and x["tilt_bin"] == b and x["variant"] == v), None)
                cells.append(f"{100 * r[key]:.1f} [{100 * r[key + '_lo']:.1f}, {100 * r[key + '_hi']:.1f}]" if r else "-")
            L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("### median effective error on correct performances (deg) / AUC correct vs twin")
    L.append("")
    L.append("| variant | " + " | ".join(bins) + " |")
    L.append("|---|" + "---|" * len(bins))
    for v in VARIANTS:
        cells = []
        for b in bins:
            r = next((x for x in a_res if x["camera"] == "all" and x["tilt_bin"] == b and x["variant"] == v), None)
            cells.append(f"{r['err_correct_median_deg']:.1f} / {r['auc_correct_vs_twin']:.2f}" if r else "-")
        L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    L.append("")
    if rd:
        L.append("### paired risk differences against the product (E3-A, correct performances with tilt >= 20 deg)")
        L.append("")
        L.append("| comparison | false-penalty difference (pp) [95% CI] |")
        L.append("|---|---|")
        for r in rd:
            L.append(f"| {r['label']} | {100 * r['d']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] |")
        L.append("")
    L.append("## E3-B: library legs through the product runner (adult 1.75 m, kiosk camera, true scale)")
    L.append("")
    L.append("| variant | mean goal score [95% CI] | false reject of goals @0.70 % [95% CI] | false accept of start @0.70 % | mean start score | AUC goal vs start | withheld at goal % |")
    L.append("|---|---|---|---|---|---|---|")
    for r in b_res["overall"]:
        L.append(f"| {LABELS[r['variant']]} | {r['goal_mean']:.3f} [{r['goal_mean_lo']:.3f}, {r['goal_mean_hi']:.3f}] | "
                 f"{100 * r['FR@0.70']:.1f} [{100 * r['FR_lo']:.1f}, {100 * r['FR_hi']:.1f}] | {100 * r['FA@0.70']:.1f} | "
                 f"{r['base_mean']:.3f} | {r['auc_goal_vs_base']:.3f} | {100 * r['withheld_goal']:.1f} |")
    L.append("")
    noises = sorted({r["noise"] for r in b_res["by_noise"]})
    if b_res.get("matched"):
        L.append("### matched operating point: one threshold per variant at 5 % false accept of half-way poses (recommended "
                 "facing, 0.7 % noise); AUC goal vs half-way is threshold-free")
        L.append("")
        L.append("| variant | threshold | AUC goal vs half (all cells) | AUC goal vs half by noise " +
                 " / ".join(f"{100 * n:.2f}%" for n in noises) + " | FR goals % at matched threshold, all cells [95% CI] | "
                 "FR by noise " + " / ".join(f"{100 * n:.2f}%" for n in noises) + " | FA half-way %, all cells |")
        L.append("|---|---|---|---|---|---|---|")
        for r in b_res["matched"]:
            L.append(f"| {LABELS[r['variant']]} | {r['threshold_matched']:.3f} | {r['auc_goal_vs_half']:.3f} | "
                     + " / ".join(f"{r[f'auc_gh@{n:g}']:.3f}" for n in noises)
                     + f" | {100 * r['FR_matched_all']:.1f} [{100 * r['FR_matched_all_lo']:.1f}, {100 * r['FR_matched_all_hi']:.1f}] | "
                     + " / ".join(f"{100 * r[f'FR_matched@{n:g}']:.1f}" for n in noises)
                     + f" | {100 * r['FA_half_matched_all']:.1f} |")
        L.append("")
        hd_m = sorted({float(k.split("@")[1].replace("deg", "")) for k in b_res["matched"][0] if k.startswith("auc_gh@") and k.endswith("deg")})
        L.append("### matched operating point by heading offset (deg): AUC goal vs half / FR goals % at the matched threshold")
        L.append("")
        L.append("| variant | " + " | ".join(f"{d:+g}" for d in hd_m) + " |")
        L.append("|---|" + "---|" * len(hd_m))
        for r in b_res["matched"]:
            L.append(f"| {LABELS[r['variant']]} | " + " | ".join(
                f"{r[f'auc_gh@{d:+g}deg']:.3f} / {100 * r[f'FR_matched@{d:+g}deg']:.1f}" for d in hd_m) + " |")
        L.append("")
    L.append("### by noise level (sigma as % of body height in pixels): mean goal score / FR@0.70 % / within-cell SD / FA@0.70 %")
    L.append("")
    L.append("| variant | " + " | ".join(f"{100 * n:.2f} %" for n in noises) + " |")
    L.append("|---|" + "---|" * len(noises))
    for v in RUNNER_VARIANTS:
        cells = []
        for n in noises:
            r = next(x for x in b_res["by_noise"] if x["variant"] == v and x["noise"] == n)
            cells.append(f"{r['goal_mean']:.3f} / {100 * r['FR@0.70']:.1f} / {r['within_cell_sd']:.3f} / {100 * r['FA@0.70']:.1f}")
        L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### between-heading SD of the mean goal score (per leg over -60..+60 deg, averaged over legs) by noise level")
    L.append("")
    L.append("| variant | " + " | ".join(f"{100 * n:.2f} %" for n in noises) + " |")
    L.append("|---|" + "---|" * len(noises))
    for v in RUNNER_VARIANTS:
        cells = []
        for n in noises:
            r = next(x for x in b_res["variance"] if x["variant"] == v and x["noise"] == n)
            cells.append(f"{r['between_heading_sd']:.3f} (max leg {r['between_heading_sd_max_leg']:.3f})")
        L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    L.append("")
    hd = sorted({r["dpsi"] for r in b_res["by_heading"]})
    L.append("### by heading offset from the recommended facing (deg): mean goal score / FR@0.70 %")
    L.append("")
    L.append("| variant | " + " | ".join(f"{d:+g}" for d in hd) + " |")
    L.append("|---|" + "---|" * len(hd))
    for v in RUNNER_VARIANTS:
        cells = []
        for d in hd:
            r = next(x for x in b_res["by_heading"] if x["variant"] == v and x["dpsi"] == d)
            cells.append(f"{r['goal_mean']:.3f} / {100 * r['FR@0.70']:.1f}")
        L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### active segments of correct goal performances: share with closeness < 0.5 (%), by out-of-plane tilt (deg)")
    L.append("")
    sbins = [f"{lo}-{min(hi, 90):g}" for lo, hi in TILT_BINS]
    L.append("| variant | " + " | ".join(sbins) + " |")
    L.append("|---|" + "---|" * len(sbins))
    for v in RUNNER_VARIANTS:
        cells = []
        for b in sbins:
            r = next((x for x in b_res["segments"] if x["variant"] == v and x["tilt_bin"] == b), None)
            cells.append(f"{100 * r['penalised(<0.5)']:.1f} [{100 * r['pen_lo']:.1f}, {100 * r['pen_hi']:.1f}] (n={r['n']})" if r else "-")
        L.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


def figures(a_res: list[dict], b_res: dict, out_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
    series = {"P": "#2a78d6", "A:cue6": "#eb6834", "B:no_shrink": "#1baf7a", "C:cue6+no_shrink": "#eda100",
              "A:oracle": "#e87ba4", "P+cue6": "#6250d6"}

    def style(ax):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c3c2b7")
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    made = []
    centres = [5, 15, 25, 37.5, 52.5, 75]
    bins = [f"{lo}-{min(hi, 90):g}" for lo, hi in TILT_BINS]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    fig.patch.set_facecolor(SURFACE)
    for ax, key, title in ((axes[0], "false_penalty", "correct arm raise penalised (kernel < 0.5)"),
                           (axes[1], "twin_accept", "depth twin accepted (kernel >= 0.5)")):
        style(ax)
        for v, col in series.items():
            pts = [(c, r[key], r[key + "_lo"], r[key + "_hi"]) for c, b in zip(centres, bins)
                   for r in a_res if r["camera"] == "all" and r["tilt_bin"] == b and r["variant"] == v]
            if not pts:
                continue
            x = [p[0] for p in pts]
            ax.fill_between(x, [p[2] for p in pts], [p[3] for p in pts], color=col, alpha=0.12, linewidth=0)
            ax.plot(x, [p[1] for p in pts], color=col, linewidth=1.8, marker="o", markersize=3.5, label=LABELS[v])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("out-of-plane tilt of the upper arm (deg)", fontsize=8, color=INK2)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("share of trials", fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle("E3-A - the minimum over the depth sign avoids false penalties; deciding the sign from a learned depth "
                 "trades them for rejecting depth twins (bands: 95% CI)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    p = out_dir / "fig1_sign_ablation.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.patch.set_facecolor(SURFACE)
    show = ("P", "A:cue6", "B:no_shrink", "C:cue6+no_shrink")
    noises = sorted({r["noise"] for r in b_res["by_noise"]})
    for v in show:
        col = series[v]
        rr = [next(x for x in b_res["by_noise"] if x["variant"] == v and x["noise"] == n) for n in noises]
        style(axes[0]); style(axes[1]); style(axes[2])
        axes[0].plot([100 * n for n in noises], [r["FR@0.70"] for r in rr], color=col, linewidth=1.8, marker="o", markersize=3.5, label=LABELS[v])
        axes[1].plot([100 * n for n in noises], [r["within_cell_sd"] for r in rr], color=col, linewidth=1.8, marker="o", markersize=3.5)
        hd = sorted({r["dpsi"] for r in b_res["by_heading"]})
        rh = [next(x for x in b_res["by_heading"] if x["variant"] == v and x["dpsi"] == d) for d in hd]
        axes[2].plot(hd, [r["goal_mean"] for r in rh], color=col, linewidth=1.8, marker="o", markersize=3.5)
    axes[0].set_title("correct goals rejected at the product threshold 0.70", fontsize=9, color=INK, loc="left")
    axes[0].set_xlabel("keypoint noise (% of body height)", fontsize=8, color=INK2)
    axes[1].set_title("score SD over noise draws (same leg, heading)", fontsize=9, color=INK, loc="left")
    axes[1].set_xlabel("keypoint noise (% of body height)", fontsize=8, color=INK2)
    axes[2].set_title("mean goal score vs heading offset", fontsize=9, color=INK, loc="left")
    axes[2].set_xlabel("heading offset from the recommended facing (deg)", fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle("E3-B - library legs through the product runner: effect of the ablations on false rejects and score variance",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    p = out_dir / "fig2_runner_ablation.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)
    return made


def analyse_and_write(rows_a: list[dict], rows_b: list[dict], segs: list[dict], out_dir: Path,
                      n_boot: int) -> tuple[str, dict, list[str]]:
    """Every table, summary file and figure from the three raw tables (in-memory rows or rows read back from CSV)."""
    # identity check of the literal reading of (a)
    da = max(abs(float(r["P|score"]) - float(r["A:target_sign|score"])) for r in rows_a)
    db = max(abs(float(r["P|score"]) - float(r["A:target_sign|score"])) for r in rows_b)
    identity = {"a_max_abs_diff": da, "b_max_abs_diff": db, "n": len(rows_a) + len(rows_b)}
    a_res = analyse_a(rows_a, n_boot)
    b_res = analyse_b(rows_b, segs, n_boot)
    rng = np.random.default_rng([BASE_SEED, 9])
    tilt = tilt_values(r["tilt_ua"] for r in rows_a)
    cls = np.array([r["cls"] for r in rows_a])
    strata = np.array([f"{r['camera']}|{r['flexion']}|{r['heading']}" for r in rows_a])
    mask = (tilt >= 20.0) & (cls == "correct")
    rd = []
    for v in ("A:cue3", "A:cue6", "A:cue10", "A:oracle", "B:no_shrink", "C:cue6+no_shrink", "P+cue6"):
        d, lo, hi = paired_risk_difference(rows_a, f"{v}|score", "P|score", mask, 0.5, True, strata, n_boot, rng)
        rd.append({"label": f"{LABELS[v]} minus product", "d": d, "lo": lo, "hi": hi})
    mask_t = (tilt >= 20.0) & (cls == "twin")
    for v in ("A:cue6", "A:oracle", "P+cue6"):
        d, lo, hi = paired_risk_difference(rows_a, f"{v}|score", "P|score", mask_t, 0.5, False, strata, n_boot, rng)
        rd.append({"label": f"twin accepted: {LABELS[v]} minus product", "d": d, "lo": lo, "hi": hi})
    H.write_csv(out_dir / "summary_A.csv", a_res)
    H.dump_json(out_dir / "summary_B.json", b_res)
    H.dump_json(out_dir / "risk_differences_A.json", rd)
    md = tables(a_res, b_res, rd, identity)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    return md, identity, figures(a_res, b_res, out_dir)


# ================================================================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser(description="E3 matcher ablations")
    ap.add_argument("--quick", action="store_true", help="reduced grid (< 2 minutes)")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for a quiet library")
    ap.add_argument("--reuse-a", action="store_true", help="reuse segment_level_A.csv of a previous run (part A is "
                                                           "deterministic) and run only part B")
    ap.add_argument("--analyse-only", action="store_true", help="no simulation: re-analyse segment_level_A.csv, "
                    "runner_level_B.csv and runner_segments_B.csv of a previous run; output in <out>/reanalysis/")
    args = ap.parse_args()
    out_dir = H.exp_dir("E3") / ("quick" if args.quick else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if args.quick else 1000
    t_start = time.time()
    if args.analyse_only:
        rows_a = H.read_csv(out_dir / "segment_level_A.csv")
        rows_b = H.read_csv(out_dir / "runner_level_B.csv")
        segs = H.read_csv(out_dir / "runner_segments_B.csv")
        re_dir = out_dir / "reanalysis"
        re_dir.mkdir(parents=True, exist_ok=True)
        md, identity, figs = analyse_and_write(rows_a, rows_b, segs, re_dir, n_boot)
        H.dump_json(re_dir / "run_record.json", {
            "experiment": "E3 re-analysis", "date": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv,
            "inputs_sha256": {n: H.sha256_file(out_dir / n) for n in ("segment_level_A.csv", "runner_level_B.csv",
                                                                       "runner_segments_B.csv")},
            "tilt_decimals": TILT_DECIMALS, "identity_check": identity, "figures": figs, "n_boot": n_boot,
            "environment": H.environment(), "process_priority": H.PRIORITY_STATUS,
            "harness_sha256": {n: H.sha256_file(Path(__file__).resolve().parent / n)
                               for n in ("E3_ablations.py", "E2_harness.py")},
            "seconds": round(time.time() - t_start, 1)})
        print(md[:3000])
        print(f"re-analysis done in {time.time() - t_start:.0f} s -> {re_dir}")
        return 0
    record = {"experiment": "E3", "date": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": args.quick, "base_seed": BASE_SEED,
              "argv": sys.argv}
    q = H.library_quiet_minutes()
    while q < 10.0 and not (args.no_wait or args.quick):
        print(f"library changed {q:.1f} min ago; waiting ...", flush=True)
        time.sleep(60)
        q = H.library_quiet_minutes()
    record["library_quiet_minutes_at_start"] = round(q, 1)
    record["posekiosk_files_sha256_at_start"] = H.posekiosk_files_used()  # what this process imported
    files, lib_info = H.library_snapshot()
    record["library"] = lib_info
    exercises = H.load_library(files)
    record["exercise_ids"] = sorted(exercises)
    cache = H.CompileCache(exercises)
    cam = H.kiosk_camera(20.0, 1.9)
    legs = {}
    for ex_id in sorted(exercises):
        for lg in H.forward_legs(cache.compiled(cam, ex_id)):
            legs[lg.key] = lg
    if args.quick:
        keep = ["neck_side_tilt:neutral>left", "standing_knee_hug:neutral>left", "forward_lunge_hold:neutral>left",
                "clasp_push_forward:pull>push"]
        legs = {k: v for k, v in legs.items() if k in keep}
    record["legs"] = list(legs)

    t0 = time.time()
    prev_a = out_dir / "segment_level_A.csv"
    if args.reuse_a and prev_a.exists():
        rows_a = H.read_csv(prev_a)
        prev_rec = out_dir / "run_record.json"
        if prev_rec.exists():
            old = json.loads(prev_rec.read_text(encoding="utf-8"))
            record["part_a_from_run"] = {k: old.get(k) for k in ("date", "part_a_seconds", "posekiosk_files_sha256")}
        record["part_a_seconds"] = 0.0
        print(f"E3-A: reused {len(rows_a)} observations from {prev_a.name}", flush=True)
    else:
        rows_a = run_part_a(args.quick)
        record["part_a_seconds"] = round(time.time() - t0, 1)
        print(f"E3-A: {len(rows_a)} observations in {record['part_a_seconds']} s", flush=True)
    t0 = time.time()
    rows_b, segs = run_part_b(args.quick, cache, legs)
    record["part_b_seconds"] = round(time.time() - t0, 1)
    print(f"E3-B: {len(rows_b)} observations in {record['part_b_seconds']} s", flush=True)
    assert M._compare_segments is _ORIGINAL_COMPARE, "ablation patch leaked"
    H.write_csv(out_dir / "segment_level_A.csv", rows_a)
    H.write_csv(out_dir / "runner_level_B.csv", rows_b)
    H.write_csv(out_dir / "runner_segments_B.csv", segs)

    md, identity, figs = analyse_and_write(rows_a, rows_b, segs, out_dir, n_boot)
    record["figures"] = figs
    record["identity_check"] = identity
    record["n_boot"] = n_boot
    record["process_priority"] = H.PRIORITY_STATUS
    _, lib_after = H.library_snapshot()
    record["library_unchanged_during_run"] = lib_after == lib_info
    record["posekiosk_files_sha256"] = H.posekiosk_files_used()
    start_hashes = record["posekiosk_files_sha256_at_start"]
    record["posekiosk_files_changed_on_disk_during_run"] = sorted(
        k for k in set(start_hashes) | set(record["posekiosk_files_sha256"])
        if start_hashes.get(k) != record["posekiosk_files_sha256"].get(k))
    record["environment"] = H.environment()
    record["run_seconds"] = round(time.time() - t_start, 1)
    H.dump_json(out_dir / "run_record.json", record)
    print(md[:5000])
    print(f"done in {time.time() - t_start:.0f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
