"""Adversarial verification of E2 (2026-11-14): reproduction, stronger baselines and mismatched-noise checks.

Re-runs a reduced but complete E2 configuration with the *same* random streams as ``E2_personalisation.run_condition``
(the body of that function is replicated draw for draw below, and every original column is checked against
``E2/observations.csv``), and adds, on the same observations:

Stronger baselines (all favourable to the prior art; reasons in the verification section of E2/README.md)
* ``L0w``   Lindera as published + movement weights: per-joint distances at Lindera's own nearest view, weighted by how
            far each joint moves between the trainer's start and goal pose (weights by "degree of motion" are prior art:
            NEX US12280297B2, KDDI JP7060549B2, ETRI KR102568538B1 specialist segment weights; P4 sections 2.1 and 2).
* ``L3w``   L3 (calibrated camera, visitor's own proportions, oracle floor point) + the same movement weights.
* ``L3bc``  L3 baseline-relative: d_start / (d_start + d_goal), both distances to the visitor's personalised start / goal
            pose through the calibrated camera (a "fraction of the own range" reading of USC US20140188009A1).
* ``L3wbc`` both.
* ``Dch6`` / ``Dch10``  learned 3D lifting + 3D angles where the depth error is correlated along the kinematic chain
            (a Gaussian random walk from the pelvis), scaled so that the per-landmark RMS depth error is 6 / 10 cm. The
            original D baselines put i.i.d. noise of that size on every landmark, which makes bone directions noisier than a
            lifter of the same per-joint error whose errors are spatially correlated (as MPJPE vs PA-MPJPE gaps show).
* ``L3_est`` / ``L3bc_est`` / ``L3wbc_est``  the L3 variants personalised with the *engine-estimated* body scale and
            floor point (what ``posekiosk_est`` gets) instead of the oracle.

Note: ``L3bc`` / ``L3wbc`` score against the projection of the personalised start pose through the calibrated camera,
i.e. they borrow POSEKIOSK's baseline-correction idea (P4 dependent claim 5) into a Euclidean metric; they separate the
contribution of that grading from the contribution of the angular error metric (P4 claims 3 and 4).

Mismatched observation models (the matcher is not told)
* ``vsens:bias1``      a static per-visitor landmark bias, N(0, (1 % of person height)^2) per axis per landmark, on top
                       of the i.i.d. noise (systematic detector offsets; constant over the visitor's observations);
* ``vsens:sigma_over`` reported sigma twice the true one (the opposite of E2's ``sigma_under``);
* ``vsens:childnoise`` child 1.25 m with 1.5 x the keypoint noise (detectors trained mostly on adults), reported
                       correctly.

``--base-seed`` replicates calibration + reference + body sweep with different seeds (thresholds re-derived).
``--async-half`` runs calibration + reference + half-way poses whose joints reach different fractions of the way
(per-joint u ~ U(0.25, 0.75)), i.e. off the runner's own interpolation path (the E2 half-way pose is exactly the runner's
u = 0.5 path sample). ``--sens noise_hi,outlier`` re-runs E2's noise sensitivities so that the stronger combinations are
scored on them too.

Run:  python research/bench/experiments/E2_verify_rerun.py [--quick] [--base-seed N | --async-half | --sens a,b]
Output: research/results/experiments/E2/verification/rerun[_seedN|_async|_sens_..][_quick]/ (observations_v.csv,
summary_v.json, rerun.md)
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402
import E2_personalisation as E2  # noqa: E402  (calls H.setup_process)

from posekiosk.core.rot import qslerp  # noqa: E402
from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks  # noqa: E402

L = H.L
NB = H.NB
ORIG_SEED = E2.BASE_SEED

# ------------------------------------------------------------------------------------------- correlated depth error
CHAIN_PARENT = {
    "pelvis": None, "l_hip": "pelvis", "r_hip": "pelvis", "l_knee": "l_hip", "r_knee": "r_hip", "l_ankle": "l_knee",
    "r_ankle": "r_knee", "l_heel": "l_ankle", "r_heel": "r_ankle", "l_big_toe": "l_ankle", "r_big_toe": "r_ankle",
    "l_small_toe": "l_ankle", "r_small_toe": "r_ankle", "neck": "pelvis", "l_shoulder": "neck", "r_shoulder": "neck",
    "l_elbow": "l_shoulder", "r_elbow": "r_shoulder", "l_wrist": "l_elbow", "r_wrist": "r_elbow", "l_hand": "l_wrist",
    "r_hand": "r_wrist", "nose": "neck", "l_eye": "nose", "r_eye": "nose", "l_ear": "neck", "r_ear": "neck",
    "head_top": "neck",
}
_ORDER: list[str] = []


def _topo() -> list[str]:
    if not _ORDER:
        done: set[str] = set()
        while len(done) < len(CHAIN_PARENT):
            for n, p in CHAIN_PARENT.items():
                if n not in done and (p is None or p in done):
                    _ORDER.append(n)
                    done.add(n)
    return _ORDER


def _chain_depth() -> dict[str, int]:
    d = {}
    for n in _topo():
        p = CHAIN_PARENT[n]
        d[n] = 0 if p is None else d[p] + 1
    return d


_MEAN_DEPTH = float(np.mean(list(_chain_depth().values())))


def chain_noise(rng: np.random.Generator, rms_m: float) -> np.ndarray:
    """Depth errors [NUM_LANDMARKS] (derived entries filled later): a random walk down the kinematic tree whose
    per-landmark RMS over the base landmarks is ``rms_m``."""
    step = rms_m / math.sqrt(_MEAN_DEPTH)
    e = np.zeros(H.NUM_LANDMARKS, dtype=np.float64)
    for n in _topo():
        p = CHAIN_PARENT[n]
        e[L[n]] = 0.0 if p is None else e[L[p]] + rng.normal(0.0, step)
    return e


def lifted_angles(obs, truth: dict, err: np.ndarray, cam, refs: dict, d_ref: np.ndarray, rel3: np.ndarray) -> tuple[float, float]:
    rel = (truth["depth"] - truth["hip_depth"]) + err
    o = replace(obs, xy=obs.xy.copy(), conf=obs.conf.copy(), sigma_px=obs.sigma_px.copy(), bbox=obs.bbox.copy(),
                z_rel=rel.astype(np.float32))
    fill_derived_observation(o)
    pts = H.lifted_points(o.xy, o.z_rel, truth["hip_depth"], cam)
    d = np.abs(H.angles_3d(pts, refs["up"]) - d_ref)[rel3]
    return float(d.max()), float(np.sqrt(np.mean(d * d)))


# ------------------------------------------------------------------------------------------- weighted Euclidean
def joint_weights(lm_start: np.ndarray, lm_goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.linalg.norm(np.asarray(lm_goal, np.float64)[H.LIN_IDX] - np.asarray(lm_start, np.float64)[H.LIN_IDX], axis=-1)
    w = d + 0.05 * d.max()
    return w / w.sum(), d >= 0.25 * d.max()


def proj_calibrated(target_b: np.ndarray, cam, root: np.ndarray, heading: float, mode: str) -> np.ndarray:
    tb = np.asarray(target_b, dtype=np.float32)[H.LIN_IDX]
    world = tb @ H.rot_y(np.float32(heading)).T + np.asarray(root, np.float32)
    uv, _ = cam.project(world)
    return H.lin_normalise(uv.astype(np.float64), mode)


# ------------------------------------------------------------------------------------------- conditions
EXTRA_SENS = {
    "bias1": dict(bias=0.01),
    "sigma_over": dict(noise=H.NoiseModel(report=2.0)),
}


SENS_NOISE = {"noise_hi": H.NoiseModel(sigma_rel=0.014), "outlier": H.NoiseModel(kind="outlier"),
              "t3": H.NoiseModel(kind="t3")}


def build(quick: bool, base_seed: int | None, async_half: bool = False, sens: list[str] | None = None) -> tuple[list, dict]:
    conds = E2.build_conditions(quick)
    keep_groups = {"calib", "ref", "body"}
    keep_names = {"pitch:adult:1.75:0", "pitch:child:1.25:0", "head:adult:1.75:-60", "head:adult:1.75:+60",
                  "head:adult:1.75:-30", "head:adult:1.75:+30", "dist:child:1.25:1.5", "dist:adult:1.75:1.5"}
    if sens:  # E2's own noise sensitivities, re-run so that the stronger combinations are scored on them too
        out = [c for c in conds if c.group in ("calib", "ref")]
        n_eval = 2 if quick else 10
        for name in sens:
            for prof, st in (("adult", 1.75), ("child", 1.25)):
                out.append(E2.Condition(f"vsens:{name}:{prof}:{st:.2f}", "vsens", seeds=list(range(100, 100 + n_eval)),
                                        extra=False, noise=SENS_NOISE[name], **dict(E2.REF, stature=st, profile=prof)))
        return out, {}
    if async_half:  # partial-pose model: joints reach different fractions of the way (thresholds from calib as usual)
        out = [c for c in conds if c.group in ("calib", "ref")]
        n_eval = 2 if quick else 10
        extra = {}
        for prof, st in (("adult", 1.75), ("child", 1.25)):
            c = E2.Condition(f"vsens:async_half:{prof}:{st:.2f}", "vsens", seeds=list(range(100, 100 + n_eval)),
                             extra=False, **dict(E2.REF, stature=st, profile=prof))
            out.append(c)
            extra[c.name] = {"async_half": True}
        return out, extra
    if base_seed is not None:  # replication with other seeds: calibration, reference and body sweep only
        out = [c for c in conds if c.group in keep_groups]
        return out, {}
    out = [c for c in conds if c.group in keep_groups or c.name in keep_names]
    n_eval = 2 if quick else 10
    ev = list(range(100, 100 + n_eval))
    extra: dict[str, dict] = {}
    for key, kw in EXTRA_SENS.items():
        for prof, st in (("adult", 1.75), ("child", 1.25)):
            name = f"vsens:{key}:{prof}:{st:.2f}"
            c = E2.Condition(name, "vsens", seeds=ev, extra=False, **dict(E2.REF, stature=st, profile=prof),
                             **({"noise": kw["noise"]} if "noise" in kw else {}))
            out.append(c)
            extra[name] = kw
    c = E2.Condition("vsens:childnoise:child:1.25", "vsens", seeds=ev, extra=False,
                     noise=H.NoiseModel(sigma_rel=0.0105), **dict(E2.REF, stature=1.25, profile="child"))
    out.append(c)
    extra[c.name] = {}
    return out, extra


# ------------------------------------------------------------------------------------------- the replicated run
def run_condition_v(cond, cache, ctx, all_legs, rows, extra_kw: dict) -> None:
    """``E2_personalisation.run_condition`` replicated draw for draw (POSEKIOSK variants and visitor records that this
    verification does not need are still computed when they consume random numbers), plus the extra columns."""
    cam = H.kiosk_camera(cond.pitch, cond.cam_h)
    leg_keys = cond.legs if cond.legs is not None else list(all_legs)
    assert not cond.posekiosk_variants
    for seed in cond.seeds:
        ss = cond.seed_for(seed)
        rng_body, rng_enrol, rng_obs, rng_z, rng_misc = (np.random.default_rng(s) for s in ss.spawn(5))
        rng_x = np.random.default_rng(np.random.SeedSequence([E2.BASE_SEED, H.stable_hash(cond.name), int(seed), 777]))
        scale_true = H.make_scale(cond.stature, cond.profile, cond.jitter, rng_body)
        root = np.array([cond.lateral, 0.0, -cond.distance], dtype=np.float32)
        en = H.enrol(scale_true, cam, root, rng_enrol, cond.enrol_noise or cond.noise)
        scale_est = en.scale if en.valid else BodyScale.default(1.70)
        root_est = en.root_w if en.valid else root
        scale_stat = BodyScale.default(en.stature_m if (en.valid and math.isfinite(en.stature_m)) else 1.70)
        bias = None
        if extra_kw.get("bias"):
            h_px = H.person_px_height(cam, scale_true, root, 0.0, H.Pose.rest().quat)
            bias = rng_x.normal(0.0, extra_kw["bias"] * h_px, size=(NB, 2)).astype(np.float32)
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
            cal_obs, _ = H.observe(H.perturb_pose(q0, cond.pose_sigma, rng_obs), scale_true, cam, root, psi, rng_obs,
                                   cond.noise, static=bias)
            v_lock, _, _ = bank0.nearest(H.lin_user(cal_obs, ctx.lin_mode))
            lm_visitor_goal, _ = pose_landmarks(q1, scale_true)
            lm_visitor_start, _ = pose_landmarks(q0, scale_true)
            lm_trainer_start, _ = pose_landmarks(q0, ctx.trainer)
            lm_est_goal, _ = pose_landmarks(q1, scale_est)  # what a real L3 would personalise with: the engine's scale
            lm_est_start, _ = pose_landmarks(q0, scale_est)
            w_vis, mv_vis = joint_weights(lm_visitor_start, lm_visitor_goal)
            w_est, _ = joint_weights(lm_est_start, lm_est_goal)
            w_tr, mv_tr = joint_weights(lm_trainer_start, lm_trainer_goal)
            for cls, u in E2.CLASSES:
                if cls == "half" and extra_kw.get("async_half"):
                    uj = rng_x.uniform(0.25, 0.75, size=q0.shape[0]).astype(np.float32)
                    q_base = qslerp(q0, q1, uj).astype(np.float32)
                else:
                    q_base = H.partial_pose(q0, q1, u)
                q = H.perturb_pose(q_base, cond.pose_sigma, rng_obs)
                obs, truth = H.observe(q, scale_true, cam, root, psi, rng_obs, cond.noise, static=bias)
                rec = {"cond": cond.name, "group": cond.group, "seed": seed, "leg": key, "exercise": leg.exercise,
                       "cls": cls, "u": u, "profile": cond.profile, "stature": cond.stature, "pitch": cond.pitch,
                       "cam_h": cond.cam_h, "distance": cond.distance, "lateral": cond.lateral, "dpsi": dpsi}
                for name, (sc, r) in scorers.items():
                    st = sc.score(obs, r)
                    rec.update(E2.posekiosk_fields(name, st))
                zs = {tag: H.with_depth_cue(obs, truth, H.DepthModel(sz, cz), rng_z) for tag, (sz, cz) in E2.D_VARIANTS.items()}
                if cond.extra:
                    rec.update(E2.posekiosk_fields("posekiosk_cue", scorers["posekiosk_est"][0].score(zs["D6"], root_est)))
                y = H.lin_user(obs, ctx.lin_mode)
                vp0, rec["L0_mean"], rec["L0_max"] = bank1.nearest(y)
                rec["L1_mean"], rec["L1_max"] = bank1.at(v_lock, y)
                rec["L2_mean"], rec["L2_max"], _ = H.lin_calibrated(lm_trainer_goal, cam, root, y, ctx.lin_mode)
                rec["L3_mean"], rec["L3_max"], h_goal = H.lin_calibrated(lm_visitor_goal, cam, root, y, ctx.lin_mode)
                a = H.angles_2d(obs.xy)
                for tag in ("A0", "A1"):
                    ref, rel = refs[tag]
                    d = np.abs(H.angle_diff(a, ref, H.SIGNED_2D))[rel]
                    rec[f"{tag}_max"], rec[f"{tag}_rms"] = float(d.max()), float(np.sqrt(np.mean(d * d)))
                for tag, zobs in zs.items():
                    pts = H.lifted_points(obs.xy, zobs.z_rel, truth["hip_depth"], cam)
                    d = np.abs(H.angles_3d(pts, refs["up"]) - d_ref)[rel3]
                    rec[f"{tag}_max"], rec[f"{tag}_rms"] = float(d.max()), float(np.sqrt(np.mean(d * d)))
                # ---------------- extra columns (own random stream rng_x: the original streams are untouched)
                d0 = np.linalg.norm(bank1.views(np.asarray(vp0, np.float64).reshape(1, 3))[0] - y, axis=-1)
                rec["L0w_mean"], rec["L0w_max"] = float(np.sum(w_tr * d0)), float(d0[mv_tr].max())
                dg = np.linalg.norm(proj_calibrated(lm_visitor_goal, cam, root, h_goal, ctx.lin_mode) - y, axis=-1)
                ms, _, h_start = H.lin_calibrated(lm_visitor_start, cam, root, y, ctx.lin_mode)
                ds = np.linalg.norm(proj_calibrated(lm_visitor_start, cam, root, h_start, ctx.lin_mode) - y, axis=-1)
                rec["L3w_mean"], rec["L3w_max"] = float(np.sum(w_vis * dg)), float(dg[mv_vis].max())
                rec["L3bc"] = float(ms / max(ms + rec["L3_mean"], 1e-12))
                wg, ws = float(np.sum(w_vis * dg)), float(np.sum(w_vis * ds))
                rec["L3wbc"] = float(ws / max(ws + wg, 1e-12))
                # the same with the engine-estimated body scale and floor point (as posekiosk_est), not the oracle
                me, _, he = H.lin_calibrated(lm_est_goal, cam, root_est, y, ctx.lin_mode)
                mse, _, hse = H.lin_calibrated(lm_est_start, cam, root_est, y, ctx.lin_mode)
                dge = np.linalg.norm(proj_calibrated(lm_est_goal, cam, root_est, he, ctx.lin_mode) - y, axis=-1)
                dse = np.linalg.norm(proj_calibrated(lm_est_start, cam, root_est, hse, ctx.lin_mode) - y, axis=-1)
                rec["L3_est_mean"] = float(me)
                rec["L3bc_est"] = float(mse / max(mse + me, 1e-12))
                wge, wse = float(np.sum(w_est * dge)), float(np.sum(w_est * dse))
                rec["L3wbc_est"] = float(wse / max(wse + wge, 1e-12))
                for tag, rms in (("Dch6", 0.06), ("Dch10", 0.10)):
                    rec[f"{tag}_max"], rec[f"{tag}_rms"] = lifted_angles(obs, truth, chain_noise(rng_x, rms), cam, refs, d_ref, rel3)
                rows.append(rec)


# ------------------------------------------------------------------------------------------- analysis
FAMILIES_V = {
    "L0": ("L0_mean",), "L1": ("L1_max",), "L2": ("L2_max",), "L3": ("L3_mean",), "A1": ("A1_rms",), "D3": ("D3_rms",),
    "D6": ("D6_rms",), "D10": ("D10_rms",),
    "L0w": ("L0w_mean", "L0w_max"), "L3w": ("L3w_mean", "L3w_max"), "L3bc": ("L3bc",), "L3wbc": ("L3wbc",),
    "Dch6": ("Dch6_max", "Dch6_rms"), "Dch10": ("Dch10_max", "Dch10_rms"),
    "L3_est": ("L3_est_mean",), "L3bc_est": ("L3bc_est",), "L3wbc_est": ("L3wbc_est",),
}
HIGHER_IS_GOAL = {"L3bc", "L3wbc", "L3bc_est", "L3wbc_est"}
POSEKIOSK_COLS = ("posekiosk_true", "posekiosk_est")


def col(rows: list[dict], c: str) -> np.ndarray:
    return np.array([float(r[c]) if r.get(c) not in (None, "") else np.nan for r in rows])


def goal_like(rows: list[dict], c: str) -> np.ndarray:
    v = col(rows, c)
    return v if (c.startswith("posekiosk") or c in HIGHER_IS_GOAL) else -v


def mean_leg_auc(g, legs, pos, neg) -> float:
    vals = [H.auc(g[pos & (legs == lg)], g[neg & (legs == lg)]) for lg in np.unique(legs)]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.mean(vals)) if vals else math.nan


def analyse(rows: list[dict], n_boot: int) -> dict:
    legs = np.array([r["leg"] for r in rows])
    cls = np.array([r["cls"] for r in rows])
    cond = np.array([r["cond"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    prof = np.array([r["profile"] for r in rows])
    seed = np.array([int(r["seed"]) for r in rows])
    calib = cond == "calib"
    choice = {}
    for fam, cols in FAMILIES_V.items():
        choice[fam] = max(cols, key=lambda c: mean_leg_auc(goal_like(rows, c)[calib], legs[calib], (cls == "goal")[calib],
                                                           (cls == "half")[calib]))
    methods = {m: m for m in POSEKIOSK_COLS}
    methods.update(choice)
    G = {m: goal_like(rows, c) for m, c in methods.items()}
    leg_list = sorted(set(legs.tolist()))
    acc = {}
    for m, g in G.items():
        ta = {lg: float(np.quantile(g[calib & (legs == lg) & (cls == "base")], 0.95)) for lg in leg_list}
        tb = {lg: float(np.quantile(g[calib & (legs == lg) & (cls == "half")], 0.95)) for lg in leg_list}
        acc[m] = (g > np.array([ta[lg] for lg in legs]), g > np.array([tb[lg] for lg in legs]))
    for m in POSEKIOSK_COLS:
        acc[f"{m}@0.70"] = (G[m] > 0.70, G[m] > 0.70)
    out: dict = {"choice": choice, "conditions": {}, "parity": {}}
    for c in sorted(set(cond.tolist()) - {"calib"}):
        s = cond == c
        out["conditions"][c] = {}
        for m, (aA, aB) in acc.items():
            gl, bs, hf = s & (cls == "goal"), s & (cls == "base"), s & (cls == "half")
            rec = {"FR_B": float(1 - aB[gl].mean()), "FA_A": float(aA[bs].mean()), "FA_half_B": float(aB[hf].mean())}
            if m in G:
                rec["AUC_gh"] = mean_leg_auc(G[m][s], legs[s], (cls == "goal")[s], (cls == "half")[s])
            if m in POSEKIOSK_COLS:
                rec["withheld_goal"] = float(1 - col(rows, f"{m}_see")[gl].mean())
            out["conditions"][c][m] = rec
    # parity over the body sweep, visitor-cluster bootstrap (thresholds fixed)
    body = grp == "body"
    rng = np.random.default_rng([ORIG_SEED, 4242])
    body_conds = sorted(set(cond[body].tolist()))
    if not body_conds:
        return out
    for m, (_, aB) in acc.items():
        fr = 1.0 - aB.astype(float)
        per = {}
        for c in body_conds:
            s = (cond == c) & (cls == "goal")
            per[c] = np.array([fr[s & (seed == v)].mean() for v in sorted(set(seed[s].tolist()))])
        ch = [c for c in body_conds if ":child:" in c]
        ad = [c for c in body_conds if ":adult:" in c]
        gap = float(np.mean([per[c].mean() for c in ch]) - np.mean([per[c].mean() for c in ad]))
        boot = np.empty(n_boot)
        for b in range(n_boot):
            vals = {c: per[c][rng.integers(0, per[c].size, per[c].size)].mean() for c in body_conds}
            boot[b] = np.mean([vals[c] for c in ch]) - np.mean([vals[c] for c in ad])
        st_ad = sorted(ad, key=lambda c: float(c.split(":")[2]))
        out["parity"][m] = {"FR_child": float(np.mean([per[c].mean() for c in ch])),
                            "FR_adult": float(np.mean([per[c].mean() for c in ad])), "gap": gap,
                            "gap_ci_cluster": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                            "small_minus_tall_adult": float(per[st_ad[0]].mean() - per[st_ad[-1]].mean()),
                            "FR_by_body": {c: float(per[c].mean()) for c in body_conds}}
    return out


def reproduction(rows: list[dict], path: Path) -> dict:
    if not path.exists():
        return {"note": f"{path} missing"}
    key = lambda r: (r["cond"], str(int(float(r["seed"]))), r["leg"], r["cls"])  # noqa: E731
    want = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            want[key(r)] = r
    cols = ["posekiosk_true", "posekiosk_true_cov", "posekiosk_est", "posekiosk_stat", "posekiosk_cue", "L0_mean", "L0_max", "L1_mean",
            "L1_max", "L2_mean", "L2_max", "L3_mean", "L3_max", "A0_max", "A0_rms", "A1_max", "A1_rms", "D3_max", "D3_rms",
            "D6_max", "D6_rms", "D10_max", "D10_rms", "D6c_max", "D6c_rms"]
    worst = {c: 0.0 for c in cols}
    n = 0
    missing = 0
    for r in rows:
        w = want.get(key(r))
        if w is None:
            missing += 1
            continue
        n += 1
        for c in cols:
            a, b = r.get(c), w.get(c)
            if a in (None, "") or b in (None, ""):
                continue
            a, b = float(a), float(b)
            d = abs(a - b) / max(abs(b), 1e-3)
            worst[c] = max(worst[c], d)
    return {"n_compared": n, "n_not_in_original": missing, "max_rel_diff_per_column": worst,
            "max_rel_diff": max(worst.values()) if worst else math.nan}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--base-seed", type=int, default=None)
    ap.add_argument("--async-half", action="store_true", help="calibration + reference + asynchronous half-way poses")
    ap.add_argument("--sens", default="", help="comma list of noise sensitivities to re-run (noise_hi, outlier, t3) "
                                               "with calibration + reference")
    args = ap.parse_args()
    t0 = time.time()
    if args.base_seed is not None:
        E2.BASE_SEED = int(args.base_seed)
    sens = [s for s in args.sens.split(",") if s]
    sub = ("rerun" + (f"_seed{args.base_seed}" if args.base_seed is not None else "") + ("_async" if args.async_half else "")
           + ("_sens_" + "_".join(sens) if sens else "") + ("_quick" if args.quick else ""))
    out_dir = H.exp_dir("E2") / "verification" / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv, "base_seed": E2.BASE_SEED,
              "library_quiet_minutes_at_start": round(H.library_quiet_minutes(), 1),
              "posekiosk_files_sha256_at_start": H.posekiosk_files_used(), "priority": H.PRIORITY_STATUS}
    files, lib = H.library_snapshot()
    record["library"] = lib
    exercises = H.load_library(files)
    cache = H.CompileCache(exercises)
    cam_ref = H.kiosk_camera(E2.REF["pitch"], E2.REF["cam_h"])
    all_legs: dict[str, H.Leg] = {}
    for ex_id in sorted(exercises):
        for lg in H.forward_legs(cache.compiled(cam_ref, ex_id)):
            all_legs[lg.key] = lg
    if args.quick:
        keep = ["neck_side_tilt:neutral>left", "standing_side_bend:hips>left", "forward_lunge_hold:neutral>left",
                "overhead_reach:neutral>up", "clasp_push_forward:pull>push", "standing_knee_hug:neutral>left"]
        all_legs = {k: v for k, v in all_legs.items() if k in keep}
    record["legs"] = list(all_legs)
    lin_mode, lin_auc = E2.choose_lindera_mode(cache, all_legs, args.quick)
    record["lindera_phase0"] = {"chosen": lin_mode, "auc": lin_auc}
    ctx = E2.LegContexts(cache, lin_mode)
    conds, extra = build(args.quick, args.base_seed, args.async_half, sens)
    rows: list[dict] = []
    timing = {}
    for i, c in enumerate(conds):
        t1 = time.time()
        run_condition_v(c, cache, ctx, all_legs, rows, extra.get(c.name, {}))
        timing[c.name] = round(time.time() - t1, 1)
        print(f"[{i + 1}/{len(conds)}] {c.name} {timing[c.name]} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    record["condition_seconds"] = timing
    H.write_csv(out_dir / "observations_v.csv", rows)
    if args.base_seed is None:
        src = H.exp_dir("E2") / ("quick" if args.quick else "") / "observations.csv"
        record["reproduction"] = reproduction(rows, src)
        print("reproduction:", record["reproduction"].get("n_compared"), record["reproduction"].get("max_rel_diff"), flush=True)
    res = analyse(rows, 300 if args.quick else 2000)
    record["analysis"] = res
    _, lib_after = H.library_snapshot()
    record["library_unchanged_during_run"] = lib_after == lib
    record["posekiosk_files_sha256"] = H.posekiosk_files_used()
    record["environment"] = H.environment()
    record["harness_sha256"] = {n: H.sha256_file(Path(__file__).resolve().parent / n)
                                for n in ("E2_verify_rerun.py", "E2_personalisation.py", "E2_harness.py")}
    record["seconds"] = round(time.time() - t0, 1)
    H.dump_json(out_dir / "summary_v.json", record)
    # ------------------------------------------------------------ markdown
    M = ["posekiosk_true", "posekiosk_est", "posekiosk_est@0.70", "L0", "L0w", "L1", "L2", "L3", "L3w", "L3bc", "L3wbc", "L3_est",
         "L3bc_est", "L3wbc_est", "A1", "D3", "D6", "D10", "Dch6", "Dch10"]
    Lm = [f"# E2 verification re-run ({sub})", "", f"Statistics chosen on calibration: {res['choice']}", ""]
    if "reproduction" in record:
        rp = record["reproduction"]
        Lm += [f"Reproduction against the original observations.csv: {rp.get('n_compared')} observations compared, "
               f"max relative difference {rp.get('max_rel_diff'):.2g}.", ""]
    show = [c for c in ("ref", "pitch:adult:1.75:0", "pitch:child:1.25:0", "dist:adult:1.75:1.5", "dist:child:1.25:1.5",
                        "head:adult:1.75:-60", "head:adult:1.75:-30", "head:adult:1.75:+30", "head:adult:1.75:+60",
                        "vsens:bias1:adult:1.75", "vsens:bias1:child:1.25", "vsens:sigma_over:adult:1.75",
                        "vsens:sigma_over:child:1.25", "vsens:childnoise:child:1.25", "vsens:async_half:adult:1.75",
                        "vsens:async_half:child:1.25", "vsens:noise_hi:adult:1.75", "vsens:noise_hi:child:1.25",
                        "vsens:outlier:adult:1.75", "vsens:outlier:child:1.25", "body:child:1.25", "body:adult:1.25")
            if c in res["conditions"]]
    Lm += ["## Goal FR op B / FA half-way op B / start FA op A / AUC goal vs half (%, %, %, -)", "",
           "| method | " + " | ".join(show) + " |", "|---|" + "---|" * len(show)]
    for m in M:
        if m not in res["conditions"].get(show[0], {}):
            continue
        cells = []
        for c in show:
            r = res["conditions"][c].get(m)
            if r is None:
                cells.append("-")
                continue
            auc_s = f" / {r['AUC_gh']:.3f}" if "AUC_gh" in r else ""
            cells.append(f"{100 * r['FR_B']:.1f} / {100 * r['FA_half_B']:.1f} / {100 * r['FA_A']:.1f}{auc_s}")
        Lm.append(f"| {m} | " + " | ".join(cells) + " |")
    Lm += ["", "## Parity (body sweep): FR op B child / adult, gap [visitor-cluster 95% CI], smallest minus tallest adult", "",
           "| method | child | adult | gap | CI | small-tall adult |", "|---|---|---|---|---|---|"]
    for m in M:
        p = res["parity"].get(m)
        if p:
            Lm.append(f"| {m} | {100 * p['FR_child']:.1f} | {100 * p['FR_adult']:.1f} | {100 * p['gap']:+.1f} | "
                      f"[{100 * p['gap_ci_cluster'][0]:+.1f}, {100 * p['gap_ci_cluster'][1]:+.1f}] | {100 * p['small_minus_tall_adult']:+.1f} |")
    Lm += ["", f"run time {record['seconds']:.0f} s"]
    (out_dir / "rerun.md").write_text("\n".join(Lm), encoding="utf-8")
    print("\n".join(Lm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
