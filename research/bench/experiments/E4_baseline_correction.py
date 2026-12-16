"""E4 - Baseline-corrected achievement versus plain similarity (patent evidence for claim C, dependent claim 5).

research/notes/P4_prior_art_round2.md section 4.3 (E4) and section 3.3 ("A plain similarity score gives substantial
credit at rest to small-excursion exercises such as neck tilts and wrist stretches"). For every library exercise, a
synthetic visitor stands still in the baseline pose of each leg, then at 25 / 50 / 75 / 100 % of the movement
(per-joint slerp, the runner's own path), seen with keypoint noise by four kiosk cameras, at four statures and random
headings / distances / limb proportions. The same observation is scored by

* POSEKIOSK (product): ``ExerciseRunner._measure`` -> live score = gate x achievement x compliance (best of the goal and
  overshoot samples), plus product-grade ablations at the goal sample: baseline term off (``nobc``), baseline term off
  and closeness = precision kernel only (``kernel``), gate off (``nogate``);
* prior-art plain similarities, each given an *oracle* reference (the goal pose in the visitor's own proportions,
  projected through the true camera at the visitor's true position and heading - more than any of them has in
  practice): bone-direction cosine in the image over all segments (``cos2d_all``) or only the segments the leg moves
  (``cos2d_act``, the prior-art 'major joints' selection, using POSEKIOSK's own active set: most favourable), the same on
  3D bone directions with perfect lifting (``cos3d_*``, stronger variant), COCO OKS-17 (``oks17``) and OKS over the
  moving keypoints (``oks_mov``), Move Mirror's keypoint-vector cosine (``movemirror``);
* the prior-art metrics with POSEKIOSK's baseline correction formula applied (``cos2d_all_kc``, ``oks17_kc``), to show
  what the correction alone does.

Usage::

    python research\\bench\\experiments\\E4_baseline_correction.py [--quick] [--no-wait]

``--quick`` runs a reduced grid (5 exercises + probe, one camera, few draws) in about a minute and writes to
``research/results/experiments/E4/quick/``. The full run waits until ``library/`` has not changed for 10 minutes.
"""
from __future__ import annotations

import ctypes
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E4E5_common as C  # noqa: E402
from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.fk import pose_landmarks  # noqa: E402
from posekiosk.kinematics.poseops import pose_distance  # noqa: E402

EXP = 4  # seed namespace of this experiment
U_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
HEADING_OFFSET_DEG = 15.0  #: visitor heading = planned facing + U(-15, 15) deg
DIST_RANGE = (2.0, 3.0)  #: m, then increased in 0.1 m steps (max 3.5 m) until every pose of the leg is in frame
DIST_MAX = 3.5
X_RANGE = 0.25  #: lateral position U(-0.25, 0.25) m
N_FRAMES = 2  #: frames per measurement (first frame sweeps headings, second searches a window, as live)

POSEKIOSK_METRICS = ("posekiosk", "posekiosk_goal", "posekiosk_nobc", "posekiosk_kernel", "posekiosk_nogate")
BASE_METRICS = ("cos2d_all", "cos2d_act", "cos3d_all", "cos3d_act", "oks17", "oks_mov", "movemirror")
KC_METRICS = ("cos2d_all_kc", "oks17_kc")
METRICS = POSEKIOSK_METRICS + BASE_METRICS + KC_METRICS
LABEL = {
    "posekiosk": "POSEKIOSK grade (product)",
    "posekiosk_goal": "POSEKIOSK grade at goal sample",
    "posekiosk_nobc": "POSEKIOSK, baseline term off",
    "posekiosk_kernel": "POSEKIOSK, kernel only (no ramp, no baseline term)",
    "posekiosk_nogate": "POSEKIOSK, gate off",
    "cos2d_all": "2D bone cosine, all segments",
    "cos2d_act": "2D bone cosine, moving segments",
    "cos3d_all": "3D bone cosine (oracle lifting), all",
    "cos3d_act": "3D bone cosine (oracle lifting), moving",
    "oks17": "OKS (COCO-17)",
    "oks_mov": "OKS, moving keypoints",
    "movemirror": "Move Mirror cosine",
    "cos2d_all_kc": "2D bone cosine + POSEKIOSK baseline correction",
    "oks17_kc": "OKS + POSEKIOSK baseline correction",
}

#: Sensitivity variants (run on a reduced grid: camera P20_20, statures 1.60 / 1.75 m, u in {0, 0.5, 1}).
SENS_VARIANTS = ("ref", "noise_light", "noise_heavy", "t3", "outliers", "bias", "underclaim", "scale_misest",
                 "root_err", "nonuniform")


# ===================================================================================================== one visitor
def run_config(item: C.LibraryItem, report, leg: C.LegRef, cam_name: str, cam_i: int, ex_i: int, leg_i: int,
               stature_i: int, draw: int, variant: str, u_levels: tuple[float, ...], statures: tuple[float, ...],
               cfg_id: int) -> list[dict]:
    camera = C.CAMERAS[cam_name]
    v_i = SENS_VARIANTS.index(variant) if variant in SENS_VARIANTS else 99
    rng = C.rng_for(EXP, cam_i, ex_i, leg_i, stature_i, draw, v_i)
    stature = statures[stature_i]
    jitter = 0.06 if variant == "scale_misest" else C.PROPORTION_JITTER
    scale = C.make_scale(stature, rng, jitter)
    compiled = report.compiled
    facing = float(compiled.facing)
    heading = facing + math.radians(rng.uniform(-HEADING_OFFSET_DEG, HEADING_OFFSET_DEG))
    dist = float(rng.uniform(*DIST_RANGE))
    x = float(rng.uniform(-X_RANGE, X_RANGE))
    q0 = np.asarray(compiled.poses[leg.plan.start].pose.quat, dtype=np.float32)
    q1 = np.asarray(compiled.poses[leg.plan.goal].pose.quat, dtype=np.float32)
    gamma = None
    if variant == "nonuniform":
        gamma = np.exp(rng.uniform(math.log(0.5), math.log(2.0), size=q0.shape[0])).astype(np.float32)
    poses = [C.pose_at(q0, q1, u, gamma) for u in u_levels]
    # Keep every pose of the leg inside the image (E4 is about scoring, not truncation; E5 covers the edge).
    while True:
        root = np.array([x, 0.0, -dist], dtype=np.float32)
        ok = all(C.in_frame(C.projected(q, scale, camera, root, heading), camera) for q in poses + [q0, q1])
        if ok or dist >= DIST_MAX - 1e-6:
            break
        dist = min(dist + 0.1, DIST_MAX)
    frac = {"noise_light": 0.0035, "noise_heavy": 0.014}.get(variant, C.NOISE_FRAC)
    kind = {"t3": "t3", "outliers": "outlier"}.get(variant, "gauss")
    claim = 0.5 if variant == "underclaim" else 1.0
    sigma = frac * C.person_px(camera, root, scale.stature_m)
    # Common random numbers: the same noise pattern at every progress level (monotonicity measures the metric).
    noise = [C.unit_noise(rng, kind) for _ in range(N_FRAMES)]
    if variant == "bias":
        bias = rng.normal(0.0, 1.0, size=(C.NUM_BASE_LANDMARKS, 2)).astype(np.float32) * (0.01 / frac)
        noise = [z + bias for z in noise]
    # What the runner is told about the visitor.
    runner_scale = scale
    if variant == "scale_misest":
        runner_scale = BodyScale.default(float(scale.stature_m * (1.0 + np.clip(rng.normal(0.0, 0.03), -0.075, 0.075))))
    runner_root = root.copy()
    if variant == "root_err":
        runner_root = root + np.array([rng.normal(0.0, 0.05), 0.0, rng.normal(0.0, 0.05)], dtype=np.float32)
    visitor = C.Visitor(compiled, runner_scale, camera)

    # Oracle references for the baselines (the visitor's own proportions, true position and heading).
    ref = C.projected(q1, scale, camera, root, heading)
    area = C.coco_area(ref)
    base_clean = C.observation(q0, scale, camera, root, heading, sigma, None)
    lm_goal = pose_landmarks(q1, scale)[0]
    lm_base = pose_landmarks(q0, scale)[0]
    mov = C.moving_keypoints(lm_base, lm_goal, scale.stature_m)
    s0_cos = C.cos2d(base_clean, ref)
    s0_oks = C.oks(base_clean, ref, area)
    # Effective progress for non-uniform timing: rotation-angle-weighted mean joint progress.
    ang = pose_distance(q0, q1).astype(np.float64)

    rows = []
    for u, q in zip(u_levels, poses):
        frames = [C.observation(q, scale, camera, root, heading, sigma, z, claim) for z in noise]
        res = visitor.evaluate(leg, frames, runner_root)
        obs = frames[-1]
        act = res.active
        act_mask = act if act.any() else None
        lm_u = pose_landmarks(q, scale)[0]
        if gamma is None:
            u_eff = u
        else:
            prog = np.power(max(u, 0.0), gamma.astype(np.float64))
            u_eff = float((ang * prog).sum() / max(ang.sum(), 1e-9))
        row = {
            "variant": variant, "cfg": cfg_id, "exercise": item.ex.id, "probe": int(item.probe), "leg": leg.leg_id,
            "leg_index": leg.index, "returning": int(leg.returning), "side": leg.plan.side, "camera": cam_name,
            "stature": round(scale.stature_m, 4), "stature_class": stature, "heading_off_deg":
            round(math.degrees(heading - facing), 3), "facing_deg": round(math.degrees(facing), 1),
            "dist": round(dist, 3), "x": round(x, 3), "in_frame": int(ok), "sigma_px": round(sigma, 3),
            "u": u, "u_eff": round(u_eff, 4),
            "posekiosk": res.score, "posekiosk_goal": float(res.goal.score), "posekiosk_nobc": res.extra["nobc"],
            "posekiosk_kernel": res.extra["kernel"], "posekiosk_nogate": res.extra["nogate"],
            "A": res.achievement, "A_nobc": res.extra["nobc_A"], "compliance": res.compliance,
            "coverage": res.coverage, "gate": res.gate, "can_see": int(res.can_see), "critical": int(res.critical),
            "heading_err_deg": round(math.degrees(math.atan2(math.sin(res.heading - heading),
                                                             math.cos(res.heading - heading))), 3),
            "n_active": int(act.sum()), "act_fallback": int(act_mask is None),
            "cos2d_all": C.cos2d(obs, ref), "cos2d_act": C.cos2d(obs, ref, act_mask),
            "cos3d_all": C.cos3d(lm_u, lm_goal), "cos3d_act": C.cos3d(lm_u, lm_goal, act_mask),
            "oks17": C.oks(obs, ref, area), "oks_mov": C.oks(obs, ref, area, mov), "n_mov_kp": int(mov.sum()),
            "movemirror": C.movemirror(obs, ref),
        }
        row["cos2d_all_kc"] = C.kappa(row["cos2d_all"], s0_cos)
        row["oks17_kc"] = C.kappa(row["oks17"], s0_oks)
        rows.append(row)
    return rows


# ===================================================================================================== analysis
def cols(rows: list[dict]) -> dict[str, np.ndarray]:
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def per_exercise_rest(d: dict[str, np.ndarray], metric: str, exercises: list[str], sel: np.ndarray, seed: int):
    """Mean rest score per exercise with CI, and the bootstrap distribution of the number of exercises above 0.5."""
    out = {}
    boot_counts = np.zeros(2000)
    rng = np.random.default_rng(seed)
    for e in exercises:
        m = sel & (d["exercise"] == e) & (d["u"] == 0.0)
        x = d[metric][m].astype(np.float64)
        if x.size == 0:
            continue
        out[e] = C.boot_ci(x, seed=seed)
        idx = rng.integers(0, x.size, size=(2000, x.size))
        boot_counts += (x[idx].mean(axis=1) > 0.5)
    n_above = sum(1 for e in out if out[e][0] > 0.5)
    lo, hi = np.percentile(boot_counts, [2.5, 97.5])
    return out, (n_above, float(lo), float(hi))


def analyse(rows: list[dict], sens_rows: list[dict], legs_info: dict, out_dir: Path, seed: int = 7) -> dict:
    d = cols(rows)
    lib = (d["probe"] == 0)
    main = lib & (d["returning"] == 0) & (d["in_frame"] == 1)
    exercises = sorted(set(d["exercise"][lib].tolist()))
    summary: dict = {"n_rows": len(rows), "n_main_trials_per_u": {}, "excluded_out_of_frame": {}}
    for u in U_LEVELS:
        summary["n_main_trials_per_u"][str(u)] = int((main & (d["u"] == u)).sum())
    oof = lib & (d["returning"] == 0) & (d["in_frame"] == 0) & (d["u"] == 0.0)
    for cam in sorted(set(d["camera"].tolist())):
        summary["excluded_out_of_frame"][cam] = int((oof & (d["camera"] == cam)).sum())

    lines: list[str] = []
    # ---- Table 1: rest score per exercise ------------------------------------------------------------------------
    table1_metrics = ("posekiosk", "posekiosk_nobc", "posekiosk_kernel", "cos2d_all", "cos2d_act", "cos3d_all", "cos3d_act",
                      "oks17", "oks_mov", "movemirror", "cos2d_all_kc", "oks17_kc")
    rest = {}
    counts = {}
    for m in table1_metrics:
        rest[m], counts[m] = per_exercise_rest(d, m, exercises, main, seed)
    summary["rest_by_exercise"] = {m: {e: rest[m][e] for e in rest[m]} for m in rest}
    summary["n_exercises_rest_above_0p5"] = counts
    hdr = ["exercise", "n"] + [m for m in table1_metrics]
    body = []
    nan3 = (float("nan"),) * 3
    for e in exercises:
        n = int((main & (d["exercise"] == e) & (d["u"] == 0.0)).sum())
        body.append([e, n] + [f"{rest[m].get(e, nan3)[0]:.3f}" for m in table1_metrics])
    body.append(["**exercises with mean rest score > 0.5**", ""] +
                [f"**{counts[m][0]}** [{counts[m][1]:.0f}, {counts[m][2]:.0f}]" for m in table1_metrics])
    lines += ["## Table 1 - mean score at rest (visitor standing still in the leg's baseline pose), forward legs",
              "", "Per exercise: mean over all forward legs, cameras, statures and draws (95 % bootstrap CIs in "
              "summary.json). Last row: number of library exercises whose mean rest score exceeds 0.5 "
              "[95 % bootstrap CI of the count].", "", C.md_table(hdr, body), ""]
    # CIs in a second, long table
    long_rows = []
    for e in exercises:
        for m in table1_metrics:
            long_rows.append([e, m, C.fmt_ci(rest[m].get(e, nan3))])
    (out_dir / "table1_rest_ci.md").write_text(C.md_table(["exercise", "metric", "mean rest score [95% CI]"],
                                                          long_rows) + "\n", encoding="utf-8")

    # ---- Table 2: progress curve, calibration, monotonicity -------------------------------------------------------
    prog = {}
    body = []
    cfgs = d["cfg"]
    for m in METRICS:
        entry = {}
        for u in U_LEVELS:
            x = d[m][main & (d["u"] == u)].astype(np.float64)
            entry[str(u)] = C.boot_ci(x, seed=seed)
        x = np.abs(d[m][main].astype(np.float64) - d["u"][main].astype(np.float64))
        entry["mae_vs_u"] = C.boot_ci(x, seed=seed)
        # monotonicity per configuration (common random numbers across u)
        sel = main
        order = np.lexsort((d["u"][sel], cfgs[sel]))
        cid = cfgs[sel][order]
        sc = d[m][sel][order].astype(np.float64)
        uu = d["u"][sel][order].astype(np.float64)
        uniq, start = np.unique(cid, return_index=True)
        mono, rho, steps_neg = [], [], []
        for k, s0 in enumerate(start):
            s1 = start[k + 1] if k + 1 < len(start) else cid.size
            if s1 - s0 != len(U_LEVELS):
                continue
            s = sc[s0:s1]
            dif = np.diff(s)
            mono.append(float(np.all(dif >= -0.02)))
            steps_neg.append(float((dif < -0.02).mean()))
            r = C.spearman(uu[s0:s1], s)
            rho.append(0.0 if not np.isfinite(r) else r)
        entry["monotone_share"] = C.boot_ci(np.array(mono), seed=seed)
        entry["spearman"] = C.boot_ci(np.array(rho), seed=seed)
        entry["neg_step_share"] = C.boot_ci(np.array(steps_neg), seed=seed)
        prog[m] = entry
        body.append([m] + [f"{entry[str(u)][0]:.3f}" for u in U_LEVELS] +
                     [f"{entry['mae_vs_u'][0]:.3f}", f"{entry['monotone_share'][0]:.3f}",
                      f"{entry['spearman'][0]:.3f}"])
    summary["progress"] = prog
    lines += ["## Table 2 - score along the movement (library, forward legs), calibration and monotonicity", "",
              "Mean score at 0 / 25 / 50 / 75 / 100 % of the leg (per-joint slerp). MAE = mean |score - progress|. "
              "Monotone = share of visitor configurations whose score never drops by more than 0.02 from one "
              "progress level to the next (same noise pattern at every level). Spearman = mean rank correlation of "
              "score with progress per configuration. CIs in summary.json / table2_ci.md.", "",
              C.md_table(["metric", "u=0", "u=0.25", "u=0.5", "u=0.75", "u=1", "MAE vs u", "monotone", "Spearman"],
                         body), ""]
    t2 = []
    for m in METRICS:
        e = prog[m]
        t2.append([m] + [C.fmt_ci(e[str(u)]) for u in U_LEVELS] + [C.fmt_ci(e["mae_vs_u"]),
                                                                    C.fmt_ci(e["monotone_share"]),
                                                                    C.fmt_ci(e["spearman"])])
    (out_dir / "table2_ci.md").write_text(C.md_table(["metric", "u=0", "u=0.25", "u=0.5", "u=0.75", "u=1",
                                                      "MAE vs u", "monotone", "Spearman"], t2) + "\n",
                                          encoding="utf-8")

    # ---- Table 3: one pass line for the whole library ------------------------------------------------------------
    thr = {}
    body = []
    for m in METRICS:
        goal = d[m][main & (d["u"] == 1.0)].astype(np.float64)
        restv = d[m][main & (d["u"] == 0.0)].astype(np.float64)
        q25 = d[m][main & (d["u"] == 0.25)].astype(np.float64)
        half = d[m][main & (d["u"] == 0.5)].astype(np.float64)
        tau95 = float(np.percentile(goal, 5.0))
        ent = {
            "pass_line_0.70": {"goal": C.boot_ci((goal >= C.PASS).astype(float), seed=seed),
                               "rest": C.boot_ci((restv >= C.PASS).astype(float), seed=seed),
                               "u0.25": C.boot_ci((q25 >= C.PASS).astype(float), seed=seed),
                               "u0.5": C.boot_ci((half >= C.PASS).astype(float), seed=seed)},
            "tau95": tau95,
            "at_tau95": {"rest": C.boot_ci((restv >= tau95).astype(float), seed=seed),
                         "u0.25": C.boot_ci((q25 >= tau95).astype(float), seed=seed),
                         "u0.5": C.boot_ci((half >= tau95).astype(float), seed=seed)},
            "auc_goal_vs_rest": C.auc_ci(goal, restv, n_boot=500, seed=seed),
            "auc_goal_vs_half": C.auc_ci(goal, half, n_boot=500, seed=seed),
        }
        per_ex = []
        for e in exercises:
            g = d[m][main & (d["exercise"] == e) & (d["u"] == 1.0)]
            r = d[m][main & (d["exercise"] == e) & (d["u"] == 0.0)]
            if g.size and r.size:
                per_ex.append(C.auc(g, r))
        ent["auc_goal_vs_rest_per_exercise_min"] = float(np.nanmin(per_ex))
        ent["auc_goal_vs_rest_per_exercise_median"] = float(np.nanmedian(per_ex))
        thr[m] = ent
        body.append([m, f"{ent['pass_line_0.70']['goal'][0]:.3f}", f"{ent['pass_line_0.70']['rest'][0]:.3f}",
                     f"{ent['pass_line_0.70']['u0.5'][0]:.3f}", f"{tau95:.3f}", f"{ent['at_tau95']['rest'][0]:.3f}",
                     f"{ent['at_tau95']['u0.25'][0]:.3f}", f"{ent['at_tau95']['u0.5'][0]:.3f}",
                     C.fmt_ci(ent["auc_goal_vs_rest"]), f"{ent['auc_goal_vs_rest_per_exercise_min']:.3f}",
                     C.fmt_ci(ent["auc_goal_vs_half"])])
    summary["thresholds"] = thr
    lines += ["## Table 3 - one pass line for the whole library", "",
              "Left: the product's pass line 0.70 applied to every metric (share of trials at or above it). "
              "Right: each metric's most favourable single library-wide threshold tau95 (the 5th percentile of its "
              "own goal scores, i.e. 95 % of goal trials pass) and the share of rest / 25 % / 50 % trials that "
              "would also pass. AUC goal-vs-rest pooled over the library [95 % CI], its minimum over exercises, and "
              "AUC goal-vs-half-way. AUC is invariant to any monotone rescaling of a metric.", "",
              C.md_table(["metric", "pass@0.70 goal", "pass@0.70 rest", "pass@0.70 half", "tau95",
                          "rest>=tau95", "25%>=tau95", "50%>=tau95", "AUC goal/rest", "min AUC per ex.",
                          "AUC goal/half"], body), ""]

    # ---- Table 4: paired effect sizes at rest vs POSEKIOSK ------------------------------------------------------------
    eff = {}
    body = []
    r0 = main & (d["u"] == 0.0)
    for m in METRICS:
        if m == "posekiosk":
            continue
        diff = d[m][r0].astype(np.float64) - d["posekiosk"][r0].astype(np.float64)
        ci = C.boot_ci(diff, seed=seed)
        dz = float(diff.mean() / max(diff.std(ddof=1), 1e-12))
        eff[m] = {"mean_diff": ci, "d_z": dz}
        body.append([m, C.fmt_ci(ci), f"{dz:.2f}"])
    summary["rest_effect_vs_posekiosk"] = eff
    lines += ["## Table 4 - paired difference of the rest score (metric minus POSEKIOSK), same observations", "",
              C.md_table(["metric", "mean difference [95% CI]", "Cohen d_z"], body), ""]

    # ---- Table 5: rest score vs excursion size (per leg) ----------------------------------------------------------
    leg_keys = sorted(set(zip(d["exercise"][main].tolist(), d["leg"][main].tolist())))
    exc = []
    per_leg = defaultdict(list)
    for e, lg in leg_keys:
        info = legs_info.get(e, {}).get(lg, {})
        exc.append(info.get("weighted_active_excursion_deg", float("nan")))
        for m in METRICS:
            sel = main & (d["exercise"] == e) & (d["leg"] == lg) & (d["u"] == 0.0)
            per_leg[m].append(float(d[m][sel].mean()))
    exc = np.array(exc)
    corr = {}
    body = []
    small = exc <= np.nanpercentile(exc, 25) if exc.size else exc
    for m in METRICS:
        v = np.array(per_leg[m])
        ok = np.isfinite(exc) & np.isfinite(v)
        corr[m] = C.spearman(exc[ok], v[ok])
        body.append([m, f"{corr[m]:.3f}", f"{np.nanmin(v):.3f}", f"{np.nanmax(v):.3f}",
                     f"{np.nanmean(v[small]):.3f}" if small.any() else "n/a"])
    summary["rest_vs_excursion_spearman_per_leg"] = corr
    summary["per_leg_rest"] = {f"{e}|{lg}": {"weighted_active_excursion_deg": float(exc[i]),
                                             **{m: per_leg[m][i] for m in METRICS}}
                               for i, (e, lg) in enumerate(leg_keys)}
    lines += ["## Table 5 - does the rest score depend on how far the leg moves?", "",
              f"Spearman correlation, across the {len(leg_keys)} forward legs, between the leg's importance-weighted "
              "3D excursion of its active segments (compile-time) and the leg's mean rest score; then the range of the "
              "per-leg mean rest scores and their mean over the quarter of legs with the smallest excursion. A "
              "correlation among values that all lie near 0 says little: read it with the range.", "",
              C.md_table(["metric", "Spearman (excursion, rest score)", "min per-leg rest", "max per-leg rest",
                          "mean rest, smallest-excursion quarter"], body), ""]

    # ---- Table 6: per camera ----------------------------------------------------------------------------------------
    body = []
    cam_tab = {}
    for cam in sorted(set(d["camera"].tolist())):
        sel = main & (d["camera"] == cam)
        cam_tab[cam] = {}
        row = [cam]
        for m in ("posekiosk", "cos2d_all", "cos2d_act", "oks17"):
            rr = d[m][sel & (d["u"] == 0.0)].astype(np.float64)
            gg = d[m][sel & (d["u"] == 1.0)].astype(np.float64)
            cam_tab[cam][m] = {"rest": C.boot_ci(rr, seed=seed), "goal": C.boot_ci(gg, seed=seed)}
            row += [f"{rr.mean():.3f} / {gg.mean():.3f}"]
        body.append(row)
    summary["by_camera"] = cam_tab
    lines += ["## Table 6 - by camera (rest / goal mean score)", "",
              C.md_table(["camera", "posekiosk", "cos2d_all", "cos2d_act", "oks17"], body), ""]

    # ---- Table 7: return legs ---------------------------------------------------------------------------------------
    ret = lib & (d["returning"] == 1) & (d["in_frame"] == 1)
    if ret.any():
        body = []
        rtab = {}
        ret_ex = sorted(set(d["exercise"][ret].tolist()))
        for m in ("posekiosk", "cos2d_all", "cos2d_act", "oks17", "oks17_kc"):
            rtab[m] = {}
            for e in ret_ex:
                x = d[m][ret & (d["exercise"] == e) & (d["u"] == 0.0)].astype(np.float64)
                rtab[m][e] = C.boot_ci(x, seed=seed)
        for e in ret_ex:
            body.append([e] + [f"{rtab[m][e][0]:.3f}" for m in rtab])
        body.append(["**exercises > 0.5**"] + [str(sum(1 for e in ret_ex if rtab[m][e][0] > 0.5)) for m in rtab])
        summary["return_legs_rest"] = rtab
        lines += ["## Table 7 - return legs (goal = back to the start pose): score while still holding the stretch",
                  "", C.md_table(["exercise"] + list(rtab), body), ""]

    # ---- Table 8: the wrist probe ---------------------------------------------------------------------------------
    pr = (d["probe"] == 1) & (d["returning"] == 0) & (d["in_frame"] == 1)
    if pr.any():
        body = []
        ptab = {}
        for m in METRICS:
            ptab[m] = {str(u): C.boot_ci(d[m][pr & (d["u"] == u)].astype(np.float64), seed=seed) for u in U_LEVELS}
            body.append([m] + [f"{ptab[m][str(u)][0]:.3f}" for u in U_LEVELS])
        summary["probe_wrist"] = ptab
        lines += ["## Table 8 - supplementary probe (not in the library): one-sided wrist flexion 70 deg, arm forward",
                  "", C.md_table(["metric"] + [f"u={u}" for u in U_LEVELS], body), ""]

    # ---- Table 9: sensitivity ---------------------------------------------------------------------------------------
    if sens_rows:
        s = cols(sens_rows)
        smain = (s["probe"] == 0) & (s["returning"] == 0) & (s["in_frame"] == 1)
        s_ex = sorted(set(s["exercise"][smain].tolist()))
        stab = {}
        body = []
        for var in SENS_VARIANTS:
            vs = smain & (s["variant"] == var)
            if not vs.any():
                continue
            stab[var] = {}
            row = [var]
            for m in ("posekiosk", "posekiosk_nobc", "cos2d_all", "cos2d_act", "oks17", "cos3d_act"):
                rr = s[m][vs & (s["u"] == 0.0)].astype(np.float64)
                hh = s[m][vs & (s["u"] == 0.5)].astype(np.float64)
                gg = s[m][vs & (s["u"] == 1.0)].astype(np.float64)
                n_above = 0
                for e in s_ex:
                    x = s[m][vs & (s["u"] == 0.0) & (s["exercise"] == e)]
                    n_above += int(x.size > 0 and float(x.mean()) > 0.5)
                stab[var][m] = {"rest": C.boot_ci(rr, seed=seed), "half": C.boot_ci(hh, seed=seed),
                                "goal": C.boot_ci(gg, seed=seed), "n_ex_rest_above_0.5": n_above,
                                "pass070_rest": float((rr >= C.PASS).mean()), "pass070_goal": float((gg >= C.PASS).mean()),
                                "auc_goal_rest": C.auc(gg, rr)}
                row.append(f"{rr.mean():.2f}/{hh.mean():.2f}/{gg.mean():.2f} ({n_above})")
            body.append(row)
            if var == "nonuniform":
                # Calibration against the effective (angle-weighted) progress of the non-uniform visitor.
                mm = {}
                for m in ("posekiosk", "cos2d_all", "oks17"):
                    x = np.abs(s[m][vs].astype(np.float64) - s["u_eff"][vs].astype(np.float64))
                    mm[m] = C.boot_ci(x, seed=seed)
                stab[var]["mae_vs_u_eff"] = mm
        summary["sensitivity"] = stab
        lines += ["## Table 9 - sensitivity (camera P20_20, statures 1.60 / 1.75 m, forward legs)", "",
                  "Each cell: mean score at rest / half-way / goal, and in brackets the number of exercises whose mean "
                  "rest score exceeds 0.5. Variants: ref = main noise model on this grid; noise_light / noise_heavy "
                  "= SD 0.35 % / 1.4 % of image height; t3 = Student-t (3 dof) noise; outliers = 5 % of landmarks "
                  "displaced 8 SD; bias = fixed per-visitor landmark offsets (SD 1 % of height) on top of the noise; "
                  "underclaim = the observation reports half the true SD; scale_misest = runner given default "
                  "proportions at a stature off by N(0, 3 %) while the visitor's limbs vary by 6 %; root_err = runner "
                  "given a floor position off by N(0, 5 cm) per axis; nonuniform = every joint progresses as "
                  "u^gamma_j, gamma_j log-uniform in [0.5, 2].", "",
                  C.md_table(["variant", "posekiosk", "posekiosk_nobc", "cos2d_all", "cos2d_act", "oks17", "cos3d_act"], body),
                  ""]
    (out_dir / "tables.md").write_text("# E4 tables (generated by E4_baseline_correction.py)\n\n" + "\n".join(lines),
                                       encoding="utf-8")
    return summary


# ===================================================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="reduced grid, about a minute")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for library/ to be stable for 10 minutes")
    ap.add_argument("--out", default="", help="sub-folder of research/results/experiments/E4 for a dated re-run (the first "
                                              "run's record stays where it is)")
    args = ap.parse_args()
    t_start = time.time()
    out_dir = C.RESULTS_ROOT / "E4" / ("quick" if args.quick else "") / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    wait = {"skipped": True}
    if not args.no_wait and not args.quick:
        wait = C.wait_library_stable()
    lib_before = C.library_state()
    if args.quick:
        items = C.load_library(("neck_side_tilt", "overhead_reach", "standing_side_bend", "forward_lunge_hold",
                                "cross_body_shoulder"))
        cams = ("P20_20",)
        statures = (1.60, 1.75)
        n_draw, n_draw_ret, n_sens = 4, 2, 3
        sens_variants = ("ref", "noise_heavy")
    else:
        items = C.load_library()
        cams = tuple(C.CAMERAS)
        statures = C.STATURES
        n_draw, n_draw_ret, n_sens = 13, 6, 16
        sens_variants = SENS_VARIANTS
    items = items + [C.load_probe()]
    check = C.self_check(next(it for it in items if it.ex.id == "neck_side_tilt"))
    prov_start = C.posekiosk_snapshot()  # the product code as executed (every module is imported by now)
    print(f"E4: {len(items)} exercises (incl. probe), cameras {cams}, statures {statures}; self-check {check}", flush=True)

    rows: list[dict] = []
    sens_rows: list[dict] = []
    legs_info: dict[str, dict[str, dict]] = defaultdict(dict)
    legs_info_by_cam: dict[str, dict[str, dict]] = defaultdict(dict)
    compile_info: dict[str, dict] = {}
    cfg_id = 0
    for cam_i, cam_name in enumerate(C.CAMERAS):
        if cam_name not in cams:
            continue
        camera = C.CAMERAS[cam_name]
        reports = C.compile_items(items, camera)
        compile_info[cam_name] = {eid: {"facing_deg": math.degrees(r.compiled.facing),
                                        "facing_range_deg": [math.degrees(v) for v in r.compiled.facing_range],
                                        "warnings": [w.code for w in r.warnings]} for eid, r in reports.items()}
        t_cam = time.time()
        for ex_i, it in enumerate(items):
            rep = reports[it.ex.id]
            legs = C.distinct_legs(rep.compiled, rep)
            for leg_i, leg in enumerate(legs):
                # Compile-time facts per camera; the 3D excursion used by Table 5 is the same for every camera.
                info = C.leg_view_info(rep, leg)
                legs_info_by_cam[cam_name].setdefault(it.ex.id, {})[leg.leg_id] = info
                legs_info[it.ex.id].setdefault(leg.leg_id, info)
                n = n_draw_ret if leg.returning else n_draw
                u_levels = (0.0, 1.0) if leg.returning else U_LEVELS
                for st_i in range(len(statures)):
                    for dr in range(n):
                        cfg_id += 1
                        rows += run_config(it, rep, leg, cam_name, cam_i, ex_i, leg_i, st_i, dr, "main", u_levels,
                                           statures, cfg_id)
        print(f"  camera {cam_name}: {time.time() - t_cam:.0f} s, {len(rows)} rows", flush=True)

    # Sensitivity grid.
    cam_name = "P20_20"
    cam_i = list(C.CAMERAS).index(cam_name)
    reports = C.compile_items(items, C.CAMERAS[cam_name])
    sens_statures = (1.60, 1.75)
    t_s = time.time()
    for var in sens_variants:
        u_levels = U_LEVELS if var == "nonuniform" else (0.0, 0.5, 1.0)
        for ex_i, it in enumerate(items):
            if it.probe:
                continue
            rep = reports[it.ex.id]
            for leg_i, leg in enumerate(C.distinct_legs(rep.compiled, rep)):
                if leg.returning:
                    continue
                for st_i in range(len(sens_statures)):
                    for dr in range(n_sens):
                        cfg_id += 1
                        sens_rows += run_config(it, rep, leg, cam_name, cam_i, ex_i, leg_i, st_i, 1000 + dr, var,
                                                u_levels, sens_statures, cfg_id)
        print(f"  sensitivity {var}: {time.time() - t_s:.0f} s, {len(sens_rows)} rows", flush=True)

    t_sim = time.time() - t_start
    C.write_csv(out_dir / "trials_main.csv", rows)
    C.write_csv(out_dir / "trials_sensitivity.csv", sens_rows)
    C.write_json(out_dir / "legs_info.json", legs_info_by_cam)
    summary = analyse(rows, sens_rows, legs_info, out_dir)
    lib_after = C.library_state()
    changed = [a["file"] for a, b in zip(lib_before, lib_after) if a["sha256"] != b["sha256"]]
    prov_end = C.posekiosk_snapshot()
    code_changes = C.snapshot_changes(prov_start, prov_end)
    run_info = {
        "experiment": "E4 baseline-corrected achievement vs plain similarity",
        "date": C.DATE, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": bool(args.quick),
        "simulation_seconds": round(t_sim, 1), "total_seconds": round(time.time() - t_start, 1),
        "library_wait": wait, "library_files_before": lib_before, "library_changed_during_run": changed,
        "harness_self_check": check,
        "exercises_used": [{"id": it.ex.id, "file": it.path.name if it.path else "(harness probe)",
                            "sha256": it.sha256, "probe": it.probe} for it in items],
        "cameras": {k: C.CAMERAS[k].to_dict() for k in cams},
        "parameters": {"master_seed": C.MASTER_SEED, "u_levels": U_LEVELS, "statures": statures,
                       "proportion_jitter": C.PROPORTION_JITTER, "noise_frac": C.NOISE_FRAC,
                       "heading_offset_deg": HEADING_OFFSET_DEG, "dist_range": DIST_RANGE, "dist_max": DIST_MAX,
                       "x_range": X_RANGE, "frames": N_FRAMES, "draws_per_stature_camera": n_draw,
                       "draws_return_legs": n_draw_ret, "sensitivity_draws": n_sens,
                       "sensitivity_variants": sens_variants, "pass_line": C.PASS},
        "compile_info": compile_info,
        "environment": C.environment(),
        "posekiosk_sha256": {k: v["sha256"] for k, v in prov_start.items()},
        "posekiosk_snapshot_note": "hashes taken after the imports and the self-check, before the simulation (= the code "
                               "executed); posekiosk_changed_during_run compares them with a second snapshot at the end",
        "posekiosk_mtime_at_start": {k: v["mtime"] for k, v in prov_start.items()},
        "posekiosk_changed_during_run": code_changes,
        "harness_sha256": C.harness_file_hashes([Path(__file__), Path(C.__file__)]),
    }
    C.write_json(out_dir / "run_info.json", run_info)
    C.write_json(out_dir / "summary.json", summary)
    print(f"E4 done in {time.time() - t_start:.0f} s -> {out_dir}", flush=True)
    if changed:
        print(f"WARNING: library files changed during the run: {changed}", flush=True)
    if code_changes:
        print(f"WARNING: posekiosk files changed during the run: {[c['file'] for c in code_changes]}", flush=True)


if __name__ == "__main__":
    main()
