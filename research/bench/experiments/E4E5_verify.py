"""Adversarial verification of patent experiments E4 (baseline correction) and E5 (coverage gate).

Reviewer's harness, written 2026-11-15 for the record dated 2026-11-14. It re-uses the experimenters' harness
(``E4E5_common``, ``E4_baseline_correction``, ``E5_coverage_gate``) and the product (``posekiosk.*``) unchanged; nothing of
POSEKIOSK is re-implemented. What it adds:

``--part recompute``
    Independent recomputation of the README numbers from the saved raw CSVs (own code, not the harness's
    ``analyse()``), plus analyses the record did not make: random-withholding baseline, cluster bootstrap by visitor
    configuration, per-scenario-equal pooling, count gates inside the ``drop`` perception model, a heading-check gate
    (Laina / Sword style) alone and combined with the count gate.

``--part e4``
    * Reproduction: a subset of the saved main grid (camera P20_20, draws 0-1, every exercise, statures, forward and
      return legs) re-simulated with the original seeds and compared cell by cell with ``trials_main.csv``.
    * A stronger prior-art baseline on the *same observations*: **range-of-motion progress** in the image
      (``rom2d``), i.e. "motion from a start angle to an end angle" (Sword US11372484B2) / "a fraction of the user's
      own range" (USC US20140188009A1), P4 section 3.3 rows C1. Per segment, progress = signed image-angle travelled
      from the start projection divided by the signed start-to-goal image angle, clipped to [0, 1]; mean over the
      moving segments weighted by their image excursion x confidence. Oracle start and goal projections (as every E4
      baseline). Two segment selections: POSEKIOSK's own active set (``rom2d_act``, most favourable) and a selection the
      prior art could make itself, image excursion >= 10 deg (``rom2d_sel``).
    * A second master seed (20261115) on three cameras.
    * Harder mismatch variants than the record's: runner told a stature 8 % too large / too small (default
      proportions), floor point 0.20 m too far / too near, and a combination (Student-t noise at 1.4 % of height + 5 %
      outliers at 8 SD + fixed 1 % landmark bias + stature N(0, 5 %) with default proportions).

``--part e5``
    * Reproduction: draw 0 of every main scenario re-simulated with the original seeds and compared with
      ``trials.csv`` / ``instructions.csv``.
    * Consistent comparison arms, from product runners on the same frames: the ungated live score
      (``RunnerParams(grade=GradeParams(gate_lo=-2, gate_hi=-1))``: best of goal and overshoot samples, as the shipped
      score) and the hard gate (``gate_hi = gate_lo + 1e-4``). The record's "no gate" arm is the grade at the goal
      sample only, while its shipped arm takes the best of the goal and overshoot samples.
    * Stronger prior-art gates: share of detected landmarks of the moving segments (POSEKIOSK's active set: most
      favourable) and of the moving COCO keypoints (3D displacement >= 3 % of stature: the prior art's own selection).
    * Instruction control: for closures of S1 (turned) and S3 (too close), "face the camera" (turn to 0 deg +- 10,
      step back 0.5 m, up to 3 rounds) and "turn to the camera" once, against the record's policies, on the same trials.
    * Occlusion-model mismatch: S1 with the synthetic body's capsules 1.3 x thicker than the compiler's body model
      (the compiler's own capsules are "deliberately a little slim").
    * A second master seed (20261115) for S1 and S2.

Usage::

    python research\\bench\\experiments\\E4E5_verify.py --part recompute|e4|e5|e5b|all [--quick]

``--quick`` runs a tiny grid in about a minute (writes to ``.../verification/quick``).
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
import contextlib  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E4E5_common as C  # noqa: E402
import E4_baseline_correction as E4  # noqa: E402
import E5_coverage_gate as E5  # noqa: E402
from posekiosk.core.rot import rot_y  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    DERIVED_PAIRS,
    NUM_BASE_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.body_volume import DEFAULT_SOFTNESS, body_primitives, landmark_visibility  # noqa: E402
from posekiosk.kinematics.fk import grounded_joints, pose_landmarks  # noqa: E402
from posekiosk.kinematics.poseops import pose_distance  # noqa: E402
from posekiosk.scoring.grade import GradeParams  # noqa: E402
from posekiosk.scoring.runner import RunnerParams  # noqa: E402

NEW_SEED = 20261115
#: Folders of the E4 / E5 run being verified (``--run`` selects a dated re-run sub-folder; default: the first run).
IN4 = C.RESULTS_ROOT / "E4"
IN5 = C.RESULTS_ROOT / "E5"
OUT4 = IN4 / "verification"
OUT5 = IN5 / "verification"
NB = NUM_BASE_LANDMARKS
FRONTAL_TOL_DEG = 1.0


# ===================================================================================================== small helpers
def fmt(v) -> str:
    """Cell formatting of ``E4E5_common.write_csv`` (floats to 6 significant digits)."""
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def load_csv(path: Path, strings=()) -> dict[str, np.ndarray]:
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, np.ndarray] = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if k in strings:
            out[k] = np.array(vals)
        else:
            try:
                out[k] = np.array([float(v) for v in vals])
            except ValueError:
                out[k] = np.array(vals)
    out["_raw"] = rows  # type: ignore[assignment]
    return out


def mis(s, u):
    return E5.misleading(s, u)


def boot_mean(x, seed=0, n=2000):
    return C.boot_ci(np.asarray(x, dtype=np.float64), seed=seed, n_boot=n)


def cluster_boot_mean(x, clusters, seed=0, n=2000):
    """Mean with a percentile bootstrap that resamples whole clusters (visitor configurations)."""
    x = np.asarray(x, dtype=np.float64)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, x)
    cnts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, uniq.size, uniq.size)
        vals[b] = sums[idx].sum() / cnts[idx].sum()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def ci_s(t, d=3):
    return C.fmt_ci(t, d)


def write_md(path: Path, title: str, sections: list[str]) -> None:
    path.write_text(f"# {title}\n\n" + "\n".join(sections) + "\n", encoding="utf-8")


# ===================================================================================================== part: recompute
def part_recompute(out4: Path, out5: Path) -> dict:
    res: dict = {"e4": {}, "e5": {}}
    checks: list[tuple[str, str, str, bool]] = []

    def check(name, claimed, value, ok):
        checks.append((name, str(claimed), str(value), bool(ok)))

    # ------------------------------------------------------------------------------------------------- E4
    d = load_csv(IN4 / "trials_main.csv", strings=("variant", "exercise", "leg", "side", "camera"))
    u = d["u"]
    main = (d["probe"] == 0) & (d["returning"] == 0) & (d["in_frame"] == 1)
    exs = sorted(set(d["exercise"][main].tolist()))
    r0 = main & (u == 0)
    e4 = {}
    for m in ("posekiosk", "posekiosk_nobc", "posekiosk_kernel", "cos2d_all", "cos2d_act", "cos3d_all", "cos3d_act", "oks17",
              "oks_mov", "movemirror", "cos2d_all_kc", "oks17_kc"):
        per = {e: float(d[m][r0 & (d["exercise"] == e)].mean()) for e in exs}
        e4[m] = {"rest": float(d[m][r0].mean()), "n_ex_above_0.5": int(sum(v > 0.5 for v in per.values())),
                 "pass070_rest": float((d[m][r0] >= 0.7).mean()),
                 "levels": [float(d[m][main & (u == lv)].mean()) for lv in E4.U_LEVELS],
                 "mae": float(np.abs(d[m][main] - u[main]).mean()),
                 "pass070_goal": float((d[m][main & (u == 1)] >= 0.7).mean()),
                 "pass070_half": float((d[m][main & (u == 0.5)] >= 0.7).mean())}
    res["e4"]["metrics"] = e4
    check("E4 POSEKIOSK mean rest 0.020", 0.020, round(e4["posekiosk"]["rest"], 4), abs(e4["posekiosk"]["rest"] - 0.020) < 6e-4)
    check("E4 2D cosine rest 0.779 / 15 ex", "0.779 / 15", f"{e4['cos2d_all']['rest']:.4f} / {e4['cos2d_all']['n_ex_above_0.5']}",
          abs(e4["cos2d_all"]["rest"] - 0.779) < 6e-4 and e4["cos2d_all"]["n_ex_above_0.5"] == 15)
    check("E4 OKS-17 rest 0.593 / 15 ex / pass 35.0 %", "0.593 / 15 / 0.350",
          f"{e4['oks17']['rest']:.4f} / {e4['oks17']['n_ex_above_0.5']} / {e4['oks17']['pass070_rest']:.4f}",
          abs(e4["oks17"]["rest"] - 0.593) < 6e-4 and e4["oks17"]["n_ex_above_0.5"] == 15)
    check("E4 Move Mirror 18 ex, pass 99.5 %", "18 / 0.995", f"{e4['movemirror']['n_ex_above_0.5']} / {e4['movemirror']['pass070_rest']:.4f}",
          e4["movemirror"]["n_ex_above_0.5"] == 18 and abs(e4["movemirror"]["pass070_rest"] - 0.995) < 6e-4)
    check("E4 moving-only counts 6 / 6 / 1", "6 / 6 / 1",
          f"{e4['cos2d_act']['n_ex_above_0.5']} / {e4['cos3d_act']['n_ex_above_0.5']} / {e4['oks_mov']['n_ex_above_0.5']}",
          (e4["cos2d_act"]["n_ex_above_0.5"], e4["cos3d_act"]["n_ex_above_0.5"], e4["oks_mov"]["n_ex_above_0.5"]) == (6, 6, 1))
    lv = e4["posekiosk"]["levels"]
    check("E4 POSEKIOSK 25/50/75 % = 0.155/0.364/0.641, MAE 0.103", "0.155/0.364/0.641/0.103",
          f"{lv[1]:.3f}/{lv[2]:.3f}/{lv[3]:.3f}/{e4['posekiosk']['mae']:.3f}",
          abs(lv[1] - 0.155) < 6e-4 and abs(lv[2] - 0.364) < 6e-4 and abs(lv[3] - 0.641) < 6e-4)
    check("E4 POSEKIOSK goal pass 97.6 %, half 1.3 %", "0.976 / 0.013",
          f"{e4['posekiosk']['pass070_goal']:.4f} / {e4['posekiosk']['pass070_half']:.4f}",
          abs(e4["posekiosk"]["pass070_goal"] - 0.976) < 6e-4 and abs(e4["posekiosk"]["pass070_half"] - 0.013) < 6e-4)
    check("E4 nobc rest 0.028, kernel half 0.187 / MAE 0.199", "0.028 / 0.187 / 0.199",
          f"{e4['posekiosk_nobc']['rest']:.4f} / {e4['posekiosk_kernel']['levels'][2]:.3f} / {e4['posekiosk_kernel']['mae']:.3f}",
          abs(e4["posekiosk_nobc"]["rest"] - 0.028) < 6e-4 and abs(e4["posekiosk_kernel"]["mae"] - 0.199) < 6e-4)
    neck = {e: {m: float(d[m][r0 & (d["exercise"] == e)].mean()) for m in ("cos2d_all", "oks17", "movemirror", "posekiosk")}
            for e in ("neck_side_tilt", "neck_extension_flexion")}
    res["e4"]["neck"] = neck
    check("E4 neck side tilt 2D cos 0.977 / POSEKIOSK 0.041", "0.977 / 0.041",
          f"{neck['neck_side_tilt']['cos2d_all']:.3f} / {neck['neck_side_tilt']['posekiosk']:.3f}",
          abs(neck["neck_side_tilt"]["cos2d_all"] - 0.977) < 6e-4 and abs(neck["neck_side_tilt"]["posekiosk"] - 0.041) < 6e-4)

    # ------------------------------------------------------------------------------------------------- E5
    t = load_csv(IN5 / "trials.csv", strings=("scenario", "sub", "pmodel", "exercise", "leg", "camera", "limb"))
    u = t["u"]
    can = t["can_see"].astype(bool)
    cov = t["coverage"]
    mis_n = mis(t["nogate"], u)
    mis_p = can & mis(t["score"], u)
    can_h = cov > E5.HARD_LO
    mis_h = can_h & mis_n
    names = ["S0_clean", "S1_turned", "S2_dropout", "S3_truncation", "S4_lowconf"]
    allm = np.isin(t["scenario"], names)
    e5: dict = {}
    e5["pooled_trial_weighted"] = {"n": int(allm.sum()), "nogate": float(mis_n[allm].mean()), "shipped": float(mis_p[allm].mean()),
                                   "hard": float(mis_h[allm].mean()), "withheld": float((~can[allm]).mean())}
    per = {}
    for sc in names:
        m = t["scenario"] == sc
        per[sc] = {"n": int(m.sum()), "share_of_pool": float(m.sum() / allm.sum()), "nogate": float(mis_n[m].mean()),
                   "shipped": float(mis_p[m].mean()), "hard": float(mis_h[m].mean()), "withheld": float((~can[m]).mean())}
    e5["per_scenario"] = per
    e5["pooled_equal_weight"] = {k: float(np.mean([per[s][k] for s in names])) for k in ("nogate", "shipped", "hard", "withheld")}
    pw = e5["pooled_trial_weighted"]
    check("E5 misleading no gate / shipped / hard / withheld = 19.4 / 17.0 / 8.4 / 24.9 %", "0.194/0.170/0.084/0.249",
          f"{pw['nogate']:.4f}/{pw['shipped']:.4f}/{pw['hard']:.4f}/{pw['withheld']:.4f}",
          abs(pw["nogate"] - 0.194) < 6e-4 and abs(pw["shipped"] - 0.170) < 6e-4 and abs(pw["hard"] - 0.084) < 6e-4)
    eq = e5["pooled_equal_weight"]
    check("E5 report: 'scenarios are weighted equally in pooled figures'", "equal weights",
          f"trial weights S0..S4 = {[round(per[s]['share_of_pool'], 3) for s in names]}; equal-weight pooled no gate "
          f"{eq['nogate']:.3f}, shipped {eq['shipped']:.3f}, hard {eq['hard']:.3f}", False)
    # random withholding at the same budget
    W = pw["withheld"]
    e5["random_withholding_same_budget"] = float(pw["nogate"] * (1.0 - W))
    # cluster bootstrap (configurations share noise and visitor across u)
    cl = t["cfg"][allm]
    e5["cluster_boot"] = {
        "nogate": cluster_boot_mean(mis_n[allm], cl, seed=3), "hard": cluster_boot_mean(mis_h[allm], cl, seed=3),
        "shipped": cluster_boot_mean(mis_p[allm], cl, seed=3),
        "reduction_hard": cluster_boot_mean(mis_n[allm].astype(float) - mis_h[allm].astype(float), cl, seed=3),
        "reduction_shipped": cluster_boot_mean(mis_n[allm].astype(float) - mis_p[allm].astype(float), cl, seed=3),
        "trial_boot_reduction_hard": boot_mean(mis_n[allm].astype(float) - mis_h[allm].astype(float), seed=11),
    }
    # misleading by progress level
    e5["by_u"] = {str(lv): {"nogate": float(mis_n[allm & (u == lv)].mean()), "hard": float(mis_h[allm & (u == lv)].mean()),
                            "shipped": float(mis_p[allm & (u == lv)].mean()), "withheld": float((~can[allm & (u == lv)]).mean())}
                  for lv in E5.U_LEVELS}
    s0 = t["scenario"] == "S0_clean"
    e5["clean_half_way_misleading_nogate"] = float(mis_n[s0 & (u == 0.5)].mean())
    # Table 4 correction
    s1c = (t["scenario"] == "S1_turned") & ~can
    no_occ = s1c & (t["n_occ_active"] == 0)
    full = no_occ & (t["frac_kp15"] >= 1.0 - 1e-9)
    e5["table4"] = {"closed": int(s1c.sum()), "no_active_hidden": int(no_occ.sum()), "and_count_gate_open": int(full.sum()),
                    "misleading_among_no_active_hidden": int((no_occ & mis_n).sum()),
                    "misleading_among_count_gate_open": int((full & mis_n).sum())}
    tb = e5["table4"]
    check("E5 Table 4: '57 of those 152 ungated numbers were misleading; the other 95 were fine'", "57 of 152",
          f"{tb['misleading_among_count_gate_open']} of {tb['and_count_gate_open']} (57 is of the {tb['no_active_hidden']})",
          tb["misleading_among_count_gate_open"] == 57)

    # AUCs, also inside the drop model and for a heading-check gate
    ok = ~mis_n
    hoff = np.abs(t["heading_off_deg"])
    auc_tab = {}
    for name, sel in (("all S0-S4", allm), ("S1", t["scenario"] == "S1_turned"), ("all, drop model only", allm & (t["pmodel"] == "drop")),
                      ("S1, drop model only", (t["scenario"] == "S1_turned") & (t["pmodel"] == "drop"))):
        auc_tab[name] = {"coverage": C.auc_ci(cov[sel & ok], cov[sel & ~ok], n_boot=300, seed=5),
                         "kp15": C.auc_ci(t["frac_kp15"][sel & ok], t["frac_kp15"][sel & ~ok], n_boot=300, seed=5),
                         "kp50": C.auc_ci(t["frac_kp50"][sel & ok], t["frac_kp50"][sel & ~ok], n_boot=300, seed=5),
                         "neg_abs_heading_offset": C.auc_ci(-hoff[sel & ok], -hoff[sel & ~ok], n_boot=300, seed=5)}
    e5["auc"] = auc_tab
    check("E5 AUC coverage 0.765 / kp15 0.583 / kp50 0.617", "0.765/0.583/0.617",
          f"{auc_tab['all S0-S4']['coverage'][0]:.3f}/{auc_tab['all S0-S4']['kp15'][0]:.3f}/{auc_tab['all S0-S4']['kp50'][0]:.3f}",
          abs(auc_tab["all S0-S4"]["coverage"][0] - 0.765) < 6e-4)

    # trade-off curves at budgets, adding a heading-check gate and its combination with the count gate
    sel = allm

    def curve(disp_list):
        return [(lab, float((~dsp[sel]).mean()), float((dsp[sel] & mis_n[sel]).mean())) for lab, dsp in disp_list]

    cov_c = curve([(f"cov>{th:.3f}", cov > th) for th in [-0.01] + list(np.round(np.arange(0, 0.951, 0.025), 3))])
    kp_c = {c: curve([(f"{c}>={k:.3f}", t[f"frac_{c}"] >= k - 1e-9) for k in np.round(np.arange(0, 1.001, 1 / 17), 4)])
            for c in ("kp15", "kp50")}
    head_c = curve([(f"|hoff|<={H}", hoff <= H) for H in (10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 120, 181)])
    comb_c = curve([(f"kp{c}>={k:.3f}&|hoff|<={H}", (t[f"frac_kp{c}"] >= k - 1e-9) & (hoff <= H))
                    for c in ("15", "50") for k in np.round(np.arange(0, 1.001, 1 / 17), 4)
                    for H in (15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 120, 181)])

    def best(cv, b):
        okc = [c for c in cv if c[1] <= b + 1e-12]
        return min(okc, key=lambda c: (c[2], c[1])) if okc else None

    budgets = {}
    for b in (0.10, 0.20, round(W, 3), 0.30):
        budgets[str(b)] = {"coverage": best(cov_c, b), "kp15": best(kp_c["kp15"], b), "kp50": best(kp_c["kp50"], b),
                           "heading_check": best(head_c, b), "count_and_heading": best(comb_c, b),
                           "random": float(pw["nogate"] * (1 - b))}
    e5["budgets"] = budgets
    # instructions: split by frontal / non-frontal compiled facing
    ins = load_csv(IN5 / "instructions.csv", strings=("scenario", "sub", "pmodel", "exercise", "leg", "camera", "policy"))
    fac = {}
    run5 = json.loads((IN5 / "run_info.json").read_text(encoding="utf-8"))
    for cam, dd in run5["compile_facing_deg"].items():
        for ex, fdeg in dd.items():
            fac[(cam, ex)] = fdeg
    frontal = np.array([abs(fac[(c, e)]) < FRONTAL_TOL_DEG for c, e in zip(ins["camera"], ins["exercise"])])
    itab = {}
    for sc in ("S1_turned", "S3_truncation"):
        for grp, gm in (("frontal facing", frontal), ("non-frontal facing", ~frontal)):
            ent = {}
            for pol in ("as_cued", "turn_only", "step_only", "stay"):
                m = (ins["scenario"] == sc) & (ins["policy"] == pol) & gm
                ent[pol] = {"n": int(m.sum()), "success_r1": float(ins["success_r1"][m].mean()) if m.any() else float("nan"),
                            "success": float(ins["success"][m].mean()) if m.any() else float("nan")}
            itab[f"{sc}|{grp}"] = ent
    e5["instructions_by_facing"] = itab
    res["e5"] = e5
    res["checks"] = checks

    # ------------------------------------------------------------------------------------------------- write
    for out in (out4, out5):
        out.mkdir(parents=True, exist_ok=True)
    C.write_json(out5 / "recompute.json", res)
    lines = ["## Independent recomputation from the saved raw CSVs", "",
             C.md_table(["claim in the record", "claimed", "recomputed", "agrees"],
                        [[a, b, c, "yes" if ok_ else "**no**"] for a, b, c, ok_ in checks]), ""]
    lines += ["## E5 pooled figures: trial-weighted (as in the README) vs one weight per scenario", "",
              C.md_table(["pooling", "misleading, no gate", "shipped soft gate", "hard gate", "withheld"],
                         [["trial-weighted (S1 = 42 %, S2 = 28 %, S0 = S3 = 12 %, S4 = 7 %)", f"{pw['nogate']:.3f}",
                           f"{pw['shipped']:.3f}", f"{pw['hard']:.3f}", f"{pw['withheld']:.3f}"],
                          ["equal weight per scenario", f"{eq['nogate']:.3f}", f"{eq['shipped']:.3f}", f"{eq['hard']:.3f}",
                           f"{eq['withheld']:.3f}"]]), ""]
    cb = e5["cluster_boot"]
    lines += ["## E5 CIs with the configuration as the resampling unit (3 progress levels share one visitor and noise)", "",
              C.md_table(["quantity", "cluster bootstrap", "trial bootstrap (record)"],
                         [["hard-gate reduction", ci_s(cb["reduction_hard"]), ci_s(cb["trial_boot_reduction_hard"])],
                          ["misleading, no gate", ci_s(cb["nogate"]), "[0.188, 0.200]"],
                          ["misleading, hard gate", ci_s(cb["hard"]), "[0.080, 0.088]"],
                          ["shipped reduction", ci_s(cb["reduction_shipped"]), "[0.018, 0.031]"]]), ""]
    body = []
    for b, ent in budgets.items():
        def f(c):
            return "n/a" if c is None else f"{c[2]:.3f} (W {c[1]:.2f})"
        body.append([b, f(ent["coverage"]), f(ent["kp15"]), f(ent["kp50"]), f(ent["heading_check"]),
                     f(ent["count_and_heading"]), f"{ent['random']:.3f}"])
    lines += ["## E5 misleading rate at a withholding budget, with two more comparators", "",
              "heading check = withhold when the visitor's true heading is more than H deg from the planned facing (oracle "
              "heading; Laina / Sword-style orientation check); combined = count gate and heading check together, both "
              "thresholds swept; random = withhold a random share b of trials.", "",
              C.md_table(["budget b", "coverage", "count >= 0.15", "count >= 0.5", "heading check", "count + heading",
                          "random"], body), ""]
    body = []
    for name, ent in auc_tab.items():
        body.append([name, ci_s(ent["coverage"]), ci_s(ent["kp15"]), ci_s(ent["kp50"]), ci_s(ent["neg_abs_heading_offset"])])
    lines += ["## E5 AUC (ungated grade fine vs misleading), including the ideal-detector `drop` model", "",
              C.md_table(["trials", "coverage", "count >= 0.15", "count >= 0.5", "-|heading offset|"], body), ""]
    tb = e5["table4"]
    lines += ["## E5 Table 4 corrected", "",
              f"S1 closures {tb['closed']}; no landmark of a moving segment hidden {tb['no_active_hidden']}; of these, all 17 "
              f"keypoints detected {tb['and_count_gate_open']}. Misleading ungated grades: {tb['misleading_among_no_active_hidden']} "
              f"of the {tb['no_active_hidden']}, but only **{tb['misleading_among_count_gate_open']} of the {tb['and_count_gate_open']}** "
              "(the record says 57 of 152).", ""]
    body = []
    for key, ent in itab.items():
        body.append([key] + [f"{ent[p]['success_r1']:.2f} / {ent[p]['success']:.2f} (n {ent[p]['n']})" for p in ("as_cued", "turn_only", "step_only", "stay")])
    lines += ["## E5 instruction success by compiled facing (1 round / within 3 rounds)", "",
              C.md_table(["closures", "as cued", "turn only", "step only", "stay"], body), ""]
    write_md(out5 / "recompute.md", "E4/E5 verification - recomputation from the saved CSVs", lines)
    return res


# ===================================================================================================== part: e4
STRESS = ("stature_p8", "stature_m8", "depth_far20", "depth_near20", "combo")


def seg_vec(xy: np.ndarray) -> np.ndarray:
    return (xy[SEGMENT_CHILD] - xy[SEGMENT_PARENT]).astype(np.float64)


def signed_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))


def rom2d(obs, start_xy: np.ndarray, goal_xy: np.ndarray, sel: np.ndarray | None) -> tuple[float, int]:
    """Range-of-motion progress in the image (prior-art baseline, see the module docstring)."""
    v, v0, v1 = seg_vec(obs.xy), seg_vec(start_xy), seg_vec(goal_xy)
    cp, cc = obs.conf[SEGMENT_PARENT].astype(np.float64), obs.conf[SEGMENT_CHILD].astype(np.float64)
    ok = ((cp >= C.MIN_CONF) & (cc >= C.MIN_CONF) & (np.linalg.norm(v, axis=1) > 1.0)
          & (np.linalg.norm(v0, axis=1) > 1.0) & (np.linalg.norm(v1, axis=1) > 1.0))
    total = signed_angle(v0, v1)
    exc = np.abs(total)
    ok &= exc > 1e-6
    if sel is not None:
        ok &= sel
    done = signed_angle(v0, v)
    p = np.clip(done / np.where(exc > 1e-9, total, 1.0), 0.0, 1.0)
    w = exc * np.sqrt(cp * cc) * ok
    if w.sum() <= 1e-12:
        return 0.0, 0
    return float((w * p).sum() / w.sum()), int(ok.sum())


def run_config_v(item, report, leg, cam_name, cam_i, ex_i, leg_i, stature_i, draw, variant, u_levels, statures,
                 cfg_id) -> list[dict]:
    """``E4_baseline_correction.run_config`` (copied line for line; reproduction is checked against the saved CSV) plus
    the ``rom2d`` baseline on the same observation and the reviewer's stress variants."""
    camera = C.CAMERAS[cam_name]
    if variant in E4.SENS_VARIANTS:
        v_i = E4.SENS_VARIANTS.index(variant)
    elif variant in STRESS:
        v_i = 50 + STRESS.index(variant)
    else:
        v_i = 99
    rng = C.rng_for(E4.EXP, cam_i, ex_i, leg_i, stature_i, draw, v_i)
    stature = statures[stature_i]
    jitter = 0.06 if variant == "scale_misest" else C.PROPORTION_JITTER
    scale = C.make_scale(stature, rng, jitter)
    compiled = report.compiled
    facing = float(compiled.facing)
    heading = facing + math.radians(rng.uniform(-E4.HEADING_OFFSET_DEG, E4.HEADING_OFFSET_DEG))
    dist = float(rng.uniform(*E4.DIST_RANGE))
    x = float(rng.uniform(-E4.X_RANGE, E4.X_RANGE))
    q0 = np.asarray(compiled.poses[leg.plan.start].pose.quat, dtype=np.float32)
    q1 = np.asarray(compiled.poses[leg.plan.goal].pose.quat, dtype=np.float32)
    gamma = None
    if variant == "nonuniform":
        gamma = np.exp(rng.uniform(math.log(0.5), math.log(2.0), size=q0.shape[0])).astype(np.float32)
    poses = [C.pose_at(q0, q1, u, gamma) for u in u_levels]
    while True:
        root = np.array([x, 0.0, -dist], dtype=np.float32)
        ok = all(C.in_frame(C.projected(q, scale, camera, root, heading), camera) for q in poses + [q0, q1])
        if ok or dist >= E4.DIST_MAX - 1e-6:
            break
        dist = min(dist + 0.1, E4.DIST_MAX)
    frac = {"noise_light": 0.0035, "noise_heavy": 0.014, "combo": 0.014}.get(variant, C.NOISE_FRAC)
    kind = {"t3": "t3", "outliers": "outlier", "combo": "t3"}.get(variant, "gauss")
    claim = 0.5 if variant == "underclaim" else 1.0
    sigma = frac * C.person_px(camera, root, scale.stature_m)
    noise = [C.unit_noise(rng, kind) for _ in range(E4.N_FRAMES)]
    if variant == "bias":
        bias = rng.normal(0.0, 1.0, size=(C.NUM_BASE_LANDMARKS, 2)).astype(np.float32) * (0.01 / frac)
        noise = [z + bias for z in noise]
    if variant == "combo":  # 5 % outliers at 8 SD on top of the t3 noise, plus a fixed per-visitor bias of 1 % of height
        bias = rng.normal(0.0, 1.0, size=(NB, 2)).astype(np.float32) * (0.01 / frac)
        out = []
        for z in noise:
            hit = rng.random(NB) < 0.05
            ang = rng.uniform(0.0, 2.0 * math.pi, size=NB)
            z = np.where(hit[:, None], 8.0 * np.stack((np.cos(ang), np.sin(ang)), axis=1), z).astype(np.float32)
            out.append(z + bias)
        noise = out
    runner_scale = scale
    if variant == "scale_misest":
        runner_scale = BodyScale.default(float(scale.stature_m * (1.0 + np.clip(rng.normal(0.0, 0.03), -0.075, 0.075))))
    elif variant == "stature_p8":
        runner_scale = BodyScale.default(float(scale.stature_m * 1.08))
    elif variant == "stature_m8":
        runner_scale = BodyScale.default(float(scale.stature_m * 0.92))
    elif variant == "combo":
        runner_scale = BodyScale.default(float(scale.stature_m * (1.0 + np.clip(rng.normal(0.0, 0.05), -0.10, 0.10))))
    runner_root = root.copy()
    if variant == "root_err":
        runner_root = root + np.array([rng.normal(0.0, 0.05), 0.0, rng.normal(0.0, 0.05)], dtype=np.float32)
    elif variant == "depth_far20":
        runner_root = root + np.array([0.0, 0.0, -0.20], dtype=np.float32)
    elif variant == "depth_near20":
        runner_root = root + np.array([0.0, 0.0, 0.20], dtype=np.float32)
    visitor = C.Visitor(compiled, runner_scale, camera)

    ref = C.projected(q1, scale, camera, root, heading)
    area = C.coco_area(ref)
    base_clean = C.observation(q0, scale, camera, root, heading, sigma, None)
    lm_goal = pose_landmarks(q1, scale)[0]
    lm_base = pose_landmarks(q0, scale)[0]
    mov = C.moving_keypoints(lm_base, lm_goal, scale.stature_m)
    s0_cos = C.cos2d(base_clean, ref)
    s0_oks = C.oks(base_clean, ref, area)
    ang = pose_distance(q0, q1).astype(np.float64)
    # reviewer additions: oracle start projection, image and 3D excursion per segment
    start_xy = base_clean.xy.copy()
    exc2d = np.abs(signed_angle(seg_vec(start_xy), seg_vec(ref)))
    d0, d1 = seg_vec(lm_base), seg_vec(lm_goal)
    exc3d = np.arccos(np.clip(np.sum(d0 * d1, axis=1) / np.maximum(np.linalg.norm(d0, axis=1) * np.linalg.norm(d1, axis=1), 1e-12), -1, 1))
    sel10 = exc2d >= math.radians(10.0)
    # Without the oracle heading: start and goal projected at the planned facing (the prior art assumes the user faces
    # as instructed); position, proportions and camera still exact.
    start_plan = C.projected(q0, scale, camera, root, facing)
    ref_plan = C.projected(q1, scale, camera, root, facing)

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
        row["rom2d_act"], row["rom2d_act_n"] = rom2d(obs, start_xy, ref, act_mask)
        row["rom2d_sel"], row["rom2d_sel_n"] = rom2d(obs, start_xy, ref, sel10)
        row["rom2d_act_plan"], _ = rom2d(obs, start_plan, ref_plan, act_mask)
        a3 = exc3d[act].sum() if act.any() else 0.0
        row["exc2d_over_exc3d_act"] = float(exc2d[act].sum() / a3) if a3 > 1e-9 else float("nan")
        rows.append(row)
    return rows


ORIG_COLS = ("variant", "cfg", "exercise", "probe", "leg", "leg_index", "returning", "side", "camera", "stature",
             "stature_class", "heading_off_deg", "facing_deg", "dist", "x", "in_frame", "sigma_px", "u", "u_eff", "posekiosk",
             "posekiosk_goal", "posekiosk_nobc", "posekiosk_kernel", "posekiosk_nogate", "A", "A_nobc", "compliance", "coverage", "gate",
             "can_see", "critical", "heading_err_deg", "n_active", "act_fallback", "cos2d_all", "cos2d_act", "cos3d_all",
             "cos3d_act", "oks17", "oks_mov", "n_mov_kp", "movemirror", "cos2d_all_kc", "oks17_kc")
KEY4 = ("variant", "exercise", "leg", "camera", "stature_class", "heading_off_deg", "dist", "x", "u")


@contextlib.contextmanager
def master_seed(seed: int):
    old = C.MASTER_SEED
    C.MASTER_SEED = int(seed)
    try:
        yield
    finally:
        C.MASTER_SEED = old


def e4_grid(items, reports_by_cam, cams, draws, statures, variant, forward_only, cfg0, log, only=None):
    rows = []
    cfg = cfg0
    for cam_name in cams:
        cam_i = list(C.CAMERAS).index(cam_name)
        reports = reports_by_cam[cam_name]
        t0 = time.time()
        for ex_i, it in enumerate(items):  # ex_i is part of the seed: always enumerate the full list
            if only is not None and it.ex.id not in only:
                continue
            if variant not in ("main",) and it.probe:
                continue
            rep = reports[it.ex.id]
            for leg_i, leg in enumerate(C.distinct_legs(rep.compiled, rep)):
                if forward_only and leg.returning:
                    continue
                if leg.returning:
                    n_d = [dr for dr in draws if dr < 6]  # the record draws 6 return-leg configurations
                    u_levels = (0.0, 1.0)
                else:
                    n_d = list(draws)
                    u_levels = E4.U_LEVELS if variant in ("main", "nonuniform") or variant in STRESS else (0.0, 0.5, 1.0)
                for st_i in range(len(statures)):
                    for dr in n_d:
                        cfg += 1
                        rows += run_config_v(it, rep, leg, cam_name, cam_i, ex_i, leg_i, st_i, dr, variant, u_levels,
                                             statures, cfg)
        log(f"    {variant} {cam_name}: {time.time() - t0:.0f} s, {len(rows)} rows")
    return rows, cfg


def e4_metrics(rows: list[dict], metrics: tuple[str, ...]) -> dict:
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    main = (d["probe"] == 0) & (d["returning"] == 0) & (d["in_frame"] == 1)
    u = d["u"].astype(np.float64)
    exs = sorted(set(d["exercise"][main].tolist()))
    out = {"n_rest_trials": int((main & (u == 0)).sum()), "n_exercises": len(exs)}
    levels = sorted(set(u[main].tolist()))
    for m in metrics:
        x = d[m].astype(np.float64)
        r0 = main & (u == 0)
        per = {e: float(x[r0 & (d["exercise"] == e)].mean()) for e in exs if (r0 & (d["exercise"] == e)).any()}
        ent = {"rest": boot_mean(x[r0], seed=1), "n_ex_above_0.5": int(sum(v > 0.5 for v in per.values())),
               "per_exercise_rest": per,
               "levels": {str(lv): float(x[main & (u == lv)].mean()) for lv in levels},
               "mae": boot_mean(np.abs(x[main] - u[main]), seed=1),
               "pass070": {str(lv): float((x[main & (u == lv)] >= 0.7).mean()) for lv in levels},
               "auc_goal_rest": C.auc(x[main & (u == 1)], x[r0])}
        # monotone share per configuration
        if len(levels) == 5:
            sel = np.flatnonzero(main)
            order = sel[np.lexsort((u[sel], d["cfg"][sel]))]
            cids = d["cfg"][order]
            s = x[order]
            mono = []
            i = 0
            while i < order.size:
                j = i
                while j < order.size and cids[j] == cids[i]:
                    j += 1
                if j - i == 5:
                    mono.append(bool(np.all(np.diff(s[i:j]) >= -0.02)))
                i = j
            ent["monotone"] = float(np.mean(mono)) if mono else float("nan")
        out[m] = ent
    return out


def e4_out_of_plane(rows: list[dict], metrics=("posekiosk", "rom2d_act", "rom2d_sel", "rom2d_act_plan", "cos2d_all_kc")) -> dict:
    """Calibration (MAE vs u) and goal pass by how much of the moving segments' 3D excursion shows in the image."""
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    main = (d["probe"] == 0) & (d["returning"] == 0) & (d["in_frame"] == 1)
    u = d["u"].astype(np.float64)
    ratio = d["exc2d_over_exc3d_act"].astype(np.float64)
    # per leg ratio = median over its rows (the image share of the excursion barely changes with the visitor)
    legs = sorted(set(zip(d["exercise"][main].tolist(), d["leg"][main].tolist())))
    leg_ratio = {lg: float(np.nanmedian(ratio[main & (d["exercise"] == lg[0]) & (d["leg"] == lg[1])])) for lg in legs}
    out = {"leg_ratio": {f"{a}|{b}": v for (a, b), v in leg_ratio.items()}}
    bins = (("image share < 0.6 (much motion along the line of sight)", lambda r: r < 0.6),
            ("image share 0.6-0.9", lambda r: 0.6 <= r < 0.9), ("image share >= 0.9", lambda r: r >= 0.9))
    for lab, fn in bins:
        members = [lg for lg, r in leg_ratio.items() if np.isfinite(r) and fn(r)]
        sel = main & np.array([(e, lgx) in members for e, lgx in zip(d["exercise"], d["leg"])])
        ent = {"n_legs": len(members), "legs": [f"{a}|{b}" for a, b in members]}
        for m in metrics:
            x = d[m].astype(np.float64)
            if sel.any():
                ent[m] = {"mae": float(np.abs(x[sel] - u[sel]).mean()), "rest": float(x[sel & (u == 0)].mean()),
                          "half": float(x[sel & (u == 0.5)].mean()), "goal": float(x[sel & (u == 1)].mean()),
                          "goal_pass": float((x[sel & (u == 1)] >= 0.7).mean()), "half_pass": float((x[sel & (u == 0.5)] >= 0.7).mean()),
                          "rest_pass": float((x[sel & (u == 0)] >= 0.7).mean()),
                          "auc_goal_half": C.auc(x[sel & (u == 1)], x[sel & (u == 0.5)])}
        out[lab] = ent
    return out


def part_e4(quick: bool, out: Path, log) -> dict:
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    prov_start = C.posekiosk_snapshot()
    items = C.load_library() + [C.load_probe()]
    only = {"neck_side_tilt", "overhead_reach", "forward_lunge_hold", "probe_wrist_flexion"} if quick else None
    cams_all = ("P18_15", "P20_20", "P22_28", "L19_20")
    reports_by_cam = {c: C.compile_items(items, C.CAMERAS[c]) for c in cams_all}
    summary: dict = {}
    metrics = ("posekiosk", "posekiosk_nogate", "cos2d_all", "cos2d_act", "oks17", "oks_mov", "cos2d_all_kc", "oks17_kc",
               "rom2d_act", "rom2d_sel", "rom2d_act_plan")

    # 1) reproduction of saved rows (original seed)
    rep_draws = (0,) if quick else (0, 1)
    rep_rows, cfg = e4_grid(items, reports_by_cam, ("P20_20",), rep_draws, C.STATURES, "main", False, 0, log, only)
    saved = load_csv(IN4 / "trials_main.csv")["_raw"]
    idx = {tuple(r[k] for k in KEY4): r for r in saved}
    n_match = n_rows = 0
    mism = []
    for r in rep_rows:
        key = tuple(fmt(r[k]) for k in KEY4)
        s = idx.get(key)
        if s is None:
            mism.append({"key": key, "problem": "row not found in saved CSV"})
            continue
        n_rows += 1
        bad = [k for k in ORIG_COLS if k != "cfg" and fmt(r[k]) != s[k]]
        if bad:
            mism.append({"key": key, "columns": bad[:8]})
        else:
            n_match += 1
    summary["reproduction"] = {"rows_resimulated": len(rep_rows), "rows_found": n_rows, "rows_identical": n_match,
                               "mismatches": mism[:20], "n_mismatches": len(mism)}
    log(f"  E4 reproduction: {n_match} of {len(rep_rows)} rows identical to the saved CSV")
    summary["repro_set_metrics"] = e4_metrics(rep_rows, metrics)

    # 2) new master seed on the other three cameras
    with master_seed(NEW_SEED):
        ns_cams = ("P22_28",) if quick else ("P18_15", "P22_28", "L19_20")
        ns_rows, cfg = e4_grid(items, reports_by_cam, ns_cams, (0,) if quick else (0, 1, 2), C.STATURES, "main", True,
                               cfg, log, only)
    for r in ns_rows:
        r["variant"] = "main_seed2"
    summary["new_seed_metrics"] = e4_metrics(ns_rows, metrics)
    both = [r for r in rep_rows if r["returning"] == 0] + ns_rows
    summary["out_of_plane"] = e4_out_of_plane(both)
    summary["combined_metrics"] = e4_metrics(both, metrics)

    # 3) stress variants (P20_20, statures 1.60 / 1.75)
    st_rows = []
    for var in (STRESS[:1] if quick else STRESS):
        rows_v, cfg = e4_grid(items, reports_by_cam, ("P20_20",), (1000, 1001) if quick else tuple(range(1000, 1008)),
                              (1.60, 1.75), var, True, cfg, log, only)
        st_rows += rows_v
        summary.setdefault("stress", {})[var] = e4_metrics(rows_v, metrics)
    allrows = rep_rows + ns_rows + st_rows
    C.write_csv(out / "verify_e4_trials.csv", allrows)
    prov_end = C.posekiosk_snapshot()
    summary["run"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
                      "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t_start, 1),
                      "quick": quick, "environment": C.environment(),
                      "posekiosk_sha256": {k: v["sha256"] for k, v in prov_start.items()},
                      "posekiosk_changed_during_run": C.snapshot_changes(prov_start, prov_end),
                      "library": [{"file": f["file"], "sha256": f["sha256"]} for f in C.library_state()],
                      "harness_sha256": C.harness_file_hashes([Path(__file__), Path(C.__file__), Path(E4.__file__), Path(E5.__file__)])}
    C.write_json(out / "verify_e4.json", summary)
    e4_report(summary, out)
    log(f"  E4 verification done in {time.time() - t_start:.0f} s")
    return summary


def e4_report(s: dict, out: Path) -> None:
    lines = []
    rp = s["reproduction"]
    lines += ["## Reproduction of the saved main grid", "",
              f"{rp['rows_identical']} of {rp['rows_resimulated']} re-simulated rows (camera P20_20, draws "
              f"{'0' if s['run']['quick'] else '0-1'}, all exercises, statures, forward and return legs) are identical, cell "
              f"for cell at the CSV's 6 significant digits, to `trials_main.csv`; mismatches: {rp['n_mismatches']}.", ""]

    def tab(mset, title):
        body = []
        for m in ("posekiosk", "rom2d_act", "rom2d_sel", "rom2d_act_plan", "cos2d_all_kc", "oks17_kc", "cos2d_all", "cos2d_act",
                  "oks17", "oks_mov"):
            if m not in mset:
                continue
            e = mset[m]
            lv = e["levels"]
            pp = e["pass070"]
            body.append([m, ci_s(e["rest"]), e["n_ex_above_0.5"], " / ".join(f"{lv[k]:.3f}" for k in sorted(lv, key=float)),
                         ci_s(e["mae"]), f"{e.get('monotone', float('nan')):.3f}",
                         f"{pp.get('0.0', float('nan')):.3f} / {pp.get('0.5', float('nan')):.3f} / {pp.get('1.0', float('nan')):.3f}",
                         f"{e['auc_goal_rest']:.3f}"])
        return [f"## {title}", "", f"n rest trials = {mset['n_rest_trials']}, exercises = {mset['n_exercises']}", "",
                C.md_table(["metric", "rest [95% CI]", "ex. > 0.5", "mean at u = 0 / .25 / .5 / .75 / 1", "MAE vs u",
                            "monotone", "pass@0.70 rest / half / goal", "AUC goal/rest"], body), ""]

    lines += tab(s["combined_metrics"], "Range-of-motion progress (rom2d, Sword / USC style) against POSEKIOSK on the same "
                                        "observations (reproduction set + new seed, forward legs)")
    lines += tab(s["new_seed_metrics"], f"New master seed {NEW_SEED} (cameras P18_15, P22_28, L19_20)")
    oop = s["out_of_plane"]
    body = []
    for lab, ent in oop.items():
        if lab == "leg_ratio":
            continue
        for m in ("posekiosk", "rom2d_act", "rom2d_sel", "rom2d_act_plan", "cos2d_all_kc"):
            if m in ent:
                e = ent[m]
                body.append([lab, ent["n_legs"], m, f"{e['rest']:.3f}", f"{e['half']:.3f}", f"{e['goal']:.3f}", f"{e['mae']:.3f}",
                             f"{e['rest_pass']:.3f} / {e['half_pass']:.3f} / {e['goal_pass']:.3f}", f"{e['auc_goal_half']:.3f}"])
    lines += ["## Where the motion runs along the line of sight", "",
              "Legs grouped by the share of their moving segments' 3D excursion that shows as image-angle excursion at the "
              "visitor's heading (sum of image angles / sum of 3D angles, median over the leg's trials).", "",
              C.md_table(["legs", "n legs", "metric", "rest", "half", "goal", "MAE vs u", "pass@0.70 rest / half / goal",
                          "AUC goal/half"], body), ""]
    body = []
    for var, mset in s.get("stress", {}).items():
        for m in ("posekiosk", "rom2d_act", "rom2d_act_plan", "cos2d_all", "oks17"):
            e = mset[m]
            lv = e["levels"]
            body.append([var, m, f"{e['rest'][0]:.3f}", e["n_ex_above_0.5"], f"{lv.get('0.5', float('nan')):.3f}",
                         f"{lv.get('1.0', float('nan')):.3f}", f"{e['pass070'].get('1.0', float('nan')):.3f}",
                         f"{e['pass070'].get('0.0', float('nan')):.3f}", f"{e['auc_goal_rest']:.3f}"])
    lines += ["## Harder mismatch variants (camera P20_20, statures 1.60 / 1.75, forward legs)", "",
              "stature_p8 / _m8: runner told default proportions at a stature 8 % too large / small; depth_far20 / "
              "_near20: runner's floor point 0.20 m too far / near; combo: Student-t noise at 1.4 % of height + 5 % "
              "outliers at 8 SD + fixed 1 % landmark bias + stature N(0, 5 %) with default proportions.", "",
              C.md_table(["variant", "metric", "rest", "ex. > 0.5", "half", "goal", "pass@0.70 goal", "pass@0.70 rest",
                          "AUC goal/rest"], body), ""]
    write_md(out / "verify_e4.md", "E4 verification - re-simulation (reviewer, 2026-11-15)", lines)


# ===================================================================================================== part: e5
NOGATE_PARAMS = RunnerParams(prebuild=False, grade=GradeParams(gate_lo=-2.0, gate_hi=-1.0))
HARD_PARAMS = RunnerParams(prebuild=False, grade=GradeParams(gate_hi=GradeParams().gate_lo + 1e-4))
CAM_POLICIES = ("face_camera", "turn_only_camera")
KEY5 = ("scenario", "sub", "pmodel", "exercise", "leg", "camera", "stature", "dist", "x", "heading_deg", "u")
ORIG5 = ("score", "nogate", "A", "C", "coverage", "gate", "can_see", "critical", "facing_ok", "fit", "heading_err_deg",
         "n_active", "n_occluded", "n_out_of_frame", "n_dropped", "n_lowconf", "frac_kp15", "frac_kp50", "n_occ_active")


def act_landmarks(active: np.ndarray) -> np.ndarray:
    act_lm = np.zeros(NB, dtype=bool)
    for s in np.flatnonzero(active):
        for lm in (int(SEGMENT_PARENT[s]), int(SEGMENT_CHILD[s])):
            if lm < NB:
                act_lm[lm] = True
            else:
                act_lm[DERIVED_PAIRS[lm - NB]] = True
    return act_lm


def score_multi(st, visitors, leg, q, dist, heading, pert, rng, movkp):
    """``E5_coverage_gate.score`` on the shipped runner (identical frames), plus the ungated and hard-gate product
    runners and the reviewer's count signals on the same frames."""
    root = np.array([st.x, 0.0, -dist], dtype=np.float32)
    frames, info = E5.observe(st, q, root, heading, pert, rng)
    res = visitors["shipped"].evaluate(leg, frames, root, ablations=("nogate",))
    res_ng = visitors["nogate"].evaluate(leg, frames, root, ablations=False)
    res_h = visitors["hard"].evaluate(leg, frames, root, ablations=False)
    act_lm = act_landmarks(res.active)
    info["n_occ_active"] = int((info["occl_mask"] & act_lm).sum())
    del info["occl_mask"]
    conf = frames[-1].conf
    pa = act_lm & C.PROVIDED
    info["frac_act15"] = float((conf[:NB][pa] >= 0.15).mean()) if pa.any() else 1.0
    info["frac_act50"] = float((conf[:NB][pa] >= 0.50).mean()) if pa.any() else 1.0
    cm = conf[C.COCO_IDX]
    info["frac_mov15"] = float((cm[movkp] >= 0.15).mean()) if movkp.any() else 1.0
    info["frac_mov50"] = float((cm[movkp] >= 0.50).mean()) if movkp.any() else 1.0
    info["nogate_live"] = float(res_ng.score)
    info["hard_live"] = float(res_h.score)
    info["hard_can_see"] = int(res_h.can_see)
    return res, info


def instruct_camera(st, visitor, leg, q, u, res0, row0, *keys) -> list[dict]:
    """Generic prior-art instruction, no compiled facing: 'face the camera and step back' / 'turn to the camera'."""
    out = []
    for k, policy in enumerate(CAM_POLICIES):
        rng = C.rng_for(E5.EXP, *keys, 3, int(u * 4), 10 + k)
        dist, heading = st.dist, st.heading
        rounds = 1 if policy == "turn_only_camera" else E5.MAX_ROUNDS
        res = res0
        success_r1 = False
        r = 0
        for r in range(1, rounds + 1):
            if policy == "face_camera":
                dist = min(dist + E5.STEP_M, E5.DIST_CAP)
            heading = math.radians(rng.normal(0.0, E5.TURN_SD_DEG))
            pert = st.draw_perturbation(rng)
            res, _ = E5.score(st, visitor, leg, q, dist, heading, pert, rng)
            if r == 1:
                success_r1 = res.can_see
            if res.can_see:
                break
        out.append({"cfg": row0["cfg"], "scenario": row0["scenario"], "sub": row0["sub"], "pmodel": row0["pmodel"],
                    "exercise": row0["exercise"], "leg": row0["leg"], "camera": row0["camera"], "u": u, "policy": policy,
                    "facing_cue_before": int(not res0.facing_ok), "turned": 1, "coverage_before": res0.coverage,
                    "success_r1": int(success_r1), "success": int(res.can_see), "rounds": r,
                    "coverage_after": res.coverage, "full_after": int(res.coverage >= 0.70), "score_after": res.score,
                    "useful_after": int(bool(res.can_see) and not bool(mis(np.array([res.score]), np.array([u]))[0])),
                    "dist_after": round(dist, 2), "heading_after_deg": round(math.degrees(heading), 1)})
    return out


@contextlib.contextmanager
def bulky_body(factor: float):
    """Synthetic occlusion from a body whose capsules are ``factor`` x the product's (compiler unchanged)."""
    orig = C.actual_visibility

    def patched(q, scale, camera, root, heading):
        pos, _, lm = grounded_joints(q, scale)
        prims = body_primitives(pos, lm, scale)
        prims = prims._replace(radius=(np.asarray(prims.radius) * factor).astype(np.float32))
        eye_b = rot_y(float(heading)).T.astype(np.float64) @ (camera.centre_w.astype(np.float64)
                                                              - np.asarray(root, dtype=np.float64))
        return landmark_visibility(lm, prims, eye_b, softness=DEFAULT_SOFTNESS * scale.stature_m)

    C.actual_visibility = patched
    try:
        yield
    finally:
        C.actual_visibility = orig


def e5_loop(items, reports_by_cam, scen_draws: dict, tag: str, pmodels_sel=None, instr_scen=(), log=print,
            cfg0: int = 0, only=None):
    rows, instr = [], []
    cams = list(C.CAMERAS)
    cfg = cfg0
    for sc_i, scen in enumerate(E5.SCENARIOS):
        if scen not in scen_draws:
            continue
        t0 = time.time()
        subs = E5.SCENARIOS[scen]
        pmodels = E5.PERCEPTION_FOR.get(scen, E5.PERCEPTION)
        for ex_i, it in enumerate(items):  # ex_i is part of the seed: always enumerate the full list
            if only is not None and it.ex.id not in only:
                continue
            for sub_i, sub in enumerate(subs):
                for p_i, pm in enumerate(pmodels):
                    if pmodels_sel and pm not in pmodels_sel:
                        continue
                    for dr in scen_draws[scen]:
                        rng = C.rng_for(E5.EXP, sc_i, ex_i, sub_i, p_i, dr)
                        cam_name = cams[int(rng.integers(0, len(cams)))]
                        rep = reports_by_cam[cam_name][it.ex.id]
                        compiled = rep.compiled
                        legs = [lg for lg in C.distinct_legs(compiled, rep) if not lg.returning]
                        stature = float(C.STATURES[int(rng.integers(0, len(C.STATURES)))])
                        st = E5.Setup(scen, sub, pm, rng, compiled, cam_name, stature)
                        visitors = {"shipped": C.Visitor(compiled, st.scale, st.camera),
                                    "nogate": C.Visitor(compiled, st.scale, st.camera, NOGATE_PARAMS),
                                    "hard": C.Visitor(compiled, st.scale, st.camera, HARD_PARAMS)}
                        for leg_i, leg in enumerate(legs):
                            cfg += 1
                            pert0 = st.draw_perturbation(C.rng_for(E5.EXP, sc_i, ex_i, sub_i, p_i, dr, leg_i, 1))
                            q0 = np.asarray(compiled.poses[leg.plan.start].pose.quat, dtype=np.float32)
                            q1 = np.asarray(compiled.poses[leg.plan.goal].pose.quat, dtype=np.float32)
                            movkp = C.moving_keypoints(pose_landmarks(q0, st.scale)[0], pose_landmarks(q1, st.scale)[0],
                                                       st.scale.stature_m)
                            for u in E5.U_LEVELS:
                                q = C.pose_at(q0, q1, u)
                                frng = C.rng_for(E5.EXP, sc_i, ex_i, sub_i, p_i, dr, leg_i, 2)
                                res, info = score_multi(st, visitors, leg, q, st.dist, st.heading, pert0, frng, movkp)
                                row = {
                                    "tag": tag, "cfg": cfg, "scenario": scen, "sub": str(sub), "pmodel": pm,
                                    "exercise": it.ex.id, "leg": leg.leg_id, "camera": cam_name,
                                    "stature": round(st.scale.stature_m, 4), "dist": round(st.dist, 3),
                                    "x": round(st.x, 3), "heading_deg": round(math.degrees(st.heading), 2),
                                    "facing_deg": round(math.degrees(st.facing), 1),
                                    "heading_off_deg": round(math.degrees(math.atan2(math.sin(st.heading - st.facing),
                                                                                     math.cos(st.heading - st.facing))), 2),
                                    "u": u, "score": res.score, "nogate": res.extra["nogate"],
                                    "A": res.achievement, "C": res.compliance, "coverage": res.coverage,
                                    "gate": res.gate, "can_see": int(res.can_see), "critical": int(res.critical),
                                    "facing_ok": int(res.facing_ok), "fit": res.fit,
                                    "heading_err_deg": round(math.degrees(math.atan2(math.sin(res.heading - st.heading),
                                                                                     math.cos(res.heading - st.heading))), 2),
                                    "n_active": int(res.active.sum()), **info, "limb": pert0.get("limb", ""),
                                    "n_movkp": int(movkp.sum()),
                                }
                                rows.append(row)
                                if (not res.can_see) and scen in instr_scen:
                                    keys = (sc_i, ex_i, sub_i, p_i, dr, leg_i)
                                    instr += [dict(r, tag=tag) for r in E5.instruct(st, visitors["shipped"], leg, q, u, res, row, *keys)]
                                    instr += [dict(r, tag=tag) for r in instruct_camera(st, visitors["shipped"], leg, q, u, res, row, *keys)]
        log(f"    {tag} {scen}: {time.time() - t0:.0f} s, {len(rows)} rows, {len(instr)} instruction rows")
    return rows, instr, cfg


def e5_analyse(rows: list[dict], instr: list[dict], frontal_of) -> dict:
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    u = d["u"].astype(np.float64)
    can = d["can_see"].astype(bool)
    cov = d["coverage"].astype(np.float64)
    out: dict = {}
    names = ["S0_clean", "S1_turned", "S2_dropout", "S3_truncation", "S4_lowconf"]
    lab_goal = mis(d["nogate"], u)  # the record's label: grade at the goal sample, gate off
    lab_live = mis(d["nogate_live"], u)  # consistent label: product live score with the gate off
    hard_rec = (cov > E5.HARD_LO) & lab_goal
    hard_prod = d["hard_can_see"].astype(bool) & mis(d["hard_live"], u)
    shipped = can & mis(d["score"], u)
    for grp, sel in [(sc, d["scenario"] == sc) for sc in names] + [("pooled S0-S4", np.isin(d["scenario"], names))]:
        if not sel.any():
            continue
        g = sel & (u == 1)
        out[grp] = {
            "n": int(sel.sum()),
            "misleading_nogate_goal_sample (record)": boot_mean(lab_goal[sel], seed=2),
            "misleading_nogate_live (product runner, gate off)": boot_mean(lab_live[sel], seed=2),
            "misleading_hard (record emulation)": boot_mean(hard_rec[sel], seed=2),
            "misleading_hard (product runner, gate_hi = gate_lo + 1e-4)": boot_mean(hard_prod[sel], seed=2),
            "misleading_shipped": boot_mean(shipped[sel], seed=2),
            "withheld": float((~can[sel]).mean()),
            "false_fail_goal_nogate_goal_sample": float((d["nogate"][g] < 0.7).mean()) if g.any() else float("nan"),
            "false_fail_goal_nogate_live": float((d["nogate_live"][g] < 0.7).mean()) if g.any() else float("nan"),
            "max_abs_nogate_live_minus_goal_sample": float(np.abs(d["nogate_live"][sel] - d["nogate"][sel]).max()),
            "hard_can_see_equals_shipped_can_see": float((d["hard_can_see"][sel].astype(bool) == can[sel]).mean()),
        }
    # gating signals: AUCs with both labels; best misleading rate at budgets
    sigs = {"coverage": cov, "count_all17_c15": d["frac_kp15"], "count_all17_c50": d["frac_kp50"],
            "count_active_c15": d["frac_act15"], "count_active_c50": d["frac_act50"],
            "count_movingCOCO_c15": d["frac_mov15"], "count_movingCOCO_c50": d["frac_mov50"]}
    pool = np.isin(d["scenario"], names)
    for lab_name, lab in (("record label (goal sample)", lab_goal), ("consistent label (live, gate off)", lab_live)):
        ent = {}
        for grp, sel in (("pooled S0-S4", pool), ("S1_turned", d["scenario"] == "S1_turned"),
                         ("S2_dropout", d["scenario"] == "S2_dropout"), ("S3_truncation", d["scenario"] == "S3_truncation")):
            if not sel.any():
                continue
            ok = ~lab
            e = {}
            for sname, v in sigs.items():
                v = np.asarray(v, dtype=np.float64)
                e[f"auc_{sname}"] = C.auc_ci(v[sel & ok], v[sel & ~ok], n_boot=300, seed=4)
            # budgets
            ladder = [-0.01] + list(np.round(np.arange(0.0, 1.001, 0.025), 3)) + list(np.round(np.arange(0, 1.001, 1 / 17), 4))
            budgets = {}
            for b in (0.10, 0.20, 0.25, 0.30):
                bb = {}
                for sname, v in sigs.items():
                    v = np.asarray(v, dtype=np.float64)
                    best = None
                    for thr in sorted(set(ladder)):
                        disp = (v[sel] > thr) if sname == "coverage" else (v[sel] >= thr - 1e-9)
                        w = float((~disp).mean())
                        m = float((disp & lab[sel]).mean())
                        if w <= b + 1e-12 and (best is None or (m, w) < (best[0], best[1])):
                            best = (m, w, float(thr))
                    bb[sname] = best
                bb["random"] = float(lab[sel].mean() * (1 - b))
                budgets[str(b)] = bb
            e["budgets"] = budgets
            ent[grp] = e
        out[f"signals | {lab_name}"] = ent
    # instructions
    if instr:
        e = {k: np.array([r[k] for r in instr]) for k in instr[0]}
        fr = np.array([frontal_of(c, x) for c, x in zip(e["camera"], e["exercise"])])
        itab = {}
        for sc in sorted(set(e["scenario"].tolist())):
            for grp, gm in (("all", np.ones(fr.size, dtype=bool)), ("frontal facing", fr), ("non-frontal facing", ~fr)):
                ent = {}
                for pol in E5.POLICIES + CAM_POLICIES:
                    m = (e["scenario"] == sc) & (e["policy"] == pol) & gm
                    if m.any():
                        ent[pol] = {"n": int(m.sum()), "success_r1": boot_mean(e["success_r1"][m].astype(float), seed=6),
                                    "success": boot_mean(e["success"][m].astype(float), seed=6),
                                    "useful_after": float(e["useful_after"][m].mean())}
                # paired differences on the same closures
                for a_, b_ in (("as_cued", "face_camera"), ("turn_only", "turn_only_camera")):
                    ma = (e["scenario"] == sc) & (e["policy"] == a_) & gm
                    mb = (e["scenario"] == sc) & (e["policy"] == b_) & gm
                    if ma.any() and ma.sum() == mb.sum():
                        ka = np.lexsort((e["u"][ma], e["leg"][ma], e["cfg"][ma]))
                        kb = np.lexsort((e["u"][mb], e["leg"][mb], e["cfg"][mb]))
                        sa = e["success"][ma][ka].astype(float)
                        sb = e["success"][mb][kb].astype(float)
                        ent[f"{a_}_minus_{b_}"] = boot_mean(sa - sb, seed=6)
                itab[f"{sc}|{grp}"] = ent
        out["instructions"] = itab
    return out


def compare_saved_e5(rows: list[dict], instr: list[dict]) -> dict:
    saved = load_csv(IN5 / "trials.csv")["_raw"]
    idx = {tuple(r[k] for k in KEY5): r for r in saved}
    n_id = 0
    mism = []
    my2saved: dict = {}  # reviewer's configuration id -> the record's configuration id (same visitor and leg)
    for r in rows:
        s = idx.get(tuple(fmt(r[k]) for k in KEY5))
        if s is None:
            mism.append({"key": [fmt(r[k]) for k in KEY5], "problem": "not found"})
            continue
        my2saved[r["cfg"]] = s["cfg"]
        bad = [k for k in ORIG5 if fmt(r[k]) != s[k]]
        if bad:
            mism.append({"key": [fmt(r[k]) for k in KEY5], "columns": bad})
        else:
            n_id += 1
    out = {"rows": len(rows), "identical": n_id, "n_mismatches": len(mism), "mismatches": mism[:20]}
    if instr:
        saved_i = load_csv(IN5 / "instructions.csv")["_raw"]
        ik = ("cfg", "u", "policy")
        idx_i = {tuple(r[k] for k in ik): r for r in saved_i}
        n_i = n_ok = 0
        bad_i = []
        for r in instr:
            if r["policy"] not in E5.POLICIES:
                continue
            n_i += 1
            s = idx_i.get((my2saved.get(r["cfg"], "?"), fmt(r["u"]), r["policy"]))
            cols = ("coverage_before", "facing_cue_before", "turned", "success_r1", "success", "rounds", "coverage_after",
                    "score_after", "dist_after", "heading_after_deg")
            if s is not None and all(fmt(r[k]) == s[k] for k in cols):
                n_ok += 1
            elif len(bad_i) < 10:
                bad_i.append({"cfg": r["cfg"], "u": r["u"], "policy": r["policy"], "found": s is not None})
        out["instruction_rows"] = n_i
        out["instruction_rows_identical"] = n_ok
        out["instruction_mismatches"] = bad_i
    return out


def part_e5(quick: bool, out: Path, log, which: str = "e5") -> dict:
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    prov_start = C.posekiosk_snapshot()
    items = C.load_library()
    only = {"neck_side_tilt", "forward_lunge_hold", "standing_quad_stretch"} if quick else None
    reports_by_cam = {c: C.compile_items(items, C.CAMERAS[c]) for c in C.CAMERAS}
    fac = {(c, ex): float(math.degrees(r.compiled.facing)) for c, reps in reports_by_cam.items() for ex, r in reps.items()}

    def frontal_of(cam, ex):
        return abs(fac[(cam, ex)]) < FRONTAL_TOL_DEG

    # self-check of the occlusion patch: factor 1 must reproduce the product's visibility exactly
    it0 = items[0]
    rep0 = reports_by_cam["P20_20"][it0.ex.id]
    q_chk = np.asarray(rep0.compiled.poses[C.distinct_legs(rep0.compiled, rep0)[0].plan.goal].pose.quat, dtype=np.float32)
    sc_chk = C.make_scale(1.7, C.rng_for(999, 2), 0.0)
    root_chk = np.array([0.1, 0.0, -2.4], dtype=np.float32)
    v_ref = C.actual_visibility(q_chk, sc_chk, C.CAMERAS["P20_20"], root_chk, 1.0)
    with bulky_body(1.0):
        v_one = C.actual_visibility(q_chk, sc_chk, C.CAMERAS["P20_20"], root_chk, 1.0)
    with bulky_body(1.3):
        v_bulk = C.actual_visibility(q_chk, sc_chk, C.CAMERAS["P20_20"], root_chk, 1.0)
    assert np.allclose(v_ref, v_one), "occlusion patch with factor 1 differs from the product"
    summary: dict = {"occlusion_patch_check": {"factor1_max_abs_diff": float(np.abs(v_ref - v_one).max()),
                                               "factor1.3_hidden_landmarks": int((v_bulk[:NB] < 0.5).sum()),
                                               "factor1_hidden_landmarks": int((v_ref[:NB] < 0.5).sum())}}
    rows_all, instr_all = [], []
    if which == "e5":
        draws = {sc: (0,) for sc in ("S0_clean", "S1_turned", "S2_dropout", "S3_truncation", "S4_lowconf")}
        if quick:
            draws = {"S1_turned": (0,), "S3_truncation": (0,)}
        rows, instr, _ = e5_loop(items, reports_by_cam, draws, "repro", None, ("S1_turned", "S3_truncation"), log,
                                 only=only)
        summary["reproduction"] = compare_saved_e5(rows, instr)
        log(f"  E5 reproduction: {summary['reproduction']['identical']} of {len(rows)} rows identical; instructions "
            f"{summary['reproduction'].get('instruction_rows_identical')} of {summary['reproduction'].get('instruction_rows')}")
        summary["repro_analysis"] = e5_analyse(rows, instr, frontal_of)
        rows_all += rows
        instr_all += instr
    else:
        # occlusion-model mismatch: S1, draw 1, a body 1.3 x thicker than the compiler's
        pms = ("drop", "hall_prior") if not quick else ("drop",)
        with bulky_body(1.3):
            rows, instr, _ = e5_loop(items, reports_by_cam, {"S1_turned": (1,)}, "bulky1.3", pms, ("S1_turned",), log,
                                     cfg0=100000, only=only)
        summary["bulky_analysis"] = e5_analyse(rows, instr, frontal_of)
        rows_all += rows
        instr_all += instr
        rows_b, _, _ = e5_loop(items, reports_by_cam, {"S1_turned": (1,)}, "bulky_reference", pms, (), log, cfg0=150000,
                               only=only)
        summary["bulky_reference_analysis"] = e5_analyse(rows_b, [], frontal_of)
        summary["bulky_reference_reproduction"] = compare_saved_e5(rows_b, [])
        rows_all += rows_b
        # new master seed: S1 and S2, draw 0
        with master_seed(NEW_SEED):
            rows_s, instr_s, _ = e5_loop(items, reports_by_cam, {"S1_turned": (0,), "S2_dropout": (0,)} if not quick
                                         else {"S1_turned": (0,)}, "seed2", None, ("S1_turned",), log, cfg0=200000,
                                         only=only)
        summary["seed2_analysis"] = e5_analyse(rows_s, instr_s, frontal_of)
        rows_all += rows_s
        instr_all += instr_s
    C.write_csv(out / f"verify_{which}_trials.csv", rows_all)
    C.write_csv(out / f"verify_{which}_instructions.csv", instr_all)
    prov_end = C.posekiosk_snapshot()
    summary["run"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
                      "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t_start, 1),
                      "quick": quick, "environment": C.environment(),
                      "posekiosk_sha256": {k: v["sha256"] for k, v in prov_start.items()},
                      "posekiosk_changed_during_run": C.snapshot_changes(prov_start, prov_end),
                      "library": [{"file": f["file"], "sha256": f["sha256"]} for f in C.library_state()],
                      "harness_sha256": C.harness_file_hashes([Path(__file__), Path(C.__file__), Path(E4.__file__), Path(E5.__file__)])}
    C.write_json(out / f"verify_{which}.json", summary)
    e5_report(summary, out, which)
    log(f"  E5 verification ({which}) done in {time.time() - t_start:.0f} s")
    return summary


def e5_report(s: dict, out: Path, which: str) -> None:
    lines = []
    if "reproduction" in s:
        rp = s["reproduction"]
        lines += ["## Reproduction of the saved grid (draw 0 of every main scenario, original seeds)", "",
                  f"Trials: {rp['identical']} of {rp['rows']} identical to `trials.csv` (columns {', '.join(ORIG5)}); "
                  f"mismatches {rp['n_mismatches']}. Instruction rows of the record's four policies: "
                  f"{rp.get('instruction_rows_identical')} of {rp.get('instruction_rows')} identical.", ""]
    for key, title in (("repro_analysis", "Re-simulated draw-0 set"), ("bulky_analysis", "S1 with a body 1.3 x thicker than the compiler's"),
                       ("bulky_reference_analysis", "S1 same configurations, product body (reference for the row above)"),
                       ("seed2_analysis", f"New master seed {NEW_SEED}")):
        if key not in s:
            continue
        a = s[key]
        body = []
        for grp, ent in a.items():
            if grp.startswith("signals") or grp == "instructions":
                continue
            body.append([grp, ent["n"], ci_s(ent["misleading_nogate_goal_sample (record)"]),
                         ci_s(ent["misleading_nogate_live (product runner, gate off)"]),
                         ci_s(ent["misleading_hard (record emulation)"]),
                         ci_s(ent["misleading_hard (product runner, gate_hi = gate_lo + 1e-4)"]),
                         ci_s(ent["misleading_shipped"]), f"{ent['withheld']:.3f}",
                         f"{ent['false_fail_goal_nogate_goal_sample']:.3f} / {ent['false_fail_goal_nogate_live']:.3f}"])
        lines += [f"## {title}: misleading rates", "",
                  C.md_table(["trials", "n", "no gate (record: goal sample)", "no gate (product live)",
                              "hard (record emulation)", "hard (product)", "shipped", "withheld",
                              "false fail at goal, no gate: goal sample / live"], body), ""]
        for lab in ("record label (goal sample)", "consistent label (live, gate off)"):
            sig = a.get(f"signals | {lab}")
            if not sig:
                continue
            body = []
            for grp, e in sig.items():
                row = [grp]
                for sname in ("coverage", "count_all17_c15", "count_all17_c50", "count_active_c15", "count_active_c50",
                              "count_movingCOCO_c15", "count_movingCOCO_c50"):
                    row.append(f"{e[f'auc_{sname}'][0]:.3f}")
                body.append(row)
            lines += [f"AUC of each gating signal, label = {lab}:", "",
                      C.md_table(["trials", "coverage", "all17 c.15", "all17 c.5", "active c.15", "active c.5",
                                  "moving COCO c.15", "moving COCO c.5"], body), ""]
            body = []
            for grp, e in sig.items():
                for b, bb in e["budgets"].items():
                    row = [grp, b]
                    for sname in ("coverage", "count_all17_c15", "count_all17_c50", "count_active_c15", "count_active_c50",
                                  "count_movingCOCO_c15", "count_movingCOCO_c50"):
                        c = bb[sname]
                        row.append("n/a" if c is None else f"{c[0]:.3f} (W {c[1]:.2f})")
                    row.append(f"{bb['random']:.3f}")
                    body.append(row)
            lines += [f"Lowest misleading rate within a withholding budget, label = {lab}:", "",
                      C.md_table(["trials", "budget", "coverage", "all17 c.15", "all17 c.5", "active c.15", "active c.5",
                                  "moving COCO c.15", "moving COCO c.5", "random"], body), ""]
        if "instructions" in a:
            body = []
            for k, ent in a["instructions"].items():
                row = [k]
                for pol in ("as_cued", "face_camera", "turn_only", "turn_only_camera", "stay"):
                    if pol in ent:
                        row.append(f"{ent[pol]['success_r1'][0]:.2f} / {ent[pol]['success'][0]:.2f} (n {ent[pol]['n']})")
                    else:
                        row.append("-")
                for dd in ("as_cued_minus_face_camera", "turn_only_minus_turn_only_camera"):
                    row.append(ci_s(ent[dd], 2) if dd in ent else "-")
                body.append(row)
            lines += ["Instruction: gate reopened after 1 round / within 3 rounds. face_camera = step back + turn to "
                      "0 deg (+- 10), no compiled facing; turn_only_camera = turn to 0 deg once. Paired differences on "
                      "the same closures.", "",
                      C.md_table(["closures", "as cued", "face camera", "turn only (compiled)", "turn only (camera)",
                                  "stay", "as cued - face camera", "turn compiled - turn camera"], body), ""]
    if "bulky_reference_reproduction" in s:
        rp = s["bulky_reference_reproduction"]
        lines += [f"Reference rows reproduce the saved `trials.csv`: {rp['identical']} of {rp['rows']} identical.", ""]
    write_md(out / f"verify_{which}.md", f"E5 verification ({which}) - re-simulation (reviewer, 2026-11-15)", lines)


# ===================================================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", default="all", choices=("recompute", "e4", "e5", "e5b", "all"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--run", default="", help="sub-folder of E4 / E5 holding the run to verify (e.g. a dated re-run); "
                                              "inputs are read from it and the outputs go to its verification/")
    args = ap.parse_args()
    global IN4, IN5, OUT4, OUT5
    if args.run:
        IN4, IN5 = C.RESULTS_ROOT / "E4" / args.run, C.RESULTS_ROOT / "E5" / args.run
        OUT4, OUT5 = IN4 / "verification", IN5 / "verification"
    out4 = OUT4 / "quick" if args.quick else OUT4
    out5 = OUT5 / "quick" if args.quick else OUT5

    def log(msg):
        print(msg, flush=True)

    if args.part in ("recompute", "all"):
        part_recompute(out4, out5)
        log("recompute done")
    if args.part in ("e4", "all"):
        part_e4(args.quick, out4, log)
    if args.part in ("e5", "all"):
        part_e5(args.quick, out5, log, "e5")
    if args.part in ("e5b", "all"):
        part_e5(args.quick, out5, log, "e5b")


if __name__ == "__main__":
    main()
