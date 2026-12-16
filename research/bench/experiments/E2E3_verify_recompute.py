"""Adversarial verification of E2 / E3 (2026-11-14): independent recomputation from the raw CSV files.

This script does not import the E2 / E3 analysis code: thresholds, false-accept / false-reject rates, AUCs and the
parity gap are recomputed here from ``observations.csv`` (E2), ``runner_level_B.csv`` and ``segment_level_A.csv`` (E3)
with an independent implementation, and compared with the numbers printed in the two READMEs. It also adds what the
original analysis lacked:

* visitor-level cluster bootstrap CIs (each synthetic visitor contributes 22 correlated observations) and a two-level
  bootstrap that also resamples the 40 calibration visitors, so that the CI includes the sampling error of the per-leg
  thresholds;
* Holm adjustment over the parity gaps that the report tests;
* E3-A binning with and without the tilt-edge fix (10 of the 80 cells have a target tilt of exactly 20 or 60 deg).

Run:  python research/bench/experiments/E2E3_verify_recompute.py [--quick]
Output: research/results/experiments/E2/verification/recompute.json and recompute.md (and the E3 part in E3/verification/).
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402  (only for setup_process / RESULTS_DIR / dump_json)

H.setup_process()

E2_DIR = H.exp_dir("E2")
E3_DIR = H.exp_dir("E3")
SEED = 20261199


# ================================================================================================== E2 recomputation
def load_e2(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        cols: list[list[str]] = [[] for _ in header]
        for row in rd:
            for i, v in enumerate(row):
                cols[i].append(v)
    out = {}
    text = {"cond", "group", "leg", "exercise", "cls", "profile"}
    for name, vals in zip(header, cols):
        if name in text:
            out[name] = np.array(vals)
        else:
            out[name] = np.array([float(v) if v != "" else np.nan for v in vals])
    return out


#: method -> (column, sign): goal-likeness = sign * column
E2_METHODS = {
    "posekiosk_true": ("posekiosk_true", 1.0), "posekiosk_est": ("posekiosk_est", 1.0),
    "L0": ("L0_mean", -1.0), "L1": ("L1_max", -1.0), "L2": ("L2_max", -1.0), "L3": ("L3_mean", -1.0),
    "A0": ("A0_rms", -1.0), "A1": ("A1_rms", -1.0), "D3": ("D3_rms", -1.0), "D6": ("D6_rms", -1.0),
    "D10": ("D10_rms", -1.0),
}


def per_leg_thresholds(g: np.ndarray, legs: np.ndarray, cls: np.ndarray, calib: np.ndarray, leg_list: list[str]):
    thr_a, thr_b = {}, {}
    for lg in leg_list:
        s = calib & (legs == lg)
        thr_a[lg] = float(np.quantile(g[s & (cls == "base")], 0.95))
        thr_b[lg] = float(np.quantile(g[s & (cls == "half")], 0.95))
    return thr_a, thr_b


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not (pos.size and neg.size):
        return math.nan
    d = pos[:, None] - neg[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def e2_recompute(quick: bool) -> dict:
    t0 = time.time()
    D = load_e2(E2_DIR / "observations.csv")
    n = D["cond"].size
    legs, cls, cond, grp = D["leg"], D["cls"], D["cond"], D["group"]
    leg_list = sorted(set(legs.tolist()))
    calib = cond == "calib"
    res: dict = {"n_rows": int(n), "n_legs": len(leg_list), "load_seconds": round(time.time() - t0, 1)}
    G = {m: s * D[c] for m, (c, s) in E2_METHODS.items()}
    TH = {}
    for m, g in G.items():
        TH[m] = per_leg_thresholds(g, legs, cls, calib, leg_list)
    # product threshold variants
    acc = {}
    for m, g in G.items():
        ta = np.array([TH[m][0][lg] for lg in legs])
        tb = np.array([TH[m][1][lg] for lg in legs])
        acc[m] = (g > ta, g > tb)
    acc["posekiosk_true@0.70"] = (G["posekiosk_true"] > 0.70, G["posekiosk_true"] > 0.70)
    acc["posekiosk_est@0.70"] = (G["posekiosk_est"] > 0.70, G["posekiosk_est"] > 0.70)

    def rates(mask: np.ndarray, m: str) -> dict:
        a_A, a_B = acc[m]
        goal, base, half = mask & (cls == "goal"), mask & (cls == "base"), mask & (cls == "half")
        out = {"FA_A": float(a_A[base].mean()), "FR_A": float(1 - a_A[goal].mean()),
               "FA_half_B": float(a_B[half].mean()), "FR_B": float(1 - a_B[goal].mean()), "n_goal": int(goal.sum())}
        if m in G:
            g = G[m]
            out["AUC_gh"] = float(np.nanmean([auc(g[goal & (legs == lg)], g[half & (legs == lg)]) for lg in leg_list
                                              if (goal & (legs == lg)).any()]))
        return out

    # ---- reference table
    ref = cond == "ref"
    res["reference"] = {m: rates(ref, m) for m in acc}
    # ---- a few camera / heading cells quoted in the README
    cells = {"pitch0_adult": "pitch:adult:1.75:0", "pitch0_child": "pitch:child:1.25:0", "dist1.5_adult": "dist:adult:1.75:1.5",
             "dist1.5_child": "dist:child:1.25:1.5", "head-60_adult": "head:adult:1.75:-60", "head+60_adult": "head:adult:1.75:+60",
             "head-30_adult": "head:adult:1.75:-30", "head+30_adult": "head:adult:1.75:+30"}
    res["cells"] = {k: {m: rates(cond == c, m) for m in ("posekiosk_true", "L0", "L2", "L3", "D3", "A1")} for k, c in cells.items()}
    for k, c in cells.items():
        if k.startswith("head"):
            see = D["posekiosk_true_see"]
            res["cells"][k]["posekiosk_true"]["withheld_goal"] = float(1 - see[(cond == c) & (cls == "goal")].mean())
    # ---- random design 'all'
    rnd = grp == "random"
    res["random_all"] = {m: rates(rnd, m) for m in ("posekiosk_true", "posekiosk_est", "L0", "L1", "L3", "A1", "D3", "D6")}
    # ---- achieved false accepts where the README compares false rejects "at the same false-accept rate"
    bsw = grp == "body"
    res["body_sweep_pooled"] = {p: {m: rates(bsw & (D["profile"] == p), m) for m in
                                    ("posekiosk_true", "posekiosk_est", "posekiosk_est@0.70", "L0", "L2", "L3", "A1", "D3", "D6", "D10")}
                                for p in ("adult", "child")}
    # ---- every camera-sweep cell (pitch, distance, heading) for the main methods, incl. FA of half-way poses
    sweep_conds = sorted(set(cond[np.isin(grp, ["pitch", "distance", "heading"])].tolist()))
    res["camera_sweeps"] = {c: {m: rates(cond == c, m) for m in ("posekiosk_true", "posekiosk_est", "L0", "L2", "L3", "D3")}
                            for c in sweep_conds}

    # ---- parity (body sweep): point values, observation bootstrap as in E2, visitor-cluster bootstrap, two-level
    body = grp == "body"
    prof = D["profile"]
    stat = D["stature"]
    seed = D["seed"]
    rng = np.random.default_rng(SEED)
    n_boot = 300 if quick else 2000
    parity = {}
    cal_seeds = sorted(set(seed[calib].astype(int).tolist()))
    body_conds = sorted(set(cond[body].tolist()))
    for m in ("posekiosk_true", "posekiosk_est", "posekiosk_est@0.70", "L0", "L1", "L2", "L3", "A1", "D3", "D6", "D10"):
        base_m = m.split("@")[0]
        g = G[base_m]
        # arrays: calibration half-way and base [visitor, leg]; evaluation goals [cond, visitor, leg]
        cal_half = np.full((len(cal_seeds), len(leg_list)), np.nan)
        for i, s in enumerate(cal_seeds):
            for j, lg in enumerate(leg_list):
                sel = calib & (seed == s) & (legs == lg) & (cls == "half")
                cal_half[i, j] = g[sel][0]
        ev_seeds = sorted(set(seed[body].astype(int).tolist()))
        goal_arr = np.full((len(body_conds), len(ev_seeds), len(leg_list)), np.nan)
        prof_c = []
        for ci, c in enumerate(body_conds):
            prof_c.append(c.split(":")[1])
            for vi, s in enumerate(ev_seeds):
                sel = (cond == c) & (seed == s) & (cls == "goal")
                order = {lg: k for k, lg in enumerate(legs[sel])}
                vals = g[sel]
                for j, lg in enumerate(leg_list):
                    goal_arr[ci, vi, j] = vals[order[lg]]
        prof_c = np.array(prof_c)
        is_child = prof_c == "child"
        if "@" in m:
            thr0 = np.full(len(leg_list), 0.70)
        else:
            thr0 = np.quantile(cal_half, 0.95, axis=0)

        def gap_of(goals: np.ndarray, thr: np.ndarray) -> tuple[float, float, float]:
            fr = (goals <= thr[None, None, :]).mean(axis=(1, 2))  # per condition
            return float(fr[is_child].mean()), float(fr[~is_child].mean()), float(fr[is_child].mean() - fr[~is_child].mean())

        frc, fra, gap = gap_of(goal_arr, thr0)
        # visitor-cluster bootstrap (thresholds fixed): resample the 10 visitors within each condition
        nv = goal_arr.shape[1]
        boot_c = np.empty(n_boot)
        boot_2 = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, nv, size=(goal_arr.shape[0], nv))
            gb = np.take_along_axis(goal_arr, idx[:, :, None], axis=1)
            boot_c[b] = gap_of(gb, thr0)[2]
            if "@" in m:
                boot_2[b] = boot_c[b]
            else:
                ci_ = rng.integers(0, cal_half.shape[0], size=cal_half.shape[0])
                thr_b = np.quantile(cal_half[ci_], 0.95, axis=0)
                boot_2[b] = gap_of(gb, thr_b)[2]
        parity[m] = {"FR_child": frc, "FR_adult": fra, "gap": gap,
                     "gap_ci_cluster": [float(np.percentile(boot_c, 2.5)), float(np.percentile(boot_c, 97.5))],
                     "gap_ci_two_level": [float(np.percentile(boot_2, 2.5)), float(np.percentile(boot_2, 97.5))],
                     "p_two_sided_cluster": float(min(1.0, 2 * min((boot_c <= 0).mean(), (boot_c >= 0).mean()))),
                     "p_two_sided_two_level": float(min(1.0, 2 * min((boot_2 <= 0).mean(), (boot_2 >= 0).mean())))}
    # Holm over the gaps reported as tests in the README parity table
    keys = list(parity)
    ps = np.array([parity[k]["p_two_sided_two_level"] for k in keys])
    order = np.argsort(ps)
    m_ = len(ps)
    adj = np.empty(m_)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m_ - rank) * ps[k]))
        adj[k] = running
    for k, a in zip(keys, adj):
        parity[k]["p_holm_two_level"] = float(a)
    res["parity"] = parity

    # ---- POSEKIOSK vs L3 at matched FA in the body sweep: two-level bootstrap of the FR difference
    def fr_body(m: str, thr: np.ndarray, goals: np.ndarray) -> float:
        return float((goals <= thr[None, None, :]).mean())

    cmp = {}
    for a_m, b_m in (("L3", "posekiosk_true"), ("L0", "posekiosk_true"), ("D3", "posekiosk_true"), ("L3", "posekiosk_est")):
        arrs = {}
        for m in (a_m, b_m):
            g = G[m]
            cal_half = np.array([[g[calib & (seed == s) & (legs == lg) & (cls == "half")][0] for lg in leg_list] for s in cal_seeds])
            ev_seeds = sorted(set(seed[body].astype(int).tolist()))
            goals = np.array([[[g[(cond == c) & (seed == s) & (cls == "goal") & (legs == lg)][0] for lg in leg_list]
                               for s in ev_seeds] for c in body_conds])
            arrs[m] = (cal_half, goals)
        pt = fr_body(a_m, np.quantile(arrs[a_m][0], 0.95, axis=0), arrs[a_m][1]) - \
            fr_body(b_m, np.quantile(arrs[b_m][0], 0.95, axis=0), arrs[b_m][1])
        boot = np.empty(n_boot)
        nv = arrs[a_m][1].shape[1]
        for b in range(n_boot):
            idx = rng.integers(0, nv, size=(arrs[a_m][1].shape[0], nv))
            ci_ = rng.integers(0, arrs[a_m][0].shape[0], size=arrs[a_m][0].shape[0])
            vals = []
            for m in (a_m, b_m):
                ch, gl = arrs[m]
                gb = np.take_along_axis(gl, idx[:, :, None], axis=1)
                vals.append(fr_body(m, np.quantile(ch[ci_], 0.95, axis=0), gb))
            boot[b] = vals[0] - vals[1]
        cmp[f"FR_B body sweep: {a_m} minus {b_m}"] = {"diff": pt, "ci_two_level": [float(np.percentile(boot, 2.5)),
                                                                                    float(np.percentile(boot, 97.5))]}
    res["fr_differences_body_sweep"] = cmp
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ================================================================================================== E3 recomputation
def e3_recompute() -> dict:
    out: dict = {}
    with open(E3_DIR / "runner_level_B.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    variants = ("P", "P+cue6", "A:cue6", "A:target_sign", "B:no_shrink", "C:cue6+no_shrink")
    dpsi = np.array([float(r["dpsi"]) for r in rows])
    noise = np.array([float(r["noise"]) for r in rows])
    cls = np.array([r["cls"] for r in rows])
    legs = np.array([r["leg"] for r in rows])
    sc = {v: np.array([float(r[f"{v}|score"]) for r in rows]) for v in variants}
    nominal = (np.abs(dpsi) < 1e-6) & (np.abs(noise - 0.007) < 1e-9)
    hi14 = (np.abs(dpsi) < 1e-6) & (np.abs(noise - 0.014) < 1e-9)
    out["n_rows"] = len(rows)
    out["n_goal_nominal"] = int((nominal & (cls == "goal")).sum())
    out["FR@0.70_nominal"] = {v: float((sc[v][nominal & (cls == "goal")] < 0.70).mean()) for v in variants}
    out["FR@0.70_noise1.4_facing0"] = {v: float((sc[v][hi14 & (cls == "goal")] < 0.70).mean()) for v in variants}
    out["halfway_reaching_0.70_nominal"] = {v: float((sc[v][nominal & (cls == "half")] >= 0.70).mean()) for v in variants}
    matched = {}
    for v in variants:
        thr = float(np.quantile(sc[v][nominal & (cls == "half")], 0.95))
        rec = {"threshold": thr}
        for nz in (0.0035, 0.007, 0.014, 0.021):
            s = np.abs(noise - nz) < 1e-9
            rec[f"FR_matched@{nz}"] = float((sc[v][s & (cls == "goal")] <= thr).mean())
            rec[f"AUC_gh@{nz}"] = float(np.mean([auc(sc[v][s & (cls == "goal") & (legs == lg)], sc[v][s & (cls == "half") & (legs == lg)])
                                                 for lg in sorted(set(legs))]))
        rec["FR_matched_all"] = float((sc[v][cls == "goal"] <= thr).mean())
        matched[v] = rec
    out["matched"] = matched
    # within-cell SD (per leg x heading over seeds), by noise
    sd = {}
    for v in variants:
        sd[v] = {}
        for nz in (0.0035, 0.007, 0.014, 0.021):
            vals = []
            for lg in sorted(set(legs)):
                for d in sorted(set(dpsi)):
                    s = (legs == lg) & (dpsi == d) & (np.abs(noise - nz) < 1e-9) & (cls == "goal")
                    if s.sum() >= 2:
                        vals.append(float(np.std(sc[v][s], ddof=1)))
            sd[v][str(nz)] = float(np.mean(vals))
    out["within_cell_sd"] = sd

    # ---- part A: binning by tilt with the stored (6-digit) tilt, and with a float32-like perturbation of edge cells
    # ---- part B segment table, pooled over tilt, with the robust binning (tilt rounded to 1e-3 deg)
    with open(E3_DIR / "runner_segments_B.csv", newline="", encoding="utf-8") as fh:
        segs = list(csv.DictReader(fh))
    sv = np.array([s["variant"] for s in segs])
    sc_ = np.array([float(s["closeness"]) for s in segs])
    st_ = np.round(np.array([float(s["tilt"]) for s in segs]), 3)
    pooled = {}
    for v in variants:
        s = sv == v
        pooled[v] = {"penalised_all_tilts": float((sc_[s] < 0.5).mean()),
                     "by_bin": [float((sc_[s & (st_ >= lo) & (st_ < hi)] < 0.5).mean()) for lo, hi in
                                ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 90.01))]}
    out["partB_segments_robust_binning"] = pooled
    with open(E3_DIR / "segment_level_A.csv", newline="", encoding="utf-8") as fh:
        ra = list(csv.DictReader(fh))
    tilt = np.array([float(r["tilt_ua"]) for r in ra])
    cl = np.array([r["cls"] for r in ra])
    va = ("P", "P+cue6", "A:cue3", "A:cue6", "A:cue10", "A:oracle", "A:target_sign", "B:no_shrink", "C:cue6+no_shrink")
    sca = {v: np.array([float(r[f"{v}|score"]) for r in ra]) for v in va}
    bins = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 90.01))
    edge = np.isclose(tilt, 20.0, atol=1e-3) | np.isclose(tilt, 60.0, atol=1e-3)
    out["partA_edge_cells_observations"] = int(edge.sum())
    for tag, t in (("as_stored_edges_in_upper_bin", tilt), ("edges_in_lower_bin", np.where(edge, tilt - 1e-4, tilt))):
        tab = {}
        for v in va:
            fp, tw = [], []
            for lo, hi in bins:
                s = (t >= lo) & (t < hi)
                fp.append(round(100 * float((sca[v][s & (cl == "correct")] < 0.5).mean()), 1))
                tw.append(round(100 * float((sca[v][s & (cl == "twin")] >= 0.5).mean()), 1))
            tab[v] = {"false_penalty_%": fp, "twin_accepted_%": tw}
        out[f"partA_{tag}"] = tab
    return out


# ================================================================================================== README comparison
README_E2 = {
    ("reference", "posekiosk_true", "FA_A"): 4.5, ("reference", "posekiosk_true", "FA_half_B"): 6.8,
    ("reference", "posekiosk_true", "FR_B"): 0.9, ("reference", "posekiosk_true", "AUC_gh"): 0.996,
    ("reference", "posekiosk_est@0.70", "FR_A"): 11.8, ("reference", "L0", "FR_B"): 9.1, ("reference", "L0", "AUC_gh"): 0.956,
    ("reference", "L3", "FR_B"): 7.3, ("reference", "L3", "AUC_gh"): 0.965, ("reference", "L3", "FA_half_B"): 8.2,
    ("reference", "D3", "FR_B"): 11.4, ("reference", "D6", "FR_B"): 23.2, ("reference", "D10", "FR_B"): 36.8,
    ("random_all", "posekiosk_true", "FR_B"): 8.5, ("random_all", "posekiosk_true", "FA_A"): 9.8,
    ("random_all", "L3", "FR_B"): 8.0, ("random_all", "L3", "FA_A"): 35.8, ("random_all", "D3", "FR_B"): 10.5,
    ("random_all", "D3", "FA_A"): 11.2, ("random_all", "posekiosk_true", "AUC_gh"): 0.93,
}


def compare_e2(res: dict) -> list[tuple]:
    rows = []
    for (blk, m, k), want in README_E2.items():
        got = res[blk][m][k]
        got_s = got if k.startswith("AUC") else 100 * got
        rows.append((f"{blk} / {m} / {k}", want, round(got_s, 3 if k.startswith("AUC") else 1)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out2 = E2_DIR / "verification"
    out3 = E3_DIR / "verification"
    out2.mkdir(parents=True, exist_ok=True)
    out3.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r2 = e2_recompute(args.quick)
    r2["readme_comparison"] = compare_e2(r2)
    r3 = e3_recompute()
    suffix = "_quick" if args.quick else ""
    H.dump_json(out2 / f"recompute{suffix}.json", r2)
    H.dump_json(out3 / f"recompute{suffix}.json", r3)
    L = ["# E2 independent recomputation", "", "| quantity | README | recomputed |", "|---|---|---|"]
    for q, w, g in r2["readme_comparison"]:
        L.append(f"| {q} | {w} | {g} |")
    L += ["", "## Parity gaps (FR op B, child minus adult, body sweep), points", "",
          "| method | child | adult | gap | CI as reported (obs. bootstrap) | CI visitor-cluster | CI two-level (+ calibration) | Holm p (two-level) |",
          "|---|---|---|---|---|---|---|---|"]
    rep = json.loads((E2_DIR / "parity.json").read_text(encoding="utf-8"))
    rep = {r["method"]: r for r in rep}
    for m, p in r2["parity"].items():
        rr = rep.get(m)
        rci = f"[{100 * rr['FR_B_gap_lo']:+.1f}, {100 * rr['FR_B_gap_hi']:+.1f}]" if rr else "-"
        L.append(f"| {m} | {100 * p['FR_child']:.1f} | {100 * p['FR_adult']:.1f} | {100 * p['gap']:+.1f} | {rci} | "
                 f"[{100 * p['gap_ci_cluster'][0]:+.1f}, {100 * p['gap_ci_cluster'][1]:+.1f}] | "
                 f"[{100 * p['gap_ci_two_level'][0]:+.1f}, {100 * p['gap_ci_two_level'][1]:+.1f}] | {p['p_holm_two_level']:.3f} |")
    L += ["", "## FR differences in the body sweep (op B), two-level bootstrap", ""]
    for k, v in r2["fr_differences_body_sweep"].items():
        L.append(f"- {k}: {100 * v['diff']:+.1f} points [{100 * v['ci_two_level'][0]:+.1f}, {100 * v['ci_two_level'][1]:+.1f}]")
    L += ["", "## Body sweep pooled: FR op B / FA half-way op B / FA start op A (%), by proportion profile", "",
          "| method | adult | child |", "|---|---|---|"]
    for m in r2["body_sweep_pooled"]["adult"]:
        cells = [f"{100 * r2['body_sweep_pooled'][p][m]['FR_B']:.1f} / {100 * r2['body_sweep_pooled'][p][m]['FA_half_B']:.1f} / "
                 f"{100 * r2['body_sweep_pooled'][p][m]['FA_A']:.1f}" for p in ("adult", "child")]
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["", "## Camera sweeps: FR op B / FA start op A / FA half op B (%) / AUC goal vs half", "",
          "| condition | " + " | ".join(("posekiosk_true", "posekiosk_est", "L0", "L2", "L3", "D3")) + " |", "|---|" + "---|" * 6]
    for c, ms in r2["camera_sweeps"].items():
        L.append(f"| {c} | " + " | ".join(f"{100 * ms[m]['FR_B']:.1f} / {100 * ms[m]['FA_A']:.1f} / {100 * ms[m]['FA_half_B']:.1f} / "
                                          f"{ms[m]['AUC_gh']:.2f}" for m in ("posekiosk_true", "posekiosk_est", "L0", "L2", "L3", "D3")) + " |")
    L += ["", "## E3-B active segments of correct goals with closeness < 0.5 (%), robust tilt binning", ""]
    for v, p in r3["partB_segments_robust_binning"].items():
        L.append(f"- {v}: all tilts {100 * p['penalised_all_tilts']:.1f}; by bin " + " / ".join(f"{100 * x:.1f}" for x in p["by_bin"]))
    L += ["", f"seconds: {time.time() - t0:.0f}"]
    (out2 / f"recompute{suffix}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(json.dumps({k: r3[k] for k in ("n_goal_nominal", "FR@0.70_nominal", "FR@0.70_noise1.4_facing0")}, indent=1))
    print(json.dumps({k: r3[k] for k in r3 if k.startswith("partA")}, indent=0)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
