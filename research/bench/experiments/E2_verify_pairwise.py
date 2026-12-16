"""Adversarial verification of E2 (2026-11-14): POSEKIOSK against the strongest Euclidean combinations, paired.

Reads the observation tables written by ``E2_verify_rerun.py`` (original seeds and base seed 20261116) and compares
POSEKIOSK with the stronger examiner combinations on the body sweep (7 statures x adult / child proportions x 10 visitors x
22 legs) and at the reference:

* goal false-reject rate at op B (per-leg thresholds at 5 % false accept of half-way poses on the calibration visitors),
  with the achieved false accept of half-way poses, and the paired difference with a two-level bootstrap (calibration
  visitors resampled -> thresholds re-derived; evaluation visitors resampled within each body condition);
* mean per-leg AUC goal vs half-way (threshold-free) with a visitor bootstrap.

Run:  python research/bench/experiments/E2_verify_pairwise.py
Output: research/results/experiments/E2/verification/pairwise.json / pairwise.md
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import csv  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402

H.setup_process()

VER = H.exp_dir("E2") / "verification"
COLS = {"posekiosk_true": ("posekiosk_true", 1), "posekiosk_est": ("posekiosk_est", 1), "L0": ("L0_mean", -1), "L3": ("L3_mean", -1),
        "L3w": ("L3w_mean", -1), "L3bc": ("L3bc", 1), "L3wbc": ("L3wbc", 1), "L3wbc_est": ("L3wbc_est", 1),
        "L3bc_est": ("L3bc_est", 1), "D3": ("D3_rms", -1), "Dch6": ("Dch6_rms", -1), "Dch10": ("Dch10_rms", -1)}
PAIRS = (("L3", "posekiosk_true"), ("L3w", "posekiosk_true"), ("L3bc", "posekiosk_true"), ("L3wbc", "posekiosk_true"),
         ("L3wbc_est", "posekiosk_est"), ("L3bc_est", "posekiosk_est"), ("D3", "posekiosk_true"), ("Dch6", "posekiosk_true"),
         ("Dch10", "posekiosk_true"), ("L0", "posekiosk_true"))
N_BOOT = 2000


def load(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def arrays(rows, method):
    col, sign = COLS[method]
    if col not in rows[0]:
        return None
    legs = sorted({r["leg"] for r in rows})
    li = {lg: i for i, lg in enumerate(legs)}
    cal_seeds = sorted({int(r["seed"]) for r in rows if r["cond"] == "calib"})
    ci = {s: i for i, s in enumerate(cal_seeds)}
    body_conds = sorted({r["cond"] for r in rows if r["group"] == "body"})
    bi = {c: i for i, c in enumerate(body_conds)}
    ev_seeds = sorted({int(r["seed"]) for r in rows if r["group"] == "body"})
    ei = {s: i for i, s in enumerate(ev_seeds)}
    cal = np.full((len(cal_seeds), len(legs)), np.nan)
    ref = {k: np.full((len(ev_seeds), len(legs)), np.nan) for k in ("goal", "half")}
    body = {k: np.full((len(body_conds), len(ev_seeds), len(legs)), np.nan) for k in ("goal", "half")}
    for r in rows:
        v = sign * float(r[col])
        if r["cond"] == "calib" and r["cls"] == "half":
            cal[ci[int(r["seed"])], li[r["leg"]]] = v
        elif r["cond"] == "ref" and r["cls"] in ("goal", "half"):
            ref[r["cls"]][ei[int(r["seed"])], li[r["leg"]]] = v
        elif r["group"] == "body" and r["cls"] in ("goal", "half"):
            body[r["cls"]][bi[r["cond"]], ei[int(r["seed"])], li[r["leg"]]] = v
    return {"cal": cal, "ref": ref, "body": body, "legs": legs, "body_conds": body_conds}


def leg_auc(goal: np.ndarray, half: np.ndarray) -> float:
    """Mean over legs of the Mann-Whitney AUC goal vs half; inputs [..., n, legs] flattened over the leading axes."""
    g = goal.reshape(-1, goal.shape[-1])
    h = half.reshape(-1, half.shape[-1])
    vals = []
    for j in range(g.shape[1]):
        d = g[:, j][:, None] - h[:, j][None, :]
        vals.append(float(np.mean((d > 0) + 0.5 * (d == 0))))
    return float(np.mean(vals))


def analyse(path: Path, rng: np.random.Generator) -> dict:
    rows = load(path)
    A = {m: a for m in COLS if (a := arrays(rows, m)) is not None}
    out = {"file": str(path), "sha256": H.sha256_file(path), "methods": {}, "pairs": {}}
    for m, a in A.items():
        thr = np.quantile(a["cal"], 0.95, axis=0)
        bg, bh = a["body"]["goal"], a["body"]["half"]
        rg, rh = a["ref"]["goal"], a["ref"]["half"]
        rec = {"FR_B_body": float((bg <= thr).mean()), "FA_half_B_body": float((bh > thr).mean()),
               "FR_B_ref": float((rg <= thr).mean()), "FA_half_B_ref": float((rh > thr).mean()),
               "AUC_gh_body": leg_auc(bg, bh), "AUC_gh_ref": leg_auc(rg, rh)}
        child = np.array([":child:" in c for c in a["body_conds"]])
        rec["FR_B_body_child"] = float((bg[child] <= thr).mean())
        rec["FR_B_body_adult"] = float((bg[~child] <= thr).mean())
        out["methods"][m] = rec
    for a_m, b_m in PAIRS:
        if a_m not in A or b_m not in A:
            continue
        a, b = A[a_m], A[b_m]
        nc, nv = a["cal"].shape[0], a["body"]["goal"].shape[1]
        n_cond = a["body"]["goal"].shape[0]
        d_fr, d_auc, d_fa = np.empty(N_BOOT), np.empty(N_BOOT), np.empty(N_BOOT)
        for k in range(N_BOOT):
            ci = rng.integers(0, nc, nc)
            vi = rng.integers(0, nv, size=(n_cond, nv))
            vals = []
            for x in (a, b):
                thr = np.quantile(x["cal"][ci], 0.95, axis=0)
                gb = np.take_along_axis(x["body"]["goal"], vi[:, :, None], axis=1)
                hb = np.take_along_axis(x["body"]["half"], vi[:, :, None], axis=1)
                vals.append(((gb <= thr).mean(), (hb > thr).mean(), gb, hb))
            d_fr[k] = vals[0][0] - vals[1][0]
            d_fa[k] = vals[0][1] - vals[1][1]
            if k < 300:  # the AUC bootstrap is the slow part
                d_auc[k] = leg_auc(vals[0][2], vals[0][3]) - leg_auc(vals[1][2], vals[1][3])
        ma, mb = out["methods"][a_m], out["methods"][b_m]
        out["pairs"][f"{a_m} minus {b_m}"] = {
            "FR_B_body": ma["FR_B_body"] - mb["FR_B_body"],
            "FR_B_body_ci": [float(np.percentile(d_fr, 2.5)), float(np.percentile(d_fr, 97.5))],
            "FA_half_B_body": ma["FA_half_B_body"] - mb["FA_half_B_body"],
            "FA_half_B_body_ci": [float(np.percentile(d_fa, 2.5)), float(np.percentile(d_fa, 97.5))],
            "AUC_gh_body": ma["AUC_gh_body"] - mb["AUC_gh_body"],
            "AUC_gh_body_ci": [float(np.percentile(d_auc[:300], 2.5)), float(np.percentile(d_auc[:300], 97.5))]}
    return out


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng([20261199, 5])
    res = {"priority": H.PRIORITY_STATUS}
    for tag, sub in (("original seeds", "rerun"), ("base seed 20261116", "rerun_seed20261116")):
        p = VER / sub / "observations_v.csv"
        if p.exists():
            res[tag] = analyse(p, rng)
    res["seconds"] = round(time.time() - t0, 1)
    H.dump_json(VER / "pairwise.json", res)
    L = ["# E2 verification: POSEKIOSK against the strongest Euclidean combinations (body sweep, paired)", ""]
    for tag in ("original seeds", "base seed 20261116"):
        if tag not in res:
            continue
        r = res[tag]
        L += [f"## {tag}", "", "| method | FR op B body (child / adult) | FA half-way op B body | AUC goal vs half body | FR op B ref | FA half ref | AUC ref |",
              "|---|---|---|---|---|---|---|"]
        for m, x in r["methods"].items():
            L.append(f"| {m} | {100 * x['FR_B_body']:.1f} ({100 * x['FR_B_body_child']:.1f} / {100 * x['FR_B_body_adult']:.1f}) | "
                     f"{100 * x['FA_half_B_body']:.1f} | {x['AUC_gh_body']:.3f} | {100 * x['FR_B_ref']:.1f} | {100 * x['FA_half_B_ref']:.1f} | {x['AUC_gh_ref']:.3f} |")
        L += ["", "| pair | FR op B body, points [two-level 95% CI] | FA half op B body, points [CI] | AUC body [CI] |", "|---|---|---|---|"]
        for k, x in r["pairs"].items():
            L.append(f"| {k} | {100 * x['FR_B_body']:+.1f} [{100 * x['FR_B_body_ci'][0]:+.1f}, {100 * x['FR_B_body_ci'][1]:+.1f}] | "
                     f"{100 * x['FA_half_B_body']:+.1f} [{100 * x['FA_half_B_body_ci'][0]:+.1f}, {100 * x['FA_half_B_body_ci'][1]:+.1f}] | "
                     f"{x['AUC_gh_body']:+.3f} [{x['AUC_gh_body_ci'][0]:+.3f}, {x['AUC_gh_body_ci'][1]:+.3f}] |")
        L.append("")
    L.append(f"run time {res['seconds']:.0f} s")
    (VER / "pairwise.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
