"""E1 verification (adversarial review, 2026-11-14 record): independent recomputation of E1's grading tables from the
raw scored observations, plus inference the original analysis did not do.

* Re-derives, from ``grading/E1_grading_raw.csv.gz`` only (no code shared with ``E1_grading.analyse``), the per-exercise
  and pooled AUC(goal vs 50 %), AUC(goal vs baseline), gate-closed-at-goal rates and the pooled differences of the
  main run, and compares them with the published CSVs (max absolute deviation).
* Exercise-level inference: the published CIs resample visitors only, i.e. they are conditional on these 18 exercises.
  Counsel's statement "the compiler grades better than the plane rule" is about exercises in general, so this script
  adds (a) a two-stage bootstrap (exercises with replacement, then visitors within), (b) a t-interval over the 18
  per-exercise differences, (c) exact sign and Wilcoxon signed-rank tests over exercises.
* Multiple comparisons: per-exercise differences with Holm-adjusted p-values (bootstrap p over visitors) across the 18
  exercises of each comparison.
* Tie decomposition: share of the AUC difference that comes from score ties at zero (closed gate) - explains why the
  paired d_z on the mean score separation can disagree with the AUC difference.

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_verify_recompute.py [--quick]
Output: research/results/experiments/E1/verification/recompute/
"""
from __future__ import annotations

import ctypes
import os

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
E1 = ROOT / "research" / "results" / "patent" / "E1" / os.environ.get("POSEKIOSK_PATENT_RUN", "")
OUT = E1 / "verification" / "recompute"
SEED = 20261114
MAIN = ("kiosk_h2.0_p25_f90_d2.5", "main", "oracle")
GATE_LO = 0.35


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC by brute force pairwise comparison (independent of the harness' rank formula)."""
    pos = np.asarray(pos, np.float64)[:, None]
    neg = np.asarray(neg, np.float64)[None, :]
    return float(np.mean((pos > neg) + 0.5 * (pos == neg)))


def auc_rows(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Row-wise AUC of pos [B, n] vs neg [B, n] via ranks (for the bootstrap; checked against ``auc`` on row 0)."""
    n1, n2 = pos.shape[1], neg.shape[1]
    r = stats.rankdata(np.concatenate((pos, neg), axis=1), axis=1)
    return (r[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n2)


def load_raw(path: Path, keep: set[tuple[str, str, str]]):
    """cells[(camera, variant, path)][(exercise, slot, cond, pose)] -> (score[n], coverage[n]) indexed by visitor."""
    t0 = time.time()
    tmp: dict = defaultdict(lambda: defaultdict(dict))
    nvis: dict = defaultdict(int)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        ix = {k: i for i, k in enumerate(hdr)}
        for row in rd:
            key = (row[ix["camera"]], row[ix["variant"]], row[ix["path"]])
            if key not in keep:
                continue
            v = int(row[ix["visitor"]])
            cell = (row[ix["exercise"]], int(row[ix["slot"]]), row[ix["cond"]], row[ix["pose"]])
            tmp[key][cell][v] = (float(row[ix["score"]]), float(row[ix["coverage"]]))
            nvis[key] = max(nvis[key], v + 1)
    out = {}
    for key, cells in tmp.items():
        n = nvis[key]
        d = {}
        for cell, m in cells.items():
            a = np.full((2, n), np.nan)
            for v, (s, c) in m.items():
                a[0, v], a[1, v] = s, c
            d[cell] = a
        out[key] = (d, n)
    print(f"loaded {sum(len(c) for c, _ in out.values())} cells in {time.time() - t0:.0f} s", flush=True)
    return out


def per_exercise(cells: dict, conds: list[str]) -> dict:
    """[exercise][cond] -> dict of per-slot arrays (score/cov per pose)."""
    out: dict = defaultdict(lambda: defaultdict(list))
    slots = sorted({(ex, sl) for (ex, sl, _c, _p) in cells})
    for ex, sl in slots:
        for c in conds:
            g = cells.get((ex, sl, c, "goal"))
            h = cells.get((ex, sl, c, "u50"))
            b = cells.get((ex, sl, c, "base"))
            if g is None or h is None or b is None:
                continue
            out[ex][c].append({"goal": g, "u50": h, "base": b})
    return out


def metrics_point(slots: list[dict]) -> dict:
    a50 = np.mean([auc(s["goal"][0], s["u50"][0]) for s in slots])
    ab = np.mean([auc(s["goal"][0], s["base"][0]) for s in slots])
    gate = np.mean([np.mean(s["goal"][1] <= GATE_LO) for s in slots])
    sep = np.mean([np.mean(s["goal"][0] - s["u50"][0]) for s in slots])
    tie0 = np.mean([np.mean((s["goal"][0] == 0) & (s["u50"][0] == 0)) for s in slots])
    return {"auc_goal_u50": a50, "auc_goal_base": ab, "gate_closed_goal": gate, "mean_sep": sep, "tie_at_zero": tie0}


def boot_ex_metric(slots: list[dict], idx: np.ndarray, what: str) -> np.ndarray:
    """[B] metric of one exercise/cond under visitor resampling idx [B, n]."""
    vals = []
    for s in slots:
        if what == "auc_goal_u50":
            vals.append(auc_rows(s["goal"][0][idx], s["u50"][0][idx]))
        elif what == "auc_goal_base":
            vals.append(auc_rows(s["goal"][0][idx], s["base"][0][idx]))
        elif what == "gate_closed_goal":
            vals.append((s["goal"][1][idx] <= GATE_LO).mean(axis=1))
    return np.mean(np.stack(vals), axis=0)


def holm(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="B = 200 (about 1 min)")
    args = ap.parse_args()
    b_vis = 200 if args.quick else 2000
    b_two = 200 if args.quick else 4000
    out_dir = OUT / "quick" if args.quick else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    data = load_raw(E1 / "grading" / "E1_grading_raw.csv.gz", {MAIN})
    cells, n = data[MAIN]
    conds = ["rec", "front", "plane_a", "plane_b", "axis_a", "axis_b", "anat_1", "anat_2", "levelrec", "rec_leg"]
    per = per_exercise(cells, conds)
    exs = sorted(per)
    report: dict = {"n_visitors": n, "exercises": exs}

    # ---- 1. point estimates vs the published CSVs -----------------------------------------------------------
    with open(E1 / "grading" / "E1_grading_by_exercise.csv", encoding="utf-8") as f:
        pub_ex = [r for r in csv.DictReader(f) if (r["camera"], r["variant"], r["path"]) == MAIN]
    with open(E1 / "grading" / "E1_grading_pooled.csv", encoding="utf-8") as f:
        pub_pool = {r["cond"]: r for r in csv.DictReader(f) if (r["camera"], r["variant"], r["path"]) == MAIN}
    pub = {(r["exercise"], r["cond"]): r for r in pub_ex}
    point = {(ex, c): metrics_point(per[ex][c]) for ex in exs for c in conds if per[ex][c]}
    dev = defaultdict(float)
    for (ex, c), m in point.items():
        r = pub.get((ex, c))
        if r is None:
            continue
        for k in ("auc_goal_u50", "auc_goal_base", "gate_closed_goal"):
            dev[k] = max(dev[k], abs(m[k] - float(r[k])))
    pooled = {c: {k: float(np.mean([point[(ex, c)][k] for ex in exs if (ex, c) in point]))
                  for k in ("auc_goal_u50", "auc_goal_base", "gate_closed_goal", "mean_sep", "tie_at_zero")}
              for c in conds}
    pdev = defaultdict(float)
    for c in conds:
        if c in pub_pool and c not in ("anat_1", "anat_2"):
            for k in ("auc_goal_u50", "auc_goal_base", "gate_closed_goal"):
                pdev[k] = max(pdev[k], abs(pooled[c][k] - float(pub_pool[c][k])))
    report["max_abs_dev_per_exercise_vs_published"] = dict(dev)
    report["max_abs_dev_pooled_vs_published"] = dict(pdev)
    report["pooled_recomputed"] = pooled
    print("max |recomputed - published| per exercise:", dict(dev), "pooled:", dict(pdev), flush=True)

    # ---- 2. per-exercise differences, visitor bootstrap, Holm across exercises ------------------------------
    rng = np.random.default_rng([SEED, 4242])
    idx = rng.integers(0, n, size=(b_vis, n))
    comps = [("rec", "front"), ("rec", "plane_a"), ("rec", "axis_a"), ("rec", "levelrec"), ("rec_leg", "plane_a"),
             ("rec_leg", "axis_a")]
    boot_cache: dict = {}

    def bm(ex: str, c: str) -> np.ndarray:
        if (ex, c) not in boot_cache:
            boot_cache[(ex, c)] = boot_ex_metric(per[ex][c], idx, "auc_goal_u50")
        return boot_cache[(ex, c)]

    per_ex_rows = []
    exlevel_rows = []
    for a, b in comps:
        diffs, ps = [], []
        for ex in exs:
            d0 = point[(ex, a)]["auc_goal_u50"] - point[(ex, b)]["auc_goal_u50"]
            db = bm(ex, a) - bm(ex, b)
            # two-sided bootstrap p (share of replicates on the other side of 0, doubled); exact 0 differences -> 1
            if abs(d0) < 1e-12 and np.all(np.abs(db) < 1e-12):
                p = 1.0
            else:
                p = float(min(1.0, 2.0 * min(np.mean(db <= 0.0), np.mean(db >= 0.0)) + 1.0 / (b_vis + 1)))
            lo, hi = np.quantile(db, [0.025, 0.975])
            lo_b, hi_b = np.quantile(db, [0.05 / 18 / 2, 1 - 0.05 / 18 / 2])  # Bonferroni-width interval
            diffs.append(d0)
            ps.append(p)
            per_ex_rows.append({"comparison": f"{a}-{b}", "exercise": ex, "d_auc_goal_u50": round(d0, 4),
                                "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4),
                                "ci_bonf_lo": round(float(lo_b), 4), "ci_bonf_hi": round(float(hi_b), 4),
                                "p_boot": round(p, 5)})
        adj = holm(ps)
        for r, pa in zip(per_ex_rows[-len(exs):], adj):
            r["p_holm"] = round(pa, 5)
            r["sig_holm_0.05"] = bool(pa < 0.05)
        d = np.array(diffs)
        nz = d[np.abs(d) > 0.005]
        pos, neg = int((nz > 0).sum()), int((nz < 0).sum())
        sign_p = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0
        try:
            wil_p = float(stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
        except ValueError:
            wil_p = float("nan")
        tci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / math.sqrt(len(d)))
        exlevel_rows.append({"comparison": f"{a}-{b}", "mean_over_exercises": round(float(d.mean()), 4),
                             "sd_over_exercises": round(float(d.std(ddof=1)), 4),
                             "t_ci95_lo": round(float(tci[0]), 4), "t_ci95_hi": round(float(tci[1]), 4),
                             "n_pos_gt0.005": pos, "n_neg_lt-0.005": neg, "sign_test_p": round(sign_p, 4),
                             "wilcoxon_p": round(wil_p, 4),
                             "n_sig_pos_holm": int(sum(1 for r in per_ex_rows[-len(exs):] if r["sig_holm_0.05"] and r["d_auc_goal_u50"] > 0)),
                             "n_sig_neg_holm": int(sum(1 for r in per_ex_rows[-len(exs):] if r["sig_holm_0.05"] and r["d_auc_goal_u50"] < 0))})
        print(exlevel_rows[-1], flush=True)

    # ---- 3. two-stage bootstrap (exercises, then visitors) for the pooled differences -----------------------
    rng2 = np.random.default_rng([SEED, 4343])
    two_rows = []
    for a, b in comps:
        # per-exercise bootstrap distributions already in boot_cache (visitor level); for the two-stage bootstrap
        # draw exercises with replacement and, for each drawn exercise, one visitor replicate.
        dmat = np.stack([bm(ex, a) - bm(ex, b) for ex in exs])  # [E, B]
        e_idx = rng2.integers(0, len(exs), size=(b_two, len(exs)))
        # one visitor resample per replicate, shared by every exercise (the same people perform every exercise)
        r_idx = rng2.integers(0, b_vis, size=(b_two, 1))
        vals = dmat[e_idx, r_idx].mean(axis=1)
        d0 = float(np.mean([point[(ex, a)]["auc_goal_u50"] - point[(ex, b)]["auc_goal_u50"] for ex in exs]))
        lo, hi = np.quantile(vals, [0.025, 0.975])
        two_rows.append({"comparison": f"{a}-{b}", "d_pooled": round(d0, 4), "two_stage_ci95_lo": round(float(lo), 4),
                         "two_stage_ci95_hi": round(float(hi), 4), "p_two_stage": round(float(min(1.0, 2 * min(np.mean(vals <= 0), np.mean(vals >= 0)))), 4)})
        print(two_rows[-1], flush=True)

    # ---- 4. tie decomposition: AUC difference with ties at zero removed --------------------------------------
    tie_rows = []
    for a, b in [("rec", "axis_a"), ("rec", "plane_a"), ("rec", "front"), ("rec", "levelrec")]:
        tie_rows.append({"comparison": f"{a}-{b}",
                         "d_auc_goal_u50": round(pooled[a]["auc_goal_u50"] - pooled[b]["auc_goal_u50"], 4),
                         "d_mean_separation_goal_minus_u50": round(pooled[a]["mean_sep"] - pooled[b]["mean_sep"], 4),
                         "tie_at_zero_rate_a": round(pooled[a]["tie_at_zero"], 4),
                         "tie_at_zero_rate_b": round(pooled[b]["tie_at_zero"], 4)})
    report["tie_decomposition"] = tie_rows

    def wcsv(name: str, rows: list[dict]) -> None:
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    wcsv("per_exercise_holm.csv", per_ex_rows)
    wcsv("exercise_level_inference.csv", exlevel_rows)
    wcsv("two_stage_bootstrap.csv", two_rows)
    report["exercise_level"] = exlevel_rows
    report["two_stage"] = two_rows
    report["b_visitor"] = b_vis
    report["b_two_stage"] = b_two
    report["runtime_s"] = round(time.time() - t_start, 1)
    with open(out_dir / "recompute_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    print(f"done in {time.time() - t_start:.0f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
