"""E1 verification: tables for the README's "Verification (2026-11-14)" section, from the verification outputs.

Reads research/results/experiments/E1/verification/{runs,recompute,repro}/ and writes
research/results/experiments/E1/verification/E1_verification_tables.md. Exercise-level inference for the new comparisons is
a t-interval, exact sign test and Wilcoxon signed-rank test over the 18 per-exercise differences (the two-stage
bootstrap of E1_verify_recompute.py gave nearly the same intervals for the original comparisons).

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_verify_report.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
V = ROOT / "research" / "results" / "patent" / "E1" / os.environ.get("POSEKIOSK_PATENT_RUN", "") / "verification"  # (dated re-run)
CAM = "kiosk_h2.0_p25_f90_d2.5"


def rd(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f3(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(v) else f"{v:+.3f}" if abs(v) < 10 else f"{v:.1f}"


def u3(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(v) else f"{v:.3f}"


def main() -> int:
    runs = V / "runs"
    pooled = rd(runs / "E1v_pooled.csv")
    diffs = rd(runs / "E1v_differences.csv")
    byex = rd(runs / "E1v_by_exercise.csv")
    md: list[str] = []

    def prow(variant: str, cond: str) -> dict | None:
        for r in pooled:
            if (r["camera"], r["variant"], r["path"], r["cond"]) == (CAM, variant, "oracle", cond):
                return r
        return None

    def drow(variant: str, comp: str, scope: str = "pooled") -> dict | None:
        for r in diffs:
            if (r["camera"], r["variant"], r["path"], r["scope"], r["comparison"]) == (CAM, variant, "oracle", scope, comp):
                return r
        return None

    def ci(r: dict | None, m: str) -> str:
        if r is None:
            return "-"
        lo, hi = float(r[m + "_lo"]), float(r[m + "_hi"])
        star = " *" if (lo > 0 or hi < 0) else ""
        return f"{float(r[m]):+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"

    # ---- VT1 pooled, main model
    md.append("### VT1. Pooled metrics with the stronger baselines (main camera, main keypoint model, oracle path, N = 200)\n")
    md.append("| rule | AUC goal vs 50 % [95 % CI] | AUC goal vs baseline | gate closed at goal | pass at goal | n exercises |")
    md.append("|---|---|---|---|---|---|")
    for c in ("rec", "rec_leg", "front", "plane_a", "axis_a", "plane_best", "near_side", "etri_one", "etri_leg", "etri_free"):
        r = prow("main", c)
        if r is None:
            continue
        md.append(f"| {c} | {u3(r['auc_goal_u50'])} [{u3(r['auc_goal_u50_lo'])}, {u3(r['auc_goal_u50_hi'])}] | "
                  f"{u3(r['auc_goal_base'])} | {u3(r['gate_closed_goal'])} | {u3(r['pass_goal'])} | {r['n_exercises']} |")

    # ---- VT2 pooled differences, main model
    md.append("\n### VT2. Pooled differences (visitor bootstrap, B = 2000; * = CI excludes 0) and exercise-level inference\n")
    md.append("Exercise level: t-interval over the 18 per-exercise differences, exact sign test (|d| > 0.005) and Wilcoxon.\n")
    md.append("| comparison | d AUC goal vs 50 % | d AUC goal vs baseline | d gate closed | exercise-level t 95 % CI | +/- exercises | sign p | Wilcoxon p |")
    md.append("|---|---|---|---|---|---|---|---|")
    comps = ["rec-front", "rec-plane_a", "rec-axis_a", "rec-plane_best", "rec-near_side", "rec-etri_one", "rec-etri_leg",
             "rec-etri_free", "rec_leg-near_side", "rec_leg-etri_leg", "rec_leg-etri_free", "rec_leg-plane_best",
             "etri_one-plane_a", "etri_leg-plane_a", "etri_leg-near_side"]
    ex_level: dict[str, dict] = {}
    for comp in comps:
        r = drow("main", comp)
        if r is None:
            continue
        per = [float(x["d_auc_goal_u50"]) for x in diffs if (x["camera"], x["variant"], x["path"], x["comparison"]) ==
               (CAM, "main", "oracle", comp) and x["scope"] != "pooled"]
        d = np.array(per)
        tci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 2 else (np.nan, np.nan)
        nz = d[np.abs(d) > 0.005]
        pos, neg = int((nz > 0).sum()), int((nz < 0).sum())
        sp = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
        try:
            wp = stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue
        except ValueError:
            wp = float("nan")
        ex_level[comp] = {"t_lo": float(tci[0]), "t_hi": float(tci[1]), "pos": pos, "neg": neg, "sign_p": float(sp),
                          "wilcoxon_p": float(wp), "n_ex": int(len(d))}
        md.append(f"| {comp} | {ci(r, 'd_auc_goal_u50')} | {ci(r, 'd_auc_goal_base')} | {ci(r, 'd_gate_closed_goal')} | "
                  f"[{tci[0]:+.3f}, {tci[1]:+.3f}] | {pos} / {neg} | {sp:.3f} | {wp:.3f} |")

    # ---- VT3 per exercise
    md.append("\n### VT3. Per exercise, AUC(goal vs 50 %), main model (headings of the authored side; the other side is mirrored)\n")
    heads = {(r["exercise"], r["side"]): r for r in rd(runs / "E1v_heading_conditions_main.csv")}
    exs = sorted({r["exercise"] for r in byex if r["variant"] == "main"})
    md.append("| exercise | headings rec / rec_leg / near_side / etri_one / etri_leg | rec | rec_leg | PCA | axis | near_side | etri_one | etri_leg | d rec - etri_one [CI] | d rec_leg - etri_leg [CI] |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")

    def exv(ex: str, c: str) -> str:
        for r in byex:
            if (r["camera"], r["variant"], r["path"], r["exercise"], r["cond"]) == (CAM, "main", "oracle", ex, c):
                return f"{float(r['auc_goal_u50']):.2f}"
        return "-"

    for ex in exs:
        h = heads.get((ex, "left")) or heads.get((ex, "none")) or next((v for k, v in heads.items() if k[0] == ex), {})
        hs = " / ".join(f"{float(h.get(k, 'nan')):.0f}" for k in ("rec", "rec_leg", "near_side", "etri_one", "etri_leg"))
        d1 = drow("main", "rec-etri_one", ex)
        d2 = drow("main", "rec_leg-etri_leg", ex)
        md.append(f"| {ex} | {hs} | {exv(ex, 'rec')} | {exv(ex, 'rec_leg')} | {exv(ex, 'plane_a')} | {exv(ex, 'axis_a')} | "
                  f"{exv(ex, 'near_side')} | {exv(ex, 'etri_one')} | {exv(ex, 'etri_leg')} | {ci(d1, 'd_auc_goal_u50')} | "
                  f"{ci(d2, 'd_auc_goal_u50')} |")

    # ---- VT4 mismatch variants
    md.append("\n### VT4. Mismatched observation / personalisation models (N = 200 each, B = 1000; poses baseline / 50 % / goal)\n")
    md.append("d AUC(goal vs 50 %), compiler (rec) minus each rule; last columns: the per-leg planner (rec_leg) minus ETRI per leg, and gate closures.\n")
    md.append("| variant | AUC rec | rec - front | rec - PCA | rec - axis | rec - near_side | rec - etri_one | rec - etri_leg | rec_leg - etri_leg | gate closed rec / PCA / near_side / etri_one |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    meta = json.loads((runs / "E1v_meta.json").read_text(encoding="utf-8"))
    variants = ["main"] + list(meta.get("variants", {}))
    for vn in variants:
        r0 = prow(vn, "rec")
        if r0 is None:
            continue
        gates = " / ".join(u3((prow(vn, c) or {}).get("gate_closed_goal")) for c in ("rec", "plane_a", "near_side", "etri_one"))
        cells = [ci(drow(vn, c), "d_auc_goal_u50") for c in ("rec-front", "rec-plane_a", "rec-axis_a", "rec-near_side",
                                                              "rec-etri_one", "rec-etri_leg", "rec_leg-etri_leg")]
        md.append(f"| {vn} | {u3(r0['auc_goal_u50'])} | " + " | ".join(cells) + f" | {gates} |")
    # sign counts over variants
    summ = {}
    for comp in ("rec-front", "rec-plane_a", "rec-axis_a", "rec-near_side", "rec-etri_one", "rec-etri_leg", "rec_leg-etri_leg"):
        pos = neg = ns = 0
        for vn in variants:
            r = drow(vn, comp)
            if r is None:
                continue
            lo, hi = float(r["d_auc_goal_u50_lo"]), float(r["d_auc_goal_u50_hi"])
            pos += lo > 0
            neg += hi < 0
            ns += not (lo > 0 or hi < 0)
        summ[comp] = {"ci_above_0": pos, "ci_below_0": neg, "ci_includes_0": ns}
    md.append("\nCount over the " + str(len(variants)) + " rows (main + variants): " + "; ".join(
        f"{k}: above 0 in {v['ci_above_0']}, below 0 in {v['ci_below_0']}, n.s. in {v['ci_includes_0']}" for k, v in summ.items()))

    (V / "E1_verification_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(V / "E1_verification_exercise_level.json", "w", encoding="utf-8") as f:
        json.dump({"exercise_level": ex_level, "variant_sign_counts": summ}, f, indent=1)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
