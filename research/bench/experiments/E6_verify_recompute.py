"""E6 adversarial verification, part 1: recompute the README's numbers from the raw outputs (no simulation).

Independent re-implementation (pandas-free, own AUC / Youden / Spearman code where practical) of the statistics that
``E6_wall.py`` and ``E6_quiz.py`` report, applied to the saved raw data:

* ``wall_<variant>/trials.csv``: pass rates per method and kind, per-cell correct-pass rates, parity gaps, AUCs,
  Cohen's h, the in-frame subset and the partial-pose / mounting breakdowns of the README;
* ``quiz_<camera>/outcomes.npz`` (+ the compile-time measures saved inside it): pair-level confusion, Spearman
  correlations, precision of the ``D_cam >= 3`` rule, base rate, AUC;
* robustness of the quiz conclusions to *which poses* are in the library (the README's intervals resample visitors
  only; the 325 pairs share 26 poses): leave-one-pose-out, a pose-level (two-way) bootstrap, and the result without
  the pairs of ``standing_quad_stretch#left``.

Run: ``python research/bench/experiments/E6_verify_recompute.py``. Writes ``research/results/experiments/E6/verify/recompute.json``
and ``recompute.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001 - first: priority and thread limits before NumPy

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

OUT = C.RESULTS_DIR / "verify"
KINDS = ("correct", "partial", "wrong_other", "wrong_mirror", "still")
WRONG = ("wrong_other", "wrong_mirror", "still")


# ------------------------------------------------------------------------------------------------------ helpers
def load_trials(variant: str) -> dict[str, np.ndarray]:
    path = C.RESULTS_DIR / f"wall_{variant}" / "trials.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            cols[k] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            cols[k] = np.array(vals)
    return cols


def my_auc(pos, neg) -> float:
    """P(pos > neg) + 0.5 P(tie), from mid-ranks (independent of C.auc)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def youden(score, kind, mask=None) -> float:
    m = np.ones(score.size, bool) if mask is None else mask
    pos = score[m & (kind == "correct")]
    negs = [score[m & (kind == k)] for k in WRONG]
    negs = [n for n in negs if n.size]
    cands = np.unique(np.concatenate([pos] + negs))
    best, best_t = -np.inf, 0.5
    for t in cands:  # ascending: the first maximum = the lowest threshold, as the harness
        j = np.mean(pos >= t) - np.mean([np.mean(n >= t) for n in negs])
        if j > best + 1e-15:
            best, best_t = j, t
    return float(best_t)


def h(p1, p2) -> float:
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def wall(variant: str) -> dict:
    T = load_trials(variant)
    kind, target, cell = T["kind"], T["target"], T["cell"].astype(int)
    dec, score = {}, {}
    thr = {}
    for m in ("iou_fixed", "iou_height", "iou_body"):
        s = T[m]
        score[m] = s
        t = youden(s, kind)
        thr[m] = t
        dec[m] = (s >= t).astype(float)
        tp = {p: youden(s, kind, target == p) for p in np.unique(target)}
        dec[m + "@pose"] = np.array([s[i] >= tp[target[i]] for i in range(s.size)], float)
    for a in "POSN":
        col = f"posekiosk_{a}_pass"
        if col in T and np.isfinite(T[col]).any():
            dec[f"posekiosk_{a}"] = T[col]
            score[f"posekiosk_{a}"] = T[f"posekiosk_{a}_mean"]
    p_ref = np.nanmean(dec["posekiosk_P"][kind == "correct"])
    for m in ("iou_fixed", "iou_height", "iou_body"):
        pos = score[m][kind == "correct"]
        t_m = float(np.quantile(pos, 1.0 - p_ref, method="lower"))
        dec[m + "@matched"] = (score[m] >= t_m).astype(float)
    out = {"n_trials": int(kind.size), "n_visitors": int(np.unique(T["visitor"]).size), "thresholds": thr, "methods": {}}
    for m, d in dec.items():
        ok = np.isfinite(d)
        r = {k: float(np.mean(d[ok & (kind == k)])) for k in KINDS}
        per_cell = [float(np.mean(d[ok & (kind == "correct") & (cell == c)])) for c in range(9)]
        r["per_cell_correct"] = per_cell
        r["gap"] = max(per_cell) - min(per_cell)
        r["worst"] = min(per_cell)
        inf = ok & (T["oof_target"] == 0)
        pc_in = [float(np.mean(d[inf & (kind == "correct") & (cell == c)])) for c in range(9)]
        r["gap_inframe"] = max(pc_in) - min(pc_in)
        r["per_cell_correct_inframe"] = pc_in
        out["methods"][m] = r
    aucs = {}
    for m, s in score.items():
        ok = np.isfinite(s)
        pos = s[ok & (kind == "correct")]
        aucs[m] = {k: my_auc(pos, s[ok & (kind == k)]) for k in ("wrong_other", "wrong_mirror", "still", "partial")}
        aucs[m]["all_wrong"] = my_auc(pos, s[ok & np.isin(kind, WRONG)])
    out["auc"] = aucs
    P = out["methods"]["posekiosk_P"]
    out["cohens_h_P_vs_iou_body"] = {k: h(P[k], out["methods"]["iou_body"][k]) for k in ("still", "wrong_mirror", "wrong_other", "partial")}
    # partial dose-response
    u = T["u"]
    bins = {}
    for lo, hi in ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6)):
        sel = (kind == "partial") & (u >= lo) & (u < hi)
        bins[f"{lo:.1f}-{hi:.1f}"] = {m: float(np.nanmean(dec[m][sel])) for m in ("iou_height", "iou_body", "posekiosk_P")}
        bins[f"{lo:.1f}-{hi:.1f}"]["posekiosk_P_score"] = float(np.nanmean(T["posekiosk_P_mean"][sel]))
    out["partial_bins"] = bins
    mount = {}
    for ci in range(4):
        sel = T["cam"] == ci
        mount[str(ci)] = {m: [float(np.nanmean(dec[m][sel & (kind == k)])) for k in ("correct", "still", "wrong_mirror")]
                          for m in ("iou_body", "posekiosk_P")}
    out["by_mounting"] = mount
    out["share_target_partly_out"] = float(np.mean(T["oof_target"] > 0))
    return out


# ------------------------------------------------------------------------------------------------------ quiz
def quiz_load(camera: str):
    d = np.load(C.RESULTS_DIR / f"quiz_{camera}" / "outcomes.npz")
    keys = [str(k) for k in d["keys"]]
    pairs = np.asarray(d["pairs"], int)
    conf = (d["outcome"] == 1).astype(float)  # [V, P, 2]
    rank = d["rank_err"].astype(float)
    margin = d["margin"].astype(float)
    corr = (d["outcome"] == 0).astype(float)
    pi, pj = pairs[:, 0], pairs[:, 1]
    meas = {}
    for name, m in (("cam", d["D_cam"]), ("3d", d["D_3d"]), ("joint", d["D_joint"])):
        # m[s, g] = leg s -> g predicts performances of g. Side 0 = keys[i] performed (rival keys[j]): m[j, i].
        meas[name] = np.minimum(m[pj, pi], m[pi, pj])
    return keys, pairs, conf, rank, margin, corr, meas, d


def quiz_stats(keys, pairs, conf, rank, margin, meas, pair_mask=None) -> dict:
    """Pair-level statistics (worse direction) over the pairs in ``pair_mask``."""
    P = pairs.shape[0]
    m = np.ones(P, bool) if pair_mask is None else pair_mask
    c = conf.mean(0).max(1)[m]
    r = rank.mean(0).max(1)[m]
    g = margin.mean(0).min(1)[m]
    out = {"n_pairs": int(m.sum()), "n_confusable_1pct": int((c > 0.01).sum()), "base_rate_good": float(np.mean(c <= 0.01))}
    for name, x in meas.items():
        x = x[m]
        good = c <= 0.01
        res = {"spearman_conf": float(spearmanr(x, c).statistic), "spearman_rank": float(spearmanr(x, r).statistic),
               "spearman_margin": float(spearmanr(x, g).statistic),
               "auc_good_vs_confusable": my_auc(x[good], x[~good]) if (~good).any() and good.any() else float("nan")}
        if name == "cam":
            s = x >= 3.0
            res.update(n_selected=int(s.sum()), precision=float(np.mean(good[s])) if s.any() else float("nan"),
                       recall=float(np.mean(s[good])), confusable_removed=int((~s & ~good).sum()),
                       good_removed=int((~s & good).sum()))
        out[name] = res
    # equal-size selections by the camera-free measures
    if "cam" in meas:
        n_ref = int((meas["cam"][m] >= 3.0).sum())
        good = c <= 0.01
        for name in ("3d", "joint"):
            x = meas[name][m]
            order = np.argsort(-x, kind="mergesort")[:n_ref]
            out[name]["precision_top_nref"] = float(np.mean(good[order]))
    return out


def quiz_robustness(camera: str, n_boot: int = 1000) -> dict:
    keys, pairs, conf, rank, margin, corr, meas, d = quiz_load(camera)
    full = quiz_stats(keys, pairs, conf, rank, margin, meas)
    K = len(keys)
    # leave one pose out
    lopo = {}
    for k in range(K):
        mask = (pairs[:, 0] != k) & (pairs[:, 1] != k)
        st = quiz_stats(keys, pairs, conf, rank, margin, meas, mask)
        lopo[keys[k]] = {"spearman_conf_cam": st["cam"]["spearman_conf"], "spearman_conf_3d": st["3d"]["spearman_conf"],
                         "auc_cam": st["cam"]["auc_good_vs_confusable"], "auc_3d": st["3d"]["auc_good_vs_confusable"],
                         "precision_cam3": st["cam"]["precision"], "base_rate": st["base_rate_good"],
                         "n_confusable": st["n_confusable_1pct"]}
    # without the quad stretch, and without every pose involved in >= 3 confusable pairs
    c_pair = conf.mean(0).max(1)
    involve = np.zeros(K, int)
    for p_i, (i, j) in enumerate(pairs):
        if c_pair[p_i] > 0.01:
            involve[i] += 1
            involve[j] += 1
    quad = keys.index("standing_quad_stretch#left") if "standing_quad_stretch#left" in keys else -1
    no_quad = (pairs[:, 0] != quad) & (pairs[:, 1] != quad)
    heavy = [k for k in range(K) if involve[k] >= 3]
    no_heavy = np.ones(pairs.shape[0], bool)
    for k in heavy:
        no_heavy &= (pairs[:, 0] != k) & (pairs[:, 1] != k)
    # two-way bootstrap: resample poses (pairs of resampled poses, duplicates allowed but self-pairs dropped) and
    # visitors; statistic recomputed on the induced pair multiset.
    rng = np.random.default_rng(20261115)
    V = conf.shape[0]
    pair_index = {(int(i), int(j)): p for p, (i, j) in enumerate(pairs)}
    reps = {"spearman_conf_cam": [], "spearman_conf_3d": [], "auc_cam": [], "auc_3d": [], "prec_gain_cam3": []}
    for _ in range(n_boot):
        ks = rng.integers(0, K, size=K)
        vs = rng.integers(0, V, size=V)
        idx = []
        for a in range(K):
            for b in range(a + 1, K):
                i, j = int(ks[a]), int(ks[b])
                if i == j:
                    continue
                idx.append(pair_index[(min(i, j), max(i, j))])
        idx = np.array(idx)
        cv = conf[vs].mean(0).max(1)[idx]
        good = cv <= 0.01
        xc, x3 = meas["cam"][idx], meas["3d"][idx]
        if good.all() or (~good).all():
            continue
        reps["spearman_conf_cam"].append(spearmanr(xc, cv).statistic)
        reps["spearman_conf_3d"].append(spearmanr(x3, cv).statistic)
        reps["auc_cam"].append(my_auc(xc[good], xc[~good]))
        reps["auc_3d"].append(my_auc(x3[good], x3[~good]))
        s = xc >= 3.0
        reps["prec_gain_cam3"].append(float(np.mean(good[s]) - np.mean(good)) if s.any() else np.nan)
    two_way = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)), int(np.isfinite(v).sum())]
               for k, v in reps.items()}
    return {"full": full, "lopo": lopo, "without_quad": quiz_stats(keys, pairs, conf, rank, margin, meas, no_quad),
            "heavy_poses": [keys[k] for k in heavy],
            "without_heavy": quiz_stats(keys, pairs, conf, rank, margin, meas, no_heavy),
            "involvement": {keys[k]: int(involve[k]) for k in range(K)},
            "two_way_bootstrap_95": two_way}


# ------------------------------------------------------------------------------------------------------ main
def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "wall": {}, "quiz": {}}
    for v in ("main", "portrait", "noise2x", "heavy_tails", "exec8", "calib_err", "strong_child", "scale_err8"):
        if (C.RESULTS_DIR / f"wall_{v}" / "trials.csv").exists():
            res["wall"][v] = wall(v)
            print(f"wall {v}: done ({time.time() - t0:.0f} s)", flush=True)
    for cam in ("kiosk", "steep", "level"):
        res["quiz"][cam] = quiz_robustness(cam, n_boot=1000 if cam == "kiosk" else 300)
        print(f"quiz {cam}: done ({time.time() - t0:.0f} s)", flush=True)
    C.write_json(OUT / "recompute.json", res)
    # ---- compact markdown
    L = [f"# E6 verification: recomputation from raw outputs ({res['generated']})", ""]
    W = res["wall"]["main"]
    L.append(f"wall_main: {W['n_trials']} trials, {W['n_visitors']} visitors; pooled Youden thresholds "
             + ", ".join(f"{k} {v:.4f}" for k, v in W["thresholds"].items()))
    L.append("")
    L.append("| method | correct | partial | other | mirror | still | gap | worst | gap in frame |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m, r in W["methods"].items():
        L.append(f"| {m} | {100*r['correct']:.1f} | {100*r['partial']:.1f} | {100*r['wrong_other']:.1f} | "
                 f"{100*r['wrong_mirror']:.1f} | {100*r['still']:.1f} | {100*r['gap']:.1f} | {100*r['worst']:.1f} | {100*r['gap_inframe']:.1f} |")
    L.append("")
    L.append("| score | other | mirror | still | partial | all wrong |")
    L.append("|---|---|---|---|---|---|")
    for m, a in W["auc"].items():
        L.append(f"| {m} | {a['wrong_other']:.3f} | {a['wrong_mirror']:.3f} | {a['still']:.3f} | {a['partial']:.3f} | {a['all_wrong']:.3f} |")
    L.append("")
    L.append("Sensitivity variants (POSEKIOSK-P correct / gap / worst; FP still/mirror/other/partial; AUC; iou_body correct/gap/worst; FP; AUC):")
    L.append("")
    for v, Wv in res["wall"].items():
        P, B = Wv["methods"]["posekiosk_P"], Wv["methods"]["iou_body"]
        L.append(f"- {v}: P {100*P['correct']:.1f}/{100*P['gap']:.1f}/{100*P['worst']:.1f}; FP {100*P['still']:.1f}/{100*P['wrong_mirror']:.1f}/"
                 f"{100*P['wrong_other']:.1f}/{100*P['partial']:.1f}; AUC {Wv['auc']['posekiosk_P']['all_wrong']:.3f} | iou_body "
                 f"{100*B['correct']:.1f}/{100*B['gap']:.1f}/{100*B['worst']:.1f}; FP {100*B['still']:.1f}/{100*B['wrong_mirror']:.1f}/"
                 f"{100*B['wrong_other']:.1f}/{100*B['partial']:.1f}; AUC {Wv['auc']['iou_body']['all_wrong']:.3f}")
    L.append("")
    for cam, Q in res["quiz"].items():
        F = Q["full"]
        L.append(f"quiz {cam}: {F['n_pairs']} pairs, {F['n_confusable_1pct']} confusable at 1 %, base rate {100*F['base_rate_good']:.1f} %; "
                 f"D_cam: Spearman conf {F['cam']['spearman_conf']:.3f}, rank {F['cam']['spearman_rank']:.3f}, margin {F['cam']['spearman_margin']:.3f}, "
                 f"AUC {F['cam']['auc_good_vs_confusable']:.3f}, >=3 keeps {F['cam']['n_selected']} precision {100*F['cam']['precision']:.1f} % "
                 f"(confusable removed {F['cam']['confusable_removed']}, good removed {F['cam']['good_removed']}); D_3d Spearman "
                 f"{F['3d']['spearman_conf']:.3f}, AUC {F['3d']['auc_good_vs_confusable']:.3f}; joint {F['joint']['spearman_conf']:.3f}, AUC {F['joint']['auc_good_vs_confusable']:.3f}")
        WQ = Q["without_quad"]
        L.append(f"  without standing_quad_stretch#left: {WQ['n_pairs']} pairs, {WQ['n_confusable_1pct']} confusable, base {100*WQ['base_rate_good']:.1f} %; "
                 f"D_cam Spearman {WQ['cam']['spearman_conf']:.3f} AUC {WQ['cam']['auc_good_vs_confusable']:.3f} precision {100*WQ['cam']['precision']:.1f} % "
                 f"(keeps {WQ['cam']['n_selected']}); D_3d Spearman {WQ['3d']['spearman_conf']:.3f} AUC {WQ['3d']['auc_good_vs_confusable']:.3f}")
        WH = Q["without_heavy"]
        L.append(f"  without poses in >= 3 confusable pairs ({', '.join(Q['heavy_poses'])}): {WH['n_pairs']} pairs, {WH['n_confusable_1pct']} confusable; "
                 f"D_cam Spearman {WH['cam']['spearman_conf']:.3f} AUC {WH['cam']['auc_good_vs_confusable']:.3f}; D_3d {WH['3d']['spearman_conf']:.3f} AUC {WH['3d']['auc_good_vs_confusable']:.3f}")
        lo = Q["lopo"]
        sc = [v["spearman_conf_cam"] for v in lo.values()]
        ac = [v["auc_cam"] for v in lo.values()]
        s3 = [v["spearman_conf_3d"] for v in lo.values()]
        L.append(f"  leave-one-pose-out: D_cam Spearman {min(sc):.3f}..{max(sc):.3f}, AUC {min(ac):.3f}..{max(ac):.3f}; D_3d Spearman {min(s3):.3f}..{max(s3):.3f}")
        tw = Q["two_way_bootstrap_95"]
        L.append(f"  two-way (poses x visitors) bootstrap 95 %: " + "; ".join(f"{k} [{v[0]:.3f}, {v[1]:.3f}] (n={v[2]})" for k, v in tw.items()))
        L.append("")
    (OUT / "recompute.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
