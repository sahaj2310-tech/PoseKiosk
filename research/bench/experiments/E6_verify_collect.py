"""E6 adversarial verification, part 5: one table of the wall verification variants (reads verify/wall_*/summary.json).

Run: ``python research/bench/experiments/E6_verify_collect.py``. Writes ``research/results/experiments/E6/verify/wall_variants.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import json

OUT = C.RESULTS_DIR / "verify"
VARIANTS = ("replica", "newseed", "under2x", "bias", "halluc")
METHODS = ("posekiosk_P", "posekiosk_O", "iou_body", "iou_body_hdg", "iou_body@pose", "kp_mean_h", "kp_mean", "kp_mean@pose",
           "kp_max", "kp_angle", "kp_angle_est", "kp_angle_ortho", "kp_angle_est@replica", "kp_angle_ortho@replica",
           "kp_mean_h@replica", "kp_mean@replica", "iou_body@replica", "kp_angle_est@matched", "kp_angle_ortho@matched",
           "kp_mean@matched", "iou_body@matched")


def pct(t):
    est, lo, hi = t
    if est != est:
        return "-"
    if lo != lo:
        return f"{100 * est:.1f}"
    return f"{100 * est:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def main() -> None:
    lines = ["# E6 verification: wall variants (POSEKIOSK-P vs stronger baselines)", "",
             "Rates in % with 95 % cluster-bootstrap intervals. `@replica` = the baseline's pooled threshold tuned on the "
             "replica run and applied unchanged (no in-sample tuning); `@matched` = threshold set so the baseline's "
             "correct-pass rate equals POSEKIOSK-P's in that run; plain names = pooled in-sample Youden threshold.", ""]
    for v in VARIANTS:
        p = OUT / f"wall_{v}" / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        st, au, dd = s["stats"], s["auc"], s["posekiosk_P_minus"]
        lines.append(f"## `{v}`: {s['n_trials']} trials, {s['n_visitors']} visitors"
                     + (f"; reproduction of wall_main: {s['reproduction']['n_identical']}/{s['reproduction']['n_compared']} identical"
                        if "reproduction" in s else ""))
        lines.append("")
        lines.append("| method | correct | gap | worst cell | partial | FP still | FP mirror | FP other | AUC all wrong |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m in METHODS:
            if m not in st:
                continue
            a = au.get(m.split("@")[0], {}).get("all_wrong")
            a_s = f"{a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]" if (a and "@" not in m) else ""
            x = st[m]
            lines.append(f"| {m} | {pct(x['pass_correct'])} | {pct(x['gap_all'])} | {pct(x['worst_cell'])} | {pct(x['pass_partial'])} | "
                         f"{pct(x['fp_still'])} | {pct(x['fp_mirror'])} | {pct(x['fp_other'])} | {a_s} |")
        lines.append("")
        lines.append("POSEKIOSK-P minus baseline (pp, paired): " + "; ".join(
            f"{m}: correct {pct(dd[m]['pass_correct'])}, FP any {pct(dd[m]['fp_any'])}, partial {pct(dd[m]['pass_partial'])}"
            for m in ("kp_angle_est@replica", "kp_angle_ortho@replica", "kp_mean@replica", "iou_body@replica",
                      "kp_angle_est", "kp_angle_ortho", "iou_body") if m in dd))
        ad = s["auc_posekiosk_P_minus"]
        lines.append("")
        lines.append("AUC difference POSEKIOSK-P minus baseline (all wrong kinds): " + "; ".join(
            f"{m} {ad[m]['all_wrong'][0]:+.3f} [{ad[m]['all_wrong'][1]:+.3f}, {ad[m]['all_wrong'][2]:+.3f}]"
            for m in ("kp_angle_est", "kp_angle_ortho", "kp_mean", "kp_mean_h", "iou_body", "iou_body_hdg") if m in ad))
        lines.append("")
    (OUT / "wall_variants.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
