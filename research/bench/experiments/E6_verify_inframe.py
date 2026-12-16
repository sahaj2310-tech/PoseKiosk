"""E6 adversarial verification, part 6: POSEKIOSK-P vs the skeleton baselines on trials whose target pose is fully in frame.

POSEKIOSK withholds the score when its coverage gate closes (raised hands out of the landscape frame), which costs it
correct passes and AUC; the keypoint baselines just drop out-of-frame landmarks. To check that the comparison of
part 2 is not only a frame effect, this re-analyses the saved verification trials restricted to ``oof_target == 0``
(AUC with a cluster bootstrap over visitors; decision rates at the thresholds stored in each run's summary).

Run: ``python research/bench/experiments/E6_verify_inframe.py``. Writes ``verify/inframe.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import csv
import json

import numpy as np

import E6_wall as W

OUT = C.RESULTS_DIR / "verify"
SCORES = {"posekiosk_P": ("posekiosk_P_mean", False), "kp_angle_est": ("kp_angle_est", True), "kp_angle_ortho": ("kp_angle_ortho", True),
          "kp_mean": ("kp_mean", True), "iou_body": ("iou_body", False)}


def main() -> None:
    lines = ["# E6 verification: target fully in frame (oof_target == 0)", ""]
    ref = json.loads((OUT / "wall_replica" / "summary.json").read_text(encoding="utf-8"))["thresholds"]
    for v in ("replica", "newseed", "under2x", "bias", "halluc"):
        p = OUT / f"wall_{v}" / "trials.csv"
        if not p.exists():
            continue
        rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if float(r["oof_target"]) == 0.0]
        B = W.Boot(rows, 1000, seed=13)
        kind = B.kind
        lines.append(f"## `{v}`: {len(rows)} in-frame trials, {B.V} visitors")
        lines.append("")
        lines.append("| score | AUC all wrong (95 % CI) | correct pass | FP any wrong | partial pass |")
        lines.append("|---|---|---|---|---|")
        base = None
        for name, (col, lower) in SCORES.items():
            s = np.array([float(r[col]) if r[col] != "" else np.nan for r in rows])
            if lower:
                s = -s
            s = np.where(np.isnan(s), -1e9, s)
            est, reps = B.auc(s, list(W.WRONG))
            if name == "posekiosk_P":
                dec = np.array([float(r["posekiosk_P_pass"]) for r in rows])
                base = reps
                diff = ""
            else:
                thr = float(ref[name]["pooled"])
                dec = (s >= thr).astype(float)
                d = C.ci(0.0, base - reps)
                diff = f" (POSEKIOSK-P minus this: [{d[1]:+.3f}, {d[2]:+.3f}])"
            r_c = C.ci(*B.rate(dec, ["correct"]))
            r_w = C.ci(*B.rate(dec, list(W.WRONG)))
            r_p = C.ci(*B.rate(dec, ["partial"]))
            f = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
            lines.append(f"| {name} | {C.ci(est, reps)[0]:.3f} [{C.ci(est, reps)[1]:.3f}, {C.ci(est, reps)[2]:.3f}]{diff} | {f(r_c)} | {f(r_w)} | {f(r_p)} |")
        lines.append("")
    lines.append("Baseline decisions use the pooled thresholds tuned on the replica run (all trials); POSEKIOSK uses its product pass mark.")
    (OUT / "inframe.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
