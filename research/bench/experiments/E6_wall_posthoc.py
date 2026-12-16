"""Post-hoc breakdowns of the main E6 wall run (reads ``wall_main/trials.csv``; seconds).

1. Partial poses: pass rate and score against how far along the pose the player went (dose-response).
2. Camera mounting: correct-pass and false-pass rates per camera height / pitch.
3. Out of frame: POSEKIOSK-P correct-pass rate by stature with and without part of the target outside the image.

All IoU decisions use the pooled in-sample Youden thresholds stored in ``summary.json``. Writes ``posthoc.md``.
Run: ``python research/bench/experiments/E6_wall_posthoc.py [variant]``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import csv
import json
import sys

import numpy as np


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "main"
    d = C.RESULTS_DIR / f"wall_{variant}"
    rows = list(csv.DictReader(open(d / "trials.csv", encoding="utf-8")))
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    th = {m: s["thresholds"][m]["pooled"] for m in ("iou_fixed", "iou_height", "iou_body")}

    def f(r, k):
        return float(r[k]) if r[k] != "" else np.nan

    def passed(r, m):
        if m.startswith("iou"):
            return float(f(r, m) >= th[m])
        return f(r, f"{m}_pass")

    methods = ("iou_height", "iou_body", "posekiosk_P")
    out = []

    def rate(sel, m):
        v = np.array([passed(r, m) for r in sel])
        v = v[~np.isnan(v)]
        if v.size == 0:
            return "-"
        lo, hi = C.wilson(int(v.sum()), int(v.size))
        return f"{100 * v.mean():.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (n={v.size})"

    out.append("**1. Partial poses: pass rate (%) by share of the way from neutral to the goal**\n")
    out.append("| share of the way | " + " | ".join(methods) + " | POSEKIOSK-P mean live score |")
    out.append("|---|" + "---|" * (len(methods) + 1))
    part = [r for r in rows if r["kind"] == "partial"]
    for lo, hi in ((0.30, 0.40), (0.40, 0.50), (0.50, 0.60)):
        sel = [r for r in part if lo <= float(r["u"]) < hi]
        ms = np.array([f(r, "posekiosk_P_mean") for r in sel])
        out.append(f"| {lo:.1f}-{hi:.1f} | " + " | ".join(rate(sel, m) for m in methods) + f" | {np.nanmean(ms):.3f} |")
    corr = [r for r in rows if r["kind"] == "correct"]
    ms = np.array([f(r, "posekiosk_P_mean") for r in corr])
    out.append(f"| 1.0 (correct) | " + " | ".join(rate(corr, m) for m in methods) + f" | {np.nanmean(ms):.3f} |")
    out.append("")
    out.append("**2. By camera mounting: correct pass / false pass of standing still / of the mirror image (%)**\n")
    out.append("| camera (height m, pitch deg) | " + " | ".join(methods) + " |")
    out.append("|---|" + "---|" * len(methods))
    for ci, (h, p) in enumerate(C.CAMERA_CONFIGS):
        cells = []
        for m in methods:
            parts = []
            for kind in ("correct", "still", "wrong_mirror"):
                sel = [r for r in rows if int(r["cam"]) == ci and r["kind"] == kind]
                v = np.array([passed(r, m) for r in sel])
                v = v[~np.isnan(v)]
                parts.append(f"{100 * v.mean():.0f}" if v.size else "-")
            cells.append(" / ".join(parts))
        out.append(f"| {h:.1f}, {p:.0f} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("**3. POSEKIOSK-P correct pass (%) by stature, target fully in frame vs partly out of frame**\n")
    out.append("| cell | fully in frame | partly out of frame | share partly out |")
    out.append("|---|---|---|---|")
    bands = ((1.10, 1.25), (1.25, 1.40), (1.40, 1.55), (1.55, 1.70), (1.70, 1.85), (1.85, 1.95))
    cells = [("adult", b) for b in range(6)] + [("child", b) for b in range(3)]
    for ci, (prop, b) in enumerate(cells):
        sel = [r for r in corr if int(r["cell"]) == ci]
        inn = [r for r in sel if float(r["oof_target"]) == 0.0]
        outf = [r for r in sel if float(r["oof_target"]) > 0.0]
        out.append(f"| {prop} {bands[b][0]:.2f}-{bands[b][1]:.2f} | {rate(inn, 'posekiosk_P')} | {rate(outf, 'posekiosk_P')} | "
                   f"{100 * len(outf) / max(len(sel), 1):.0f} % |")
    md = "\n".join(out)
    (d / "posthoc.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
