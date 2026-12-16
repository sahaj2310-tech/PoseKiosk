"""Collect the E6 wall variants into one sensitivity table (``research/results/experiments/E6/wall_sensitivity.md``).

Run: ``python research/bench/experiments/E6_collect.py`` (after the wall runs; seconds).
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import json

ORDER = ("main", "portrait", "noise2x", "heavy_tails", "exec8", "scale_err8", "calib_err", "strong_child")
METHODS = ("iou_fixed", "iou_height", "iou_body", "iou_body@pose", "posekiosk_P", "posekiosk_O")


def pct(t):
    est, lo, hi = t
    if est != est:
        return "-"
    return f"{100 * est:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" if lo == lo else f"{100 * est:.1f}"


def num(t):
    est, lo, hi = t
    return "-" if est != est else f"{est:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    lines = []
    rows = []
    for v in ORDER:
        p = C.RESULTS_DIR / f"wall_{v}" / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        prov = s.get("provenance", {})
        lines.append(f"**{v}** - {s['n_visitors']} visitors, {s['n_trials']} trials; settings: "
                     + ", ".join(f"{k}={s['settings'][k]}" for k in ("noise", "exec_sd_deg", "child", "scale_err",
                                                                       "calib_pitch_deg", "calib_height_m", "portrait"))
                     + (f"; product files changed during the run: {prov.get('posekiosk_changed_during_run')}" if prov else "") + "\n")
        lines.append("| method | correct pass | parity gap | worst cell | partial pass | FP still | FP mirror | FP other | AUC all wrong |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m in METHODS:
            if m not in s["stats"]:
                continue
            st = s["stats"][m]
            a = s["auc"].get(m.split("@")[0], {}).get("all_wrong", (float("nan"),) * 3)
            lines.append(f"| {m} | {pct(st['pass_correct'])} | {pct(st['gap_all'])} | {pct(st['worst_cell'])} | "
                         f"{pct(st['pass_partial'])} | {pct(st['fp_still'])} | {pct(st['fp_mirror'])} | "
                         f"{pct(st['fp_other'])} | {num(a)} |")
            rows.append({"variant": v, "method": m, **{k: st[k] for k in st}, "auc_all_wrong": a})
        lines.append("")
    md = "\n".join(lines)
    (C.RESULTS_DIR / "wall_sensitivity.md").write_text(md, encoding="utf-8")
    C.write_json(C.RESULTS_DIR / "wall_sensitivity.json", rows)
    print(md)


if __name__ == "__main__":
    main()
