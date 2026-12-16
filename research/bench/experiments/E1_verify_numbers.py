"""E1 verification: spot-check of the numbers quoted in research/results/experiments/E1/README.md against the published
result files (no re-scoring). Prints one line per check; writes verification/numbers_check.json.

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_verify_numbers.py
"""
from __future__ import annotations

import ctypes
import os

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
E1 = ROOT / "research" / "results" / "patent" / "E1"
MAINCAM = "kiosk_h2.0_p25_f90_d2.5"
checks: list[dict] = []


def rd(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chk(name: str, readme, got, tol: float = 0.0051) -> None:
    ok = (abs(float(readme) - float(got)) <= tol) if isinstance(readme, (int, float)) else (str(readme) == str(got))
    checks.append({"check": name, "readme": readme, "file": got, "ok": bool(ok)})
    print(("OK  " if ok else "BAD ") + f"{name}: README {readme} / file {got}")


def main() -> int:
    ex = rd(E1 / "grading" / "E1_grading_by_exercise.csv")
    dif = rd(E1 / "grading" / "E1_grading_differences.csv")
    side = rd(E1 / "grading" / "E1_grading_by_side.csv")
    pooled = rd(E1 / "grading" / "E1_grading_pooled.csv")

    def exv(e, c, m, variant="main", path="oracle", cam=MAINCAM):
        for r in ex:
            if (r["camera"], r["variant"], r["path"], r["exercise"], r["cond"]) == (cam, variant, path, e, c):
                return float(r[m])
        return float("nan")

    def dv(comp, m="d_auc_goal_u50", scope="pooled", variant="main", path="oracle", cam=MAINCAM, part=""):
        for r in dif:
            if (r["camera"], r["variant"], r["path"], r["scope"], r["comparison"]) == (cam, variant, path, scope, comp):
                return float(r[m + part])
        return float("nan")

    def pv(c, m, variant="main", path="oracle", cam=MAINCAM):
        for r in pooled:
            if (r["camera"], r["variant"], r["path"], r["cond"]) == (cam, variant, path, c):
                return float(r[m])
        return float("nan")

    # 5.3.2 per exercise table (a sample)
    for e, vals in {"forward_lunge_hold": (0.74, 0.49, 1.00, 1.00), "knee_lift_march": (0.83, 0.50, 0.50, 0.50),
                    "crossed_leg_fold": (1.00, 1.00, 0.83, 0.79), "side_lunge": (0.87, 0.87, 0.97, 0.80),
                    "standing_quad_stretch": (0.92, 0.50, 0.99, 0.99), "hands_behind_back_opener": (0.92, 0.83, 0.81, 0.92),
                    "neck_extension_flexion": (0.82, 0.82, 0.79, 0.79), "standing_knee_hug": (0.94, 0.47, 0.96, 0.95)}.items():
        for c, v in zip(("rec", "front", "plane_a", "axis_a"), vals):
            chk(f"T5.3.2 AUC g-50 {e} {c}", v, round(exv(e, c, "auc_goal_u50"), 2), 0.0051)
    for e, vals in {"knee_lift_march": (0.12, 1.00, 1.00, 1.00), "forward_lunge_hold": (0.07, 0.13, 0.0, 0.0),
                    "neck_extension_flexion": (0.04, 0.04, 0.41, 0.41), "standing_quad_stretch": (0.01, 0.87, 0.0, 0.0)}.items():
        for c, v in zip(("rec", "front", "plane_a", "axis_a"), vals):
            chk(f"T5.3.2 gate {e} {c}", v, round(exv(e, c, "gate_closed_goal"), 2), 0.0051)
    for e, v in {"crossed_leg_fold": 0.17, "forward_lunge_hold": -0.26, "hands_behind_back_opener": 0.10,
                 "knee_lift_march": 0.33, "overhead_triceps": 0.05, "side_lunge": -0.10, "standing_quad_stretch": -0.07,
                 "wide_fold_clasp": 0.05}.items():
        chk(f"T5.3.2 d rec-PCA {e}", v, round(dv("rec-plane_a", scope=e), 2), 0.0051)
    # per side (T9)
    for r in side:
        if r["exercise"] == "forward_lunge_hold" and r["cond"] == "rec":
            chk(f"T9 lunge rec side {r['side']} AUC g-50", 0.99 if r["side"] == "left" else 0.63,
                round(float(r["auc_goal_u50"]), 2))
    # 5.3.4 runner path
    chk("runner rec AUC", 0.939, round(pv("rec", "auc_goal_u50", path="runner"), 3), 0.0006)
    chk("runner rec-front", 0.082, round(dv("rec-front", path="runner"), 3), 0.0006)
    chk("runner rec-PCA", 0.017, round(dv("rec-plane_a", path="runner"), 3), 0.0006)
    chk("runner rec-axis", 0.034, round(dv("rec-axis_a", path="runner"), 3), 0.0006)
    chk("runner rec-best(PCA/axis)", 0.009, round(dv("rec-plane_best", path="runner"), 3), 0.0006)
    # 5.3.5 sensitivity
    sens = {"noise2x": (0.076, 0.017, 0.014), "t3": (0.085, 0.012, 0.015), "outliers5": (0.085, 0.013, 0.015),
            "occl_none": (0.100, 0.042, 0.044), "occl_harsh": (0.075, 0.009, 0.014), "no_zrel": (0.088, 0.015, 0.018),
            "scale_default": (0.089, 0.016, 0.018), "scale_err5": (0.089, 0.017, 0.017),
            "scale_bodyest": (0.092, 0.021, 0.027), "root_err10": (0.088, 0.016, 0.018),
            "heading_sd0": (0.094, 0.020, 0.017), "heading_sd15": (0.076, 0.007, 0.019),
            "pose_sd0": (0.097, 0.017, 0.015), "pose_sd3": (0.082, 0.019, 0.021),
            "novis_scorer": (0.113, 0.015, 0.023), "novis_world": (0.116, 0.018, 0.026)}
    n_beat = {"front": 0, "plane_a": 0, "axis_a": 0}
    for vname, (a, b_, c) in sens.items():
        for comp, val in (("rec-front", a), ("rec-plane_a", b_), ("rec-axis_a", c)):
            got = dv(comp, variant=vname)
            chk(f"sens {vname} {comp}", val, round(got, 3), 0.0006)
            if dv(comp, variant=vname, part="_lo") > 0:
                n_beat[comp.split("-")[1]] += 1
    chk("sens: CI excludes 0 vs front (of 16)", 16, n_beat["front"], 0)
    chk("sens: CI excludes 0 vs axis (of 16)", 16, n_beat["axis_a"], 0)
    chk("sens: CI excludes 0 vs PCA (of 16)", 14, n_beat["plane_a"], 0)
    # 5.3.6 other mountings
    for cam, vals in {"kiosk_h2.2_p28_f90_d2.5": (0.099, 0.021, 0.025, 0.008, 0.008, -0.026),
                      "kiosk_h1.8_p15_f90_d2.5": (0.093, 0.030, 0.028, 0.013, 0.007, -0.004)}.items():
        for comp, val in zip(("rec-front", "rec-plane_a", "rec-axis_a", "rec-plane_best", "rec-levelrec", "rec-rec_leg"), vals):
            chk(f"alt {cam} {comp}", val, round(dv(comp, cam=cam), 3), 0.0006)
    # Part 2 counts from the plane-rule CSV (primary legs at the main camera)
    pr = rd(E1 / "viewplan" / "E1_plane_rule.csv")
    summ = json.loads((E1 / "viewplan" / "E1_exercise_summary.json").read_text(encoding="utf-8"))
    prim = {s["exercise"]: s["primary_leg"] for s in summ}
    main_rows = [r for r in pr if r["camera"] == MAINCAM and prim.get(r["exercise"]) == r["leg"]]
    chk("Part2 primary legs", 18, len(main_rows), 0)
    chk("Part2 differs >15 PCA", 12, sum(r["differs_gt15"] == "True" for r in main_rows), 0)
    chk("Part2 differs >15 axis", 11, sum(r["axis_differs_gt15"] == "True" for r in main_rows), 0)
    import E1_common as C  # noqa: E402
    dis = sum(C.axial_diff_deg(float(r["plane_psi_a_deg"]), float(r["axis_psi_a_deg"])) > 15.0 for r in main_rows)
    chk("Part2 PCA vs axis readings disagree >15", 8, dis, 0)
    chk("Part2 Sword <=20 unreachable PCA", 17, sum(r["sword_any_le20"] == "False" for r in main_rows), 0)
    chk("Part2 Sword <=20 unreachable axis", 16, sum(r["axis_sword_any_le20"] == "False" for r in main_rows), 0)
    chk("Part2 rec meets Sword <=45 (PCA)", 9, sum(r["sword_rec_le45"] == "True" for r in main_rows), 0)
    kiosk_rows = [r for r in pr if r["kind"] == "kiosk"]
    legs = sorted({(r["exercise"], r["leg"]) for r in kiosk_rows})
    allm = some = never = 0
    for lg in legs:
        rr = [r["differs_gt15"] == "True" for r in kiosk_rows if (r["exercise"], r["leg"]) == lg]
        if all(rr):
            allm += 1
        elif any(rr):
            some += 1
        else:
            never += 1
    chk("Part2 forward legs", 33, len(legs), 0)
    chk("Part2 legs differing at every mounting", 23, allm, 0)
    chk("Part2 legs differing at some mountings", 5, some, 0)
    chk("Part2 legs never differing", 5, never, 0)
    n_bad = sum(not c["ok"] for c in checks)
    print(f"\n{len(checks)} checks, {n_bad} mismatches")
    out = E1 / "verification"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "numbers_check.json", "w", encoding="utf-8") as f:
        json.dump({"n_checks": len(checks), "n_mismatch": n_bad, "checks": checks}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
