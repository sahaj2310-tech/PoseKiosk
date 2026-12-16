"""Patent experiment E1, parts 1-2: the compiler's view plan against the installation camera, and the plane-of-motion rule.

P4 (research/notes/P4_prior_art_round2.md) section 4.3 E1; it answers the examiner's "kinematic inversion" argument
(turning the person = moving the camera) and the "face sideways / camera perpendicular to the plane of motion" rule
(Sword EP4383194A1 [0053]: target plane within 45 deg, preferably 20 deg, of the camera plane; CGK of 2D motion analysis).

Part 1. Every library exercise is compiled with ``posekiosk.posekit.compile_report`` (the product compiler; view planning in
``posekiosk.posekit.viewplan``) for every camera of the grid: kiosk 1.8 / 2.0 / 2.2 m x pitch 15 / 20 / 25 / 28 deg x
nominal visitor 2.0 / 2.5 / 3.0 m x hfov 70 / 90 deg, plus a chest-height level camera (1.3 m, pitch 0) at the same
distances and fields of view. Recorded: Omega(psi) on the compiler's 15-degree grid, the recommended heading, the
acceptable range, Omega at the recommendation (= max), at the front and at the plane-rule heading; warnings.

Part 2. Plane-of-motion rule per forward leg: PCA of the authored displacement field (normal = least-variance axis), the
heading that puts the camera axis along the normal, and the Sword angle between motion plane and image plane. Why the
compiler differs is attributed with harness-side ablations (no product code is modified):

* A1 ``screen``: ``ViewParams(screen_side=0, screen_back=0)`` - the planner's screen-visibility term switched off
  (a parameter of the product, no patch);
* A2 ``occl``: ``posekiosk.posekit.compiler._visibility_for_headings`` monkeypatched to return 1 for every landmark and
  heading (the self-occlusion model switched off; restored afterwards);
* A3 ``both``: A1 + A2;
* the level camera (pitch and height) and the per-leg optimum (no minimum over legs and sides) from the same reports.

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_viewplan.py [--quick]
Output: research/results/experiments/E1/viewplan/ (CSV, JSON, markdown summary).
"""
from __future__ import annotations

import ctypes
import os

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import E1_common as C  # noqa: E402
import posekiosk.posekit.compiler as compiler_mod  # noqa: E402
from posekiosk.core.skeleton_def import NUM_LANDMARKS  # noqa: E402
from posekiosk.posekit import CompileParams, ViewParams, compile_report, load_exercise  # noqa: E402

OUT = C.RESULTS_DIR / "viewplan"


@contextlib.contextmanager
def occlusion_off():
    """Ablation A2: every landmark predicted visible at every heading (module attribute patched, then restored)."""
    saved = compiler_mod._visibility_for_headings

    def all_visible(landmarks_b, stature, camera, distance, headings):
        # (the compiler v2 asks for every pose at once: landmarks [P, L, 3] -> [P, H, L]; one pose [L, 3] -> [H, L])
        lead = np.shape(landmarks_b)[:-2]
        return np.ones(lead + (len(headings), NUM_LANDMARKS), dtype=np.float32)

    compiler_mod._visibility_for_headings = all_visible
    try:
        yield
    finally:
        compiler_mod._visibility_for_headings = saved


def forward_legs(compiled) -> list:
    """Distinct non-returning move legs of the compiled cycle, in cycle order (both sides)."""
    out, seen = [], set()
    for lp in compiled.cycle:
        if lp.kind == "move" and not lp.returning and (lp.start, lp.goal) not in seen:
            seen.add((lp.start, lp.goal))
            out.append(lp)
    return out


def compile_one(ex, cs: C.CamSpec, ablation: str):
    view = ViewParams(distance_m=cs.dist_m)
    if ablation in ("screen", "both"):
        view = replace(view, screen_side=0.0, screen_back=0.0)
    params = CompileParams(view=view)
    cam = cs.camera()
    if ablation in ("occl", "both"):
        with occlusion_off():
            return compile_report(ex, cam, params)
    return compile_report(ex, cam, params)


def plan_row(rep) -> dict:
    v = rep.view
    hd = np.degrees(v.headings.astype(np.float64))
    i_rec = int(v.facing_index)
    i0 = int(np.argmin(np.abs(C.wrap_deg(hd - 0.0))))
    return {
        "rec_deg": round(float(C.wrap_deg(math.degrees(v.facing))), 2),
        "range_lo_deg": round(math.degrees(v.facing_range[0]), 2),
        "range_hi_deg": round(math.degrees(v.facing_range[1]), 2),
        "omega_max": round(float(v.omega[i_rec]), 4),
        "omega_raw_at_rec": round(float(v.omega_raw[i_rec]), 4),
        "omega_front": round(float(v.omega[i0]), 4),
        "omega_raw_max": round(float(v.omega_raw.max()), 4),
        "best_raw_deg": round(float(C.wrap_deg(hd[int(np.argmax(v.omega_raw))])), 2),
        "warnings": ";".join(sorted({w.code for w in rep.warnings})),
    }


def leg_argmax(rep, start: str, goal: str, with_pref: bool) -> float:
    v = rep.view
    for lv in v.legs:
        if (lv.start, lv.goal) == (start, goal):
            om = lv.omega * (v.preference if with_pref else 1.0)
            return float(C.wrap_deg(math.degrees(float(v.headings[int(np.argmax(om))]))))
    return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="reduced grid (2 pitches, 1 distance, 1 fov), < 2 min")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for a stable library (debugging only)")
    args = ap.parse_args()
    t_start = time.time()
    global OUT
    if args.quick:  # never overwrite the full results
        OUT = OUT / "quick"
    OUT.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    if args.quick or args.no_wait:
        snap = C.library_snapshot()
        young = [k for k, v in snap.items() if v["age_s"] < 600]
        if young:
            log(f"WARNING (quick run, not waiting): library files changed < 10 min ago: {young}")
    else:
        snap = C.wait_library_stable(log=log)
    paths = C.library_paths()
    decks = C.deck_ids()
    exercises = []
    for p in paths:
        ex = load_exercise(p)
        exercises.append((ex.id, ex.facing, replace(ex, facing="auto"), p))
    if args.quick:
        keep = {"forward_lunge_hold", "neck_side_tilt", "crossed_leg_fold", "standing_knee_hug", "cross_body_shoulder"}
        exercises = [e for e in exercises if e[0] in keep]
    log(f"{len(exercises)} exercises: {[e[0] for e in exercises]}")

    grid = C.camera_grid(args.quick)
    ablations = ("full", "screen", "occl", "both")
    rows: list[dict] = []
    curves: dict[str, dict] = {}
    reports: dict[tuple[str, str, str], object] = {}
    t0 = time.time()
    for ci_, cs in enumerate(grid):
        cam = cs.camera()
        fr = {s: C.framing(cam, cs.dist_m, s) for s in (1.10, 1.70, 1.95)}
        for ex_id, authored, ex, _ in exercises:
            for ab in ablations:
                rep = compile_one(ex, cs, ab)
                reports[(cs.label, ex_id, ab)] = rep
                row = {"camera": cs.label, "kind": cs.kind, "cam_height_m": cs.height_m, "pitch_deg": cs.pitch_deg,
                       "hfov_deg": cs.hfov_deg, "dist_m": cs.dist_m, "exercise": ex_id, "deck": decks.get(ex_id, ""),
                       "authored_facing": authored, "ablation": ab}
                row.update(plan_row(rep))
                row.update({f"frame_ok_{int(s * 100)}": fr[s]["in_frame"] for s in fr})
                rows.append(row)
                if ab == "full":
                    v = rep.view
                    curves[f"{cs.label}|{ex_id}"] = {
                        "headings_deg": [round(float(C.wrap_deg(x)), 1) for x in np.degrees(v.headings)],
                        "omega": [round(float(x), 4) for x in v.omega],
                        "omega_raw": [round(float(x), 4) for x in v.omega_raw],
                        "preference": [round(float(x), 4) for x in v.preference],
                        "legs": {f"{lv.start}>{lv.goal}": [round(float(x), 4) for x in lv.omega] for lv in v.legs if lv.moves},
                    }
        if ci_ % 10 == 9 or ci_ == len(grid) - 1:
            log(f"compiled {ci_ + 1}/{len(grid)} cameras ({time.time() - t0:.0f} s)")

    # ---------------------------------------------------------------- part 2: plane rule per forward leg
    main_cs = C.MAIN_CAM if not args.quick else C.CamSpec("kiosk", 2.0, 25.0, 90.0, 2.5)
    level_cs = C.LEVEL_CAM
    plane_rows: list[dict] = []
    ex_summary: list[dict] = []
    for ex_id, authored, ex, path in exercises:
        rep_main = reports[(main_cs.label, ex_id, "full")]
        comp = rep_main.compiled
        legs = forward_legs(comp)
        rec_main = float(C.wrap_deg(math.degrees(comp.facing)))
        for li, lp in enumerate(legs):
            mp = C.leg_motion_plane(comp.poses[lp.start].pose.quat, comp.poses[lp.goal].pose.quat)
            ma = C.leg_rotation_axis(comp.poses[lp.start].pose.quat, comp.poses[lp.goal].pose.quat)
            base = {"exercise": ex_id, "deck": decks.get(ex_id, ""), "leg": f"{lp.start}>{lp.goal}", "side": lp.side,
                    "leg_index": li, "normal_x": round(float(mp.normal_b[0]), 4), "normal_y": round(float(mp.normal_b[1]), 4),
                    "normal_z": round(float(mp.normal_b[2]), 4), "eig1": float(mp.eigvals[0]), "eig2": float(mp.eigvals[1]),
                    "eig3": float(mp.eigvals[2]), "planarity_l3_l2": round(mp.planarity, 4),
                    "verticality_abs_ny": round(mp.verticality, 4), "n_moving_landmarks": mp.n_moving,
                    "plane_psi_a_deg": round(mp.psi_a_deg, 2), "plane_psi_b_deg": round(mp.psi_b_deg, 2),
                    "axis_x": round(float(ma.normal_b[0]), 4), "axis_y": round(float(ma.normal_b[1]), 4),
                    "axis_z": round(float(ma.normal_b[2]), 4), "axis_l2_l1": round(ma.planarity, 4),
                    "axis_n_segments": ma.n_moving, "axis_psi_a_deg": round(ma.psi_a_deg, 2),
                    "axis_psi_b_deg": round(ma.psi_b_deg, 2), "anatomical_plane": C.anatomical_plane(ma.normal_b)}
            for cs in grid:
                rep = reports[(cs.label, ex_id, "full")]
                v = rep.view
                rec = float(C.wrap_deg(math.degrees(v.facing)))
                om_max = float(v.omega[v.facing_index])
                om_a = C.interp_circular(v.headings, v.omega, math.radians(mp.psi_a_deg))
                om_b = C.interp_circular(v.headings, v.omega, math.radians(mp.psi_b_deg))
                ang_rec = C.plane_angle_deg(mp.normal_b, rec, cs.pitch_deg)
                ang_a = C.plane_angle_deg(mp.normal_b, mp.psi_a_deg, cs.pitch_deg)
                x_rec = C.plane_angle_deg(ma.normal_b, rec, cs.pitch_deg)
                x_a = C.plane_angle_deg(ma.normal_b, ma.psi_a_deg, cs.pitch_deg)
                om_xa = C.interp_circular(v.headings, v.omega, math.radians(ma.psi_a_deg))
                om_xb = C.interp_circular(v.headings, v.omega, math.radians(ma.psi_b_deg))
                row = dict(base)
                row.update({"axis_rec_minus_plane_axial_deg": round(C.axial_diff_deg(rec, ma.psi_a_deg), 2),
                            "axis_differs_gt15": bool(C.axial_diff_deg(rec, ma.psi_a_deg) > 15.0),
                            "omega_at_axis_a": round(om_xa, 4), "omega_at_axis_b": round(om_xb, 4),
                            "axis_sword_angle_at_rec_deg": round(x_rec, 2), "axis_sword_angle_at_plane_deg": round(x_a, 2),
                            "axis_sword_rec_le45": bool(x_rec <= 45.0), "axis_sword_rec_le20": bool(x_rec <= 20.0),
                            "axis_sword_any_le20": bool(x_a <= 20.0)})
                row.update({"camera": cs.label, "kind": cs.kind, "cam_height_m": cs.height_m, "pitch_deg": cs.pitch_deg,
                            "hfov_deg": cs.hfov_deg, "dist_m": cs.dist_m, "rec_deg": round(rec, 2),
                            "rec_minus_plane_axial_deg": round(C.axial_diff_deg(rec, mp.psi_a_deg), 2),
                            "differs_gt15": bool(C.axial_diff_deg(rec, mp.psi_a_deg) > 15.0),
                            "omega_max": round(om_max, 4), "omega_at_plane_a": round(om_a, 4),
                            "omega_at_plane_b": round(om_b, 4),
                            "omega_plane_best_share": round(max(om_a, om_b) / max(om_max, 1e-9), 4),
                            "sword_angle_at_rec_deg": round(ang_rec, 2), "sword_angle_at_plane_deg": round(ang_a, 2),
                            "sword_rec_le45": bool(ang_rec <= 45.0), "sword_rec_le20": bool(ang_rec <= 20.0),
                            "sword_any_le20": bool(ang_a <= 20.0)})
                plane_rows.append(row)
        # exercise-level summary at the main camera, with the attribution ablations
        def rec_of(label: str, ab: str) -> float:
            return float(C.wrap_deg(math.degrees(reports[(label, ex_id, ab)].view.facing)))
        p0 = C.leg_motion_plane(comp.poses[legs[0].start].pose.quat, comp.poses[legs[0].goal].pose.quat)
        a0 = C.leg_rotation_axis(comp.poses[legs[0].start].pose.quat, comp.poses[legs[0].goal].pose.quat)
        ex_summary.append({
            "axis_psi_a": round(a0.psi_a_deg, 1), "axis_psi_b": round(a0.psi_b_deg, 1),
            "axis_normal": [round(float(x), 3) for x in a0.normal_b], "anatomical_plane": C.anatomical_plane(a0.normal_b),
            "exercise": ex_id, "deck": decks.get(ex_id, ""), "authored_facing": authored, "sides": ex.sides,
            "primary_leg": f"{legs[0].start}>{legs[0].goal}", "n_forward_legs": len(legs),
            "rec_main": rec_main, "rec_main_screen_off": rec_of(main_cs.label, "screen"),
            "rec_main_occl_off": rec_of(main_cs.label, "occl"), "rec_main_both_off": rec_of(main_cs.label, "both"),
            "rec_level": rec_of(level_cs.label, "full") if (level_cs.label, ex_id, "full") in reports else float("nan"),
            "rec_level_both_off": rec_of(level_cs.label, "both") if (level_cs.label, ex_id, "both") in reports else float("nan"),
            "primary_leg_argmax_main": leg_argmax(rep_main, legs[0].start, legs[0].goal, True),
            "primary_leg_argmax_main_nopref": leg_argmax(rep_main, legs[0].start, legs[0].goal, False),
            "plane_psi_a": round(p0.psi_a_deg, 1), "plane_psi_b": round(p0.psi_b_deg, 1),
            "planarity": round(p0.planarity, 3), "verticality": round(p0.verticality, 3),
            "range_main": (round(math.degrees(rep_main.view.facing_range[0]), 1), round(math.degrees(rep_main.view.facing_range[1]), 1)),
            "omega_max_main": round(float(rep_main.view.omega[rep_main.view.facing_index]), 3),
        })

    # ---------------------------------------------------------------- write
    def write_csv(path: Path, rows_: list[dict]) -> None:
        keys = list(rows_[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_)

    write_csv(OUT / "E1_viewplan_grid.csv", rows)
    write_csv(OUT / "E1_plane_rule.csv", plane_rows)
    C.write_json(OUT / "E1_omega_curves.json", curves)
    C.write_json(OUT / "E1_exercise_summary.json", ex_summary)

    # ---------------------------------------------------------------- summaries for the README
    md: list[str] = []
    full = [r for r in rows if r["ablation"] == "full"]
    by = {(r["camera"], r["exercise"]): r for r in full}
    ex_ids = [e[0] for e in exercises]
    kiosk = [cs for cs in grid if cs.kind == "kiosk"]
    levels = [cs for cs in grid if cs.kind == "level"]
    md.append("## Part 1: recommended heading against the installed camera\n")
    md.append(f"Main camera {main_cs.label}; level camera {level_cs.label}. Headings in degrees, + = turned toward the "
              "visitor's own left. 'kiosk recs' lists every distinct recommendation over the kiosk grid with its count.\n")
    md.append("| exercise | deck | rec main | range main | Omega max | Omega front | rec level (same d, fov) | kiosk configs != level | kiosk recs (count) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    n_diff_total = 0
    for ex_id in ex_ids:
        r = by[(main_cs.label, ex_id)]
        lv = [by[(cs.label, ex_id)] for cs in levels]
        diff = 0
        recs: dict[float, int] = {}
        for cs in kiosk:
            rk = by[(cs.label, ex_id)]["rec_deg"]
            recs[rk] = recs.get(rk, 0) + 1
            lvl = by[(C.CamSpec("level", 1.3, 0.0, cs.hfov_deg, cs.dist_m).label, ex_id)]["rec_deg"]
            if C.ang_diff_deg(rk, lvl) > 1.0:
                diff += 1
        n_diff_total += diff
        lvl_main = by[(level_cs.label, ex_id)]["rec_deg"] if (level_cs.label, ex_id) in by else float("nan")
        recs_s = ", ".join(f"{k:g} ({v})" for k, v in sorted(recs.items()))
        md.append(f"| {ex_id} | {decks.get(ex_id, '')} | {r['rec_deg']:g} | {r['range_lo_deg']:.0f}..{r['range_hi_deg']:.0f} | "
                  f"{r['omega_max']:.3f} | {r['omega_front']:.3f} | {lvl_main:g} | {diff}/{len(kiosk)} | {recs_s} |")
    md.append(f"\nKiosk (camera, exercise) pairs whose recommendation differs from the level camera at the same distance "
              f"and field of view: {n_diff_total} of {len(kiosk) * len(ex_ids)}.\n")
    # FOV invariance
    if any(cs.hfov_deg == 70.0 for cs in grid):
        same = tot = 0
        for cs in grid:
            if cs.hfov_deg != 70.0:
                continue
            twin = C.CamSpec(cs.kind, cs.height_m, cs.pitch_deg, 90.0, cs.dist_m)
            for ex_id in ex_ids:
                tot += 1
                same += int(C.ang_diff_deg(by[(cs.label, ex_id)]["rec_deg"], by[(twin.label, ex_id)]["rec_deg"]) < 1.0)
        md.append(f"Field of view 70 vs 90 deg gives the same recommendation in {same}/{tot} (camera, exercise) pairs.\n")
    # rec vs pitch at d = 2.5, fov 90
    md.append("Recommended heading by pitch (rows: exercise; columns: height/pitch), nominal visitor 2.5 m, hfov 90:\n")
    cols = [cs for cs in kiosk if cs.dist_m == 2.5 and cs.hfov_deg == 90.0]
    md.append("| exercise | level 1.3/0 | " + " | ".join(f"{cs.height_m:g}/{cs.pitch_deg:g}" for cs in cols) + " |")
    md.append("|---|---|" + "---|" * len(cols))
    for ex_id in ex_ids:
        lvl = by.get((C.CamSpec("level", 1.3, 0.0, 90.0, 2.5).label, ex_id), {}).get("rec_deg", float("nan"))
        md.append(f"| {ex_id} | {lvl:g} | " + " | ".join(f"{by[(cs.label, ex_id)]['rec_deg']:g}" for cs in cols) + " |")
    # framing
    md.append("\nFraming (the planner ignores image bounds): kiosk cameras where a neutral visitor at the nominal distance is "
              "fully in frame, by stature:\n")
    for s in (110, 170, 195):
        ok = [cs.label for cs in grid if by[(cs.label, ex_ids[0])][f"frame_ok_{s}"]]
        bad = [cs.label for cs in grid if not by[(cs.label, ex_ids[0])][f"frame_ok_{s}"]]
        md.append(f"* {s / 100:.2f} m: {len(ok)}/{len(grid)} in frame; not in frame: {', '.join(bad) if bad else 'none'}")
    # Part 2 table
    md.append("\n## Part 2: plane-of-motion rule versus the compiler (main camera)\n")
    md.append("Rule 1 (task definition): PCA of the landmark displacement field, normal = least-variance axis. Rule 2 "
              "(Sword reading): plane perpendicular to the dominant segment-rotation axis; its nearest anatomical plane is "
              "given. 'Sword angle' = angle between motion plane and image plane (EP4383194A1 [0053]: <= 45, preferably <= 20).\n")
    md.append("| exercise | primary leg | PCA normal (x,y,z) | l3/l2 | PCA psi (screen / other) | axis normal | axis l2/l1 | anat. plane | "
              "axis psi | rec | |rec-PCA| | |rec-axis| | Sword at rec (PCA / axis) | best Sword (PCA / axis) | Omega(PCA)/Omega(rec) | "
              "Omega(axis)/Omega(rec) | rec, screen off | rec, occl off | rec, both off | rec, level cam | level, both off | primary leg alone |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    pr_main = {(r["exercise"], r["leg"]): r for r in plane_rows if r["camera"] == main_cs.label}
    for s in ex_summary:
        r = pr_main[(s["exercise"], s["primary_leg"])]
        om_x = max(r["omega_at_axis_a"], r["omega_at_axis_b"]) / max(r["omega_max"], 1e-9)
        md.append(f"| {s['exercise']} | {s['primary_leg']} | ({r['normal_x']:.2f}, {r['normal_y']:.2f}, {r['normal_z']:.2f}) | "
                  f"{r['planarity_l3_l2']:.2f} | {r['plane_psi_a_deg']:.0f} / {r['plane_psi_b_deg']:.0f} | "
                  f"({r['axis_x']:.2f}, {r['axis_y']:.2f}, {r['axis_z']:.2f}) | {r['axis_l2_l1']:.2f} | {r['anatomical_plane']} | "
                  f"{r['axis_psi_a_deg']:.0f} / {r['axis_psi_b_deg']:.0f} | {s['rec_main']:g} | "
                  f"{r['rec_minus_plane_axial_deg']:.0f} | {r['axis_rec_minus_plane_axial_deg']:.0f} | "
                  f"{r['sword_angle_at_rec_deg']:.0f} / {r['axis_sword_angle_at_rec_deg']:.0f} | "
                  f"{r['sword_angle_at_plane_deg']:.0f} / {r['axis_sword_angle_at_plane_deg']:.0f} | "
                  f"{r['omega_plane_best_share']:.2f} | {om_x:.2f} | {s['rec_main_screen_off']:g} | {s['rec_main_occl_off']:g} | "
                  f"{s['rec_main_both_off']:g} | {s['rec_level']:g} | {s['rec_level_both_off']:g} | {s['primary_leg_argmax_main']:g} |")
    # all forward legs: differs / Sword compliance over the kiosk grid
    md.append("\nAll forward legs over the kiosk grid: share of kiosk cameras where the compiler's heading is more than 15 deg "
              "(axially) from the plane rule (PCA / axis), where it satisfies Sword's <=45 / <=20 deg (PCA / axis), and where "
              "*any* heading can satisfy <=20 deg (PCA / axis):\n")
    md.append("| exercise | leg | differs >15 | rec Sword <=45 | rec Sword <=20 | any heading <=20 |")
    md.append("|---|---|---|---|---|---|")
    for ex_id in ex_ids:
        legs_ = sorted({r["leg"] for r in plane_rows if r["exercise"] == ex_id},
                       key=lambda k: min(r["leg_index"] for r in plane_rows if r["exercise"] == ex_id and r["leg"] == k))
        for leg in legs_:
            rr = [r for r in plane_rows if r["exercise"] == ex_id and r["leg"] == leg and r["kind"] == "kiosk"]
            n = len(rr)

            def cnt(k1: str, k2: str) -> str:
                return f"{sum(r[k1] for r in rr)} / {sum(r[k2] for r in rr)} of {n}"
            md.append(f"| {ex_id} | {leg} | {cnt('differs_gt15', 'axis_differs_gt15')} | "
                      f"{cnt('sword_rec_le45', 'axis_sword_rec_le45')} | {cnt('sword_rec_le20', 'axis_sword_rec_le20')} | "
                      f"{cnt('sword_any_le20', 'axis_sword_any_le20')} |")
    (OUT / "E1_viewplan_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    meta = {"experiment": "E1 parts 1-2 (view planning, plane rule)", "quick": bool(args.quick),
            "runtime_s": round(time.time() - t_start, 1), "env": C.env_info(), "library": snap,
            "exercises": [{"id": e[0], "deck": decks.get(e[0], ""), "file": e[3].name, "sha256": snap.get(e[3].name, {}).get("sha256"),
                           "authored_facing": e[1]} for e in exercises],
            "cameras": [cs.label for cs in grid], "ablations": list(ablations),
            "posekiosk_sha256": C.posekiosk_file_hashes(),
            "harness_sha256": C.file_hashes([Path(__file__), Path(C.__file__)]),
            "log": log_lines}
    C.write_json(OUT / "E1_viewplan_meta.json", meta)
    log(f"done in {time.time() - t_start:.0f} s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
