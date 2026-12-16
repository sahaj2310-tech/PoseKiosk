"""E1 verification (adversarial review of E1, 2026-11-14 record): stronger baselines and mismatched-model re-runs.

Everything POSEKIOSK does is still run through the product (compile_report / view plan, ExerciseRunner caches, match_grid,
grade) via the E1 harness itself (``E1_grading.build_cases`` / ``run_block`` / ``analyse``); nothing under posekiosk/ is
modified. What this script adds, all in the harness:

1. **Stronger baselines** (a priori, no use of grading results):

   * ``etri_leg`` / ``etri_free`` / ``etri_one`` - ETRI KR102568538B1 (P4 section 2 row 1, P4 3.1 "primary"
     reference) by kinematic inversion. ETRI's robot goes "where both joints are visible, the segment is perpendicular
     to the camera z-axis (90 deg +- alpha) and both joints are equidistant", with segment weights from specialists.
     Inverted for a fixed camera: for each candidate heading of the compiler's 15-degree grid, the nominal visitor
     (the planner's: 1.70 m, default proportions, at the compile distance) holds the leg's goal pose; per active
     segment ``perp = sin(angle(segment, line of sight to its midpoint))`` (soft "90 +- alpha", no alpha to choose) times
     the product's compiled ray-tested visibility of both endpoints (``LegView.vis``; the same capsule model the
     synthetic world uses, i.e. favourable to the baseline); weights = the product's importance x salience of the
     active segments (the planner's own weights, so that only the per-segment criterion differs: perpendicular goal
     segment vs observable baseline->goal excursion). Ties with the product's tie rule (``viewplan._best_index``).
       - ``etri_leg``: per leg/side (the robot repositions per leg), times the planner's screen preference;
       - ``etri_free``: per leg/side, full circle, no screen term (a robot needs none);
       - ``etri_one``: one heading per exercise, min over moving legs (return legs included) x screen preference -
         the planner's own aggregation, i.e. the like-for-like counterpart of the shipped ``rec``.
   * ``near_side`` - the plane rule read as a practitioner would apply it: legs whose dominant rotation axis is
     closest to the body's left-right axis (``E1_common.anatomical_plane`` of the rotation-axis reading) are filmed
     side-on *from the side of the moving limb* (displacement-weighted mean body x of the moving landmarks; bilateral
     moves: +90, the harness' tie convention); other legs use the axis rule's own heading. Per side.

2. **Mismatched observation / personalisation models** (the original sensitivity variants told the matcher the
   *true* per-landmark noise SD, including the x3 for hidden landmarks; the product's BlazePose path reports a heatmap
   spread instead, posekiosk/perception/blazepose.py ``decode_landmarks``). Implemented by wrapping
   ``E1_common.observe_from`` (the harness keypoint model) and ``E1_grading.matcher_scale`` / ``visitors_for``:
   ``sig_nominal`` (matcher told the nominal SD everywhere), ``noise2x_told1x``, ``noise1x_told2x``,
   ``t3x2_told1x`` (Student-t, doubled, under-reported), ``silent_occl`` (hidden landmarks keep confidence 0.95, x3
   noise, nominal SD reported), ``zrel_comp`` (depth cue compressed x0.5), ``zrel_flip20`` (20 % of landmarks with the
   depth sign reversed), ``scale_err10`` (matcher body scale +-10 %), ``seed2`` (new visitors and noise, N = 200), and
   ``kitchen_sink`` (all of: t3 x2 told x1, 5 % outliers, silent occlusion, depth compressed and 20 % flipped,
   scale +-10 %, heading SD 15 deg).

3. **Geometry check of the "kinematic inversion" statement** in E1 README 5.2 / 6.1: turning the person by psi in front
   of the pitched camera vs orbiting a camera of the same height and pitch by -psi around the visitor (generic
   pinhole with yaw, checked against ``CameraModel.project``).

4. **Plan-level disagreement** of the ETRI inversion with the compiler over the 78-camera grid (how often an
   observable-excursion objective and a perpendicular+visible objective choose differently).

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_verify_runs.py [--quick]
Output: research/results/experiments/E1/verification/runs/ (``quick/`` for --quick)
"""
from __future__ import annotations

import ctypes
import os

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import E1_common as C  # noqa: E402
import E1_grading as G  # noqa: E402
from E1_viewplan import forward_legs  # noqa: E402
from posekiosk.core.rot import rot_y  # noqa: E402
from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_BASE_LANDMARKS, SEGMENT_CHILD, SEGMENT_PARENT  # noqa: E402
from posekiosk.core.types import BodyScale, Pose  # noqa: E402
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks  # noqa: E402
from posekiosk.posekit import CompileParams, ViewParams, compile_report, load_exercise  # noqa: E402
from posekiosk.posekit.viewplan import _best_index  # noqa: E402  (the planner's own tie rule)

OUT = C.RESULTS_DIR / "verification" / "runs"
NEW_RULES = ("near_side", "etri_leg", "etri_free", "etri_one")
SEED2 = 20261115


# ------------------------------------------------------------------------------------------- new heading rules
def etri_objective(lv, goal_quat: np.ndarray, cam, dist_m: float, headings: np.ndarray,
                   stature: float = 1.70) -> np.ndarray:
    """ETRI-style objective per heading for one leg: weighted mean over active segments of
    visibility(both endpoints, product capsule model) x sin(angle between segment and line of sight)."""
    w = np.where(lv.active, lv.importance * lv.salience, 0.0).astype(np.float64)
    if w.sum() <= 1e-9:
        return np.ones(headings.shape[0], dtype=np.float32)
    lm, _ = pose_landmarks(np.asarray(goal_quat, np.float32), BodyScale.default(stature))
    r = rot_y(np.asarray(headings, np.float32)).astype(np.float64)  # [H, 3, 3] body -> world
    world = np.einsum("hij,lj->hli", r, lm.astype(np.float64)) + np.array([0.0, 0.0, -dist_m])
    d = world[:, SEGMENT_CHILD] - world[:, SEGMENT_PARENT]  # [H, S, 3]
    mid = 0.5 * (world[:, SEGMENT_CHILD] + world[:, SEGMENT_PARENT])
    los = mid - np.asarray(cam.centre_w, np.float64)
    nd = np.linalg.norm(d, axis=-1)
    nl = np.linalg.norm(los, axis=-1)
    perp = np.linalg.norm(np.cross(d, los), axis=-1) / np.maximum(nd * nl, 1e-12)
    perp = np.where(nd > 1e-6, perp, 0.0)
    vis = np.asarray(lv.vis, np.float64)  # [H, S] product: compiled goal visibility, both endpoints
    return ((vis * perp) @ w / w.sum()).astype(np.float32)


def near_side_heading(q0: np.ndarray, q1: np.ndarray, cam, dist_m: float) -> tuple[float, str, float]:
    """Practitioner reading of the plane rule (see module docstring). Returns (heading deg, plane, mean body x)."""
    ma = C.leg_rotation_axis(q0, q1)
    plane = C.anatomical_plane(ma.normal_b)
    lm0, _ = pose_landmarks(np.asarray(q0, np.float32))
    lm1, _ = pose_landmarks(np.asarray(q1, np.float32))
    disp = np.linalg.norm(lm1[:NUM_BASE_LANDMARKS] - lm0[:NUM_BASE_LANDMARKS], axis=-1).astype(np.float64)
    xm = 0.5 * (lm0[:NUM_BASE_LANDMARKS, 0] + lm1[:NUM_BASE_LANDMARKS, 0]).astype(np.float64)
    xbar = float((disp * xm).sum() / max(disp.sum(), 1e-12))
    if plane != "sagittal":
        return float(ma.psi_a_deg), plane, xbar
    if abs(xbar) < 0.01:  # bilateral: harness tie convention (+90)
        return 90.0, plane, xbar
    rel = np.asarray(cam.centre_w, np.float64) - np.array([0.0, 0.0, -dist_m])
    for psi in (90.0, -90.0):
        eye_b = rot_y(np.float32(math.radians(psi))).astype(np.float64).T @ rel  # camera in the body frame
        if np.sign(eye_b[0]) == np.sign(xbar):
            return psi, plane, xbar
    return 90.0, plane, xbar


def add_new_rules(cases, cs: C.CamSpec, exercises) -> list[dict]:
    """Adds NEW_RULES to every slot's heads (per side). Returns rows of the heading table."""
    cam = cs.camera()
    exmap = {e[0]: e[2] for e in exercises}
    rows = []
    for case in cases:
        rep = compile_report(exmap[case.exercise], cam, CompileParams(view=ViewParams(distance_m=cs.dist_m)))
        view, comp = rep.view, rep.compiled
        assert abs(math.degrees(comp.facing) - math.degrees(case.compiled.facing)) < 1e-6
        legs = {(lv.start, lv.goal): lv for lv in view.legs}
        e_one = None
        for lv in view.legs:
            if lv.moves:
                e = etri_objective(lv, comp.poses[lv.goal].pose.quat, cam, cs.dist_m, view.headings)
                e_one = e if e_one is None else np.minimum(e_one, e)
        if e_one is None:
            e_one = np.ones(view.headings.shape[0], np.float32)
        psi_one = float(C.wrap_deg(math.degrees(float(view.headings[_best_index((e_one * view.preference).astype(np.float32), view.headings)]))))
        for slot in case.slots:
            for sd, lp in slot.legs.items():
                lv = legs[(lp.start, lp.goal)]
                q0 = comp.poses[lp.start].pose.quat
                q1 = comp.poses[lp.goal].pose.quat
                e = etri_objective(lv, q1, cam, cs.dist_m, view.headings)
                i_leg = _best_index((e * view.preference).astype(np.float32), view.headings)
                i_free = _best_index(e.astype(np.float32), view.headings)
                ns, plane, xbar = near_side_heading(q0, q1, cam, cs.dist_m)
                hh = slot.heads[sd]
                hh["etri_leg"] = float(C.wrap_deg(math.degrees(float(view.headings[i_leg]))))
                hh["etri_free"] = float(C.wrap_deg(math.degrees(float(view.headings[i_free]))))
                hh["etri_one"] = psi_one
                hh["near_side"] = ns
                rows.append({"camera": cs.label, "exercise": case.exercise, "slot": slot.index, "side": sd,
                             "leg": f"{lp.start}>{lp.goal}", "rec": hh["rec"], "rec_leg": hh["rec_leg"],
                             "plane_a": hh.get("plane_a"), "axis_a": hh.get("axis_a"),
                             "near_side": ns, "near_side_plane": plane, "near_side_xbar": round(xbar, 4),
                             "etri_leg": hh["etri_leg"], "etri_free": hh["etri_free"], "etri_one": psi_one,
                             "etri_leg_obj_max": round(float(e[i_leg]), 4),
                             "planner_leg_omega_at_etri_leg": round(float(lv.omega[i_leg]), 4),
                             "planner_leg_omega_max": round(float(lv.omega.max()), 4)})
    return rows


# --------------------------------------------------------------------------------- mismatched observation model
_ORIG_OBSERVE_FROM = C.observe_from
_ORIG_MATCHER_SCALE = G.matcher_scale
_ORIG_VISITORS_FOR = G.visitors_for
CURRENT: dict = {"cfg": None}
_LHIP, _RHIP = LANDMARK_INDEX["l_hip"], LANDMARK_INDEX["r_hip"]


def observe_mm(uv, depth, vis, scale, cam, root_w, d, model):
    """E1_common.observe_from (the harness keypoint model, unchanged) followed by the mismatch of the current variant:
    reported sigma != true sigma, biased depth cue. Derived landmarks are refilled with the product's
    fill_derived_observation."""
    obs = _ORIG_OBSERVE_FROM(uv, depth, vis, scale, cam, root_w, d, model)
    cfg = CURRENT["cfg"]
    if not cfg:
        return obs
    n = NUM_BASE_LANDMARKS
    changed = False
    if cfg.get("report_sigma_frac") is not None:
        pelvis_w = np.asarray(root_w, np.float32) + np.array([0.0, 0.53 * scale.stature_m, 0.0], np.float32)
        _, zp = cam.project(pelvis_w)
        img_h = cam.f * scale.stature_m / max(float(zp), 0.3)
        obs.sigma_px[:n] = max(1.0, float(cfg["report_sigma_frac"]) * img_h)
        changed = True
    gain, p_flip = cfg.get("zrel_gain"), cfg.get("zrel_flip_p", 0.0)
    if obs.z_rel is not None and (gain is not None or p_flip > 0.0):
        dep = np.asarray(depth, np.float32)
        zt = (dep - 0.5 * (dep[_LHIP] + dep[_RHIP])).astype(np.float32)
        z = zt * (1.0 if gain is None else float(gain))
        if p_flip > 0.0:  # deterministic per draw (common to all headings), independent of the noise values' sign
            mask = np.random.default_rng(zlib.crc32(d.e.tobytes())).random(n) < p_flip
            z[:n] = np.where(mask, -z[:n], z[:n])
        z[:n] = z[:n] + float(model.zrel_sd_m or 0.0) * d.z
        obs.z_rel = z.astype(np.float32)
        changed = True
    if changed:
        fill_derived_observation(obs)
    return obs


def matcher_scale_mm(v, p, cam, model):
    if v.scale_mode == "err10":
        return C.scaled(p.scale, 1.10 if p.idx % 2 == 0 else 0.90)
    return _ORIG_MATCHER_SCALE(v, p, cam, model)


def visitors_for_mm(v, n):
    if v.name == "seed2":
        return C.make_visitors(n, seed=SEED2, heading_sd_deg=7.5)
    if v.name == "kitchen_sink":
        vis = C.make_visitors(n, heading_sd_deg=7.5)
        return [replace(p, psi_jitter_deg=p.psi_jitter_deg * 2.0) for p in vis]
    return _ORIG_VISITORS_FOR(v, n)


MM = {  # variant name -> (G.Variant, mismatch config)
    "sig_nominal": (G.Variant("sig_nominal", note="true noise as main (x3 hidden); matcher told nominal SD everywhere"),
                    {"report_sigma_frac": 0.007}),
    "noise2x_told1x": (G.Variant("noise2x_told1x", C.ObsModel(noise_frac=0.014), note="true SD 1.4 %, reported 0.7 %"),
                       {"report_sigma_frac": 0.007}),
    "noise1x_told2x": (G.Variant("noise1x_told2x", note="true SD 0.7 % (x3 hidden), reported 1.4 % everywhere"),
                       {"report_sigma_frac": 0.014}),
    "t3x2_told1x": (G.Variant("t3x2_told1x", C.ObsModel(noise_frac=0.014, dist="t3"),
                              note="Student-t(3) SD 1.4 %, reported 0.7 %"), {"report_sigma_frac": 0.007}),
    "silent_occl": (G.Variant("silent_occl", C.ObsModel(conf_hid=0.95),
                              note="hidden landmarks keep conf 0.95, x3 noise, nominal SD reported"),
                    {"report_sigma_frac": 0.007}),
    "zrel_comp": (G.Variant("zrel_comp", note="depth cue compressed x0.5 (+ N(0, 0.10 m))"), {"zrel_gain": 0.5}),
    "zrel_flip20": (G.Variant("zrel_flip20", note="20 % of landmarks with reversed depth sign"), {"zrel_flip_p": 0.2}),
    "scale_err10": (G.Variant("scale_err10", scale_mode="err10", note="matcher body scale +-10 % (alternating)"), {}),
    "seed2": (G.Variant("seed2", note=f"main model, new seed {SEED2} for visitors, poses and noise"), {}),
    "kitchen_sink": (G.Variant("kitchen_sink", C.ObsModel(noise_frac=0.014, dist="t3", outlier_p=0.05, conf_hid=0.95),
                               scale_mode="err10", heading_sd=15.0,
                               note="t3 SD 1.4 % told 0.7 %, 5 % outliers, silent occlusion, depth x0.5 and 20 % "
                                    "flipped, scale +-10 %, heading SD 15 deg"),
                     {"report_sigma_frac": 0.007, "zrel_gain": 0.5, "zrel_flip_p": 0.2}),
}


# ------------------------------------------------------------------------------------- kinematic inversion check
def inversion_check(cs: C.CamSpec) -> dict:
    """Max pixel difference between (a) the visitor turned by psi in front of the fixed pitched camera and (b) the
    unturned visitor seen by a camera of the same height and pitch orbited by -psi about the visitor's vertical axis."""
    cam = cs.camera()
    q = Pose.rest().quat.copy()
    from posekiosk.core.rot import q_from_axis_angle
    q[C.JOINT_INDEX["l_shoulder"]] = q_from_axis_angle(np.array([0.0, 0.0, 1.0], np.float32), 1.1)
    q[C.JOINT_INDEX["r_hip"]] = q_from_axis_angle(np.array([1.0, 0.0, 0.0], np.float32), -0.8)
    lm, _ = pose_landmarks(q, BodyScale.default(1.6))
    lm = lm.astype(np.float64)
    root = np.array([0.15, 0.0, -cs.dist_m])
    r_wc = np.asarray(cam.r_wc, np.float64)
    c0 = np.asarray(cam.centre_w, np.float64)
    kk = np.array([[cam.f, 0, cam.cx], [0, cam.f, cam.cy], [0, 0, 1.0]])

    def pinhole(p_w, centre, r):
        pc = (p_w - centre) @ r
        uvw = pc @ kk.T
        return uvw[:, :2] / uvw[:, 2:3]

    worst = 0.0
    worst_self = 0.0
    for psi_deg in (-120.0, -60.0, -15.0, 30.0, 75.0, 150.0):
        rp = rot_y(np.float32(math.radians(psi_deg))).astype(np.float64)
        turned = lm @ rp.T + root
        uv_a, _ = cam.project(turned.astype(np.float32))
        worst_self = max(worst_self, float(np.max(np.abs(pinhole(turned, c0, r_wc) - uv_a))))
        rm = rot_y(np.float32(math.radians(-psi_deg))).astype(np.float64)
        c_orb = root + rm @ (c0 - root)  # camera orbited at the same height
        r_orb = rm @ r_wc  # and yawed with it (same pitch)
        uv_b = pinhole(lm + root, c_orb, r_orb)
        worst = max(worst, float(np.max(np.abs(uv_b - uv_a))))
    return {"max_px_turned_vs_orbited": worst, "max_px_generic_pinhole_vs_CameraModel": worst_self,
            "camera": cs.label}


# ---------------------------------------------------------------------------------- plan-level disagreement
def plan_disagreement(exercises, grid: list[C.CamSpec]) -> list[dict]:
    rows = []
    for cs in grid:
        cam = cs.camera()
        for ex_id, _a, ex, _p in exercises:
            rep = compile_report(ex, cam, CompileParams(view=ViewParams(distance_m=cs.dist_m)))
            view, comp = rep.view, rep.compiled
            rec = float(C.wrap_deg(math.degrees(comp.facing)))
            e_one = None
            for lv in view.legs:
                if lv.moves:
                    e = etri_objective(lv, comp.poses[lv.goal].pose.quat, cam, cs.dist_m, view.headings)
                    e_one = e if e_one is None else np.minimum(e_one, e)
            if e_one is None:
                continue
            i1 = _best_index((e_one * view.preference).astype(np.float32), view.headings)
            psi1 = float(C.wrap_deg(math.degrees(float(view.headings[i1]))))
            lo, hi = (math.degrees(x) for x in comp.facing_range)
            in_range = (lo - 1e-6 <= psi1 <= hi + 1e-6) or (lo - 1e-6 <= psi1 + 360 <= hi + 1e-6) or \
                       (lo - 1e-6 <= psi1 - 360 <= hi + 1e-6)
            om_rec = float(view.omega[view.facing_index])
            om_etri = float(view.omega[i1])
            fl = forward_legs(comp)
            leg_diff = 0
            for lp in fl:
                lv = next(l_ for l_ in view.legs if (l_.start, l_.goal) == (lp.start, lp.goal))
                e = etri_objective(lv, comp.poses[lp.goal].pose.quat, cam, cs.dist_m, view.headings)
                a = float(C.wrap_deg(math.degrees(float(view.headings[_best_index((e * view.preference).astype(np.float32), view.headings)]))))
                b = float(C.wrap_deg(math.degrees(float(view.headings[_best_index((lv.omega * view.preference).astype(np.float32), view.headings)]))))
                leg_diff += int(C.ang_diff_deg(a, b) > 1.0)
            rows.append({"camera": cs.label, "kind": cs.kind, "exercise": ex_id, "rec": rec, "etri_one": psi1,
                         "differs": bool(C.ang_diff_deg(rec, psi1) > 1.0),
                         "differs_gt15": bool(C.ang_diff_deg(rec, psi1) > 15.0 + 1e-6),
                         "etri_one_in_rec_range": bool(in_range), "omega_rec": round(om_rec, 4),
                         "omega_at_etri_one": round(om_etri, 4), "n_forward_legs": len(fl),
                         "n_legs_etri_leg_ne_rec_leg": leg_diff})
    return rows


# ----------------------------------------------------------------------------------------------------- main
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="4 exercises, N = 16, 2 variants, B = 200 (< 2 min)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-var", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    t_start = time.time()
    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    if args.quick:
        snap = C.library_snapshot()
    else:
        snap = C.wait_library_stable(log=log)
    err = C.selftest_projection(C.MAIN_CAM.camera())
    log(f"self-test projection: {err:.2e}")
    inv = inversion_check(C.MAIN_CAM)
    log(f"kinematic inversion check: {inv}")
    exercises = []
    for p in C.library_paths():
        ex = load_exercise(p)
        exercises.append((ex.id, ex.facing, replace(ex, facing="auto"), p))
    n, n_v, b = args.n, args.n_var, args.boot
    variants = list(MM)
    grid = C.camera_grid(False)
    if args.quick:
        keep = {"forward_lunge_hold", "knee_lift_march", "crossed_leg_fold", "standing_quad_stretch"}
        exercises = [e for e in exercises if e[0] in keep]
        n, n_v, b = 16, 12, 200
        variants = ["silent_occl", "kitchen_sink"]
        grid = [C.MAIN_CAM, C.LEVEL_CAM]
    log(f"{len(exercises)} exercises; N {n}, N variants {n_v}, bootstrap {b}; variants {variants}")

    # ---- plan-level disagreement ETRI inversion vs compiler over the camera grid
    t0 = time.time()
    dis = plan_disagreement(exercises, grid)
    write_csv(out / "E1v_plan_etri_vs_compiler.csv", dis)
    log(f"plan disagreement over {len(grid)} cameras: {time.time() - t0:.0f} s")

    # ---- cases at the main camera with the new rules
    level_recs = {}
    for ex_id, _a, ex, _p in exercises:
        rep = compile_report(ex, C.LEVEL_CAM.camera(), CompileParams(view=ViewParams(distance_m=C.LEVEL_CAM.dist_m)))
        level_recs[ex_id] = float(C.wrap_deg(math.degrees(rep.compiled.facing)))
    cases = G.build_cases(exercises, C.MAIN_CAM, level_recs)
    head_rows = add_new_rules(cases, C.MAIN_CAM, exercises)
    write_csv(out / "E1v_heading_conditions_main.csv", head_rows)
    pool = [(c.exercise, c.other_goal) for c in cases]

    # ---- install the harness-side wrappers (restored at the end)
    C.observe_from = observe_mm
    G.matcher_scale = matcher_scale_mm
    G.visitors_for = visitors_for_mm
    sink = G.Sink(out / "E1v_raw.csv.gz")
    try:
        conds_main = G.CONDS_ALL + NEW_RULES
        log("main model, all rules (oracle heading, all poses)")
        CURRENT["cfg"] = None
        run_block_logged(cases, C.MAIN_CAM, G.MAIN, n, G.POSES_ALL, conds_main, sink, pool, log)
        conds_v = ("rec", "front", "plane_a", "axis_a", "rec_leg") + ("near_side", "etri_leg", "etri_one")
        for name in variants:
            v, cfg = MM[name]
            CURRENT["cfg"] = cfg or None
            nn = n if name == "seed2" else n_v
            log(f"variant {name}: {v.note} (N = {nn})")
            if name == "seed2":
                C.SEED = SEED2
            try:
                run_block_logged(cases, C.MAIN_CAM, v, nn, G.POSES_MIN, conds_v, sink, pool, log)
            finally:
                C.SEED = 20261114
    finally:
        CURRENT["cfg"] = None
        C.observe_from = _ORIG_OBSERVE_FROM
        G.matcher_scale = _ORIG_MATCHER_SCALE
        G.visitors_for = _ORIG_VISITORS_FOR
        sink.close()
    log(f"{sink.count} scored observations; analysing (bootstrap {b}, variants {max(b // 2, 200)})")
    ex_rows, pooled_rows, diff_rows = G.analyse(sink, b, C.SEED, b_sens=max(b // 2, 200),
                                                refs=("rec", "rec_leg", "etri_one", "etri_leg"))
    write_csv(out / "E1v_by_exercise.csv", ex_rows)
    write_csv(out / "E1v_pooled.csv", pooled_rows)
    write_csv(out / "E1v_differences.csv", diff_rows)
    meta = {"experiment": "E1 verification runs (stronger baselines, mismatched models)", "quick": bool(args.quick),
            "runtime_s": round(time.time() - t_start, 1), "env": C.env_info(), "library": snap,
            "exercises": [{"id": e[0], "file": e[3].name, "sha256": snap.get(e[3].name, {}).get("sha256")} for e in exercises],
            "n_main": n, "n_variants": n_v, "bootstrap": b, "seed": C.SEED, "seed2": SEED2,
            "inversion_check": inv, "selftest_projection": err,
            "variants": {k: {"note": MM[k][0].note, "model": MM[k][0].model.__dict__, "scale_mode": MM[k][0].scale_mode,
                             "heading_sd": MM[k][0].heading_sd, "mismatch": MM[k][1]} for k in variants},
            "harness_switches": [
                "E1_common.observe_from wrapped (observe_mm): reported sigma / depth-cue mismatch after the unchanged model",
                "E1_grading.matcher_scale wrapped: scale_mode 'err10'",
                "E1_grading.visitors_for wrapped: 'seed2' visitors (seed 20261115), 'kitchen_sink' heading SD x2",
                "E1_common.SEED set to 20261115 during the seed2 block only (pose / observation noise seeds)",
                "all restored afterwards; nothing under posekiosk/ modified"],
            "posekiosk_sha256": C.posekiosk_file_hashes(),
            "harness_sha256": C.file_hashes([Path(__file__), Path(C.__file__), Path(G.__file__),
                                             Path(C.__file__).with_name("E1_viewplan.py")]),
            "log": log_lines}
    C.write_json(out / "E1v_meta.json", meta)
    log(f"done in {time.time() - t_start:.0f} s -> {out}")
    return 0


def run_block_logged(cases, cs, v, n, poses, conds, sink, pool, log) -> None:
    G.run_block(cases, cs, v, n, poses, conds, "oracle", sink, pool, lambda m: None)
    log(f"  {v.name}: {sink.count} observations so far")


if __name__ == "__main__":
    sys.exit(main())
