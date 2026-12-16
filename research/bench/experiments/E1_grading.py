"""Patent experiment E1, part 3: grading accuracy at the recommended, the frontal and the plane-rule heading.

P4 (research/notes/P4_prior_art_round2.md) section 4.3 E1, last bullet. Synthetic visitors (stature 1.10-1.95 m, child
and adult proportions) hold the baseline, 25 / 50 / 75 % of the goal excursion (per-joint slerp of the authored joint
rotations, ``posekiosk.kinematics.poseops.interpolate``), the goal, the mirrored goal (wrong side) and another exercise's
goal, at a heading chosen by one of the rules below. They are observed through a synthetic keypoint model (see
``E1_common.ObsModel``) and scored by the product: ``posekiosk.scoring.matcher.match_grid`` + ``posekiosk.scoring.grade.grade``
on the leg's personalised path exactly as ``posekiosk.scoring.runner.ExerciseRunner`` builds it (its own cache is used).

Heading rules (per forward leg of every library exercise):

* ``rec``      - the compiler's recommendation for the installed camera (``compile_report``, facing forced to auto);
* ``front``    - facing the kiosk (0 deg);
* ``plane_a``  - plane-of-motion rule, PCA normal of the authored displacement field, camera axis along the normal,
                 screen-side sign (|psi| <= 90) - the rule as the task defines it;
* ``plane_b``  - the same with the other sign of the normal;
* ``axis_a/b`` - (added after the pilot) the rule read as Sword's "target plane" of the moving members: the plane
                 perpendicular to the dominant segment-rotation axis (``E1_common.leg_rotation_axis``), both signs;
* ``anat_1/2`` - anatomical-plane variant for legs whose rotation axis is closest to the body's left-right axis
                 (sagittal motion): side-on, +90 / -90 deg for the authored side (mirrored for the other side);
* ``plane_best`` (analysis only) - per leg, the best of the plane-rule family above chosen *with hindsight* by the
                 observed AUC(goal vs 50 %): an optimistic upper bound for any reading of the rule;
* ``levelrec`` - the recommendation compiled for a chest-height level camera, used on the kiosk camera;
* ``rec_leg``  - (added after the pilot) the planner's optimum for this leg alone: arg max of the product's own
                 per-leg Omega (``ViewPlan.legs[..].omega`` x screen preference, the product's tie rule) - what the
                 compiler would recommend if it planned each side separately instead of one heading per exercise.

Scoring paths: ``oracle`` (primary) - match_grid + grade at the person's true heading (one heading, goal sample);
``runner`` - the product ExerciseRunner on a one-leg cycle whose facing is the rule's heading, three frames at 15 fps,
live score of the last frame (heading searched by the runner).

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_grading.py [--quick]
Output: research/results/experiments/E1/grading/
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
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import E1_common as C  # noqa: E402
from E1_viewplan import forward_legs, occlusion_off  # noqa: E402
from posekiosk.core.types import BodyScale, LegPlan, Pose  # noqa: E402
from posekiosk.engine.body import BodyEstimator  # noqa: E402
from posekiosk.kinematics.poseops import mirror_pose, pose_distance  # noqa: E402
from posekiosk.posekit import CompileParams, ViewParams, compile_report, load_exercise  # noqa: E402
from posekiosk.posekit.viewplan import _best_index  # noqa: E402  (the planner's own tie rule, used for rec_leg)
from posekiosk.scoring.grade import grade  # noqa: E402
from posekiosk.scoring.matcher import match_grid  # noqa: E402
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams  # noqa: E402

OUT = C.RESULTS_DIR / "grading"
POSES_ALL = (("base", 0.0), ("u25", 0.25), ("u50", 0.5), ("u75", 0.75), ("goal", 1.0), ("mirror", None), ("other", None))
POSES_KEY = (("base", 0.0), ("u50", 0.5), ("goal", 1.0), ("mirror", None))
POSES_MIN = (("base", 0.0), ("u50", 0.5), ("goal", 1.0))
POSE_NAMES = tuple(p for p, _ in POSES_ALL)
CONDS_ALL = ("rec", "front", "plane_a", "plane_b", "axis_a", "axis_b", "anat_1", "anat_2", "levelrec", "rec_leg")
PLANE_FAMILY = ("plane_a", "plane_b", "axis_a", "axis_b", "anat_1", "anat_2")
CONDS_MIN = ("rec", "front", "plane_a", "axis_a")
CONDS_ALT = ("rec", "front", "plane_a", "axis_a", "anat_1", "anat_2", "levelrec", "rec_leg")
RAW_FIELDS = ("camera", "variant", "path", "exercise", "slot", "leg", "side", "cond", "psi_cond_deg", "psi_true_deg",
              "psi_used_deg", "visitor", "stature", "childness", "dist", "x", "pose", "u", "score", "achievement",
              "coverage", "gate", "compliance")
GATE_LO = 0.35  # GradeParams.gate_lo: at or below this coverage the score is withheld
PASS = 0.70  # RunnerParams.theta_in: live score needed to enter a pose


# ---------------------------------------------------------------------------------------------------- cases
@dataclass
class Slot:
    """One graded leg of one exercise, both sides when the exercise alternates (visitors are split between sides)."""

    exercise: str
    index: int  #: k-th forward leg of a side
    legs: dict[str, LegPlan]  #: side ("left"/"right"/"none") -> leg
    plane: C.MotionPlane  #: PCA rule, of the authored (first) side
    axis: C.MotionPlane | None = None  #: rotation-axis rule, of the authored side
    heads: dict[str, dict[str, float]] = field(default_factory=dict)  #: side -> condition -> heading (deg)


@dataclass
class ExCase:
    exercise: str
    sides: str
    compiled: object  #: CompiledExercise for this camera (facing auto)
    one: object  #: the same with cycle = its forward legs (for the runner caches)
    slots: list[Slot]
    rec: float
    levelrec: float
    other_goal: np.ndarray  #: quaternions of this exercise's first forward goal (pool for "another exercise's goal")


def plane_heads(mp: C.MotionPlane, ma: C.MotionPlane) -> dict[str, float]:
    """Plane-rule headings of one leg: PCA rule (both signs), rotation-axis rule (both signs) and, when the rotation
    axis is closest to the body's left-right axis (sagittal motion), the two side-on views."""
    h = {"plane_a": mp.psi_a_deg, "plane_b": mp.psi_b_deg, "axis_a": ma.psi_a_deg, "axis_b": ma.psi_b_deg}
    if C.anatomical_plane(ma.normal_b) == "sagittal":
        h["anat_1"], h["anat_2"] = 90.0, -90.0
    return h


def build_cases(exercises, cs: C.CamSpec, level_recs: dict[str, float], novis_rec: bool = False) -> list[ExCase]:
    cam = cs.camera()
    cases = []
    for ex_id, _authored, ex, _p in exercises:
        params = CompileParams(view=ViewParams(distance_m=cs.dist_m))
        if novis_rec:
            with occlusion_off():
                rep_plan = compile_report(ex, cam, params)
        else:
            rep_plan = None
        rep = compile_report(ex, cam, params)
        comp = rep.compiled
        rec = float(C.wrap_deg(math.degrees((rep_plan or rep).compiled.facing)))
        view = (rep_plan or rep).view

        def leg_opt(start: str, goal: str) -> float:
            """The product planner's optimum for one leg alone (its Omega_leg x screen preference, product tie rule)."""
            for lv in view.legs:
                if (lv.start, lv.goal) == (start, goal):
                    i = _best_index((lv.omega * view.preference).astype(np.float32), view.headings)
                    return float(C.wrap_deg(math.degrees(float(view.headings[i]))))
            return float("nan")
        legs = forward_legs(comp)
        one = replace(comp, cycle=[LegPlan("move", lp.start, lp.goal, 2.0, lp.side, 1.0, False) for lp in legs],
                      repetitions=1)
        by_side: dict[str, list[LegPlan]] = {}
        for lp in legs:
            by_side.setdefault(lp.side, []).append(lp)
        sides = list(by_side)
        first = sides[0]
        slots = []
        for k, lp0 in enumerate(by_side[first]):
            mp = C.leg_motion_plane(comp.poses[lp0.start].pose.quat, comp.poses[lp0.goal].pose.quat)
            ma = C.leg_rotation_axis(comp.poses[lp0.start].pose.quat, comp.poses[lp0.goal].pose.quat)
            ph = plane_heads(mp, ma)
            s = Slot(ex_id, k, {sd: by_side[sd][k] for sd in sides if k < len(by_side[sd])}, mp, ma)
            for sd in s.legs:
                mirror = sd != first
                # (final re-run) the compiler v2 may plan the sides apart (LegPlan.facing); 'rec' is then the leg's
                # own planned facing - the shipped plan. At E1's cameras no exercise is planned per side (meta).
                lf = s.legs[sd].facing
                rec_sd = rec if lf is None or novis_rec else float(C.wrap_deg(math.degrees(lf)))
                hh = {"rec": rec_sd, "front": 0.0, "levelrec": level_recs.get(ex_id, float("nan")),
                      "rec_leg": leg_opt(s.legs[sd].start, s.legs[sd].goal)}
                for kk, vv in ph.items():
                    hh[kk] = float(C.wrap_deg(-vv)) if mirror else vv
                s.heads[sd] = hh
            slots.append(s)
        lp_first = by_side[first][0]
        cases.append(ExCase(ex_id, ex.sides, comp, one, slots, rec, level_recs.get(ex_id, float("nan")),
                            np.asarray(comp.poses[lp_first.goal].pose.quat, np.float32)))
    return cases


# ------------------------------------------------------------------------------------------------- variants
@dataclass(frozen=True)
class Variant:
    name: str
    model: C.ObsModel = C.ObsModel()
    scale_mode: str = "oracle"  #: oracle | default | err5 | bodyest
    heading_sd: float = 7.5
    pose_sd: float = 1.5
    novis: bool = False  #: scorer without the compiled visibility tables
    novis_rec: bool = False  #: 'rec' from the planner with the occlusion model off
    root_sd: float = 0.0  #: matcher's floor-point depth error (m)
    note: str = ""


MAIN = Variant("main", note="main keypoint model, oracle body scale and floor point")
SENSITIVITY = (
    Variant("noise2x", C.ObsModel(noise_frac=0.014), note="landmark SD doubled (1.4 % of image height)"),
    Variant("t3", C.ObsModel(dist="t3"), note="Student-t (3 d.o.f.) landmark noise, same SD"),
    Variant("outliers5", C.ObsModel(outlier_p=0.05), note="5 % of landmarks displaced by 5-10 % of image height"),
    Variant("occl_none", C.ObsModel(occlusion=False), note="no occlusion effect in the keypoint model (i.i.d. noise)"),
    Variant("occl_harsh", C.ObsModel(conf_hid=0.10, hid_noise_gain=5.0), note="hidden landmarks conf 0.1, SD x6"),
    Variant("no_zrel", C.ObsModel(zrel_sd_m=None), note="no relative-depth cue from the pose network"),
    Variant("scale_default", scale_mode="default", note="matcher uses default proportions at the true stature"),
    Variant("scale_err5", scale_mode="err5", note="matcher's body scale 5 % too large or too small (alternating)"),
    Variant("scale_bodyest", scale_mode="bodyest", note="matcher's scale from posekiosk.engine.body.BodyEstimator, 40 calibration frames"),
    Variant("root_err10", root_sd=0.10, note="matcher's floor point off in depth, SD 0.10 m"),
    Variant("heading_sd0", heading_sd=0.0, note="visitor stands exactly at the instructed heading"),
    Variant("heading_sd15", heading_sd=15.0, note="instructed heading followed with SD 15 deg"),
    Variant("pose_sd0", pose_sd=0.0, note="poses reproduced exactly"),
    Variant("pose_sd3", pose_sd=3.0, note="performance variability doubled (3 deg per joint axis)"),
    Variant("novis_scorer", novis=True, note="scorer ignores the compiled visibility tables (rec unchanged)"),
    Variant("novis_world", novis=True, novis_rec=True, note="scorer and planner both without the occlusion model"),
)


def visitors_for(v: Variant, n: int) -> list[C.Visitor]:
    vis = C.make_visitors(n, heading_sd_deg=7.5)
    if v.heading_sd != 7.5:  # same people, rescaled heading error (paired with the main run)
        vis = [replace(p, psi_jitter_deg=p.psi_jitter_deg * (v.heading_sd / 7.5)) for p in vis]
    return vis


def matcher_scale(v: Variant, p: C.Visitor, cam, model: C.ObsModel) -> BodyScale:
    if v.scale_mode == "default":
        return BodyScale.default(p.stature)
    if v.scale_mode == "err5":
        return C.scaled(p.scale, 1.05 if p.idx % 2 == 0 else 0.95)
    if v.scale_mode == "bodyest":
        return bodyest_scale(p, cam, model)
    return p.scale


def bodyest_scale(p: C.Visitor, cam, model: C.ObsModel) -> BodyScale:
    """posekiosk.engine.body.BodyEstimator fed 20 frames of neutral standing and 20 frames with the arms out sideways
    (the join / greeting), facing the kiosk; stature from the floor locator assumed within 2 % (SD)."""
    from posekiosk.core.rot import q_from_axis_angle
    from posekiosk.core.skeleton_def import JOINT_INDEX
    rng = np.random.default_rng([C.SEED, 7, p.idx])
    t_pose = Pose.rest().quat.copy()
    z = np.array([0.0, 0.0, 1.0], np.float32)
    t_pose[JOINT_INDEX["l_shoulder"]] = q_from_axis_angle(z, math.radians(90.0))
    t_pose[JOINT_INDEX["r_shoulder"]] = q_from_axis_angle(z, -math.radians(90.0))
    root = np.array([p.x, 0.0, -p.dist], np.float32)
    psi = math.radians(p.psi_jitter_deg)
    pb = C.pose_batch(np.stack([Pose.rest().quat, t_pose]), p.scale, cam, root, np.array([psi]))
    pelvis_depth = float(cam.project(root + np.array([0.0, 0.53 * p.stature, 0.0], np.float32))[1])
    est = BodyEstimator()
    stature = p.stature * (1.0 + 0.02 * float(rng.standard_normal()))
    for i in range(40):
        k = 0 if i < 20 else 1
        obs = C.observe_from(pb.uv[k, 0], pb.depth[k, 0], pb.vis[k, 0], p.scale, cam, root, C.draws(rng, model), model)
        # (final re-run: body-scale v2 takes the floor point as the tracker passes it; no time stamps, so every frame
        # counts at the nominal interval as before)
        est.observe(obs, cam, pelvis_depth, stature, root_w=root)
    return est.scale


# -------------------------------------------------------------------------------------------------- scoring
def _seed(*parts) -> list[int]:
    return [C.SEED] + [int(x) if isinstance(x, (int, np.integer)) else zlib.crc32(str(x).encode()) for x in parts]


class Sink:
    """Streams every scored observation to a gzip CSV and keeps compact arrays (score, coverage) for the analysis."""

    def __init__(self, path: Path) -> None:
        self.f = gzip.open(path, "wt", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(RAW_FIELDS)
        self.store: dict[tuple, dict[tuple, np.ndarray]] = {}
        self.n: dict[tuple, int] = {}
        self.count = 0

    def begin(self, key: tuple, n: int) -> None:
        self.store.setdefault(key, {})
        self.n[key] = n

    def add(self, key: tuple, ex: str, slot: int, cond: str, pose: str, visitor: int, score: float, cov: float,
            row: tuple) -> None:
        cells = self.store[key]
        cell = cells.get((ex, slot, cond, pose))
        if cell is None:
            cell = np.full((2, self.n[key]), np.nan)
            cells[(ex, slot, cond, pose)] = cell
        cell[0, visitor] = score
        cell[1, visitor] = cov
        self.w.writerow(row)
        self.count += 1

    def close(self) -> None:
        self.f.close()


def run_block(cases: list[ExCase], cs: C.CamSpec, v: Variant, n: int, poses, conds, path: str, sink: Sink,
              pool: list[tuple[str, np.ndarray]], log, k_frames: int = 3) -> None:
    """Score every (visitor, slot, pose, condition) of one camera and variant into ``sink``."""
    cam = cs.camera()
    mp = RunnerParams().match
    key_ = (cs.label, v.name, path)
    sink.begin(key_, n)
    people = visitors_for(v, n)
    t0 = time.time()
    n_eval = 0
    m_scales = {p.idx: matcher_scale(v, p, cam, v.model) for p in people}
    for ci_, case in enumerate(cases):
        others = [q for (eid, q) in pool if eid != case.exercise]
        for p in people:
            m_scale = m_scales[p.idx]
            root_true = np.array([p.x, 0.0, -p.dist], np.float32)
            root_m = root_true.copy()
            if v.root_sd > 0:
                root_m[2] -= v.root_sd * float(np.random.default_rng(_seed("root", p.idx)).standard_normal())
            runner = ExerciseRunner(case.one, m_scale, cam, RunnerParams()) if path == "oracle" else None
            for slot in case.slots:
                side = list(slot.legs)[(1 if p.side_flip else 0) % len(slot.legs)]
                lp = slot.legs[side]
                heads = slot.heads[side]
                q0 = np.asarray(case.compiled.poses[lp.start].pose.quat, np.float32)
                q1 = np.asarray(case.compiled.poses[lp.goal].pose.quat, np.float32)
                mirror_q = np.asarray(mirror_pose(Pose(q1)).quat, np.float32)
                has_mirror = float(np.max(pose_distance(mirror_q, q1))) > math.radians(1.0)
                other_q = others[zlib.crc32(f"{p.idx}|{case.exercise}".encode()) % len(others)]
                # poses of this visitor (performance noise seeded per visitor, slot and pose: common to all headings)
                quats, names, us = [], [], []
                for pname, u in poses:
                    rng = np.random.default_rng(_seed("pose", p.idx, case.exercise, slot.index, pname))
                    if pname == "mirror":
                        if not has_mirror:
                            continue
                        q = C.perform(mirror_q, mirror_q, 0.0, rng, v.pose_sd)
                    elif pname == "other":
                        q = C.perform(other_q, other_q, 0.0, rng, v.pose_sd)
                    else:
                        q = C.perform(q0, q1, u, rng, v.pose_sd)
                    quats.append(q)
                    names.append(pname)
                    us.append(np.nan if u is None else u)
                # headings: unique values of the requested conditions, plus the visitor's own error
                cond_psi = {c: heads[c] for c in conds if c in heads and np.isfinite(heads[c])}
                uniq: dict[float, list[str]] = {}
                for c, psi in cond_psi.items():
                    key = round(float(C.wrap_deg(psi)), 3)
                    uniq.setdefault(key, []).append(c)
                psis_deg = list(uniq)
                psis = np.radians(np.array(psis_deg) + p.psi_jitter_deg).astype(np.float32)
                pb = C.pose_batch(np.stack(quats), p.scale, cam, root_true, psis)
                if path == "oracle":
                    cache = runner._cache(lp)  # (runner v2: the caches are keyed by the planned facing too)
                    ig = cache.i_goal
                    vtab = cache.spec.visibility
                    if v.novis or vtab is None:
                        spec1 = replace(cache.spec, visibility=None, vis_headings=None)
                    else:
                        spec1 = replace(cache.spec, visibility=vtab[ig:ig + 1] if vtab.shape[0] > 1 else vtab)
                    targ = cache.targets[ig:ig + 1]
                for pi_, pname in enumerate(names):
                    d_list = [C.draws(np.random.default_rng(_seed("obs", p.idx, case.exercise, slot.index, pname, f)),
                                      v.model) for f in range(1 if path == "oracle" else k_frames)]
                    for hi, key in enumerate(psis_deg):
                        if path == "oracle":
                            obs = C.observe_from(pb.uv[pi_, hi], pb.depth[pi_, hi], pb.vis[pi_, hi], p.scale, cam,
                                                 root_true, d_list[0], v.model)
                            grid = match_grid(targ, spec1, obs, cam, root_m, psis[hi:hi + 1], m_scale.stature_m, mp,
                                              baseline_b=cache.baseline)
                            g = grade(grid, spec1, cache.leg, 0, 0)
                            res = (g.score, g.achievement, g.coverage, g.gate, g.compliance, float(psis[hi]))
                        else:
                            ex1 = replace(case.one, cycle=[LegPlan("move", lp.start, lp.goal, 2.0, lp.side, 1.0, False)],
                                          facing=math.radians(key),
                                          facing_range=(math.radians(key) - 0.5, math.radians(key) + 0.5))
                            r = ExerciseRunner(ex1, m_scale, cam, RunnerParams())
                            st = None
                            for f in range(k_frames):
                                obs = C.observe_from(pb.uv[pi_, hi], pb.depth[pi_, hi], pb.vis[pi_, hi], p.scale, cam,
                                                     root_true, d_list[f], v.model)
                                st = r.update(obs, root_m, f / 15.0)
                            res = (st.score, st.achievement, st.coverage, 1.0 if st.can_see else 0.0, st.compliance,
                                   float(st.heading))
                        n_eval += 1
                        for c in uniq[key]:
                            sink.add(key_, case.exercise, slot.index, c, pname, p.idx, float(res[0]), float(res[2]), (
                                cs.label, v.name, path, case.exercise, slot.index, f"{lp.start}>{lp.goal}", side, c,
                                round(cond_psi[c], 2), round(key + p.psi_jitter_deg, 2), round(math.degrees(res[5]), 2),
                                p.idx, round(p.stature, 3), round(p.childness, 3), round(p.dist, 3), round(p.x, 3),
                                pname, us[pi_], round(float(res[0]), 5), round(float(res[1]), 5),
                                round(float(res[2]), 5), round(float(res[3]), 5), round(float(res[4]), 5)))
        log(f"  {cs.label} {v.name} {path}: {ci_ + 1}/{len(cases)} {case.exercise} ({n_eval} evals, {time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------- analysis
def side_table(sink: Sink, key: tuple, cases: list[ExCase]) -> list[dict]:
    """Main run, alternating exercises: metrics of each side separately (even visitors = first side, odd = second)."""
    out = []
    store = sink.store.get(key, {})
    n = sink.n.get(key, 0)
    for case in cases:
        for slot in case.slots:
            sides = list(slot.legs)
            if len(sides) < 2:
                continue
            for cond in CONDS_ALL:
                g = store.get((case.exercise, slot.index, cond, "goal"))
                h = store.get((case.exercise, slot.index, cond, "u50"))
                bse = store.get((case.exercise, slot.index, cond, "base"))
                if g is None or h is None or bse is None:
                    continue
                for par, sd in enumerate(sides):
                    sel = np.arange(n) % 2 == par
                    out.append({"camera": key[0], "exercise": case.exercise, "slot": slot.index, "side": sd, "cond": cond,
                                "psi_cond_deg": round(slot.heads[sd].get(cond, float("nan")), 1),
                                "n": int(sel.sum()), "auc_goal_base": round(C.auc(g[0, sel], bse[0, sel]), 4),
                                "auc_goal_u50": round(C.auc(g[0, sel], h[0, sel]), 4),
                                "gate_closed_goal": round(float(np.mean(g[1, sel] <= GATE_LO)), 4),
                                "mean_goal": round(float(np.mean(g[0, sel])), 4),
                                "mean_u50": round(float(np.mean(h[0, sel])), 4)})
    return out


def analyse(sink: Sink, b: int, seed: int, b_sens: int | None = None,
            refs: tuple[str, ...] = ("rec",)) -> tuple[list[dict], list[dict], list[dict]]:
    """Per-exercise and pooled metrics with percentile bootstrap CIs over visitors (paired across conditions).
    ``b_sens`` replicates (default ``b``) for the sensitivity variants; differences are ``ref - other`` for every
    reference condition in ``refs``."""
    ex_rows, pooled_rows, diff_rows = [], [], []
    for key, store in sink.store.items():
        n = sink.n[key]
        cells: dict[tuple, dict[str, np.ndarray]] = {}
        for (ex, slot, cond, pose), arr2 in store.items():
            cells.setdefault((ex, slot, cond), {})[pose] = arr2
        idx = C.boot_indices(n, b if (key[1] == "main" or b_sens is None) else b_sens, seed)
        allidx = np.concatenate((np.arange(n)[None], idx), axis=0)  # row 0 = the observed sample
        # per (exercise, slot, cond): metric arrays over [B+1]
        per: dict[tuple, dict[str, np.ndarray]] = {}
        for (ex, slot, cond), pdict in cells.items():
            def arr(pose: str, what: int = 0) -> np.ndarray | None:
                d = pdict.get(pose)
                if d is None or not np.all(np.isfinite(d[what])):
                    return None
                return d[what].astype(np.float64)
            goal, base, u50 = arr("goal"), arr("base"), arr("u50")
            if goal is None or base is None or u50 is None:
                continue
            m: dict[str, np.ndarray] = {}
            G = goal[allidx]
            m["auc_goal_base"] = C.auc_rows(G, base[allidx])
            m["auc_goal_u50"] = C.auc_rows(G, u50[allidx])
            mir, oth = arr("mirror"), arr("other")
            if mir is not None:
                m["auc_goal_mirror"] = C.auc_rows(G, mir[allidx])
                m["fp_mirror"] = (mir[allidx] >= PASS).mean(axis=1)
            if oth is not None:
                m["auc_goal_other"] = C.auc_rows(G, oth[allidx])
            levels = [("base", 0.0), ("u25", 0.25), ("u50", 0.5), ("u75", 0.75), ("goal", 1.0)]
            lv = [(arr(pn), u) for pn, u in levels if arr(pn) is not None]
            ys = np.concatenate([a[allidx] for a, _ in lv], axis=1)
            xs = np.concatenate([np.full((allidx.shape[0], n), u) for _, u in lv], axis=1)
            m["spearman"] = C.spearman_rows(xs, ys)
            m["n_levels"] = np.full(allidx.shape[0], float(len(lv)))
            cg = arr("goal", 1)
            m["gate_closed_goal"] = (cg[allidx] <= GATE_LO).mean(axis=1)
            covs = np.concatenate([arr(pn, 1)[allidx] for pn, _ in levels if arr(pn, 1) is not None], axis=1)
            m["gate_closed_levels"] = (covs <= GATE_LO).mean(axis=1)
            m["pass_goal"] = (G >= PASS).mean(axis=1)
            m["fp_u50"] = (u50[allidx] >= PASS).mean(axis=1)
            m["fp_base"] = (base[allidx] >= PASS).mean(axis=1)
            m["mean_goal"] = G.mean(axis=1)
            m["mean_u50"] = u50[allidx].mean(axis=1)
            m["mean_base"] = base[allidx].mean(axis=1)
            m["sep"] = (G - u50[allidx])  # per visitor, for paired effect sizes
            per[(ex, slot, cond)] = m
        # exercise level: mean over slots
        exs = sorted({k[0] for k in per})
        conds = sorted({k[2] for k in per}, key=lambda c: CONDS_ALL.index(c) if c in CONDS_ALL else 99)
        metrics = [k for k in ("auc_goal_base", "auc_goal_u50", "auc_goal_mirror", "auc_goal_other", "spearman",
                               "gate_closed_goal", "gate_closed_levels", "pass_goal", "fp_u50", "fp_base", "fp_mirror",
                               "mean_goal", "mean_u50", "mean_base")]
        exv: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        for ex in exs:
            for cond in conds:
                slots = [per[k] for k in per if k[0] == ex and k[2] == cond]
                if not slots:
                    continue
                agg = {}
                for mt in metrics:
                    vals = [s[mt] for s in slots if mt in s]
                    if vals:
                        agg[mt] = np.nanmean(np.stack(vals), axis=0)
                agg["sep"] = np.mean(np.stack([s["sep"] for s in slots]), axis=0)
                exv[(ex, cond)] = agg
                row = {"camera": key[0], "variant": key[1], "path": key[2], "exercise": ex, "cond": cond, "n_visitors": n,
                       "n_slots": len(slots)}
                for mt in metrics:
                    if mt in agg:
                        lo, hi = C.ci(agg[mt][1:])
                        row[mt] = round(float(agg[mt][0]), 4)
                        row[mt + "_lo"] = round(lo, 4)
                        row[mt + "_hi"] = round(hi, 4)
                ex_rows.append(row)
        # plane rule, best variant per slot (oracle choice by the observed AUC(goal vs 50 %), favourable to the rule)
        plane_conds = [c for c in PLANE_FAMILY if c in conds]
        if plane_conds:
            for ex in exs:
                slots_k = sorted({k[1] for k in per if k[0] == ex})
                best_slots = []
                for sl in slots_k:
                    cands = [(per[(ex, sl, c)]["auc_goal_u50"][0], c) for c in plane_conds if (ex, sl, c) in per]
                    if cands:
                        best_slots.append(per[(ex, sl, max(cands)[1])])
                if best_slots:
                    agg = {}
                    for mt in metrics:
                        vals = [s[mt] for s in best_slots if mt in s]
                        if vals:
                            agg[mt] = np.nanmean(np.stack(vals), axis=0)
                    agg["sep"] = np.mean(np.stack([s["sep"] for s in best_slots]), axis=0)
                    exv[(ex, "plane_best")] = agg
                    row = {"camera": key[0], "variant": key[1], "path": key[2], "exercise": ex, "cond": "plane_best",
                           "n_visitors": n, "n_slots": len(best_slots)}
                    for mt in metrics:
                        if mt in agg:
                            lo, hi = C.ci(agg[mt][1:])
                            row[mt] = round(float(agg[mt][0]), 4)
                            row[mt + "_lo"] = round(lo, 4)
                            row[mt + "_hi"] = round(hi, 4)
                    ex_rows.append(row)
            conds = conds + ["plane_best"]
        # pooled: mean over exercises (exercises with the condition)
        pooled: dict[str, dict[str, np.ndarray]] = {}
        for cond in conds:
            have = [ex for ex in exs if (ex, cond) in exv]
            agg = {}
            for mt in metrics:
                vals = [exv[(ex, cond)][mt] for ex in have if mt in exv[(ex, cond)]]
                if vals:
                    agg[mt] = np.nanmean(np.stack(vals), axis=0)
            pooled[cond] = agg
            row = {"camera": key[0], "variant": key[1], "path": key[2], "cond": cond, "n_exercises": len(have),
                   "n_visitors": n}
            for mt in metrics:
                if mt in agg:
                    lo, hi = C.ci(agg[mt][1:])
                    row[mt] = round(float(agg[mt][0]), 4)
                    row[mt + "_lo"] = round(lo, 4)
                    row[mt + "_hi"] = round(hi, 4)
            pooled_rows.append(row)
        # differences ref - other condition (pooled and per exercise), with paired effect size d_z on the separation
        for ref, other in [(r_, c) for r_ in refs if r_ in conds for c in conds if c != r_]:
            for scope in ["pooled"] + exs:
                if scope == "pooled":
                    have = [ex for ex in exs if (ex, ref) in exv and (ex, other) in exv]
                    if not have:
                        continue
                    a = {mt: np.nanmean(np.stack([exv[(ex, ref)][mt] for ex in have]), axis=0)
                         for mt in metrics if all(mt in exv[(ex, ref)] and mt in exv[(ex, other)] for ex in have)}
                    o = {mt: np.nanmean(np.stack([exv[(ex, other)][mt] for ex in have]), axis=0) for mt in a}
                    sep_d = np.mean(np.stack([exv[(ex, ref)]["sep"] - exv[(ex, other)]["sep"] for ex in have]), axis=0)
                else:
                    if (scope, ref) not in exv or (scope, other) not in exv:
                        continue
                    a = {mt: exv[(scope, ref)][mt] for mt in metrics if mt in exv[(scope, ref)] and mt in exv[(scope, other)]}
                    o = {mt: exv[(scope, other)][mt] for mt in a}
                    sep_d = exv[(scope, ref)]["sep"] - exv[(scope, other)]["sep"]
                    have = [scope]
                row = {"camera": key[0], "variant": key[1], "path": key[2], "scope": scope, "comparison": f"{ref}-{other}",
                       "n_exercises": len(have)}
                for mt in a:
                    dd = a[mt] - o[mt]
                    lo, hi = C.ci(dd[1:])
                    row["d_" + mt] = round(float(dd[0]), 4)
                    row["d_" + mt + "_lo"] = round(lo, 4)
                    row["d_" + mt + "_hi"] = round(hi, 4)
                d0 = sep_d[0]
                row["dz_separation"] = round(float(np.mean(d0) / max(np.std(d0, ddof=1), 1e-9)), 4)
                diff_rows.append(row)
    return ex_rows, pooled_rows, diff_rows


def write_csv(path: Path, rows: list[dict], gz: bool = False) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    opener = (lambda p: gzip.open(p, "wt", newline="", encoding="utf-8")) if gz else \
        (lambda p: open(p, "w", newline="", encoding="utf-8"))
    with opener(path) as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="4 exercises, 24 visitors, 3 sensitivities, < 2 min")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for a stable library (debugging only)")
    ap.add_argument("--n", type=int, default=200, help="visitors per condition (main run and alternative cameras)")
    ap.add_argument("--n-sens", type=int, default=100, help="visitors per sensitivity condition and runner path")
    ap.add_argument("--boot", type=int, default=2000)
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
            log(f"WARNING (not waiting): library files changed < 10 min ago: {young}")
    else:
        snap = C.wait_library_stable(log=log)
    err = C.selftest_projection(C.MAIN_CAM.camera())
    log(f"self-test: batched projection / visibility vs posekiosk.scoring.synth: max deviation {err:.2e} (px, mm, 1e-3)")
    if err > 1e-2:
        raise RuntimeError("projection self-test failed")
    decks = C.deck_ids()
    exercises = []
    for p in C.library_paths():
        ex = load_exercise(p)
        exercises.append((ex.id, ex.facing, replace(ex, facing="auto"), p))
    n, n_s, b = args.n, args.n_sens, args.boot
    sens = SENSITIVITY
    alt = C.ALT_CAMS
    if args.quick:
        keep = {"forward_lunge_hold", "neck_side_tilt", "crossed_leg_fold", "standing_knee_hug"}
        exercises = [e for e in exercises if e[0] in keep]
        n, n_s, b = 24, 16, 200
        sens = tuple(v for v in SENSITIVITY if v.name in ("occl_none", "scale_default", "novis_world"))
        alt = C.ALT_CAMS[:1]
    log(f"{len(exercises)} exercises; N main {n}, N sensitivity {n_s}, bootstrap {b}")

    # level-camera recommendations (the 'compiled for the wrong camera' condition)
    level_recs = {}
    for ex_id, _a, ex, _p in exercises:
        rep = compile_report(ex, C.LEVEL_CAM.camera(), CompileParams(view=ViewParams(distance_m=C.LEVEL_CAM.dist_m)))
        level_recs[ex_id] = float(C.wrap_deg(math.degrees(rep.compiled.facing)))
    sink = Sink(OUT / "E1_grading_raw.csv.gz")
    cases_main = build_cases(exercises, C.MAIN_CAM, level_recs)
    pool = [(c.exercise, c.other_goal) for c in cases_main]
    heads_rows = []
    for c in cases_main:
        for s in c.slots:
            for sd, hh in s.heads.items():
                heads_rows.append({"exercise": c.exercise, "slot": s.index, "side": sd, "leg": f"{s.legs[sd].start}>{s.legs[sd].goal}",
                                   **{k: round(v, 2) for k, v in hh.items()}, "pca_planarity_l3_l2": round(s.plane.planarity, 3),
                                   "pca_verticality": round(s.plane.verticality, 3),
                                   "axis_l2_l1": round(s.axis.planarity, 3) if s.axis else None,
                                   "anatomical_plane": C.anatomical_plane(s.axis.normal_b) if s.axis else None})
    write_csv(OUT / "E1_heading_conditions_main.csv", heads_rows)

    log("main run (oracle heading, all poses and conditions)")
    run_block(cases_main, C.MAIN_CAM, MAIN, n, POSES_ALL, CONDS_ALL, "oracle", sink, pool, log)
    log("runner path (ExerciseRunner, 3 frames)")
    run_block(cases_main, C.MAIN_CAM, MAIN, n_s, POSES_MIN, CONDS_MIN, "runner", sink, pool, log)
    for v in sens:
        log(f"sensitivity {v.name}: {v.note}")
        cases_v = build_cases(exercises, C.MAIN_CAM, level_recs, novis_rec=True) if v.novis_rec else cases_main
        run_block(cases_v, C.MAIN_CAM, v, n_s, POSES_MIN, CONDS_MIN, "oracle", sink, pool, log)
    alt_cases = {}
    for cs in alt:
        log(f"alternative camera {cs.label}")
        alt_cases[cs.label] = build_cases(exercises, cs, level_recs)
        run_block(alt_cases[cs.label], cs, MAIN, n, POSES_KEY, CONDS_ALT, "oracle", sink, pool, log)
        hr = []
        for c in alt_cases[cs.label]:
            for s in c.slots:
                for sd, hh in s.heads.items():
                    hr.append({"camera": cs.label, "exercise": c.exercise, "slot": s.index, "side": sd,
                               **{k: round(v_, 2) for k, v_ in hh.items()}})
        write_csv(OUT / f"E1_heading_conditions_{cs.label}.csv", hr)
    sink.close()
    log(f"{sink.count} scored observations; analysing (bootstrap {b})")
    # Differences against the compiler's recommendation and (post-pilot addition) against the planner's per-leg optimum,
    # the like-for-like comparison with the per-side plane rule.
    ex_rows, pooled_rows, diff_rows = analyse(sink, b, C.SEED, b_sens=max(b // 2, 200), refs=("rec", "rec_leg"))
    write_csv(OUT / "E1_grading_by_exercise.csv", ex_rows)
    write_csv(OUT / "E1_grading_pooled.csv", pooled_rows)
    write_csv(OUT / "E1_grading_differences.csv", diff_rows)
    write_csv(OUT / "E1_grading_by_side.csv", side_table(sink, (C.MAIN_CAM.label, "main", "oracle"), cases_main))
    meta = {"experiment": "E1 part 3 (grading accuracy by heading rule)", "quick": bool(args.quick),
            "runtime_s": round(time.time() - t_start, 1), "env": C.env_info(), "library": snap,
            "exercises": [{"id": e[0], "deck": decks.get(e[0], ""), "file": e[3].name,
                           "sha256": snap.get(e[3].name, {}).get("sha256"), "authored_facing": e[1]} for e in exercises],
            "main_camera": C.MAIN_CAM.label, "alt_cameras": [c.label for c in alt], "level_camera": C.LEVEL_CAM.label,
            "level_recs_deg": level_recs, "rec_main_deg": {c.exercise: c.rec for c in cases_main},
            "per_side_legs_main": sum(1 for c in cases_main for s in c.slots for lp in s.legs.values()
                                      if lp.facing is not None),
            "n_main": n, "n_sens": n_s, "bootstrap": b, "seed": C.SEED,
            "variants": [{"name": v.name, "note": v.note, "model": v.model.__dict__, "scale_mode": v.scale_mode,
                          "heading_sd": v.heading_sd, "pose_sd": v.pose_sd, "novis": v.novis, "novis_rec": v.novis_rec,
                          "root_sd": v.root_sd} for v in (MAIN,) + tuple(sens)],
            "posekiosk_sha256": C.posekiosk_file_hashes(),
            "harness_sha256": C.file_hashes([Path(__file__), Path(C.__file__), Path(C.__file__).with_name("E1_viewplan.py")]),
            "log": log_lines}
    C.write_json(OUT / "E1_grading_meta.json", meta)
    log(f"done in {time.time() - t_start:.0f} s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
