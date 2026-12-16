"""Patent experiment E6, part 1: pose-wall pass-rate parity and false passes (research/notes/P4_prior_art_round2.md 4.3).

Question (P4 3.4 / D5 and dependent claim 15): does an opening that *is* the calibrated, personalised projection of the
authored goal, judged by POSEKIOSK's matcher + grade, behave measurably differently from the published wall mechanics
(Softkinetic EP2398568A1: an opening the player's body must fit, "customized ... size, shape"), i.e. a silhouette
scored by overlap?

Synthetic players (no images of people) of stature 1.10-1.95 m with adult or child proportions stand in the kiosk's
play zone in front of a high, pitched camera and perform each wall pose of ``library/courses.json`` correctly,
partially (part of the way from neutral) or wrongly (another wall pose, the mirror image, or just standing). Methods:

* B1 ``iou_fixed``   - IoU of the player's silhouette with the authored mannequin at nominal adult proportions
  (1.70 m), drawn at the player's own floor point (alignment given to the baseline for free) facing the screen;
* B2 ``iou_height``  - the same opening scaled to the player's height (the true stature, default proportions);
* B3 ``iou_body``    - the opening in the player's *exact* body proportions (true body; the examiner's combination
  Softkinetic + Joyfun/LG proportions, given oracle knowledge);
* POSEKIOSK ``posekiosk_P``  - the product path: the wall pose run as the inline exercise the app sends
  (``posekiosk.app.games.content.inline_exercise``) compiled for the camera (``posekiosk.posekit.compiler``), scored frame by
  frame by ``posekiosk.scoring.runner.ExerciseRunner`` with the body scale and floor point that the product's
  ``PersonLocator`` + ``BodyEstimator`` learnt from a synthetic 3 s body check, judged by the product's
  ``posekiosk.app.games.wall.WallGame`` (mean live score in the 1.2 s window >= 0.60);
* ablations (same runner, same frames): ``posekiosk_O`` oracle body scale and floor point, ``posekiosk_S`` default
  proportions at the estimated stature (stature-only personalisation), ``posekiosk_N`` no personalisation (default
  1.70 m adult).

IoU thresholds are tuned in-sample to the most favourable value for each baseline (Youden on correct vs wrong, pooled
and per pose); POSEKIOSK keeps the product's untuned pass mark.

Run: ``python research/bench/experiments/E6_wall.py [--quick] [--variant NAME] [--visitors N] [--workers 2]``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001 - must come first: sets thread limits and priority before NumPy loads

import argparse
import copy
import csv
import json
import math
import multiprocessing as mp
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from posekiosk.app.games import content
from posekiosk.app.games.wall import WallConfig, WallGame, WallPose
from posekiosk.core.types import BodyScale, Pose
from posekiosk.engine.body import BodyEstimator
from posekiosk.geometry.floor import PersonLocator
from posekiosk.kinematics.anatomy import spec_from_pose
from posekiosk.kinematics.poseops import mirror_pose
from posekiosk.posekit.compiler import compile_report, nominal_camera
from posekiosk.posekit.io import load_exercise
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams

KINDS = ("correct", "partial", "wrong_other", "wrong_mirror", "still")
WRONG = ("wrong_other", "wrong_mirror", "still")
BANDS = ((1.10, 1.25), (1.25, 1.40), (1.40, 1.55), (1.55, 1.70), (1.70, 1.85), (1.85, 1.95))
CELLS: tuple[tuple[str, int], ...] = tuple(("adult", b) for b in range(6)) + tuple(("child", b) for b in range(3))
ARMS = ("P", "O", "S", "N")
IOU = ("iou_fixed", "iou_height", "iou_body")


@dataclass
class Settings:
    variant: str = "main"
    visitors: int = 200  #: per cell
    ablate_every: int = 2  #: POSEKIOSK ablation arms (O, S, N) run on every n-th visitor
    arms: tuple[str, ...] = ARMS
    fps: float = 10.0
    preroll_s: float = 0.4
    bodycheck_frames: int = 45
    bodycheck_fps: float = 15.0
    exec_sd_deg: float = 4.0
    heading_sd_deg: float = 8.0
    dist_m: tuple[float, float] = (2.0, 3.2)
    lateral_m: tuple[float, float] = (-0.4, 0.4)
    partial_u: tuple[float, float] = (0.3, 0.6)
    noise: dict = field(default_factory=dict)  #: NoiseModel overrides
    child: str = "child"  #: "child" or "strong_child"
    scale_err: float = 0.0  #: POSEKIOSK's body scale multiplied by (1 +- scale_err), random sign per visitor
    calib_pitch_deg: float = 0.0  #: POSEKIOSK's camera model errs by this much pitch ...
    calib_height_m: float = 0.0  #: ... and lens height (observations use the true camera)
    portrait: bool = False  #: camera mounted on its side: 1080x1920, horizontal FOV 46.7 deg
    cells_per_stature: float = 140.0


VARIANTS: dict[str, dict] = {
    "main": {},
    "noise2x": {"noise": {"frac": 0.015}},
    "heavy_tails": {"noise": {"tails": "t3", "outlier_p": 0.03}},
    "exec8": {"exec_sd_deg": 8.0},
    "scale_err8": {"scale_err": 0.08},
    "calib_err": {"calib_pitch_deg": 3.0, "calib_height_m": 0.10},
    "strong_child": {"child": "strong_child"},
    "portrait": {"portrait": True},
}


# ------------------------------------------------------------------------------------------------------- content
def wall_pose_ids() -> list[str]:
    doc = json.loads((C.LIB_DIR / "courses.json").read_text(encoding="utf-8"))
    return [str(x) for x in doc["wall_poses"]]


class World:
    """Per-process caches: the compiled library (poses, specs) and the inline wall exercises per camera."""

    def __init__(self, s: Settings) -> None:
        self.s = s
        self.lib_paths = sorted(C.LIB_DIR.glob("*.exercise.json"))
        self.exercises = {}
        for p in self.lib_paths:
            ex = load_exercise(p)
            self.exercises[ex.id] = (p, ex)
        nominal = nominal_camera()
        self.nominal = {eid: compile_report(ex, nominal).compiled for eid, (_, ex) in self.exercises.items()}
        self.pose_ids = wall_pose_ids()
        self.quats: dict[str, np.ndarray] = {}
        self.specs: dict[str, dict] = {}
        self.one_sided: dict[str, bool] = {}
        for pid in self.pose_ids:
            ex_id, _, key = pid.partition("#")
            pose = self.nominal[ex_id].poses[key].pose
            self.quats[pid] = np.asarray(pose.quat, np.float32)
            self.specs[pid] = spec_from_pose(pose)  # what the app's exercise info holds (session.library._spec)
            mq = mirror_pose(Pose(self.quats[pid])).quat
            self.one_sided[pid] = bool(np.max(np.abs(np.abs((mq * self.quats[pid]).sum(-1)) - 1.0)) > 1e-5)
        if s.portrait:
            hfov = math.degrees(2 * math.atan(540.0 / nominal.f))
            self.cams = [C.kiosk_camera(h, p, width=1080, height=1920, hfov=hfov) for h, p in C.CAMERA_CONFIGS]
        else:
            self.cams = [C.kiosk_camera(h, p) for h, p in C.CAMERA_CONFIGS]
        # POSEKIOSK's camera model (equal to the true camera unless a calibration error is simulated)
        self.models = [C.kiosk_camera(h + s.calib_height_m, p + s.calib_pitch_deg, width=cam.width, height=cam.height,
                                      hfov=math.degrees(cam.hfov)) for cam, (h, p) in zip(self.cams, C.CAMERA_CONFIGS)]
        self.inline = {}
        self.inline_warnings = {}
        for pid in self.pose_ids:
            ex_id, _, key = pid.partition("#")
            doc = content.inline_exercise(WallPose(ex_id, key, self.specs[pid], {"en": pid}, False))
            for ci, model in enumerate(self.models):
                rep = compile_report(doc, model)
                self.inline[(pid, ci)] = rep.compiled
                self.inline_warnings[(pid, ci)] = [w.code for w in rep.warnings]


_WORLD: World | None = None


def _init(s: Settings) -> None:
    global _WORLD
    C.set_low_priority()
    _WORLD = World(s)


def _true_body(cell: tuple[str, int], rng: np.random.Generator, s: Settings) -> tuple[float, BodyScale, float]:
    kind, band = cell
    lo, hi = BANDS[band]
    stature = float(rng.uniform(lo, hi))
    childness = 1.0 if kind == "child" else 0.0
    child = C.STRONG_CHILD if s.child == "strong_child" else C.CHILD
    factors = C.visitor_factors(childness, rng, 0.03, child)
    return stature, C.make_scale(stature, factors), childness


# ------------------------------------------------------------------------------------------------------- visitor
def run_visitor(task: tuple[int, int]) -> list[dict]:
    w = _WORLD
    assert w is not None
    s = w.s
    cell_i, v_i = task
    cell = CELLS[cell_i]
    rng = C.seeds_for(zlib.crc32(s.variant.encode()) if s.variant != "main" else 0, cell_i, v_i)
    nm = C.NoiseModel(**s.noise)
    stature, scale, childness = _true_body(cell, rng, s)
    cam_i = int(rng.integers(0, len(w.cams)))
    cam, model = w.cams[cam_i], w.models[cam_i]
    d = float(rng.uniform(*s.dist_m))
    x = float(rng.uniform(*s.lateral_m))
    root = np.array([x, 0.0, -d], np.float32)

    # ---- body check: 3 s of neutral standing, fed to the product's locator and body estimator as the tracker does
    loc, be = PersonLocator(), BodyEstimator()
    q_bc = C.perturb(Pose.rest().quat, rng, 2.0)
    psi_bc = math.radians(float(rng.normal(0.0, 5.0)))
    lm_w, jp_w = C.world_pose(q_bc, scale, root, psi_bc)
    vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
    t_loc = 0.0
    last = None
    for i in range(s.bodycheck_frames):
        t_loc = i / s.bodycheck_fps
        obs = C.make_observation(lm_w, cam, stature, rng, nm, vis)
        last = loc.update(obs, model, be.scale, t_loc)  # = posekiosk.engine.tracker.Tracker._apply
        if last.valid:  # (final re-run: the body-scale v2 tracker call, with root_w, t_s and person_changed)
            be.observe(obs, model, last.depth_m, last.stature_m, root_w=last.root_w, t_s=t_loc)
            if be.person_changed:
                loc.reset()
    est_scale = be.scale.copy()
    est_stature = float(loc.stature_m) if math.isfinite(loc.stature_m) else 1.70
    bc_root = last.root_w.copy() if (last is not None and last.valid) else np.array([0.0, 0.0, -2.5], np.float32)
    if s.scale_err > 0:
        k = 1.0 + s.scale_err * (1.0 if rng.random() < 0.5 else -1.0)
        est_scale = BodyScale(est_scale.stature_m * k, est_scale.joint_scale * k, est_scale.landmark_scale * k)
        est_stature *= k
    scales = {"P": est_scale, "O": scale, "S": BodyScale.default(est_stature), "N": BodyScale.default(1.70)}
    arms = [a for a in s.arms if a == "P" or (v_i % max(s.ablate_every, 1) == 0)]

    rows = []
    one_sided = [p for p in w.pose_ids if w.one_sided[p]]
    cfg = WallConfig()
    for kind in KINDS:
        target = str(rng.choice(one_sided if kind == "wrong_mirror" else w.pose_ids))
        tq = w.quats[target]
        u = float("nan")
        other = ""
        if kind == "correct":
            performed = C.perturb(tq, rng, s.exec_sd_deg)
        elif kind == "partial":
            u = float(rng.uniform(*s.partial_u))
            performed = C.perturb(C.partial(tq, u), rng, s.exec_sd_deg)
        elif kind == "wrong_other":
            mirror_id = target[:-2] if target.endswith("~m") else target + "~m"
            other = str(rng.choice([p for p in w.pose_ids if p not in (target, mirror_id)]))
            performed = C.perturb(w.quats[other], rng, s.exec_sd_deg)
        elif kind == "wrong_mirror":
            performed = C.perturb(mirror_pose(Pose(tq)).quat, rng, s.exec_sd_deg)
        else:
            performed = C.perturb(Pose.rest().quat, rng, s.exec_sd_deg)
        psi = math.radians(float(rng.normal(0.0, s.heading_sd_deg)))
        lm_w, jp_w = C.world_pose(performed, scale, root, psi)
        vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
        tgt_lm, _ = C.world_pose(tq, scale, root, 0.0)
        row = {
            "variant": s.variant, "cell": cell_i, "prop": cell[0], "band": cell[1], "visitor": cell_i * 100000 + v_i,
            "stature": round(stature, 4), "childness": childness, "cam": cam_i, "cam_h": C.CAMERA_CONFIGS[cam_i][0],
            "cam_pitch": C.CAMERA_CONFIGS[cam_i][1], "dist": round(d, 3), "x": round(x, 3),
            "heading_deg": round(math.degrees(psi), 2), "kind": kind, "target": target, "other": other,
            "u": round(u, 3) if u == u else "", "est_stature": round(est_stature, 4),
            "est_root_err_m": round(float(np.linalg.norm((bc_root - root)[[0, 2]])), 4),
            "oof_performed": round(C.out_of_frame_share(lm_w, cam), 4),
            "oof_target": round(C.out_of_frame_share(tgt_lm, cam), 4),
        }
        # ---- baselines: silhouette IoU (noise-free silhouettes, oracle floor point and stature/body)
        player = C.silhouette_caps(performed, scale, root, psi, cam)
        tmpl = [C.silhouette_caps(tq, BodyScale.default(1.70), root, 0.0, cam),
                C.silhouette_caps(tq, BodyScale.default(stature), root, 0.0, cam),
                C.silhouette_caps(tq, scale, root, 0.0, cam)]
        _, depth = cam.project(lm_w)
        stature_px = cam.f * stature / max(float(depth[C.LANDMARK_INDEX["pelvis"]]), 0.3)
        ious = C.iou_many(player, tmpl, cam, s.cells_per_stature, stature_px)
        row.update(iou_fixed=round(ious[0], 5), iou_height=round(ious[1], 5), iou_body=round(ious[2], 5))

        # ---- POSEKIOSK: product runner + WallGame judging, one game per arm, the same frames for every arm
        ex_id, _, key = target.partition("#")
        games = {a: WallGame([0], [WallPose(ex_id, key, w.specs[target], {}, False)], WallConfig(), seed=0) for a in arms}
        runners = {a: ExerciseRunner(w.inline[(target, cam_i)], scales[a], model, RunnerParams()) for a in arms}
        dt = 1.0 / s.fps
        t_wall = None
        loc_t = copy.deepcopy(loc)  # the locator keeps running from the body check (continuous clock, no track reset)
        loc_clock = t_loc
        stats = {a: {"score": [], "cov": [], "seen": 0, "frames": 0} for a in arms}
        result: dict[str, dict] = {}
        for g in games.values():
            g.start(0.0)
        n_steps = int(round((cfg.intro_s + cfg.first_period_s + 1.0) / dt)) + 2
        for step in range(n_steps):
            t = round(step * dt, 6)
            if t_wall is None:
                for g in games.values():
                    for ev in g.update(t, {}, {}):
                        if ev.kind == "wall":
                            t_wall = g.current.started
                continue
            if t < t_wall + cfg.first_period_s - cfg.judge_s - s.preroll_s - 1e-9:
                for g in games.values():
                    g.update(t, {}, {})
                continue
            obs = C.make_observation(lm_w, cam, stature, rng, nm, vis)
            loc_clock += dt
            L = loc_t.update(obs, model, est_scale, loc_clock)
            root_est = L.root_w if L.valid else bc_root
            for a in arms:
                st = runners[a].update(obs, root if a == "O" else root_est, t)
                if t - t_wall >= cfg.first_period_s - cfg.judge_s:  # the game's own judging condition
                    stats[a]["frames"] += 1
                    stats[a]["seen"] += int(st.can_see)
                    stats[a]["score"].append(float(st.score_abs))
                    stats[a]["cov"].append(float(st.coverage))
                for ev in games[a].update(t, {0: float(st.score_abs)}, {0: bool(st.can_see)}):
                    if ev.kind in ("pass", "crash"):
                        result[a] = ev.data
            if len(result) == len(arms):
                break
        for a in ARMS:
            if a in result:
                r = result[a]
                sc = stats[a]["score"]
                row[f"posekiosk_{a}_mean"] = round(float(r["means"].get(0, 0.0)), 5)
                row[f"posekiosk_{a}_pass"] = int(bool(r["fits"].get(0, False)))
                row[f"posekiosk_{a}_nsamp"] = len(games[a].rounds[0].samples.get(0, []))
                row[f"posekiosk_{a}_seen"] = round(stats[a]["seen"] / max(stats[a]["frames"], 1), 3)
                row[f"posekiosk_{a}_cov"] = round(float(np.mean(stats[a]["cov"])) if stats[a]["cov"] else 0.0, 4)
                row[f"posekiosk_{a}_rawmean"] = round(float(np.mean(sc)) if sc else 0.0, 5)
            else:
                for f in ("mean", "pass", "nsamp", "seen", "cov", "rawmean"):
                    row[f"posekiosk_{a}_{f}"] = ""
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------------ analysis
def youden_threshold(score: np.ndarray, kind: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Threshold maximising TPR(correct) - mean FPR over the three wrong kinds (each kind weighted equally)."""
    m = np.ones(score.size, bool) if mask is None else mask
    pos = np.sort(score[m & (kind == "correct")])
    negs = [np.sort(score[m & (kind == k)]) for k in WRONG]
    negs = [n for n in negs if n.size]
    if pos.size == 0 or not negs:
        return 0.5
    cands = np.unique(np.concatenate([pos] + negs))
    tpr = 1.0 - np.searchsorted(pos, cands, "left") / pos.size
    fpr = np.mean([1.0 - np.searchsorted(n, cands, "left") / n.size for n in negs], axis=0)
    return float(cands[int(np.argmax(tpr - fpr))])


class Boot:
    """Cluster bootstrap over visitors with one multinomial weight matrix shared by every statistic (paired)."""

    def __init__(self, rows: list[dict], n_boot: int, seed: int = 7) -> None:
        self.vids = sorted({int(r["visitor"]) for r in rows})
        index = {v: i for i, v in enumerate(self.vids)}
        self.V = len(self.vids)
        self.cell = np.zeros(self.V, int)
        self.trial_v = np.array([index[int(r["visitor"])] for r in rows])
        self.kind = np.array([r["kind"] for r in rows])
        for r in rows:
            self.cell[index[int(r["visitor"])]] = int(r["cell"])
        self.W = C.boot_weights(self.V, n_boot, seed).astype(np.float64)

    def rate(self, dec: np.ndarray, kinds, cells=None, trial_mask=None) -> tuple[float, np.ndarray]:
        """Pooled rate of ``dec`` (per trial, NaN = not run) over trials of ``kinds`` (and visitor ``cells``)."""
        m = np.isin(self.kind, kinds) & ~np.isnan(dec)
        if trial_mask is not None:
            m &= trial_mask
        if cells is not None:
            m &= np.isin(self.cell[self.trial_v], cells)
        num = np.bincount(self.trial_v[m], weights=dec[m], minlength=self.V)
        den = np.bincount(self.trial_v[m], minlength=self.V).astype(np.float64)
        est = num.sum() / den.sum() if den.sum() > 0 else float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (self.W @ num) / (self.W @ den)
        return float(est), reps

    def gap(self, dec: np.ndarray, cells, kinds=("correct",), trial_mask=None) -> tuple[float, np.ndarray, float, np.ndarray]:
        """max - min and min of the per-cell rates (estimate, replicates) for each."""
        per = [self.rate(dec, kinds, [c], trial_mask) for c in cells]
        est = np.array([p[0] for p in per])
        reps = np.stack([p[1] for p in per], axis=1)
        return (float(np.nanmax(est) - np.nanmin(est)), np.nanmax(reps, 1) - np.nanmin(reps, 1),
                float(np.nanmin(est)), np.nanmin(reps, 1))

    def auc(self, score: np.ndarray, neg_kinds) -> tuple[float, np.ndarray]:
        ok = ~np.isnan(score)
        pos = ok & (self.kind == "correct")
        neg = ok & np.isin(self.kind, neg_kinds)
        est = C.auc(score[pos], score[neg])
        reps = C.weighted_auc(score[pos], self.trial_v[pos], score[neg], self.trial_v[neg], self.W)
        return est, reps


def analyse(rows: list[dict], s: Settings, n_boot: int) -> dict:
    kind = np.array([r["kind"] for r in rows])
    target = np.array([r["target"] for r in rows])
    cell = np.array([int(r["cell"]) for r in rows])
    pose_ids = sorted(set(target.tolist()))
    B = Boot(rows, n_boot)

    def col(name):
        return np.array([float(r[name]) if r[name] != "" else np.nan for r in rows], dtype=np.float64)

    summary: dict = {"variant": s.variant, "n_trials": len(rows), "n_visitors": B.V, "n_boot": n_boot, "thresholds": {}}
    decisions: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    for m in IOU:
        sc = col(m)
        scores[m] = sc
        t_pool = youden_threshold(sc, kind)
        t_pose = {p: youden_threshold(sc, kind, target == p) for p in pose_ids}
        summary["thresholds"][m] = {"pooled": t_pool, "per_pose": t_pose}
        decisions[m] = (sc >= t_pool).astype(float)
        decisions[m + "@pose"] = np.array([sc[i] >= t_pose[target[i]] for i in range(sc.size)], float)
    for a in ARMS:
        sc = col(f"posekiosk_{a}_mean")
        if np.all(np.isnan(sc)):
            continue
        scores[f"posekiosk_{a}"] = sc
        decisions[f"posekiosk_{a}"] = col(f"posekiosk_{a}_pass")
    # matched sensitivity: each IoU baseline's threshold set so that its pooled correct-pass rate equals POSEKIOSK-P's
    p_ref = float(np.nanmean(decisions["posekiosk_P"][kind == "correct"]))
    for m in IOU:
        pos = scores[m][kind == "correct"]
        t_m = float(np.quantile(pos, 1.0 - p_ref, method="lower")) if pos.size else 0.5
        summary["thresholds"][m]["matched_to_posekiosk_P"] = t_m
        decisions[m + "@matched"] = (scores[m] >= t_m).astype(float)
    order = [m for m in ("iou_fixed", "iou_fixed@pose", "iou_fixed@matched", "iou_height", "iou_height@pose",
                         "iou_height@matched", "iou_body", "iou_body@pose", "iou_body@matched",
                         "posekiosk_P", "posekiosk_O", "posekiosk_S", "posekiosk_N") if m in decisions]
    summary["methods"] = order

    def wilson_rate(dec, mask):
        ok = mask & ~np.isnan(dec)
        if not ok.any():
            return None
        k, n = int(dec[ok].sum()), int(ok.sum())
        lo, hi = C.wilson(k, n)
        return {"rate": k / n, "k": k, "n": n, "lo": lo, "hi": hi}

    summary["pass_rates"] = {
        m: {kd: {"pooled": wilson_rate(dec, kind == kd),
                 "by_cell": {str(ci): wilson_rate(dec, (kind == kd) & (cell == ci)) for ci in range(len(CELLS))},
                 "by_pose": {p: wilson_rate(dec, (kind == kd) & (target == p)) for p in pose_ids}}
            for kd in KINDS}
        for m, dec in decisions.items()}

    all_cells = list(range(len(CELLS)))
    adult_cells = [i for i, c in enumerate(CELLS) if c[0] == "adult"]
    child_cells = [i for i, c in enumerate(CELLS) if c[0] == "child"]
    adult_same = [i for i, c in enumerate(CELLS) if c[0] == "adult" and c[1] < 3]

    def stats_of(dec, trial_mask=None):
        g_all, g_all_r, worst, worst_r = B.gap(dec, all_cells, trial_mask=trial_mask)
        g_ad, g_ad_r, _, _ = B.gap(dec, adult_cells, trial_mask=trial_mask)
        ch, ch_r = B.rate(dec, ["correct"], child_cells, trial_mask)
        ad, ad_r = B.rate(dec, ["correct"], adult_same, trial_mask)
        out = {"gap_all": (g_all, g_all_r), "gap_adult": (g_ad, g_ad_r), "worst_cell": (worst, worst_r),
               "child_minus_adult_same_stature": (ch - ad, ch_r - ad_r)}
        for label, kinds in (("pass_correct", ["correct"]), ("pass_partial", ["partial"]), ("fp_still", ["still"]),
                             ("fp_mirror", ["wrong_mirror"]), ("fp_other", ["wrong_other"]), ("fp_any", list(WRONG))):
            out[label] = B.rate(dec, kinds, None, trial_mask)
        return out

    raw = {m: stats_of(dec) for m, dec in decisions.items()}
    summary["stats"] = {m: {k: C.ci(*v) for k, v in st.items()} for m, st in raw.items()}
    # paired differences POSEKIOSK-P minus each other method; the replicates share the weight matrix
    both_runs = ~np.isnan(decisions["posekiosk_P"])
    diffs = {}
    for m in order:
        if m == "posekiosk_P":
            continue
        common = both_runs & ~np.isnan(decisions[m])
        a = stats_of(np.where(common, decisions["posekiosk_P"], np.nan))
        b = stats_of(np.where(common, decisions[m], np.nan))
        diffs[m] = {k: C.ci(a[k][0] - b[k][0], a[k][1] - b[k][1]) for k in a}
        for k in ("pass_correct", "fp_still", "fp_mirror", "fp_other", "pass_partial"):
            diffs[m][k + "_cohens_h"] = C.cohens_h(a[k][0], b[k][0])
    summary["posekiosk_P_minus"] = diffs

    aucs = {}
    for m, sc in scores.items():
        aucs[m] = {neg: C.ci(*B.auc(sc, [neg])) for neg in ("wrong_other", "wrong_mirror", "still", "partial")}
        aucs[m]["all_wrong"] = C.ci(*B.auc(sc, list(WRONG)))
    summary["auc"] = aucs
    auc_d = {}
    for m in scores:
        if m == "posekiosk_P":
            continue
        ok = ~np.isnan(scores[m]) & ~np.isnan(scores["posekiosk_P"])
        d = {}
        for neg in ("still", "wrong_mirror", "wrong_other", "partial"):
            ea, ra = B.auc(np.where(ok, scores["posekiosk_P"], np.nan), [neg])
            eb, rb = B.auc(np.where(ok, scores[m], np.nan), [neg])
            d[neg] = C.ci(ea - eb, ra - rb)
        auc_d[m] = d
    summary["auc_posekiosk_P_minus"] = auc_d

    inframe = np.array([float(r["oof_target"]) == 0.0 for r in rows])
    summary["in_frame_subset"] = {"share": float(inframe.mean()),
                                  "stats": {m: {k: C.ci(*v) for k, v in stats_of(dec, inframe).items()}
                                            for m, dec in decisions.items()}}
    # descriptive: POSEKIOSK coverage / seen share and body-check accuracy per cell
    desc = {}
    for ci in all_cells:
        sel = cell == ci
        d = {"est_stature_err_pct": float(np.mean((col("est_stature")[sel] / col("stature")[sel] - 1.0) * 100)),
             "root_err_m": float(np.mean(col("est_root_err_m")[sel])),
             "oof_target_any": float(np.mean(col("oof_target")[sel] > 0)),
             "oof_performed_mean": float(np.mean(col("oof_performed")[sel]))}
        for a in ARMS:
            v = col(f"posekiosk_{a}_seen")[sel & (kind == "correct")]
            if np.isfinite(v).any():
                d[f"{a}_seen_correct"] = float(np.nanmean(v))
                d[f"{a}_cov_correct"] = float(np.nanmean(col(f"posekiosk_{a}_cov")[sel & (kind == "correct")]))
                d[f"{a}_mean_correct"] = float(np.nanmean(col(f"posekiosk_{a}_mean")[sel & (kind == "correct")]))
        desc[str(ci)] = d
    summary["descriptive_by_cell"] = desc
    return summary


def _pct(t, digits=1):
    est, lo, hi = t
    if est != est:
        return "-"
    if lo != lo:
        return f"{100 * est:.{digits}f}"
    return f"{100 * est:.{digits}f} [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def _num(t, digits=3):
    est, lo, hi = t
    if est != est:
        return "-"
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def markdown(summary: dict) -> str:
    out = []
    pr = summary["pass_rates"]
    base_methods = [m for m in ("iou_fixed", "iou_height", "iou_body", "posekiosk_P", "posekiosk_O", "posekiosk_S", "posekiosk_N") if m in pr]
    out.append(f"Variant `{summary['variant']}`: {summary['n_trials']} trials, {summary['n_visitors']} visitors, "
               f"{summary['n_boot']} bootstrap replicates (clusters = visitors).\n")
    out.append("**Correct performers: pass rate (%) by cell, 95 % Wilson interval** (IoU baselines at their pooled "
               "Youden threshold)\n")
    out.append("| cell | " + " | ".join(base_methods) + " |")
    out.append("|---|" + "---|" * len(base_methods))
    for ci, (prop, band) in enumerate(CELLS):
        lo, hi = BANDS[band]
        cells = []
        for m in base_methods:
            x = pr[m]["correct"]["by_cell"][str(ci)]
            cells.append("-" if x is None else f"{100 * x['rate']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}] (n={x['n']})")
        out.append(f"| {prop} {lo:.2f}-{hi:.2f} m | " + " | ".join(cells) + " |")
    out.append("")
    out.append("**Per method (rates in %, cluster-bootstrap 95 % CI)**\n")
    out.append("| method | correct pass | parity gap, all cells | parity gap, adult cells | worst cell | child - adult (1.10-1.55 m) | partial pass | false pass: still | false pass: mirror | false pass: other pose |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in summary["methods"]:
        st = summary["stats"][m]
        out.append(f"| {m} | {_pct(st['pass_correct'])} | {_pct(st['gap_all'])} | {_pct(st['gap_adult'])} | "
                   f"{_pct(st['worst_cell'])} | {_pct(st['child_minus_adult_same_stature'])} | {_pct(st['pass_partial'])} | "
                   f"{_pct(st['fp_still'])} | {_pct(st['fp_mirror'])} | {_pct(st['fp_other'])} |")
    out.append("")
    out.append("**POSEKIOSK-P minus each method, paired (percentage points, 95 % CI)**\n")
    out.append("| other method | parity gap | worst cell | correct pass | partial pass | false pass still | false pass mirror | false pass other |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m, d in summary["posekiosk_P_minus"].items():
        out.append(f"| {m} | {_pct(d['gap_all'])} | {_pct(d['worst_cell'])} | {_pct(d['pass_correct'])} | "
                   f"{_pct(d['pass_partial'])} | {_pct(d['fp_still'])} | {_pct(d['fp_mirror'])} | {_pct(d['fp_other'])} |")
    out.append("")
    out.append("**AUC of the continuous score, correct vs ... (95 % CI)**\n")
    out.append("| score | other pose | mirror | still | all wrong | partial |")
    out.append("|---|---|---|---|---|---|")
    for m, a in summary["auc"].items():
        out.append(f"| {m} | {_num(a['wrong_other'])} | {_num(a['wrong_mirror'])} | {_num(a['still'])} | "
                   f"{_num(a['all_wrong'])} | {_num(a['partial'])} |")
    out.append("")
    out.append("**AUC difference POSEKIOSK-P minus ... (paired, 95 % CI)**\n")
    out.append("| score | still | mirror | other pose | partial |")
    out.append("|---|---|---|---|---|")
    for m, a in summary["auc_posekiosk_P_minus"].items():
        out.append(f"| {m} | {_num(a['still'])} | {_num(a['wrong_mirror'])} | {_num(a['wrong_other'])} | {_num(a['partial'])} |")
    out.append("")
    out.append("**Per pose: correct pass / false pass standing still / false pass mirror image (%), pooled cells**\n")
    ms = [m for m in ("iou_fixed@pose", "iou_height@pose", "iou_body@pose", "posekiosk_P", "posekiosk_O") if m in pr]
    out.append("| pose | " + " | ".join(ms) + " |")
    out.append("|---|" + "---|" * len(ms))
    for p in sorted(pr["posekiosk_P"]["correct"]["by_pose"]):
        cells = []
        for m in ms:
            f = lambda x: "-" if x is None else f"{100 * x['rate']:.0f}"
            cells.append(f"{f(pr[m]['correct']['by_pose'].get(p))} / {f(pr[m]['still']['by_pose'].get(p))} / "
                         f"{f(pr[m]['wrong_mirror']['by_pose'].get(p))}")
        out.append(f"| {p} | " + " | ".join(cells) + " |")
    out.append("")
    th = summary["thresholds"]
    out.append("IoU thresholds (in-sample, most favourable to each baseline): " + "; ".join(
        f"{m}: pooled Youden {v['pooled']:.3f}, matched to POSEKIOSK-P sensitivity {v['matched_to_posekiosk_P']:.3f}"
        for m, v in th.items()) + "\n")
    sub = summary["in_frame_subset"]
    out.append(f"**Target pose fully in frame ({100 * sub['share']:.1f} % of trials)**\n")
    out.append("| method | correct pass | parity gap, all cells | worst cell | false pass: still | false pass: mirror | false pass: other |")
    out.append("|---|---|---|---|---|---|---|")
    for m in summary["methods"]:
        st = sub["stats"][m]
        out.append(f"| {m} | {_pct(st['pass_correct'])} | {_pct(st['gap_all'])} | {_pct(st['worst_cell'])} | "
                   f"{_pct(st['fp_still'])} | {_pct(st['fp_mirror'])} | {_pct(st['fp_other'])} |")
    out.append("")
    out.append("**Descriptive by cell** (body check: stature error %, floor-point error m; share of trials with part of "
               "the target out of frame; POSEKIOSK-P on correct performers: share of window frames with the gate open, "
               "mean coverage, mean live score)\n")
    out.append("| cell | stature err % | root err m | target partly out of frame | P seen | P coverage | P mean score |")
    out.append("|---|---|---|---|---|---|---|")
    for ci, (prop, band) in enumerate(CELLS):
        d = summary["descriptive_by_cell"][str(ci)]
        lo, hi = BANDS[band]
        out.append(f"| {prop} {lo:.2f}-{hi:.2f} | {d['est_stature_err_pct']:+.2f} | {d['root_err_m']:.3f} | "
                   f"{100 * d['oof_target_any']:.0f} % | {d.get('P_seen_correct', float('nan')):.2f} | "
                   f"{d.get('P_cov_correct', float('nan')):.2f} | {d.get('P_mean_correct', float('nan')):.2f} |")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="reduced grid (under 2 minutes)")
    ap.add_argument("--variant", default="main", choices=sorted(VARIANTS))
    ap.add_argument("--visitors", type=int, default=None, help="visitors per cell (default 200, quick 4)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arms", default=None, help="POSEKIOSK arms, e.g. PO (default PSON)")
    ap.add_argument("--ablate-every", type=int, default=None)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--tag", default=None, help="output folder suffix (default: the variant name)")
    args = ap.parse_args()
    s = Settings(variant=args.variant, **VARIANTS[args.variant])
    if args.quick:
        s.visitors = 4
        s.ablate_every = 2
    if args.visitors is not None:
        s.visitors = args.visitors
    if args.ablate_every is not None:
        s.ablate_every = args.ablate_every
    if args.arms:
        s.arms = tuple(a for a in "POSN" if a in args.arms.upper())
    tag = args.tag or (s.variant + ("_quick" if args.quick else ""))
    out_dir = C.RESULTS_DIR / ("wall_" + tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    quiet = C.library_quiet_minutes()
    t0 = time.time()
    start_snapshot = C.snapshot_sources()
    print(f"E6 wall [{tag}]: {s.visitors} visitors x {len(CELLS)} cells x {len(KINDS)} kinds, arms {''.join(s.arms)}; "
          f"library quiet for {quiet:.1f} min", flush=True)
    tasks = [(ci, vi) for ci in range(len(CELLS)) for vi in range(s.visitors)]
    rows: list[dict] = []
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(args.workers, 2), initializer=_init, initargs=(s,)) as pool:
            for i, rr in enumerate(pool.imap_unordered(run_visitor, tasks, chunksize=2)):
                rows.extend(rr)
                if (i + 1) % max(1, len(tasks) // 20) == 0:
                    print(f"  {i + 1}/{len(tasks)} visitors, {time.time() - t0:.0f} s", flush=True)
    else:
        _init(s)
        for i, task in enumerate(tasks):
            rows.extend(run_visitor(task))
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"  {i + 1}/{len(tasks)} visitors, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["visitor"], KINDS.index(r["kind"])))
    sim_s = time.time() - t0
    with open(out_dir / "trials.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summary = analyse(rows, s, 200 if args.quick else args.boot)
    w = _WORLD if _WORLD is not None else World(s)
    summary["settings"] = asdict(s)
    summary["wall_poses"] = w.pose_ids
    summary["one_sided"] = w.one_sided
    summary["inline_compile_warnings"] = {f"{k[0]}@cam{k[1]}": v for k, v in w.inline_warnings.items()}
    summary["cameras"] = [c.to_dict() for c in w.cams]
    summary["camera_models"] = [c.to_dict() for c in w.models]
    summary["timing_s"] = {"simulation": round(sim_s, 1), "total": round(time.time() - t0, 1)}
    summary["library_quiet_minutes_at_start"] = round(quiet, 1)
    summary["library"] = C.library_record(w.lib_paths + [C.LIB_DIR / "courses.json"],
                                          {str(p): eid for eid, (p, _) in w.exercises.items()})
    summary["environment"] = C.environment()
    summary["posekiosk_sha256"] = C.posekiosk_files_used()
    summary["provenance"] = C.provenance(start_snapshot, t0)
    C.write_json(out_dir / "summary.json", summary)
    md = markdown(summary)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
