"""E6 adversarial verification, part 2: stronger wall baselines and mismatched noise (research tooling only).

The original E6 wall run compares POSEKIOSK's product path with *silhouette-overlap* openings (IoU). An examiner who
accepts that IoU is a weak judge will not stop there: Softkinetic EP2398568A1 already uses a body-position detector,
Intel US12079914B2 drives the wall with a tracked skeleton, and Lindera EP4053736B1 (P4 table row 5) compares a
*projected 3D reference with the user's 2D skeleton by the Euclidean distance between corresponding joints* ([0016],
user bone lengths divided by the user's height [0043]); P4 4.3 (E2) also names "plain 2D joint-angle comparison" as a
baseline. This script therefore re-runs part of the wall grid, **seed-matched to the main run** (same visitors, same
performances, same keypoint noise draws), and scores every trial additionally with:

* ``kp_mean`` - Lindera-style: mean 2D distance between the observed keypoints (COCO-17 subset of the canonical
  landmarks, confidence >= 0.15) and the projected reference, in units of the player's image stature, minimised over
  a heading grid (-30..30 deg, 5 deg; Lindera searches its view sphere), averaged over the 1.2 s judging window. The
  reference is the authored wall pose **in the player's exact true body at the player's true floor point** (oracle:
  the most favourable variant, = Lindera + Joyfun/LG proportions + the true camera, as P4 3.2 combines them);
* ``kp_mean_h`` - the same with the reference at default proportions scaled to the true stature (Lindera as
  published: height normalisation only);
* ``kp_max`` - stronger variant: the largest landmark distance instead of the mean;
* ``kp_angle`` - plain 2D joint-angle comparison: mean absolute difference of the image-plane direction of nine
  segments (upper arms, forearms, thighs, shins, trunk), oracle reference, best heading;
* ``iou_body_hdg`` - the IoU opening in the exact body drawn at the player's **true heading** (the original E6
  baselines draw it facing the screen while the player turns by N(0, 8 deg); POSEKIOSK searches the heading).

Thresholds of every baseline are tuned in-sample exactly as E6 tunes the IoU thresholds (pooled Youden, per pose, and
matched to POSEKIOSK-P's correct-pass rate). POSEKIOSK keeps its untuned pass mark.

Variants (``--variant``):

* ``replica``  - main settings and the main run's seeds: POSEKIOSK-P/O must reproduce ``wall_main/trials.csv`` exactly;
* ``newseed``  - main settings, independent visitors (master seed 20261114 + 1);
* ``under2x``  - keypoint noise twice the nominal, but the observation *reports the nominal sigma* (the original
  ``noise2x`` variant reported the true sigma to the matcher); paired with the main draws;
* ``bias``     - temporally persistent error: each landmark gets a per-trial constant offset N(0, 1 x its sigma) per
  axis on top of the per-frame noise (window averaging cannot remove it); nominal sigma reported; paired;
* ``halluc``   - systematic, pose-dependent error: a landmark of visibility v is drawn ``0.5 (1 - v)`` of the way
  toward where it would be in neutral standing (a pose network filling an occluded joint from its prior); paired.

Everything POSEKIOSK does is product code (``E6_wall.World`` compiles the inline wall exercises with
``posekiosk.posekit.compiler``; ``posekiosk.scoring.runner.ExerciseRunner`` + ``posekiosk.app.games.wall.WallGame`` judge).
The visitor loop below is a copy of ``E6_wall.run_visitor`` with the additions marked ``# [verify]``; it consumes the
random generator in exactly the same order.

Run: ``python research/bench/experiments/E6_verify_wall.py --variant replica --visitors 50 [--quick]``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001 - first: priority and thread limits before NumPy

import argparse
import copy
import csv
import math
import multiprocessing as mp
import time
import zlib
from dataclasses import asdict, dataclass

import numpy as np

import E6_wall as W
from posekiosk.app.games.wall import WallConfig, WallGame, WallPose
from posekiosk.core.rot import rot_y
from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_BASE_LANDMARKS
from posekiosk.core.types import BodyScale, Observation, Pose
from posekiosk.engine.body import BodyEstimator
from posekiosk.geometry.floor import PersonLocator
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.kinematics.poseops import mirror_pose
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams

OUT = C.RESULTS_DIR / "verify"
_L = LANDMARK_INDEX
COCO17 = np.array([_L[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow",
                                   "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle",
                                   "r_ankle")])
SEGS = np.array([(_L[a], _L[b]) for a, b in (("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"),
                                             ("r_elbow", "r_wrist"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
                                             ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("hip_mid", "shoulder_mid"))])
KP_HEADINGS = np.radians(np.arange(-30.0, 30.0 + 1e-6, 5.0)).astype(np.float32)
MIN_CONF = 0.15  # the matcher's own MatchParams.min_conf: landmarks below it count as not observed for every method


@dataclass
class VOpt:
    variant: str = "replica"
    seed_offset: int = 0  #: 0 = the main run's seeds (paired); otherwise master seed + offset
    noise_k: float = 1.0  #: actual noise = k x the nominal sigma; the observation reports the nominal sigma
    bias_k: float = 0.0  #: per-trial constant landmark offset, N(0, bias_k x sigma) per axis
    halluc: float = 0.0  #: occluded landmarks drawn this x (1 - v) of the way toward their neutral-standing position


VVARIANTS = {
    "replica": VOpt("replica"),
    "newseed": VOpt("newseed", seed_offset=1),
    "under2x": VOpt("under2x", noise_k=2.0),
    "bias": VOpt("bias", bias_k=1.0),
    "halluc": VOpt("halluc", halluc=0.5),
}

_WORLD: W.World | None = None
_V: VOpt | None = None


def _init(s: W.Settings, v: VOpt) -> None:
    global _WORLD, _V
    C.set_low_priority()
    _WORLD = W.World(s)
    W._WORLD = _WORLD
    _V = v


# ------------------------------------------------------------------------------------------------ noise ([verify])
def make_obs_v(lm_w, camera, stature, rng, nm: C.NoiseModel, vis, ctx: dict) -> Observation:
    """``E6_common.make_observation`` with the same random draws, plus the verification error terms."""
    v = _V
    nb = NUM_BASE_LANDMARKS
    uv, depth = camera.project(lm_w)
    pel = _L["pelvis"]
    h_px = camera.f * stature / max(float(depth[pel]), 0.3)
    sig0 = max(nm.min_px, nm.frac * h_px)
    vv = np.ones(nb, np.float32) if (vis is None or not nm.occlusion) else np.clip(vis[:nb], 0.0, 1.0)
    sig = sig0 * (1.0 + nm.occl_gain * (1.0 - vv))
    if nm.tails == "t3":
        e = rng.standard_t(3, size=(nb, 2)) / math.sqrt(3.0)
    else:
        e = rng.normal(size=(nb, 2))
    centre = uv[:nb].copy()
    if v.halluc > 0.0 and ctx.get("uv_rest") is not None:  # [verify] systematic pull toward the neutral position
        centre += (v.halluc * (1.0 - vv))[:, None] * (ctx["uv_rest"][:nb] - centre)
    if v.bias_k > 0.0 and ctx.get("bias_unit") is not None:  # [verify] persistent per-trial offset
        centre += ctx["bias_unit"] * (v.bias_k * sig)[:, None]
    xy = centre + e * (sig * v.noise_k)[:, None]  # [verify] noise_k: actual noise larger than reported
    if nm.outlier_p > 0.0:
        m = rng.random(nb) < nm.outlier_p
        k = int(m.sum())
        if k:
            xy[m] += rng.uniform(-1.0, 1.0, size=(k, 2)) * nm.outlier_frac * h_px
    conf = nm.conf_floor + (1.0 - nm.conf_floor) * vv
    outside = (xy[:, 0] < 0) | (xy[:, 0] > camera.width) | (xy[:, 1] < 0) | (xy[:, 1] > camera.height)
    conf = np.where(outside, 0.1 * conf, conf)
    conf = np.where(depth[:nb] <= 0.05, 0.0, conf)
    obs = Observation.empty()
    obs.xy[:nb] = xy
    obs.conf[:nb] = conf
    obs.sigma_px[:nb] = sig  # reported: the nominal sigma (never the inflated one)
    ok = conf > 0.2
    if np.any(ok):
        pts = xy[ok]
        obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    return fill_derived_observation(obs)


def trial_ctx(rng_x: np.random.Generator, scale: BodyScale, root: np.ndarray, psi: float, camera) -> dict:
    ctx = {"bias_unit": rng_x.normal(size=(NUM_BASE_LANDMARKS, 2)).astype(np.float32)}
    rest_lm, _ = C.world_pose(Pose.rest().quat, scale, root, psi)
    ctx["uv_rest"], _ = camera.project(rest_lm)
    return ctx


# --------------------------------------------------------------------------------------------- baselines ([verify])
def kp_refs(quat, scale: BodyScale, root, camera) -> tuple[np.ndarray, np.ndarray]:
    """Projected reference landmarks [H, L, 2] over the KP heading grid (product FK + camera)."""
    lm_b, _ = pose_landmarks(np.asarray(quat, np.float32), scale)
    lm = np.stack([lm_b @ rot_y(float(h)).T.astype(np.float32) + root for h in KP_HEADINGS])
    uv, depth = camera.project(lm)
    return uv, depth


def kp_refs_at(lm_b: np.ndarray, root, camera) -> np.ndarray:
    """Projected reference landmarks [H, L, 2] of body-frame landmarks ``lm_b`` placed at ``root``."""
    lm = np.stack([lm_b @ rot_y(float(h)).T.astype(np.float32) + np.asarray(root, np.float32) for h in KP_HEADINGS])
    return camera.project(lm)[0]


def kp_frame(obs: Observation, ref_uv: np.ndarray, stature_px: float) -> tuple[float, float, float]:
    """(mean distance, max distance, mean |2D angle difference| deg), each minimised over the heading grid."""
    ok = obs.conf[COCO17] >= MIN_CONF
    if ok.sum() < 3:
        return math.nan, math.nan, math.nan
    d = np.linalg.norm(ref_uv[:, COCO17][:, ok] - obs.xy[COCO17][ok][None], axis=-1) / stature_px  # [H, n]
    mean_d = float(d.mean(axis=1).min())
    max_d = float(d.max(axis=1).min())
    sok = (obs.conf[SEGS[:, 0]] >= MIN_CONF) & (obs.conf[SEGS[:, 1]] >= MIN_CONF)
    if sok.sum() == 0:
        ang = math.nan
    else:
        vo = obs.xy[SEGS[sok, 1]] - obs.xy[SEGS[sok, 0]]
        vr = ref_uv[:, SEGS[sok, 1]] - ref_uv[:, SEGS[sok, 0]]
        a = np.arctan2(vr[..., 1], vr[..., 0]) - np.arctan2(vo[:, 1], vo[:, 0])[None]
        a = np.abs(np.degrees(np.arctan2(np.sin(a), np.cos(a))))
        ang = float(a.mean(axis=1).min())
    return mean_d, max_d, ang


# --------------------------------------------------------------------------------------------------------- visitor
def run_visitor_v(task: tuple[int, int]) -> list[dict]:
    w = _WORLD
    vo = _V
    assert w is not None and vo is not None
    s = w.s
    cell_i, v_i = task
    cell = W.CELLS[cell_i]
    if vo.seed_offset == 0:
        rng = C.seeds_for(zlib.crc32(s.variant.encode()) if s.variant != "main" else 0, cell_i, v_i)
    else:  # [verify] independent visitors
        rng = np.random.default_rng(np.random.SeedSequence([C.MASTER_SEED + vo.seed_offset, 0, cell_i, v_i]))
    rng_x = np.random.default_rng(np.random.SeedSequence([C.MASTER_SEED, 777, cell_i, v_i]))  # [verify] extra draws
    nm = C.NoiseModel(**s.noise)
    stature, scale, childness = W._true_body(cell, rng, s)
    cam_i = int(rng.integers(0, len(w.cams)))
    cam, model = w.cams[cam_i], w.models[cam_i]
    d = float(rng.uniform(*s.dist_m))
    x = float(rng.uniform(*s.lateral_m))
    root = np.array([x, 0.0, -d], np.float32)

    loc, be = PersonLocator(), BodyEstimator()
    q_bc = C.perturb(Pose.rest().quat, rng, 2.0)
    psi_bc = math.radians(float(rng.normal(0.0, 5.0)))
    lm_w, jp_w = C.world_pose(q_bc, scale, root, psi_bc)
    vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
    ctx = trial_ctx(rng_x, scale, root, psi_bc, cam)  # [verify]
    t_loc = 0.0
    last = None
    for i in range(s.bodycheck_frames):
        t_loc = i / s.bodycheck_fps
        obs = make_obs_v(lm_w, cam, stature, rng, nm, vis, ctx)  # [verify] (same draws as C.make_observation)
        last = loc.update(obs, model, be.scale, t_loc)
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
    for kind in W.KINDS:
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
        ctx = trial_ctx(rng_x, scale, root, psi, cam)  # [verify]
        tgt_lm, _ = C.world_pose(tq, scale, root, 0.0)
        row = {
            "vvariant": vo.variant, "cell": cell_i, "prop": cell[0], "band": cell[1], "visitor": cell_i * 100000 + v_i,
            "stature": round(stature, 4), "childness": childness, "cam": cam_i, "cam_h": C.CAMERA_CONFIGS[cam_i][0],
            "cam_pitch": C.CAMERA_CONFIGS[cam_i][1], "dist": round(d, 3), "x": round(x, 3),
            "heading_deg": round(math.degrees(psi), 2), "kind": kind, "target": target, "other": other,
            "u": round(u, 3) if u == u else "", "est_stature": round(est_stature, 4),
            "est_root_err_m": round(float(np.linalg.norm((bc_root - root)[[0, 2]])), 4),
            "oof_performed": round(C.out_of_frame_share(lm_w, cam), 4),
            "oof_target": round(C.out_of_frame_share(tgt_lm, cam), 4),
        }
        player = C.silhouette_caps(performed, scale, root, psi, cam)
        tmpl = [C.silhouette_caps(tq, BodyScale.default(1.70), root, 0.0, cam),
                C.silhouette_caps(tq, BodyScale.default(stature), root, 0.0, cam),
                C.silhouette_caps(tq, scale, root, 0.0, cam)]
        _, depth = cam.project(lm_w)
        stature_px = cam.f * stature / max(float(depth[C.LANDMARK_INDEX["pelvis"]]), 0.3)
        ious = C.iou_many(player, tmpl, cam, s.cells_per_stature, stature_px)  # the original call (same grid)
        hdg = C.iou_many(player, [C.silhouette_caps(tq, scale, root, psi, cam)], cam, s.cells_per_stature,
                         stature_px)[0]  # [verify] the exact-body opening at the player's true heading
        row.update(iou_fixed=round(ious[0], 5), iou_height=round(ious[1], 5), iou_body=round(ious[2], 5),
                   iou_body_hdg=round(hdg, 5))
        ref_o, _ = kp_refs(tq, scale, root, cam)  # [verify] oracle body
        ref_h, _ = kp_refs(tq, BodyScale.default(stature), root, cam)  # [verify] Lindera: height only
        lm_b_est, _ = pose_landmarks(np.asarray(tq, np.float32), est_scale)  # [verify] POSEKIOSK-P's own body estimate
        # [verify] camera-free reference: authored pose, default proportions, orthographic front view (u = X, v = -Y)
        lm_b_def, _ = pose_landmarks(np.asarray(tq, np.float32), BodyScale.default(1.70))
        ref_ortho = np.stack([(lm_b_def @ rot_y(float(h)).T.astype(np.float32))[:, :2] * np.array([1.0, -1.0], np.float32)
                              for h in KP_HEADINGS])
        kp_acc = {"kp_mean": [], "kp_max": [], "kp_angle": [], "kp_mean_h": [], "kp_mean_est": [], "kp_angle_est": [],
                  "kp_angle_ortho": []}

        ex_id, _, key = target.partition("#")
        games = {a: WallGame([0], [WallPose(ex_id, key, w.specs[target], {}, False)], WallConfig(), seed=0) for a in arms}
        runners = {a: ExerciseRunner(w.inline[(target, cam_i)], scales[a], model, RunnerParams()) for a in arms}
        dt = 1.0 / s.fps
        t_wall = None
        loc_t = copy.deepcopy(loc)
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
            obs = make_obs_v(lm_w, cam, stature, rng, nm, vis, ctx)  # [verify]
            loc_clock += dt
            L = loc_t.update(obs, model, est_scale, loc_clock)
            root_est = L.root_w if L.valid else bc_root
            in_window = t - t_wall >= cfg.first_period_s - cfg.judge_s
            if in_window:  # [verify] keypoint baselines on exactly the frames the wall judges
                m1, m2, m3 = kp_frame(obs, ref_o, stature_px)
                kp_acc["kp_mean"].append(m1)
                kp_acc["kp_max"].append(m2)
                kp_acc["kp_angle"].append(m3)
                kp_acc["kp_mean_h"].append(kp_frame(obs, ref_h, stature_px)[0])
                # [verify] the same information POSEKIOSK-P has: estimated body scale, locator floor point of this frame
                ref_e = kp_refs_at(lm_b_est, root_est, model)
                d_e = float(model.to_camera(np.asarray(root_est, np.float32) + np.array([0.0, 0.53 * est_stature, 0.0], np.float32))[2])
                me, _, ae = kp_frame(obs, ref_e, model.f * est_stature / max(d_e, 0.3))
                kp_acc["kp_mean_est"].append(me)
                kp_acc["kp_angle_est"].append(ae)
                kp_acc["kp_angle_ortho"].append(kp_frame(obs, ref_ortho, 1.0)[2])  # angles only (scale-free)
            for a in arms:
                st = runners[a].update(obs, root if a == "O" else root_est, t)
                if in_window:
                    stats[a]["frames"] += 1
                    stats[a]["seen"] += int(st.can_see)
                    stats[a]["score"].append(float(st.score_abs))
                    stats[a]["cov"].append(float(st.coverage))
                for ev in games[a].update(t, {0: float(st.score_abs)}, {0: bool(st.can_see)}):
                    if ev.kind in ("pass", "crash"):
                        result[a] = ev.data
            if len(result) == len(arms):
                break
        for k_, vals in kp_acc.items():  # [verify] window mean; NaN frames (too few landmarks) skipped
            arr = np.array(vals, float)
            row[k_] = round(float(np.nanmean(arr)), 6) if np.isfinite(arr).any() else ""
        for a in W.ARMS:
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


# -------------------------------------------------------------------------------------------------------- analysis
BASELINES = ("iou_height", "iou_body", "iou_body_hdg", "kp_mean_h", "kp_mean", "kp_max", "kp_angle", "kp_mean_est",
             "kp_angle_est", "kp_angle_ortho")
LOWER_IS_BETTER = {"kp_mean", "kp_max", "kp_angle", "kp_mean_h", "kp_mean_est", "kp_angle_est", "kp_angle_ortho"}


def analyse(rows: list[dict], n_boot: int, ref_thr: dict | None = None) -> dict:
    """``ref_thr``: pooled thresholds tuned on the replica run, applied unchanged here as ``<method>@replica``
    (no in-sample tuning in the stress variants; POSEKIOSK's pass mark is never tuned)."""
    kind = np.array([r["kind"] for r in rows])
    target = np.array([r["target"] for r in rows])
    cell = np.array([int(r["cell"]) for r in rows])
    B = W.Boot(rows, n_boot)

    def col(name):
        return np.array([float(r[name]) if r.get(name, "") != "" else np.nan for r in rows], dtype=np.float64)

    scores, dec, thr = {}, {}, {}
    for m in BASELINES:
        sc = col(m)
        if m in LOWER_IS_BETTER:
            sc = -sc  # higher = better for thresholds and AUC
        sc = np.where(np.isnan(sc), -1e9, sc)  # a trial with no usable frame fails
        scores[m] = sc
        t_pool = W.youden_threshold(sc, kind)
        t_pose = {p: W.youden_threshold(sc, kind, target == p) for p in sorted(set(target.tolist()))}
        thr[m] = {"pooled": t_pool, "per_pose": t_pose}
        dec[m] = (sc >= t_pool).astype(float)
        dec[m + "@pose"] = np.array([sc[i] >= t_pose[target[i]] for i in range(sc.size)], float)
        if ref_thr and m in ref_thr:
            dec[m + "@replica"] = (sc >= float(ref_thr[m]["pooled"])).astype(float)
    for a in W.ARMS:
        sc = col(f"posekiosk_{a}_mean")
        if np.all(np.isnan(sc)):
            continue
        scores[f"posekiosk_{a}"] = sc
        dec[f"posekiosk_{a}"] = col(f"posekiosk_{a}_pass")
    p_ref = float(np.nanmean(dec["posekiosk_P"][kind == "correct"]))
    for m in BASELINES:
        pos = scores[m][kind == "correct"]
        t_m = float(np.quantile(pos, 1.0 - p_ref, method="lower"))
        thr[m]["matched_to_posekiosk_P"] = t_m
        dec[m + "@matched"] = (scores[m] >= t_m).astype(float)
    cells = list(range(len(W.CELLS)))
    stats, diffs = {}, {}
    for m, d in dec.items():
        g, g_r, worst, worst_r = B.gap(d, cells)
        st = {"gap_all": C.ci(g, g_r), "worst_cell": C.ci(worst, worst_r)}
        for label, kinds in (("pass_correct", ["correct"]), ("pass_partial", ["partial"]), ("fp_still", ["still"]),
                             ("fp_mirror", ["wrong_mirror"]), ("fp_other", ["wrong_other"]), ("fp_any", list(W.WRONG))):
            st[label] = C.ci(*B.rate(d, kinds))
        stats[m] = st
    for m in dec:
        if m == "posekiosk_P":
            continue
        common = ~np.isnan(dec["posekiosk_P"]) & ~np.isnan(dec[m])
        dd = {}
        for label, kinds in (("pass_correct", ["correct"]), ("pass_partial", ["partial"]), ("fp_still", ["still"]),
                             ("fp_mirror", ["wrong_mirror"]), ("fp_other", ["wrong_other"]), ("fp_any", list(W.WRONG))):
            ea, ra = B.rate(np.where(common, dec["posekiosk_P"], np.nan), kinds)
            eb, rb = B.rate(np.where(common, dec[m], np.nan), kinds)
            dd[label] = C.ci(ea - eb, ra - rb)
        diffs[m] = dd
    aucs, auc_d = {}, {}
    for m, sc in scores.items():
        aucs[m] = {neg: C.ci(*B.auc(sc, [neg])) for neg in ("wrong_other", "wrong_mirror", "still", "partial")}
        aucs[m]["all_wrong"] = C.ci(*B.auc(sc, list(W.WRONG)))
    for m, sc in scores.items():
        if m == "posekiosk_P":
            continue
        ok = ~np.isnan(scores["posekiosk_P"]) & ~np.isnan(sc)
        dd = {}
        for neg in ("still", "wrong_mirror", "wrong_other", "partial"):
            ea, ra = B.auc(np.where(ok, scores["posekiosk_P"], np.nan), [neg])
            eb, rb = B.auc(np.where(ok, sc, np.nan), [neg])
            dd[neg] = C.ci(ea - eb, ra - rb)
        ea, ra = B.auc(np.where(ok, scores["posekiosk_P"], np.nan), list(W.WRONG))
        eb, rb = B.auc(np.where(ok, sc, np.nan), list(W.WRONG))
        dd["all_wrong"] = C.ci(ea - eb, ra - rb)
        auc_d[m] = dd
    per_pose = {}
    for m in ("iou_body@pose", "kp_mean@pose", "kp_max@pose", "kp_angle@pose", "kp_angle_est", "kp_angle_ortho", "posekiosk_P"):
        if m not in dec:
            continue
        per_pose[m] = {p: {k: float(np.nanmean(dec[m][(target == p) & (kind == k)])) if ((target == p) & (kind == k)).any() else None
                           for k in W.KINDS} for p in sorted(set(target.tolist()))}
    return {"n_trials": len(rows), "n_visitors": B.V, "n_boot": n_boot, "thresholds": thr, "stats": stats,
            "posekiosk_P_minus": diffs, "auc": aucs, "auc_posekiosk_P_minus": auc_d, "per_pose": per_pose}


def compare_with_main(rows: list[dict]) -> dict:
    """[verify] seed-matched reproduction: compare every shared field with wall_main/trials.csv."""
    path = C.RESULTS_DIR / "wall_main" / "trials.csv"
    with open(path, newline="", encoding="utf-8") as f:
        main = {(r["visitor"], r["kind"]): r for r in csv.DictReader(f)}
    fields = ["stature", "cam", "dist", "x", "heading_deg", "target", "other", "u", "est_stature", "est_root_err_m",
              "oof_performed", "oof_target", "iou_fixed", "iou_height", "iou_body"]
    fields += [f"posekiosk_{a}_{k}" for a in "PO" for k in ("mean", "pass", "nsamp", "seen", "cov", "rawmean")]
    n, n_same, worst, diff_fields = 0, 0, 0.0, set()
    for r in rows:
        m = main.get((str(r["visitor"]), r["kind"]))
        if m is None:
            continue
        n += 1
        same = True
        for f in fields:
            a, b = str(r[f]), m[f]
            if a == b or (a == "" and f.startswith("posekiosk_")):  # an POSEKIOSK arm this run did not run
                continue
            try:
                dv = abs(float(a) - float(b))
            except ValueError:
                dv = math.inf
            if dv > 1e-9:
                same = False
                worst = max(worst, dv)
                diff_fields.add(f)
        n_same += int(same)
    return {"n_compared": n, "n_identical": n_same, "largest_difference": worst, "fields_differing": sorted(diff_fields)}


def _pct(t, digits=1):
    est, lo, hi = t
    if est != est:
        return "-"
    if lo != lo:
        return f"{100 * est:.{digits}f}"
    return f"{100 * est:.{digits}f} [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def markdown(summary: dict) -> str:
    o = [f"Verification variant `{summary['vvariant']}`: {summary['n_trials']} trials, {summary['n_visitors']} visitors, "
         f"{summary['n_boot']} bootstrap replicates (clusters = visitors).\n"]
    o.append("| method | correct pass | parity gap | worst cell | partial | FP still | FP mirror | FP other |")
    o.append("|---|---|---|---|---|---|---|---|")
    for m, st in summary["stats"].items():
        o.append(f"| {m} | {_pct(st['pass_correct'])} | {_pct(st['gap_all'])} | {_pct(st['worst_cell'])} | {_pct(st['pass_partial'])} | "
                 f"{_pct(st['fp_still'])} | {_pct(st['fp_mirror'])} | {_pct(st['fp_other'])} |")
    o.append("")
    o.append("**POSEKIOSK-P minus each method (pp, paired cluster bootstrap)**\n")
    o.append("| method | correct | partial | FP still | FP mirror | FP other |")
    o.append("|---|---|---|---|---|---|")
    for m, d in summary["posekiosk_P_minus"].items():
        o.append(f"| {m} | {_pct(d['pass_correct'])} | {_pct(d['pass_partial'])} | {_pct(d['fp_still'])} | {_pct(d['fp_mirror'])} | {_pct(d['fp_other'])} |")
    o.append("")
    o.append("**AUC, correct vs ... (95 % CI)**\n")
    o.append("| score | other | mirror | still | partial | all wrong |")
    o.append("|---|---|---|---|---|---|")
    for m, a in summary["auc"].items():
        f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
        o.append(f"| {m} | {f(a['wrong_other'])} | {f(a['wrong_mirror'])} | {f(a['still'])} | {f(a['partial'])} | {f(a['all_wrong'])} |")
    o.append("")
    o.append("**AUC difference POSEKIOSK-P minus ... (paired)**\n")
    o.append("| score | still | mirror | other | partial | all wrong |")
    o.append("|---|---|---|---|---|---|")
    for m, a in summary["auc_posekiosk_P_minus"].items():
        f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        o.append(f"| {m} | {f(a['still'])} | {f(a['wrong_mirror'])} | {f(a['wrong_other'])} | {f(a['partial'])} | {f(a['all_wrong'])} |")
    o.append("")
    o.append("**Per pose (pooled cells): correct / partial / other / mirror / still pass, %**\n")
    pp = summary["per_pose"]
    ms = list(pp)
    o.append("| pose | " + " | ".join(ms) + " |")
    o.append("|---|" + "---|" * len(ms))
    for p in sorted(pp["posekiosk_P"]):
        cells = []
        for m in ms:
            r = pp[m][p]
            cells.append(" / ".join("-" if r[k] is None else f"{100 * r[k]:.0f}" for k in ("correct", "partial", "wrong_other", "wrong_mirror", "still")))
        o.append(f"| {p} | " + " | ".join(cells) + " |")
    if "reproduction" in summary:
        rp = summary["reproduction"]
        o.append("")
        o.append(f"Seed-matched reproduction of `wall_main`: {rp['n_identical']} of {rp['n_compared']} trials identical in every "
                 f"shared field (largest difference {rp['largest_difference']}; differing fields {rp['fields_differing']}).")
    return "\n".join(o)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default="replica", choices=sorted(VVARIANTS))
    ap.add_argument("--visitors", type=int, default=50, help="visitors per cell")
    ap.add_argument("--first", type=int, default=0, help="first visitor index per cell")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arms", default="P")
    ap.add_argument("--ablate-every", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="3 visitors per cell, 200 bootstrap replicates")
    args = ap.parse_args()
    vo = VVARIANTS[args.variant]
    s = W.Settings(variant="main")
    s.arms = tuple(a for a in "POSN" if a in args.arms.upper())
    s.ablate_every = args.ablate_every
    n_vis = 3 if args.quick else args.visitors
    tag = vo.variant + ("_quick" if args.quick else "")
    out_dir = OUT / f"wall_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    quiet = C.library_quiet_minutes()
    t0 = time.time()
    snap = C.snapshot_sources()
    tasks = [(ci, vi) for ci in range(len(W.CELLS)) for vi in range(args.first, args.first + n_vis)]
    print(f"E6 verify wall [{tag}]: {len(tasks)} visitors, arms {''.join(s.arms)}; library quiet {quiet:.1f} min", flush=True)
    rows: list[dict] = []
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(args.workers, 2), initializer=_init, initargs=(s, vo)) as pool:
            for i, rr in enumerate(pool.imap_unordered(run_visitor_v, tasks, chunksize=2)):
                rows.extend(rr)
                if (i + 1) % max(1, len(tasks) // 10) == 0:
                    print(f"  {i + 1}/{len(tasks)} visitors, {time.time() - t0:.0f} s", flush=True)
    else:
        _init(s, vo)
        for i, task in enumerate(tasks):
            rows.extend(run_visitor_v(task))
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f"  {i + 1}/{len(tasks)} visitors, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["visitor"], W.KINDS.index(r["kind"])))
    sim_s = time.time() - t0
    with open(out_dir / "trials.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    ref_thr = None
    ref_path = OUT / "wall_replica" / "summary.json"
    if vo.variant != "replica" and ref_path.exists():
        import json

        ref_thr = json.loads(ref_path.read_text(encoding="utf-8"))["thresholds"]
    summary = analyse(rows, 200 if args.quick else args.boot, ref_thr)
    summary["thresholds_from_replica"] = ref_thr is not None
    summary["vvariant"] = vo.variant
    summary["vopt"] = asdict(vo)
    summary["settings"] = asdict(s)
    if vo.seed_offset == 0 and vo.noise_k == 1.0 and vo.bias_k == 0.0 and vo.halluc == 0.0:
        summary["reproduction"] = compare_with_main(rows)
    w = _WORLD if _WORLD is not None else W.World(s)
    summary["timing_s"] = {"simulation": round(sim_s, 1), "total": round(time.time() - t0, 1)}
    summary["library_quiet_minutes_at_start"] = round(quiet, 1)
    summary["library"] = C.library_record(w.lib_paths + [C.LIB_DIR / "courses.json"],
                                          {str(p): eid for eid, (p, _) in w.exercises.items()})
    summary["environment"] = C.environment()
    summary["posekiosk_sha256"] = C.posekiosk_files_used()
    summary["provenance"] = C.provenance(snap, t0)
    C.write_json(out_dir / "summary.json", summary)
    md = markdown(summary)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
