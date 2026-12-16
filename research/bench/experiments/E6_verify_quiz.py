"""E6 adversarial verification, part 3: the quiz (research tooling only).

Questions a sceptical examiner would ask about E6's quiz result, and what this script does about them:

1. *Is it the compiler's observability analysis that predicts confusion, or merely "project both poses through a
   camera"?* (Lindera EP4053736B1 already projects a 3D reference into the user's view and compares 2D joints.) -
   ``--part analysis`` builds naive camera-based comparators from the same compiled poses, with no tolerances, no
   observable-excursion machinery and (except where stated) no visibility: the 2D distance between the two poses'
   projected COCO-17 keypoints (mean and max, in image statures), the largest 2D segment-direction difference, and
   the same max distance restricted to landmarks the compiler predicts visible. Nominal visitor (1.70 m, default
   proportions) at 2.5 m, heading 0 (the quiz heading), through each quiz camera. Pair value = minimum over
   directions and mirror keys, exactly as ``D_cam``. Their rank correlation / AUC are compared with ``D_cam`` on the
   saved outcomes, with a two-way (poses x visitors) bootstrap of the paired differences.
2. *Which pairs carry the cross-camera "difference-in-differences"?* - lists the discordant pairs and repeats the DiD
   with the primary outcome (confusion = accepted as the rival) instead of the rank error E6 reported.
3. *Is the result stable and robust to the noise model?* - ``--part sim`` re-runs the product identifier
   (``posekiosk.scoring.identify.PoseIdentifier``, as ``E6_quiz.run_visitor`` calls it; the loop below is a copy with the
   noise changes marked ``# [verify]``) for ``newseed`` (visitors 200-299: independent of the 200 E6 used),
   ``under2x`` (twice the keypoint noise, nominal sigma reported) and ``halluc`` (occluded landmarks drawn half-way
   toward their neutral-standing position, a pose-network prior), the last two paired with E6's visitors 0-99.

Run: ``python research/bench/experiments/E6_verify_quiz.py --part analysis`` and
``python research/bench/experiments/E6_verify_quiz.py --part sim --variant newseed --visitors 100``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001 - first

import argparse
import itertools
import math
import multiprocessing as mp
import time
import zlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr

import E6_quiz as Q
from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_BASE_LANDMARKS
from posekiosk.core.types import BodyScale, Observation, Pose
from posekiosk.engine.body import BodyEstimator
from posekiosk.geometry.floor import PersonLocator
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.posekit.viewplan import ViewParams
from posekiosk.scoring.identify import PoseIdentifier

OUT = C.RESULTS_DIR / "verify"
_L = LANDMARK_INDEX
COCO17 = np.array([_L[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow",
                                   "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle",
                                   "r_ankle")])
SEGS = np.array([(_L[a], _L[b]) for a, b in (("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"),
                                             ("r_elbow", "r_wrist"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
                                             ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("hip_mid", "shoulder_mid"))])


def my_auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


# ------------------------------------------------------------------------------------------ naive comparators
def naive_measures(camera: str) -> tuple[list[str], dict[str, np.ndarray]]:
    """Directed naive measures ``[K, K]`` (row = rival s, column = performed g, as ``D_cam``'s ``m[s, g]``)."""
    u = Q.Universe(camera)
    vp = ViewParams()
    scale = BodyScale.default(vp.stature_m)
    root = np.array([0.0, 0.0, -vp.distance_m], np.float32)
    proj = {}
    for k in u.keys:
        for c in u.groups[k]:
            pose = u.pose(c)
            lm_b, _ = pose_landmarks(np.asarray(pose.pose.quat, np.float32), scale)
            uv, depth = u.cam.project(lm_b + root)
            spx = u.cam.f * vp.stature_m / float(depth[_L["pelvis"]])
            vis0 = np.asarray(pose.visibility[0], np.float32) if pose.visibility is not None else np.ones(uv.shape[0], np.float32)
            proj[c] = (uv, spx, vis0)

    def direct(s: str, g: str) -> tuple[float, float, float, float]:
        uv_s, _, _ = proj[s]
        uv_g, spx, vis_g = proj[g]
        d = np.linalg.norm(uv_s[COCO17] - uv_g[COCO17], axis=-1) / spx
        ok = vis_g[COCO17] >= vp.visible
        vs = uv_s[SEGS[:, 1]] - uv_s[SEGS[:, 0]]
        vg = uv_g[SEGS[:, 1]] - uv_g[SEGS[:, 0]]
        a = np.arctan2(vs[:, 1], vs[:, 0]) - np.arctan2(vg[:, 1], vg[:, 0])
        a = np.abs(np.degrees(np.arctan2(np.sin(a), np.cos(a))))
        return float(d.mean()), float(d.max()), float(d[ok].max()) if ok.any() else 0.0, float(a.max())

    K = len(u.keys)
    names = ("n2d_mean", "n2d_max", "n2d_vis_max", "a2d_max")
    out = {n: np.full((K, K), np.nan) for n in names}
    for i, j in itertools.permutations(range(K), 2):
        vals = [direct(u.keys[i], g) for g in u.groups[u.keys[j]]]  # performed: keys[j] or its mirror, rival keys[i]
        for n_i, n in enumerate(names):
            out[n][i, j] = min(v[n_i] for v in vals)
    # Per-POSE (not pairwise) frontal observability, from the compiler's own leg_view of the leg neutral -> pose at
    # the quiz heading: Omega (share of the pose's motion the camera sees) and the compiler's distinguishability of the
    # pose from neutral standing. A pair gets the smaller value of its two poses (directed: the performed pose's).
    neutral = None
    for ex in u.compiled.values():
        for c in ex.poses.values():
            if np.allclose(np.abs(np.asarray(c.pose.quat)[:, 0]), 1.0, atol=1e-6):
                neutral = c
                break
        if neutral is not None:
            break
    assert neutral is not None, "no neutral pose in the library"
    pose_omega, pose_dist = {}, {}
    for k in u.keys:
        om, di = [], []
        for c in u.groups[k]:
            lv = Q.leg_view(neutral, u.pose(c), u.cam, Q.GRID, vp, vis_headings=Q.GRID)
            om.append(float(lv.omega[0]))
            di.append(float(lv.distinguishability(0, vp)[0]))
        pose_omega[k], pose_dist[k] = min(om), min(di)
    out["pose_omega0"] = np.full((K, K), np.nan)
    out["pose_dist0"] = np.full((K, K), np.nan)
    for i, j in itertools.permutations(range(K), 2):
        out["pose_omega0"][i, j] = pose_omega[u.keys[j]]  # the performed pose's own frontal observability
        out["pose_dist0"][i, j] = pose_dist[u.keys[j]]
    return u.keys, out


def pair_level(m: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    pi, pj = pairs[:, 0], pairs[:, 1]
    return np.minimum(m[pj, pi], m[pi, pj])


def stats_for(x: np.ndarray, conf_pair: np.ndarray, rank_pair: np.ndarray, margin_pair: np.ndarray, n_ref: int | None = None) -> dict:
    good = conf_pair <= 0.01
    out = {"spearman_conf": float(spearmanr(x, conf_pair).statistic), "spearman_rank": float(spearmanr(x, rank_pair).statistic),
           "spearman_margin": float(spearmanr(x, margin_pair).statistic),
           "auc": my_auc(x[good], x[~good]) if good.any() and (~good).any() else float("nan")}
    if n_ref:
        order = np.argsort(-x, kind="mergesort")[:n_ref]
        out["precision_top_nref"] = float(np.mean(good[order]))
    return out


def two_way_diff(meas: dict[str, np.ndarray], conf: np.ndarray, pairs: np.ndarray, K: int, ref: str, n_boot: int,
                 seed: int) -> dict:
    """Two-way (poses x visitors) bootstrap of Spearman(conf) and AUC differences ``ref`` minus every other measure.
    ``meas`` are pair-level arrays; ``conf`` is [V, P, 2]."""
    rng = np.random.default_rng(seed)
    V = conf.shape[0]
    index = {(int(i), int(j)): p for p, (i, j) in enumerate(pairs)}
    reps = {n: {"spearman": [], "auc": []} for n in meas}
    for _ in range(n_boot):
        ks = rng.integers(0, K, size=K)
        vs = rng.integers(0, V, size=V)
        idx = np.array([index[(min(int(ks[a]), int(ks[b])), max(int(ks[a]), int(ks[b])))]
                        for a in range(K) for b in range(a + 1, K) if ks[a] != ks[b]])
        cv = conf[vs].mean(0).max(1)[idx]
        good = cv <= 0.01
        if good.all() or (~good).all():
            continue
        for n, x in meas.items():
            xx = x[idx]
            reps[n]["spearman"].append(spearmanr(xx, cv).statistic)
            reps[n]["auc"].append(my_auc(xx[good], xx[~good]))
    out = {}
    for n in meas:
        sp = np.array(reps[n]["spearman"])
        au = np.array(reps[n]["auc"])
        out[n] = {"spearman_95": [float(np.nanpercentile(sp, 2.5)), float(np.nanpercentile(sp, 97.5))],
                  "auc_95": [float(np.nanpercentile(au, 2.5)), float(np.nanpercentile(au, 97.5))]}
        if n != ref:
            # sign convention: for D_cam a *negative* Spearman with confusion is good; naive distances likewise
            dsp = np.array(reps[ref]["spearman"]) - sp
            dau = np.array(reps[ref]["auc"]) - au
            out[n]["ref_minus_this_spearman_95"] = [float(np.nanpercentile(dsp, 2.5)), float(np.nanpercentile(dsp, 97.5))]
            out[n]["ref_minus_this_auc_95"] = [float(np.nanpercentile(dau, 2.5)), float(np.nanpercentile(dau, 97.5))]
    return out


def part_analysis(n_boot: int) -> dict:
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "cameras": {}}
    lines = [f"# E6 verification: quiz comparators and discordant pairs ({res['generated']})", ""]
    data = {}
    for cam in ("kiosk", "steep", "level"):
        d = np.load(C.RESULTS_DIR / f"quiz_{cam}" / "outcomes.npz")
        data[cam] = d
        keys_saved = [str(k) for k in d["keys"]]
        keys, naive = naive_measures(cam)
        assert keys == keys_saved, "key order differs from the saved run"
        pairs = np.asarray(d["pairs"], int)
        conf = (d["outcome"] == 1).astype(float)
        conf_pair = conf.mean(0).max(1)
        rank_pair = d["rank_err"].astype(float).mean(0).max(1)
        margin_pair = d["margin"].astype(float).mean(0).min(1)
        meas = {"D_cam": pair_level(d["D_cam"], pairs), "D_3d": pair_level(d["D_3d"], pairs),
                "joint": pair_level(d["D_joint"], pairs)}
        for n, m in naive.items():
            meas[n] = pair_level(m, pairs)
        n_ref = int((meas["D_cam"] >= 3.0).sum())
        st = {n: stats_for(x, conf_pair, rank_pair, margin_pair, n_ref) for n, x in meas.items()}
        quad = keys.index("standing_quad_stretch#left")
        noq = (pairs[:, 0] != quad) & (pairs[:, 1] != quad)
        st_noq = {n: stats_for(x[noq], conf_pair[noq], rank_pair[noq], margin_pair[noq]) for n, x in meas.items()}
        # pairs whose two poses are each distinguishable from neutral standing from the front (per-pose filter passed):
        # what is left for a *pairwise* measure to predict
        front = meas["pose_dist0"] >= 3.0
        st_front = {n: stats_for(x[front], conf_pair[front], rank_pair[front], margin_pair[front]) for n, x in meas.items()}
        tw = two_way_diff({n: meas[n] for n in ("D_cam", "D_3d", "n2d_mean", "n2d_max", "n2d_vis_max", "a2d_max",
                                                 "pose_omega0", "pose_dist0")},
                          conf, pairs, len(keys), "D_cam", n_boot, 7 + len(cam))
        res["cameras"][cam] = {"n_ref": n_ref, "stats": st, "stats_without_quad": st_noq, "two_way": tw,
                               "frontal_pairs": {"n": int(front.sum()), "n_confusable": int((conf_pair[front] > 0.01).sum()),
                                                 "base_rate": float(np.mean(conf_pair[front] <= 0.01)),
                                                 "precision_dcam3": float(np.mean(conf_pair[front & (meas['D_cam'] >= 3)] <= 0.01)),
                                                 "stats": st_front},
                               "excluded_by_pose_filter": {"n": int((~front).sum()), "n_confusable": int((conf_pair[~front] > 0.01).sum())},
                               "spearman_between_measures": {n: float(spearmanr(meas["D_cam"], x).statistic) for n, x in meas.items()}}
        lines.append(f"## {cam}: {len(pairs)} pairs, {int((conf_pair > 0.01).sum())} confusable at 1 %, base rate "
                     f"{100 * np.mean(conf_pair <= 0.01):.1f} %; equal-size selection n = {n_ref}")
        lines.append("")
        lines.append("| measure | Spearman vs confusion | vs rank error | vs margin | AUC good vs confusable | precision of top-n | "
                     "without quad stretch: Spearman / AUC | two-way 95 % Spearman | two-way 95 % AUC | D_cam minus this (two-way 95 %): Spearman / AUC | Spearman with D_cam |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for n in meas:
            s, s2 = st[n], st_noq[n]
            t = tw.get(n, {})
            sp95 = t.get("spearman_95")
            au95 = t.get("auc_95")
            dd = (f"[{t['ref_minus_this_spearman_95'][0]:+.3f}, {t['ref_minus_this_spearman_95'][1]:+.3f}] / "
                  f"[{t['ref_minus_this_auc_95'][0]:+.3f}, {t['ref_minus_this_auc_95'][1]:+.3f}]") if "ref_minus_this_auc_95" in t else "-"
            lines.append(f"| {n} | {s['spearman_conf']:+.3f} | {s['spearman_rank']:+.3f} | {s['spearman_margin']:+.3f} | {s['auc']:.3f} | "
                         f"{100 * s['precision_top_nref']:.1f} % | {s2['spearman_conf']:+.3f} / {s2['auc']:.3f} | "
                         + (f"[{sp95[0]:+.3f}, {sp95[1]:+.3f}]" if sp95 else "-") + " | "
                         + (f"[{au95[0]:.3f}, {au95[1]:.3f}]" if au95 else "-") + f" | {dd} | "
                         f"{res['cameras'][cam]['spearman_between_measures'][n]:+.3f} |")
        lines.append("")
        fp = res["cameras"][cam]["frontal_pairs"]
        ex = res["cameras"][cam]["excluded_by_pose_filter"]
        lines.append(f"Per-pose filter (both poses distinguishable from neutral from the front, pose_dist0 >= 3): keeps {fp['n']} pairs "
                     f"({fp['n_confusable']} confusable, base rate {100 * fp['base_rate']:.1f} %), removes {ex['n']} pairs "
                     f"({ex['n_confusable']} confusable). Within the kept pairs, D_cam >= 3 precision {100 * fp['precision_dcam3']:.1f} %; "
                     + "; ".join(f"{n}: Spearman {s['spearman_conf']:+.3f}, AUC {s['auc']:.3f}" for n, s in fp["stats"].items()
                                 if n in ("D_cam", "D_3d", "n2d_max", "n2d_vis_max", "a2d_max")))
        lines.append("")
        print(f"analysis {cam} done", flush=True)
    # ---- discordant pairs between cameras, with the confusion outcome
    lines.append("## Discordant pairs (D_cam < 3 for one camera only)")
    lines.append("")
    disc = []
    names = list(data)
    for a, b in itertools.permutations(names, 2):
        da, db = data[a], data[b]
        pairs = np.asarray(da["pairs"], int)
        keys = [str(k) for k in da["keys"]]
        xa, xb = pair_level(da["D_cam"], pairs), pair_level(db["D_cam"], pairs)
        sel = (xa < 3.0) & (xb >= 3.0)
        if not sel.any():
            continue
        con = ~(((xa < 3.0) & (xb >= 3.0)) | ((xb < 3.0) & (xa >= 3.0)))
        ca = (da["outcome"] == 1).astype(float)
        cb = (db["outcome"] == 1).astype(float)
        wa = C.boot_weights(ca.shape[0], 1000, 31 + names.index(a)).astype(np.float64)
        wb = C.boot_weights(cb.shape[0], 1000, 41 + names.index(b)).astype(np.float64)

        def lvl(arr, w, mask):
            x = arr[:, mask, :]
            return (np.einsum("bv,vpd->bpd", w, x) / x.shape[0]).max(-1).mean(-1), float(x.mean(0).max(-1).mean())

        ba, ea = lvl(ca, wa, sel)
        bb, eb = lvl(cb, wb, sel)
        bca, eca = lvl(ca, wa, con)
        bcb, ecb = lvl(cb, wb, con)
        did = C.ci((ea - eb) - (eca - ecb), (ba - bb) - (bca - bcb))
        plist = [f"{keys[pairs[p, 0]]} vs {keys[pairs[p, 1]]} (D {xa[p]:.2f}/{xb[p]:.2f}; conf {100 * ca[:, p].mean(0).max():.1f}/"
                 f"{100 * cb[:, p].mean(0).max():.1f} %)" for p in np.flatnonzero(sel)]
        poses = {}
        for p in np.flatnonzero(sel):
            for k in pairs[p]:
                poses[keys[k]] = poses.get(keys[k], 0) + 1
        disc.append({"flagged_only_for": a, "not_for": b, "n": int(sel.sum()), "confusion_did": did,
                     "confusion_flagging": ea, "confusion_other": eb, "pairs": plist,
                     "poses": dict(sorted(poses.items(), key=lambda kv: -kv[1]))})
        lines.append(f"- flagged only for **{a}**, not for {b}: {int(sel.sum())} pairs; confusion {100 * ea:.2f} % vs {100 * eb:.2f} %; "
                     f"confusion difference-in-differences {100 * did[0]:+.2f} pp [{100 * did[1]:+.2f}, {100 * did[2]:+.2f}]; "
                     f"poses involved: " + ", ".join(f"{k} x{v}" for k, v in disc[-1]["poses"].items()))
        for s in plist:
            lines.append(f"  - {s}")
    res["discordant"] = disc
    C.write_json(OUT / "quiz_analysis.json", res)
    (OUT / "quiz_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return res


# ------------------------------------------------------------------------------------------------ simulation
@dataclass
class QOpt:
    variant: str = "newseed"
    noise_k: float = 1.0
    halluc: float = 0.0


QVARIANTS = {"replica": QOpt("replica"), "newseed": QOpt("newseed"), "under2x": QOpt("under2x", noise_k=2.0),
             "halluc": QOpt("halluc", halluc=0.5)}
_U: Q.Universe | None = None
_S: Q.Settings | None = None
_O: QOpt | None = None


def _init(s: Q.Settings, o: QOpt) -> None:
    global _U, _S, _O
    C.set_low_priority()
    _S, _O = s, o
    _U = Q.Universe(s.camera)


def make_obs_q(lm_w, camera, stature, rng, nm, vis, uv_rest) -> Observation:
    """``E6_common.make_observation`` (Gaussian branch) with the same draws, plus the verification changes."""
    o = _O
    nb = NUM_BASE_LANDMARKS
    uv, depth = camera.project(lm_w)
    h_px = camera.f * stature / max(float(depth[_L["pelvis"]]), 0.3)
    sig0 = max(nm.min_px, nm.frac * h_px)
    vv = np.ones(nb, np.float32) if (vis is None or not nm.occlusion) else np.clip(vis[:nb], 0.0, 1.0)
    sig = sig0 * (1.0 + nm.occl_gain * (1.0 - vv))
    e = rng.normal(size=(nb, 2))
    centre = uv[:nb].copy()
    if o.halluc > 0.0 and uv_rest is not None:  # [verify]
        centre += (o.halluc * (1.0 - vv))[:, None] * (uv_rest[:nb] - centre)
    xy = centre + e * (sig * o.noise_k)[:, None]  # [verify]
    conf = nm.conf_floor + (1.0 - nm.conf_floor) * vv
    outside = (xy[:, 0] < 0) | (xy[:, 0] > camera.width) | (xy[:, 1] < 0) | (xy[:, 1] > camera.height)
    conf = np.where(outside, 0.1 * conf, conf)
    conf = np.where(depth[:nb] <= 0.05, 0.0, conf)
    obs = Observation.empty()
    obs.xy[:nb] = xy
    obs.conf[:nb] = conf
    obs.sigma_px[:nb] = sig
    ok = conf > 0.2
    if np.any(ok):
        pts = xy[ok]
        obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    return fill_derived_observation(obs)


def run_visitor_q(v: int) -> dict:
    """Copy of ``E6_quiz.run_visitor`` (same generator, same order of draws) with ``make_obs_q``."""
    u, s = _U, _S
    rng = C.seeds_for(zlib.crc32(("quiz_" + s.camera).encode()), v)
    nm = C.NoiseModel()
    stature = float(rng.uniform(1.10, 1.95))
    childness = float(np.clip((1.55 - stature) / 0.40, 0.0, 1.0))
    scale = C.make_scale(stature, C.visitor_factors(childness, rng, 0.03))
    cam = u.cam
    d = float(rng.uniform(*s.dist_m))
    x = float(rng.uniform(*s.lateral_m))
    root = np.array([x, 0.0, -d], np.float32)
    loc, be = PersonLocator(), BodyEstimator()
    q_bc = C.perturb(Pose.rest().quat, rng, 2.0)
    psi_bc = math.radians(float(rng.normal(0.0, 5.0)))
    lm_w, jp_w = C.world_pose(q_bc, scale, root, psi_bc)
    vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
    rest_uv = cam.project(C.world_pose(Pose.rest().quat, scale, root, psi_bc)[0])[0]
    last = None
    for i in range(s.bodycheck_frames):
        obs = make_obs_q(lm_w, cam, stature, rng, nm, vis, rest_uv)
        last = loc.update(obs, cam, be.scale, i / s.bodycheck_fps)
        if last.valid:  # (final re-run: the body-scale v2 tracker call, with root_w, t_s and person_changed)
            be.observe(obs, cam, last.depth_m, last.stature_m, root_w=last.root_w, t_s=i / s.bodycheck_fps)
            if be.person_changed:
                loc.reset()
    est_scale = be.scale.copy()
    root_est = last.root_w.copy() if (last is not None and last.valid) else np.array([0.0, 0.0, -2.5], np.float32)
    obs_k = []
    for k in u.keys:
        q = C.perturb(np.asarray(u.pose(k).pose.quat, np.float32), rng, s.exec_sd_deg)
        psi = math.radians(float(np.clip(rng.normal(0.0, s.heading_sd_deg), -s.heading_clip_deg, s.heading_clip_deg)))
        lm_w, jp_w = C.world_pose(q, scale, root, psi)
        vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
        rest_uv = cam.project(C.world_pose(Pose.rest().quat, scale, root, psi)[0])[0]
        obs_k.append(make_obs_q(lm_w, cam, stature, rng, nm, vis, rest_uv))
    n_pairs = len(u.pairs)
    outcome = np.zeros((n_pairs, 2), np.int8)
    rank_err = np.zeros((n_pairs, 2), np.int8)
    margin = np.zeros((n_pairs, 2), np.float32)
    for p_i, (i, j) in enumerate(u.pairs):
        ga, gb = u.groups[u.keys[i]], u.groups[u.keys[j]]
        ident = PoseIdentifier({c: u.pose(c) for c in ga + gb}, est_scale)
        for side, (own, rival, obs) in enumerate(((ga, gb, obs_k[i]), (gb, ga, obs_k[j]))):
            rk = ident.identify(obs, cam, root_est, Q.IDENT_HEADINGS)
            best = rk.best
            outcome[p_i, side] = 0 if (rk.accepted and best in own) else (1 if (rk.accepted and best in rival) else 2)
            rank_err[p_i, side] = int(rk[0].key in rival)
            sc = {e.key: e.score for e in rk}
            margin[p_i, side] = max(sc[c] for c in own) - max(sc[c] for c in rival)
    return {"v": v, "stature": stature, "outcome": outcome, "rank_err": rank_err, "margin": margin}


def part_sim(variant: str, first: int, n: int, workers: int) -> None:
    o = QVARIANTS[variant]
    s = Q.Settings(camera="kiosk", dist_m=Q.CAMERAS["kiosk"][2])
    tag = f"quiz_{variant}"
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    quiet = C.library_quiet_minutes()
    t0 = time.time()
    snap = C.snapshot_sources()
    vis_range = list(range(first, first + n))
    print(f"E6 verify quiz [{variant}]: visitors {first}-{first + n - 1}; library quiet {quiet:.1f} min", flush=True)
    res = []
    if workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(workers, 2), initializer=_init, initargs=(s, o)) as pool:
            for i, r in enumerate(pool.imap_unordered(run_visitor_q, vis_range, chunksize=1)):
                res.append(r)
                if (i + 1) % max(1, n // 10) == 0:
                    print(f"  {i + 1}/{n} visitors, {time.time() - t0:.0f} s", flush=True)
    else:
        _init(s, o)
        for i, v in enumerate(vis_range):
            res.append(run_visitor_q(v))
    res.sort(key=lambda r: r["v"])
    np.savez_compressed(out_dir / "outcomes.npz", outcome=np.stack([r["outcome"] for r in res]),
                        rank_err=np.stack([r["rank_err"] for r in res]), margin=np.stack([r["margin"] for r in res]),
                        stature=np.array([r["stature"] for r in res]), visitors=np.array(vis_range))
    # ---- analysis against the measures saved by the E6 kiosk run (and the naive ones)
    d0 = np.load(C.RESULTS_DIR / "quiz_kiosk" / "outcomes.npz")
    pairs = np.asarray(d0["pairs"], int)
    keys, naive = naive_measures("kiosk")
    meas = {"D_cam": pair_level(d0["D_cam"], pairs), "D_3d": pair_level(d0["D_3d"], pairs), "joint": pair_level(d0["D_joint"], pairs)}
    for nm_, m in naive.items():
        meas[nm_] = pair_level(m, pairs)
    n_ref = int((meas["D_cam"] >= 3.0).sum())
    summary = {"variant": variant, "visitors": [first, first + n - 1], "n_ref": n_ref}
    lines = [f"# E6 verification quiz run `{variant}` (kiosk camera, visitors {first}-{first + n - 1})", ""]
    if variant == "replica" and first + n <= d0["outcome"].shape[0]:  # exact reproduction of the E6 kiosk run
        sl = slice(first, first + n)
        same = {k: bool(np.array_equal(np.stack([r[k] for r in res]), d0[k][sl])) for k in ("outcome", "rank_err", "margin")}
        mdiff = float(np.abs(np.stack([r["margin"] for r in res]) - d0["margin"][sl]).max())
        summary["reproduction"] = {"identical": same, "max_margin_difference": mdiff}
        lines.append(f"Seed-matched reproduction of `quiz_kiosk/outcomes.npz` visitors {first}-{first + n - 1}: identical "
                     f"{same}; largest margin difference {mdiff:g}.")
        lines.append("")
    sets = {"this run": (np.stack([r["outcome"] for r in res]), np.stack([r["rank_err"] for r in res]).astype(float),
                         np.stack([r["margin"] for r in res]).astype(float))}
    if first + n <= d0["outcome"].shape[0]:  # paired: the same visitors of the E6 run with the E6 noise
        sl = slice(first, first + n)
        sets["E6 run, same visitors"] = (d0["outcome"][sl], d0["rank_err"][sl].astype(float), d0["margin"][sl].astype(float))
    for label, (oc, rk, mg) in sets.items():
        conf = (oc == 1).astype(float)
        cp, rp, mp_ = conf.mean(0).max(1), rk.mean(0).max(1), mg.mean(0).min(1)
        st = {nm_: stats_for(x, cp, rp, mp_, n_ref) for nm_, x in meas.items()}
        good = cp <= 0.01
        sel = meas["D_cam"] >= 3.0
        tw = two_way_diff({k: meas[k] for k in ("D_cam", "D_3d", "n2d_max", "n2d_vis_max", "pose_dist0")}, conf, pairs,
                          len(keys), "D_cam", 400, 11)
        summary[label] = {"stats": st, "n_confusable": int((~good).sum()), "base_rate": float(good.mean()),
                          "precision_dcam3": float(good[sel].mean()), "two_way": tw,
                          "correct_rate": float((oc == 0).mean()), "confusion_rate": float((oc == 1).mean()),
                          "reject_rate": float((oc == 2).mean())}
        lines.append(f"**{label}**: {int((~good).sum())} confusable pairs at 1 %, base rate {100 * good.mean():.1f} %, "
                     f"D_cam >= 3 precision {100 * good[sel].mean():.1f} % ({int(sel.sum())} pairs); per performance: correct "
                     f"{100 * (oc == 0).mean():.1f} %, confused {100 * (oc == 1).mean():.2f} %, rejected {100 * (oc == 2).mean():.1f} %")
        lines.append("")
        lines.append("| measure | Spearman vs confusion | vs rank error | vs margin | AUC | precision top-n | two-way 95 % Spearman | two-way 95 % AUC |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for nm_, s_ in st.items():
            t = tw.get(nm_)
            lines.append(f"| {nm_} | {s_['spearman_conf']:+.3f} | {s_['spearman_rank']:+.3f} | {s_['spearman_margin']:+.3f} | {s_['auc']:.3f} | "
                         f"{100 * s_['precision_top_nref']:.1f} % | "
                         + (f"[{t['spearman_95'][0]:+.3f}, {t['spearman_95'][1]:+.3f}] | [{t['auc_95'][0]:.3f}, {t['auc_95'][1]:.3f}]" if t else "- | -") + " |")
        lines.append("")
    summary["timing_s"] = round(time.time() - t0, 1)
    summary["library_quiet_minutes_at_start"] = round(quiet, 1)
    summary["posekiosk_sha256"] = C.posekiosk_files_used()
    summary["provenance"] = C.provenance(snap, t0)
    summary["environment"] = C.environment()
    C.write_json(out_dir / "summary.json", summary)
    (out_dir / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("analysis", "sim"), default="analysis")
    ap.add_argument("--variant", choices=sorted(QVARIANTS), default="newseed")
    ap.add_argument("--visitors", type=int, default=100)
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "analysis":
        part_analysis(args.boot)
    else:
        first = args.first if args.first is not None else (200 if args.variant == "newseed" else 0)
        if args.variant == "newseed" and first < 200:
            raise SystemExit("newseed must use visitors >= 200 (0-199 are the E6 run's)")
        part_sim(args.variant, first, args.visitors, args.workers)


if __name__ == "__main__":
    main()
