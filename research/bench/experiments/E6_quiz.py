"""Patent experiment E6, part 2: does the compile-time distinguishability check predict quiz confusion?

Dependent claim 16 (P4 4.1) / UI_DESIGN 6.8: game and quiz content is selected so that, at the heading the content is
played at, every pair of poses differs observably by more than a threshold. This script tests whether the measure the
compiler already computes for its "cannot be told apart" warning predicts how often the product's pose identification
(``posekiosk.scoring.identify.PoseIdentifier``, as the engine's ``start_identify`` builds it) confuses two library poses for
synthetic visitors of varied stature, proportions and heading.

* Candidates: every authored keyframe of every ``library/*.exercise.json`` that is not neutral standing
  (``exercise#key``); for one-sided exercises the generated mirror key (``#key~m``) is added to the same answer card,
  as ``posekiosk.app.games.service.Games.start_quiz`` does.
* Predicted (compile time, no visitor data): ``D(A -> B)`` = ``LegView.distinguishability`` of the leg A -> B
  computed by the compiler's own ``posekiosk.posekit.viewplan.leg_view`` for the installation camera at the quiz heading
  (0 deg, facing the screen): the largest observable excursion, in tolerance scales, of an element that is active and
  predicted visible. As in the compiler, the leg A -> B asks whether the *goal* B - the pose being performed, whose
  predicted visibility is used - can be told apart from A; so D(A -> B) is the prediction for performances of B
  (rival A). A pair's value is the minimum over directions and over mirror keys.
* Camera-free comparators from the same data: ``D3d`` = the same ratio with the view-independent 3D excursion (what a
  joint-space conflict check such as Prepose / US9946354B2 can compute), and the largest joint-angle difference.
* Measured: per directed pair, the share of performances of A that the identifier accepts as B ("confusion"), ranks
  B first ("rank error"), or rejects; the mean score margin of A over B.

Run: ``python research/bench/experiments/E6_quiz.py [--quick] [--camera kiosk|level|steep] [--visitors N] [--workers 2]``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001 - must come first

import argparse
import csv
import itertools
import json
import math
import multiprocessing as mp
import time
import zlib
from dataclasses import asdict, dataclass

import numpy as np

from posekiosk.core.skeleton_def import NUM_SEGMENTS
from posekiosk.core.types import Pose
from posekiosk.engine.body import BodyEstimator
from posekiosk.geometry.floor import PersonLocator
from posekiosk.kinematics.poseops import is_identity_pose, pose_distance
from posekiosk.posekit.compiler import compile_report
from posekiosk.posekit.io import load_exercise
from posekiosk.posekit.viewplan import ViewParams, leg_view
from posekiosk.scoring.identify import PoseIdentifier
from posekiosk.scoring.matcher import heading_grid

#: (lens height m, pitch deg, visitor distance range m). The distance range keeps a standing visitor of up to 1.95 m
#: inside the 1920x1080, 75 deg frame from head to feet for that mounting (a level camera at hip height, as in
#: living-room motion games, needs the visitor farther away).
CAMERAS = {"kiosk": (1.9, 20.0, (2.0, 3.2)), "steep": (2.2, 28.0, (1.8, 3.0)), "level": (1.0, 0.0, (2.4, 3.4))}
IDENT_HEADINGS = heading_grid(0.0, 40.0, 10.0)  # = posekiosk.engine.pipeline.ident_headings()
GRID = heading_grid(0.0, 180.0, 15.0)  # the compiler's visibility / view-planning grid (index 0 = facing the screen)


@dataclass
class Settings:
    camera: str = "kiosk"
    visitors: int = 200
    exec_sd_deg: float = 4.0
    heading_sd_deg: float = 10.0
    heading_clip_deg: float = 30.0
    dist_m: tuple[float, float] = (2.0, 3.2)
    lateral_m: tuple[float, float] = (-0.5, 0.5)
    bodycheck_frames: int = 45
    bodycheck_fps: float = 15.0


class Universe:
    """Candidates, answer groups and compile-time measures for one camera."""

    def __init__(self, camera_name: str) -> None:
        h, p, _ = CAMERAS[camera_name]
        self.cam = C.kiosk_camera(h, p)
        self.lib_paths = sorted(C.LIB_DIR.glob("*.exercise.json"))
        self.compiled = {}
        self.sides = {}
        self.ids = {}
        keys = []
        for path in self.lib_paths:
            ex = load_exercise(path)
            rep = compile_report(ex, self.cam)
            self.compiled[ex.id] = rep.compiled
            self.sides[ex.id] = ex.sides
            self.ids[str(path)] = ex.id
            for key in ex.keyframes:
                if key in rep.compiled.poses and not is_identity_pose(rep.compiled.poses[key].pose, tol=1e-4):
                    keys.append(f"{ex.id}#{key}")
        self.keys = keys
        self.groups = {}
        for k in keys:
            ex_id, _, key = k.partition("#")
            g = [k]
            if self.sides[ex_id] != "none" and f"{key}~m" in self.compiled[ex_id].poses:
                g.append(f"{k}~m")
            self.groups[k] = g
        self.pairs = list(itertools.combinations(range(len(keys)), 2))

    def pose(self, cand: str):
        ex_id, _, key = cand.partition("#")
        return self.compiled[ex_id].poses[key]

    def measures(self) -> dict[str, np.ndarray]:
        """Directed compile-time measures ``[n_keys, n_keys]`` (row = performed A, column = rival B)."""
        n = len(self.keys)
        vp = ViewParams()
        d_cam = np.full((n, n), np.nan)
        d_3d = np.full((n, n), np.nan)
        d_jnt = np.full((n, n), np.nan)
        element = {}
        cache = {}
        for i, j in itertools.permutations(range(n), 2):
            a = self.keys[i]
            vals_cam, vals_3d, vals_j = [], [], []
            for b in self.groups[self.keys[j]]:
                key = (a, b)
                if key not in cache:
                    pa, pb = self.pose(a), self.pose(b)
                    lv = leg_view(pa, pb, self.cam, GRID, vp, vis_headings=GRID)
                    ratio, el = lv.distinguishability(0, vp)
                    seg3 = np.where(lv.active, lv.excursion / np.maximum(lv.tau, 1e-4), 0.0)
                    rel3 = np.where(lv.rel_active, lv.rel_excursion / np.maximum(lv.rel_falloff, 1e-4), 0.0)
                    r3 = float(max(seg3.max() if seg3.size else 0.0, rel3.max() if rel3.size else 0.0))
                    jd = float(np.degrees(pose_distance(pa.pose, pb.pose)).max())
                    cache[key] = (float(ratio), r3, jd, el)
                r, r3, jd, el = cache[key]
                vals_cam.append(r)
                vals_3d.append(r3)
                vals_j.append(jd)
                element[(i, j, b)] = el
            d_cam[i, j] = min(vals_cam)
            d_3d[i, j] = min(vals_3d)
            d_jnt[i, j] = min(vals_j)
        return {"cam": d_cam, "3d": d_3d, "joint": d_jnt}


_U: Universe | None = None
_S: Settings | None = None


def _init(s: Settings) -> None:
    global _U, _S
    C.set_low_priority()
    _S = s
    _U = Universe(s.camera)


def run_visitor(v: int) -> dict:
    u, s = _U, _S
    assert u is not None and s is not None
    rng = C.seeds_for(zlib.crc32(("quiz_" + s.camera).encode()), v)
    nm = C.NoiseModel()
    stature = float(rng.uniform(1.10, 1.95))
    childness = float(np.clip((1.55 - stature) / 0.40, 0.0, 1.0))
    scale = C.make_scale(stature, C.visitor_factors(childness, rng, 0.03))
    cam = u.cam
    d = float(rng.uniform(*s.dist_m))
    x = float(rng.uniform(*s.lateral_m))
    root = np.array([x, 0.0, -d], np.float32)
    # body check with the product's locator and body estimator (as posekiosk.engine.tracker does)
    loc, be = PersonLocator(), BodyEstimator()
    q_bc = C.perturb(Pose.rest().quat, rng, 2.0)
    lm_w, jp_w = C.world_pose(q_bc, scale, root, math.radians(float(rng.normal(0.0, 5.0))))
    vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
    last = None
    for i in range(s.bodycheck_frames):
        obs = C.make_observation(lm_w, cam, stature, rng, nm, vis)
        last = loc.update(obs, cam, be.scale, i / s.bodycheck_fps)
        if last.valid:  # (final re-run: the body-scale v2 tracker call, with root_w, t_s and person_changed)
            be.observe(obs, cam, last.depth_m, last.stature_m, root_w=last.root_w, t_s=i / s.bodycheck_fps)
            if be.person_changed:
                loc.reset()
    est_scale = be.scale.copy()
    root_est = last.root_w.copy() if (last is not None and last.valid) else np.array([0.0, 0.0, -2.5], np.float32)
    # one performance of every key pose
    obs_k = []
    for k in u.keys:
        q = C.perturb(np.asarray(u.pose(k).pose.quat, np.float32), rng, s.exec_sd_deg)
        psi = math.radians(float(np.clip(rng.normal(0.0, s.heading_sd_deg), -s.heading_clip_deg, s.heading_clip_deg)))
        lm_w, jp_w = C.world_pose(q, scale, root, psi)
        vis = C.occlusion_visibility(lm_w, jp_w, scale, cam)
        obs_k.append(C.make_observation(lm_w, cam, stature, rng, nm, vis))
    n_pairs = len(u.pairs)
    outcome = np.zeros((n_pairs, 2), np.int8)  # 0 correct accept, 1 accepted as the rival, 2 rejected
    rank_err = np.zeros((n_pairs, 2), np.int8)  # the rival's group ranked first
    margin = np.zeros((n_pairs, 2), np.float32)  # best own-group score minus best rival-group score
    reason = np.zeros((n_pairs, 2), np.int8)
    reasons = {"ok": 0, "cannot_see": 1, "no_match": 2, "ambiguous": 3, "empty": 4}
    for p_i, (i, j) in enumerate(u.pairs):
        ga, gb = u.groups[u.keys[i]], u.groups[u.keys[j]]
        cands = {c: u.pose(c) for c in ga + gb}
        ident = PoseIdentifier(cands, est_scale)  # = posekiosk.engine.pipeline._cmd_start_identify
        for side, (own, rival, obs) in enumerate(((ga, gb, obs_k[i]), (gb, ga, obs_k[j]))):
            rk = ident.identify(obs, cam, root_est, IDENT_HEADINGS)
            best = rk.best
            if rk.accepted and best in own:
                outcome[p_i, side] = 0
            elif rk.accepted and best in rival:
                outcome[p_i, side] = 1
            else:
                outcome[p_i, side] = 2
            rank_err[p_i, side] = int(rk[0].key in rival)
            sc = {e.key: e.score for e in rk}
            margin[p_i, side] = max(sc[c] for c in own) - max(sc[c] for c in rival)
            reason[p_i, side] = reasons.get(rk.reason, 4)
    return {"v": v, "stature": stature, "childness": childness, "dist": d, "x": x,
            "est_stature": float(est_scale.stature_m), "outcome": outcome, "rank_err": rank_err, "margin": margin,
            "reason": reason}


# ------------------------------------------------------------------------------------------------------ analysis
def _rankdata_rows(a: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(a, axis=1)


def spearman_rows(x: np.ndarray, y_rows: np.ndarray) -> np.ndarray:
    """Spearman correlation of a fixed vector ``x [n]`` with every row of ``y_rows [B, n]`` (ties averaged)."""
    from scipy.stats import rankdata

    rx = rankdata(x)
    ry = _rankdata_rows(y_rows)
    rx = (rx - rx.mean()) / max(rx.std(), 1e-12)
    ry = (ry - ry.mean(axis=1, keepdims=True))
    sd = ry.std(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ry = ry / sd
    return (ry * rx[None, :]).mean(axis=1)


def analyse(u: Universe, meas: dict[str, np.ndarray], res: list[dict], n_boot: int) -> dict:
    V = len(res)
    P = len(u.pairs)
    outcome = np.stack([r["outcome"] for r in res])  # [V, P, 2]
    rank_err = np.stack([r["rank_err"] for r in res]).astype(np.float64)
    margin = np.stack([r["margin"] for r in res]).astype(np.float64)
    reason = np.stack([r["reason"] for r in res])
    conf = (outcome == 1).astype(np.float64)
    corr = (outcome == 0).astype(np.float64)
    rej = (outcome == 2).astype(np.float64)
    W = C.boot_weights(V, n_boot, 99).astype(np.float64)

    pi = np.array([i for i, _ in u.pairs])
    pj = np.array([j for _, j in u.pairs])
    pred = {}
    for name, m in meas.items():
        # m[s, g] is the leg s -> g: can the *goal* g (the pose being performed, whose predicted visibility is used)
        # be told apart from s? Side 0 of a pair = keys[i] performed against rival keys[j]: leg j -> i.
        for_a = m[pj, pi]
        for_b = m[pi, pj]
        pred[name] = {"dir": np.stack((for_a, for_b), axis=1), "pair": np.minimum(for_a, for_b)}

    def pair_level(x: np.ndarray, how: str) -> np.ndarray:  # x [..., P, 2] -> [..., P]
        return x.max(axis=-1) if how == "max" else (x.min(axis=-1) if how == "min" else x.mean(axis=-1))

    est = {"confusion": conf.mean(0), "rank_error": rank_err.mean(0), "reject": rej.mean(0), "correct": corr.mean(0),
           "margin": margin.mean(0)}
    boot = {k: np.einsum("bv,vpd->bpd", W, v) / V for k, v in
            (("confusion", conf), ("rank_error", rank_err), ("correct", corr), ("margin", margin))}
    pair_est = {"confusion": pair_level(est["confusion"], "max"), "rank_error": pair_level(est["rank_error"], "max"),
                "correct": pair_level(est["correct"], "min"), "margin": pair_level(est["margin"], "min"),
                "reject": pair_level(est["reject"], "max")}
    pair_boot = {"confusion": pair_level(boot["confusion"], "max"), "rank_error": pair_level(boot["rank_error"], "max"),
                 "correct": pair_level(boot["correct"], "min"), "margin": pair_level(boot["margin"], "min")}

    out: dict = {"n_visitors": V, "n_pairs": P, "n_keys": len(u.keys), "n_boot": n_boot}
    # ---- rank correlations (pair level and directed level)
    corrs = {}
    for name in pred:
        x = pred[name]["pair"]
        c = {}
        for target, sign in (("confusion", -1), ("rank_error", -1), ("margin", 1), ("correct", 1)):
            y = pair_est[target]
            r = C.spearman(x, y)
            reps = spearman_rows(x, pair_boot[target])
            c[target] = {"spearman": C.ci(r, reps), "kendall": C.kendall(x, y), "expected_sign": sign}
        xd = pred[name]["dir"].ravel()
        for target in ("confusion", "rank_error", "margin"):
            c[target + "_directed"] = {"spearman": C.spearman(xd, est[target].ravel())}
        corrs[name] = c
    out["rank_correlation"] = corrs

    # ---- pair selection by a threshold on the compile-time measure
    sel = {}
    for conf_thr in (0.01, 0.02, 0.05):
        bad_est = pair_est["confusion"] > conf_thr
        bad_boot = pair_boot["confusion"] > conf_thr
        good_est = ~bad_est
        rows = {}
        for name, thr_list in (("cam", (2.0, 3.0, 4.0, 5.0)), ("3d", (2.0, 3.0, 4.0, 5.0)), ("joint", (20.0, 30.0, 45.0, 60.0))):
            x = pred[name]["pair"]
            for thr in thr_list:
                s = x >= thr
                n_sel = int(s.sum())
                prec = float(good_est[s].mean()) if n_sel else float("nan")
                prec_b = (~bad_boot[:, s]).mean(axis=1) if n_sel else np.full(n_boot, np.nan)
                rec = float(s[good_est].mean()) if good_est.any() else float("nan")
                rows[f"{name}>={thr:g}"] = {"n_selected": n_sel, "precision": C.ci(prec, prec_b), "recall": rec,
                                            "confusable_selected": int((s & bad_est).sum())}
            # AUC of the measure for "good" (non-confusable) pairs
            a = C.auc(x[good_est], x[bad_est]) if bad_est.any() and good_est.any() else float("nan")
            reps = []
            for b in range(min(n_boot, 400)):
                gb = ~bad_boot[b]
                if gb.any() and (~gb).any():
                    reps.append(C.auc(x[gb], x[~gb]))
            rows[f"{name}_auc"] = C.ci(a, np.array(reps))
        # precision at equal selection size (top-n by each measure, n = what the compiler's own rule cam>=3 keeps)
        n_ref = int((pred["cam"]["pair"] >= 3.0).sum())
        for name in pred:
            order = np.argsort(-pred[name]["pair"], kind="mergesort")[:n_ref]
            rows[f"{name}_top{n_ref}"] = {"precision": C.ci(float(good_est[order].mean()) if n_ref else float("nan"),
                                                             (~bad_boot[:, order]).mean(axis=1) if n_ref else np.full(n_boot, np.nan))}
        rows["base_rate_good"] = float(good_est.mean())
        sel[f"confusion>{conf_thr:g}"] = rows
    out["selection"] = sel

    # ---- per pair table rows
    pairs = []
    bank = bank_pairs()
    for p_i, (i, j) in enumerate(u.pairs):
        a, b = u.keys[i], u.keys[j]
        pairs.append({
            "a": a, "b": b, "same_exercise": a.split("#")[0] == b.split("#")[0],
            "quiz_bank": frozenset((a, b)) in bank,
            "D_cam": round(float(pred["cam"]["pair"][p_i]), 3),
            "D_cam_A_performed": round(float(pred["cam"]["dir"][p_i, 0]), 3),  # leg B -> A
            "D_cam_B_performed": round(float(pred["cam"]["dir"][p_i, 1]), 3),  # leg A -> B
            "D_3d": round(float(pred["3d"]["pair"][p_i]), 3),
            "joint_deg": round(float(pred["joint"]["pair"][p_i]), 1),
            "conf_ab": round(float(est["confusion"][p_i, 0]), 4), "conf_ba": round(float(est["confusion"][p_i, 1]), 4),
            "rankerr_ab": round(float(est["rank_error"][p_i, 0]), 4), "rankerr_ba": round(float(est["rank_error"][p_i, 1]), 4),
            "correct_ab": round(float(est["correct"][p_i, 0]), 4), "correct_ba": round(float(est["correct"][p_i, 1]), 4),
            "reject_ab": round(float(est["reject"][p_i, 0]), 4), "reject_ba": round(float(est["reject"][p_i, 1]), 4),
            "margin_ab": round(float(est["margin"][p_i, 0]), 4), "margin_ba": round(float(est["margin"][p_i, 1]), 4),
        })
    out["pairs"] = pairs
    # rejection reasons overall
    out["reject_reasons"] = {name: float((reason == code).mean()) for name, code in
                             (("ok", 0), ("cannot_see", 1), ("no_match", 2), ("ambiguous", 3))}
    # stature effect on correct identification (pooled over pairs): Spearman of visitor stature vs correct share
    st = np.array([r["stature"] for r in res])
    out["visitor_correct_vs_stature_spearman"] = C.spearman(st, corr.mean(axis=(1, 2)))
    bands = [(1.10, 1.40), (1.40, 1.70), (1.70, 1.96)]
    out["correct_by_stature_band"] = {f"{lo:.2f}-{hi:.2f}": float(corr[(st >= lo) & (st < hi)].mean())
                                      for lo, hi in bands if ((st >= lo) & (st < hi)).any()}
    out["confusion_by_stature_band"] = {f"{lo:.2f}-{hi:.2f}": float(conf[(st >= lo) & (st < hi)].mean())
                                        for lo, hi in bands if ((st >= lo) & (st < hi)).any()}
    return out


def bank_pairs() -> set[frozenset]:
    doc = json.loads(C.QUIZ_BANK.read_text(encoding="utf-8"))
    out = set()
    for q in doc.get("questions", []):
        if q.get("kind") == "which":
            a, b = q["answers"]
            out.add(frozenset((f"{a['exercise']}#{a['key']}", f"{b['exercise']}#{b['key']}")))
    g = doc.get("gestures", {})
    if "o" in g and "x" in g:
        out.add(frozenset((f"{g['o']['exercise']}#{g['o']['key']}", f"{g['x']['exercise']}#{g['x']['key']}")))
    return out


def _ci(t, digits=3, scale=1.0):
    est, lo, hi = t
    if est != est:
        return "-"
    if lo != lo:
        return f"{scale * est:.{digits}f}"
    return f"{scale * est:.{digits}f} [{scale * lo:.{digits}f}, {scale * hi:.{digits}f}]"


def markdown(summary: dict) -> str:
    out = [f"Camera `{summary['camera']}` ({summary['camera_model']['height_m']:.2f} m, "
           f"{summary['camera_model']['pitch_deg']:.0f} deg): {summary['n_keys']} key poses, {summary['n_pairs']} pairs, "
           f"{summary['n_visitors']} synthetic visitors per pair (each performs both poses), {summary['n_boot']} "
           "bootstrap replicates over visitors.\n"]
    out.append("**Rank correlation between the compile-time measure (pair minimum) and measured confusion (pair, worse direction)**\n")
    out.append("| predictor | Spearman vs confusion (accepted as rival) | vs rank error | vs margin | Kendall vs confusion | Spearman, directed pairs vs rank error |")
    out.append("|---|---|---|---|---|---|")
    for name, label in (("cam", "D_cam (compiler, observable, this camera)"), ("3d", "D_3d (same, view-independent excursion)"),
                        ("joint", "max joint-angle difference")):
        c = summary["rank_correlation"][name]
        out.append(f"| {label} | {_ci(c['confusion']['spearman'])} | {_ci(c['rank_error']['spearman'])} | "
                   f"{_ci(c['margin']['spearman'])} | {c['confusion']['kendall']:.3f} | {c['rank_error_directed']['spearman']:.3f} |")
    out.append("")
    for crit, rows in summary["selection"].items():
        out.append(f"**Pair selection: precision = share of selected pairs with {crit.replace('confusion', 'confusion <=').replace('>', '')} "
                   f"in both directions** (base rate {100 * rows['base_rate_good']:.1f} %)\n")
        out.append("| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |")
        out.append("|---|---|---|---|---|")
        for k, v in rows.items():
            if isinstance(v, dict) and "n_selected" in v:
                out.append(f"| {k} | {v['n_selected']} | {_ci(v['precision'], 1, 100)} | {100 * v['recall']:.1f} | {v['confusable_selected']} |")
        tops = [k for k in rows if "_top" in k]
        out.append("")
        out.append("Equal selection size: " + "; ".join(f"{k} precision {_ci(rows[k]['precision'], 1, 100)} %" for k in tops)
                   + ". AUC of each measure for separating good from confusable pairs: "
                   + "; ".join(f"{k} {_ci(rows[k])}" for k in rows if k.endswith("_auc")) + "\n")
    out.append("**Quiz-bank pairs (posekiosk/app/games/data/quiz_bank.json)**\n")
    out.append("| pair | D_cam | D_3d | confusion A->B / B->A | correct A / B | reject A / B |")
    out.append("|---|---|---|---|---|---|")
    for p in summary["pairs"]:
        if p["quiz_bank"]:
            out.append(f"| {p['a']} vs {p['b']} | {p['D_cam']:.2f} | {p['D_3d']:.2f} | {100 * p['conf_ab']:.1f} / {100 * p['conf_ba']:.1f} % | "
                       f"{100 * p['correct_ab']:.0f} / {100 * p['correct_ba']:.0f} % | {100 * p['reject_ab']:.0f} / {100 * p['reject_ba']:.0f} % |")
    out.append("")
    worst = sorted(summary["pairs"], key=lambda p: -max(p["conf_ab"], p["conf_ba"]))[:15]
    out.append("**The 15 most confused pairs**\n")
    out.append("| pair | D_cam | D_3d | joint deg | confusion A->B / B->A | rank error A->B / B->A |")
    out.append("|---|---|---|---|---|---|")
    for p in worst:
        out.append(f"| {p['a']} vs {p['b']} | {p['D_cam']:.2f} | {p['D_3d']:.2f} | {p['joint_deg']:.0f} | "
                   f"{100 * p['conf_ab']:.1f} / {100 * p['conf_ba']:.1f} % | {100 * p['rankerr_ab']:.1f} / {100 * p['rankerr_ba']:.1f} % |")
    out.append("")
    out.append("Rejection reasons over all performances: " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in summary["reject_reasons"].items()))
    out.append("Correct identification by visitor stature: " + ", ".join(f"{k} m {100 * v:.1f} %" for k, v in summary["correct_by_stature_band"].items())
               + f" (Spearman stature vs per-visitor correct share {summary['visitor_correct_vs_stature_spearman']:.3f}); confusion "
               + ", ".join(f"{k} m {100 * v:.2f} %" for k, v in summary["confusion_by_stature_band"].items()))
    return "\n".join(out)


class _Saved:
    """The parts of a :class:`Universe` the analysis needs, rebuilt from a saved run."""

    def __init__(self, keys: list[str], pairs: np.ndarray) -> None:
        self.keys = keys
        self.pairs = [tuple(int(v) for v in p) for p in pairs]


def reanalyse(camera: str, n_boot: int) -> None:
    out_dir = C.RESULTS_DIR / f"quiz_{camera}"
    d = np.load(out_dir / "outcomes.npz")
    keys = [str(k) for k in d["keys"]]
    u = _Saved(keys, d["pairs"])
    res = [{"outcome": d["outcome"][v], "rank_err": d["rank_err"][v], "margin": d["margin"][v], "reason": d["reason"][v],
            "stature": float(d["stature"][v])} for v in range(d["outcome"].shape[0])]
    meas = {"cam": d["D_cam"], "3d": d["D_3d"], "joint": d["D_joint"]}
    old = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    summary = analyse(u, meas, res, n_boot)
    for k in ("camera", "camera_model", "settings", "keys", "groups", "timing_s", "library_quiet_minutes_at_start",
              "library", "environment", "posekiosk_sha256", "provenance"):
        if k in old:
            summary[k] = old[k]
    summary["reanalysed"] = time.strftime("%Y-%m-%d %H:%M:%S") + " from outcomes.npz (analysis code only; no new simulation)"
    with open(out_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary["pairs"][0].keys()))
        wr.writeheader()
        wr.writerows(summary["pairs"])
    C.write_json(out_dir / "summary.json", summary)
    md = markdown(summary)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="reduced run (under 2 minutes)")
    ap.add_argument("--camera", default="kiosk", choices=sorted(CAMERAS))
    ap.add_argument("--visitors", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--analyse-only", action="store_true",
                    help="re-analyse the saved outcomes.npz of this camera (no simulation; provenance of the run kept)")
    args = ap.parse_args()
    if args.analyse_only:
        reanalyse(args.camera, args.boot)
        return
    s = Settings(camera=args.camera, dist_m=CAMERAS[args.camera][2])
    if args.quick:
        s.visitors = 6
    if args.visitors is not None:
        s.visitors = args.visitors
    tag = s.camera + ("_quick" if args.quick else "")
    out_dir = C.RESULTS_DIR / ("quiz_" + tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    quiet = C.library_quiet_minutes()
    t0 = time.time()
    start_snapshot = C.snapshot_sources()
    _init(s)
    u = _U
    assert u is not None
    meas = u.measures()
    print(f"E6 quiz [{tag}]: {len(u.keys)} keys, {len(u.pairs)} pairs, {s.visitors} visitors; measures in "
          f"{time.time() - t0:.0f} s; library quiet for {quiet:.1f} min", flush=True)
    res: list[dict] = []
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(args.workers, 2), initializer=_init, initargs=(s,)) as pool:
            for i, r in enumerate(pool.imap_unordered(run_visitor, range(s.visitors), chunksize=1)):
                res.append(r)
                if (i + 1) % max(1, s.visitors // 10) == 0:
                    print(f"  {i + 1}/{s.visitors} visitors, {time.time() - t0:.0f} s", flush=True)
    else:
        for v in range(s.visitors):
            res.append(run_visitor(v))
            if (v + 1) % max(1, s.visitors // 10) == 0:
                print(f"  {v + 1}/{s.visitors} visitors, {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r["v"])
    sim_s = time.time() - t0
    np.savez_compressed(out_dir / "outcomes.npz", outcome=np.stack([r["outcome"] for r in res]),
                        rank_err=np.stack([r["rank_err"] for r in res]), margin=np.stack([r["margin"] for r in res]),
                        reason=np.stack([r["reason"] for r in res]), stature=np.array([r["stature"] for r in res]),
                        childness=np.array([r["childness"] for r in res]), dist=np.array([r["dist"] for r in res]),
                        est_stature=np.array([r["est_stature"] for r in res]),
                        pairs=np.array(u.pairs), keys=np.array(u.keys), D_cam=meas["cam"], D_3d=meas["3d"],
                        D_joint=meas["joint"])
    summary = analyse(u, meas, res, 200 if args.quick else args.boot)
    summary["camera"] = s.camera
    summary["camera_model"] = u.cam.to_dict()
    summary["settings"] = asdict(s)
    summary["keys"] = u.keys
    summary["groups"] = u.groups
    summary["timing_s"] = {"simulation": round(sim_s, 1), "total": round(time.time() - t0, 1)}
    summary["library_quiet_minutes_at_start"] = round(quiet, 1)
    summary["library"] = C.library_record(u.lib_paths, u.ids) + C.library_record([C.QUIZ_BANK])
    summary["environment"] = C.environment()
    summary["posekiosk_sha256"] = C.posekiosk_files_used()
    summary["provenance"] = C.provenance(start_snapshot, t0)
    with open(out_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary["pairs"][0].keys()))
        wr.writeheader()
        wr.writerows(summary["pairs"])
    C.write_json(out_dir / "summary.json", summary)
    md = markdown(summary)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
