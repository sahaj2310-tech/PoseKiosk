"""Adversarial verification of E3 (2026-11-14): a stronger, Sword-faithful alternative to the minimum over the sign.

E3 compared the product's minimum over the depth sign with a *hard* sign decision taken from a learned relative depth
for every segment (``MatchParams(depth_cue_gain=1, depth_cue_min_tilt=0)``). Sword EP4383194A1 resolves the sign by a
cascade of heuristics: calibration relationship ([0027]), biomechanical constraints ([0031]), the exercise definition
([0034]) and size or shading cues ([0037]-[0038]). A faithful implementation decides from an image / depth cue only when
that cue is clear and otherwise falls back on the exercise definition, i.e. on the target's own sign - which E3 showed
is *identical* to the minimum. That gated cascade is, in product parameters,

    MatchParams(depth_cue_gain=1.0, depth_cue_min_tilt=g)   (hard flip only where |sin tilt| > g for cue and target)

and it is tested here with g = 0.25 (the product's own gate) and g = 0.5, on exactly the observations and learned depths
of E3 (the random streams of ``E3_ablations.run_part_a`` / ``run_part_b`` are replayed draw for draw; the stored scores
of the product and of the hard 6 cm variant are recomputed and checked against the CSV).

Run:  python research/bench/experiments/E3_verify_gated.py [--quick]
Output: research/results/experiments/E3/verification/gated_A.csv, gated_B.csv, gated_summary.json, gated.md
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402
import E3_ablations as E  # noqa: E402  (calls H.setup_process)

from posekiosk.core.rot import rot_y  # noqa: E402
from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.fk import pose_landmarks  # noqa: E402
from posekiosk.scoring.matcher import MatchParams, TargetSpec, match_grid  # noqa: E402
from posekiosk.scoring.runner import RunnerParams  # noqa: E402

GATED = {
    "G:cue6_g25": (MatchParams(depth_cue_gain=1.0, depth_cue_min_tilt=0.25), "A:cue6"),
    "G:cue10_g25": (MatchParams(depth_cue_gain=1.0, depth_cue_min_tilt=0.25), "A:cue10"),
    "G:cue6_g50": (MatchParams(depth_cue_gain=1.0, depth_cue_min_tilt=0.50), "A:cue6"),
    "G:cue10_g50": (MatchParams(depth_cue_gain=1.0, depth_cue_min_tilt=0.50), "A:cue10"),
}
LABELS = {
    "P": "product: minimum over the sign", "P+cue6": "product + soft cue 6 cm (shipped)",
    "A:cue6": "hard sign from cue 6 cm, every segment (E3 'a')", "A:cue10": "hard sign from cue 10 cm, every segment",
    "G:cue6_g25": "Sword-like cascade: cue 6 cm when |sin tilt|>0.25, else exercise sign",
    "G:cue10_g25": "Sword-like cascade: cue 10 cm when |sin tilt|>0.25, else exercise sign",
    "G:cue6_g50": "Sword-like cascade: cue 6 cm when |sin tilt|>0.50, else exercise sign",
    "G:cue10_g50": "Sword-like cascade: cue 10 cm when |sin tilt|>0.50, else exercise sign",
}


# ---------------------------------------------------------------------------------------------------------- part A
def replay_part_a(quick: bool) -> list[dict]:
    scale = BodyScale.default(1.75)
    root = np.array([0.0, 0.0, -2.5], dtype=np.float32)
    flexions = [0.0, 20.0, 40.0, 60.0, 80.0] if not quick else [0.0, 40.0, 80.0]
    headings = [0.0, 30.0, 60.0, 90.0] if not quick else [0.0, 60.0]
    noises = [0.0035, 0.007, 0.014] if not quick else [0.007]
    n_trials = 4 if quick else 60
    spec = TargetSpec.uniform(tol_deg=5.0, falloff_deg=10.0)
    ua = E.SEGMENT_INDEX["l_upper_arm"]
    rows = []
    for cam_name, (pitch, h) in (E.CAMERAS_A.items() if not quick else list(E.CAMERAS_A.items())[:2]):
        cam = H.kiosk_camera(pitch, h)
        for flex in flexions:
            q_t = E.arm_pose(flex)
            target_b, _ = pose_landmarks(q_t, scale)
            for hd in headings:
                psi = math.radians(hd)
                tilt = E.segment_tilt_deg(target_b, cam, root, psi, ua)
                q_twin = E.twin_pose(q_t, scale, cam, root, psi)
                for nz in noises:
                    noise = H.NoiseModel(sigma_rel=nz)
                    ss = np.random.SeedSequence([E.BASE_SEED, H.stable_hash(f"{cam_name}|{flex}|{hd}|{nz}")])
                    rng_o, rng_z = (np.random.default_rng(s) for s in ss.spawn(2))
                    for trial in range(n_trials):
                        for cls, qq in (("correct", q_t), ("twin", q_twin)):
                            qp = H.perturb_pose(qq, 3.0, rng_o)
                            obs, truth = H.observe(qp, scale, cam, root, psi, rng_o, noise)
                            # replay the depth draws of every E3 variant, in E3's order
                            z = {}
                            for vname, (_, dm, _) in E.VARIANTS.items():
                                if dm is None or dm == "target":
                                    continue
                                z[vname] = H.with_depth_cue(obs, truth, dm, rng_z)
                            rec = {"camera": cam_name, "flexion": flex, "heading": hd, "noise": nz, "trial": trial,
                                   "cls": cls, "tilt_ua": tilt}
                            todo = {"P": (MatchParams(), obs), "P+cue6": (MatchParams(), z["P+cue6"]),
                                    "A:cue6": (E.HARD, z["A:cue6"]), "A:cue10": (E.HARD, z["A:cue10"])}
                            for g, (mp, src) in GATED.items():
                                todo[g] = (mp, z[src])
                            for vname, (mp, o) in todo.items():
                                gm = match_grid(target_b, spec, o, cam, root, np.array([psi], np.float32), 1.75, mp)
                                rec[f"{vname}|score"] = float(gm.seg_score[0, 0, ua])
                            rows.append(rec)
    return rows


def analyse_a(rows: list[dict], stored: list[dict] | None, n_boot: int) -> dict:
    out: dict = {}
    if stored is not None:
        diffs = {}
        for v in ("P", "P+cue6", "A:cue6", "A:cue10"):
            diffs[v] = max(abs(float(a[f"{v}|score"]) - float(b[f"{v}|score"])) for a, b in zip(rows, stored))
        out["reproduction_max_abs_diff_vs_stored_csv"] = diffs
        out["reproduction_n"] = len(rows)
    tilt = E.tilt_values(r["tilt_ua"] for r in rows)
    cls = np.array([r["cls"] for r in rows])
    cam = np.array([r["camera"] for r in rows])
    strata = np.array([f"{r['camera']}|{r['flexion']}|{r['heading']}" for r in rows])
    variants = ["P", "P+cue6", "A:cue6", "A:cue10"] + list(GATED)
    sc = {v: np.array([float(r[f"{v}|score"]) for r in rows]) for v in variants}
    rng = np.random.default_rng([E.BASE_SEED, 77])
    tab = {}
    for v in variants:
        fp, tw = [], []
        for lo, hi in E.TILT_BINS:
            s = (tilt >= lo) & (tilt < hi)
            fp.append(float((sc[v][s & (cls == "correct")] < 0.5).mean()) if (s & (cls == "correct")).any() else math.nan)
            tw.append(float((sc[v][s & (cls == "twin")] >= 0.5).mean()) if (s & (cls == "twin")).any() else math.nan)
        tab[v] = {"false_penalty": fp, "twin_accepted": tw}
    out["by_tilt_bin"] = tab
    pd = {}
    for v in variants[1:]:
        for what, mask, below in (("false_penalty", (tilt >= 20.0) & (cls == "correct"), True),
                                  ("twin_accepted", (tilt >= 20.0) & (cls == "twin"), False),
                                  ("false_penalty_all_tilts", cls == "correct", True),
                                  ("twin_accepted_tilt>=30", (tilt >= 30.0) & (cls == "twin"), False)):
            a = sc[v][mask]
            b = sc["P"][mask]
            fa = (a < 0.5) if below else (a >= 0.5)
            fb = (b < 0.5) if below else (b >= 0.5)
            d = fa.astype(float) - fb.astype(float)
            m, lo, hi = H.strat_boot_mean(d, strata[mask], n_boot, rng)
            pd[f"{v} minus P | {what}"] = [m, lo, hi]
    out["paired_vs_product"] = pd
    # per camera, tilt >= 20
    percam = {}
    for c in sorted(set(cam.tolist())):
        percam[c] = {}
        for v in variants:
            s = (cam == c) & (tilt >= 20.0)
            percam[c][v] = {"false_penalty": float((sc[v][s & (cls == "correct")] < 0.5).mean()),
                            "twin_accepted": float((sc[v][s & (cls == "twin")] >= 0.5).mean())}
    out["per_camera_tilt>=20"] = percam
    return out


# ---------------------------------------------------------------------------------------------------------- part B
def replay_part_b(quick: bool, cache: H.CompileCache, legs: dict[str, H.Leg]) -> list[dict]:
    cam = H.kiosk_camera(20.0, 1.9)
    root = np.array([0.0, 0.0, -2.5], dtype=np.float32)
    for lg in legs.values():
        cache.compiled(cam, lg.exercise)
    dpsis = [-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0] if not quick else [-60.0, 0.0, 60.0]
    noises = [0.0035, 0.007, 0.014, 0.021] if not quick else [0.007, 0.021]
    n_seeds = 2 if quick else 6
    rows = []
    for key, leg in legs.items():
        comp = cache.compiled(cam, leg.exercise)
        one = H.one_leg(comp, leg)
        q0 = comp.poses[leg.start].pose.quat
        q1 = comp.poses[leg.goal].pose.quat
        for seed in range(n_seeds):
            ss = np.random.SeedSequence([E.BASE_SEED, H.stable_hash(key), seed])
            rng_b, rng_o, rng_z = (np.random.default_rng(s) for s in ss.spawn(3))
            scale = H.make_scale(1.75, "adult", 0.03, rng_b)
            scorers = {"P": H.PosekioskScorer(one, scale, cam, RunnerParams(match=MatchParams())),
                       "A:cue6": H.PosekioskScorer(one, scale, cam, RunnerParams(match=E.HARD)),
                       "G:cue6_g25": H.PosekioskScorer(one, scale, cam, RunnerParams(match=GATED["G:cue6_g25"][0])),
                       "G:cue6_g50": H.PosekioskScorer(one, scale, cam, RunnerParams(match=GATED["G:cue6_g50"][0]))}
            for dp in dpsis:
                psi = float(comp.facing) + math.radians(dp)
                for nz in noises:
                    noise = H.NoiseModel(sigma_rel=nz)
                    for cls, u in (("base", 0.0), ("half", 0.5), ("goal", 1.0)):
                        q = H.perturb_pose(H.partial_pose(q0, q1, u), 3.0, rng_o)
                        obs, truth = H.observe(q, scale, cam, root, psi, rng_o, noise)
                        z = {}
                        for v in E.RUNNER_VARIANTS:  # replay E3-B's depth draws in order
                            dm = E.VARIANTS[v][1]
                            if dm is None or dm == "target":
                                continue
                            z[v] = H.with_depth_cue(obs, truth, dm, rng_z)
                        rec = {"leg": key, "seed": seed, "dpsi": dp, "noise": nz, "cls": cls}
                        for v, sc in scorers.items():
                            o = obs if v == "P" else z["A:cue6"]
                            rec[f"{v}|score"] = float(sc.score(o, root).score)
                        rows.append(rec)
    return rows


def analyse_b(rows: list[dict], stored: list[dict] | None, n_boot: int) -> dict:
    out: dict = {}
    if stored is not None:
        out["reproduction_max_abs_diff_vs_stored_csv"] = {
            v: max(abs(float(a[f"{v}|score"]) - float(b[f"{v}|score"])) for a, b in zip(rows, stored)) for v in ("P", "A:cue6")}
    legs = np.array([r["leg"] for r in rows])
    cls = np.array([r["cls"] for r in rows])
    dpsi = np.array([float(r["dpsi"]) for r in rows])
    noise = np.array([float(r["noise"]) for r in rows])
    variants = ("P", "A:cue6", "G:cue6_g25", "G:cue6_g50")
    sc = {v: np.array([float(r[f"{v}|score"]) for r in rows]) for v in variants}
    nominal = (np.abs(dpsi) < 1e-6) & (np.abs(noise - 0.007) < 1e-9)
    rng = np.random.default_rng([E.BASE_SEED, 78])
    res = {}
    for v in variants:
        thr = float(np.quantile(sc[v][nominal & (cls == "half")], 0.95))
        rec = {"FR@0.70_nominal": float((sc[v][nominal & (cls == "goal")] < 0.70).mean()),
               "FR@0.70_all": float((sc[v][cls == "goal"] < 0.70).mean()),
               "threshold_matched": thr, "FR_matched_all": float((sc[v][cls == "goal"] <= thr).mean()),
               "FR_matched_nominal": float((sc[v][nominal & (cls == "goal")] <= thr).mean()),
               "AUC_goal_vs_half_all": float(np.mean([E.H.auc(sc[v][(cls == "goal") & (legs == lg)], sc[v][(cls == "half") & (legs == lg)])
                                                     for lg in sorted(set(legs.tolist()))])),
               "mean_goal": float(sc[v][cls == "goal"].mean())}
        res[v] = rec
    out["by_variant"] = res
    pd = {}
    for v in variants[1:]:
        for tag, mask in (("all", cls == "goal"), ("nominal", nominal & (cls == "goal"))):
            d = (sc[v][mask] < 0.70).astype(float) - (sc["P"][mask] < 0.70).astype(float)
            pd[f"{v} minus P | FR@0.70 {tag}"] = list(H.strat_boot_mean(d, legs[mask], n_boot, rng))
    out["paired_vs_product"] = pd
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    src = H.exp_dir("E3") / ("quick" if args.quick else "")
    out_dir = H.exp_dir("E3") / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_quick" if args.quick else ""
    n_boot = 200 if args.quick else 1000
    rec: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv, "priority": H.PRIORITY_STATUS}
    rows_a = replay_part_a(args.quick)
    rec["part_a_seconds"] = round(time.time() - t0, 1)
    stored_a = H.read_csv(src / "segment_level_A.csv") if (src / "segment_level_A.csv").exists() else None
    if stored_a is not None and len(stored_a) != len(rows_a):
        stored_a = None
    H.write_csv(out_dir / f"gated_A{tag}.csv", rows_a)
    res_a = analyse_a(rows_a, stored_a, n_boot)
    rec["part_a"] = res_a
    if not args.skip_b:
        t1 = time.time()
        files, _ = H.library_snapshot()
        exercises = H.load_library(files)
        cache = H.CompileCache(exercises)
        cam = H.kiosk_camera(20.0, 1.9)
        legs = {}
        for ex_id in sorted(exercises):
            for lg in H.forward_legs(cache.compiled(cam, ex_id)):
                legs[lg.key] = lg
        if args.quick:
            keep = ["neck_side_tilt:neutral>left", "standing_knee_hug:neutral>left", "forward_lunge_hold:neutral>left",
                    "clasp_push_forward:pull>push"]
            legs = {k: v for k, v in legs.items() if k in keep}
        rows_b = replay_part_b(args.quick, cache, legs)
        rec["part_b_seconds"] = round(time.time() - t1, 1)
        stored_b = H.read_csv(src / "runner_level_B.csv") if (src / "runner_level_B.csv").exists() else None
        if stored_b is not None and len(stored_b) != len(rows_b):
            stored_b = None
        H.write_csv(out_dir / f"gated_B{tag}.csv", rows_b)
        rec["part_b"] = analyse_b(rows_b, stored_b, n_boot)
    rec["posekiosk_files_sha256"] = H.posekiosk_files_used()
    rec["environment"] = H.environment()
    rec["seconds"] = round(time.time() - t0, 1)
    H.dump_json(out_dir / f"gated_summary{tag}.json", rec)
    # markdown
    L = ["# E3 verification: Sword-like gated sign cascade vs the minimum over the sign", ""]
    if "reproduction_max_abs_diff_vs_stored_csv" in res_a:
        L.append(f"Reproduction of the stored E3-A scores (max |diff| over {res_a['reproduction_n']} observations): "
                 + ", ".join(f"{k} {v:.2g}" for k, v in res_a["reproduction_max_abs_diff_vs_stored_csv"].items()))
        L.append("")
    bins = [f"{lo}-{min(hi, 90):g}" for lo, hi in E.TILT_BINS]
    for what in ("false_penalty", "twin_accepted"):
        L += [f"## E3-A {what.replace('_', ' ')} % by target tilt (deg)", "", "| variant | " + " | ".join(bins) + " |",
              "|---|" + "---|" * len(bins)]
        for v, t in res_a["by_tilt_bin"].items():
            L.append(f"| {LABELS[v]} | " + " | ".join(f"{100 * x:.1f}" for x in t[what]) + " |")
        L.append("")
    L += ["## E3-A paired differences against the product, points [95% CI]", ""]
    for k, (m, lo, hi) in res_a["paired_vs_product"].items():
        L.append(f"- {k}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    if "part_b" in rec:
        b = rec["part_b"]
        L += ["", "## E3-B (22 legs, product runner)", ""]
        if "reproduction_max_abs_diff_vs_stored_csv" in b:
            L.append("Reproduction of stored runner scores (max |diff|): " + ", ".join(
                f"{k} {v:.2g}" for k, v in b["reproduction_max_abs_diff_vs_stored_csv"].items()))
            L.append("")
        L += ["| variant | FR@0.70 nominal cell % | FR@0.70 all cells % | matched threshold | FR matched, all % | FR matched, nominal % | AUC goal vs half | mean goal score |",
              "|---|---|---|---|---|---|---|---|"]
        for v, r in b["by_variant"].items():
            L.append(f"| {LABELS[v]} | {100 * r['FR@0.70_nominal']:.1f} | {100 * r['FR@0.70_all']:.1f} | {r['threshold_matched']:.3f} | "
                     f"{100 * r['FR_matched_all']:.1f} | {100 * r['FR_matched_nominal']:.1f} | {r['AUC_goal_vs_half_all']:.3f} | {r['mean_goal']:.3f} |")
        L.append("")
        for k, (m, lo, hi) in b["paired_vs_product"].items():
            L.append(f"- {k}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    L += ["", f"run time {rec['seconds']:.0f} s"]
    (out_dir / f"gated{tag}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
