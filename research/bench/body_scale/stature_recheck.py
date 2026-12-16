"""Re-check of scoring v2's open item "stature over-estimate asymmetry" with body scale v2 merged.

Scoring v2 (fix 1) found the scoring asymmetric in the body-scale error: a runner told the visitor is 8 % larger than
they are fails the neck side tilt, 10 % smaller costs little, +-5 % holds (ARCHITECTURE 9.4 known limit (a)); the root
was put in the body-scale estimate. This script measures, on the integrated tree:

A. what scale the engine actually hands the runner: the product pipeline (floor locator + body estimator, called as
   ``posekiosk.engine.tracker`` calls them, with BlazePose's relative depth: pipeline ``v2z``) against the first version
   (``legacy``), for visitors who walk up and stand (``common.walkup_sequence``), seen with the product's framing and
   keypoint noise of 0.7 % of their image height. Reported: the relative error of the published stature and of every
   learnt length; the *uniform-equivalent* error (median length ratio - 1) is what the "+8 %" condition stands for.
B. the neck side tilt and the neck extension/flexion performed correctly (``tests/verify`` Follower, 12 fps, noise
   3 px) while the runner holds (i) the true scale, (ii) the scale from A for that visitor and estimator, (iii) the
   true scale uniformly enlarged by 8 %, (iv) by 5 %, (v) reduced by 10 % - the fixer's conditions.

    python research/bench/body_scale/stature_recheck.py [--seeds 2] [--out research/results/body_scale_v2/stature_recheck]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import common as K  # research/bench/body_scale/common.py (sets the BLAS threads, sys.path)
import numpy as np

ROOT = K.ROOT
sys.path.insert(0, str(ROOT / "research" / "library_check"))

from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.scoring.runner import ExerciseRunner  # noqa: E402
from posekiosk.scoring.synth import synth_observation  # noqa: E402
from tests.verify import harness as H  # noqa: E402

CAMS = {"totem": K.camera(20.0, 1.9), "level": K.camera(0.0, 1.2, hfov_deg=90.0)}
VERIFY_CAM = {"totem": "high", "level": "low"}
PEOPLE = (("adult", 1.45), ("adult", 1.60), ("adult", 1.75), ("adult", 1.90), ("child", 1.10), ("child", 1.25))
DISTANCES = (2.0, 2.6, 3.2)
EXERCISES = ("neck_side_tilt", "neck_extension_flexion")
FPS = 15.0


def scaled(scale: BodyScale, factor: float) -> BodyScale:
    s = scale.copy()
    s.stature_m = float(s.stature_m * factor)
    s.joint_scale = (s.joint_scale * factor).astype(np.float32)
    s.landmark_scale = (s.landmark_scale * factor).astype(np.float32)
    if s.landmark_offset is not None:
        s.landmark_offset = (s.landmark_offset * factor).astype(np.float32)
    return s


def estimate(kind: str, body: BodyScale, cam, distance: float, seed: int) -> BodyScale | None:
    """Walk up to ``distance`` and stand 8 s; the scale the pipeline publishes at the end (None: never valid)."""
    rng = np.random.default_rng([seed, 11])
    nrng = np.random.default_rng([seed, 12])
    zrng = np.random.default_rng([seed, 13])
    frames = K.walkup_sequence(rng, fps=FPS, stop_distance=distance, stand_s=8.0)
    pipe = K.Pipeline(kind)
    noise = K.Noise(sigma_rel=0.007)
    for i, fr in enumerate(frames):
        lm_w = synth_landmarks(fr.quat, body, fr.root, fr.heading)
        obs = K.frame(K.observe(lm_w, cam, body.stature_m, nrng, noise, None, fr.t, i, zrng), cam)
        pipe.step(obs, cam, fr.t)
    return pipe.body.scale.copy() if pipe.last is not None else None


def synth_landmarks(quat, body, root, heading):
    from posekiosk.scoring.synth import world_landmarks

    return world_landmarks(quat, body, root, heading)


def length_errors(est: BodyScale, true: BodyScale) -> dict[str, float]:
    a = K.segment_lengths(est)
    b = K.segment_lengths(true)
    out = {name: float(x / y - 1.0) for name, x, y in zip(K.SEGMENTS, a, b)}
    out["stature"] = float(est.stature_m / true.stature_m - 1.0)
    out["uniform"] = float(np.median(a / b) - 1.0)
    return out


def perform(ex_id: str, cam_name: str, true: BodyScale, runner_scale: BodyScale, distance: float, seed: int) -> dict:
    ex = H.compiled(ex_id, VERIFY_CAM[cam_name], repetitions=1)
    cam = H.CAMERAS[VERIFY_CAM[cam_name]]
    root = np.array([0.0, 0.0, -distance], dtype=np.float32)
    runner = ExerciseRunner(ex, runner_scale, cam, H.quick(0.3))
    visitor = H.Follower(ex)
    turner = H.Turner(ex)
    setup = H.Setup(camera=VERIFY_CAM[cam_name], distance_m=distance, fps=12.0)
    degrade = H.Degrader(setup, seed)
    rng = np.random.default_rng(seed)
    state = None
    blind = n = 0
    for i in range(int((3.0 * sum(float(lp.seconds) for lp in ex.cycle) + 30.0) * setup.fps) + 1):
        t = i / setup.fps
        q = visitor.quat(t, state)
        psi = turner(t, state)
        obs = synth_observation(q, true, cam, root, psi, noise_px=setup.noise_px, sigma_px=setup.sigma_px, rng=rng,
                                frame_id=i, t_capture_ns=int(t * 1e9))
        state = runner.update(degrade.apply(obs), root, t)
        n += 1
        blind += not state.can_see
        if state.done:
            break
    s = runner.summary()
    return {"score": round(float(s.score), 4), "passed": bool(s.passed), "reps": int(s.reps_counted),
            "blind": round(blind / max(n, 1), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "research" / "results" / "body_scale_v2" / "stature_recheck")
    args = ap.parse_args()
    K.set_low_priority()
    t0 = time.time()
    rows = []
    for cam_name, cam in CAMS.items():
        for profile, stature in PEOPLE:
            for distance in DISTANCES:
                for seed in range(args.seeds):
                    body = K.make_body(stature, profile, np.random.default_rng([seed, 1000 + int(stature * 100)]))
                    row = {"camera": cam_name, "profile": profile, "stature": stature, "distance": distance,
                           "seed": seed, "true_stature": round(body.stature_m, 4)}
                    scales = {"true": body, "+8%": scaled(body, 1.08), "+5%": scaled(body, 1.05),
                              "-10%": scaled(body, 0.90)}
                    for kind in ("legacy", "v2z"):
                        est = estimate(kind, body, cam, distance, seed)
                        if est is None:
                            row[f"{kind}_err"] = None
                            continue
                        row[f"{kind}_err"] = {k: round(v, 4) for k, v in length_errors(est, body).items()}
                        scales[kind] = est
                    for ex_id in EXERCISES:
                        for label, sc in scales.items():
                            row[f"{ex_id}|{label}"] = perform(ex_id, cam_name, body, sc, distance, seed)
                    rows.append(row)
                    v2 = row.get("v2z_err") or {}
                    v1 = row.get("legacy_err") or {}
                    print(f"{cam_name:5s} {profile:5s} {stature:.2f} at {distance} s{seed}: uniform v1 "
                          f"{100 * v1.get('uniform', float('nan')):+5.1f} % v2 {100 * v2.get('uniform', float('nan')):+5.1f} %"
                          f" | tilt true {row['neck_side_tilt|true']['score']:.3f} v1 "
                          f"{row.get('neck_side_tilt|legacy', {}).get('score', float('nan')):.3f} v2 "
                          f"{row.get('neck_side_tilt|v2z', {}).get('score', float('nan')):.3f} +8% "
                          f"{row['neck_side_tilt|+8%']['score']:.3f}", flush=True)
    summary = summarise(rows)
    summary["seconds"] = round(time.time() - t0, 1)
    summary["provenance"] = K.provenance()
    args.out.mkdir(parents=True, exist_ok=True)
    K.dump_json(args.out / "rows.json", rows)
    K.dump_json(args.out / "summary.json", summary)
    (args.out / "tables.md").write_text(tables(summary), encoding="utf-8")
    print(tables(summary))


def summarise(rows: list[dict]) -> dict:
    out: dict = {"n_visitors": len(rows), "estimators": {}, "exercises": {}}
    for kind in ("legacy", "v2z"):
        errs = [r[f"{kind}_err"] for r in rows if r.get(f"{kind}_err")]
        u = np.array([e["uniform"] for e in errs])
        st = np.array([e["stature"] for e in errs])
        per = {k: float(np.median(np.abs([e[k] for e in errs]))) for k in K.SEGMENTS}
        out["estimators"][kind] = {
            "n": len(errs),
            "uniform_median_pct": round(100 * float(np.median(u)), 2),
            "uniform_p5_p95_pct": [round(100 * float(np.percentile(u, 5)), 2), round(100 * float(np.percentile(u, 95)), 2)],
            "uniform_over_5_pct_share": round(float(np.mean(u > 0.05)), 3),
            "uniform_over_8_pct_share": round(float(np.mean(u > 0.08)), 3),
            "uniform_under_10_pct_share": round(float(np.mean(u < -0.10)), 3),
            "stature_median_pct": round(100 * float(np.median(st)), 2),
            "stature_p5_p95_pct": [round(100 * float(np.percentile(st, 5)), 2),
                                   round(100 * float(np.percentile(st, 95)), 2)],
            "median_abs_length_error_pct": {k: round(100 * v, 2) for k, v in per.items()},
        }
    for ex_id in EXERCISES:
        out["exercises"][ex_id] = {}
        for label in ("true", "legacy", "v2z", "+5%", "+8%", "-10%"):
            res = [r[f"{ex_id}|{label}"] for r in rows if f"{ex_id}|{label}" in r]
            if not res:
                continue
            sc = np.array([x["score"] for x in res])
            out["exercises"][ex_id][label] = {
                "n": len(res), "pass_rate": round(float(np.mean([x["passed"] for x in res])), 3),
                "score_mean": round(float(sc.mean()), 4), "score_min": round(float(sc.min()), 4),
                "blind_mean": round(float(np.mean([x["blind"] for x in res])), 3)}
    return out


def tables(s: dict) -> str:
    lines = ["# Stature over-estimate re-check (scoring v2 x body scale v2)", "",
             f"{s['n_visitors']} visitors (6 people x 3 distances x 2 cameras x seeds), walk-up then 8 s standing, "
             "product framing, keypoint noise 0.7 % of image height.", "",
             "## A. Scale handed to the runner (relative error)", "",
             "| estimator | uniform-equivalent median | p5 / p95 | > +5 % | > +8 % | < -10 % | stature median | stature p5 / p95 |",
             "|---|---|---|---|---|---|---|---|"]
    for kind, e in s["estimators"].items():
        lines.append(f"| {'first version' if kind == 'legacy' else 'v2 (product, with relative depth)'} | "
                     f"{e['uniform_median_pct']:+.1f} % | {e['uniform_p5_p95_pct'][0]:+.1f} / {e['uniform_p5_p95_pct'][1]:+.1f} % | "
                     f"{100 * e['uniform_over_5_pct_share']:.0f} % | {100 * e['uniform_over_8_pct_share']:.0f} % | "
                     f"{100 * e['uniform_under_10_pct_share']:.0f} % | {e['stature_median_pct']:+.1f} % | "
                     f"{e['stature_p5_p95_pct'][0]:+.1f} / {e['stature_p5_p95_pct'][1]:+.1f} % |")
    lines += ["", "## B. Correct performances, runner scale by condition", "",
              "| exercise | runner scale | pass rate | mean score | lowest score | blind share |", "|---|---|---|---|---|---|"]
    names = {"true": "true scale", "legacy": "first version's estimate", "v2z": "v2 estimate", "+5%": "true +5 %",
             "+8%": "true +8 %", "-10%": "true -10 %"}
    for ex_id, conds in s["exercises"].items():
        for label, v in conds.items():
            lines.append(f"| {ex_id} | {names[label]} | {100 * v['pass_rate']:.0f} % ({v['n']}) | {v['score_mean']:.3f} | "
                         f"{v['score_min']:.3f} | {v['blind_mean']:.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
