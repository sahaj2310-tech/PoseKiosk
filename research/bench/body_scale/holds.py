"""Exercise holds after learning: the published body scale during and after every authored hold.

The trust expiry (posekiosk/engine/body.py, "No lock-in") gives up an estimate that the readings keep contradicting; it
must never give up a learnt estimate for a held exercise pose. Every held keyframe of every library exercise (compiled
for the nominal camera, facing the screen): walk-up from 4.5 m, 15 s of natural standing, 2 s into the key pose, hold
for the authored time + ``--extra`` s (sway 1.5 deg), 2 s back, 12 s of standing. Adult 1.75 m at 2.5 m (camera 20 deg)
and child 1.25 m at 2.0 m (28 deg), E2 proportions; 0.7 %-of-height noise; 2 visitors each. Pipelines ``legacy``
(first version) and ``v2z`` (the product input with BlazePose's relative depth).

Reported per case: versions published from entering the pose to the end of the transition back, the largest error of
the nine published lengths before entering, during, and at the end. Run:
``python research/bench/body_scale/holds.py [--extra 5] [--workers 2]``. Writes research/results/body_scale_v2/holds/.
"""
from __future__ import annotations

import common as C  # noqa: I001 - sets thread limits and sys.path first

import argparse
import math
import multiprocessing as mp
import time

import numpy as np

from posekiosk.scoring.synth import world_landmarks

NINE = [C.SEGMENTS.index(s) for s in ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "trunk", "shoulder_line",
                                      "pelvis_line", "neck", "ear_line")]
FPS = 30.0


def key_poses() -> list[tuple[str, str, float, np.ndarray]]:
    from posekiosk.posekit.compiler import compile_report, nominal_camera
    from posekiosk.posekit.io import load_exercise

    cam = nominal_camera()
    out = []
    for path in sorted((C.ROOT / "library").glob("*.exercise.json")):
        ex = load_exercise(path)
        comp = compile_report(ex, cam).compiled
        held: dict[str, float] = {}
        for item in ex.timeline:
            if item.kind == "hold":
                held[item.keys[0]] = max(held.get(item.keys[0], 0.0), float(item.seconds))
        for key, sec in held.items():
            out.append((path.name.split(".")[0], key, sec, np.asarray(comp.poses[key].pose.quat, np.float32)))
    return out


def _stand(scale, t0, dur, root, rng, base=None, sway_deg=2.0):
    from posekiosk.core.types import Pose

    n = int(round(dur * FPS))
    dt = 1.0 / FPS
    idx = np.flatnonzero(C._ARTIC)
    sw = [C._smooth_noise(rng, n, dt, 1.5, math.radians(sway_deg)) for _ in range(idx.size * 3)]
    hw = C._smooth_noise(rng, n, dt, 2.0, math.radians(2.0))
    base = Pose.rest().quat if base is None else base
    for k in range(n):
        q = np.asarray(base, np.float32).copy()
        for m, j in enumerate(idx):
            for a, axis in enumerate((C._X, C._Y, C._Z)):
                q[j] = C.qnormalize(C.qmul(q[j], C.q_from_axis_angle(axis, np.float32(sw[3 * m + a][k]))))
        yield t0 + k * dt, q, float(hw[k])


def run_case(task: tuple) -> tuple:
    name, key, sec, quat, profile, seed, extra = task
    C.set_low_priority()
    from posekiosk.core.types import Pose
    from posekiosk.kinematics.poseops import interpolate

    stature, dist, pitch = (1.75, 2.5, 20.0) if profile == "adult" else (1.25, 2.0, 28.0)
    rng = np.random.default_rng([77, seed, len(name), len(key), int(stature * 100)])
    scale = C.make_body(stature, profile, rng)
    cam = C.camera(pitch)
    root = np.array([0.1, 0.0, -dist], np.float32)
    frames = [(f.t, f.quat, f.root, f.heading) for f in C.walkup_sequence(rng, fps=FPS, stop_distance=dist, lateral=0.1,
                                                                        stand_s=0.0) if f.phase == "walk"]
    t = frames[-1][0] + 1 / FPS
    frames += [(tt, q, root, h) for tt, q, h in _stand(scale, t, 15.0, root, rng)]
    rest = Pose.rest().quat
    t_in = frames[-1][0] + 1 / FPS
    frames += [(t_in + k / FPS, interpolate(rest, quat, (k + 1) / (2 * FPS)), root, 0.0) for k in range(int(2 * FPS))]
    t_h = frames[-1][0] + 1 / FPS
    frames += [(tt, q, root, h) for tt, q, h in _stand(scale, t_h, sec + extra, root, rng, base=quat, sway_deg=1.5)]
    t_out = frames[-1][0] + 1 / FPS
    frames += [(t_out + k / FPS, interpolate(quat, rest, (k + 1) / (2 * FPS)), root, 0.0) for k in range(int(2 * FPS))]
    t_end = frames[-1][0] + 1 / FPS
    frames += [(tt, q, root, h) for tt, q, h in _stand(scale, t_end, 12.0, root, rng)]
    obs_rng = np.random.default_rng([20261116, seed])
    zrng = np.random.default_rng([20261116, 99, seed])
    pipes = {k: C.Pipeline(k) for k in ("legacy", "v2z")}
    true = C.segment_lengths(scale)[NINE]
    rec = {k: {"t": [], "err": [], "ver": []} for k in pipes}
    for i, (tt, q, rt, h) in enumerate(frames):
        obs = C.observe(world_landmarks(q, scale, rt, h), cam, stature, obs_rng, C.Noise(sigma_rel=0.007), None, tt, i,
                        zrng=zrng)
        for k, p in pipes.items():
            p.step(obs, cam, tt)
            if i % 3 == 0 or i == len(frames) - 1:
                rec[k]["t"].append(tt)
                rec[k]["err"].append(float(np.abs(C.segment_lengths(p.body.scale)[NINE] / true - 1.0).max()))
                rec[k]["ver"].append(p.body.version)
    out = {}
    for k, r in rec.items():
        tt, err, ver = np.array(r["t"]), np.array(r["err"]), np.array(r["ver"])
        i0 = max(int(np.searchsorted(tt, t_in)) - 1, 0)
        during = (tt >= t_in) & (tt < t_end)
        out[k] = {"versions": int(ver[during][-1] - ver[i0]), "before": float(err[i0]), "during": float(err[during].max()),
                  "end": float(err[-1])}
    return (name, key, sec, profile, seed), out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extra", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    C.set_low_priority()
    out_dir = C.RESULTS / "holds"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(n, k, s, q, prof, seed, args.extra) for (n, k, s, q) in key_poses() for prof in ("adult", "child")
             for seed in range(2)]
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(max(1, min(args.workers, 3))) as pool:
        for case, out in pool.imap_unordered(run_case, tasks):
            rows.append((case, out))
    rows.sort(key=lambda r: r[0])
    L = ["# Exercise holds after learning (generated)", "",
         f"{len(rows)} cases: every authored hold (+{args.extra:g} s), adult and child, 2 visitors each. Largest error of "
         "the nine published lengths (%) before entering the pose, during it (until 2 s after leaving it) and at the "
         "end (12 s later); versions published during the pose.", "",
         "| exercise | key | hold s | visitor | first version: versions, before, during, end | v2: versions, before, "
         "during, end |", "|---|---|---|---|---|---|"]
    summary: dict = {"cases": []}
    for case, out in rows:
        cells = [f"{out[k]['versions']}, {100 * out[k]['before']:.1f}, {100 * out[k]['during']:.1f}, "
                 f"{100 * out[k]['end']:.1f}" for k in ("legacy", "v2z")]
        L.append(f"| {case[0]} | {case[1]} | {case[2]:g} | {case[3]} {case[4]} | " + " | ".join(cells) + " |")
        summary["cases"].append({"case": list(case), **out})
    L += ["", "| estimator | versions during a hold: mean, max | largest error during: median, p90, max | at the end: "
          "median, p90, max |", "|---|---|---|---|"]
    for k, label in (("legacy", "first version"), ("v2z", "v2")):
        v = np.array([o[k]["versions"] for _, o in rows], float)
        d = np.array([o[k]["during"] for _, o in rows])
        e = np.array([o[k]["end"] for _, o in rows])
        summary[k] = {"versions_mean": float(v.mean()), "versions_max": float(v.max()),
                      "during": [float(np.median(d)), float(np.percentile(d, 90)), float(d.max())],
                      "end": [float(np.median(e)), float(np.percentile(e, 90)), float(e.max())]}
        L.append(f"| {label} | {v.mean():.2f}, {v.max():.0f} | {100 * np.median(d):.1f}, {100 * np.percentile(d, 90):.1f}, "
                 f"{100 * d.max():.1f} | {100 * np.median(e):.1f}, {100 * np.percentile(e, 90):.1f}, {100 * e.max():.1f} |")
    summary["meta"] = {"seconds": round(time.time() - t0, 1), "args": vars(args), "provenance": C.provenance()}
    C.dump_json(out_dir / "summary.json", summary)
    md = "\n".join(L)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
