"""Walk-up convergence, version churn and per-call cost of the body-scale estimators (first version vs v2).

1. **Convergence.** Synthetic visitors (E2 adult or child proportions, stature U(1.10, 1.95), 3 % jitter) walk up to
   the kiosk from 4.5 m to a stop distance U(2.0, 3.0) m at U(0.8, 1.2) m/s, lateral U(-0.4, 0.4) m, then stand and
   move naturally for 8 s (sway, the join gesture, a head turn, an arm lifted, a small body turn; see
   ``common.walkup_sequence``), observed at 15 fps by one of E6's four kiosk mountings (1.8 m / 15 deg, 1.9 / 20,
   2.0 / 24, 2.2 / 28; 1920 x 1080, 75 deg). Keypoint noise sigma = 0.7 % of the person's image height (the product's
   nominal), all frame-to-frame jitter (``--static`` puts half of the variance into a per-visitor static error, as E2's
   enrolment does). Reported: the time from the first frame (and from the moment the visitor stops) until the
   published lengths are within 3 % of the true ones *and stay there* to the end, for the four limbs, for limbs +
   girdles + trunk, and for all nine channels; visitors that never get there count as not converged.
2. **Churn.** A visitor stands for 60 s at 30 fps (the camera rate) with sway, small heading wander and occasional
   head turns and gestures. Reported: BodyScale versions published in the first 5 s and per minute after that.
3. **Cost.** Wall time of ``observe()`` per call (all frames of experiment 2, single process).

Run: ``python research/bench/body_scale/walkup.py [--visitors 80] [--static] [--workers 2]``.
Writes research/results/body_scale_v2/walkup/{convergence.csv, churn.csv, summary.json, tables.md}.
"""
from __future__ import annotations

import common as C  # noqa: I001

import argparse
import csv
import math
import multiprocessing as mp
import time

import numpy as np

from posekiosk.scoring.synth import world_landmarks

MOUNTINGS = ((1.8, 15.0), (1.9, 20.0), (2.0, 24.0), (2.2, 28.0))
GROUPS = {
    "limbs": ("l_upper_arm", "l_forearm", "l_thigh", "l_shin"),
    "limbs+girdles+trunk": ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "trunk", "shoulder_line", "pelvis_line"),
    "all nine": ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "trunk", "shoulder_line", "pelvis_line", "neck",
                 "ear_line"),
}
TOL = 0.03


def converge_time(times: np.ndarray, ratios: np.ndarray) -> float:
    """First time after which every ratio stays within 1 +- TOL (NaN if the last frame is outside)."""
    ok = np.all(np.abs(ratios - 1.0) <= TOL, axis=1)
    if not ok[-1]:
        return math.nan
    bad = np.flatnonzero(~ok)
    return float(times[0] if bad.size == 0 else times[bad[-1] + 1])


def run_visitor(task: tuple) -> list[dict]:
    idx, static, sway = task
    C.set_low_priority()
    rng = np.random.default_rng([20261115, 77, idx])
    zrng = np.random.default_rng([20261115, 79, idx])  # relative depth for the v2z pipeline (its own stream)
    profile = "child" if rng.random() < 0.5 else "adult"
    stature = float(rng.uniform(1.10, 1.95))
    scale = C.make_body(stature, profile, rng)
    true_len = C.segment_lengths(scale)
    cam_h, pitch = MOUNTINGS[idx % len(MOUNTINGS)]
    cam = C.camera(pitch, cam_h)
    stop = float(rng.uniform(2.0, 3.0))
    lateral = float(rng.uniform(-0.4, 0.4))
    speed = float(rng.uniform(0.8, 1.2))
    noise = C.Noise(sigma_rel=0.007, static_share=0.5 if static else 0.0)
    frames = C.walkup_sequence(rng, fps=15.0, stop_distance=stop, lateral=lateral, speed=speed, sway_deg=sway)
    st = C.static_noise(rng, noise, cam, stature, stop)
    pipes = {k: C.Pipeline(k) for k in C.ESTIMATORS}
    rec = {k: [] for k in pipes}
    t_stop = next(f.t for f in frames if f.phase == "stand")
    for i, fr in enumerate(frames):
        lm = world_landmarks(fr.quat, scale, fr.root, fr.heading)
        obs = C.observe(lm, cam, stature, rng, noise, st, fr.t, i, zrng=zrng)
        for k, p in pipes.items():
            p.step(obs, cam, fr.t)
            rec[k].append(C.segment_lengths(p.body.scale) / true_len)
    times = np.array([f.t for f in frames])
    rows = []
    for k, p in pipes.items():
        r = np.array(rec[k])
        row = {"visitor": idx, "estimator": k, "profile": profile, "stature": round(stature, 3), "cam_h": cam_h,
               "pitch": pitch, "stop_m": round(stop, 3), "lateral": round(lateral, 3), "speed": round(speed, 3),
               "t_stop": round(t_stop, 3), "versions": p.body.version, "duration": round(float(times[-1]), 3)}
        for g, segs in GROUPS.items():
            cols = [C.SEGMENTS.index(s) for s in segs]
            tc = converge_time(times, r[:, cols])
            row[f"t_{g}"] = tc
            row[f"t_after_stop_{g}"] = tc - t_stop if tc == tc else math.nan
        for s, v in zip(C.SEGMENTS, r[-1]):
            row[f"final_{s}"] = float(v)
        rows.append(row)
    return rows


def run_churn(task: tuple) -> list[dict]:
    idx, = task
    C.set_low_priority()
    rng = np.random.default_rng([20261115, 78, idx])
    zrng = np.random.default_rng([20261115, 80, idx])
    profile = "child" if rng.random() < 0.5 else "adult"
    stature = float(rng.uniform(1.10, 1.95))
    scale = C.make_body(stature, profile, rng)
    cam_h, pitch = MOUNTINGS[idx % len(MOUNTINGS)]
    cam = C.camera(pitch, cam_h)
    stop = float(rng.uniform(2.0, 3.0))
    lateral = float(rng.uniform(-0.4, 0.4))
    noise = C.Noise(sigma_rel=0.007, static_share=0.5)
    st = C.static_noise(rng, noise, cam, stature, stop)
    # 60 s of standing: the stand part of the walk-up generator (no walk), repeated with fresh gestures every 8 s
    frames = []
    t0 = 0.0
    while t0 < 60.0:
        part = C.walkup_sequence(rng, fps=30.0, stop_distance=stop, lateral=lateral, start_distance=stop,
                                 stand_s=8.0, join=(t0 == 0.0))
        for f in part:
            f.t += t0
        frames += part
        t0 += 8.0
    frames = [f for f in frames if f.t < 60.0]
    pipes = {k: C.Pipeline(k) for k in C.ESTIMATORS}
    ver_at_5: dict[str, int] = {}
    ver_at_20: dict[str, int] = {}
    for i, fr in enumerate(frames):
        lm = world_landmarks(fr.quat, scale, fr.root, fr.heading)
        obs = C.observe(lm, cam, stature, rng, noise, st, fr.t, i, zrng=zrng)
        for k, p in pipes.items():
            p.step(obs, cam, fr.t)
            if k not in ver_at_5 and fr.t >= 5.0:
                ver_at_5[k] = p.body.version
            if k not in ver_at_20 and fr.t >= 20.0:
                ver_at_20[k] = p.body.version
    rows = []
    for k, p in pipes.items():
        rows.append({"visitor": idx, "estimator": k, "profile": profile, "stature": round(stature, 3),
                     "versions_0_5s": ver_at_5[k], "versions_5_60s": p.body.version - ver_at_5[k],
                     "versions_per_min_after_5s": (p.body.version - ver_at_5[k]) * 60.0 / 55.0,
                     "versions_per_min_after_20s": (p.body.version - ver_at_20[k]) * 60.0 / 40.0,
                     "us_per_call_mean": 1e6 * p.seconds / max(p.calls, 1), "calls": p.calls})
    return rows


def timing(n_rounds: int = 40, fps: float = 30.0) -> dict:
    """Single-process wall time of observe() on a standing visitor at ``fps``, called as the tracker calls it (root_w,
    t_s), with and without BlazePose's relative depth; estimators interleaved in 20-call batches.

    Reported per estimator: the mean over all calls of the stream (at 30 fps v2 skips every second frame: a frame closer
    than ``min_interval_s`` to the last one used adds almost no independent evidence; at 15 fps every call is a full
    update), the median and 95th percentile of the calls that did the full update, and the 5th percentiles of the
    20-call batch means of all calls and of the full updates (estimates of the cost on an unloaded machine: this PC is
    shared with other jobs)."""
    from posekiosk.core.types import Pose
    from posekiosk.geometry.floor import PersonLocator

    import legacy_body_v1
    from posekiosk.engine.body import BodyEstimator

    rng = np.random.default_rng(5)
    scale = C.make_body(1.6, "adult", rng)
    cam = C.camera(20.0)
    root = np.array([0.2, 0.0, -2.5], np.float32)
    obs_list = []
    for i in range(400):
        q = C.perturb(Pose.rest().quat, 2.0, rng)
        obs_list.append(C.observe(world_landmarks(q, scale, root, 0.0), cam, 1.6, rng, C.Noise(sigma_rel=0.007),
                                  None, i / fps, i, zrng=rng))
    z_all = [o.z_rel for o in obs_list]
    loc = PersonLocator()
    locs = [loc.update(o, cam, scale, i / fps) for i, o in enumerate(obs_list)]
    cases = {"legacy": (legacy_body_v1.BodyEstimator(), False), "v2": (BodyEstimator(), False),
             "v2 with z_rel": (BodyEstimator(), True)}
    full: dict[str, list[float]] = {k: [] for k in cases}
    every: dict[str, list[float]] = {k: [] for k in cases}
    batch_means: dict[str, list[float]] = {k: [] for k in cases}
    stream_means: dict[str, list[float]] = {k: [] for k in cases}
    for rnd in range(n_rounds):
        for b in range(0, len(obs_list), 20):
            for label, (est, with_z) in cases.items():
                part = []
                for i in range(b, b + 20):
                    o, lo = obs_list[i], locs[i]
                    o.z_rel = z_all[i] if with_z else None
                    t = rnd * 40.0 + i / fps
                    t0 = time.perf_counter_ns()
                    est.observe(o, cam, lo.depth_m, lo.stature_m, root_w=lo.root_w, t_s=t)
                    us = (time.perf_counter_ns() - t0) / 1000.0
                    every[label].append(us)
                    if getattr(est, "_t_prev", t) == t:  # did the full update
                        full[label].append(us)
                        part.append(us)
                if part:
                    batch_means[label].append(float(np.mean(part)))
                stream_means[label].append(float(np.mean(every[label][-20:])))
    out = {}
    for label in cases:
        f, e = np.array(full[label]), np.array(every[label])
        out[label] = {"mean_us_per_call_30fps": float(e.mean()), "median_us": float(np.median(f)),
                      "p95_us": float(np.percentile(f, 95)), "p99_us": float(np.percentile(f, 99)),
                      "unloaded_estimate_us": float(np.percentile(batch_means[label], 5)),
                      "unloaded_estimate_per_call_30fps_us": float(np.percentile(stream_means[label], 5)),
                      "share_of_calls_with_full_update": float(f.size / e.size), "calls": int(e.size)}
    return out


def fmt(v: float, d: int = 2) -> str:
    return "-" if v != v else f"{v:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--visitors", type=int, default=80)
    ap.add_argument("--churn-visitors", type=int, default=24)
    ap.add_argument("--static", action="store_true", help="half of the keypoint-noise variance static per visitor")
    ap.add_argument("--sway", type=float, default=2.0, help="postural sway per joint and axis (deg) while standing")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    C.set_low_priority()
    out_dir = C.RESULTS / ("walkup" + (("_" + args.tag) if args.tag else "") + ("_static" if args.static else "")
                           + (f"_sway{args.sway:g}" if args.sway != 2.0 else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    conv: list[dict] = []
    churn: list[dict] = []
    with mp.get_context("spawn").Pool(min(args.workers, 2)) as pool:
        for rr in pool.imap_unordered(run_visitor, [(i, args.static, args.sway) for i in range(args.visitors)]):
            conv.extend(rr)
        if args.churn_visitors > 0:
            for rr in pool.imap_unordered(run_churn, [(i,) for i in range(args.churn_visitors)]):
                churn.extend(rr)
    tim = {f"{k} @ {fps:g} fps": v for fps in (30.0, 15.0) for k, v in timing(fps=fps).items()}
    for name, rows in (("convergence.csv", conv), ("churn.csv", churn)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    summary: dict = {"convergence": {}, "churn": {}, "timing": tim}
    lines = ["# Walk-up convergence, version churn and cost (generated)", "",
             f"{args.visitors} walk-up visitors at 15 fps (noise 0.7 % of image height, "
             f"{'half static' if args.static else 'all jitter'}; postural sway {args.sway:g} deg per joint and axis); "
             f"tolerance {100 * TOL:.0f} %. Times in seconds; "
             "median [90th percentile] over visitors, not-converged visitors count as infinite.", "",
             "| estimator | group | converged % | time from first frame | time after stopping | final |error| median % |",
             "|---|---|---|---|---|---|"]
    for est in C.ESTIMATORS:
        er = [r for r in conv if r["estimator"] == est]
        summary["convergence"][est] = {}
        for g, segs in GROUPS.items():
            t = np.array([r[f"t_{g}"] for r in er], dtype=float)
            ta = np.array([r[f"t_after_stop_{g}"] for r in er], dtype=float)
            conv_share = float(np.mean(np.isfinite(t)))
            tt = np.where(np.isfinite(t), t, np.inf)
            tta = np.where(np.isfinite(ta), ta, np.inf)
            fin = np.array([[abs(r[f"final_{s}"] - 1.0) for s in segs] for r in er]).max(axis=1)
            d = {"converged": conv_share, "t_median": float(np.median(tt)), "t_p90": float(np.percentile(tt, 90)),
                 "t_after_stop_median": float(np.median(tta)), "t_after_stop_p90": float(np.percentile(tta, 90)),
                 "final_max_abs_err_median": float(np.median(fin))}
            summary["convergence"][est][g] = d
            lines.append(f"| {est} | {g} | {100 * conv_share:.0f} | {fmt(d['t_median'])} [{fmt(d['t_p90'])}] | "
                         f"{fmt(d['t_after_stop_median'])} [{fmt(d['t_after_stop_p90'])}] | "
                         f"{100 * d['final_max_abs_err_median']:.1f} |")
    lines += ["", f"Version churn: {args.churn_visitors} standing visitors, 60 s at 30 fps (noise 0.7 % of height, half "
              "static).", "", "| estimator | versions in 0-5 s (mean, max) | versions per minute 5-60 s (mean, max) | "
              "versions per minute 20-60 s (mean, max) |", "|---|---|---|---|"]
    for est in C.ESTIMATORS if churn else ():
        er = [r for r in churn if r["estimator"] == est]
        a = np.array([r["versions_0_5s"] for r in er], float)
        b = np.array([r["versions_per_min_after_5s"] for r in er], float)
        c = np.array([r["versions_per_min_after_20s"] for r in er], float)
        summary["churn"][est] = {"v0_5_mean": float(a.mean()), "v0_5_max": float(a.max()), "vpm_mean": float(b.mean()),
                                 "vpm_max": float(b.max()), "vpm20_mean": float(c.mean()), "vpm20_max": float(c.max())}
        lines.append(f"| {est} | {a.mean():.1f}, {a.max():.0f} | {b.mean():.2f}, {b.max():.2f} | {c.mean():.2f}, {c.max():.2f} |")
    lines += ["", "Cost of observe() (single process, standing visitor, tracker call, 30 and 15 fps streams; us; budget "
              "0.2 ms per full update; see timing()):", "",
              "| estimator @ frame rate | mean per call of the stream | ... unloaded estimate | full update: median | p95 | "
              "p99 | full update, unloaded estimate | share of calls with a full update |",
              "|---|---|---|---|---|---|---|---|"]
    for k, v in tim.items():
        lines.append(f"| {k} | {v['mean_us_per_call_30fps']:.0f} | {v['unloaded_estimate_per_call_30fps_us']:.0f} | "
                     f"{v['median_us']:.0f} | {v['p95_us']:.0f} | {v['p99_us']:.0f} | {v['unloaded_estimate_us']:.0f} | "
                     f"{v['share_of_calls_with_full_update']:.2f} |")
    summary["meta"] = {"seconds": round(time.time() - t0, 1), "args": vars(args), "provenance": C.provenance()}
    C.dump_json(out_dir / "summary.json", summary)
    md = "\n".join(lines)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
