"""Close, steep and small: how fast locator and body estimator reach their common fixed point (first version vs v2).

The locator starts with the estimator's default 1.70 m scale. For a small visitor close to a steeply pitched camera it
first places the visitor far too far away and reports an impossible stature; both then have to converge together.
Grid: stature 1.10 / 1.25 / 1.40 m x adult / child proportions (E2 body model) x pitch 20 / 28 deg (camera 1.9 m) x
distance 1.5 / 2.0 m x pixel noise 1 / 5 px, 3 visitors per cell (static 2 deg posture, heading N(0, 5 deg), lateral
U(-0.3, 0.3) m), E2's join sequence at 30 fps for 3 s. Reported: the time until the locator's stature is within 3 %
and every published length within 5 % of the truth and both stay there to the end (not reached = never), median and
90th percentile, and the share of visitors that get there.

Run: ``python research/bench/body_scale/settle.py [--workers 2]``; writes research/results/body_scale_v2/settle/.
"""
from __future__ import annotations

import common as C  # noqa: I001 - sets thread limits and sys.path first

import argparse
import itertools
import math
import multiprocessing as mp
import time
import zlib

import numpy as np

from posekiosk.core.types import Pose
from posekiosk.scoring.synth import world_landmarks

STATURES = (1.10, 1.25, 1.40)
PROFILES = ("adult", "child")
PITCHES = (20.0, 28.0)
DISTANCES = (1.5, 2.0)
NOISES = (1.0, 5.0)
SEEDS = 3
FPS = 30.0
PIPES = ("legacy", "v2kw", "v2z")


def run_cell(task: tuple) -> list[dict]:
    stature, profile, pitch, dist, noise_px = task
    C.set_low_priority()
    cam = C.camera(pitch)
    noise = C.Noise(noise_px)
    rows = []
    for seed in range(SEEDS):
        key = zlib.crc32(f"{stature}|{profile}|{pitch}|{dist}|{noise_px}".encode())
        rng = np.random.default_rng([20261115, 91, key, seed])
        zrng = np.random.default_rng([20261115, 92, key, seed])
        scale = C.make_body(stature, profile, rng)
        true_len = C.segment_lengths(scale)[:9]
        root = np.array([float(rng.uniform(-0.3, 0.3)), 0.0, -dist], np.float32)
        heading = math.radians(float(rng.normal(0.0, 5.0)))
        base = C.perturb(Pose.rest().quat, 2.0, rng)
        pipes = {k: C.Pipeline(k) for k in PIPES}
        ok_at: dict[str, list[bool]] = {k: [] for k in PIPES}
        times = []
        for i, q in enumerate(C.join_sequence(90)):
            t = i / FPS
            lm = world_landmarks(C.qnormalize(C.qmul(base, q)), scale, root, heading)
            obs = C.observe(lm, cam, stature, rng, noise, None, t, i, zrng=zrng)
            times.append(t)
            for k, p in pipes.items():
                p.step(obs, cam, t)
                st = p.last.stature_m if p.last is not None else math.nan
                r = C.segment_lengths(p.body.scale)[:9] / true_len
                ok_at[k].append(bool(abs(st / stature - 1.0) <= 0.03 and np.all(np.abs(r - 1.0) <= 0.05)))
        for k in PIPES:
            ok = np.array(ok_at[k])
            if not ok[-1]:
                t_ok = math.inf
            else:
                bad = np.flatnonzero(~ok)
                t_ok = times[0] if bad.size == 0 else times[bad[-1] + 1]
            rows.append({"stature": stature, "profile": profile, "pitch": pitch, "distance": dist, "noise_px": noise_px,
                         "seed": seed, "estimator": k, "t_settled": t_ok, "versions": pipes[k].body.version})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    C.set_low_priority()
    out_dir = C.RESULTS / "settle"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = list(itertools.product(STATURES, PROFILES, PITCHES, DISTANCES, NOISES))
    rows: list[dict] = []
    with mp.get_context("spawn").Pool(min(args.workers, 2)) as pool:
        for rr in pool.imap_unordered(run_cell, tasks):
            rows.extend(rr)
    summary: dict = {}
    lines = ["# Close, steep and small: time until locator and body scale settle (generated)", "",
             f"{len(rows) // len(PIPES)} visitors (stature {STATURES} m x {PROFILES} x pitch {PITCHES} deg x distance "
             f"{DISTANCES} m x noise {NOISES} px, {SEEDS} each), E2 join sequence at 30 fps for 3 s. Settled = locator "
             "stature within 3 % and every published length within 5 % of the truth, to the end. Seconds from the first "
             "frame; median [90th percentile]; 'never' = not within the 3 s.", "",
             "| estimator | subset | settled % | time median [p90] |", "|---|---|---|---|"]
    names = {"legacy": "first version", "v2kw": "v2", "v2z": "v2 + depth"}
    for k in PIPES:
        for label, sel in (("all", lambda r: True), ("1.5 m", lambda r: r["distance"] == 1.5),
                           ("1.10 m at 1.5 m, pitch 28", lambda r: r["distance"] == 1.5 and r["stature"] == 1.10
                            and r["pitch"] == 28.0)):
            t = np.array([r["t_settled"] for r in rows if r["estimator"] == k and sel(r)], dtype=float)
            share = float(np.mean(np.isfinite(t)))
            med, p90 = float(np.median(t)), float(np.percentile(t, 90))
            summary.setdefault(k, {})[label] = {"settled": share, "t_median": med, "t_p90": p90, "n": int(t.size)}
            f = lambda x: "never" if not math.isfinite(x) else f"{x:.2f}"  # noqa: E731
            lines.append(f"| {names[k]} | {label} | {100 * share:.0f} | {f(med)} [{f(p90)}] |")
    summary["meta"] = {"seconds": round(time.time() - t0, 1), "provenance": C.provenance()}
    C.dump_json(out_dir / "summary.json", summary)
    md = "\n".join(lines)
    (out_dir / "tables.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
