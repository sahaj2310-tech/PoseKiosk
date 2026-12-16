"""Length bias by facing and lateral offset (the length check pools them).

The estimator's body plane is placed halfway between the direction from the lens to the visitor and the kiosk normal,
and treats the resulting tilt of the girdles (``alpha0``) as zero-mean. A real visitor faces either the kiosk (heading
0) or the lens, not the average: at a lateral offset the girdles and the ear line then read short (facing the kiosk) or
long (facing the lens), at first order in ``alpha0`` times the segment's sensitivity to tilt.

Grid: adult 1.75 m and child 1.25 m (E2 proportions, 3 % jitter) x distance 1.5 / 2.0 / 3.2 m x pitch 0 / 20 / 28 deg
(landscape kiosk camera, idealised sensor) x lateral -0.6 / 0 / +0.6 m x facing kiosk / lens x pixel noise 0 / 5 px x 3
visitors; 6 s of standing (sway 2 deg, heading wander 2 deg). Pipelines ``legacy`` (first version) and ``v2z`` (product
input with BlazePose's relative depth). Reported: mean published ratio - 1 per channel and cell, pooled tables by
facing x |lateral| x distance, and the worst cells.

Run: ``python research/bench/body_scale/lateral.py [--workers 2]``. Writes research/results/body_scale_v2/lateral/.
"""
from __future__ import annotations

import common as C  # noqa: I001 - sets thread limits and sys.path first

import argparse
import itertools
import math
import multiprocessing as mp
import time

import numpy as np

from posekiosk.scoring.synth import world_landmarks

NAMES = ("upper_arm", "forearm", "thigh", "shin", "trunk", "shoulder_line", "pelvis_line", "neck", "ear_line")
NINE = [C.SEGMENTS.index(s) for s in ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "trunk", "shoulder_line",
                                      "pelvis_line", "neck", "ear_line")]
FPS = 30.0


def _sway(scale, dur, root, heading, rng):
    n = int(round(dur * FPS))
    dt = 1.0 / FPS
    idx = np.flatnonzero(C._ARTIC)
    sw = [C._smooth_noise(rng, n, dt, 1.5, math.radians(2.0)) for _ in range(idx.size * 3)]
    hw = C._smooth_noise(rng, n, dt, 2.0, math.radians(2.0))
    from posekiosk.core.types import Pose

    for k in range(n):
        q = Pose.rest().quat.copy()
        for m, j in enumerate(idx):
            for a, axis in enumerate((C._X, C._Y, C._Z)):
                q[j] = C.qnormalize(C.qmul(q[j], C.q_from_axis_angle(axis, np.float32(sw[3 * m + a][k]))))
        yield k * dt, q, heading + hw[k]


def run_cell(task):
    profile, dist, pitch, lateral, facing, noise_key, seed = task
    C.set_low_priority()
    stature = 1.75 if profile == "adult" else 1.25
    rng = np.random.default_rng([31, seed, int(stature * 100), int(dist * 10), int(pitch), int(lateral * 10 + 10)])
    scale = C.make_body(stature, profile, rng)
    cam = C.camera(pitch)
    root = np.array([lateral, 0.0, -dist], np.float32)
    psi = 0.0 if facing == "kiosk" else math.atan2(-lateral, dist)
    noise = C.NOISES[noise_key]
    obs_rng = np.random.default_rng([20261116, seed])
    zrng = np.random.default_rng([20261116, 99, seed])
    pipes = {k: C.Pipeline(k) for k in ("legacy", "v2z")}
    for i, (t, q, heading) in enumerate(_sway(scale, 6.0, root, psi, rng)):
        obs = C.observe(world_landmarks(q, scale, root, heading), cam, stature, obs_rng, noise, None, t, i, zrng=zrng)
        for p in pipes.values():
            p.step(obs, cam, t)
    true = C.segment_lengths(scale)
    return task, {k: (C.segment_lengths(p.body.scale) / true)[NINE] - 1.0 for k, p in pipes.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    C.set_low_priority()
    out_dir = C.RESULTS / "lateral"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in itertools.product(("adult", "child"), (1.5, 2.0, 3.2), (0.0, 20.0, 28.0), (-0.6, 0.0, 0.6),
                                          ("kiosk", "lens"), ("0px", "5px"), range(3))
             if not (t[3] == 0.0 and t[4] == "lens")]
    t0 = time.time()
    res: dict = {}
    with mp.get_context("spawn").Pool(max(1, min(args.workers, 3))) as pool:
        for task, out in pool.imap_unordered(run_cell, tasks, chunksize=4):
            res[task] = out
    L = ["# Length bias by facing and lateral offset (generated)", "",
         "Mean published ratio - 1 (%), 3 visitors per cell; adult 1.75 m and child 1.25 m, pitch 0 / 20 / 28 deg pooled "
         "within each row. Facing: the kiosk (heading 0) or the lens. Lateral 0 has no facing difference.", ""]
    summary: dict = {}
    for est in ("legacy", "v2z"):
        for nk in ("0px", "5px"):
            L += [f"## {est}, noise {nk}", "", "| facing | lateral (m) | distance (m) | " + " | ".join(NAMES) + " |",
                  "|---|---|---|" + "---|" * len(NAMES)]
            for facing, lat in (("kiosk", 0.0), ("kiosk", 0.6), ("lens", 0.6)):
                for dist in (1.5, 2.0, 3.2):
                    rows = [v[est] for k, v in res.items() if k[5] == nk and k[4] == facing and abs(k[3]) == lat
                            and k[1] == dist]
                    m = np.mean(rows, axis=0)
                    summary[f"{est}|{nk}|{facing}|{lat}|{dist}"] = m.tolist()
                    L.append(f"| {facing if lat else '-'} | {'+-' if lat else ''}{lat:g} | {dist:g} | "
                             + " | ".join(f"{100 * x:+.1f}" for x in m) + " |")
            cells = {}
            for k, v in res.items():
                if k[5] == nk:
                    cells.setdefault(k[:6], []).append(v[est])
            keys = list(cells)
            arr = np.array([np.mean(cells[k], axis=0) for k in keys])
            L += ["", "Worst cell (mean of 3 visitors) per channel: " + "; ".join(
                f"{n} {100 * arr[int(np.argmax(np.abs(arr[:, c]))), c]:+.1f} % ({keys[int(np.argmax(np.abs(arr[:, c])))][0]}, "
                f"{keys[int(np.argmax(np.abs(arr[:, c])))][1]:g} m, {keys[int(np.argmax(np.abs(arr[:, c])))][2]:g} deg, lateral "
                f"{keys[int(np.argmax(np.abs(arr[:, c])))][3]:+g}, facing {keys[int(np.argmax(np.abs(arr[:, c])))][4]})"
                for c, n in enumerate(NAMES)), ""]
    summary["meta"] = {"seconds": round(time.time() - t0, 1), "provenance": C.provenance()}
    C.dump_json(out_dir / "summary.json", summary)
    md = "\n".join(L)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
