"""Adversarial verification of E2 (2026-11-14): is the Lindera view bank geometrically sound (not handicapped)?

For every library leg, the trainer itself (default skeleton, 1.75 m: the Lindera baseline's own reference body) is
rendered *without noise* through the kiosk camera at the reference condition and at pitch 0, and matched against the
baseline's view bank of the goal pose. A sound bank gives a near-zero distance at its nearest view, much smaller than the
distance to the leg's start pose, and handedness is checked by matching the left-right mirrored rendering: if the bank
were mirrored, the mirrored rendering would fit better.

Run:  python research/bench/experiments/E2_verify_lindera_geometry.py
Output: research/results/experiments/E2/verification/lindera_geometry.json / .md
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402
import E2_personalisation as E2  # noqa: E402

from posekiosk.core.skeleton_def import LANDMARK_MIRROR  # noqa: E402
from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.fk import pose_landmarks  # noqa: E402


def main() -> int:
    t0 = time.time()
    out_dir = H.exp_dir("E2") / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    files, _ = H.library_snapshot()
    exercises = H.load_library(files)
    cache = H.CompileCache(exercises)
    trainer = BodyScale.default(H.TRAINER_STATURE)
    res = {}
    for pitch in (20.0, 0.0):
        cam = H.kiosk_camera(pitch, 1.9)
        root = np.array([0.0, 0.0, -2.5], dtype=np.float32)
        legs = {}
        for ex_id in sorted(exercises):
            for lg in H.forward_legs(cache.compiled(H.kiosk_camera(20.0, 1.9), ex_id)):
                legs[lg.key] = lg
        rows = []
        for key, leg in legs.items():
            comp = cache.compiled(H.kiosk_camera(20.0, 1.9), leg.exercise)
            q0, q1 = comp.poses[leg.start].pose.quat, comp.poses[leg.goal].pose.quat
            psi = float(comp.facing)
            lm1, _ = pose_landmarks(q1, trainer)
            bank = H.ViewBank(lm1, "height")
            o_goal = H.synth_observation(q1, trainer, cam, root, psi)
            o_start = H.synth_observation(q0, trainer, cam, root, psi)
            # left-right mirrored rendering of the goal (landmark labels swapped)
            o_mirror = H.synth_observation(q1, trainer, cam, root, psi)
            o_mirror.xy[:] = o_goal.xy[list(LANDMARK_MIRROR)]
            vp, d_goal, _ = bank.nearest(H.lin_user(o_goal, "height"))
            _, d_start, _ = bank.nearest(H.lin_user(o_start, "height"))
            _, d_mirror, _ = bank.nearest(H.lin_user(o_mirror, "height"))
            # true view: camera centre relative to the pelvis (hip_mid), in the body frame of the trainer
            wl = H.world_landmarks(q1, trainer, root, psi)
            c_rel = cam.centre_w - wl[H.L["hip_mid"]]
            b = c_rel @ H.rot_y(np.float32(psi))  # world -> body frame
            r_true = float(np.linalg.norm(b))
            theta_true = math.degrees(math.acos(float(b[1]) / r_true))
            phi_true = math.degrees(math.atan2(float(b[0]), float(b[2]))) % 360.0
            rows.append({"leg": key, "d_goal": d_goal, "d_start": d_start, "d_mirror": d_mirror,
                         "view_found": [float(vp[0]), math.degrees(float(vp[1])), math.degrees(float(vp[2])) % 360.0],
                         "view_true": [r_true, theta_true, phi_true]})
        res[f"pitch{pitch:g}"] = rows
    H.dump_json(out_dir / "lindera_geometry.json", res)
    L = ["# Lindera view-bank sanity check (noise-free trainer, kiosk camera 1.9 m, 2.5 m)", "",
         "| pitch | leg | d(goal) at nearest view | d(start) | d(mirrored goal) | view found r/theta/phi | true r/theta/phi |",
         "|---|---|---|---|---|---|---|"]
    for k, rows in res.items():
        for r in rows:
            vf, vt = r["view_found"], r["view_true"]
            L.append(f"| {k} | {r['leg']} | {r['d_goal']:.4f} | {r['d_start']:.4f} | {r['d_mirror']:.4f} | "
                     f"{vf[0]:.2f}/{vf[1]:.0f}/{vf[2]:.0f} | {vt[0]:.2f}/{vt[1]:.0f}/{vt[2]:.0f} |")
    for k, rows in res.items():
        g = np.array([r["d_goal"] for r in rows]); s = np.array([r["d_start"] for r in rows]); m = np.array([r["d_mirror"] for r in rows])
        L.append("")
        L.append(f"{k}: median d(goal) {np.median(g):.4f}, max {g.max():.4f}; median d(start) {np.median(s):.4f}; "
                 f"mirrored fits better than the true rendering in {int((m < g - 1e-9).sum())} of {len(rows)} legs")
    L.append(f"\nrun time {time.time() - t0:.0f} s")
    (out_dir / "lindera_geometry.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-6:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
