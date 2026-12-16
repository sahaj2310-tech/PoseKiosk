"""E2 final re-run, attribution: the engine's body-scale estimate after E2's join gesture, by how it is called.

E2's ``posekiosk_est`` method takes the body scale that ``posekiosk.engine.body.BodyEstimator`` learns during a 3 s join
sequence (``E2_harness.enrol``). The first runs (2026-11-14) used the first estimator with the bare call
``observe(obs, camera, depth, stature)``. The final re-run (4f5ab85) uses body scale v2 with the call the tracker makes
(``root_w``, ``t_s``, locator reset on ``person_changed``). This script replays the enrolment of the visitors of E2's
calibration, reference and body-sweep conditions (same seeds, same draws as ``E2_personalisation.run_condition``) with
three calls, so that the change in ``posekiosk_est`` can be attributed:

* ``v2_bare``    - body scale v2, the bare call of the first runs;
* ``v2_tracker`` - body scale v2, the tracker's call (what the final ``E2_personalisation.py`` run uses);
* ``v2_tracker_z6`` - the tracker's call on observations that also carry a learned relative depth (``z_rel``, true
  relative depth + 6 cm i.i.d. error per landmark, as BlazePose's world landmarks; E2's observation model gives POSEKIOSK
  no relative depth, so this is an indication of what the product's input adds, not part of E2's design).

Reported per profile (adult / child): stature error, and estimated / true length of each segment (mean +- SD), i.e.
E2's Table 9 for each call. Output: ``<E2 run folder>/estimator_calls.md`` / ``.json``.

    python research/bench/experiments/E2_estimator_calls.py      (POSEKIOSK_PATENT_RUN selects the run folder; ~1-2 min)
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_harness as H  # noqa: E402

H.setup_process()

import E2_personalisation as P  # noqa: E402
from posekiosk.core.types import BodyScale, Pose  # noqa: E402
from posekiosk.engine.body import BodyEstimator  # noqa: E402
from posekiosk.geometry.floor import PersonLocator  # noqa: E402

SEGS = ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "shoulder_line", "pelvis_line", "neck", "ear_line")
CALLS = ("v2_bare", "v2_tracker", "v2_tracker_z6")


def enrol_call(call: str, true_scale: BodyScale, camera, root_w, rng, noise, n_frames: int = 90):
    """``E2_harness.enrol`` with the estimator called as ``call`` (identical draws; z_rel drawn from its own rng)."""
    loc = PersonLocator()
    body = BodyEstimator()
    zr = np.random.default_rng(12345)
    h_px = H.person_px_height(camera, true_scale, root_w, 0.0, Pose.rest().quat)
    static = noise.draw(rng, H.NB, noise.sigma_rel * h_px * math.sqrt(noise.static_share))
    last = None
    for i, q in enumerate(H.enrolment_quats(n_frames)):
        obs, truth = H.observe(q, true_scale, camera, root_w, 0.0, rng, noise, static=static, jitter_only=True)
        t = i * H.FRAME_DT
        obs.t_capture_ns = int(t * 1e9)
        if call == "v2_tracker_z6":
            obs = H.with_depth_cue(obs, truth, H.DepthModel(0.06), zr)
            obs.t_capture_ns = int(t * 1e9)
        r = loc.update(obs, camera, body.scale, t)
        if r.valid:
            if call == "v2_bare":
                body.observe(obs, camera, r.depth_m, r.stature_m)
            else:
                body.observe(obs, camera, r.depth_m, r.stature_m, root_w=r.root_w, t_s=t)
                if body.person_changed:
                    loc.reset()
            last = r
    if last is None:
        return None
    return body.scale.copy(), float(last.stature_m)


def main() -> None:
    t0 = time.time()
    conds = [c for c in P.build_conditions(False) if c.group in ("calib", "ref", "body")]  # = E2 Table 9's visitors
    rows = []
    for cond in conds:
        cam = H.kiosk_camera(cond.pitch, cond.cam_h)
        root = np.array([cond.lateral, 0.0, -cond.distance], dtype=np.float32)
        for seed in cond.seeds:
            for call in CALLS:
                rng_body, rng_enrol, *_ = (np.random.default_rng(s) for s in cond.seed_for(seed).spawn(5))
                scale_true = H.make_scale(cond.stature, cond.profile, cond.jitter, rng_body)
                res = enrol_call(call, scale_true, cam, root, rng_enrol, cond.enrol_noise or cond.noise)
                if res is None:
                    continue
                est, stature = res
                tl, el = H.segment_lengths(scale_true), H.segment_lengths(est)
                row = {"cond": cond.name, "group": cond.group, "profile": cond.profile, "stature": cond.stature,
                       "distance": cond.distance, "seed": seed, "call": call, "stature_err_m": stature - cond.stature}
                for n in SEGS:
                    i = H.SEGMENT_NAMES.index(n)
                    row[n] = float(el[i] / tl[i])
                rows.append(row)
    out_dir = H.exp_dir("E2")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# E2 final re-run: the engine's body-scale estimate after the join gesture, by call", "",
             "Estimated / true segment length, mean +- SD over the visitors of E2's calibration, reference and body-sweep "
             "conditions (same seeds and draws as `E2_personalisation.py`). `v2_tracker` is what the final E2 run uses; "
             "`v2_bare` is the call of the first runs; `v2_tracker_z6` adds a learned relative depth (6 cm) that E2's "
             "observation model does not give POSEKIOSK. Generated by `research/bench/experiments/E2_estimator_calls.py`.", "",
             "| call | profile | n | stature error (m) | " + " | ".join(SEGS) + " |",
             "|---|---|---|---|" + "---|" * len(SEGS)]
    summ = {}
    for call in CALLS:
        for prof in ("adult", "child"):
            sel = [r for r in rows if r["call"] == call and r["profile"] == prof]
            if not sel:
                continue
            se = np.array([r["stature_err_m"] for r in sel])
            cells = []
            entry = {"n": len(sel), "stature_err_m": [float(se.mean()), float(se.std())]}
            for n in SEGS:
                v = np.array([r[n] for r in sel])
                entry[n] = [float(v.mean()), float(v.std())]
                cells.append(f"{v.mean():.2f} +- {v.std():.2f}")
            summ[f"{call}|{prof}"] = entry
            lines.append(f"| {call} | {prof} | {len(sel)} | {se.mean():+.3f} +- {se.std():.3f} | " + " | ".join(cells) + " |")
    lines += ["", f"Run time {time.time() - t0:.0f} s; priority {H.PRIORITY_STATUS}."]
    (out_dir / "estimator_calls.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    H.dump_json(out_dir / "estimator_calls.json", {"summary": summ, "rows": rows, "posekiosk_sha256": H.posekiosk_files_used(),
                                                   "priority": H.PRIORITY_STATUS})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
