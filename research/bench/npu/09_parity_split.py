"""Step 7: parity of the product's NPU split path (posekiosk.perception.blazepose after npu-enable) on the reference probe
and on the replay frames.

Three comparisons, on the same inputs: the split path (crop graph on the GPU in f32 -> plain network on the NPU) against
the plain network on the CPU in f32 with NumPy crops (``npu_cpu``), the fused GPU standby against the same CPU
reference (``fused_cpu``), and the split path against the standby (``npu_fused``: how far the output jumps when the
watchdog switches over). Landmarks are decoded without heatmap refinement; detector outputs are compared raw per tile.
Inputs: the start-up self-test's smooth probe frame (seeds 11, 7, 3; two regions each) and every person the product
detector finds in the replay frames (research/tmp/replay, local only).
Output: research/results/npu/09_parity_replay.json (numbers only). These numbers set ``PARITY_LIMITS`` /
``PARITY_LIMITS_STANDBY``.
"""
from __future__ import annotations

import time

import numpy as np

from common import MODELS, TMP, B, Frame, H, W, env_info, load_replay, save


def keep(outs, roi):
    return (B.decode_landmarks(outs[0], outs[1], None, outs[4], roi, refine=False), [np.array(o, copy=True) for o in outs])


def det_errs(a, b) -> list[float]:
    """Relative L2 error of (boxes, scores) per tile: [tile0 boxes, tile0 scores, tile1 boxes, ...]."""
    return [round(e, 5) for (x1, y1, _), (x2, y2, _) in zip(a, b) for e in B.compare_outputs([x1, y1], [x2, y2])[1]]


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    limits = dict(B.PARITY_LIMITS), dict(B.PARITY_LIMITS_STANDBY)
    B.PARITY_LIMITS = {k: 1e9 for k in limits[0]}  # measure every configuration, even one the self-test would refuse
    B.PARITY_LIMITS_STANDBY = {k: 1e9 for k in limits[1]}
    t0 = time.perf_counter()
    bp = B.BlazePose(B.BlazePoseConfig(model_dir=MODELS, cache_dir=TMP / "ov_cache_09"))
    bp.prepare_for(W, H)
    key = (W, H)
    split, fused, cpu = bp._split_lm[key], bp._fused_lm[key], bp._cpu_reference("pose")
    dsplit, dfused, dcpu = bp._split_det[key], bp._fused_det[key], bp._cpu_reference("detector")
    out: dict = {"env": env_info(), "setup_s": round(time.perf_counter() - t0, 2), "limits": limits,
                 "startup_selftest": bp.describe()["split"], "probe": [], "replay": [], "det_probe": [], "det_replay": []}
    side = float(min(W, H))
    tiles = B.detection_tiles(W, H)
    for seed in (11, 7, 3):
        fr = Frame("nv12", B.smooth_nv12_probe(W, H, seed=seed), W, H)
        for roi in (B.Roi(W * 0.5, H * 0.55, side * 0.7, 0.2), B.Roi(W * 0.3, H * 0.5, side * 0.5, -0.1)):
            s = bp._landmarks_split(split, fr, [roi], keep)[0]
            f = bp._landmarks_fused(fused, fr, [roi], keep)[0]
            c = bp._landmarks_with(cpu, fr, [roi], keep)[0]
            out["probe"].append({"seed": seed, "roi_size": round(roi.size), "npu_cpu": B._landmark_distance(s, c, roi),
                                 "fused_cpu": B._landmark_distance(f, c, roi), "npu_fused": B._landmark_distance(s, f, roi)})
        g, f, c = (bp._detect_raw_split(dsplit, fr, tiles), bp._detect_raw_fused(dfused, fr, tiles),
                   bp._detect_raw_with(dcpu, fr, tiles))
        out["det_probe"].append({"seed": seed, "npu_cpu": det_errs(g, c), "fused_cpu": det_errs(f, c), "npu_fused": det_errs(g, f)})
    for name, fr in load_replay().items():
        g, f, c = (bp._detect_raw_split(dsplit, fr, tiles), bp._detect_raw_fused(dfused, fr, tiles),
                   bp._detect_raw_with(dcpu, fr, tiles))
        dets = {k: bp._decode_tiles(v) for k, v in (("npu", g), ("fused", f), ("cpu", c))}
        out["det_replay"].append({"frame": name, "npu_cpu": det_errs(g, c), "fused_cpu": det_errs(f, c),
                                  "npu_fused": det_errs(g, f), "people": {k: len(v) for k, v in dets.items()},
                                  "iou_npu_cpu": [round(float(B._iou(a.box, b.box[None])[0]), 5)
                                                  for a, b in zip(dets["npu"], dets["cpu"])],
                                  "score_npu_cpu": [round(abs(a.score - b.score), 5) for a, b in zip(dets["npu"], dets["cpu"])]})
        for det in dets["npu"]:
            roi = bp.roi_from_detection(det)
            s = bp._landmarks_split(split, fr, [roi], keep)[0]
            f = bp._landmarks_fused(fused, fr, [roi], keep)[0]
            c = bp._landmarks_with(cpu, fr, [roi], keep)[0]
            out["replay"].append({"frame": name, "roi_size": round(roi.size), "npu_cpu": B._landmark_distance(s, c, roi),
                                  "fused_cpu": B._landmark_distance(f, c, roi), "npu_fused": B._landmark_distance(s, f, roi)})
    for k in ("probe", "replay"):
        for r in out[k]:
            print(k, r.get("seed", r.get("frame")), "npu_cpu px", r["npu_cpu"]["px_p95_frac"], "fused_cpu px",
                  r["fused_cpu"]["px_p95_frac"], "npu_fused px", r["npu_fused"]["px_p95_frac"])
    save("09_parity_replay.json", out)


if __name__ == "__main__":
    main()
