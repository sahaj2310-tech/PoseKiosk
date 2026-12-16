"""Step 0b: which graphs that COMPILE for the NPU also RUN there. One child process per graph and input kind:
the product's fused GridSample graphs crashed the NPU (ZE_RESULT_ERROR_DEVICE_LOST) on their first inference.

Also checks, after each child, that a fresh process can still use the NPU (recovery without reboot).
Output: research/results/npu/01b_npu_graph_runs.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np

from common import DET_XML, H, W, B, env_info, lm_xml, save


def child(name: str, dev: str) -> dict:
    import openvino as ov

    from graphs import build_tile_detector

    core = ov.Core()
    tiles = B.detection_tiles(W, H)
    nv12 = B.smooth_nv12_probe(W, H).reshape(1, H * 3 // 2, W, 1)
    roi = B.Roi(W * 0.5, H * 0.55, H * 0.7, 0.2)
    rec: dict = {"graph": name, "device": dev}
    if name == "gridsample_detector":
        model = B.build_fused_detector(core, DET_XML, H, W)
        feed = {"frame": nv12, "grid": B.sampling_grid(roi, W, H, B.DETECTOR_SIZE)}
    elif name == "gridsample_landmarks":
        model = B.build_fused_landmarks(core, lm_xml("full"), H, W)
        feed = {"frame": nv12, "grid": B.sampling_grid(roi, W, H)}
    elif name == "gridsample_detector_identity_grid":  # same graph, grid = an axis-aligned tile (as detect() uses)
        model = B.build_fused_detector(core, DET_XML, H, W)
        x0, y0, side = tiles[0]
        feed = {"frame": nv12, "grid": B.sampling_grid(B.Roi(x0 + side / 2, y0 + side / 2, side, 0.0), W, H, B.DETECTOR_SIZE)}
    elif name == "tile_detector_batch3":
        model = build_tile_detector(core, DET_XML, H, W, tiles, batch=True)
        feed = {"frame": nv12}
    elif name == "tile_detector_single":
        model = build_tile_detector(core, DET_XML, H, W, tiles[:1], batch=True)
        feed = {"frame": nv12}
    elif name == "plain_detector":
        model = core.read_model(str(DET_XML))
        feed = {0: np.random.default_rng(1).uniform(-1, 1, (1, 224, 224, 3)).astype(np.float32)}
    elif name == "plain_landmarks":
        model = core.read_model(str(lm_xml("full")))
        feed = {0: np.random.default_rng(1).uniform(0, 1, (1, 256, 256, 3)).astype(np.float32)}
    else:
        raise ValueError(name)
    t0 = time.perf_counter()
    c = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"})
    rec["compile_s"] = round(time.perf_counter() - t0, 2)
    req = c.create_infer_request()
    try:
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            req.infer(feed)
            ts.append((time.perf_counter() - t0) * 1e3)
        rec["ok"] = True
        rec["ms_median"] = round(float(np.median(ts)), 2)
        rec["out0_finite"] = bool(np.isfinite(req.get_output_tensor(0).data).all())
    except Exception as exc:  # noqa: BLE001
        rec["ok"] = False
        rec["error"] = " | ".join(l.strip() for l in str(exc).splitlines() if l.strip())[-300:]
        # same process: is the NPU usable again for a plain model?
        try:
            m2 = core.compile_model(str(DET_XML), dev, {"PERFORMANCE_HINT": "LATENCY"})
            r2 = m2.create_infer_request()
            r2.infer({0: np.zeros((1, 224, 224, 3), np.float32)})
            rec["same_process_same_core_recovery"] = "ok"
        except Exception as exc2:  # noqa: BLE001
            rec["same_process_same_core_recovery"] = str(exc2).splitlines()[-1][:200]
        try:
            core2 = ov.Core()
            m3 = core2.compile_model(str(DET_XML), dev, {"PERFORMANCE_HINT": "LATENCY"})
            r3 = m3.create_infer_request()
            r3.infer({0: np.zeros((1, 224, 224, 3), np.float32)})
            rec["same_process_new_core_recovery"] = "ok"
        except Exception as exc3:  # noqa: BLE001
            rec["same_process_new_core_recovery"] = str(exc3).splitlines()[-1][:200]
        try:
            g = core.compile_model(str(DET_XML), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
            rg = g.create_infer_request()
            rg.infer({0: np.zeros((1, 224, 224, 3), np.float32)})
            rec["same_process_gpu_after_npu_loss"] = "ok"
        except Exception as exc4:  # noqa: BLE001
            rec["same_process_gpu_after_npu_loss"] = str(exc4).splitlines()[-1][:200]
    return rec


def run(args, timeout=180.0) -> dict:
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-u", __file__, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout {timeout} s"}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": f"child exit {p.returncode} after {time.perf_counter() - t0:.1f} s",
            "stderr_tail": (p.stderr or "").strip().splitlines()[-5:]}


def main() -> None:
    out = {"env": env_info(), "runs": []}
    graphs = ["plain_detector", "plain_landmarks", "tile_detector_single", "tile_detector_batch3",
              "gridsample_detector_identity_grid", "gridsample_detector", "gridsample_landmarks"]
    for g in graphs:
        rec = run(["child", g, "NPU"])
        health = run(["child", "plain_detector", "NPU"])
        rec["npu_healthy_in_new_process_after"] = bool(health.get("ok"))
        out["runs"].append(rec)
        print(json.dumps(rec), flush=True)
    save("01b_npu_graph_runs.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        print("RESULT " + json.dumps(child(sys.argv[2], sys.argv[3]), default=str), flush=True)
    else:
        main()
