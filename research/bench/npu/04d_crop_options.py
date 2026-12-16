"""Step 3d: how should the NPU path get its input crops? Every option measured at the engine's HIGH priority class,
paced at 30 Hz, interleaved over rounds, with the CPU time each costs, plus the crop's pixel difference from the
product's NumPy warp (posekiosk.perception.imaging) and the landmark difference that results.

Landmarks, two people:  gpu_fused (today) | numpy+npu | cpucrop_rgb+npu (whole-frame NV12->RGB, then GridSample) |
                        cpucrop_planes+npu (GridSample on Y / UV planes, 256x256 colour conversion) |
                        cpucrop_planes_u8+npu (same, GridSample on u8) | gpucrop_rgb+npu | gpucrop_planes+npu
Detector, three tiles:  gpu_fused | numpy+npu | cpucrop_planes+npu | gpucrop_planes+npu
Output: research/results/npu/04d_crop_options.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import openvino as ov
import psutil

from common import DET_XML, H, W, B, env_info, lm_xml, load_replay, load_snapshot, pct, save
from graphs import build_crop_landmarks, build_crop_planes

LAT = {"PERFORMANCE_HINT": "LATENCY"}
psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)  # as the product engine (posekiosk.platform.win ROLE_PLANS["engine"])
core = ov.Core()
fr = load_replay()["two_people"]
tensor4 = np.asarray(fr.data).reshape(1, H * 3 // 2, W, 1)
tensor3 = np.asarray(fr.data).reshape(1, H * 3 // 2, W)
rois = [B.Roi(620, 640, 760, 0.05), B.Roi(1300, 640, 760, -0.05)]
lm_grids = [B.sampling_grid(r, W, H) for r in rois]
tiles = B.detection_tiles(W, H)
det_grids = [B.sampling_grid(B.Roi(x0 + s / 2, y0 + s / 2, s, 0.0), W, H, 224) for x0, y0, s in tiles]
out: dict = {"env": env_info(core), "load_before": load_snapshot(), "priority": "HIGH", "compile_errors": {}}


def comp(name, model, dev):
    extra = {"INFERENCE_PRECISION_HINT": "f32"} if dev.endswith("-f32") else {}
    try:
        return core.compile_model(model, dev.split("-")[0], {**LAT, **extra})
    except Exception as exc:  # noqa: BLE001
        out["compile_errors"][name] = " | ".join(l.strip() for l in str(exc).splitlines() if l.strip())[-200:]
        print("compile failed", name, out["compile_errors"][name], flush=True)
        return None


M = {
    "lm_gpu_fused": comp("lm_gpu_fused", B.build_fused_landmarks(core, lm_xml("full"), H, W), "GPU"),
    "det_gpu_fused": comp("det_gpu_fused", B.build_fused_detector(core, DET_XML, H, W), "GPU"),
    "lm_npu": comp("lm_npu", core.read_model(str(lm_xml("full"))), "NPU"),
    "det_npu": comp("det_npu", core.read_model(str(DET_XML)), "NPU"),
    "lm_ref": core.compile_model(str(lm_xml("full")), "CPU", {"INFERENCE_PRECISION_HINT": "f32"}),
    "crop_rgb_cpu": comp("crop_rgb_cpu", build_crop_landmarks(core, H, W, 1), "CPU"),
    "crop_rgb_gpu": comp("crop_rgb_gpu", build_crop_landmarks(core, H, W, 1), "GPU"),
    "crop_planes_cpu": comp("crop_planes_cpu", build_crop_planes(core, H, W, 256, 1 / 255, 0.0, True), "CPU"),
    "crop_planes_u8_cpu": comp("crop_planes_u8_cpu", build_crop_planes(core, H, W, 256, 1 / 255, 0.0, False), "CPU"),
    "crop_planes_gpu": comp("crop_planes_gpu", build_crop_planes(core, H, W, 256, 1 / 255, 0.0, True), "GPU"),
    "crop_planes_gpu_f32": comp("crop_planes_gpu_f32", build_crop_planes(core, H, W, 256, 1 / 255, 0.0, True), "GPU-f32"),
    "dcrop_planes_cpu": comp("dcrop_planes_cpu", build_crop_planes(core, H, W, 224, 1 / 127.5, -1.0, True), "CPU"),
    "dcrop_planes_gpu": comp("dcrop_planes_gpu", build_crop_planes(core, H, W, 224, 1 / 127.5, -1.0, True), "GPU"),
    "dcrop_planes_gpu_f32": comp("dcrop_planes_gpu_f32", build_crop_planes(core, H, W, 224, 1 / 127.5, -1.0, True), "GPU-f32"),
}
RQ = {k: [m.create_infer_request() for _ in range(3)] if m is not None else None for k, m in M.items()}


def numpy_lm(roi):
    return (fr.warp(roi.matrix(256), 256, 256) / 255.0)[None].astype(np.float32)


def numpy_det(i):
    x0, y0, s = tiles[i]
    k = s / 224
    return (fr.warp(np.array([[k, 0, x0], [0, k, y0]], np.float32), 224, 224, replicate=False) / 127.5 - 1)[None].astype(np.float32)


def crop_lm(kind, i):
    rq = RQ[kind][i]
    if kind == "crop_rgb_cpu" or kind == "crop_rgb_gpu":
        rq.infer({"frame": tensor4, "grid0": lm_grids[i]})
    else:
        rq.infer({"nv12": tensor3, "grid": lm_grids[i]})
    return rq.get_output_tensor(0)


def crop_det(kind, i):
    rq = RQ[kind][i]
    rq.infer({"nv12": tensor3, "grid": det_grids[i]})
    return rq.get_output_tensor(0)


def npu_lm_from(kind):
    def run():
        reqs = RQ["lm_npu"][:2]
        for i, rq in enumerate(reqs):
            if kind == "numpy":
                rq.start_async({0: numpy_lm(rois[i])})
            else:
                rq.set_input_tensor(crop_lm(kind, i))
                rq.start_async()
        for rq in reqs:
            rq.wait()
    return run


def gpu_fused_lm():
    reqs = RQ["lm_gpu_fused"][:2]
    for rq, g in zip(reqs, lm_grids):
        rq.start_async({"frame": tensor4, "grid": g})
    for rq in reqs:
        rq.wait()


def gpu_fused_det():
    reqs = RQ["det_gpu_fused"]
    for rq, g in zip(reqs, det_grids):
        rq.start_async({"frame": tensor4, "grid": g})
    for rq in reqs:
        rq.wait()


def npu_det_from(kind):
    def run():
        reqs = RQ["det_npu"]
        for i, rq in enumerate(reqs):
            if kind == "numpy":
                rq.start_async({0: numpy_det(i)})
            else:
                rq.set_input_tensor(crop_det(kind, i))
                rq.start_async()
        for rq in reqs:
            rq.wait()
    return run


PATHS = {"lm/gpu_fused": gpu_fused_lm, "lm/numpy+npu": npu_lm_from("numpy")}
for k in ("crop_rgb_cpu", "crop_planes_cpu", "crop_planes_u8_cpu", "crop_rgb_gpu", "crop_planes_gpu", "crop_planes_gpu_f32"):
    if M[k] is not None:
        PATHS[f"lm/{k}+npu"] = npu_lm_from(k)
PATHS["det/gpu_fused"] = gpu_fused_det
PATHS["det/numpy+npu"] = npu_det_from("numpy")
for k in ("dcrop_planes_cpu", "dcrop_planes_gpu", "dcrop_planes_gpu_f32"):
    if M[k] is not None:
        PATHS[f"det/{k}+npu"] = npu_det_from(k)

# --------------------------------------------------------------------------------- crop accuracy vs NumPy warp
acc = {}
ref_req = RQ["lm_ref"][0]
for i, roi in enumerate(rois):
    xn = numpy_lm(roi)
    ref_req.infer({0: xn})
    ref = B.decode_landmarks(*(ref_req.get_output_tensor(q).data for q in (0, 1, 3, 4)), roi)
    for k in ("crop_rgb_cpu", "crop_planes_cpu", "crop_planes_u8_cpu", "crop_rgb_gpu", "crop_planes_gpu", "crop_planes_gpu_f32"):
        if M[k] is None:
            continue
        xc = crop_lm(k, i).data.copy()
        ref_req.infer({0: xc})
        got = B.decode_landmarks(*(ref_req.get_output_tensor(q).data for q in (0, 1, 3, 4)), roi)
        e = np.linalg.norm(got.xy[:33] - ref.xy[:33], axis=1)
        acc.setdefault(k, []).append({"pixel_maxabs_0_255": float(np.abs(xc - xn).max() * 255),
                                      "pixel_meanabs_0_255": float(np.abs(xc - xn).mean() * 255),
                                      "landmark_px_median": float(np.median(e)), "landmark_px_max": float(e.max())})
for i in range(3):
    xn = numpy_det(i)
    for k in ("dcrop_planes_cpu", "dcrop_planes_gpu", "dcrop_planes_gpu_f32"):
        if M[k] is not None:
            xc = crop_det(k, i).data.copy()
            acc.setdefault(k, []).append({"pixel_maxabs_0_255": float(np.abs(xc - xn).max() * 127.5),
                                          "pixel_meanabs_0_255": float(np.abs(xc - xn).mean() * 127.5)})
out["crop_accuracy_vs_numpy_warp"] = acc
for k, v in acc.items():
    print("accuracy", k, v, flush=True)


def measure(fn, n=90):
    for _ in range(8):
        fn()
    ts, nxt = [], time.perf_counter()
    c0 = time.process_time()
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
        nxt += 1 / 30
        time.sleep(max(0.0, nxt - time.perf_counter()))
    cpu = (time.process_time() - c0) / n * 1e3  # includes idle-time noise of other threads (small)
    s = pct(ts)
    s["cpu_ms_per_call"] = round(cpu, 2)
    return s


# --------------------------------------------------------------------------------- device busy time per path
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

util = {}
for name, fn in PATHS.items():
    box = {}
    th = threading.Thread(target=lambda: box.update(json.loads(subprocess.run(
        [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "util_counters.py"), "4", str(os.getpid())],
        capture_output=True, text=True).stdout.strip().splitlines()[-1])))
    th.start()
    t_end = time.perf_counter() + 6.0
    nxt = time.perf_counter()
    while time.perf_counter() < t_end:
        fn()
        nxt += 1 / 30
        time.sleep(max(0.0, nxt - time.perf_counter()))
    th.join()
    util[name] = {k[4:]: v for k, v in box.items() if k.startswith("own:")}
    print("busy", name, util[name], flush=True)
out["device_busy_pct_30hz"] = util

rows = []
for rnd in range(3):
    for name, fn in PATHS.items():
        s = measure(fn)
        rows.append({"round": rnd, "path": name, **s})
        print(rnd, name, s["p50"], s["p95"], s["p99"], "cpu", s["cpu_ms_per_call"], flush=True)
out["rounds"] = rows
out["summary"] = {}
for name in PATHS:
    rs = [r for r in rows if r["path"] == name]
    out["summary"][name] = {q: round(float(np.median([r[q] for r in rs])), 2) for q in ("p50", "p95", "p99", "cpu_ms_per_call")}
out["load_after"] = load_snapshot()
save("04d_crop_options.json", out)
for k, v in out["summary"].items():
    print(k, v)
