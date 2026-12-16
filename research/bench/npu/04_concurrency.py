"""Step 3: concurrency as the product would run it - one pipeline thread at the engine's HIGH priority class, 30
frames/s, two people, landmarks every frame and the 3-tile detector every 15th frame (the tracker detects every
0.5 s while it has room for more people).

Configurations (detector / landmarks; how the NPU gets its input crops):
  gpu_fused         - today's product: fused NV12 graphs on the GPU for both models
  det_npu_gpucrop   - detector on the NPU, crops by the plane-wise crop graph on the GPU (f32); landmarks fused GPU
  lm_npu_gpucrop    - landmarks on the NPU (GPU f32 plane crops); detector fused GPU
  all_npu_gpucrop   - both networks on the NPU, all crops by the GPU f32 plane crop graph   (recommended)
  all_npu_cpucrop   - both networks on the NPU, crops by the plane-wise crop graph on the CPU (no GPU work at all)
  all_npu_numpy     - both networks on the NPU, crops by the product's NumPy warp (the existing non-fused code path)
Each runs SECONDS; the whole set runs twice: alone, then while the kiosk app renders on the same iGPU
(python -m posekiosk.app --sim course --preview, stopped afterwards). Per configuration: frame time p50/p95/p99 for
tracking and detection frames, late frames, process CPU per frame, this process's GPU / NPU busy %, and the app's
GPU busy %. Earlier runs at normal priority: 04_concurrency_run{1,2,3}_*.json.
Output: research/results/npu/04_concurrency.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import openvino as ov
import psutil

from common import DET_XML, H, ROOT, TMP, W, B, env_info, lm_xml, load_replay, load_snapshot, mem, pct, save
from graphs import build_crop_planes

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
LAT = {"PERFORMANCE_HINT": "LATENCY"}
F32 = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}
psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)  # as posekiosk.platform.win ROLE_PLANS["engine"]
core = ov.Core()
fr = load_replay()["two_people"]
tensor4 = np.asarray(fr.data).reshape(1, H * 3 // 2, W, 1)
tensor3 = np.asarray(fr.data).reshape(1, H * 3 // 2, W)
tiles = B.detection_tiles(W, H)
anchors = B.ssd_anchors()

t0 = time.perf_counter()
C = {
    "det_gpu": core.compile_model(B.build_fused_detector(core, DET_XML, H, W), "GPU", LAT),
    "lm_gpu": core.compile_model(B.build_fused_landmarks(core, lm_xml("full"), H, W), "GPU", LAT),
    "det_npu": core.compile_model(str(DET_XML), "NPU", LAT),
    "lm_npu": core.compile_model(str(lm_xml("full")), "NPU", LAT),
    "crop_lm_gpu": core.compile_model(build_crop_planes(core, H, W, 256, 1 / 255, 0.0), "GPU", F32),
    "crop_det_gpu": core.compile_model(build_crop_planes(core, H, W, 224, 1 / 127.5, -1.0), "GPU", F32),
    "crop_lm_cpu": core.compile_model(build_crop_planes(core, H, W, 256, 1 / 255, 0.0), "CPU", LAT),
    "crop_det_cpu": core.compile_model(build_crop_planes(core, H, W, 224, 1 / 127.5, -1.0), "CPU", LAT),
}
compile_s = round(time.perf_counter() - t0, 1)
R = {k: [c.create_infer_request() for _ in range(3)] for k, c in C.items()}

# the two people: CPU reference detection on the frame
ref = core.compile_model(str(DET_XML), "CPU").create_infer_request()
found = []
for x0, y0, side in tiles:
    k = side / 224
    x = (fr.warp(np.array([[k, 0, x0], [0, k, y0]], np.float32), 224, 224, replicate=False) / 127.5 - 1)[None].astype(np.float32)
    ref.infer({0: x})
    sc, bx, kp = B.decode_detections(ref.get_output_tensor(0).data, ref.get_output_tensor(1).data, anchors, 0.5)
    if sc.size:
        found.append((sc, bx * side + np.array([x0, y0, x0, y0]), kp * side + np.array([x0, y0])))
dets = B.weighted_nms(np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found]),
                      np.concatenate([f[2] for f in found]), 0.3, 4)
ROIS = [B.Roi.from_points(kp[0], kp[1]) for _, _, kp in dets][:2]
assert len(ROIS) == 2, f"expected two people, found {len(ROIS)}"
TILE_GRIDS = [B.sampling_grid(B.Roi(x0 + s / 2, y0 + s / 2, s, 0.0), W, H, 224) for x0, y0, s in tiles]


def decode_lm(req, roi):
    return B.decode_landmarks(*(req.get_output_tensor(q).data for q in (0, 1, 3, 4)), roi)


def finish_det(reqs):
    for rq in reqs:
        rq.wait()
    for rq in reqs:
        B.decode_detections(rq.get_output_tensor(0).data, rq.get_output_tensor(1).data, anchors, 0.5)


def det_gpu_fused():
    reqs = R["det_gpu"]
    for rq, g in zip(reqs, TILE_GRIDS):
        rq.start_async({"frame": tensor4, "grid": g})
    finish_det(reqs)


def det_npu(crop: str):
    reqs = R["det_npu"]
    for i, rq in enumerate(reqs):
        if crop == "numpy":
            x0, y0, s = tiles[i]
            k = s / 224
            rq.start_async({0: (fr.warp(np.array([[k, 0, x0], [0, k, y0]], np.float32), 224, 224, replicate=False)
                                / 127.5 - 1)[None].astype(np.float32)})
            continue
        cr = R[f"crop_det_{crop}"][i]
        cr.infer({"nv12": tensor3, "grid": TILE_GRIDS[i]})
        rq.set_input_tensor(cr.get_output_tensor(0))
        rq.start_async()
    finish_det(reqs)


def lm_gpu_fused():
    reqs = R["lm_gpu"][:2]
    for rq, roi in zip(reqs, ROIS):
        rq.start_async({"frame": tensor4, "grid": B.sampling_grid(roi, W, H)})
    for rq, roi in zip(reqs, ROIS):
        rq.wait()
        decode_lm(rq, roi)


def lm_npu(crop: str):
    reqs = R["lm_npu"][:2]
    for i, (rq, roi) in enumerate(zip(reqs, ROIS)):
        if crop == "numpy":
            rq.start_async({0: (fr.warp(roi.matrix(256), 256, 256) / 255.0)[None].astype(np.float32)})
            continue
        cr = R[f"crop_lm_{crop}"][i]
        cr.infer({"nv12": tensor3, "grid": B.sampling_grid(roi, W, H)})
        rq.set_input_tensor(cr.get_output_tensor(0))
        rq.start_async()
    for rq, roi in zip(reqs, ROIS):
        rq.wait()
        decode_lm(rq, roi)


CONFIGS = {
    "gpu_fused": lambda det: (lm_gpu_fused(), det and det_gpu_fused()),
    "det_npu_gpucrop": lambda det: (lm_gpu_fused(), det and det_npu("gpu")),
    "lm_npu_gpucrop": lambda det: (lm_npu("gpu"), det and det_gpu_fused()),
    "all_npu_gpucrop": lambda det: (lm_npu("gpu"), det and det_npu("gpu")),
    "all_npu_cpucrop": lambda det: (lm_npu("cpu"), det and det_npu("cpu")),
    "all_npu_numpy": lambda det: (lm_npu("numpy"), det and det_npu("numpy")),
}
UTIL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "util_counters.py")


def run_config(name: str, seconds: float, app_pid: int | None) -> dict:
    fn = CONFIGS[name]
    for i in range(10):
        fn(i % 5 == 0)
    util_proc = subprocess.Popen([sys.executable, UTIL, "4", str(os.getpid())], stdout=subprocess.PIPE, text=True)
    app_util = subprocess.Popen([sys.executable, UTIL, "4", str(app_pid)], stdout=subprocess.PIPE, text=True) if app_pid else None
    period = 1.0 / 30.0
    track_ms, det_ms, late = [], [], 0
    cpu0, wall0 = time.process_time(), time.perf_counter()
    nxt = time.perf_counter()
    i = 0
    while time.perf_counter() - wall0 < seconds:
        det = i % 15 == 0
        t0 = time.perf_counter()
        fn(det)
        (det_ms if det else track_ms).append((time.perf_counter() - t0) * 1e3)
        i += 1
        nxt += period
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            late += 1
            nxt = time.perf_counter()
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    try:
        util_box = json.loads(util_proc.communicate(timeout=60)[0].strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        util_box = {"error": str(exc)}
    res = {"frames": i, "fps": round(i / wall, 1), "late_frames": late, "track_ms": pct(track_ms), "detect_ms": pct(det_ms),
           "cpu_ms_per_frame": round(cpu / max(i, 1) * 1e3, 2),
           "own_busy": {k[4:]: v for k, v in util_box.items() if k.startswith("own:")},
           "all_busy": {k: v for k, v in util_box.items() if not k.startswith("own:")}, "mem": mem()}
    if app_util is not None:
        try:
            a = json.loads(app_util.communicate(timeout=60)[0].strip().splitlines()[-1])
            res["app_busy"] = {k[4:]: v for k, v in a.items() if k.startswith("own:")}
        except Exception as exc:  # noqa: BLE001
            res["app_busy"] = {"error": str(exc)}
    return res


def start_app() -> subprocess.Popen:
    data = TMP / "app_data"
    data.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([sys.executable, "-m", "posekiosk.app", "--sim", "course", "--preview", "--mute",
                             "--data-dir", str(data), "--exit-after", "900"], cwd=str(ROOT),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def app_python_pid(launcher: subprocess.Popen) -> int:
    """The venv launcher starts the real interpreter as a child: that child owns the GPU work."""
    try:
        kids = psutil.Process(launcher.pid).children(recursive=True)
        return kids[0].pid if kids else launcher.pid
    except Exception:  # noqa: BLE001
        return launcher.pid


def stop_app(app: subprocess.Popen) -> bool:
    try:
        kids = psutil.Process(app.pid).children(recursive=True)
    except Exception:  # noqa: BLE001
        kids = []
    for p in kids:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    app.terminate()
    try:
        app.wait(timeout=10)
    except subprocess.TimeoutExpired:
        app.kill()
    for p in kids:
        try:
            p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
    return app.poll() is not None and not any(p.is_running() for p in kids)


def main() -> None:
    out: dict = {"env": env_info(core), "priority": "HIGH", "compile_s": compile_s, "seconds": SECONDS,
                 "people": len(ROIS), "roi_sizes": [round(r.size) for r in ROIS], "phases": {}}
    for phase in ("alone", "with_app"):
        app, app_pid = None, None
        if phase == "with_app":
            app = start_app()
            time.sleep(15.0)
            app_pid = app_python_pid(app)
            out["app_running"] = app.poll() is None
        out["phases"][phase] = {"load": load_snapshot(), "configs": {}}
        try:
            for name in CONFIGS:
                res = run_config(name, SECONDS, app_pid)
                out["phases"][phase]["configs"][name] = res
                print(phase, name, json.dumps({k: res[k] for k in ("fps", "late_frames", "cpu_ms_per_frame")}),
                      "track", res["track_ms"].get("p50"), res["track_ms"].get("p95"), res["track_ms"].get("p99"),
                      "detect", res["detect_ms"].get("p50"), res["detect_ms"].get("p95"), "own", json.dumps(res["own_busy"]),
                      "app", json.dumps(res.get("app_busy")), flush=True)
        finally:
            if app is not None:
                out["app_stopped"] = stop_app(app)
    save("04_concurrency.json", out)


if __name__ == "__main__":
    main()
