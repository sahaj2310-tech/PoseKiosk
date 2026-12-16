"""Step 4: soak of the NPU path (default 32 minutes): errors, device loss, latency drift, memory growth, silent drift.

Child process (so that a native crash is recorded, not lost):
* NPU thread, paced at 120 Hz (4x the product frame rate; unpaced it starves the GPU thread of the GIL): per iteration the landmark model for two people (2 async requests) and, every
  15th iteration, the detector on 3 tiles (3 async requests) - both models on the NPU, the multi-model pattern of the
  published device-lost reports. Inputs cycle through 12 real crops from the replay frames (+ 6 detector tiles).
* GPU thread, paced at 30 Hz: the product's fused landmark graph for two people (rendering-like concurrent GPU load
  and the warm standby).
* Every 20 s every NPU output kind is checked against its CPU FP32 reference (decoded landmark pixels, detector
  logits) to catch silent corruption.
* Once a minute a JSON line: inferences, errors, latency percentiles per model, process memory, NPU allocation,
  CPU load. Keep-awake via SetThreadExecutionState for the duration.
Output: research/results/npu/05_soak.jsonl (per minute) and 05_soak.json (summary).
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import threading
import time

import numpy as np

from common import DET_XML, H, RESULTS, W, B, env_info, lm_xml, load_replay, mem, pct, save

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "child" else 32.0


def child(minutes: str) -> None:
    import openvino as ov
    import psutil

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    dur = float(minutes) * 60.0
    core = ov.Core()
    frames = load_replay()
    lm_npu = core.compile_model(str(lm_xml("full")), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    det_npu = core.compile_model(str(DET_XML), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    lm_ref = core.compile_model(str(lm_xml("full")), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    det_ref = core.compile_model(str(DET_XML), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    lm_gpu = core.compile_model(B.build_fused_landmarks(core, lm_xml("full"), H, W), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    # inputs: 12 landmark crops (people of the replay frames, jittered) + 6 detector tiles, with CPU FP32 references
    lm_inputs, det_inputs = [], []
    rr = lm_ref.create_infer_request()
    dr = det_ref.create_infer_request()
    anchors = B.ssd_anchors()
    for name, fr in frames.items():
        for x0, y0, side in B.detection_tiles(W, H):
            k = side / 224
            x = (fr.warp(np.array([[k, 0, x0], [0, k, y0]], np.float32), 224, 224, replicate=False) / 127.5 - 1)[None].astype(np.float32)
            dr.infer({0: x})
            det_inputs.append((x, dr.get_output_tensor(0).data.copy(), dr.get_output_tensor(1).data.copy()))
            sc, bx, kp = B.decode_detections(det_inputs[-1][1], det_inputs[-1][2], anchors, 0.5)
            for s_, b_, k_ in B.weighted_nms(sc, bx, kp) if sc.size else []:
                c = k_[0] * side + np.array([x0, y0])
                sp = k_[1] * side + np.array([x0, y0])
                base = B.Roi.from_points(c, sp)
                for j, (dx, rot) in enumerate(((0.0, 0.0), (0.04, 0.1), (-0.04, -0.1), (0.02, 0.0))):
                    roi = B.Roi(base.cx + dx * base.size, base.cy, base.size, base.rotation + rot)
                    xi = (fr.warp(roi.matrix(256), 256, 256) / 255.0)[None].astype(np.float32)
                    rr.infer({0: xi})
                    ref = B.decode_landmarks(*(rr.get_output_tensor(q).data for q in (0, 1, 3, 4)), roi)
                    lm_inputs.append((xi, roi, ref))
    lm_inputs = lm_inputs[:12] if len(lm_inputs) >= 12 else lm_inputs
    det_inputs = det_inputs[:6]
    two = frames.get("two_people") or next(iter(frames.values()))
    tensor = np.asarray(two.data).reshape(1, H * 3 // 2, W, 1)
    gpu_rois = [r for _, r, _ in lm_inputs[:2]]

    lock = threading.Lock()
    stats = {"lm_ms": [], "det_ms": [], "gpu_ms": [], "lm_n": 0, "det_n": 0, "gpu_n": 0, "errors": [],
             "parity": []}
    stop = threading.Event()
    npu_dead = threading.Event()
    T0 = time.perf_counter()

    def npu_loop():
        lreqs = [lm_npu.create_infer_request() for _ in range(2)]
        dreqs = [det_npu.create_infer_request() for _ in range(3)]
        it = 0
        next_parity = time.perf_counter() + 20.0
        period = 1.0 / 120.0  # 4x the product rate: a stress test that still leaves the GIL to the GPU thread
        nxt = time.perf_counter()
        while not stop.is_set():
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))
            try:
                t0 = time.perf_counter()
                batch = [lm_inputs[(2 * it + j) % len(lm_inputs)] for j in range(2)]
                for rq, (x, _, _) in zip(lreqs, batch):
                    rq.start_async({0: x})
                for rq in lreqs:
                    if not rq.wait_for(2000):
                        raise TimeoutError("NPU landmark request did not finish within 2 s")
                lm_ms = (time.perf_counter() - t0) * 1e3
                det_ms = None
                if it % 15 == 0:
                    t1 = time.perf_counter()
                    for rq, (x, _, _) in zip(dreqs, det_inputs[(it // 15) % 2 * 3:(it // 15) % 2 * 3 + 3]):
                        rq.start_async({0: x})
                    for rq in dreqs:
                        if not rq.wait_for(2000):
                            raise TimeoutError("NPU detector request did not finish within 2 s")
                    det_ms = (time.perf_counter() - t1) * 1e3
                if time.perf_counter() >= next_parity:
                    next_parity += 20.0
                    worst_px, worst_logit = 0.0, 0.0
                    rq = lreqs[0]
                    for x, roi, ref in lm_inputs:
                        rq.infer({0: x})
                        got = B.decode_landmarks(*(rq.get_output_tensor(q).data for q in (0, 1, 3, 4)), roi)
                        vis = ref.visibility[:33] > 0.5
                        worst_px = max(worst_px, float(np.linalg.norm(got.xy[:33] - ref.xy[:33], axis=1)[vis].max()))
                    rq = dreqs[0]
                    for x, rb, rs in det_inputs:
                        rq.infer({0: x})
                        worst_logit = max(worst_logit, float(np.abs(rq.get_output_tensor(1).data - rs).max()))
                    with lock:
                        stats["parity"].append({"t": round(time.perf_counter() - T0, 1), "lm_px_max": round(worst_px, 4),
                                                "det_logit_max": round(worst_logit, 4)})
                with lock:
                    stats["lm_ms"].append(lm_ms)
                    stats["lm_n"] += 2
                    if det_ms is not None:
                        stats["det_ms"].append(det_ms)
                        stats["det_n"] += 3
                it += 1
            except Exception as exc:  # noqa: BLE001
                with lock:
                    stats["errors"].append({"t": round(time.perf_counter() - T0, 2), "where": "npu",
                                            "error": " | ".join(l.strip() for l in str(exc).splitlines() if l.strip())[-300:]})
                npu_dead.set()
                return  # never touch the NPU requests again (a later call can crash the process)

    def gpu_loop():
        rq = [lm_gpu.create_infer_request() for _ in range(2)]
        period = 1.0 / 30.0
        nxt = time.perf_counter()
        while not stop.is_set():
            try:
                t0 = time.perf_counter()
                for r, roi in zip(rq, gpu_rois):
                    r.start_async({"frame": tensor, "grid": B.sampling_grid(roi, W, H)})
                for r in rq:
                    r.wait()
                with lock:
                    stats["gpu_ms"].append((time.perf_counter() - t0) * 1e3)
                    stats["gpu_n"] += 2
            except Exception as exc:  # noqa: BLE001
                with lock:
                    stats["errors"].append({"t": round(time.perf_counter() - T0, 2), "where": "gpu", "error": str(exc)[-300:]})
                time.sleep(1.0)
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    proc = psutil.Process()
    log_path = RESULTS / "05_soak.jsonl"
    log_path.write_text("", encoding="utf-8")
    threads = [threading.Thread(target=npu_loop, daemon=True), threading.Thread(target=gpu_loop, daemon=True)]
    for t in threads:
        t.start()
    minute = 0
    psutil.cpu_percent(None)
    summary_rows = []
    while time.perf_counter() - T0 < dur:
        time.sleep(max(0.0, (minute + 1) * 60.0 - (time.perf_counter() - T0)))
        minute += 1
        with lock:
            snap = {k: (list(v) if isinstance(v, list) else v) for k, v in stats.items()}
            stats["lm_ms"].clear()
            stats["det_ms"].clear()
            stats["gpu_ms"].clear()
        mi = proc.memory_info()
        row = {"minute": minute, "t": round(time.perf_counter() - T0, 1), "npu_landmark_inferences": snap["lm_n"],
               "npu_detector_inferences": snap["det_n"], "gpu_inferences": snap["gpu_n"],
               "lm2_ms": pct(snap["lm_ms"]), "det3_ms": pct(snap["det_ms"]), "gpu2_ms": pct(snap["gpu_ms"]),
               "errors_total": len(snap["errors"]), "npu_dead": npu_dead.is_set(),
               "rss_mb": round(mi.rss / 2**20, 1), "private_mb": round(mi.private / 2**20, 1),
               "cpu_percent": psutil.cpu_percent(None), "parity_last": snap["parity"][-1] if snap["parity"] else None}
        try:
            row["npu_alloc_mb"] = round(int(core.get_property("NPU", "NPU_DEVICE_ALLOC_MEM_SIZE")) / 2**20, 1) \
                if not npu_dead.is_set() else None
        except Exception:  # noqa: BLE001
            pass
        summary_rows.append(row)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("minute", "npu_landmark_inferences", "errors_total", "rss_mb", "cpu_percent")}),
              flush=True)
    stop.set()
    for t in threads:
        t.join(timeout=5)
    with lock:
        result = {"minutes": float(minutes), "errors": stats["errors"], "parity": stats["parity"],
                  "lm_inputs": len(lm_inputs), "det_inputs": len(det_inputs),
                  "totals": {"npu_landmark": stats["lm_n"], "npu_detector": stats["det_n"], "gpu": stats["gpu_n"]}}
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    print("RESULT " + json.dumps(result), flush=True)


def main() -> None:
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-u", __file__, "child", str(MINUTES)], capture_output=True, text=True,
                       timeout=MINUTES * 60 + 900)
    res = next((json.loads(l[7:]) for l in reversed(p.stdout.splitlines()) if l.startswith("RESULT ")), None)
    rows = [json.loads(l) for l in (RESULTS / "05_soak.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {"env": env_info(), "exit_code": p.returncode, "wall_s": round(time.perf_counter() - t0, 1),
           "crashed": res is None, "result": res, "stderr_tail": (p.stderr or "").splitlines()[-5:]}
    if rows:
        first, last = rows[0], rows[-1]
        out["drift"] = {
            "lm2_p50_first_last": [first["lm2_ms"].get("p50"), last["lm2_ms"].get("p50")],
            "lm2_p99_first_last": [first["lm2_ms"].get("p99"), last["lm2_ms"].get("p99")],
            "rss_mb_first_last": [first["rss_mb"], last["rss_mb"]],
            "private_mb_first_last": [first["private_mb"], last["private_mb"]],
            "rss_slope_mb_per_min": round(float(np.polyfit([r["minute"] for r in rows], [r["rss_mb"] for r in rows], 1)[0]), 3)
            if len(rows) > 2 else None,
            "private_slope_mb_per_min": round(float(np.polyfit([r["minute"] for r in rows], [r["private_mb"] for r in rows], 1)[0]), 3)
            if len(rows) > 2 else None,
            "lm2_p50_by_minute": [r["lm2_ms"].get("p50") for r in rows],
            "cpu_percent_by_minute": [r["cpu_percent"] for r in rows],
        }
    save("05_soak.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(sys.argv[2])
    else:
        main()
