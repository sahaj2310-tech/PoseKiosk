"""Step 2: latency p50/p95/p99, throughput, first-compile time, NPU/CPU blob cache (never a GPU cache), memory.

Every configuration runs in a fresh child process (cold compile, isolated memory numbers).
* lat    - plain network: cold compile, 400 synchronous inferences (after 30 warm-up), async throughput with
           1/2/4 requests (AsyncInferQueue, 3 s each), process memory before / after compile / after inference
* fused  - the product's GPU NV12 graphs (GridSample) for comparison
* cache  - CACHE_DIR on NPU and CPU: cold compile (writes the blob), then three warm loads in new processes, each
           compared bit for bit with a fresh (uncached) compile and with CPU FP32
* prep   - CPU cost of what the NPU path needs on the host: NumPy NV12 warps (224 tile, 256 ROI), grids, decoding
Output: research/results/npu/03_latency.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

import numpy as np

from common import DET_XML, H, TMP, VARIANTS, W, B, Frame, env_info, lm_xml, load_replay, load_snapshot, mem, pct, save

CFG = {"CPU-f32": ("CPU", {"INFERENCE_PRECISION_HINT": "f32"}), "GPU-f16": ("GPU", {}), "NPU-f16": ("NPU", {}),
       "NPU-turbo": ("NPU", {"NPU_TURBO": True})}


def model_path(name: str):
    return DET_XML if name == "det" else lm_xml(name.split("_")[1])


def feed_for(name: str, rng) -> np.ndarray:
    if name == "det":
        return rng.uniform(-1, 1, (1, 224, 224, 3)).astype(np.float32)
    return rng.uniform(0, 1, (1, 256, 256, 3)).astype(np.float32)


def child_lat(name: str, cfg: str) -> dict:
    import openvino as ov

    dev, extra = CFG[cfg]
    rec: dict = {"model": name, "config": cfg, "mem_start": mem()}
    t0 = time.perf_counter()
    core = ov.Core()
    rec["core_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    c = core.compile_model(str(model_path(name)), dev, {"PERFORMANCE_HINT": "LATENCY", **extra})
    rec["first_compile_s"] = round(time.perf_counter() - t0, 3)
    rec["mem_compiled"] = mem()
    rng = np.random.default_rng(5)
    x = feed_for(name, rng)
    req = c.create_infer_request()
    t0 = time.perf_counter()
    req.infer({0: x})
    rec["first_infer_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
    for _ in range(30):
        req.infer({0: x})
    ts = []
    for _ in range(400):
        t0 = time.perf_counter()
        req.infer({0: x})
        ts.append((time.perf_counter() - t0) * 1e3)
    rec["sync_ms"] = pct(ts)
    rec["mem_after_infer"] = mem()
    thr = {}
    for n in (1, 2, 4):
        q = ov.AsyncInferQueue(c, n)
        done = [0]
        q.set_callback(lambda r, u: done.__setitem__(0, done[0] + 1))
        t_end = time.perf_counter() + 3.0
        t0 = time.perf_counter()
        while time.perf_counter() < t_end:
            q.start_async({0: x})
        q.wait_all()
        thr[str(n)] = round(done[0] / (time.perf_counter() - t0), 1)
        del q
    rec["async_ips"] = thr
    for key in ("OPTIMAL_NUMBER_OF_INFER_REQUESTS", "INFERENCE_PRECISION_HINT", "NUM_STREAMS"):
        try:
            rec[key] = str(c.get_property(key))
        except Exception:  # noqa: BLE001
            pass
    if dev == "NPU":
        try:
            rec["NPU_DEVICE_ALLOC_MEM_SIZE"] = int(core.get_property("NPU", "NPU_DEVICE_ALLOC_MEM_SIZE"))
        except Exception:  # noqa: BLE001
            pass
    if dev == "GPU":
        try:
            rec["GPU_MEMORY_STATISTICS"] = {k: int(v) for k, v in dict(c.get_property("GPU_MEMORY_STATISTICS")).items()}
        except Exception:  # noqa: BLE001
            pass
    return rec


def child_fused(name: str) -> dict:
    import openvino as ov

    core = ov.Core()
    rec: dict = {"model": f"fused_{name}", "config": "GPU-f16", "mem_start": mem()}
    model = B.build_fused_detector(core, DET_XML, H, W) if name == "det" else B.build_fused_landmarks(core, lm_xml("full"), H, W)
    t0 = time.perf_counter()
    c = core.compile_model(model, "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    rec["first_compile_s"] = round(time.perf_counter() - t0, 3)
    rec["mem_compiled"] = mem()
    fr = next(iter(load_replay().values()))
    tensor = np.asarray(fr.data).reshape(1, H * 3 // 2, W, 1)
    size = B.DETECTOR_SIZE if name == "det" else B.LANDMARK_SIZE
    roi = B.Roi(W * 0.5, H * 0.5, H * 0.8, 0.1)
    feed = {"frame": tensor, "grid": B.sampling_grid(roi, W, H, size)}
    req = c.create_infer_request()
    for _ in range(30):
        req.infer(feed)
    ts = []
    for _ in range(400):
        t0 = time.perf_counter()
        req.infer(feed)
        ts.append((time.perf_counter() - t0) * 1e3)
    rec["sync_ms"] = pct(ts)
    rec["mem_after_infer"] = mem()
    return rec


def child_cache(name: str, dev: str, cache_dir: str, fresh_too: str) -> dict:
    import openvino as ov

    rec: dict = {"model": name, "device": dev}
    core = ov.Core()
    core.set_property({"CACHE_DIR": cache_dir}) if dev != "GPU" else None  # never a GPU cache
    t0 = time.perf_counter()
    c = core.compile_model(str(model_path(name)), dev, {"PERFORMANCE_HINT": "LATENCY"})
    rec["compile_s"] = round(time.perf_counter() - t0, 3)
    try:
        rec["LOADED_FROM_CACHE"] = bool(c.get_property("LOADED_FROM_CACHE"))
    except Exception:  # noqa: BLE001
        pass
    x = feed_for(name, np.random.default_rng(11))
    r = c.create_infer_request()
    r.infer({0: x})
    got = [r.get_output_tensor(k).data.copy() for k in range(len(c.outputs))]
    if fresh_too == "1":
        plain = ov.Core()
        f = plain.compile_model(str(model_path(name)), dev, {"PERFORMANCE_HINT": "LATENCY"})
        rf = f.create_infer_request()
        rf.infer({0: x})
        fresh = [rf.get_output_tensor(k).data.copy() for k in range(len(f.outputs))]
        rec["bitwise_equal_to_fresh"] = bool(all(np.array_equal(a, b) for a, b in zip(got, fresh)))
        rec["max_abs_diff_to_fresh"] = float(max(np.abs(a - b).max() for a, b in zip(got, fresh)))
    cpu = core.compile_model(str(model_path(name)), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    rc = cpu.create_infer_request()
    rc.infer({0: x})
    ref = [rc.get_output_tensor(k).data.copy() for k in range(len(cpu.outputs))]
    ignore = B.LANDMARK_SELFTEST_IGNORE if len(ref) == 5 else frozenset()
    ok, errs = B.compare_outputs(got, ref, ignore=ignore)
    rec["selftest_vs_cpu_ok"] = ok
    rec["rel_err_vs_cpu"] = [round(e, 6) for e in errs]
    return rec


def child_prep() -> dict:
    frames = load_replay()
    fr = frames.get("two_people") or next(iter(frames.values()))
    rec: dict = {}
    tiles = B.detection_tiles(W, H)

    def t(fn, n=60):
        fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        return pct(ts)

    x0, y0, side = tiles[0]
    k = side / B.DETECTOR_SIZE
    m = np.array([[k, 0.0, x0], [0.0, k, y0]], dtype=np.float32)
    rec["warp_tile_224_ms"] = t(lambda: (fr.warp(m, 224, 224, replicate=False, fill=0.0) / 127.5 - 1.0)[None].astype(np.float32))
    roi = B.Roi(960, 600, 700, 0.15)
    rec["warp_roi_256_ms"] = t(lambda: (fr.warp(roi.matrix(256), 256, 256, replicate=True) / 255.0)[None].astype(np.float32))
    rec["grid_256_ms"] = t(lambda: B.sampling_grid(roi, W, H))
    rec["grid_224_ms"] = t(lambda: B.sampling_grid(B.Roi(x0 + side / 2, y0 + side / 2, side, 0.0), W, H, 224))
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 1, (1, 195)).astype(np.float32)
    heat = rng.normal(-3, 1, (1, 64, 64, 39)).astype(np.float32)
    world = rng.normal(0, 0.3, (1, 117)).astype(np.float32)
    flag = np.array([[0.99]], np.float32)
    rec["decode_landmarks_ms"] = t(lambda: B.decode_landmarks(raw, flag, heat, world, roi, True))
    anchors = B.ssd_anchors()
    rb = rng.normal(0, 5, (1, 2254, 12)).astype(np.float32)
    rs = rng.normal(-6, 2, (1, 2254, 1)).astype(np.float32)
    rec["decode_detector_ms"] = t(lambda: B.decode_detections(rb, rs, anchors, 0.5))
    return rec


def run(args, timeout=300.0) -> dict:
    try:
        p = subprocess.run([sys.executable, "-u", __file__, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout {timeout} s", "args": args}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": f"child exit {p.returncode}", "args": args, "stderr_tail": (p.stderr or "").strip().splitlines()[-5:]}


def main() -> None:
    out: dict = {"env": env_info(), "load_before": load_snapshot(), "lat": [], "fused": [], "cache": [], "prep": None}
    out["prep"] = run(["prep"])
    print("prep", json.dumps(out["prep"]), flush=True)
    for name in ("det", "lm_full", "lm_lite", "lm_heavy"):
        for cfg in CFG:
            rec = run(["lat", name, cfg])
            out["lat"].append(rec)
            print(json.dumps({k: rec.get(k) for k in ("model", "config", "first_compile_s", "first_infer_ms", "sync_ms",
                                                       "async_ips", "mem_compiled", "error")}), flush=True)
    for name in ("det", "lm"):
        rec = run(["fused", name])
        out["fused"].append(rec)
        print(json.dumps(rec), flush=True)
    for dev in ("NPU", "CPU"):
        for name in ("det", "lm_full"):
            cache_dir = TMP / f"cache_{dev}_{name}_{int(time.time())}"
            shutil.rmtree(cache_dir, ignore_errors=True)
            cache_dir.mkdir(parents=True)
            seq = [run(["cache", name, dev, str(cache_dir), "0"])]
            seq += [run(["cache", name, dev, str(cache_dir), "1"]) for _ in range(3)]
            blob_mb = sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file()) / 2**20
            entry = {"model": name, "device": dev, "runs": seq, "blob_mb": round(blob_mb, 2)}
            out["cache"].append(entry)
            print(json.dumps(entry), flush=True)
            shutil.rmtree(cache_dir, ignore_errors=True)
    out["load_after"] = load_snapshot()
    save("03_latency.json", out)


if __name__ == "__main__":
    import os

    if os.environ.get("NPU_STUDY_PRIORITY") == "high":  # as the product engine (posekiosk.platform.win ROLE_PLANS)
        import psutil

        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    if len(sys.argv) > 1 and sys.argv[1] in ("lat", "fused", "cache", "prep"):
        fn = {"lat": child_lat, "fused": child_fused, "cache": child_cache, "prep": child_prep}[sys.argv[1]]
        print("RESULT " + json.dumps(fn(*sys.argv[2:]), default=str), flush=True)
    else:
        main()
