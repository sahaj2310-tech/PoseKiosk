"""Step 3b: why is the GPU fused landmark graph slow inside the product-like loop? Isolate the factors one at a time:
sync vs 2 async requests, fresh grid per call vs reused grid, other models compiled in the same process (NPU, CPU crop
graphs), and paced (30 Hz) vs back-to-back calls. Output: research/results/npu/04b_gpu_diag.json
"""
from __future__ import annotations

import time

import numpy as np
import openvino as ov

from common import DET_XML, H, W, B, env_info, lm_xml, load_replay, load_snapshot, pct, save
from graphs import build_crop_detector, build_crop_landmarks

LAT = {"PERFORMANCE_HINT": "LATENCY"}
core = ov.Core()
fr = load_replay()["two_people"]
tensor = np.asarray(fr.data).reshape(1, H * 3 // 2, W, 1)
rois = [B.Roi(620, 640, 760, 0.05), B.Roi(1300, 640, 760, -0.05)]
grids = [B.sampling_grid(r, W, H) for r in rois]
out: dict = {"env": env_info(core), "load": load_snapshot(), "cases": {}}

lm = core.compile_model(B.build_fused_landmarks(core, lm_xml("full"), H, W), "GPU", LAT)
reqs = [lm.create_infer_request() for _ in range(2)]


def measure(name, fn, n=150, paced=False):
    for _ in range(10):
        fn()
    ts = []
    nxt = time.perf_counter()
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
        if paced:
            nxt += 1 / 30
            time.sleep(max(0.0, nxt - time.perf_counter()))
    out["cases"][name] = pct(ts)
    print(name, out["cases"][name]["p50"], out["cases"][name]["p95"], flush=True)


def one_sync():
    reqs[0].infer({"frame": tensor, "grid": grids[0]})


def two_async(fresh_grid=False):
    for rq, roi, g in zip(reqs, rois, grids):
        rq.start_async({"frame": tensor, "grid": B.sampling_grid(roi, W, H) if fresh_grid else g})
    for rq in reqs:
        rq.wait()


def two_sync():
    for rq, g in zip(reqs, grids):
        rq.infer({"frame": tensor, "grid": g})


measure("only_gpu/1_sync", one_sync)
measure("only_gpu/2_sync", two_sync)
measure("only_gpu/2_async", two_async)
measure("only_gpu/2_async_fresh_grid", lambda: two_async(True))
measure("only_gpu/2_async_paced30", two_async, paced=True)
measure("only_gpu/1_sync_paced30", one_sync, paced=True)
# now compile the other models of the product-like loop in the same process
others = [core.compile_model(str(DET_XML), "NPU", LAT), core.compile_model(str(lm_xml("full")), "NPU", LAT)]
measure("with_npu_models/2_async", two_async)
others += [core.compile_model(build_crop_detector(core, H, W, 3), "CPU", LAT),
           core.compile_model(build_crop_landmarks(core, H, W, 1), "CPU", LAT)]
measure("with_cpu_crop_models/2_async", two_async)
cr = others[-1].create_infer_request()
cr.infer({"frame": tensor, "grid0": grids[0]})
measure("after_cpu_crop_ran/2_async", two_async)
measure("after_cpu_crop_ran/2_async_paced30", two_async, paced=True)
det = core.compile_model(B.build_fused_detector(core, DET_XML, H, W), "GPU", LAT)
measure("with_fused_det/2_async", two_async)
measure("with_fused_det/2_async_paced30", two_async, paced=True)
out["load_after"] = load_snapshot()
save("04b_gpu_diag.json", out)
