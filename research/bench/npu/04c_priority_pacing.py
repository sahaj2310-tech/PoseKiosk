"""Step 3c: GPU vs NPU latency for the landmark model under the PC's background load, in one process and interleaved:
back-to-back vs paced at 30 Hz (the camera rate: the device idles between frames), at normal and at HIGH process
priority (the product engine raises its own priority through posekiosk.platform.win.tune_process). Separates CPU
scheduling starvation (fixed by priority) from device clock / power effects (not fixed by priority).
Output: research/results/npu/04c_priority_pacing.json
"""
from __future__ import annotations

import time

import numpy as np
import openvino as ov
import psutil

from common import H, W, B, env_info, lm_xml, load_replay, load_snapshot, pct, save
from graphs import build_crop_landmarks

LAT = {"PERFORMANCE_HINT": "LATENCY"}
core = ov.Core()
fr = load_replay()["two_people"]
tensor = np.asarray(fr.data).reshape(1, H * 3 // 2, W, 1)
rois = [B.Roi(620, 640, 760, 0.05), B.Roi(1300, 640, 760, -0.05)]
grids = [B.sampling_grid(r, W, H) for r in rois]
gpu = core.compile_model(B.build_fused_landmarks(core, lm_xml("full"), H, W), "GPU", LAT)
npu = core.compile_model(str(lm_xml("full")), "NPU", LAT)
crop = core.compile_model(build_crop_landmarks(core, H, W, 1), "CPU", LAT)
g_reqs = [gpu.create_infer_request() for _ in range(2)]
n_reqs = [npu.create_infer_request() for _ in range(2)]
c_reqs = [crop.create_infer_request() for _ in range(2)]
for cr, g in zip(c_reqs, grids):
    cr.infer({"frame": tensor, "grid0": g})
x_npu = [cr.get_output_tensor(0).data.copy() for cr in c_reqs]


def gpu_two():
    for rq, g in zip(g_reqs, grids):
        rq.start_async({"frame": tensor, "grid": g})
    for rq in g_reqs:
        rq.wait()


def npu_two():  # inputs already cropped: the NPU part alone
    for rq, x in zip(n_reqs, x_npu):
        rq.start_async({0: x})
    for rq in n_reqs:
        rq.wait()


def npu_two_with_crop():  # what the product would do per frame: CPU crop graph + NPU
    for cr, rq, g in zip(c_reqs, n_reqs, grids):
        cr.infer({"frame": tensor, "grid0": g})
        rq.set_input_tensor(cr.get_output_tensor(0))
        rq.start_async()
    for rq in n_reqs:
        rq.wait()


def measure(fn, n, paced):
    for _ in range(10):
        fn()
    ts, nxt = [], time.perf_counter()
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
        if paced:
            nxt += 1 / 30
            time.sleep(max(0.0, nxt - time.perf_counter()))
    return pct(ts)


proc = psutil.Process()
out: dict = {"env": env_info(core), "load_before": load_snapshot(), "rounds": []}
for rnd in range(3):
    for prio_name, prio in (("normal", psutil.NORMAL_PRIORITY_CLASS), ("high", psutil.HIGH_PRIORITY_CLASS)):
        proc.nice(prio)
        for paced in (False, True):
            for name, fn in (("gpu_fused_2p", gpu_two), ("npu_2p", npu_two), ("cpucrop+npu_2p", npu_two_with_crop)):
                s = measure(fn, 150, paced)
                row = {"round": rnd, "priority": prio_name, "paced30": paced, "path": name, **{k: s[k] for k in ("p50", "p95", "p99")}}
                out["rounds"].append(row)
                print(row, flush=True)
proc.nice(psutil.NORMAL_PRIORITY_CLASS)
out["load_after"] = load_snapshot()
summary = {}
for r in out["rounds"]:
    summary.setdefault(f"{r['path']}|{r['priority']}|{'paced30' if r['paced30'] else 'b2b'}", []).append(r)
out["summary"] = {k: {q: round(float(np.median([x[q] for x in v])), 2) for q in ("p50", "p95", "p99")} for k, v in summary.items()}
save("04c_priority_pacing.json", out)
for k, v in out["summary"].items():
    print(k, v)
