"""Step 4b: what happens when the NPU fails, and can the engine continue on the GPU without restarting?

Fault injector: a real one, not a mock - an NV12-input graph run on the NPU reliably hangs it
(ZE_RESULT_ERROR_DEVICE_LOST, 01b/01c). Scenario in one child process ("victim"), as an engine would see it:
  1. NPU detector + NPU landmarks (crops prepared by an OpenVINO CPU crop graph) and a warm GPU standby (the
     product's fused graphs) are compiled; 60 normal frames on the NPU.
  2. Fault: the NV12 graph on the NPU. Time until the exception; also an async request with wait_for(timeout) to see
     whether a hang is reported as an exception or as a timeout.
  3. The previously healthy NPU models: do they still run? (time to the error)
  4. Warm fallback: switch to the GPU standby, 60 frames, first-frame time after the switch, parity vs CPU.
  5. Cold fallback: compile the landmark model for the GPU after the fault (stall length).
  6. In-process NPU recovery: same Core, new Core.
Plus: a bystander process using the NPU while the victim crashes it (does a device loss in one process take down
the others?), and a fresh process afterwards (is the NPU usable again without a reboot?).
Output: research/results/npu/06_fallback.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np

from common import DET_XML, H, W, B, env_info, lm_xml, load_replay, save
from graphs import build_crop_landmarks


def _msg(exc: BaseException) -> str:
    lines = [l.strip() for l in str(exc).splitlines() if l.strip()]
    return (" | ".join(lines))[-260:] if lines else repr(exc)


def victim(order: str = "npu_first") -> dict:
    """``order``: what is tried first after the fault - npu_first (old NPU requests), gpu_first (fallback, then the
    rest), release (drop every NPU object, then fall back)."""
    import gc

    import openvino as ov

    log: dict = {"steps": []}

    def step(name, **kw):
        kw["step"] = name
        kw["t"] = round(time.perf_counter() - T0, 3)
        log["steps"].append(kw)
        print(json.dumps(kw), flush=True)

    T0 = time.perf_counter()
    core = ov.Core()
    fr = load_replay().get("two_people")
    tensor = np.asarray(fr.data).reshape(1, H * 3 // 2, W, 1)
    det_npu = core.compile_model(str(DET_XML), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    lm_npu = core.compile_model(str(lm_xml("full")), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    crop_cpu = core.compile_model(build_crop_landmarks(core, H, W), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    lm_gpu_fused = core.compile_model(B.build_fused_landmarks(core, lm_xml("full"), H, W), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    lm_cpu_ref = core.compile_model(str(lm_xml("full")), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    r_det, r_lm, r_crop, r_gpu, r_ref = (c.create_infer_request() for c in (det_npu, lm_npu, crop_cpu, lm_gpu_fused, lm_cpu_ref))
    step("compiled")
    roi = B.Roi(700, 560, 820, 0.05)
    grid = B.sampling_grid(roi, W, H)

    def npu_frame():
        r_crop.infer({"frame": tensor, "grid0": grid})
        x = r_crop.get_output_tensor(0)
        r_lm.set_input_tensor(x)
        r_lm.infer()
        r_det.infer({0: np.zeros((1, 224, 224, 3), np.float32)})
        return B.decode_landmarks(*(r_lm.get_output_tensor(k).data for k in (0, 1, 3, 4)), roi)

    def gpu_frame():
        r_gpu.infer({"frame": tensor, "grid": grid})
        return B.decode_landmarks(*(r_gpu.get_output_tensor(k).data for k in (0, 1, 3, 4)), roi)

    r_crop.infer({"frame": tensor, "grid0": grid})
    r_ref.infer({0: r_crop.get_output_tensor(0).data.copy()})
    ref = B.decode_landmarks(*(r_ref.get_output_tensor(k).data for k in (0, 1, 3, 4)), roi)
    ts = []
    for _ in range(60):
        t0 = time.perf_counter()
        res = npu_frame()
        ts.append((time.perf_counter() - t0) * 1e3)
    step("npu_normal", frames=60, ms_median=round(float(np.median(ts)), 2),
         px_err_vs_cpu=round(float(np.abs(res.xy[:33] - ref.xy[:33]).max()), 3))

    # ---- fault
    bad = core.compile_model(B.build_fused_detector(core, DET_XML, H, W), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    rb = bad.create_infer_request()
    feed = {"frame": tensor, "grid": B.sampling_grid(B.Roi(540, 540, 1080, 0.0), W, H, 224)}
    t0 = time.perf_counter()
    rb.start_async(feed)
    try:
        done = rb.wait_for(500)  # ms
        step("fault_async_wait_for_500ms", returned=bool(done), ms=round((time.perf_counter() - t0) * 1e3, 1))
        if not done:
            t1 = time.perf_counter()
            rb.wait()
            step("fault_async_wait", ok=True, ms=round((time.perf_counter() - t1) * 1e3, 1))
    except Exception as exc:  # noqa: BLE001
        step("fault_async_raised", ms=round((time.perf_counter() - t0) * 1e3, 1), error=_msg(exc))

    def old_npu():
        for name, fn in (("npu_landmarks_after_fault", lambda: (r_lm.infer({0: np.zeros((1, 256, 256, 3), np.float32)}))),
                         ("npu_detector_after_fault", lambda: r_det.infer({0: np.zeros((1, 224, 224, 3), np.float32)}))):
            step(name + "_attempt")
            t0 = time.perf_counter()
            try:
                fn()
                step(name, ok=True, ms=round((time.perf_counter() - t0) * 1e3, 1))
            except Exception as exc:  # noqa: BLE001
                step(name, ok=False, ms=round((time.perf_counter() - t0) * 1e3, 1), error=_msg(exc))

    if order == "release":
        step("release_npu_objects_attempt")
        t0 = time.perf_counter()
        del rb, bad
        r_det = r_lm = None  # noqa: F841
        del det_npu, lm_npu
        gc.collect()
        step("release_npu_objects", ok=True, ms=round((time.perf_counter() - t0) * 1e3, 1))
    elif order == "npu_first":
        old_npu()
    log["order"] = order

    # ---- warm fallback to the GPU standby
    t0 = time.perf_counter()
    res = gpu_frame()
    first = (time.perf_counter() - t0) * 1e3
    ts = []
    for _ in range(60):
        t1 = time.perf_counter()
        res = gpu_frame()
        ts.append((time.perf_counter() - t1) * 1e3)
    step("gpu_warm_fallback", first_frame_ms=round(first, 2), ms_median=round(float(np.median(ts)), 2),
         px_err_vs_cpu=round(float(np.abs(res.xy[:33] - ref.xy[:33]).max()), 3), presence=round(res.score, 3))

    # ---- cold fallback: compile now
    t0 = time.perf_counter()
    g2 = core.compile_model(str(lm_xml("full")), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    g2.create_infer_request().infer({0: np.zeros((1, 256, 256, 3), np.float32)})
    step("gpu_cold_fallback_compile", s=round(time.perf_counter() - t0, 2))

    if order == "gpu_first":
        old_npu()
    # ---- in-process NPU recovery
    for label, mk in (("npu_recover_same_core", lambda: core), ("npu_recover_new_core", lambda: ov.Core())):
        t0 = time.perf_counter()
        try:
            c = mk().compile_model(str(DET_XML), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
            c.create_infer_request().infer({0: np.zeros((1, 224, 224, 3), np.float32)})
            step(label, ok=True, s=round(time.perf_counter() - t0, 2))
        except Exception as exc:  # noqa: BLE001
            step(label, ok=False, s=round(time.perf_counter() - t0, 2), error=_msg(exc))
    try:
        core2 = ov.Core()
        step("npu_listed_after_fault", available=list(core2.available_devices))
    except Exception as exc:  # noqa: BLE001
        step("npu_listed_after_fault", error=_msg(exc))
    return log


def bystander(seconds: str) -> dict:
    """Another NPU client: runs the plain landmark model continuously and logs errors."""
    import openvino as ov

    core = ov.Core()
    c = core.compile_model(str(lm_xml("full")), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    r = c.create_infer_request()
    x = np.random.default_rng(3).uniform(0, 1, (1, 256, 256, 3)).astype(np.float32)
    t_end = time.perf_counter() + float(seconds)
    n_ok, errors, first_err_t = 0, [], None
    T0 = time.perf_counter()
    while time.perf_counter() < t_end:
        try:
            r.infer({0: x})
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            if first_err_t is None:
                first_err_t = round(time.perf_counter() - T0, 3)
            errors.append(_msg(exc)[-120:])
            if len(errors) > 5:
                break
            time.sleep(0.2)
    return {"ok_inferences": n_ok, "errors": len(errors), "first_error_t": first_err_t, "error_sample": errors[:2]}


def fresh() -> dict:
    import openvino as ov

    core = ov.Core()
    t0 = time.perf_counter()
    c = core.compile_model(str(DET_XML), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    r = c.create_infer_request()
    x = np.random.default_rng(1).uniform(-1, 1, (1, 224, 224, 3)).astype(np.float32)
    r.infer({0: x})
    ref = core.compile_model(str(DET_XML), "CPU").create_infer_request()
    ref.infer({0: x})
    ok, errs = B.compare_outputs([r.get_output_tensor(k).data for k in range(2)],
                                 [ref.get_output_tensor(k).data for k in range(2)])
    return {"ok": True, "s": round(time.perf_counter() - t0, 2), "selftest_ok": ok, "rel_err": errs}


def main() -> None:
    out: dict = {"env": env_info()}
    by = subprocess.Popen([sys.executable, "-u", __file__, "bystander", "120"], stdout=subprocess.PIPE, text=True)
    time.sleep(8.0)  # bystander compiles and runs
    out["victims"] = {}
    for order in ("npu_first", "gpu_first", "release"):
        t0 = time.perf_counter()
        v = subprocess.run([sys.executable, "-u", __file__, "victim", order], capture_output=True, text=True, timeout=300)
        steps = [json.loads(l) for l in v.stdout.splitlines() if l.startswith("{")]
        out["victims"][order] = {"exit_code": v.returncode, "wall_s": round(time.perf_counter() - t0, 1),
                                 "crashed": not any(l.startswith("RESULT ") for l in v.stdout.splitlines()),
                                 "steps": steps, "stderr_tail": (v.stderr or "").splitlines()[-3:]}
        print(order, "exit", v.returncode, "last step", steps[-1]["step"] if steps else None, flush=True)
    bo, _ = by.communicate(timeout=120)
    out["bystander"] = next((json.loads(l[7:]) for l in reversed(bo.splitlines()) if l.startswith("RESULT ")),
                            {"error": "no result"})
    f = subprocess.run([sys.executable, "-u", __file__, "fresh"], capture_output=True, text=True, timeout=120)
    out["fresh_process_after"] = next((json.loads(l[7:]) for l in reversed(f.stdout.splitlines()) if l.startswith("RESULT ")),
                                      {"error": f"exit {f.returncode}", "stderr_tail": (f.stderr or "").splitlines()[-5:]})
    print(json.dumps(out["bystander"]), "\n", json.dumps(out["fresh_process_after"]))
    save("06_fallback.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("victim", "bystander", "fresh"):
        fn = {"victim": victim, "bystander": bystander, "fresh": fresh}[sys.argv[1]]
        print("RESULT " + json.dumps(fn(*sys.argv[2:]), default=str), flush=True)
    else:
        main()
