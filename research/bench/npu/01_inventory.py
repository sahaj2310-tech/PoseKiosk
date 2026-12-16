"""Step 0: what the NPU plugin accepts. For every precision / compiler variant of common.VARIANTS and both models:
compile time, accepted or not, the precision the compiled model reports, and a quick relative error on a random
probe against CPU FP32. Then the fused graphs: GridSample (product) and Slice + Interpolate tiles (this study).

Every trial runs in its own child process (a native abort in one trial must not take the others with it).
Output: research/results/npu/01_inventory.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np

from common import DET_XML, VARIANTS, H, W, B, compile_model, env_info, lm_xml, mem, save

MODELS = {"detector": DET_XML, "landmarks_full": lm_xml("full")}


def child_variant(label: str, name: str) -> dict:
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(MODELS[label]))
    ref_c = compile_model(core, model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    shape = [int(d) for d in ref_c.inputs[0].get_shape()]
    x = np.random.default_rng(1234).uniform(-1.0, 1.0, size=shape).astype(np.float32)

    def outputs(c):
        req = c.create_infer_request()
        req.infer({0: x})
        return [req.get_output_tensor(k).data.copy() for k in range(len(c.outputs))]

    ref = outputs(ref_c)
    dev, extra = VARIANTS[name]
    rec: dict = {"device": dev, "config": extra}
    t0 = time.perf_counter()
    try:
        c = compile_model(core, model, dev, extra)
    except Exception as exc:  # noqa: BLE001
        rec["compile_s"] = round(time.perf_counter() - t0, 3)
        rec["error"] = "compile: " + _msg(exc)
        return rec
    rec["compile_s"] = round(time.perf_counter() - t0, 3)
    for key in ("INFERENCE_PRECISION_HINT", "EXECUTION_DEVICES", "OPTIMAL_NUMBER_OF_INFER_REQUESTS",
                "NPU_COMPILATION_MODE_PARAMS", "NPU_TURBO"):
        try:
            v = c.get_property(key)
            rec[key] = v if isinstance(v, (int, float, str, bool)) else str(v)
        except Exception:  # noqa: BLE001
            pass
    try:
        got = outputs(c)
    except Exception as exc:  # noqa: BLE001
        rec["error"] = "infer: " + _msg(exc)
        return rec
    ignore = B.LANDMARK_SELFTEST_IGNORE if len(got) == 5 else frozenset()
    ok, errs = B.compare_outputs(got, ref, tol=0.05, ignore=ignore)
    rec["probe_rel_err"] = [round(e, 6) for e in errs]
    rec["probe_ok"] = ok
    rec["nan"] = bool(any(np.isnan(g).any() for g in got))
    rec["memory"] = mem()
    return rec


def child_fused(name: str, dev: str) -> dict:
    import openvino as ov

    from graphs import build_rgb_batch_detector, build_tile_detector

    core = ov.Core()
    tiles = B.detection_tiles(W, H)
    make = {
        "gridsample_detector": lambda: B.build_fused_detector(core, DET_XML, H, W),
        "gridsample_landmarks": lambda: B.build_fused_landmarks(core, lm_xml("full"), H, W),
        "tile_detector_batch3": lambda: build_tile_detector(core, DET_XML, H, W, tiles, batch=True),
        "tile_detector_single": lambda: build_tile_detector(core, DET_XML, H, W, tiles[:1], batch=True),
        "rgb_detector_batch3": lambda: build_rgb_batch_detector(core, DET_XML, 3),
    }[name]
    rec: dict = {}
    t0 = time.perf_counter()
    try:
        c = compile_model(core, make(), dev)
        rec["compile_s"] = round(time.perf_counter() - t0, 3)
        rec["inputs"] = [f"{i.get_any_name()}:{i.get_element_type()}{list(i.get_shape())}" for i in c.inputs]
    except Exception as exc:  # noqa: BLE001
        rec["compile_s"] = round(time.perf_counter() - t0, 3)
        rec["error"] = _msg(exc)
    return rec


def _msg(exc: Exception) -> str:
    lines = [l.strip() for l in str(exc).strip().splitlines() if l.strip()]
    return (" | ".join(lines))[-500:] if lines else repr(exc)


def run_child(args: list[str], timeout: float = 300.0) -> dict:
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-u", __file__, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"child timed out after {timeout:.0f} s"}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    tail = (p.stderr or p.stdout).strip().splitlines()[-6:]
    return {"error": f"child exit {p.returncode} after {time.perf_counter() - t0:.1f} s", "stderr_tail": tail}


def main() -> None:
    out: dict = {"env": env_info(), "models": {}, "fused": {}, "tiles": B.detection_tiles(W, H)}
    for label in MODELS:
        out["models"][label] = {}
        for name in VARIANTS:
            rec = run_child(["variant", label, name])
            out["models"][label][name] = rec
            print(label, name, {k: v for k, v in rec.items() if k != "config"}, flush=True)
    for name in ("gridsample_detector", "gridsample_landmarks", "tile_detector_batch3", "tile_detector_single",
                 "rgb_detector_batch3"):
        for dev in ("NPU", "GPU", "CPU"):
            rec = run_child(["fused", name, dev])
            out["fused"][f"{name}@{dev}"] = rec
            print(name, dev, rec, flush=True)
    save("01_inventory.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("variant", "fused"):
        fn = child_variant if sys.argv[1] == "variant" else child_fused
        print("RESULT " + json.dumps(fn(sys.argv[2], sys.argv[3]), default=str), flush=True)
    else:
        main()
