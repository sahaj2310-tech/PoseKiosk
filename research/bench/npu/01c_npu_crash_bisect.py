"""Step 0c: which part of the NV12 graphs crashes the NPU (ZE_RESULT_ERROR_DEVICE_LOST)?

Small graphs, one child process each: NV12 colour conversion alone, u8 / f32 RGB frames with Slice + Interpolate,
Interpolate alone, at full and small frame sizes. Output: research/results/npu/01c_npu_crash_bisect.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np

from common import DET_XML, B, env_info, save


def build(core, kind: str):
    import openvino as ov
    import openvino.opset13 as ops
    from openvino.preprocess import ColorFormat, PrePostProcessor

    def i64(v):
        return ops.constant(np.array(v, dtype=np.int64))

    def det_tail(x_nchw, net):
        s = ops.transpose(x_nchw, i64([0, 2, 3, 1]))
        s = ops.add(ops.multiply(s, ops.constant(np.array(1 / 127.5, np.float32))), ops.constant(np.array(-1.0, np.float32)))
        p = net.get_parameters()[0]
        for t in list(p.output(0).get_target_inputs()):
            t.replace_source_output(s.output(0))
        return [r.input_value(0) for r in net.get_results()]

    def interp(x, size):
        return ops.interpolate(x, i64([size, size]), "linear_onnx", "sizes", axes=i64([2, 3]),
                               coordinate_transformation_mode="half_pixel")

    if kind.startswith("nv12_mean"):  # NV12 -> RGB -> mean: colour conversion alone
        h, w = (1080, 1920) if kind.endswith("full") else (224, 224)
        f = ops.parameter([1, h, w, 3], ov.Type.f32, name="frame")
        m = ov.Model([ops.reduce_mean(f, i64([1, 2]), True)], [f], "nv12_mean")
        ppp = PrePostProcessor(m)
        ppp.input("frame").tensor().set_element_type(ov.Type.u8).set_color_format(ColorFormat.NV12_SINGLE_PLANE)
        ppp.input("frame").preprocess().convert_color(ColorFormat.RGB).convert_element_type(ov.Type.f32)
        return ppp.build(), {"frame": np.full((1, h * 3 // 2, w, 1), 128, np.uint8)}
    if kind.startswith("f32_mean"):
        h, w = (1080, 1920) if kind.endswith("full") else (224, 224)
        f = ops.parameter([1, h, w, 3], ov.Type.f32, name="frame")
        return ov.Model([ops.reduce_mean(f, i64([1, 2]), True)], [f], "f32_mean"), {"frame": np.ones((1, h, w, 3), np.float32)}
    if kind.startswith("u8_mean"):
        h, w = (1080, 1920) if kind.endswith("full") else (224, 224)
        f = ops.parameter([1, h, w, 3], ov.Type.u8, name="frame")
        y = ops.convert(f, ov.Type.f32)
        return ov.Model([ops.reduce_mean(y, i64([1, 2]), True)], [f], "u8_mean"), {"frame": np.ones((1, h, w, 3), np.uint8)}
    if kind == "f32_interp_det_1080":  # 1080x1080 f32 tile -> Interpolate 224 -> detector
        net = core.read_model(str(DET_XML))
        f = ops.parameter([1, 1080, 1080, 3], ov.Type.f32, name="frame")
        x = interp(ops.transpose(f, i64([0, 3, 1, 2])), 224)
        return ov.Model(det_tail(x, net), [f], "f32_interp_det"), {"frame": np.full((1, 1080, 1080, 3), 100, np.float32)}
    if kind == "f32_interp_det_448":
        net = core.read_model(str(DET_XML))
        f = ops.parameter([1, 448, 448, 3], ov.Type.f32, name="frame")
        x = interp(ops.transpose(f, i64([0, 3, 1, 2])), 224)
        return ov.Model(det_tail(x, net), [f], "f32_interp_det448"), {"frame": np.full((1, 448, 448, 3), 100, np.float32)}
    if kind == "f32_slice_det_full":  # 1080p f32 frame -> Slice 224 window (no resize) -> detector
        net = core.read_model(str(DET_XML))
        f = ops.parameter([1, 1080, 1920, 3], ov.Type.f32, name="frame")
        x = ops.slice(ops.transpose(f, i64([0, 3, 1, 2])), i64([0, 0]), i64([224, 224]), i64([1, 1]), i64([2, 3]))
        return ov.Model(det_tail(x, net), [f], "f32_slice_det"), {"frame": np.full((1, 1080, 1920, 3), 100, np.float32)}
    if kind == "f32_det_input_scale":  # plain detector with the normalisation folded in (f32 0..255 input)
        net = core.read_model(str(DET_XML))
        f = ops.parameter([1, 224, 224, 3], ov.Type.f32, name="frame")
        return ov.Model(det_tail(ops.transpose(f, i64([0, 3, 1, 2])), net), [f], "det_scaled"), \
            {"frame": np.full((1, 224, 224, 3), 100, np.float32)}
    if kind == "u8_det_input":  # plain detector, u8 NHWC input converted on the device
        net = core.read_model(str(DET_XML))
        f = ops.parameter([1, 224, 224, 3], ov.Type.u8, name="frame")
        x = ops.transpose(ops.convert(f, ov.Type.f32), i64([0, 3, 1, 2]))
        return ov.Model(det_tail(x, net), [f], "det_u8"), {"frame": np.full((1, 224, 224, 3), 100, np.uint8)}
    raise ValueError(kind)


def child(kind: str) -> dict:
    import openvino as ov

    core = ov.Core()
    rec: dict = {"kind": kind}
    model, feed = build(core, kind)
    t0 = time.perf_counter()
    try:
        c = core.compile_model(model, "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    except Exception as exc:  # noqa: BLE001
        rec["compile_error"] = " | ".join(l.strip() for l in str(exc).splitlines() if l.strip())[-300:]
        return rec
    rec["compile_s"] = round(time.perf_counter() - t0, 2)
    req = c.create_infer_request()
    try:
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            req.infer(feed)
            ts.append((time.perf_counter() - t0) * 1e3)
        rec["ok"] = True
        rec["ms_median"] = round(float(np.median(ts)), 3)
        # compare with CPU
        cpu = core.compile_model(model, "CPU")
        rc = cpu.create_infer_request()
        rc.infer(feed)
        a, b = req.get_output_tensor(0).data.ravel(), rc.get_output_tensor(0).data.ravel()
        rec["rel_err_vs_cpu"] = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))
    except Exception as exc:  # noqa: BLE001
        rec["ok"] = False
        rec["error"] = " | ".join(l.strip() for l in str(exc).splitlines() if l.strip())[-200:]
    return rec


def run(args, timeout=180.0) -> dict:
    try:
        p = subprocess.run([sys.executable, "-u", __file__, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout {timeout} s"}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": f"child exit {p.returncode}", "stderr_tail": (p.stderr or "").strip().splitlines()[-5:]}


def main() -> None:
    kinds = ["f32_mean_small", "u8_mean_small", "nv12_mean_small", "f32_mean_full", "u8_mean_full", "nv12_mean_full",
             "f32_det_input_scale", "u8_det_input", "f32_slice_det_full", "f32_interp_det_448", "f32_interp_det_1080"]
    out = {"env": env_info(), "runs": []}
    for k in kinds:
        rec = run(["child", k])
        out["runs"].append(rec)
        print(json.dumps(rec), flush=True)
    save("01c_npu_crash_bisect.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        print("RESULT " + json.dumps(child(sys.argv[2]), default=str), flush=True)
    else:
        main()
