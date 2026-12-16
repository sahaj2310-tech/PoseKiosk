"""Shared helpers of the NPU study (research/notes/R_npu_study.md).

Inputs are only the local replay frames ``research/tmp/replay/*.npy`` (NV12 1920x1080 camera frames, gitignored; never
copied anywhere) and synthetic images. Results are numbers only, written as JSON to ``research/results/npu``.
The product module ``posekiosk.perception.blazepose`` is imported read-only for its decoders, crop maths and fused graphs.
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from posekiosk.perception import blazepose as B  # noqa: E402
from posekiosk.perception.imaging import Frame  # noqa: E402

MODELS = ROOT / "models" / "ov"
REPLAY = ROOT / "research" / "tmp" / "replay"
RESULTS = ROOT / "research" / "results" / "npu"
TMP = ROOT / "research" / "tmp" / "npu"
W, H = 1920, 1080
DET_XML = MODELS / "blazepose_detector.xml"


def lm_xml(variant: str = "full") -> pathlib.Path:
    return MODELS / f"blazepose_{variant}_landmarks.xml"


def load_replay() -> dict[str, Frame]:
    """The replay frames as product ``Frame`` objects (NV12)."""
    out = {}
    for p in sorted(REPLAY.glob("*.npy")):
        data = np.ascontiguousarray(np.load(str(p)).reshape(-1), dtype=np.uint8)
        if data.size == W * H * 3 // 2:
            out[p.stem] = Frame("nv12", data, W, H)
    if not out:
        raise SystemExit(f"no replay frames in {REPLAY}")
    return out


def nv12_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB [H, W, 3] -> NV12 buffer (BT.601 limited range, the inverse of posekiosk.perception.imaging)."""
    rgb = rgb.astype(np.float32)
    yy = np.clip(0.257 * rgb[..., 0] + 0.504 * rgb[..., 1] + 0.098 * rgb[..., 2] + 16, 0, 255).astype(np.uint8)
    sub = rgb[::2, ::2]
    u = np.clip(-0.148 * sub[..., 0] - 0.291 * sub[..., 1] + 0.439 * sub[..., 2] + 128, 0, 255).astype(np.uint8)
    v = np.clip(0.439 * sub[..., 0] - 0.368 * sub[..., 1] - 0.071 * sub[..., 2] + 128, 0, 255).astype(np.uint8)
    return np.concatenate((yy.reshape(-1), np.stack((u, v), -1).reshape(-1)))


# --------------------------------------------------------------------------------------------- device configurations
#: Precision variants per device. The CPU FP32 entry is the reference of every parity test.
VARIANTS: dict[str, tuple[str, dict]] = {
    "CPU-f32": ("CPU", {"INFERENCE_PRECISION_HINT": "f32"}),
    "CPU-bf16": ("CPU", {"INFERENCE_PRECISION_HINT": "bf16"}),
    "CPU-f16": ("CPU", {"INFERENCE_PRECISION_HINT": "f16"}),
    "GPU-f16": ("GPU", {"INFERENCE_PRECISION_HINT": "f16"}),
    "GPU-f32": ("GPU", {"INFERENCE_PRECISION_HINT": "f32"}),
    "NPU-default": ("NPU", {}),
    "NPU-f16": ("NPU", {"INFERENCE_PRECISION_HINT": "f16"}),
    "NPU-f32": ("NPU", {"INFERENCE_PRECISION_HINT": "f32"}),
    "NPU-i8": ("NPU", {"INFERENCE_PRECISION_HINT": "i8"}),
    "NPU-turbo": ("NPU", {"NPU_TURBO": True}),
    "NPU-opt0": ("NPU", {"NPU_COMPILATION_MODE_PARAMS": "optimization-level=0"}),
    "NPU-hiprec": ("NPU", {"NPU_COMPILATION_MODE_PARAMS":
                           "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,ReduceSum,Add,Multiply,"
                           "Divide,Sigmoid,Exp,Softmax"}),
}


def compile_model(core, model, device: str, extra: dict | None = None, hint: str = "LATENCY"):
    cfg = {"PERFORMANCE_HINT": hint}
    cfg.update(extra or {})
    return core.compile_model(model, device, cfg)


def run_once(req, feed) -> list[np.ndarray]:
    req.infer(feed)
    n = len(req.model_outputs) if hasattr(req, "model_outputs") else len(req.outputs)
    return [req.get_output_tensor(k).data.copy() for k in range(n)]


# -------------------------------------------------------------------------------------------------------- statistics
def pct(values, qs=(50, 95, 99)) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    out = {"n": int(a.size), "mean": round(float(a.mean()), 6), "max": round(float(a.max()), 6)}
    for q in qs:
        out[f"p{q}"] = round(float(np.percentile(a, q)), 6)
    return out


def mem() -> dict:
    import psutil

    mi = psutil.Process().memory_info()
    return {"rss_mb": round(mi.rss / 2**20, 1), "private_mb": round(getattr(mi, "private", mi.vms) / 2**20, 1)}


def load_snapshot() -> dict:
    """System load while a measurement ran: other agents run test suites on this PC at the same time."""
    import psutil

    others = []
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] != me and (p.info["name"] or "").lower().startswith("python"):
                cmd = " ".join(p.info["cmdline"] or [])
                others.append("pytest" if "pytest" in cmd else ("keep_awake" if "keep_awake" in cmd else
                              ("posekiosk.app" if "posekiosk.app" in cmd else ("posekiosk.engine" if "posekiosk.engine" in cmd else "python"))))
        except Exception:  # noqa: BLE001
            pass
    return {"cpu_percent_1s": psutil.cpu_percent(interval=1.0), "other_python": sorted(others),
            "mem_used_pct": psutil.virtual_memory().percent}


def env_info(core=None) -> dict:
    import openvino as ov

    core = core or ov.Core()
    info = {"openvino": ov.__version__, "python": sys.version.split()[0], "platform": platform.platform(),
            "devices": {}}
    for d in core.available_devices:
        rec = {"name": core.get_property(d, "FULL_DEVICE_NAME")}
        for key in ("NPU_DRIVER_VERSION", "NPU_COMPILER_VERSION", "DEVICE_ARCHITECTURE", "NPU_DEVICE_TOTAL_MEM_SIZE",
                    "GPU_DEVICE_TOTAL_MEM_SIZE", "OPTIMIZATION_CAPABILITIES", "NPU_COMPILER_TYPE", "NPU_MAX_TILES"):
            try:
                v = core.get_property(d, key)
                rec[key] = v if isinstance(v, (int, float, str, bool)) else [str(x) for x in v]
            except Exception:  # noqa: BLE001
                pass
        info["devices"][d] = rec
    return info


def save(name: str, obj: dict) -> pathlib.Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")
    print("saved", path)
    return path


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pathlib.Path):
        return str(o)
    return str(o)


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1e3


__all__ = ["ROOT", "MODELS", "REPLAY", "RESULTS", "TMP", "W", "H", "DET_XML", "lm_xml", "load_replay", "nv12_from_rgb",
           "VARIANTS", "compile_model", "run_once", "pct", "mem", "load_snapshot", "env_info", "save", "Timer", "B",
           "Frame"]
