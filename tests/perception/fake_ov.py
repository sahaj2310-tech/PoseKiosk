"""A fake OpenVINO core for BlazePose tests without hardware or model files.

``FakeCore`` behaves like ``openvino.Core`` as far as ``posekiosk.perception.blazepose`` uses it: ``read_model``,
``compile_model`` (any device of ``available_devices``), compiled models with ``inputs`` / ``outputs`` /
``create_infer_request`` / ``get_property``, and requests with ``infer``, ``start_async``, ``wait``, ``wait_for``,
``set_input_tensor`` and ``get_output_tensor``. The "networks" are small deterministic functions of their input, the
same on every device, so self-tests and parity checks pass unless a test breaks something on purpose:

* plain detector / landmark networks (``blazepose_detector.xml``, ``blazepose_*_landmarks.xml``): outputs depend on the
  mean of the input crop, so a wrong crop shows;
* fused graphs and crop graphs (``build_fused`` / ``build_crop_planes`` are patched to return ``FakeModel`` objects):
  an exact NumPy grid sampler of the NV12 frame (the convention of ``posekiosk.perception.imaging``), then the network.

The NPU behaves like the real one in the ways that matter (research/notes/R_npu_study.md 5.2):

* a fused, NV12 or crop graph compiled for the NPU compiles, then loses the device on its first inference;
* ``npu.fail_after(n, mode)`` makes the n-th later NPU ``wait_for`` raise ``ZE_RESULT_ERROR_DEVICE_LOST`` (``"raise"``)
  or return False (``"timeout"``) and loses the device (waiting on for that request returns False again without
  touching the device), or return False once on a healthy device (``"stall"``: a transient stall);
* once lost, **every** call on any NPU object is counted in ``npu.calls_after_loss`` (the real process would abort
  with 0xC0000409) and raises; a new ``compile_model`` for the NPU fails, and the NPU is no longer listed.

The model cache (``CACHE_DIR`` in a ``compile_model`` config) behaves like OpenVINO's for plain networks: the first
compile writes a read-only blob (``<net>_<device>.blob``, content ``<net>``; OpenVINO's blobs are read-only too), later
compiles read it (``LOADED_FROM_CACHE``) and close it. A blob can be damaged on purpose: content ``landmarks`` under the
detector's name (or the reverse) loads the other network (as a swapped cache entry does), ``wrong`` loads a network
whose outputs are off by half.
"""
from __future__ import annotations

import os
import pathlib
import stat

import numpy as np

from posekiosk.perception import blazepose as B
from posekiosk.perception.imaging import _bilinear_setup, _gather4, _lerp4, yuv_to_rgb

LM_OUT_SHAPES = ((1, 195), (1, 1), (1, 256, 256, 1), (1, 64, 64, 39), (1, 117))
DET_OUT_SHAPES = ((1, 2254, 12), (1, 2254, 1))


# ------------------------------------------------------------------------------------------------- reference maths
def grid_crop_rgb(nv12: np.ndarray, width: int, height: int, grid: np.ndarray, outside_fill: float | None = None
                  ) -> np.ndarray:
    """RGB 0..255 ``float32[S, S, 3]`` sampled from an NV12 frame through a GridSample grid (align_corners False,
    border padding; ``outside_fill`` replaces samples whose centre lies outside the frame) - ``Frame.warp`` exactly."""
    g = np.asarray(grid, dtype=np.float32).reshape(grid.shape[-3], grid.shape[-2], 2)
    sx = (g[..., 0] + 1.0) * (width * 0.5)
    sy = (g[..., 1] + 1.0) * (height * 0.5)
    flat = np.asarray(nv12, dtype=np.uint8).reshape(-1)
    y_plane = flat[: width * height].reshape(height, width)
    uv = flat[width * height: width * height * 3 // 2].reshape(height // 2, width // 2, 2)
    x0, x1, y0, y1, fx, fy, _ = _bilinear_setup(sx, sy, width, height, True)
    yv = _lerp4(*_gather4(y_plane.reshape(-1), width, x0, x1, y0, y1), fx.ravel(), fy.ravel())
    cx0, cx1, cy0, cy1, cfx, cfy, _ = _bilinear_setup(sx * 0.5, sy * 0.5, width // 2, height // 2, True)
    uvv = _lerp4(*_gather4(uv.reshape(-1, 2), width // 2, cx0, cx1, cy0, cy1), cfx.ravel(), cfy.ravel())
    out = yuv_to_rgb(yv, uvv[:, 0], uvv[:, 1]).reshape(g.shape[0], g.shape[1], 3).astype(np.float32)
    if outside_fill is not None:
        inside = (sx >= 0.0) & (sx < width) & (sy >= 0.0) & (sy < height)
        out[~inside] = outside_fill
    return out


def fake_landmarks(x: np.ndarray) -> list[np.ndarray]:
    """The fake landmark network: a fixed upright skeleton in the crop, nudged by the input's mean."""
    m = float(np.mean(x))
    i = np.arange(39, dtype=np.float32)
    v = np.zeros((39, 5), np.float32)
    v[:, 0] = 128.0 + 40.0 * np.cos(i) + 4.0 * m
    v[:, 1] = 128.0 + 60.0 * np.sin(i) - 3.0 * m
    v[:, 2] = 5.0 * np.sin(2 * i)
    v[:, 3] = 3.0
    v[:, 4] = 3.0
    v[B.AUX_CENTRE, :2] = (128.0 + 2.0 * m, 150.0)
    v[B.AUX_SCALE, :2] = (128.0 + 2.0 * m, 60.0)
    heat = np.full((1, 64, 64, 39), -4.0, np.float32)  # nothing reaches the refinement threshold: no refinement
    world = (0.1 * np.stack((np.cos(i), np.sin(i), np.cos(3 * i)), axis=-1) + 0.01 * m).astype(np.float32)
    return [v.reshape(1, 195), np.array([[0.97]], np.float32), np.zeros((1, 256, 256, 1), np.float32), heat,
            world.reshape(1, 117)]


def fake_detector(x: np.ndarray) -> list[np.ndarray]:
    """The fake detector: one confident person at a fixed anchor, box and keypoints nudged by the input's mean."""
    m = float(np.mean(x))
    boxes = np.zeros((1, 2254, 12), np.float32)
    scores = np.full((1, 2254, 1), -8.0, np.float32)
    k = 100  # an anchor of the first (stride 8) layer
    boxes[0, k] = (0.0, 10.0, 60.0, 150.0, 0.0, 20.0 + 4.0 * m, 0.0, -50.0, 0.0, -20.0, 0.0, -60.0)
    scores[0, k, 0] = 6.0
    return [boxes, scores]


# ------------------------------------------------------------------------------------------------------- the device
class FakeNpu:
    """State of the one fake NPU shared by every NPU object."""

    def __init__(self) -> None:
        self.lost = False
        self.loss_reason = ""
        self.inferences = 0
        self.calls_after_loss = 0
        self._fail_at: int | None = None
        self._fail_mode = "raise"
        self._waits = 0

    def fail_after(self, n: int, mode: str = "raise") -> None:
        """The ``n``-th NPU ``wait_for`` from now fails (``raise``: DEVICE_LOST; ``timeout``: returns False and the
        device is lost - that request never answers; ``stall``: returns False once, the device stays healthy and the
        request answers at the next ``wait_for``)."""
        self._fail_at = self._waits + int(n)
        self._fail_mode = mode

    def touch(self, what: str) -> None:
        if self.lost:
            self.calls_after_loss += 1
            raise RuntimeError(f"simulated abort 0xC0000409: {what} on a lost NPU")

    def lose(self, reason: str) -> None:
        self.lost = True
        self.loss_reason = reason

    def on_wait(self) -> bool:
        """Called by every NPU wait; True when the request finished normally."""
        self._waits += 1
        if self._fail_at is not None and self._waits >= self._fail_at:
            self._fail_at = None
            if self._fail_mode == "stall":
                return False
            self.lose(self._fail_mode)
            if self._fail_mode == "timeout":
                return False
            raise RuntimeError("Exception from src\\plugins\\intel_npu: ZE_RESULT_ERROR_DEVICE_LOST")
        return True


class FakeModel:
    def __init__(self, kind: str, net: str, height: int = 0, width: int = 0, out_size: int = 0,
                 scale: float = 1.0, offset: float = 0.0, fill: float | None = None) -> None:
        self.kind = kind  #: plain | fused | crop
        self.net = net  #: detector | landmarks | none
        self.height, self.width, self.out_size = height, width, out_size
        self.scale, self.offset, self.fill = scale, offset, fill

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.net}"


class _Port:
    def __init__(self, shape) -> None:
        self._shape = list(shape)

    def get_shape(self):
        return list(self._shape)


class FakeTensor:
    def __init__(self, data: np.ndarray, owner: "FakeRequest") -> None:
        self._data = data
        self._owner = owner

    @property
    def data(self) -> np.ndarray:
        self._owner._touch("tensor.data")
        return self._data


class FakeCompiled:
    def __init__(self, core: "FakeCore", model: FakeModel, device: str, config: dict, loaded_from_cache: bool = False,
                 scale: float = 1.0) -> None:
        self.core, self.model, self.device, self.config = core, model, device, dict(config or {})
        self.loaded_from_cache = loaded_from_cache
        self.scale = scale  #: factor on every output (a damaged blob: != 1)
        if model.kind == "plain":
            size = B.DETECTOR_SIZE if model.net == "detector" else B.LANDMARK_SIZE
            self.inputs = [_Port((1, size, size, 3))]
        else:
            frame = (1, model.height * 3 // 2, model.width, 1) if model.kind == "fused" else \
                (1, model.height * 3 // 2, model.width)
            self.inputs = [_Port(frame), _Port((1, model.out_size, model.out_size, 2))]
        shapes = (DET_OUT_SHAPES if model.net == "detector" else LM_OUT_SHAPES) if model.net != "none" else ((1,),)
        self.outputs = [_Port(s) for s in shapes]

    def create_infer_request(self) -> "FakeRequest":
        if B.is_npu(self.device):
            self.core.npu.touch("create_infer_request")
        req = FakeRequest(self)
        self.core.requests.append(req)
        return req

    def get_property(self, name: str):
        if B.is_npu(self.device):
            self.core.npu.touch("get_property")
        if name == "LOADED_FROM_CACHE":
            return self.loaded_from_cache
        raise RuntimeError(f"unsupported property {name}")


class FakeRequest:
    def __init__(self, compiled: FakeCompiled) -> None:
        self.compiled = compiled
        self.model = compiled.model
        self.calls = 0
        self.infers = 0
        self._input: np.ndarray | None = None
        self._outputs: list[np.ndarray] = [np.zeros(p.get_shape(), np.float32) for p in compiled.outputs]
        self._pending = False
        self._hung = False  #: an NPU wait timed out on a lost device: this request never answers

    @property
    def npu(self) -> bool:
        return B.is_npu(self.compiled.device)

    def _touch(self, what: str) -> None:
        self.calls += 1
        if self.npu:
            self.compiled.core.npu.touch(what)

    # ---------------------------------------------------------------- computation
    def _run(self, feed) -> None:
        m = self.model
        core = self.compiled.core
        if self.npu and m.kind != "plain":  # the real NPU: compiles, then the first inference kills the device
            core.npu.lose("unsafe graph")
            raise RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST (unsafe graph on the NPU)")
        if self.npu:
            core.npu.inferences += 1
        if m.kind == "plain":
            if feed is not None:
                x = feed[0] if isinstance(feed, dict) else feed
                self._input = np.asarray(x, dtype=np.float32)
            x = self._input
            self._outputs = fake_detector(x) if m.net == "detector" else fake_landmarks(x)
            if self.compiled.scale != 1.0:
                self._outputs = [o * self.compiled.scale for o in self._outputs]
            if self.npu and m.net == "landmarks" and core.npu_xy_bias:  # a numerically "wrong" NPU
                self._outputs[0] = self._outputs[0].copy()
                self._outputs[0][0, 0::5] += core.npu_xy_bias
            return
        nv12 = np.asarray(feed["nv12"] if m.kind == "crop" else feed["frame"])
        grid = np.asarray(feed["grid"])
        if m.kind == "crop":
            rgb = grid_crop_rgb(nv12, m.width, m.height, grid, m.fill)
            self._outputs = [(rgb * m.scale + m.offset)[None].astype(np.float32)]
            return
        if m.net == "detector":
            rgb = grid_crop_rgb(nv12, m.width, m.height, grid, 0.0)
            self._outputs = fake_detector((rgb / 127.5 - 1.0)[None])
        else:
            rgb = grid_crop_rgb(nv12, m.width, m.height, grid, None)
            self._outputs = fake_landmarks((rgb / 255.0)[None])

    # ---------------------------------------------------------------- the request API
    def infer(self, feed=None):
        self._touch("infer")
        self.infers += 1
        self._run(feed)
        if self.npu and not self.compiled.core.npu.on_wait():
            raise RuntimeError("infer timed out")  # a synchronous call cannot time out quietly

    def start_async(self, feed=None):
        self._touch("start_async")
        self.infers += 1
        self._run(feed)
        self._pending = True

    def wait(self):
        self._touch("wait")
        self._pending = False
        if self.npu:
            self.compiled.core.npu.on_wait()

    def wait_for(self, timeout_ms):
        assert isinstance(timeout_ms, int), "wait_for takes whole milliseconds"
        if self.npu and self._hung:
            return False  # waiting on for the same hung request is no new call into the lost device
        self._touch("wait_for")
        if self.npu:
            done = self.compiled.core.npu.on_wait()
            if not done:
                self._hung = self.compiled.core.npu.lost  # "timeout": hung for good; "stall": answers next time
                return False
        self._pending = False
        return True

    def set_input_tensor(self, tensor):
        self._touch("set_input_tensor")
        self._input = np.asarray(tensor._data if isinstance(tensor, FakeTensor) else tensor, dtype=np.float32)

    def get_output_tensor(self, k: int = 0) -> FakeTensor:
        self._touch("get_output_tensor")
        return FakeTensor(self._outputs[k], self)


class FakeCore:
    def __init__(self, devices=("CPU", "GPU", "NPU")) -> None:
        self._devices = list(devices)
        self.npu = FakeNpu()
        self.compiles: list[tuple[str, str, dict]] = []  #: (model name, device, config) of every compile_model
        self.requests: list[FakeRequest] = []
        self.properties: dict = {}
        self.npu_xy_bias = 0.0  #: added to the NPU landmark network's x outputs (crop pixels): a parity failure
        self.compile_errors: list[str] = []  #: raised (in order) by the next NPU compiles, as RuntimeError

    def npu_requests(self) -> list[FakeRequest]:
        return [r for r in self.requests if r.npu]

    @property
    def available_devices(self) -> list[str]:
        return [d for d in self._devices if not (d == "NPU" and self.npu.lost)]

    def set_property(self, props: dict) -> None:
        self.properties.update(props)

    def read_model(self, path) -> FakeModel:
        name = pathlib.Path(str(path)).name
        return FakeModel("plain", "detector" if "detector" in name else "landmarks")

    def compile_model(self, model, device: str, config: dict | None = None) -> FakeCompiled:
        if isinstance(model, (str, pathlib.Path)):
            model = self.read_model(model)
        self.compiles.append((model.name, device, dict(config or {})))
        if device not in self.available_devices:
            raise RuntimeError(f"device {device} is not available")
        if B.is_npu(device):
            self.npu.touch("compile_model")
            if self.compile_errors:
                raise RuntimeError(self.compile_errors.pop(0))
        cache = (config or {}).get("CACHE_DIR")
        if not cache or model.kind != "plain":
            return FakeCompiled(self, model, device, config or {})
        blob = pathlib.Path(cache) / f"{model.net}_{device}.blob"
        if not blob.exists() or blob.stat().st_size == 0:  # a fresh compile fills the cache
            blob.parent.mkdir(parents=True, exist_ok=True)
            if blob.exists():
                os.chmod(blob, stat.S_IREAD | stat.S_IWRITE)
            blob.write_bytes(model.net.encode())
            os.chmod(blob, stat.S_IREAD)
            return FakeCompiled(self, model, device, config or {})
        content = blob.read_bytes().decode(errors="replace")
        if content in ("detector", "landmarks") and content != model.net:  # another network's blob under this key
            return FakeCompiled(self, FakeModel("plain", content), device, config or {}, loaded_from_cache=True)
        return FakeCompiled(self, model, device, config or {}, loaded_from_cache=True,
                            scale=1.5 if content == "wrong" else 1.0)

    def npu_compiles(self) -> list[str]:
        return [name for name, dev, _ in self.compiles if B.is_npu(dev)]


def patch_graph_builders(monkeypatch) -> None:
    """Make ``build_fused`` / ``build_crop_planes`` return fake models (no OpenVINO graph building)."""

    def fused(core, model_xml, height, width, out_size, padding, scale, offset):
        net = "detector" if "detector" in pathlib.Path(str(model_xml)).name else "landmarks"
        return FakeModel("fused", net, height, width, out_size, scale, offset)

    monkeypatch.setattr(B, "build_fused", fused)
    if hasattr(B, "build_crop_planes"):
        def crop(height, width, out_size, scale, offset, outside_fill=None):
            return FakeModel("crop", "none", height, width, out_size, scale, offset, outside_fill)

        monkeypatch.setattr(B, "build_crop_planes", crop)


def nv12_frame(width: int = 640, height: int = 360, seed: int = 3):
    """A smooth NV12 test frame (``posekiosk.perception.imaging.Frame``)."""
    from posekiosk.perception.imaging import Frame

    return Frame("nv12", B.smooth_nv12_probe(width, height, seed), width, height, frame_id=1)


__all__ = ["FakeCore", "FakeModel", "FakeNpu", "grid_crop_rgb", "fake_landmarks", "fake_detector",
           "patch_graph_builders", "nv12_frame"]
