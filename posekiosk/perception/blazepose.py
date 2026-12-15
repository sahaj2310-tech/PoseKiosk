"""BlazePose GHUM (Google, Apache-2.0) run through OpenVINO, with MediaPipe's pre- and post-processing re-implemented.

The MediaPipe runtime itself is not shipped (docs/ARCHITECTURE.md 13.1): only the two ``.tflite`` models, converted to
OpenVINO IR. This module reproduces the parts of MediaPipe's graphs that matter:

* **Detector** (``pose_detector``, 224x224, letterboxed, input range [-1, 1]): SSD anchors (5 layers, strides 8/16/32/32/32,
  fixed anchor size, 2254 anchors), box + 4 keypoints per anchor (0 = hip centre, 1 = full-body scale point,
  2 = shoulder centre, 3 = upper-body scale point), sigmoid scores, weighted non-maximum suppression.
* **Region of interest**: centre = hip centre, side = 2 x |hip centre → scale point| x 1.25, square, rotated so that the
  hip → scale-point direction points up in the crop. The same rule is applied to the landmark model's two auxiliary
  landmarks (33, 34) to track the person from frame to frame without re-detection.
* **Landmarks** (``pose_landmarks_detector``, 256x256 rotated crop, input range [0, 1]): 39 x (x, y, z, visibility,
  presence) in crop pixels, a pose-presence logit, a segmentation mask, 64x64 heatmaps (used for sub-pixel refinement
  with a 7x7 window exactly as MediaPipe does) and 39 x 3 world coordinates in metres (hip-centred, +z = farther).

Addition of this project: a per-landmark localisation uncertainty taken from the spread of the heatmap around the
refined position (``sigma_px``), which the reprojection matcher uses to weight evidence.

Devices (docs/ARCHITECTURE.md 7.1, research/notes/R_npu_study.md). By default both networks run on the NPU as plain f16
IR (``LATENCY`` hint, NPU blob cache). The NPU cannot take camera frames - every graph with NV12 input or GridSample
kills it (``NPU_UNSAFE``) - so a small plane-wise crop graph (``build_crop_planes``) on the GPU in f32, or on the CPU,
cuts their input crops (the "split path"). The fused NV12 graphs of the GPU stay compiled as a warm standby. Every NPU
call goes through ``NpuGuard``: on the first NPU exception or watchdog timeout both stages switch to the standby within
the same call, and no NPU object is ever touched again in this process (the next call would abort it); the engine
restarts itself later to get the NPU back (``posekiosk.engine.pipeline``).
"""
from __future__ import annotations

import gc
import logging
import math
import os
import pathlib
import stat
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .imaging import _BU, _GU, _GV, _RV, _Y_GAIN, _Y_OFF, Frame, letterbox_matrix

log = logging.getLogger(__name__)

NUM_LANDMARKS = 39
NUM_POSE_LANDMARKS = 33
AUX_CENTRE, AUX_SCALE = 33, 34
DETECTOR_SIZE = 224
LANDMARK_SIZE = 256
HEATMAP_SIZE = 64
ROI_SCALE = 1.25


# ------------------------------------------------------------------------------------------------------------ anchors
def ssd_anchors(input_size: int = DETECTOR_SIZE, strides: tuple[int, ...] = (8, 16, 32, 32, 32),
                aspect_ratios: tuple[float, ...] = (1.0,), interpolated: bool = True) -> np.ndarray:
    """Anchor centres ``float32[N, 2]`` (normalised 0..1) in MediaPipe's SsdAnchorsCalculator order (fixed size)."""
    centres: list[np.ndarray] = []
    layer = 0
    n_layers = len(strides)
    while layer < n_layers:
        per_cell = 0
        last = layer
        while last < n_layers and strides[last] == strides[layer]:
            per_cell += len(aspect_ratios) + (1 if interpolated else 0)
            last += 1
        stride = strides[layer]
        fm = int(math.ceil(input_size / stride))
        ys, xs = np.mgrid[0:fm, 0:fm].astype(np.float32)
        cell = np.stack(((xs + 0.5) / fm, (ys + 0.5) / fm), axis=-1).reshape(-1, 1, 2)
        centres.append(np.repeat(cell, per_cell, axis=1).reshape(-1, 2))
        layer = last
    return np.concatenate(centres, axis=0).astype(np.float32)


# --------------------------------------------------------------------------------------------------------- data types
@dataclass(slots=True)
class Detection:
    """A person found by the detector, in continuous image pixels of the full frame."""

    score: float
    box: np.ndarray  #: float32[4] x0, y0, x1, y1
    keypoints: np.ndarray  #: float32[4, 2] hip centre, full-body scale point, shoulder centre, upper-body scale point


@dataclass(slots=True)
class Roi:
    """Square, rotated region of interest in continuous image pixels.

    ``rotation`` (radians, image y-down) is 0 for an upright person; positive values lean the crop's up-direction
    toward +x. ``matrix()`` maps crop pixels (0..size) to image pixels.
    """

    cx: float
    cy: float
    size: float
    rotation: float

    def matrix(self, out_size: int) -> np.ndarray:
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        k = self.size / out_size
        # src = centre + size * R(theta) @ ((u / out) - 0.5, (v / out) - 0.5)
        return np.array(
            [[k * c, -k * s, self.cx - 0.5 * self.size * (c - s)],
             [k * s, k * c, self.cy - 0.5 * self.size * (s + c)]],
            dtype=np.float32,
        )

    def to_image(self, pts: np.ndarray, out_size: int) -> np.ndarray:
        """Crop-pixel points ``[..., 2]`` → image pixels."""
        m = self.matrix(out_size)
        return pts @ m[:, :2].T + m[:, 2]

    def corners(self) -> np.ndarray:
        return self.to_image(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), 1)

    @classmethod
    def from_points(cls, centre: np.ndarray, scale_pt: np.ndarray, scale: float = ROI_SCALE) -> "Roi":
        d = np.asarray(scale_pt, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
        radius = float(np.hypot(d[0], d[1]))
        rotation = 0.5 * math.pi - math.atan2(-d[1], d[0])
        rotation = (rotation + math.pi) % (2.0 * math.pi) - math.pi
        return cls(float(centre[0]), float(centre[1]), max(2.0 * radius * scale, 1.0), rotation)

    def box(self) -> np.ndarray:
        c = self.corners()
        return np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()], dtype=np.float32)


@dataclass(slots=True)
class PoseLandmarks:
    """Output of the landmark model for one ROI, projected into the full image."""

    xy: np.ndarray  #: float32[39, 2] continuous image pixels
    z: np.ndarray  #: float32[39] image-scale relative depth (pixels; MediaPipe convention, + = farther)
    visibility: np.ndarray  #: float32[39] 0..1
    presence: np.ndarray  #: float32[39] 0..1
    sigma_px: np.ndarray  #: float32[39] localisation standard deviation estimate from the heatmap, image pixels
    world: np.ndarray  #: float32[39, 3] metres, hip-centred, image-aligned axes (x right, y down, z farther)
    score: float  #: pose presence 0..1
    roi: Roi
    next_roi: Roi  #: region for the next frame derived from the auxiliary landmarks
    mask: np.ndarray | None = None  #: optional float32[256, 256] segmentation probability in crop pixels


# --------------------------------------------------------------------------------------------------------- decoding
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def decode_detections(raw_boxes: np.ndarray, raw_scores: np.ndarray, anchors: np.ndarray,
                      min_score: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode the detector's raw outputs into normalised (0..1, letterboxed input space) boxes and keypoints.

    Returns ``(scores [K], boxes [K, 4] as x0, y0, x1, y1, keypoints [K, 4, 2])`` for anchors above ``min_score``.
    """
    raw = raw_boxes.reshape(-1, 12)
    scores = _sigmoid(np.clip(raw_scores.reshape(-1), -100.0, 100.0))
    keep = np.nonzero(scores >= min_score)[0]
    if keep.size == 0:
        return np.zeros(0, np.float32), np.zeros((0, 4), np.float32), np.zeros((0, 4, 2), np.float32)
    r = raw[keep]
    a = anchors[keep]
    s = float(DETECTOR_SIZE)
    cx = r[:, 0] / s + a[:, 0]
    cy = r[:, 1] / s + a[:, 1]
    w = r[:, 2] / s
    h = r[:, 3] / s
    boxes = np.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), axis=-1)
    kp = r[:, 4:12].reshape(-1, 4, 2) / s + a[:, None, :]
    return scores[keep].astype(np.float32), boxes.astype(np.float32), kp.astype(np.float32)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix0 = np.maximum(box[0], boxes[:, 0])
    iy0 = np.maximum(box[1], boxes[:, 1])
    ix1 = np.minimum(box[2], boxes[:, 2])
    iy1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def weighted_nms(scores: np.ndarray, boxes: np.ndarray, keypoints: np.ndarray, iou_threshold: float = 0.3,
                 max_out: int = 8) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """MediaPipe's WEIGHTED non-maximum suppression: overlapping candidates are averaged, weighted by score."""
    order = np.argsort(-scores)
    remaining = order.copy()
    out: list[tuple[float, np.ndarray, np.ndarray]] = []
    while remaining.size and len(out) < max_out:
        best = remaining[0]
        ious = _iou(boxes[best], boxes[remaining])
        group = remaining[ious > iou_threshold]
        if group.size == 0:
            group = remaining[:1]
        w = scores[group][:, None]
        box = (boxes[group] * w).sum(0) / w.sum()
        kp = (keypoints[group] * w[:, :, None]).sum(0) / w.sum()
        out.append((float(scores[best]), box.astype(np.float32), kp.astype(np.float32)))
        remaining = remaining[ious <= iou_threshold]
    return out


def refine_from_heatmap(xy_crop: np.ndarray, heatmap: np.ndarray, kernel: int = 7,
                        min_conf: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MediaPipe's RefineLandmarksFromHeatmap plus a spread estimate.

    Args:
        xy_crop: float32[N, 2] landmark positions in crop pixels (0..LANDMARK_SIZE).
        heatmap: float32[H, W, N] heatmap logits.
    Returns ``(refined xy_crop, refined mask bool[N], spread_cells float32[N])`` where the spread is the RMS distance of
    the heatmap mass from the refined position, in heatmap cells (NaN where not refined).
    """
    hm_h, hm_w, n = heatmap.shape
    off = (kernel - 1) // 2
    cols = np.clip((xy_crop[:, 0] / LANDMARK_SIZE * hm_w).astype(np.int32), 0, hm_w - 1)
    rows = np.clip((xy_crop[:, 1] / LANDMARK_SIZE * hm_h).astype(np.int32), 0, hm_h - 1)
    d = np.arange(-off, off + 1, dtype=np.int32)
    rr = rows[:, None, None] + d[None, :, None]  # [n, k, 1]
    cc = cols[:, None, None] + d[None, None, :]  # [n, 1, k]
    valid = (rr >= 0) & (rr < hm_h) & (cc >= 0) & (cc < hm_w)  # [n, k, k]
    rcl = np.clip(rr, 0, hm_h - 1)
    ccl = np.clip(cc, 0, hm_w - 1)
    jj = np.arange(n, dtype=np.int32)[:, None, None]
    conf = _sigmoid(heatmap[rcl, ccl, jj]) * valid  # [n, k, k]
    total = conf.sum(axis=(1, 2))
    refined = (total > 0.0) & (conf.max(axis=(1, 2)) >= min_conf)
    safe = np.where(total > 0.0, total, 1.0)
    mc = (cc * conf).sum(axis=(1, 2)) / safe
    mr = (rr * conf).sum(axis=(1, 2)) / safe
    out = xy_crop.copy()
    out[refined, 0] = (mc[refined] / hm_w * LANDMARK_SIZE).astype(np.float32)
    out[refined, 1] = (mr[refined] / hm_h * LANDMARK_SIZE).astype(np.float32)
    var = (((cc - mc[:, None, None]) ** 2 + (rr - mr[:, None, None]) ** 2) * conf).sum(axis=(1, 2)) / safe
    spread = np.where(refined, np.sqrt(0.5 * var), np.nan).astype(np.float32)
    return out, refined, spread


def decode_landmarks(raw: np.ndarray, flag: np.ndarray, heatmap: np.ndarray | None, world: np.ndarray, roi: Roi,
                     refine: bool = True, sigma_floor_frac: float = 0.004, sigma_default_frac: float = 0.035,
                     mask: np.ndarray | None = None) -> PoseLandmarks:
    """Turn one landmark-model output into image-space landmarks (see ``PoseLandmarks``)."""
    v = raw.reshape(NUM_LANDMARKS, 5).astype(np.float32)
    xy_crop = v[:, :2].copy()
    spread = np.full(NUM_LANDMARKS, np.nan, dtype=np.float32)
    if refine and heatmap is not None:
        hm = heatmap.reshape(HEATMAP_SIZE, HEATMAP_SIZE, NUM_LANDMARKS)
        xy_crop, _, spread = refine_from_heatmap(xy_crop, hm)
    xy = roi.to_image(xy_crop, LANDMARK_SIZE).astype(np.float32)
    k = roi.size / LANDMARK_SIZE
    z = v[:, 2] * k
    cell_px = roi.size / HEATMAP_SIZE
    sigma = np.where(np.isfinite(spread), spread * cell_px, sigma_default_frac * roi.size)
    sigma = np.maximum(sigma, sigma_floor_frac * roi.size).astype(np.float32)
    wl = world.reshape(NUM_LANDMARKS, 3).astype(np.float32).copy()
    c, s = math.cos(roi.rotation), math.sin(roi.rotation)
    wx, wy = wl[:, 0].copy(), wl[:, 1].copy()
    wl[:, 0] = c * wx - s * wy
    wl[:, 1] = s * wx + c * wy
    next_roi = Roi.from_points(xy[AUX_CENTRE], xy[AUX_SCALE])
    return PoseLandmarks(
        xy=xy, z=z.astype(np.float32), visibility=_sigmoid(v[:, 3]).astype(np.float32),
        presence=_sigmoid(v[:, 4]).astype(np.float32), sigma_px=sigma, world=wl,
        # The pose-presence output is already a probability (applying a sigmoid again maps 1.0 to 0.731).
        score=float(np.clip(np.asarray(flag, dtype=np.float32).reshape(-1)[0], 0.0, 1.0)), roi=roi, next_roi=next_roi,
        mask=None if mask is None else _sigmoid(mask.reshape(LANDMARK_SIZE, LANDMARK_SIZE)).astype(np.float32),
    )


# ----------------------------------------------------------------------------------------------------------- models
@dataclass(slots=True)
class BlazePoseConfig:
    model_dir: pathlib.Path
    variant: str = "full"  #: lite | full | heavy
    detector_device: str = "NPU"  #: falls back GPU -> CPU if unavailable or failing its self-test
    landmark_device: str = "NPU"  #: likewise (the setting perception.devices.pose)
    #: OpenVINO model cache, for NPU and CPU models only (CACHE_SAFE_DEVICES): one folder per device and network
    #: (``NPU_blazepose_detector``...), so that a bad entry can be deleted on its own (``BlazePose._evict_cache``)
    cache_dir: pathlib.Path | None = None
    detect_min_score: float = 0.5
    nms_iou: float = 0.3
    max_people: int = 4
    presence_threshold: float = 0.5
    refine: bool = True
    want_mask: bool = False
    parallel_requests: int = 2
    fused: bool = True  #: NV12 frames: crops cut on a device (fused GPU graph, or crop graph + NPU) instead of NumPy
    npu_crop_device: str = "GPU"  #: where the NPU's input crops are cut: "GPU" (f32 crop graph) or "CPU"
    npu_watchdog_ms: float = 500.0  #: an NPU request without an answer after this long counts as a fault
    #: Watchdog windows a request gets again after its first one expired, before the NPU counts as lost: a single
    #: transient stall (seen once in 211 minutes, during a full re-render of every text) costs a late frame, not the
    #: NPU.
    npu_watchdog_retries: int = 1
    #: Optional persistent "an NPU call runs now" flag (``posekiosk.engine.npu.NpuInflight``: ``enter(what)`` /
    #: ``leave()``), so that the next engine can tell an end inside an NPU call (an NPU loss) from any other unclean
    #: end.
    npu_inflight: object | None = None


def build_fused(core: object, model_xml: pathlib.Path, height: int, width: int, out_size: int,
                padding: str, scale: float, offset: float) -> object:
    """One OpenVINO model: NV12 frame (u8, single plane) + sampling grid -> the outputs of ``model_xml``.

    The graph converts NV12 to RGB (pre-processing), samples an ``out_size`` square through ``GridSample`` (bilinear,
    align_corners False - the convention of ``posekiosk.perception.imaging``; ``padding`` "border" or "zeros"), maps
    0..255 to the network's range with ``value * scale + offset`` and feeds the original network unchanged.
    """
    import openvino as ov
    import openvino.opset13 as ops
    from openvino.preprocess import ColorFormat, PrePostProcessor

    net = core.read_model(str(model_xml))
    frame = ops.parameter([1, height, width, 3], ov.Type.f32, name="frame")
    grid = ops.parameter([1, out_size, out_size, 2], ov.Type.f32, name="grid")
    x = ops.transpose(frame, ops.constant(np.array([0, 3, 1, 2], dtype=np.int64)))
    s = ops.grid_sample(x, grid, {"align_corners": False, "mode": "bilinear", "padding_mode": padding})
    s = ops.transpose(s, ops.constant(np.array([0, 2, 3, 1], dtype=np.int64)))
    s = ops.add(ops.multiply(s, ops.constant(np.array(scale, dtype=np.float32))),
                ops.constant(np.array(offset, dtype=np.float32)))
    param = net.get_parameters()[0]
    for target in list(param.output(0).get_target_inputs()):
        target.replace_source_output(s.output(0))
    model = ov.Model([r.input_value(0) for r in net.get_results()], [frame, grid], f"fused_{model_xml.stem}")
    ppp = PrePostProcessor(model)
    ppp.input("frame").tensor().set_element_type(ov.Type.u8).set_color_format(ColorFormat.NV12_SINGLE_PLANE)
    ppp.input("frame").preprocess().convert_color(ColorFormat.RGB).convert_element_type(ov.Type.f32)
    return ppp.build()


def build_fused_landmarks(core: object, lm_xml: pathlib.Path, height: int, width: int) -> object:
    """Fused landmark model: NV12 + grid -> landmark outputs (border padding, input range [0, 1])."""
    return build_fused(core, lm_xml, height, width, LANDMARK_SIZE, "border", 1.0 / 255.0, 0.0)


def build_fused_detector(core: object, det_xml: pathlib.Path, height: int, width: int) -> object:
    """Fused detector: NV12 + grid -> detector outputs (zero padding = black letterbox, input range [-1, 1])."""
    return build_fused(core, det_xml, height, width, DETECTOR_SIZE, "zeros", 1.0 / 127.5, -1.0)


def build_crop_planes(height: int, width: int, out_size: int, scale: float, offset: float,
                      outside_fill: float | None = None) -> object:
    """Crop graph that feeds a network compiled for the NPU (which cannot take NV12 input itself): GPU or CPU only.

    Inputs ``nv12`` u8 ``[1, H*3/2, W]`` (the camera buffer, no copy) and ``grid`` ``float32[1, S, S, 2]``
    (``sampling_grid``). GridSample (bilinear, align_corners False, border padding) samples the Y plane and, with the
    same normalised grid, the half-resolution UV plane; only the ``S x S`` result is converted to RGB (BT.601 limited
    range, the constants of ``posekiosk.perception.imaging``) and clamped to 0..255, then set to ``outside_fill`` where the
    sample centre lies outside the frame (the detector's black letterbox; None = border replication, the landmark
    crop) and mapped with ``value * scale + offset``. Output ``float32[1, S, S, 3]``: ``Frame.warp`` to within
    0.02/255 when compiled in f32 (GPU f16 is off by up to 20/255: always ``INFERENCE_PRECISION_HINT`` f32).
    """
    import openvino as ov
    import openvino.opset13 as ops

    def i64(v: list[int]) -> object:
        return ops.constant(np.array(v, dtype=np.int64))

    def f32(v: float) -> object:
        return ops.constant(np.array(v, dtype=np.float32))

    nv12 = ops.parameter([1, height * 3 // 2, width], ov.Type.u8, name="nv12")
    grid = ops.parameter([1, out_size, out_size, 2], ov.Type.f32, name="grid")
    y = ops.reshape(ops.slice(nv12, i64([0]), i64([height]), i64([1]), i64([1])), i64([1, 1, height, width]), False)
    uv = ops.slice(nv12, i64([height]), i64([height * 3 // 2]), i64([1]), i64([1]))
    uv = ops.transpose(ops.reshape(uv, i64([1, height // 2, width // 2, 2]), False), i64([0, 3, 1, 2]))
    y, uv = ops.convert(y, ov.Type.f32), ops.convert(uv, ov.Type.f32)
    attrs = {"align_corners": False, "mode": "bilinear", "padding_mode": "border"}
    ys = ops.grid_sample(y, grid, attrs)
    uvs = ops.grid_sample(uv, grid, attrs)
    yy = ops.multiply(ops.subtract(ys, f32(_Y_OFF)), f32(_Y_GAIN))
    u = ops.subtract(ops.slice(uvs, i64([0]), i64([1]), i64([1]), i64([1])), f32(128.0))
    v = ops.subtract(ops.slice(uvs, i64([1]), i64([2]), i64([1]), i64([1])), f32(128.0))
    r = ops.add(yy, ops.multiply(v, f32(_RV)))
    g = ops.add(ops.add(yy, ops.multiply(u, f32(_GU))), ops.multiply(v, f32(_GV)))
    b = ops.add(yy, ops.multiply(u, f32(_BU)))
    rgb = ops.transpose(ops.clamp(ops.concat([r, g, b], 1), 0.0, 255.0), i64([0, 2, 3, 1]))  # [1, S, S, 3]
    if outside_fill is not None:
        gx = ops.slice(grid, i64([0]), i64([1]), i64([1]), i64([3]))
        gy = ops.slice(grid, i64([1]), i64([2]), i64([1]), i64([3]))
        inside = ops.logical_and(ops.logical_and(ops.greater_equal(gx, f32(-1.0)), ops.less(gx, f32(1.0))),
                                 ops.logical_and(ops.greater_equal(gy, f32(-1.0)), ops.less(gy, f32(1.0))))
        rgb = ops.select(inside, rgb, f32(float(outside_fill)))
    out = ops.add(ops.multiply(rgb, f32(scale)), f32(offset))
    return ov.Model([out], [nv12, grid], f"crop_planes_{out_size}")


def build_crop_landmarks(height: int, width: int) -> object:
    """Crop graph for the landmark network: border replication, input range [0, 1]."""
    return build_crop_planes(height, width, LANDMARK_SIZE, 1.0 / 255.0, 0.0)


def build_crop_detector(height: int, width: int) -> object:
    """Crop graph for the detector: black outside the frame, input range [-1, 1]."""
    return build_crop_planes(height, width, DETECTOR_SIZE, 1.0 / 127.5, -1.0, outside_fill=0.0)


def smooth_nv12_probe(width: int, height: int, seed: int = 7) -> np.ndarray:
    """A smooth, deterministic NV12 test frame (bilinearly upsampled coarse noise).

    Used to self-test fused graphs: sub-pixel sampling differences between devices (the GPU runs the sampling grid
    in FP16) change a smooth image only slightly, whereas on pure noise they change every pixel.
    """
    rng = np.random.default_rng(seed)

    def field(h: int, w: int, coarse: tuple[int, int], lo: int, hi: int) -> np.ndarray:
        c = rng.uniform(lo, hi, size=coarse).astype(np.float32)
        yi = np.linspace(0, coarse[0] - 1, h, dtype=np.float32)
        xi = np.linspace(0, coarse[1] - 1, w, dtype=np.float32)
        y0 = np.clip(yi.astype(np.int32), 0, coarse[0] - 2)
        x0 = np.clip(xi.astype(np.int32), 0, coarse[1] - 2)
        fy = (yi - y0)[:, None]
        fx = (xi - x0)[None, :]
        a, b = c[y0][:, x0], c[y0][:, x0 + 1]
        cc, d = c[y0 + 1][:, x0], c[y0 + 1][:, x0 + 1]
        return (a + (b - a) * fx) * (1 - fy) + (cc + (d - cc) * fx) * fy

    y = field(height, width, (12, 20), 30, 220).astype(np.uint8)
    u = field(height // 2, width // 2, (6, 10), 90, 170).astype(np.uint8)
    v = field(height // 2, width // 2, (6, 10), 90, 170).astype(np.uint8)
    return np.concatenate((y.reshape(-1), np.stack((u, v), axis=-1).reshape(-1)))


def detection_tiles(width: int, height: int, overlap: float = 0.6) -> list[tuple[float, float, float]]:
    """Square, axis-aligned detection tiles ``(x0, y0, side)`` covering the frame.

    The BlazePose detector needs a person to be roughly 100 px tall in its 224 px input. Squeezing a whole 1080p frame
    into it leaves a visitor 2.5-3 m away only ~60 px tall and undetectable, so the frame is covered by overlapping
    squares whose side is the short image dimension (three tiles for 16:9; one for a square image).
    """
    side = float(min(width, height))
    long_len = float(max(width, height))
    if long_len - side < 1.0:
        starts = [0.0]
    else:
        step = side * (1.0 - overlap)
        n = int(math.ceil((long_len - side) / step)) + 1
        starts = [min(i * step, long_len - side) for i in range(n)]
        starts = sorted(set(round(s, 1) for s in starts))
    if width >= height:
        return [(s, 0.0, side) for s in starts]
    return [(0.0, s, side) for s in starts]


_CENTRES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def sampling_grid(roi: Roi, width: int, height: int, out_size: int = LANDMARK_SIZE) -> np.ndarray:
    """GridSample grid ``float32[1, out, out, 2]`` (normalised, align_corners False) for a region of interest."""
    m = roi.matrix(out_size)
    centres = _CENTRES.get(out_size)
    if centres is None:
        ys0, xs0 = np.mgrid[0:out_size, 0:out_size].astype(np.float32) + 0.5
        centres = _CENTRES[out_size] = (xs0, ys0)
    xs, ys = centres
    sx = m[0, 0] * xs + m[0, 1] * ys + m[0, 2]
    sy = m[1, 0] * xs + m[1, 1] * ys + m[1, 2]
    return np.stack((sx * (2.0 / width) - 1.0, sy * (2.0 / height) - 1.0), axis=-1)[None].astype(np.float32)


@dataclass(slots=True)
class _Compiled:
    model: object  #: the compiled model; None once given up (NPU lost or failed): recompiled elsewhere on first use
    device: str
    requests: list = field(default_factory=list)
    selftest: dict = field(default_factory=dict)


@dataclass(slots=True)
class _Split:
    """The NPU path of one stage for one frame size: a crop graph on a host device feeding the plain NPU network."""

    device: str  #: the NPU device name
    crop: _Compiled  #: the crop graph (GPU f32 or CPU), one request per NPU request
    npu_requests: list  #: requests of the plain network on the NPU, paired with ``crop.requests``
    report: dict = field(default_factory=dict)
    grids: dict = field(default_factory=dict)  #: sampling grids of detector tiles, by tile


#: Devices whose OpenVINO model cache is trusted. The GPU cache of OpenVINO 2026.4.1 on the Arc 130V returns a
#: compiled detector whose scores collapse (0.97 -> 0.10 on the same input; research/bench/blazepose/04_cache_check.py),
#: so GPU models are always compiled fresh (about 1.5 s each) and every device is checked by ``selftest``. The NPU blob
#: cache loads in 0.03-0.05 s instead of ~2 s and gives bit-identical outputs (R_npu_study 3).
CACHE_SAFE_DEVICES = frozenset({"CPU", "NPU"})
#: A file in a network's cache folder: its entry failed or disagreed with the CPU reference and could not be deleted at
#: once (another process had it open); it is deleted before the folder is used again.
CACHE_EVICT_MARKER = "evict"
#: Text of an NPU compile error that means the device itself is gone (an NPU loss), not a bad blob or model.
DEVICE_LOST_TEXT = "DEVICE_LOST"

#: What must never be compiled for the NPU. Graphs with NV12 colour conversion, GridSample or Slice / Interpolate
#: pre-processing compile for the NPU but kill its context on their first inference (ZE_RESULT_ERROR_DEVICE_LOST), and
#: the next call on any NPU request then aborts the whole process (0xC0000409, not catchable): only the plain
#: networks run on the NPU (research/notes/R_npu_study.md sections 1 and 5.2).
NPU_UNSAFE = "NV12 colour conversion, GridSample, Slice/Interpolate pre-processing (research/notes/R_npu_study.md)"

#: Largest difference (0..255 grey levels) between a crop graph's output and ``Frame.warp`` that its start-up
#: self-test accepts. Measured on the kiosk PC: GPU f32 0.014, CPU 0.011; GPU f16 would be ~20.
CROP_SELFTEST_TOL = 0.25

#: Start-up parity of the NPU split path (``_split_parity``) on the reference input - the smooth probe frame (seed 11)
#: and a fixed region / the first detector tile - against the same network on the CPU in f32 with NumPy crops. Landmarks
#: are decoded without heatmap refinement (a refinement switching at its 0.5 threshold is a decoding effect; the
#: heatmap is compared as a raw output). Measured on the kiosk PC: 2D p95 0.24 % of the region side, world p95 8.5 mm,
#: visibility 0.009, presence 0.006, raw relative error 0.010 (detector 0.0024); limits about three times that. The
#: probe is not a person, so it magnifies device differences: on real visitors the NPU is 3-10 times closer to CPU f32
#: (2D p95 0.05-0.08 %; research/results/npu/09_parity_replay.json).
PARITY_LIMITS = {"px_p95_frac": 0.0075, "world_p95_m": 0.025, "visibility_max": 0.05, "presence_max": 0.05,
                 "score_diff": 0.05, "raw_rel_err": 0.03}
#: The same input through the split path and through the warm standby (the fused GPU graph), i.e. how far the output
#: jumps when the watchdog switches over. The standby's f16 GridSample crop (up to 20/255) dominates this distance:
#: measured 2D p95 0.59 %, world p95 18.6 mm, visibility 0.022, presence 0.028, raw 0.024 (detector 0.036).
PARITY_LIMITS_STANDBY = {"px_p95_frac": 0.02, "world_p95_m": 0.05, "visibility_max": 0.1, "presence_max": 0.1,
                         "score_diff": 0.1, "raw_rel_err": 0.1}
#: Per-variant standby limits for the pose network. The heavy network is deeper, so its f16 fused standby drifts further
#: from f32 than the full one does. Measured on the kiosk PC (probe frame, 2026-12-14): heavy on the NPU against CPU f32
#: stays inside ``PARITY_LIMITS`` (2D p95 0.59 %, world p95 15.9 mm, visibility 0.039, score 0.036), while against its
#: f16 standby it is 2D p95 1.20 %, world p95 51.4 mm, visibility 0.128. The standby comparison only bounds the jump at
#: a rare watchdog switch-over and catches a broken standby (a corrupted graph is off by orders of magnitude), so the
#: heavy network gets standby limits about 1.6 times its measured distance; the CPU-f32 accuracy gate is unchanged.
PARITY_LIMITS_STANDBY_BY_VARIANT = {
    "heavy": {**PARITY_LIMITS_STANDBY, "world_p95_m": 0.08, "visibility_max": 0.2},
}


def standby_limits(stage: str, variant: str) -> dict[str, float]:
    """Standby parity limits of ``stage`` ("pose" | "detector") for the landmark-network ``variant``."""
    if stage == "pose":
        return PARITY_LIMITS_STANDBY_BY_VARIANT.get(variant, PARITY_LIMITS_STANDBY)
    return PARITY_LIMITS_STANDBY


def is_npu(device: str | None) -> bool:
    """True for the NPU under any of its OpenVINO names (``NPU``, ``NPU.0``)."""
    return bool(device) and str(device).split(".")[0].upper() == "NPU"


def _first_line(exc: BaseException, limit: int = 240) -> str:
    """The informative part of an OpenVINO exception (they run to many lines): its lines joined, the end kept."""
    lines = [s.strip() for s in str(exc).splitlines() if s.strip()]
    text = " | ".join(lines) if lines else type(exc).__name__
    return text if len(text) <= limit else "..." + text[-limit:]


#: Landmark-model outputs left out of self-tests: 1 = presence flag (a scalar), 2 = segmentation mask (unused; its
#: near-zero background logits inflate relative error to ~4-7 % between FP16 and FP32 without meaning anything).
LANDMARK_SELFTEST_IGNORE = frozenset({1, 2})


def compare_outputs(test: list[np.ndarray], ref: list[np.ndarray], tol: float = 0.05,
                    ignore: frozenset[int] = frozenset()) -> tuple[bool, list[float]]:
    """Relative L2 error of each non-scalar output against a reference; ok when all are below ``tol``."""
    errs: list[float] = []
    for k, (a, b) in enumerate(zip(test, ref)):
        if b.size <= 16 or k in ignore:
            continue  # scalar-like outputs (e.g. a presence flag) carry no information on a noise probe
        a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        errs.append(float(np.linalg.norm(a64 - b64) / (np.linalg.norm(b64) + 1e-9)))
    return all(e < tol for e in errs), errs


# ----------------------------------------------------------------------------------------------------- NPU guard
class NpuFault(RuntimeError):
    """The NPU failed: an exception from one of its objects, or no answer within the watchdog time."""


class NpuGuard:
    """Every call on an NPU object goes through here (R_npu_study 5.2 and 8.3).

    A lost NPU shows as an exception within 28-79 ms (measured; no hang); a request that has not finished after
    ``watchdog_ms`` gets ``retries`` (1) more windows and then counts as lost too (normal p99 < 12 ms, Python-side
    stalls up to 155 ms under full CPU load; one transient stall over 500 ms in 211 minutes of the 2026-11-15 run,
    which a second window would have survived). Either becomes :class:`NpuFault`. Every call into the NPU plugin is
    bracketed by the optional ``inflight`` flag (``posekiosk.engine.npu.NpuInflight``), and the flag stays set while a
    request started with :meth:`start` is outstanding (until :meth:`wait` returns for it or :meth:`settle` abandons
    it), so the gaps between the calls of a batch count too. After the first fault the guard
    refuses every further call: the next call on any NPU object would abort the whole process (0xC0000409), so the
    owner must route around the NPU from then on.

    Limit: the calls run on the pipeline thread, and only ``wait`` has a time limit - the one ``wait_for`` gives
    itself. A call that blocks (``set_input_tensor``, ``start_async``, ``get_output_tensor``, or a driver whose
    ``wait_for`` ignores its timeout) stalls the frame loop for as long as it blocks; one that never returns stops the
    engine's heartbeat, the supervisor kills the engine after ``kiosk.watchdog_s`` (10 s), and the next start counts that
    as an NPU loss (``posekiosk.engine.npu``). Never observed: every measured loss raised within 79 ms.
    """

    def __init__(self, watchdog_ms: float = 500.0, retries: int = 1, inflight: object | None = None) -> None:
        self.watchdog_ms = max(1, int(round(float(watchdog_ms))))
        #: further watchdog windows a late request gets before it counts as a fault
        self.retries = max(0, int(retries))
        #: persistent in-flight flag (``enter(what)`` / ``leave()``; posekiosk.engine.npu.NpuInflight) or None
        self.inflight = inflight
        self.fault: str | None = None  #: why the NPU was given up (the first fault), None while healthy
        self.inferences = 0  #: NPU requests completed
        self.timeouts = 0  #: requests given up by the watchdog (no answer in any window)
        self.late = 0  #: requests that answered only within a retry window (transient stalls survived)
        self.wait_ms: deque[float] = deque(maxlen=600)  #: start-to-answer times of recent waits
        #: ids of NPU requests started (:meth:`start`) and not yet answered (:meth:`wait`) or abandoned
        #: (:meth:`settle`): while any is outstanding the in-flight flag stays set between the Python calls, e.g.
        #: while the GPU cuts the next crop of a batch.
        self._pending: set[int] = set()

    def mark(self, reason: str) -> NpuFault:
        """Record a fault (the first one is kept) and return the exception to raise. The device is given up, so its
        outstanding requests are never waited for: they no longer count as in flight."""
        if self.fault is None:
            self.fault = reason
        self._pending.clear()
        return NpuFault(reason)

    @property
    def outstanding(self) -> int:
        """NPU requests started and not yet answered or abandoned."""
        return len(self._pending)

    def _enter(self, what: str) -> None:
        flag = self.inflight
        if flag is not None:
            try:
                flag.enter(what)
            except Exception:  # noqa: BLE001 - bookkeeping must never cost an inference
                pass

    def _leave(self) -> None:
        """A Python call into the plugin returned; the flag clears only when no started request is outstanding."""
        flag = self.inflight
        if flag is not None and not self._pending:
            try:
                flag.leave()
            except Exception:  # noqa: BLE001
                pass

    def start(self, request: object, *args) -> None:
        """``request.start_async(*args)`` through :meth:`call`; the request then counts as outstanding (the flag stays
        set) until :meth:`wait` returns for it or :meth:`settle` abandons it."""
        key = id(request)
        self._pending.add(key)  # before the call, so that its own leave keeps the flag set
        try:
            self.call("start_async", request.start_async, *args)
        except BaseException:
            self._pending.discard(key)  # never started (refused, or the device raised: mark() cleared the rest)
            self._leave()
            raise

    def settle(self) -> None:
        """The caller is done with its batch (normally every request was waited for): forget requests abandoned by
        an exception between ``start`` and ``wait`` and clear the flag."""
        if self._pending:
            self._pending.clear()
            self._leave()

    @contextmanager
    def in_flight(self, what: str):
        """Mark a call into the NPU plugin that is not made through :meth:`call` (an NPU compile) as in flight."""
        self._enter(what)
        try:
            yield
        finally:
            self._leave()

    def call(self, what: str, fn, *args):
        """``fn(*args)`` on an NPU object; any exception becomes :class:`NpuFault`. Refused once the NPU is lost."""
        if self.fault is not None:
            raise NpuFault(f"refused {what}: the NPU was lost ({self.fault})")
        self._enter(what)
        try:
            return fn(*args)
        except NpuFault:
            raise
        except Exception as exc:  # noqa: BLE001 - every NPU error means the device is gone for this process
            raise self.mark(f"{what}: {_first_line(exc)}") from exc
        finally:
            self._leave()

    def wait(self, request: object, t_start: float | None = None) -> None:
        """Wait for an NPU request with the watchdog: ``watchdog_ms``, then up to ``retries`` further windows (a
        transient stall is survived and counted in ``late``); a request still without an answer is a fault."""
        if self.fault is not None:
            raise NpuFault(f"refused wait: the NPU was lost ({self.fault})")
        t0 = time.perf_counter() if t_start is None else t_start
        self._enter("wait")
        try:
            for window in range(self.retries + 1):
                try:
                    done = request.wait_for(self.watchdog_ms)
                except Exception as exc:  # noqa: BLE001
                    raise self.mark(f"wait: {_first_line(exc)}") from exc
                if done:
                    break
                if window < self.retries:
                    log.warning("NPU request without an answer after %d ms: waiting once more before giving up the NPU",
                                self.watchdog_ms * (window + 1))
            else:
                self.timeouts += 1
                raise self.mark(f"no answer within {self.watchdog_ms * (self.retries + 1)} ms (watchdog) in "
                                f"{self.retries + 1} window(s)")
        finally:
            self._pending.discard(id(request))
            self._leave()
        ms = (time.perf_counter() - t0) * 1e3
        if window:
            self.late += 1
            log.warning("NPU request answered late (%.0f ms, in watchdog window %d): a transient stall, the NPU stays "
                        "in use (%d late answers so far)", ms, window + 1, self.late)
        self.inferences += 1
        self.wait_ms.append(ms)


def _landmark_distance(a: tuple, b: tuple, roi: Roi) -> dict:
    """Parity metrics between two ``(PoseLandmarks decoded without refinement, raw outputs)`` of the same region."""
    (pa, raw_a), (pb, raw_b) = a, b
    n = NUM_POSE_LANDMARKS
    d2 = np.linalg.norm(pa.xy[:n] - pb.xy[:n], axis=1)
    dw = np.linalg.norm(pa.world[:n] - pb.world[:n], axis=1)
    _, raw = compare_outputs(raw_a, raw_b, ignore=LANDMARK_SELFTEST_IGNORE)
    m = {"px_p95_frac": float(np.percentile(d2, 95)) / max(roi.size, 1.0), "world_p95_m": float(np.percentile(dw, 95)),
         "visibility_max": float(np.abs(pa.visibility[:n] - pb.visibility[:n]).max()),
         "presence_max": float(np.abs(pa.presence[:n] - pb.presence[:n]).max()),
         "score_diff": abs(float(pa.score) - float(pb.score)), "raw_rel_err": max(raw) if raw else 0.0}
    return {k: round(v, 6) for k, v in m.items()}


def _raw_distance(a: list, b: list) -> dict:
    """Parity metric between two lists of raw detector tile outputs ``(boxes, scores, tile)``."""
    errs: list[float] = []
    for (ab, as_, _), (bb, bs, _) in zip(a, b):
        errs += compare_outputs([ab, as_], [bb, bs])[1]
    return {"raw_rel_err": round(max(errs), 6) if errs else 0.0}


def _outputs(request: object, n: int) -> list[np.ndarray]:
    return [request.get_output_tensor(k).data for k in range(n)]


def _output_copies(request: object, n: int) -> list[np.ndarray]:
    return [request.get_output_tensor(k).data.copy() for k in range(n)]


class BlazePose:
    """Detector + landmark model compiled with OpenVINO. Not thread-safe: use from one pipeline thread.

    * Every model compiled for an accelerator is verified against a CPU-compiled reference on a probe input; a model
      that disagrees is recompiled without the cache and, if it still disagrees, moved to another device.
    * For NV12 frames of a prepared size (``prepare_for``) the crops are cut on a device, so the CPU only computes
      sampling grids and decodes outputs: a stage on the NPU uses the split path (crop graph on ``npu_crop_device``,
      then the plain network on the NPU); a stage on the GPU uses the fused graph (``build_fused_*``). The fused GPU
      graphs are compiled in either case: they are the warm standby the NPU stages fall back to.
    * Still RGB images (and NV12 frames with a row stride) use NumPy crops and the plain networks.
    * Detection runs on overlapping square tiles (``detection_tiles``) so that people at kiosk distance are large
      enough for the BlazePose detector, and merges the tiles with weighted non-maximum suppression.
    * NPU faults (``NpuGuard``): the call that saw the fault is redone on the standby, both stages stay there, every
      NPU object goes to a graveyard that is never touched again (``npu_lost``, ``degraded``, ``release_graveyard``).
    """

    def __init__(self, cfg: BlazePoseConfig, core: object | None = None) -> None:
        import openvino as ov  # imported lazily so that the module can be inspected without OpenVINO

        self.cfg = cfg
        self.core = core or ov.Core()
        if cfg.cache_dir is not None:
            pathlib.Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)
            self._drop_flat_cache(pathlib.Path(cfg.cache_dir))
        self.guard = NpuGuard(cfg.npu_watchdog_ms, cfg.npu_watchdog_retries, cfg.npu_inflight)
        self.npu_lost: dict | None = None  #: {t_unix, reason, where, timeout} once the NPU was given up
        self.degraded: list[str] = []  #: reasons this instance runs below its configuration (status "degraded")
        self._graveyard: list = []  #: dead NPU objects: never called again, released when idle or at exit
        self._devices = [str(d) for d in self.core.available_devices]
        self.anchors = ssd_anchors()
        self.det_xml = pathlib.Path(cfg.model_dir) / "blazepose_detector.xml"
        self.lm_xml = pathlib.Path(cfg.model_dir) / f"blazepose_{cfg.variant}_landmarks.xml"
        self._fused_lm: dict[tuple[int, int], _Compiled | None] = {}
        self._fused_det: dict[tuple[int, int], _Compiled | None] = {}
        self._split_lm: dict[tuple[int, int], _Split | None] = {}
        self._split_det: dict[tuple[int, int], _Split | None] = {}
        self._prepared: dict[tuple[int, int], bool] = {}
        self._active: tuple[int, int] | None = None  #: the frame size of the last device-path call
        self._cpu_refs: dict[str, _Compiled] = {}
        self.timing: dict[str, deque[float]] = {"landmarks": deque(maxlen=90), "detect": deque(maxlen=30)}
        self.detector = self._compile_checked(self.det_xml, cfg.detector_device, 1)
        self.landmarker = self._compile_checked(self.lm_xml, cfg.landmark_device, max(1, cfg.parallel_requests))
        if self.guard.fault is not None:  # the NPU failed while the networks were compiled and self-tested
            self._lose_npu(self.guard.fault, "start-up")
        for stage, net, wanted in (("detector", self.detector, cfg.detector_device),
                                   ("pose", self.landmarker, cfg.landmark_device)):
            if is_npu(wanted) and not is_npu(net.device) and self.guard.fault is None and self._has(wanted):
                self.degrade(f"npu_selftest_failed: {stage}")
            log.info("%s network %s on %s (%s)", stage, net.selftest.get("model", "?"), net.device,
                     net.selftest.get("attempts", [{}])[-1] if net.selftest.get("attempts") else "-")

    @property
    def devices(self) -> dict:
        """What runs each stage (see ``stage_devices``)."""
        return self.stage_devices()

    # ---------------------------------------------------------------------------------------------- compilation
    def _has(self, device: str) -> bool:
        base = str(device).split(".")[0].upper()
        return device in self._devices or any(str(d).split(".")[0].upper() == base for d in self._devices)

    def degrade(self, reason: str) -> None:
        """Add a reason to ``degraded`` (status ``devices.degraded``; the admin dashboard shows each as a warning)."""
        if reason not in self.degraded:
            self.degraded.append(reason)
            log.warning("degraded: %s", reason)

    def _compile(self, model: object, device: str, use_cache: bool, plain: bool = True,
                 config: dict | None = None, cache_name: str | None = None) -> object:
        """Compile with the LATENCY hint. Only plain networks may go to the NPU (``NPU_UNSAFE``); the model cache is
        used only for ``CACHE_SAFE_DEVICES`` (never the GPU), in the network's own folder (``cache_name``), and not
        while a bad entry in it could not be deleted yet."""
        if is_npu(device) and not plain:
            raise ValueError(f"refused for {device}: {NPU_UNSAFE}")
        props = {"PERFORMANCE_HINT": "LATENCY"}
        props.update(config or {})
        folder = self._cache_folder(device, cache_name) if use_cache else None
        if folder is not None and self._cache_usable(folder):
            props["CACHE_DIR"] = str(folder)  # this compile only: the core itself never caches (no GPU cache)
        return self.core.compile_model(model, device, props)

    # ------------------------------------------------------------------------------------------------- model cache
    def _cache_folder(self, device: str, name: str | None) -> pathlib.Path | None:
        """The cache folder of one network on one device, or None when that compile is not cached."""
        base = str(device).split(".")[0].upper()
        if self.cfg.cache_dir is None or not name or base not in CACHE_SAFE_DEVICES:
            return None
        return pathlib.Path(self.cfg.cache_dir) / f"{base}_{name}"

    @staticmethod
    def _clear_cache_folder(folder: pathlib.Path) -> bool:
        """Delete every file in a cache folder (the eviction marker last). False when one could not be deleted."""
        marker = folder / CACHE_EVICT_MARKER
        cleared = True
        for path in folder.iterdir() if folder.is_dir() else ():
            if path.name == CACHE_EVICT_MARKER or not path.is_file():
                continue
            try:
                os.chmod(path, stat.S_IREAD | stat.S_IWRITE)  # OpenVINO writes its blobs read-only
                path.unlink()
            except OSError:  # held open by another process (OpenVINO itself reads a blob and closes it)
                cleared = False
        if cleared:
            marker.unlink(missing_ok=True)
        return cleared

    def _cache_usable(self, folder: pathlib.Path) -> bool:
        """True when ``folder`` may be used as ``CACHE_DIR``: no eviction pending, or it has just been carried out."""
        if not (folder / CACHE_EVICT_MARKER).exists():
            return True
        try:
            cleared = self._clear_cache_folder(folder)
        except OSError:
            cleared = False
        if cleared:
            log.info("deleted the cache entry %s that failed its self-test earlier", folder.name)
        else:
            log.warning("cache entry %s failed earlier and cannot be deleted yet: compiled without the cache",
                        folder.name)
        return cleared

    def _evict_cache(self, device: str, name: str, why: str) -> None:
        """A cached compile of ``name`` failed or disagreed with the CPU reference: delete its cache entry, so that
        the next attempt compiles afresh and caches a new one. A file that cannot be deleted now (another process has
        it open) is deleted before the folder is used again: the marker file says so."""
        folder = self._cache_folder(device, name)
        if folder is None:
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / CACHE_EVICT_MARKER).write_text(f"{why}\n", encoding="utf-8")
            cleared = self._clear_cache_folder(folder)
        except OSError as exc:
            log.warning("could not mark the cache entry %s for deletion: %s", folder, exc)
            return
        log.warning("%s on %s: %s its cache entry (%s)", name, device,
                    "deleted" if cleared else "could not delete yet (marked for deletion)", why[:200])

    @staticmethod
    def _drop_flat_cache(cache_dir: pathlib.Path) -> None:
        """Delete blobs of the earlier cache layout (all networks in one folder; now one folder per network)."""
        for path in cache_dir.glob("*.blob"):
            try:
                os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
                path.unlink()
            except OSError:
                pass

    def _probe(self, compiled: object, npu: bool = False) -> list[np.ndarray]:
        shape = [int(d) for d in compiled.inputs[0].get_shape()]
        x = np.random.default_rng(1234).uniform(-1.0, 1.0, size=shape).astype(np.float32)
        if not npu:
            req = compiled.create_infer_request()
            req.infer({0: x})
            return _output_copies(req, len(compiled.outputs))
        g = self.guard
        req = g.call("create_infer_request", compiled.create_infer_request)
        try:
            t0 = time.perf_counter()
            g.start(req, {0: x})
            g.wait(req, t0)
            return g.call("get_output_tensor", _output_copies, req, len(compiled.outputs))
        except NpuFault:
            self._graveyard.append(req)  # a dead NPU object is never destroyed while the process runs
            raise
        finally:
            g.settle()

    @staticmethod
    def _loaded_from_cache(compiled: object) -> bool | None:
        try:
            return bool(compiled.get_property("LOADED_FROM_CACHE"))
        except Exception:  # noqa: BLE001 - not every plugin reports it
            return None

    def _compile_checked(self, xml: pathlib.Path, device: str, n_requests: int) -> _Compiled:
        model = self.core.read_model(str(xml))
        reference = self._probe(self.core.compile_model(model, "CPU"))
        attempts = [(device, True)]
        if self._cache_folder(device, xml.stem) is not None:
            # a cache entry that failed is deleted (``_evict_cache``): this is a fresh compile, cached again (or, when
            # the entry could not be deleted, a fresh compile without the cache)
            attempts.append((device, True))
        for fallback in ("GPU", "CPU"):
            if fallback != device and fallback in self._devices:
                attempts.append((fallback, True))
        report: dict = {"requested": device, "model": xml.name, "attempts": []}
        for dev, use_cache in attempts:
            npu = is_npu(dev)
            if npu and (self.guard.fault is not None or not self._has(dev)):
                why = "not available" if self.guard.fault is None else f"lost: {self.guard.fault}"
                report["attempts"].append({"device": dev, "cache": use_cache, "error": f"NPU {why}"})
                continue
            cached = use_cache and self._cache_folder(dev, xml.stem) is not None
            t0 = time.perf_counter()
            compiled = None
            try:
                if npu:
                    with self.guard.in_flight("compile"):  # a compile on a broken NPU can end the process too
                        compiled = self._compile(model, dev, use_cache, cache_name=xml.stem)
                else:
                    compiled = self._compile(model, dev, use_cache, cache_name=xml.stem)
                compile_s = time.perf_counter() - t0
                ignore = LANDMARK_SELFTEST_IGNORE if len(compiled.outputs) == 5 else frozenset()
                ok, errs = compare_outputs(self._probe(compiled, npu), reference, ignore=ignore)
            except NpuFault as exc:  # a call on an NPU object failed: the device is gone for this process
                if compiled is not None:
                    self._graveyard.append(compiled)  # (a lost NPU aborts the process on the next call)
                log.error("%s on %s failed: %s; the NPU is not used in this process", xml.name, dev, exc)
                report["attempts"].append({"device": dev, "cache": use_cache, "error": str(exc)})
                continue
            except Exception as exc:  # noqa: BLE001 - compile, blob import or the host-side check: try the next option
                text = _first_line(exc, 200)
                if npu and DEVICE_LOST_TEXT in text.upper():  # the device itself is gone
                    self.guard.mark(f"{xml.name}: {text}")
                    if compiled is not None:
                        self._graveyard.append(compiled)
                    log.error("%s on %s failed: %s; the NPU is not used in this process", xml.name, dev, text)
                else:  # this attempt failed, the device did not: the next option (a fresh compile first) runs
                    compiled = None
                    log.warning("%s on %s (cache=%s) failed: %s", xml.name, dev, use_cache, text)
                    if cached:
                        self._evict_cache(dev, xml.stem, f"failed: {text}")
                report["attempts"].append({"device": dev, "cache": use_cache, "error": text})
                continue
            entry = {"device": dev, "cache": use_cache, "rel_err": [round(e, 5) for e in errs], "ok": ok,
                     "compile_s": round(compile_s, 3)}
            if npu or cached:
                entry["loaded_from_cache"] = self._loaded_from_cache(compiled)
            report["attempts"].append(entry)
            if ok:
                if dev != device:
                    log.warning("%s: %s failed its self-test, running on %s instead", xml.name, device, dev)
                reqs: list = []
                try:
                    for _ in range(n_requests):
                        reqs.append(self.guard.call("create_infer_request", compiled.create_infer_request) if npu
                                    else compiled.create_infer_request())
                except NpuFault:
                    report["attempts"][-1]["error"] = self.guard.fault
                    self._graveyard.append((compiled, reqs))
                    continue
                return _Compiled(compiled, dev, reqs, report)
            log.warning("%s on %s (cache=%s) disagrees with the CPU reference: %s", xml.name, dev, use_cache, errs)
            if cached:  # an entry that disagrees is never kept (loaded: maybe damaged; fresh: not worth loading)
                self._evict_cache(dev, xml.stem, f"disagrees with the CPU reference: {entry['rel_err']}")
        raise RuntimeError(f"no device could run {xml.name} correctly: {report}")

    def _fused_checked(self, model: object, device: str, width: int, height: int, out_size: int,
                       n_requests: int, label: str) -> _Compiled | None:
        """Compile a fused graph and self-test it against the same graph on the CPU, on a smooth probe frame."""
        if is_npu(device):  # it would compile, then lose the NPU on the self-test and abort the process later
            raise ValueError(f"fused {label} graph refused for {device}: {NPU_UNSAFE}")
        compiled = self._compile(model, device, use_cache=False, plain=False)
        nv12 = smooth_nv12_probe(width, height)
        roi = Roi(width * 0.5, height * 0.55, min(width, height) * 0.7, 0.2)
        feed = {"frame": nv12.reshape(1, height * 3 // 2, width, 1),
                "grid": sampling_grid(roi, width, height, out_size)}
        req = compiled.create_infer_request()
        req.infer(feed)
        got = _output_copies(req, len(compiled.outputs))
        ref_req = self.core.compile_model(model, "CPU").create_infer_request()
        ref_req.infer(feed)
        ref = _output_copies(ref_req, len(compiled.outputs))
        ignore = LANDMARK_SELFTEST_IGNORE if len(compiled.outputs) == 5 else frozenset()
        ok, errs = compare_outputs(got, ref, tol=0.05, ignore=ignore)
        log.info("fused %s %dx%d on %s: self-test %s %s", label, width, height, device, "ok" if ok else "FAILED",
                 [round(e, 4) for e in errs])
        if not ok:
            return None
        return _Compiled(compiled, device, [compiled.create_infer_request() for _ in range(n_requests)],
                         {"rel_err": [round(e, 5) for e in errs]})

    def prepare_for(self, width: int, height: int) -> bool:
        """Build, compile and self-test the device paths for NV12 frames of one size. True when landmark crops are cut
        on a device (NPU split path or fused GPU graph) rather than in NumPy.

        The fused GPU graphs are built for both stages: the path of a stage that runs on the GPU, the warm standby of
        one that runs on the NPU. A stage on the NPU also gets its split path - the crop graph on
        ``cfg.npu_crop_device`` (GPU f32, else CPU) paired with NPU requests - which must pass a crop self-test and a
        parity self-test against the standby (``_split_parity``); otherwise the stage runs on the standby and
        ``degraded`` says why. Call once when the camera mode is known (two to five seconds); later calls are free.
        """
        key = (int(width), int(height))
        self._active = key
        if key in self._prepared:
            return self._prepared[key]
        self._fused_lm[key] = self._fused_det[key] = None
        self._split_lm[key] = self._split_det[key] = None
        if not self.cfg.fused:
            self._prepared[key] = False
            return False
        gpu = "GPU" if "GPU" in self._devices else None
        if gpu is not None:  # fused graphs run on the GPU only: never on the NPU (NPU_UNSAFE)
            try:
                model = build_fused_landmarks(self.core, self.lm_xml, key[1], key[0])
                self._fused_lm[key] = self._fused_checked(model, gpu, key[0], key[1], LANDMARK_SIZE,
                                                          max(1, self.cfg.parallel_requests), "landmarks")
            except Exception as exc:  # noqa: BLE001 - fall back to the NumPy crop path
                log.warning("fused landmark graph unavailable: %s", _first_line(exc, 200))
            try:
                model = build_fused_detector(self.core, self.det_xml, key[1], key[0])
                self._fused_det[key] = self._fused_checked(model, gpu, key[0], key[1], DETECTOR_SIZE,
                                                           len(detection_tiles(key[0], key[1])), "detector")
            except Exception as exc:  # noqa: BLE001 - fall back to NumPy crops + the plain detector
                log.warning("fused detector graph unavailable: %s", _first_line(exc, 200))
        for stage in ("pose", "detector"):
            self._prepare_split(key, stage)
        self._cpu_refs.clear()
        ready = self._split_lm.get(key) is not None or self._fused_lm.get(key) is not None
        self._prepared[key] = ready
        log.info("%dx%d frames: %s", key[0], key[1], self.stage_devices())
        return ready

    # ------------------------------------------------------------------------------------------- the split path
    def _prepare_split(self, key: tuple[int, int], stage: str) -> None:
        net = self.landmarker if stage == "pose" else self.detector
        if net.model is None or not is_npu(net.device) or self.guard.fault is not None:
            return
        w, h = key
        n = max(1, self.cfg.parallel_requests) if stage == "pose" else len(detection_tiles(w, h))
        crop = self._compile_crop(key, stage, n)
        if crop is None:  # camera frames of this stage run on its fused standby
            self.degrade(f"npu_crop_unavailable: {stage}")
            return
        table = self._split_lm if stage == "pose" else self._split_det
        reqs: list = []
        try:
            for _ in range(n):
                reqs.append(self.guard.call("create_infer_request", net.model.create_infer_request))
            split = _Split(net.device, crop, reqs, {"crop": dict(crop.selftest)})
            parity = self._split_parity(key, stage, split)
        except NpuFault as fault:
            self._graveyard.append(reqs)  # with its requests (they must never be destroyed while the process runs)
            self._lose_npu(str(fault), f"{stage} self-test")
            return
        split.report["parity"] = parity
        if not parity["ok"]:
            log.error("%s on the NPU disagrees with its standby (%s): this stage stays off the NPU", stage, parity)
            self._disable_npu_stage(stage, f"npu_selftest_failed: {stage}")
            return
        table[key] = split
        log.info("%s %dx%d: plain network on %s (loaded from cache: %s), crops on %s f32 (max error %.3f/255), "
                 "standby %s; parity self-test ok: %s", stage, w, h, net.device,
                 net.selftest.get("attempts", [{}])[-1].get("loaded_from_cache"), crop.device,
                 crop.selftest.get("max_err_255", -1.0), self._standby_name(stage, key),
                 {k: v for k, v in parity.items() if k != "ok"})

    def _compile_crop(self, key: tuple[int, int], stage: str, n: int) -> _Compiled | None:
        w, h = key
        wanted = str(self.cfg.npu_crop_device or "GPU").upper()
        for dev in [wanted] + [d for d in ("GPU", "CPU") if d != wanted]:
            if is_npu(dev) or dev not in self._devices:
                continue
            t0 = time.perf_counter()
            try:
                model = build_crop_landmarks(h, w) if stage == "pose" else build_crop_detector(h, w)
                compiled = self._compile(model, dev, use_cache=False, plain=False,
                                         config={"INFERENCE_PRECISION_HINT": "f32"})
                err = self._crop_selftest(compiled, w, h, stage)
            except Exception as exc:  # noqa: BLE001 - try the other host device
                log.warning("%s crop graph on %s unavailable: %s", stage, dev, _first_line(exc, 200))
                continue
            if not err <= CROP_SELFTEST_TOL:
                log.warning("%s crop graph on %s differs from the NumPy crop by %.3f/255: not used", stage, dev, err)
                continue
            if dev != wanted:
                log.warning("%s crops are cut on %s instead of %s", stage, dev, wanted)
            report = {"device": dev, "max_err_255": round(err, 4), "compile_s": round(time.perf_counter() - t0, 3)}
            return _Compiled(compiled, dev, [compiled.create_infer_request() for _ in range(n)], report)
        return None

    @staticmethod
    def _crop_selftest(compiled: object, width: int, height: int, stage: str) -> float:
        """Largest difference (0..255) between the crop graph and ``Frame.warp`` on the smooth probe frame, for a
        rotated region inside the frame and one across its edge (landmarks) or a tile and an off-frame tile
        (detector)."""
        probe = smooth_nv12_probe(width, height)
        frame = Frame("nv12", probe, width, height)
        tensor = probe.reshape(1, height * 3 // 2, width)
        req = compiled.create_infer_request()
        side = float(min(width, height))
        worst = 0.0
        if stage == "pose":
            inside, across_edge = (Roi(width * 0.5, height * 0.55, side * 0.7, 0.2),
                                   Roi(width * 0.04, height * 0.3, side * 0.8, -0.5))
            for roi in (inside, across_edge):
                req.infer({"nv12": tensor, "grid": sampling_grid(roi, width, height, LANDMARK_SIZE)})
                got = req.get_output_tensor(0).data[0] * 255.0
                ref = frame.warp(roi.matrix(LANDMARK_SIZE), LANDMARK_SIZE, LANDMARK_SIZE, replicate=True)
                worst = max(worst, float(np.abs(got - ref).max()))
            return worst
        for x0, y0, s in detection_tiles(width, height)[:1] + [(-0.3 * side, 0.0, side)]:
            req.infer({"nv12": tensor, "grid": sampling_grid(Roi(x0 + s * 0.5, y0 + s * 0.5, s, 0.0), width, height,
                                                              DETECTOR_SIZE)})
            got = (req.get_output_tensor(0).data[0] + 1.0) * 127.5
            k = s / DETECTOR_SIZE
            ref = frame.warp(np.array([[k, 0.0, x0], [0.0, k, y0]], dtype=np.float32), DETECTOR_SIZE, DETECTOR_SIZE,
                             replicate=False, fill=0.0)
            worst = max(worst, float(np.abs(got - ref).max()))
        return worst

    def _standby_name(self, stage: str, key: tuple[int, int] | None) -> str:
        fused = (self._fused_lm if stage == "pose" else self._fused_det).get(key) if key else None
        if fused is not None:
            return f"{fused.device} (fused)"
        return ("GPU" if "GPU" in self._devices else "CPU") + " (plain)"

    def _cpu_reference(self, stage: str) -> _Compiled:
        """The plain network on the CPU in f32 (parity reference when there is no fused standby)."""
        ref = self._cpu_refs.get(stage)
        if ref is None:
            xml = self.lm_xml if stage == "pose" else self.det_xml
            compiled = self.core.compile_model(self.core.read_model(str(xml)), "CPU",
                                               {"INFERENCE_PRECISION_HINT": "f32"})
            ref = self._cpu_refs[stage] = _Compiled(compiled, "CPU", [compiled.create_infer_request()])
        return ref

    def _split_parity(self, key: tuple[int, int], stage: str, split: _Split) -> dict:
        """Start-up parity self-test of the split path on the reference input (the smooth probe frame): against the
        plain network on the CPU in f32 with NumPy crops (``PARITY_LIMITS``) and against the warm standby, the fused
        GPU graph (``PARITY_LIMITS_STANDBY``). Also warms every NPU request (the first inference after a compile takes
        14-46 ms). Raises :class:`NpuFault` when the NPU fails meanwhile."""
        w, h = key
        frame = Frame("nv12", smooth_nv12_probe(w, h, seed=11), w, h)
        fused = (self._fused_lm if stage == "pose" else self._fused_det).get(key)
        cpu = self._cpu_reference(stage)
        report: dict = {}
        if stage == "pose":
            side = float(min(w, h))
            roi = Roi(w * 0.5, h * 0.55, side * 0.7, 0.2)

            def keep(outs: list[np.ndarray], r: Roi) -> tuple[PoseLandmarks, list[np.ndarray]]:
                return (decode_landmarks(outs[0], outs[1], None, outs[4], r, refine=False),
                        [np.array(o, copy=True) for o in outs])

            npu = self._landmarks_split(split, frame, [roi] * len(split.npu_requests), keep)[0]
            report["vs_cpu"] = _landmark_distance(npu, self._landmarks_with(cpu, frame, [roi], keep)[0], roi)
            if fused is not None:
                report["vs_standby"] = _landmark_distance(npu, self._landmarks_fused(fused, frame, [roi], keep)[0], roi)
        else:
            tiles = detection_tiles(w, h)
            npu = self._detect_raw_split(split, frame, tiles)
            report["vs_cpu"] = _raw_distance(npu[:1], self._detect_raw_with(cpu, frame, tiles[:1]))
            if fused is not None:
                report["vs_standby"] = _raw_distance(npu, self._detect_raw_fused(fused, frame, tiles))
        ok = True
        for name, limits in (("vs_cpu", PARITY_LIMITS), ("vs_standby", standby_limits(stage, self.cfg.variant))):
            for k, v in report.get(name, {}).items():
                ok = ok and bool(np.isfinite(v)) and v <= limits[k]
        report["ok"] = ok
        report["reference"] = "CPU f32" + (f" and {fused.device} (fused)" if fused is not None else "")
        return report

    def _disable_npu_stage(self, stage: str, reason: str) -> None:
        """Keep one stage off the NPU for the rest of this process (its plain network is compiled elsewhere on first
        use); the NPU itself is healthy, so nothing goes to the graveyard."""
        attr = "landmarker" if stage == "pose" else "detector"
        net = getattr(self, attr)
        if net.model is not None and is_npu(net.device):
            setattr(self, attr, _Compiled(None, net.device, [], dict(net.selftest, disabled=reason)))
        table = self._split_lm if stage == "pose" else self._split_det
        for k in table:
            table[k] = None
        self.degrade(reason)

    def _lose_npu(self, reason: str, where: str) -> None:
        """The NPU failed: from now on no NPU object is called again (the next call would abort the process).

        Its compiled networks and requests move to the graveyard; both stages run on the fused standby (or, without
        one, plain networks compiled on the GPU or CPU on first use); ``npu_lost`` and ``degraded`` report it."""
        self.guard.mark(reason)
        if self.npu_lost is not None:
            return
        self.npu_lost = {"t_unix": round(time.time(), 3), "reason": reason, "where": where,
                         "timeout": "(watchdog)" in reason}
        dead: list = []
        for table in (self._split_lm, self._split_det):
            for k, split in table.items():
                if split is not None:
                    dead.append(split)
                    table[k] = None
        for attr in ("detector", "landmarker"):
            net = getattr(self, attr)
            if net.model is not None and is_npu(net.device):
                dead.append(net)
                setattr(self, attr, _Compiled(None, net.device, [], dict(net.selftest, lost=reason)))
        self._graveyard.extend(dead)
        self._devices = [d for d in self._devices if not is_npu(d)]
        self.degrade(f"npu_lost: {reason}")
        log.error("NPU lost during %s (%s): both stages now run on %s / %s; no NPU object is touched again in this "
                  "process", where, reason, self._standby_name("detector", self._active),
                  self._standby_name("pose", self._active))

    def release_graveyard(self) -> float | None:
        """Drop the dead NPU objects (about 1.4 s; R_npu_study 5.2). Refused (None) after a watchdog timeout, when a
        request may still be running on the device; returns the seconds it took otherwise."""
        if not self._graveyard or (self.npu_lost or {}).get("timeout"):
            return None
        t0 = time.perf_counter()
        with self.guard.in_flight("release_graveyard"):  # destroying dead NPU objects goes into the NPU plugin
            self._graveyard.clear()
            gc.collect()
        return time.perf_counter() - t0

    def _plain(self, stage: str) -> _Compiled:
        """The plain network of a stage; once its NPU copy is gone, one compiled on the GPU or CPU (first use)."""
        attr = "landmarker" if stage == "pose" else "detector"
        net = getattr(self, attr)
        if net.model is None:
            xml = self.lm_xml if stage == "pose" else self.det_xml
            n = max(1, self.cfg.parallel_requests) if stage == "pose" else 1
            dev = "GPU" if "GPU" in self._devices else "CPU"
            log.warning("compiling the plain %s network on %s (its NPU copy is not usable)", stage, dev)
            net = self._compile_checked(xml, dev, n)
            setattr(self, attr, net)
        return net

    # ------------------------------------------------------------------------------------------------- reports
    def stage_devices(self) -> dict:
        """What runs each stage for camera frames of the current size: ``{"detector": "NPU" | "GPU (fused)" | "GPU" |
        "CPU", "pose": ..., "crop": device of the NPU's crop graph, "standby": warm fallback, "degraded": [...]}``
        (``crop`` and ``standby`` only while a stage runs on the NPU)."""
        key = self._active
        out: dict = {}
        crop = standby = None
        for stage, splits, fused_t, net in (("detector", self._split_det, self._fused_det, self.detector),
                                            ("pose", self._split_lm, self._fused_lm, self.landmarker)):
            split = splits.get(key) if key else None
            fused = fused_t.get(key) if key else None
            if split is not None:
                out[stage] = split.device
                crop = split.crop.device
                standby = standby or self._standby_name(stage, key)
            elif fused is not None:
                out[stage] = f"{fused.device} (fused)"
            elif net.model is not None:
                out[stage] = net.device
            else:
                out[stage] = "GPU" if "GPU" in self._devices else "CPU"
        if crop is not None:
            out["crop"] = crop
            out["standby"] = standby
        out["degraded"] = list(self.degraded)
        return out

    def npu_status(self) -> dict:
        """NPU health for status and hello: state (active | lost | unused), counters, wait times, the loss."""
        key = self._active
        in_use = any(t.get(key) is not None for t in (self._split_lm, self._split_det)) if key else False
        in_use = in_use or any(n.model is not None and is_npu(n.device) for n in (self.detector, self.landmarker))
        waits = list(self.guard.wait_ms)
        return {
            "state": "lost" if self.npu_lost else ("active" if in_use else "unused"),
            "watchdog_ms": self.guard.watchdog_ms, "inferences": self.guard.inferences,
            "timeouts": self.guard.timeouts, "late": self.guard.late,
            "wait_ms_p50": round(float(np.percentile(waits, 50)), 2) if waits else None,
            "wait_ms_p99": round(float(np.percentile(waits, 99)), 2) if waits else None,
            "lost": dict(self.npu_lost) if self.npu_lost else None, "graveyard": len(self._graveyard),
        }

    def describe(self) -> dict:
        """Devices, NPU state and self-test reports, for hello, the status message and the log."""
        selftest = {"detector": self.detector.selftest, "landmarks": self.landmarker.selftest}
        split_reports: dict = {}
        for stage, table in (("pose", self._split_lm), ("detector", self._split_det)):
            for (w, h), split in table.items():
                if split is None:
                    continue
                split_reports.setdefault(f"{w}x{h}", {})[stage] = dict(split.report, crop_device=split.crop.device)
                par = split.report.get("parity", {})
                selftest[f"{'landmarks' if stage == 'pose' else 'detector'}_npu_parity"] = {"attempts": [{
                    "device": f"{split.device} vs {par.get('reference', '?')}", "ok": bool(par.get("ok")),
                    "rel_err": [par[k]["raw_rel_err"] for k in ("vs_cpu", "vs_standby") if k in par]}]}
        return {
            "variant": self.cfg.variant,
            "devices": self.stage_devices(),
            "npu": self.npu_status(),
            "fused_landmarks": {f"{w}x{h}": (c.device if c else None) for (w, h), c in self._fused_lm.items()},
            "fused_detector": {f"{w}x{h}": (c.device if c else None) for (w, h), c in self._fused_det.items()},
            "split": split_reports,
            "selftest": selftest,
        }

    # ------------------------------------------------------------------------------------------- frame helpers
    @staticmethod
    def _nv12_tensor(frame: Frame) -> np.ndarray:
        return np.asarray(frame.data, dtype=np.uint8).reshape(1, frame.height * 3 // 2, frame.width, 1)

    @staticmethod
    def _nv12_planes(frame: Frame) -> np.ndarray:
        return np.asarray(frame.data, dtype=np.uint8).reshape(1, frame.height * 3 // 2, frame.width)

    def _device_key(self, frame: Frame) -> tuple[int, int] | None:
        """The prepared frame size when ``frame`` can use a device path (NV12 without a row stride), else None."""
        if frame.fmt != "nv12" or frame.stride not in (None, frame.width) or not self.cfg.fused:
            return None
        self.prepare_for(frame.width, frame.height)
        return (frame.width, frame.height)

    def _fused_for(self, table: dict, frame: Frame) -> _Compiled | None:
        key = self._device_key(frame)
        return table.get(key) if key is not None else None

    # -------------------------------------------------------------------------------------------------- detection
    def detect(self, frame: Frame, tiles: list[tuple[float, float, float]] | None = None) -> list[Detection]:
        """Find people: run the detector on overlapping square tiles and merge the results.

        ``tiles`` overrides the automatic tiling with ``(x0, y0, side)`` squares in image pixels (for example the part
        of the image that covers the play zone).
        """
        t0 = time.perf_counter()
        tiles = tiles if tiles is not None else detection_tiles(frame.width, frame.height)
        try:
            return self._decode_tiles(self._detect_raw(frame, tiles))
        finally:
            self.timing["detect"].append((time.perf_counter() - t0) * 1e3)

    def _detect_raw(self, frame: Frame, tiles: list[tuple[float, float, float]]) -> list:
        key = self._device_key(frame)
        if key is not None:
            split = self._split_det.get(key)
            if split is not None:
                try:
                    return self._detect_raw_split(split, frame, tiles)
                except NpuFault as fault:
                    self._lose_npu(str(fault), "detection")  # the same frame on the standby, below
            fused = self._fused_det.get(key)
            if fused is not None:
                return self._detect_raw_fused(fused, frame, tiles)
        try:
            return self._detect_raw_with(self._plain("detector"), frame, tiles)
        except NpuFault as fault:
            self._lose_npu(str(fault), "detection")
            return self._detect_raw_with(self._plain("detector"), frame, tiles)

    def _tile_grid(self, split: _Split, tile: tuple[float, float, float], frame: Frame) -> np.ndarray:
        grid = split.grids.get(tile)
        if grid is None:
            x0, y0, side = tile
            grid = sampling_grid(Roi(x0 + side * 0.5, y0 + side * 0.5, side, 0.0), frame.width, frame.height,
                                 DETECTOR_SIZE)
            if len(split.grids) < 32:
                split.grids[tile] = grid
        return grid

    def _detect_raw_split(self, split: _Split, frame: Frame, tiles: list) -> list:
        g = self.guard
        tensor = self._nv12_planes(frame)
        pairs = list(zip(split.crop.requests, split.npu_requests))
        raw_all = []
        try:
            for i in range(0, len(tiles), len(pairs)):
                batch = tiles[i : i + len(pairs)]
                started = []
                for (crop, npu), tile in zip(pairs, batch):
                    # (the NPU requests already started stay flagged in flight while the GPU cuts this crop)
                    crop.infer({"nv12": tensor, "grid": self._tile_grid(split, tile, frame)})
                    g.call("set_input_tensor", npu.set_input_tensor, crop.get_output_tensor(0))
                    started.append(time.perf_counter())
                    g.start(npu)
                for (_, npu), tile, t_start in zip(pairs, batch, started):
                    g.wait(npu, t_start)
                    boxes, scores = g.call("get_output_tensor", _output_copies, npu, 2)
                    raw_all.append((boxes, scores, tile))
        finally:
            g.settle()
        return raw_all

    def _detect_raw_fused(self, fused: _Compiled, frame: Frame, tiles: list) -> list:
        tensor = self._nv12_tensor(frame)
        reqs = fused.requests
        raw_all = []
        for i in range(0, len(tiles), len(reqs)):
            batch = tiles[i : i + len(reqs)]
            for req, (x0, y0, side) in zip(reqs, batch):
                roi = Roi(x0 + side * 0.5, y0 + side * 0.5, side, 0.0)
                req.start_async({"frame": tensor, "grid": sampling_grid(roi, frame.width, frame.height, DETECTOR_SIZE)})
            for req, tile in zip(reqs, batch):
                req.wait()
                raw_all.append((*_output_copies(req, 2), tile))
        return raw_all

    def _detect_raw_with(self, net: _Compiled, frame: Frame, tiles: list) -> list:
        """NumPy crops + a plain detector network (guarded when it is on the NPU)."""
        npu = is_npu(net.device)
        g = self.guard
        req = net.requests[0]
        raw_all = []
        for x0, y0, side in tiles:
            k = side / DETECTOR_SIZE
            m = np.array([[k, 0.0, x0], [0.0, k, y0]], dtype=np.float32)
            rgb = frame.warp(m, DETECTOR_SIZE, DETECTOR_SIZE, replicate=False, fill=0.0)
            x = (rgb / 127.5 - 1.0)[None].astype(np.float32)
            if npu:
                t0 = time.perf_counter()
                try:
                    g.start(req, {0: x})
                    g.wait(req, t0)
                finally:
                    g.settle()
                boxes, scores = g.call("get_output_tensor", _output_copies, req, 2)
            else:
                req.infer({0: x})
                boxes, scores = _output_copies(req, 2)
            raw_all.append((boxes, scores, (x0, y0, side)))
        return raw_all

    def _decode_tiles(self, raw_all: list) -> list[Detection]:
        scores_l, boxes_l, kps_l = [], [], []
        for raw_boxes, raw_scores, (x0, y0, side) in raw_all:
            scores, boxes, kps = decode_detections(raw_boxes, raw_scores, self.anchors, self.cfg.detect_min_score)
            if scores.size == 0:
                continue
            scores_l.append(scores)
            boxes_l.append(boxes * side + np.array([x0, y0, x0, y0], dtype=np.float32))
            kps_l.append(kps * side + np.array([x0, y0], dtype=np.float32))
        if not scores_l:
            return []
        found = weighted_nms(np.concatenate(scores_l), np.concatenate(boxes_l), np.concatenate(kps_l),
                             self.cfg.nms_iou, self.cfg.max_people)
        return [Detection(score, box, kp) for score, box, kp in found]

    @staticmethod
    def roi_from_detection(det: Detection) -> Roi:
        return Roi.from_points(det.keypoints[0], det.keypoints[1])

    # -------------------------------------------------------------------------------------------------- landmarks
    def _prepare(self, frame: Frame, roi: Roi) -> np.ndarray:
        rgb = frame.warp(roi.matrix(LANDMARK_SIZE), LANDMARK_SIZE, LANDMARK_SIZE, replicate=True)
        return (rgb / 255.0)[None].astype(np.float32)

    def _decode_outputs(self, outs: list[np.ndarray], roi: Roi) -> PoseLandmarks:
        """Landmark-model outputs (raw, flag, mask, heatmap, world) of one region -> image-space landmarks."""
        return decode_landmarks(outs[0], outs[1], outs[3] if self.cfg.refine else None, outs[4], roi, self.cfg.refine,
                                mask=outs[2] if self.cfg.want_mask else None)

    def landmarks(self, frame: Frame, rois: list[Roi]) -> list[PoseLandmarks]:
        """Run the landmark model on several regions; requests run concurrently on the device."""
        if not rois:
            return []
        t0 = time.perf_counter()
        try:
            return self._landmarks(frame, rois)
        finally:
            self.timing["landmarks"].append((time.perf_counter() - t0) * 1e3)

    def _landmarks(self, frame: Frame, rois: list[Roi]) -> list[PoseLandmarks]:
        key = self._device_key(frame)
        if key is not None:
            split = self._split_lm.get(key)
            if split is not None:
                try:
                    return self._landmarks_split(split, frame, rois)
                except NpuFault as fault:
                    self._lose_npu(str(fault), "landmarks")  # the same frame on the standby, below
            fused = self._fused_lm.get(key)
            if fused is not None:
                return self._landmarks_fused(fused, frame, rois)
        try:
            return self._landmarks_with(self._plain("pose"), frame, rois)
        except NpuFault as fault:
            self._lose_npu(str(fault), "landmarks")
            return self._landmarks_with(self._plain("pose"), frame, rois)

    def _landmarks_split(self, split: _Split, frame: Frame, rois: list[Roi], decode=None) -> list:
        decode = decode or self._decode_outputs
        g = self.guard
        tensor = self._nv12_planes(frame)
        pairs = list(zip(split.crop.requests, split.npu_requests))
        results = []
        try:
            for i in range(0, len(rois), len(pairs)):
                batch = rois[i : i + len(pairs)]
                started = []
                for (crop, npu), roi in zip(pairs, batch):
                    # (the NPU requests already started stay flagged in flight while the GPU cuts this crop)
                    crop.infer({"nv12": tensor, "grid": sampling_grid(roi, frame.width, frame.height)})
                    g.call("set_input_tensor", npu.set_input_tensor, crop.get_output_tensor(0))
                    started.append(time.perf_counter())
                    g.start(npu)
                for (_, npu), roi, t_start in zip(pairs, batch, started):
                    g.wait(npu, t_start)
                    results.append(decode(g.call("get_output_tensor", _outputs, npu, 5), roi))
        finally:
            g.settle()
        return results

    def _landmarks_fused(self, fused: _Compiled, frame: Frame, rois: list[Roi], decode=None) -> list:
        decode = decode or self._decode_outputs
        tensor = self._nv12_tensor(frame)
        reqs = fused.requests
        results = []
        for i in range(0, len(rois), len(reqs)):
            batch = rois[i : i + len(reqs)]
            for req, roi in zip(reqs, batch):
                req.start_async({"frame": tensor, "grid": sampling_grid(roi, frame.width, frame.height)})
            for req, roi in zip(reqs, batch):
                req.wait()
                results.append(decode(_outputs(req, 5), roi))
        return results

    def _landmarks_with(self, net: _Compiled, frame: Frame, rois: list[Roi], decode=None) -> list:
        """NumPy crops + a plain landmark network (guarded when it is on the NPU)."""
        decode = decode or self._decode_outputs
        npu = is_npu(net.device)
        g = self.guard
        reqs = net.requests
        results = []
        try:
            for i in range(0, len(rois), len(reqs)):
                batch = rois[i : i + len(reqs)]
                started = []
                for req, roi in zip(reqs, batch):
                    x = self._prepare(frame, roi)  # (started NPU requests stay flagged in flight meanwhile)
                    started.append(time.perf_counter())
                    if npu:
                        g.start(req, {0: x})
                    else:
                        req.start_async({0: x})
                for req, roi, t_start in zip(reqs, batch, started):
                    if npu:
                        g.wait(req, t_start)
                        outs = g.call("get_output_tensor", _outputs, req, 5)
                    else:
                        req.wait()
                        outs = _outputs(req, 5)
                    results.append(decode(outs, roi))
        finally:
            if npu:
                g.settle()
        return results


__all__ = [
    "NUM_LANDMARKS", "NUM_POSE_LANDMARKS", "AUX_CENTRE", "AUX_SCALE", "DETECTOR_SIZE", "LANDMARK_SIZE", "ssd_anchors",
    "Detection", "Roi", "PoseLandmarks", "decode_detections", "weighted_nms", "refine_from_heatmap",
    "decode_landmarks", "BlazePoseConfig", "BlazePose", "build_fused", "build_fused_landmarks", "build_fused_detector",
    "build_crop_planes", "build_crop_landmarks", "build_crop_detector", "smooth_nv12_probe", "detection_tiles",
    "sampling_grid", "compare_outputs", "CACHE_SAFE_DEVICES", "NPU_UNSAFE", "CROP_SELFTEST_TOL", "PARITY_LIMITS",
    "PARITY_LIMITS_STANDBY", "PARITY_LIMITS_STANDBY_BY_VARIANT", "standby_limits", "is_npu", "NpuFault", "NpuGuard",
]


