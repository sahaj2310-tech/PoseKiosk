"""Image sampling for model inputs: affine warps of RGB or NV12 frames into small float tensors, in pure NumPy.

Coordinate convention (used everywhere in ``posekiosk.perception``): continuous image coordinates where pixel ``(i, j)``
spans ``[i, i+1) x [j, j+1)`` - its centre is at ``(i + 0.5, j + 0.5)``. Model outputs, regions of interest and
landmarks are all expressed in this continuous frame of the unmirrored, already-rotated camera image.

A warp is described by a 2x3 matrix ``M`` mapping *destination* continuous coordinates to *source* continuous
coordinates: ``src = M @ [x_dst, y_dst, 1]``. Sampling is bilinear at destination pixel centres.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _dst_centres(out_h: int, out_w: int) -> tuple[np.ndarray, np.ndarray]:
    key = (out_h, out_w)
    grid = _GRID_CACHE.get(key)
    if grid is None:
        ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
        grid = (xs + 0.5, ys + 0.5)
        _GRID_CACHE[key] = grid
    return grid


def _source_positions(m: np.ndarray, out_h: int, out_w: int) -> tuple[np.ndarray, np.ndarray]:
    xd, yd = _dst_centres(out_h, out_w)
    sx = m[0, 0] * xd + m[0, 1] * yd + m[0, 2]
    sy = m[1, 0] * xd + m[1, 1] * yd + m[1, 2]
    return sx, sy


def _bilinear_setup(sx: np.ndarray, sy: np.ndarray, width: int, height: int, replicate: bool):
    """Integer neighbours, weights and an inside mask for bilinear sampling at continuous positions."""
    xc = sx - 0.5
    yc = sy - 0.5
    x0f = np.floor(xc)
    y0f = np.floor(yc)
    fx = (xc - x0f).astype(np.float32)
    fy = (yc - y0f).astype(np.float32)
    x0 = x0f.astype(np.int32)
    y0 = y0f.astype(np.int32)
    inside = None
    if not replicate:
        inside = (sx >= 0.0) & (sx < width) & (sy >= 0.0) & (sy < height)
    x1 = x0 + 1
    y1 = y0 + 1
    np.clip(x0, 0, width - 1, out=x0)
    np.clip(x1, 0, width - 1, out=x1)
    np.clip(y0, 0, height - 1, out=y0)
    np.clip(y1, 0, height - 1, out=y1)
    return x0, x1, y0, y1, fx, fy, inside


def _gather4(flat: np.ndarray, width: int, x0, x1, y0, y1) -> tuple[np.ndarray, ...]:
    """The four bilinear neighbours from a row-major ``[H*W, C]`` (or ``[H*W]``) array via flat-index ``take``."""
    r0 = y0 * width
    r1 = y1 * width
    return (flat.take((r0 + x0).ravel(), axis=0), flat.take((r0 + x1).ravel(), axis=0),
            flat.take((r1 + x0).ravel(), axis=0), flat.take((r1 + x1).ravel(), axis=0))


def _lerp4(a, b, c, d, fx, fy) -> np.ndarray:
    """Bilinear blend of flat neighbour arrays (uint8) with flat weights; float32 result."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c = c.astype(np.float32)
    d = d.astype(np.float32)
    if a.ndim == 2:
        fx = fx[:, None]
        fy = fy[:, None]
    top = a + (b - a) * fx
    return top + ((c + (d - c) * fx) - top) * fy


def warp_rgb(image: np.ndarray, m: np.ndarray, out_h: int, out_w: int, replicate: bool = True,
             fill: float = 0.0) -> np.ndarray:
    """Bilinear affine warp of an ``uint8[H, W, 3]`` RGB image; returns ``float32[out_h, out_w, 3]`` in 0..255."""
    height, width = image.shape[:2]
    sx, sy = _source_positions(np.asarray(m, dtype=np.float32), out_h, out_w)
    x0, x1, y0, y1, fx, fy, inside = _bilinear_setup(sx, sy, width, height, replicate)
    flat = np.ascontiguousarray(image).reshape(-1, image.shape[2])
    out = _lerp4(*_gather4(flat, width, x0, x1, y0, y1), fx.ravel(), fy.ravel()).reshape(out_h, out_w, -1)
    if inside is not None:
        out[~inside] = fill
    return out


# BT.601 limited-range YUV -> RGB (what UVC cameras and Media Foundation deliver for NV12 unless stated otherwise).
_Y_OFF, _Y_GAIN = 16.0, 1.164383
_RV, _GU, _GV, _BU = 1.596027, -0.391762, -0.812968, 2.017232


def nv12_planes(buffer: np.ndarray, width: int, height: int, stride: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Views of the Y plane ``uint8[H, W]`` and interleaved UV plane ``uint8[H/2, W/2, 2]`` of an NV12 buffer."""
    stride = stride or width
    flat = np.asarray(buffer, dtype=np.uint8).reshape(-1)
    y = flat[: stride * height].reshape(height, stride)[:, :width]
    uv = flat[stride * height : stride * height + stride * (height // 2)].reshape(height // 2, stride)[:, :width]
    return y, uv.reshape(height // 2, width // 2, 2)


def yuv_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Float YUV (0..255, any shape) to float RGB (0..255), BT.601 limited range."""
    yy = (y - _Y_OFF) * _Y_GAIN
    uu = u - 128.0
    vv = v - 128.0
    rgb = np.stack((yy + _RV * vv, yy + _GU * uu + _GV * vv, yy + _BU * uu), axis=-1)
    return np.clip(rgb, 0.0, 255.0)


def warp_nv12(y_plane: np.ndarray, uv_plane: np.ndarray, m: np.ndarray, out_h: int, out_w: int,
              replicate: bool = True, fill: float = 0.0) -> np.ndarray:
    """Bilinear affine warp of an NV12 frame straight to RGB ``float32[out_h, out_w, 3]`` (0..255).

    Luma is sampled at full resolution, chroma at half resolution (positions scaled by 1/2), then converted.
    """
    height, width = y_plane.shape
    sx, sy = _source_positions(np.asarray(m, dtype=np.float32), out_h, out_w)
    x0, x1, y0, y1, fx, fy, inside = _bilinear_setup(sx, sy, width, height, replicate)
    yflat = y_plane.reshape(-1) if y_plane.flags.c_contiguous else np.ascontiguousarray(y_plane).reshape(-1)
    yv = _lerp4(*_gather4(yflat, width, x0, x1, y0, y1), fx.ravel(), fy.ravel())
    cx0, cx1, cy0, cy1, cfx, cfy, _ = _bilinear_setup(sx * 0.5, sy * 0.5, width // 2, height // 2, True)
    uvflat = np.ascontiguousarray(uv_plane).reshape(-1, 2)
    uvv = _lerp4(*_gather4(uvflat, width // 2, cx0, cx1, cy0, cy1), cfx.ravel(), cfy.ravel())
    out = yuv_to_rgb(yv, uvv[:, 0], uvv[:, 1]).reshape(out_h, out_w, 3)
    if inside is not None:
        out[~inside] = fill
    return out.astype(np.float32, copy=False)


@dataclass(slots=True)
class Frame:
    """One camera frame in whichever pixel layout the source delivered.

    ``fmt`` is ``"rgb"`` (``data`` is ``uint8[H, W, 3]``) or ``"nv12"`` (``data`` is the raw NV12 buffer).
    """

    fmt: str
    data: np.ndarray
    width: int
    height: int
    frame_id: int = 0
    t_capture_ns: int = 0
    stride: int | None = None

    def warp(self, m: np.ndarray, out_h: int, out_w: int, replicate: bool = True, fill: float = 0.0) -> np.ndarray:
        """RGB float32 crop (0..255) through the destination→source affine ``m``."""
        if self.fmt == "rgb":
            return warp_rgb(self.data, m, out_h, out_w, replicate, fill)
        if self.fmt == "nv12":
            y, uv = nv12_planes(self.data, self.width, self.height, self.stride)
            return warp_nv12(y, uv, m, out_h, out_w, replicate, fill)
        raise ValueError(f"unsupported frame format {self.fmt!r}")


def letterbox_matrix(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[np.ndarray, float, float, float]:
    """Destination→source affine for an aspect-preserving letterbox, plus (scale, pad_x, pad_y) in destination pixels."""
    scale = min(dst_w / src_w, dst_h / src_h)
    pad_x = (dst_w - src_w * scale) * 0.5
    pad_y = (dst_h - src_h * scale) * 0.5
    m = np.array([[1.0 / scale, 0.0, -pad_x / scale], [0.0, 1.0 / scale, -pad_y / scale]], dtype=np.float32)
    return m, float(scale), float(pad_x), float(pad_y)


__all__ = ["warp_rgb", "warp_nv12", "nv12_planes", "yuv_to_rgb", "Frame", "letterbox_matrix"]
