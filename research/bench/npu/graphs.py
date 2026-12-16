"""Graph builders for the NPU study: an NPU-friendly fused detector (NV12 -> fixed tiles, no GridSample)."""
from __future__ import annotations

import pathlib

import numpy as np

from common import B


def build_tile_detector(core, det_xml: pathlib.Path, height: int, width: int,
                        tiles: list[tuple[float, float, float]], batch: bool = True):
    """NV12 frame (u8, single plane) -> detector outputs for every square tile of ``tiles``.

    Each tile is cut with a static Slice and resized to 224 with Interpolate (linear_onnx, half_pixel), which for an
    axis-aligned square equals the product's GridSample crop (bilinear, align_corners False) without the GridSample
    the NPU cannot compile. ``batch``: the tiles form one batch of ``len(tiles)``; otherwise one model per tile is
    returned (list).
    """
    import openvino as ov
    import openvino.opset13 as ops
    from openvino.preprocess import ColorFormat, PrePostProcessor

    def body(net, tile_list):
        frame = ops.parameter([1, height, width, 3], ov.Type.f32, name="frame")
        x = ops.transpose(frame, ops.constant(np.array([0, 3, 1, 2], dtype=np.int64)))  # NCHW
        crops = []
        for x0, y0, side in tile_list:
            x0i, y0i, s = int(round(x0)), int(round(y0)), int(round(side))
            c = ops.slice(x, ops.constant(np.array([y0i, x0i], dtype=np.int64)),
                          ops.constant(np.array([y0i + s, x0i + s], dtype=np.int64)),
                          ops.constant(np.array([1, 1], dtype=np.int64)), ops.constant(np.array([2, 3], dtype=np.int64)))
            c = ops.interpolate(c, ops.constant(np.array([B.DETECTOR_SIZE, B.DETECTOR_SIZE], dtype=np.int64)),
                                "linear_onnx", "sizes", axes=ops.constant(np.array([2, 3], dtype=np.int64)),
                                coordinate_transformation_mode="half_pixel")
            crops.append(c)
        s = crops[0] if len(crops) == 1 else ops.concat(crops, 0)
        s = ops.transpose(s, ops.constant(np.array([0, 2, 3, 1], dtype=np.int64)))
        s = ops.add(ops.multiply(s, ops.constant(np.array(1.0 / 127.5, dtype=np.float32))),
                    ops.constant(np.array(-1.0, dtype=np.float32)))
        param = net.get_parameters()[0]
        for target in list(param.output(0).get_target_inputs()):
            target.replace_source_output(s.output(0))
        model = ov.Model([r.input_value(0) for r in net.get_results()], [frame], "tile_detector")
        ppp = PrePostProcessor(model)
        ppp.input("frame").tensor().set_element_type(ov.Type.u8).set_color_format(ColorFormat.NV12_SINGLE_PLANE)
        ppp.input("frame").preprocess().convert_color(ColorFormat.RGB).convert_element_type(ov.Type.f32)
        return ppp.build()

    if batch:
        net = core.read_model(str(det_xml))
        net.reshape([len(tiles), B.DETECTOR_SIZE, B.DETECTOR_SIZE, 3])
        return body(net, tiles)
    return [body(core.read_model(str(det_xml)), [t]) for t in tiles]


def build_rgb_batch_detector(core, det_xml: pathlib.Path, n: int):
    """Plain detector reshaped to a static batch of ``n`` (for NPU batch-vs-requests timing)."""
    net = core.read_model(str(det_xml))
    net.reshape([n, B.DETECTOR_SIZE, B.DETECTOR_SIZE, 3])
    return net


def build_crop(core, height: int, width: int, out_size: int, padding: str, scale: float, offset: float, n: int = 1):
    """Crop-only graph: NV12 frame + ``n`` sampling grids -> ``float32[n, out, out, 3]`` network input.

    The product's fused graph without the network, for a host device (CPU or GPU) that prepares inputs for a network
    compiled on the NPU (which cannot take NV12 input: every NV12 graph hangs it).
    """
    import openvino as ov
    import openvino.opset13 as ops
    from openvino.preprocess import ColorFormat, PrePostProcessor

    frame = ops.parameter([1, height, width, 3], ov.Type.f32, name="frame")
    grids = [ops.parameter([1, out_size, out_size, 2], ov.Type.f32, name=f"grid{i}") for i in range(n)]
    x = ops.transpose(frame, ops.constant(np.array([0, 3, 1, 2], dtype=np.int64)))
    crops = [ops.grid_sample(x, g, {"align_corners": False, "mode": "bilinear", "padding_mode": padding}) for g in grids]
    s = crops[0] if n == 1 else ops.concat(crops, 0)
    s = ops.transpose(s, ops.constant(np.array([0, 2, 3, 1], dtype=np.int64)))
    s = ops.add(ops.multiply(s, ops.constant(np.array(scale, dtype=np.float32))),
                ops.constant(np.array(offset, dtype=np.float32)))
    model = ov.Model([s], [frame, *grids], "crop")
    ppp = PrePostProcessor(model)
    ppp.input("frame").tensor().set_element_type(ov.Type.u8).set_color_format(ColorFormat.NV12_SINGLE_PLANE)
    ppp.input("frame").preprocess().convert_color(ColorFormat.RGB).convert_element_type(ov.Type.f32)
    return ppp.build()


def build_crop_planes(core, height: int, width: int, out_size: int, scale: float, offset: float,
                      convert_first: bool = True):
    """Cheaper crop graph for a host device: samples the Y and UV planes of the NV12 buffer directly (GridSample on
    each plane, chroma at half resolution with the same normalised grid) and converts only the ``out_size`` square to
    RGB (BT.601 limited range, the constants of posekiosk.perception.imaging). Input ``nv12`` u8 ``[1, H*3/2, W]`` (the
    raw buffer, no copy), ``grid`` as for the product's fused graphs; border padding (detector tiles lie inside the
    frame). Output ``float32[1, out, out, 3]`` already scaled for the network.
    """
    import openvino as ov
    import openvino.opset13 as ops

    def i64(v):
        return ops.constant(np.array(v, dtype=np.int64))

    def f32(v):
        return ops.constant(np.array(v, dtype=np.float32))

    nv12 = ops.parameter([1, height * 3 // 2, width], ov.Type.u8, name="nv12")
    grid = ops.parameter([1, out_size, out_size, 2], ov.Type.f32, name="grid")
    y = ops.reshape(ops.slice(nv12, i64([0]), i64([height]), i64([1]), i64([1])), i64([1, 1, height, width]), False)
    uv = ops.slice(nv12, i64([height]), i64([height * 3 // 2]), i64([1]), i64([1]))
    uv = ops.transpose(ops.reshape(uv, i64([1, height // 2, width // 2, 2]), False), i64([0, 3, 1, 2]))
    if convert_first:
        y, uv = ops.convert(y, ov.Type.f32), ops.convert(uv, ov.Type.f32)
    attrs = {"align_corners": False, "mode": "bilinear", "padding_mode": "border"}
    ys = ops.grid_sample(y, grid, attrs)
    uvs = ops.grid_sample(uv, grid, attrs)
    if not convert_first:
        ys, uvs = ops.convert(ys, ov.Type.f32), ops.convert(uvs, ov.Type.f32)
    yy = ops.multiply(ops.subtract(ys, f32(16.0)), f32(1.164383))
    u = ops.subtract(ops.slice(uvs, i64([0]), i64([1]), i64([1]), i64([1])), f32(128.0))
    v = ops.subtract(ops.slice(uvs, i64([1]), i64([2]), i64([1]), i64([1])), f32(128.0))
    r = ops.add(yy, ops.multiply(v, f32(1.596027)))
    g = ops.add(ops.add(yy, ops.multiply(u, f32(-0.391762))), ops.multiply(v, f32(-0.812968)))
    b = ops.add(yy, ops.multiply(u, f32(2.017232)))
    rgb = ops.clamp(ops.concat([r, g, b], 1), 0.0, 255.0)
    rgb = ops.transpose(rgb, i64([0, 2, 3, 1]))
    out = ops.add(ops.multiply(rgb, f32(scale)), f32(offset))
    return ov.Model([out], [nv12, grid], "crop_planes")


def build_crop_landmarks(core, height: int, width: int, n: int = 1):
    return build_crop(core, height, width, B.LANDMARK_SIZE, "border", 1.0 / 255.0, 0.0, n)


def build_crop_detector(core, height: int, width: int, n: int = 3):
    return build_crop(core, height, width, B.DETECTOR_SIZE, "zeros", 1.0 / 127.5, -1.0, n)


#: Anchors per detector head (strides 8, 16, 32x3). Reshaping the detector to batch N keeps its internal
#: Reshape(1, -1, 12) per head, so the batched output is [head0 x N, head1 x N, head2 x N], not batch-major.
HEAD_ANCHORS = (1568, 392, 294)


def unbatch_detector(raw: np.ndarray, n: int) -> list[np.ndarray]:
    """Split a batched detector output ``[1, N*2254, C]`` into N arrays ``[1, 2254, C]`` in anchor order."""
    flat = raw.reshape(-1, raw.shape[-1])
    out = [[] for _ in range(n)]
    off = 0
    for k in HEAD_ANCHORS:
        for i in range(n):
            out[i].append(flat[off + i * k: off + (i + 1) * k])
        off += n * k
    return [np.concatenate(parts)[None] for parts in out]


__all__ = ["build_tile_detector", "build_rgb_batch_detector", "unbatch_detector", "HEAD_ANCHORS", "build_crop", "build_crop_planes",
           "build_crop_landmarks", "build_crop_detector"]
