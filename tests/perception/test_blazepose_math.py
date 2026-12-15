"""Device-free tests of the BlazePose pre/post-processing and the canonical layout mapping."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.skeleton_def import LANDMARK_INDEX
from posekiosk.perception import blazepose as B
from posekiosk.perception.imaging import Frame, letterbox_matrix, nv12_planes, warp_rgb, yuv_to_rgb
from posekiosk.perception.layouts import BLAZEPOSE_NAMES, blazepose_observation


def test_anchor_count_and_layout():
    a = B.ssd_anchors()
    assert a.shape == (2254, 2)
    # first layer: 28x28 cells, 2 anchors per cell, centres at (x + 0.5) / 28
    assert np.allclose(a[0], [0.5 / 28, 0.5 / 28]) and np.allclose(a[1], a[0])
    assert np.allclose(a[-1], [6.5 / 7, 6.5 / 7])
    assert a.min() > 0 and a.max() < 1


@pytest.mark.parametrize("angle_deg", [0.0, 30.0, -60.0, 120.0])
def test_roi_from_points_rotation_and_matrix(angle_deg):
    centre = np.array([500.0, 400.0])
    a = math.radians(angle_deg)
    up = np.array([math.sin(a), -math.cos(a)])  # image y down: rotation 0 means the scale point is straight above
    roi = B.Roi.from_points(centre, centre + 100.0 * up)
    assert math.isclose(roi.rotation, a, abs_tol=1e-6) or math.isclose(abs(roi.rotation), math.pi, abs_tol=1e-6)
    assert math.isclose(roi.size, 2 * 100 * B.ROI_SCALE, rel_tol=1e-6)
    # crop centre maps to the ROI centre; the crop's "up" maps along the hip -> scale-point direction
    mid = roi.to_image(np.array([[128.0, 128.0]]), 256)[0]
    top = roi.to_image(np.array([[128.0, 0.0]]), 256)[0]
    assert np.allclose(mid, centre, atol=1e-3)
    d = (top - mid) / np.linalg.norm(top - mid)
    assert np.allclose(d, up, atol=1e-5)
    c = roi.corners()
    assert np.isclose(np.linalg.norm(c[1] - c[0]), roi.size, rtol=1e-5)


def test_decode_detections_inverts_the_encoding():
    anchors = B.ssd_anchors()
    raw = np.zeros((1, 2254, 12), np.float32)
    scores = np.full((1, 2254, 1), -20.0, np.float32)
    k = 1000
    # box centred 0.1 to the right of the anchor, 0.3 x 0.5 in size; keypoint 0 at the anchor + (0, 0.05)
    raw[0, k, :4] = [0.1 * 224, 0.0, 0.3 * 224, 0.5 * 224]
    raw[0, k, 4:6] = [0.0, 0.05 * 224]
    scores[0, k, 0] = 5.0
    s, boxes, kps = B.decode_detections(raw, scores, anchors, 0.5)
    assert s.shape == (1,) and s[0] > 0.99
    cx, cy = anchors[k] + [0.1, 0.0]
    assert np.allclose(boxes[0], [cx - 0.15, cy - 0.25, cx + 0.15, cy + 0.25], atol=1e-5)
    assert np.allclose(kps[0, 0], anchors[k] + [0.0, 0.05], atol=1e-5)


def test_weighted_nms_merges_overlaps_and_keeps_separate_people():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], np.float32)
    kps = np.zeros((3, 4, 2), np.float32)
    kps[1] += 2.0
    scores = np.array([0.9, 0.6, 0.8], np.float32)
    out = B.weighted_nms(scores, boxes, kps, 0.3)
    assert len(out) == 2
    s0, b0, k0 = out[0]
    assert s0 == pytest.approx(0.9)
    assert np.allclose(b0, (boxes[0] * 0.9 + boxes[1] * 0.6) / 1.5, atol=1e-5)
    assert np.allclose(k0, 2.0 * 0.6 / 1.5, atol=1e-5)


def test_heatmap_refinement_finds_subpixel_peak_and_spread():
    hm = np.full((64, 64, 39), -10.0, np.float32)
    ys, xs = np.mgrid[0:64, 0:64].astype(np.float32)
    true = (20.3, 31.7)
    blob = np.exp(-((xs - true[0]) ** 2 + (ys - true[1]) ** 2) / (2 * 1.2**2))
    hm[..., 5] = np.log(blob + 1e-6) - np.log(1 - blob + 1e-6)  # logits whose sigmoid is the blob
    xy = np.full((39, 2), 128.0, np.float32)
    xy[5] = [true[0] / 64 * 256 + 3.0, true[1] / 64 * 256 - 2.0]  # coarse estimate a few pixels off
    out, refined, spread = B.refine_from_heatmap(xy, hm)
    assert refined[5] and not refined[0]
    assert abs(out[5, 0] / 256 * 64 - true[0]) < 0.35 and abs(out[5, 1] / 256 * 64 - true[1]) < 0.35
    assert 0.8 < spread[5] < 1.8 and np.isnan(spread[0])


def test_warp_rgb_identity_shift_and_letterbox():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    ident = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    assert np.allclose(warp_rgb(img, ident, 40, 60), img, atol=1e-3)
    shifted = warp_rgb(img, np.array([[1, 0, 5], [0, 1, 3]], np.float32), 30, 50)
    assert np.allclose(shifted, img[3:33, 5:55], atol=1e-3)
    m, scale, px, py = letterbox_matrix(60, 40, 224, 224)
    assert scale == pytest.approx(224 / 60) and px == 0 and py == pytest.approx((224 - 40 * scale) / 2)
    lb = warp_rgb(img, m, 224, 224, replicate=False, fill=0.0)
    assert lb[0].max() == 0 and lb[-1].max() == 0  # padding is black


def test_nv12_planes_and_colour_conversion():
    w, h = 8, 4
    buf = np.zeros(w * h * 3 // 2, np.uint8)
    y, uv = nv12_planes(buf, w, h)
    assert y.shape == (h, w) and uv.shape == (h // 2, w // 2, 2)
    white = yuv_to_rgb(np.float32(235), np.float32(128), np.float32(128))
    black = yuv_to_rgb(np.float32(16), np.float32(128), np.float32(128))
    assert np.allclose(white, 255, atol=1) and np.allclose(black, 0, atol=1)
    red = yuv_to_rgb(np.float32(81), np.float32(90), np.float32(240))  # BT.601 limited-range red
    assert red[0] > 240 and red[1] < 15 and red[2] < 15


def test_nv12_and_rgb_paths_agree_on_a_smooth_image():
    w, h = 64, 48
    nv12 = B.smooth_nv12_probe(w, h, seed=3)
    y, uv = nv12_planes(nv12, w, h)
    up = np.repeat(np.repeat(uv.astype(np.float32), 2, 0), 2, 1)
    rgb = yuv_to_rgb(y.astype(np.float32), up[..., 0], up[..., 1]).round().astype(np.uint8)
    m = np.array([[0.8, 0.1, 6.0], [-0.1, 0.8, 5.0]], np.float32)
    a = Frame("nv12", nv12, w, h).warp(m, 32, 32)
    b = Frame("rgb", rgb, w, h).warp(m, 32, 32)
    assert np.abs(a - b).mean() < 2.0


def test_sampling_grid_matches_roi_matrix():
    roi = B.Roi(300.0, 200.0, 150.0, 0.4)
    g = B.sampling_grid(roi, 640, 480, 256)[0]
    m = roi.matrix(256)
    for u, v in ((0, 0), (255, 0), (128, 128), (17, 200)):
        src = m @ np.array([u + 0.5, v + 0.5, 1.0], np.float32)
        assert np.allclose(g[v, u], [src[0] / 640 * 2 - 1, src[1] / 480 * 2 - 1], atol=1e-5)


def test_detection_tiles_cover_the_frame_with_overlap():
    for w, h in ((1920, 1080), (1280, 720), (1080, 1920), (800, 800), (3840, 2160)):
        tiles = B.detection_tiles(w, h)
        side = min(w, h)
        assert all(t[2] == side for t in tiles)
        covered = np.zeros(max(w, h), bool)
        for x0, y0, s in tiles:
            start = int(x0 if w >= h else y0)
            covered[start : start + int(s)] = True
        assert covered.all()


def _fake_landmarks() -> B.PoseLandmarks:
    xy = np.stack((np.arange(39, dtype=np.float32) * 10 + 100, np.arange(39, dtype=np.float32) * 5 + 50), -1)
    world = np.zeros((39, 3), np.float32)
    world[:, 2] = np.arange(39, dtype=np.float32) * 0.01
    roi = B.Roi(300, 300, 400, 0.0)
    return B.PoseLandmarks(xy=xy, z=np.zeros(39, np.float32), visibility=np.full(39, 0.9, np.float32),
                           presence=np.full(39, 1.0, np.float32), sigma_px=np.full(39, 4.0, np.float32), world=world,
                           score=1.0, roi=roi, next_roi=roi)


def test_layout_maps_names_and_midpoints():
    pl = _fake_landmarks()
    obs = blazepose_observation(pl, 1920, 1080)
    li = LANDMARK_INDEX
    assert np.allclose(obs.xy[li["l_wrist"]], pl.xy[BLAZEPOSE_NAMES.index("left_wrist")])
    assert np.allclose(obs.xy[li["r_ankle"]], pl.xy[BLAZEPOSE_NAMES.index("right_ankle")])
    assert np.allclose(obs.xy[li["l_hand"]], 0.5 * (pl.xy[17] + pl.xy[19]))
    assert np.allclose(obs.xy[li["pelvis"]], 0.5 * (pl.xy[23] + pl.xy[24]))
    assert obs.conf[li["head_top"]] == 0 and obs.conf[li["neck"]] == 0 and obs.conf[li["l_small_toe"]] == 0
    assert obs.conf[li["l_shoulder"]] == pytest.approx(0.9)
    assert np.allclose(obs.xy[li["hip_mid"]], 0.5 * (pl.xy[23] + pl.xy[24]))  # derived landmarks filled
    assert obs.z_rel is not None and obs.z_rel[li["nose"]] == pytest.approx(0.0)
    assert obs.z_rel[li["l_hip"]] == pytest.approx(0.23)


def test_layout_downweights_landmarks_outside_the_image():
    pl = _fake_landmarks()
    pl.xy[27] = [-50.0, 500.0]  # left ankle off the left edge
    obs = blazepose_observation(pl, 1920, 1080)
    assert obs.conf[LANDMARK_INDEX["l_ankle"]] == pytest.approx(0.09)
