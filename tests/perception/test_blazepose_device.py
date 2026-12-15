"""BlazePose on this machine's devices. Skipped where the converted models or the reference stills are missing."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from posekiosk.perception import blazepose as B
from posekiosk.perception.imaging import Frame
from posekiosk.perception.layouts import blazepose_observation

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "ov"
STILLS = ROOT / "_reference" / "deck_stills"
pytestmark = pytest.mark.skipif(
    not (MODELS / "blazepose_detector.xml").exists() or not (MODELS / "blazepose_full_landmarks.xml").exists(),
    reason="converted BlazePose models not present",
)


def _rgb(name: str, size: tuple[int, int] | None = None) -> np.ndarray:
    from PIL import Image  # test-only dependency

    im = Image.open(STILLS / f"{name}.png").convert("RGB")
    if size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im)


def _to_nv12(rgb: np.ndarray) -> np.ndarray:
    yy = (0.257 * rgb[..., 0] + 0.504 * rgb[..., 1] + 0.098 * rgb[..., 2] + 16).astype(np.uint8)
    sub = rgb[::2, ::2].astype(np.float32)
    u = (-0.148 * sub[..., 0] - 0.291 * sub[..., 1] + 0.439 * sub[..., 2] + 128).astype(np.uint8)
    v = (0.439 * sub[..., 0] - 0.368 * sub[..., 1] - 0.071 * sub[..., 2] + 128).astype(np.uint8)
    return np.concatenate((yy.reshape(-1), np.stack((u, v), -1).reshape(-1)))


@pytest.fixture(scope="module")
def bp():
    return B.BlazePose(B.BlazePoseConfig(model_dir=MODELS, variant="full"))


def test_models_pass_their_self_tests(bp):
    for part in (bp.detector, bp.landmarker):
        last = part.selftest["attempts"][-1]
        assert last.get("ok") is True, part.selftest


@pytest.mark.skipif(not STILLS.exists(), reason="reference stills not present")
def test_fused_nv12_path_matches_numpy_path_on_a_real_image(bp):
    rgb = _rgb("e07_side_bend_a", (1920, 1080))
    nv12 = Frame("nv12", _to_nv12(rgb), 1920, 1080)
    assert bp.prepare_for(1920, 1080), bp.describe()
    dets = bp.detect(nv12)
    assert len(dets) == 1 and dets[0].score > 0.8
    roi = bp.roi_from_detection(dets[0])
    fused = bp.landmarks(nv12, [roi])[0]
    bp.cfg.fused = False
    try:
        plain = B.BlazePose.landmarks.__get__(bp)(Frame("rgb", rgb, 1920, 1080), [roi])[0]
    finally:
        bp.cfg.fused = True
    err = np.linalg.norm(fused.xy[:33] - plain.xy[:33], axis=1)
    assert np.median(err) < 1.5 and err.max() < 6.0, (np.median(err), err.max())
    assert fused.score > 0.9


@pytest.mark.skipif(not STILLS.exists(), reason="reference stills not present")
def test_two_people_at_kiosk_scale_are_both_found_and_tracked(bp):
    canvas = np.full((1080, 1920, 3), 230, np.uint8)
    for name, x0 in (("e07_side_bend_c_neutral", 330), ("e05_overhead_elbow_a", 1000)):
        tile = _rgb(name, (980, 546))[:, 180:700]
        canvas[480:1026, x0 : x0 + 520] = tile
    frame = Frame("nv12", _to_nv12(canvas), 1920, 1080)
    dets = bp.detect(frame)
    assert len(dets) == 2, [d.score for d in dets]
    results = bp.landmarks(frame, [bp.roi_from_detection(d) for d in dets])
    tracked = bp.landmarks(frame, [r.next_roi for r in results])
    for r in tracked:
        obs = blazepose_observation(r, 1920, 1080)
        assert r.score > 0.8 and obs.conf[obs.conf > 0].mean() > 0.7
    xs = sorted(float(np.median(r.xy[:33, 0])) for r in tracked)
    assert xs[0] < 960 < xs[1]
