"""The NPU path on this machine's devices (R_npu_study 8.7). Skipped where the models, the devices or the replay frames
are missing.

* the crop graph (``build_crop_planes``) equals ``Frame.warp`` for random regions (shift, scale, rotation +-30 deg,
  regions across the frame edge) and detector tiles, on the CPU (everywhere) and on the GPU in f32;
* parity on the replay frames (local camera frames, never copied into the repository: ``POSEKIOSK_REPLAY_DIR`` or
  ``research/tmp/replay``): the NPU split path against the plain network on the CPU in f32 with NumPy crops, and
  against the fused GPU standby - decoded landmarks, detections;
* the NPU blob cache: a warm load gives bit-identical outputs to a fresh compile.
"""
from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

from posekiosk.perception import blazepose as B
from posekiosk.perception.imaging import Frame

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "ov"
REPLAY = pathlib.Path(os.environ.get("POSEKIOSK_REPLAY_DIR") or ROOT / "research" / "tmp" / "replay")
HAVE_MODELS = (MODELS / "blazepose_detector.xml").exists() and (MODELS / "blazepose_full_landmarks.xml").exists()


def _devices() -> list[str]:
    try:
        import openvino as ov

        return list(ov.Core().available_devices)
    except Exception:  # noqa: BLE001
        return []


DEVICES = _devices()
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="converted BlazePose models not present")
needs_npu = pytest.mark.skipif(not ({"NPU", "GPU"} <= set(DEVICES)) or not HAVE_MODELS,
                               reason="needs the NPU, the GPU and the models")


def _random_rois(rng, w: int, h: int, n: int) -> list[B.Roi]:
    side = float(min(w, h))
    rois = []
    for _ in range(n):
        rois.append(B.Roi(float(rng.uniform(-0.1, 1.1) * w), float(rng.uniform(-0.1, 1.1) * h),
                          float(rng.uniform(0.3, 1.3) * side), float(np.radians(rng.uniform(-30, 30)))))
    return rois


@pytest.mark.parametrize("device", ["CPU", "GPU"])
def test_crop_graph_equals_the_numpy_warp(device):
    if device not in DEVICES:
        pytest.skip(f"no {device}")
    import openvino as ov

    core = ov.Core()
    w, h = 640, 360
    frame = Frame("nv12", B.smooth_nv12_probe(w, h, seed=5), w, h)
    tensor = np.asarray(frame.data).reshape(1, h * 3 // 2, w)
    cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}
    lm = core.compile_model(B.build_crop_landmarks(h, w), device, cfg).create_infer_request()
    worst = 0.0
    for roi in _random_rois(np.random.default_rng(1), w, h, 12):
        lm.infer({"nv12": tensor, "grid": B.sampling_grid(roi, w, h, B.LANDMARK_SIZE)})
        got = lm.get_output_tensor(0).data[0] * 255.0
        ref = frame.warp(roi.matrix(B.LANDMARK_SIZE), B.LANDMARK_SIZE, B.LANDMARK_SIZE, replicate=True)
        worst = max(worst, float(np.abs(got - ref).max()))
    det = core.compile_model(B.build_crop_detector(h, w), device, cfg).create_infer_request()
    for x0, y0, s in B.detection_tiles(w, h) + [(-90.3, -20.7, 400.0), (500.2, 100.4, 300.0)]:
        det.infer({"nv12": tensor, "grid": B.sampling_grid(B.Roi(x0 + s / 2, y0 + s / 2, s, 0.0), w, h,
                                                            B.DETECTOR_SIZE)})
        got = (det.get_output_tensor(0).data[0] + 1.0) * 127.5
        k = s / B.DETECTOR_SIZE
        ref = frame.warp(np.array([[k, 0, x0], [0, k, y0]], np.float32), B.DETECTOR_SIZE, B.DETECTOR_SIZE,
                         replicate=False, fill=0.0)
        worst = max(worst, float(np.abs(got - ref).max()))
    assert worst <= B.CROP_SELFTEST_TOL, worst


# ------------------------------------------------------------------------------------------------- on the NPU
@pytest.fixture(scope="module")
def bp(tmp_path_factory):
    pose = B.BlazePose(B.BlazePoseConfig(model_dir=MODELS, variant="full", detector_device="NPU",
                                         landmark_device="NPU", cache_dir=tmp_path_factory.mktemp("ov_cache")))
    pose.prepare_for(1920, 1080)
    return pose


def _keep(outs, roi):
    return (B.decode_landmarks(outs[0], outs[1], None, outs[4], roi, refine=False), [np.array(o) for o in outs])


@needs_npu
def test_both_stages_run_on_the_npu_after_their_self_tests(bp):
    d = bp.stage_devices()
    assert d == {"detector": "NPU", "pose": "NPU", "crop": "GPU", "standby": "GPU (fused)", "degraded": []}, d
    for stage in ("pose", "detector"):
        rep = bp.describe()["split"]["1920x1080"][stage]
        assert rep["parity"]["ok"] and rep["crop"]["max_err_255"] <= 0.05, rep


@needs_npu
@pytest.mark.skipif(not (REPLAY / "two_people.npy").exists(), reason="replay frames not present (POSEKIOSK_REPLAY_DIR)")
def test_parity_on_the_replay_frames(bp):
    key = (1920, 1080)
    split, fused = bp._split_lm[key], bp._fused_lm[key]
    cpu = bp._cpu_reference("pose")
    dsplit, dfused = bp._split_det[key], bp._fused_det[key]
    dcpu = bp._cpu_reference("detector")
    people = 0
    for name in ("two_people", "one_person", "one_person_reach"):
        path = REPLAY / f"{name}.npy"
        if not path.exists():
            continue
        frame = Frame("nv12", np.load(path).reshape(-1), 1920, 1080)
        tiles = B.detection_tiles(1920, 1080)
        npu_dets = bp._decode_tiles(bp._detect_raw_split(dsplit, frame, tiles))
        cpu_dets = bp._decode_tiles(bp._detect_raw_with(dcpu, frame, tiles))
        std_dets = bp._decode_tiles(bp._detect_raw_fused(dfused, frame, tiles))
        assert len(npu_dets) == len(cpu_dets) == len(std_dets) >= 1, name
        for a, b in zip(npu_dets, cpu_dets):
            assert float(B._iou(a.box, b.box[None])[0]) > 0.98 and abs(a.score - b.score) < 0.01
        for det in npu_dets:
            roi = bp.roi_from_detection(det)
            npu = bp._landmarks_split(split, frame, [roi], _keep)[0]
            vs_cpu = B._landmark_distance(npu, bp._landmarks_with(cpu, frame, [roi], _keep)[0], roi)
            vs_std = B._landmark_distance(npu, bp._landmarks_fused(fused, frame, [roi], _keep)[0], roi)
            # a visitor's landmarks move 0.2 % of the region (p95) from one camera frame to the next (R_npu_study 2)
            assert vs_cpu["px_p95_frac"] < 0.0025 and vs_cpu["world_p95_m"] < 0.018, (name, vs_cpu)
            assert vs_std["px_p95_frac"] < 0.005 and vs_std["world_p95_m"] < 0.03, (name, vs_std)
            assert vs_cpu["visibility_max"] < 0.05 and npu[0].score > 0.9
            people += 1
    assert people >= 2
    bp._cpu_refs.clear()


@needs_npu
def test_the_npu_blob_cache_loads_bit_identical_networks(tmp_path):
    import openvino as ov

    xml = MODELS / "blazepose_full_landmarks.xml"
    x = np.random.default_rng(4).uniform(0, 1, (1, 256, 256, 3)).astype(np.float32)
    outs = []
    for _ in range(2):  # the first compile fills the cache, the second loads from it
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(tmp_path)})
        compiled = core.compile_model(str(xml), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
        req = compiled.create_infer_request()
        req.infer({0: x})
        outs.append(([req.get_output_tensor(k).data.copy() for k in range(5)],
                     bool(compiled.get_property("LOADED_FROM_CACHE"))))
        del req, compiled, core
    assert outs[1][1] and not outs[0][1]
    for a, b in zip(outs[0][0], outs[1][0]):
        assert np.array_equal(a, b)
