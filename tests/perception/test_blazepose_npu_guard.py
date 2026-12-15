"""The NPU path and its guard, without hardware (a fake OpenVINO core: tests/perception/fake_ov.py).

R_npu_study section 1: fused NV12 / GridSample graphs compile for the NPU and then lose the device on their first
inference; the next call on any NPU request aborts the process. Only the plain networks may be compiled for it, their
crops come from a crop graph on the GPU (f32) or CPU, and on the first NPU exception or watchdog timeout the same call is
served by the fused GPU standby and no NPU object is ever called again (the fake counts such calls: the real process
would abort).
"""
from __future__ import annotations

import os
import pathlib
import stat

import numpy as np
import pytest

from posekiosk.perception import blazepose as B
from posekiosk.perception.imaging import Frame
from tests.perception.fake_ov import FakeCore, nv12_frame, patch_graph_builders

MODELS = pathlib.Path("models-not-needed")


def _bp(core: FakeCore, detector: str = "NPU", landmarks: str = "NPU", **kw) -> B.BlazePose:
    return B.BlazePose(B.BlazePoseConfig(model_dir=MODELS, detector_device=detector, landmark_device=landmarks, **kw),
                       core=core)


@pytest.mark.parametrize("detector, landmarks", [("NPU", "NPU"), ("NPU", "GPU"), ("GPU", "NPU"), ("CPU", "NPU")])
def test_prepare_for_never_compiles_a_fused_graph_for_the_npu(monkeypatch, detector, landmarks):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    bp = _bp(core, detector, landmarks)
    bp.prepare_for(640, 360)
    assert all(name.startswith("plain_") for name in core.npu_compiles()), core.compiles
    assert not core.npu.lost and core.npu.calls_after_loss == 0
    fused = [(name, dev) for name, dev, _ in core.compiles if name.startswith("fused_")]
    assert fused and all(dev in ("GPU", "CPU") for _, dev in fused), fused


def test_a_fused_graph_is_refused_for_the_npu_by_name(monkeypatch):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    bp = _bp(core, "GPU", "GPU")
    model = B.build_fused_landmarks(core, MODELS / "blazepose_full_landmarks.xml", 360, 640)
    for name in ("NPU", "NPU.0", "npu"):
        with pytest.raises(ValueError, match="NV12"):
            bp._fused_checked(model, name, 640, 360, B.LANDMARK_SIZE, 1, "landmarks")
    with pytest.raises(ValueError, match="NV12"):
        bp._compile(B.build_crop_landmarks(360, 640), "NPU", use_cache=False, plain=False)
    assert not core.npu_compiles() or all(n.startswith("plain_") for n in core.npu_compiles())


# ------------------------------------------------------------------------------------------------ the split path
W, H = 640, 360


@pytest.fixture()
def npu(monkeypatch):
    """A BlazePose with both stages on the (fake) NPU, prepared for 640x360 NV12 frames."""
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    bp = _bp(core)
    assert bp.prepare_for(W, H)
    return core, bp


def _rois(bp: B.BlazePose, frame) -> list[B.Roi]:
    dets = bp.detect(frame)
    assert dets, "the fake detector always finds one person"
    return [bp.roi_from_detection(dets[0]), B.Roi(W * 0.3, H * 0.5, 200.0, 0.3)]


def _same(a: list[B.PoseLandmarks], b: list[B.PoseLandmarks]) -> bool:
    return len(a) == len(b) and all(np.allclose(x.xy, y.xy, atol=1e-3) and np.allclose(x.world, y.world, atol=1e-5)
                                    for x, y in zip(a, b))


def test_both_networks_run_on_the_npu_with_gpu_f32_crops_and_a_fused_standby(npu):
    core, bp = npu
    assert bp.stage_devices() == {"detector": "NPU", "pose": "NPU", "crop": "GPU", "standby": "GPU (fused)",
                                  "degraded": []}
    crops = [(dev, cfg) for name, dev, cfg in core.compiles if name == "crop_none"]
    assert {dev for dev, _ in crops} == {"GPU"}
    assert all(cfg.get("INFERENCE_PRECISION_HINT") == "f32" and cfg.get("PERFORMANCE_HINT") == "LATENCY"
               for _, cfg in crops)
    assert all(cfg.get("PERFORMANCE_HINT") == "LATENCY" for name, dev, cfg in core.compiles if dev == "NPU")
    assert sorted(core.npu_compiles()) == ["plain_detector", "plain_landmarks"]
    report = bp.describe()
    assert report["split"]["640x360"]["pose"]["parity"]["ok"] and report["split"]["640x360"]["detector"]["parity"]["ok"]
    assert report["npu"]["state"] == "active" and report["npu"]["lost"] is None
    frame = nv12_frame(W, H)
    before = core.npu.inferences
    rois = _rois(bp, frame)
    res = bp.landmarks(frame, rois)
    assert core.npu.inferences >= before + 3 + 2  # three detector tiles and two regions on the NPU
    # the NPU path gives what the standby gives (the fake is exact on every device)
    assert _same(res, bp._landmarks_fused(bp._fused_lm[(W, H)], frame, rois))
    assert bp.timing["landmarks"] and bp.timing["detect"]


def test_crops_on_the_cpu_when_configured(monkeypatch):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    bp = _bp(core, npu_crop_device="CPU")
    bp.prepare_for(W, H)
    assert bp.stage_devices()["crop"] == "CPU"
    assert {dev for name, dev, _ in core.compiles if name == "crop_none"} == {"CPU"}


def test_crops_fall_back_to_the_cpu_without_a_gpu(monkeypatch):
    patch_graph_builders(monkeypatch)
    core = FakeCore(devices=("CPU", "NPU"))
    bp = _bp(core)
    bp.prepare_for(W, H)
    d = bp.stage_devices()
    assert d["pose"] == "NPU" and d["crop"] == "CPU" and d["standby"] == "CPU (plain)"
    assert not any(name.startswith("fused_") for name, _, _ in core.compiles)


@pytest.mark.parametrize("mode", ["raise", "timeout"])
@pytest.mark.parametrize("stage", ["landmarks", "detect"])
def test_an_npu_fault_mid_run_is_served_by_the_standby_in_the_same_call(npu, mode, stage):
    core, bp = npu
    frame = nv12_frame(W, H)
    rois = _rois(bp, frame)
    standby_lm = bp._landmarks_fused(bp._fused_lm[(W, H)], frame, rois)
    standby_det = bp._decode_tiles(bp._detect_raw_fused(bp._fused_det[(W, H)], frame, B.detection_tiles(W, H)))
    bp.landmarks(frame, rois)  # a normal frame on the NPU
    core.npu.fail_after(2, mode)  # the second NPU wait of the next call fails
    if stage == "landmarks":
        got = bp.landmarks(frame, rois)
        assert _same(got, standby_lm)
    else:
        got = bp.detect(frame)
        assert len(got) == len(standby_det) and np.allclose(got[0].box, standby_det[0].box, atol=1e-3)
    assert core.npu.lost and bp.npu_lost is not None
    assert bp.npu_lost["timeout"] is (mode == "timeout")
    assert any(r.startswith("npu_lost: ") for r in bp.degraded)
    assert bp.stage_devices()["pose"] == "GPU (fused)" and bp.stage_devices()["detector"] == "GPU (fused)"
    assert "crop" not in bp.stage_devices()
    calls = [r.calls for r in core.npu_requests()]
    for _ in range(3):  # later frames: both stages on the standby, no NPU object is touched again
        rois = [r.next_roi for r in bp.landmarks(frame, rois)]
        bp.detect(frame)
    assert core.npu.calls_after_loss == 0
    assert [r.calls for r in core.npu_requests()] == calls
    status = bp.npu_status()
    assert status["state"] == "lost" and status["graveyard"] > 0
    assert status["timeouts"] == (1 if mode == "timeout" else 0)
    # a new frame size after the loss gets no NPU path either
    bp.prepare_for(320, 180)
    assert bp.stage_devices()["pose"] == "GPU (fused)" and core.npu.calls_after_loss == 0


def test_the_graveyard_is_released_after_an_exception_but_never_after_a_timeout(npu):
    core, bp = npu
    frame = nv12_frame(W, H)
    core.npu.fail_after(1, "timeout")
    bp.landmarks(frame, [B.Roi(W * 0.5, H * 0.5, 200.0, 0.0)])
    assert bp.release_graveyard() is None and bp.npu_status()["graveyard"] > 0  # a request may still be running

    core2 = FakeCore()
    bp2 = _bp(core2)
    bp2.prepare_for(W, H)
    core2.npu.fail_after(1, "raise")
    bp2.detect(frame)
    seconds = bp2.release_graveyard()
    assert seconds is not None and bp2.npu_status()["graveyard"] == 0
    assert core2.npu.calls_after_loss == 0


def test_still_images_after_a_loss_use_a_plain_network_compiled_off_the_npu(npu):
    core, bp = npu
    frame = nv12_frame(W, H)
    core.npu.fail_after(1, "raise")
    bp.detect(frame)
    assert bp.npu_lost is not None
    rgb = Frame("rgb", np.full((H, W, 3), 120, np.uint8), W, H)
    found = bp.detect(rgb)
    res = bp.landmarks(rgb, [B.Roi(W * 0.5, H * 0.5, 200.0, 0.0)])
    assert found and res and core.npu.calls_after_loss == 0
    assert bp.detector.device == "GPU" and bp.landmarker.device == "GPU"
    assert sum(1 for name, dev, _ in core.compiles if name == "plain_detector" and dev == "GPU") >= 1


def test_still_images_use_the_plain_npu_network_with_the_guard(npu):
    core, bp = npu
    rgb = Frame("rgb", np.full((H, W, 3), 120, np.uint8), W, H)
    before = core.npu.inferences
    assert bp.detect(rgb) and core.npu.inferences > before
    core.npu.fail_after(1, "raise")
    assert bp.landmarks(rgb, [B.Roi(W * 0.5, H * 0.5, 200.0, 0.0)])  # redone on a GPU copy of the network
    assert bp.npu_lost is not None and core.npu.calls_after_loss == 0


def test_an_npu_failure_at_start_up_keeps_both_stages_off_the_npu(monkeypatch):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    core.npu.fail_after(1, "raise")  # the detector's self-test inference on the NPU
    bp = _bp(core)
    assert bp.detector.device == "GPU" and bp.landmarker.device == "GPU"
    assert core.npu_compiles() == ["plain_detector"]  # nothing else was compiled for the lost NPU
    assert bp.npu_lost is not None and bp.npu_lost["where"] == "start-up"
    bp.prepare_for(W, H)
    assert bp.stage_devices()["pose"] == "GPU (fused)" and core.npu.calls_after_loss == 0


def _damage(blob: pathlib.Path, content: str) -> None:
    os.chmod(blob, stat.S_IREAD | stat.S_IWRITE)  # (cache blobs are read-only)
    blob.write_bytes(content.encode())


@pytest.mark.parametrize("damage", ["landmarks", "wrong"])  # the other network's blob / wrong outputs
def test_a_bad_npu_cache_entry_is_no_npu_loss_and_is_replaced_at_once(monkeypatch, tmp_path, damage):
    """A cache entry that loads the other network (a host-side error in the self-test) or gives wrong outputs is a
    failed attempt, not an NPU loss: the entry is deleted, the next attempt compiles afresh on the NPU and caches a good
    entry again, and the next start loads that one."""
    patch_graph_builders(monkeypatch)
    folder = tmp_path / "NPU_blazepose_detector"
    blob = folder / "detector_NPU.blob"
    (tmp_path / "1234.blob").write_bytes(b"a blob of the earlier, flat cache layout")
    os.chmod(tmp_path / "1234.blob", stat.S_IREAD)
    bp = _bp(FakeCore(), cache_dir=tmp_path)
    assert not (tmp_path / "1234.blob").exists()
    assert bp.detector.selftest["attempts"][0]["loaded_from_cache"] is False and blob.exists()
    _damage(blob, damage)

    bp = _bp(FakeCore(), cache_dir=tmp_path)
    first, second = bp.detector.selftest["attempts"][:2]
    assert first["cache"] and first.get("loaded_from_cache") is not False and (first.get("error") or not first["ok"])
    assert second["cache"] and second["ok"] and second["loaded_from_cache"] is False and second["device"] == "NPU"
    assert bp.npu_lost is None and bp.guard.fault is None and bp.degraded == []
    assert bp.detector.device == "NPU" and bp.landmarker.device == "NPU"
    assert not (folder / "evict").exists() and blob.read_bytes() == b"detector"  # replaced in the same start
    bp.prepare_for(W, H)
    assert bp.stage_devices()["detector"] == "NPU" and bp.stage_devices()["pose"] == "NPU"

    bp = _bp(FakeCore(), cache_dir=tmp_path)
    attempts = bp.detector.selftest["attempts"]
    assert len(attempts) == 1 and attempts[0]["ok"] and attempts[0]["loaded_from_cache"] is True, attempts


def test_a_bad_cache_entry_that_cannot_be_deleted_yet_is_deleted_at_the_next_start(monkeypatch, tmp_path):
    patch_graph_builders(monkeypatch)
    folder = tmp_path / "NPU_blazepose_detector"
    blob = folder / "detector_NPU.blob"
    _bp(FakeCore(), cache_dir=tmp_path)
    _damage(blob, "wrong")
    with open(blob, "rb"):  # another process has it open: Windows refuses to delete it
        core = FakeCore()
        bp = _bp(core, cache_dir=tmp_path)
        assert bp.detector.device == "NPU" and bp.npu_lost is None
        assert (folder / "evict").exists() and blob.read_bytes() == b"wrong"
        npu_detector = [cfg for name, dev, cfg in core.compiles if name == "plain_detector" and dev == "NPU"]
        assert "CACHE_DIR" in npu_detector[0] and "CACHE_DIR" not in npu_detector[1]  # no use of the marked entry
    bp = _bp(FakeCore(), cache_dir=tmp_path)
    attempt = bp.detector.selftest["attempts"][0]
    assert attempt["ok"] and attempt["loaded_from_cache"] is False and len(bp.detector.selftest["attempts"]) == 1
    assert not (folder / "evict").exists() and blob.read_bytes() == b"detector"


def test_an_npu_compile_error_is_a_failed_attempt_unless_the_device_is_lost(monkeypatch, tmp_path):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    core.compile_errors = ["Failed to import the blob: unexpected header"]
    bp = _bp(core, cache_dir=tmp_path)
    assert bp.npu_lost is None and bp.detector.device == "NPU" and bp.landmarker.device == "NPU"
    assert "unexpected header" in bp.detector.selftest["attempts"][0]["error"]
    core = FakeCore()
    core.compile_errors = ["Exception from src\\plugins\\intel_npu: ZE_RESULT_ERROR_DEVICE_LOST"]
    bp = _bp(core, cache_dir=tmp_path / "2")
    assert bp.npu_lost is not None and bp.npu_lost["where"] == "start-up" and "DEVICE_LOST" in bp.npu_lost["reason"]
    assert bp.detector.device == "GPU" and bp.landmarker.device == "GPU"


def test_the_gpu_is_never_compiled_with_a_cache(monkeypatch, tmp_path):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    bp = _bp(core, "GPU", "NPU", cache_dir=tmp_path)
    bp.prepare_for(W, H)
    assert all("CACHE_DIR" not in cfg for _, dev, cfg in core.compiles if dev == "GPU")
    assert any("CACHE_DIR" in cfg for _, dev, cfg in core.compiles if dev == "NPU")


def test_a_parity_failure_keeps_that_stage_on_the_standby(monkeypatch):
    patch_graph_builders(monkeypatch)
    core = FakeCore()
    core.npu_xy_bias = 4.0  # passes the raw self-test at compile time, but moves landmarks by 1.6 % of the region
    bp = _bp(core)
    assert bp.landmarker.device == "NPU"  # the compile-time self-test (relative error of raw outputs) passed
    bp.prepare_for(W, H)
    d = bp.stage_devices()
    assert d["detector"] == "NPU" and d["pose"] == "GPU (fused)"
    assert "npu_selftest_failed: pose" in d["degraded"]
    assert bp.npu_lost is None  # the NPU itself is healthy
    frame = nv12_frame(W, H)
    rgb = Frame("rgb", np.full((H, W, 3), 120, np.uint8), W, H)
    bp.landmarks(rgb, [B.Roi(W * 0.5, H * 0.5, 200.0, 0.0)])
    assert bp.landmarker.device == "GPU"  # stills too: this stage stays off the NPU
    bp.landmarks(frame, [B.Roi(W * 0.5, H * 0.5, 200.0, 0.0)])
    assert core.npu.calls_after_loss == 0


def test_the_guard_refuses_everything_after_the_first_fault():
    g = B.NpuGuard(watchdog_ms=123.4)
    assert g.watchdog_ms == 123

    class Req:
        def __init__(self, done=True, exc=None):
            self.done, self.exc, self.calls = done, exc, 0

        def wait_for(self, ms):
            self.calls += 1
            assert isinstance(ms, int)
            if self.exc:
                raise self.exc
            return self.done

    ok = Req()
    g.wait(ok)
    assert g.inferences == 1 and len(g.wait_ms) == 1
    with pytest.raises(B.NpuFault, match="watchdog"):
        g.wait(Req(done=False))
    assert g.timeouts == 1 and "watchdog" in g.fault
    with pytest.raises(B.NpuFault, match="refused"):
        g.wait(ok)
    with pytest.raises(B.NpuFault, match="refused"):
        g.call("start_async", lambda: None)
    assert ok.calls == 1
    g2 = B.NpuGuard()
    with pytest.raises(B.NpuFault, match="DEVICE_LOST"):
        g2.wait(Req(exc=RuntimeError("line 1\nZE_RESULT_ERROR_DEVICE_LOST")))
    assert "DEVICE_LOST" in g2.fault


def test_a_transient_stall_gets_one_more_watchdog_window_and_keeps_the_npu(npu):
    """2026-11-15 stability run: one NPU request over the 500 ms watchdog after 110 minutes of clean NPU operation
    (a full re-render of every text) cost the NPU for the day. A late answer within a second window is survived."""
    core, bp = npu
    frame = nv12_frame(W, H)
    rois = _rois(bp, frame)
    before = core.npu.inferences
    core.npu.fail_after(1, "stall")  # the next NPU wait answers only in its second window
    got = bp.landmarks(frame, rois)
    assert len(got) == 2 and bp.npu_lost is None and bp.guard.fault is None and not core.npu.lost
    assert bp.guard.late == 1 and bp.guard.timeouts == 0 and core.npu.inferences > before
    status = bp.npu_status()
    assert status["state"] == "active" and status["late"] == 1 and status["timeouts"] == 0
    assert bp.stage_devices()["pose"] == "NPU" and bp.stage_devices()["detector"] == "NPU"
    bp.detect(frame)
    assert core.npu.calls_after_loss == 0


def test_the_watchdog_windows_and_the_in_flight_flag():
    class Flag:
        def __init__(self):
            self.log = []

        def enter(self, what):
            self.log.append(("enter", what))

        def leave(self):
            self.log.append(("leave",))

    class Req:
        def __init__(self, answers):
            self.answers, self.calls = list(answers), 0

        def wait_for(self, ms):
            self.calls += 1
            return self.answers.pop(0)

    flag = Flag()
    g = B.NpuGuard(watchdog_ms=50, inflight=flag)  # retries=1 by default
    late = Req([False, True])
    g.wait(late)
    assert late.calls == 2 and g.late == 1 and g.timeouts == 0 and g.fault is None and g.inferences == 1
    assert flag.log == [("enter", "wait"), ("leave",)]
    flag.log.clear()
    with pytest.raises(B.NpuFault, match="no answer within 100 ms"):
        g.wait(Req([False, False]))
    assert g.timeouts == 1 and "(watchdog)" in g.fault
    assert flag.log == [("enter", "wait"), ("leave",)]  # left even though the call raised

    g0 = B.NpuGuard(watchdog_ms=50, retries=0, inflight=flag)
    never = Req([False, True])
    with pytest.raises(B.NpuFault, match="watchdog"):
        g0.wait(never)
    assert never.calls == 1  # no second window without retries

    flag.log.clear()
    g2 = B.NpuGuard(inflight=flag)
    with pytest.raises(B.NpuFault, match="DEVICE_LOST"):
        g2.call("get_output_tensor", lambda: (_ for _ in ()).throw(RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")))
    assert flag.log == [("enter", "get_output_tensor"), ("leave",)]
    with g2.in_flight("compile"):
        assert flag.log[-1] == ("enter", "compile")
    assert flag.log[-1] == ("leave",)
    with pytest.raises(B.NpuFault, match="refused"):
        g2.call("start_async", lambda: None)
    assert flag.log[-1] == ("leave",)  # a refused call never entered the NPU


def test_every_npu_call_of_a_blazepose_is_flagged_in_flight(monkeypatch):
    """Every call into the NPU plugin sets the flag, and it stays set while a started NPU request is outstanding -
    also while the GPU cuts the next crop of the batch (review of the stability fixes: an asynchronous driver abort in
    that gap was not counted). It is clear again after every frame."""
    from tests.perception import fake_ov

    patch_graph_builders(monkeypatch)
    entered: list[str] = []
    state = {"flag": 0}
    gpu_infers_while_pending: list[int] = []

    class Flag:
        def enter(self, what):
            entered.append(what)
            state["flag"] = 1

        def leave(self):
            state["flag"] = 0

    core = FakeCore()
    bp = _bp(core, npu_inflight=Flag())
    bp.prepare_for(W, H)
    real_infer = fake_ov.FakeRequest.infer

    def infer(req, feed=None):
        if not req.npu and bp.guard.outstanding:
            gpu_infers_while_pending.append(state["flag"])
        return real_infer(req, feed)

    monkeypatch.setattr(fake_ov.FakeRequest, "infer", infer)
    frame = nv12_frame(W, H)
    rois = _rois(bp, frame) * 2  # more regions than requests: several batches
    bp.landmarks(frame, rois)
    assert {"compile", "create_infer_request", "start_async", "wait", "get_output_tensor"} <= set(entered)
    assert gpu_infers_while_pending and set(gpu_infers_while_pending) == {1}
    assert state["flag"] == 0 and bp.guard.outstanding == 0  # clear between frames


def test_outstanding_requests_keep_the_flag_until_answered_abandoned_or_lost():
    class Flag:
        state = 0

        def enter(self, what):
            self.state = 1

        def leave(self):
            self.state = 0

    class Req:
        def start_async(self, *args):
            pass

        def wait_for(self, ms):
            return True

    flag = Flag()
    g = B.NpuGuard(watchdog_ms=50, inflight=flag)
    a, b = Req(), Req()
    g.start(a)
    g.start(b)
    assert flag.state == 1 and g.outstanding == 2
    g.call("get_output_tensor", lambda: None)
    assert flag.state == 1  # a returning call does not clear it while requests are outstanding
    g.wait(a)
    assert flag.state == 1 and g.outstanding == 1
    g.wait(b)
    assert flag.state == 0 and g.outstanding == 0
    g.start(a)
    g.settle()  # abandoned by an exception between start and wait
    assert flag.state == 0 and g.outstanding == 0
    g.start(a)
    with pytest.raises(B.NpuFault):
        g.call("set_input_tensor", lambda: (_ for _ in ()).throw(RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")))
    assert flag.state == 0 and g.outstanding == 0  # the device is given up: nothing is waited for any more
    with pytest.raises(B.NpuFault, match="refused"):
        g.start(b)
    assert flag.state == 0 and g.outstanding == 0  # a refused start never counts
