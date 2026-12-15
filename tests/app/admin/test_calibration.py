"""Calibration wizard state machine, diagnostics in plain words, and the floor grid projected through the camera."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.app.admin.calibration import (CalibrationWizard, camera_config_values, camera_summary, diagnose,
                                         floor_grid, floor_point_of_pixel, marker_distances, parse_number)
from posekiosk.core.camera import CameraModel

CAM = CameraModel.from_fov(960, 540, hfov_deg=75, height_m=1.9, pitch_deg=20)


def good_diag(**over):
    d = {"success": True, "identifiable": True, "rms_px": 1.1, "noise_scale": 1.0, "condition_number": 40.0,
         "depth_ratio": 2.0, "person_depth_ratio": 2.0, "sigma_hfov_deg": 0.8, "sigma_pitch_deg": 0.4,
         "n_inliers": 14, "n_used": 15, "pitch_deg": 19.5, "scale_assumed": False}
    d.update(over)
    return d


# --------------------------------------------------------------------------------------------- the state machine
def test_start_collect_apply_result():
    w = CalibrationWizard()
    assert w.stage == "idle" and w.guidance() == ""
    assert w.start(now=0.0) == ("calibrate_camera", {"action": "start"})
    assert w.stage == "starting" and w.start(0.0) is None  # no double start
    w.on_reply("start", True, {})
    assert w.stage == "collecting" and w.step == 0 and w.guidance() == "admin.calib.guide.near"
    # progress from the engine moves the guidance on: near (3 samples) -> far (depth spread) -> sides
    assert w.on_event("calibration_progress", {"samples": 2, "needed": 6, "size_ratio": 1.0}, 1.0)
    assert w.step == 0
    w.on_event("calibration_progress", {"samples": 4, "needed": 6, "size_ratio": 1.05}, 2.0)
    assert w.step == 1 and w.guidance() == "admin.calib.guide.far"
    w.on_event("calibration_progress", {"samples": 7, "needed": 6, "size_ratio": 1.4, "target_ratio": 1.3,
                                        "lateral_span": 0.2, "ready": True}, 3.0)
    assert w.step == 2 and w.progress.ready and w.guidance() == "admin.calib.guide.ready"
    d = w.to_dict()
    assert d["progress"]["samples"] == 7 and d["progress"]["depthFraction"] == 1.0
    assert 0.39 < d["progress"]["sideFraction"] < 0.41 and d["progressSupported"]
    # known values are checked before anything is sent
    assert w.apply("9", "", "") == "admin.calib.err.height_m"
    assert w.apply("", "abc", "") == "admin.calib.err.hfov_deg"
    assert w.apply("", "", "0.5") == "admin.calib.err.stature_m"
    assert w.stage == "collecting"
    cmd = w.apply("1,95", "", "1.72")
    assert cmd == ("calibrate_camera", {"action": "apply", "known_height_m": 1.95, "known_stature_m": 1.72})
    assert w.stage == "applying"
    w.on_reply("apply", True, {"camera": CAM.to_dict(), "diagnostics": good_diag()})
    assert w.stage == "result" and w.result["verdict"] == "good"
    assert w.result["summary"]["hfovDeg"] == pytest.approx(75.0, abs=0.05)
    assert any(n["key"] == "admin.calib.note.all_good" for n in w.result["notes"])
    w.again()
    assert w.stage == "idle"


def test_result_can_arrive_as_an_event_and_failures_are_reported():
    w = CalibrationWizard()
    w.start(0.0)
    w.on_reply("start", True, {})
    w.apply()
    w.on_reply("apply", True, {})  # the engine answers at once and sends the result later
    assert w.stage == "applying"
    assert w.on_event("calibration_done", {"camera": CAM.to_dict(), "diagnostics": good_diag(rms_px=6.0)})
    assert w.stage == "result" and w.result["verdict"] == "usable"
    w.start(0.0)
    w.on_reply("start", False, {"error": "no camera frames yet"})
    assert w.stage == "failed" and w.error == "admin.calib.err.start" and "no camera" in w.error_detail
    w.start(0.0)
    w.on_reply("start", True, {})
    w.apply()
    w.on_reply("apply", False, {"error": "calibration was not started"})
    assert w.stage == "failed" and w.error == "admin.calib.err.apply"


def test_an_estimate_the_engine_did_not_apply_is_a_failure():
    """calibrate_camera apply with too few samples: the engine keeps its camera and answers applied: false (its
    camera is the prior one); the result page says so in plain words, whatever the numbers look like."""
    w = CalibrationWizard()
    w.start(0.0)
    w.on_reply("start", True, {})
    w.apply()
    few = {"success": False, "message": "too few usable samples", "n_samples": 1, "n_used": 1, "n_inliers": 0}
    w.on_reply("apply", True, {"camera": CAM.to_dict(), "diagnostics": few, "applied": False})
    assert w.stage == "result" and w.result["verdict"] == "failed" and w.result["applied"] is False
    assert [n["key"] for n in w.result["notes"]] == ["admin.calib.note.few_samples"]
    assert w.result["notes"][0]["args"] == {"n": 1}
    w.start(0.0)
    w.on_reply("start", True, {})
    w.apply()
    w.on_reply("apply", True, {"camera": CAM.to_dict(), "diagnostics": good_diag(), "applied": False})
    assert w.result["verdict"] == "failed" and not w.result["applied"]
    w.start(0.0)
    w.on_reply("start", True, {})
    w.apply()
    w.on_reply("apply", True, {"camera": CAM.to_dict(), "diagnostics": good_diag()})  # an engine without the field
    assert w.result["verdict"] == "good" and w.result["applied"] is True


def test_engine_without_progress_events_is_noticed_and_steps_by_hand():
    w = CalibrationWizard()
    w.start(now=100.0)
    w.on_reply("start", True, {})
    assert not w.tick(102.0)
    assert w.tick(105.0) and w.progress_supported is False and not w.to_dict()["progressSupported"]
    assert w.next_step() and w.step == 1 and w.next_step() and w.step == 2 and not w.next_step()
    assert w.previous_step() and w.step == 1
    assert isinstance(w.apply(), tuple)  # apply is always possible


def test_cancel_and_reset():
    w = CalibrationWizard()
    assert w.cancel() is None  # nothing running
    w.start(0.0)
    assert w.cancel() == ("calibrate_camera", {"action": "cancel"}) and w.stage == "idle"
    assert w.reset() == ("calibrate_camera", {"action": "reset"})
    assert w.apply() == "admin.calib.err.not_collecting"
    w.on_reply("reset", False, {"error": "x"})
    assert w.stage == "failed" and w.error == "admin.calib.err.reset"


# --------------------------------------------------------------------------------------------------- diagnostics
@pytest.mark.parametrize("over, verdict, code", [
    ({}, "good", "all_good"),
    ({"depth_ratio": 1.05, "identifiable": False}, "poor", "one_depth"),
    ({"person_depth_ratio": 1.1}, "usable", "one_depth_person"),
    ({"sigma_hfov_deg": 12.0, "pitch_deg": 1.0, "identifiable": False}, "poor", "level_camera"),
    ({"sigma_hfov_deg": 12.0, "identifiable": False}, "poor", "fov_unknown"),
    ({"sigma_pitch_deg": 7.0, "identifiable": False}, "poor", "pitch_unknown"),
    ({"condition_number": 5e3}, "usable", "ill_conditioned"),
    ({"noise_scale": 4.0}, "usable", "poor_fit"),
    ({"scale_assumed": True}, "usable", "scale_assumed"),
    ({"n_inliers": 2}, "poor", "few_samples"),
    ({"identifiable": False}, "poor", "not_identifiable"),
    ({"success": False}, "failed", "not_converged"),
])
def test_diagnostics_in_plain_words(over, verdict, code):
    got, notes = diagnose(good_diag(**over))
    assert got == verdict
    keys = [n["key"] for n in notes]
    assert f"admin.calib.note.{code}" in keys, keys
    for n in notes:
        assert n["level"] in ("ok", "warn", "bad") and isinstance(n["args"], dict)


def test_diagnostics_from_the_real_estimator_are_understood():
    """Run posekiosk.geometry.calibration on synthetic standing people and interpret its real diagnostics."""
    from posekiosk.geometry.calibration import CalibrationSample, estimate_camera
    from posekiosk.core.skeleton_def import LANDMARK_INDEX
    from posekiosk.core.types import Pose
    from posekiosk.geometry.calibration import CALIB_LANDMARKS
    from posekiosk.kinematics.fk import pose_landmarks

    rest, _ = pose_landmarks(Pose.rest().quat)
    idx = [LANDMARK_INDEX[n] for n in CALIB_LANDMARKS]
    samples = []
    for i, (x, z) in enumerate([(0.0, -1.7), (0.3, -2.2), (-0.4, -2.8), (0.2, -3.3), (-0.2, -1.9), (0.5, -2.6)]):
        world = rest[idx] * 1.7 + np.array([x, 0.0, z], dtype=np.float32)
        uv, _ = CAM.project(world)
        points = {name: (float(u), float(v)) for name, (u, v) in zip(CALIB_LANDMARKS, uv, strict=True)}
        samples.append(CalibrationSample.from_points(points, sigma_px=1.0, person_id=0, t_s=float(i)))
    cam, diag = estimate_camera(samples, (960, 540), known_stature_m=1.7)
    from posekiosk.app.admin.simext import _diagnostics, _jsonable  # the reply the simulated engine would send

    verdict, notes = diagnose(_jsonable(_diagnostics(diag)))
    assert verdict in ("good", "usable")
    assert abs(math.degrees(cam.hfov) - 75.0) < 3.0 and abs(cam.height_m - 1.9) < 0.1


# ---------------------------------------------------------------------------------------------------- the grid
def test_floor_grid_lies_on_the_floor():
    grid = floor_grid(CAM, zone=(-1.0, 1.0, 1.5, 3.5))
    assert grid["width"] == 960 and grid["height"] == 540
    assert grid["major"] and grid["minor"] and grid["zone"]
    # every projected point looks back at the floor (y = 0) in front of the kiosk
    pts = np.array([p for run in grid["major"] + grid["minor"] for p in run], dtype=np.float32)
    back, ok = CAM.floor_point(pts, 0.0)
    assert ok.all() and np.allclose(back[:, 1], 0.0, atol=1e-3) and (back[:, 2] < 0).all()
    # metre labels name the distance of the line they sit on
    for label in grid["labels"]:
        x, d = floor_point_of_pixel(CAM, label["u"], label["v"])
        assert d == pytest.approx(label["metres"], abs=0.02)
    # the zone outline runs along its edges
    outline = np.array([p for run in grid["zone"] for p in run], dtype=np.float32)
    zback, zok = CAM.floor_point(outline, 0.0)
    on_edge = (np.isclose(zback[:, 0], -1.0, atol=0.02) | np.isclose(zback[:, 0], 1.0, atol=0.02)
               | np.isclose(-zback[:, 2], 1.5, atol=0.02) | np.isclose(-zback[:, 2], 3.5, atol=0.02))
    assert zok.all() and on_edge.all()
    assert grid["horizon_v"] is not None and grid["horizon_v"] < 270  # looking down: horizon above the centre


def test_floor_grid_cuts_lines_that_leave_the_view():
    level = CameraModel.from_fov(960, 540, hfov_deg=75, height_m=1.0, pitch_deg=-10)  # looking up a little
    grid = floor_grid(level, d_range=(0.2, 6.0))
    for run in grid["major"] + grid["minor"]:
        assert len(run) >= 2
        for u, v in run:
            assert -0.31 * 960 <= u <= 1.31 * 960 and -0.31 * 540 <= v <= 1.31 * 540
    assert floor_grid(None) ["major"] == [] and floor_grid({"width": "x"})["minor"] == []


def test_camera_summary_and_config_values():
    s = camera_summary(dict(CAM.to_dict(), calibrated=True))
    assert s["hfovDeg"] == pytest.approx(75.0, abs=0.05) and s["pitchDeg"] == pytest.approx(20.0)
    assert s["heightM"] == pytest.approx(1.9) and s["calibrated"]
    values = camera_config_values(CAM.to_dict())
    from posekiosk.core.config import Config

    Config().update({k: v for k, v in values.items()}, persist=False)  # every value fits the schema
    assert values["geometry.calibrated"] is True and camera_summary({}) == {}


@pytest.mark.parametrize("pitch", [8.0, 20.0, 32.0])
def test_markers_keep_the_feet_in_view_and_the_sizes_apart(pitch):
    cam = CameraModel.from_fov(960, 540, hfov_deg=75, height_m=1.9, pitch_deg=pitch)
    near, far = marker_distances(cam)
    assert 1.6 <= near < far <= 6.0
    assert far / near >= 1.3  # the same person appears at clearly different sizes
    # a visitor's feet on the near marker are in the picture, above the bottom edge
    v_feet = float(cam.project(np.array([[0.0, 0.0, -near]], dtype=np.float32))[0][0][1])
    assert v_feet < 540
    assert marker_distances(None) == (1.6, 3.4)


@pytest.mark.parametrize("raw, value", [("1,95", 1.95), (" 2.1 ", 2.1), ("", None), (None, None), ("abc", None),
                                        (3, 3.0), (True, None), ("nan", None)])
def test_parse_number(raw, value):
    assert parse_number(raw) == value
