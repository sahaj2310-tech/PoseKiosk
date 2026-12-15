"""Pieces of the studio's pose import without models: the quality and the plain-word warnings of a fitted pose
(posekiosk.engine.posefit), the checks of a photo, and the calibration progress figures
(CalibrationAccumulator.progress)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from posekiosk.core.skeleton_def import LANDMARK_INDEX as L
from posekiosk.core.skeleton_def import NUM_BASE_LANDMARKS
from posekiosk.core.types import BodyScale, Pose
from posekiosk.engine import posefit
from posekiosk.geometry.calibration import CalibrationAccumulator
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.perception.layouts import BLAZEPOSE_NAMES


def standing(turn_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Canonical body-frame landmarks of a person standing at rest (1.70 m), optionally turned about the view axis
    (a picture turned on its side), with full confidence."""
    lm, _ = pose_landmarks(Pose.rest().quat, BodyScale.default(1.70))
    pts = np.array(lm, dtype=np.float32)
    pts[NUM_BASE_LANDMARKS:] = np.nan  # the model gives no derived midpoints
    if turn_deg:
        a = math.radians(turn_deg)
        x, y = pts[:, 0].copy(), pts[:, 1].copy()
        pts[:, 0], pts[:, 1] = math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y
    w = np.zeros(len(pts), np.float32)
    w[:NUM_BASE_LANDMARKS] = 1.0
    return pts, w


def test_a_clean_standing_person_fits_with_full_quality_and_no_warnings():
    pts, w = standing()
    reply = posefit.fit_reply(pts, w)
    assert reply["residual"] < 0.01 and reply["quality"] > 0.98 and reply["warnings"] == []
    assert isinstance(reply["pose"], dict)
    json.dumps(reply, allow_nan=False)  # goes into a reply as it is


def test_quality_follows_the_studios_residual_scale():
    assert posefit.fit_factor(0.02) == 1.0 and posefit.fit_factor(0.035) == 1.0
    assert posefit.fit_factor(0.07) == pytest.approx(0.5)  # where the studio starts to call a capture "poor"
    assert posefit.fit_factor(0.14) == pytest.approx(0.125)
    values = [posefit.fit_factor(r) for r in np.linspace(0.0, 0.3, 61)]
    assert all(a >= b for a, b in zip(values, values[1:])) and posefit.fit_factor(math.nan) == 0.0


def test_a_turned_picture_or_a_lying_person_is_not_upright():
    for turn in (90.0, -90.0, 180.0):
        pts, w = standing(turn)
        assert posefit.is_upright(pts, w) is False
        _, warnings = posefit.assess(pts, w, 0.02)
        assert [x["code"] for x in warnings] == ["not_upright"]
    pts, w = standing(25.0)  # a lean, a camera tilt
    assert posefit.is_upright(pts, w) is True


def test_a_forward_fold_or_hidden_feet_are_not_called_lying():
    pts, w = standing()
    hip = 0.5 * (pts[L["l_hip"]] + pts[L["r_hip"]])
    upper = [L[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "head_top", "neck", "l_shoulder",
                            "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand")]
    rel = pts[upper] - hip  # fold the trunk forward by 100 degrees about the hip axis (+X)
    a = math.radians(100.0)
    y, z = rel[:, 1].copy(), rel[:, 2].copy()
    rel[:, 1], rel[:, 2] = math.cos(a) * y - math.sin(a) * z, math.sin(a) * y + math.cos(a) * z
    pts[upper] = hip + rel
    legs, trunk = posefit.tilts_deg(pts, w)
    assert legs < 5.0 and trunk > 90.0 and posefit.is_upright(pts, w) is True
    w[[L["l_ankle"], L["r_ankle"]]] = 0.1  # ankles hidden: the knees stand in for them
    assert posefit.is_upright(pts, w) is True
    w[[L["l_knee"], L["r_knee"]]] = 0.1  # no legs at all: the trunk alone cannot tell
    assert posefit.is_upright(pts, w) is None


def test_hidden_body_parts_lower_the_quality_and_are_named():
    pts, w = standing()
    w[[L["l_wrist"], L["r_wrist"], L["l_hand"], L["r_hand"]]] = 0.2  # hands behind the back
    quality, warnings = posefit.assess(pts, w, 0.03)
    assert quality < 0.9 and [x["code"] for x in warnings] == ["low_confidence"]


def test_parts_outside_the_picture_are_named_in_both_languages():
    xy = np.tile(np.array([[500.0, 400.0]], np.float32), (39, 1))
    for name in ("left_ankle", "right_ankle", "left_heel", "right_heel", "left_foot_index", "right_foot_index"):
        xy[BLAZEPOSE_NAMES.index(name)] = (500.0, 1130.0)  # below a 1080 px picture
    assert posefit.cut_off_parts(xy, 1920, 1080) == ["feet"]
    xy[BLAZEPOSE_NAMES.index("nose")] = (500.0, -40.0)
    assert posefit.cut_off_parts(xy, 1920, 1080) == ["head", "feet"]
    pts, w = standing()
    w[[L["l_ankle"], L["r_ankle"]]] = 0.05  # out of the picture: low confidence there is explained already
    _, warnings = posefit.assess(pts, w, 0.03, xy=xy, image_size=(1920, 1080), source="photo")
    assert [x["code"] for x in warnings] == ["cut_off"]
    assert "머리, 발" in warnings[0]["ko"] and "head, feet" in warnings[0]["en"] and "photo" in warnings[0]["en"]
    camera = posefit.warning("cut_off", "camera", parts=["feet"])
    assert "카메라 화면" in camera["ko"] and "camera picture" in camera["en"]


def test_every_warning_reads_in_both_languages():
    for code in posefit.WARNINGS:
        w = posefit.warning(code, "photo", n=2, parts=["arms"])
        assert w["code"] == code and w["ko"] and w["en"] and "{" not in w["ko"] + w["en"]


def test_photos_are_checked_before_the_models_see_them():
    ok = np.zeros((1080, 1920, 3), np.uint8)
    assert posefit.check_image(ok, 1920) is not None
    with pytest.raises(ValueError, match="1920"):
        posefit.check_image(np.zeros((1921, 100, 3), np.uint8), 1920)
    for bad in (None, np.zeros((64, 64), np.uint8), np.zeros((64, 64, 4), np.uint8), np.zeros((64, 64, 3), np.int16),
                np.zeros((8, 400, 3), np.uint8)):
        with pytest.raises(ValueError):
            posefit.check_image(bad, 1920)


# --------------------------------------------------------------------------------------------- calibration progress
def test_calibration_progress_reports_what_the_accumulator_holds():
    from tests.geometry.test_calibration import RIGS, look

    rig = RIGS["top_90"]
    camera = rig.camera()
    acc = CalibrationAccumulator((rig.width, rig.height), min_samples=6)
    first = acc.progress()
    assert first == {"samples": 0, "needed": 6, "persons": 0, "size_ratio": 1.0, "target_ratio": 1.3,
                     "lateral_span": 0.0, "depth_bins": 0, "ready": False}
    t = 0.0

    def stand(z: float, x: float = 0.3, pid: int = 0, looks: int = 4) -> None:
        nonlocal t
        for _ in range(looks):  # standing still: a sample after the second look, nothing new after that
            t += 0.25
            acc.offer(look(camera, 1.75 if pid == 0 else 1.62, x, z, t), person_id=pid)

    stand(-2.6)
    p = acc.progress()
    assert (p["samples"], p["persons"], p["size_ratio"], p["depth_bins"], p["ready"]) == (1, 1, 1.0, 1, False)
    stand(-2.6, x=-0.8, pid=1)  # a second visitor at the same distance: no depth spread
    p = acc.progress()
    assert (p["samples"], p["persons"], p["size_ratio"], p["ready"]) == (2, 2, 1.0, False)
    assert 0.0 < p["lateral_span"] < 1.0
    for z in (-3.4, -4.2, -5.0, -5.8):  # the first visitor walks back, stopping at each marker
        stand(z)
    p = acc.progress()
    assert p["samples"] == 6 and p["persons"] == 2 and p["size_ratio"] > p["target_ratio"] and p["depth_bins"] >= 5
    assert p["ready"] is True and p["ready"] == acc.ready()
    json.dumps(p, allow_nan=False)
    cov = acc.coverage()  # the cached geometry gives the same figures as preparing every sample again
    acc._geom.clear()
    again = acc.coverage()
    assert (cov.size_ratio, cov.lateral_span, cov.depth_bins) == pytest.approx(
        (again.size_ratio, again.lateral_span, again.depth_bins))
    acc.clear()
    assert acc.progress() == first
