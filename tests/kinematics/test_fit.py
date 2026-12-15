"""Pose fitting to 3D landmarks with known ground truth: exact recovery, noise, missing data, scale, limits."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_BASE_LANDMARKS, NUM_JOINTS, NUM_LANDMARKS
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics.anatomy import compose_pose, from_quat, to_quat
from posekiosk.kinematics.fit import fit_pose_to_landmarks
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.kinematics.limits import limit_arrays, limit_violations
from posekiosk.kinematics.poseops import pose_distance

ARM_LANDMARKS = ("l_elbow", "l_wrist", "l_hand")
FACE_LANDMARKS = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "head_top")


def random_pose(rng: np.random.Generator, shrink: float) -> Pose:
    """Anatomical angles uniform inside the (shrunk) limit boxes: always a pose inside the limits."""
    lo, hi = limit_arrays()
    return Pose(compose_pose(rng.uniform(lo * shrink, hi * shrink)))


def landmark_error(
    pose: Pose, truth_lm: np.ndarray, scale: BodyScale | None, align: np.ndarray | None = None
) -> np.ndarray:
    """Per-landmark distance after removing the translation (poses carry no position), estimated on ``align``."""
    lm, _ = pose_landmarks(pose.quat, scale)
    d = lm[:NUM_BASE_LANDMARKS] - truth_lm[:NUM_BASE_LANDMARKS]
    use = np.ones(NUM_BASE_LANDMARKS, dtype=bool) if align is None else align
    return np.linalg.norm(d - d[use].mean(axis=0), axis=-1)


def segment_angles(a_lm: np.ndarray, b_lm: np.ndarray, pairs) -> np.ndarray:
    out = []
    for p, c in pairs:
        u = a_lm[LANDMARK_INDEX[c]] - a_lm[LANDMARK_INDEX[p]]
        v = b_lm[LANDMARK_INDEX[c]] - b_lm[LANDMARK_INDEX[p]]
        out.append(math.degrees(math.atan2(np.linalg.norm(np.cross(u, v)), float(u @ v))))
    return np.array(out)


LIMB_SEGMENTS = (
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
)


def test_random_inlimit_poses_are_reproduced_within_a_centimetre():
    rng = np.random.default_rng(0)
    for _ in range(10):
        truth = random_pose(rng, 0.75)
        lm, _ = pose_landmarks(truth.quat)
        offset = rng.normal(size=3) * 0.5  # any translation of the input
        pose, residual = fit_pose_to_landmarks(lm + offset, None, BodyScale.default(1.0), None)
        err = landmark_error(pose, lm, None)
        assert err.max() < 0.01, err.max()
        assert residual < 0.003
        assert not limit_violations(pose)


def test_personal_proportions_are_reproduced():
    rng = np.random.default_rng(1)
    scale = BodyScale.default(1.62)
    scale.joint_scale = (scale.joint_scale * rng.uniform(0.92, 1.08, NUM_JOINTS)).astype(np.float32)
    for _ in range(4):
        truth = random_pose(rng, 0.7)
        lm, _ = pose_landmarks(truth.quat, scale)
        pose, residual = fit_pose_to_landmarks(lm, None, scale, None)
        assert landmark_error(pose, lm, scale).max() < 0.01 * 1.62
        assert residual < 0.005


def test_bent_elbow_and_knee_give_the_limb_twist():
    """The upper-arm and thigh twist are only visible through the bend plane; the fit must find them."""
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_shoulder"]] = to_quat("l_shoulder", flexion=60, abduction=20, rotation=50)
    pose.quat[JOINT_INDEX["l_elbow"]] = to_quat("l_elbow", flexion=90)
    pose.quat[JOINT_INDEX["r_hip"]] = to_quat("r_hip", flexion=70, rotation=-30)
    pose.quat[JOINT_INDEX["r_knee"]] = to_quat("r_knee", flexion=80)
    lm, _ = pose_landmarks(pose.quat)
    fitted, _ = fit_pose_to_landmarks(lm, None, BodyScale.default(1.0), None)
    for joint in ("l_shoulder", "l_elbow", "r_hip", "r_knee"):
        j = JOINT_INDEX[joint]
        assert float(pose_distance(fitted, pose)[j]) < math.radians(1.0), joint
    assert from_quat("l_shoulder", fitted.quat[JOINT_INDEX["l_shoulder"]])["rotation"] == pytest.approx(50.0, abs=1.0)


@pytest.mark.parametrize("sigma", [0.01, 0.02])
def test_noise_of_one_to_two_centimetres_is_absorbed(sigma):
    rng = np.random.default_rng(2)
    scale = BodyScale.default(1.70)
    for _ in range(4):
        truth = random_pose(rng, 0.6)
        lm, _ = pose_landmarks(truth.quat, scale)
        noisy = lm + rng.normal(size=lm.shape) * sigma
        pose, residual = fit_pose_to_landmarks(noisy, None, scale, None)
        fitted_err = landmark_error(pose, lm, scale)
        noise_err = np.linalg.norm(noisy[:NUM_BASE_LANDMARKS] - lm[:NUM_BASE_LANDMARKS], axis=-1)
        # The fitted body is closer to the truth than the noisy input it was fitted to ...
        assert np.sqrt(np.mean(fitted_err**2)) < np.sqrt(np.mean(noise_err**2))
        # ... the limbs point the right way, the residual is at noise level, and the pose is anatomically valid.
        fitted_lm, _ = pose_landmarks(pose.quat, scale)
        assert np.median(segment_angles(fitted_lm, lm, LIMB_SEGMENTS)) < 6.0 * sigma / 0.01
        assert residual < 2.5 * sigma
        assert not limit_violations(pose)


def test_a_few_gross_outliers_do_not_drag_the_fit():
    rng = np.random.default_rng(3)
    scale = BodyScale.default(1.70)
    truth = random_pose(rng, 0.5)
    lm, _ = pose_landmarks(truth.quat, scale)
    bad = lm.copy()
    bad[LANDMARK_INDEX["l_heel"]] += np.array([0.0, 0.0, 0.4])  # a landmark swapped to the wrong place
    bad[LANDMARK_INDEX["r_ear"]] += np.array([0.3, 0.1, 0.0])
    pose, _ = fit_pose_to_landmarks(bad, None, scale, None)
    err = landmark_error(pose, lm, scale)
    keep = np.ones(NUM_BASE_LANDMARKS, dtype=bool)
    keep[[LANDMARK_INDEX["l_heel"], LANDMARK_INDEX["r_ear"]]] = False
    assert np.median(err[keep]) < 0.01


def test_missing_landmarks_fall_back_to_init_or_rest():
    rng = np.random.default_rng(4)
    scale = BodyScale.default(1.70)
    truth = random_pose(rng, 0.6)
    lm, _ = pose_landmarks(truth.quat, scale)
    weights = np.ones(NUM_LANDMARKS, dtype=np.float32)
    for name in ARM_LANDMARKS + FACE_LANDMARKS:
        weights[LANDMARK_INDEX[name]] = 0.0
    lm_with_garbage = lm.copy()
    lm_with_garbage[LANDMARK_INDEX["l_wrist"]] = np.nan  # missing values may also be non-finite
    init = Pose.rest()
    init.quat[JOINT_INDEX["l_elbow"]] = to_quat("l_elbow", flexion=35)
    init.quat[JOINT_INDEX["neck"]] = to_quat("neck", lateral=10)
    pose, residual = fit_pose_to_landmarks(lm_with_garbage, weights, scale, init)
    assert np.all(np.isfinite(pose.quat))
    # Unobserved parts keep the initial pose ...
    for joint in ("l_shoulder", "l_elbow", "l_wrist", "neck", "head"):
        j = JOINT_INDEX[joint]
        assert float(pose_distance(pose, init)[j]) < 1e-3, joint
    # ... and everything that was observed is still fitted exactly.
    seen = weights[:NUM_BASE_LANDMARKS] > 0
    err = landmark_error(pose, lm, scale, align=seen)
    assert err[seen].max() < 0.01 and residual < 0.005
    # Without an init the rest pose is the fallback.
    pose, _ = fit_pose_to_landmarks(lm, weights, scale, None)
    assert float(pose_distance(pose, Pose.rest())[JOINT_INDEX["l_elbow"]]) < 1e-3


def test_missing_elbow_is_recovered_from_the_wrist():
    rng = np.random.default_rng(5)
    truth = random_pose(rng, 0.6)
    lm, _ = pose_landmarks(truth.quat)
    weights = np.ones(NUM_LANDMARKS, dtype=np.float32)
    weights[LANDMARK_INDEX["r_elbow"]] = 0.0
    pose, _ = fit_pose_to_landmarks(lm, weights, BodyScale.default(1.0), None)
    err = landmark_error(pose, lm, None)
    assert err[LANDMARK_INDEX["r_wrist"]] < 0.01 and err[LANDMARK_INDEX["r_hand"]] < 0.01


def test_stature_is_estimated_when_no_scale_is_given():
    rng = np.random.default_rng(6)
    truth = random_pose(rng, 0.5)
    lm, _ = pose_landmarks(truth.quat, BodyScale.default(1.58))
    pose, residual = fit_pose_to_landmarks(lm, None, None, None)
    assert residual < 0.01
    assert landmark_error(pose, lm, BodyScale.default(1.58)).max() < 0.03


def test_degenerate_inputs():
    pose, residual = fit_pose_to_landmarks(np.zeros((NUM_LANDMARKS, 3)), np.zeros(NUM_LANDMARKS), None, None)
    assert np.array_equal(pose.quat, Pose.rest().quat) and residual == 0.0
    with pytest.raises(ValueError):
        fit_pose_to_landmarks(np.zeros((5, 3)), None, None, None)
    with pytest.raises(ValueError):
        fit_pose_to_landmarks(np.zeros((NUM_LANDMARKS, 3)), np.ones(3), None, None)


def test_fit_is_deterministic():
    rng = np.random.default_rng(7)
    truth = random_pose(rng, 0.6)
    lm, _ = pose_landmarks(truth.quat)
    noisy = lm + np.random.default_rng(8).normal(size=lm.shape) * 0.01
    a, ra = fit_pose_to_landmarks(noisy, None, BodyScale.default(1.0), None)
    b, rb = fit_pose_to_landmarks(noisy, None, BodyScale.default(1.0), None)
    assert np.array_equal(a.quat, b.quat) and ra == rb
