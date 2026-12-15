"""Pin the normative conventions of docs/ARCHITECTURE.md sections 4-5.

If one of these fails, a convention changed — every module that depends on it must be reviewed.
"""
from __future__ import annotations

import math

import numpy as np

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import (
    q_from_axis_angle,
    q_from_matrix,
    q_from_two_vectors,
    q_identity,
    q_mirror_x,
    q_to_matrix,
    qconj,
    qmul,
    qrot,
    qslerp,
    rot_y,
    swing_twist,
)
from posekiosk.core.skeleton_def import (
    JOINT_INDEX,
    JOINT_MIRROR,
    JOINT_PARENT,
    LANDMARK_INDEX,
    NUM_JOINTS,
    NUM_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_INDEX,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics.fk import pose_landmarks

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def L(name: str) -> int:
    return LANDMARK_INDEX[name]


# ------------------------------------------------------------------------------------------------------------ rotations
def test_quaternion_basics():
    q = q_from_axis_angle(Z, math.pi / 2)  # +90 deg about +Z takes +X to +Y
    assert np.allclose(qrot(q, X), Y, atol=1e-6)
    assert np.allclose(q_to_matrix(q) @ X, Y, atol=1e-6)
    a = q_from_axis_angle(X, 0.3)
    b = q_from_axis_angle(Y, -0.7)
    v = np.array([0.2, -0.5, 0.9], dtype=np.float32)
    assert np.allclose(qrot(qmul(a, b), v), qrot(a, qrot(b, v)), atol=1e-5)  # b applied first
    assert np.allclose(qrot(qmul(a, qconj(a)), v), v, atol=1e-6)
    assert np.allclose(np.abs(q_from_matrix(q_to_matrix(a))), np.abs(a), atol=1e-5)


def test_two_vectors_and_slerp():
    q = q_from_two_vectors(-Y, Z)
    assert np.allclose(qrot(q, -Y), Z, atol=1e-6)
    q_anti = q_from_two_vectors(Y, -Y)
    assert np.allclose(qrot(q_anti, Y), -Y, atol=1e-5)
    a, b = q_identity(), q_from_axis_angle(Z, 1.0)
    mid = qslerp(a, b, 0.5)
    assert np.allclose(mid, q_from_axis_angle(Z, 0.5), atol=1e-5)
    batch = qslerp(a, b, np.linspace(0, 1, 5))
    assert batch.shape == (5, 4)


def test_swing_twist_recomposes():
    q = qmul(q_from_axis_angle(X, 0.6), q_from_axis_angle(Y, 0.9))
    swing, twist = swing_twist(q, Y)
    assert np.allclose(np.abs(qmul(swing, twist)), np.abs(q), atol=1e-5)
    assert abs(twist[1]) < 1e-6 and abs(twist[3]) < 1e-6  # twist is about Y only


def test_heading_convention():
    # psi = 0 faces the kiosk (+Z). Positive heading turns the person toward their own left (+X).
    assert np.allclose(rot_y(0.0) @ Z, Z, atol=1e-6)
    assert np.allclose(rot_y(math.pi / 2) @ Z, X, atol=1e-6)


# --------------------------------------------------------------------------------------------------------------- camera
def test_camera_axes_and_projection():
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=70, height_m=1.5, pitch_deg=0)
    # A point straight ahead at lens height lands on the principal point.
    uv, depth = cam.project(np.array([0.0, 1.5, -3.0]))
    assert np.allclose(uv, [960, 540], atol=1e-3) and math.isclose(depth, 3.0, rel_tol=1e-6)
    # +X_w is the left side of a visitor facing the kiosk => right side of the unmirrored image.
    uv_left, _ = cam.project(np.array([0.5, 1.5, -3.0]))
    assert uv_left[0] > 960
    # Up in the world is up in the image (smaller v).
    uv_up, _ = cam.project(np.array([0.0, 2.0, -3.0]))
    assert uv_up[1] < 540
    # Behind the camera => non-positive depth.
    _, depth_behind = cam.project(np.array([0.0, 1.5, 1.0]))
    assert depth_behind <= 0


def test_camera_pitch_sign_and_floor_roundtrip():
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=70, height_m=2.0, pitch_deg=20)
    # Looking down: the point straight ahead on the optical axis is below lens height.
    axis_point = cam.centre_w + 3.0 * cam.r_wc[:, 2]
    assert axis_point[1] < 2.0 and axis_point[2] < 0
    near, _ = cam.project(np.array([0.0, 0.0, -2.0]))
    far, _ = cam.project(np.array([0.0, 0.0, -4.0]))
    assert far[1] < near[1]  # farther floor points appear higher in the image
    pts = np.array([[0.4, 0.0, -2.5], [-0.8, 0.0, -3.5], [0.0, 0.0, -1.8]], dtype=np.float32)
    uv, depth = cam.project(pts)
    assert np.all(depth > 0)
    back, valid = cam.floor_point(uv, 0.0)
    assert np.all(valid) and np.allclose(back, pts, atol=2e-3)
    # A ray above the horizon never hits the floor.
    _, valid_sky = cam.floor_point(np.array([960.0, 0.0]), 0.0)
    assert not bool(valid_sky) or cam.ray(np.array([960.0, 0.0]))[1] < 0


def test_camera_roundtrip_dict_and_scale():
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=80, height_m=1.9, pitch_deg=18)
    again = CameraModel.from_dict(cam.to_dict())
    assert math.isclose(again.pitch, cam.pitch, rel_tol=1e-6) and math.isclose(again.f, cam.f, rel_tol=1e-6)
    half = cam.scaled(960, 540)
    p = np.array([0.3, 1.0, -2.7])
    uv_full, _ = cam.project(p)
    uv_half, _ = half.project(p)
    assert np.allclose(uv_half * 2.0, uv_full, atol=1e-2)


# ------------------------------------------------------------------------------------------------------------- skeleton
def test_tables_are_consistent():
    assert NUM_JOINTS == 24
    for j, p in enumerate(JOINT_PARENT):
        assert p < j  # parents precede children
    for j, m in enumerate(JOINT_MIRROR):
        assert JOINT_MIRROR[m] == j
    assert SEGMENT_PARENT.max() < NUM_LANDMARKS and SEGMENT_CHILD.max() < NUM_LANDMARKS


def test_rest_pose_geometry():
    lm, support = pose_landmarks(Pose.rest().quat)
    assert lm.shape == (NUM_LANDMARKS, 3)
    assert math.isclose(float(lm[L("head_top"), 1]), 1.0, abs_tol=1e-5)  # unit stature
    assert math.isclose(float(min(lm[L("l_heel"), 1], lm[L("l_big_toe"), 1])), 0.0, abs_tol=1e-6)  # feet on the floor
    assert bool(support[0]) and bool(support[1])
    assert lm[L("l_shoulder"), 0] > 0 > lm[L("r_shoulder"), 0]  # +X is the person's left
    assert lm[L("nose"), 2] > lm[L("ear_mid"), 2]  # +Z is forward
    assert abs(lm[L("pelvis"), 0]) < 1e-6 and abs(lm[L("pelvis"), 2]) < 1e-6  # pelvis above the origin
    assert np.allclose(lm[L("hip_mid")], 0.5 * (lm[L("l_hip")] + lm[L("r_hip")]), atol=1e-6)


def test_body_scale_scales_everything():
    lm1, _ = pose_landmarks(Pose.rest().quat)
    lm2, _ = pose_landmarks(Pose.rest().quat, BodyScale.default(1.5))
    assert np.allclose(lm2, lm1 * 1.5, atol=1e-5)


def test_anatomical_directions_of_raw_rotations():
    # Left-arm abduction is a positive rotation about +Z: the wrist moves toward +X (the person's left) and up.
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_shoulder"]] = q_from_axis_angle(Z, math.pi / 2)
    lm, _ = pose_landmarks(pose.quat)
    assert lm[L("l_wrist"), 0] > lm[L("l_shoulder"), 0] + 0.25
    assert math.isclose(float(lm[L("l_wrist"), 1]), float(lm[L("l_shoulder"), 1]), abs_tol=1e-4)
    # Shoulder flexion (arm forward) is a negative rotation about +X.
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_shoulder"]] = q_from_axis_angle(X, -math.pi / 2)
    lm, _ = pose_landmarks(pose.quat)
    assert lm[L("l_wrist"), 2] > 0.25
    # Knee flexion (heel toward the buttock) is a positive rotation about +X.
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_knee"]] = q_from_axis_angle(X, math.pi / 2)
    lm, support = pose_landmarks(pose.quat)
    assert lm[L("l_ankle"), 2] < -0.2 and lm[L("l_ankle"), 1] > 0.2
    assert not bool(support[0]) and bool(support[1])  # left foot is off the floor


def test_mirroring_swaps_sides():
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_shoulder"]] = qmul(q_from_axis_angle(Z, 1.1), q_from_axis_angle(X, -0.4))
    mirrored = Pose.rest()
    mirrored.quat[:] = q_mirror_x(pose.quat[list(JOINT_MIRROR)])
    lm, _ = pose_landmarks(pose.quat)
    lm_m, _ = pose_landmarks(mirrored.quat)
    expected = lm[L("l_wrist")] * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    assert np.allclose(lm_m[L("r_wrist")], expected, atol=1e-5)


def test_fk_batches_over_paths():
    a = Pose.rest().quat
    b = a.copy()
    b[JOINT_INDEX["neck"]] = q_from_axis_angle(Z, 0.5)
    path = qslerp(a[None], b[None], np.linspace(0.0, 1.0, 7)[:, None])
    lm, support = pose_landmarks(path)
    assert lm.shape == (7, NUM_LANDMARKS, 3) and support.shape == (7, 2)
    # Lateral neck bend toward the left moves the head toward -X?  +Z rotation takes +Y toward -X.
    assert lm[-1, L("head_top"), 0] < lm[0, L("head_top"), 0]
    assert SEGMENT_INDEX["neck"] >= 0
