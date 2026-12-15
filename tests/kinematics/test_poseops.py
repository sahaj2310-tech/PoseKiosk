"""Pose-level helpers: mirroring, interpolation, distances, direction-based posing, segments."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.rot import q_from_axis_angle, q_mirror_x, qmul, qrot, swing_twist
from posekiosk.core.skeleton_def import (
    END_JOINTS,
    JOINT_INDEX,
    JOINT_MIRROR,
    JOINT_NAMES,
    LANDMARK_INDEX,
    LANDMARK_MIRROR,
    NUM_JOINTS,
    NUM_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_INDEX,
)
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics.anatomy import pose_from_spec, to_quat
from posekiosk.kinematics.fk import forward_kinematics, pose_landmarks
from posekiosk.kinematics.poseops import (
    BONE_AXIS,
    BONE_CHILD,
    interpolate,
    is_identity_pose,
    mirror_pose,
    pose_distance,
    pose_from_directions,
    segment_directions,
    segment_lengths,
)

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def random_pose(rng: np.random.Generator) -> Pose:
    q = rng.normal(size=(NUM_JOINTS, 4)).astype(np.float32)
    return Pose(q / np.linalg.norm(q, axis=-1, keepdims=True))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def bone_direction(pose: Pose, joint: str) -> np.ndarray:
    """Body-frame direction of the bone leaving ``joint``, from forward kinematics."""
    pos, _ = forward_kinematics(pose.quat)
    return unit(pos[JOINT_INDEX[BONE_CHILD[joint]]] - pos[JOINT_INDEX[joint]])


def angle_between(a, b) -> float:
    a, b = unit(a), unit(b)
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b))


# -------------------------------------------------------------------------------------------------------- bone tables
def test_bone_tables():
    assert set(BONE_CHILD) == set(JOINT_NAMES) - END_JOINTS
    assert BONE_CHILD["pelvis"] == "spine" and BONE_CHILD["chest"] == "neck"  # branching joints continue the trunk
    assert BONE_CHILD["l_shoulder"] == "l_elbow" and BONE_CHILD["r_knee"] == "r_ankle" and BONE_CHILD["head"] == "head_top"
    assert BONE_AXIS.shape == (NUM_JOINTS, 3) and BONE_AXIS.dtype == np.float32
    for j, joint in enumerate(JOINT_NAMES):
        assert np.linalg.norm(BONE_AXIS[j]) == pytest.approx(0.0 if joint in END_JOINTS else 1.0, abs=1e-6)
    for joint in ("l_shoulder", "r_elbow", "l_wrist", "r_hip", "l_knee"):
        assert np.allclose(BONE_AXIS[JOINT_INDEX[joint]], [0, -1, 0], atol=1e-6)  # limbs hang
    for joint in ("pelvis", "spine", "chest", "neck", "head"):
        assert np.allclose(BONE_AXIS[JOINT_INDEX[joint]], [0, 1, 0], atol=1e-6)
    assert np.allclose(BONE_AXIS[JOINT_INDEX["l_ankle"]], unit([0.0, -0.039, 0.115]), atol=1e-6)
    assert BONE_AXIS[JOINT_INDEX["l_clavicle"]][0] > 0.9 > 0 > -0.9 > BONE_AXIS[JOINT_INDEX["r_clavicle"]][0]


# ---------------------------------------------------------------------------------------------------------- mirroring
def test_mirror_pose_is_an_involution_and_matches_the_convention():
    rng = np.random.default_rng(21)
    for _ in range(10):
        pose = random_pose(rng)
        snapshot = pose.quat.copy()
        mirrored = mirror_pose(pose)
        assert np.array_equal(pose.quat, snapshot) and mirrored.quat is not pose.quat
        assert mirrored.quat.dtype == np.float32 and mirrored.quat.shape == (NUM_JOINTS, 4)
        assert np.array_equal(mirrored.quat, q_mirror_x(pose.quat[list(JOINT_MIRROR)]))
        assert np.array_equal(mirror_pose(mirrored).quat, pose.quat)  # exact, not just close


def test_mirror_pose_mirrors_the_figure():
    pose = pose_from_spec({
        "spine": {"lateral": 15, "twist": 20}, "l_shoulder": {"flexion": 80, "abduction": 30},
        "l_elbow": {"flexion": 70}, "r_hip": {"abduction": 25, "flexion": 10}, "r_knee": {"flexion": 40},
    })
    lm, support = pose_landmarks(pose.quat)
    lm_m, support_m = pose_landmarks(mirror_pose(pose).quat)
    assert np.allclose(lm_m, lm[list(LANDMARK_MIRROR)] * np.array([-1.0, 1.0, 1.0], dtype=np.float32), atol=2e-6)
    assert tuple(support_m) == tuple(support[::-1])
    assert np.array_equal(mirror_pose(Pose.rest()).quat, Pose.rest().quat)


# ------------------------------------------------------------------------------------------------------ interpolation
def test_interpolate_endpoints_midpoint_and_constant_speed():
    a = pose_from_spec({"l_knee": {"flexion": 10}, "neck": {"twist": -20}})
    b = pose_from_spec({"l_knee": {"flexion": 100}, "neck": {"twist": 40}, "r_shoulder": {"abduction": 90}})
    assert np.allclose(interpolate(a, b, 0.0), a.quat, atol=1e-6)
    assert np.allclose(interpolate(a, b, 1.0), b.quat, atol=1e-6)
    mid = interpolate(a, b, 0.5)
    assert mid.shape == (NUM_JOINTS, 4) and mid.dtype == np.float32
    assert np.allclose(mid[JOINT_INDEX["l_knee"]], to_quat("l_knee", flexion=55), atol=1e-6)
    assert np.allclose(mid[JOINT_INDEX["neck"]], to_quat("neck", twist=10), atol=1e-6)
    assert np.allclose(mid[JOINT_INDEX["r_shoulder"]], to_quat("r_shoulder", abduction=45), atol=1e-6)
    total = pose_distance(a, b)
    for t in (0.1, 0.25, 0.8):
        assert np.allclose(pose_distance(a, interpolate(a, b, t)), t * total, atol=2e-5)  # constant angular speed
    assert np.allclose(np.linalg.norm(interpolate(a, b, 0.3), axis=-1), 1.0, atol=1e-6)


def test_interpolate_batches_over_t_and_feeds_forward_kinematics():
    a = Pose.rest()
    b = pose_from_spec({"l_shoulder": {"abduction": 120}, "spine": {"flexion": 30}})
    ts = np.linspace(0.0, 1.0, 7)
    path = interpolate(a, b, ts)
    assert path.shape == (7, NUM_JOINTS, 4) and path.dtype == np.float32
    for i, t in enumerate(ts):
        assert np.allclose(path[i], interpolate(a, b, float(t)), atol=1e-6)
    assert interpolate(a, b, np.zeros((2, 3))).shape == (2, 3, NUM_JOINTS, 4)
    lm, support = pose_landmarks(path)
    assert lm.shape == (7, NUM_LANDMARKS, 3) and support.shape == (7, 2)
    wrist_x = lm[:, LANDMARK_INDEX["l_wrist"], 0]
    assert np.all(np.diff(wrist_x[:5]) > 0)  # the hand travels outward monotonically until the arm is horizontal
    assert np.allclose(interpolate(a.quat, b.quat, 0.4), interpolate(a, b, 0.4))  # raw arrays are accepted
    with pytest.raises(ValueError):
        interpolate(a.quat[:5], b, 0.5)


def test_interpolate_takes_the_shorter_arc_regardless_of_quaternion_sign():
    a = pose_from_spec({"l_hip": {"flexion": 20}})
    b = pose_from_spec({"l_hip": {"flexion": 80}})
    flipped = Pose(-b.quat)
    assert float(pose_distance(interpolate(a, b, 0.5), interpolate(a, flipped, 0.5)).max()) < 1e-5
    assert np.allclose(interpolate(a, flipped, 0.5)[JOINT_INDEX["l_hip"]], to_quat("l_hip", flexion=50), atol=1e-6)
    # Extrapolation continues along the same arc.
    assert np.allclose(interpolate(a, b, 1.5)[JOINT_INDEX["l_hip"]], to_quat("l_hip", flexion=110), atol=1e-6)


# ----------------------------------------------------------------------------------------------------------- distance
def test_pose_distance_known_angles():
    a = pose_from_spec({"l_knee": {"flexion": 30}, "chest": {"twist": 10}})
    b = pose_from_spec({"l_knee": {"flexion": 75}, "chest": {"twist": -25}, "r_wrist": {"deviation": 15}})
    d = pose_distance(a, b)
    assert d.shape == (NUM_JOINTS,) and d.dtype == np.float32
    expected = np.zeros(NUM_JOINTS)
    expected[JOINT_INDEX["l_knee"]] = math.radians(45)
    expected[JOINT_INDEX["chest"]] = math.radians(35)
    expected[JOINT_INDEX["r_wrist"]] = math.radians(15)
    assert np.allclose(d, expected, atol=1e-6)
    assert np.allclose(pose_distance(b, a), d, atol=1e-7)  # symmetric
    assert np.all(pose_distance(a, a) == 0.0)
    assert np.all(pose_distance(a, Pose(-a.quat)) < 1e-6)  # q and -q are the same rotation
    half_turn = pose_from_spec({"neck": {"twist": 180}})
    assert pose_distance(Pose.rest(), half_turn)[JOINT_INDEX["neck"]] == pytest.approx(math.pi, abs=1e-6)


def test_pose_distance_small_angles_end_joints_and_batches():
    tiny = pose_from_spec({"l_elbow": {"flexion": 0.01}})
    got = float(pose_distance(Pose.rest(), tiny)[JOINT_INDEX["l_elbow"]])
    assert got == pytest.approx(math.radians(0.01), rel=1e-3)  # no arccos noise floor
    junk = Pose.rest()
    for joint in END_JOINTS:
        junk.quat[JOINT_INDEX[joint]] = to_quat("spine", flexion=90)
    assert np.all(pose_distance(Pose.rest(), junk) == 0.0)  # end joints carry no rotation
    a = Pose.rest()
    b = pose_from_spec({"r_knee": {"flexion": 60}})
    batch = pose_distance(a.quat, interpolate(a, b, np.array([0.0, 0.5, 1.0])))
    assert batch.shape == (3, NUM_JOINTS)
    assert np.allclose(batch[:, JOINT_INDEX["r_knee"]], np.radians([0.0, 30.0, 60.0]), atol=1e-6)


def test_is_identity_pose():
    assert is_identity_pose(Pose.rest())
    assert is_identity_pose(Pose(-Pose.rest().quat))
    assert not is_identity_pose(pose_from_spec({"l_ankle": {"inversion": 1.0}}))
    nearly = pose_from_spec({"l_ankle": {"inversion": 0.004}})  # 7e-5 rad
    assert is_identity_pose(nearly) and not is_identity_pose(nearly, tol=1e-5)
    assert is_identity_pose(pose_from_spec({"head": {"flexion": 5}}), tol=0.1)
    junk = Pose.rest()
    junk.quat[JOINT_INDEX["head_top"]] = to_quat("spine", twist=90)
    assert is_identity_pose(junk)  # end joints are ignored
    assert is_identity_pose(Pose.rest().quat)


# ------------------------------------------------------------------------------------------- pose_from_directions
ALL_BONES = tuple(BONE_CHILD)


def test_pose_from_directions_achieves_requested_directions_everywhere():
    rng = np.random.default_rng(22)
    for _ in range(8):
        base = random_pose(rng)
        targets = {joint: rng.normal(size=3) * rng.uniform(0.2, 3.0) for joint in ALL_BONES if rng.random() < 0.7}
        pose = pose_from_directions(targets, base=base)
        assert pose.quat.dtype == np.float32
        assert np.allclose(np.linalg.norm(pose.quat, axis=-1), 1.0, atol=1e-5)
        for joint, target in targets.items():
            assert angle_between(bone_direction(pose, joint), target) < 2e-5, joint


def test_pose_from_directions_keeps_untouched_joints_bit_for_bit():
    rng = np.random.default_rng(23)
    base = random_pose(rng)
    snapshot = base.quat.copy()
    pose = pose_from_directions({"l_elbow": [0.2, 0.9, 0.3], "r_hip": [0.0, 0.0, 2.0]}, base=base)
    assert np.array_equal(base.quat, snapshot)  # base is not modified
    changed = {JOINT_INDEX["l_elbow"], JOINT_INDEX["r_hip"]}
    for j in range(NUM_JOINTS):
        if j not in changed:
            assert np.array_equal(pose.quat[j], base.quat[j]), JOINT_NAMES[j]
    assert not np.array_equal(pose.quat[JOINT_INDEX["l_elbow"]], base.quat[JOINT_INDEX["l_elbow"]])
    assert np.array_equal(pose_from_directions({}, base=base).quat, base.quat)
    assert np.array_equal(pose_from_directions({}).quat, Pose.rest().quat)


def test_pose_from_directions_walks_the_tree_and_children_follow():
    # Upper arm forward, forearm up: the forearm target is expressed in the already re-posed upper-arm frame.
    pose = pose_from_directions({"l_shoulder": Z, "l_elbow": Y})
    assert angle_between(bone_direction(pose, "l_shoulder"), Z) < 1e-6
    assert angle_between(bone_direction(pose, "l_elbow"), Y) < 1e-6
    lm, _ = pose_landmarks(pose.quat)
    reach = lm[LANDMARK_INDEX["l_wrist"]] - lm[LANDMARK_INDEX["l_shoulder"]]
    assert np.allclose(reach, [0.0, 0.146, 0.186], atol=1e-5)
    # A bone that is not requested keeps its local rotation and therefore follows its parent.
    pose = pose_from_directions({"l_shoulder": X})
    assert angle_between(bone_direction(pose, "l_elbow"), X) < 1e-6
    assert angle_between(bone_direction(pose, "r_shoulder"), -Y) < 1e-6
    # Trunk keys: the bone that continues the trunk.
    pose = pose_from_directions({"pelvis": [0, 1, 1], "neck": [1, 1, 0]})
    assert angle_between(bone_direction(pose, "pelvis"), [0, 1, 1]) < 1e-6
    assert angle_between(bone_direction(pose, "spine"), [0, 1, 1]) < 1e-6  # follows the pelvis
    assert angle_between(bone_direction(pose, "neck"), [1, 1, 0]) < 1e-6


def test_pose_from_directions_uses_the_shortest_arc_from_rest():
    rng = np.random.default_rng(24)
    for joint in ("l_shoulder", "r_hip", "spine", "l_clavicle", "r_ankle"):
        target = unit(rng.normal(size=3))
        pose = pose_from_directions({joint: target})
        j = JOINT_INDEX[joint]
        # From the rest pose the parent frame is the body frame: the joint turns exactly by the angle between axes.
        assert float(pose_distance(Pose.rest(), pose)[j]) == pytest.approx(angle_between(BONE_AXIS[j], target), abs=2e-5)
        _, twist = swing_twist(pose.quat[j], BONE_AXIS[j])
        assert abs(float(twist[0])) > 1.0 - 1e-6  # no twist is introduced
    up = pose_from_directions({"l_shoulder": Y})  # exactly opposite to the rest axis: still achieved
    assert angle_between(bone_direction(up, "l_shoulder"), Y) < 1e-5


def test_pose_from_directions_preserves_existing_twist():
    base = pose_from_spec({"l_shoulder": {"rotation": 50}, "l_elbow": {"flexion": 90}, "spine": {"twist": 25}})
    # Same direction as before: nothing may change, the 50 degrees of axial rotation included.
    same = pose_from_directions({"l_shoulder": -Y, "spine": Y}, base=base)
    assert float(pose_distance(same, base).max()) < 1e-6
    # New direction: the twist about the bone is carried over.
    moved = pose_from_directions({"l_shoulder": [1.0, -1.0, 0.5]}, base=base)
    j = JOINT_INDEX["l_shoulder"]
    _, twist_before = swing_twist(base.quat[j], BONE_AXIS[j])
    swing_after, twist_after = swing_twist(moved.quat[j], BONE_AXIS[j])
    assert abs(float(np.sum(twist_before * twist_after))) > 1.0 - 1e-6
    assert angle_between(bone_direction(moved, "l_shoulder"), [1.0, -1.0, 0.5]) < 1e-5
    # The swing is expressed in the parent frame, which the spine has turned by 25 degrees about the vertical.
    in_parent = qrot(q_from_axis_angle(Y, math.radians(-25.0)), np.array([1.0, -1.0, 0.5], dtype=np.float32))
    assert angle_between(qrot(swing_after, BONE_AXIS[j]), in_parent) < 1e-5
    # The forearm, bent 90 degrees, shows that twist: it is not where an untwisted arm would put it.
    plain = pose_from_spec({"l_elbow": {"flexion": 90}, "spine": {"twist": 25}})
    untwisted = pose_from_directions({"l_shoulder": [1.0, -1.0, 0.5]}, base=plain)
    assert angle_between(bone_direction(moved, "l_elbow"), bone_direction(untwisted, "l_elbow")) == pytest.approx(
        math.radians(50), abs=1e-4
    )


def test_pose_from_directions_twist_override():
    base = pose_from_spec({"r_shoulder": {"abduction": 70, "rotation": 20}, "r_elbow": {"flexion": 90}})
    j = JOINT_INDEX["r_shoulder"]
    axis = BONE_AXIS[j]
    # Twist only: the bone stays where it is, the axial rotation is replaced (right-handed about the bone axis).
    pose = pose_from_directions({}, base=base, twist={"r_shoulder": 0.6})
    assert angle_between(bone_direction(pose, "r_shoulder"), bone_direction(base, "r_shoulder")) < 1e-6
    _, twist = swing_twist(pose.quat[j], axis)
    assert abs(float(np.sum(twist * q_from_axis_angle(axis, 0.6)))) > 1.0 - 1e-6
    for other in range(NUM_JOINTS):
        if other != j:
            assert np.array_equal(pose.quat[other], base.quat[other])
    # Direction and twist together: q = shortest arc * twist.
    pose = pose_from_directions({"r_shoulder": Z}, twist={"r_shoulder": -0.4})
    want = qmul(q_from_axis_angle(X, -math.pi / 2), q_from_axis_angle(axis, -0.4))
    assert abs(float(np.sum(pose.quat[j] * want))) > 1.0 - 1e-6
    assert np.array_equal(pose_from_directions({}, twist={}).quat, Pose.rest().quat)


@pytest.mark.parametrize(
    "directions, twist",
    [
        ({"elbow": [0, 0, 1]}, None),
        ({"l_toe": [0, 0, 1]}, None),
        ({"l_elbow": [0, 0, 0]}, None),
        ({"l_elbow": [0, 1]}, None),
        ({"l_elbow": [0, float("nan"), 1]}, None),
        ({}, {"head_top": 0.1}),
        ({}, {"l_elbow": float("inf")}),
    ],
)
def test_pose_from_directions_rejects_bad_input(directions, twist):
    with pytest.raises(ValueError):
        pose_from_directions(directions, twist=twist)


# ----------------------------------------------------------------------------------------------------------- segments
def test_segments_of_the_rest_pose():
    lm, _ = pose_landmarks(Pose.rest().quat)
    d = segment_directions(lm)
    length = segment_lengths(lm)
    assert d.shape == (NUM_SEGMENTS, 3) and d.dtype == np.float32
    assert length.shape == (NUM_SEGMENTS,) and length.dtype == np.float32
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-6)
    S = SEGMENT_INDEX
    for name, direction, size in [
        ("l_upper_arm", [0, -1, 0], 0.186), ("r_forearm", [0, -1, 0], 0.146), ("l_thigh", [0, -1, 0], 0.245),
        ("r_shin", [0, -1, 0], 0.246), ("trunk", [0, 1, 0], 0.288), ("shoulder_line", [1, 0, 0], 0.210),
        ("pelvis_line", [1, 0, 0], 0.110), ("ear_line", [1, 0, 0], 0.088), ("l_hand", [0, -1, 0], 0.055),
    ]:
        assert np.allclose(d[S[name]], direction, atol=1e-5), name
        assert length[S[name]] == pytest.approx(size, abs=1e-5), name
    assert np.allclose(d[S["l_foot"]], unit([-0.012, 0.0, 0.170]), atol=1e-5)
    assert np.allclose(d[S["face"]], unit([0.0, -0.013, 0.062]), atol=1e-5)


def test_segments_follow_the_pose_scale_and_batch():
    pose = pose_from_spec({"l_shoulder": {"abduction": 90}, "l_elbow": {"flexion": 90}, "r_knee": {"flexion": 90}})
    lm, _ = pose_landmarks(pose.quat)
    d = segment_directions(lm)
    S = SEGMENT_INDEX
    assert np.allclose(d[S["l_upper_arm"]], [1, 0, 0], atol=1e-5)
    assert np.allclose(d[S["l_forearm"]], [0, 0, 1], atol=1e-5)
    assert np.allclose(d[S["r_shin"]], [0, 0, -1], atol=1e-5)
    big, _ = pose_landmarks(pose.quat, BodyScale.default(1.5))
    assert np.allclose(segment_directions(big), d, atol=1e-5)  # directions do not depend on body size
    assert np.allclose(segment_lengths(big), 1.5 * segment_lengths(lm), atol=1e-5)
    stack = np.stack([lm, big, lm])
    assert segment_directions(stack).shape == (3, NUM_SEGMENTS, 3) and segment_lengths(stack).shape == (3, NUM_SEGMENTS)
    assert np.allclose(segment_directions(stack)[1], segment_directions(big), atol=1e-7)
    # Image points work the same way; a zero-length segment has no direction.
    flat = lm[:, :2].copy()
    flat[LANDMARK_INDEX["l_wrist"]] = flat[LANDMARK_INDEX["l_elbow"]]
    d2 = segment_directions(flat)
    assert d2.shape == (NUM_SEGMENTS, 2)
    assert np.all(d2[S["l_forearm"]] == 0.0) and segment_lengths(flat)[S["l_forearm"]] == 0.0
    assert np.allclose(d2[S["l_upper_arm"]], [1, 0], atol=1e-5) and np.all(np.isfinite(d2))
    with pytest.raises(ValueError):
        segment_directions(lm[:10])
    with pytest.raises(ValueError):
        segment_lengths(np.zeros(3))
