"""Range-of-motion limits: table integrity, detection, clamping, soft cost."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from posekiosk.core.rot import q_from_axis_angle, qmul
from posekiosk.core.skeleton_def import END_JOINTS, JOINT_INDEX, JOINT_NAMES, LANDMARK_INDEX, NUM_JOINTS
from posekiosk.core.types import Pose
from posekiosk.kinematics.anatomy import ANGLE_NAMES, SLOT_NAMES, from_quat, pose_from_spec, residual_deg, to_quat
from posekiosk.kinematics.fk import forward_kinematics, pose_landmarks
from posekiosk.kinematics.limits import (
    JOINT_LIMITS,
    NOISE_DEG,
    clamp_pose,
    limit_arrays,
    limit_violations,
    soft_limit_cost,
)
from posekiosk.kinematics.poseops import mirror_pose, pose_distance, pose_from_directions

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
HAND_BEHIND_NECK = {"l_shoulder": {"flexion": 207, "abduction": -6, "rotation": -62}, "l_elbow": {"flexion": 142}}
# A shoulder's own rotation range is not testable in isolation: see test_box_limits_are_independent_per_angle.
SINGLE_ANGLE_CASES = [(j, a) for j, names in ANGLE_NAMES.items() for a in names if (j[2:], a) != ("shoulder", "rotation")]


def random_in_range_spec(rng: np.random.Generator, margin: float = 0.5) -> dict:
    spec: dict = {}
    for joint, names in ANGLE_NAMES.items():
        if rng.random() < 0.25:
            continue
        spec[joint] = {}
        for name in names:
            lo, hi = JOINT_LIMITS[joint][name]
            spec[joint][name] = float(rng.uniform(lo + margin, hi - margin))
    return spec


def random_wild_pose(rng: np.random.Generator) -> Pose:
    q = rng.normal(size=(NUM_JOINTS, 4)).astype(np.float32)
    return Pose(q / np.linalg.norm(q, axis=-1, keepdims=True))


# -------------------------------------------------------------------------------------------------------------- table
def test_table_covers_every_angle_of_every_articulated_joint():
    assert set(JOINT_LIMITS) == set(ANGLE_NAMES) == set(JOINT_NAMES) - END_JOINTS
    for joint, names in ANGLE_NAMES.items():
        assert set(JOINT_LIMITS[joint]) == set(names)
        for name in names:
            lo, hi = JOINT_LIMITS[joint][name]
            assert lo < hi and lo <= 0.0 <= hi, (joint, name)  # a real range that contains the rest pose
            assert -180.0 <= lo and hi <= 225.0
    for joint in ANGLE_NAMES:
        if joint.startswith("l_"):
            assert JOINT_LIMITS[joint] == JOINT_LIMITS["r_" + joint[2:]]  # the angles are side-aware, so are the limits


def test_trunk_and_neck_ranges_are_split_across_their_two_joints():
    def total(a: str, b: str, angle: str) -> tuple[float, float]:
        return (JOINT_LIMITS[a][angle][0] + JOINT_LIMITS[b][angle][0], JOINT_LIMITS[a][angle][1] + JOINT_LIMITS[b][angle][1])

    assert total("spine", "chest", "flexion") == (-30.0, 90.0)  # thoracolumbar extension 30 / flexion 90
    assert total("spine", "chest", "lateral") == (-35.0, 35.0)
    assert total("spine", "chest", "twist") == (-45.0, 45.0)
    assert total("neck", "head", "flexion") == (-60.0, 50.0)  # cervical extension 60 / flexion 50
    assert total("neck", "head", "lateral") == (-45.0, 45.0)
    assert total("neck", "head", "twist") == (-80.0, 80.0)
    assert JOINT_LIMITS["spine"]["twist"][1] < JOINT_LIMITS["chest"]["twist"][1]  # the lumbar spine hardly twists
    assert JOINT_LIMITS["l_knee"]["flexion"][0] == 0.0 == JOINT_LIMITS["l_elbow"]["flexion"][0]  # no hyperextension


def test_limit_arrays_layout_and_validation():
    lo, hi = limit_arrays()
    assert lo.shape == hi.shape == (NUM_JOINTS, 3) and lo.dtype == np.float64
    for j, joint in enumerate(JOINT_NAMES):
        for s, slot in enumerate(SLOT_NAMES[j]):
            if joint in ANGLE_NAMES and slot in ANGLE_NAMES[joint]:
                assert (lo[j, s], hi[j, s]) == JOINT_LIMITS[joint][slot]
            else:
                assert lo[j, s] == hi[j, s] == 0.0  # degrees of freedom the joint does not have are locked
    lo[:] = 99.0
    assert limit_arrays()[0].max() <= 0.0  # a copy was handed out
    custom = copy.deepcopy(JOINT_LIMITS)
    custom["l_knee"]["flexion"] = (0.0, 90.0)
    assert limit_arrays(custom)[1][JOINT_INDEX["l_knee"], 0] == 90.0
    for breakage in (
        lambda t: t.pop("l_knee"),
        lambda t: t["l_knee"].pop("flexion"),
        lambda t: t["l_knee"].update(twist=(0.0, 1.0)),
        lambda t: t["l_knee"].update(flexion=(10.0, 5.0)),
        lambda t: t["l_knee"].update(flexion=(0.0, float("inf"))),
        lambda t: t.update(l_toe={"flexion": (0.0, 1.0)}),
    ):
        broken = copy.deepcopy(JOINT_LIMITS)
        breakage(broken)
        with pytest.raises(ValueError):
            limit_arrays(broken)


# ---------------------------------------------------------------------------------------------------- in-range poses
def test_in_range_poses_are_left_bit_for_bit_unchanged():
    rng = np.random.default_rng(31)
    poses = [Pose.rest()] + [pose_from_spec(random_in_range_spec(rng)) for _ in range(30)]
    # Every angle exactly on its limit is still inside (float noise is tolerated).
    poses.append(pose_from_spec({j: {a: r[1] for a, r in table.items()} for j, table in JOINT_LIMITS.items()}))
    poses.append(pose_from_spec({j: {a: r[0] for a, r in table.items()} for j, table in JOINT_LIMITS.items()}))
    for pose in poses:
        snapshot = pose.quat.copy()
        assert limit_violations(pose) == {}
        clamped = clamp_pose(pose)
        assert clamped.quat is not pose.quat and np.array_equal(pose.quat, snapshot)
        assert np.array_equal(clamped.quat, pose.quat)
        assert soft_limit_cost(pose) < 1e-12


def test_authored_exercise_poses_are_in_range():
    poses = {
        "neck side tilt (architecture example)": {"neck": {"lateral": 25}, "head": {"lateral": 15}},
        "arms pushed forward": {"l_shoulder": {"flexion": 90}, "r_shoulder": {"flexion": 90}, "chest": {"flexion": 20}},
        "arm forward with axial rotation (singular)": {"l_shoulder": {"flexion": 90, "abduction": 30, "rotation": -50}},
        "arms overhead, either way": {"l_shoulder": {"flexion": 180}, "r_shoulder": {"abduction": 180}},
        "hands on hips": {"l_shoulder": {"abduction": 39, "rotation": -90}, "l_elbow": {"flexion": 78}},
        "side bend": {
            "pelvis": {"lateral": 8}, "spine": {"lateral": 18}, "chest": {"lateral": 12},
            "r_shoulder": {"flexion": 180, "abduction": -20},
        },
        "low lunge": {"l_hip": {"flexion": 90}, "l_knee": {"flexion": 90}, "r_hip": {"flexion": -30}, "r_knee": {"flexion": 20}},
        "quadriceps stretch": {"r_knee": {"flexion": 150}, "r_hip": {"flexion": -10}},
        "forward fold": {
            "pelvis": {"flexion": 80}, "spine": {"flexion": 45}, "chest": {"flexion": 25},
            "l_hip": {"flexion": 80}, "r_hip": {"flexion": 80},
        },
        "wide stance": {"l_hip": {"abduction": 30}, "r_hip": {"abduction": 30}},
        "hand behind the neck": HAND_BEHIND_NECK,
    }
    for name, spec in poses.items():
        pose = pose_from_spec(spec)
        assert limit_violations(pose) == {}, name
        assert limit_violations(mirror_pose(pose)) == {}, name
        assert np.array_equal(clamp_pose(pose).quat, pose.quat), name


def test_shoulder_flexion_past_overhead_is_what_hands_behind_the_neck_needs():
    # The reason the shoulder's flexion range runs to 225: the upper arm points up and 27 degrees back.
    lm, _ = pose_landmarks(pose_from_spec(HAND_BEHIND_NECK).quat)
    wrist = lm[LANDMARK_INDEX["l_wrist"]] - lm[LANDMARK_INDEX["neck"]]
    assert wrist[2] < -0.04 and abs(wrist[0]) < 0.06 and 0.0 < wrist[1] < 0.10  # behind the neck, near the midline
    elbow = lm[LANDMARK_INDEX["l_elbow"]] - lm[LANDMARK_INDEX["l_shoulder"]]
    assert elbow[1] > 0.14 and elbow[2] < -0.05  # elbow up and back
    # With the clinical 180 as the stop the same pose would be flagged, in every description of it.
    clinical = copy.deepcopy(JOINT_LIMITS)
    clinical["l_shoulder"]["flexion"] = clinical["r_shoulder"]["flexion"] = (-60.0, 180.0)
    violations = limit_violations(pose_from_spec(HAND_BEHIND_NECK), clinical)
    assert set(violations) == {"l_shoulder"} and sum(abs(v) for v in violations["l_shoulder"].values()) > 20.0


# ---------------------------------------------------------------------------------------------------- limit detection
@pytest.mark.parametrize("joint, angle", SINGLE_ANGLE_CASES)
def test_single_angle_beyond_its_limit_is_reported_and_clamped(joint, angle):
    lo, hi = JOINT_LIMITS[joint][angle]
    for value, expected, limit in ((hi + 12.0, 12.0, hi), (lo - 7.0, -7.0, lo)):
        pose = pose_from_spec({joint: {angle: value}})
        violations = limit_violations(pose)
        assert set(violations) == {joint} and set(violations[joint]) == {angle}, violations
        assert violations[joint][angle] == pytest.approx(expected, abs=1e-3)
        assert soft_limit_cost(pose) == pytest.approx(math.radians(expected) ** 2, rel=1e-3)
        clamped = clamp_pose(pose)
        assert limit_violations(clamped) == {}
        j = JOINT_INDEX[joint]
        assert float(pose_distance(clamped.quat, pose_from_spec({joint: {angle: limit}}).quat)[j]) < 1e-6  # at the limit
        others = np.arange(NUM_JOINTS) != j
        assert np.array_equal(clamped.quat[others], pose.quat[others])


def test_several_violations_at_once():
    pose = pose_from_spec({
        "l_knee": {"flexion": -20}, "r_elbow": {"flexion": 170, "pronation": 10}, "neck": {"lateral": 50, "flexion": 10},
        "l_shoulder": {"flexion": -95}, "r_ankle": {"dorsiflexion": 10},
    })
    violations = limit_violations(pose)
    assert set(violations) == {"l_knee", "r_elbow", "neck", "l_shoulder"}
    assert violations["l_knee"] == pytest.approx({"flexion": -20.0}, abs=1e-3)
    assert violations["r_elbow"] == pytest.approx({"flexion": 20.0}, abs=1e-3)
    assert violations["neck"] == pytest.approx({"lateral": 20.0}, abs=1e-3)
    assert violations["l_shoulder"] == pytest.approx({"flexion": -35.0}, abs=1e-3)
    assert all(isinstance(v, float) for per_joint in violations.values() for v in per_joint.values())
    clamped = clamp_pose(pose)
    back = {j: from_quat(j, clamped.quat[JOINT_INDEX[j]]) for j in ("l_knee", "r_elbow", "neck", "l_shoulder", "r_ankle")}
    assert back["l_knee"]["flexion"] == pytest.approx(0.0, abs=1e-3)
    assert back["r_elbow"] == pytest.approx({"flexion": 150.0, "pronation": 10.0}, abs=1e-3)  # in-range angle kept
    assert back["neck"] == pytest.approx({"flexion": 10.0, "lateral": 30.0, "twist": 0.0}, abs=1e-3)
    assert back["l_shoulder"] == pytest.approx({"flexion": -60.0, "abduction": 0.0, "rotation": 0.0}, abs=1e-3)
    assert np.array_equal(clamped.quat[JOINT_INDEX["r_ankle"]], pose.quat[JOINT_INDEX["r_ankle"]])
    # Tolerance and input checks.
    assert limit_violations(pose, tol_deg=25.0) == {"l_shoulder": pytest.approx({"flexion": -35.0}, abs=1e-3)}
    assert limit_violations(pose.quat) == violations
    with pytest.raises(ValueError):
        limit_violations(np.stack([pose.quat, pose.quat]))
    with pytest.raises(ValueError):
        clamp_pose(Pose(np.stack([pose.quat, pose.quat])))


def test_degrees_of_freedom_a_joint_lacks_are_locked():
    pose = Pose.rest()
    j = JOINT_INDEX["l_knee"]
    pose.quat[j] = qmul(q_from_axis_angle(X, math.radians(40.0)), q_from_axis_angle(Z, math.radians(15.0)))
    assert limit_violations(pose) == {"l_knee": pytest.approx({"residual_z": 15.0}, abs=1e-3)}
    assert soft_limit_cost(pose) == pytest.approx(math.radians(15.0) ** 2, rel=1e-3)
    clamped = clamp_pose(pose)
    assert residual_deg("l_knee", clamped.quat[j]) < 1e-3  # a pure hinge again
    assert from_quat("l_knee", clamped.quat[j])["flexion"] == pytest.approx(40.0, abs=1e-3)  # the bend itself survives
    assert limit_violations(clamped) == {}
    junk = Pose.rest()
    junk.quat[JOINT_INDEX["l_toe"]] = to_quat("spine", flexion=120)  # end joints carry no rotation: never a violation
    assert limit_violations(junk) == {} and np.array_equal(clamp_pose(junk).quat, junk.quat)


def test_box_limits_are_independent_per_angle():
    # Known property of a per-angle box, pinned so that nobody mistakes it for a bug: a hanging arm rotated 102 degrees
    # is the same rotation as abduction 180, flexion 180, rotation -78, each of which is inside its own range.
    pose = pose_from_spec({"l_shoulder": {"rotation": 102}})
    same = pose_from_spec({"l_shoulder": {"abduction": 180, "flexion": 180, "rotation": -78}})
    assert float(pose_distance(pose, same).max()) < 1e-5
    assert limit_violations(pose) == {}
    # The hip has no such loophole: its abduction range stops far short of 180.
    assert limit_violations(pose_from_spec({"l_hip": {"rotation": 57}})) == {"l_hip": pytest.approx({"rotation": 12.0}, abs=1e-3)}
    # With the thigh pointing exactly forward, abduction and rotation are one spin and their ranges add up:
    # rotation 80 is 35 beyond its own range, but only 5 remain once abduction (-30) has absorbed its share.
    forward = pose_from_spec({"l_hip": {"flexion": 90, "rotation": 80}})
    assert limit_violations(forward) == {"l_hip": pytest.approx({"abduction": -5.0}, abs=1e-3)}
    clamped = clamp_pose(forward)
    assert limit_violations(clamped) == {} and float(pose_distance(clamped, forward).max()) == pytest.approx(math.radians(5.0), abs=1e-4)


# ----------------------------------------------------------------------------------- shoulders and hips, both readings
def test_flexed_ball_joints_are_judged_by_their_deviation_from_the_sagittal_plane():
    # Thigh lifted to horizontal with the knee 6 degrees out - an ordinary knee raise, produced by direction-based
    # posing. Its normative angles are huge because the limb points along the pole of that chart ...
    knee_raise = pose_from_directions({"l_hip": [0.1, 0.02, 0.995], "r_hip": [-0.1, 0.02, 0.995]})
    normative = from_quat("l_hip", knee_raise.quat[JOINT_INDEX["l_hip"]])
    assert abs(normative["abduction"]) > 60.0 and abs(normative["rotation"]) > 60.0
    # ... but it is inside the limits, and clamping leaves it alone.
    assert limit_violations(knee_raise) == {}
    assert np.array_equal(clamp_pose(knee_raise).quat, knee_raise.quat)
    # Deep wide squat: thighs 37 degrees out of the sagittal plane, inside the 45 degree abduction range.
    squat = pose_from_directions({"l_hip": [0.6, -0.2, 0.77], "r_hip": [-0.6, -0.2, 0.77]})
    assert limit_violations(squat) == {}
    # Arm across the chest at shoulder height, 40 degrees past straight forward (cross-body stretch).
    across = pose_from_directions({"l_shoulder": [-math.sin(math.radians(40)), 0.0, math.cos(math.radians(40))]})
    assert limit_violations(across) == {}
    # A frontal-plane split is outside in either reading, by the same amount.
    split = pose_from_spec({"l_hip": {"abduction": 80}})
    assert limit_violations(split) == {"l_hip": pytest.approx({"abduction": 35.0}, abs=1e-3)}
    # Thigh horizontal and 70 degrees out (flex 90, then abduct 70): 25 beyond the abduction range, measured as the
    # deviation from the sagittal plane. The normative reading would call this abduction 90.
    wide = Pose.rest()
    wide.quat[JOINT_INDEX["r_hip"]] = qmul(q_from_axis_angle(X, math.radians(-90.0)), q_from_axis_angle(Z, math.radians(-70.0)))
    assert limit_violations(wide) == {"r_hip": pytest.approx({"abduction": 25.0}, abs=1e-3)}
    clamped = clamp_pose(wide)
    assert limit_violations(clamped) == {}
    assert np.array_equal(clamp_pose(clamped).quat, clamped.quat)
    # The clamp pulled the thigh in to 45 degrees and kept it horizontal.
    pos, _ = forward_kinematics(clamped.quat)
    d = pos[JOINT_INDEX["r_knee"]] - pos[JOINT_INDEX["r_hip"]]
    d = d / np.linalg.norm(d)
    assert math.degrees(math.asin(-float(d[0]))) == pytest.approx(45.0, abs=1e-2) and abs(float(d[1])) < 1e-4


def test_singular_configurations_use_the_whole_family():
    # Arm straight forward: abduction and rotation are one spin. (abduction -60, rotation 0) is how from_quat reports
    # the pose below, and -60 is outside the abduction range, yet the pose was authored inside the limits.
    pose = pose_from_spec({"r_shoulder": {"flexion": 90, "abduction": 20, "rotation": 80}})
    reported = from_quat("r_shoulder", pose.quat[JOINT_INDEX["r_shoulder"]])
    assert reported["rotation"] == 0.0 and reported["abduction"] == pytest.approx(-60.0, abs=1e-3)
    assert limit_violations(pose) == {}
    assert np.array_equal(clamp_pose(pose).quat, pose.quat)


# ------------------------------------------------------------------------------------------------------------ clamping
def test_clamp_pose_is_idempotent_and_ends_inside_the_limits():
    rng = np.random.default_rng(32)
    for _ in range(40):
        pose = random_wild_pose(rng)
        snapshot = pose.quat.copy()
        once = clamp_pose(pose)
        assert np.array_equal(pose.quat, snapshot)  # input untouched
        assert once.quat.dtype == np.float32 and np.allclose(np.linalg.norm(once.quat, axis=-1), 1.0, atol=1e-6)
        assert limit_violations(once) == {}
        twice = clamp_pose(once)
        assert np.array_equal(twice.quat, once.quat)
        assert soft_limit_cost(once) < 1e-9
        # Clamping never increases the penalty and never moves a joint that was already fine.
        fine = [JOINT_INDEX[j] for j in ANGLE_NAMES if j not in limit_violations(pose)]
        assert np.array_equal(once.quat[fine], pose.quat[fine])
        ends = [JOINT_INDEX[j] for j in END_JOINTS]
        assert np.array_equal(once.quat[ends], pose.quat[ends])


def test_clamp_pose_options():
    pose = pose_from_spec({"l_knee": {"flexion": 170}, "r_knee": {"flexion": 170}, "spine": {"twist": 40}})
    only = clamp_pose(pose, joints=["l_knee"])
    assert set(limit_violations(only)) == {"r_knee", "spine"}
    assert from_quat("l_knee", only.quat[JOINT_INDEX["l_knee"]])["flexion"] == pytest.approx(150.0, abs=1e-3)
    assert np.array_equal(clamp_pose(pose, joints=[]).quat, pose.quat)
    with pytest.raises(ValueError):
        clamp_pose(pose, joints=["l_toe"])
    # A custom table replaces the default one.
    tight = copy.deepcopy(JOINT_LIMITS)
    tight["l_knee"]["flexion"] = (0.0, 90.0)
    assert from_quat("l_knee", clamp_pose(pose, tight).quat[JOINT_INDEX["l_knee"]])["flexion"] == pytest.approx(90.0, abs=1e-3)
    assert limit_violations(pose, tight)["l_knee"]["flexion"] == pytest.approx(80.0, abs=1e-3)
    # A larger tolerance leaves small excursions alone.
    slightly = pose_from_spec({"l_knee": {"flexion": 150.5}})
    assert np.array_equal(clamp_pose(slightly, tol_deg=1.0).quat, slightly.quat)
    assert not np.array_equal(clamp_pose(slightly).quat, slightly.quat)
    assert NOISE_DEG == pytest.approx(1e-3)
    # The clamped quaternion keeps the sign of the input, so a small correction is a small change in numbers.
    negative = Pose(-pose.quat)
    assert float(np.sum(clamp_pose(negative).quat[JOINT_INDEX["l_knee"]] * negative.quat[JOINT_INDEX["l_knee"]])) > 0.9


# ----------------------------------------------------------------------------------------------------------- soft cost
def test_soft_limit_cost_values_margin_and_batch():
    assert soft_limit_cost(Pose.rest()) == 0.0 and isinstance(soft_limit_cost(Pose.rest()), float)
    a = pose_from_spec({"l_knee": {"flexion": 160}})  # 10 beyond
    b = pose_from_spec({"r_elbow": {"flexion": -30}})  # 30 beyond
    both = pose_from_spec({"l_knee": {"flexion": 160}, "r_elbow": {"flexion": -30}})
    assert soft_limit_cost(a) == pytest.approx(math.radians(10) ** 2, rel=1e-4)
    assert soft_limit_cost(b) == pytest.approx(math.radians(30) ** 2, rel=1e-4)
    assert soft_limit_cost(both) == pytest.approx(soft_limit_cost(a) + soft_limit_cost(b), rel=1e-6)  # additive
    # Zero up to the limit, then growing smoothly and monotonically.
    values = [soft_limit_cost(pose_from_spec({"l_knee": {"flexion": f}})) for f in (140, 149.9, 150.0, 150.5, 151, 155, 170)]
    assert values[0] == values[1] == 0.0 and values[2] < 1e-12
    assert all(x < y for x, y in zip(values[2:], values[3:]))
    assert values[3] == pytest.approx(math.radians(0.5) ** 2, rel=1e-2)
    # A margin starts the penalty before the limit ...
    near = pose_from_spec({"l_knee": {"flexion": 145}})
    assert soft_limit_cost(near) == 0.0
    assert soft_limit_cost(near, margin_deg=10.0) == pytest.approx(math.radians(5) ** 2, rel=1e-4)
    # ... but never penalises the rest position, although straight knees and elbows sit exactly on a limit and some
    # ranges (spine twist +-10) are no wider than the margin.
    assert soft_limit_cost(Pose.rest(), margin_deg=10.0) == 0.0
    assert soft_limit_cost(Pose.rest(), margin_deg=500.0) == 0.0
    assert soft_limit_cost(pose_from_spec({"spine": {"twist": 6}}), margin_deg=10.0) == pytest.approx(math.radians(6) ** 2, rel=1e-4)
    assert soft_limit_cost(pose_from_spec({"neck": {"lateral": -25}}), margin_deg=10.0) == pytest.approx(math.radians(5) ** 2, rel=1e-4)
    with pytest.raises(ValueError):
        soft_limit_cost(near, margin_deg=-1.0)
    # Batches and custom tables.
    batch = soft_limit_cost(np.stack([Pose.rest().quat, a.quat, both.quat]))
    assert isinstance(batch, np.ndarray) and batch.shape == (3,)
    assert np.allclose(batch, [0.0, soft_limit_cost(a), soft_limit_cost(both)], rtol=1e-6, atol=1e-15)
    tight = copy.deepcopy(JOINT_LIMITS)
    tight["l_knee"]["flexion"] = (0.0, 100.0)
    assert soft_limit_cost(a, tight) == pytest.approx(math.radians(60) ** 2, rel=1e-4)
    with pytest.raises(ValueError):
        soft_limit_cost(np.zeros((3, 4)))
