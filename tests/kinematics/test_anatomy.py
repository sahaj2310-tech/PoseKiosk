"""Anatomical angles <-> joint quaternions: normative formulas, anatomical directions, symmetry, round trips, specs."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from posekiosk.core.rot import q_from_axis_angle, q_mirror_x, qmul
from posekiosk.core.skeleton_def import END_JOINTS, JOINT_INDEX, JOINT_NAMES, LANDMARK_INDEX, LANDMARK_MIRROR, NUM_JOINTS
from posekiosk.core.types import Pose
from posekiosk.kinematics.anatomy import (
    ANGLE_NAMES,
    MIDLINE_ODD_ANGLES,
    SLOT_NAMES,
    compose_pose,
    decompose_pose,
    from_quat,
    mirror_spec,
    pose_from_spec,
    residual_deg,
    spec_from_pose,
    to_quat,
)
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.kinematics.poseops import mirror_pose, pose_distance

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
TRUNK = ("pelvis", "spine", "chest", "neck", "head")
UPPER_ARM, FOREARM, HAND, THIGH, SHIN = 0.186, 0.146, 0.055, 0.245, 0.246


def R(axis: np.ndarray, deg: float) -> np.ndarray:
    return q_from_axis_angle(axis, math.radians(deg))


def chain(*quats: np.ndarray) -> np.ndarray:
    out = quats[0]
    for q in quats[1:]:
        out = qmul(out, q)
    return out


def same_rotation_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    w = abs(float(a @ b))
    v = a[0] * b[1:] - b[0] * a[1:] - np.cross(a[1:], b[1:])
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(v)), w))


def landmarks(spec: dict) -> np.ndarray:
    return pose_landmarks(pose_from_spec(spec).quat)[0]


def vec(lm: np.ndarray, a: str, b: str) -> np.ndarray:
    """Vector from landmark ``a`` to landmark ``b`` (independent of grounding)."""
    return lm[LANDMARK_INDEX[b]] - lm[LANDMARK_INDEX[a]]


def random_spec(rng: np.random.Generator, with_q: bool = True, span: float = 80.0) -> dict:
    spec: dict = {}
    for joint, names in ANGLE_NAMES.items():
        if rng.random() < 0.35:
            continue
        if with_q and rng.random() < 0.2:
            q = rng.normal(size=4)
            spec[joint] = {"q": [float(v) for v in q / np.linalg.norm(q)]}
        else:
            spec[joint] = {n: float(rng.uniform(-span, span)) for n in names if rng.random() < 0.8}
    return spec


# ------------------------------------------------------------------------------------------------------------- tables
def test_angle_names_cover_exactly_the_articulated_joints():
    assert set(ANGLE_NAMES) == set(JOINT_NAMES) - END_JOINTS
    for joint in TRUNK:
        assert ANGLE_NAMES[joint] == ("flexion", "lateral", "twist")
    for side in "lr":
        assert ANGLE_NAMES[f"{side}_shoulder"] == ANGLE_NAMES[f"{side}_hip"] == ("flexion", "abduction", "rotation")
        assert ANGLE_NAMES[f"{side}_elbow"] == ("flexion", "pronation")
        assert ANGLE_NAMES[f"{side}_knee"] == ("flexion",)
        assert ANGLE_NAMES[f"{side}_ankle"] == ("dorsiflexion", "inversion")
        assert ANGLE_NAMES[f"{side}_wrist"] == ("flexion", "deviation")
        assert ANGLE_NAMES[f"{side}_clavicle"] == ("elevation", "protraction")
    assert len(SLOT_NAMES) == NUM_JOINTS
    for joint, names in ANGLE_NAMES.items():
        slots = SLOT_NAMES[JOINT_INDEX[joint]]
        assert set(names) <= set(slots) and len(set(slots)) == 3
        assert all(s in names or s.startswith("residual_") for s in slots)


# ------------------------------------------------------------------------------------------------- normative formulas
def test_to_quat_matches_the_normative_products():
    f, a, r = 35.0, 20.0, -15.0
    cases = [
        (to_quat("spine", flexion=f, lateral=a, twist=r), chain(R(X, f), R(Z, -a), R(Y, r))),
        (to_quat("head", flexion=f, lateral=a, twist=r), chain(R(X, f), R(Z, -a), R(Y, r))),
        (to_quat("l_shoulder", flexion=f, abduction=a, rotation=r), chain(R(Z, a), R(X, -f), R(Y, r))),
        (to_quat("r_shoulder", flexion=f, abduction=a, rotation=r), chain(R(Z, -a), R(X, -f), R(Y, -r))),
        (to_quat("l_hip", flexion=f, abduction=a, rotation=r), chain(R(Z, a), R(X, -f), R(Y, r))),
        (to_quat("r_hip", flexion=f, abduction=a, rotation=r), chain(R(Z, -a), R(X, -f), R(Y, -r))),
        (to_quat("l_elbow", flexion=f, pronation=a), chain(R(X, -f), R(Y, -a))),
        (to_quat("r_elbow", flexion=f, pronation=a), chain(R(X, -f), R(Y, a))),
        (to_quat("l_knee", flexion=f), R(X, f)),
        (to_quat("r_knee", flexion=f), R(X, f)),
        (to_quat("l_ankle", dorsiflexion=f, inversion=a), chain(R(X, -f), R(Z, -a))),
        (to_quat("r_ankle", dorsiflexion=f, inversion=a), chain(R(X, -f), R(Z, a))),
        (to_quat("l_wrist", flexion=f, deviation=a), chain(R(Z, -f), R(X, -a))),
        (to_quat("r_wrist", flexion=f, deviation=a), chain(R(Z, f), R(X, -a))),
        (to_quat("l_clavicle", elevation=f, protraction=a), chain(R(Z, f), R(Y, -a))),
        (to_quat("r_clavicle", elevation=f, protraction=a), chain(R(Z, -f), R(Y, a))),
    ]
    for got, want in cases:
        assert got.dtype == np.float32 and got.shape == (4,)
        assert same_rotation_deg(got, want) < 1e-4


def test_to_quat_defaults_broadcasting_and_canonical_sign():
    assert np.array_equal(to_quat("l_knee"), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    grid = to_quat("l_shoulder", flexion=np.linspace(-170, 170, 9)[:, None], abduction=np.array([0.0, 45.0, 170.0]))
    assert grid.shape == (9, 3, 4) and grid.dtype == np.float32
    assert np.allclose(np.linalg.norm(grid, axis=-1), 1.0, atol=1e-6) and np.all(grid[..., 0] >= 0.0)
    assert np.allclose(grid[2, 1], to_quat("l_shoulder", flexion=-85.0, abduction=45.0), atol=1e-7)


@pytest.mark.parametrize(
    "joint, kwargs",
    [("nose", {}), ("l_toe", {}), ("l_knee", {"abduction": 5}), ("spine", {"flexion": float("nan")}), ("head_top", {"flexion": 1})],
)
def test_to_quat_rejects_bad_input(joint, kwargs):
    with pytest.raises(ValueError):
        to_quat(joint, **kwargs)


# ---------------------------------------------------------------------------- every angle moves the body the right way
@pytest.mark.parametrize("joint", TRUNK)
def test_trunk_angles_move_the_head_as_named(joint):
    up = vec(landmarks({}), "pelvis", "head_top")
    assert vec(landmarks({joint: {"flexion": 20}}), "pelvis", "head_top")[2] > up[2] + 0.02  # bends forward
    assert vec(landmarks({joint: {"flexion": -20}}), "pelvis", "head_top")[2] < up[2] - 0.02
    assert vec(landmarks({joint: {"lateral": 20}}), "pelvis", "head_top")[0] > 0.02  # toward the person's left (+X)
    assert vec(landmarks({joint: {"lateral": -20}}), "pelvis", "head_top")[0] < -0.02
    assert vec(landmarks({joint: {"twist": 30}}), "ear_mid", "nose")[0] > 0.02  # face turns toward the left
    assert vec(landmarks({joint: {"twist": -30}}), "ear_mid", "nose")[0] < -0.02
    # Twist never changes the direction of the bone that leaves the joint: the head top stays above the pelvis.
    assert np.allclose(vec(landmarks({joint: {"twist": 30}}), "pelvis", "head_top"), up, atol=1e-5)


def test_head_flexion_lowers_the_chin_and_chest_twist_turns_the_shoulders():
    assert vec(landmarks({"head": {"flexion": 25}}), "ear_mid", "nose")[1] < vec(landmarks({}), "ear_mid", "nose")[1] - 0.01
    line = vec(landmarks({"chest": {"twist": 30}}), "r_shoulder", "l_shoulder")
    assert line[2] < -0.05  # turning left takes the left shoulder back
    assert abs(vec(landmarks({"chest": {"twist": 30}}), "r_hip", "l_hip")[2]) < 1e-6  # the pelvis does not follow


@pytest.mark.parametrize("side, out", [("l", 1.0), ("r", -1.0)])
def test_shoulder_angles(side, out):
    sh, el, wr = f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"
    arm = UPPER_ARM + FOREARM
    assert np.allclose(vec(landmarks({sh: {"flexion": 90}}), sh, wr), [0, 0, arm], atol=1e-5)  # forward
    assert np.allclose(vec(landmarks({sh: {"flexion": 180}}), sh, wr), [0, arm, 0], atol=1e-5)  # and up
    assert np.allclose(vec(landmarks({sh: {"flexion": -30}}), sh, wr), [0, -arm * math.cos(math.radians(30)), -arm / 2], atol=1e-5)
    assert np.allclose(vec(landmarks({sh: {"abduction": 90}}), sh, wr), [out * arm, 0, 0], atol=1e-5)  # away sideways
    assert vec(landmarks({sh: {"abduction": -20}}), sh, wr)[0] * out < -0.05  # adduction crosses the midline side
    # Rotation spins the arm about its own axis: a straight arm does not move ...
    assert np.allclose(vec(landmarks({sh: {"rotation": 60}}), sh, wr), [0, -arm, 0], atol=1e-5)
    # ... and with the elbow bent 90 (forearm forward) external rotation carries the hand outward.
    ext = vec(landmarks({sh: {"rotation": 90}, el: {"flexion": 90}}), el, wr)
    assert np.allclose(ext, [out * FOREARM, 0, 0], atol=1e-5)
    inn = vec(landmarks({sh: {"rotation": -45}, el: {"flexion": 90}}), el, wr)
    assert inn[0] * out < -0.05 and inn[2] > 0.05


@pytest.mark.parametrize("side, out", [("l", 1.0), ("r", -1.0)])
def test_elbow_and_wrist_angles(side, out):
    el, wr, hand = f"{side}_elbow", f"{side}_wrist", f"{side}_hand"
    assert np.allclose(vec(landmarks({el: {"flexion": 90}}), el, wr), [0, 0, FOREARM], atol=1e-5)  # forearm forward
    assert vec(landmarks({el: {"flexion": 135}}), el, wr)[1] > 0.05  # ... and up
    # Wrist: flexion is palm-ward. At rest the palm faces the thigh, so the hand tips toward the midline.
    assert np.allclose(vec(landmarks({wr: {"flexion": 90}}), wr, hand), [-out * HAND, 0, 0], atol=1e-5)
    assert vec(landmarks({wr: {"flexion": -40}}), wr, hand)[0] * out > 0.02  # extension: away from the midline
    # Deviation + is radial, toward the thumb, which points forward at rest.
    assert np.allclose(vec(landmarks({wr: {"deviation": 90}}), wr, hand), [0, 0, HAND], atol=1e-5)
    assert vec(landmarks({wr: {"deviation": -30}}), wr, hand)[2] < -0.02
    # Pronation turns the palm backward on a hanging arm (so palm-ward flexion points back), supination forward.
    assert np.allclose(vec(landmarks({el: {"pronation": 90}, wr: {"flexion": 90}}), wr, hand), [0, 0, -HAND], atol=1e-5)
    assert np.allclose(vec(landmarks({el: {"pronation": -90}, wr: {"flexion": 90}}), wr, hand), [0, 0, HAND], atol=1e-5)
    # With the elbow bent 90, full pronation turns the palm to the floor.
    assert np.allclose(vec(landmarks({el: {"flexion": 90, "pronation": 90}, wr: {"flexion": 90}}), wr, hand), [0, -HAND, 0], atol=1e-5)
    # Pronation alone moves neither the forearm nor a straight hand.
    assert np.allclose(vec(landmarks({el: {"pronation": 70}}), el, hand), [0, -(FOREARM + HAND), 0], atol=1e-5)


@pytest.mark.parametrize("side, out", [("l", 1.0), ("r", -1.0)])
def test_clavicle_angles(side, out):
    cl, sh = f"{side}_clavicle", f"{side}_shoulder"
    rest = vec(landmarks({}), "neck", sh)
    up = vec(landmarks({cl: {"elevation": 20}}), "neck", sh)
    assert up[1] > rest[1] + 0.02 and abs(up[2]) < 1e-6  # shrug: the shoulder rises
    assert vec(landmarks({cl: {"elevation": -10}}), "neck", sh)[1] < rest[1] - 0.01
    fwd = vec(landmarks({cl: {"protraction": 20}}), "neck", sh)
    assert fwd[2] > 0.02 and abs(fwd[1] - rest[1]) < 1e-6  # protraction: the shoulder moves forward, same height
    assert vec(landmarks({cl: {"protraction": -20}}), "neck", sh)[2] < -0.02
    assert rest[0] * out > 0.05


@pytest.mark.parametrize("side, out", [("l", 1.0), ("r", -1.0)])
def test_hip_and_knee_angles(side, out):
    hip, knee, ankle = f"{side}_hip", f"{side}_knee", f"{side}_ankle"
    heel, toe = f"{side}_heel", f"{side}_big_toe"
    assert np.allclose(vec(landmarks({hip: {"flexion": 90}}), hip, knee), [0, 0, THIGH], atol=1e-5)  # thigh forward
    assert vec(landmarks({hip: {"flexion": 120}}), hip, knee)[1] > 0.1  # ... and up
    assert vec(landmarks({hip: {"flexion": -20}}), hip, knee)[2] < -0.05
    wide = vec(landmarks({hip: {"abduction": 30}}), hip, knee)
    assert np.allclose(wide, [out * THIGH * 0.5, -THIGH * math.cos(math.radians(30)), 0], atol=1e-5)  # away from midline
    assert vec(landmarks({hip: {"abduction": -15}}), hip, knee)[0] * out < -0.03
    # External rotation turns the toes outward and leaves the thigh where it was.
    turned = landmarks({hip: {"rotation": 30}})
    foot = vec(turned, heel, toe)
    assert foot[0] * out > 0.05 and np.allclose(vec(turned, hip, knee), [0, -THIGH, 0], atol=1e-5)
    assert vec(landmarks({hip: {"rotation": -30}}), heel, toe)[0] * out < -0.05
    # Knee flexion brings the heel toward the buttock: the shin swings back and up, on both sides alike.
    assert np.allclose(vec(landmarks({knee: {"flexion": 90}}), knee, ankle), [0, 0, -SHIN], atol=1e-5)
    assert vec(landmarks({knee: {"flexion": 135}}), knee, ankle)[1] > 0.1


@pytest.mark.parametrize("side, out", [("l", 1.0), ("r", -1.0)])
def test_ankle_angles(side, out):
    ankle, heel = f"{side}_ankle", f"{side}_heel"
    big, small = f"{side}_big_toe", f"{side}_small_toe"
    assert abs(vec(landmarks({}), heel, big)[1]) < 1e-6
    assert vec(landmarks({ankle: {"dorsiflexion": 20}}), heel, big)[1] > 0.04  # toes up
    assert vec(landmarks({ankle: {"dorsiflexion": -30}}), heel, big)[1] < -0.06  # plantarflexion: toes down
    inv = landmarks({ankle: {"inversion": 25}})
    assert vec(inv, small, big)[1] > 0.01  # inner border lifts: the sole turns toward the midline
    assert vec(inv, ankle, heel)[0] * out < -0.01  # the sole swings toward the midline under the ankle
    assert vec(landmarks({ankle: {"inversion": -15}}), small, big)[1] < -0.005


# ----------------------------------------------------------------------------------------------------------- symmetry
def test_identical_numbers_left_and_right_are_mirror_images():
    rng = np.random.default_rng(11)
    for joint, names in ANGLE_NAMES.items():
        if not joint.startswith("l_"):
            continue
        for _ in range(20):
            angles = {n: float(rng.uniform(-170, 170)) for n in names}
            left = to_quat(joint, **angles)
            right = to_quat("r_" + joint[2:], **angles)
            assert same_rotation_deg(q_mirror_x(left), right) < 1e-4


def test_mirror_spec_commutes_with_mirror_pose():
    rng = np.random.default_rng(12)
    flip = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    for _ in range(40):
        spec = random_spec(rng, span=170.0)
        a = pose_from_spec(mirror_spec(spec))
        b = mirror_pose(pose_from_spec(spec))
        assert float(pose_distance(a, b).max()) < math.radians(1e-3)
        lm = pose_landmarks(pose_from_spec(spec).quat)[0]
        assert np.allclose(pose_landmarks(a.quat)[0], lm[list(LANDMARK_MIRROR)] * flip, atol=2e-5)


def test_mirror_spec_rules_and_involution():
    spec = {
        "neck": {"flexion": 10, "lateral": 25, "twist": -40},
        "l_shoulder": {"flexion": 90, "abduction": 20, "rotation": 5},
        "r_knee": {"flexion": 60},
        "l_hip": {"q": [0.9, 0.1, 0.3, -0.2]},
    }
    snapshot = copy.deepcopy(spec)
    mirrored = mirror_spec(spec)
    assert spec == snapshot  # input untouched
    assert mirrored["neck"] == {"flexion": 10, "lateral": -25, "twist": 40}
    assert mirrored["r_shoulder"] == spec["l_shoulder"] and mirrored["l_knee"] == spec["r_knee"]
    assert mirrored["r_hip"] == {"q": [0.9, 0.1, -0.3, 0.2]}
    assert set(mirrored) == {"neck", "r_shoulder", "l_knee", "r_hip"}
    assert mirror_spec(mirrored) == spec
    assert MIDLINE_ODD_ANGLES == {"lateral", "twist"}
    with pytest.raises(ValueError):
        mirror_spec({"head_top": {"flexion": 1}})


# -------------------------------------------------------------------------------------------------------- round trips
def test_round_trip_angles_away_from_singularities():
    rng = np.random.default_rng(13)
    for joint, names in ANGLE_NAMES.items():
        slots = SLOT_NAMES[JOINT_INDEX[joint]]
        for _ in range(150):
            angles = {}
            for name in names:
                slot = slots.index(name)
                value = float(rng.uniform(-175, 175)) if slot < 2 else float(rng.uniform(-85, 85))
                if slot == 1 and abs(abs(value) - 90.0) < 3.0:
                    value = 40.0  # stay clear of the singular middle angle
                angles[name] = value
            back = from_quat(joint, to_quat(joint, **angles))
            assert set(back) == set(names)
            for name in names:
                assert abs(back[name] - angles[name]) < 2e-3, (joint, angles, back)


def test_round_trip_quaternions_for_three_angle_joints():
    rng = np.random.default_rng(14)
    for joint, names in ANGLE_NAMES.items():
        if len(names) < 3:
            continue
        for _ in range(150):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            angles = from_quat(joint, q)
            assert all(-180.0 < v <= 180.0 for v in angles.values())
            assert abs(angles[SLOT_NAMES[JOINT_INDEX[joint]][2]]) <= 90.0 + 1e-6  # smaller twist of the two solutions
            assert same_rotation_deg(to_quat(joint, **angles), q) < 5e-3
            assert same_rotation_deg(to_quat(joint, **from_quat(joint, -3.0 * q)), q) < 5e-3  # sign and scale free


def test_solution_with_the_smaller_twist_is_returned():
    q = to_quat("l_shoulder", flexion=30, abduction=20, rotation=140)
    back = from_quat("l_shoulder", q)
    assert abs(back["rotation"] + 40.0) < 1e-3 and abs(back["flexion"] - 150.0) < 1e-3 and abs(back["abduction"] + 160.0) < 1e-3
    assert same_rotation_deg(to_quat("l_shoulder", **back), q) < 1e-3
    # Flexion past 90 with a small rotation comes back as typed, not as its mirror solution.
    back = from_quat("r_hip", to_quat("r_hip", flexion=120, abduction=10, rotation=-20))
    assert np.allclose([back["flexion"], back["abduction"], back["rotation"]], [120, 10, -20], atol=1e-3)
    # Exactly 90 of rotation is a tie; the smaller abduction wins, so common authored values survive.
    back = from_quat("l_shoulder", to_quat("l_shoulder", abduction=90, rotation=90))
    assert np.allclose([back["flexion"], back["abduction"], back["rotation"]], [0, 90, 90], atol=1e-3)
    back = from_quat("l_shoulder", to_quat("l_shoulder", flexion=120, rotation=-90))
    assert np.allclose([back["flexion"], back["abduction"], back["rotation"]], [120, 0, -90], atol=1e-3)


@pytest.mark.parametrize("flexion", [90.0, -90.0])
@pytest.mark.parametrize("joint", ["l_shoulder", "r_shoulder", "l_hip", "r_hip"])
def test_singular_ball_joint_returns_zero_rotation(joint, flexion):
    q = to_quat(joint, flexion=flexion, abduction=30, rotation=-50)
    back = from_quat(joint, q)
    assert back["rotation"] == 0.0 and abs(back["flexion"] - flexion) < 1e-3
    assert same_rotation_deg(to_quat(joint, **back), q) < 2e-3
    # Abduction and rotation merge into one spin about the limb: only their combination is defined.
    expected = 30.0 + 50.0 if flexion > 0 else 30.0 - 50.0
    assert abs(back["abduction"] - expected) < 1e-3


def test_singular_trunk_and_two_angle_joints():
    q = to_quat("chest", flexion=20, lateral=90, twist=35)
    back = from_quat("chest", q)
    assert back["twist"] == 0.0 and abs(back["lateral"] - 90.0) < 1e-3
    assert same_rotation_deg(to_quat("chest", **back), q) < 2e-3
    q = to_quat("l_elbow", flexion=70, pronation=90)
    back = from_quat("l_elbow", q)
    assert np.allclose([back["flexion"], back["pronation"]], [70, 90], atol=1e-3)
    assert residual_deg("l_elbow", q) < 2e-3


def test_awkward_values_reproduce_and_stay_in_range():
    # Half turns, exact and near-singular middle angles, ties: the angles returned always rebuild the rotation and
    # always lie in (-180, 180].
    grid = (-180.0, -90.0005, -90.0, 30.0, 89.999, 90.001, 180.0)
    worst = 0.0
    for joint, names in ANGLE_NAMES.items():
        mesh = np.stack(np.meshgrid(*([grid] * len(names)), indexing="ij"), axis=-1).reshape(-1, len(names))
        quats = to_quat(joint, **{n: mesh[:, c] for c, n in enumerate(names)})
        for q in quats:
            back = from_quat(joint, q)
            assert all(-180.0 < v <= 180.0 for v in back.values()), (joint, back)
            worst = max(worst, same_rotation_deg(to_quat(joint, **back), q))
    assert worst < 2e-3


def test_noise_near_a_singularity_does_not_leak_into_the_angles():
    # 0.001 degrees from the clavicle's singular protraction the unmodelled third angle is pure float noise amplified
    # sixty-thousand-fold; it must be absorbed, not dropped, or the two named angles would misdescribe the rotation.
    for protraction in (89.999, 90.001, -89.999):
        q = to_quat("l_clavicle", elevation=-135, protraction=protraction)
        back = from_quat("l_clavicle", q)
        assert back["protraction"] == pytest.approx(protraction, abs=1e-4)
        assert same_rotation_deg(to_quat("l_clavicle", **back), q) < 1e-3
        assert residual_deg("l_clavicle", q) < 1e-3
    # Angles authored as zero come back as exact zeros, not as 1e-6.
    back = from_quat("l_shoulder", to_quat("l_shoulder", flexion=37.3, abduction=12.9))
    assert back["rotation"] == 0.0
    back = from_quat("neck", to_quat("neck", lateral=25))
    assert back["flexion"] == 0.0 and back["twist"] == 0.0 and back["lateral"] == pytest.approx(25.0, abs=1e-5)
    # A real twist of a hundredth of a degree is kept.
    assert from_quat("l_hip", to_quat("l_hip", flexion=20, rotation=0.01))["rotation"] == pytest.approx(0.01, abs=1e-4)


def test_from_quat_rejects_bad_input():
    with pytest.raises(ValueError):
        from_quat("l_knee", [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        from_quat("l_knee", [0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        from_quat("r_toe", [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        from_quat("l_knee", np.zeros((2, 4)) + [1.0, 0.0, 0.0, 0.0])


def test_residual_measures_what_a_joint_cannot_do():
    assert residual_deg("l_knee", to_quat("l_knee", flexion=80)) < 1e-4
    assert abs(residual_deg("l_knee", R(Z, 20.0)) - 20.0) < 1e-3  # a knee cannot bend sideways
    assert from_quat("l_knee", R(Z, 20.0)) == {"flexion": 0.0}
    assert abs(residual_deg("r_elbow", chain(R(X, -40.0), R(Y, 10.0), R(Z, 12.0))) - 12.0) < 1e-3
    assert residual_deg("spine", chain(R(Z, 33.0), R(X, 21.0), R(Y, -64.0))) < 1e-3  # three angles describe anything


# -------------------------------------------------------------------------------------------------------- whole poses
def test_decompose_pose_matches_from_quat_and_inverts():
    rng = np.random.default_rng(15)
    pose = pose_from_spec(random_spec(rng, with_q=False, span=170.0))
    angles = decompose_pose(pose.quat)
    assert angles.shape == (NUM_JOINTS, 3) and angles.dtype == np.float64
    for joint, names in ANGLE_NAMES.items():
        j = JOINT_INDEX[joint]
        single = from_quat(joint, pose.quat[j])
        for name in names:
            assert angles[j, SLOT_NAMES[j].index(name)] == pytest.approx(single[name], abs=1e-9)
    for joint in END_JOINTS:
        assert np.all(angles[JOINT_INDEX[joint]] == 0.0)
    again = compose_pose(angles)
    assert again.dtype == np.float32 and again.shape == (NUM_JOINTS, 4)
    assert float(pose_distance(pose.quat, again).max()) < math.radians(2e-3)
    batch = np.stack([pose.quat, Pose.rest().quat, mirror_pose(pose).quat])
    assert np.allclose(decompose_pose(batch)[0], angles, atol=1e-9) and np.all(decompose_pose(batch)[1] == 0.0)
    assert compose_pose(decompose_pose(batch)).shape == (3, NUM_JOINTS, 4)
    with pytest.raises(ValueError):
        decompose_pose(np.zeros((5, 4)))
    with pytest.raises(ValueError):
        compose_pose(np.zeros((NUM_JOINTS, 2)))


def box_around(joint: str, **ranges: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full((NUM_JOINTS, 3), -180.0)
    hi = np.full((NUM_JOINTS, 3), 180.0)
    j = JOINT_INDEX[joint]
    for name, (low, high) in ranges.items():
        s = SLOT_NAMES[j].index(name)
        lo[j, s], hi[j, s] = low, high
    return lo, hi


def test_decompose_pose_finds_the_description_inside_a_box():
    j = JOINT_INDEX["l_shoulder"]
    slots = SLOT_NAMES[j]

    def named(angles: np.ndarray) -> dict[str, float]:
        return {n: float(angles[j, slots.index(n)]) for n in slots}

    # 1. The non-canonical branch: rotation 120 is the larger twist, but the only description inside this box.
    pose = pose_from_spec({"l_shoulder": {"abduction": 170, "flexion": 100, "rotation": 120}})
    assert abs(from_quat("l_shoulder", pose.quat[j])["rotation"]) < 90.0
    got = named(decompose_pose(pose.quat, *box_around("l_shoulder", abduction=(150, 180), flexion=(90, 110), rotation=(100, 130))))
    assert np.allclose([got["abduction"], got["flexion"], got["rotation"]], [170, 100, 120], atol=1e-3)
    # 2. Periodic image: flexion 200 instead of -160.
    pose = pose_from_spec({"l_shoulder": {"flexion": 200, "rotation": 10}})
    got = named(decompose_pose(pose.quat, *box_around("l_shoulder", flexion=(150, 225))))
    assert np.allclose([got["abduction"], got["flexion"], got["rotation"]], [0, 200, 10], atol=1e-3)
    # 3. Singular family: at flexion 90 only abduction - rotation (= 80) is defined; the member inside the box with
    #    the smallest rotation is returned and it still reproduces the rotation.
    pose = pose_from_spec({"l_shoulder": {"flexion": 90, "abduction": 30, "rotation": -50}})
    lo, hi = box_around("l_shoulder", abduction=(20, 40), rotation=(-60, -40))
    angles = decompose_pose(pose.quat, lo, hi)
    got = named(angles)
    assert np.allclose([got["abduction"], got["flexion"], got["rotation"]], [40, 90, -40], atol=1e-3)
    assert float(pose_distance(compose_pose(angles), pose.quat).max()) < math.radians(2e-3)
    # 4. Nothing fits: the canonical description wins ties and the excursion is the smallest available.
    lo, hi = box_around("l_shoulder", abduction=(-5, 5), rotation=(-5, 5))
    got = named(decompose_pose(pose.quat, lo, hi))
    assert got["rotation"] == pytest.approx(-5.0, abs=1e-6) and got["abduction"] == pytest.approx(75.0, abs=1e-3)
    with pytest.raises(ValueError):
        decompose_pose(pose.quat, lo)
    with pytest.raises(ValueError):
        decompose_pose(pose.quat, hi, lo)


def test_flexion_first_reading_of_ball_joints():
    f, d, t = 80.0, 25.0, -30.0
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_shoulder"]] = chain(R(X, -f), R(Z, d), R(Y, t))
    pose.quat[JOINT_INDEX["r_hip"]] = chain(R(X, -f), R(Z, -d), R(Y, -t))
    pose.quat[JOINT_INDEX["spine"]] = to_quat("spine", flexion=10, lateral=20, twist=30)
    pose.quat[JOINT_INDEX["l_knee"]] = to_quat("l_knee", flexion=50)
    angles = decompose_pose(pose.quat, flexion_first=True)
    for joint in ("l_shoulder", "r_hip"):
        j = JOINT_INDEX[joint]
        got = {n: angles[j, SLOT_NAMES[j].index(n)] for n in SLOT_NAMES[j]}
        assert np.allclose([got["flexion"], got["abduction"], got["rotation"]], [f, d, t], atol=1e-3)
    # Other joints are read exactly as in the normative order, and the layout is unchanged.
    normative = decompose_pose(pose.quat)
    for joint in ("spine", "l_knee"):
        assert np.allclose(angles[JOINT_INDEX[joint]], normative[JOINT_INDEX[joint]], atol=1e-9)
    assert float(pose_distance(compose_pose(angles, flexion_first=True), pose.quat).max()) < math.radians(2e-3)
    # In this reading abduction is the limb's deviation from the sagittal plane (of the parent, here upright).
    alone = Pose.rest()
    alone.quat[JOINT_INDEX["l_shoulder"]] = pose.quat[JOINT_INDEX["l_shoulder"]]
    arm = vec(pose_landmarks(alone.quat)[0], "l_shoulder", "l_elbow") / UPPER_ARM
    assert math.degrees(math.asin(float(arm[0]))) == pytest.approx(d, abs=1e-2)
    assert math.degrees(math.atan2(float(arm[2]), -float(arm[1]))) == pytest.approx(f, abs=1e-2)
    # The two readings coincide whenever flexion or abduction is zero.
    for spec in ({"l_hip": {"flexion": 70, "rotation": 20}}, {"l_hip": {"abduction": 35, "rotation": -15}}):
        quat = pose_from_spec(spec).quat
        assert np.allclose(decompose_pose(quat, flexion_first=True), decompose_pose(quat), atol=1e-3)
    # A box is honoured in this reading too.
    lo, hi = box_around("l_shoulder", flexion=(70, 90), abduction=(20, 30), rotation=(-40, -20))
    j = JOINT_INDEX["l_shoulder"]
    assert np.allclose(decompose_pose(pose.quat, lo, hi, flexion_first=True)[j], angles[j], atol=1e-6)


# -------------------------------------------------------------------------------------------------------------- specs
def test_pose_from_spec_basics_and_base():
    rest = pose_from_spec({})
    assert np.array_equal(rest.quat, Pose.rest().quat) and rest.quat.dtype == np.float32
    base = pose_from_spec({"l_knee": {"flexion": 40}, "neck": {"lateral": 10, "twist": 5}})
    snapshot = base.quat.copy()
    pose = pose_from_spec({"neck": {"flexion": 20}, "r_elbow": {"q": [2.0, 0.0, 0.0, 2.0]}}, base=base)
    assert np.array_equal(base.quat, snapshot)  # base untouched
    assert np.array_equal(pose.quat[JOINT_INDEX["l_knee"]], base.quat[JOINT_INDEX["l_knee"]])  # inherited
    assert np.allclose(pose.quat[JOINT_INDEX["neck"]], to_quat("neck", flexion=20), atol=1e-7)  # replaced, not added
    assert np.allclose(pose.quat[JOINT_INDEX["r_elbow"]], [math.sqrt(0.5), 0, 0, math.sqrt(0.5)], atol=1e-7)  # normalised
    assert np.allclose(np.linalg.norm(pose.quat, axis=-1), 1.0, atol=1e-6)


@pytest.mark.parametrize(
    "spec",
    [
        {"elbow": {"flexion": 10}},
        {"l_hand_tip": {"flexion": 10}},
        {"l_knee": {"twist": 10}},
        {"l_knee": {"q": [1, 0, 0, 0], "flexion": 10}},
        {"l_knee": {"q": [1, 0, 0]}},
        {"l_knee": {"q": [0, 0, 0, 0]}},
        {"l_knee": 30},
        {"l_knee": {"flexion": float("inf")}},
    ],
)
def test_pose_from_spec_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        pose_from_spec(spec)


def test_spec_from_pose_reproduces_the_pose():
    rng = np.random.default_rng(16)
    for _ in range(40):
        authored = random_spec(rng, span=170.0)
        pose = pose_from_spec(authored)
        spec = spec_from_pose(pose)
        assert not set(spec) & END_JOINTS
        # Default tolerance: every joint is reproduced within it (a random quaternion on a two-angle joint may be
        # written as angles when what the joint cannot express is below the tolerance).
        assert float(pose_distance(pose, pose_from_spec(spec)).max()) < math.radians(0.25 + 1e-3)
        # Joints authored as angles come back essentially exactly, whatever the tolerance.
        angle_joints = [JOINT_INDEX[j] for j, entry in authored.items() if "q" not in entry]
        assert float(pose_distance(pose, pose_from_spec(spec))[angle_joints].max(initial=0.0)) < math.radians(2e-3)
        # A tight tolerance reproduces everything, falling back to quaternions where needed.
        tight = spec_from_pose(pose, tol_deg=1e-3)
        assert float(pose_distance(pose, pose_from_spec(tight)).max()) < math.radians(2e-3)


def test_spec_from_pose_is_sparse_and_clean():
    assert spec_from_pose(Pose.rest()) == {}
    authored = {"neck": {"lateral": 25.0}, "head": {"lateral": 15.0}, "l_shoulder": {"flexion": 90.0, "abduction": 20.0}}
    assert spec_from_pose(pose_from_spec(authored)) == authored  # round numbers come back as typed, zeros left out
    spec = spec_from_pose(pose_from_spec({"r_knee": {"flexion": 60}, "l_wrist": {"flexion": -12.5, "deviation": 7.25}}))
    assert list(spec) == ["l_wrist", "r_knee"]  # skeleton order
    assert spec == {"l_wrist": {"flexion": -12.5, "deviation": 7.25}, "r_knee": {"flexion": 60.0}}
    # Tolerance: a 0.1 degree rotation is dropped at the default tolerance and kept at a tight one.
    tiny = pose_from_spec({"spine": {"flexion": 0.1}})
    assert spec_from_pose(tiny) == {}
    assert spec_from_pose(tiny, tol_deg=0.01) == {"spine": {"flexion": 0.1}}
    assert spec_from_pose(pose_from_spec({"spine": {"flexion": 12.3456789}}), decimals=1) == {"spine": {"flexion": 12.3}}
    # When rounding alone would break a very tight tolerance, full-precision angles are written instead.
    fine = spec_from_pose(pose_from_spec({"spine": {"flexion": 12.3456789}}), tol_deg=1e-4, decimals=1)
    assert fine["spine"]["flexion"] == pytest.approx(12.3456789, abs=1e-4)


def test_spec_from_pose_falls_back_to_quaternions():
    pose = Pose.rest()
    sideways = chain(R(Z, 20.0), R(X, 30.0))  # a knee bent sideways has no anatomical description
    pose.quat[JOINT_INDEX["l_knee"]] = sideways
    pose.quat[JOINT_INDEX["r_knee"]] = -to_quat("r_knee", flexion=45)  # the sign of a quaternion is irrelevant
    spec = spec_from_pose(pose)
    assert set(spec["l_knee"]) == {"q"} and len(spec["l_knee"]["q"]) == 4 and spec["l_knee"]["q"][0] >= 0.0
    assert all(isinstance(v, float) for v in spec["l_knee"]["q"])
    assert same_rotation_deg(np.array(spec["l_knee"]["q"]), sideways) < 1e-4
    assert spec["r_knee"] == {"flexion": 45.0}
    # A deviation smaller than the tolerance is still written as angles.
    pose.quat[JOINT_INDEX["l_knee"]] = chain(R(Z, 0.1), R(X, 30.0))
    assert spec_from_pose(pose)["l_knee"] == {"flexion": 30.0}
    assert "q" in spec_from_pose(pose, tol_deg=0.01)["l_knee"]
