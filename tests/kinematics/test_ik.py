"""Interactive IK of the Pose Studio: analytic two-bone solves, swivel, pins, pelvis and trunk edits, hand contacts.

Ground truth is geometric: reachable targets must be hit exactly, bone lengths and untouched joints must not change,
pinned limb ends must stay within 1 mm, limits must hold, and drags that come back must restore the start.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from posekiosk.core.rot import q_from_axis_angle, qmul
from posekiosk.core.skeleton_def import (
    JOINT_INDEX,
    JOINT_MIRROR,
    JOINT_NAMES,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
)
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics import ik
from posekiosk.kinematics.anatomy import compose_pose, from_quat, to_quat
from posekiosk.kinematics.fk import grounded_joints
from posekiosk.kinematics.limits import limit_arrays, limit_violations, soft_limit_cost
from posekiosk.kinematics.poseops import BONE_CHILD, mirror_pose, pose_from_directions

LIMB_JOINTS = {
    "l_arm": ("l_shoulder", "l_elbow", "l_wrist"),
    "r_arm": ("r_shoulder", "r_elbow", "r_wrist"),
    "l_leg": ("l_hip", "l_knee", "l_ankle"),
    "r_leg": ("r_hip", "r_knee", "r_ankle"),
}


def J(name: str) -> int:
    return JOINT_INDEX[name]


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def angle(a, b) -> float:
    a, b = unit(a), unit(b)
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b))


def person(rng: np.random.Generator | None = None, stature: float = 1.7) -> BodyScale:
    """A body scale with non-default but left/right symmetric proportions (bone lengths vary by up to +-10 %)."""
    s = BodyScale.default(stature)
    if rng is not None:
        f = rng.uniform(0.9, 1.1, NUM_JOINTS)
        f = 0.5 * (f + f[list(JOINT_MIRROR)])  # both feet still touch the floor at rest
        s.joint_scale = (s.joint_scale * f).astype(np.float32)
    return s


def random_inlimit_pose(rng: np.random.Generator, shrink: float = 0.7, joints: tuple[str, ...] | None = None) -> Pose:
    """Anatomical angles drawn inside the limit boxes (shrunk toward 0); residual degrees of freedom stay 0."""
    lo, hi = limit_arrays()
    ang = rng.uniform(lo * shrink, hi * shrink)
    if joints is not None:
        keep = np.zeros(NUM_JOINTS, dtype=bool)
        keep[[J(n) for n in joints]] = True
        ang[~keep] = 0.0
    return Pose(compose_pose(ang))


def frames_at(pose: Pose, scale: BodyScale | None, pelvis: np.ndarray) -> ik.BodyFrames:
    return ik.body_frames(pose, scale, pelvis_at=pelvis)


def changed_joints(a: Pose, b: Pose) -> set[str]:
    return {JOINT_NAMES[j] for j in range(NUM_JOINTS) if not np.array_equal(a.quat[j], b.quat[j])}


# ------------------------------------------------------------------------------------------------- forward kinematics
def test_body_frames_match_fk_module():
    rng = np.random.default_rng(0)
    for _ in range(6):
        q = rng.normal(size=(NUM_JOINTS, 4)).astype(np.float32)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        s = person(rng, 1.62)
        s.landmark_offset = np.full((NUM_BASE_LANDMARKS, 3), np.nan, dtype=np.float32)
        s.landmark_offset[LANDMARK_INDEX["nose"]] = (0.0, 0.05, 0.11)
        pos, rot, lm = grounded_joints(q, s)
        fr = ik.body_frames(Pose(q), s)
        assert np.allclose(fr.pos, pos, atol=2e-6)
        assert np.allclose(fr.landmarks, lm, atol=2e-6)


# ---------------------------------------------------------------------------------------------------- two-bone solver
def test_solve_two_bone_is_exact_on_random_targets():
    rng = np.random.default_rng(1)
    n = 4000
    root = rng.normal(size=(n, 3))
    l1 = rng.uniform(0.1, 0.5, n)
    l2 = rng.uniform(0.1, 0.5, n)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    reach = rng.uniform(0.0, 1.3, n) * (l1 + l2)
    target = root + direction * reach[:, None]
    pole = rng.normal(size=(n, 3))
    max_bend = math.radians(150.0)
    mid = solve_two_bone_f64(root, l1, l2, target, pole, max_bend)
    d_lo = np.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * math.cos(max_bend))
    d_hi = l1 + l2
    end = root + direction * np.clip(reach, d_lo, d_hi)[:, None]
    # Bone lengths are preserved exactly, reachable targets are hit, the rest are clamped along the axis.
    assert np.allclose(np.linalg.norm(mid - root, axis=-1), l1, atol=1e-5)
    assert np.allclose(np.linalg.norm(end - mid, axis=-1), l2, atol=1e-5)
    reachable = (reach >= d_lo) & (reach <= d_hi)
    assert reachable.mean() > 0.3 and np.any(reach > d_hi) and np.any(reach < d_lo)  # all three cases occur
    assert np.allclose(end[reachable], target[reachable], atol=1e-6)
    # Unreachable: full extension (mid on the axis); too close: maximum flexion.
    bend = np.arccos(np.clip(np.sum(unit_rows(mid - root) * unit_rows(end - mid), axis=-1), -1, 1))
    assert np.all(bend[reach > d_hi] < 1e-3)
    assert np.allclose(bend[reach < d_lo], max_bend, atol=2e-3)
    # The mid joint sticks out toward the pole (its perpendicular offset has a positive pole component).
    perp_pole = pole - np.sum(pole * direction, axis=-1, keepdims=True) * direction
    offset = mid - root - np.sum((mid - root) * direction, axis=-1, keepdims=True) * direction
    bent = bend > 1e-2
    assert np.all(np.sum(offset[bent] * perp_pole[bent], axis=-1) > 0)


def unit_rows(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def solve_two_bone_f64(root, l1, l2, target, pole, max_bend) -> np.ndarray:
    return ik.solve_two_bone(root, l1, l2, target, pole, max_bend=max_bend).astype(np.float64)


def test_solve_two_bone_degenerate_inputs_are_safe():
    root = np.zeros(3)
    # Target on the root, pole parallel to the axis, zero pole: still finite, lengths preserved.
    for target, pole in (
        (np.zeros(3), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, -0.3, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, -0.3, 0.0]), np.zeros(3)),
        (np.array([5.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    ):
        mid = ik.solve_two_bone(root, 0.3, 0.25, target, pole, max_bend=math.radians(150))
        assert np.all(np.isfinite(mid))
        assert math.isclose(float(np.linalg.norm(mid)), 0.3, rel_tol=1e-5)
    with pytest.raises(ValueError):
        ik.solve_two_bone(root, 0.0, 0.25, np.ones(3), np.ones(3))


# ------------------------------------------------------------------------------------------------------ limb drags
@pytest.mark.parametrize("limb", ["l_arm", "r_arm"])
def test_arm_reaches_random_targets_exactly_and_touches_nothing_else(limb):
    rng = np.random.default_rng(2)
    scale = person(rng)
    root, mid, end = LIMB_JOINTS[limb]
    for trial in range(60):
        pose = random_inlimit_pose(rng) if trial % 2 else Pose.rest()
        fr = ik.body_frames(pose, scale)
        l1, l2 = ik.limb_lengths(scale, limb)
        direction = unit(rng.normal(size=3))
        target = fr.pos[J(root)] + direction * rng.uniform(0.55, 0.98) * (l1 + l2)
        out = ik.move_limb_end(pose, scale, limb, target)
        after = frames_at(out, scale, fr.pos[0])
        assert np.linalg.norm(after.pos[J(end)] - target) < 1e-5
        assert changed_joints(pose, out) <= {root, mid}
        assert root not in limit_violations(out) and mid not in limit_violations(out)
        assert 0.0 <= from_quat(mid, out.quat[J(mid)])["flexion"] <= 150.0 + 1e-3


@pytest.mark.parametrize("limb", ["l_leg", "r_leg"])
def test_leg_reaches_every_anatomically_reachable_target(limb):
    """Targets made by forward kinematics of in-limit hip and knee angles are always reachable inside the limits."""
    rng = np.random.default_rng(3)
    scale = person(rng)
    root, mid, end = LIMB_JOINTS[limb]
    start = Pose.rest()
    fr = ik.body_frames(start, scale)
    for _ in range(80):
        sample = random_inlimit_pose(rng, shrink=0.95, joints=(root, mid))
        target = frames_at(sample, scale, fr.pos[0]).pos[J(end)]
        out = ik.move_limb_end(start, scale, limb, target)
        after = frames_at(out, scale, fr.pos[0])
        assert np.linalg.norm(after.pos[J(end)] - target) < 1e-5
        assert not limit_violations(out)
        assert changed_joints(start, out) <= {root, mid}


def test_unreachable_targets_extend_and_close_targets_fold():
    scale = person()
    pose = Pose.rest()
    fr = ik.body_frames(pose, scale)
    shoulder = fr.pos[J("l_shoulder")]
    far = shoulder + np.array([0.0, 0.0, 2.0])  # straight ahead, far out of reach
    out = ik.move_limb_end(pose, scale, "l_arm", far)
    after = frames_at(out, scale, fr.pos[0])
    assert from_quat("l_elbow", out.quat[J("l_elbow")])["flexion"] == pytest.approx(0.0, abs=1e-3)
    assert angle(after.pos[J("l_wrist")] - shoulder, far - shoulder) < 1e-5
    close = shoulder + np.array([0.0, -0.01, 0.02])
    out = ik.move_limb_end(pose, scale, "l_arm", close)
    assert from_quat("l_elbow", out.quat[J("l_elbow")])["flexion"] == pytest.approx(150.0, abs=1e-2)
    assert not limit_violations(out)


def test_keep_end_orientation_holds_the_foot():
    scale = person()
    pose = Pose.rest()
    fr = ik.body_frames(pose, scale)
    target = fr.pos[J("l_ankle")] + np.array([0.05, 0.10, 0.08])
    out = ik.move_limb_end(pose, scale, "l_leg", target, keep_end_orientation=True)
    after = frames_at(out, scale, fr.pos[0])
    assert np.allclose(after.rot[J("l_ankle")], fr.rot[J("l_ankle")], atol=1e-5)
    assert np.linalg.norm(after.pos[J("l_ankle")] - target) < 1e-5
    assert changed_joints(pose, out) <= {"l_hip", "l_knee", "l_ankle"}
    assert not limit_violations(out)


def elbow_pole(frames: ik.BodyFrames, limb: str) -> np.ndarray:
    root, mid, end = (J(n) for n in LIMB_JOINTS[limb])
    n = unit(frames.pos[end] - frames.pos[root])
    m = frames.pos[mid] - frames.pos[root]
    return unit(m - (m @ n) * n)


def test_small_drags_keep_the_swivel_continuous_also_overhead():
    """Drag the wrist in small steps along a path through the overhead region: the elbow never jumps or flips."""
    scale = person()
    pose = Pose(compose_pose(np.zeros((NUM_JOINTS, 3))))
    pose.quat[J("l_elbow")] = to_quat("l_elbow", flexion=60)
    fr = ik.body_frames(pose, scale)
    shoulder = fr.pos[J("l_shoulder")]
    radius = 0.85 * sum(ik.limb_lengths(scale, "l_arm"))
    # From hanging (0), forward (90), overhead (180) to up-and-back (200), in 2-degree steps.
    steps = np.radians(np.linspace(0.0, 200.0, 101))
    current = pose
    previous = None
    for a in steps:
        target = shoulder + radius * np.array([0.15, -math.cos(a), math.sin(a)])
        current = ik.move_limb_end(current, scale, "l_arm", target)
        frames = ik.body_frames(current, scale)
        assert np.linalg.norm(frames.pos[J("l_wrist")] - target) < 1e-5
        pole = elbow_pole(frames, "l_arm")
        if previous is not None:  # a 2-degree step of the target never turns the elbow by more than a few degrees
            assert angle(previous, pole) < math.radians(8.0)
        previous = pole
    assert not limit_violations(current)


@pytest.mark.parametrize("limb", ["l_arm", "r_leg"])
def test_back_and_forth_drag_returns_to_the_start(limb):
    rng = np.random.default_rng(4)
    scale = person(rng)
    root, mid, end = LIMB_JOINTS[limb]
    start = Pose.rest()
    start.quat[J(root)] = to_quat(root, flexion=25)
    start.quat[J(mid)] = to_quat(mid, flexion=40)
    fr = ik.body_frames(start, scale)
    end0 = fr.pos[J(end)].copy()
    path = [end0 + t * np.array([0.04, 0.06, 0.05]) for t in np.linspace(0.0, 1.0, 25)]
    pose = start
    for target in path[1:] + path[::-1][1:]:
        # Limb drags keep the pelvis fixed: express the target relative to the pelvis of the pose being edited
        # (re-grounding may shift the frame if the moving foot touches the floor).
        here = ik.body_frames(pose, scale).pos[0]
        pose = ik.move_limb_end(pose, scale, limb, target - fr.pos[0] + here)
    assert np.allclose(np.abs(np.sum(pose.quat * start.quat, axis=-1)), 1.0, atol=1e-9)
    after = ik.body_frames(pose, scale)
    assert np.allclose(after.pos, fr.pos, atol=1e-5)


def test_limb_drag_is_deterministic_and_mirror_symmetric():
    scale = person()
    pose = Pose.rest()
    pose.quat[J("l_elbow")] = to_quat("l_elbow", flexion=35)
    pose.quat[J("r_elbow")] = to_quat("r_elbow", flexion=35)
    fr = ik.body_frames(pose, scale)
    target = fr.pos[J("l_wrist")] + np.array([0.08, 0.25, 0.20])
    a = ik.move_limb_end(pose, scale, "l_arm", target)
    b = ik.move_limb_end(pose, scale, "l_arm", target)
    assert np.array_equal(a.quat, b.quat)
    mirrored = ik.move_limb_end(mirror_pose(pose), scale, "r_arm", target * np.array([-1.0, 1.0, 1.0]))
    la = ik.body_frames(a, scale).pos
    rb = ik.body_frames(mirrored, scale).pos
    assert np.allclose(rb[J("r_elbow")], la[J("l_elbow")] * np.array([-1.0, 1.0, 1.0]), atol=1e-5)


# ---------------------------------------------------------------------------------------------------------- swivel
@pytest.mark.parametrize("limb", ik.LIMBS)
def test_set_swivel_turns_the_mid_joint_about_the_fixed_end(limb):
    scale = person()
    root, mid, end = LIMB_JOINTS[limb]
    pose = Pose.rest()
    pose.quat[J(mid)] = to_quat(mid, flexion=70)
    fr = ik.body_frames(pose, scale)
    s0 = ik.get_swivel(pose, scale, limb)
    for delta in (0.25, -0.25):
        out = ik.set_swivel(pose, scale, limb, s0 + delta)
        after = frames_at(out, scale, fr.pos[0])
        assert np.linalg.norm(after.pos[J(end)] - fr.pos[J(end)]) < 1e-6
        assert ik.get_swivel(out, scale, limb) == pytest.approx(s0 + delta, abs=1e-5)
        assert from_quat(mid, out.quat[J(mid)])["flexion"] == pytest.approx(70.0, abs=1e-3)
        assert changed_joints(pose, out) <= {root, mid}
        assert not limit_violations(out)
        # Positive swivel moves the mid joint away from the midline (outward) on both sides.
        outward = 1.0 if limb.startswith("l") else -1.0
        moved = after.pos[J(mid)][0] - fr.pos[J(mid)][0]
        assert np.sign(moved) == np.sign(delta * outward)


def test_set_swivel_respects_limits_by_using_the_nearest_feasible_swivel():
    scale = person()
    pose = Pose.rest()
    pose.quat[J("l_knee")] = to_quat("l_knee", flexion=90)
    fr = ik.body_frames(pose, scale)
    out = ik.set_swivel(pose, scale, "l_leg", math.radians(170.0))  # knee pointing backward: impossible
    assert not limit_violations(out)
    assert np.linalg.norm(frames_at(out, scale, fr.pos[0]).pos[J("l_ankle")] - fr.pos[J("l_ankle")]) < 1e-6


# -------------------------------------------------------------------------------------------------- bone direction
def test_set_bone_direction_transport_points_the_bone_and_is_reversible():
    rng = np.random.default_rng(5)
    pose = random_inlimit_pose(rng, shrink=0.4)
    fr = ik.body_frames(pose)
    for joint in ("l_shoulder", "r_hip", "neck", "chest", "l_wrist"):
        child = J(BONE_CHILD[joint])
        old = unit(fr.pos[child] - fr.pos[J(joint)])
        new = unit(old + np.array([0.2, 0.15, -0.1]))
        out = ik.set_bone_direction(pose, joint, new, clamp=False)
        after = ik.body_frames(out)
        assert angle(after.pos[child] - after.pos[J(joint)], new) < 1e-5
        assert changed_joints(pose, out) <= {joint}
        back = ik.set_bone_direction(out, joint, old, clamp=False)
        assert np.allclose(np.abs(np.sum(back.quat * pose.quat, axis=-1)), 1.0, atol=1e-6)


def test_set_bone_direction_swing_twist_matches_poseops_and_hinges_stay_hinges():
    pose = Pose.rest()
    pose.quat[J("l_shoulder")] = to_quat("l_shoulder", flexion=40, rotation=30)
    d = unit([0.3, -0.2, 0.9])
    a = ik.set_bone_direction(pose, "l_shoulder", d, mode="swing_twist", clamp=False)
    b = pose_from_directions({"l_shoulder": d}, base=pose)
    assert np.allclose(a.quat, b.quat, atol=1e-6)
    # Pointing a forearm keeps the upper arm direction and the elbow a pure hinge.
    fr = ik.body_frames(pose)
    upper = unit(fr.pos[J("l_elbow")] - fr.pos[J("l_shoulder")])
    want = unit(upper * math.cos(1.0) + unit(np.cross(upper, [1.0, 0.0, 0.0])) * math.sin(1.0))
    out = ik.set_bone_direction(pose, "l_elbow", want)
    after = ik.body_frames(out)
    assert angle(after.pos[J("l_elbow")] - after.pos[J("l_shoulder")], upper) < 1e-5
    assert angle(after.pos[J("l_wrist")] - after.pos[J("l_elbow")], want) < 1e-4
    assert from_quat("l_elbow", out.quat[J("l_elbow")])["flexion"] == pytest.approx(math.degrees(1.0), abs=1e-3)
    with pytest.raises(ValueError):
        ik.set_bone_direction(pose, "l_hand_tip", d)


# ------------------------------------------------------------------------------------------------- pins and pelvis
def pins_ok(pins: ik.Pins, pose: Pose, scale: BodyScale, tol: float = 1e-3) -> bool:
    return all(err < tol for err in pins.errors(pose, scale).values())


@pytest.mark.parametrize(
    "shift",
    [
        (0.0, -0.09, -0.05),  # squat with the hips back
        (0.06, -0.02, 0.0),  # weight shift to the left
        (-0.05, -0.04, 0.03),  # shift right and forward
        (0.0, -0.20, -0.12),  # deep sit-back
    ],
)
def test_move_pelvis_keeps_planted_feet_within_a_millimetre(shift):
    rng = np.random.default_rng(6)
    scale = person(rng)
    start = Pose.rest()
    fr = ik.body_frames(start, scale)
    pins = ik.Pins.supporting_feet(start, scale)
    assert pins.limbs == ("l_leg", "r_leg")
    target = fr.pos[0] + np.array(shift) * scale.stature_m
    out = ik.move_pelvis(start, scale, target, pins)
    assert pins_ok(pins, out, scale)
    off = pins.offset(out, scale)
    after = ik.body_frames(out, scale)
    assert np.linalg.norm(after.pos[0] + off - target) < 1e-3  # the pelvis went where it was asked
    for limb in ("l_leg", "r_leg"):  # the feet did not turn
        assert np.allclose(after.rot[J(LIMB_JOINTS[limb][2])], fr.rot[J(LIMB_JOINTS[limb][2])], atol=1e-4)
    assert not limit_violations(out)
    assert changed_joints(start, out) <= {"l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle"}


def test_lunge_with_a_pinned_front_and_back_foot():
    scale = person()
    start = Pose.rest()
    fr = ik.body_frames(start, scale)
    # Put the feet into a split stance first (front foot forward, back foot back), then lower the pelvis.
    stance = ik.move_limb_end(start, scale, "l_leg", fr.pos[J("l_ankle")] + np.array([0.0, 0.0, 0.25]))
    stance = ik.move_limb_end(stance, scale, "r_leg", fr.pos[J("r_ankle")] + np.array([0.0, 0.0, -0.25]))
    pins = ik.Pins.capture(stance, scale)
    s_fr = ik.body_frames(stance, scale)
    out = ik.move_pelvis(stance, scale, s_fr.pos[0] + np.array([0.0, -0.15, 0.0]), pins)
    assert pins_ok(pins, out, scale)
    assert not limit_violations(out)


def test_pelvis_too_high_is_projected_onto_reach_and_pins_still_hold():
    scale = person()
    start = Pose.rest()
    start.quat[J("l_knee")] = to_quat("l_knee", flexion=30)
    start.quat[J("r_knee")] = to_quat("r_knee", flexion=30)
    start.quat[J("l_hip")] = to_quat("l_hip", flexion=15)
    start.quat[J("r_hip")] = to_quat("r_hip", flexion=15)
    start.quat[J("l_ankle")] = to_quat("l_ankle", dorsiflexion=15)
    start.quat[J("r_ankle")] = to_quat("r_ankle", dorsiflexion=15)
    fr = ik.body_frames(start, scale)
    pins = ik.Pins.supporting_feet(start, scale)
    out = ik.move_pelvis(start, scale, fr.pos[0] + np.array([0.0, 0.5, 0.0]), pins)
    assert pins_ok(pins, out, scale)
    after = ik.body_frames(out, scale)
    off = pins.offset(out, scale)
    assert after.pos[0, 1] + off[1] < fr.pos[0, 1] + 0.5 - 0.1  # could not rise that far
    for knee in ("l_knee", "r_knee"):
        assert from_quat(knee, out.quat[J(knee)])["flexion"] < 1.0  # legs straight at the top


def test_move_pelvis_without_pins_is_a_translation():
    scale = person()
    pose = random_inlimit_pose(np.random.default_rng(7), shrink=0.3)
    out = ik.move_pelvis(pose, scale, np.array([0.1, 0.5, 0.2]), ik.Pins())
    assert np.array_equal(out.quat, pose.quat)


def test_back_and_forth_pelvis_drag_returns_to_the_start():
    scale = person()
    start = Pose.rest()
    pins = ik.Pins.supporting_feet(start, scale)
    fr = ik.body_frames(start, scale)
    pose = start
    steps = [np.array([0.0, -0.006, -0.003]) * k for k in range(1, 16)]
    for d in steps + steps[::-1][1:] + [np.zeros(3)]:
        # Incremental use: each step edits the previous result, with target and pins expressed in its own frame.
        off = pins.offset(pose, scale)
        pose = ik.move_pelvis(pose, scale, fr.pos[0] + d - off, pins.rebased(pose, scale))
        assert pins_ok(pins, pose, scale)
    assert pins_ok(pins, pose, scale, 1e-5)
    assert np.allclose(ik.body_frames(pose, scale).pos, fr.pos, atol=1e-5)


def test_rotate_pelvis_folds_over_planted_feet():
    scale = person()
    start = Pose.rest()
    pins = ik.Pins.supporting_feet(start, scale)
    fold = q_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), math.radians(70.0))
    out = ik.rotate_pelvis(start, scale, fold, pins)
    assert pins_ok(pins, out, scale)
    assert from_quat("pelvis", out.quat[0])["flexion"] == pytest.approx(70.0, abs=1e-3)
    assert not limit_violations(out)
    # Beyond the pelvis limit (135 deg forward) the rotation is clamped, pins still hold.
    too_far = q_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), math.radians(170.0))
    out = ik.rotate_pelvis(start, scale, too_far, pins)
    assert not limit_violations(out)
    assert pins_ok(pins, out, scale)


def test_rotate_pelvis_sideways_keeps_feet():
    scale = person()
    start = Pose.rest()
    pins = ik.Pins.supporting_feet(start, scale)
    tilt = to_quat("pelvis", lateral=8.0, twist=12.0)
    out = ik.rotate_pelvis(start, scale, tilt, pins)
    assert pins_ok(pins, out, scale)
    assert not limit_violations(out)


# ------------------------------------------------------------------------------------------------------- trunk bend
@pytest.mark.parametrize("effector", ik.SPINE_EFFECTORS)
def test_bend_spine_points_the_handle_at_the_target(effector):
    scale = person()
    start = Pose.rest()
    fr = ik.body_frames(start, scale)
    tip = {"chest": "neck", "neck": "head", "head": "head_top"}[effector]
    pins = ik.Pins.supporting_feet(start, scale)
    target = fr.pos[J(tip)] + np.array([0.05, -0.04, 0.12])
    out = ik.bend_spine(start, scale, target, effector, pins)
    after = frames_at(out, scale, fr.pos[0])
    base = after.pos[0]  # the pelvis takes part because the feet are pinned
    assert angle(after.pos[J(tip)] - base, target - fr.pos[0]) < math.radians(0.01)
    assert not limit_violations(out)
    assert pins_ok(pins, out, scale)
    moved = changed_joints(start, out)
    trunk = {"pelvis", "spine", "chest", "neck", "head"}
    assert moved <= trunk | {"l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle"}
    # The rotation is shared: every trunk joint of the handle's chain moved.
    chain = {"chest": {"spine", "chest"}, "neck": {"spine", "chest", "neck"}, "head": {"neck", "head"}}[effector]
    assert chain <= moved


def test_bend_spine_shares_rotation_and_respects_limits_in_a_deep_fold():
    scale = person()
    start = Pose.rest()
    fr = ik.body_frames(start, scale)
    pins = ik.Pins.supporting_feet(start, scale)
    target = fr.pos[0] + np.array([0.0, -0.05, 1.0])  # chest handle straight forward, below hip height
    out = ik.bend_spine(start, scale, target, "chest", pins)
    assert not limit_violations(out)
    assert pins_ok(pins, out, scale)
    flex = {j: from_quat(j, out.quat[J(j)])["flexion"] for j in ("pelvis", "spine", "chest")}
    assert flex["chest"] == pytest.approx(30.0, abs=0.05)  # the thoracic pivot reached its stop ...
    assert 30.0 < flex["spine"] <= 60.0 and flex["pelvis"] > 20.0  # ... and the others took over the rest
    after = frames_at(out, scale, fr.pos[0])
    assert angle(after.pos[J("neck")] - after.pos[0], target - fr.pos[0]) < math.radians(0.01)
    # A small bend is shared in the documented proportions (pelvis 0.30, spine 0.42, chest 0.28).
    small = ik.bend_spine(start, scale, fr.pos[J("neck")] + np.array([0.0, 0.0, 0.08]), "chest", pins)
    f = np.array([from_quat(j, small.quat[J(j)])["flexion"] for j in ("pelvis", "spine", "chest")])
    assert np.allclose(f / f.sum(), [0.30, 0.42, 0.28], atol=0.02)


def test_bend_spine_without_leg_pins_leaves_pelvis_and_legs():
    scale = person()
    start = Pose.rest()
    fr = ik.body_frames(start, scale)
    out = ik.bend_spine(start, scale, fr.pos[J("neck")] + np.array([0.1, 0.0, 0.0]), "chest", ik.Pins())
    assert changed_joints(start, out) <= {"spine", "chest"}
    assert ik.body_frames(out, scale).pos[J("neck"), 0] > fr.pos[J("neck"), 0] + 0.05


def test_bend_spine_back_and_forth_returns_to_the_start():
    scale = person()
    start = Pose.rest()
    pins = ik.Pins.supporting_feet(start, scale)
    fr = ik.body_frames(start, scale)
    neck0 = fr.pos[J("neck")].copy()
    # Drag computed from the drag-start pose (how the studio uses it): any path, exact return.
    path = [neck0 + t * np.array([0.08, -0.02, 0.15]) for t in np.linspace(0.0, 1.0, 12)]
    for target in path + path[::-1]:
        pose = ik.bend_spine(start, scale, target, "chest", pins)
    assert np.allclose(ik.body_frames(pose, scale).pos, fr.pos, atol=1e-6)
    # Incremental small steps (each from the previous result) in the sagittal plane come back as well.
    pose = start
    path = [neck0 + t * np.array([0.0, -0.03, 0.15]) for t in np.linspace(0.0, 1.0, 12)]
    for target in path[1:] + path[::-1][1:]:
        pose = ik.bend_spine(pose, scale, target, "chest", pins)
    assert np.allclose(ik.body_frames(pose, scale).pos, fr.pos, atol=2e-4)


# ------------------------------------------------------------------------------------------------------- contacts
@pytest.mark.parametrize(
    ("side", "landmark", "offset"),
    [
        ("l", "l_hip", (0.07, 0.08, 0.0)),  # hand on hip
        ("r", "l_shoulder", (0.0, 0.0, 0.05)),  # cross-body hand on the opposite shoulder
        ("l", "ear_mid", (0.0, 0.0, -0.10)),  # hand behind the head
        ("r", "pelvis", (0.0, 0.0, -0.14)),  # hand behind the back
    ],
)
def test_place_hand_on_body_landmarks(side, landmark, offset):
    scale = person()
    pose = Pose.rest()
    out, residual = ik.place_hand_on(pose, scale, side, landmark, np.array(offset))
    assert residual < 1e-4
    fr = ik.body_frames(pose, scale)
    after = frames_at(out, scale, fr.pos[0])
    target = fr.landmarks[LANDMARK_INDEX[landmark]] + np.array(offset)
    assert np.linalg.norm(after.landmarks[LANDMARK_INDEX[f"{side}_hand"]] - target) < 1e-4
    assert changed_joints(pose, out) <= {f"{side}_shoulder", f"{side}_elbow"}
    assert not limit_violations(out)


def test_place_hand_on_clasp_and_refusals():
    scale = person()
    pose = Pose.rest()
    fr = ik.body_frames(pose, scale)
    pose = ik.move_limb_end(pose, scale, "r_arm", fr.pos[J("r_wrist")] + np.array([0.12, 0.30, 0.30]))
    out, residual = ik.place_hand_on(pose, scale, "left", "r_hand")
    assert residual < 1e-4
    with pytest.raises(ValueError):
        ik.place_hand_on(pose, scale, "l", "l_elbow")
    with pytest.raises(ValueError):
        ik.place_hand_on(pose, scale, "x", "r_knee")
    # Out of reach (the left hand cannot touch the right ankle while standing): a residual, still inside the limits.
    out, residual = ik.place_hand_on(Pose.rest(), scale, "l", "r_ankle")
    assert residual > 0.2
    assert not limit_violations(out)


# ---------------------------------------------------------------------------------------------------------- speed
def test_every_operation_is_well_under_two_milliseconds():
    scale = person()
    pose = Pose.rest()
    pose.quat[J("l_elbow")] = to_quat("l_elbow", flexion=30)
    fr = ik.body_frames(pose, scale)
    pins = ik.Pins.supporting_feet(pose, scale)
    fold = to_quat("pelvis", flexion=30.0)
    bent_knee = Pose.rest()
    bent_knee.quat[J("l_knee")] = to_quat("l_knee", flexion=90)
    behind = fr.pos[J("l_shoulder")] + np.array([0.1, -0.2, -0.45])  # beyond shoulder extension: clamp fallback
    ops = {
        "swivel search": lambda: ik.set_swivel(bent_knee, scale, "l_leg", math.radians(170.0)),
        "clamp fallback": lambda: ik.move_limb_end(pose, scale, "l_arm", behind),
        "move_limb_end": lambda: ik.move_limb_end(pose, scale, "l_arm", fr.pos[J("l_wrist")] + [0.05, 0.2, 0.2]),
        "set_swivel": lambda: ik.set_swivel(pose, scale, "l_arm", 0.3),
        "set_bone_direction": lambda: ik.set_bone_direction(pose, "r_shoulder", [-0.3, -0.5, 0.8]),
        "move_pelvis": lambda: ik.move_pelvis(pose, scale, fr.pos[0] + [0.02, -0.08, -0.04], pins),
        "rotate_pelvis": lambda: ik.rotate_pelvis(pose, scale, fold, pins),
        "bend_spine": lambda: ik.bend_spine(pose, scale, fr.pos[J("neck")] + [0.05, -0.05, 0.2], "chest", pins),
        "place_hand_on": lambda: ik.place_hand_on(pose, scale, "r", "l_hip", np.array([0.07, 0.08, 0.0])),
    }
    for name, op in ops.items():
        op()
        best = min(_timed(op) for _ in range(12))
        assert best < 2e-3, f"{name} took {best * 1e3:.2f} ms"


def _timed(op) -> float:
    t = time.perf_counter()
    op()
    return time.perf_counter() - t


def test_quick_limit_test_never_accepts_what_limits_rejects():
    rng = np.random.default_rng(8)
    lo, hi = limit_arrays()
    for j, name in enumerate(JOINT_NAMES):
        if name not in BONE_CHILD and name not in ("l_wrist", "r_wrist", "l_ankle", "r_ankle"):
            continue
        ang = np.zeros((150, NUM_JOINTS, 3))
        ang[:, j] = rng.uniform(lo[j] - 15.0, hi[j] + 15.0, size=(150, 3))
        qs = np.concatenate((compose_pose(ang)[:, j], rng.normal(size=(50, 4)).astype(np.float32)))
        for q in qs:
            q = q / np.linalg.norm(q)
            if ik._quick_inside(q.astype(np.float64), j):
                pose = Pose.rest()
                pose.quat[j] = q
                assert name not in limit_violations(pose), (name, q)


def test_vectorised_limit_test_matches_and_respects_the_margin():
    rng = np.random.default_rng(9)
    lo, hi = limit_arrays()
    for name in ("l_shoulder", "r_hip", "chest", "l_elbow", "r_knee", "l_ankle", "neck"):
        j = J(name)
        ang = np.zeros((300, NUM_JOINTS, 3))
        ang[:, j] = rng.uniform(lo[j] - 10.0, hi[j] + 10.0, size=(300, 3))
        qs = compose_pose(ang)[:, j].astype(np.float64)
        batch = ik._quick_inside_batch(qs, j)
        single = np.array([ik._quick_inside(q, j) for q in qs])
        assert np.array_equal(batch, single), name
        with_margin = ik._quick_inside_batch(qs, j, ik._SEARCH_MARGIN_DEG)
        assert not np.any(with_margin & ~batch)
        # What the swivel search relies on: a candidate accepted with the search margin is still inside once it
        # has been rounded to float32 and nudged by float32-level noise.
        kick = rng.normal(size=(len(qs), 3)) * 1e-6
        turned = np.array([qmul(q_from_axis_angle(k.astype(np.float32), float(np.linalg.norm(k))), q.astype(np.float32))
                           for k, q in zip(kick, qs, strict=True)])
        poses = np.repeat(Pose.rest().quat[None], len(qs), axis=0)
        poses[:, j] = turned / np.linalg.norm(turned, axis=-1, keepdims=True)
        cost = soft_limit_cost(poses)
        assert np.all(cost[with_margin] <= ik._FEASIBLE_COST), name


def test_operations_reject_bad_input():
    scale = person()
    pose = Pose.rest()
    with pytest.raises(ValueError):
        ik.move_limb_end(pose, scale, "tail", np.zeros(3))
    with pytest.raises(ValueError):
        ik.move_limb_end(pose, scale, "l_arm", np.array([np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError):
        ik.bend_spine(pose, scale, np.zeros(3), "knee")
    with pytest.raises(ValueError):
        ik.rotate_pelvis(pose, scale, np.zeros(4))
    with pytest.raises(TypeError):
        ik.move_pelvis(pose, scale, np.zeros(3), pins={"l_leg": np.zeros(3)})  # type: ignore[arg-type]
