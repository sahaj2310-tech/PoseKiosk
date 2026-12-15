"""Body volume model: capsule construction and ray-traced landmark visibility with known ground truth."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import rot_y
from posekiosk.core.skeleton_def import (
    BASE_LANDMARK_NAMES,
    DERIVED_PAIRS,
    JOINT_INDEX,
    LANDMARK_INDEX,
    LANDMARK_NAMES,
    NUM_BASE_LANDMARKS,
    NUM_LANDMARKS,
)
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics import body_volume as bv
from posekiosk.kinematics import ik
from posekiosk.kinematics.anatomy import to_quat
from posekiosk.kinematics.fk import grounded_joints, pose_landmarks

STATURE = 1.70
FRONT = np.array([0.0, 1.5, 2.5])
BACK = np.array([0.0, 1.5, -2.5])
LEFT_SIDE = np.array([2.5, 1.4, 0.0])  # the person's left (+X)
RIGHT_SIDE = np.array([-2.5, 1.4, 0.0])


def L(name: str) -> int:
    return LANDMARK_INDEX[name]


def scale() -> BodyScale:
    return BodyScale.default(STATURE)


def mirror_name(name: str) -> str:
    if name.startswith(("l_", "r_")):
        return ("r_" if name[0] == "l" else "l_") + name[2:]
    if name.endswith(("_l", "_r")):
        return name[:-2] + ("_r" if name[-1] == "l" else "_l")
    return name


def visibility(pose: Pose, eyes: np.ndarray, s: BodyScale | None = None) -> np.ndarray:
    s = s or scale()
    pos, _, lm = grounded_joints(pose.quat, s)
    caps = bv.body_primitives(pos, lm, s)
    return bv.landmark_visibility(lm, caps, np.asarray(eyes, dtype=np.float64), softness=0.012 * s.stature_m)


# ------------------------------------------------------------------------------------------------------- the tables
def test_tables_are_complete_and_radii_scale_with_stature():
    assert len(bv.PRIMITIVE_NAMES) == bv.NUM_PRIMITIVES == len(set(bv.PRIMITIVE_NAMES))
    assert set(bv.PRIMITIVE_RADIUS) == set(bv.PRIMITIVE_NAMES)
    assert bv.OWNERSHIP.shape == (NUM_BASE_LANDMARKS, bv.NUM_PRIMITIVES)
    assert np.all(bv.OWNERSHIP.any(axis=1)), "every landmark belongs to at least one primitive"
    for name in BASE_LANDMARK_NAMES:  # mirror-symmetric ownership
        if name.startswith("l_"):
            left = {bv.PRIMITIVE_NAMES[p] for p in np.flatnonzero(bv.OWNERSHIP[L(name)])}
            right = {bv.PRIMITIVE_NAMES[p] for p in np.flatnonzero(bv.OWNERSHIP[L("r_" + name[2:])])}
            assert {mirror_name(n) for n in left} == right, name
    lm1, _ = pose_landmarks(Pose.rest().quat)
    small = bv.body_primitives(None, lm1, 1.0)
    big = bv.body_primitives(None, lm1 * 1.8, 1.8)
    assert small.p0.shape == (bv.NUM_PRIMITIVES, 3) and small.radius.shape == (bv.NUM_PRIMITIVES,)
    assert np.allclose(big.radius, small.radius * 1.8, rtol=1e-6)
    assert np.allclose(big.p0, small.p0 * 1.8, atol=1e-5) and np.allclose(big.p1, small.p1 * 1.8, atol=1e-5)
    assert all(side in ("l", "r", "") for side in bv.PRIMITIVE_SIDE)


def test_primitives_follow_the_body_and_batch_over_poses():
    s = scale()
    poses = np.stack([Pose.rest().quat, Pose.rest().quat])
    poses[1, 7] = to_quat("l_shoulder", abduction=90)
    pos, _, lm = grounded_joints(poses, s)
    caps = bv.body_primitives(pos, lm, s)
    assert caps.p0.shape == (2, bv.NUM_PRIMITIVES, 3)
    arm = bv.PRIMITIVE_INDEX["l_upper_arm"]
    assert np.allclose(caps.p1[1, arm], pos[1, 8], atol=1e-6)  # the upper arm ends at the elbow
    assert caps.p1[1, arm, 0] > caps.p1[0, arm, 0] + 0.2  # and follows the abduction
    # Landmark-only construction (what the compiler has) is close to the joint-refined one at rest.
    only = bv.body_primitives(None, lm[0], s)
    assert np.allclose(only.p0, caps.p0[0], atol=0.03) and np.allclose(only.p1, caps.p1[0], atol=0.03)
    # Feet rest on the floor: the foot capsules touch Y = 0 from above.
    for foot in ("l_foot", "r_foot"):
        k = bv.PRIMITIVE_INDEX[foot]
        bottom = min(caps.p0[0, k, 1], caps.p1[0, k, 1]) - caps.radius[k]
        assert bottom == pytest.approx(0.0, abs=2e-3)


# --------------------------------------------------------------------------------------------- visibility, ground truth
def test_rest_pose_is_fully_visible_from_the_front():
    for stature, eye_height in ((1.70, 1.5), (1.45, 1.9), (1.90, 1.2)):
        s = BodyScale.default(stature)
        v = visibility(Pose.rest(), np.array([[0.0, eye_height, 2.6]]), s)[0]
        hidden = {LANDMARK_NAMES[i]: float(v[i]) for i in range(NUM_LANDMARKS) if v[i] < 0.95}
        assert not hidden, (stature, hidden)


def test_hand_in_front_of_the_chest_is_seen_from_the_front_only():
    s = scale()
    pose = ik.move_limb_end(Pose.rest(), s, "l_arm", np.array([0.0, 0.72, 0.16]) * STATURE)
    v = visibility(pose, np.stack([FRONT, BACK]), s)
    for name in ("l_wrist", "l_hand"):
        assert v[0, L(name)] > 0.95  # in front of the chest, facing the camera
        assert v[1, L(name)] < 0.05  # the trunk is in the way when seen from behind


def test_hands_clasped_behind_the_back_are_hidden_from_the_front():
    s = scale()
    pose = ik.move_limb_end(Pose.rest(), s, "l_arm", np.array([0.03, 0.55, -0.13]) * STATURE)
    pose = ik.move_limb_end(pose, s, "r_arm", np.array([-0.03, 0.55, -0.13]) * STATURE)
    v = visibility(pose, np.stack([FRONT, BACK]), s)
    for name in ("l_wrist", "r_wrist", "l_hand", "r_hand"):
        assert v[0, L(name)] < 0.05
        assert v[1, L(name)] > 0.95


def test_far_arm_is_hidden_in_a_side_view():
    s = scale()
    v = visibility(Pose.rest(), np.stack([LEFT_SIDE, RIGHT_SIDE]), s)
    far_from_left = ("r_shoulder", "r_elbow", "r_wrist", "r_hand")
    far_from_right = ("l_shoulder", "l_elbow", "l_wrist", "l_hand")
    for name in far_from_left:
        assert v[0, L(name)] < 0.05 and v[1, L(name)] > 0.95
    for name in far_from_right:
        assert v[1, L(name)] < 0.05 and v[0, L(name)] > 0.95


def test_face_is_hidden_from_behind_and_ears_are_seen_from_the_front_and_back():
    s = scale()
    v = visibility(Pose.rest(), np.stack([FRONT, BACK, LEFT_SIDE]), s)
    for name in ("nose", "l_eye", "r_eye"):
        assert v[0, L(name)] > 0.95 and v[1, L(name)] < 0.05
    for name in ("l_ear", "r_ear"):
        assert v[0, L(name)] > 0.95 and v[1, L(name)] > 0.95
    assert v[2, L("l_ear")] > 0.95 and v[2, L("r_ear")] < 0.05  # in profile only the near ear
    assert v[2, L("nose")] > 0.95  # the nose is on the silhouette


def test_derived_midpoints_are_seen_when_the_body_region_they_stand_for_is_in_view():
    """Side views: the far shoulder, hip and ear are hidden, yet the trunk, neck and face they span are plainly in
    view (a network draws the far joint behind the near one). The old rule (minimum of the parents) hid them."""
    # Arms forward, so that the hanging arm does not cover the near hip in the side view.
    pose = Pose.rest()
    for side in ("l", "r"):
        pose.quat[JOINT_INDEX[f"{side}_shoulder"]] = to_quat(f"{side}_shoulder", flexion=90)
    v = visibility(pose, np.stack([LEFT_SIDE, RIGHT_SIDE, BACK]))
    for k, (near, far) in enumerate((("l", "r"), ("r", "l"))):
        for a, mid in (("shoulder", "shoulder_mid"), ("hip", "hip_mid"), ("ear", "ear_mid")):
            assert v[k, L(f"{far}_{a}")] < 0.05 and v[k, L(f"{near}_{a}")] > 0.95, (k, a)
            assert v[k, L(mid)] > 0.95, (k, mid)
        assert v[k, L("eye_mid")] > 0.95  # the bridge of the nose is on the profile
    # From behind: the shoulders, hips and ears are in view, the face is not - and neither is the eye midpoint.
    assert min(v[2, L(n)] for n in ("shoulder_mid", "hip_mid", "ear_mid")) > 0.95 and v[2, L("eye_mid")] < 0.05


def test_derived_midpoints_are_never_less_visible_than_both_parents():
    """A midpoint is computed from its parents: when both are seen it is measured, whatever covers the body centre
    (forearms folded in front of the chest hide the sternum, not the shoulders)."""
    s = scale()
    folded = ik.move_limb_end(Pose.rest(), s, "l_arm", np.array([-0.05, 0.75, 0.13]) * STATURE)
    folded = ik.move_limb_end(folded, s, "r_arm", np.array([0.05, 0.72, 0.15]) * STATURE)
    rng = np.random.default_rng(3)
    eyes = np.concatenate([np.stack([FRONT, BACK, LEFT_SIDE, RIGHT_SIDE]),
                           rng.normal(size=(20, 3)) * np.array([2.0, 0.4, 2.0]) + np.array([0.0, 1.5, 0.0])])
    for pose in (Pose.rest(), folded):
        v = visibility(pose, eyes, s)
        for k, (a, b) in enumerate(DERIVED_PAIRS):
            assert np.all(v[:, NUM_BASE_LANDMARKS + k] >= np.minimum(v[:, a], v[:, b]) - 1e-6)
    v = visibility(folded, FRONT[None], s)[0]
    assert v[L("l_shoulder")] > 0.95 and v[L("r_shoulder")] > 0.95 and v[L("shoulder_mid")] > 0.95


def test_contact_points_inside_another_limb_are_seen_where_the_joined_surface_faces_the_camera():
    """Concern F: a landmark in contact at another limb's joint centre lies inside that limb's capsule and used to be
    predicted hidden from every heading (clasped hands of E03 'pull', the palm on the elbow of E05 'left'), so those
    contacts were never scored. A hand on the hip stays hidden from the far side."""
    from posekiosk.posekit import io
    from posekiosk.posekit.schema import resolve_poses

    library = __import__("pathlib").Path(__file__).resolve().parents[2] / "library"
    headings = np.radians(np.arange(-180.0, 180.0, 15.0))
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=75.0, height_m=1.9, pitch_deg=20.0)

    def table(ex_id: str, key: str) -> np.ndarray:
        pose = resolve_poses(io.load_exercise(library / f"{ex_id}.exercise.json"))[key]
        lm, _ = pose_landmarks(pose.quat, scale())
        return bv.visibility_for_headings(lm, STATURE, cam, 2.5, headings)

    at = {int(round(math.degrees(h))): k for k, h in enumerate(headings)}
    clasp = table("clasp_push_forward", "pull")
    for name in ("l_hand", "r_hand"):
        assert clasp[at[0], L(name)] > 0.95 and clasp[at[-180], L(name)] < 0.05  # in front of the chest
        assert int(np.sum(clasp[:, L(name)] > 0.5)) >= 9, clasp[:, L(name)]
    palm = table("overhead_triceps", "left")[:, L("r_hand")]
    assert int(np.sum(palm > 0.5)) >= 20, palm
    hips = table("side_lunge", "wide")
    assert hips[at[0], L("l_wrist")] > 0.95 and hips[at[0], L("r_wrist")] > 0.95
    # +90: turned toward their own left, the right side faces the camera and the left hand is on the far hip.
    assert hips[at[90], L("l_wrist")] < 0.05 and hips[at[90], L("r_wrist")] > 0.95
    assert hips[at[-90], L("r_wrist")] < 0.05 and hips[at[-90], L("l_wrist")] > 0.95


def test_a_contact_on_the_far_side_of_a_thick_body_part_stays_hidden():
    """The radial rule keeps the side: a point just inside the back of the head is hidden from the front, a point
    just inside its face side is seen; a point on a thin limb's axis (a hand closed around it) is seen from both."""
    s = scale()
    pos, _, lm = grounded_joints(Pose.rest().quat, s)
    caps = bv.body_primitives(pos, lm, s)
    head = bv.PRIMITIVE_INDEX["head"]
    centre = 0.5 * (caps.p0[head] + caps.p1[head]).astype(np.float64)
    r = float(caps.radius[head])
    eyes = np.stack([FRONT, BACK])
    for depth, seen_from in ((0.85, 1), (-0.85, 0)):  # behind the head: seen from the back only, and vice versa
        probe = lm.astype(np.float64).copy()
        probe[L("l_hand")] = centre + np.array([0.0, 0.0, -depth * r])
        v = bv.landmark_visibility(probe, caps, eyes, softness=0.012 * STATURE)[:, L("l_hand")]
        assert v[seen_from] > 0.95 and v[1 - seen_from] < 0.05, (depth, v)
    forearm = bv.PRIMITIVE_INDEX["r_forearm"]
    probe = lm.astype(np.float64).copy()
    probe[L("l_hand")] = 0.5 * (caps.p0[forearm] + caps.p1[forearm])  # on the right forearm's axis
    v = bv.landmark_visibility(probe, caps, np.stack([FRONT, RIGHT_SIDE]), softness=0.012 * STATURE)
    assert np.all(v[:, L("l_hand")] > 0.95), v[:, L("l_hand")]
    assert bool(bv.WRAPPABLE[forearm]) and not bool(bv.WRAPPABLE[head])


def test_silhouette_is_soft_continuous_and_monotone():
    """Slide the left hand from beside the hip to behind the lower back: visibility falls smoothly from 1 to 0."""
    s = scale()
    pos, _, lm = grounded_joints(Pose.rest().quat, s)
    caps = bv.body_primitives(pos, lm, s)
    start = lm[L("l_hand")].astype(np.float64)
    end = np.array([0.0, start[1], -0.25 * STATURE])
    ts = np.linspace(0.0, 1.0, 81)
    batch = np.repeat(lm[None].astype(np.float64), len(ts), axis=0)
    batch[:, L("l_hand")] = start + ts[:, None] * (end - start)
    v = bv.landmark_visibility(batch, caps, FRONT, softness=0.02)[:, L("l_hand")]
    assert v[0] > 0.99 and v[-1] < 0.01
    assert np.all(np.diff(v) <= 1e-6), "visibility must not increase while the hand slides behind the body"
    assert np.any((v > 0.1) & (v < 0.9)), "the transition is soft"
    assert np.max(np.abs(np.diff(v))) < 0.35, "no jumps"


def test_batched_eye_points_match_one_at_a_time():
    s = scale()
    rng = np.random.default_rng(0)
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["l_elbow"]] = to_quat("l_elbow", flexion=80)
    pos, _, lm = grounded_joints(pose.quat, s)
    caps = bv.body_primitives(pos, lm, s)
    eyes = rng.normal(size=(7, 3)) * np.array([2.0, 0.3, 2.0]) + np.array([0.0, 1.5, 0.0])
    together = bv.landmark_visibility(lm, caps, eyes)
    for k in range(len(eyes)):
        assert np.allclose(together[k], bv.landmark_visibility(lm, caps, eyes[k]), atol=1e-6)
    assert together.dtype == np.float32 and np.all((together >= 0.0) & (together <= 1.0))


def test_segment_distance_matches_dense_sampling():
    rng = np.random.default_rng(1)
    p1, q1, p2, q2 = (rng.normal(size=(300, 3)) for _ in range(4))
    q2[:20] = p2[:20]  # spheres
    q1[20:30] = p1[20:30]  # points
    d = bv._segment_distance(p1, q1, p2, q2)
    s = np.linspace(0.0, 1.0, 241)
    a = p1[:, None, :] + (q1 - p1)[:, None, :] * s[None, :, None]
    b = p2[:, None, :] + (q2 - p2)[:, None, :] * s[None, :, None]
    brute = np.min(np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1), axis=(1, 2))
    assert np.all(d <= brute + 1e-9)
    assert np.allclose(d, brute, atol=2e-2)


# --------------------------------------------------------------------------------------------------- the compiler API
def test_visibility_for_headings_shape_and_convention():
    s = scale()
    _, _, lm = grounded_joints(Pose.rest().quat, s)
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=90.0, height_m=1.6, pitch_deg=12.0)
    headings = np.radians(np.arange(-180.0, 180.0, 15.0))
    vis = bv.visibility_for_headings(lm, STATURE, cam, 2.6, headings)
    assert vis.shape == (len(headings), NUM_LANDMARKS) and vis.dtype == np.float32
    at = {int(round(math.degrees(h))): row for h, row in zip(headings, vis, strict=True)}
    assert np.all(at[0] > 0.95)  # facing the kiosk: everything visible
    assert at[-180][L("nose")] < 0.05  # back to the camera
    # Heading +90: turned toward their own left, so the camera is on their right and the left arm is the far arm.
    assert at[90][L("l_wrist")] < 0.05 and at[90][L("r_wrist")] > 0.95
    assert at[-90][L("r_wrist")] < 0.05 and at[-90][L("l_wrist")] > 0.95


def test_visibility_for_headings_equals_a_world_frame_ray_test():
    """Placing the body in the world (P_w = root + R_y(psi) P_b) and casting from the camera gives the same map."""
    s = scale()
    pose = Pose.rest()
    pose.quat[JOINT_INDEX["r_elbow"]] = to_quat("r_elbow", flexion=70)
    _, _, lm = grounded_joints(pose.quat, s)
    cam = CameraModel.from_fov(1280, 720, hfov_deg=80.0, height_m=1.9, pitch_deg=20.0)
    headings = np.radians([-60.0, 0.0, 35.0, 120.0])
    vis = bv.visibility_for_headings(lm, STATURE, cam, 2.2, headings)
    caps = bv.body_primitives(None, lm, STATURE)
    root = np.array([0.0, 0.0, -2.2])
    for psi, row in zip(headings, vis, strict=True):
        r = rot_y(psi).astype(np.float64)
        world = bv.Capsules(caps.p0 @ r.T + root, caps.p1 @ r.T + root, caps.radius)
        direct = bv.landmark_visibility(lm @ r.T + root, world, cam.centre_w, softness=bv.DEFAULT_SOFTNESS * STATURE)
        assert np.allclose(row, direct, atol=1e-5)


def test_several_poses_at_once_equal_one_at_a_time():
    """The compiler computes every key pose's table in one vectorised call: identical to one call per pose."""
    s = scale()
    poses = [Pose.rest(), Pose.rest()]
    poses[1].quat[JOINT_INDEX["l_shoulder"]] = to_quat("l_shoulder", flexion=100)
    poses[1].quat[JOINT_INDEX["r_elbow"]] = to_quat("r_elbow", flexion=90)
    lms = np.stack([grounded_joints(p.quat, s)[2] for p in poses])
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=75.0, height_m=1.9, pitch_deg=20.0)
    headings = np.radians(np.arange(0.0, 360.0, 15.0))
    together = bv.visibility_for_headings(lms, STATURE, cam, 2.5, headings)
    assert together.shape == (2, len(headings), NUM_LANDMARKS)
    for k in range(2):
        assert np.allclose(together[k], bv.visibility_for_headings(lms[k], STATURE, cam, 2.5, headings), atol=1e-6)


def test_bad_input_is_rejected():
    lm, _ = pose_landmarks(Pose.rest().quat)
    caps = bv.body_primitives(None, lm, 1.0)
    with pytest.raises(ValueError):
        bv.landmark_visibility(lm, caps, FRONT, softness=0.0)
    with pytest.raises(ValueError):
        bv.body_primitives(None, lm[:5], 1.0)
    with pytest.raises(ValueError):
        bv.body_primitives(None, lm, -1.0)
    cam = CameraModel.from_fov(640, 480)
    with pytest.raises(ValueError):
        bv.visibility_for_headings(lm, 1.0, cam, 0.0, np.zeros(1))
