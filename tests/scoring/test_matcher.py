"""Properties the matcher must satisfy (docs/ARCHITECTURE.md section 9.2), checked on synthetic ground truth."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, qmul
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_SEGMENTS, SEGMENT_INDEX
from posekiosk.core.types import BodyScale, Pose, Relation
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.scoring.matcher import MatchParams, TargetSpec, heading_grid, match, match_grid
from posekiosk.scoring.synth import synth_observation

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
ROOT = np.array([0.1, 0.0, -2.6], dtype=np.float32)
HEADINGS = heading_grid(0.0, 60.0, 5.0)


def J(name: str) -> int:
    return JOINT_INDEX[name]


def cam(pitch_deg: float = 20.0, height: float = 1.9, hfov: float = 75.0) -> CameraModel:
    return CameraModel.from_fov(1920, 1080, hfov_deg=hfov, height_m=height, pitch_deg=pitch_deg)


def t_pose(abduction_deg: float = 90.0) -> Pose:
    pose = Pose.rest()
    a = math.radians(abduction_deg)
    pose.quat[J("l_shoulder")] = q_from_axis_angle(Z, a)
    pose.quat[J("r_shoulder")] = q_from_axis_angle(Z, -a)
    return pose


def random_pose(rng: np.random.Generator, spread: float = 0.9) -> Pose:
    pose = Pose.rest()
    for name in ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "spine", "chest", "neck"):
        axis = rng.normal(size=3)
        limit = spread if "shoulder" in name else spread * 0.45
        pose.quat[J(name)] = q_from_axis_angle(axis, rng.uniform(-limit, limit))
    for name in ("l_elbow", "r_elbow"):
        pose.quat[J(name)] = q_from_axis_angle(X, -rng.uniform(0.0, 1.8))
    for name in ("l_knee", "r_knee"):
        pose.quat[J(name)] = q_from_axis_angle(X, rng.uniform(0.0, 1.2))
    return pose


def arm_weighted_spec() -> TargetSpec:
    spec = TargetSpec.uniform()
    w = np.full(NUM_SEGMENTS, 0.02, dtype=np.float32)
    for name in ("l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm"):
        w[SEGMENT_INDEX[name]] = 0.2
    spec.weights = w / w.sum()
    return spec


# ----------------------------------------------------------------------------------------------------- self-consistency
@pytest.mark.parametrize("pitch", [0.0, 12.0, 28.0])
@pytest.mark.parametrize("stature", [1.45, 1.72, 1.90])
def test_noiseless_self_projection_scores_one(pitch, stature):
    rng = np.random.default_rng(int(pitch * 10 + stature * 100))
    camera = cam(pitch)
    scale = BodyScale.default(stature)
    for _ in range(6):
        pose = random_pose(rng)
        heading = math.radians(float(rng.choice([-30, -10, 0, 15, 40])))
        root = np.array([rng.uniform(-0.6, 0.6), 0.0, -rng.uniform(2.0, 3.4)], dtype=np.float32)
        obs = synth_observation(pose.quat, scale, camera, root, heading)
        target, _ = pose_landmarks(pose.quat, scale)
        res = match(target, TargetSpec.uniform(), obs, camera, root, HEADINGS, stature)
        assert res.score > 0.995, (pitch, stature, res.score)
        assert res.coverage > 0.95
        assert abs(res.heading - heading) < math.radians(10.1)


def test_ghost_coincides_with_observation_for_a_perfect_match():
    camera, scale = cam(), BodyScale.default(1.7)
    pose = t_pose()
    obs = synth_observation(pose.quat, scale, camera, ROOT, 0.0)
    target, _ = pose_landmarks(pose.quat, scale)
    res = match(target, TargetSpec.uniform(), obs, camera, ROOT, HEADINGS, 1.7)
    assert np.allclose(res.target_xy, obs.xy, atol=0.05)


# ------------------------------------------------------------------------------------------------------------ monotone
def test_score_rises_monotonically_toward_the_target():
    camera, scale = cam(), BodyScale.default(1.7)
    target, _ = pose_landmarks(t_pose(90).quat, scale)
    spec = arm_weighted_spec()
    scores = []
    for a in range(0, 91, 10):
        obs = synth_observation(t_pose(a).quat, scale, camera, ROOT, 0.0)
        scores.append(match(target, spec, obs, camera, ROOT, HEADINGS, 1.7).score)
    assert all(b >= a - 1e-4 for a, b in zip(scores, scores[1:])), scores
    assert scores[0] < 0.35 and scores[-1] > 0.995, scores
    assert scores[6] < 0.9  # 30 degrees short of the target is clearly not full marks


def test_wrong_pose_scores_low_on_the_segments_that_differ():
    camera, scale = cam(), BodyScale.default(1.7)
    target, _ = pose_landmarks(t_pose(90).quat, scale)
    obs = synth_observation(Pose.rest().quat, scale, camera, ROOT, 0.0)
    res = match(target, TargetSpec.uniform(), obs, camera, ROOT, HEADINGS, 1.7)
    assert res.seg_score[SEGMENT_INDEX["l_upper_arm"]] < 0.05
    assert res.seg_score[SEGMENT_INDEX["l_thigh"]] > 0.99


# ---------------------------------------------------------------------------------------------------------- invariances
def test_invariant_to_stature_and_distance():
    camera = cam()
    pose = random_pose(np.random.default_rng(4))
    for stature, dist in [(1.40, 2.0), (1.70, 2.8), (1.95, 3.6)]:
        scale = BodyScale.default(stature)
        root = np.array([0.0, 0.0, -dist], dtype=np.float32)
        obs = synth_observation(pose.quat, scale, camera, root, 0.0)
        target, _ = pose_landmarks(pose.quat, scale)
        assert match(target, TargetSpec.uniform(), obs, camera, root, HEADINGS, stature).score > 0.995


def test_personalised_proportions_keep_full_marks():
    """A long-armed, short-legged visitor doing the pose correctly scores full marks once their scale is known."""
    camera = cam()
    scale = BodyScale.default(1.6)
    for name in ("l_elbow", "r_elbow", "l_wrist", "r_wrist"):
        scale.joint_scale[J(name)] *= 1.18
    for name in ("l_knee", "r_knee", "l_ankle", "r_ankle"):
        scale.joint_scale[J(name)] *= 0.88
    pose = t_pose(120)
    pose.quat[J("l_elbow")] = q_from_axis_angle(X, -0.9)
    obs = synth_observation(pose.quat, scale, camera, ROOT, 0.0)
    target, _ = pose_landmarks(pose.quat, scale)
    assert match(target, TargetSpec.uniform(), obs, camera, ROOT, HEADINGS, 1.6).score > 0.995
    # Even with only the default proportions the correct pose stays near full marks (directions, not positions).
    generic, _ = pose_landmarks(pose.quat, BodyScale.default(1.6))
    assert match(generic, TargetSpec.uniform(), obs, camera, ROOT, HEADINGS, 1.6).score > 0.93


def test_heading_is_recovered_and_does_not_cost_points():
    camera, scale = cam(), BodyScale.default(1.7)
    pose = random_pose(np.random.default_rng(11))
    target, _ = pose_landmarks(pose.quat, scale)
    for deg in (-45, -20, 25, 50):
        obs = synth_observation(pose.quat, scale, camera, ROOT, math.radians(deg))
        res = match(target, TargetSpec.uniform(), obs, camera, ROOT, HEADINGS, 1.7)
        assert res.score > 0.99, (deg, res.score)
        assert abs(math.degrees(res.heading) - deg) <= 5.01


# -------------------------------------------------------------------------------------------------------- observability
def test_unobservable_tilt_costs_less_than_visible_error():
    """Leaning an in-plane arm 18 degrees out of the image plane must cost less than turning it 18 degrees in-plane."""
    camera, scale = cam(pitch_deg=0.0, height=1.3), BodyScale.default(1.7)
    target, _ = pose_landmarks(t_pose(90).quat, scale)
    spec = arm_weighted_spec()
    out_of_plane = t_pose(90)
    out_of_plane.quat[J("l_shoulder")] = qmul(q_from_axis_angle(Y, -math.radians(18)), q_from_axis_angle(Z, math.pi / 2))
    in_plane = t_pose(90)
    in_plane.quat[J("l_shoulder")] = q_from_axis_angle(Z, math.pi / 2 - math.radians(18))
    root = np.array([0.0, 0.0, -2.6], dtype=np.float32)
    s_out = match(target, spec, synth_observation(out_of_plane.quat, scale, camera, root), camera, root, HEADINGS, 1.7)
    s_in = match(target, spec, synth_observation(in_plane.quat, scale, camera, root), camera, root, HEADINGS, 1.7)
    assert s_out.score > s_in.score + 0.02, (s_out.score, s_in.score)
    assert s_out.seg_score[SEGMENT_INDEX["l_upper_arm"]] > 0.9


def test_elevated_camera_separates_horizontal_forward_from_horizontal_backward():
    """Seen from above, a horizontal arm toward the kiosk projects downward and one pointing away projects upward.

    (Seen from shoulder height both would collapse to a point: this is what camera elevation buys.)
    """
    camera, scale = cam(pitch_deg=25.0, height=2.0), BodyScale.default(1.7)
    forward = Pose.rest()
    forward.quat[J("l_shoulder")] = q_from_axis_angle(X, -math.pi / 2)  # arm straight forward (+Z)
    backward = Pose.rest()
    backward.quat[J("l_shoulder")] = q_from_axis_angle(X, math.pi / 2)  # arm straight backward (-Z), geometry only
    target, _ = pose_landmarks(forward.quat, scale)
    res_ok = match(target, TargetSpec.uniform(), synth_observation(forward.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    res_bad = match(target, TargetSpec.uniform(), synth_observation(backward.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    assert res_ok.seg_score[SEGMENT_INDEX["l_upper_arm"]] > 0.99
    # The two directions differ by twice the elevation of the line of sight (about 26 degrees here) once the
    # unobservable depth sign is given away - clearly penalised, though not a total miss.
    assert res_bad.seg_score[SEGMENT_INDEX["l_upper_arm"]] < 0.75
    assert math.degrees(float(res_bad.seg_err[SEGMENT_INDEX["l_upper_arm"]])) == pytest.approx(26.0, abs=6.0)

    # From shoulder height with no pitch the same two arms are both seen end-on and cannot be told apart.
    level = CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=float(target[LANDMARK_INDEX["l_shoulder"], 1]), pitch_deg=0.0)
    res_level = match(target, TargetSpec.uniform(), synth_observation(backward.quat, scale, level, ROOT), level, ROOT, HEADINGS, 1.7)
    assert res_level.seg_score[SEGMENT_INDEX["l_upper_arm"]] > res_bad.seg_score[SEGMENT_INDEX["l_upper_arm"]] + 0.2


def test_line_of_sight_mirror_ambiguity_is_real_and_documented():
    """Two directions that are mirror images through the plane normal to the line of sight are indistinguishable.

    This is the fundamental single-camera ambiguity the matcher resolves in the visitor's favour; view planning in the
    compiler exists to keep salient segments away from it.
    """
    camera, scale = cam(pitch_deg=25.0, height=2.0), BodyScale.default(1.7)
    forward = Pose.rest()
    forward.quat[J("l_shoulder")] = q_from_axis_angle(X, -math.pi / 2)
    target, _ = pose_landmarks(forward.quat, scale)
    # Build the mirror image of the upper-arm direction through the plane normal to the camera->shoulder ray.
    shoulder_w = target[LANDMARK_INDEX["l_shoulder"]] + ROOT
    ray = shoulder_w - camera.centre_w
    ray = ray / np.linalg.norm(ray)
    d = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    mirrored = d - 2.0 * float(d @ ray) * ray
    from posekiosk.core.rot import q_from_two_vectors

    twin = Pose.rest()
    twin.quat[J("l_shoulder")] = q_from_two_vectors(np.array([0.0, -1.0, 0.0], dtype=np.float32), mirrored)
    res = match(target, TargetSpec.uniform(), synth_observation(twin.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    assert res.seg_score[SEGMENT_INDEX["l_upper_arm"]] > 0.9

    # A pose network that also reports relative depth breaks the tie: the twin is now clearly penalised ...
    res_z = match(target, TargetSpec.uniform(), synth_observation(twin.quat, scale, camera, ROOT, with_depth=True),
                  camera, ROOT, HEADINGS, 1.7)
    assert res_z.seg_score[SEGMENT_INDEX["l_upper_arm"]] < 0.35
    # ... while the correct pose with a depth cue still gets full marks.
    res_ok = match(target, TargetSpec.uniform(), synth_observation(forward.quat, scale, camera, ROOT, with_depth=True),
                   camera, ROOT, HEADINGS, 1.7)
    assert res_ok.seg_score[SEGMENT_INDEX["l_upper_arm"]] > 0.99 and res_ok.score > 0.995


def test_dropped_landmarks_reduce_coverage_not_score():
    camera, scale = cam(), BodyScale.default(1.7)
    pose = t_pose(90)
    target, _ = pose_landmarks(pose.quat, scale)
    full = match(target, TargetSpec.uniform(), synth_observation(pose.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    drop = ("l_wrist", "l_elbow", "l_hand", "l_ankle", "l_heel", "l_big_toe", "l_small_toe")
    part = match(target, TargetSpec.uniform(), synth_observation(pose.quat, scale, camera, ROOT, drop=drop), camera, ROOT, HEADINGS, 1.7)
    assert part.raw_score > 0.995
    assert part.coverage < full.coverage - 0.15
    assert part.seg_reliability[SEGMENT_INDEX["l_forearm"]] == 0.0


def test_predicted_occlusion_silences_a_segment():
    camera, scale = cam(), BodyScale.default(1.7)
    target, _ = pose_landmarks(t_pose(90).quat, scale)
    spec = arm_weighted_spec()
    vis = np.ones((1, 1, len(LANDMARK_INDEX)), dtype=np.float32)
    vis[0, 0, LANDMARK_INDEX["l_wrist"]] = 0.0  # the compiler predicts the left wrist is hidden from this view
    spec.visibility = vis
    spec.vis_headings = np.array([0.0], dtype=np.float32)
    wrong = t_pose(90)
    wrong.quat[J("l_elbow")] = q_from_axis_angle(X, -1.4)  # forearm is actually wrong, but it is predicted invisible
    res = match(target, spec, synth_observation(wrong.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    assert res.seg_reliability[SEGMENT_INDEX["l_forearm"]] == 0.0
    assert res.raw_score > 0.99


# ------------------------------------------------------------------------------------------------------------ relations
def test_contact_relation_distinguishes_hands_together_from_apart():
    camera, scale = cam(), BodyScale.default(1.7)
    together = Pose.rest()
    together.quat[J("l_shoulder")] = q_from_axis_angle(X, -math.radians(60))
    together.quat[J("r_shoulder")] = q_from_axis_angle(X, -math.radians(60))
    together.quat[J("l_shoulder")] = qmul(q_from_axis_angle(Z, -math.radians(22)), together.quat[J("l_shoulder")])
    together.quat[J("r_shoulder")] = qmul(q_from_axis_angle(Z, math.radians(22)), together.quat[J("r_shoulder")])
    target, _ = pose_landmarks(together.quat, scale)
    gap = float(np.linalg.norm(target[LANDMARK_INDEX["l_wrist"]] - target[LANDMARK_INDEX["r_wrist"]]))
    assert gap < 0.25  # the authored pose really has the hands close together
    spec = TargetSpec.uniform()
    spec.weights = spec.weights * 0.5
    spec.relations = [
        Relation(a=LANDMARK_INDEX["l_wrist"], b=LANDMARK_INDEX["r_wrist"], offset_b=np.zeros(3, np.float32),
                 radius=0.08, falloff=0.08, weight=0.5, label="hands together")
    ]
    apart = Pose.rest()
    apart.quat[J("l_shoulder")] = q_from_axis_angle(X, -math.radians(60))
    apart.quat[J("r_shoulder")] = q_from_axis_angle(X, -math.radians(60))
    apart.quat[J("l_shoulder")] = qmul(q_from_axis_angle(Z, math.radians(25)), apart.quat[J("l_shoulder")])
    apart.quat[J("r_shoulder")] = qmul(q_from_axis_angle(Z, -math.radians(25)), apart.quat[J("r_shoulder")])
    ok = match(target, spec, synth_observation(together.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    bad = match(target, spec, synth_observation(apart.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    assert ok.rel_score[0] > 0.99 and ok.score > 0.99
    assert bad.rel_score[0] < 0.2 and bad.score < ok.score - 0.3


def test_critical_failure_caps_the_score():
    camera, scale = cam(), BodyScale.default(1.7)
    target, _ = pose_landmarks(t_pose(90).quat, scale)
    spec = TargetSpec.uniform()
    spec.critical = spec.critical.copy()
    spec.critical[SEGMENT_INDEX["l_upper_arm"]] = True
    wrong = t_pose(90)
    wrong.quat[J("l_shoulder")] = q_from_axis_angle(Z, 0.0)
    res = match(target, spec, synth_observation(wrong.quat, scale, camera, ROOT), camera, ROOT, HEADINGS, 1.7)
    assert res.critical_failed and res.score <= MatchParams().critical_cap + 1e-6


# ------------------------------------------------------------------------------------------------------------ noise/path
def test_realistic_noise_keeps_a_correct_pose_high():
    camera, scale = cam(), BodyScale.default(1.7)
    rng = np.random.default_rng(3)
    pose = t_pose(90)
    target, _ = pose_landmarks(pose.quat, scale)
    scores = [
        match(target, TargetSpec.uniform(), synth_observation(pose.quat, scale, camera, ROOT, noise_px=4.0, rng=rng),
              camera, ROOT, HEADINGS, 1.7).score
        for _ in range(40)
    ]
    assert np.mean(scores) > 0.95 and np.min(scores) > 0.85, (np.mean(scores), np.min(scores))


def test_path_grid_peaks_at_the_true_phase():
    from posekiosk.core.rot import qslerp

    camera, scale = cam(), BodyScale.default(1.7)
    a, b = Pose.rest().quat, t_pose(90).quat
    ts = np.linspace(0.0, 1.0, 11)
    path = qslerp(a[None], b[None], ts[:, None])
    targets, _ = pose_landmarks(path, scale)
    obs = synth_observation(path[7], scale, camera, ROOT, math.radians(10))
    grid = match_grid(targets, arm_weighted_spec(), obs, camera, ROOT, HEADINGS, 1.7)
    t_best, h_best = grid.best()
    assert t_best == 7
    assert abs(math.degrees(float(grid.headings[h_best])) - 10) <= 5.01
    assert grid.raw.shape == (11, len(HEADINGS))
