"""Properties of the grading layer: zero at the baseline, full marks at the goal, constraints only subtract, honest gate."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, qslerp
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_LANDMARKS, NUM_SEGMENTS, SEGMENT_INDEX, SEGMENT_NAMES
from posekiosk.core.types import BodyScale, Pose, Relation
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.scoring.grade import GradeParams, grade, make_leg, select_cell
from posekiosk.scoring.matcher import TargetSpec, heading_grid, match_grid
from posekiosk.scoring.synth import synth_observation

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
ROOT = np.array([0.0, 0.0, -2.6], dtype=np.float32)
HEADINGS = heading_grid(0.0, 30.0, 5.0)
CAM = CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=1.9, pitch_deg=20)
SCALE = BodyScale.default(1.7)


def J(name: str) -> int:
    return JOINT_INDEX[name]


def spec(dead_deg: float = 5.0, tau_deg: float = 10.0) -> TargetSpec:
    return TargetSpec.uniform(tol_deg=dead_deg, falloff_deg=tau_deg)


def neck_tilt(deg: float) -> Pose:
    pose = Pose.rest()
    pose.quat[J("neck")] = q_from_axis_angle(Z, math.radians(deg))
    return pose


def arms_up(deg: float) -> Pose:
    pose = Pose.rest()
    pose.quat[J("l_shoulder")] = q_from_axis_angle(Z, math.radians(deg))
    pose.quat[J("r_shoulder")] = q_from_axis_angle(Z, -math.radians(deg))
    return pose


def run(goal: Pose, performed: Pose, baseline: Pose | None = None, sp: TargetSpec | None = None,
        drop=(), relations=None, heading: float = 0.0, noise: float = 0.0, seed: int = 0, headings=None,
        camera: CameraModel = CAM, root: np.ndarray = ROOT):
    sp = sp or spec()
    if headings is not None:
        sp.expected_heading = float(heading)
    if relations:
        sp.relations = relations
    baseline = baseline or Pose.rest()
    goal_b, _ = pose_landmarks(goal.quat, SCALE)
    base_b, _ = pose_landmarks(baseline.quat, SCALE)
    leg = make_leg(base_b, goal_b, sp.relations, stature_m=SCALE.stature_m)
    obs = synth_observation(performed.quat, SCALE, camera, root, heading, noise_px=noise, drop=drop,
                            rng=np.random.default_rng(seed))
    # Path samples from baseline to goal let the heading be taken from wherever the visitor currently is.
    ts = np.linspace(0.0, 1.0, 6)
    path = qslerp(baseline.quat[None], goal.quat[None], ts[:, None])
    targets, _ = pose_landmarks(path, SCALE)
    grid = match_grid(targets, sp, obs, camera, root, HEADINGS if headings is None else headings, SCALE.stature_m,
                      baseline_b=base_b)
    t, h = select_cell(grid, goal_index=len(ts) - 1)
    return grade(grid, sp, leg, t, h)


# ------------------------------------------------------------------------------------------------------------ endpoints
@pytest.mark.parametrize("goal", [neck_tilt(30), arms_up(90), arms_up(150)])
def test_baseline_scores_zero_and_goal_scores_one(goal):
    at_rest = run(goal, Pose.rest())
    at_goal = run(goal, goal)
    assert at_rest.score < 0.02, at_rest.score
    assert at_goal.score > 0.98, at_goal.score
    # A fully visible visitor must never be held back by the coverage gate.
    assert at_goal.gate > 0.99 and at_goal.coverage > 0.7 and at_goal.compliance > 0.99


def test_standing_still_cannot_score_even_when_most_of_the_body_matches():
    """A neck stretch differs from standing only at the head: a plain weighted mean would give a high mark."""
    goal = neck_tilt(30)
    g = run(goal, Pose.rest())
    assert g.score < 0.02
    assert int(g.active.sum()) >= 1 and bool(g.active[SEGMENT_INDEX["ear_line"]])
    assert not bool(g.active[SEGMENT_INDEX["l_thigh"]])


def test_score_moves_from_the_first_degree_and_is_monotone():
    goal = neck_tilt(30)
    scores = [run(goal, neck_tilt(d)).score for d in (0, 5, 10, 15, 20, 25, 30)]
    assert all(b >= a - 1e-4 for a, b in zip(scores, scores[1:])), scores
    assert scores[2] > scores[0] + 0.05  # already visibly above zero a third of the way in
    assert 0.3 < scores[3] < 0.8  # half-way is roughly half marks
    assert scores[-1] > 0.98


def test_overshoot_beyond_the_dead_band_is_penalised_only_by_precision():
    """Going past the goal is graded against the goal itself; a caller offers overshoot goals to forgive it."""
    goal = arms_up(90)
    over = run(goal, arms_up(110))
    assert 0.3 < over.score < 0.95


# ---------------------------------------------------------------------------------------------------------- constraints
def test_broken_constraint_subtracts_but_cannot_add():
    goal = arms_up(90)
    clean = run(goal, goal)
    leaning = arms_up(90)
    leaning.quat[J("spine")] = q_from_axis_angle(Z, math.radians(25))  # arms are still raised, but the trunk leans
    bent = run(goal, leaning)
    assert bent.compliance < clean.compliance - 0.15
    assert bent.score < clean.score - 0.1
    assert bent.score >= GradeParams().compliance_min * bent.achievement * bent.gate - 1e-6

    only_leaning = Pose.rest()
    only_leaning.quat[J("spine")] = q_from_axis_angle(Z, math.radians(25))
    assert run(goal, only_leaning).score < 0.2  # moving a constraint never earns points


# ------------------------------------------------------------------------------------------------------------- coverage
def test_hiding_the_active_limbs_closes_the_gate():
    goal = arms_up(90)
    hidden = ("l_elbow", "l_wrist", "l_hand", "r_elbow", "r_wrist", "r_hand")
    g = run(goal, goal, drop=hidden)
    assert g.coverage < 0.35 and not g.can_see and g.score < 0.05


def test_partial_occlusion_reduces_coverage_smoothly_and_withholds_the_grade():
    """Coverage falls with the share that was not reported; the grade is then not a measurement ("a landmark that
    was not measured is never excused"): withheld, never a number of what is left. The forearm that is missing
    altogether although the view shows it counts as not moved in the achievement (round 2: hiding never pays, even
    below the share that withholds the frame)."""
    goal = arms_up(90)
    g = run(goal, goal, drop=("l_wrist", "l_hand"))
    assert 0.4 < g.coverage < 0.95 and g.measured < GradeParams().see_measured
    assert not g.can_see and g.score == 0.0
    assert g.missing is not None and bool(g.missing[SEGMENT_INDEX["l_forearm"]])
    whole = run(goal, goal)
    assert whole.measured > 0.99 and whole.con_measured > 0.99 and whole.can_see
    assert whole.missing is not None and not whole.missing.any()
    assert g.ungated < whole.ungated - 0.1  # the missing forearm cannot keep its credit


def test_an_element_missing_altogether_counts_as_not_moved_and_never_pays():
    """Round 2 (finding 5): elements the view shows only partly (the face through ``ear_mid``, a far-side limb) need
    not be reported for a frame to be a measurement, so a lazy visitor who hid them was graded on the rest and won
    (hands-behind-back opener, lazy head: 0.71 fail -> 0.99 pass). An element *missing* altogether - nothing reported
    at an end, a derived midpoint without either parent - although the view shows it counts as not moved. An element
    that is only unmeasurable (the far ear dropped, the near one reported: ``ear_mid`` unreported but present) is left
    out as before."""
    goal = neck_tilt(30)
    seen_lazy = run(goal, Pose.rest())
    hidden = run(goal, goal, drop=("nose", "l_eye", "r_eye", "l_ear", "r_ear", "head_top"))
    honest = run(goal, goal, drop=("l_ear",))  # only the far ear: ear_mid unreported, but present
    assert hidden.missing is not None and bool(hidden.missing[SEGMENT_INDEX["ear_line"]])
    assert hidden.achievement <= seen_lazy.achievement + 0.02 and hidden.score <= seen_lazy.score + 0.02
    assert honest.missing is not None and not bool(honest.missing[SEGMENT_INDEX["face"]])


def test_an_unreported_constraint_withholds_the_grade_unless_it_is_outside_the_picture():
    """Hiding the limb that should stay put must not pay either: compliance is computed over the reported
    constraints, so a frame without a good part of them cannot vouch for the rest of the body - withheld. A constraint
    outside the picture is one this view cannot show (like a predicted self-occlusion): it is not counted against the
    frame."""
    goal = arms_up(90)
    legs = ("l_knee", "l_ankle", "l_heel", "l_big_toe", "r_knee", "r_ankle", "r_heel", "r_big_toe")
    g = run(goal, goal, drop=legs)
    assert g.measured > 0.99 and g.con_measured < GradeParams().see_constraints and not g.can_see
    assert g.con_lack is not None and SEGMENT_NAMES[int(np.argmax(g.con_lack))].endswith(("thigh", "shin", "foot"))
    # The same legs below the picture of a camera that frames only the upper body: not held against the frame.
    low = CameraModel.from_fov(1920, 1080, hfov_deg=60.0, height_m=1.6, pitch_deg=-5.0)
    lm, _ = pose_landmarks(goal.quat, SCALE)
    uv, _ = low.project(lm + ROOT)
    out = [n for n in legs if uv[LANDMARK_INDEX[n], 1] >= low.height]
    assert len(out) >= 6, out
    framed = run(goal, goal, drop=tuple(out), camera=low)
    assert framed.con_measured > 0.95 and framed.can_see and framed.score > 0.9


def test_predicted_occlusion_is_neither_rewarded_nor_punished():
    goal = arms_up(90)
    sp = spec()
    vis = np.ones((1, 1, NUM_LANDMARKS), dtype=np.float32)
    for name in ("l_elbow", "l_wrist", "l_hand"):
        vis[0, 0, LANDMARK_INDEX[name]] = 0.0  # the compiler predicts the left arm is hidden from this view
    sp.visibility, sp.vis_headings = vis, np.array([0.0], dtype=np.float32)
    wrong_left = arms_up(90)
    wrong_left.quat[J("l_shoulder")] = q_from_axis_angle(Z, 0.0)  # left arm actually down, but predicted invisible
    g = run(goal, wrong_left, sp=sp)
    assert g.score > 0.95 and g.coverage > 0.8


# ------------------------------------------------------------------------------------------------------------ relations
def test_contact_relation_is_an_active_element():
    # Arms raised past vertical so the wrists meet overhead (in the image plane for a front-facing visitor).
    goal = arms_up(197)
    goal_b, _ = pose_landmarks(goal.quat, SCALE)
    gap = float(np.linalg.norm(goal_b[LANDMARK_INDEX["l_wrist"]] - goal_b[LANDMARK_INDEX["r_wrist"]]))
    assert gap < 0.08  # the authored pose really has the hands together
    rel = [Relation(a=LANDMARK_INDEX["l_wrist"], b=LANDMARK_INDEX["r_wrist"], offset_b=np.zeros(3, np.float32),
                    radius=0.06, falloff=0.06, weight=2.0, label="hands together")]
    together = run(goal, goal, relations=rel)
    apart = run(goal, arms_up(165), relations=rel)  # arms up but hands half a metre apart
    assert together.rel_active[0] and together.rel_closeness[0] > 0.98 and together.score > 0.97
    assert apart.rel_closeness[0] < 0.6 and apart.score < together.score - 0.2


def test_motion_along_the_line_of_sight_closes_the_gate_instead_of_guessing():
    """Arms pushed straight toward the camera are almost invisible motion from the front: say so, do not grade."""
    goal = Pose.rest()
    for side in ("l", "r"):
        goal.quat[J(f"{side}_shoulder")] = q_from_axis_angle(X, -math.radians(77))  # arms forward, along the view ray
    g = run(goal, goal)
    assert g.coverage < 0.6 and g.score < 0.8
    # The same pose seen side-on is fully gradable.
    side_on = run(goal, goal, heading=math.radians(90), headings=heading_grid(math.radians(90), 30.0, 5.0))
    assert side_on.coverage > 0.8 and side_on.score > 0.97


# ---------------------------------------------------------------------------------------------------------- robustness
def test_noise_does_not_create_score_at_rest_or_destroy_it_at_the_goal():
    goal = arms_up(90)
    rest = [run(goal, Pose.rest(), noise=4.0, seed=s).score for s in range(25)]
    done = [run(goal, goal, noise=4.0, seed=100 + s).score for s in range(25)]
    assert max(rest) < 0.08, max(rest)
    assert min(done) > 0.85 and float(np.mean(done)) > 0.93, (min(done), float(np.mean(done)))


def test_heading_offset_does_not_change_the_grade():
    goal = arms_up(90)
    for deg in (-25, 20):
        g = run(goal, goal, heading=math.radians(deg))
        assert g.score > 0.97, (deg, g.score)


def test_progress_is_the_share_of_the_range_whatever_the_size_of_the_movement():
    """``progress`` (the runner's partial-range credit) is 0 at the baseline, 1 at the goal and about the share of the
    range in between - for a 30 degree neck tilt as for a 150 degree arm raise, where the achievement differs a lot
    (the precision kernel is absolute: 70 % of a large movement is outside it, 70 % of a small one is not)."""
    for goal, part in ((neck_tilt(30), neck_tilt), (arms_up(150), arms_up)):
        full = 30.0 if goal is not None and part is neck_tilt else 150.0
        assert run(goal, Pose.rest()).progress < 0.05
        assert run(goal, goal).progress > 0.97
        for share in (0.5, 0.7):
            g = run(goal, part(share * full))
            assert g.progress == pytest.approx(share, abs=0.08), (full, share, g.progress)
    small, large = run(neck_tilt(30), neck_tilt(21)), run(arms_up(150), arms_up(105))
    assert small.achievement > large.achievement + 0.25  # the gap the progress credit closes


def test_the_gate_judges_the_view_share_against_the_plan_but_never_excuses_a_hidden_limb():
    """Arms pushed toward the camera: from the front most of the motion is along the line of sight (the view share is
    low). When the leg's plan expects exactly that view (``coverage_ref``), the gate opens for a visitor who does
    it; hiding a limb still closes it. The relief is bounded (``coverage_ref_floor``): a view this poor stays "cannot
    see well enough" by default."""
    goal = Pose.rest()
    for side in ("l", "r"):
        goal.quat[J(f"{side}_shoulder")] = q_from_axis_angle(X, -math.radians(77))
    plain = run(goal, goal)
    assert plain.coverage < 0.5 and plain.gate < 0.5  # judged against a full view: not a measurement
    sp = spec()
    goal_b, _ = pose_landmarks(goal.quat, SCALE)
    base_b, _ = pose_landmarks(Pose.rest().quat, SCALE)
    path = qslerp(Pose.rest().quat[None], goal.quat[None], np.linspace(0.0, 1.0, 6)[:, None])
    targets, _ = pose_landmarks(path, SCALE)

    def graded(floor: float, drop=()):
        leg = make_leg(base_b, goal_b, stature_m=SCALE.stature_m, params=GradeParams(coverage_ref_floor=floor))
        leg.coverage_ref = plain.coverage  # what the plan expects from this facing
        obs = synth_observation(goal.quat, SCALE, CAM, ROOT, 0.0, drop=drop)
        grid = match_grid(targets, sp, obs, CAM, ROOT, HEADINGS, SCALE.stature_m, baseline_b=base_b)
        t, h = select_cell(grid, goal_index=5)
        return grade(grid, sp, leg, t, h)

    planned = graded(0.0)
    assert planned.gate > 0.99 and planned.score > 0.95 and planned.coverage == pytest.approx(plain.coverage, abs=0.02)
    hidden = graded(0.0, drop=("l_elbow", "l_wrist", "l_hand"))
    assert hidden.gate < 0.7 and hidden.score < 0.7  # the plan never excuses a limb that was not measured
    bounded = graded(GradeParams().coverage_ref_floor)
    assert not bounded.can_see and not bounded.view_ok and bounded.score == 0.0


def test_the_gate_is_a_withhold_or_show_switch_and_ungated_is_what_the_measured_part_supports():
    """Patent experiment E5: a band in which the gate attenuates the shown score produced more misleading numbers and
    silent false fails than a switch with an instruction. The grade is either shown as it is (gate 1) or withheld
    (gate 0, ``can_see`` False, a cue says why) - never a lowered number while claiming to see."""
    goal = arms_up(90)
    full = run(goal, goal)
    assert full.can_see and full.gate == 1.0 and full.ungated == pytest.approx(full.achievement * full.compliance)
    assert full.score == pytest.approx(full.ungated)
    part = run(goal, goal, drop=("l_wrist",))  # a forearm and a hand unmeasured: not a measurement, never a low number
    assert not part.can_see and part.gate == 0.0 and part.score == 0.0
    # (round 2: the missing forearm counts as not moved in what the frame supports - hiding never raises it)
    assert part.ungated < full.ungated
    closed = run(goal, goal, drop=("l_elbow", "l_wrist", "l_hand"))
    assert not closed.can_see and closed.gate < GradeParams().see_gate
    assert closed.cover is not None and float(closed.cover[SEGMENT_INDEX["l_forearm"]]) == 0.0
    assert float(closed.cover[SEGMENT_INDEX["r_forearm"]]) > 0.8  # measured; most of its excursion in view


def test_leg_between_two_key_poses_uses_the_previous_pose_as_baseline():
    start, goal = arms_up(60), arms_up(150)
    assert run(goal, start, baseline=start).score < 0.02
    mid = run(goal, arms_up(105), baseline=start).score
    assert 0.25 < mid < 0.8
    assert run(goal, goal, baseline=start).score > 0.98
    assert NUM_SEGMENTS == len(run(goal, goal, baseline=start).closeness)
