"""Corrective cues: the right element, the right way, and no flicker (docs/ARCHITECTURE.md section 9.4 item 7)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, qslerp
from posekiosk.core.skeleton_def import LANDMARK_INDEX, SEGMENT_INDEX
from posekiosk.core.types import Pose, Relation
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.scoring.cues import (
    KIND_FACING,
    KIND_SEGMENT,
    KIND_VISIBILITY,
    Cue,
    CueParams,
    CueSelector,
    authored_index,
    classify_direction,
    cue_candidates,
    facing_cue,
    lost_cue,
    match_authored,
    out_of_view_cue,
    segment_corrections,
)
from posekiosk.scoring.grade import grade, make_leg, select_cell
from posekiosk.scoring.matcher import TargetSpec, heading_grid, match_grid
from posekiosk.scoring.runner import ExerciseRunner
from posekiosk.scoring.synth import synth_observation

from . import helpers as H

ARMS = ("l_elbow", "l_wrist", "l_hand", "r_elbow", "r_wrist", "r_hand")


def candidates(goal: Pose, performed: Pose, heading_deg: float = 0.0, camera: CameraModel = H.CAM, relations=None,
               noise: float = 0.0, drop=(), facing_error: float = 0.0, authored=None, form: bool = True):
    """Match one synthetic frame against a leg rest -> goal and return (grade, cue candidates, grid pieces)."""
    cp = H.compiled("goal", goal, relations)
    spec = TargetSpec(weights=cp.importance, tol=cp.dead, falloff=cp.tau, critical=cp.critical, relations=list(cp.relations),
                      expected_heading=math.radians(heading_deg))
    ts = np.linspace(0.0, 1.0, 5)
    path = qslerp(Pose.rest().quat[None], goal.quat[None], ts[:, None])
    targets, _ = pose_landmarks(path, H.SCALE)
    leg = make_leg(targets[0], targets[-1], spec.relations, cp.importance, H.SCALE.stature_m)
    obs = synth_observation(performed.quat, H.SCALE, camera, H.ROOT, math.radians(heading_deg), noise_px=noise, drop=drop,
                            rng=np.random.default_rng(0))
    grid = match_grid(targets, spec, obs, camera, H.ROOT, heading_grid(math.radians(heading_deg), 20.0, 5.0),
                      H.SCALE.stature_m, baseline_b=targets[0])
    t, h = select_cell(grid, len(ts) - 1)
    g = grade(grid, spec, leg, t, h)
    cues = cue_candidates(grid, t, h, g, spec, targets[t], camera, obs, float(grid.headings[h]), facing_error=facing_error,
                          importance=cp.importance, authored=authored, form=form)
    return g, cues, (grid, t, h, targets[t])


def keys(cues) -> list[str]:
    return [c.key for c in cues]


# ------------------------------------------------------------------------------------------------------------- directions
@pytest.mark.parametrize("heading_deg", [0.0, 30.0, -30.0])
def test_an_arm_that_is_too_low_is_told_to_raise(heading_deg):
    _, cues, _ = candidates(H.arms(90), H.arms(60, 90), heading_deg=heading_deg)  # left arm 30 degrees short
    assert keys(cues) == ["segment.l_upper_arm.raise"]  # one cue: the forearm and hand hang on the upper arm
    cue = cues[0]
    assert cue.kind == KIND_SEGMENT and cue.element == "l_upper_arm" and cue.verb == "raise"
    assert cue.direction.shape == (3,) and cue.direction.dtype == np.float32
    assert cue.direction[1] > 0.85 and np.linalg.norm(cue.direction) == pytest.approx(1.0, abs=1e-5)
    assert cue.magnitude_deg == pytest.approx(30.0, abs=4.0)
    assert 0.15 < cue.priority < 0.5  # fixing it would add roughly this much score


@pytest.mark.parametrize("pitch_deg, height", [(0.0, 1.3), (35.0, 2.1)])
def test_raise_survives_other_camera_mountings(pitch_deg, height):
    camera = CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=height, pitch_deg=pitch_deg)
    _, cues, _ = candidates(H.arms(90), H.arms(60, 90), camera=camera)
    assert keys(cues) == ["segment.l_upper_arm.raise"] and cues[0].direction[1] > 0.7


def test_an_arm_that_is_too_high_is_told_to_lower():
    _, cues, _ = candidates(H.arms(90), H.arms(120, 90))
    assert keys(cues) == ["segment.l_upper_arm.lower"] and cues[0].direction[1] < -0.85


@pytest.mark.parametrize("heading_deg", [0.0, 25.0])
def test_an_arm_that_is_too_far_left_is_told_to_move_right(heading_deg):
    """Left and right are the visitor's own: an overhead arm leaning out to the left has to come back to the right."""
    _, cues, _ = candidates(H.arms(180), H.arms(155, 180), heading_deg=heading_deg)
    assert keys(cues) == ["segment.l_upper_arm.right"]
    assert cues[0].direction[0] < -0.8
    # The mirror case: the right arm leaning out to the right has to come left.
    _, cues, _ = candidates(H.arms(180), H.arms(180, 155), heading_deg=heading_deg)
    assert keys(cues) == ["segment.r_upper_arm.left"] and cues[0].direction[0] > 0.8


def test_forward_is_recognised_where_the_camera_can_see_it():
    """Seen from the side, an arm that should reach forward but hangs is told to go forward."""
    goal = Pose.rest()
    goal.quat[H.J("r_shoulder")] = q_from_axis_angle(H.X, -math.radians(60))  # right arm 60 degrees forward
    _, cues, _ = candidates(goal, H.rest(), heading_deg=90.0)
    assert keys(cues) == ["segment.r_upper_arm.forward"] and cues[0].direction[2] > 0.7
    too_far = Pose.rest()
    too_far.quat[H.J("r_shoulder")] = q_from_axis_angle(H.X, -math.radians(100))
    _, cues, _ = candidates(goal, too_far, heading_deg=90.0)
    assert keys(cues) == ["segment.r_upper_arm.lower"]


def test_a_broken_constraint_names_the_root_of_the_problem():
    """A leaning trunk takes the arms, the shoulder line and the head with it: one cue, for the trunk."""
    grade_, cues, _ = candidates(H.arms(90), H.lean(H.arms(90), 25))  # arms are up, but the trunk leans to the left
    assert grade_.compliance < 0.85 and grade_.achievement < 0.7  # the lean lowers one arm and lifts the other
    assert keys(cues) == ["segment.trunk.right"] and cues[0].direction[0] < -0.8
    assert cues[0].priority > 0.4  # straightening up would fix nearly everything
    # A smaller lean with one arm really too low: the arm is not explained by the trunk and gets its own cue.
    _, cues, _ = candidates(H.arms(90), H.lean(H.arms(40, 90), 9))
    assert keys(cues) == ["segment.l_upper_arm.raise"]


def test_nothing_to_correct_in_the_goal_pose_and_noise_does_not_invent_cues():
    _, cues, _ = candidates(H.arms(90), H.arms(90))
    assert cues == []
    _, cues, _ = candidates(H.arms(90), H.arms(90), noise=4.0)
    assert cues == []
    _, cues, _ = candidates(H.arms(90), H.arms(60, 90), noise=4.0)
    assert keys(cues) == ["segment.l_upper_arm.raise"]


def test_segment_corrections_are_consistent_with_the_matcher():
    _, _, (grid, t, h, targets) = candidates(H.arms(90), H.arms(60, 90))
    corr, angle = segment_corrections(grid, t, h, targets, H.CAM, float(grid.headings[h]))
    s = SEGMENT_INDEX["l_upper_arm"]
    assert corr.shape == (len(SEGMENT_INDEX), 3) and angle.shape == (len(SEGMENT_INDEX),)
    assert math.degrees(float(angle[s])) == pytest.approx(math.degrees(float(grid.seg_err[t, h, s])), abs=0.5)
    assert float(np.linalg.norm(corr[SEGMENT_INDEX["r_upper_arm"]])) < 0.02  # the right arm is where it should be
    direction, verb, axis = classify_direction(corr[s])
    assert (verb, axis) == ("raise", 1)
    assert classify_direction(np.zeros(3))[1] == ""
    assert classify_direction(np.array([0.7, 0.65, 0.0]))[1] == "left"
    assert classify_direction(np.array([0.7, 0.65, 0.0]), vertical_bias=1.2)[1] == "raise"  # "up and out" is said as "up"


# ----------------------------------------------------------------------------------------------------- nudges and relations
def test_cannot_see_and_wrong_facing_come_before_form():
    grade_, cues, _ = candidates(H.arms(90), H.arms(60, 90), drop=ARMS)
    assert not grade_.can_see
    assert keys(cues) == ["visibility.cannot_see"]  # no form correction on evidence that is not there
    assert cues[0].kind == KIND_VISIBILITY and cues[0].element in ("l_upper_arm", "r_upper_arm", "l_forearm", "r_forearm")

    # Heading 40 degrees to the visitor's left of the recommended facing: turn right. And the other way round.
    _, cues, _ = candidates(H.arms(90), H.arms(60, 90), facing_error=math.radians(-40))
    assert keys(cues) == ["facing.turn_right", "segment.l_upper_arm.raise"]
    assert cues[0].kind == KIND_FACING and cues[0].magnitude_deg == pytest.approx(40.0) and cues[0].direction[0] == -1.0
    assert facing_cue(math.radians(25)).key == "facing.turn_left" and facing_cue(math.radians(25)).direction[0] == 1.0
    assert cues[0].priority > 1.0 > cues[1].priority
    assert lost_cue().key == "visibility.lost" and lost_cue().priority > cues[0].priority

    # While the visitor is still getting on with the movement the runner asks for nudges only.
    _, cues, _ = candidates(H.arms(90), H.arms(60, 90), facing_error=math.radians(-40), form=False)
    assert keys(cues) == ["facing.turn_right"]


def test_outside_the_picture_is_told_apart_from_hidden_with_the_step_that_helps():
    """``out_of_view_cue``: an unmeasured active landmark predicted outside the image is outside the picture (not
    hidden). The step that brings it back is computed from the camera model, in the visitor's body frame."""
    level = CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=1.5, pitch_deg=0.0)
    goal = H.arms(180)
    for root_z, heading_deg, key, axis_sign in ((-1.0, 0.0, "visibility.step_back", (2, -1.0)),
                                                (-1.0, 90.0, "visibility.step_left", (0, 1.0))):
        root = np.array([0.0, 0.0, root_z], dtype=np.float32)
        cp = H.compiled("goal", goal)
        spec = TargetSpec(weights=cp.importance, tol=cp.dead, falloff=cp.tau, critical=cp.critical)
        targets, _ = pose_landmarks(qslerp(Pose.rest().quat[None], goal.quat[None], np.linspace(0, 1, 5)[:, None]), H.SCALE)
        leg = make_leg(targets[0], targets[-1], [], cp.importance, H.SCALE.stature_m)
        psi = math.radians(heading_deg)
        obs = synth_observation(goal.quat, H.SCALE, level, root, psi)
        out = (obs.xy[:, 0] < 0) | (obs.xy[:, 0] >= 1920) | (obs.xy[:, 1] < 0) | (obs.xy[:, 1] >= 1080)
        obs.conf[out] = 0.0
        assert out.any()
        grid = match_grid(targets, spec, obs, level, root, np.array([psi], np.float32), H.SCALE.stature_m,
                          baseline_b=targets[0])
        g = grade(grid, spec, leg, 4, 0)
        cue = out_of_view_cue(grid, 4, 0, g, spec, targets[4], level, obs, psi, root, cp.importance)
        assert cue is not None and cue.key == key and cue.kind == KIND_VISIBILITY, (heading_deg, cue)
        assert cue.element in ("l_forearm", "r_forearm", "l_hand", "r_hand") and cue.distance == pytest.approx(0.5)
        axis, sign = axis_sign
        assert cue.direction[axis] * sign > 0.99  # away from the camera, in the visitor's own frame
        # The same landmarks hidden (inside the picture, not reported) are not "outside the picture".
        inside = synth_observation(goal.quat, H.SCALE, level, np.array([0.0, 0.0, -2.6], np.float32), psi,
                                   drop=("l_wrist", "l_hand", "r_wrist", "r_hand"))
        grid_in = match_grid(targets, spec, inside, level, np.array([0.0, 0.0, -2.6], np.float32),
                             np.array([psi], np.float32), H.SCALE.stature_m, baseline_b=targets[0])
        g_in = grade(grid_in, spec, leg, 4, 0)
        assert out_of_view_cue(grid_in, 4, 0, g_in, spec, targets[4], level, inside, psi,
                               np.array([0.0, 0.0, -2.6], np.float32)) is None


def test_a_relation_that_is_not_met_asks_to_bring_the_hands_together():
    rel = [Relation(a=LANDMARK_INDEX["l_wrist"], b=LANDMARK_INDEX["r_wrist"], offset_b=np.zeros(3, np.float32),
                    radius=0.06, falloff=0.06, weight=2.0, label="Hands together")]
    _, cues, _ = candidates(H.arms(197), H.arms(165), relations=rel)  # arms up, hands half a metre apart
    assert cues[0].key == "relation.hands_together.closer"
    assert cues[0].distance > 0.15 and cues[0].direction[0] < -0.9  # the left wrist has to travel to the right
    _, cues, _ = candidates(H.arms(197), H.arms(197), relations=rel)
    assert cues == []


def test_authored_cue_ids_attach_by_name_convention():
    index = authored_index({"upper_arm.raise": {"en": "Lift your arm to shoulder height"}, "Trunk": {}, "facing": {}})
    _, cues, _ = candidates(H.arms(90), H.arms(60, 90), authored=index, facing_error=math.radians(30))
    by_key = {c.key: c.authored for c in cues}
    assert by_key == {"facing.turn_left": "facing", "segment.l_upper_arm.raise": "upper_arm.raise"}
    _, cues, _ = candidates(H.arms(90), H.lean(H.arms(90), 25), authored=index)
    assert cues[0].authored == "Trunk"  # case-insensitive, the id is returned as authored
    # Most specific match wins; an unrelated id never attaches.
    cue = Cue("segment.l_upper_arm.raise", KIND_SEGMENT, "l_upper_arm", np.zeros(3, np.float32), 20.0, 0.3, verb="raise")
    assert match_authored(cue, authored_index(["upper_arm", "l_upper_arm.raise", "segment.l_upper_arm"])) == "segment.l_upper_arm"
    assert match_authored(cue, authored_index(["upper_arm", "segment"])) == "upper_arm"
    assert match_authored(cue, authored_index(["shoulders_level"])) == ""
    assert cue.to_dict()["key"] == "segment.l_upper_arm.raise" and cue.to_dict()["dir"] == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------------------------------------------- stability
def cue(element: str, priority: float, verb: str = "raise", kind: str = KIND_SEGMENT, direction=(0.0, 1.0, 0.0)) -> Cue:
    return Cue(f"{kind}.{element}.{verb}", kind, element, np.asarray(direction, dtype=np.float32), 20.0, priority, verb=verb)


def run_selector(selector: CueSelector, stream, t0: float = 0.0, dt: float = 0.1):
    """Feed ``stream[i]`` (a list of candidates) at time ``t0 + i * dt``; return the shown keys per frame."""
    return [keys(selector.select(frame, t0 + i * dt)) for i, frame in enumerate(stream)]


def test_a_cue_must_lead_before_it_is_shown_and_then_stays_for_its_minimum_time():
    p = CueParams()
    selector = CueSelector(p)
    stream = [[cue("l_upper_arm", 0.4)]] * 12 + [[]] * 30  # a problem for 1.2 s, then solved
    shown = run_selector(selector, stream)
    first = next(i for i, k in enumerate(shown) if k)
    last = max(i for i, k in enumerate(shown) if k)
    assert first * 0.1 == pytest.approx(p.lead_s, abs=0.11)  # not before it has led for lead_s
    assert (last - first) * 0.1 >= p.min_show_s - 0.11  # stays although the problem went away ...
    assert shown[-1] == []  # ... and is released afterwards
    assert sum(1 for a, b in zip(shown, shown[1:]) if a != b) == 2  # exactly one appearance and one disappearance

    # A problem that comes and goes faster than the lead time is never shown at all.
    selector.reset()
    flicker = [[cue("l_upper_arm", 0.4)] if i % 4 < 2 else [] for i in range(60)]
    assert all(k == [] for k in run_selector(selector, flicker, t0=10.0))


def test_at_most_two_cues_and_only_a_clearly_more_important_one_displaces():
    p = CueParams()
    selector = CueSelector(p)
    a, b = cue("l_upper_arm", 0.40), cue("r_upper_arm", 0.35)
    shown = run_selector(selector, [[a, b, cue("trunk", 0.30), cue("neck", 0.25)]] * 30)
    assert all(len(k) <= 2 for k in shown) and shown[-1] == [a.key, b.key]

    # A slightly more important newcomer does not displace anything, however long it insists ...
    later = run_selector(selector, [[a, b, cue("trunk", 0.45)]] * 40, t0=3.0)
    assert all(k == [a.key, b.key] for k in later)
    # ... a clearly more important one takes the place of the weaker cue (both had their minimum time; the newcomer
    # has been leading all along) and goes to the front, because it is clearly the most important.
    after = run_selector(selector, [[a, b, cue("trunk", 0.80)]] * 30, t0=7.0)
    assert all(k == ["segment.trunk.raise", a.key] for k in after)  # one change, then stable again

    # A newcomer that is clearly more important still has to lead first, and cannot cut short a cue's minimum time.
    fresh = CueSelector(p)
    run_selector(fresh, [[a, b]] * 10)  # a and b shown at about 0.8 s
    hurried = run_selector(fresh, [[a, b, cue("trunk", 0.90)]] * 20, t0=1.0)
    first = next(i for i, k in enumerate(hurried) if "segment.trunk.raise" in k)
    assert 1.0 + first * 0.1 >= 0.8 + p.min_show_s - 0.11


def test_nudges_pre_empt_form_cues_at_once_but_not_each_other():
    p = CueParams()
    selector = CueSelector(p)
    a, b = cue("l_upper_arm", 0.40), cue("r_upper_arm", 0.35)
    run_selector(selector, [[a, b]] * 10)
    assert keys(selector.shown) == [a.key, b.key]
    blind = Cue("visibility.cannot_see", KIND_VISIBILITY, "", np.zeros(3, np.float32), 0.0, p.visibility_priority, verb="cannot_see")
    shown = [keys(selector.select([blind], 1.0 + i * 0.1)) for i in range(6)]  # shown cues are 0.2 s old: not their time yet
    took = next(i for i, k in enumerate(shown) if "visibility.cannot_see" in k)
    assert took * 0.1 == pytest.approx(p.urgent_lead_s, abs=0.11)
    assert len(shown[-1]) <= 2


def test_the_verb_of_a_shown_cue_does_not_flip_on_a_near_tie():
    selector = CueSelector(CueParams())
    up_out = cue("l_upper_arm", 0.4, "raise", direction=(0.68, 0.73, 0.0))
    out_up = cue("l_upper_arm", 0.4, "left", direction=(0.73, 0.68, 0.0))  # the dominant axis wobbles around 45 degrees
    stream = [[up_out]] * 10 + [[out_up] if i % 2 else [up_out] for i in range(40)]
    shown = run_selector(selector, stream)
    assert {tuple(k) for k in shown if k} == {("segment.l_upper_arm.raise",)}
    # A clear change of direction is followed.
    sideways = cue("l_upper_arm", 0.4, "left", direction=(0.97, 0.24, 0.0))
    assert keys(selector.select([sideways], 6.0)) == ["segment.l_upper_arm.left"]


# ------------------------------------------------------------------------------------------------------- inside the runner
def test_runner_cues_are_stable_point_the_right_way_and_do_not_nag():
    ex = H.arm_raise_hold(hold_s=6.0, repetitions=1, cues={"upper_arm.raise": {"en": "Lift your arm"}})
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    # Both arms go up in one second, but the left one stops 30 degrees short and stays there.
    states = H.simulate(runner, H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.3, H.arms(60, 90))]), 5.5, noise_px=2.0, seed=4)

    moving = [s for s in states if s.t_s < 1.3]
    assert all(s.cues == [] for s in moving)  # nobody is corrected while still on the way
    shown = [keys(s.cues) for s in states]
    first = next(i for i, k in enumerate(shown) if k)
    assert 1.3 < states[first].t_s < 3.2  # settled, led for a while: now the cue appears ...
    assert all(k == ["segment.l_upper_arm.raise"] for k in shown[first:])  # ... and never flickers or changes
    cue_ = states[-1].cues[0]
    assert cue_.authored == "upper_arm.raise" and cue_.direction[1] > 0.8 and cue_.since_s == pytest.approx(states[first].t_s)
    assert states[-1].score < 0.8  # the visitor is being held back by exactly that arm

    # In the goal pose there is nothing to say.
    good = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(good, H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.3, H.arms(90))]), 5.0, noise_px=2.0, seed=4)
    assert all(s.cues == [] for s in states)

    # Leaning sideways during the hold: the cue names the trunk, not the arms it drags along.
    leaning = ExerciseRunner(ex, H.SCALE, H.CAM)
    up = H.arms(90)
    script = H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.3, up), (2.5, up), (3.0, H.lean(up, 22))])
    states = H.simulate(leaning, script, 6.0, noise_px=2.0, seed=4)
    seen = {k for s in states for k in keys(s.cues)}
    assert seen == {"segment.trunk.right"}
    assert states[-1].cues[0].direction[0] < -0.8
