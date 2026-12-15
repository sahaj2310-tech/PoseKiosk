"""Behaviour of the exercise runner (docs/ARCHITECTURE.md section 9.4) on synthetic visitors moving through time.

Each test scripts a visitor (a pose as a function of time), projects it through the camera with
``posekiosk.scoring.synth.synth_observation`` and feeds the runner frame by frame - see ``helpers.simulate``.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS, NUM_SEGMENTS, SEGMENT_INDEX
from posekiosk.core.types import BodyScale, LegPlan
from posekiosk.scoring.runner import (
    EVENT_CAN_SEE,
    EVENT_CANNOT_SEE,
    EVENT_EXERCISE_COMPLETE,
    EVENT_LEG_COMPLETE,
    EVENT_LEG_TIMEOUT,
    EVENT_LOST,
    EVENT_REP_COMPLETE,
    EVENT_SIDE_CHANGE,
    ExerciseRunner,
    RunnerParams,
)
from posekiosk.scoring.synth import synth_observation

from . import helpers as H

ARMS = ("l_elbow", "l_wrist", "l_hand", "r_elbow", "r_wrist", "r_hand")


def legs_of(summary):
    return [leg for rep in summary.reps for leg in rep.legs]


def state_at(states, t):
    return min(states, key=lambda s: abs(s.t_s - t))


# ------------------------------------------------------------------------------------------------------- the honest visitor
def test_correct_performance_completes_with_a_high_score():
    ex = H.arm_raise_hold(hold_s=2.0, repetitions=2)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Follower(ex), 30.0)
    result = runner.summary()

    assert states[-1].done and runner.done and result.done
    assert result.score > 0.95 and result.passed and result.score_abs == pytest.approx(result.score)
    assert result.reps_counted == 2 and result.reps_total == 2 and states[-1].reps == 2
    assert H.count(states, EVENT_LEG_COMPLETE) == 6 and H.count(states, EVENT_LEG_TIMEOUT) == 0
    assert H.count(states, EVENT_REP_COMPLETE) == 2 and H.count(states, EVENT_EXERCISE_COMPLETE) == 1
    assert states[-1].events[-1] == EVENT_EXERCISE_COMPLETE

    legs = legs_of(result)
    assert [(leg.kind, leg.goal) for leg in legs[:3]] == [("move", "up"), ("hold", "up"), ("move", "neutral")]
    assert all(leg.completed and not leg.timed_out for leg in legs)
    assert all(leg.reach > 0.95 and leg.form > 0.95 and leg.tempo == 1.0 and leg.score > 0.93 for leg in legs)
    hold = legs[1]
    assert hold.hold_completion == 1.0 and hold.credit_s == pytest.approx(2.0, abs=0.01) and hold.steadiness > 0.97
    assert all(rep.counted and rep.score > 0.95 for rep in result.reps)

    # A finished runner stays finished and quiet.
    later = runner.update(None, H.ROOT, states[-1].t_s + 1.0)
    assert later.done and later.events == [] and later.cues == [] and later.score == 0.0


def test_noise_heading_and_personal_proportions_do_not_spoil_a_correct_performance():
    ex = H.arm_raise_hold(hold_s=2.0, repetitions=1)
    scale = BodyScale.default(1.52)
    for name in ("l_elbow", "r_elbow", "l_wrist", "r_wrist"):
        scale.joint_scale[H.J(name)] *= 1.15  # a long-armed teenager
    root = np.array([0.35, 0.0, -3.1], dtype=np.float32)
    runner = ExerciseRunner(ex, scale, H.CAM)
    states = H.simulate(runner, H.Follower(ex, move_s=1.3), 30.0, scale=scale, root=root, heading=math.radians(-14),
                        noise_px=3.0, seed=7)
    result = runner.summary()
    assert result.done and result.reps_counted == 1
    assert result.score > 0.90, result.score
    assert abs(math.degrees(states[-1].heading) + 14) < 6.0


@pytest.mark.parametrize(
    "stature, distance, heading_deg, pitch_deg, cam_height",
    [(1.42, 2.1, 20.0, 28.0, 2.1), (1.70, 2.8, 0.0, 12.0, 1.6), (1.93, 3.4, -25.0, 20.0, 1.9), (1.60, 2.5, 10.0, 0.0, 1.2)],
)
def test_result_does_not_depend_on_stature_distance_heading_or_camera_mounting(stature, distance, heading_deg, pitch_deg, cam_height):
    camera = CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=cam_height, pitch_deg=pitch_deg)
    scale = BodyScale.default(stature)
    root = np.array([-0.2, 0.0, -distance], dtype=np.float32)
    ex = H.neck_alternate(hold_s=1.0, repetitions=1)
    runner = ExerciseRunner(ex, scale, camera)
    H.simulate(runner, H.Follower(ex), 40.0, camera=camera, scale=scale, root=root, heading=math.radians(heading_deg))
    result = runner.summary()
    assert result.done and result.reps_counted == 1 and result.score > 0.95, result.score
    assert abs(result.asymmetry) < 0.05

    # The same visitor standing still, with keypoint noise: single noisy frames may show a few per cent (the head
    # segments are short), but nothing is sustained, so nothing is reached and no leg completes.
    still = ExerciseRunner(ex, scale, camera, H.quick_params())
    states = H.simulate(still, H.Script([(0.0, H.rest())]), 8.0, fps=8, camera=camera, scale=scale, root=root,
                        heading=math.radians(heading_deg), noise_px=3.0, seed=1, stop_when_done=False)
    assert max(s.score for s in states) < 0.35 and float(np.mean([s.score for s in states])) < 0.08
    assert H.count(states, EVENT_LEG_COMPLETE) == 0
    closed = legs_of_open(still)
    assert closed and all(leg.reach < 0.15 and leg.score < 0.15 for leg in closed)


def test_a_slow_careful_mover_is_not_cut_short():
    """The move leg waits for the reach to peak, so taking four seconds over it earns the same reach as one."""
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=1)
    reach = {}
    for move_s in (1.0, 4.0):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM)
        H.simulate(runner, H.Follower(ex, move_s=move_s), 30.0)
        reach[move_s] = legs_of(runner.summary())[0].reach
    assert reach[1.0] > 0.95 and reach[4.0] > 0.95, reach


# ---------------------------------------------------------------------------------------------------------- cheat scripts
def test_standing_still_never_completes_a_leg_and_scores_zero():
    ex = H.arm_raise_hold(hold_s=2.0, repetitions=2)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, H.Script([(0.0, H.rest())]), 60.0, fps=10)
    result = runner.summary()

    assert H.count(states, EVENT_LEG_COMPLETE) == 0 and H.count(states, EVENT_REP_COMPLETE) == 0
    assert H.count(states, EVENT_LEG_TIMEOUT) == 6  # every leg was closed by its timeout: the kiosk never stalls
    assert result.done and states[-1].done and states[-1].t_s < 40.0
    assert result.score < 0.01 and not result.passed and result.reps_counted == 0
    assert max(s.score for s in states) < 0.02
    # Standing in neutral *is* the goal of the return legs, but they never armed: nothing was returned from.
    back = [leg for leg in legs_of(result) if leg.returning]
    assert back and all(not leg.completed and leg.reach == 0.0 and leg.score == 0.0 for leg in back)
    assert all(not s.armed for s in states if s.leg == 2)


def test_holding_the_end_pose_does_not_count_repetitions():
    ex = H.out_and_back(repetitions=3)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    visitor = H.Script([(0.0, H.rest()), (0.5, H.rest()), (1.5, H.arms(90))])  # goes up once and stays there
    states = H.simulate(runner, visitor, 60.0, fps=10)
    result = runner.summary()

    assert result.done and result.reps_counted == 0 and H.count(states, EVENT_REP_COMPLETE) == 0
    assert H.count(states, EVENT_LEG_COMPLETE) == 1  # the one traversal that really happened
    legs = legs_of(result)
    assert legs[0].completed and legs[0].score > 0.95
    assert all(not leg.completed and leg.score < 0.01 for leg in legs[1:])
    assert result.score < 0.25 and not result.passed


def test_a_new_repetition_needs_a_new_traversal_even_without_a_return_leg():
    """A cycle that ends in the goal pose: staying there must not count the second repetition (R3 8.10)."""
    cycle = [LegPlan("move", "neutral", "up", 1.5), LegPlan("hold", "neutral", "up", 1.0)]
    ex = H.exercise("no_return", {"neutral": H.rest(), "up": H.arms(90)}, cycle, repetitions=2)

    staying = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(staying, H.Script([(0.0, H.rest()), (0.5, H.rest()), (1.5, H.arms(90))]), 40.0, fps=10)
    result = staying.summary()
    assert result.done and result.reps_counted == 1 and [rep.counted for rep in result.reps] == [True, False]
    assert all(leg.score < 0.01 and not leg.completed for leg in result.reps[1].legs)
    second = [s for s in states if s.rep == 1]
    assert second and all(not s.armed and s.score == 0.0 and s.hold_s == 0.0 for s in second)
    assert max(s.achievement for s in second) > 0.95  # the pose is there - it just was not arrived at again

    # Lowering the arms and raising them again is a second repetition.
    up, rest = H.arms(90), H.rest()
    again = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params(move_timeout_s=8.0))
    script = H.Script([(0.0, rest), (0.5, rest), (1.5, up), (3.3, up), (4.1, rest), (4.6, rest), (5.6, up)])
    states = H.simulate(again, script, 40.0, fps=10)
    assert again.summary().reps_counted == 2 and again.summary().score > 0.93
    armed_at = next(s.t_s for s in states if s.rep == 1 and s.armed)
    # Armed on the way down, once the visitor has been seen near the baseline again for t_enter_s (phase <= 0.35 is
    # reached at about 3.9 s).
    assert 3.9 < armed_at < 4.5


def test_wobbling_around_the_threshold_does_not_count_repetitions():
    ex = H.out_and_back(repetitions=3)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    # Oscillates between 72 % and 88 % of the way up: the live score crosses theta_in and theta_out again and again.
    visitor = H.Wave(H.rest(), H.arms(90), mid=0.80, amp=0.08, period_s=1.0, start_s=1.0)
    states = H.simulate(runner, visitor, 60.0)
    result = runner.summary()

    scores = [s.achievement for s in states if s.leg == 0 and s.rep == 0 and s.t_s > 1.2]
    assert min(scores) < 0.60 and max(scores) > 0.80  # the wobble really straddles the thresholds
    assert result.done and result.reps_counted == 0 and H.count(states, EVENT_REP_COMPLETE) == 0
    assert H.count(states, EVENT_LEG_COMPLETE) <= 1  # at most the first outward leg; never a return, never a second one
    assert all(not leg.completed for leg in legs_of(result) if leg.returning)
    assert not result.passed


def test_doing_only_one_side_gives_a_low_alternating_score():
    ex = H.neck_alternate(hold_s=1.0, repetitions=2)

    both = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(both, H.Follower(ex), 60.0)
    full = both.summary()
    assert full.done and full.alternating and full.reps_counted == 2 and full.score > 0.95
    assert full.side_scores["left"] > 0.95 and full.side_scores["right"] > 0.95 and abs(full.asymmetry) < 0.05
    assert H.count(states, EVENT_SIDE_CHANGE) == 3  # left -> right, right -> left, left -> right
    sides = [s.side for s in states]
    assert sides[0] == "left" and "right" in sides

    one = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    H.simulate(one, H.Follower(ex, sides=("none", "left")), 90.0)
    half = one.summary()
    assert half.done and half.reps_counted == 0
    assert half.side_scores["left"] > 0.95 and half.side_scores["right"] < 0.02
    assert half.score < 0.05 and not half.passed  # harmonic mean: skipping a side gives (almost) nothing
    assert half.asymmetry > 0.95


# ------------------------------------------------------------------------------------------------------------------ holds
def test_a_one_second_dip_costs_half_a_second_of_hold_credit():
    ex = H.arm_raise_hold(hold_s=15.0, repetitions=1)
    up, low = H.arms(90), H.arms(45)

    steady = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(steady, H.Script([(0.0, H.rest()), (1.0, up)]), 20.0, fps=10)
    t_steady = next(s.t_s for s in states if s.kind == "hold" and EVENT_LEG_COMPLETE in s.events)

    dipping = ExerciseRunner(ex, H.SCALE, H.CAM)
    script = H.Script([(0.0, H.rest()), (1.0, up), (8.0, up), (8.05, low), (9.0, low), (9.05, up)])
    states = H.simulate(dipping, script, 22.0, fps=10)
    before = state_at(states, 8.0)
    # (The hold counts from the arrival in the pose - the end of the movement, 1.0 s: 7.0 s of credit at 8 s.)
    assert before.kind == "hold" and before.in_pose and before.hold_s == pytest.approx(7.0, abs=0.15)
    assert min(s.score for s in states if 8.2 <= s.t_s <= 8.9) < RunnerParams().theta_out  # it really is a dip

    lowest = min(s.hold_s for s in states if s.kind == "hold" and s.t_s > 8.0)
    assert before.hold_s - lowest == pytest.approx(0.5, abs=0.12)  # kappa x one second, not a reset
    # ... and the hold still completes: one second not earned, half a second drained, a moment to re-enter.
    t_dipping = next(s.t_s for s in states if s.kind == "hold" and EVENT_LEG_COMPLETE in s.events)
    assert 1.4 <= t_dipping - t_steady <= 2.1
    hold = legs_of_open(dipping)[1]
    assert hold.completed and hold.hold_completion == 1.0 and hold.quality > 0.95


def legs_of_open(runner):
    """Closed legs of a runner whose cycle may still be in progress."""
    result = runner.summary()
    return legs_of(result) + result.open_legs


def test_losing_the_visitor_freezes_hold_credit_then_drains_it():
    ex = H.arm_raise_hold(hold_s=15.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    script = H.Script([(0.0, H.rest()), (1.0, H.arms(90))])
    states = H.simulate(runner, script, 13.0, fps=10, hidden=lambda t: 5.0 <= t < 10.0)  # no observation for 5 s

    credit = state_at(states, 4.9).hold_s
    assert credit == pytest.approx(3.9, abs=0.15)  # (counted from the arrival in the pose, the end of the movement)
    frozen = [s for s in states if 5.0 <= s.t_s <= 6.95]
    assert all(s.hold_s == pytest.approx(credit, abs=1e-6) for s in frozen)  # frozen for T_freeze = 2 s
    assert all(not s.visible and not s.can_see and s.score == 0.0 for s in frozen)
    assert all(s.in_pose for s in frozen)  # the flag is kept while frozen
    # ... then it drains at kappa = 0.5 s/s, and is never reset.
    assert state_at(states, 8.0).hold_s == pytest.approx(credit - 0.5 * 1.0, abs=0.08)
    assert state_at(states, 9.9).hold_s == pytest.approx(credit - 0.5 * 2.9, abs=0.08)
    assert not state_at(states, 9.9).in_pose
    assert H.count(states, EVENT_LOST) == 1 and next(t for t, e in H.events_of(states) if e == EVENT_LOST) == pytest.approx(5.4, abs=0.11)
    assert any(c.key == "visibility.lost" for c in state_at(states, 7.0).cues)
    # Back in view: the pose is re-entered and credit grows again from where it was.
    assert state_at(states, 12.9).hold_s > state_at(states, 10.0).hold_s + 2.0


def test_hidden_arms_close_the_gate_and_freeze_instead_of_guessing():
    ex = H.arm_raise_hold(hold_s=15.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    script = H.Script([(0.0, H.rest()), (1.0, H.arms(90))])
    states = H.simulate(runner, script, 9.0, fps=10, drop=lambda t: ARMS if 5.0 <= t < 6.5 else ())

    # (A landmark that stops being reported is kept at its last position for landmark_hold_s = 0.25 s, as a tracker
    # does: the first frames of the occlusion still measure the arms where they were.)
    hidden = [s for s in states if 5.3 <= s.t_s < 6.45]
    assert all(s.visible and not s.can_see and s.coverage < 0.35 and s.score == 0.0 for s in hidden)
    credit = state_at(states, 5.25).hold_s
    assert all(s.hold_s == pytest.approx(credit, abs=1e-6) for s in hidden)  # 1.5 s < T_freeze: nothing is lost
    assert state_at(states, 7.5).hold_s == pytest.approx(credit + 1.0, abs=0.15)  # and no new entry is needed
    events = H.events_of(states)
    assert [e for _, e in events if e in (EVENT_CANNOT_SEE, EVENT_CAN_SEE)] == [EVENT_CANNOT_SEE, EVENT_CAN_SEE]
    cue = state_at(states, 6.0).cues[0]
    assert cue.key == "visibility.cannot_see" and cue.element in ("l_upper_arm", "r_upper_arm", "l_forearm", "r_forearm")


def test_steadiness_tells_a_still_hold_from_a_shaky_one():
    ex = H.arm_raise_hold(hold_s=4.0, repetitions=1)
    results = {}
    for name, visitor in (
        ("still", H.Script([(0.0, H.rest()), (1.0, H.arms(90))])),
        ("shaky", H.Wave(H.rest(), H.arms(90), mid=1.0, amp=0.07, period_s=0.6, start_s=1.0)),
    ):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM)
        H.simulate(runner, visitor, 8.0, fps=15)
        results[name] = legs_of_open(runner)[1]
    still, shaky = results["still"], results["shaky"]
    assert still.completed and shaky.completed  # both stay inside the pose
    assert still.steadiness > 0.97
    assert shaky.steadiness < still.steadiness - 0.12
    assert shaky.score < still.score - 0.02  # steadiness is a small part of a hold score, by design (R3 8.5)


# --------------------------------------------------------------------------------------------------------------- timeouts
def test_timeouts_advance_and_keep_what_was_reached():
    ex = H.arm_raise_hold(hold_s=2.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, H.Follower(ex, reach=0.6), 60.0)  # only ever gets 60 % of the way up
    result = runner.summary()

    assert result.done
    move, hold, back = legs_of(result)
    assert move.timed_out and not move.completed and move.duration_s == pytest.approx(3.0, abs=0.1)
    assert 0.25 < move.reach < 0.65 and move.score == pytest.approx(move.reach * move.form, abs=1e-6)
    # The hold is credited for the share of the range it holds, at the partial rate: slower than a hold of the pose
    # (it takes longer than the required 2 s), never in the pose, and its score is the level it was held at.
    holding = [s for s in states if s.kind == "hold"]
    assert not any(s.in_pose for s in holding) and 0.0 < max(s.hold_rate for s in holding) < 1.0
    assert hold.completed and hold.duration_s > 2.3 and hold.attempt_s >= 2.0
    assert hold.score == pytest.approx(hold.quality * (1.0 - 0.15 * (1.0 - hold.steadiness)), abs=1e-6)
    assert 0.4 < hold.score < 0.65
    # The visitor did come back (forward-only, the runner moved on) - from 60 % of the way: a return over that part.
    assert back.completed and back.reach > 0.9
    # ... worth the share of the pose kept by the hold it returns from (the hold's level).
    share = min(1.0, hold.quality / RunnerParams().reach_done)
    assert back.from_share == pytest.approx(share, abs=1e-6)
    assert back.score == pytest.approx(min(back.reach * back.form, back.live_peak) * back.tempo * share, abs=1e-6)
    assert [e for _, e in H.events_of(states)] == [EVENT_LEG_TIMEOUT, EVENT_LEG_COMPLETE, EVENT_LEG_COMPLETE, EVENT_EXERCISE_COMPLETE]
    assert result.reps_counted == 0 and 0.4 < result.score < 0.65 and not result.passed
    # The state announces the timeout the visitor is running against.
    first = states[0]
    assert first.leg_timeout_s == pytest.approx(3.0) and first.leg_time_s == 0.0


def test_default_timeouts_are_generous_but_finite():
    ex = H.arm_raise_hold(hold_s=15.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    state = runner.update(None, H.ROOT, 0.0)
    assert state.kind == "move" and 10.0 <= state.leg_timeout_s <= 30.0
    t = 0.0
    while state.kind == "move":  # nobody there at all: the move leg times out on its own
        t += 0.5
        state = runner.update(None, H.ROOT, t)
    assert state.kind == "hold" and 30.0 <= state.leg_timeout_s <= 60.0 and t == pytest.approx(12.5, abs=0.6)


# ---------------------------------------------------------------------------------------------------------------- heading
def test_heading_changes_mid_exercise_are_followed():
    ex = H.arm_raise_hold(hold_s=6.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)

    def true_heading(t: float) -> float:  # turns 40 degrees toward the own left between t = 2 s and t = 4 s
        return math.radians(min(max((t - 2.0) * 20.0, 0.0), 40.0))

    states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.arms(90))]), 9.0, heading=true_heading)
    errors = [abs(math.degrees(s.heading - true_heading(s.t_s))) for s in states]
    assert max(errors) < 6.0, max(errors)
    assert abs(math.degrees(states[-1].heading) - 40.0) < 2.0
    holding = [s for s in states if s.kind == "hold"]
    assert min(s.score for s in holding) > 0.9  # turning does not cost points by itself ...
    assert states[0].facing_ok and state_at(states, 3.0).facing_ok and not states[-1].facing_ok  # ... but is reported
    # The nudge appears once the heading has left the acceptable range, and it does not blink when the leg changes.
    nudged = [s for s in states if s.cues]
    assert 3.5 < nudged[0].t_s < 5.0 and nudged[0].kind == "hold" and nudged[-1].kind == "move"
    assert all(s.cues and s.cues[0].key == "facing.turn_right" for s in states if s.t_s >= nudged[0].t_s)


def test_first_frame_and_sudden_turns_are_found_by_the_sweep():
    ex = H.arm_raise_hold(hold_s=8.0, repetitions=1, facing_range_deg=(-90.0, 90.0))
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)

    def true_heading(t: float) -> float:
        return math.radians(55.0 if t < 3.0 else -50.0)  # starts turned away, then jumps by 105 degrees

    states = H.simulate(runner, H.Script([(0.0, H.arms(90))]), 6.0, heading=true_heading)
    assert abs(math.degrees(state_at(states, 0.5).heading) - 55.0) < 5.0
    assert abs(math.degrees(state_at(states, 2.9).heading) - 55.0) < 3.0
    assert abs(math.degrees(state_at(states, 4.5).heading) + 50.0) < 5.0  # re-acquired within about a second
    assert state_at(states, 5.9).score > 0.9


# --------------------------------------------------------------------------------------------------------- scores, details
def test_overshoot_is_fine_up_to_the_safe_limit_and_not_rewarded_beyond():
    ex = H.arm_raise_hold(hold_s=6.0, repetitions=1, safe_overshoot=0.15)
    live = {}
    for amount in (1.0, 1.10, 1.45):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM)
        states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.blend(H.rest(), H.arms(90), amount))]), 3.0)
        live[amount] = states[-1].score
        if amount == 1.10:
            assert states[-1].phase == pytest.approx(1.10, abs=0.03)  # the phase says "a little past the goal"
    assert live[1.0] > 0.98 and live[1.10] > 0.98
    assert live[1.45] < 0.6 < live[1.10]

    strict = H.arm_raise_hold(hold_s=6.0, repetitions=1, safe_overshoot=0.0)
    runner = ExerciseRunner(strict, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.blend(H.rest(), H.arms(90), 1.10))]), 3.0)
    assert states[-1].score < live[1.10] - 0.02  # without the allowance the same pose is judged against the goal alone


def test_tempo_only_penalises_too_fast():
    ex = H.out_and_back(repetitions=1, seconds=2.0)
    tempo = {}
    for move_s in (0.2, 1.2, 5.0):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM)
        H.simulate(runner, H.Follower(ex, move_s=move_s, react_s=0.5), 30.0, fps=15)
        tempo[move_s] = legs_of(runner.summary())[0]
    assert tempo[0.2].tempo < 0.75 and tempo[0.2].travel_s < 0.7
    assert tempo[1.2].tempo == 1.0 and tempo[5.0].tempo == 1.0  # slow is never penalised
    assert tempo[1.2].travel_s == pytest.approx(1.2, abs=0.35) and tempo[5.0].travel_s == pytest.approx(5.0, abs=0.6)
    assert tempo[0.2].score < tempo[1.2].score - 0.2
    assert all(leg.completed for leg in tempo.values())


def test_form_reflects_a_broken_constraint_on_the_way():
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=1)
    clean = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    H.simulate(clean, H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.8, H.arms(90))]), 4.0)
    leaning = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    start, end = H.lean(H.rest(), 25), H.lean(H.arms(90), 25)  # the arms go up, but the trunk leans all the way
    states = H.simulate(leaning, H.Script([(0.0, start), (0.3, start), (1.8, end)]), 4.0)
    a, b = legs_of_open(clean)[0], legs_of_open(leaning)[0]
    assert a.completed and a.form > 0.97
    assert b.form < a.form - 0.15
    assert min(s.compliance for s in states) < 0.85
    assert b.score < a.score - 0.3  # less reach (the arms lean with the trunk) and worse form


def test_a_hold_without_a_move_before_it_and_a_three_pose_path():
    """The automaton is generic: a cycle may start with a hold, and a movement may run through several key poses."""
    poses = {"neutral": H.rest(), "t": H.arms(90), "high": H.arms(160)}
    cycle = [
        LegPlan("hold", "neutral", "t", 1.0),
        LegPlan("move", "t", "high", 1.5),
        LegPlan("move", "high", "neutral", 2.0, weight=0.5, returning=True),
    ]
    ex = H.exercise("three_poses", poses, cycle, repetitions=2)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Follower(ex, move_s=1.2), 40.0)
    result = runner.summary()
    assert result.done and result.reps_counted == 2 and result.score > 0.93
    assert [leg.kind for leg in result.reps[0].legs] == ["hold", "move", "move"]
    assert H.count(states, EVENT_LEG_COMPLETE) == 6


# ------------------------------------------------------------------------------- what the compiled exercise carries along
def test_predicted_occlusion_from_the_compiled_poses_is_neither_rewarded_nor_punished():
    """The runner hands the compiler's visibility tables to the matcher, blended along the path."""
    ex = H.arm_raise_hold(hold_s=6.0, repetitions=1)
    hidden = np.ones((len(H.VIS_HEADINGS), NUM_LANDMARKS), dtype=np.float32)
    for name in ("l_elbow", "l_wrist", "l_hand"):
        hidden[:, LANDMARK_INDEX[name]] = 0.0  # in the goal pose the left arm is predicted invisible from every side
    ex.poses["neutral"].visibility = np.ones_like(hidden)
    ex.poses["up"].visibility = hidden
    script = H.Script([(0.0, H.rest()), (1.0, H.arms(0, 90))])  # only the right arm goes up

    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, script, 3.0)
    assert states[-1].score > 0.95 and states[-1].coverage > 0.8 and states[-1].in_pose

    plain = ExerciseRunner(H.arm_raise_hold(hold_s=6.0, repetitions=1), H.SCALE, H.CAM)  # no tables: the arm counts
    states = H.simulate(plain, script, 3.0)
    assert states[-1].score < 0.4 and not states[-1].in_pose


def test_a_failed_critical_element_caps_the_live_score_below_the_entry_threshold():
    def build(critical: bool):
        ex = H.arm_raise_hold(hold_s=6.0, repetitions=1)
        ex.poses["up"] = H.compiled("up", H.arms(90), importance={"l_upper_arm": 0.1, "l_forearm": 0.1, "l_hand": 0.03})
        ex.poses["up"].critical[SEGMENT_INDEX["l_upper_arm"]] = critical
        return ex

    script = H.Script([(0.0, H.rest()), (1.0, H.arms(0, 90))])  # the unimportant - but critical - left arm stays down
    lenient = ExerciseRunner(build(False), H.SCALE, H.CAM)
    states = H.simulate(lenient, script, 3.0)
    assert states[-1].score > 0.7 and states[-1].in_pose
    strict = ExerciseRunner(build(True), H.SCALE, H.CAM)
    states = H.simulate(strict, script, 3.0)
    assert states[-1].score <= 0.5 + 1e-6 and not states[-1].in_pose and states[-1].achievement > 0.7


def test_strictness_and_hold_time_settings():
    ex = H.arm_raise_hold(hold_s=4.0, repetitions=1)
    script = H.Script([(0.0, H.rest()), (1.0, H.arms(72))])  # 80 % of the way up
    score = {}
    for scale in (0.5, 1.0, 2.0):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM, RunnerParams(tolerance_scale=scale))
        score[scale] = H.simulate(runner, script, 2.5)[-1].score
    # Wider tolerances are kinder (the precision share of the closeness; the range ramp does not depend on them).
    assert score[0.5] + 0.05 < score[1.0] < score[2.0] - 0.05

    runner = ExerciseRunner(ex, H.SCALE, H.CAM, RunnerParams(hold_time_scale=0.5))
    states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.arms(90))]), 10.0, stop_when_done=False)
    hold = next(s for s in states if s.kind == "hold")
    assert hold.hold_need_s == pytest.approx(2.0)
    done = next(s.t_s for s in states if s.kind == "hold" and EVENT_LEG_COMPLETE in s.events)
    # The hold counts from the arrival in the pose - the end of the visitor's movement (1.0 s: the raw fitted phase's
    # last forward step, credited back once the visitor has settled) - not from the pose entry (the live score passes
    # theta_in at about 0.85 s, on the way: counted from there a 1 s hold closed after 0.1 s) nor from the end of the
    # move leg (about 1.25 s, once the reach has peaked): what a visitor counting the seconds counts. At every frame
    # rate.
    entered = next(s.t_s for s in states if s.score >= RunnerParams().theta_in)
    assert entered == pytest.approx(0.85, abs=0.15)
    assert done == pytest.approx(1.0 + 2.0, abs=0.12)
    for fps in (6.0, 15.0, 30.0):
        r = ExerciseRunner(ex, H.SCALE, H.CAM, RunnerParams(hold_time_scale=0.5))
        st = H.simulate(r, H.Script([(0.0, H.rest()), (1.0, H.arms(90))]), 10.0, fps=fps, stop_when_done=False)
        t_done = next(s.t_s for s in st if s.kind == "hold" and EVENT_LEG_COMPLETE in s.events)
        assert t_done == pytest.approx(3.0, abs=1.0 / fps + 0.02), fps


# ------------------------------------------------------------------------------------------------------------ state for UI
def test_state_carries_what_a_ui_needs():
    ex = H.arm_raise_hold(hold_s=5.0, repetitions=2)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    heading = math.radians(10.0)
    state = None
    obs = None
    for i in range(40):  # 4 s: up after 1 s, then holding
        t = i * 0.1
        pose = H.blend(H.rest(), H.arms(90), min(t, 1.0))
        obs = synth_observation(pose.quat, H.SCALE, H.CAM, H.ROOT, heading)
        state = runner.update(obs, H.ROOT, t)
    assert state is not None and obs is not None

    assert (state.leg, state.leg_count, state.kind, state.side, state.goal) == (1, 3, "hold", "none", "up")
    assert (state.rep, state.reps, state.reps_total) == (0, 0, 2) and not state.done
    assert state.score > 0.98 and state.achievement > 0.98 and state.compliance > 0.98 and state.coverage > 0.8
    assert state.can_see and state.visible and state.in_pose and state.armed
    assert state.phase == pytest.approx(1.0, abs=0.03)
    assert 0.0 < state.hold_s < state.hold_need_s == 5.0
    assert math.degrees(state.heading) == pytest.approx(10.0, abs=2.0) and state.facing_ok
    # The ghost is the goal pose in the visitor's own proportions at the fitted heading: it lies on the visitor.
    assert state.ghost_xy.shape == (NUM_LANDMARKS, 2) and state.ghost_xy.dtype == np.float32
    assert state.ghost_depth.shape == (NUM_LANDMARKS,) and state.ghost_depth.dtype == np.float32
    assert np.abs(state.ghost_xy - obs.xy).max() < 6.0
    assert np.all(state.ghost_depth > 1.5) and np.all(state.ghost_depth < 4.0)
    # Per-segment colouring.
    assert state.seg_closeness.shape == state.seg_z.shape == state.seg_active.shape == (NUM_SEGMENTS,)
    assert state.seg_active.dtype == bool and state.seg_closeness.dtype == np.float32
    for name in ("l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm"):
        assert state.seg_active[SEGMENT_INDEX[name]] and state.seg_closeness[SEGMENT_INDEX[name]] > 0.95
    assert not state.seg_active[SEGMENT_INDEX["l_thigh"]] and state.seg_z[SEGMENT_INDEX["l_thigh"]] < 0.2
    assert state.cues == [] and state.events == []

    # Protocol view: plain data and arrays under the names of posekiosk.core.protocol.FRAME_FIELDS.
    fields = state.to_fields()
    for key in ("exercise_id", "leg", "leg_count", "kind", "side", "phase", "score", "achievement", "compliance", "coverage",
                "can_see", "hold_s", "hold_need_s", "reps", "reps_total", "heading", "facing_ok", "done", "cues"):
        assert key in fields
    json.dumps(fields)
    arrays = state.arrays()
    assert set(arrays) == {"ghost_xy", "ghost_depth", "seg_closeness", "seg_active", "seg_z"}
    assert arrays["seg_active"].dtype == np.uint8

    # Without an observation the state stays well-formed and keeps the last ghost.
    blind = runner.update(None, None, 4.0)
    assert not blind.visible and not blind.can_see and blind.score == 0.0 and blind.ghost_xy.shape == (NUM_LANDMARKS, 2)
    assert blind.seg_active[SEGMENT_INDEX["l_upper_arm"]] and float(blind.seg_closeness.max()) == 0.0


def test_events_carry_their_results():
    ex = H.out_and_back(repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Follower(ex), 20.0)
    closing = [s for s in states if s.leg_result is not None]
    assert len(closing) == 2 and all(EVENT_LEG_COMPLETE in s.events for s in closing)
    results = [s.leg_result for s in closing if s.leg_result is not None]
    assert results[0].goal == "up" and results[1].returning
    last = states[-1]
    assert last.rep_result is not None and last.rep_result.counted and last.rep_result.legs[1] is last.leg_result
    assert last.done and last.reps == 1
    summary = runner.summary()
    assert summary.duration_s == pytest.approx(last.t_s, abs=1e-6)
    restored = json.loads(json.dumps(summary.to_dict()))
    assert restored["reps"][0]["legs"][0]["goal"] == "up" and restored["score"] == pytest.approx(summary.score)


# ------------------------------------------------------------------------------------------------------- scale, camera, reset
def test_paths_are_rebuilt_only_when_the_leg_or_the_scale_changes():
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=2)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    assert runner.cache_builds == 2  # neutral -> up (shared by the move and the hold) and up -> neutral
    H.simulate(runner, H.Follower(ex), 4.0, stop_when_done=False)
    assert runner.cache_builds == 2
    runner.set_scale(H.SCALE.copy())  # the same scale again: nothing to do
    runner.update(None, H.ROOT, 4.1)
    assert runner.cache_builds == 2
    taller = BodyScale.default(1.85)
    runner.set_scale(taller)
    runner.update(None, H.ROOT, 4.2)
    assert runner.cache_builds == 3  # only the leg in progress, the other one when it is reached
    assert runner.scale.stature_m == pytest.approx(1.85)

    lazy = ExerciseRunner(ex, H.SCALE, H.CAM, RunnerParams(prebuild=False))
    assert lazy.cache_builds == 0
    lazy.update(None, H.ROOT, 0.0)
    assert lazy.cache_builds == 1


def test_a_wrong_body_scale_is_corrected_by_set_scale_and_a_new_camera_by_set_camera():
    ex = H.arm_raise_hold(hold_s=6.0, repetitions=1)
    visitor_scale = BodyScale.default(1.50)
    for name in ("l_knee", "r_knee", "l_ankle", "r_ankle"):
        visitor_scale.joint_scale[H.J(name)] *= 0.85  # short legs: the default proportions do not fit
    runner = ExerciseRunner(ex, BodyScale.default(1.50), H.CAM)
    script = H.Script([(0.0, H.rest()), (1.0, H.arms(90))])
    states = H.simulate(runner, script, 2.5, scale=visitor_scale)
    rough = states[-1]
    runner.set_scale(visitor_scale)
    states = H.simulate(runner, script, 1.0, scale=visitor_scale, t0=2.6)
    exact = states[-1]
    obs = synth_observation(H.arms(90).quat, visitor_scale, H.CAM, H.ROOT, 0.0)
    assert rough.score > 0.85  # directions, not positions: still close
    assert exact.score >= rough.score - 1e-6 and exact.score > 0.98
    assert np.abs(exact.ghost_xy - obs.xy).max() < 2.5 < np.abs(rough.ghost_xy - obs.xy).max()

    other = H.CAM.scaled(1280, 720)
    runner.set_camera(other)
    assert runner.camera is other
    obs = synth_observation(H.arms(90).quat, visitor_scale, other, H.ROOT, 0.0)
    state = runner.update(obs, H.ROOT, 3.7)
    state = runner.update(obs, H.ROOT, 3.8)
    assert state.score > 0.98 and np.abs(state.ghost_xy - obs.xy).max() < 2.5


def test_reset_starts_over():
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    H.simulate(runner, H.Follower(ex), 3.0, stop_when_done=False)
    assert runner.summary().open_legs  # something happened
    runner.reset()
    empty = runner.summary()
    assert not runner.done and empty.score == 0.0 and empty.reps == [] and empty.open_legs == []
    states = H.simulate(runner, H.Follower(ex), 20.0, t0=100.0)
    assert states[0].leg == 0 and states[0].rep == 0 and states[0].leg_time_s == 0.0
    assert runner.summary().done and runner.summary().score > 0.95


def test_non_finite_landmarks_count_as_not_observed():
    ex = H.arm_raise_hold(hold_s=6.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    state = None
    for i in range(25):
        obs = synth_observation(H.blend(H.rest(), H.arms(90), min(i * 0.1, 1.0)).quat, H.SCALE, H.CAM, H.ROOT, 0.0)
        # A perception glitch on landmarks the exercise does not need (no segment ends at the small toes). (A glitch on
        # a landmark it does need - a constraint such as the nose or an ankle - leaves that element unreported.)
        obs.xy[LANDMARK_INDEX["l_small_toe"]] = np.nan
        obs.xy[LANDMARK_INDEX["r_small_toe"], 0] = np.inf
        state = runner.update(obs, H.ROOT, i * 0.1)
        assert math.isfinite(state.score) and math.isfinite(state.phase) and np.isfinite(state.seg_closeness).all()
        assert np.isnan(obs.xy[LANDMARK_INDEX["l_small_toe"]]).all()  # the caller's observation is left alone
    assert state is not None and state.score > 0.95 and state.in_pose


def test_degenerate_exercises_are_handled():
    empty = H.exercise("empty", {"neutral": H.rest()}, [], repetitions=1)
    runner = ExerciseRunner(empty, H.SCALE, H.CAM)
    state = runner.update(None, H.ROOT, 0.0)
    assert state.done and runner.summary().score == 0.0 and not runner.summary().passed

    with pytest.raises(ValueError):
        ExerciseRunner(H.exercise("broken", {"neutral": H.rest()}, [LegPlan("move", "neutral", "nowhere", 1.0)]), H.SCALE, H.CAM)

    # A hold with nothing to move ("stand tall") can only be graded on compliance - and completes by standing.
    stand = H.exercise("stand", {"neutral": H.rest()}, [LegPlan("hold", "neutral", "neutral", 1.0)])
    runner = ExerciseRunner(stand, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Script([(0.0, H.rest())]), 5.0)
    assert states[-1].done and runner.summary().score > 0.95
