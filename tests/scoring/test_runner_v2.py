"""Runner and grading v2 (docs/ARCHITECTURE.md 9.3-9.4, docs/APP_CONTRACT.md 7.F) on hand-built exercises.

* seeing, partly seeing, not seeing: partial occlusion never costs more than total occlusion, the view-limited band
  freezes instead of draining, the cue names the element, active landmarks outside the picture are reported with the
  step that brings them back;
* arming: debounced, on the path, near the start; return legs only after the leg they return from reached something;
* partial range: progress credit and the partial hold rate, comparable across movement sizes, counted once with
  range adaptation, never for a pose off the movement's path;
* the sustained reach does not depend on the frame rate;
* per-leg planned facing, the turn allowance at a planned turn, and exercises whose sides cannot be told apart.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle
from posekiosk.core.types import BodyScale, LegPlan, Observation
from posekiosk.scoring.runner import (
    EVENT_LEG_COMPLETE,
    EVENT_SIDE_CHANGE,
    ExerciseRunner,
    RunnerParams,
)
from posekiosk.scoring.synth import synth_observation

from . import helpers as H

LEFT_ARM = ("l_elbow", "l_wrist", "l_hand")


def legs_of(runner: ExerciseRunner):
    summary = runner.summary()
    return [leg for rep in summary.reps for leg in rep.legs] + summary.open_legs


def in_picture(camera: CameraModel):
    """A ``simulate(drop=...)``-free degradation: landmarks outside the image are not reported (confidence 0), as a
    pose network reports them (``posekiosk.perception.layouts`` down-weights them to 10 %, below ``min_conf``)."""
    def degrade(obs: Observation) -> Observation:
        uv = obs.xy
        out = (uv[:, 0] < 0) | (uv[:, 0] >= camera.width) | (uv[:, 1] < 0) | (uv[:, 1] >= camera.height)
        obs.conf[out] = 0.0
        return obs
    return degrade


def run_frames(runner: ExerciseRunner, pose_of, seconds: float, fps: float, camera: CameraModel = H.CAM,
               scale: BodyScale = H.SCALE, root: np.ndarray = H.ROOT, heading=0.0, drop=None, degrade=None,
               noise_px: float = 0.0, seed: int = 0, t0: float = 0.0):
    """Feed ``pose_of(t)`` (quaternions) frame by frame; returns the states."""
    rng = np.random.default_rng(seed)
    states = []
    for i in range(int(round(seconds * fps)) + 1):
        t = t0 + i / fps
        psi = heading(t) if callable(heading) else heading
        obs = synth_observation(pose_of(t), scale, camera, root, psi, noise_px=noise_px, rng=rng,
                                drop=tuple(drop(t)) if drop is not None else ())
        if degrade is not None:
            obs = degrade(obs)
        states.append(runner.update(obs, root, t))
        if states[-1].done:
            break
    return states


def arms_up(t: float) -> np.ndarray:
    return H.blend(H.rest(), H.arms(90), min(t, 1.0)).quat


# --------------------------------------------------------------------------------------------- seeing, partly seeing
def test_partial_occlusion_never_costs_more_than_total_occlusion():
    """Mid-hold the left elbow, the whole left arm or both arms disappear for 1.5 s. Every case is "cannot see" - the
    coverage gate is a withhold / show switch (E5), and a frame that lacks part of what the leg moves is not a
    measurement: never a lowered number - and the credit is frozen in every case, never drained; the cue names an
    element of the hidden arm. (The first 0.25 s the landmarks are held where they were last reported.)"""
    ex = H.arm_raise_hold(hold_s=15.0, repetitions=1)
    after = {}
    hold_s = RunnerParams().landmark_hold_s
    cases = (("band", ("l_elbow",)), ("part", LEFT_ARM), ("all", LEFT_ARM + ("r_elbow", "r_wrist", "r_hand")))
    for label, hidden in cases:
        runner = ExerciseRunner(ex, H.SCALE, H.CAM)
        states = run_frames(runner, arms_up, 8.0, 10.0, drop=lambda t, hidden=hidden: hidden if 4.0 <= t < 5.5 else ())
        during = [s for s in states if 4.0 + hold_s + 0.05 <= s.t_s < 5.45]
        before = max(s.hold_s for s in states if s.t_s < 4.0 + hold_s + 0.05)
        assert all(s.hold_s == pytest.approx(before, abs=1e-6) and s.hold_rate == 0.0 for s in during), label
        after[label] = next(s.hold_s for s in states if s.t_s >= 5.5) - before
        named = {c.element for s in during if s.t_s >= 4.5 for c in s.cues}
        assert all(not s.can_see and not s.view_limited and s.score == 0.0 for s in during), label
        arms = {"l_upper_arm", "l_forearm", "l_hand"} | ({"r_upper_arm", "r_forearm", "r_hand"} if label == "all" else set())
        assert named and named <= arms, (label, named)
    assert min(after.values()) >= after["all"] - 0.05 and after["all"] >= -0.05, after


def test_a_long_partial_occlusion_drains_like_a_total_one():
    """The freeze is bounded by t_freeze_s in the view-limited band as well: partial occlusion never costs *less*
    than total occlusion either (it is not a loophole to keep credit while hiding the limb that is wrong)."""
    ex = H.arm_raise_hold(hold_s=15.0, repetitions=1)
    lost = {}
    for label, hidden in (("part", LEFT_ARM), ("all", LEFT_ARM + ("r_elbow", "r_wrist", "r_hand"))):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM)
        states = run_frames(runner, arms_up, 9.0, 10.0, drop=lambda t, hidden=hidden: hidden if t >= 4.0 else ())
        lost[label] = max(s.hold_s for s in states) - states[-1].hold_s
    assert lost["part"] == pytest.approx(lost["all"], abs=0.11) and lost["all"] > 1.0, lost


def _close_camera() -> CameraModel:
    return CameraModel.from_fov(1920, 1080, hfov_deg=75.0, height_m=1.5, pitch_deg=0.0)


def test_hands_outside_the_picture_ask_for_a_step_back_instead_of_a_grade():
    """A visitor 1 m from a level camera at 1.5 m raises the arms overhead: the wrists and hands leave the top of the
    picture. The runner says so, with the step that brings them back (half a metre further away), instead of grading
    on what is left."""
    cam = _close_camera()
    ex = H.exercise("overhead", {"neutral": H.rest(), "up": H.arms(180)},
                    [LegPlan("move", "neutral", "up", 1.5), LegPlan("hold", "neutral", "up", 6.0)])
    root = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    runner = ExerciseRunner(ex, H.SCALE, cam)
    states = run_frames(runner, lambda t: H.blend(H.rest(), H.arms(180), min(t, 1.0)).quat, 4.0, 10.0, camera=cam,
                        root=root, degrade=in_picture(cam))
    late = [s for s in states if s.t_s >= 2.5]
    cues = [c for s in late for c in s.cues]
    assert cues and all(c.key == "visibility.step_back" for c in cues), {c.key for c in cues}
    cue = cues[-1]
    assert cue.element in ("l_forearm", "r_forearm", "l_hand", "r_hand") and cue.distance == pytest.approx(0.5)
    assert cue.direction[2] < -0.99  # the visitor's back: away from the camera
    assert all(s.score == 0.0 or not s.can_see or s.view_limited for s in late)  # never a guessed grade


def test_a_hand_beyond_the_side_of_the_picture_asks_for_a_step_sideways():
    """Arms out to the sides, standing 1.6 m to the camera's right of the middle: the left elbow, wrist and hand leave
    the picture. The visitor is told to step to their own right (toward the middle of the picture, in their body
    frame) by half a metre - not back, although that would help through perspective too."""
    ex = H.exercise("t_pose", {"neutral": H.rest(), "t": H.arms(90)},
                    [LegPlan("move", "neutral", "t", 1.5), LegPlan("hold", "neutral", "t", 6.0)])
    root = np.array([1.6, 0.0, -2.6], dtype=np.float32)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = run_frames(runner, arms_up, 4.0, 10.0, root=root, degrade=in_picture(H.CAM))
    keys = {c.key for s in states if s.t_s >= 2.5 for c in s.cues}
    assert keys == {"visibility.step_right"}, keys
    cue = states[-1].cues[0]
    assert cue.direction[0] < -0.99 and cue.element in ("l_forearm", "l_hand", "l_upper_arm") and cue.distance == 0.5


def test_no_step_helps_a_camera_looking_down_at_a_raised_hand():
    """The totem camera looks 20 degrees down: its picture ends about 3 degrees above the horizon, so a hand far above
    the camera stays outside at any reasonable distance. The cue names the element and asks for no step."""
    ex = H.exercise("overhead", {"neutral": H.rest(), "up": H.arms(180)},
                    [LegPlan("move", "neutral", "up", 1.5), LegPlan("hold", "neutral", "up", 6.0)])
    tall = BodyScale.default(2.0)
    root = np.array([0.0, 0.0, -2.0], dtype=np.float32)
    runner = ExerciseRunner(ex, tall, H.CAM)
    states = run_frames(runner, lambda t: H.blend(H.rest(), H.arms(180), min(t, 1.0)).quat, 4.0, 10.0, scale=tall,
                        root=root, degrade=in_picture(H.CAM))
    keys = {c.key for s in states if s.t_s >= 2.5 for c in s.cues}
    assert keys == {"visibility.out_of_view"}, keys
    assert float(np.linalg.norm(states[-1].cues[0].direction)) == 0.0


# ---------------------------------------------------------------------------------------------------------- arming
def test_standing_still_in_the_middle_of_a_chained_leg_never_arms_it():
    """Head tilted left -> right passes through upright. A visitor who stands upright the whole time sits half-way
    along that chained leg: it never arms (no single noisy frame can arm it either), and the return from the right
    (never reached) does not arm."""
    left = H.neck_tilt(30.0)
    cycle = [LegPlan("move", "neutral", "left", 1.5), LegPlan("move", "left", "right", 2.0),
             LegPlan("move", "right", "neutral", 1.5, weight=0.5, returning=True)]
    ex = H.exercise("tilt_across", {"neutral": H.rest(), "left": left, "right": H.mirror(left)}, cycle)
    for seed in (1, 2, 3):
        runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
        states = run_frames(runner, lambda t: H.rest().quat, 12.0, 10.0, noise_px=3.0, seed=seed)
        assert not any(s.armed for s in states if s.leg > 0), seed
        assert max(s.score for s in states if s.leg > 0) == 0.0 and runner.summary().score < 0.05


def test_one_frame_near_the_start_does_not_arm_a_leg():
    """Staying in the goal pose of a cycle without a return leg must not count the second repetition. A single frame
    back at the start (a glitch) is not enough to arm it; a real return to the start, held for t_enter_s, is."""
    cycle = [LegPlan("move", "neutral", "up", 1.5), LegPlan("hold", "neutral", "up", 1.0)]
    ex = H.exercise("no_return", {"neutral": H.rest(), "up": H.arms(90)}, cycle, repetitions=2)
    glitch = H.Script([(0.0, H.rest()), (0.5, H.rest()), (1.5, H.arms(90)), (4.0, H.arms(90)), (4.01, H.rest()),
                       (4.1, H.rest()), (4.11, H.arms(90))])
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, glitch, 20.0, fps=10)
    second = [s for s in states if s.rep == 1]
    assert second and not any(s.armed for s in second)  # one frame at the start: not armed
    assert runner.summary().reps_counted == 1


def test_returning_from_the_wrong_side_earns_nothing_and_a_partial_return_is_partial():
    ex = H.neck_alternate(hold_s=1.0, repetitions=1)
    mirror = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    swapped = {"left": "right", "right": "left"}

    class Mirror(H.Follower):  # does the other side whenever asked for one
        def quat(self, t, state=None):
            q = super().quat(t, state)
            return H.mirror(H.Pose(q)).quat

    states = H.simulate(mirror, Mirror(ex), 60.0)
    back = [leg for leg in legs_of(mirror) if leg.returning]
    assert back and all(leg.score == 0.0 and not leg.completed for leg in back)
    assert not any(s.armed for s in states if ex.cycle[s.leg].returning)
    assert swapped  # (documentation: the visitor performs the mirror image of every leg)

    # A visitor who goes 60 % of the way and comes back: the return arms (it continues where the hold left the
    # visitor) and is worth the share of the pose it returns from that was kept - the level of that hold.
    partial = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    H.simulate(partial, H.Follower(ex, reach=0.6), 60.0)
    legs = legs_of(partial)
    for k, leg in enumerate(legs):
        if leg.returning:
            came_from = legs[k - 1]
            assert came_from.kind == "hold" and leg.completed and leg.reach > 0.9
            share = min(1.0, came_from.quality / 0.97)
            assert leg.from_share == pytest.approx(share, abs=1e-6)
            assert leg.score == pytest.approx(min(leg.reach * leg.form, leg.live_peak) * leg.tempo * share, abs=1e-6)
            assert leg.score < 0.8


# --------------------------------------------------------------------------------------------------- partial range
def partial_first_hold(ex, reach: float, params: RunnerParams | None = None, seconds: float = 25.0):
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, params or H.quick_params(hold_timeout_factor=2.0, hold_timeout_extra_s=6.0))
    states = H.simulate(runner, H.Follower(ex, reach=reach), seconds)
    legs = legs_of(runner)
    hold = next(leg for leg in legs if leg.kind == "hold")
    first = [leg for leg in legs[: legs.index(hold) + 1]]
    return sum(leg.weight * leg.score for leg in first) / sum(leg.weight for leg in first), hold, states, runner


@pytest.mark.parametrize("raise_deg", [60.0, 160.0])
def test_partial_range_earns_its_share_and_a_hold_is_credited_at_the_partial_rate(raise_deg: float):
    ex = H.arm_raise_hold(hold_s=3.0, repetitions=1, raise_deg=raise_deg)
    scores = {}
    for reach in (0.0, 0.5, 0.7, 0.85, 1.0):
        score, hold, states, _ = partial_first_hold(ex, reach)
        scores[reach] = score
        holding = [s for s in states if s.kind == "hold" and s.leg == 1]
        if reach in (0.5, 0.7):  # held part of the range: credited at the partial rate, never in the pose
            assert not any(s.in_pose for s in holding)
            assert any(0.0 < s.hold_rate < 1.0 for s in holding) and hold.attempt_s > 0.0
    values = [scores[r] for r in (0.0, 0.5, 0.7, 0.85, 1.0)]
    assert all(b > a for a, b in zip(values, values[1:])), scores  # monotone in the range
    assert scores[0.0] < 0.03 and scores[1.0] > 0.93
    assert 0.45 <= scores[0.7] <= 0.75, scores  # a fair share, below a full performance and below the pass mark
    assert scores[0.5] < scores[1.0] - 0.4


def test_the_same_share_of_a_small_and_of_a_large_movement_scores_alike():
    """70 % of a 60 degree and of a 160 degree arm raise (the old spread on the library was 0.17 vs 0.82)."""
    small, _, _, _ = partial_first_hold(H.arm_raise_hold(hold_s=3.0, raise_deg=60.0), 0.7)
    large, _, _, _ = partial_first_hold(H.arm_raise_hold(hold_s=3.0, raise_deg=160.0), 0.7)
    assert abs(small - large) < 0.15, (small, large)


def test_a_pose_off_the_movement_path_earns_no_partial_credit():
    """The leg raises the left arm; the visitor raises the right one instead - a pose that shares the trunk and half
    the arms with the goal, but it is not partial progress along the movement: no partial hold credit."""
    ex = H.exercise("left_arm", {"neutral": H.rest(), "up": H.arms(120, 0)},
                    [LegPlan("move", "neutral", "up", 1.5), LegPlan("hold", "neutral", "up", 3.0)])
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.arms(0, 120))]), 12.0)
    holding = [s for s in states if s.kind == "hold"]
    assert holding and all(s.hold_rate <= 0.0 for s in holding)
    assert next(leg for leg in legs_of(runner) if leg.kind == "hold").score == 0.0


def test_range_adaptation_and_partial_credit_count_a_short_range_once():
    """A visitor who settles at 70 %: with range adaptation the personal score is about full (the goal moved to them),
    the absolute one about what the same performance earns without adaptation - not less (the shortfall is not
    charged twice) and not more."""
    ex = H.arm_raise_hold(hold_s=1.5, repetitions=2)
    plain = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params(move_timeout_s=6.0))
    H.simulate(plain, H.Follower(ex, reach=0.7), 60.0)
    adapted = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params(adapt_range=True, move_timeout_s=6.0))
    H.simulate(adapted, H.Follower(ex, reach=0.7), 60.0)
    a, b = plain.summary(), adapted.summary()
    assert b.alphas and b.score > 0.95 and a.score < 0.7
    assert abs(b.score_abs - a.score) < 0.12, (a.score, b.score_abs)


# ------------------------------------------------------------------------------------------------------ move credit
def first_move(ex, visitor, seconds: float = 8.0):
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, visitor, seconds, stop_when_done=False)
    return next(s.leg_result for s in states if s.leg_result is not None), states


def test_a_move_is_never_credited_above_the_live_score_it_showed():
    """Reach is taken at its peak and form along the way, so their product can credit a movement whose form broke at
    the end more than the live score ever showed: the arms raised cleanly to 60 %, then the rest of the raise with the
    left thigh coming up as well (a broken constraint, as on the wrong side of the knee hug, where the arms look alike
    and the other leg rises) - the clean part averages the break away. A move leg is credited at most the sustained
    peak of its live score (``LegResult.live_peak``); a clean raise is not affected."""
    ex = H.arm_raise_hold(hold_s=1.0, raise_deg=120.0)
    up = H.arms(120.0)
    knee_up = up.copy()
    knee_up.quat[H.J("l_hip")] = q_from_axis_angle(H.X, -math.radians(90.0))  # hip flexion: the thigh comes forward
    clean, _ = first_move(ex, H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.8, up)]))
    broken, states = first_move(ex, H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.0, H.blend(H.rest(), up, 0.6)),
                                              (1.8, knee_up)]))
    assert clean.score > 0.93 and clean.score == pytest.approx(clean.reach * clean.form * clean.tempo, abs=0.02)
    shown = max(s.score for s in states if s.leg == 0)
    assert broken.reach > 0.9 and broken.live_peak <= shown + 1e-6  # the arms got there; the knee was on screen
    assert broken.score <= broken.live_peak * broken.tempo + 1e-6
    assert broken.score < broken.reach * broken.form - 0.05, (broken.score, broken.reach, broken.form, broken.live_peak)
    assert broken.score < clean.score - 0.2


def test_a_return_is_worth_the_share_of_the_pose_the_live_score_showed():
    """The same broken raise (arms up, the thigh coming up as well), then back to standing: the return leg is worth
    the share of the pose it returns from that the live score showed (``live_peak`` of the raise), not the reach of the
    arms alone - on the wrong side of the knee hug (arms alike, the other leg up) the return used to earn 0.68 of its
    weight on the level camera, now 0.29."""
    ex = H.out_and_back(repetitions=1, raise_deg=120.0)
    up = H.arms(120.0)
    knee_up = up.copy()
    knee_up.quat[H.J("l_hip")] = q_from_axis_angle(H.X, -math.radians(90.0))
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    H.simulate(runner, H.Script([(0.0, H.rest()), (0.3, H.rest()), (1.0, H.blend(H.rest(), up, 0.6)), (1.8, knee_up),
                                 (4.0, knee_up), (5.0, H.rest())]), 12.0, stop_when_done=False)
    raise_leg, back = legs_of(runner)[:2]
    assert raise_leg.reach > 0.9 and raise_leg.live_peak < 0.7  # the arms got there, the pose as a whole did not
    assert back.returning and back.completed and back.reach > 0.9
    share = min(1.0, raise_leg.live_peak / RunnerParams().reach_done)
    assert back.score == pytest.approx(min(back.reach * back.form, back.live_peak) * back.tempo * share, abs=1e-6)
    assert back.score < 0.75 * back.reach * back.form * back.tempo


# ----------------------------------------------------------------------------------------------- sustained reach
@pytest.mark.parametrize("fps", [6.0, 10.0, 15.0, 30.0])
def test_the_sustained_reach_does_not_depend_on_the_frame_rate(fps: float):
    """The reach of the first leg of a neck tilt with 3 px noise: low-pass first, then the minimum over the window -
    the minimum of raw samples fell with their number (frame rate), and a slow mover was cut short."""
    ex = H.neck_alternate(hold_s=1.0, repetitions=1)
    reach = {}
    for move_s in (1.0, 3.0):
        values = []
        for seed in range(3):
            runner = ExerciseRunner(ex, H.SCALE, H.CAM)
            states = H.simulate(runner, H.Follower(ex, move_s=move_s), 12.0, fps=fps, noise_px=3.0, seed=seed,
                                stop_when_done=False)
            first = next(s.leg_result for s in states if s.leg_result is not None)
            values.append(first.reach)
        reach[move_s] = float(np.mean(values))
    assert all(r > 0.93 for r in reach.values()), reach
    assert abs(reach[1.0] - reach[3.0]) < 0.04, reach


# ---------------------------------------------------------------------------------------- facing per leg, turning
def sided_facing(ex, left_deg: float, right_deg: float, half_deg: float = 15.0):
    """The same exercise with a planned facing per side (what the view planner does for one-sided poses)."""
    def plan(lp: LegPlan) -> LegPlan:
        deg = left_deg if lp.side == "left" else right_deg
        return replace(lp, facing=math.radians(deg), facing_range=(math.radians(deg - half_deg), math.radians(deg + half_deg)))
    return replace(ex, cycle=[plan(lp) for lp in ex.cycle])


def test_the_runner_uses_the_planned_facing_of_the_current_leg():
    ex = sided_facing(H.neck_alternate(hold_s=1.0, repetitions=1), 30.0, -30.0)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    first = runner.update(None, H.ROOT, 0.0)
    assert first.facing_target == pytest.approx(math.radians(30.0)) and first.heading == pytest.approx(math.radians(30.0))
    fields = first.to_fields()
    for key in ("facing_target", "turning", "hold_rate", "view_limited"):
        assert key in fields
    json.dumps(fields)

    def heading(t: float) -> float:  # faces the left side's way, turns to the right side's way at the side change
        return math.radians(30.0 if t < turn_at[0] else max(30.0 - (t - turn_at[0]) * 60.0, -30.0))

    turn_at = [math.inf]

    class Visitor(H.Follower):
        def quat(self, t, state=None):
            if state is not None and EVENT_SIDE_CHANGE in state.events and turn_at[0] == math.inf:
                turn_at[0] = t + 0.3
            return super().quat(t, state)

    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, Visitor(ex), 60.0, heading=heading)
    result = runner.summary()
    assert result.done and result.reps_counted == 1 and result.score > 0.9, result.score
    left = [s for s in states if s.side == "left"]
    right = [s for s in states if s.side == "right" and s.t_s > turn_at[0] + 1.5]
    assert all(s.facing_target == pytest.approx(math.radians(30.0)) for s in left)
    assert all(s.facing_target == pytest.approx(math.radians(-30.0)) for s in right)
    assert all(s.facing_ok for s in left if s.visible) and all(s.facing_ok for s in right)
    # The turn: a turn cue toward the new facing, the leg clock waits, then the leg runs normally.
    turning = [s for s in states if s.turning]
    assert turning and turning[0].side == "right" and turning[-1].t_s < turn_at[0] + 1.5
    assert any(c.key == "facing.turn_right" for s in turning for c in s.cues)
    assert all(s.leg_time_s == pytest.approx(turning[0].leg_time_s, abs=0.11) for s in turning)


def test_a_visitor_who_never_turns_gets_the_cue_and_the_usual_behaviour_after_the_allowance():
    """The visitor stays turned the left side's way. For the allowance the leg waits (clock and credit stand still)
    with the turn cue; then the leg runs as usual - graded from where the visitor stands, the turn cue staying."""
    ex = sided_facing(H.neck_alternate(hold_s=1.0, repetitions=1), 30.0, -30.0)
    params = H.quick_params()
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, params)
    states = H.simulate(runner, H.Follower(ex), 60.0, heading=math.radians(30.0))  # stays turned to the left side
    turning = [s for s in states if s.turning]
    assert turning and turning[-1].t_s - turning[0].t_s == pytest.approx(params.turn_allowance_s, abs=0.15)
    assert all(s.leg_time_s == pytest.approx(0.0, abs=0.11) and s.leg == turning[0].leg for s in turning)
    assert all(any(c.key == "facing.turn_right" for c in s.cues) for s in turning if s.t_s > turning[0].t_s + 0.5)
    after = [s for s in states if s.side == "right" and not s.turning and s.t_s > turning[-1].t_s]
    assert after and all(not s.facing_ok for s in after if s.visible)
    assert all(any(c.key == "facing.turn_right" for c in s.cues) for s in after if s.visible)
    first_right = next(leg for leg in legs_of(runner) if leg.side == "right")
    assert first_right.duration_s >= params.turn_allowance_s  # nothing happened on it before the allowance ran out


def test_hold_credit_does_not_drain_while_the_visitor_turns():
    """A cycle that starts each side with a hold (side-specific facings): the hold of the new side waits for the turn."""
    left = H.neck_tilt(30.0)
    cycle = [LegPlan("hold", "neutral", "left", 2.0, side="left"),
             LegPlan("move", "left", "neutral", 1.5, side="left", weight=0.5, returning=True),
             LegPlan("hold", "neutral", "right", 2.0, side="right"),
             LegPlan("move", "right", "neutral", 1.5, side="right", weight=0.5, returning=True)]
    ex = sided_facing(H.exercise("holds", {"neutral": H.rest(), "left": left, "right": H.mirror(left)}, cycle), 30.0, -30.0)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Follower(ex), 40.0, heading=lambda t: math.radians(30.0 if t < 8.0 else -30.0))
    turning = [s for s in states if s.turning]
    assert turning and all(s.hold_rate == 0.0 for s in turning)
    assert runner.summary().done


# ----------------------------------------------------------------------------------------- sides indistinguishable
def test_sides_that_cannot_be_told_apart_report_no_per_side_results_and_accept_the_mirror():
    ex = H.neck_alternate(hold_s=1.0, repetitions=1)

    class Mirror(H.Follower):  # does the other side whenever asked for one
        def quat(self, t, state=None):
            return H.mirror(H.Pose(super().quat(t, state))).quat

    plain = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    H.simulate(plain, Mirror(ex), 60.0)
    assert plain.summary().score < 0.1  # the sides can be told apart: the mirror is the wrong side

    blind = replace(ex, sides_distinguishable=False)
    runner = ExerciseRunner(blind, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, Mirror(blind), 60.0)
    summary = runner.summary()
    assert summary.done and summary.reps_counted == 1 and summary.score > 0.9, summary.score
    assert summary.side_scores == {} and summary.side_scores_abs == {} and summary.asymmetry is None
    assert not summary.alternating and not summary.sides_distinguishable
    assert json.loads(json.dumps(summary.to_dict()))["asymmetry"] is None
    assert H.count(states, EVENT_LEG_COMPLETE) == len(blind.cycle)

    # Doing the side asked for is of course fine as well.
    straight = ExerciseRunner(blind, H.SCALE, H.CAM)
    H.simulate(straight, H.Follower(blind), 60.0)
    assert straight.summary().score > 0.9 and straight.summary().asymmetry is None
