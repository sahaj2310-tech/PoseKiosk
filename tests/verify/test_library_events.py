"""Adversarial verification, part 2: holds that dip, limbs that disappear, visitors who face the wrong way.

* the 15 s holds survive a one-second dip with at most kappa (0.5 s/s) x the time below theta_out of credit lost, not
  a reset;
* when the active limbs are hidden the coverage gate closes ("cannot see") and hold credit freezes instead of the
  runner guessing a number; hiding part of them never costs more than hiding all of them; when they leave the
  picture (visitor too close, hands above the frame) the visitor is told so instead of being graded low;
* a visitor 30 degrees off the recommended facing is either still scored well (inside the compiled acceptable range
  this is required) or told which way to turn;
* partial range keeps a fair share of the credit, and returning from the wrong side earns nothing;
* regressions for the runner defects this verification found (short holds at a low frame rate, a blind frame just
  before the pose is entered).

The design concerns this verification reproduced as strict xfails ("silent middle band of the coverage gate", "arming
by one noisy frame", "partial range is not graded fairly") are resolved by runner and grading v2 (docs/ARCHITECTURE.md
9.3-9.4); their tests now pass as ordinary tests.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from posekiosk.scoring.runner import EVENT_LEG_COMPLETE, ExerciseRunner, RunnerParams
from tests.scoring import helpers as H
from tests.verify.harness import (
    LIBRARY_IDS,
    PEOPLE,
    Follower,
    Setup,
    active_landmarks,
    closed_legs,
    closed_score,
    compiled,
    first_forward_leg,
    first_side_done,
    framing,
    in_facing_range,
    outcome,
    patient,
    perform,
    quick,
)
from tests.verify.test_library_chain import HIGH, setup_for

LONG_HOLDS = tuple(i for i in LIBRARY_IDS if max(lp.seconds for lp in compiled(i).cycle if lp.kind == "hold") >= 15.0)
THETA_OUT = RunnerParams().theta_out


# --------------------------------------------------------------------------------------------------------- holds
@pytest.mark.parametrize("ex_id", LONG_HOLDS)
def test_a_fifteen_second_hold_survives_a_one_second_dip(ex_id: str):
    """At 6 s of credit the visitor sags 60 % of the way back to the start pose for one second. The live score drops
    below theta_out; at most kappa x the time below theta_out is lost (about half a second, never the hold - the
    frames of the sag still at or above theta_out keep earning), and the hold still completes."""
    k = LIBRARY_IDS.index(ex_id)
    camera = ("high", "low")[k % 2]
    ex = compiled(ex_id, camera)
    # No random drop-outs here: a burst on part of the active limb drains credit by itself (see
    # test_hiding_part_of_the_active_limbs_never_costs_more_than_hiding_all_of_them); this test isolates the dip.
    setup = replace(setup_for(ex_id, camera), fps=10.0, dropout=0.0)
    visitor = Follower(ex, dip=(6.0, 1.0, 0.6))
    run = perform(ex, visitor, setup, RunnerParams(), seed=701 + k,
                  stop=lambda s: s.leg_result is not None and s.leg_result.kind == "hold")
    assert visitor.dip_window is not None, "the visitor never reached 6 s of hold credit"
    t0, t1 = visitor.dip_window
    dt = 1.0 / setup.fps
    hold_idx = next(i for i, lp in enumerate(ex.cycle) if lp.kind == "hold")
    hold = [s for s in run.states if s.kind == "hold" and s.leg == hold_idx and s.rep == 0]
    before = max(s.hold_s for s in hold if s.t_s < t0)
    below = dt * sum(1 for s in hold if t0 <= s.t_s <= t1 + 0.5 and s.score < THETA_OUT)
    assert below >= 0.4, f"{setup.label}: the dip took the score below theta_out for only {below:.2f} s"
    lowest = min(s.hold_s for s in hold if s.t_s >= t0)
    drained = before - lowest
    kappa = RunnerParams().kappa
    # Drained at kappa = 0.5 s/s while below theta_out, never more; the sag's frames still above it keep earning.
    assert 0.0 <= drained <= kappa * below + 0.1 and drained <= 0.6, \
        f"{setup.label}: credit {before:.2f} -> {lowest:.2f} after {below:.2f} s below theta_out"
    leg = closed_legs(run)[-1]
    need = ex.cycle[hold_idx].seconds
    assert leg.kind == "hold" and leg.completed and leg.hold_completion == 1.0 and leg.quality > 0.8, leg
    # Time lost to the dip: the dip itself (not earning), the drained credit, and a moment to re-enter the pose.
    t_first = next(s.t_s for s in hold if s.hold_s > 0.0) - dt
    lost = (hold[-1].t_s - t_first) - need
    assert lost <= (t1 - t0) + drained + 1.2, f"{setup.label}: the hold lost {lost:.2f} s to a {t1 - t0:.1f} s dip"


# ------------------------------------------------------------------------------------------------- hidden limbs
class _HideDuringHold:
    """Hides ``names`` for ``seconds`` once the hold credit of the first hold reaches ``at_credit``."""

    def __init__(self, names: list[str], at_credit: float = 1.0, seconds: float = 1.5) -> None:
        self.names, self.at_credit, self.seconds = names, at_credit, seconds
        self.t0: float | None = None
        self.credit0 = 0.0

    def __call__(self, t: float, state) -> list[str]:
        if self.t0 is None and state is not None and state.kind == "hold" and state.hold_s >= self.at_credit:
            self.t0, self.credit0 = t, state.hold_s
        if self.t0 is not None and self.t0 <= t < self.t0 + self.seconds:
            return self.names
        return []


@pytest.mark.parametrize("ex_id", LIBRARY_IDS)
def test_hiding_the_active_limbs_closes_the_gate_and_freezes_the_hold(ex_id: str):
    """Mid-hold, every landmark of the leg's active elements stops being reported for 1.5 s (< T_freeze = 2 s):
    the runner must say it cannot see (gate closed, score 0, ``cannot_see``) rather than guess, keep the hold credit
    frozen, and complete the hold once the limbs are back."""
    k = LIBRARY_IDS.index(ex_id)
    camera = ("low", "high")[k % 2]
    ex = compiled(ex_id, camera)
    setup = setup_for(ex_id, camera)
    longest = max(lp.seconds for lp in ex.cycle if lp.kind == "hold")
    params = quick(1.0 if longest <= 5.0 else 4.0 / longest)
    hide = _HideDuringHold(active_landmarks(ex, first_forward_leg(ex)))
    run = perform(ex, Follower(ex), setup, params, seed=801 + k, hide=hide,
                  stop=lambda s: s.leg_result is not None and s.leg_result.kind == "hold")
    assert hide.t0 is not None, f"{setup.label}: the hold never reached 1 s of credit: {outcome(run, ex)}"
    hidden = [s for s in run.states if hide.t0 + 0.45 <= s.t_s < hide.t0 + hide.seconds]
    assert hidden and all(not s.can_see and s.score == 0.0 for s in hidden), \
        [(round(s.t_s, 2), s.can_see, round(s.coverage, 2), round(s.score, 2)) for s in hidden]
    assert all(abs(s.hold_s - hide.credit0) <= 0.2 for s in hidden), [round(s.hold_s, 2) for s in hidden]
    assert run.cannot_see_events >= 1
    leg = closed_legs(run)[-1]
    assert leg.kind == "hold" and leg.completed, f"{setup.label}: {leg}"


def test_hiding_part_of_the_active_limbs_never_costs_more_than_hiding_all_of_them():
    """Mid-hold, the left arm of the overhead elbow pull (coverage ~0.45) or every active landmark is hidden for 1 s.
    Formerly the partial case kept ``can_see`` with the live score crushed to <= 0.23 by the gate, and the credit
    drained 0.5 s while total occlusion froze it. Now partial occlusion is not a measurement either (or, between
    ``see_gate`` and a fully open gate, a view-limited one): the credit freezes in both cases, and the visibility cue
    names an element of the hidden arm."""
    ex = compiled("overhead_triceps", "high")
    names = active_landmarks(ex, first_forward_leg(ex))
    after = {}
    for label, hidden in (("part", [n for n in names if n.startswith("l_")]), ("all", names)):
        hide = _HideDuringHold(hidden, at_credit=2.0, seconds=1.0)
        run = perform(ex, Follower(ex), Setup(fps=10.0, dropout=0.0), quick(0.4), seed=5, hide=hide,
                      stop=lambda s: s.leg_result is not None and s.leg_result.kind == "hold")
        assert hide.t0 is not None
        after[label] = next(s.hold_s for s in run.states if s.t_s >= hide.t0 + hide.seconds) - hide.credit0
        if label == "part":
            told = {c.element for s in run.states if hide.t0 + 0.45 <= s.t_s < hide.t0 + hide.seconds for c in s.cues
                    if c.kind == "visibility"}
            assert told and told <= {"l_upper_arm", "l_forearm", "l_hand"}, told
    assert after["all"] > -0.05  # hiding everything freezes the credit
    assert after["part"] >= after["all"] - 0.05, after  # ... and hiding less must not cost more


def silent_crush(run, ex) -> float:
    """Share of the frames in which the runner itself measures the goal as achieved (achievement >= 0.9, armed,
    forward leg) yet reports ``can_see`` while the coverage gate has pushed the live score below 0.5: the visitor
    is shown a low number although nothing is wrong and nobody tells them why."""
    achieved = [s for s in run.states if s.armed and s.achievement >= 0.9 and not ex.cycle[s.leg].returning]
    crushed = [s for s in achieved if s.can_see and s.score < 0.5]
    return len(crushed) / max(len(achieved), 1)


def test_ankles_below_the_picture_are_graded_on_what_is_seen_or_reported():
    """Level camera, visitor 1.8 m away: the ankles are just below the frame (each side seen side-on at the facing
    planned for it; at 2 m they are inside now that the visitor turns between the sides). The side lunge bends thigh
    and shin; the runner may grade the visible thigh or say it cannot see, but it must not show a crushed score while
    claiming to see."""
    ex = compiled("side_lunge", "low")
    setup = Setup("low", 1.8, PEOPLE["mid"], fps=6.0)
    assert framing(ex, setup) < 1.0  # the oracle: part of what moves is outside the picture
    run = perform(ex, Follower(ex), setup, quick(), seed=901)
    assert silent_crush(run, ex) <= 0.25, silent_crush(run, ex)
    assert run.cannot_see_events >= 1
    for lg in closed_legs(run):  # a leg is either earned on what was seen, or not credited at all
        assert lg.score > 0.8 or lg.score < 0.05 or lg.returning, (lg.goal, lg.kind, round(lg.score, 3))


def test_hands_above_the_picture_are_reported_not_graded_low():
    """A 1.90 m visitor with long arms reaching overhead at 3.2 m from the totem camera: the hands are above the top of
    the frame. Acceptable outcomes: a high score, or "cannot see" for most of the reach. Not acceptable: a low score
    while the runner says it can see. (Formerly coverage between 0.35 and ~0.55 kept ``can_see`` while the gate crushed
    the score.) The visitor is told that the hands are outside the picture - a camera looking down 20 degrees cannot
    show them at any reasonable distance, so no step is suggested."""
    ex = compiled("overhead_reach", "high")
    setup = Setup("high", 3.2, PEOPLE["tall_long_arms"], fps=6.0)
    assert framing(ex, setup) < 1.0
    run = perform(ex, Follower(ex), setup, quick(), seed=902)
    assert run.summary.score > HIGH or silent_crush(run, ex) <= 0.25, (outcome(run, ex), silent_crush(run, ex))
    told = {(c.key, c.element) for s in run.states for c in s.cues if c.kind == "visibility"}
    assert any(key.startswith("visibility.") and key != "visibility.cannot_see" and element.endswith(("forearm", "hand"))
               for key, element in told), told


# ---------------------------------------------------------------------------------------------------- facing
@pytest.mark.parametrize("ex_id", LIBRARY_IDS)
def test_thirty_degrees_off_the_recommended_facing_is_scored_or_flagged(ex_id: str):
    """Inside the compiled acceptable range a correct performance must still score high. Outside it, the runner must
    either still score it high or tell the visitor which way to turn (facing flag in most frames and a
    ``facing.turn_*`` cue toward the recommended facing) - never silently grade a correct visitor low."""
    k = LIBRARY_IDS.index(ex_id)
    camera = ("high", "low")[(k // 2) % 2]
    offset = 30.0 if k % 2 == 0 else -30.0
    ex = compiled(ex_id, camera)
    setup = replace(setup_for(ex_id, camera), facing_offset_deg=offset)
    heading = float(ex.facing) + math.radians(offset)
    run = perform(ex, Follower(ex), setup, quick(0.25), seed=1001 + k, stop=first_side_done)
    score = closed_score(run)
    completed = all(lg.completed for lg in closed_legs(run))
    if in_facing_range(ex, heading):
        assert completed and score > HIGH, f"{setup.label} (inside the acceptable range): {score:.3f} {outcome(run, ex)}"
        return
    if completed and score > HIGH:
        return
    visible = [s for s in run.states if s.visible]
    flagged = float(np.mean([not s.facing_ok for s in visible]))
    want = "facing.turn_right" if offset > 0 else "facing.turn_left"
    keys = {c.key for s in visible for c in s.cues}
    assert flagged >= 0.6 and want in keys, f"{setup.label}: score {score:.3f}, facing flagged {flagged:.2f}, cues {sorted(keys)}"


# ------------------------------------------------------------------------------------------ resolved concerns
def test_seventy_percent_of_a_large_movement_keeps_a_fair_share_of_the_credit():
    """Formerly a visitor who went 70 % of the way on a large movement saw a live score of ~0.3-0.45, never entered the
    pose, earned no hold time and kept ~0.2-0.35 of the credit (a 35 deg neck tilt at 70 % kept ~0.8): hold credit was
    all-or-nothing at theta_in and partial range was graded on absolute tolerances. Now the progress credit (share of
    the range, on the path) and the partial hold rate give the same share of the range a comparable score - while a
    partial visitor still never holds the pose."""
    setup = Setup("high", 2.6, PEOPLE["mid"], fps=6.0)
    scores = {}
    for ex_id in ("overhead_reach", "cross_body_shoulder"):
        ex = compiled(ex_id, "high")
        run = perform(ex, Follower(ex, reach=0.7), setup, patient(), seed=1101, stop=first_side_done)
        scores[ex_id] = closed_score(run)
        assert not any(s.in_pose for s in run.states if s.kind == "hold"), ex_id
    assert min(scores.values()) >= 0.45, scores
    reference = compiled("neck_side_tilt", "high")
    neck = perform(reference, Follower(reference, reach=0.7), setup, patient(), seed=1101, stop=first_side_done)
    assert max(scores.values()) < closed_score(neck) + 0.05, (scores, closed_score(neck))


def test_returning_from_the_wrong_side_earns_nothing():
    """Formerly a visitor who did the other side was far from the goal of the return leg, so the return leg armed
    (achievement <= 0.30) and returning to neutral earned its full weight. A return leg now arms only after the leg it
    returns from reached something, and only near its own start on its path."""
    ex = compiled("neck_side_tilt", "high")
    setup = Setup("high", 2.6, PEOPLE["mid"], fps=6.0)
    run = perform(ex, Follower(ex, mirror=True), setup, patient(), seed=1102, stop=first_side_done)
    assert closed_score(run, returning=True) < 0.2, closed_score(run, returning=True)
    assert not any(s.armed for s in run.states if ex.cycle[s.leg].returning)


def test_the_sustained_reach_does_not_depend_on_frame_rate_or_tempo():
    """Formerly the sustained reach was the minimum of the noisy samples in a 0.2 s window, so more samples gave a
    lower minimum: the first leg of the neck side tilt reached 0.97 at 15 fps, 0.93 at 30 fps and 0.85 for a slow
    mover at 30 fps. Low-pass first, then the minimum; and a leg only settles once the phase stops advancing."""
    ex = compiled("neck_side_tilt", "high")
    means = {}
    for fps, tempo in ((10.0, 1.0), (15.0, 1.0), (30.0, 1.0), (30.0, 0.4)):
        reaches = []
        for seed in range(3):
            run = perform(ex, Follower(ex, tempo=tempo), Setup("high", 2.6, PEOPLE["mid"], fps=fps), quick(0.3),
                          seed=40 + seed, stop=lambda s: s.leg_result is not None)
            reaches.append(closed_legs(run)[0].reach)
        means[(fps, tempo)] = float(np.mean(reaches))
    assert max(means.values()) - min(means.values()) <= 0.06 and min(means.values()) > 0.9, means


# ------------------------------------------------------------------------------------------ runner regressions
class _OldShortLegReach(ExerciseRunner):
    """The runner as it was: a leg closed before its first full reach window keeps reach 0 (and a hold did not yet
    continue the reach of the move leg that led into it)."""

    def _close_leg(self, run, t_s, completed):  # noqa: ANN001 - test double
        run.window.clear()
        if run.plan.kind == "hold":
            run.reach = run.reach_abs = 0.0
        return super()._close_leg(run, t_s, completed)


def test_a_hold_shorter_than_the_reach_window_still_counts_its_repetition():
    """Regression: at 6 fps a 0.3 s hold completes in two frames, before its reach window has ever filled; its reach
    stayed 0 and the repetition was rejected (``reach >= 0.5``) although every leg completed. (The window is 0.1 s
    after a 0.1 s low-pass now, which two frames at 6 fps do cover; a 0.4 s window reproduces the situation.)"""
    ex = H.arm_raise_hold(hold_s=0.3, repetitions=1)
    params = RunnerParams(reach_window_s=0.4)
    for cls, counted in ((ExerciseRunner, True), (_OldShortLegReach, False)):
        runner = cls(ex, H.SCALE, H.CAM, params)
        H.simulate(runner, H.Follower(ex, move_s=1.0), 20.0, fps=6.0)
        summary = runner.summary()
        hold = summary.reps[0].legs[1]
        assert hold.kind == "hold" and hold.completed and hold.duration_s < 0.5
        assert (summary.reps_counted == 1) is counted, (cls.__name__, hold.reach)
    assert hold.reach == 0.0  # the old behaviour, reproduced by the test double
    fixed = ExerciseRunner(ex, H.SCALE, H.CAM)
    H.simulate(fixed, H.Follower(ex, move_s=1.0), 20.0, fps=6.0)
    assert fixed.summary().reps[0].legs[1].reach > 0.9 and fixed.summary().score > 0.95


def test_a_blind_frame_before_entering_the_pose_does_not_truncate_the_reach():
    """Regression: one frame with the active landmarks dropped just before the pose was entered put a 0 into the
    sustained-reach window; the settle timer then ran from the last growth *before* the entry and closed the move leg
    in the entry frame with reach 0.46 (live score 1.0): the repetition was lost. The exact library case, 6 fps."""
    ex = compiled("wide_squat_shoulder_twist", "high")
    run = perform(ex, Follower(ex), Setup(fps=6.0), quick(), seed=1)
    legs = closed_legs(run)
    assert all(lg.completed and lg.reach > 0.9 for lg in legs), [(lg.goal, lg.kind, round(lg.reach, 2)) for lg in legs]
    assert run.summary.reps_counted == 1 and run.summary.score > 0.9
    # Deterministic, noise-free version: one frame without any observation just after the live score crossed
    # theta_in (arms rising over 1 s, 6 fps). The old settle rule closed the leg at the entry frame with reach 0.50.
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Follower(ex, move_s=1.0), 12.0, fps=6.0, hidden=lambda t: abs(t - 4.0 / 6.0 * 2) < 0.01)
    first = runner.summary().reps[0].legs[0]
    assert any(not s.visible for s in states) and first.completed and first.reach > 0.9, first
    assert any(EVENT_LEG_COMPLETE in s.events for s in states)
