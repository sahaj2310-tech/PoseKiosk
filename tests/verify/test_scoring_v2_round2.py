"""Adversarial verification, part 4: the findings of the scoring v2 review (round 2), as regression tests.

* A visitor who already turns toward the next side while coming back from the first one is not told to turn back,
  and the return is measured; a side that is withheld because the visitor does not face it says so (``can_see``
  False, ``ExerciseSummary.off_facing_sides``).
* The planned standing zone is honoured: correct visitors at its near edge (2.0 m) pass, unless the compiler's
  framing check warns that too much of the movement is outside the picture for them - and every visitor it names
  does fail. A part outside the picture is not required; the gate decides whether the rest is a measurement.
* Hiding never pays: an element missing altogether although the view shows it - the head, a far-side arm - counts as
  not moved, so a lazy visitor gains nothing by hiding the lazy limb.
* A single dip of a short hold is judged by its level, not by the stillness; the hold counts from the end of the
  visitor's movement.
* The acceptable range is about the view (a part leaving the picture asks for a step, not a turn), and a planned
  facing with the screen in view keeps it in view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import JOINT_INDEX
from posekiosk.core.types import BodyScale
from posekiosk.posekit import io
from posekiosk.posekit.compiler import compile_report
from posekiosk.posekit.viewplan import child_scale
from posekiosk.scoring.runner import EVENT_LEG_COMPLETE, RunnerParams
from tests.verify import harness as Hv
from tests.verify.harness import (
    LIBRARY_IDS,
    PEOPLE,
    Follower,
    Person,
    Setup,
    closed_legs,
    compiled,
    outcome,
    perform,
    quick,
    report,
)
from tests.verify.test_library_chain import FULL, HIGH
from tests.verify.test_scoring_v2_fixes import _HoldGame


# ------------------------------------------------------------------------------------------------------------ turns
class _EarlyTurn:
    """Faces the first side's facing; as soon as the first side's return leg is shown (after ``react_s``) turns to the
    second side's facing at about 90 deg/s - the visitor told in advance "you will turn half-way" who anticipates it."""

    def __init__(self, ex, react_s: float = 0.3, speed_deg_s: float = 90.0) -> None:
        self.left = Hv.leg_facing(ex, 0)
        self.right = next(Hv.leg_facing(ex, i) for i, lp in enumerate(ex.cycle) if lp.side == "right")
        self.i_ret = next(i for i, lp in enumerate(ex.cycle) if lp.side == "left" and lp.returning)
        self.react_s, self.speed = react_s, math.radians(speed_deg_s)
        self.t_turn: float | None = None

    def __call__(self, t: float, state) -> float:
        if self.t_turn is None and state is not None and (state.leg >= self.i_ret or state.side == "right"):
            self.t_turn = t + self.react_s
        if self.t_turn is None:
            return self.left
        w = min(max((t - self.t_turn) * self.speed / abs(self.right - self.left), 0.0), 1.0)
        return self.left + (self.right - self.left) * w * w * (3.0 - 2.0 * w)


@pytest.mark.parametrize("seed", [1, 2])
def test_turning_toward_the_next_side_while_coming_back_is_not_punished(seed: int):
    """Round 2, finding 1: the side lunge on the level camera turns the visitor from +60 to -60 deg between the sides,
    and the app announces it in advance. A correct visitor who started turning while coming back from the left lunge
    was withheld (every leg of a per-side plan was measured only inside its own side's range), told to turn back, and
    the return timed out: 0.875-0.883, no repetition, not passed. The return goes back to the wide stance, the same
    pose for both sides: it is measured wherever the visitor stands, and the next side's range counts as facing."""
    ex = compiled("side_lunge", "low")
    assert Hv.turns_between_sides(ex)
    turn = _EarlyTurn(ex)
    run = perform(ex, Follower(ex), Setup("low", 2.6, PEOPLE["mid"], fps=8.0), quick(0.25), seed=seed, turner=turn)
    o = outcome(run, ex)
    assert run.done and run.summary.passed and o.reps == 1 and min(o.sides.values()) > HIGH, o
    back = next(lg for lg in closed_legs(run) if lg.side == "left" and lg.returning)
    assert back.completed and back.score > HIGH, back
    assert turn.t_turn is not None
    late = [s for s in run.states if s.leg == turn.i_ret and s.t_s > turn.t_turn + 1.0]
    assert late and not any(c.key == "facing.turn_left" for s in late for c in s.cues)  # never "turn back"
    assert run.summary.off_facing_sides == []


def test_a_side_withheld_for_its_facing_says_so():
    """Round 2, finding 6: a frame withheld because the visitor does not face the side's planned facing reported
    ``can_see`` True with score 0 (the app showed a measured 0), and the summary could not tell "not turned" from "not
    done". Now such a frame is not seen (``can_see`` False, the turn cue first) and the summary names the side."""
    ex = compiled("side_lunge", "low")
    run = perform(ex, Follower(ex), Setup("low", 2.6, PEOPLE["mid"], fps=8.0), quick(0.25), seed=7,
                  heading_fn=lambda t: math.radians(60.0))  # never turns
    after = [s for s in run.states if s.side == "right" and s.visible and not s.turning
             and Hv.leg_facing(ex, s.leg) < 0.0 and not ex.cycle[s.leg].returning]
    assert after and all(not s.can_see and s.score == 0.0 and not s.facing_ok for s in after)
    assert np.mean([any(c.key == "facing.turn_right" for c in s.cues) for s in after]) > 0.8
    assert run.summary.off_facing_sides == ["right"] and not run.summary.passed


# --------------------------------------------------------------------------------------------------- standing zone
@dataclass(frozen=True)
class _Child:
    """A young child (``viewplan.child_scale`` proportions), as the planner's population models one."""

    stature_m: float = 1.10

    def scale(self) -> BodyScale:
        return child_scale(self.stature_m)

    def default_scale(self) -> BodyScale:
        return BodyScale.default(self.stature_m)

    @property
    def label(self) -> str:
        return f"child {self.stature_m:.2f} m"


#: The cases of the finding (the deck exercises that lost correct visitors at 2.0 m); every exercise with
#: POSEKIOSK_VERIFY_FULL=1.
_EDGE = (("forward_lunge_hold", "high"), ("standing_quad_stretch", "high"), ("wide_fold_clasp", "high"),
         ("standing_side_bend", "high"), ("overhead_reach", "high"), ("star_stretch", "high"),
         ("forward_lunge_hold", "low"), ("standing_quad_stretch", "low"), ("wide_fold_clasp", "low"))
EDGE_CASES = [(i, c) for i in LIBRARY_IDS for c in ("high", "low")] if FULL else list(_EDGE)
#: Integration (2026-11-15): on the level camera the quad stretch's last return sets the foot down below the picture;
#: between 90 % of the path (in the picture: the framing check's point) and the floor there are 2-3 frames at 6 fps to
#: confirm the pose (``t_enter_s`` 0.3 s counts from the second frame above ``theta_in``). At 6 fps a correct 1.45-1.95 m
#: visitor there is a coin flip: the score stays high (0.93-0.97) but the repetition counts for about half of the seeds
#: (27 of 48 of ``_COIN_SEEDS``; 35 of 60 over seeds 0-19); at 12 fps every one passes. A frame-rate question of the pose
#: entry, open for the scoring owner. These visitors are checked as a rate (``test_the_near_edge_coin_flip_is_a_rate``)
#: instead of one seed (a non-strict xfail there could never fail, so it did not guard against getting worse).
_EDGE_COIN_FLIP = {("standing_quad_stretch", "low")}
_COIN_SEEDS = range(24 if FULL else 16)  #: per stature (1.45, 1.70, 1.95 m) at 6 fps
_COIN_SEEDS_12FPS = range(24 if FULL else 6)
_COIN_MIN_SHARE = 0.45  #: of the 6 fps runs whose repetition counts (measured 27 of 48 = 0.56)


def _edge_param(i: str, c: str):
    return pytest.param(i, c, id=f"{i}-{c}")


@pytest.mark.parametrize("ex_id,camera", [_edge_param(i, c) for i, c in EDGE_CASES])
def test_correct_visitors_at_the_near_edge_of_the_standing_zone_pass_unless_warned(ex_id: str, camera: str):
    """Round 2, findings 3 and 4: the planner's population - and so the standing zone a plan promises - starts at 2.0 m.
    There fix 1 lost 39 genuine passes (the totem forward lunge, quad stretch, wide fold, side bend at 2.0 m ...): an
    active foot outside the picture was never excused, the visitor was asked to step, and the return legs never
    completed. Meanwhile 7 of 12 framing warnings named visitors who passed. Now a part outside the picture is not
    required (it is still unmeasured in the coverage, and the gate decides), and the framing check predicts the runtime:
    every visitor 2.0 m away (child 1.10 m, 1.45, 1.70, 1.95 m) passes unless the check says the leg cannot be graded
    for them - and then they do not pass, and the warning names a visitor of that kind."""
    rep = report(ex_id, camera)
    view = rep.view
    ex = compiled(ex_id, camera)
    warned = [w for w in rep.warnings if w.code == "out_of_frame"]
    for stature in (1.10, 1.45, 1.70, 1.95):
        k = view.visitors.index((2.0, stature))
        withheld = any(bool(lv.out_of_frame[k, view.leg_index(lv)]) for lv in view.legs if lv.moves)
        if (ex_id, camera) in _EDGE_COIN_FLIP and not withheld:
            continue  # a 6 fps coin flip: checked as a rate over seeds (test_the_near_edge_coin_flip_is_a_rate)
        person = _Child(stature) if stature < 1.3 else Person(stature)
        run = perform(ex, Follower(ex), Setup(camera, 2.0, person, fps=6.0), quick(0.25),
                      seed=1000 + LIBRARY_IDS.index(ex_id))
        o = outcome(run, ex)
        if withheld:
            assert not run.summary.passed, (stature, o)
            assert warned, f"{ex_id} {camera}: {stature} m at 2.0 m withheld but not warned"
        else:
            assert run.summary.passed and o.reps == o.reps_total and o.score > HIGH, (stature, o)


@pytest.mark.parametrize("ex_id,camera", sorted(_EDGE_COIN_FLIP))
def test_the_near_edge_coin_flip_is_a_rate(ex_id: str, camera: str):
    """The near-edge cases whose pose entry is a coin flip at 6 fps (``_EDGE_COIN_FLIP``), as rates: every correct
    1.45-1.95 m visitor 2.0 m away (none of them warned) keeps a high score, at least ``_COIN_MIN_SHARE`` of them pass
    with the repetition counted at 6 fps, and every one passes at 12 fps. Getting worse fails here."""
    rep = report(ex_id, camera)
    view = rep.view
    ex = compiled(ex_id, camera)
    statures = (1.45, 1.70, 1.95)
    for stature in statures:
        k = view.visitors.index((2.0, stature))
        assert not any(bool(lv.out_of_frame[k, view.leg_index(lv)]) for lv in view.legs if lv.moves), stature
    rows = []
    for stature in statures:
        for seed in _COIN_SEEDS:
            run = perform(ex, Follower(ex), Setup(camera, 2.0, Person(stature), fps=6.0), quick(0.25), seed=seed)
            o = outcome(run, ex)
            rows.append((stature, seed, run.summary.passed and o.reps == o.reps_total, o.score))
    assert all(score > HIGH for *_, score in rows), [r for r in rows if r[3] <= HIGH]
    passed = sum(ok for _, _, ok, _ in rows)
    assert passed >= _COIN_MIN_SHARE * len(rows), (f"{passed} of {len(rows)} at 6 fps",
                                                   [r[:2] for r in rows if not r[2]])
    for stature in statures:
        for seed in _COIN_SEEDS_12FPS:
            run = perform(ex, Follower(ex), Setup(camera, 2.0, Person(stature), fps=12.0), quick(0.25), seed=seed)
            o = outcome(run, ex)
            assert run.summary.passed and o.reps == o.reps_total and o.score > HIGH, (stature, seed, o)


def test_a_part_outside_the_picture_is_graded_on_the_rest_and_the_step_is_still_asked():
    """Round 2, finding 3: the totem forward lunge at 2.0 m - the front foot leaves the bottom of the picture. The frame
    is graded on what the picture shows (the gate is open, nothing is withheld for the foot), and the visitor is still
    told which step brings it back (a visibility cue while graded)."""
    ex = compiled("forward_lunge_hold", "high")
    run = perform(ex, Follower(ex), Setup("high", 2.0, PEOPLE["mid"], fps=6.0), quick(0.25), seed=1003)
    o = outcome(run, ex)
    assert run.summary.passed and o.blind < 0.2, o
    told = {c.key for s in run.states if s.can_see for c in s.cues if c.kind == "visibility"}
    assert any(k.startswith("visibility.step_") for k in told), told


# ----------------------------------------------------------------------------------------------------------- hiding
class _LazyLimb(Follower):
    """A correct visitor except one limb, which stays as in the cycle's start pose (its joints' rotations)."""

    JOINTS = {"head": ("neck", "head", "head_top"), "l_arm": ("l_shoulder", "l_elbow", "l_wrist", "l_hand_tip"),
              "r_arm": ("r_shoulder", "r_elbow", "r_wrist", "r_hand_tip"), "l_leg": ("l_hip", "l_knee", "l_ankle", "l_toe"),
              "r_leg": ("r_hip", "r_knee", "r_ankle", "r_toe")}
    LANDMARKS = {"head": ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "head_top"),
                 "l_arm": ("l_elbow", "l_wrist", "l_hand"), "r_arm": ("r_elbow", "r_wrist", "r_hand"),
                 "l_leg": ("l_knee", "l_ankle", "l_heel", "l_big_toe", "l_small_toe"),
                 "r_leg": ("r_knee", "r_ankle", "r_heel", "r_big_toe", "r_small_toe")}

    def __init__(self, ex, limb: str) -> None:
        super().__init__(ex)
        self.idx = [JOINT_INDEX[j] for j in self.JOINTS[limb]]
        self.s0 = np.asarray(ex.poses[ex.cycle[0].start].pose.quat, dtype=np.float32)

    def quat(self, t, state):
        q = np.array(super().quat(t, state), dtype=np.float32, copy=True)
        q[self.idx] = self.s0[self.idx]
        return q


def _moved_limbs(ex) -> list[str]:
    """Limb groups with landmarks active in some forward move of the cycle."""
    out = set()
    for i, lp in enumerate(ex.cycle):
        if lp.kind != "move" or lp.returning:
            continue
        act = set(Hv.active_landmarks(ex, i))
        out.update(g for g, names in _LazyLimb.LANDMARKS.items() if act & set(names))
    return sorted(out)


#: The finding's flips and gains (fix 1: hands-behind-back opener lazy head 0.71 fail -> 0.99 pass on the totem
#: camera, 0.75 -> 0.97 on the level one; wide fold lazy left arm 0.71 fail -> 0.97 pass; the twist and the cross-body
#: stretch with a lazy head +0.15 / +0.17); with POSEKIOSK_VERIFY_FULL=1 every moved limb of every exercise, on the camera
#: the exercise alternates to (the known-limit-(c) cases below are strict xfails).
_HIDE = (("hands_behind_back_opener", "high", "head"), ("hands_behind_back_opener", "low", "head"),
         ("wide_fold_clasp", "low", "l_arm"), ("wide_squat_shoulder_twist", "high", "head"),
         ("cross_body_shoulder", "high", "head"), ("crossed_leg_fold", "low", "r_leg"))
_LIMIT_C = ("crossed_leg_fold", "high", "l_arm")
HIDE_CASES = ([(i, ("high", "low")[k % 2], g) for k, i in enumerate(LIBRARY_IDS)
               for g in _moved_limbs(compiled(i, ("high", "low")[k % 2]))] if FULL else list(_HIDE))
#: Known limit (c) since the integration's heading-selection fix (docs/ARCHITECTURE.md 9.2, 9.4): with fix 2 the fit
#: drifted to where the lazy limb is predicted hidden, so the lazy visitor in plain view was over-credited and hiding
#: seemed not to pay. Now the visitor in plain view is graded where they stand, and the constraint the hidden limb
#: carries drops out of the compliance when it is hidden:
#: * the crossed-leg fold's far arm on the totem camera: 0.95 -> 0.20 seen, 0.89 -> 0.90 hidden (a pass; see the
#:   strict xfail below);
#: * the wide fold's left arm on the level camera (the clasp relation of the fold -> clasp leg): 0.716 -> 0.553 seen,
#:   0.674 -> 0.684 hidden; neither passes.
_LIMIT_C_CASES = {_LIMIT_C, ("wide_fold_clasp", "low", "l_arm")}


def _hide_param(i: str, c: str, g: str):
    marks = [pytest.mark.xfail(strict=True, reason="known limit (c): a hidden constraint drops out")] \
        if (i, c, g) in _LIMIT_C_CASES else []
    return pytest.param(i, c, g, id=f"{i}-{c}-{g}", marks=marks)


@pytest.mark.parametrize("ex_id,camera,limb", [_hide_param(i, c, g) for i, c, g in HIDE_CASES])
def test_hiding_a_limb_the_view_shows_only_partly_never_pays(ex_id: str, camera: str, limb: str):
    """Round 2, finding 5: elements the view shows only partly (the face through ``ear_mid``, a far-side arm) need not
    be reported for a frame to be a measurement, and were dropped from the grade when missing - hiding the lazy limb
    turned 3 fails into passes. An element missing altogether although the view shows it now counts as not moved:
    hiding scores at most what being seen scores, and never passes where being seen does not."""
    ex = compiled(ex_id, camera, repetitions=1)
    setup = Setup(camera, 2.6, PEOPLE["mid"], fps=10.0)
    params = RunnerParams(hold_time_scale=0.4)
    seen = perform(ex, _LazyLimb(ex, limb), setup, params, seed=3)
    hidden = perform(ex, _LazyLimb(ex, limb), setup, params, seed=3, hide=lambda t, s: _LazyLimb.LANDMARKS[limb])
    assert hidden.summary.score <= seen.summary.score + 0.02, (seen.summary.score, hidden.summary.score)
    assert hidden.summary.passed <= seen.summary.passed


@pytest.mark.xfail(strict=True, reason="known limit (c): a hidden broken constraint below the withhold share pays")
def test_hiding_a_partly_visible_broken_constraint_never_pays():
    """Known limit (c), documented in docs/ARCHITECTURE.md 9.4: the crossed-leg fold on the totem camera is seen from
    +60 deg, and the far arm is a constraint the view shows only partly. A lazy visitor who leaves it in the start pose
    scores 0.20 seen and 0.90 - a pass - with it hidden: a missing constraint drops out of the compliance (what it would
    show is unknown), and the frames withhold only when 20 % of the clearly visible constraint weight is missing.
    (Until the integration's heading-selection fix the lazy arm passed when seen as well, 0.95: the fit drifted to where
    the arm is predicted hidden. The case documented before, the far leg on the level camera, 0.46 seen and 0.83
    hidden, no longer pays: 0.26 and 0.10.)"""
    ex_id, camera, limb = _LIMIT_C
    ex = compiled(ex_id, camera, repetitions=1)
    setup = Setup(camera, 2.6, PEOPLE["mid"], fps=10.0)
    params = RunnerParams(hold_time_scale=0.4)
    seen = perform(ex, _LazyLimb(ex, limb), setup, params, seed=3)
    hidden = perform(ex, _LazyLimb(ex, limb), setup, params, seed=3, hide=lambda t, s: _LazyLimb.LANDMARKS[limb])
    assert not hidden.summary.passed
    assert hidden.summary.score <= seen.summary.score + 0.02, (seen.summary.score, hidden.summary.score)


def test_a_lazy_far_arm_in_plain_view_does_not_pass():
    """The visitor of known limit (c) without hiding anything: the far arm left in the start pose is seen and costs the
    compliance - 0.20, no pass. Before the integration's heading-selection fix (docs/ARCHITECTURE.md 9.2) the fit
    drifted about 9 deg to where that arm is predicted hidden, the broken constraint dropped out, and the lazy visitor
    passed with 0.95."""
    ex_id, camera, limb = _LIMIT_C
    ex = compiled(ex_id, camera, repetitions=1)
    run = perform(ex, _LazyLimb(ex, limb), Setup(camera, 2.6, PEOPLE["mid"], fps=10.0),
                  RunnerParams(hold_time_scale=0.4), seed=3)
    assert not run.summary.passed and run.summary.score < 0.5, run.summary.score


# ------------------------------------------------------------------------------------------------------------ holds
def test_a_single_dip_of_a_short_hold_costs_its_level_not_the_repetition():
    """Round 2, finding 7: the stillness was the median of the in-pose one-second windows, so a 2 s hold (one or two
    windows) judged a single dip as a bounce: the clasp push with one 0.6 s dip of half the range scored 0.662 and did
    not pass (fix 1; 0.937 and passed before). Now a hold that dipped once leaves the windows that saw the dip out of
    the stillness, and needs two windows to judge at all - the dip costs its level and its drained credit. A bounce
    (repeated dips) is still a bounce, and a hold that touched the pose and sagged keeps about the level it sagged to."""
    ex = compiled("clasp_push_forward", "high", repetitions=1)
    setup = Setup("high", 2.6, PEOPLE["mid"], fps=10.0)
    run = perform(ex, Follower(ex, dip=(1.0, 0.6, 0.5)), setup, RunnerParams(), seed=40)
    push = next(lg for lg in closed_legs(run) if lg.kind == "hold" and not lg.returning)
    assert push.stillness == pytest.approx(1.0) and run.summary.passed and run.summary.reps_counted == 1, push
    steady = perform(ex, Follower(ex), setup, RunnerParams(), seed=40)
    assert run.summary.score < steady.summary.score - 0.02  # the dip still costs its level
    side = compiled("standing_side_bend", "high", repetitions=1)
    dipped = perform(side, Follower(side, dip=(1.0, 0.6, 0.5)), setup, RunnerParams(), seed=41)
    assert dipped.summary.passed and dipped.summary.score > HIGH, outcome(dipped, side)
    bounce = perform(side, _HoldGame(side, "bounce", 1.0), setup, RunnerParams(), seed=41)
    assert not bounce.summary.passed and bounce.summary.reps_counted == 0, outcome(bounce, side)
    # Touch the pose, then sag to half the range: about the level of a visitor who only ever held half the range
    # (fix 1 scored the sagged hold 0.02-0.12 against 0.46 for half the range: not monotone).
    lunge = compiled("forward_lunge_hold", "high", repetitions=1)
    sag = perform(lunge, _HoldGame(lunge, "sag", 0.5), setup, RunnerParams(hold_time_scale=0.5), seed=3)
    half = perform(lunge, Follower(lunge, reach=0.5), setup, RunnerParams(hold_time_scale=0.5), seed=3)
    sag_hold = max(lg.score for lg in closed_legs(sag) if lg.kind == "hold")
    half_hold = max(lg.score for lg in closed_legs(half) if lg.kind == "hold")
    assert sag_hold >= 0.75 * half_hold and not sag.summary.passed, (sag_hold, half_hold)


class _ArrivalClock(Follower):
    """A correct visitor that records when its own movement toward each hold's pose ended (its arrival)."""

    def __init__(self, ex) -> None:
        super().__init__(ex)
        self.arrived: dict[tuple[int, int], float] = {}

    def quat(self, t, state):
        q = super().quat(t, state)
        if state is not None and state.kind == "hold":
            self.arrived.setdefault((state.rep, state.leg), self._t0 + self._dur)
        return q


def test_a_short_hold_counts_from_the_end_of_the_movement():
    """Round 2, finding 8: fix 1 carried the hold's credit from the pose entry (70-90 % of the path), so on the clasp
    push the 2 s hold closed 1.1 s and the 1 s hold 0.1 s after the visitor got there. Now the hold counts from the
    end of the visitor's movement (the raw phase's last forward step, credited back once they have settled): wall time
    from the arrival to the hold's end / authored seconds, at 10 fps without drop-outs."""
    ex = compiled("clasp_push_forward", "high", repetitions=1)
    visitor = _ArrivalClock(ex)
    run = perform(ex, visitor, Setup("high", 2.6, PEOPLE["mid"], fps=10.0, dropout=0.0), RunnerParams(), seed=1)
    ratios = {}
    for s in run.states:
        if s.leg_result is not None and s.leg_result.kind == "hold" and EVENT_LEG_COMPLETE in s.events:
            key = (s.leg_result.rep, s.leg_result.index)
            ratios[ex.cycle[key[1]].seconds] = (s.t_s - visitor.arrived[key]) / ex.cycle[key[1]].seconds
    assert ratios[2.0] >= 0.7 and ratios[1.0] >= 0.45 and max(ratios.values()) <= 1.15, ratios


# ---------------------------------------------------------------------------------------------------------- planning
def test_a_visitor_off_the_axis_is_not_told_to_turn_for_a_framing_cliff():
    """Round 2, finding 10: on the totem camera the side lunge's range collapsed from +-61.5 to +-7.5 deg because
    2.0 m visitors' feet leave the picture at +-15 deg - a step to take, not a turn. A 1.70 m visitor 0.6 m beside the
    axis at 2.6 m, facing parallel to it (13 deg off the camera-relative facing), scored 0.978 but was told to turn on
    53 % of the frames. The range is judged on the view now."""
    ex = compiled("side_lunge", "high")
    lo, hi = (math.degrees(x) for x in ex.facing_range)
    assert lo <= -60.0 and hi >= 60.0
    run = perform(ex, Follower(ex), Setup("high", 2.6, PEOPLE["mid"], lateral_m=0.6, fps=6.0), quick(0.25), seed=1009,
                  heading_fn=lambda t: 0.0)
    assert run.summary.passed and np.mean([s.facing_ok for s in run.states if s.visible]) > 0.95
    assert not any(c.key.startswith("facing.") for s in run.states for c in s.cues)


def test_the_forward_lunge_on_the_bar_top_camera_is_planned_three_quarters_with_the_screen_in_view(monkeypatch):
    """Round 2, planning finding 6: on the bar-top camera (portrait, 2.2 m, 25 deg down) the forward lunge was planned
    side-on (+90 deg) with a range to +139 deg (back to the display, no facing cue). The best heading with the screen in
    view is chosen by the objective now (+60 deg), and the range stops at 90 deg. A correct visitor passes there; one
    doing the other side does not."""
    hfov = math.degrees(2.0 * math.atan(540.0 / (960.0 / math.tan(math.radians(37.5)))))
    monkeypatch.setitem(Hv.CAMERAS, "bar_top", CameraModel.from_fov(1080, 1920, hfov_deg=hfov, height_m=2.2,
                                                                     pitch_deg=25.0))
    ex = compile_report(io.load_exercise(Hv.LIBRARY / f"forward_lunge_hold{io.EXERCISE_SUFFIX}"), Hv.CAMERAS["bar_top"])
    ex = replace(ex.compiled, repetitions=1)
    assert math.degrees(ex.facing) == pytest.approx(60.0) and math.degrees(ex.facing_range[1]) <= 90.0 + 1e-6
    good = perform(ex, Follower(ex), Setup("bar_top", 2.6, PEOPLE["mid"], fps=8.0), quick(0.25), seed=21)
    assert good.summary.passed and good.summary.score > HIGH, outcome(good, ex)
    wrong = perform(ex, Follower(ex, mirror=True), Setup("bar_top", 2.6, PEOPLE["mid"], fps=8.0), quick(0.25), seed=21)
    assert not wrong.summary.passed and wrong.summary.score < 0.3, outcome(wrong, ex)
