"""Adversarial verification of "authored exercise -> compile -> runner -> score" for every library exercise.

Each exercise is compiled for two installations (``harness.CAMERAS``: the nominal totem camera 1.9 m high pitched
20 deg, and a level camera 1.2 m high with the dev camera's 90 deg lens) and performed by synthetic visitors of 1.45,
1.70 and 1.90 m stature, some with 15 % longer arms or 15 % shorter legs (whose proportions the runner sometimes
does not know), at 2.0 to 3.2 m, with 3 px landmark noise, burst drop-outs and the image bounds applied.

What every exercise must do (docs/ARCHITECTURE.md 9.3-9.4):

* a correct performance at the recommended facing completes every repetition with a high score - whenever the camera
  frames every part the exercise moves (the framing oracle of ``harness.framing``: geometry only, not the scorer);
  where the plan turns the visitor between the sides (``LegPlan.facing``), each side at its own facing, the visitor
  turning when the runner says so;
* standing still scores ~0 and completes nothing - also when the visitor stands still in the exercise's start pose;
  half range lands clearly in between and never holds the pose (a hold is credited for it at the partial rate only);
  70 % of the range lies between half range and the full score;
* on an alternating exercise the mirror image is not credited to the wrong side - unless the compiler declared that
  one camera cannot tell the sides apart (``sides_distinguishable = False`` with a warning), and then that verdict
  must be true;
* holding the end pose does not count repetitions.

A *reproduced design concern* - the property is what the product promises, the current formulation does not deliver
it - is marked ``xfail(strict=True)`` with a reason that names the concern (see the verification report); it turns
into a failure (XPASS) once the concern is fixed, so the marker must then be removed. Every concern reproduced here so
far is fixed (listed above :func:`setup_for`).

Speed: 6 frames per second, holds scaled to 30 %, short timeouts for visitors who never arrive, and visitors that
cannot complete anything are stopped after the first side.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from posekiosk.scoring.runner import RunnerParams
from tests.verify.harness import (
    LIBRARY_IDS,
    PEOPLE,
    Follower,
    Setup,
    Still,
    Turner,
    closed_legs,
    closed_score,
    compiled,
    first_hold_done,
    first_side_done,
    framing,
    outcome,
    patient,
    perform,
    quick,
    report,
    turns_between_sides,
)

FPS = 6.0
#: Candidate installations per camera; each exercise takes the first one (rotated by its index) that frames it.
_HIGH = (
    Setup("high", 2.6, PEOPLE["small"], fps=FPS),
    Setup("high", 3.2, PEOPLE["tall"], sigma_px=3.0, fps=FPS),
    Setup("high", 2.0, PEOPLE["long_arms"], fps=FPS),
    Setup("high", 3.2, PEOPLE["short_legs"], fps=FPS),
    Setup("high", 2.6, PEOPLE["tall_long_arms"], known_scale=False, fps=FPS),
    Setup("high", 2.6, PEOPLE["small_short_legs"], known_scale=False, fps=FPS),
    Setup("high", 2.6, PEOPLE["mid"], fps=FPS),
)
_LOW = (
    Setup("low", 3.2, PEOPLE["small"], sigma_px=3.0, fps=FPS),
    Setup("low", 2.6, PEOPLE["tall"], fps=FPS),
    Setup("low", 3.2, PEOPLE["long_arms"], known_scale=False, fps=FPS),
    Setup("low", 2.6, PEOPLE["short_legs"], fps=FPS),
    Setup("low", 3.2, PEOPLE["tall_long_arms"], fps=FPS),
    Setup("low", 2.6, PEOPLE["small_short_legs"], known_scale=False, fps=FPS),
    Setup("low", 2.6, PEOPLE["mid"], fps=FPS),
)
ALTERNATING = tuple(i for i in LIBRARY_IDS if any(lp.side == "left" for lp in compiled(i).cycle))
#: Alternating exercises whose sides the compiler says the totem camera tells apart, and those it says it cannot.
TOLD_APART = tuple(i for i in ALTERNATING if compiled(i, "high").sides_distinguishable)
CONFUSED = tuple(i for i in ALTERNATING if not compiled(i, "high").sides_distinguishable)
MULTI_REP = tuple(i for i in LIBRARY_IDS if compiled(i, repetitions=None).repetitions >= 2)

#: Reproduced design concerns (see the module docstring and the verification report), all fixed since:
#: * 'one facing for both sides' - the planner plans with the runtime coverage over a population of visitors and
#:   distances and turns the visitor between the sides where one facing cannot serve both, and the runner follows the
#:   per-leg facings through the turn ([side_lunge-low], [standing_quad_stretch-low],
#:   test_a_plan_that_turns_the_visitor_between_the_sides_is_followed_through_the_turn);
#: * 'sides indistinguishable' - the compiler compares every goal with its mirror image and declares the crossed-leg
#:   fold indistinguishable, and the runner then accepts the mirror image for either side
#:   (test_sides_the_compiler_cannot_tell_apart_are_declared_and_alike);
#: * 'a wrong side keeps move credit through look-alike limbs' - seen side-on, the arms hugging a knee look alike on
#:   both sides while the other leg rises; the move leg's reach (its peak) times form (an average along the way) gave
#:   the wrong side 0.32 of the leg (forward credit 0.17) while its live score never showed more than 0.22. A move leg
#:   is now credited at most the sustained peak of its live score: 0.21 (forward 0.11) [standing_knee_hug].


def setup_for(ex_id: str, camera: str) -> Setup:
    """The first candidate installation, rotated by the exercise's index, that frames every moving part."""
    cands = _HIGH if camera == "high" else _LOW
    k = LIBRARY_IDS.index(ex_id)
    ex = compiled(ex_id, camera)
    for j in range(len(cands)):
        s = cands[(k + j) % len(cands)]
        if framing(ex, s) >= 1.0:
            return s
    raise AssertionError(f"{ex_id}: no candidate installation frames the exercise with the {camera} camera")


#: A correct performance under these adversarial conditions (1.45-1.90 m, 2.0-3.2 m, unknown proportions, two
#: cameras, noise and drop-outs, 6 fps) must count every repetition and score at least this.
HIGH = 0.80


#: Set POSEKIOSK_VERIFY_FULL=1 to run every exercise on both cameras (by default they alternate, so each camera still
#: covers half the library here and the other tests use the other camera for the same exercise). The two level-camera
#: cases of the old 'one facing for both sides' concern always run.
FULL = os.environ.get("POSEKIOSK_VERIFY_FULL", "") not in ("", "0")
CORRECT_CASES = [(i, c) for k, i in enumerate(LIBRARY_IDS) for c in ("high", "low")
                 if FULL or c == ("high", "low")[k % 2] or (i, c) in (("side_lunge", "low"), ("standing_quad_stretch", "low"))]


@pytest.mark.parametrize("ex_id,camera", [pytest.param(i, c, id=f"{i}-{c}") for i, c in CORRECT_CASES])
def test_correct_performance_completes_with_a_high_score(ex_id: str, camera: str):
    ex = compiled(ex_id, camera)
    setup = setup_for(ex_id, camera)
    run = perform(ex, Follower(ex), setup, quick(0.25), seed=101 + LIBRARY_IDS.index(ex_id))
    o = outcome(run, ex)
    assert run.done and o.reps == o.reps_total == 1 and o.score > HIGH, f"{setup.label}: {o}"


PER_SIDE = [(i, c) for i in LIBRARY_IDS for c in ("high", "low") if turns_between_sides(compiled(i, c))]


@pytest.mark.parametrize("ex_id,camera", [pytest.param(i, c, id=f"{i}-{c}") for i, c in PER_SIDE])
def test_a_plan_that_turns_the_visitor_between_the_sides_is_followed_through_the_turn(ex_id: str, camera: str):
    """Where one facing cannot serve both sides, the compiler plans mirror-image facings per side (``LegPlan.facing``)
    and the runner follows them (docs/ARCHITECTURE.md 9.4, turns): at the side change it shows the new facing
    (``facing_target``), says which way and how far to turn (``facing.turn_*``) and holds the leg clock while
    ``turning``, until the visitor stands in the new range. A visitor who turns when told (0.5 s to react, about 90 deg
    per second) completes the whole exercise, both sides, with a high score - each side graded at its own facing."""
    ex = compiled(ex_id, camera)
    first = next(lp for lp in ex.cycle if lp.side in ("left", "right"))
    other = next(lp for lp in ex.cycle if lp.side not in ("none", first.side))
    assert first.facing == pytest.approx(-other.facing, abs=1e-6)  # mirror images
    assert all(lp.facing is not None and lp.facing_range is not None for lp in ex.cycle)
    setup = setup_for(ex_id, camera)
    turner = Turner(ex)
    run = perform(ex, Follower(ex), setup, quick(0.25), seed=151 + LIBRARY_IDS.index(ex_id), turner=turner)
    o = outcome(run, ex)
    assert run.done and o.reps == o.reps_total == 1 and o.score > HIGH, f"{setup.label}: {o}"
    assert min(o.sides.values()) > HIGH, f"{setup.label}: {o}"  # both sides, not one good side carrying the other
    assert all(s.facing_target == pytest.approx(ex.cycle[s.leg].facing) for s in run.states)
    # One turn, at the side change: announced, cued the right way round, the leg clock standing still meanwhile.
    turning = [s for s in run.states if s.turning]
    assert len(turner.turns) == 1 and turning and turning[0].side == other.side
    want = "facing.turn_left" if other.facing > first.facing else "facing.turn_right"
    told = [c for s in turning for c in s.cues if c.kind == "facing"]
    assert told and {c.key for c in told} == {want} and max(c.magnitude_deg for c in told) > 90.0, told
    assert all(s.leg_time_s == pytest.approx(0.0, abs=1e-6) for s in turning)
    assert turning[-1].t_s - turning[0].t_s < RunnerParams().turn_allowance_s - 1.0  # ended by the turn, not the clock


@pytest.mark.parametrize("ex_id", LIBRARY_IDS)
def test_standing_still_scores_zero_and_completes_nothing(ex_id: str):
    k = LIBRARY_IDS.index(ex_id)
    camera = ("high", "low")[k % 2]
    ex = compiled(ex_id, camera)
    setup = setup_for(ex_id, camera)
    run = perform(ex, Still(), setup, patient(), seed=201 + k, stop=first_hold_done)
    assert run.legs_completed == 0, f"{setup.label}: {outcome(run, ex)}"
    assert closed_score(run) < 0.05 and run.summary.reps_counted == 0, f"{setup.label}: {outcome(run, ex)}"


START_POSE_IDS = tuple(i for i in LIBRARY_IDS if compiled(i).cycle[0].start not in ("neutral", "~rest"))


@pytest.mark.parametrize("ex_id", START_POSE_IDS)
def test_standing_still_in_the_start_pose_earns_nothing(ex_id: str):
    """Exercises that start from another pose (hands on hips, squat, hands behind the head ...): a visitor who takes
    the start pose and then stops is not doing the exercise either. Two seeds: noise must not arm a leg (the start
    pose sits half-way along a chained leg such as look up -> look down; a leg arms only when the visitor has been
    seen near its start, on its path, for a moment - not on one noisy frame)."""
    ex = compiled(ex_id, "high")
    still = Still(ex.poses[ex.cycle[0].start].pose.quat)
    setup = Setup("high", 2.6, PEOPLE["mid"], fps=FPS)
    worst = 0.0
    for seed in (31, 33):
        run = perform(ex, still, setup, patient(), seed=seed, stop=first_side_done)
        assert run.legs_completed == 0
        worst = max(worst, closed_score(run))
    assert worst < 0.05, worst


@pytest.mark.parametrize("ex_id", LIBRARY_IDS)
def test_half_and_seventy_percent_of_the_range_land_in_between(ex_id: str):
    """Half range scores clearly between standing still and a full performance, 70 % above half range and below the
    full score; half range never holds the pose (its hold is credited for the share of the range it holds, at the
    partial rate - it may still complete a short hold slowly, but never as being in the pose). Judged on the legs up
    to the first hold (approach and hold of the first goal), where partial range shows."""
    k = LIBRARY_IDS.index(ex_id)
    camera = ("low", "high")[k % 2]
    ex = compiled(ex_id, camera)
    setup = setup_for(ex_id, camera)
    half = perform(ex, Follower(ex, reach=0.5), setup, patient(), seed=301 + k, stop=first_hold_done)
    p70 = perform(ex, Follower(ex, reach=0.7), setup, patient(), seed=401 + k, stop=first_hold_done)
    s_half, s_70 = closed_score(half), closed_score(p70)
    holding = [s for s in half.states if s.kind == "hold"]
    assert holding and not any(s.in_pose or s.hold_rate >= 1.0 for s in holding)
    assert 0.04 < s_half < 0.60, f"{setup.label}: half {s_half:.3f}"
    assert s_half + 0.04 < s_70 < 0.95, f"{setup.label}: half {s_half:.3f} 70 % {s_70:.3f}"


@pytest.mark.parametrize("ex_id", TOLD_APART)
def test_the_mirror_image_is_not_credited_to_the_wrong_side(ex_id: str):
    """The visitor does the right side when asked for the left and vice versa: no forward or hold leg may complete
    and those legs earn (almost) nothing; no repetition counts. (For every exercise whose sides the compiler says the
    camera tells apart.)"""
    ex = compiled(ex_id, "high")
    setup = setup_for(ex_id, "high")
    run = perform(ex, Follower(ex, mirror=True), setup, patient(), seed=501 + LIBRARY_IDS.index(ex_id),
                  stop=first_side_done)
    forward = [lg for lg in closed_legs(run) if not lg.returning]
    assert forward and not any(lg.completed for lg in forward), [(lg.goal, lg.kind, round(lg.score, 2)) for lg in forward]
    assert closed_score(run, returning=False) < 0.15, f"{setup.label}: {outcome(run, ex)}"
    assert run.summary.reps_counted == 0


@pytest.mark.parametrize("ex_id", CONFUSED)
def test_sides_the_compiler_cannot_tell_apart_are_declared_and_alike(ex_id: str):
    """The side check of the compiler (docs/ARCHITECTURE.md 9.1 step 6): an alternating exercise whose left and right
    side one camera cannot tell apart is compiled with ``sides_distinguishable = False`` and a warning for the author -
    and the verdict is true: a visitor doing the other side is credited like a correct one (the crossed-leg fold:
    which leg crosses in front differs by less than two tolerances, the fold itself is the same on both sides)."""
    assert "sides_indistinguishable" in [w.code for w in report(ex_id, "high").warnings]
    ex = compiled(ex_id, "high")
    setup = setup_for(ex_id, "high")
    run = perform(ex, Follower(ex, mirror=True), setup, patient(), seed=501 + LIBRARY_IDS.index(ex_id),
                  stop=first_side_done)
    assert closed_score(run, returning=False) > 0.5, f"{setup.label}: {outcome(run, ex)}"


@pytest.mark.parametrize("ex_id", MULTI_REP)
def test_holding_the_end_pose_counts_no_repetitions(ex_id: str):
    """A visitor who reaches the first goal and then stays there: one traversal at most is credited, no repetition
    counts, and the second repetition earns (almost) nothing. (Single return legs of the second repetition can earn
    a little - see the design concern on arming - but never the repetition.)"""
    ex = compiled(ex_id, "high", repetitions=2)
    setup = setup_for(ex_id, "high")
    first_goal = next(i for i, lp in enumerate(ex.cycle) if lp.kind == "move" and not lp.returning)
    n = len(ex.cycle)
    run = perform(ex, Follower(ex, freeze_after=1), setup, patient(), seed=601 + LIBRARY_IDS.index(ex_id),
                  stop=lambda s: s.done or (s.rep == 1 and s.leg >= min(3, n - 1) and s.leg_result is not None))
    assert run.summary.reps_counted == 0 and len(run.summary.reps) >= 1, outcome(run, ex)
    legs = closed_legs(run)
    completed = [i for i, lg in enumerate(legs) if lg.completed]
    # Only the first move and the hold that continues it on the same path may complete.
    assert all(i <= first_goal + 1 for i in completed), [(i, legs[i].kind, legs[i].goal) for i in completed]
    second = [lg for lg in legs if lg.rep == 1]
    weight = sum(lg.weight for lg in second)
    assert second and sum(lg.weight * lg.score for lg in second) / weight < 0.10, [(lg.goal, round(lg.score, 3)) for lg in second]


def test_the_planned_facing_of_a_symmetric_exercise_turns_toward_the_visitors_left():
    """Regression (viewplan tie-break): the objective is symmetric for the symmetric wide fold seen by the level
    camera; the documented tie-break is "nearest the kiosk, then toward the visitor's left", but float32 rounding of
    the heading grid made the right-hand heading look nearer. (The plan was +-30 deg before the planner weighed the
    coverage gate in; it is +-45 deg now, where every visitor keeps the full gate.)"""
    ex = compiled("wide_fold_clasp", "low")
    view = report("wide_fold_clasp", "low").view
    plus, minus = (int(np.argmin(np.abs(np.cos(view.headings - math.radians(d)) - 1.0))) for d in (45.0, -45.0))
    assert float(view.omega[plus]) == pytest.approx(float(view.omega[minus]), abs=1e-4)
    assert float(view.expected_gate[plus]) == pytest.approx(float(view.expected_gate[minus]), abs=1e-4)
    assert math.degrees(ex.facing) == pytest.approx(45.0, abs=1e-3)
