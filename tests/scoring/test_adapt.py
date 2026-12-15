"""Bounded range adaptation (R3 8.8): proposes a factor only on a real plateau, never outside [0.6, 1], off by default."""
from __future__ import annotations

import math

import pytest

from posekiosk.scoring.adapt import ALPHA_CEIL, ALPHA_FLOOR, AdaptParams, RangeAdapter
from posekiosk.scoring.runner import EVENT_LEG_COMPLETE, EVENT_LEG_TIMEOUT, ExerciseRunner, RunnerParams

from . import helpers as H

KEY = ("neutral", "up")


def feed(adapter: RangeAdapter, phase_of, duration: float, speed_of=lambda t: 0.0, dt: float = 0.1, key=KEY, t0: float = 0.0,
         measured=lambda t: True):
    """Feed ``phase_of(t)`` for ``duration`` seconds; return ``(time, alpha)`` of the first proposal or ``None``."""
    for i in range(int(round(duration / dt)) + 1):
        t = t0 + i * dt
        alpha = adapter.observe(key, phase_of(t), speed_of(t), t, measured=measured(t))
        if alpha is not None:
            return t, alpha
    return None


def ramp_then_hold(level: float, ramp_s: float = 1.0):
    return lambda t: min(t / ramp_s, 1.0) * level


def proposal(adapter: RangeAdapter, phase_of, duration: float, **kwargs) -> tuple[float, float]:
    """Like :func:`feed`, for cases where a proposal is expected."""
    hit = feed(adapter, phase_of, duration, **kwargs)
    assert hit is not None, "expected a range factor to be proposed"
    return hit


# ------------------------------------------------------------------------------------------------------------ the adapter
def test_proposes_only_when_the_visitor_plateaus_short_of_the_goal():
    p = AdaptParams()
    # Reaches 75 % and stays there: a plateau, confirmed once it has lasted plateau_s.
    t, alpha = proposal(RangeAdapter(p), ramp_then_hold(0.75), 6.0)
    assert alpha == pytest.approx(0.75, abs=0.02)
    assert 1.0 + p.plateau_s - 0.11 <= t <= 1.0 + p.plateau_s + 0.5

    # Keeps moving all the way to the goal, slowly: never a plateau.
    assert feed(RangeAdapter(p), lambda t: min(t / 8.0, 1.0), 12.0) is None
    # Reaches the goal (or nearly): nothing to adapt.
    assert feed(RangeAdapter(p), ramp_then_hold(1.0), 6.0) is None
    assert feed(RangeAdapter(p), ramp_then_hold(0.93), 6.0) is None
    # Has not really started: standing near the baseline is not a range limit.
    assert feed(RangeAdapter(p), ramp_then_hold(0.0), 6.0) is None
    assert feed(RangeAdapter(p), ramp_then_hold(0.2), 6.0) is None
    # Stays around 75 % but shakes, or drifts in phase: not a comfortable limit yet.
    assert feed(RangeAdapter(p), ramp_then_hold(0.75), 6.0, speed_of=lambda t: 0.2) is None
    assert feed(RangeAdapter(p), lambda t: 0.75 + 0.08 * math.sin(4.0 * t), 6.0) is None


def test_the_factor_is_bounded_and_never_extends_a_goal():
    assert (ALPHA_FLOOR, ALPHA_CEIL) == (0.6, 1.0)
    for level in (0.31, 0.4, 0.5, 0.59):  # a very short range: the factor stops at the floor
        _, alpha = proposal(RangeAdapter(), ramp_then_hold(level), 6.0)
        assert alpha == pytest.approx(0.6)
    for level in (0.62, 0.7, 0.8, 0.88):
        _, alpha = proposal(RangeAdapter(), ramp_then_hold(level), 6.0)
        assert 0.6 <= alpha <= 1.0 and alpha == pytest.approx(level, abs=0.02)
    for level in (0.9, 1.0, 1.1, 1.4):  # at or past the goal (overshoot): never a factor above 1, in fact none at all
        assert feed(RangeAdapter(), ramp_then_hold(level), 6.0) is None
    # Parameters can narrow the range but not widen it below the hard floor.
    _, alpha = proposal(RangeAdapter(AdaptParams(alpha_min=0.2)), ramp_then_hold(0.35), 6.0)
    assert alpha == pytest.approx(0.6)
    _, alpha = proposal(RangeAdapter(AdaptParams(alpha_min=0.8)), ramp_then_hold(0.7), 6.0)
    assert alpha == pytest.approx(0.8)
    assert feed(RangeAdapter(), lambda t: math.nan, 6.0) is None


def test_one_proposal_per_leg_freeze_and_reset():
    adapter = RangeAdapter()
    assert adapter.alpha(KEY) == 1.0 and adapter.factors() == {}
    _, alpha = proposal(adapter, ramp_then_hold(0.75), 6.0)
    assert adapter.alpha(KEY) == alpha and adapter.factors() == {KEY: alpha}
    assert feed(adapter, ramp_then_hold(0.65), 6.0, t0=10.0) is None  # the factor of a leg is fixed once proposed
    other = ("neutral", "left")
    proposal(adapter, lambda t: 0.7, 6.0, key=other, t0=20.0)
    assert adapter.alpha(other) == pytest.approx(0.7, abs=0.02)

    adapter.freeze()  # the observation phase is over
    assert adapter.frozen and feed(adapter, ramp_then_hold(0.7), 6.0, key=("neutral", "right"), t0=30.0) is None
    assert adapter.alpha(KEY) == alpha  # what was learnt stays in force
    adapter.reset()
    assert not adapter.frozen and adapter.factors() == {} and adapter.alpha(KEY) == 1.0


def test_a_plateau_must_be_observed_without_gaps():
    p = AdaptParams()
    # The visitor is at 75 % all the time, but disappears every second: never 1.5 s of unbroken evidence.
    assert feed(RangeAdapter(p), lambda t: 0.75, 8.0, measured=lambda t: (t % 1.0) < 0.75) is None
    # Switching to another leg and back restarts the window as well.
    adapter = RangeAdapter(p)
    assert feed(adapter, lambda t: 0.75, 1.0) is None
    assert feed(adapter, lambda t: 0.75, 1.0, key=("neutral", "left"), t0=1.1) is None
    t, _ = proposal(adapter, lambda t: 0.75, 3.0, t0=2.2)
    assert t >= 2.2 + p.plateau_s - 0.11


# ----------------------------------------------------------------------------------------------------------- in the runner
def test_adaptation_is_off_by_default():
    assert RunnerParams().adapt_range is False
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, H.Follower(ex, reach=0.75), 30.0)
    result = runner.summary()
    assert result.alphas == {} and all(s.alpha == 1.0 for s in states)
    # 75 % of the way is not the goal: the move times out and the pose is never held; the hold is credited for the
    # share of the range it holds, at the partial rate.
    assert H.count(states, EVENT_LEG_TIMEOUT) == 1 and not any(s.in_pose for s in states if s.kind == "hold")
    hold = result.reps[0].legs[1]
    assert 0.0 < max(s.hold_rate for s in states if s.kind == "hold") < 1.0 and 0.5 < hold.quality < 0.7
    assert result.score == pytest.approx(result.score_abs) and not result.passed


def test_runner_moves_the_goal_to_a_plateau_and_reports_personal_and_absolute_scores():
    ex = H.arm_raise_hold(hold_s=1.5, repetitions=2)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params(adapt_range=True, move_timeout_s=6.0))
    states = H.simulate(runner, H.Follower(ex, reach=0.75), 60.0)
    result = runner.summary()

    assert list(result.alphas) == ["neutral>up"] and result.alphas["neutral>up"] == pytest.approx(0.75, abs=0.03)
    adapted = next(s for s in states if s.alpha < 1.0)
    assert 2.0 < adapted.t_s < 4.5  # one second to get there, a plateau of 1.5 s, then the goal moves
    assert adapted.phase == pytest.approx(1.0, abs=0.05)  # the plateau *is* the personal goal now
    assert result.done and result.reps_counted == 2 and H.count(states, EVENT_LEG_TIMEOUT) == 0
    # The live percentage speaks about the visitor's own range; the absolute one is still measured and lower.
    holding = [s for s in states if s.kind == "hold" and s.in_pose]
    assert min(s.score for s in holding) > 0.95
    assert max(s.score_abs for s in holding) < 0.75 and min(s.score_abs for s in holding) > 0.45
    assert result.score > 0.95 and result.passed
    assert 0.55 < result.score_abs < 0.8 and result.score_abs < result.score - 0.15
    out = [leg for rep in result.reps for leg in rep.legs if not leg.returning]
    assert all(leg.alpha == pytest.approx(result.alphas["neutral>up"]) and leg.score_abs < leg.score - 0.2 for leg in out)
    back = [leg for rep in result.reps for leg in rep.legs if leg.returning]
    # A return is not adapted: from the personal goal it is a full return; against the authored goal it is a return
    # over the share of the authored path that was travelled (the absolute level of the hold it returns from).
    holds = [leg for rep in result.reps for leg in rep.legs if leg.kind == "hold"]
    assert all(leg.completed and leg.score > 0.95 for leg in back)
    for leg, came_from in zip(back, holds):
        share = min(1.0, came_from.quality_abs / RunnerParams().reach_done)
        assert leg.score_abs == pytest.approx(leg.reach_abs * leg.form * leg.tempo * share, abs=1e-6) and share < 0.8
    # The second repetition used the factor from its first frame: learnt once, in the first repetition.
    assert all(s.alpha < 1.0 for s in states if s.rep == 1 and s.leg in (0, 1))


def test_runner_never_extends_a_goal_and_leaves_a_full_range_visitor_alone():
    ex = H.arm_raise_hold(hold_s=1.5, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, RunnerParams(adapt_range=True))
    states = H.simulate(runner, H.Follower(ex, move_s=1.5), 30.0)
    result = runner.summary()
    assert result.alphas == {} and all(s.alpha == 1.0 for s in states)
    assert result.score > 0.95 and result.score_abs == pytest.approx(result.score)

    # Somebody who overshoots the goal and waits there gets no factor either (it could only be above 1).
    runner = ExerciseRunner(H.arm_raise_hold(hold_s=6.0), H.SCALE, H.CAM, RunnerParams(adapt_range=True))
    states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.blend(H.rest(), H.arms(90), 1.12))]), 5.0)
    assert runner.summary().alphas == {} and states[-1].score > 0.95


def test_the_factor_is_bounded_in_the_runner_too():
    ex = H.arm_raise_hold(hold_s=1.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, H.quick_params(adapt_range=True, move_timeout_s=6.0))
    states = H.simulate(runner, H.Follower(ex, reach=0.4), 40.0)  # only 40 % of the way: below the floor of 0.6
    result = runner.summary()
    assert result.alphas["neutral>up"] == pytest.approx(0.6)
    assert max(s.phase for s in states if s.leg == 0) == pytest.approx(0.4 / 0.6, abs=0.06)  # still short of the moved goal
    assert EVENT_LEG_COMPLETE not in [e for s in states if s.leg == 0 for e in s.events]
    # Sandbagging the first repetition cannot buy a pass: the moved goal is never reached, no repetition counts.
    assert result.score < 0.7 and not result.passed and result.reps_counted == 0


def test_going_beyond_the_personal_goal_later_is_never_penalised():
    ex = H.arm_raise_hold(hold_s=8.0, repetitions=1)
    runner = ExerciseRunner(ex, H.SCALE, H.CAM, RunnerParams(adapt_range=True))
    rest, up = H.rest(), H.arms(90)
    script = H.Script([
        (0.0, rest), (1.0, H.blend(rest, up, 0.7)), (4.0, H.blend(rest, up, 0.7)),  # plateau at 70 %: the goal moves
        (5.0, H.blend(rest, up, 0.85)), (6.0, H.blend(rest, up, 0.85)),  # ... then the visitor warms up and goes further
        (7.0, up), (8.0, up),  # ... all the way to the authored goal
        (8.5, H.blend(rest, up, 1.1)),  # ... and a little past it, inside the safe overshoot of the authored goal
    ])
    states = H.simulate(runner, script, 9.5)
    assert runner.summary().alphas["neutral>up"] == pytest.approx(0.7, abs=0.03)
    after = [s for s in states if s.alpha < 1.0 and s.t_s > 3.5]
    assert min(s.score for s in after) > 0.93  # personal score: full marks anywhere from the personal goal onwards
    absolute = {t: min(states, key=lambda s: abs(s.t_s - t)).score_abs for t in (3.9, 5.9, 7.9, 9.4)}
    assert absolute[3.9] < absolute[5.9] < absolute[7.9] and absolute[7.9] > 0.97 and absolute[9.4] > 0.97
    assert states[-1].phase > 1.3  # phase is in personal units: well past the personal goal by now
