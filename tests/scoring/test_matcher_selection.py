"""Heading / phase selection must not be decided by each candidate's own predicted visibility (ARCHITECTURE 9.2).

Regression for the knee-lift march finding of the E4 re-run on scoring-v2-final: 33 % of correct goal trials of the left
leg were withheld because the heading fit drifted 4-13 deg into headings where the leg's only moving part, the far
thigh, is predicted hidden - the predicted-hidden element dropped out of those candidates' weighted means, so they
fitted "better" - and the visibility lookup snapped to the nearest 15 deg grid heading, so the thigh flipped from fully
visible to hidden half-way between two grid headings, at the end of the planner's acceptable range.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from posekiosk.core.skeleton_def import LANDMARK_INDEX, SEGMENT_INDEX
from posekiosk.core.types import BodyScale
from posekiosk.posekit import io
from posekiosk.posekit.compiler import compile_report, nominal_camera
from posekiosk.scoring.matcher import TargetSpec, _lookup_visibility, heading_grid, match_grid
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams
from posekiosk.scoring.synth import synth_observation

LIBRARY = Path(__file__).resolve().parents[2] / "library"
CAMERA = nominal_camera()
ROOT_W = np.array([0.0, 0.0, -2.5], dtype=np.float32)


@pytest.fixture(scope="module")
def knee_lift():
    """The knee-lift march's left lift on the nominal camera: compiled exercise, the runner's leg cache and scale."""
    c = compile_report(io.load_exercise(LIBRARY / f"knee_lift_march{io.EXERCISE_SUFFIX}"), CAMERA).compiled
    plan = next(lp for lp in c.cycle if lp.kind == "move" and not lp.returning and lp.side == "left")
    scale = BodyScale.default(1.70)
    runner = ExerciseRunner(c, scale, CAMERA, RunnerParams(prebuild=False))
    return c, plan, runner._cache(plan), scale


def _goal_obs(c, plan, scale, heading: float, knee_dx: float = 0.0):
    obs = synth_observation(np.asarray(c.poses[plan.goal].pose.quat, dtype=np.float32), scale, CAMERA, ROOT_W,
                            heading=heading, sigma_px=6.0)
    if knee_dx:  # the visitor's thigh a little off the authored direction (a real body, a real lift)
        for name in ("l_knee", "l_ankle", "l_heel", "l_big_toe", "l_small_toe"):
            obs.xy[LANDMARK_INDEX[name], 0] += knee_dx
    return obs


def test_visibility_is_interpolated_between_grid_headings():
    grid = heading_grid(0.0, 180.0, 15.0)
    table = np.zeros((grid.shape[0], 3), dtype=np.float32)
    table[4, 0] = 1.0  # 60 deg
    table[0, 1] = 1.0  # 0 deg (wraps around from 345 deg)
    table[:, 2] = 0.5
    spec = replace(TargetSpec.uniform(), visibility=table, vis_headings=grid)
    h = np.radians(np.array([60.0, 63.75, 67.5, 75.0, 352.5, -7.5, 7.5]), dtype=np.float32)
    v = _lookup_visibility(spec, h, 1)[0]
    np.testing.assert_allclose(v[:, 0], [1.0, 0.75, 0.5, 0.0, 0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(v[:, 1], [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5], atol=1e-5)
    np.testing.assert_allclose(v[:, 2], 0.5, atol=1e-6)
    # The "clearly in view" lookup stays the nearest grid heading and its two neighbours (smallest).
    r = _lookup_visibility(spec, h[:1], 1, robust=True)[0]
    assert r[0, 0] == 0.0


def test_selection_does_not_depend_on_the_candidates_own_visibility(knee_lift):
    """Hiding the moving thigh everywhere except at the planned facing changes what the grade may require at the other
    headings, not which heading or path sample explains the observation."""
    c, plan, cache, scale = knee_lift
    facing = float(cache.facing)
    headings = (facing + np.radians(np.arange(-20.0, 20.1, 2.5))).astype(np.float32)
    obs = _goal_obs(c, plan, scale, facing + math.radians(4.0), knee_dx=6.0)
    grid = match_grid(cache.targets, cache.spec, obs, CAMERA, ROOT_W, headings, scale.stature_m,
                      baseline_b=cache.baseline)
    vis = np.array(cache.spec.visibility, dtype=np.float32, copy=True)  # [T, Hv, L]
    keep = int(np.argmin(np.abs(np.angle(np.exp(1j * (np.asarray(c.vis_headings) - facing))))))
    hide = np.ones(vis.shape[1], dtype=bool)
    hide[keep] = False
    vis[:, hide, LANDMARK_INDEX["l_hip"]] = 0.0
    other = match_grid(cache.targets, replace(cache.spec, visibility=vis), obs, CAMERA, ROOT_W, headings,
                       scale.stature_m, baseline_b=cache.baseline)
    np.testing.assert_allclose(other.objective, grid.objective, atol=1e-5)
    np.testing.assert_allclose(other.fit, grid.fit, atol=1e-5)
    thigh = SEGMENT_INDEX["l_thigh"]
    away = headings <= facing - math.radians(15.0)  # (beyond +7.5 deg the table already hides the far hip)
    assert np.all(other.seg_reliability[cache.i_goal][away, thigh] < 1e-6)  # grading sees the prediction ...
    assert np.all(grid.seg_reliability[cache.i_goal][away, thigh] > 0.0)  # ... which it did not before


@pytest.mark.parametrize("off_deg", [-6.0, -2.0, 2.0, 5.0])
def test_a_correct_knee_lift_in_the_acceptable_range_is_fitted_where_it_stands_and_measured(knee_lift, off_deg):
    """The visitor's thigh 6 px off the authored direction (it never fits exactly): the heading fit stays within a few
    degrees of the truth instead of drifting to where the thigh is predicted hidden, and the frame is measured."""
    c, plan, cache, scale = knee_lift
    lo, hi = c.facing_range
    heading = float(cache.facing) + math.radians(off_deg)
    assert lo <= heading <= hi
    runner = ExerciseRunner(c, scale, CAMERA, RunnerParams(prebuild=False))
    for dx in (-6.0, 6.0):
        runner.reset()
        state = None
        for k in range(3):
            state = runner.update(_goal_obs(c, plan, scale, heading, knee_dx=dx), ROOT_W, k / 12.0)
        err = math.degrees(math.atan2(math.sin(state.heading - heading), math.cos(state.heading - heading)))
        assert abs(err) <= 6.0, (off_deg, dx, err)
        assert state.can_see, (off_deg, dx, err)
