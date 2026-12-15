"""View planning and the distinguishability checks (docs/ARCHITECTURE.md section 9.1 steps 5-6).

All exercises are compiled for the nominal kiosk camera (1.9 m high, pitched 20 degrees down, 75 degrees wide) with
the nominal visitor 2.5 m away, unless a test says otherwise. Headings: 0 = facing the screen, positive = turned toward
the visitor's own left.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_BASE_LANDMARKS, NUM_SEGMENTS, SEGMENT_INDEX
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.posekit import io
from posekiosk.posekit.compiler import compile_exercise, compile_report, nominal_camera
from posekiosk.posekit.viewplan import (
    LegView,
    ViewParams,
    child_scale,
    gate,
    leg_view,
    nominal_noise_px,
    plan_view,
    screen_preference,
)
from posekiosk.scoring.grade import grade, make_leg
from posekiosk.scoring.matcher import TargetSpec, match_grid
from posekiosk.scoring.synth import synth_observation

from . import ARM_SWING, ARMS_UP, LUNGE, NECK_TILT, NEUTRAL, SIDE_BEND, TRUNK_BEND, doc, reach, steps, variant

HANGUL = re.compile(r"[가-힣]")
LIBRARY = Path(__file__).resolve().parents[2] / "library"
LEVEL = CameraModel.from_fov(1920, 1080, hfov_deg=90.0, height_m=1.2, pitch_deg=0.0)
#: research/library_check/common.CAMERAS: the nominal lens in portrait on top of the bar display, and a low camera.
BAR_TOP = CameraModel.from_fov(1080, 1920, hfov_deg=math.degrees(2.0 * math.atan(540.0 / (960.0 / math.tan(math.radians(37.5))))),
                               height_m=2.2, pitch_deg=25.0)
LOW08 = CameraModel.from_fov(1920, 1080, hfov_deg=90.0, height_m=0.8, pitch_deg=-5.0)


def load_library(ex_id: str):
    return io.load_exercise(LIBRARY / f"{ex_id}.exercise.json")


def library_report(ex_id: str, camera: CameraModel | None = None):
    return compile_report(load_library(ex_id), camera)


def index_of(headings: np.ndarray, deg: float) -> int:
    d = np.arctan2(np.sin(headings - math.radians(deg)), np.cos(headings - math.radians(deg)))
    return int(np.argmin(np.abs(d)))


def codes(report) -> list[str]:
    return [w.code for w in report.warnings]


# ---------------------------------------------------------------------------------------------- recommended facing
@pytest.mark.parametrize("sides", ["none", "alternate"])
def test_a_forward_lunge_is_planned_turned_sideways(sides):
    report = compile_report(variant(LUNGE, sides=sides), None)
    view = report.view
    front = float(view.omega[0])
    assert 45.0 <= abs(math.degrees(view.facing)) <= 135.0, math.degrees(view.facing)
    assert float(view.omega[view.facing_index]) > 2.0 * front
    lo, hi = view.facing_range
    assert not lo <= 0.0 <= hi  # facing the screen is not acceptable for a lunge
    assert "balance" not in codes(report) and "indistinguishable" not in codes(report)


def test_a_side_bend_is_planned_facing_the_screen():
    report = compile_report(SIDE_BEND, None)
    view = report.view
    assert view.facing == 0.0 and view.facing_index == 0 and report.compiled.facing == 0.0
    assert float(view.omega[0]) == pytest.approx(float(view.omega.max()))
    for deg in (90.0, -90.0):  # side-on, the bend runs along the line of sight
        assert float(view.omega[index_of(view.headings, deg)]) < 0.6 * float(view.omega[0])
    # (only the coverage of the tallest visitors: their raised hand leaves the top of the picture, the rest is graded)
    assert [w.code for w in report.warnings] in ([], ["low_coverage"])


def test_symmetric_exercises_have_symmetric_observability():
    for base in (variant(LUNGE, sides="alternate"), SIDE_BEND, ARMS_UP):
        view = compile_report(base, None).view
        np.testing.assert_allclose(view.omega, view.omega[(-np.arange(24)) % 24], atol=2e-3)


def test_the_screen_preference_is_gentle_in_view_and_firm_behind():
    pref = screen_preference(np.radians([0.0, 45.0, 90.0, -90.0, 120.0, 180.0]))
    assert pref[0] == pytest.approx(1.0) and pref[1] > 0.97
    assert pref[2] == pytest.approx(0.92) and pref[3] == pytest.approx(pref[2])
    assert pref[4] < 0.7 and pref[5] == pytest.approx(0.34)
    assert np.all(np.diff(screen_preference(np.radians(np.arange(0.0, 181.0, 15.0)))) < 0.0)


def test_the_acceptable_range_is_where_observability_stays_high():
    for base in (NECK_TILT, ARMS_UP, SIDE_BEND, LUNGE):
        view = compile_report(base, None).view
        lo, hi = view.facing_range
        assert lo < view.facing < hi
        threshold = 0.8 * float(view.omega[view.facing_index])
        for i, psi in enumerate(view.headings):
            offset = math.atan2(math.sin(psi - view.facing), math.cos(psi - view.facing))
            if lo - view.facing <= offset <= hi - view.facing and abs(offset) > math.radians(10.0) + 1e-6:
                assert float(view.omega[i]) >= threshold - 1e-6, (base["id"], math.degrees(offset))


def test_authored_facings_are_kept():
    anywhere = compile_exercise(variant(SIDE_BEND, facing="any"), None)
    assert anywhere.facing == 0.0 and anywhere.facing_range[1] - anywhere.facing_range[0] == pytest.approx(2.0 * math.pi)

    left = compile_report(variant(LUNGE, facing="left"), None)
    assert left.compiled.facing == pytest.approx(math.pi / 2)
    lo, hi = left.compiled.facing_range
    for half in (math.pi / 2 - lo, hi - math.pi / 2):
        assert math.radians(15.0) - 1e-6 <= half <= math.radians(60.0) + 1e-6

    back = compile_report(variant(ARMS_UP, facing="back"), None)
    assert back.compiled.facing == pytest.approx(math.pi)
    poor = next(w for w in back.warnings if w.code == "facing_poor")  # the screen is out of sight from there
    assert HANGUL.search(poor.ko) and "facing the screen" in poor.en


# ------------------------------------------------------------------------------------------------ distinguishability
def test_motion_along_the_line_of_sight_is_flagged():
    # Arms swinging 40 degrees forward, seen from the front: the camera looks along the motion.
    report = compile_report(variant(ARM_SWING, facing="front"), None)
    assert "indistinguishable" in codes(report) and "facing_poor" in codes(report)
    warning = next(w for w in report.warnings if w.code == "indistinguishable")
    assert (warning.start, warning.goal) == ("neutral", "fwd")
    assert "one camera" in warning.en and HANGUL.search(warning.ko)
    leg = report.view.legs[0]
    ratio, element = leg.distinguishability(report.view.facing_index)
    assert ratio < 1.5 and element
    # Seen from the side the same swing is in the image plane and easily told apart.
    for deg in (90.0, -90.0):
        assert leg.distinguishability(index_of(report.view.headings, deg))[0] >= 3.0

    # A side bend seen side-on: along the line of sight again (and partly hidden behind the body).
    side_on = compile_report(variant(TRUNK_BEND, facing="left"), None)
    assert "indistinguishable" in codes(side_on)
    # Planned freely, both exercises turn away from the bad view.
    assert compile_report(TRUNK_BEND, None).view.facing == 0.0
    assert abs(math.degrees(compile_report(ARM_SWING, None).view.facing)) >= 30.0


def test_clearly_visible_movements_are_not_flagged():
    for base in (NECK_TILT, ARMS_UP, SIDE_BEND):
        report = compile_report(base, None)
        assert "indistinguishable" not in codes(report), base["id"]
        view = report.view
        assert all(leg.distinguishability(view.facing_index)[0] >= 3.0 for leg in view.legs if leg.moves)


def test_hands_hidden_behind_the_back_are_reported():
    clasp = doc("clasp_behind", {"neutral": NEUTRAL, "clasp": {"pose": reach((0.0, 0.50, -0.12))}}, steps("clasp"),
                facing="front")
    report = compile_report(clasp, None)
    hidden = next(w for w in report.warnings if w.code == "hidden")
    assert hidden.key == "clasp" and "l_forearm" in hidden.en and "l_wrist-r_wrist" in hidden.en
    assert "indistinguishable" in codes(report)  # nothing that moves can be seen from the front


# ---------------------------------------------------------------------------------------------- leg observability
def test_observable_excursion_matches_what_the_camera_sees():
    c = compile_exercise(variant(ARMS_UP, scoring={"relations": "none"}), None)
    up = leg_view(c.poses["neutral"], c.poses["up"], nominal_camera(), c.vis_headings)
    s = SEGMENT_INDEX["l_upper_arm"]
    assert up.active[s] and not up.active[SEGMENT_INDEX["l_thigh"]]
    # From the front the raise is in the image plane: the excursion is observable up to the shrink by landmark noise.
    assert float(up.observable[0, s]) > 0.8 * float(up.excursion[s]) and float(up.seen[0, s]) > 0.8
    assert float(up.omega[0]) > 0.7  # short segments (forearms, hands) lose a little more to noise

    swing = compile_exercise(variant(ARM_SWING, scoring={"relations": "none"}), None)
    fwd = leg_view(swing.poses["neutral"], swing.poses["fwd"], nominal_camera(), swing.vis_headings)
    assert float(fwd.observable[0, s]) < 0.3 * float(fwd.excursion[s]) and float(fwd.omega[0]) < 0.2
    side = index_of(fwd.headings, -90.0)  # the left side faces the camera
    assert float(fwd.seen[side, s]) > 0.9 and float(fwd.vis[side, s]) > 0.9


def test_predicted_occlusion_lowers_observability():
    c = compile_exercise(ARMS_UP, None)
    neutral, up = c.poses["neutral"], c.poses["up"]
    visible = leg_view(neutral, up, nominal_camera(), c.vis_headings)
    table = up.visibility.copy()
    for name in ("l_elbow", "l_wrist", "l_hand", "r_elbow", "r_wrist", "r_hand"):
        table[:, LANDMARK_INDEX[name]] = 0.0
    hidden = leg_view(neutral, replace(up, visibility=table), nominal_camera(), c.vis_headings)
    # (0.80 before v2, when wrist-to-head placements were inferred for raised arms and seen in full from the front)
    assert float(visible.omega[0]) > 0.75 and float(hidden.omega.max()) < 0.05
    # Nothing that moves can be seen: planning keeps the screen preference and the check finds nothing.
    plan = plan_view([hidden], c.vis_headings, "auto", ViewParams())
    assert plan.facing == 0.0 and hidden.distinguishability(0) == (0.0, "")


# ------------------------------------------------------------------------------------- the runtime coverage definition
def _runtime_grade(c, start: str, goal: str, camera: CameraModel, psi: float, stature: float, distance: float,
                   confidence: str, params: ViewParams):
    """What the runner's grader computes for a noise-free correct performance standing at heading ``psi``: the goal
    sample of a path (baseline, goal) with the compiled visibility tables, graded at ``psi``."""
    scale = BodyScale.default(stature)
    base, tgt = c.poses[start], c.poses[goal]
    lm0, _ = pose_landmarks(base.pose.quat, scale)
    lm1, _ = pose_landmarks(tgt.pose.quat, scale)
    root = np.array([0.0, 0.0, -distance], dtype=np.float32)
    obs = synth_observation(tgt.pose.quat, scale, camera, root, psi,
                            sigma_px=nominal_noise_px(camera, params, stature, distance))
    if confidence == "visibility":  # the pose network reports what is hidden with low confidence
        k = int(np.argmin(np.abs(np.arctan2(np.sin(c.vis_headings - psi), np.cos(c.vis_headings - psi)))))
        v = np.asarray(tgt.visibility[k], dtype=np.float32)
        obs.conf[:NUM_BASE_LANDMARKS] = v[:NUM_BASE_LANDMARKS]
        fill_derived_observation(obs)
        obs.conf[NUM_BASE_LANDMARKS:] = v[NUM_BASE_LANDMARKS:]  # (see the module docstring on derived midpoints)
    spec = TargetSpec(weights=tgt.importance, tol=tgt.dead, falloff=tgt.tau, critical=tgt.critical,
                      relations=list(tgt.relations), visibility=np.stack([base.visibility, tgt.visibility]),
                      vis_headings=c.vis_headings, expected_heading=psi)
    grid = match_grid(np.stack([lm0, lm1]), spec, obs, camera, root, np.array([psi], np.float32), stature,
                      baseline_b=lm0)
    leg = make_leg(lm0, lm1, list(tgt.relations), tgt.importance, stature, tgt.critical)
    return grid, grade(grid, spec, leg, 1, 0)


@pytest.mark.parametrize("confidence", ["one", "visibility"])
@pytest.mark.parametrize("ex_id,camera", [("side_lunge", "level"), ("standing_quad_stretch", "level"),
                                          ("overhead_triceps", "totem"), ("neck_extension_flexion", "totem")])
def test_predicted_coverage_is_the_graders_coverage_of_a_correct_performance(ex_id: str, camera: str, confidence: str):
    """Concern B: the planner multiplied Omega by visibility, the runtime uses visibility only as a weight. Now the
    planner predicts the grader's own coverage (and observable excursion) - for every leg, heading and visitor - and
    agrees with ``match_grid`` + ``grade`` to float32 precision."""
    cam = LEVEL if camera == "level" else nominal_camera()
    params = ViewParams(confidence_follows_visibility=(confidence == "visibility"))
    c = compile_exercise(io.load_exercise(LIBRARY / f"{ex_id}.exercise.json"), cam)
    visitors = params.visitors()
    for start, goal in list(dict.fromkeys((lp.start, lp.goal) for lp in c.cycle))[:2]:
        lv = leg_view(c.poses[start], c.poses[goal], cam, c.vis_headings, params)
        if not lv.moves:
            continue
        for h in range(0, 24, 5):
            psi = float(c.vis_headings[h])
            for k in (0, 1, len(visitors) - 1):  # nominal, the nearest child, the farthest tallest visitor
                distance, stature = visitors[k]
                if stature < params.child_below_m:
                    continue  # (the grader is built for default proportions here)
                grid, g = _runtime_grade(c, start, goal, cam, psi, stature, distance, confidence, params)
                if k == 0:  # (float32 arithmetic in a different order: 1e-3 rad is 0.06 deg)
                    np.testing.assert_allclose(lv.observable[h], grid.seg_exc_eff[1, 0], atol=1e-3)
                assert float(lv.coverage_visitors[k, h]) == pytest.approx(g.coverage, abs=2e-3), (start, goal, h, k)


def test_child_proportions_for_the_smallest_visitor():
    """The robustness population includes a 1.10 m child with child proportions (shorter legs, bigger head)."""
    s = child_scale(1.10)
    lm, _ = pose_landmarks(Pose.rest().quat, s)
    assert float(lm[LANDMARK_INDEX["head_top"], 1]) == pytest.approx(1.10, abs=1e-4)
    hip = float(lm[LANDMARK_INDEX["hip_mid"], 1]) / 1.10
    head = 1.0 - float(lm[LANDMARK_INDEX["neck"], 1]) / 1.10
    assert 0.45 < hip < 0.49 and 0.21 < head < 0.25  # adults: 0.53 and 0.18
    visitors = ViewParams().visitors()
    assert visitors[0] == (2.5, 1.70) and (2.0, 1.10) in visitors and (3.2, 1.95) in visitors and len(visitors) == 13


def _leg(sides: tuple[str, ...], omega: np.ndarray, coverage: np.ndarray, side_score: np.ndarray | None = None,
         start: str = "a", goal: str = "b") -> LegView:
    """A hand-built leg: one active segment whose fidelity and coverage (every visitor alike) are given per heading."""
    h = omega.shape[0]
    zeros_hs = np.zeros((h, NUM_SEGMENTS), dtype=np.float32)
    active = np.zeros(NUM_SEGMENTS, dtype=bool)
    active[0] = True
    cov = np.asarray(coverage, dtype=np.float32)
    empty = np.zeros(0, dtype=np.float32)
    return LegView(
        start=start, goal=goal, headings=np.radians(np.arange(h) * 360.0 / h).astype(np.float32), active=active,
        salience=active.astype(np.float32), importance=np.ones(NUM_SEGMENTS, np.float32),
        dead=np.full(NUM_SEGMENTS, 0.1, np.float32), tau=np.full(NUM_SEGMENTS, 0.2, np.float32),
        excursion=np.ones(NUM_SEGMENTS, np.float32), observable=zeros_hs, seen=zeros_hs, vis=zeros_hs + 1.0,
        rel_labels=(), rel_active=np.zeros(0, bool), rel_salience=empty, rel_importance=empty, rel_radius=empty,
        rel_falloff=empty, rel_excursion=empty, rel_observable=np.zeros((h, 0), np.float32),
        rel_seen=np.zeros((h, 0), np.float32), rel_vis=np.zeros((h, 0), np.float32),
        omega=np.asarray(omega, dtype=np.float32), coverage=cov, coverage_nominal=cov,
        worst_visitor=np.zeros(h, np.intp), coverage_visitors=cov[None], sides=sides,
        side_ratio=None if side_score is None else np.full(h, 5.0, np.float32),
        side_element=() if side_score is None else ("l_thigh",) * h,
        side_score=None if side_score is None else np.asarray(side_score, dtype=np.float32),
    )


def _curve(values: dict[float, float], default: float) -> np.ndarray:
    out = np.full(24, default, dtype=np.float32)
    for deg, v in values.items():
        out[int(round(deg / 15.0)) % 24] = v
    return out


GRID = np.radians(np.arange(24) * 15.0).astype(np.float32)


def test_one_facing_serves_both_sides_when_it_can():
    """Prefer one facing for every leg (no turn for the visitor) whenever it meets the coverage requirement."""
    left = _leg(("left",), _curve({45: 0.8, 60: 0.9}, 0.3), _curve({30: 0.8, 45: 0.9, 60: 0.9, 75: 0.8}, 0.4))
    right = _leg(("right",), _curve({45: 0.6, 60: 0.5}, 0.3), _curve({30: 0.8, 45: 0.8, 60: 0.8, 75: 0.75}, 0.4))
    plan = plan_view([left, right], GRID)
    assert not plan.per_side and math.degrees(plan.facing) == pytest.approx(45.0) and plan.covered


def test_mirror_image_facings_when_no_single_facing_covers_both_sides():
    """Concern B: each side is covered only where it is turned toward the camera, never both at once - the plan turns
    the visitor at the side change, with mirror-image facings and ranges."""
    left = _leg(("left",), _curve({-60: 0.9, -45: 0.85, -75: 0.85}, 0.2), _curve({-75: 0.9, -60: 0.95, -45: 0.9}, 0.3))
    right = _leg(("right",), _curve({60: 0.9, 45: 0.85, 75: 0.85}, 0.2), _curve({75: 0.9, 60: 0.95, 45: 0.9}, 0.3))
    plan = plan_view([left, right], GRID)
    assert plan.per_side and plan.covered and plan.sides_distinguishable
    assert math.degrees(plan.side_facing["left"]) == pytest.approx(-60.0)
    assert math.degrees(plan.side_facing["right"]) == pytest.approx(60.0)
    assert plan.facing == plan.side_facing["left"] and plan.facing_range == plan.side_range["left"]
    lo, hi = plan.side_range["left"]
    assert plan.side_range["right"] == pytest.approx((-hi, -lo))
    assert plan.leg_index(left) == 20 and plan.leg_index(right) == 4


def test_the_acceptable_range_stops_where_the_coverage_falls_away():
    """Concern B: the range was relative and at 2.5 m only; inside it a visitor could be crushed. Now it ends before
    half-way to the first grid heading where a visitor loses (most of) the gate - up to there the runtime grades with
    the visibility table of a heading where every visitor keeps it."""
    leg = _leg(("none",), _curve({45: 0.5, 60: 0.6, 75: 0.6, 90: 0.6}, 0.1), _curve({60: 0.85, 75: 0.85, 90: 0.85}, 0.0))
    plan = plan_view([leg], GRID)
    lo, hi = (math.degrees(x) for x in plan.facing_range)
    # 75 deg: the heading a visitor can stand a little off without falling off the cliff at 45 deg.
    assert round(math.degrees(plan.facing)) == 75 and lo >= 52.5 - 1e-4 and hi <= 97.5 + 1e-4
    assert float(gate(0.0)) == 0.0 and float(gate(0.85)) == 1.0


def test_the_range_ends_half_way_to_the_heading_where_one_visitor_is_lost():
    """One visitor in ten is lost at 15 and 75 deg, the others stay covered from 0 to 90 deg: the objective (the mean
    gate) hardly moves there, but the range ends half-way to those headings - never collapsing to the planned heading
    alone when its neighbours lose a visitor (the runner adds only 5 degrees of slack). (Round 2: the same curves 30
    degrees further round would end at the screen-in-view limit, 90 deg, on the far side - next test.)"""
    omega = _curve({15: 0.6, 30: 0.6, 45: 0.6, 60: 0.6, 75: 0.6}, 0.1)
    most = _curve({deg: 0.85 for deg in (0, 15, 30, 45, 60, 75, 90)}, 0.0)
    one = _curve({30: 0.85, 45: 0.85, 60: 0.85}, 0.0)
    leg = replace(_leg(("none",), omega, np.minimum(most, one)), coverage_visitors=np.stack([one] + [most] * 9))
    plan = plan_view([leg], GRID)
    assert round(math.degrees(plan.facing)) in (30, 45) and plan.covered
    assert tuple(math.degrees(x) for x in plan.facing_range) == pytest.approx((22.5, 67.5), abs=1e-3)


def test_a_planned_facing_with_the_screen_in_view_keeps_it_in_view():
    """Round 2 (planning finding 6): the forward lunge on the bar-top camera was planned side-on (+90 deg) with a
    range reaching +139 deg - a visitor with their back three-quarters to the display got no facing cue. The range of
    a planned facing with the screen in view stops at 90 deg; the same curves as above, 30 degrees further round."""
    omega = _curve({45: 0.6, 60: 0.6, 75: 0.6, 90: 0.6, 105: 0.6}, 0.1)
    most = _curve({deg: 0.85 for deg in (30, 45, 60, 75, 90, 105, 120)}, 0.0)
    one = _curve({60: 0.85, 75: 0.85, 90: 0.85}, 0.0)
    leg = replace(_leg(("none",), omega, np.minimum(most, one)), coverage_visitors=np.stack([one] + [most] * 9))
    plan = plan_view([leg], GRID)
    assert round(math.degrees(plan.facing)) in (60, 75) and plan.covered
    assert tuple(math.degrees(x) for x in plan.facing_range) == pytest.approx((52.5, 90.0), abs=1e-3)
    e13 = library_report("forward_lunge_hold", BAR_TOP).view
    assert math.degrees(e13.facing) == pytest.approx(60.0) and math.degrees(e13.facing_range[1]) <= 90.0 + 1e-6


def test_the_requirement_weighs_every_visitor_rather_than_turning_everybody_for_one():
    """One visitor in ten is not covered from the front and would be from 30 deg, where the fidelity is lower: the
    plan stays at the front (the objective is the expected gate over the visitors) and the author is told - while a
    heading where the visitors lose more than a fifth of the score on average is avoided."""
    omega = _curve({0: 0.8, 15: 0.75, 30: 0.62, 45: 0.6}, 0.3)
    most = np.full(24, 0.85, dtype=np.float32)
    one = _curve({30: 0.85, 45: 0.85}, 0.5)  # a visitor seen well enough only from 30-45 deg (gate 0.39 elsewhere)
    leg = replace(_leg(("none",), omega, np.minimum(most, one)), coverage_visitors=np.stack([one] + [most] * 9))
    plan = plan_view([leg], GRID)
    assert plan.facing == 0.0 and not plan.covered and bool(plan.feasible.any())
    everyone = replace(leg, coverage_visitors=np.stack([one] * 10), coverage=one, coverage_nominal=one)
    plan = plan_view([everyone], GRID)
    assert math.degrees(plan.facing) == pytest.approx(30.0) and plan.covered


def test_near_equal_facings_resolve_toward_the_screen():
    """Objectives within ``tie_share`` (5 %) of the best are equal: the facing nearest the screen wins."""
    leg = _leg(("none",), _curve({0: 0.80, 15: 0.78, 30: 0.83, -15: 0.78, -30: 0.83}, 0.1), np.ones(24))
    assert plan_view([leg], GRID).facing == 0.0
    assert math.degrees(plan_view([leg], GRID, params=ViewParams(tie_share=0.0)).facing) == pytest.approx(30.0)


def test_the_side_check_moves_the_facing_or_declares_the_sides_alike():
    """Concern C: a facing that tells the sides apart is planned when it costs little; otherwise the plan says the
    sides cannot be told apart (``sides_distinguishable = False``)."""
    omega = _curve({0: 0.8, 15: 0.75, 30: 0.72}, 0.3)
    confused_at_front = _curve({0: 0.9, 15: 0.9, -15: 0.9}, 0.2)
    legs = [_leg(("left",), omega, np.ones(24), confused_at_front), _leg(("right",), omega, np.ones(24), confused_at_front)]
    plan = plan_view(legs, GRID)
    assert plan.side_check and plan.sides_distinguishable and plan.facing_for_sides and plan.facing != 0.0
    alike = [_leg(("left",), omega, np.ones(24), np.full(24, 0.9)), _leg(("right",), omega, np.ones(24), np.full(24, 0.9))]
    plan = plan_view(alike, GRID)
    assert plan.facing == 0.0 and not plan.sides_distinguishable and not plan.facing_for_sides


# ------------------------------------------------------------------------------------------------- library cases
def test_the_level_camera_turns_the_side_lunge_between_its_sides():
    """Concern B, the verifier's case: compiled for the level camera the side lunge was planned at +15 deg, where a
    correct right side was crushed. From +60 deg the right side is barely checked (fidelity 0.38) and a visitor doing
    the left lunge instead would score about 0.8, while each side seen turned toward its bent knee is covered and told
    apart: mirror-image facings, with the turn reported to the author."""
    report = library_report("side_lunge", LEVEL)
    plan, c = report.view, report.compiled
    assert plan.per_side and plan.covered and plan.sides_distinguishable and c.sides_distinguishable
    assert {lp.side: round(math.degrees(lp.facing)) for lp in c.cycle} == {"left": 60, "right": -60}
    assert all(lp.facing_range is not None for lp in c.cycle)
    turn = next(w for w in report.warnings if w.code == "per_side_facing")
    assert "turned 60 deg to the left" in turn.en and "turned 60 deg to the right" in turn.en and HANGUL.search(turn.ko)


def test_coverage_warnings_say_what_to_change():
    """Short, specific, actionable: who is not covered and what to change (standing zone or camera, the facing, or
    the movement) - and, where a moving part leaves the picture, the framing check says so with its remedy instead of
    blaming the movement."""
    visitors = next(w for w in library_report("overhead_reach").warnings if w.code == "low_coverage")
    # (round 2: the visitors concerned are named exactly - the children and the 1.70 m visitors 2 m away)
    assert "1.1, 1.7 m tall at 2 m" in visitors.en and "camera position or the standing zone" in visitors.en
    movement = next(w for w in library_report("cross_body_shoulder").warnings if w.code == "low_coverage")
    assert "No direction covers every visitor" in movement.en
    hands = next(w for w in library_report("overhead_reach").warnings if w.code == "out_of_frame")
    assert "forearm" in hands.en and "1.95 m tall" in hands.en and "top" in hands.en and "portrait" in hands.en
    # A return leg is checked as well (round 2): on the level camera the right side's return of the quad stretch sets
    # a child's foot down below the picture at 2.0 m - where the pose would be entered, too much of it is outside.
    feet = next(w for w in library_report("standing_quad_stretch", LEVEL).warnings if w.code == "out_of_frame")
    assert feet.start == "left~m" and feet.goal == "neutral~m"
    assert "1.1 m tall at 2 m" in feet.en and "bottom" in feet.en and "standing zone at least 2.1 m" in feet.en
    for w in (visitors, movement, hands, feet):
        assert HANGUL.search(w.ko) and w.en.isascii() and len(w.en) < 360


def test_the_planners_population_respects_the_image_bounds():
    """A visitor whose moving parts leave the picture is not covered for them (a pose network does not report what is
    outside the image, and the runner does not excuse it): the overhead reach on the nominal totem camera, which looks
    20 degrees down, cannot frame the raised hands of a 1.95 m visitor at any distance of the population - formerly
    the planner claimed 0.75-0.83 coverage for exactly those visitors."""
    report = library_report("overhead_reach")
    view = report.view
    lv = next(leg for leg in view.legs if leg.moves and not leg.returning)
    h = view.leg_index(lv)
    tall = [k for k, (_, s) in enumerate(view.visitors) if s >= 1.9]
    assert tall and all(bool(lv.out_of_frame[k, h]) for k in tall)
    assert all(float(lv.coverage_visitors[k, h]) < 0.5 for k in tall)
    small = [k for k, (_, s) in enumerate(view.visitors) if 1.4 <= s <= 1.5]
    assert all(not bool(lv.out_of_frame[k, h]) for k in small)


def test_the_acceptable_range_keeps_the_sides_told_apart():
    """Inside the acceptable range the runner accepts, a visitor doing the other side must not enter the pose: the
    range never reaches past half-way to a heading where the planner predicts the other side would score above
    ``side_score_max`` (the knee hug on the level camera: planned +60, the wrong side predicted 0.69 at +75 - the old
    range reached +71.7, plus the runner's 5 degrees of slack)."""
    for ex_id in ("standing_knee_hug", "forward_lunge_hold", "knee_lift_march"):
        report = library_report(ex_id, LEVEL)
        view = report.view
        if not view.sides_distinguishable:
            continue
        lo, hi = view.facing_range
        step = 2.0 * math.pi / view.headings.shape[0]
        for lv in view.legs:
            if lv.side_score is None or lv.returning or not lv.moves:
                continue
            for k, psi in enumerate(view.headings):
                d = math.atan2(math.sin(float(psi) - view.facing), math.cos(float(psi) - view.facing))
                inside = lo - view.facing + 0.5 * step - 1e-6 <= d <= hi - view.facing - 0.5 * step + 1e-6
                if inside:
                    assert float(lv.side_score[k]) <= ViewParams().side_score_max + 1e-6, (ex_id, math.degrees(d))


def test_the_screen_stays_in_view_when_a_heading_with_it_in_view_covers_everyone():
    """The forward lunge on a bar-top portrait camera was planned +120 deg (back three-quarters to the screen) for
    about one percent of score, although a side view covers every visitor. A heading with the screen out of view is
    chosen only when none with the screen in view covers every visitor."""
    report = compile_report(load_library("forward_lunge_hold"), BAR_TOP)
    assert math.cos(report.view.facing) >= -1e-6, math.degrees(report.view.facing)


def test_the_neck_tilt_is_not_flagged_indistinguishable_on_any_installation():
    """The 35 degree neck tilt seen from the front shows the camera 2.9 tolerance scales of its 3.1: the camera is not
    what limits it (the warning flipped on a 0.1 margin with the camera's resolution). A movement hardly larger than
    three tolerance scales needs ``distinguish_share`` of its own excursion instead."""
    for cam in (None, LEVEL, BAR_TOP, LOW08):
        report = compile_report(load_library("neck_side_tilt"), cam)
        assert "indistinguishable" not in codes(report), [w.en for w in report.warnings]


def test_the_per_side_warning_says_why_the_sides_are_planned_apart():
    """The side lunge on the level camera is planned per side because one facing cannot tell the sides apart (one
    facing would cover the movement): the warning says that, not that no facing can score both sides."""
    report = library_report("side_lunge", LEVEL)
    assert report.view.per_side and report.view.per_side_reason == "sides"
    w = next(w for w in report.warnings if w.code == "per_side_facing")
    assert "cannot tell the left side from the right side" in w.en and "not scored" in w.en


def test_the_plan_is_json_serialisable_for_the_studio_preview():
    """The engine's preview_exercise serialises the whole ViewPlan (dataclass fields, arrays as lists) for the pose
    studio: every new field must stay plain data."""

    def plain(obj: object) -> object:  # the engine's ``_jsonable``
        if hasattr(obj, "__dataclass_fields__"):
            return {k: plain(getattr(obj, k)) for k in obj.__dataclass_fields__}  # type: ignore[attr-defined]
        if isinstance(obj, dict):
            return {str(k): plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [plain(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            return obj.item()
        return obj

    for report in (library_report("side_lunge", LEVEL), library_report("crossed_leg_fold")):
        text = json.dumps(plain(report.view))
        assert '"per_side"' in text and '"coverage_legs"' in text and '"side_score"' in text
