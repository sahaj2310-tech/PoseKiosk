"""The compiler (docs/ARCHITECTURE.md section 9.1): what it produces, and that the runner accepts it as it is.

Compiled exercises are fed to ``posekiosk.scoring.runner.ExerciseRunner`` exactly like the hand-built ones of
``tests/scoring/helpers.py``, with synthetic visitors moving through time (``posekiosk.scoring.synth.synth_observation``).
"""
from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from posekiosk.core.rot import q_from_axis_angle
from posekiosk.core.skeleton_def import (
    LANDMARK_INDEX,
    LANDMARK_MIRROR,
    NUM_JOINTS,
    NUM_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_INDEX,
)
from posekiosk.core.types import Pose
from posekiosk.kinematics.anatomy import mirror_spec, pose_from_spec
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.kinematics.poseops import mirror_pose
from posekiosk.posekit import io, schema
from posekiosk.posekit.compiler import (
    CompileParams,
    balance_offset,
    centre_of_mass,
    compile_exercise,
    compile_report,
    infer_relations,
    nominal_camera,
)
from posekiosk.posekit.schema import ExerciseValidationError
from posekiosk.scoring.runner import EVENT_LEG_COMPLETE, ExerciseRunner

from ..scoring import helpers as H
from . import ARMS_UP, NECK_TILT, NEUTRAL, SIDE_BEND, doc, reach, steps, variant

S = SEGMENT_INDEX
HANGUL = re.compile(r"[가-힣]")
FLIP_X = np.array([-1.0, 1.0, 1.0], dtype=np.float32)


def lm_of(spec: dict) -> np.ndarray:
    return pose_landmarks(pose_from_spec(spec).quat)[0]


def follow(compiled, duration: float = 60.0, **kwargs):
    """A cooperative synthetic visitor performs the exercise; returns (summary, states)."""
    runner = ExerciseRunner(compiled, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Follower(compiled, **kwargs), duration)
    return runner.summary(), states


def stand_still(compiled, duration: float = 12.0):
    """A visitor who never moves from neutral standing; returns (summary, states)."""
    runner = ExerciseRunner(compiled, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(runner, H.Script([(0.0, H.rest())]), duration, fps=8, stop_when_done=False)
    return runner.summary(), states


# ------------------------------------------------------------------------------------------------- the contract
def test_compiled_exercise_has_what_the_runner_expects():
    c = compile_exercise(ARMS_UP, H.CAM)
    assert c.vis_headings.dtype == np.float32 and c.vis_headings.shape == (24,)
    np.testing.assert_allclose(np.degrees(c.vis_headings), np.arange(24) * 15.0, atol=1e-3)
    assert list(c.poses) == ["neutral", "up"]
    for key, pose in c.poses.items():
        assert pose.key == key
        assert pose.pose.quat.shape == (NUM_JOINTS, 4) and pose.pose.quat.dtype == np.float32
        assert pose.landmarks_b.shape == (NUM_LANDMARKS, 3) and pose.landmarks_b.dtype == np.float32
        np.testing.assert_allclose(pose.landmarks_b, pose_landmarks(pose.pose.quat)[0], atol=1e-6)  # unit stature
        for values in (pose.importance, pose.dead, pose.tau):
            assert values.shape == (NUM_SEGMENTS,) and values.dtype == np.float32
        assert pose.critical.shape == (NUM_SEGMENTS,) and pose.critical.dtype == bool
        assert pose.visibility is not None and pose.visibility.shape == (24, NUM_LANDMARKS)
        assert pose.visibility.dtype == np.float32 and 0.0 <= pose.visibility.min() <= pose.visibility.max() <= 1.0
        assert pose.support == (True, True) and all(isinstance(s, bool) for s in pose.support)
        for rel in pose.relations:
            assert 0 <= rel.a < NUM_LANDMARKS and 0 <= rel.b < NUM_LANDMARKS and rel.a != rel.b
            assert rel.offset_b.shape == (3,) and rel.offset_b.dtype == np.float32
            assert rel.radius >= 0.0 and rel.falloff > 0.0 and rel.weight > 0.0
    assert c.poses["neutral"].landmarks_b[LANDMARK_INDEX["head_top"], 1] == pytest.approx(1.0, abs=1e-5)
    assert (c.id, c.category, c.difficulty, c.repetitions) == ("arms_up", "shoulder", 1, 2)
    assert c.name == {"ko": "arms_up 운동", "en": "arms up"}
    assert c.pass_score == pytest.approx(0.7) and c.safe_overshoot == pytest.approx(0.15)
    assert -math.pi < c.facing <= math.pi and c.facing_range[0] < c.facing < c.facing_range[1]
    assert re.fullmatch(r"[0-9a-f]{16}", c.source_hash) and c.source_hash == io.source_hash(ARMS_UP)
    # The findings: small children close to the 1.9 m camera see their raised forearms foreshortened, and the raised
    # hands of taller visitors leave the top of the picture of a camera looking down (the framing check; a camera in
    # portrait frames them).
    assert all((w.startswith("[low_coverage]") and "1.1 m" in w) or (w.startswith("[out_of_frame]") and "portrait" in w)
               for w in c.warnings), c.warnings
    assert any(w.startswith("[out_of_frame]") for w in c.warnings)
    assert c.sides_distinguishable and all(lp.facing is None and lp.facing_range is None for lp in c.cycle)


def test_group_defaults_overrides_and_difficulty_scale():
    d = variant(ARMS_UP, scoring={
        "importance": {"limb": 2, "l_forearm": 0.5}, "dead_deg": {"head": 6}, "tolerance_deg": {"trunk": 20, "l_thigh": 14},
        "critical": ["l_upper_arm"], "difficulty_scale": 1.5,
    })
    d["keyframes"]["up"]["scoring"] = {"importance": {"r_forearm": 3}, "dead_deg": {"r_forearm": 7}, "critical": ["r_upper_arm"]}
    c = compile_exercise(d, H.CAM)
    up, neutral = c.poses["up"], c.poses["neutral"]
    rad = math.radians
    for pose in (up, neutral):
        # Untouched groups keep the defaults of section 9.1 (tolerance scales times difficulty_scale).
        assert pose.importance[S["l_foot"]] == pytest.approx(0.5) and pose.importance[S["r_hand"]] == pytest.approx(0.3)
        assert pose.dead[S["l_foot"]] == pytest.approx(rad(8)) and pose.tau[S["l_foot"]] == pytest.approx(rad(15 * 1.5))
        assert pose.dead[S["trunk"]] == pytest.approx(rad(5)) and pose.tau[S["l_upper_arm"]] == pytest.approx(rad(10 * 1.5))
        # Exercise-level overrides: a segment entry wins over its group's entry; dead-bands are not scaled.
        assert pose.importance[S["l_upper_arm"]] == pytest.approx(2.0) and pose.importance[S["l_forearm"]] == pytest.approx(0.5)
        assert pose.importance[S["trunk"]] == pytest.approx(1.0)
        assert pose.dead[S["ear_line"]] == pytest.approx(rad(6)) and pose.tau[S["ear_line"]] == pytest.approx(rad(15))
        assert pose.tau[S["pelvis_line"]] == pytest.approx(rad(30)) and pose.tau[S["l_thigh"]] == pytest.approx(rad(21))
        assert pose.critical[S["l_upper_arm"]]
    # The keyframe's own block wins over the exercise level, and only for that keyframe.
    assert up.importance[S["r_forearm"]] == pytest.approx(3.0) and neutral.importance[S["r_forearm"]] == pytest.approx(2.0)
    assert up.dead[S["r_forearm"]] == pytest.approx(rad(7)) and neutral.dead[S["r_forearm"]] == pytest.approx(rad(5))
    assert up.critical[S["r_upper_arm"]] and not neutral.critical[S["r_upper_arm"]]
    assert int(up.critical.sum()) == 2


# ------------------------------------------------------------------------------------------------------ mirroring
def test_mirrored_keyframes_are_exact_mirror_images_with_mirrored_scoring():
    d = variant(NECK_TILT, scoring={"relations": [{"a": "l_wrist", "b": "l_hip", "keys": ["left"], "critical": True}]})
    d["keyframes"]["left"]["pose"]["l_shoulder"] = {"abduction": 40, "flexion": 10}
    d["keyframes"]["left"]["scoring"] = {"importance": {"l_upper_arm": 2}}
    report = compile_report(d, H.CAM)
    c = report.compiled
    assert list(c.poses) == ["neutral", "left", "left~m"]  # neutral standing serves both sides
    assert report.mirror_of == {"left~m": "left"}
    left, right = c.poses["left"], c.poses["left~m"]

    # Geometry: the mirror image across the sagittal plane with left and right swapped (section 5).
    np.testing.assert_allclose(right.landmarks_b[list(LANDMARK_MIRROR)] * FLIP_X, left.landmarks_b, atol=1e-5)
    np.testing.assert_allclose(right.pose.quat, mirror_pose(left.pose).quat, atol=1e-6)
    authored = pose_from_spec(mirror_spec(d["keyframes"]["left"]["pose"]))
    np.testing.assert_allclose(np.abs(np.sum(right.pose.quat * authored.quat, axis=1)), 1.0, atol=1e-5)

    # Scoring overrides follow the side they were authored for.
    assert left.importance[S["l_upper_arm"]] == 2 and left.importance[S["r_upper_arm"]] == 1
    assert right.importance[S["r_upper_arm"]] == 2 and right.importance[S["l_upper_arm"]] == 1
    rel_left = next(r for r in left.relations if r.label == "l_wrist-l_hip")
    rel_right = next(r for r in right.relations if r.label == "r_wrist-r_hip")
    assert rel_left.critical and rel_right.critical
    assert (rel_right.a, rel_right.b) == (LANDMARK_INDEX["r_wrist"], LANDMARK_INDEX["r_hip"])
    np.testing.assert_allclose(rel_right.offset_b * FLIP_X, rel_left.offset_b, atol=1e-5)
    assert c.poses["neutral"].relations == []  # the entry was restricted to 'left'

    # Visibility is mirror-symmetric too: the right side seen from -psi is the left side seen from +psi.
    opposite = (-np.arange(24)) % 24
    np.testing.assert_allclose(right.visibility[opposite][:, list(LANDMARK_MIRROR)], left.visibility, atol=2e-3)

    # The cycle: the authored timeline is the left side, the mirrored one the right side.
    assert [(p.kind, p.start, p.goal, p.side, p.seconds, p.weight, p.returning) for p in c.cycle] == [
        ("move", "neutral", "left", "left", 1.5, 1.0, False),
        ("hold", "neutral", "left", "left", 1.0, 1.0, False),
        ("move", "left", "neutral", "left", 1.5, 0.5, True),
        ("move", "neutral", "left~m", "right", 1.5, 1.0, False),
        ("hold", "neutral", "left~m", "right", 1.0, 1.0, False),
        ("move", "left~m", "neutral", "right", 1.5, 0.5, True),
    ]


# ------------------------------------------------------------------------------------------------------ relations
def test_relations_are_inferred_from_contacts_and_placements():
    p = CompileParams()
    assert infer_relations(lm_of({})) == []
    assert infer_relations(lm_of({"l_shoulder": {"abduction": 90}, "r_shoulder": {"abduction": 90}})) == []

    clasp = {r.label: r for r in infer_relations(lm_of(reach((0.0, 0.70, 0.25))))}  # hands meet in front of the chest
    hands = clasp["l_wrist-r_wrist"]
    assert hands.radius == p.contact_radius and hands.falloff == p.contact_tolerance
    assert float(np.linalg.norm(hands.offset_b)) < p.contact_frac
    assert 0.6 < hands.weight <= 1.0  # the wrists are a shoulder width apart at rest

    crossed = {r.label: r for r in infer_relations(lm_of({"l_hip": {"abduction": -20, "flexion": 5}, "r_hip": {"abduction": -20}}))}
    ankles = crossed["l_ankle-r_ankle"]  # crossed legs: the ankles changed sides
    assert ankles.radius == p.placement_radius and ankles.falloff == p.placement_tolerance
    assert ankles.offset_b[0] < -0.15  # the left ankle is now on the right


def test_author_entries_change_remove_and_add_relations():
    keyframes = {"neutral": NEUTRAL, "clasp": {"pose": reach((0.0, 0.70, 0.25))}}
    d = doc("clasp_front", keyframes, steps("clasp"), scoring={"difficulty_scale": 2.0, "relations": [
        {"a": "r_wrist", "b": "l_wrist", "critical": True, "tolerance": 0.04},  # the inferred contact, either order
        {"a": "l_ankle", "b": "r_ankle", "keys": ["clasp"], "label": "feet"},  # a new one, for 'clasp' only
    ]})
    c = compile_exercise(d, H.CAM)
    rels = {r.label: r for r in c.poses["clasp"].relations}
    assert rels["l_wrist-r_wrist"].critical and rels["l_wrist-r_wrist"].falloff == pytest.approx(0.04 * 2.0)
    # The clasp fixes the two arms relative to each other: placements between them would be redundant.
    assert set(rels) == {"l_wrist-r_wrist", "feet"}
    feet = rels["feet"]
    lm = c.poses["clasp"].landmarks_b
    np.testing.assert_allclose(feet.offset_b, lm[LANDMARK_INDEX["l_ankle"]] - lm[LANDMARK_INDEX["r_ankle"]], atol=1e-6)
    assert feet.radius == CompileParams().placement_radius and feet.falloff == pytest.approx(0.08 * 2.0)
    # A relation an author names is intended: full importance unless the entry says otherwise (concern L6).
    assert feet.weight == pytest.approx(1.0) and rels["l_wrist-r_wrist"].weight == pytest.approx(1.0)
    # Entries without 'keys' only change what was inferred: nothing is added to neutral standing.
    assert c.poses["neutral"].relations == []
    # An entry removes an inferred relation.
    removed = compile_exercise(variant(d, scoring={"relations": [{"a": "l_wrist", "b": "r_wrist", "remove": True}]}),
                               H.CAM)
    assert removed.poses["clasp"].relations == []
    # A keyframe's own entry adds to that keyframe.
    own = variant(d)
    own["keyframes"]["neutral"]["scoring"] = {"relations": [{"a": "l_wrist", "b": "r_wrist", "label": "hands"}]}
    hands = compile_exercise(own, H.CAM).poses["neutral"].relations
    # (exercise-level entries are applied first, keyframe entries after them, so the keyframe has the last word)
    assert [r.label for r in hands] == ["hands"] and not hands[0].critical
    assert hands[0].radius == CompileParams().placement_radius  # the wrists are far apart in neutral standing

    none = compile_exercise(variant(d, scoring={"relations": "none"}), H.CAM)
    assert all(pose.relations == [] for pose in none.poses.values())


def _rels(spec: dict, **kwargs) -> set[str]:
    pose = pose_from_spec(spec)
    return {r.label for r in infer_relations(pose_landmarks(pose.quat)[0], quat=pose.quat, **kwargs)}


def test_inference_keeps_contacts_and_two_limb_placements_but_not_incidental_ones():
    """Concern L6: inference used to add every pair whose offset changed - a hanging hand near the hip when the trunk
    bends, a raised wrist passing the ear - and those were scored and cued as if asked for. Now: contacts always;
    placements only between two limbs the pose moves with their own joints; one relation per pair of limbs."""
    # A deep trunk bend with passively hanging arms: the hanging hands' offsets change, but no limb moves on its own.
    for bend in ({"pelvis": {"lateral": 30}, "spine": {"lateral": 20}, "chest": {"lateral": 15}},
                 {"pelvis": {"flexion": 40}, "spine": {"flexion": 40}, "chest": {"flexion": 20}}):
        assert infer_relations(lm_of(bend))  # the pre-v2 inference (no joint rotations) proposes placements ...
        assert _rels(bend) == set()  # ... the v2 inference does not
    # Raised arms: their own joints move, but a wrist relative to the head is fixed by the scored arm segments.
    assert _rels({"l_shoulder": {"abduction": 170}, "r_shoulder": {"abduction": 170}}) == set()
    # Crossed legs: two moved limbs placed relative to each other - intended.
    assert _rels({"l_hip": {"abduction": -20, "flexion": 5}, "r_hip": {"abduction": -20, "flexion": -5}}) == {
        "l_ankle-r_ankle"}
    # Clasped hands in front: the contact, and no placement between the clasped arms.
    assert _rels(reach((0.0, 0.70, 0.25))) == {"l_wrist-r_wrist"}
    # A hand swung across in front of the body: no placement relative to the trunk.
    assert not _rels({"l_shoulder": {"abduction": -30, "flexion": 20}})


def test_a_limb_without_importance_gets_no_placement():
    """The free hand of a supported stretch (importance 0) is not part of the exercise: no relation is inferred for it,
    while the other hand's contact stays."""
    spec = {"l_hip": {"flexion": -5}, "l_knee": {"flexion": 140}, "l_ankle": {"dorsiflexion": -20},
            "l_shoulder": {"flexion": -38, "abduction": -7, "rotation": 10}, "l_elbow": {"flexion": 15},
            "r_shoulder": {"flexion": -28, "abduction": -22, "rotation": 7}}  # the deck's quad stretch, left side
    imp = np.ones(NUM_SEGMENTS, dtype=np.float32)
    assert "r_wrist-l_ankle" in _rels(spec, importance=imp)
    for name in ("r_upper_arm", "r_forearm", "r_hand"):
        imp[S[name]] = 0.0
    found = _rels(spec, importance=imp)
    assert "r_wrist-l_ankle" not in found and "l_wrist-l_ankle" in found


def test_with_inference_the_library_keyframes_get_their_intended_relations():
    """The library files list their intended relations explicitly (and keep them). With inference switched on
    instead, the keyframes whose relations are contacts get exactly those."""
    library = Path(__file__).resolve().parents[2] / "library"
    expected = {
        ("clasp_push_forward", "pull"): {"l_wrist-r_wrist"}, ("clasp_push_forward", "push"): {"l_wrist-r_wrist"},
        ("cross_body_shoulder", "left"): {"r_wrist-l_elbow"}, ("overhead_triceps", "left"): {"r_wrist-l_elbow"},
        ("hands_behind_back_opener", "open"): {"l_wrist-r_wrist"}, ("wide_fold_clasp", "fold"): {"l_wrist-r_wrist"},
        ("standing_knee_hug", "left"): {"l_wrist-l_knee", "r_wrist-l_knee"},
        ("standing_quad_stretch", "left"): {"l_wrist-l_ankle"}, ("overhead_reach", "up"): {"l_wrist-r_wrist"},
    }
    for (ex_id, key), labels in expected.items():
        ex = io.load_exercise(library / f"{ex_id}.exercise.json")
        explicit = {f"{r.a}-{r.b}" for r in ex.keyframes[key].scoring.relations}  # type: ignore[union-attr]
        assert explicit == labels  # the file's own list
        d = schema.exercise_to_dict(ex)
        d["scoring"]["relations"] = "auto"
        for kf in d["keyframes"].values():
            kf.get("scoring", {}).pop("relations", None)
        assert {r.label for r in compile_exercise(d, H.CAM).poses[key].relations} == labels, (ex_id, key)


# ------------------------------------------------------------------------------------------------------- timeline
def test_timeline_becomes_the_cycle_the_runner_walks():
    arms = {"t": {"pose": {"l_shoulder": {"abduction": 90}, "r_shoulder": {"abduction": 90}}},
            "high": {"pose": {"l_shoulder": {"abduction": 160}, "r_shoulder": {"abduction": 160}}}}

    def cycle(c):
        return [(p.kind, p.start, p.goal, p.seconds, p.weight, p.returning, p.side) for p in c.cycle]

    # A leading hold is measured from where the cycle ends; a path may run through several key poses.
    three = compile_exercise(doc("three", {"neutral": NEUTRAL, **arms}, [
        {"hold": "t", "seconds": 1}, {"move": ["t", "high"], "seconds": 1.5}, {"move": ["high", "neutral"], "seconds": 2}]), H.CAM)
    assert cycle(three) == [("hold", "neutral", "t", 1.0, 1.0, False, "none"), ("move", "t", "high", 1.5, 1.0, False, "none"),
                            ("move", "high", "neutral", 2.0, 0.5, True, "none")]

    # A lone hold without a neutral keyframe is measured from generated neutral standing.
    lone = compile_exercise(doc("lone", {"t": arms["t"]}, [{"hold": "t", "seconds": 3}]), H.CAM)
    assert cycle(lone) == [("hold", "~rest", "t", 3.0, 1.0, False, "none")]
    np.testing.assert_allclose(lone.poses["~rest"].pose.quat, Pose.rest().quat)

    # Up then down, with an author override on one step: returns to neutral are weighted 0.5.
    updown = compile_exercise(doc("updown", {"neutral": NEUTRAL, "up": {"pose": {"neck": {"flexion": -30}}},
                                             "down": {"pose": {"neck": {"flexion": 30}}}}, [
        {"move": ["neutral", "up"], "seconds": 2}, {"move": ["up", "neutral"], "seconds": 2},
        {"move": ["neutral", "down"], "seconds": 2}, {"move": ["down", "neutral"], "seconds": 2, "return": False, "weight": 0.8}]),
        H.CAM)
    assert [(p.goal, p.weight, p.returning) for p in updown.cycle] == [
        ("up", 1.0, False), ("neutral", 0.5, True), ("down", 1.0, False), ("neutral", 0.8, False)]

    # All repetitions of the left side, then all of the right side: one cycle of the runner.
    ltr = compile_exercise(variant(NECK_TILT, sides="left_then_right", repetitions=2), H.CAM)
    assert ltr.repetitions == 1 and len(ltr.cycle) == 12
    assert [p.side for p in ltr.cycle] == ["left"] * 6 + ["right"] * 6
    assert [p.goal for p in ltr.cycle[:3]] * 2 == [p.goal for p in ltr.cycle[:6]]
    assert {p.goal for p in ltr.cycle[6:]} == {"left~m", "neutral"}


# ---------------------------------------------------------------------------------------------- through the runner
def test_neck_tilt_compiles_and_runs():
    report = compile_report(NECK_TILT, H.CAM)
    c = report.compiled
    assert report.warnings == [] and c.facing == 0.0 and c.facing_range[0] < 0.0 < c.facing_range[1]

    summary, states = follow(c)
    assert summary.done and summary.alternating and summary.reps_counted == 1
    assert summary.score > 0.95 and summary.passed and abs(summary.asymmetry) < 0.05
    assert H.count(states, EVENT_LEG_COMPLETE) == 6

    summary, states = stand_still(c)
    assert max(s.score for s in states) < 0.02 and H.count(states, EVENT_LEG_COMPLETE) == 0
    assert summary.score < 0.01 and not summary.passed


def test_arms_up_hold_compiles_and_runs():
    report = compile_report(ARMS_UP, H.CAM)
    c = report.compiled
    # small children and the raised hands of taller visitors, see above
    assert sorted(w.code for w in report.warnings) == ["low_coverage", "out_of_frame"] and c.facing == 0.0
    # The raised hands' place relative to the head is fixed by the scored arm segments: no relation is inferred for
    # it (it used to be, as an incidental placement - concern L6).
    assert c.poses["up"].relations == []

    summary, states = follow(c)
    assert summary.done and summary.reps_counted == 2 and summary.score > 0.95
    hold = summary.reps[0].legs[1]
    assert hold.kind == "hold" and hold.completed and hold.hold_completion == 1.0
    assert H.count(states, EVENT_LEG_COMPLETE) == 6

    summary, states = stand_still(c)
    assert max(s.score for s in states) < 0.02 and summary.reps_counted == 0 and summary.score < 0.01


def test_alternating_side_bend_compiles_and_runs():
    report = compile_report(SIDE_BEND, H.CAM)
    c = report.compiled
    # (the hand raised over the head leaves the top of a camera looking down for 1.95 m visitors; three quarters of
    # what the bend measures stay in the picture, so they are graded on that - with less of the movement checked: the
    # coverage warning, not the framing check)
    assert [w.code for w in report.warnings] == ["low_coverage"] and c.facing == 0.0
    assert "1.95 m tall" in report.warnings[0].en
    assert [p.side for p in c.cycle] == ["left"] * 3 + ["right"] * 3

    summary, _ = follow(c)
    assert summary.done and summary.reps_counted == 1 and summary.score > 0.95
    assert summary.side_scores["left"] > 0.95 and summary.side_scores["right"] > 0.95

    one_side = ExerciseRunner(c, H.SCALE, H.CAM, H.quick_params())
    H.simulate(one_side, H.Follower(c, sides=("none", "left")), 60.0, fps=8)
    half = one_side.summary()
    assert half.done and half.side_scores["left"] > 0.9 and half.side_scores["right"] < 0.05 and half.score < 0.1

    summary, states = stand_still(c)
    assert max(s.score for s in states) < 0.02 and summary.score < 0.01


@pytest.mark.parametrize("base", [NECK_TILT, ARMS_UP, SIDE_BEND], ids=lambda d: d["id"])
def test_compiled_exercises_survive_keypoint_noise_and_a_turned_visitor(base):
    c = compile_exercise(base, H.CAM)
    runner = ExerciseRunner(c, H.SCALE, H.CAM)
    H.simulate(runner, H.Follower(c), 60.0, noise_px=3.0, seed=11, heading=math.radians(8.0))
    summary = runner.summary()
    assert summary.done and summary.reps_counted == summary.reps_total and summary.score > 0.93, summary.score

    still = ExerciseRunner(c, H.SCALE, H.CAM, H.quick_params())
    states = H.simulate(still, H.Script([(0.0, H.rest())]), 10.0, fps=8, noise_px=3.0, seed=12, stop_when_done=False)
    scores = [s.score for s in states]
    assert max(scores) < 0.3 and float(np.mean(scores)) < 0.05 and H.count(states, EVENT_LEG_COMPLETE) == 0


# -------------------------------------------------------------------------------------------------------- warnings
def test_compile_time_warnings():
    knee_sideways = q_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(25.0)).tolist()
    keyframes = {
        "neutral": NEUTRAL,
        "odd": {"pose": {"l_hip": {"flexion": 40}, "l_knee": {"q": knee_sideways}}},  # a knee cannot bend sideways
        "lean": {"pose": {"pelvis": {"flexion": 25}}},  # the whole body tilts forward like a falling plank
        "same": {"pose": {"neck": {"lateral": 0}}},  # identical to neutral
    }
    timeline = [{"move": ["neutral", k], "seconds": 2} if i % 2 == 0 else {"move": [k, "neutral"], "seconds": 2}
                for k in ("odd", "lean", "same") for i in range(2)]
    report = compile_report(doc("odd_poses", keyframes, timeline), H.CAM)
    found = {(w.code, w.key or w.goal) for w in report.warnings}
    assert ("joint_limit", "odd") in found and ("balance", "lean") in found and ("no_motion", "same") in found
    assert ("balance", "odd") not in found  # standing on one straight leg is a weight shift away from balance
    limit = next(w for w in report.warnings if w.code == "joint_limit")
    assert "l_knee residual_z +25 deg" in limit.en and "l_knee residual_z +25°" in limit.ko
    for w in report.warnings:
        assert HANGUL.search(w.ko) and w.en.isascii() and str(w) == f"[{w.code}] {w.ko} / {w.en}"
    assert report.compiled.warnings == [str(w) for w in report.warnings]


def test_balance_of_a_pose():
    rest = lm_of({})
    com = centre_of_mass(rest)
    assert 0.5 < com[1] < 0.6 and abs(com[0]) < 1e-6 and abs(com[2]) < 0.02
    assert balance_offset(rest, (True, True)) == 0.0
    lean = pose_landmarks(pose_from_spec({"pelvis": {"flexion": 25}}).quat)
    assert balance_offset(lean[0], tuple(bool(s) for s in lean[1])) > 0.1
    one_leg = pose_landmarks(pose_from_spec({"r_hip": {"flexion": 90}, "r_knee": {"flexion": 90}}).quat)
    assert tuple(bool(s) for s in one_leg[1]) == (True, False)
    assert 0.02 < balance_offset(one_leg[0], (True, False)) < CompileParams().balance_margin


# ---------------------------------------------------------------------------------------------------- integration
def test_compile_accepts_documents_and_refuses_invalid_ones():
    from_doc = compile_exercise(NECK_TILT)  # no camera: the nominal kiosk camera
    from_ex = compile_exercise(io.exercise_from_dict(NECK_TILT), nominal_camera())
    assert from_doc.source_hash == from_ex.source_hash and from_doc.facing == from_ex.facing
    np.testing.assert_allclose(from_doc.poses["left"].visibility, from_ex.poses["left"].visibility)
    bad = variant(NECK_TILT)
    bad["timeline"][0]["move"][1] = "lefft"
    with pytest.raises(ExerciseValidationError):
        compile_exercise(bad)
    built = io.exercise_from_dict(NECK_TILT)  # an exercise edited in code (the studio) is checked as well
    built.keyframes["left"].pose["l_elbw"] = {"flexion": 30.0}
    with pytest.raises(ExerciseValidationError) as info:
        compile_exercise(built)
    assert [i.code for i in info.value.errors] == ["unknown_joint"]


def test_the_engine_library_compiles_saved_files(tmp_path):
    from posekiosk.engine.library import Library

    io.save_exercise(NECK_TILT, directory=tmp_path)
    library = Library([tmp_path])
    assert library.reload() == ["neck_tilt"]
    compiled = library.compiled("neck_tilt", H.CAM)
    assert compiled is not None and library.entries["neck_tilt"].error == ""
    assert compiled.source_hash == io.source_hash(NECK_TILT) and len(compiled.cycle) == 6
    assert library.compiled("neck_tilt", H.CAM) is compiled  # cached per camera


def test_a_compiled_hold_with_predicted_occlusion_still_scores():
    """Visibility tables travel to the matcher: a pose hidden from a heading is not punished there."""
    c = compile_exercise(ARMS_UP, H.CAM)
    hidden = c.poses["up"].visibility.copy()
    for name in ("l_elbow", "l_wrist", "l_hand"):
        hidden[:, LANDMARK_INDEX[name]] = 0.0
    c.poses["up"] = replace(c.poses["up"], visibility=hidden)
    runner = ExerciseRunner(c, H.SCALE, H.CAM)
    states = H.simulate(runner, H.Script([(0.0, H.rest()), (1.0, H.arms(0, 170))]), 3.0)  # only the right arm goes up
    held = [s for s in states if s.kind == "hold"]
    assert held and max(s.score for s in held) > 0.9 and any(s.in_pose for s in held)
