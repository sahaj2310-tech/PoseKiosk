"""The Pose Studio document model (pure Python, no Qt): edits, undo / redo with gesture merging, dirty state, key-pose
and timeline operations, scoring overrides, and the round trip through ``posekiosk.posekit`` for the whole library."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.app.studio import presets
from posekiosk.app.studio.document import (
    DEFAULT_MOVE_S,
    HOLD_RANGE,
    MOVE_RANGE,
    Beat,
    StudioDocument,
    beats_from_timeline,
    cycle_seconds,
    exercise_from_state,
    slugify,
    spec_for_file,
    state_from_exercise,
    template_state,
    timeline_from_beats,
    total_seconds,
    unique_name,
)
from posekiosk.core.skeleton_def import JOINT_INDEX, NUM_JOINTS
from posekiosk.core.types import Pose
from posekiosk.kinematics.anatomy import pose_from_spec, to_quat
from posekiosk.kinematics.limits import limit_violations
from posekiosk.posekit import io as pio
from posekiosk.posekit.io import exercise_from_dict
from posekiosk.posekit.schema import exercise_to_dict, resolve_poses

LIBRARY = sorted(p.name[: -len(pio.EXERCISE_SUFFIX)] for p in pio.builtin_library_dir().glob(f"*{pio.EXERCISE_SUFFIX}"))


def _geodesic_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(np.asarray(a, np.float64) * np.asarray(b, np.float64), axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0)))


def _arm_up(pose: Pose | None = None, deg: float = 120.0) -> Pose:
    p = (pose or Pose.rest()).copy()
    p.quat[JOINT_INDEX["l_shoulder"]] = to_quat("l_shoulder", abduction=deg)
    return p


# ============================================================================================================ templates
@pytest.mark.parametrize("template,sides,reps", [("hold", "none", 1), ("sides", "alternate", 1), ("repeat", "none", 5)])
def test_templates_start_from_standing_and_compile(template: str, sides: str, reps: int) -> None:
    doc = StudioDocument.new(template, presets.preset_pose("arms_up"))
    s = doc.state
    assert s.sides == sides and s.repetitions == reps
    assert [b.key for b in s.beats] == ["start", "pose", "start"]
    assert np.allclose(s.key_pose("start").quat, Pose.rest().quat)
    assert not np.allclose(s.key_pose("pose").quat, Pose.rest().quat)
    assert doc.selected_beat == 1 and doc.selected_key == "pose"
    assert not doc.dirty and not doc.history.can_undo
    ex = doc.to_exercise(draft=True)  # a draft has placeholder names and is a valid exercise
    assert exercise_from_dict(exercise_to_dict(ex)).id == ex.id
    assert ex.name["ko"] and ex.name["en"]


def test_new_exercise_ids_are_valid_and_slugs_are_safe() -> None:
    s = template_state("hold")
    assert s.meta.id.startswith("custom_")
    assert slugify("Standing side bend!") == "standing_side_bend"
    assert slugify("123 go") == "custom_123_go"
    assert slugify("한국어만") == "custom"
    assert unique_name("a", {"a", "a_2"}) == "a_3"


# ============================================================================================================== history
def test_edit_undo_redo_restores_states_and_selection() -> None:
    doc = StudioDocument.new("hold")
    before = doc.pose().quat.copy()
    doc.select_handle("l_wrist")
    assert doc.set_pose(_arm_up(), "drag")
    after = doc.pose().quat.copy()
    assert doc.dirty and doc.history.can_undo and doc.history.undo_label == "drag"
    doc.select_handle("")
    assert doc.undo()
    assert np.allclose(doc.pose().quat, before) and doc.selected_handle == "l_wrist"
    assert not doc.dirty  # undone back to the clean state
    assert doc.redo()
    assert np.allclose(doc.pose().quat, after)
    assert not doc.redo() and doc.undo() and not doc.undo()


def test_a_drag_is_one_undo_step_until_sealed() -> None:
    doc = StudioDocument.new("hold")
    rest = doc.pose().quat.copy()
    for deg in range(10, 130, 10):  # one gesture: many solves with the same merge key
        doc.set_pose(_arm_up(deg=float(deg)), "drag", merge="drag:1")
    assert len(doc.history) == 1
    doc.seal()
    doc.set_pose(_arm_up(deg=150.0), "drag", merge="drag:1")  # sealed: a new step even with the same key
    assert len(doc.history) == 2
    doc.undo()
    assert math.isclose(_geodesic_deg(doc.pose().quat[JOINT_INDEX["l_shoulder"]],
                                      to_quat("l_shoulder", abduction=120.0)), 0.0, abs_tol=0.05)
    doc.undo()
    assert np.allclose(doc.pose().quat, rest)


def test_no_op_edits_do_not_create_history() -> None:
    doc = StudioDocument.new("hold")
    assert not doc.set_pose(doc.pose(), "noop")
    assert not doc.set_repetitions(doc.state.repetitions)
    assert len(doc.history) == 0 and not doc.dirty


def test_dirty_follows_the_saved_point() -> None:
    doc = StudioDocument.new("hold")
    doc.set_pose(_arm_up(), "a")
    doc.mark_saved("my_ex", "x.exercise.json")
    assert not doc.dirty and doc.origin.saved
    doc.set_repetitions(3)
    assert doc.dirty
    doc.undo()
    assert not doc.dirty
    doc.undo()  # before the save point: dirty again
    assert doc.dirty
    doc.redo()
    assert not doc.dirty


def test_redo_branch_is_dropped_by_a_new_edit() -> None:
    doc = StudioDocument.new("hold")
    doc.set_repetitions(2)
    doc.set_repetitions(3)  # same gesture (a stepper held down): merged with the step before
    assert len(doc.history) == 1
    doc.undo()
    assert doc.state.repetitions == 1
    doc.redo()
    doc.set_repetitions(2)
    doc.seal()  # the stepper was released
    doc.set_repetitions(3)
    doc.seal()
    doc.undo()
    doc.set_sides("alternate")
    assert not doc.history.can_redo
    assert doc.state.repetitions == 2 and doc.state.sides == "alternate"


# ============================================================================================================ key poses
def test_add_beat_duplicates_the_selected_pose_as_the_next_key() -> None:
    doc = StudioDocument.new("hold", presets.preset_pose("t_pose"))
    i = doc.add_beat(after=1)
    assert i == 2 and doc.selected_beat == 2
    s = doc.state
    assert [b.key for b in s.beats] == ["start", "pose", "pose2", "start"]
    assert np.allclose(s.key_pose("pose2").quat, s.key_pose("pose").quat)
    assert s.beats[2].move_s == DEFAULT_MOVE_S and s.beats[2].hold_s == 0.0
    doc.set_pose(_arm_up(), "drag")  # edits the new key only
    assert not np.allclose(doc.state.key_pose("pose").quat, doc.state.key_pose("pose2").quat)
    doc.undo()
    doc.undo()
    assert [b.key for b in doc.state.beats] == ["start", "pose", "start"]


def test_add_beat_from_a_given_pose_and_return_beat() -> None:
    doc = StudioDocument.new("hold")
    doc.delete_beat(2)  # start -> pose
    assert [b.key for b in doc.state.beats] == ["start", "pose"]
    doc.add_beat(after=1, pose=presets.preset_pose("squat"))
    assert np.allclose(doc.state.key_pose(doc.state.beats[2].key).quat, presets.preset_pose("squat").quat)
    j = doc.add_return_beat()
    assert doc.state.beats[j].key == "start" and j == 3
    assert doc.add_return_beat() == 3  # already ends at the start pose


def test_delete_beat_drops_unused_keys_and_merges_repeats() -> None:
    doc = StudioDocument.new("hold")
    doc.add_beat(after=1)  # start, pose, pose2, start
    assert doc.delete_beat(1)
    assert [b.key for b in doc.state.beats] == ["start", "pose2", "start"]
    assert not doc.state.has_key("pose")
    # Deleting the middle beat of start -> pose2 -> start would put start twice in a row: the two visits merge.
    doc.set_hold_seconds(0, 2.0)
    doc.set_hold_seconds(2, 3.0)
    assert doc.delete_beat(1)
    assert [b.key for b in doc.state.beats] == ["start"]
    assert doc.state.beats[0].hold_s == 5.0
    assert not doc.delete_beat(0)  # the last beat stays


def test_move_beat_swaps_poses_but_keeps_timing_positions() -> None:
    doc = StudioDocument.new("hold")
    doc.add_beat(after=1, pose=presets.preset_pose("squat"))  # start, pose, pose2, start
    doc.set_move_seconds(1, 3.0)
    doc.set_move_seconds(2, 1.5)
    j = doc.move_beat(2, -1)
    s = doc.state
    assert j == 1 and [b.key for b in s.beats] == ["start", "pose2", "pose", "start"]
    assert s.beats[1].move_s == 3.0 and s.beats[2].move_s == 1.5
    doc.undo()
    doc.delete_beat(2)  # start, pose, start
    assert doc.move_beat(1, 1) == 1  # would put "start" twice in a row: refused
    assert [b.key for b in doc.state.beats] == ["start", "pose", "start"]


def test_timing_values_are_clamped() -> None:
    doc = StudioDocument.new("hold")
    doc.set_move_seconds(1, 0.01)
    assert doc.state.beats[1].move_s == MOVE_RANGE[0]
    doc.set_move_seconds(1, 1e6)
    assert doc.state.beats[1].move_s == MOVE_RANGE[1]
    doc.set_hold_seconds(1, -5)
    assert doc.state.beats[1].hold_s == 0.0
    doc.set_hold_seconds(1, float("nan"))
    assert doc.state.beats[1].hold_s == HOLD_RANGE[0]
    doc.set_repetitions(1000)
    assert doc.state.repetitions == 50
    with pytest.raises(ValueError):
        doc.set_sides("both")


def test_durations() -> None:
    s = template_state("sides")  # hold 0, move 2.5 + hold 5, move 2
    assert cycle_seconds(s) == pytest.approx(9.5)
    assert total_seconds(s) == pytest.approx(19.0)


# ============================================================================================================= scoring
def test_scoring_overrides_set_and_clear() -> None:
    doc = StudioDocument.new("hold")
    doc.set_override("importance", "l_forearm", 2.5)
    doc.set_override("tolerance_deg", "trunk", 400.0)
    assert doc.override("importance", "l_forearm") == 2.5
    assert doc.override("tolerance_deg", "trunk") == 90.0  # clamped to the file range
    doc.set_override("importance", "l_forearm", None)
    assert doc.state.scoring.importance is None  # back to "auto"
    with pytest.raises(ValueError):
        doc.set_override("importance", "l_finger", 1.0)
    doc.set_pass_score(0.85)
    doc.set_safe_overshoot(0.3)
    ex = exercise_from_dict(doc.to_dict(draft=True))
    assert ex.scoring.pass_score == 0.85 and ex.scoring.safe_overshoot == 0.3
    assert ex.scoring.tolerance_deg == {"trunk": 90.0}


def test_relations_toggle_and_critical_round_trip() -> None:
    doc = StudioDocument.new("hold")
    assert doc.set_relation("l_hand", "l_hip", enabled=False)
    assert doc.relation_entry("l_hip", "l_hand").remove
    assert doc.set_relation("l_hand", "l_hip", enabled=True)
    assert doc.state.scoring.relations == "auto"  # an entry that says nothing is dropped
    doc.set_relation("l_hand", "r_hand", critical=True, label="clasp")
    ex = exercise_from_dict(doc.to_dict(draft=True))
    rel = ex.scoring.relations[0]
    assert (rel.a, rel.b, rel.critical, rel.label) == ("l_hand", "r_hand", True, "clasp")


def test_relations_authored_on_key_poses_are_edited_there() -> None:
    from posekiosk.app.studio import library
    from posekiosk.posekit.compiler import compile_exercise

    doc = library.open_document("standing_side_bend")  # contacts on the key poses, inference off
    assert doc.state.scoring.relations == "none"
    keyed = doc.keyed_relations("", "", "hand_on_hip")
    assert len(keyed) == 3 and doc.relation_state("", "", "hand_on_hip") == (True, False, True)
    assert doc.set_relation("l_wrist", "l_hip", enabled=False, label="hand_on_hip")
    assert doc.relation_state("l_wrist", "l_hip", "hand_on_hip")[0] is False
    assert doc.set_relation("l_wrist", "l_hip", critical=True, label="hand_on_hip")
    ex = exercise_from_dict(doc.to_dict())
    rels = [r for kf in ex.keyframes.values() for r in (kf.scoring.relations if kf.scoring else None) or []]
    assert rels and all(r.weight == 0 and r.critical for r in rels)
    compile_exercise(exercise_to_dict(ex))  # a switched-off contact (weight 0) still compiles
    assert doc.set_relation("l_wrist", "l_hip", enabled=True, label="hand_on_hip")
    assert doc.relation_state("l_wrist", "l_hip", "hand_on_hip")[:2] == (True, True)
    doc.undo()
    doc.undo()
    doc.undo()
    assert not doc.dirty


def test_meta_and_cues() -> None:
    doc = StudioDocument.new("hold")
    doc.set_text("name", "ko", "팔 들기")
    doc.set_text("name", "en", "Arm raise")
    doc.set_meta(category="shoulder", difficulty=9, facing="front")
    doc.set_cue("start", "ko", "팔을 천천히 올려요")
    doc.set_cue("start", "en", "Raise the arm slowly")
    doc.set_cue("hold", "ko", "  ")  # blank: no entry
    with pytest.raises(ValueError):
        doc.set_meta(category="dance")
    ex = exercise_from_dict(doc.to_dict())
    assert ex.name == {"ko": "팔 들기", "en": "Arm raise"} and ex.category == "shoulder"
    assert ex.difficulty == 5 and ex.facing == "front"
    assert ex.cues == {"start": {"ko": "팔을 천천히 올려요", "en": "Raise the arm slowly"}}


# ====================================================================================================== file round trip
@pytest.mark.parametrize("exercise_id", LIBRARY)
def test_every_library_exercise_round_trips_through_the_editor(exercise_id: str) -> None:
    ex = pio.load_exercise(pio.exercise_path(pio.builtin_library_dir(), exercise_id))
    state, notes = state_from_exercise(ex)
    assert "discontinuous" not in notes, notes
    back = exercise_from_state(state)
    again = exercise_from_dict(exercise_to_dict(back))  # validates
    assert again.id == ex.id and again.sides == ex.sides and again.repetitions == ex.repetitions
    assert [(e.kind, e.keys, e.seconds) for e in again.timeline] == [(e.kind, e.keys, e.seconds) for e in ex.timeline]
    want = resolve_poses(ex)
    got = resolve_poses(again)
    for key, pose in want.items():
        assert float(_geodesic_deg(got[key].quat, pose.quat).max()) < 0.3, key
    # Editing nothing and saving again changes nothing: the second pass is exact.
    assert exercise_to_dict(exercise_from_state(state_from_exercise(again)[0])) == exercise_to_dict(again)


def test_timeline_beats_round_trip_and_simplifications() -> None:
    ex = pio.load_exercise(pio.exercise_path(pio.builtin_library_dir(), "standing_side_bend"))
    beats, notes = beats_from_timeline(ex.timeline)
    assert not notes
    back = timeline_from_beats(beats)
    assert [(e.kind, e.keys, e.seconds) for e in back] == [(e.kind, e.keys, e.seconds) for e in ex.timeline]
    # A hold with no move into it and consecutive holds of one key are merged; a jump becomes a move.
    from posekiosk.posekit.schema import TimelineEntry as E

    beats, notes = beats_from_timeline([E("hold", ("a",), 2.0), E("hold", ("a",), 3.0), E("move", ("b", "c"), 1.0)])
    assert [b.key for b in beats] == ["a", "b", "c"] and beats[0].hold_s == 5.0
    assert notes == ["discontinuous", "merged_holds"]
    assert timeline_from_beats([Beat("a")])[0].kind == "hold"  # a single pose is held


def test_spec_for_file_reproduces_poses_inside_the_limits() -> None:
    rng = np.random.default_rng(7)
    from posekiosk.kinematics.limits import clamp_pose

    for _ in range(40):
        q = rng.normal(size=(NUM_JOINTS, 4)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        q[:, 1:] *= 0.35  # moderate rotations
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        pose = clamp_pose(Pose(q))
        spec = spec_for_file(pose)
        back = pose_from_spec(spec)
        err = _geodesic_deg(back.quat, pose.quat)
        err[[JOINT_INDEX[n] for n in ("head_top", "l_hand_tip", "r_hand_tip", "l_toe", "r_toe")]] = 0.0
        assert float(err.max()) < 0.3


def test_captured_spec_is_applied_and_undoable() -> None:
    doc = StudioDocument.new("hold")
    spec = {"l_shoulder": {"abduction": 95.0}, "r_shoulder": {"flexion": 80.0}, "l_elbow": {"flexion": 40.0}}
    assert doc.set_pose(pose_from_spec(spec), "capture")
    assert not limit_violations(doc.pose())
    got = doc.pose().quat
    assert float(_geodesic_deg(got[JOINT_INDEX["l_shoulder"]], to_quat("l_shoulder", abduction=95.0))) < 0.01
    doc.undo()
    assert np.allclose(doc.pose().quat, Pose.rest().quat)


def test_duplicate_is_a_fresh_unsaved_document() -> None:
    doc = StudioDocument.new("sides", presets.preset_pose("side_bend"))
    doc.set_text("name", "en", "Bend")
    doc.set_text("name", "ko", "굽히기")
    dup = doc.duplicate_as("bend_copy", {"ko": " (복사본)", "en": " (copy)"})
    assert dup.state.meta.id == "bend_copy" and dup.state.meta.name["en"] == "Bend (copy)"
    assert not dup.history.can_undo and not dup.origin.saved
    assert np.allclose(dup.state.key_pose("pose").quat, doc.state.key_pose("pose").quat)
