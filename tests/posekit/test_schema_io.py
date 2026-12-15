"""The exercise file format: canonical round trips, strict bilingual validation, content hash, discovery, history."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

from posekiosk.core.paths import Paths, set_paths
from posekiosk.core.skeleton_def import JOINT_INDEX
from posekiosk.kinematics.anatomy import pose_from_spec
from posekiosk.posekit import io, schema
from posekiosk.posekit.schema import ExerciseValidationError

HANGUL = re.compile(r"[가-힣]")
EX_ID = "neck_side_tilt"


def example() -> dict:
    """The example of docs/ARCHITECTURE.md section 8, plus every optional construct of the format."""
    return {
        "schema": "posekiosk.exercise/1",
        "id": EX_ID,
        "name": {"ko": "목 옆으로 기울이기", "en": "Neck side tilt"},
        "category": "neck",
        "difficulty": 1,
        "about": {"ko": "목 옆 근육을 늘립니다.", "en": "Stretches the side of the neck."},
        "facing": "auto",
        "keyframes": {
            "neutral": {"pose": {"neck": {"lateral": 0}}},
            "left": {
                "pose": {"neck": {"lateral": 25}, "head": {"lateral": 15}},
                "label": {"ko": "왼쪽", "en": "Left"},
                "scoring": {"importance": {"ear_line": 2}, "critical": ["neck"]},
            },
            "deep": {"pose": {"l_shoulder": {"abduction": 20}, "r_wrist": {"q": [1, 0, 0, 0]}}, "inherit": "left"},
        },
        "timeline": [
            {"move": ["neutral", "left"], "seconds": 2},
            {"hold": "left", "seconds": 5},
            {"move": ["left", "deep"], "seconds": 1.5},
            {"move": ["deep", "neutral"], "seconds": 2, "return": True, "weight": 0.25},
        ],
        "sides": "alternate",
        "repetitions": 2,
        "scoring": {
            "importance": {"head": 1.5, "l_hand": 0},
            "dead_deg": "auto",
            "tolerance_deg": {"neck": 12},
            "relations": [
                {"a": "l_wrist", "b": "l_hip", "radius": 0.07, "tolerance": 0.08, "critical": False, "keys": ["deep"]},
                {"a": "r_wrist", "b": "r_hip", "remove": True},
            ],
            "critical": [],
            "safe_overshoot": 0.15,
            "difficulty_scale": 1.0,
            "pass": 0.7,
        },
        "cues": {"shoulders_level": {"ko": "어깨는 내리고 수평으로", "en": "Keep both shoulders down and level"}},
        "_comment": "authored by hand",
    }


def errors(doc: dict) -> list[schema.ValidationIssue]:
    return [i for i in schema.parse_exercise(doc)[1] if i.severity == "error"]


# ------------------------------------------------------------------------------------------------- canonical text
def test_round_trip_is_exact_and_the_text_is_canonical():
    ex = io.exercise_from_dict(example())
    text = io.dumps_exercise(ex)
    again = io.loads_exercise(text)
    assert again == ex
    assert io.dumps_exercise(again) == text
    doc = json.loads(text)
    assert doc == schema.exercise_to_dict(ex)
    assert list(doc) == list(schema.FIELD_ORDER) + ["_comment"]

    # Diff-friendly: one joint, one timeline step, one relation, one cue per line; numbers as a person writes them.
    lines = [line.strip() for line in text.splitlines()]
    assert '"neck": {"lateral": 25},' in lines and '"head": {"lateral": 15}' in lines
    assert '{"move": ["neutral", "left"], "seconds": 2},' in lines
    assert '{"move": ["deep", "neutral"], "seconds": 2, "return": true, "weight": 0.25}' in lines
    assert '{"r_wrist": {"q": [1, 0, 0, 0]}}' not in lines and '"r_wrist": {"q": [1, 0, 0, 0]}' in lines
    assert '"name": {"ko": "목 옆으로 기울이기", "en": "Neck side tilt"},' in lines
    assert '{"a": "r_wrist", "b": "r_hip", "remove": true}' in lines
    assert "25.0" not in text and "\\u" not in text and "\r" not in text and text.endswith("}\n")
    assert all((len(raw) - len(raw.lstrip(" "))) % 2 == 0 for raw in text.splitlines())


def test_canonical_form_ignores_key_order_whitespace_and_number_spelling():
    clean = io.dumps_exercise(io.exercise_from_dict(example()))
    messy = example()
    messy["keyframes"]["left"]["pose"] = {"head": {"lateral": 15.000000000001}, "neck": {"lateral": 25.0}}
    messy["keyframes"]["deep"]["pose"] = {"r_wrist": {"q": [1.0, 0.0, -0.0, 0.0]}, "l_shoulder": {"abduction": 20.0}}
    messy["timeline"][0]["seconds"] = 2.0
    messy["scoring"]["importance"] = {"l_hand": -0.0, "head": 1.5}
    reordered = {key: messy[key] for key in reversed(list(messy))}
    text = json.dumps(reordered, indent=7, ensure_ascii=True)
    ex = io.loads_exercise(text)
    assert io.dumps_exercise(ex) == clean
    assert io.source_hash(ex) == io.source_hash(example())


@pytest.mark.parametrize(
    "value, text",
    [(25.0, "25"), (-0.0, "0"), (0.1 + 0.2, "0.3"), (1e-12, "0"), (-1e-12, "0"), (12.345678912, "12.34567891"),
     (-3.5, "-3.5"), (7, "7"), (1e7, "10000000"), (np.float64(0.25), "0.25"), (np.int64(3), "3")],
)
def test_numbers_are_written_canonically(value, text):
    assert schema.format_number(value) == text
    assert schema.canonical_number(value) == float(text)


def test_source_hash_identifies_the_content():
    ex = io.exercise_from_dict(example())
    digest = io.source_hash(ex)
    assert re.fullmatch(r"[0-9a-f]{16}", digest)
    assert digest == hashlib.sha256(io.dumps_exercise(ex).encode("utf-8")).hexdigest()[:16]
    assert io.source_hash(example()) == digest  # a document is validated and canonicalised first
    changed = example()
    changed["keyframes"]["left"]["pose"]["neck"]["lateral"] = 26
    assert io.source_hash(changed) != digest


# ------------------------------------------------------------------------------------------------------ validation
def test_every_error_is_reported_at_once_in_both_languages():
    doc = example()
    doc["keyframes"]["left"]["pose"]["l_elbw"] = {"flexion": 30}
    doc["keyframes"]["left"]["pose"]["neck"] = {"lateral": 80}
    doc["keyframes"]["deep"]["pose"]["l_knee"] = {"abduction": 10}
    doc["keyframes"]["deep"]["pose"]["head_top"] = {"flexion": 5}
    doc["timeline"].append({"hold": "lefft", "seconds": 3})
    doc["repetition"] = 3
    del doc["name"]["en"]
    exercise, issues = schema.parse_exercise(doc)
    assert exercise is None
    found = {i.code: i for i in issues if i.severity == "error"}
    assert set(found) >= {"unknown_joint", "angle_range", "unknown_angle", "end_joint", "unknown_keyframe",
                          "unknown_field", "language"}

    joint = found["unknown_joint"]
    assert joint.path == "keyframes.left.pose.l_elbw" and "'l_elbow'" in joint.en and "'l_elbow'" in joint.ko
    limit = found["angle_range"]
    assert limit.path == "keyframes.left.pose.neck.lateral"
    assert "80" in limit.en and "-30" in limit.en and "30" in limit.en and "80°" in limit.ko
    assert found["unknown_angle"].path == "keyframes.deep.pose.l_knee.abduction" and "flexion" in found["unknown_angle"].en
    assert found["end_joint"].path == "keyframes.deep.pose.head_top"
    key = found["unknown_keyframe"]
    assert key.path == "timeline[4].hold" and "'lefft'" in key.en and "'left'" in key.en
    assert found["unknown_field"].path == "repetition" and "'repetitions'" in found["unknown_field"].en
    assert found["language"].path == "name.en"
    for issue in issues:
        assert HANGUL.search(issue.ko), issue
        assert issue.en.isascii() and issue.en, issue
        assert str(issue).startswith(issue.path)

    with pytest.raises(ExerciseValidationError) as info:
        io.exercise_from_dict(doc)
    first = str(info.value).splitlines()[0]
    assert "error(s)" in first and HANGUL.search(first)
    assert len(info.value.errors) == len([i for i in issues if i.severity == "error"])
    assert isinstance(info.value, ValueError)


CASES = [
    ("schema", "schema", lambda d: d.update(schema="posekiosk.exercise/2")),
    ("id", "id", lambda d: d.update(id="Neck Tilt")),
    ("choice", "category", lambda d: d.update(category="arms")),
    ("range", "difficulty", lambda d: d.update(difficulty=7)),
    ("integer", "difficulty", lambda d: d.update(difficulty=2.5)),
    ("choice", "facing", lambda d: d.update(facing="sideways")),
    ("choice", "sides", lambda d: d.update(sides="both")),
    ("range", "repetitions", lambda d: d.update(repetitions=0)),
    ("type", "name", lambda d: d.update(name="Neck")),
    ("missing", "timeline", lambda d: d.pop("timeline")),
    ("empty", "timeline", lambda d: d.update(timeline=[])),
    ("empty", "keyframes", lambda d: d.update(keyframes={})),
    ("key_name", "keyframes.left~m", lambda d: d["keyframes"].update({"left~m": {"pose": {}}})),
    ("unknown_field", "keyframes.left.poses", lambda d: d["keyframes"]["left"].update(poses={})),
    ("unknown_keyframe", "keyframes.deep.inherit", lambda d: d["keyframes"]["deep"].update(inherit="lft")),
    ("inherit_cycle", "keyframes.left.inherit", lambda d: d["keyframes"]["left"].update(inherit="deep")),
    ("quaternion", "keyframes.deep.pose.r_wrist.q", lambda d: d["keyframes"]["deep"]["pose"].update(r_wrist={"q": [1, 0, 0]})),
    ("quaternion", "keyframes.deep.pose.r_wrist.q", lambda d: d["keyframes"]["deep"]["pose"].update(r_wrist={"q": [0, 0, 0, 0]})),
    ("q_mixed", "keyframes.deep.pose.r_wrist",
     lambda d: d["keyframes"]["deep"]["pose"].update(r_wrist={"q": [1, 0, 0, 0], "flexion": 10})),
    ("type", "keyframes.deep.pose.l_shoulder.abduction",
     lambda d: d["keyframes"]["deep"]["pose"].update(l_shoulder={"abduction": "20"})),
    ("timeline_entry", "timeline[4]", lambda d: d["timeline"].append({"move": ["left", "deep"], "hold": "left", "seconds": 1})),
    ("move_keys", "timeline[4].move", lambda d: d["timeline"].append({"move": ["left"], "seconds": 1})),
    ("move_same", "timeline[4].move", lambda d: d["timeline"].append({"move": ["left", "left"], "seconds": 1})),
    ("return_hold", "timeline[1].return", lambda d: d["timeline"][1].update({"return": True})),
    ("missing", "timeline[1].seconds", lambda d: d["timeline"][1].pop("seconds")),
    ("range", "timeline[1].seconds", lambda d: d["timeline"][1].update(seconds=-1)),
    ("unknown_segment", "scoring.importance.l_upperarm", lambda d: d["scoring"].update(importance={"l_upperarm": 2})),
    ("range", "scoring.tolerance_deg.limb", lambda d: d["scoring"].update(tolerance_deg={"limb": 0})),
    ("unknown_segment", "scoring.critical[0]", lambda d: d["scoring"].update(critical=["arm"])),
    ("range", "scoring.pass", lambda d: d["scoring"].update({"pass": 1.5})),
    ("unknown_field", "scoring.passs", lambda d: d["scoring"].update(passs=0.5)),
    ("choice", "scoring.relations", lambda d: d["scoring"].update(relations="some")),
    ("unknown_landmark", "scoring.relations[2].a", lambda d: d["scoring"]["relations"].append({"a": "l_wirst", "b": "l_hip"})),
    ("relation_same", "scoring.relations[2]", lambda d: d["scoring"]["relations"].append({"a": "l_wrist", "b": "l_wrist"})),
    ("unknown_keyframe", "scoring.relations[0].keys[0]", lambda d: d["scoring"]["relations"][0].update(keys=["dep"])),
    ("keys_level", "keyframes.left.scoring.relations[0].keys",
     lambda d: d["keyframes"]["left"]["scoring"].update(relations=[{"a": "l_wrist", "b": "r_wrist", "keys": ["left"]}])),
    ("language", "cues.shoulders_level.ko", lambda d: d["cues"]["shoulders_level"].pop("ko")),
    ("cue_id", "cues.bad id", lambda d: d["cues"].update({"bad id": {"ko": "가", "en": "a"}})),
]


@pytest.mark.parametrize("code, path, mutate", CASES, ids=[f"{c[0]}:{c[1]}" for c in CASES])
def test_each_kind_of_error_is_found_where_it_is(code, path, mutate):
    doc = example()
    mutate(doc)
    found = errors(doc)
    assert any(i.code == code and i.path == path for i in found), [str(i) for i in found]
    assert all(HANGUL.search(i.ko) for i in found)


@pytest.mark.parametrize(
    "text, code",
    [('{"schema": "posekiosk.exercise/1", "id": NaN}', "json_number"), ('{"id": "a", "id": "b"}', "duplicate_key"),
     ('{"schema": "posekiosk.exercise/1",}', "json")],
)
def test_problems_of_the_json_text_itself(text, code):
    exercise, issues = io.check_exercise_text(text)
    assert exercise is None and any(i.code == code for i in issues)
    with pytest.raises(ExerciseValidationError):
        io.loads_exercise(text)


def test_warnings_do_not_block_loading():
    doc = example()
    doc["keyframes"]["spare"] = {"pose": {"neck": {"flexion": 10}}}
    doc["timeline"].insert(3, {"move": ["neutral", "deep"], "seconds": 1})  # the step before ends at 'deep'
    del doc["about"]["en"]
    exercise, issues = schema.parse_exercise(doc)
    assert exercise is not None and issues
    assert {i.code for i in issues} == {"unused_keyframe", "discontinuous", "language"}
    assert all(i.severity == "warning" for i in issues)
    assert io.check_exercise_text("﻿" + json.dumps(doc))[0] == exercise  # a UTF-8 byte order mark is fine


def test_an_exercise_built_in_code_is_validated_through_its_document():
    ex = io.exercise_from_dict(example())
    assert schema.validate_exercise(ex) == []
    ex.keyframes["left"].pose["neck"] = {"lateral": 70.0}
    assert [i.code for i in schema.validate_exercise(ex)] == ["angle_range"]


def _with_pose(pose_spec: dict) -> dict:
    doc = example()
    doc["keyframes"]["left"]["pose"] = pose_spec
    return doc


def test_a_shoulder_or_hip_inside_the_limits_by_either_reading_is_valid():
    """Concern L4: the validator checked each angle in the normative chart order while the joint limits accept a
    rotation when either reading (normative or flexion-first) is inside the limits, so valid poses could not be
    written as angles. A cross-body arm (forward 90, across the chest 40) reads abduction -82 / rotation -91 in the
    normative chart - both outside their ranges, yet the rotation is inside the limits."""
    from posekiosk.kinematics.anatomy import compose_pose, from_quat
    from posekiosk.kinematics.limits import limit_violations

    slots = np.zeros((24, 3))
    j = JOINT_INDEX["l_shoulder"]
    slots[j] = (-40.0, 90.0, 0.0)  # flexion-first reading: flexion 90, horizontal adduction 40 (slot order)
    q = compose_pose(slots, flexion_first=True)[j]
    angles = {k: round(v, 3) for k, v in from_quat("l_shoulder", q).items()}
    assert angles["abduction"] < -45.0 or abs(angles["rotation"]) > 90.0  # outside the per-angle ranges
    assert not limit_violations(pose_from_spec({"l_shoulder": angles}))  # ... but inside the limits
    exercise, issues = schema.parse_exercise(_with_pose({"l_shoulder": angles}))
    assert exercise is not None and not [i for i in issues if i.severity == "error"], [str(i) for i in issues]
    # A rotation outside the limits by every reading is still refused, with the authored angles named.
    _, issues = schema.parse_exercise(_with_pose({"l_hip": {"abduction": 80.0}}))
    bad = [i for i in issues if i.code == "angle_range"]
    assert [i.path for i in bad] == ["keyframes.left.pose.l_hip.abduction"] and "80" in bad[0].en


def test_every_in_limit_pose_round_trips_through_spec_from_pose_and_the_validator():
    """The studio writes captured or edited poses with ``spec_from_pose``: for random poses inside the joint limits
    (random rotations, clamped by ``limits.clamp_pose``), the written spec validates and reads back as the same pose
    within 0.5 degrees."""
    from posekiosk.core.rot import q_from_axis_angle, qconj, qmul
    from posekiosk.kinematics.anatomy import ANGLE_NAMES, spec_from_pose
    from posekiosk.kinematics.limits import clamp_pose, limit_violations

    rng = np.random.default_rng(42)
    articulated = list(ANGLE_NAMES)
    for _ in range(60):
        pose = pose_from_spec({})
        for joint in rng.choice(articulated, size=6, replace=False):
            axis = rng.normal(size=3)
            pose.quat[JOINT_INDEX[joint]] = q_from_axis_angle(axis, float(rng.uniform(0.2, 2.6)))
        pose = clamp_pose(pose)
        assert not limit_violations(pose)
        spec = spec_from_pose(pose, tol_deg=0.25)
        exercise, issues = schema.parse_exercise(_with_pose(spec))
        errors = [str(i) for i in issues if i.severity == "error"]
        assert exercise is not None and not errors, (spec, errors)
        back = pose_from_spec(exercise.keyframes["left"].pose)
        d = qmul(qconj(back.quat), pose.quat).astype(np.float64)  # per-joint difference rotation
        angle = np.degrees(2.0 * np.arctan2(np.linalg.norm(d[:, 1:], axis=-1), np.abs(d[:, 0])))
        assert float(angle.max()) < 0.5, (spec, float(angle.max()))


# ---------------------------------------------------------------------------------------------------- pose helpers
def test_keyframes_inherit_and_resolve_to_poses():
    poses = schema.resolve_poses(io.exercise_from_dict(example()))
    assert list(poses) == ["neutral", "left", "deep"]
    left = pose_from_spec({"neck": {"lateral": 25}, "head": {"lateral": 15}})
    deep = pose_from_spec({"l_shoulder": {"abduction": 20}, "r_wrist": {"q": [1, 0, 0, 0]}}, left)
    np.testing.assert_allclose(poses["left"].quat, left.quat, atol=1e-7)
    np.testing.assert_allclose(poses["deep"].quat, deep.quat, atol=1e-7)
    np.testing.assert_allclose(poses["deep"].quat[JOINT_INDEX["neck"]], left.quat[JOINT_INDEX["neck"]], atol=1e-7)
    np.testing.assert_allclose(poses["neutral"].quat[:, 0], 1.0, atol=1e-7)


def test_mirror_helpers_swap_left_and_right():
    assert schema.mirror_name("l_wrist-r_elbow") == "r_wrist-l_elbow"
    assert schema.mirror_name("hip_mid") == "hip_mid" and schema.mirror_name("ear_line") == "ear_line"
    assert schema.mirror_overrides({"limb": 2.0, "l_upper_arm": 3.0, "trunk": 1.0}) == {
        "limb": 2.0, "trunk": 1.0, "r_upper_arm": 3.0}
    rel = schema.mirror_relation(schema.RelationSpec("l_wrist", "r_elbow", radius=0.05, critical=True, keys=("left",),
                                                     label="l_hand-on-elbow"))
    assert (rel.a, rel.b, rel.radius, rel.critical, rel.keys, rel.label) == (
        "r_wrist", "l_elbow", 0.05, True, ("left",), "r_hand-on-elbow")
    assert schema.mirror_key("left") == "left~m" and schema.source_key("left~m") == "left"


# ------------------------------------------------------------------------------------------------- files, history
def test_saving_keeps_the_previous_five_versions(tmp_path):
    for version in range(1, 9):
        doc = example()
        doc["about"]["en"] = f"version {version}"
        path = io.save_exercise(doc, directory=tmp_path)
        assert path == tmp_path / f"{EX_ID}.exercise.json"
    target = tmp_path / f"{EX_ID}.exercise.json"
    assert io.load_exercise(target).about["en"] == "version 8"
    assert target.read_text(encoding="utf-8") == io.dumps_exercise(io.load_exercise(target))
    versions = io.list_versions(EX_ID, tmp_path)
    assert len(versions) == io.HISTORY_KEEP == 5
    assert [io.load_version(EX_ID, v.version, tmp_path).about["en"] for v in versions] == [
        f"version {n}" for n in (7, 6, 5, 4, 3)]
    assert all(a.saved_utc > b.saved_utc for a, b in zip(versions, versions[1:]))

    # Saving identical content again changes nothing.
    io.save_exercise(io.load_exercise(target), directory=tmp_path)
    assert [v.version for v in io.list_versions(EX_ID, tmp_path)] == [v.version for v in versions]

    # Restoring an old version makes it current; the replaced one goes to the history.
    io.restore_version(EX_ID, versions[-1].version, tmp_path)
    assert io.load_exercise(target).about["en"] == "version 3"
    newest = io.list_versions(EX_ID, tmp_path)
    assert len(newest) == 5 and io.load_version(EX_ID, newest[0].version, tmp_path).about["en"] == "version 8"

    # Invalid content is refused and leaves the file alone; history files never count as library exercises.
    bad = example()
    bad["keyframes"]["left"]["pose"]["neck"] = {"lateral": 99}
    with pytest.raises(ExerciseValidationError):
        io.save_exercise(bad, directory=tmp_path)
    assert io.load_exercise(target).about["en"] == "version 3"
    assert [item.id for item in io.discover_library(tmp_path / "none", tmp_path)] == [EX_ID]
    with pytest.raises(ValueError):
        io.list_versions("../escape", tmp_path)


def test_library_discovery_prefers_user_files_and_reports_broken_ones(tmp_path):
    builtin, user = tmp_path / "library", tmp_path / "user"
    builtin.mkdir()
    user.mkdir()
    first, second = example(), example()
    first["id"], second["id"] = "aa_stretch", "bb_stretch"
    io.save_exercise(first, directory=builtin)
    io.save_exercise(second, directory=builtin)
    second["difficulty"] = 3
    io.save_exercise(second, directory=user)
    (user / "cc_broken.exercise.json").write_text('{"schema": "posekiosk.exercise/1", ', encoding="utf-8")
    renamed = example()
    renamed["id"] = "dd_named"
    (user / "wrong_name.exercise.json").write_text(io.dumps_exercise(io.exercise_from_dict(renamed)), encoding="utf-8")
    (user / "notes.txt").write_text("not an exercise", encoding="utf-8")

    items = io.discover_library(builtin, user)
    assert [i.id for i in items] == ["aa_stretch", "bb_stretch", "cc_broken", "dd_named"]
    aa, bb, cc, dd = items
    assert aa.builtin and aa.ok and aa.replaces is None and aa.source_hash == io.source_hash(aa.exercise)
    assert not bb.builtin and bb.exercise is not None and bb.exercise.difficulty == 3
    assert bb.replaces == builtin / "bb_stretch.exercise.json"
    assert not cc.ok and cc.source_hash == "" and cc.errors[0].code == "json"
    assert dd.ok and any(i.code == "file_name" and i.severity == "warning" for i in dd.issues)
    assert [i.id for i in io.discover_library(builtin, user, include_user=False)] == ["aa_stretch", "bb_stretch"]
    assert io.discover_library(tmp_path / "missing", tmp_path / "missing_too") == []


def test_default_directories_come_from_the_paths_module(tmp_path):
    paths = Paths.resolve(tmp_path / "data", project_root=tmp_path / "project")
    set_paths(paths)
    try:
        assert io.builtin_library_dir() == tmp_path / "project" / "library"
        assert io.user_library_dir() == tmp_path / "data" / "library"
        saved = io.save_exercise(example())
        assert saved == tmp_path / "data" / "library" / f"{EX_ID}.exercise.json"
        assert [item.id for item in io.discover_library()] == [EX_ID]
    finally:
        set_paths(None)
