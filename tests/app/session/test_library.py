"""Exercise library and courses (posekiosk.app.session.library): courses.json in its accepted shapes, per-item overrides
and gates, the derived fallback course and pools, real exercise files compiled into infos, and the hello merge."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from posekiosk.app.session import library as L

ROOT = Path(__file__).resolve().parents[3]
LIB_DIR = ROOT / "library"
KNOWN = {"a", "b", "c", "d"}


def test_parse_courses_list_form_with_items_default_and_pools():
    doc = {"default": "long",
           "courses": [{"id": "short", "name": {"ko": "짧게", "en": "Short"}, "exercises": ["a", "b", "zz"]},
                       {"id": "long", "name": "Long", "items": [{"exercise": "a", "repetitions": 1},
                                                                {"exercise": "c", "hold_scale": 0.5},
                                                                {"id": "d"}, "a"],
                        "audience": "class", "budget_seconds": 300}],
           "duel": ["a", "b#key", "nope"], "pools": {"wall": [{"exercise": "c"}]}}
    courses, pools, problems = L.parse_courses(doc, KNOWN)
    assert [c.id for c in courses] == ["short", "long"]
    short, long = courses
    assert short.exercises == ["a", "b"] and short.name == {"ko": "짧게", "en": "Short"} and not short.default
    assert long.default and long.exercises == ["a", "c", "d"] and long.audience == "class" and long.budget_s == 300
    assert long.item(1) == {"exercise": "c", "hold_scale": 0.5} and long.item(0)["repetitions"] == 1
    assert pools == {"duel": ["a", "b"], "wall": ["c"]}
    assert any("zz" in p for p in problems) and any("nope" in p for p in problems)


def test_parse_courses_object_form_and_bare_lists():
    courses, pools, _ = L.parse_courses({"courses": {"x": ["a", "b"], "y": {"exercises": ["c"], "default": True}}}, KNOWN)
    assert [(c.id, c.exercises, c.default) for c in courses] == [("x", ["a", "b"], False), ("y", ["c"], True)]
    courses, _, _ = L.parse_courses([{"id": "only", "exercises": ["d"]}], KNOWN)
    assert courses[0].default and courses[0].exercises == ["d"]
    assert L.parse_courses({"courses": [{"id": "empty", "exercises": ["zz"]}]}, KNOWN)[0] == []


def test_gated_items_leave_walkup_courses_and_stay_in_class_courses():
    doc = {"gates": {"head_down": {"title": {"ko": "숙이기"}, "notice": {"ko": "조심"}, "walkup": "skip", "class": "ask"}},
           "courses": [{"id": "walk", "items": [{"exercise": "a"}, {"exercise": "b", "gate": "head_down"}]},
                       {"id": "class", "audience": "class",
                        "items": [{"exercise": "a"}, {"exercise": "b", "gate": "head_down"}]}]}
    courses, _, _ = L.parse_courses(doc, KNOWN)
    assert courses[0].exercises == ["a"] and courses[1].exercises == ["a", "b"]
    lib = L.Library(exercises={k: {"id": k} for k in KNOWN}, courses=courses, gates=doc["gates"])
    assert lib.gate(courses[1].item(1)) == {"id": "head_down", "title": {"ko": "숙이기"}, "notice": {"ko": "조심"}}
    assert lib.gate(courses[1].item(0)) == {}
    assert [c.id for c in lib.offered()] == ["walk"]  # class courses are not offered to walk-up visitors
    assert [c.id for c in lib.offered(("class", "walk"))] == ["class", "walk"]  # unless the admin lists them


def test_fallback_course_and_default_pool():
    infos = {f"e{i}": {"id": f"e{i}", "region": r, "difficulty": d, "frontal": f, "seconds": 50.0}
             for i, (r, d, f) in enumerate([("legs", 1, True), ("neck", 1, True), ("balance", 2, True),
                                            ("shoulders", 4, True), ("trunk", 1, False), ("neck", 2, True)])}
    course = L.fallback_course(infos)
    assert course is not None and course.default and 3 <= len(course.exercises) <= 6
    assert course.exercises[0] in ("e1", "e5")  # from the neck down
    assert "e4" not in course.exercises[:3]  # front-observable first
    assert L.default_pool(infos) == ["e1", "e5"]  # no legs, no balance, no hard ones, no side-view ones
    assert L.fallback_course({}) is None


@pytest.fixture
def mini_library(tmp_path):
    """Two real exercise files and a courses.json with overrides, a gate and wall poses."""
    if not (LIB_DIR / "neck_side_tilt.exercise.json").is_file():
        pytest.skip("the built-in library is not there")
    builtin = tmp_path / "library"
    builtin.mkdir()
    for name in ("neck_side_tilt", "standing_side_bend"):
        shutil.copy(LIB_DIR / f"{name}.exercise.json", builtin / f"{name}.exercise.json")
    (builtin / "courses.json").write_text(json.dumps({
        "default": "walk", "timing": {"transition_seconds": 10, "turn_extra_seconds": 0},
        "gates": {"g": {"title": {"ko": "주의"}, "notice": {"ko": "천천히"}, "walkup": "ask"}},
        "courses": [{"id": "walk", "name": {"ko": "걷기", "en": "Walk"},
                     "items": [{"exercise": "standing_side_bend", "repetitions": 1},
                               {"exercise": "neck_side_tilt", "hold_scale": 0.5, "gate": "g"}]}],
        "duel": ["neck_side_tilt"], "wall": ["standing_side_bend"],
        "wall_poses": ["standing_side_bend#left", {"exercise": "neck_side_tilt", "key": "left", "mirror": True},
                       "unknown#x"]}), encoding="utf-8")
    user = tmp_path / "data" / "library"
    user.mkdir(parents=True)
    return [builtin, user]


def test_real_files_compile_into_infos_with_poses_legs_and_demo(mini_library):
    lib = L.load_library(mini_library)
    assert lib.problems == [] and set(lib.exercises) == {"neck_side_tilt", "standing_side_bend"}
    info = lib.info("standing_side_bend")
    assert info["name"]["ko"] and info["about"]["en"] and info["region"] == "trunk" and info["frontal"]
    assert info["sides"] == "alternate" and {leg["side"] for leg in info["legs"]} == {"left", "right"}
    assert "left~m" in info["poses"] and info["demo"] == {"from": "hips", "to": "left"}
    assert info["sideDemo"]["right"]["to"] == "left~m" and info["cues"]["switch"]["ko"]
    assert info["roles"][:2] == ["course", "wall"] and lib.info("neck_side_tilt")["roles"][:2] == ["course", "duel"]
    assert "quiz" in info["roles"]  # no quiz pool authored: front-observable exercises are quiz candidates
    assert json.loads(json.dumps(lib.to_list()))  # plain data, ready for QML
    walk = lib.course()
    assert walk.id == "walk" and walk.exercises == ["standing_side_bend", "neck_side_tilt"]
    # durations follow the overrides: one repetition of the side bend, holds halved for the neck tilt
    side, neck = (lib.item_seconds(walk.item(i)) for i in range(2))
    assert side == pytest.approx(lib.info("standing_side_bend")["seconds"] / 2)
    assert neck < lib.info("neck_side_tilt")["seconds"]
    assert lib.course_seconds(walk) == pytest.approx(side + neck + 20)
    doc = lib.document_for(walk.item(1))
    assert doc["id"] == "neck_side_tilt" and [e["seconds"] for e in doc["timeline"] if "hold" in e] == [5.0]
    assert lib.document_for({"exercise": "neck_side_tilt"}) is None
    assert lib.gate(walk.item(1))["title"] == {"ko": "주의"}
    assert lib.wall_poses == [{"exercise": "standing_side_bend", "key": "left", "mirror": False},
                              {"exercise": "neck_side_tilt", "key": "left", "mirror": True}]


def test_user_library_overrides_builtin_and_broken_files_are_reported(mini_library):
    builtin, user = mini_library
    doc = json.loads((builtin / "neck_side_tilt.exercise.json").read_text(encoding="utf-8"))
    doc["name"] = {"ko": "나만의 목 운동", "en": "My neck move"}
    (user / "neck_side_tilt.exercise.json").write_text(json.dumps(doc), encoding="utf-8")
    (user / "broken.exercise.json").write_text("{not json", encoding="utf-8")
    lib = L.load_library(mini_library)
    assert lib.info("neck_side_tilt")["name"]["ko"] == "나만의 목 운동" and not lib.info("neck_side_tilt")["builtin"]
    assert any("broken" in p for p in lib.problems) and "broken" not in lib.exercises


def test_hello_of_the_engine_and_of_the_simulator():
    engine = {"library": [{"id": "a", "name": {"ko": "가"}, "category": "shoulder", "difficulty": 2},
                          {"id": "bad", "error": "does not compile"}],
              "courses": {"courses": [{"id": "c1", "exercises": ["a"]}], "duel": ["a"]}}
    lib = L.from_hello(engine)
    assert list(lib.exercises) == ["a"] and lib.info("a")["region"] == "shoulders"
    assert lib.course().id == "c1" and lib.pool("duel") == ["a"]
    sim = {"simulated": True, "scenario": "tour", "course": ["s2"], "duel": ["s1"],
           "exercises": [{"id": "s1", "name": {}, "region": "neck", "legs": [{"kind": "move", "start": "neutral",
                                                                               "goal": "x", "seconds": 2}]},
                         {"id": "s2", "name": {}, "region": "trunk"}]}
    files = L.Library()
    merged = L.merge(files, sim)
    assert merged.course().exercises == ["s2"] and merged.info("s1")["demo"] == {"from": "neutral", "to": "x"}
    # with authored courses, the simulator's scenario list does not replace them
    authored = L.Library(exercises={"s1": {"id": "s1"}, "s2": {"id": "s2"}}, authored_courses=True,
                         courses=[L.Course(id="own", name={}, exercises=["s1"], default=True)])
    assert L.merge(authored, sim).course().id == "own"
    assert L.merge(authored, None) is authored


def test_real_project_library_is_consistent():
    if not (LIB_DIR / "courses.json").is_file():
        pytest.skip("library/courses.json is not there yet")
    lib = L.load_library([LIB_DIR])
    assert lib.exercises and lib.courses and lib.course() is not None
    for course in lib.courses:
        assert all(i in lib.exercises for i in course.exercises), course.id
    offered = lib.offered()
    assert offered and all(c.audience != "class" for c in offered)
    for role in ("duel", "wall"):
        assert lib.pool(role) and all(lib.info(i).get("frontal", True) for i in lib.pool(role)), role
