"""courses.json editing: the built-in format survives a round trip, disabled exercises leave every visitor-facing list
(and come back in place), edits and checks; the visitor flow's own parser reads what the admin writes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from posekiosk.app.admin.courses import FILENAME, CoursesDoc

ROOT = Path(__file__).resolve().parents[3]

REFERENCE = {
    "schema": "posekiosk.courses/1",
    "_comment": "reference",
    "default": "walkup",
    "course": ["a", "b"],
    "courses": [
        {"id": "walkup", "name": {"ko": "짧은 코스", "en": "Short"}, "about": {"en": "x"}, "audience": "walkup",
         "budget_seconds": 90, "items": [{"exercise": "a", "repetitions": 1}, {"exercise": "b", "hold_scale": 0.5},
                                         {"exercise": "c", "gate": "head_down"}]},
        {"id": "full", "name": {"ko": "전체", "en": "Full"}, "items": [{"exercise": "c"}, {"exercise": "a"}]},
    ],
    "duel": ["a", "b"],
    "wall": ["b", "c", "a"],
    "gates": {"head_down": {"walkup": "skip", "class": "ask"}},
    "timing": {"transition_seconds": 11},
    "wall_poses": ["a#up"],
}


def test_round_trip_keeps_everything_it_does_not_edit(tmp_path):
    doc = CoursesDoc.from_dict(json.loads(json.dumps(REFERENCE)))
    assert [c.id for c in doc.courses] == ["walkup", "full"] and doc.default == "walkup"
    assert doc.pools == {"duel": ["a", "b"], "wall": ["b", "c", "a"]}
    out = doc.to_dict()
    for key in ("gates", "timing", "wall_poses", "_comment"):
        assert out[key] == REFERENCE[key]
    walkup = out["courses"][0]
    assert walkup["about"] == {"en": "x"} and walkup["audience"] == "walkup" and walkup["budget_seconds"] == 90
    assert walkup["items"][1] == {"exercise": "b", "hold_scale": 0.5}
    assert walkup["items"][2] == {"exercise": "c", "gate": "head_down"}
    path = doc.save(tmp_path)
    assert path == tmp_path / FILENAME
    again = CoursesDoc.load(tmp_path, None, [])
    assert again.source == "user" and again.to_dict() == out


def test_disabled_exercises_leave_every_visitor_list_and_come_back_in_place(tmp_path):
    doc = CoursesDoc.from_dict(json.loads(json.dumps(REFERENCE)))
    assert doc.set_enabled("b", False) and not doc.is_enabled("b")
    assert not doc.set_enabled("b", False)
    out = doc.to_dict()
    assert out["disabled"] == ["b"]
    assert [i["exercise"] for i in out["courses"][0]["items"]] == ["a", "c"]
    assert out["courses"][0]["_disabled_items"] == [{"at": 1, "exercise": "b", "hold_scale": 0.5}]
    assert out["course"] == ["a", "c"] and out["duel"] == ["a"] and out["wall"] == ["c", "a"]
    doc.save(tmp_path)
    reread = CoursesDoc.load(tmp_path, None, [])
    assert reread.courses[0].exercise_ids == ["a", "b", "c"]  # back in its place for the admin
    assert reread.pools["wall"] == ["b", "c", "a"]
    assert reread.set_enabled("b", True)
    restored = reread.to_dict()
    assert "_disabled_items" not in restored["courses"][0] and restored["duel"] == ["a", "b"]


def test_the_visitor_flow_parser_reads_what_the_admin_writes(tmp_path):
    parse = pytest.importorskip("posekiosk.app.session.library").parse_courses
    doc = CoursesDoc.from_dict(json.loads(json.dumps(REFERENCE)))
    doc.set_enabled("a", False)
    courses, pools, problems = parse(doc.to_dict(), known={"a", "b", "c"})
    ids = {c.id: c.exercises for c in courses}
    assert "a" not in ids["walkup"] and "a" not in ids["full"]
    assert "a" not in pools["duel"] and "a" not in pools["wall"]
    assert any(c.default for c in courses if c.id == "walkup")


def test_the_built_in_courses_file_loads():
    builtin = ROOT / "library" / FILENAME
    if not builtin.is_file():
        pytest.skip("no built-in courses.json")
    doc = CoursesDoc.load(Path("C:/nonexistent-user-dir"), builtin.parent, [])
    assert doc.source == "builtin" and doc.courses
    raw = json.loads(builtin.read_text(encoding="utf-8"))
    out = doc.to_dict()
    for key, value in raw.items():
        if key not in ("courses", "course", "duel", "wall", "default", "disabled", "schema"):
            assert out[key] == value, key
    for raw_course, course in zip(raw["courses"], out["courses"], strict=True):
        assert course["items"] == raw_course["items"]


def test_edits_and_checks():
    doc = CoursesDoc.derive([{"id": "a", "roles": ["course", "duel"]}, {"id": "b", "roles": ["course", "wall"]}],
                            {}, {"ko": "기본", "en": "Basic"})
    assert doc.source == "derived" and doc.courses[0].exercise_ids == ["a", "b"] and doc.pools["duel"] == ["a"]
    cid = doc.add_course({"ko": "새 코스", "en": "New"})
    i = doc.index_of(cid)
    assert doc.add_item(i, "b") and doc.add_item(i, "a") and doc.add_item(i, "zz", at=0)
    assert doc.courses[i].exercise_ids == ["zz", "b", "a"]
    assert doc.move_item(i, 0, 2) and doc.courses[i].exercise_ids == ["b", "a", "zz"]
    assert doc.set_rest(i, 1, 7.04) and doc.courses[i].items[1].rest_s == 7.0
    assert doc.set_rest(i, 1, -1) and doc.courses[i].items[1].rest_s is None
    assert doc.set_rest(i, 0, 99) and doc.courses[i].items[0].rest_s == 30.0
    assert doc.rename_course(i, "en", "New  course ") and doc.to_dict()["courses"][i]["name"]["en"] == "New course"
    assert doc.set_default(i) and doc.to_dict()["course"] == ["b", "a", "zz"]
    keys = [x["key"] for x in doc.issues(known_ids={"a", "b"}, front_ids={"a", "b"})]
    assert "admin.courses.issue.unknown_exercise" in keys and "admin.courses.issue.wall_small" in keys
    assert doc.remove_item(i, 2) and doc.toggle_pool("wall", "a") and doc.toggle_pool("duel", "b")
    assert doc.forget_exercise("a") and "a" not in doc.pools["wall"] and "a" not in doc.courses[i].exercise_ids
    assert doc.remove_course(i) and doc.default == doc.courses[0].id
    assert not doc.remove_course(0)  # the last course stays
    empty = CoursesDoc()
    assert [x["key"] for x in empty.issues()][0] == "admin.courses.issue.no_course"
