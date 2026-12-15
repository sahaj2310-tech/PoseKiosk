"""Exercise library for the admin: files and engine entries merged with their issues, duplicate into the user library,
delete custom files into .trash (built-ins are never touched), poses for the preview mannequin."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from posekiosk.app.admin import library as L

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "library" / "standing_side_bend.exercise.json"


@pytest.fixture()
def dirs(tmp_path):
    if not SAMPLE.is_file():
        pytest.skip("built-in exercise file missing")
    builtin, user = tmp_path / "builtin", tmp_path / "user"
    builtin.mkdir()
    user.mkdir()
    shutil.copy(SAMPLE, builtin / SAMPLE.name)
    (builtin / "broken.exercise.json").write_text("{ not json", encoding="utf-8")
    return builtin, user


def test_scan_merges_files_engine_and_courses(dirs):
    builtin, user = dirs
    engine = [{"id": "sim_only", "name": {"ko": "시뮬", "en": "Sim"}, "region": "neck", "roles": ["course"],
               "poses": {"neutral": {}, "up": {"neck": {"lateral": 20}}},
               "legs": [{"kind": "move", "start": "neutral", "goal": "up", "seconds": 2.0, "side": "none"}]},
              {"id": "standing_side_bend", "error": "compile failed"}]
    items = L.scan(builtin, user, engine, disabled={"sim_only"}, pools={"duel": ["standing_side_bend"]},
                   course_ids={"standing_side_bend"})
    by = {i["id"]: i for i in items}
    side = by["standing_side_bend"]
    assert side["builtin"] and not side["custom"] and side["category"] == "trunk" and side["enabled"]
    assert side["inCourse"] and side["inDuel"] and not side["inWall"]
    assert side["errors"] == 1 and side["engineError"] == "compile failed"  # the engine's word counts
    assert side["holdS"] > 0 and side["legs"] == 3 and side["canDuplicate"] and not side["canDelete"]
    assert by["broken"]["errors"] >= 1 and by["broken"]["issues"][0]["ko"] and by["broken"]["issues"][0]["en"]
    sim = by["sim_only"]
    assert not sim["enabled"] and sim["category"] == "neck" and sim["file"] == "" and not sim["canDuplicate"]
    json.dumps(items)


def test_duplicate_and_delete(dirs):
    builtin, user = dirs
    new_id = L.duplicate(builtin, user, "standing_side_bend", {"standing_side_bend"},
                         {"ko": " (사본)", "en": " (copy)"})
    assert new_id == "standing_side_bend_copy"
    data = json.loads((user / f"{new_id}.exercise.json").read_text(encoding="utf-8"))
    assert data["id"] == new_id and data["name"]["en"].endswith(" (copy)") and data["name"]["ko"].endswith(" (사본)")
    again = L.duplicate(builtin, user, "standing_side_bend", {"standing_side_bend", new_id}, {})
    assert again == "standing_side_bend_copy2"
    items = {i["id"]: i for i in L.scan(builtin, user, [])}
    assert items[new_id]["custom"] and items[new_id]["canDelete"]
    moved = L.delete(user, new_id)
    assert moved.parent.name == L.TRASH_DIR and moved.is_file()
    assert not (user / f"{new_id}.exercise.json").exists()
    with pytest.raises(ValueError):
        L.delete(user, "standing_side_bend")  # a built-in is not in the user library
    with pytest.raises(ValueError):
        L.delete(user, "../escape")
    with pytest.raises(ValueError):
        L.duplicate(builtin, user, "sim_only", set(), {})


def test_preview_poses_resolve_inheritance(dirs, tmp_path):
    builtin, user = dirs
    pv = L.preview(builtin, user, "standing_side_bend", [])
    assert pv["startKey"] == "hips" and pv["goalKey"] == "left"
    assert pv["goal"]["spine"] == {"lateral": 16}
    frames = {"base": {"pose": {"l_hip": {"abduction": 10}, "neck": {"lateral": 5}}},
              "child": {"inherit": "base", "pose": {"neck": {"lateral": 20}}},
              "loop": {"inherit": "loop2"}, "loop2": {"inherit": "loop"}}
    assert L.resolve_spec(frames, "child") == {"l_hip": {"abduction": 10}, "neck": {"lateral": 20}}
    assert L.resolve_spec(frames, "loop") == {}
    eng = [{"id": "e", "poses": {"neutral": {}, "up": {"x": {"a": 1}}},
            "legs": [{"kind": "move", "start": "neutral", "goal": "up", "seconds": 2}]}]
    assert L.preview(builtin, user, "e", eng)["goal"] == {"x": {"a": 1}}


def test_fresh_ids_are_valid_exercise_ids():
    from posekiosk.posekit.schema import is_valid_id

    for base in ("neck_side_tilt", "Neck-Tilt", "9lives", "목"):
        new = L.fresh_id(base, set())
        assert is_valid_id(new), (base, new)
