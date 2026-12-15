"""Where the games' poses come from (posekiosk.app.games.content), pure Python: the authored wall poses of courses.json in
every accepted form, the library fallback, and the inline exercise of each wall pose - which the engine and the
simulator must be able to compile (raw joint quaternions, so mirrored poses never fall outside the authoring ranges)."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pytest

from posekiosk.app.games import content
from posekiosk.app.games.wall import WallPose


@lru_cache(maxsize=1)
def library():
    from posekiosk.app.session.library import library_dirs, load_library

    dirs = library_dirs()
    return load_library(dirs), dirs


def infos() -> list[dict]:
    return library()[0].to_list()


def test_wall_entries_accept_objects_strings_and_pools():
    assert content.wall_entries({"wall_poses": [{"exercise": "a", "key": "k"}, {"exercise": "b", "key": "j",
                                                                                 "mirror": True}, {"key": "x"}]}) == [
        {"exercise": "a", "key": "k", "mirror": False}, {"exercise": "b", "key": "j", "mirror": True}]
    assert content.wall_entries({"wall_poses": ["a#k", "b#j~m", "nonsense", "#k"]}) == [
        {"exercise": "a", "key": "k", "mirror": False}, {"exercise": "b", "key": "j", "mirror": True}]
    assert content.wall_entries({"pools": {"pose_wall": {"poses": ["c#up"]}}}) == [
        {"exercise": "c", "key": "up", "mirror": False}]
    assert content.wall_entries({}) == []


def test_pose_spec_mirrors_and_names():
    info = {"id": "e", "name": {"ko": "운동", "en": "Move"}, "poses": {"left": {"neck": {"lateral": 30}},
                                                                     "left~m": {"neck": {"lateral": -30}}},
            "labels": {"left": {"ko": "왼쪽", "en": "Left"}}}
    assert content.pose_spec(info, "left") == {"neck": {"lateral": 30}}
    assert content.pose_spec(info, "left", mirror=True) == {"neck": {"lateral": -30}}
    assert content.pose_spec(info, "left~m", mirror=True) == {"neck": {"lateral": 30}}
    assert content.pose_spec(info, "nope") is None and content.pose_spec(None, "left") is None
    assert content.pose_name(info, "left~m") == {"ko": "왼쪽", "en": "Left"}
    assert content.pose_name(info, "right") == {"ko": "운동", "en": "Move"}


def test_the_library_gives_a_varied_bilingual_wall_pool():
    lib, dirs = library()
    poses = content.wall_poses(infos(), content.read_courses(dirs), lib.pool("wall"))
    assert len(poses) >= 6
    assert len({p.exercise for p in poses}) >= 4
    ids = [p.id for p in poses]
    assert len(set(ids)) == len(ids)
    for p in poses:
        assert p.spec and p.name.get("ko") and p.name.get("en"), p.id
    # Without courses.json the goal pose of every pool exercise is used, both sides of one-sided ones.
    fallback = content.wall_poses(infos(), {}, lib.pool("wall"))
    assert fallback and all(p.spec for p in fallback)


def test_every_wall_pose_compiles_as_an_inline_exercise():
    from posekiosk.posekit import compile_exercise, nominal_camera

    lib, dirs = library()
    poses = content.wall_poses(infos(), content.read_courses(dirs), lib.pool("wall"))
    camera = nominal_camera()
    for p in poses:
        doc = content.inline_exercise(p)
        assert re.fullmatch(r"[a-z][a-z0-9_]{1,63}", doc["id"]), doc["id"]
        compiled = compile_exercise(doc, camera)
        assert compiled.id == doc["id"]


def test_quaternion_spec_is_the_same_pose():
    from posekiosk.kinematics.anatomy import pose_from_spec

    for info in infos()[:12]:
        for key, spec in (info.get("poses") or {}).items():
            if not spec:
                continue
            a = pose_from_spec(dict(spec)).quat
            b = pose_from_spec(content.quaternion_spec(spec)).quat
            dots = np.abs(np.sum(np.asarray(a) * np.asarray(b), axis=-1))
            assert np.all(dots > 1.0 - 1e-5), (info["id"], key)


def test_ids_and_the_cheering_pose():
    p = WallPose("Side Bend!", "left", {}, {}, mirror=True)
    assert content.wall_exercise_id(p) == "wall_side_bend__left_m"
    long = WallPose("x" * 80, "k", {})
    assert len(content.wall_exercise_id(long)) == 64
    assert content.cheer_spec(infos())  # the star pose of the bundled library
    assert content.cheer_spec([]) == {}


@pytest.mark.parametrize("info,expected", [
    ({"demo": {"from": "neutral", "to": "open"}, "poses": {"open": {}}}, "open"),
    ({"legs": [{"goal": "neutral"}, {"goal": "reach"}], "poses": {}}, "reach"),
    ({"poses": {"neutral": {}, "a~m": {}, "b": {}}}, "b"),
    ({}, ""),
])
def test_goal_key(info, expected):
    assert content.goal_key(info) == expected
