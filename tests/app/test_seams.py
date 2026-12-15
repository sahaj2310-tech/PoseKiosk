"""Seams between the engine and the four app packages (session, admin, studio, games) found in the integration walk
against the real engine (``tests/app/engine_walk.py``, 2026-11-15). Each test pins one contract that only showed up
when the parts ran together:

* the engine announces its frame ring as ``hello.frame_ring`` (the simulator as ``frames``): video needs both;
* ``reload_library`` (studio save, admin courses / library switches) makes the visitor flow rescan the files;
* exercises an administrator switched off (``courses.json`` ``disabled``) leave every visitor list, also when the
  engine's hello still lists them;
* the admin's per-item rest (``rest_s``) lengthens the pause after that course item;
* ``Kiosk.set_zone`` / ``Kiosk.set_admin_unlocked`` are the public setters the admin package uses.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.app import qt_app


# ------------------------------------------------------------------------------------------------- link: frame ring
def test_link_attaches_the_ring_the_engine_announces_as_frame_ring():
    qt_app()
    from posekiosk.app.link import EngineLink
    from posekiosk.core import protocol
    from posekiosk.core.frames import FrameRing

    name = f"posekiosk_seam_{os.getpid()}"
    ring = FrameRing.create(name, 64, 48 * 3 // 2, channels=1, slots=3)
    try:
        pixels = np.arange(64 * 72, dtype=np.uint8).reshape(72, 64, 1)
        ring.publish(pixels, 7, 123)
        link = EngineLink()
        hellos = []
        link.helloReceived.connect(hellos.append)
        # exactly what posekiosk.engine.pipeline.Engine.hello_fields sends
        link._dispatch(protocol.MSG_HELLO, {"frame_ring": dict(ring.describe(), format="nv12", image_width=64,
                                                               image_height=48)}, {})
        assert hellos and link.image_size == (64, 48)
        got = link.frame_pixels(7)
        assert got is not None and got.shape == (72, 64) and int(got[1, 0]) == 64
        link._close_ring()
        # the simulator's spelling still works
        link._dispatch(protocol.MSG_HELLO, {"frames": dict(ring.describe(), format="nv12", image_width=64,
                                                           image_height=48)}, {})
        assert link.frame_pixels(7) is not None
        link._close_ring()
    finally:
        ring.close()


# ------------------------------------------------------------------------------------------------- Kiosk setters
class _Flow:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def flow_start(self, mode: str) -> None:
        self.calls.append("start")

    def flow_reload_library(self) -> None:
        self.calls.append("reload")


def test_reload_library_also_reaches_the_visitor_flow():
    qt_app()
    from posekiosk.app.state import Kiosk

    k = Kiosk()
    flow = _Flow()
    k.attach_flow(flow)
    assert k.command("reload_library", {}) == -1  # no engine: not sent, but the files are rescanned anyway
    assert flow.calls == ["start", "reload"]
    k.command("set_mode", {"mode": "menu"})
    assert flow.calls == ["start", "reload"]
    k.shutdown()


def test_public_zone_and_admin_setters():
    qt_app()
    from posekiosk.app.state import Kiosk

    k = Kiosk()
    seen = []
    k.zoneChanged.connect(lambda: seen.append("zone"))
    k.adminChanged.connect(lambda: seen.append("admin"))
    k.set_zone({"xMin": -0.7, "xMax": 0.7, "zMin": -3.0, "zMax": -1.6})
    assert k.zone == {"xMin": -0.7, "xMax": 0.7, "zMin": -3.0, "zMax": -1.6}
    k.set_zone({"xMin": -0.7})  # incomplete: ignored
    assert k.zone["zMax"] == -1.6
    k.set_admin_unlocked(True)
    assert k.adminUnlocked
    k.adminLock()
    assert not k.adminUnlocked
    assert seen == ["zone", "admin", "admin"]
    k.shutdown()


# ------------------------------------------------------------------------------------------------- hand cursor
def test_engine_cursor_needs_a_raised_hand():
    """The engine reports ``hand_cursor {x, y, active}`` active whenever a wrist is above the hip line - also for
    hands resting on the hips (seen with the real engine: a quiz answered by a visitor standing at ease). The app asks
    for a wrist raised into the pointing box as well."""
    qt_app()
    from posekiosk.app.state import PlayerState
    from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS

    def body(wrist_y: float) -> tuple[np.ndarray, np.ndarray]:
        xy = np.zeros((NUM_LANDMARKS, 2), np.float32)
        conf = np.ones(NUM_LANDMARKS, np.float32)
        xy[LANDMARK_INDEX["l_shoulder"]] = (560, 300)
        xy[LANDMARK_INDEX["r_shoulder"]] = (460, 300)  # shoulder width 100 px
        xy[LANDMARK_INDEX["l_wrist"]] = (600, wrist_y)
        xy[LANDMARK_INDEX["r_wrist"]] = (420, 520)  # the other hand rests low
        return xy, conf

    p = PlayerState(0, lambda tid: f"#{tid}")
    person = {"track_id": 3, "engaged": True, "hand_cursor": {"x": 0.4, "y": 0.8, "active": True}}
    p.apply(person, 0.0, *body(500.0))  # hands on the hips: 2 shoulder widths below the shoulder line
    assert not p.cursorActive
    p.apply(person, 0.1, *body(330.0))  # pointing: just below the shoulders
    assert p.cursorActive and p.cursorX == pytest.approx(0.4)
    p.apply(person, 0.2, *body(385.0))  # sinking a little: still pointing (hysteresis)
    assert p.cursorActive
    p.apply(person, 0.3, *body(420.0))  # dropped
    assert not p.cursorActive
    p.apply(person, 0.4)  # no landmarks: the engine's word stands
    assert p.cursorActive
    p.apply({"track_id": 3, "hand_cursor": {"x": 0.4, "y": 0.8, "active": False}}, 0.5, *body(200.0))
    assert not p.cursorActive


# ------------------------------------------------------------------------------------------------- disabled exercises
def _info(ex_id: str, region: str = "trunk") -> dict:
    return {"id": ex_id, "name": {"ko": ex_id, "en": ex_id}, "region": region, "category": region, "difficulty": 1,
            "frontal": True, "seconds": 30.0, "legs": [], "poses": {}, "repetitions": 1}


def test_switched_off_exercises_leave_every_visitor_list():
    from posekiosk.app.session import library as L

    lib = L.Library(exercises={i: _info(i) for i in ("a", "b", "c", "d")}, source="files")
    doc = {"courses": [{"id": "main", "name": {"ko": "코스", "en": "Course"}, "items": [{"exercise": "a"},
                        {"exercise": "b", "rest_s": 20}, {"exercise": "c"}]}],
           "duel": ["a", "b"], "wall": ["b", "c"], "wall_poses": ["b#up", "c#up"], "disabled": ["b"]}
    L._apply_courses(lib, [(Path("courses.json"), doc)])
    assert lib.disabled == ["b"] and "b" not in lib.exercises
    assert lib.courses[0].exercises == ["a", "c"] and lib.pool("duel") == ["a"] and lib.pool("wall") == ["c"]
    assert [p["exercise"] for p in lib.wall_poses] == ["c"]
    assert not any("unknown" in p for p in lib.problems)  # switched off is not an authoring error
    # the engine's hello lists every file it has, switched off or not: the merge must not bring it back
    merged = L.merge(lib, {"library": [{"id": i, "name": {"ko": i, "en": i}} for i in ("a", "b", "c", "d", "e")]})
    assert "b" not in merged.exercises and "e" in merged.exercises
    # a later folder's courses.json without the key keeps the earlier list; one with the key replaces it
    assert L.disabled_ids([(Path("a"), {"disabled": ["x"]}), (Path("b"), {"courses": []})]) == {"x"}
    assert L.disabled_ids([(Path("a"), {"disabled": ["x"]}), (Path("b"), {"disabled": []})]) == set()


def test_a_rest_after_a_course_item_lengthens_its_result_card_and_the_course():
    from posekiosk.app.session import library as L
    from tests.app.session.test_flow import World, make_library

    plain = L.Library(exercises={i: _info(i) for i in ("a", "b")}, source="files")
    L._apply_courses(plain, [(Path("c.json"), {"courses": [{"id": "m", "items": ["a", "b"]}]})])
    rested = L.Library(exercises={i: _info(i) for i in ("a", "b")}, source="files")
    L._apply_courses(rested, [(Path("c.json"), {"courses": [{"id": "m", "items": [{"exercise": "a", "rest_s": 20},
                                                                                  "b"]}]})])
    assert rested.courses[0].items[0]["rest_s"] == 20
    assert rested.course_seconds(rested.courses[0]) == pytest.approx(
        plain.course_seconds(plain.courses[0]) + 20 - L.RESULT_CARD_S)

    lib = make_library()
    lib.courses[0].items = [{"exercise": "ex0", "rest_s": 12.0}, {"exercise": "ex1"}, {"exercise": "ex2"}]
    w = World(lib=lib)
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.mode == "course" and w.stage == "live")
    w.complete_exercise(0.9)
    assert w.run(2, lambda: w.stage == "result")
    assert w.flow.stage_duration == pytest.approx(12.0)
    assert not w.run(10, lambda: w.flow.ex.index == 1)  # still resting after 10 s
    assert w.run(4, lambda: w.flow.ex.index == 1)
    assert w.run(15, lambda: w.stage == "live")
    w.complete_exercise(0.9)
    assert w.run(2, lambda: w.stage == "result")
    from posekiosk.app.session.flow import COURSE_RESULT_S

    assert w.flow.stage_duration == pytest.approx(COURSE_RESULT_S)  # no rest asked: the usual card


# ------------------------------------------------------------------------------------------------- start options
def test_simulator_applies_course_item_options_like_the_engine():
    """``start_exercise {exercise_id, options: {repetitions, hold_scale}}``: the session sends a course item's
    shortening as options (APP_CONTRACT 7.E); the simulator honours them as the engine does."""
    from posekiosk.app.sim import SimOptions, SimulatedEngine, _with_options
    from posekiosk.core import protocol

    sim = SimulatedEngine(SimOptions(scenario="course", seed=4, use_ring=False, render=False))
    for _ in range(3):
        sim.step()
    ex_id = next(i for i, ex in sim.library.items() if any(c[0] == "hold" for c in ex.cycle))
    ex = sim.library[ex_id]
    short, scale = _with_options(ex, {"repetitions": 1, "hold_scale": 0.5})
    assert short.repetitions == 1 and scale == pytest.approx(0.5)
    holds = [(a[3], b[3]) for a, b in zip(ex.cycle, short.cycle) if a[0] == "hold" and a[3] < 100]
    assert holds and all(b == pytest.approx(a * 0.5) for a, b in holds)
    assert sim.library[ex_id].repetitions == ex.repetitions  # the library entry is untouched
    blob = sim.handle_command(protocol.command("start_exercise", {"slot": 0, "exercise_id": ex_id, "options": {
        "repetitions": 1, "hold_scale": 0.5, "adapt_range": True}}, 5))
    reply = protocol.decode(blob[0])[1]
    assert reply["ok"] and reply["data"]["reps"] == 1 and reply["data"]["hold_scale"] == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------- games lifetime
def test_leaving_a_running_pose_wall_stops_the_games_at_once():
    """Quitting mid-wall (or opening the admin area) ends the games package's wall with the screen, not only when the
    kiosk is back in attract (its timers, tones and engine commands would otherwise run through the goodbye)."""
    from tests.app.session.test_flow import FakeGames, World

    for leave in ("quit", "admin"):
        games = FakeGames(quiz=False, wall=True)
        w = World(games=games)
        w.to_menu()
        w.flow.choose("wall")
        assert w.run(20, lambda: w.mode == "wall" and w.stage == "games")
        before = list(games.stopped)  # entering attract at start-up stops whatever ran before
        assert games.wall_specs
        if leave == "quit":
            w.flow.choose("quit")
            assert w.mode == "goodbye"
        else:
            w.host.go("admin")
        assert games.stopped[len(before):] == ["left"], leave
    # a wall that finished normally is not stopped again
    games = FakeGames(quiz=False, wall=True)
    w = World(games=games)
    w.to_menu()
    w.flow.choose("wall")
    assert w.run(20, lambda: w.mode == "wall" and w.stage == "games")
    before = list(games.stopped)
    w.flow.wall_finished({"score": 300, "best_streak": 2, "passes": 2, "misses": 3})
    assert w.mode == "results" and games.stopped == before


# ------------------------------------------------------------------------------------------------- data folders
def test_simulator_runs_keep_their_own_data_folder(tmp_path, monkeypatch):
    """The deck KPIs are computed from the kiosk's database, and the simulator's virtual visitors always rate 5 stars:
    a simulator run without an explicit data folder writes to ``var/sim``, never to the kiosk's ``var``."""
    from posekiosk.app.application import AppContext, Options
    from posekiosk.core.paths import get_paths, set_paths

    before = get_paths()
    try:
        monkeypatch.delenv("POSEKIOSK_DATA_DIR", raising=False)
        ctx = AppContext(Options(sim="tour", configure_logging=False))
        ctx._config_and_logging()
        assert ctx.paths.data_root.parts[-2:] == ("var", "sim")
        ctx = AppContext(Options(configure_logging=False))  # the kiosk itself
        ctx._config_and_logging()
        assert ctx.paths.data_root.name == "var"
        ctx = AppContext(Options(sim="tour", configure_logging=False, data_dir=str(tmp_path / "mine")))
        ctx._config_and_logging()
        assert ctx.paths.data_root == tmp_path / "mine"
        monkeypatch.setenv("POSEKIOSK_DATA_DIR", str(tmp_path / "env"))  # the supervisor's choice wins too
        ctx = AppContext(Options(sim="tour", configure_logging=False))
        ctx._config_and_logging()
        assert ctx.paths.data_root == tmp_path / "env"
    finally:
        set_paths(before)


# ------------------------------------------------------------------------------------------------- session reload
def test_session_rescans_the_library_when_asked(tmp_path, monkeypatch):
    qt_app()
    from tests.app import spin

    from posekiosk.app.session.service import Session
    from posekiosk.app.state import Kiosk

    src = Path(__file__).resolve().parents[2] / "library"
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("POSEKIOSK_LIBRARY_DIRS", os.pathsep.join([str(src), str(user)]))
    k = Kiosk()
    s = Session(k, record=False)
    try:
        assert spin(20, lambda: len(s.lib.exercises) >= 10)
        assert "neck_side_tilt" in s.lib.exercises
        (user / "courses.json").write_text(json.dumps({"disabled": ["neck_side_tilt"]}), encoding="utf-8")
        k.command("reload_library", {})
        assert spin(20, lambda: "neck_side_tilt" not in s.lib.exercises)
        assert all("neck_side_tilt" not in c.exercises for c in s.lib.courses)
    finally:
        s.shutdown()
        k.shutdown()
