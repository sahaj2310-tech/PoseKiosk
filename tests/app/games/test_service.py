"""The ``Games`` service (posekiosk.app.games.service) against a stand-in kiosk: a Pose Wall run driven by live runner
scores (inline exercise per wall, passes, crashes, the game over with today's board from the session's database board,
``wallFinished``), the opening of a new wall before the engine's ghost arrives, quiz rounds answered by identification
results, by pointing and not at all (``quizFinished``), a paused visit freezing the game clock, and ``stop`` ending
everything without a result. Time is the stand-in's flow clock, stepped by hand."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from .. import qt_app
from posekiosk.app.games.quiz import QuizConfig
from posekiosk.app.games.service import Games
from posekiosk.app.games.wall import WallConfig
from posekiosk.app.session.board import WallBoard
from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS


@lru_cache(maxsize=1)
def library():
    from posekiosk.app.session.library import library_dirs, load_library

    dirs = library_dirs()
    return load_library(dirs).to_list(), dirs


class FakeKiosk(QObject):
    """What the service reads from ``Kiosk``: players, runners, exercises, the flow clock, commands and events."""

    eventRaised = Signal(str, int, "QVariant")

    def __init__(self) -> None:
        super().__init__()
        self.t = 100.0
        self.commands: list[tuple[str, dict]] = []
        self.session = QObject(self)
        self.session.setProperty("paused", False)
        self.runners: list[QObject] = []
        self.players: list[QObject] = []  # the Python references keep the C++ objects alive
        for s in (0, 1):
            r = QObject(self)
            for k, v in (("active", False), ("exerciseId", ""), ("scoreAbs", 0.0), ("canSee", True)):
                r.setProperty(k, v)
            p = QObject(self)
            p.setProperty("present", s == 0)
            p.setProperty("nickname", f"player {s}")
            p.setProperty("trackId", 7 + s)
            p.setProperty("statureM", 1.7)
            self.setProperty(f"runner{s}", r)
            self.setProperty(f"player{s}", p)
            self.runners.append(r)
            self.players.append(p)
        self.setProperty("exercises", library()[0])
        # what the provisional opening needs: the engine's camera (hello) and where the players stand
        self.hello = {"camera": CameraModel.from_fov(960, 540, 75.0, 1.9, 20.0).to_dict()}
        self.setProperty("sourceWidth", 960)
        self.setProperty("sourceHeight", 540)
        self.setProperty("people", [{"trackId": 7, "slot": 0, "engaged": True, "x": 0.0, "z": -2.5}])

    @staticmethod
    def nick_parts(track_id: int) -> list[int]:
        return [track_id % 12, (track_id * 5) % 12]

    def now(self) -> float:
        return self.t

    def command(self, name: str, args: dict) -> int:
        self.commands.append((name, dict(args)))
        if name == "start_exercise":
            r = self.runners[int(args["slot"])]
            r.setProperty("active", True)
            r.setProperty("exerciseId", args["exercise"]["id"])
        elif name == "stop_exercise":
            for i, r in enumerate(self.runners):
                if args.get("slot") is None or int(args["slot"]) == i:
                    r.setProperty("active", False)
        return len(self.commands)

    def names(self) -> list[str]:
        return [c for c, _ in self.commands]


@pytest.fixture()
def rig(tmp_path):
    qt_app()
    kiosk = FakeKiosk()
    wall_cfg = WallConfig(intro_s=0.5, first_period_s=2.0, min_period_s=1.0, judge_s=0.6, result_s=0.3,
                          gameover_s=0.4)
    board = WallBoard()
    board.add(500, [1, 2], visit="earlier")  # a better run earlier today
    kiosk.board = board
    games = Games(kiosk, None, None, None, data_root=tmp_path, library_dirs=library()[1], seed=7,
                  wall_config=wall_cfg, quiz_config=QuizConfig(intro_s=0.5, answer_s=6.0, reveal_s=1.0),
                  board=lambda: kiosk.board)
    out = {"wall": [], "quiz": [], "any": []}
    games.wallFinished.connect(lambda r: out["wall"].append(dict(r)))
    games.quizFinished.connect(lambda r: out["quiz"].append(dict(r)))
    games.finished.connect(lambda r: out["any"].append(dict(r)))
    yield kiosk, games, out, tmp_path
    games.shutdown()


def step(kiosk: FakeKiosk, games: Games, seconds: float, dt: float = 0.05, each=None) -> None:
    for _ in range(int(round(seconds / dt))):
        kiosk.t += dt
        if each is not None:
            each()
        games._tick()


def test_a_wall_run_from_the_first_wall_to_the_board(rig):
    kiosk, games, out, tmp = rig
    assert games.start_wall({"slots": [0], "visit": "v"})
    w = games.wall
    assert games.active == "wall" and w.property("phase") == "intro" and w.property("lives") == 3
    assert len(w.property("next")) == 2 and w.property("nick") == "player 0" and w.property("cheer")
    passing = {"on": True}

    def live():
        kiosk.runners[0].setProperty("scoreAbs", 0.9 if passing["on"] else 0.1)

    step(kiosk, games, 0.6, each=live)
    starts = [a for c, a in kiosk.commands if c == "start_exercise"]
    assert len(starts) == 1 and starts[0]["slot"] == 0 and starts[0]["exercise"]["id"].startswith("wall_")
    assert w.property("phase") == "approach" and w.property("pose")["spec"]
    step(kiosk, games, 2.0, each=live)
    assert w.property("last")["kind"] == "pass" and w.property("score") == 150
    step(kiosk, games, 2.4, each=live)  # a second pass
    assert w.property("passes") == 2 and w.property("streak") == 2
    passing["on"] = False
    for _ in range(60):
        step(kiosk, games, 0.5, each=live)
        if out["wall"]:
            break
    assert len(out["wall"]) == 1 and out["any"] == out["wall"] and games.active == ""
    res = out["wall"][0]
    assert res["kind"] == "wall" and res["passes"] == 2 and res["misses"] == 3 and res["score"] == 300
    # Today's board is the session's (the database's): 500 earlier today, so this run is second, not a new best.
    assert res["rank"] == 2 and res["nick"] == "player 0" and not res["new_best"]
    assert len({a["exercise"]["id"] for c, a in kiosk.commands if c == "start_exercise"}) >= 3
    assert ("stop_exercise", {"slot": None}) in kiosk.commands
    top = w.property("board")
    assert [e["score"] for e in top] == [500, 300] and top[1]["mine"] and top[1]["nick"] == [7, 11]
    assert w.property("todayBest") == 500
    # The games package only shows the board: the session stores the run (one source, no file of its own).
    assert kiosk.board.count() == 1 and not (tmp / "games" / "wall_board.json").exists()
    assert not w.property("active")


def test_without_the_session_the_games_keep_a_board_in_memory(rig):
    kiosk, games, _out, _tmp = rig
    alone = Games(kiosk, None, None, None, library_dirs=library()[1], seed=3)
    try:
        assert alone.board() is alone.board() and alone.board().count() == 0
        assert games.board() is kiosk.board  # the lookup is lazy: the session's board as it is now
        kiosk.board = WallBoard()
        assert games.board() is kiosk.board
    finally:
        alone.shutdown()


def test_a_new_wall_has_its_opening_before_the_engines_ghost(rig):
    """The opening of a new wall is the authored pose projected at the player's place until the engine's ghost
    arrives (no blank wall in the first frames), then the ghost replaces it at once."""
    kiosk, games, _out, _tmp = rig
    assert games.start_wall({"slots": [0], "visit": "v"})
    step(kiosk, games, 0.6)
    assert games.wall.property("phase") == "approach"
    openings = games.openings()
    assert set(openings) == {0} and games.openings_provisional
    xy, conf = openings[0]
    assert xy.shape == (NUM_LANDMARKS, 2) and conf.min() > 0
    # the player stands at x = 0, 2.5 m away: the opening is roughly central, about half the image tall
    head, ankle = xy[LANDMARK_INDEX["head_top"]], xy[LANDMARK_INDEX["l_ankle"]]
    assert 330 < head[0] < 630 and 0.3 * 540 < ankle[1] - head[1] < 0.8 * 540
    version = games.openings_version
    want = games._wall_ids[games.game.current.pose.id]
    ghost = xy + np.float32(3.0)  # the engine's ghost, a few pixels off the projection
    other = {"runners": [{"slot": 0, "exercise_id": "a_previous_wall"}]}
    games._on_frame(other, {"ghost_xy": ghost[None], "ghost_depth": np.ones((1, NUM_LANDMARKS), np.float32)})
    assert games.openings_provisional and games.openings_version == version  # another wall's ghost: ignored
    games._on_frame({"runners": [{"slot": 0, "exercise_id": want}]},
                    {"ghost_xy": ghost[None], "ghost_depth": np.ones((1, NUM_LANDMARKS), np.float32)})
    assert not games.openings_provisional and games.openings_version == version + 1
    assert np.allclose(games.openings()[0][0], ghost)
    games.stop()


def test_two_players_layout_follows_the_shape_of_the_poses(rig, monkeypatch):
    """Per-player cells (frontend V3): every wall pose carries its frontal aspect; a run of upright poses puts the
    two pictures side by side, a run with a wide pose (arms and legs out) stacks them - chosen once for the run."""
    from posekiosk.app.games import content
    from posekiosk.app.session.library import WIDE_ASPECT, goal_aspect, pose_aspect, split_for

    monkeypatch.setattr(content, "read_courses", lambda dirs: {})  # the wall pool decides (no authored wall_poses)
    kiosk, games, _out, _tmp = rig
    infos = {e["id"]: e for e in library()[0]}
    assert pose_aspect({}) < 0.35  # standing
    assert pose_aspect({"l_shoulder": {"abduction": 90}, "r_shoulder": {"abduction": 90}}) > 0.9  # a T pose
    assert goal_aspect(infos["star_stretch"]) > WIDE_ASPECT > goal_aspect(infos["overhead_reach"])
    assert infos["star_stretch"]["split"] == "rows" and infos["overhead_reach"]["split"] == "columns"
    assert split_for(WIDE_ASPECT + 0.01) == "rows" and split_for(WIDE_ASPECT - 0.01) == "columns"
    kiosk.players[1].setProperty("present", True)
    assert games.start_wall({"slots": [0, 1], "pool": ["overhead_reach", "neck_side_tilt"]})
    w = games.wall
    assert w.property("split") == "columns"
    assert all(p["split"] == "columns" and 0 < p["aspect"] < WIDE_ASPECT for p in w.property("next"))
    games.stop()
    assert games.start_wall({"slots": [0, 1], "pool": ["overhead_reach", "star_stretch"]})
    assert w.property("split") == "rows"
    step(kiosk, games, 0.6)
    assert w.property("phase") == "approach" and w.property("pose")["aspect"] > 0
    split = w.property("split")
    for _ in range(6):  # the layout stays for the whole run, whatever the wall
        step(kiosk, games, 0.5)
        assert w.property("split") == split
    games.stop()


def test_without_a_camera_model_the_wall_waits_for_the_ghost(rig):
    kiosk, games, _out, _tmp = rig
    kiosk.hello = {}
    assert games.start_wall({"slots": [0]})
    step(kiosk, games, 0.6)
    assert games.wall.property("phase") == "approach" and games.openings() == {}
    assert not games.openings_provisional
    games.stop()


def test_nobody_to_play_or_nothing_to_show_starts_nothing(rig):
    kiosk, games, out, _ = rig
    kiosk.property("player0").setProperty("present", False)
    assert not games.start_wall({})
    kiosk.setProperty("exercises", [])
    assert not games.start_wall({"slots": [0]})
    assert not games.start_quiz({"slot": 0})
    assert games.active == ""
    assert not {"start_exercise", "start_identify"} & set(kiosk.names())


def _ask(kiosk: FakeKiosk, games: Games, spec: dict) -> dict:
    assert games.start_quiz(spec)
    assert ("stop_exercise", {"slot": spec.get("slot", 0)}) in kiosk.commands
    step(kiosk, games, 0.6)
    q = games.quiz
    assert q.property("phase") == "ask" and q.property("identifying")
    ident = [a for c, a in kiosk.commands if c == "start_identify"][-1]
    cards = q.property("answers")
    assert len(cards) == 2 and all(c["spec"] and c["candidate"] in ident["candidates"] for c in cards)
    return {"cards": cards, "candidates": ident["candidates"], "correct": q.property("correctPosition")}


def test_a_quiz_answered_by_holding_the_right_pose(rig):
    kiosk, games, out, _ = rig
    info = _ask(kiosk, games, {"slot": 0, "after": "neck_side_tilt", "visit": "v1"})
    q = games.quiz
    assert q.property("question")["id"] == "neck_side_muscles"
    assert q.property("question")["text"]["ko"] and q.property("question")["explain"]["en"]
    right = info["cards"][info["correct"]]["candidate"]
    other = info["cards"][1 - info["correct"]]["candidate"]

    def strike():
        kiosk.eventRaised.emit("identify_result", 0, {"best": right, "accepted": True,
                                                      "ranked": [{"key": right, "score": 0.82},
                                                                 {"key": other, "score": 0.31}]})
        kiosk.eventRaised.emit("identify_result", 1, {"best": other, "accepted": True,  # another slot: ignored
                                                      "ranked": [{"key": other, "score": 0.99}]})

    step(kiosk, games, 1.4, each=strike)
    assert q.property("phase") == "reveal" and q.property("correct") and q.property("via") == "pose"
    assert q.property("chosen") == info["correct"]
    assert "stop_identify" in kiosk.names()
    step(kiosk, games, 1.2)
    assert len(out["quiz"]) == 1 and games.active == ""
    res = out["quiz"][0]
    assert res["correct"] and res["answered"] and res["answer"] == right and res["question"] == "neck_side_muscles"
    # The same visit is not asked the same question again.
    assert games.start_quiz({"slot": 0, "after": "neck_side_tilt", "visit": "v1"})
    assert games.quiz.property("question")["id"] != "neck_side_muscles"
    games.stop("test")
    assert len(out["quiz"]) == 1  # stopping sends no result


def test_a_quiz_answered_by_pointing_and_one_that_times_out(rig):
    kiosk, games, out, _ = rig
    info = _ask(kiosk, games, {"slot": 0, "visit": "v2"})
    assert games.chooseAnswer(1 - info["correct"])
    assert not games.chooseAnswer(info["correct"])
    assert games.quiz.property("phase") == "reveal" and not games.quiz.property("correct")
    step(kiosk, games, 1.2)
    assert out["quiz"][-1]["via"] == "cursor" and not out["quiz"][-1]["correct"]

    _ask(kiosk, games, {"slot": 0, "visit": "v2"})
    step(kiosk, games, 6.2)
    assert games.quiz.property("phase") == "reveal" and games.quiz.property("chosen") == -1
    step(kiosk, games, 1.2)
    assert out["quiz"][-1]["answered"] is False and out["quiz"][-1]["via"] == "timeout"


def test_a_paused_visit_freezes_the_game_clock(rig):
    kiosk, games, out, _ = rig
    assert games.start_wall({"slots": [0]})
    step(kiosk, games, 0.3)
    kiosk.session.setProperty("paused", True)
    step(kiosk, games, 5.0)
    assert games.wall.property("phase") == "intro"
    kiosk.session.setProperty("paused", False)
    step(kiosk, games, 0.4)
    assert games.wall.property("phase") == "approach"
    games.stop()
    assert games.active == "" and out["wall"] == [] and not games.wall.property("active")
