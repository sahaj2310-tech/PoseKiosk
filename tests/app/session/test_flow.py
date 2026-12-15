"""The visitor flow as a plain state machine (posekiosk.app.session.flow): no Qt, a fake host, a fake clock.

Walks every path of docs/UI_DESIGN.md section 6: attract -> approach -> join -> menu -> notice -> course | duel |
wall (+ quiz) -> results -> survey -> goodbye, the friend invitation, idle time-outs, leaving the zone (pause after
4 s, end after 10 s, re-engagement), "그만하기", skipping, language switches, engine summaries in both formats, a
timed-out exercise completed from the stop_exercise reply, course-item overrides sent inline, and the records written.
"""
from __future__ import annotations

from typing import Any

import pytest

from posekiosk.app.session import flow as F
from posekiosk.app.session.flow import FlowConfig, Person, Player, Runner, Snapshot, VisitorFlow
from posekiosk.app.session.library import Course, Library
from posekiosk.app.session.results import course_results, duel_results, summary_of, wall_results

DT = 0.05


# ----------------------------------------------------------------------------------------------------------- fakes
class FakeHost:
    """Stands in for posekiosk.app.session.service.Session + Kiosk."""

    def __init__(self) -> None:
        self.flow: VisitorFlow | None = None
        self.now = 0.0
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.fields: dict[str, Any] = {}
        self.tones: list[str] = []
        self.said: list[str] = []
        self.lang = "ko"
        self.modes: list[str] = []
        self.best_log: list[str] = []
        self.games_obj: Any = None

    # FlowHost
    def send(self, cmd: str, args: dict[str, Any]) -> int:
        self.sent.append((cmd, args))
        return len(self.sent)

    def go(self, mode: str) -> None:  # what Kiosk.go does: exit, switch, enter
        assert self.flow is not None
        if mode == self.flow.mode:
            return
        self.flow.exit(self.flow.mode, self.now)
        self.modes.append(mode)
        self.flow.enter(mode, self.now)

    def set(self, **fields: Any) -> None:
        self.fields.update(fields)

    def play(self, tone: str) -> None:
        self.tones.append(tone)

    def say(self, key: str, args: dict[str, Any] | None = None) -> None:
        self.said.append(key)

    def language(self) -> str:
        return self.lang

    def toggle_language(self) -> None:
        self.lang = "en" if self.lang == "ko" else "ko"

    def nickname(self, slot: int) -> str:
        return f"nick{slot}"

    def nick_parts(self, slot: int) -> list[int]:
        return [slot + 1, slot + 2]

    def best(self, action: str) -> None:
        self.best_log.append(action)

    def games(self) -> Any:
        return self.games_obj

    # helpers
    def commands(self, name: str) -> list[dict[str, Any]]:
        return [a for c, a in self.sent if c == name]


class Recorder(F.NullRecorder):
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.visit_id = ""
        self.board: list[dict[str, Any]] = [{"score": 1500, "nick": [9, 9]}]

    def start_visit(self, mode, language, players):
        self.visit_id = f"s{len(self.calls)}"
        self.calls.append(("start", (mode, language, len(players))))
        return self.visit_id

    def add_player(self, player):
        self.calls.append(("player", (player.slot,)))

    def attempt(self, slot, exercise_id, summary, outcome, extra=None):
        self.calls.append(("attempt", (slot, exercise_id, outcome, summary, dict(extra or {}))))

    def event(self, kind, slot=None, data=None):
        self.calls.append(("event", (kind, slot, data)))

    def survey(self, rating, slot=None):
        self.calls.append(("survey", (rating, slot)))

    def end_visit(self, reason, language):
        self.calls.append(("end", (reason, language)))
        self.visit_id = ""

    def wall_board(self):
        return list(self.board)

    def add_wall_score(self, score, nick):  # the older form (no stats, no rank): the flow still works with it
        self.board.append({"score": score, "nick": list(nick)})

    def of(self, kind: str) -> list[tuple[Any, ...]]:
        return [args for k, args in self.calls if k == kind]

    def events(self) -> list[str]:
        return [args[0] for args in self.of("event")]


class FakeGames:
    def __init__(self, quiz: bool = True, wall: bool = True) -> None:
        self.quiz_specs: list[dict[str, Any]] = []
        self.wall_specs: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        if quiz:
            self.start_quiz = lambda spec: (self.quiz_specs.append(spec), True)[1]
        if wall:
            self.start_wall = lambda spec: (self.wall_specs.append(spec), True)[1]

    def stop(self, reason: str) -> None:
        self.stopped.append(reason)


def _info(ex_id: str, region: str = "neck", seconds: float = 20.0, frontal: bool = True) -> dict[str, Any]:
    legs = [{"kind": "move", "start": "neutral", "goal": "a", "seconds": 2.0, "side": "left", "returning": False},
            {"kind": "hold", "start": "neutral", "goal": "a", "seconds": 6.0, "side": "left", "returning": False}]
    return {"id": ex_id, "name": {"ko": f"동작 {ex_id}", "en": f"Move {ex_id}"}, "about": {}, "region": region,
            "category": region, "difficulty": 1, "roles": [], "poses": {}, "legs": legs, "repetitions": 1,
            "facingDeg": 0.0 if frontal else 60.0, "frontal": frontal, "seconds": seconds, "minutes": seconds / 60,
            "cues": {}, "labels": {}, "demo": {}, "sideDemo": {}}


def make_library(n: int = 4) -> Library:
    ids = [f"ex{i}" for i in range(n)]
    regions = ["neck", "shoulders", "trunk", "hips", "legs", "neck"]
    lib = Library(exercises={i: _info(i, regions[k % len(regions)]) for k, i in enumerate(ids)}, source="files")
    lib.courses = [Course(id="main", name={"ko": "코스", "en": "Course"}, exercises=ids[:3], default=True)]
    lib.pools = {"duel": ids[:2], "wall": ids[:2]}
    return lib


def person(tid: int, slot: int = -1, in_zone: bool = True, x: float = 0.0, z: float = -2.5, **kw: Any) -> Person:
    return Person(track_id=tid, slot=slot, engaged=slot >= 0, in_zone=in_zone, x=x, z=z, **kw)


def player(slot: int, tid: int, in_zone: bool = True, cursor: bool = False, **kw: Any) -> Player:
    return Player(slot=slot, track_id=tid, in_zone=in_zone, stature=1.7, quality=0.9,
                  bbox=(300.0, 80.0, 200.0, 400.0), cursor=cursor, **kw)


class World:
    """Drives a flow: the room it sees, a 20 Hz clock and engine events."""

    def __init__(self, lib: Library | None = None, cfg: FlowConfig | None = None, games: Any = None,
                 mode: str = "attract") -> None:
        self.host = FakeHost()
        self.host.games_obj = games
        self.rec = Recorder()
        self.flow = VisitorFlow(self.host, lib or make_library(), cfg or FlowConfig(seed=1), self.rec, initial_mode=mode)
        self.host.flow = self.flow
        self.t = 0.0
        self.people: list[Person] = []
        self.players: dict[int, Player] = {}
        self.runners: dict[int, Runner] = {}
        self.flow.start(0.0)

    @property
    def mode(self) -> str:
        return self.flow.mode

    @property
    def stage(self) -> str:
        return self.flow.stage

    def snapshot(self) -> Snapshot:
        return Snapshot(t=self.t, people=list(self.people), players=dict(self.players), runners=dict(self.runners),
                        image=(960, 540))

    def run(self, seconds: float, until: Any = None) -> bool:
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t += DT
            self.host.now = self.t
            self.flow.observe(self.snapshot())
            self.flow.tick(self.t)
            if until is not None and until():
                return True
        return bool(until()) if until is not None else True

    def event(self, kind: str, slot: int = -1, **data: Any) -> None:
        self.flow.event(kind, slot, data, self.t)

    def join(self, slot: int = 0, tid: int = 1, x: float = 0.0) -> None:
        self.people = [p for p in self.people if p.track_id != tid] + [person(tid, slot, True, x=x)]
        self.players[slot] = player(slot, tid)
        self.event("player_joined", slot, track_id=tid)

    def to_menu(self) -> None:
        self.people = [person(1)]
        assert self.run(3, lambda: self.mode == "join")
        self.join(0, 1)
        assert self.run(3, lambda: self.mode == "menu")

    def complete_exercise(self, score: float = 0.9, sides: dict[str, float] | None = None, wrapped: bool = False,
                          slots: tuple[int, ...] = (0,)) -> None:
        for slot in slots:
            summary = {"exercise_id": self.flow.ex.exercise_id, "score": score, "score_abs": score, "passed": True,
                       "reps_counted": 1, "reps_total": 1, "alternating": bool(sides),
                       "side_scores": sides or {"none": score}, "reps": [], "open_legs": []}
            data = {"summary": summary, "exercise_id": summary["exercise_id"]} if wrapped else summary
            self.event("exercise_complete", slot, **data)


# ------------------------------------------------------------------------------------------------------- the course
def test_attract_approach_join_menu():
    w = World()
    assert w.mode == "attract" and w.stage == "idle"
    assert ("set_players", {"count": 2}) in w.host.sent
    w.people = [person(1, in_zone=False, z=-4.2)]
    assert w.run(3, lambda: w.mode == "approach")
    w.run(0.2)
    assert w.host.fields["approachHint"] == "approach.step_forward"
    w.people = [person(1, in_zone=True)]
    assert w.run(3, lambda: w.mode == "join")
    w.join(0, 1)
    assert "join" in w.host.tones
    assert w.run(3, lambda: w.mode == "menu")
    assert w.host.fields["courseChoices"][0]["id"] == "main"
    assert "join.welcome" in w.host.said


def test_whole_course_with_records_survey_and_goodbye():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.mode == "notice" and w.rec.of("start") == [("course", "ko", 1)]
    assert w.run(15, lambda: w.mode == "course")
    for index in range(3):
        assert w.run(10, lambda: w.stage == "ready"), (index, w.stage)
        assert w.host.commands("start_exercise")[-1] == {"slot": 0, "exercise_id": f"ex{index}",
                                                         "options": {"adapt_range": True, "difficulty_scale": 1.0}}
        assert w.run(3, lambda: w.stage == "live")
        assert w.host.best_log[-1] == "capture"
        w.complete_exercise(0.9 - 0.1 * index, {"left": 0.95, "right": 0.75} if index == 0 else None, wrapped=index == 1)
        assert w.run(2, lambda: w.stage == "result")
        assert w.host.fields["lastScore"] == pytest.approx(0.9 - 0.1 * index)
        assert w.host.best_log[-1] == "freeze"
    assert w.run(8, lambda: w.mode == "results")
    res = w.host.fields["results"]
    assert res["kind"] == "course" and res["total"] == pytest.approx(0.8) and res["count"] == 3
    assert [e["id"] for e in res["exercises"]] == ["ex0", "ex1", "ex2"] and res["balance"] == "right"
    assert {r["key"] for r in res["regions"]} == {"neck", "shoulders", "trunk"}
    attempts = w.rec.of("attempt")
    assert [(a[1], a[2]) for a in attempts] == [("ex0", "completed"), ("ex1", "completed"), ("ex2", "completed")]
    assert attempts[0][3]["score"] == pytest.approx(0.9) and attempts[0][4]["stars"] == 3
    assert w.run(15, lambda: w.mode == "survey")
    w.flow.choose("star4", 0)
    assert w.rec.of("survey") == [(4, 0)] and w.host.fields["surveyRating"] == 4
    assert w.run(3, lambda: w.mode == "goodbye")
    assert w.rec.of("end") == [("completed", "ko")]
    assert w.run(5, lambda: w.mode == "attract")
    assert ("release_players", {}) in w.host.sent
    assert {"course_start", "course_end", "exercise_complete"} <= set(w.rec.events())


def test_exercise_timeout_takes_the_summary_from_the_stop_reply():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.mode == "course" and w.stage == "live")
    w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.4, score_abs=0.4)}
    timeout = w.flow._live_timeout()
    assert w.run(timeout + 1, lambda: w.stage == "result")
    stop = [i for i, (c, _) in enumerate(w.host.sent) if c == "stop_exercise"][-1] + 1
    assert w.rec.of("attempt") == []  # waits for the reply
    w.flow.reply(stop, True, {"summary": {"0": {"exercise_id": "ex0", "score": 0.55, "score_abs": 0.5,
                                                "reps_counted": 0, "reps_total": 1}}})
    attempt = w.rec.of("attempt")[0]
    assert attempt[1:3] == ("ex0", "timeout") and attempt[3]["score"] == 0.55
    assert w.host.fields["lastScore"] == pytest.approx(0.55)


def test_live_scores_stand_in_when_no_summary_ever_comes():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.stage == "live")
    w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.7, score_abs=0.7)}
    assert w.run(w.flow._live_timeout() + 1, lambda: w.stage == "result")
    assert w.run(6, lambda: w.stage == "intro")  # the result stage ends without a reply
    attempt = w.rec.of("attempt")[0]
    assert attempt[2] == "timeout" and attempt[3] is None and attempt[4]["live_p80"] == pytest.approx(0.7)


def test_course_item_overrides_are_sent_inline_and_gates_shown():
    """An exercise the engine has not announced runs as the adjusted document inline (see the next test for the
    options path the engine prefers)."""
    lib = make_library()
    doc = {"schema": "posekiosk.exercise/1", "id": "ex1", "name": {"ko": "a", "en": "a"}, "keyframes": {},
           "timeline": [{"move": ["n", "a"], "seconds": 2}, {"hold": "a", "seconds": 10}], "repetitions": 2}
    lib.documents = {"ex1": doc}
    lib.gates = {"head_down": {"title": {"ko": "주의", "en": "Careful"}, "notice": {"ko": "천천히", "en": "Slowly"}}}
    lib.courses[0].items = [{"exercise": "ex0"}, {"exercise": "ex1", "hold_scale": 0.5, "repetitions": 1},
                            {"exercise": "ex2", "gate": "head_down"}]
    w = World(lib)
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.mode == "course")
    w.flow.choose("skip")  # skip ex0 straight from its intro
    assert w.flow.ex.exercise_id == "ex1" and w.stage == "intro"
    assert w.run(10, lambda: w.stage == "ready")
    sent = w.host.commands("start_exercise")[-1]
    assert "exercise_id" not in sent and sent["exercise"]["repetitions"] == 1
    assert sent["exercise"]["timeline"][1]["seconds"] == 5.0 and doc["timeline"][1]["seconds"] == 10  # copied
    assert w.run(3, lambda: w.stage == "live")
    w.complete_exercise()
    assert w.run(10, lambda: w.flow.ex.exercise_id == "ex2" and w.stage == "intro")
    assert w.host.fields["gate"]["title"]["ko"] == "주의" and w.flow.stage_duration == F.COURSE_INTRO_GATE_S
    skipped = [a for a in w.rec.of("attempt") if a[2] == "skipped"]
    assert [a[1] for a in skipped] == ["ex0"]


def test_course_item_overrides_travel_as_options_when_the_engine_knows_the_exercise():
    """APP_CONTRACT 7.E: the engine applies ``repetitions`` / ``hold_scale`` to its cached compile, so an exercise it
    announced in hello is started by id with options (no recompile on the engine loop)."""
    lib = make_library()
    lib.documents = {"ex1": {"id": "ex1", "timeline": [{"hold": "a", "seconds": 10}], "repetitions": 2}}
    lib.courses[0].items = [{"exercise": "ex0"}, {"exercise": "ex1", "hold_scale": 0.5, "repetitions": 1},
                            {"exercise": "ex2"}]
    w = World(lib)
    w.flow.set_hello({"library": [{"id": i, "name": {"ko": i, "en": i}} for i in ("ex0", "ex1", "ex2")]})
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.mode == "course")
    assert w.run(10, lambda: w.stage == "ready")
    first = w.host.commands("start_exercise")[-1]
    assert first["exercise_id"] == "ex0" and "repetitions" not in first["options"]
    w.flow.choose("skip")
    assert w.run(10, lambda: w.flow.ex.exercise_id == "ex1" and w.stage == "ready")
    sent = w.host.commands("start_exercise")[-1]
    assert "exercise" not in sent and sent["exercise_id"] == "ex1"
    assert sent["options"]["repetitions"] == 1 and sent["options"]["hold_scale"] == pytest.approx(0.5)
    assert sent["options"]["adapt_range"] is True


def test_quiz_every_third_exercise_through_the_games_package():
    lib = make_library(6)
    lib.courses[0].exercises = [f"ex{i}" for i in range(4)]
    games = FakeGames(quiz=True, wall=False)
    w = World(lib, games=games)
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.mode == "course")
    for index in range(3):
        assert w.run(12, lambda: w.stage == "live")
        assert w.host.fields["quizNext"] == (index == 2)
        w.complete_exercise(0.8)
        if index < 2:
            assert w.run(8, lambda: w.stage == "intro" and w.flow.ex.index == index + 1)
    assert w.run(8, lambda: w.mode == "quiz")
    spec = games.quiz_specs[0]
    assert spec["after"] == "ex2" and spec["done"] == ["ex0", "ex1", "ex2"] and spec["index"] == 0
    assert "ex0" in spec["candidates"] and spec["language"] == "ko"
    w.flow.quiz_finished({"answered": True, "correct": True, "question": "q1", "answer": "a", "seconds": 4.0})
    assert w.mode == "course" and w.flow.ex.exercise_id == "ex3" and w.stage == "intro"
    assert w.run(12, lambda: w.stage == "live")
    w.complete_exercise(0.7)
    assert w.run(8, lambda: w.mode == "results")
    assert w.host.fields["results"]["quiz"] == {"correct": 1, "total": 1}
    assert "quiz_answer" in w.rec.events()


def test_quiz_round_times_out_and_no_games_means_no_quiz():
    games = FakeGames(quiz=True, wall=False)
    games.start_quiz = lambda spec: True
    w = World(games=games)
    w.to_menu()
    w.flow.choose("course")
    for _ in range(3):
        assert w.run(20, lambda: w.stage == "live")
        w.complete_exercise()
        assert w.run(6, lambda: w.stage != "result" and w.stage != "live")
    assert w.mode == "quiz"
    assert w.run(F.QUIZ_MAX_S + 1, lambda: w.mode != "quiz")
    assert w.mode == "results" and "quiz_timeout" in w.rec.events()
    assert w.host.fields["results"]["quiz"] == {"correct": 0, "total": 1}
    # without the games package the course never stops for a quiz
    w2 = World()
    w2.to_menu()
    w2.flow.choose("course")
    for _ in range(3):
        assert w2.run(20, lambda: w2.stage == "live")
        w2.complete_exercise()
    assert w2.run(10, lambda: w2.mode == "results") and "quiz" not in w2.host.modes


def test_several_courses_are_offered_and_class_courses_are_not():
    lib = make_library(5)
    lib.courses = [Course(id="short", name={"ko": "짧게"}, exercises=["ex0", "ex1"], default=True),
                   Course(id="long", name={"ko": "길게"}, exercises=["ex2", "ex3", "ex4"]),
                   Course(id="class", name={"ko": "수업"}, exercises=["ex0", "ex4"], audience="class")]
    w = World(lib)
    w.to_menu()
    assert [c["id"] for c in w.host.fields["courseChoices"]] == ["short", "long"]
    w.flow.choose("course")
    assert w.mode == "menu" and w.stage == "courses"
    w.flow.choose("back")
    assert w.stage == "menu"
    w.flow.choose("course")
    w.flow.choose("course:long")
    assert w.mode == "notice"
    assert w.run(15, lambda: w.mode == "course")
    assert [i["id"] for i in w.host.fields["courseItems"]] == ["ex2", "ex3", "ex4"]


# --------------------------------------------------------------------------------------------------------- the duel
def _duel_world(**kw: Any) -> World:
    w = World(cfg=FlowConfig(seed=1, duel_rounds=3, **kw))
    w.to_menu()
    w.join(1, 2, x=0.4)
    w.run(0.1)  # a frame with both players reaches the flow before anyone points at a tile
    w.flow.choose("duel")
    assert w.mode == "notice"
    assert w.run(15, lambda: w.mode == "duel")
    return w


def _round(w: World, a: float, b: float) -> None:
    # verdict (2.8 s) -> intro (3 s) -> count 3-2-1 (3 s) -> the 6 s scoring window
    assert w.run(F.DUEL_VERDICT_S + F.DUEL_INTRO_S + F.DUEL_COUNT_S + 1, lambda: w.stage == "live"), w.stage
    w.runners = {0: Runner(slot=0, score_abs=a, score=a), 1: Runner(slot=1, score_abs=b, score=b)}
    assert w.run(F.DUEL_LIVE_S + 1, lambda: w.stage == "verdict")
    w.runners = {}


def test_duel_best_of_three_with_a_tie_replayed_once_then_counted_for_both():
    w = _duel_world()
    w.run(0.1)
    assert w.host.fields["roundCount"] == 3 and w.host.commands("set_players")[-1] == {"count": 2}
    first_ex = w.host.fields["exercise"]["id"]
    assert len(w.host.commands("start_exercise")) == 2 and {a["slot"] for a in w.host.commands("start_exercise")} == {0, 1}
    assert all(a["options"]["adapt_range"] is False for a in w.host.commands("start_exercise"))
    _round(w, 0.80, 0.60)  # P1 wins round 1
    assert w.host.fields["roundWinner"] == 0 and w.host.fields["wins"] == [1, 0]
    _round(w, 0.70, 0.705)  # a tie: replayed
    assert w.host.fields["roundWinner"] == 2 and w.host.fields["roundReplay"] is True
    assert w.run(4, lambda: w.stage == "intro") and w.host.fields["round"] == 2
    _round(w, 0.50, 0.51)  # tie again: counts for both
    assert w.host.fields["wins"] == [2, 1]
    assert w.run(4, lambda: w.mode == "results")  # two wins out of three: P1 is through
    res = w.host.fields["results"]
    assert res["kind"] == "duel" and res["winner"] == 0 and res["wins"] == [2, 1]
    assert [h["replay"] for h in res["rounds"]] == [False, True, False] and res["nicks"] == [[1, 2], [2, 3]]
    assert first_ex in w.flow.lib.pool("duel")
    assert len([a for a in w.rec.of("attempt") if a[4].get("duel_round")]) == 6


def test_duel_invitation_waits_ten_seconds_for_a_friend():
    w = World()
    w.to_menu()
    w.flow.choose("duel")
    assert w.mode == "menu" and w.host.fields["waitFriend"] == 10 and "invite_friend" in w.rec.events()
    assert w.run(5.2)
    assert w.host.fields["waitFriend"] == 5 and w.mode == "menu"
    assert w.run(6, lambda: w.host.fields["waitFriend"] == 0)
    assert w.host.fields["pendingMode"] == "" and w.mode == "menu"
    w.flow.choose("duel")
    w.join(1, 2, x=0.5)
    assert w.run(1, lambda: w.mode == "notice")
    assert w.flow._pending_mode == "duel"


def test_a_player_leaving_the_duel_ends_it_with_the_current_score():
    w = _duel_world()
    _round(w, 0.9, 0.1)
    w.players[1] = player(1, 2, in_zone=False)
    assert w.run(F.PAUSE_AFTER_S + 0.5, lambda: w.host.fields.get("paused") is True)
    assert w.run(F.LEAVE_END_S, lambda: w.mode == "results")
    assert w.host.fields["results"]["wins"] == [1, 0] and "left_zone" in w.rec.events()


# ---------------------------------------------------------------------------------------------------------- the wall
def test_pose_wall_run_by_the_games_package():
    games = FakeGames(quiz=False, wall=True)
    w = World(games=games)
    w.to_menu()
    w.flow.choose("wall")
    assert w.run(15, lambda: w.mode == "wall")
    assert w.stage == "games" and w.host.fields["wallSource"] == "games"
    spec = games.wall_specs[0]
    assert spec["slots"] == [0] and spec["pool"] == ["ex0", "ex1"] and "poses" in spec
    w.flow.wall_finished({"score": 900, "best_streak": 4, "passes": 9, "misses": 3})
    assert w.mode == "results"
    res = w.host.fields["results"]
    assert res["kind"] == "wall" and res["score"] == 900 and res["best"] == 4 and res["rank"] == 2
    assert [e["score"] for e in res["top"]] == [1500, 900]
    attempt = w.rec.of("attempt")[0]
    assert attempt[1] == "pose_wall" and attempt[4]["points"] == 900 and attempt[4]["nick"] == [1, 2]
    assert w.rec.of("start")[0][0] == "game"


def test_builtin_pose_wall_when_there_is_no_games_package():
    w = World()
    w.to_menu()
    w.flow.choose("wall")
    assert w.run(15, lambda: w.mode == "wall") and w.host.fields["wallSource"] == "session"
    assert w.run(4, lambda: w.stage == "wall")
    w.runners = {0: Runner(slot=0, score_abs=0.9)}
    assert w.run(F.WALL_FIRST_PERIOD_S + 1.5, lambda: w.host.fields.get("wallLast") == "pass")
    assert w.host.fields["wallScore"] == 100
    w.runners = {0: Runner(slot=0, score_abs=0.1)}
    assert w.run(40, lambda: w.mode == "results")
    res = w.host.fields["results"]
    assert res["kind"] == "wall" and res["score"] == 100 and w.host.fields["wallLives"] == 0


# ------------------------------------------------------------------------------------- leaving, idle, quit, language
def test_leaving_the_zone_pauses_the_stage_clock_and_coming_back_resumes():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.stage == "intro")
    w.players[0] = player(0, 1, in_zone=False)
    w.people = [person(1, 0, in_zone=False)]
    assert w.run(F.PAUSE_AFTER_S + 0.3, lambda: w.host.fields.get("paused") is True)
    frozen = w.flow.stage_t()
    assert w.run(3)
    assert w.flow.stage_t() == pytest.approx(frozen) and w.host.fields["leaving"] > 0 and w.stage == "intro"
    w.players[0] = player(0, 1, in_zone=True)
    assert w.run(0.2, lambda: w.host.fields.get("paused") is False)
    assert w.mode == "course"


def test_leaving_for_ten_seconds_ends_the_visit_and_released_players_are_re_engaged():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.stage == "intro")
    w.players = {}  # the engine released the player who walked away ...
    w.people = [person(1, in_zone=True)]  # ... who now stands in the zone again, not engaged
    assert w.run(F.PAUSE_AFTER_S + 2, lambda: bool(w.host.commands("engage")))
    assert w.host.commands("engage")[-1] == {"track_id": 1}
    w.people = []
    assert w.run(F.LEAVE_END_S, lambda: w.mode == "goodbye")
    assert w.rec.of("end") == [("abandoned", "ko")] and "left_zone" in w.rec.events()


def test_menu_idle_timeout_returns_to_attract():
    w = World(cfg=FlowConfig(idle_timeout_s=25.0))
    w.to_menu()
    assert w.run(24)
    assert w.mode == "menu"
    assert w.run(3, lambda: w.mode == "attract")
    assert "idle_timeout" in w.rec.events() and ("release_players", {}) in w.host.sent
    assert w.rec.of("start") == []  # no visit was started from the menu


def test_pointing_keeps_the_menu_alive():
    w = World(cfg=FlowConfig(idle_timeout_s=25.0))
    w.to_menu()
    w.players[0] = player(0, 1, cursor=True)
    assert w.run(40)
    assert w.mode == "menu"


def test_quit_from_an_exercise_ends_the_visit_as_abandoned():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.stage == "live")
    w.flow.choose("quit")
    assert w.mode == "goodbye" and w.rec.of("end") == [("abandoned", "ko")]
    assert w.host.commands("stop_exercise")
    assert w.run(5, lambda: w.mode == "attract")


def test_language_switch_is_logged_and_kept_for_the_visit():
    w = World()
    w.to_menu()
    w.flow.choose("language")
    assert w.host.lang == "en"
    assert ("event", ("language", None, {"to": "en"})) in w.rec.calls
    w.flow.choose("course")
    assert w.rec.of("start") == [("course", "en", 1)]


def test_engage_takes_the_person_in_the_zone():
    w = World()
    w.people = [person(5, in_zone=False, x=2.0, z=-1.0), person(7, in_zone=True, x=0.2)]
    w.run(0.1)
    assert w.flow.engage(-1)
    assert w.host.commands("engage") == [{"track_id": 7}]
    assert not w.flow.engage(-1)  # rate-limited
    assert w.run(1) and w.flow.engage(5)
    assert w.host.commands("engage")[-1] == {"track_id": 5}


def _to_join(w: World, *people: Person) -> None:
    w.people = list(people) or [person(1)]
    assert w.run(3, lambda: w.mode == "join")


def test_hands_free_start_engages_one_still_person_after_three_seconds():
    """A visitor who cannot raise a hand: alone on the footprints, facing the kiosk, standing still (frontend V7)."""
    w = World()
    _to_join(w, person(1, heading=0.05))
    t0 = w.t
    assert not w.run(F.STILL_START_S - 0.3, lambda: bool(w.host.commands("engage")))
    assert 0.6 < w.host.fields["stillProgress"] < 1.0 and w.host.fields["stillTrack"] == 1
    assert w.run(1.0, lambda: bool(w.host.commands("engage")))
    assert w.host.commands("engage") == [{"track_id": 1}]
    assert F.STILL_START_S - 0.1 <= w.t - t0 <= F.STILL_START_S + 0.5
    assert "still_start" in w.rec.events()
    w.join(0, 1)
    assert w.run(3, lambda: w.mode == "menu")
    assert w.host.fields["stillProgress"] == 0.0


@pytest.mark.parametrize("case", ["two_people", "moving", "passer_by", "hand_up", "turned_away", "off_the_feet"])
def test_hands_free_start_waits_for_one_still_person_on_the_footprints(case):
    w = World()
    if case == "two_people":
        _to_join(w, person(1), person(2, x=0.4))
    elif case == "hand_up":
        _to_join(w, person(1, hand_up=True))
    elif case == "turned_away":
        _to_join(w, person(1, heading=1.2))
    elif case == "off_the_feet":
        _to_join(w, person(1, x=0.8))
    else:
        _to_join(w, person(1, x=-0.6 if case == "moving" else -0.9))
    for _ in range(int(2 * F.STILL_START_S / 0.25)):
        if case == "moving":  # sways about on the footprints: 0.3 m back and forth
            w.people = [person(1, x=0.3 if w.people[0].x < 0 else -0.3)]
        elif case == "passer_by":  # walks through the zone at about 1 m/s
            w.people = [person(1, x=w.people[0].x + 0.25)]
        w.run(0.25)
    assert w.host.commands("engage") == [], case
    assert w.mode in ("join", "approach", "attract")


def test_a_friend_standing_still_joins_the_duel_hands_free():
    w = World()
    w.to_menu()
    w.flow.choose("duel")
    assert w.host.fields["waitFriend"] == 10
    w.people = [person(1, 0), person(2, x=0.6)]  # the friend steps in beside the player (the footprints are taken)
    assert w.run(F.STILL_START_S + 0.6, lambda: bool(w.host.commands("engage")))
    assert w.host.commands("engage") == [{"track_id": 2}]
    w.join(1, 2, x=0.6)
    assert w.run(2, lambda: w.mode == "notice")
    assert w.host.fields["stillProgress"] == 0.0


def _live(w: World, lib: Library | None = None) -> None:
    w.to_menu()
    w.flow.choose("course")
    assert w.run(20, lambda: w.mode == "course" and w.stage == "live")


def test_stuck_after_fifteen_seconds_without_progress_and_progress_clears_it():
    w = World()
    _live(w)
    w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.2, reps=0, leg=0)}
    assert not w.run(F.STUCK_S - 1.0, lambda: w.host.fields.get("stuck") is True)
    assert w.run(1.5, lambda: w.host.fields.get("stuck") is True)
    assert "stuck" in w.rec.events()
    w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.5, reps=0, leg=1)}  # the next leg: progress
    assert w.run(0.2, lambda: w.host.fields.get("stuck") is False)
    for _ in range(10):  # holding: credit grows (the item's live timeout is 30 s, so not too long)
        r = w.runners[0]
        w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.8, leg=1, hold_s=r.hold_s + 0.4)}
        w.run(0.4)
    assert w.host.fields.get("stuck") is False and w.stage == "live"


def test_walk_up_course_moves_on_at_nominal_plus_fifteen_seconds():
    w = World()
    _live(w)
    w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.1)}
    nominal = w.flow._nominal()
    t0 = w.t
    assert w.run(nominal + F.WALKUP_MOVE_ON_S + 1.0, lambda: w.stage == "result")
    assert nominal + F.WALKUP_MOVE_ON_S - 0.2 <= w.t - t0 < w.flow._live_timeout()
    assert "moved_on" in w.rec.events()
    assert w.host.fields["stuck"] is False and w.host.fields["movingOn"] is False


def test_class_course_waits_for_the_timeout_instead():
    lib = make_library()
    lib.courses[0].audience = "class"
    w = World(lib, FlowConfig(seed=1, course_ids=("main",)))
    _live(w)
    w.runners = {0: Runner(slot=0, exercise_id="ex0", score=0.1)}
    t0 = w.t
    assert w.run(w.flow._live_timeout() + 1.0, lambda: w.stage == "result")
    assert w.t - t0 >= w.flow._live_timeout() - 0.2
    assert w.host.fields["stuck"] is False and "moved_on" not in w.rec.events()


def test_start_exercise_reply_with_a_leg_plan_tells_of_a_turn():
    w = World()
    _live(w)
    start = [i for i, (c, _) in enumerate(w.host.sent) if c == "start_exercise"][-1] + 1
    rows = [{"kind": "move", "side": "left", "start": "n", "goal": "a", "seconds": 2.0, "returning": False,
             "facing_deg": 60.0, "facing_range_deg": [40.0, 80.0]},
            {"kind": "move", "side": "right", "start": "n", "goal": "a~m", "seconds": 2.0, "returning": False,
             "facing_deg": -60.0, "facing_range_deg": [-80.0, -40.0]}]
    w.flow.reply(start, True, {"legs": rows, "leg_count": 2})
    assert w.host.fields["legPlan"] == rows and w.host.fields["turnsHalfway"] is True
    w.flow.reply(start, True, {"legs": 2})  # an older engine (a count): ignored, already consumed anyway
    assert w.host.fields["turnsHalfway"] is True


def test_notice_body_check_hint_slows_the_progress():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    w.players[0] = player(0, 1, z=-1.2)  # nearer than the zone's near edge
    assert w.run(2)
    assert w.host.fields["bodyHint"] == "notice.too_close"
    slow = w.host.fields["stageProgress"]
    assert 0 < slow < 0.1
    w.players[0] = player(0, 1, z=-2.5)
    assert w.run(0.2, lambda: w.host.fields["bodyHint"] == "")
    assert w.run(F.NOTICE_MAX_S, lambda: w.mode == "course")


def test_notice_waits_for_the_engines_body_measurement():
    """With the engine's body_evidence the ring closes only once the body is measured (or at the longest notice)."""
    w = World()
    w.to_menu()
    w.flow.choose("course")
    w.players[0] = player(0, 1, evidence=0.1)
    assert w.run(F.NOTICE_MIN_S * 0.6)
    assert w.host.fields["stageProgress"] <= 0.1 / F.BODY_READY + 1e-3  # held back by the measurement
    for value in (0.3, 0.45, 0.62, 0.9):  # growing as the engine sees the limbs
        w.players[0] = player(0, 1, evidence=value)
        w.run(0.6)
    assert w.host.fields["bodyHint"] == ""
    assert w.run(F.NOTICE_MAX_S, lambda: w.mode == "course")
    assert "body_check_incomplete" not in w.rec.events()


def test_notice_body_measurement_that_stalls_asks_to_stand_in_view():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    w.players[0] = player(0, 1, evidence=0.2)  # the heuristics see nothing wrong, the measurement does not grow
    assert w.run(F.BODY_STALL_S - 0.5)
    assert w.host.fields["bodyHint"] == ""
    assert w.run(1.0, lambda: w.host.fields["bodyHint"] == "notice.not_visible")
    w.players[0] = player(0, 1, evidence=0.7)
    assert w.run(0.2, lambda: w.host.fields["bodyHint"] == "")
    assert w.run(F.NOTICE_MAX_S, lambda: w.mode == "course")


def test_notice_without_body_evidence_keeps_its_own_pace():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    w.players[0] = player(0, 1)  # an engine (or simulator) that does not report body_evidence
    assert w.run(F.NOTICE_MIN_S + 0.5, lambda: w.mode == "course")
    assert w.flow.body_measured() == 1.0


def test_admin_and_offline_end_a_visit():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    w.host.go("admin")
    assert w.rec.of("end") == [("admin", "ko")]
    w2 = World()
    w2.to_menu()
    w2.flow.choose("duel")
    w2.join(1, 2)
    assert w2.run(2, lambda: w2.mode == "notice")
    w2.host.go("offline")
    assert w2.rec.of("end") == [("error", "ko")]


def test_play_mode_entered_directly_waits_for_library_and_players():
    lib = make_library()
    w = World(Library(), mode="course")
    assert w.stage == "waiting"
    w.flow.set_library(lib)
    assert w.stage == "waiting"  # nobody there yet
    w.join(0, 1)
    assert w.run(1, lambda: w.stage == "intro")
    assert w.rec.of("start") == [("course", "ko", 1)]


def test_side_change_from_the_runner_is_announced():
    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.stage == "live")
    w.runners = {0: Runner(slot=0, exercise_id="ex0", side="left", kind="hold")}
    w.run(0.1)
    w.event("leg_complete", 0, exercise_id="ex0")
    assert w.host.tones[-1] == "hold"
    w.runners = {0: Runner(slot=0, exercise_id="ex0", side="right", kind="move")}
    w.run(0.1)
    assert w.host.fields["sideNotice"] == "course.side_right" and "course.side_right" in w.host.said


# ------------------------------------------------------------------------------------------------- result builders
def test_summary_formats_of_the_engine_and_the_simulator():
    s = {"exercise_id": "a", "score": 0.5, "score_abs": 0.4, "reps_total": 1}
    assert summary_of(s) == s
    assert summary_of({"summary": s, "exercise_id": "a"}) == s
    assert summary_of({"exercise_id": "a"}) is None and summary_of(None) is None


def test_result_cards():
    rows = [{"id": "a", "name": {}, "score": 0.9, "stars": 3, "region": "neck", "sides": {"left": 0.9, "right": 0.7},
             "outcome": "completed"},
            {"id": "b", "name": {}, "score": 0.0, "stars": 0, "region": "trunk", "sides": {}, "outcome": "skipped"},
            {"id": "c", "name": {}, "score": 0.5, "stars": 1, "region": "neck", "sides": {}, "outcome": "timeout"}]
    card = course_results(rows, [{"correct": True}, {"correct": False}], 200.0)
    assert card["total"] == pytest.approx(0.7) and card["stars"] == 2 and card["count"] == 2
    assert card["regions"] == [{"key": "neck", "value": 0.7}] and card["balance"] == "right"
    assert card["exercises"][1]["skipped"] and card["quiz"] == {"correct": 1, "total": 2} and card["minutes"] == 3
    assert course_results([], [], 0)["stars"] == 0
    duel = duel_results([1, 1], ["a", "b"], [{"round": 1, "means": [0.5, 0.5], "winner": 2, "replay": False}])
    assert duel["winner"] == 2 and duel["best"] == [0.5, 0.5]
    wall = wall_results(300, 2, [{"score": 500, "nick": [1, 1]}, {"score": 300, "nick": [2, 2]}], {}, [2, 2])
    assert wall["rank"] == 2 and len(wall["top"]) == 2


# ---------------------------------------------------------------------------- release -> attract sticks (defect 6)
def _release_id(w: World) -> int:
    """Message id of the last release_players (FakeHost.send returns the 1-based index of the message)."""
    return max(i + 1 for i, (c, _) in enumerate(w.host.sent) if c == "release_players")


def _engine_lets_go(w: World, tid: int = 1) -> None:
    """What the engine does with release_players: the answer, then frames without the player."""
    w.flow.reply(_release_id(w), True, {})
    w.players = {}
    w.people = [person(tid, in_zone=True)]  # still standing in the zone, no longer engaged


def test_goodbye_returns_to_attract_and_stays_while_the_frames_still_show_the_released_player():
    """Stability run 2026-11-15, defect 6: attract -> menu about 60 ms after every goodbye, because the frames still
    showed the released player until the engine had handled release_players."""
    w = World()
    w.to_menu()
    w.flow.choose("quit")
    assert w.mode == "goodbye"
    assert w.run(F.GOODBYE_S + 1, lambda: w.mode == "attract")
    # The engine has not answered yet: the frames still show player 0 engaged
    assert w.players and w.people[0].engaged
    assert not w.run(F.RELEASE_WAIT_S - 0.2, lambda: w.mode != "attract")
    _engine_lets_go(w)
    # The released visitor stays on the footprints: attract sticks for the cool-down (no approach, no join) ...
    assert not w.run(F.REENGAGE_COOLDOWN_S - F.RELEASE_WAIT_S - 0.2, lambda: w.mode != "attract")
    assert w.host.commands("engage") == []
    # ... and then the visitor is invited again like anybody else
    assert w.run(2, lambda: w.mode == "join")


def test_without_an_answer_the_release_is_believed_for_a_short_while_only():
    """An engine that never answers release_players and keeps the player engaged is believed after RELEASE_WAIT_S."""
    w = World()
    w.to_menu()
    w.flow.choose("quit")
    assert w.run(F.GOODBYE_S + 1, lambda: w.mode == "attract")
    t0 = w.t
    assert w.run(F.RELEASE_WAIT_S + 1, lambda: w.mode == "menu")
    assert w.t - t0 >= F.RELEASE_WAIT_S


def test_a_menu_idle_time_out_does_not_re_engage_the_person_who_stays():
    """Defect 6, second half: after the menu's idle time-out the visitor who simply stays was engaged again at once
    (and timed out again 45 s later, for as long as they stood there)."""
    w = World(cfg=FlowConfig(idle_timeout_s=25.0))
    w.to_menu()
    assert w.run(30, lambda: w.mode == "attract")
    assert "idle_timeout" in w.rec.events()
    assert len(w.host.commands("release_players")) == 1  # once, although attract releases on entry too
    w.run(0.2)
    _engine_lets_go(w)
    w.people = [person(1, heading=0.0)]  # standing still on the footprints, facing the kiosk, no hand raised
    assert w.run(F.REENGAGE_COOLDOWN_S + 1, lambda: w.mode == "join")
    # not started hands-free again: they were standing there all along without using the menu
    assert not w.run(3 * F.STILL_START_S, lambda: bool(w.host.commands("engage")))
    assert w.host.fields.get("stillProgress", 0.0) == 0.0
    # a raised hand still works (the engine's gesture join after its own cool-down)
    w.join(0, 1)
    assert w.run(3, lambda: w.mode == "menu")


def test_after_leaving_the_zone_the_idle_released_person_may_start_hands_free_again():
    w = World(cfg=FlowConfig(idle_timeout_s=25.0))
    w.to_menu()
    assert w.run(30, lambda: w.mode == "attract")
    w.run(0.2)
    _engine_lets_go(w)
    w.people = [person(1, in_zone=False, z=-4.0)]  # steps out of the zone ...
    w.run(F.REENGAGE_COOLDOWN_S + 0.5)
    w.people = [person(1, heading=0.0)]  # ... and back onto the footprints
    assert w.run(3, lambda: w.mode == "join")
    assert w.run(F.STILL_START_S + 1, lambda: bool(w.host.commands("engage")))


def test_a_newcomer_is_not_held_back_by_someone_elses_cool_down():
    w = World()
    w.to_menu()
    w.flow.choose("quit")
    assert w.run(F.GOODBYE_S + 1, lambda: w.mode == "attract")
    _engine_lets_go(w)
    w.people = [person(1, in_zone=False, z=-4.6), person(2, x=0.1, heading=0.0)]  # the old visitor leaves; a new one
    t0 = w.t
    assert w.run(2, lambda: w.mode == "join")
    assert w.t - t0 < 1.0
    assert w.run(F.STILL_START_S + 1, lambda: bool(w.host.commands("engage")))
    assert w.host.commands("engage")[-1] == {"track_id": 2}


def test_a_touch_engage_is_never_held_back():
    w = World()
    w.to_menu()
    w.flow.choose("quit")
    assert w.run(F.GOODBYE_S + 1, lambda: w.mode == "attract")
    _engine_lets_go(w)
    w.run(0.6)
    assert w.flow.engage(1)  # the visitor touches "start" on purpose
    assert w.host.commands("engage")[-1] == {"track_id": 1}


def test_after_a_goodbye_the_visitor_who_stays_is_not_started_hands_free():
    """Review of 2026-11-16: only the idle time-out kept a released person from the hands-free start, so a visitor
    who stayed on the footprints after a goodbye was engaged again about 6 s later (defect 6, delayed)."""
    w = World()
    w.to_menu()
    w.flow.choose("quit")
    assert w.run(F.GOODBYE_S + 1, lambda: w.mode == "attract")
    _engine_lets_go(w)
    w.people = [person(1, heading=0.0)]  # stays on the footprints, facing the kiosk, no hand raised
    assert w.run(F.REENGAGE_COOLDOWN_S + 1, lambda: w.mode == "join")  # invited, like anybody standing there
    assert not w.run(4 * F.STILL_START_S, lambda: bool(w.host.commands("engage")))
    assert w.mode == "join" and "still_start" not in w.rec.events()
    w.join(0, 1)  # a raised hand still works
    assert w.run(3, lambda: w.mode == "menu")


def test_one_missed_frame_does_not_clear_the_protection_of_a_released_person():
    """Review of 2026-11-16: one frame without the person (a presence dip, the zone edge flickering) removed them from
    the protected set for good, and they were started hands-free a few seconds later."""
    w = World(cfg=FlowConfig(idle_timeout_s=25.0))
    w.to_menu()
    assert w.run(30, lambda: w.mode == "attract")
    w.run(0.2)
    _engine_lets_go(w)
    w.people = [person(1, heading=0.0)]
    assert w.run(F.REENGAGE_COOLDOWN_S + 1, lambda: w.mode == "join")
    w.run(2.0)
    w.people = []  # one frame in which the tracker missed them
    w.run(DT)
    w.people = [person(1, in_zone=False, x=0.9, heading=0.0)]  # and one at the zone edge, just outside
    w.run(DT)
    w.people = [person(1, heading=0.0)]
    assert not w.run(3 * F.STILL_START_S, lambda: bool(w.host.commands("engage")))
    # the engine ending the track forgets it (its id never comes back); a new track is a new person
    w.flow.event("person_left", -1, {"track_id": 1}, w.t)
    assert 1 not in w.flow._no_still
