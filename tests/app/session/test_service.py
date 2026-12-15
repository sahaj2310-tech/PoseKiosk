"""The session service's seam to the games package (posekiosk.app.session.service._GamesAdapter): the QML API seen through
the flow's snake_case calls, and no body quiz while the quiz screen (owned by the games package) is not installed -
the course then goes on without quizzes instead of sending the visitor to an empty page."""
from __future__ import annotations

from posekiosk.app.session.flow import FlowConfig, VisitorFlow
from posekiosk.app.session.library import Library
from posekiosk.app.session.service import QUIZ_SCREEN, _GamesAdapter


class FakeGames:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def startQuiz(self, spec):  # noqa: N802 - the games singleton's QML API
        self.calls.append(("quiz", spec))
        return True

    def startWall(self, spec):  # noqa: N802
        self.calls.append(("wall", spec))
        return True

    def stop(self, reason=""):
        self.calls.append(("stop", reason))


def test_adapter_maps_the_qml_api(tmp_path):
    screen = tmp_path / "QuizScreen.qml"
    screen.write_text("import QtQuick\nItem {}\n", encoding="utf-8")
    games = FakeGames()
    a = _GamesAdapter(games, screen)
    assert a.start_quiz({"slot": 0}) is True and a.start_wall({"players": [0]}) is True
    a.stop("quit")
    assert [c[0] for c in games.calls] == ["quiz", "wall", "stop"]


def test_no_quiz_without_its_screen(tmp_path):
    a = _GamesAdapter(FakeGames(), tmp_path / "QuizScreen.qml")
    assert not hasattr(a, "start_quiz")
    assert callable(a.start_wall) and callable(a.stop)  # the Pose Wall has its own screen


def test_flow_skips_the_quiz_when_games_cannot_show_it(tmp_path):
    class Host:
        def __init__(self) -> None:
            self.adapter = _GamesAdapter(FakeGames(), tmp_path / "missing.qml")

        def games(self):
            return self.adapter

        def __getattr__(self, name):  # every other FlowHost call is a no-op here
            return lambda *a, **k: None

    flow = VisitorFlow(Host(), Library(), FlowConfig(quiz_every=1))
    assert flow._quiz_due(0) is False and flow._quiz_due(2) is False


def test_quiz_screen_path_points_at_the_screens_folder():
    assert QUIZ_SCREEN.parent.name == "screens" and (QUIZ_SCREEN.parent / "CourseScreen.qml").is_file()
