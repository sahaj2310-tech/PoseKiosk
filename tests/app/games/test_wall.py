"""Pose Wall rules (posekiosk.app.games.wall), pure Python: timing and speed-up, the judging window, passes and crashes,
lives, streak multipliers, two players and the run summary (today's board: tests/app/session/test_board.py)."""
from __future__ import annotations

import random

import pytest

from posekiosk.app.games.wall import WallConfig, WallGame, WallPose, plan_poses

POSES = [WallPose("star_stretch", "star", {"x": 1}, {"ko": "별", "en": "Star"}),
         WallPose("overhead_reach", "up", {"x": 2}, {"ko": "위로", "en": "Up"}),
         WallPose("standing_side_bend", "left", {"x": 3}, {"ko": "옆", "en": "Side"}),
         WallPose("standing_side_bend", "left", {"x": 3}, {"ko": "옆", "en": "Side"}, mirror=True)]
DT = 0.05


def run_wall(game: WallGame, t: float, score_of, until: str = "result") -> tuple[float, list]:
    """Advance in DT steps with ``score_of(t_in_wall, slot)`` until an event of kind ``until``; returns time and all
    events."""
    events = []
    for _ in range(100000):
        t += DT
        r = game.current
        local = t - r.started if r is not None else 0.0
        scores = {s: score_of(local, s) for s in game.slots}
        evs = game.update(t, scores)
        events += evs
        kinds = {e.kind for e in evs}
        if until in kinds or (until == "result" and kinds & {"pass", "crash"}):
            return t, events
    raise AssertionError(f"no {until} event")


def started(slots=(0,), cfg: WallConfig | None = None, seed: int = 1) -> tuple[WallGame, float]:
    g = WallGame(slots, POSES, cfg or WallConfig(), seed=seed)
    g.start(0.0)
    t = 0.0
    while g.phase == "intro":
        t += DT
        g.update(t, {})
    return g, t


def test_config_period_speeds_up_to_the_floor_and_multiplier_steps():
    cfg = WallConfig()
    periods = [cfg.period(i) for i in range(40)]
    assert periods[0] == pytest.approx(cfg.first_period_s)
    assert all(b <= a for a, b in zip(periods, periods[1:]))
    assert periods[1] == pytest.approx(cfg.first_period_s * cfg.speedup)
    assert min(periods) == pytest.approx(cfg.min_period_s)
    assert [cfg.multiplier(s) for s in (1, 2, 3, 4, 6, 7, 10, 13, 99)] == [1, 1, 1, 2, 2, 3, 4, 5, 5]


def test_plan_never_repeats_a_pose_or_exercise_back_to_back():
    plan = plan_poses(POSES, 60, random.Random(3))
    assert len(plan) == 60
    for a, b in zip(plan, plan[1:]):
        assert a.id != b.id and a.exercise != b.exercise
    assert {p.id for p in plan} == {p.id for p in POSES}
    assert plan_poses(POSES[:1], 5, random.Random(0)) == [POSES[0]] * 5
    assert plan_poses([], 5, random.Random(0)) == []


def test_intro_then_the_first_wall_with_progress_and_judging_window():
    cfg = WallConfig()
    g = WallGame([0], POSES, cfg, seed=2)
    g.start(10.0)
    assert g.update(10.0 + cfg.intro_s - 0.01, {}) == [] and g.phase == "intro"
    ev = g.update(10.0 + cfg.intro_s + 0.01, {})
    assert [e.kind for e in ev] == ["wall"] and g.phase == "approach" and g.index == 0
    t0 = g.current.started
    g.update(t0 + cfg.first_period_s / 2, {0: 1.0})
    assert g.progress() == pytest.approx(0.5, abs=0.01)
    assert not g.judging() and g.current.samples == {}  # scores before the window are not judged
    ev = g.update(t0 + cfg.first_period_s - cfg.judge_s + 0.01, {0: 1.0})
    assert [e.kind for e in ev] == ["judge"] and g.judging()
    assert 0.0 <= g.judge_progress() < 0.05
    ev = g.update(t0 + cfg.first_period_s - 0.3, {0: 1.0})
    assert ev == []  # the window is announced once


def test_a_held_pose_passes_and_scores_with_the_perfect_bonus():
    g, t = started()
    t, events = run_wall(g, t, lambda local, s: 0.9)
    kinds = [e.kind for e in events]
    assert kinds[-1] == "pass" and "judge" in kinds
    assert g.score == 150 and g.streak == 1 and g.passes == 1 and g.lives == 3
    assert g.last["perfect"] and g.last["points"] == 150 and g.phase == "result"


def test_only_the_judging_window_counts():
    cfg = WallConfig()
    g, t = started(cfg=cfg)
    # Perfect during the approach, out of the pose when the wall arrives: a crash.
    t, events = run_wall(g, t, lambda local, s: 1.0 if local < g.current.period - cfg.judge_s else 0.2)
    assert events[-1].kind == "crash" and g.lives == 2 and g.score == 0 and g.streak == 0
    # Late into the pose, held through the window: a pass.
    t += cfg.result_s + DT
    g.update(t, {})
    assert g.phase == "approach" and g.index == 1
    t, events = run_wall(g, t, lambda local, s: 0.0 if local < g.current.period - cfg.judge_s else 0.7)
    assert events[-1].kind == "pass" and g.score == 100


def test_an_unseen_player_does_not_fit_through():
    g, t = started()
    for _ in range(10000):
        t += DT
        evs = g.update(t, {0: 0.95}, {0: False})
        if any(e.kind in ("pass", "crash") for e in evs):
            break
    assert g.last and not g.last["passed"] and g.lives == 2


def test_three_crashes_end_the_run_with_a_summary():
    cfg = WallConfig()
    g, t = started(cfg=cfg)
    events = []
    while g.phase != "done":
        t, evs = run_wall(g, t, lambda local, s: 0.1, until="done" if g.lives == 0 else "result")
        events += evs
        if g.phase == "result":
            for _ in range(int(cfg.result_s / DT) + 2):
                t += DT
                events += g.update(t, {})
                if g.phase != "result":
                    break
    kinds = [e.kind for e in events]
    assert kinds.count("crash") == 3 and kinds.count("gameover") == 1 and kinds[-1] == "done"
    s = g.result
    assert s["kind"] == "wall" and s["misses"] == 3 and s["passes"] == 0 and s["walls"] == 3 and s["score"] == 0
    assert len(s["rounds"]) == 3 and all(not r["passed"] for r in s["rounds"])


def test_streaks_multiply_points_and_walls_get_faster():
    cfg = WallConfig()
    g, t = started(cfg=cfg)
    gained = []
    periods = []
    for i in range(7):
        periods.append(g.current.period)
        before = g.score
        t, _ = run_wall(g, t, lambda local, s: 0.7)  # a pass without the perfect bonus
        gained.append(g.score - before)
        t += cfg.result_s + DT
        g.update(t, {})
    assert gained == [100, 100, 100, 200, 200, 200, 300]
    assert g.best_streak == 7 and g.multiplier == 3
    assert all(b < a for a, b in zip(periods, periods[1:]))


def test_two_players_share_lives_but_each_fitting_player_scores():
    g, t = started(slots=(1, 0))
    assert g.slots == (0, 1)
    t, events = run_wall(g, t, lambda local, s: 0.9 if s == 0 else 0.2)
    last = events[-1]
    assert last.kind == "crash" and g.lives == 2 and g.streak == 0
    assert g.score == 150 and last.data["fits"] == {0: True, 1: False}
    assert g.slot_passes == {0: 1, 1: 0}


def test_abort_returns_an_aborted_summary():
    g, t = started()
    s = g.abort()
    assert s["aborted"] and g.phase == "done" and s["walls"] == 1


# --------------------------------------------------------------------------------------- the wall item, per player
def _standing(cx: float, top: float = 60.0, h: float = 420.0):
    """Landmarks of a person standing at image x ``cx`` (image px), every landmark seen."""
    import numpy as np

    from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS

    xy = np.zeros((NUM_LANDMARKS, 2), np.float32)
    rel = {"head_top": (0.0, 0.0), "nose": (0.0, 0.08), "l_ear": (0.04, 0.07), "r_ear": (-0.04, 0.07),
           "l_shoulder": (0.11, 0.18), "r_shoulder": (-0.11, 0.18), "l_elbow": (0.14, 0.33),
           "r_elbow": (-0.14, 0.33), "l_wrist": (0.15, 0.46), "r_wrist": (-0.15, 0.46), "l_hip": (0.07, 0.52),
           "r_hip": (-0.07, 0.52), "l_knee": (0.07, 0.75), "r_knee": (-0.07, 0.75), "l_ankle": (0.07, 0.97),
           "r_ankle": (-0.07, 0.97)}
    centre = np.array([cx, top + 0.5 * h], np.float32)
    for name, idx in LANDMARK_INDEX.items():
        dx, dy = rel.get(name, (0.0, 0.5))
        xy[idx] = (cx + dx * h, top + dy * h)
    xy[np.all(xy == 0, axis=1)] = centre
    return xy, np.ones(NUM_LANDMARKS, np.float32)


class _Openings:
    """Stands in for the Games service: two players' openings (P1 at image x 300, P2 at 660)."""

    def __init__(self) -> None:
        self.openings_version = 1
        self._o = {0: _standing(300.0), 1: _standing(660.0)}

    def openings(self):
        return dict(self._o)


def test_a_cell_wall_has_only_its_players_opening():
    """Per-player cells (frontend V3): the wall of a cell draws the opening of that cell's player only; slot -1 (a
    shared picture) draws both."""
    from posekiosk.app.games.items import field_for

    games = _Openings()
    rect = (0.0, 0.0, 960.0, 540.0)
    both = field_for(games, rect, (960.0, 540.0), False, 12.0, -1)
    one = field_for(games, rect, (960.0, 540.0), False, 12.0, 0)
    two = field_for(games, rect, (960.0, 540.0), False, 12.0, 1)
    assert both.count == 2 and one.count == 1 and two.count == 1
    assert abs(float(one.centre[0]) - 300.0) < 25.0 and abs(float(two.centre[0]) - 660.0) < 25.0
    assert set(both.owner.tolist()) == {0, 1} and set(one.owner.tolist()) == {0}
    assert field_for(games, rect, (960.0, 540.0), False, 12.0, 0) is one  # cached per slot


def test_the_wall_item_builds_once_per_opening_and_mapping():
    """PoseWallItem rebuilds when its openings, its mapping or its size change - not for a property set to the value
    it has, and not while it is hidden (frontend V3, the wall's arrival frame)."""
    from PySide6.QtCore import QRectF
    from PySide6.QtQuick import QQuickWindow

    from posekiosk.app.games import service as svc
    from posekiosk.app.games.items import PoseWallItem

    from .. import qt_app, spin

    qt_app()
    window = QQuickWindow()
    window.resize(600, 800)
    window.show()
    fake = _Openings()

    from PySide6.QtCore import QObject, Signal

    class FakeGames(QObject):  # what PoseWallItem asks for: an openingsChanged signal and the openings
        openingsChanged = Signal()

        def __init__(self):
            super().__init__()
            self.openings_version = 1

        def openings(self):
            return fake.openings()

    games = FakeGames()
    old_instance = svc.Games.instance
    svc.Games.instance = classmethod(lambda cls: games)
    try:
        item = PoseWallItem(window.contentItem())
        item.setProperty("part", "rim")
        item.setProperty("slot", 1)
        item.setWidth(480)
        item.setHeight(270)
        item.setProperty("sourceRect", QRectF(0, 0, 960, 540))
        spin(0.3)
        base = item.build_count
        assert base >= 1 and item.property("slot") == 1
        item.setProperty("sourceRect", QRectF(0, 0, 960, 540))  # the same mapping: nothing to do
        item.setProperty("slot", 1)
        spin(0.2)
        assert item.build_count == base
        games.openings_version = 2  # a new wall: its opening
        games.openingsChanged.emit()
        spin(0.2)
        assert item.build_count == base + 1
        item.setWidth(500)  # the cell changed size: one more
        spin(0.2)
        assert item.build_count == base + 2
        item.setVisible(False)  # a hidden part (the glow, the cracks at opacity 0) builds nothing ...
        games.openings_version = 3
        games.openingsChanged.emit()
        spin(0.2)
        assert item.build_count == base + 2
        item.setVisible(True)  # ... until it is shown
        spin(0.2)
        assert item.build_count == base + 3
        item._release()  # the release hook lets go of the service: no more rebuilds for it
        games.openings_version = 4
        games.openingsChanged.emit()
        spin(0.2)
        assert item.build_count == base + 3
    finally:
        svc.Games.instance = old_instance
        window.close()
