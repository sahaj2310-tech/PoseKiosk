"""Today's Pose Wall board (posekiosk.app.session.board) over a real posekiosk.data.DataStore: the database is its only source.

One entry per run (two players of one run are one entry), runs without points left out, ranks with an earlier equal
score ahead, the game-over preview of a run not stored yet, the administrator's reset (records kept, the board empty
again after a restart too) and the CSV export of every run with its place on its day's board."""
from __future__ import annotations

import csv
import time

from posekiosk.app.session.board import RESET_EVENT, WALL_EXERCISE_ID, WallBoard, board_rows, runs_from_rows, write_csv
from posekiosk.app.session.flow import Player
from posekiosk.app.session.records import VisitRecorder
from posekiosk.data import DataStore


def _store_run(store: DataStore, points: int, nick: list[int], players: int = 1) -> str:
    rec = VisitRecorder(store)
    vid = rec.start_visit("game", "ko", [Player(slot=s, track_id=10 + s) for s in range(players)])
    for slot in range(players):  # the flow stores one attempt per player of the run
        rec.attempt(slot, WALL_EXERCISE_ID, None, "completed",
                    {"points": points, "best_streak": 2, "passes": 3, "misses": 3, "nick": nick})
    rec.end_visit("completed", "ko")
    return vid


def _wait_loaded(rec: VisitRecorder, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not rec.board.loaded and time.monotonic() < deadline:
        time.sleep(0.02)
    assert rec.board.loaded


def test_runs_are_one_entry_per_visit_with_points():
    rows = [
        {"id": "a1", "session_id": "s1", "exercise_id": WALL_EXERCISE_ID, "ended_utc": "2026-11-15T01:00:00.000Z",
         "details": {"points": 400, "nick": [1, 2]}},
        {"id": "a2", "session_id": "s1", "exercise_id": WALL_EXERCISE_ID, "ended_utc": "2026-11-15T01:00:00.001Z",
         "details": {"points": 400, "nick": [1, 2]}},  # the second player of the same run
        {"id": "a3", "session_id": "s2", "exercise_id": WALL_EXERCISE_ID, "ended_utc": "2026-11-15T02:00:00.000Z",
         "details": {"points": 0, "nick": [3, 4]}},  # no points: not on the board
        {"id": "a4", "session_id": "s3", "exercise_id": "neck_side_tilt", "ended_utc": "2026-11-15T02:00:00.000Z",
         "details": {"points": 999}},
        {"id": "a5", "session_id": "s4", "exercise_id": WALL_EXERCISE_ID, "ended_utc": "2026-11-15T03:00:00.000Z",
         "details": {"points": 650, "nick": "bad"}},
        {"id": "a6", "session_id": "s5", "exercise_id": WALL_EXERCISE_ID, "ended_utc": "2026-11-15T03:30:00.000Z",
         "outcome": "abandoned", "details": {"points": 900, "nick": [5, 5]}},  # ended early: not ranked
    ]
    runs = runs_from_rows(rows)
    assert [(r.visit, r.score, r.players) for r in runs] == [("s1", 400, 2), ("s4", 650, 1)]
    assert runs[1].nick == [0, 0]
    assert [r.visit for r in runs_from_rows(rows, after_utc="2026-11-15T01:30:00.000Z")] == ["s4"]


def test_ranks_preview_and_ties():
    board = WallBoard()
    assert board.rank_of(100) == 1 and board.top() == [] and board.best() == 0
    assert board.add(300, [1, 1], visit="a") == 1
    assert board.add(500, [2, 2], visit="b") == 1
    assert board.add(300, [3, 3], visit="c") == 3  # an equal earlier score stays ahead
    assert board.add(0, [4, 4], visit="d") == 0 and board.count() == 3  # no points: not ranked
    assert [e["nick"] for e in board.top()] == [[2, 2], [1, 1], [3, 3]]
    assert board.rank_of(300) == 4 and board.rank_of(301) == 2 and board.rank_of(0) == 0
    preview = board.preview(400, [9, 9])
    assert [e["score"] for e in preview] == [500, 400, 300, 300] and preview[1]["mine"]
    assert board.count() == 3  # a preview adds nothing


def test_the_recorder_reads_today_and_keeps_runs_added_meanwhile(tmp_path):
    store = DataStore(tmp_path)
    _store_run(store, 800, [1, 2], players=2)
    _store_run(store, 650, [3, 4])
    assert store.flush(5.0)
    rec = VisitRecorder(store)
    rec.board.add(900, [5, 6], visit="live")  # a run finished while the board was loading
    rec.load_board_async()
    _wait_loaded(rec)
    board = rec.wall_board()
    assert [e["score"] for e in board] == [900, 800, 650]
    assert board[1]["players"] == 2 and board[1]["passes"] == 3
    store.close()


def test_reset_clears_today_keeps_the_records_and_survives_a_restart(tmp_path):
    store = DataStore(tmp_path)
    _store_run(store, 800, [1, 2])
    assert store.flush(5.0)
    rec = VisitRecorder(store)
    rec.load_board_async()
    _wait_loaded(rec)
    assert rec.board.count() == 1
    time.sleep(0.01)
    assert rec.reset_wall_board()
    assert rec.wall_board() == [] and rec.board.rank_of(10) == 1
    time.sleep(0.01)
    later = _store_run(store, 300, [7, 8])  # a run after the reset is on the new board
    rec.board.add(300, [7, 8], visit=later)
    assert [e["score"] for e in rec.wall_board()] == [300]
    assert store.flush(5.0)
    assert [e["kind"] for e in store.rows("event") if e["kind"] == RESET_EVENT] == [RESET_EVENT]
    assert len([a for a in store.rows("attempt") if a["exercise_id"] == WALL_EXERCISE_ID]) == 2  # nothing deleted
    restarted = VisitRecorder(store)
    restarted.load_board_async()
    _wait_loaded(restarted)
    assert [e["score"] for e in restarted.wall_board()] == [300]
    store.close()


def test_csv_export_lists_every_run_with_its_place(tmp_path):
    store = DataStore(tmp_path / "data")
    _store_run(store, 500, [1, 2])
    time.sleep(0.01)
    _store_run(store, 700, [3, 4], players=2)
    assert store.flush(5.0)
    rows = board_rows(store, None, None)
    assert [(r["rank"], r["score"], r["players"]) for r in rows] == [(1, 700, 2), (2, 500, 1)]
    path = write_csv(rows, tmp_path / "out" / "board.csv", lambda nick: f"nick {nick[0]}-{nick[1]}")
    with open(path, encoding="utf-8-sig", newline="") as fh:
        table = list(csv.DictReader(fh))
    assert [t["score"] for t in table] == ["700", "500"] and table[0]["nickname"] == "nick 3-4"
    assert set(table[0]) >= {"day", "rank", "time", "score", "best_streak", "nick_adjective", "nick_animal"}
    store.close()


def test_repeated_nicknames_are_tagged_down_the_board():
    """144 nicknames repeat on a busy day: the second run with a nickname shows "#2", the third "#3" (frontend V15);
    the game-over preview tags this run as well."""
    board = WallBoard()
    for score, nick in ((900, [1, 2]), (800, [3, 4]), (700, [1, 2]), (600, [1, 2])):
        board.add(score, nick)
    assert [e["tag"] for e in board.entries()] == [0, 0, 2, 3]
    assert [e["tag"] for e in board.top(3)] == [0, 0, 2]
    preview = board.preview(850, [3, 4], 5)
    assert [(e["score"], e["tag"]) for e in preview] == [(900, 0), (850, 0), (800, 2), (700, 2), (600, 3)]
    assert preview[1]["mine"]
