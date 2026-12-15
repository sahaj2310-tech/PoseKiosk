"""Data & reports against a seeded data store: the KPI page's rows (pass / fail / insufficient data, against the deck
targets), the visits summary, ranges, export, purge, and the log tails of the dashboard and diagnostics."""
from __future__ import annotations

import json
from datetime import date

import pytest

from posekiosk.app.admin import data as D
from posekiosk.data import DataStore, reports
from tests.data import KST, RANGE, fill_reference_data


@pytest.fixture()
def store(tmp_path):
    s = DataStore(tmp_path / "data")
    fill_reference_data(s)
    s.flush()
    yield s
    s.close()


def test_kpi_rows_follow_the_report_and_the_deck_targets(store):
    rows = D.kpi_rows(store, date.fromisoformat(RANGE[0]), date.fromisoformat(RANGE[1]), tz=KST)
    assert [r["key"] for r in rows] == list(D.KPI_ORDER)
    summary = reports.kpi_summary(store, RANGE[0], RANGE[1], tz=KST)
    for row in rows:
        entry = summary[row["key"]]
        assert row["status"] == D.STATUS_MAP[entry["status"]]
        assert row["target"] == entry["target"] and row["comparison"] == entry["comparison"]
        assert row["n"] == entry["n"] and row["labelKey"] == f"admin.data.kpi.{row['key']}"
    by = {r["key"]: r for r in rows}
    # ten 5 s windows are far fewer than the 120 the verdict needs; five answers fewer than ten
    assert by["throughput_fps"]["status"] == "insufficient"
    assert by["satisfaction"]["status"] == "insufficient" and by["satisfaction"]["display"] != "-"
    assert by["joint_accuracy"]["status"] in ("pass", "fail", "insufficient")
    assert by["simultaneous_people"]["status"] == "pass" and by["simultaneous_people"]["display"] == "2"
    assert by["latency_ms"]["comparison"] == "<="
    # with the evidence threshold lowered the same data gives verdicts
    judged = {r["key"]: r for r in D.kpi_rows(store, date.fromisoformat(RANGE[0]), date.fromisoformat(RANGE[1]),
                                               tz=KST, min_perf_samples=5, min_survey_responses=3)}
    assert judged["throughput_fps"]["status"] in ("pass", "fail")
    assert judged["satisfaction"]["status"] == "fail"  # mean 4.4 < 4.5
    assert judged["satisfaction"]["display"] == "4.40"
    json.dumps(rows)  # plain data for QML


def test_gauge_and_formatting():
    assert D.gauge(15.0, 15.0, ">=") == pytest.approx(0.75)
    assert D.gauge(30.0, 15.0, ">=") == 1.0
    assert D.gauge(None, 15.0, ">=") == -1.0
    assert D.gauge(50.0, 100.0, "<=") == pytest.approx(1.0)  # half the latency budget used: full bar
    assert D.gauge(100.0, 100.0, "<=") == pytest.approx(0.75)
    assert D.gauge(250.0, 100.0, "<=") == 0.0
    assert D.format_value("joint_accuracy", 0.912) == "91.2" and D.format_value("latency_ms", 87.6) == "88"
    assert D.format_value("throughput_fps", float("nan")) == "-"


def test_ranges():
    today = date(2026, 11, 14)
    assert D.resolve_range("today", today=today) == (today, today, "")
    assert D.resolve_range("week", today=today)[0] == date(2026, 11, 8)
    assert D.resolve_range("month", today=today)[0] == date(2026, 10, 16)
    assert D.resolve_range("all", today=today) == (None, None, "")
    assert D.resolve_range("custom", "2026/11/01", "2026.11.30", today=today) == (date(2026, 11, 1),
                                                                                  date(2026, 11, 30), "")
    assert D.resolve_range("custom", "11-01", "", today=today)[2] == "admin.data.err.date_format"
    assert D.resolve_range("custom", "2026-11-30", "2026-11-01", today=today)[2] == "admin.data.err.date_order"


def test_visits_summary_and_today(store):
    s = D.participation_summary(store, date.fromisoformat(RANGE[0]), date.fromisoformat(RANGE[1]), tz=KST)
    assert s["sessions"] == 4 and s["surveyCount"] == 5 and s["surveyMean"] == pytest.approx(4.4)
    assert s["byMode"]["course"] == 2 and s["distribution"]["5"] == 3
    day = D.today_counts(store, today=date(2026, 11, 10), tz=KST)
    assert day["sessions"] == 2


def test_export_and_purge(store):
    result = D.export(store, date.fromisoformat(RANGE[0]), date.fromisoformat(RANGE[1]), tz=KST)
    assert result["ok"] and result["files"] > 5 and result["rows"] > 0
    from pathlib import Path

    folder = Path(result["folder"])
    assert (folder / "kpi_report.md").is_file() and (folder / "session.csv").is_file()
    assert D.table_counts(store)["session"] == 5
    purged = D.purge(store, 3650.0)  # nothing is ten years old: the purge runs and removes nothing
    assert purged["ok"] and D.table_counts(store)["session"] == 5
    wiped = D.wipe(store)
    assert wiped["ok"] and wiped["rows"] > 0 and D.table_counts(store)["session"] == 0


def test_pose_wall_board_on_the_data_page(tmp_path):
    """The Data page shows today's Pose Wall board as visitors see it (the session's board, fed by the database),
    exports every run of the period as CSV and resets today's board without deleting a record."""
    import csv
    import time
    from pathlib import Path

    from tests.app import qt_app, spin

    from posekiosk.app.admin.models import DataPage
    from posekiosk.app.admin.qtstate import Jobs
    from posekiosk.app.session.board import WALL_EXERCISE_ID
    from posekiosk.app.session.flow import Player
    from posekiosk.app.session.records import VisitRecorder

    qt_app()
    store = DataStore(tmp_path / "data")
    session = VisitRecorder(store)
    for points, nick in ((400, [1, 2]), (900, [3, 4])):
        session.start_visit("game", "ko", [Player(slot=0, track_id=1)])
        session.add_wall_score(points, nick, best_streak=2, passes=4, misses=3, players=1)
        session.attempt(0, WALL_EXERCISE_ID, None, "completed", {"points": points, "nick": nick, "best_streak": 2})
        session.end_visit("completed", "ko")
        time.sleep(0.01)
    assert store.flush(5.0)

    class Hub:
        config = None
        paths = None

        def __init__(self) -> None:
            self.jobs = Jobs()
            self.notes: list[str] = []

        def store(self):
            return store

        def wall_board(self):
            return session.board

        def notify(self, key, args=None, tone="info"):
            self.notes.append(key)

        def tr(self, key, args=None, language=None):
            return f"{key}:{(args or {}).get('adj', '')}{(args or {}).get('animal', '')}"

    hub = Hub()
    page = DataPage(hub)
    page.refreshWall()
    assert [e["score"] for e in page.wallTop] == [900, 400] and page.wallRuns == 2
    page.setRange("today")
    page.exportWallCsv()
    assert spin(10.0, lambda: not page.wallBusy and page.wallResult.get("ok"))
    path = Path(page.wallResult["path"])
    assert path.is_file() and path.parent == Path(store.exports_dir)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["rank"], r["score"]) for r in rows] == [("1", "900"), ("2", "400")]
    assert rows[0]["nickname"].startswith("nick.format:") and "admin.data.msg.wall_exported" in hub.notes
    page.resetWallBoard()
    assert page.wallTop == [] and page.wallRuns == 0 and session.wall_board() == []
    assert "admin.data.msg.wall_reset" in hub.notes
    assert store.flush(5.0)
    assert len([a for a in store.rows("attempt") if a["exercise_id"] == WALL_EXERCISE_ID]) == 2  # records kept
    hub.jobs.wait(10.0)
    hub.jobs.close()
    store.close()


def test_log_tails(tmp_path):
    log = tmp_path / "log"
    log.mkdir()
    lines = [json.dumps({"t_utc": "2026-11-14T01:00:00.000Z", "component": "engine", "kind": "start"}),
             "not json",
             json.dumps({"t_utc": "2026-11-14T01:05:00.000Z", "component": "camera", "kind": "camera_lost",
                         "reason": "USB reset"})]
    (log / "health.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tail = D.health_tail(log, None, 8)
    assert [t["kind"] for t in tail] == ["camera_lost", "start"]  # newest first
    assert tail[0]["bad"] and tail[0]["detail"] == "USB reset" and not tail[1]["bad"]
    assert D.health_tail(tmp_path / "missing", None) == []
    big = tmp_path / "app.log"
    big.write_text("".join(f"2026-11-14 10:00:{i % 60:02d}.000 INFO posekiosk.app: line {i}\n" for i in range(5000)),
                   encoding="utf-8")
    last = D.tail_lines(big, 3)
    assert last[-1].endswith("line 4999") and len(last) == 3
    parsed = D.parse_log_line(last[-1])
    assert parsed["level"] == "INFO" and parsed["source"] == "posekiosk.app" and parsed["message"] == "line 4999"
    ring = D.LogRing(3)
    for i in range(5):
        ring.add({"level": "warning", "source": "pose", "message": f"m{i}"})
    assert len(ring) == 3 and ring.items()[-1]["message"] == "m4" and ring.items()[0]["level"] == "WARNING"
