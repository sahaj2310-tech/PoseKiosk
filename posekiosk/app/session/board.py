"""Today's Pose Wall board, from the kiosk's database (pure Python; no Qt).

The database is the one record of Pose Wall runs (APP_CONTRACT 7.3): the visitor flow stores every run as ``attempt``
rows with ``exercise_id = "pose_wall"`` - one per player, with the run's points, best streak, passes, misses and the
two nickname indices in ``details``. The board ranks **runs**: one entry per visit (two players of one run are one
entry), runs with points only, of today's local date, after the day's last ``wall_board_reset`` event (the
administrator's reset on the Data page). A reset deletes nothing: the visits stay in the records and in the reports.

:class:`WallBoard` keeps today's entries in memory - read once from the database on a background thread, then
extended by every run the flow stores - so no screen ever queries the database on the GUI thread. The games package
reads it for its game-over card (the rank a run would get, today's top five with that run in it), the flow adds the
run and builds the results card from it, the administrator's Data page shows, exports and resets it.
"""
from __future__ import annotations

import csv
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

WALL_EXERCISE_ID = "pose_wall"
RESET_EVENT = "wall_board_reset"
TOP_N = 5
#: Ranks are announced on the cards down to this place (``#23 today`` would discourage rather than cheer).
RANK_SHOWN = 10
#: ``attempt.outcome`` of a run that ended early: stored with the visit, never on a board.
UNRANKED_OUTCOMES = frozenset({"abandoned", "skipped", "error"})
CSV_COLUMNS = ("day", "rank", "time", "score", "best_streak", "passes", "misses", "players", "nickname",
               "nick_adjective", "nick_animal", "visit")


def utc_stamp(moment: datetime | None = None) -> str:
    """A UTC time in the data store's text form (``2026-11-15T01:02:03.456Z``), so stamps compare as text."""
    try:
        from ...data.schema import utc_iso

        return utc_iso(moment)
    except Exception:  # noqa: BLE001 - the same format by hand
        moment = (moment or datetime.now(timezone.utc)).astimezone(timezone.utc)
        return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _nick(value: Any) -> list[int]:
    parts = list(value)[:2] if isinstance(value, (list, tuple)) else []
    return [_int(p) for p in parts] + [0] * (2 - len(parts))


def _local_day(stamp: str) -> date | None:
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).astimezone().date()
    except ValueError:
        return None


@dataclass(slots=True)
class BoardEntry:
    """One Pose Wall run on the board."""

    score: int
    nick: list[int]  #: adjective and animal index of the nickname (``nick.adj.*``, ``nick.animal.*``)
    t_utc: str = ""  #: when the run ended (UTC, store format)
    visit: str = ""  #: the session id of the visit ("" when unknown)
    best_streak: int = 0
    passes: int = 0
    misses: int = 0
    players: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "nick": list(self.nick), "time": self.t_utc, "visit": self.visit,
                "best_streak": self.best_streak, "passes": self.passes, "misses": self.misses, "players": self.players}


def runs_from_rows(rows: Sequence[Mapping[str, Any]], after_utc: str = "") -> list[BoardEntry]:
    """Pose Wall runs from ``attempt`` rows: one per visit (the players of one run share it), finished, with points,
    ended after ``after_utc``; in the order they ended."""
    runs: dict[str, BoardEntry] = {}
    for row in rows:
        if str(row.get("exercise_id", "")) != WALL_EXERCISE_ID:
            continue
        if str(row.get("outcome") or "completed") in UNRANKED_OUTCOMES:  # the flow ranks finished runs only
            continue
        details = row.get("details") if isinstance(row.get("details"), Mapping) else {}
        points = _int(details.get("points"), 0)
        if points <= 0:
            continue
        stamp = str(row.get("ended_utc") or row.get("started_utc") or "")
        if after_utc and stamp and stamp <= after_utc:
            continue
        visit = str(row.get("session_id") or "")
        key = visit or f"row:{row.get('id', len(runs))}"
        entry = runs.get(key)
        if entry is not None:
            entry.players = max(entry.players, 2)
            continue
        runs[key] = BoardEntry(score=points, nick=_nick(details.get("nick")), t_utc=stamp, visit=visit,
                               best_streak=_int(details.get("best_streak")), passes=_int(details.get("passes")),
                               misses=_int(details.get("misses")), players=1)
    return sorted(runs.values(), key=lambda e: e.t_utc)


def ranked(entries: Sequence[BoardEntry]) -> list[BoardEntry]:
    """Highest score first; on equal scores the earlier run stays ahead."""
    return sorted(entries, key=lambda e: (-e.score, e.t_utc))


def tag_repeats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark repeated nicknames down the board: the second run with the same nickname gets ``tag`` 2, the third 3 ...
    (shown as "#2", "#3"; 144 nicknames repeat on a busy day). The first keeps none (``tag`` 0). In place; returned."""
    seen: dict[tuple[int, ...], int] = {}
    for row in rows:
        key = tuple(_nick(row.get("nick")))
        seen[key] = seen.get(key, 0) + 1
        row["tag"] = seen[key] if seen[key] > 1 else 0
    return rows


class WallBoard:
    """Today's Pose Wall board (see the module docstring). Thread-safe; ``load`` may run on any thread."""

    def __init__(self, today: Callable[[], date] = date.today, now_utc: Callable[[], str] = utc_stamp) -> None:
        self._today = today
        self._now_utc = now_utc
        self._lock = threading.Lock()
        self._entries: list[BoardEntry] = []
        self._reset_utc = ""  #: entries that ended before this are off the board (today's last reset)
        self.loaded = False

    # ------------------------------------------------------------------ reading
    def _todays(self) -> list[BoardEntry]:
        today = self._today()
        return [e for e in self._entries if e.t_utc and _local_day(e.t_utc) == today
                and (not self._reset_utc or e.t_utc > self._reset_utc)]

    def entries(self) -> list[dict[str, Any]]:
        """Today's runs on the board, best first (``{score, nick, tag, time, visit, best_streak, ...}``; ``tag``:
        :func:`tag_repeats`)."""
        with self._lock:
            return tag_repeats([e.to_dict() for e in ranked(self._todays())])

    def top(self, n: int = TOP_N) -> list[dict[str, Any]]:
        return self.entries()[:max(0, int(n))]

    def best(self) -> int:
        with self._lock:
            return max((e.score for e in self._todays()), default=0)

    def count(self) -> int:
        with self._lock:
            return len(self._todays())

    def rank_of(self, score: int) -> int:
        """The rank (1-based) a run with ``score`` points ending now would get today; 0 for a run without points."""
        if int(score) <= 0:
            return 0
        with self._lock:
            return 1 + sum(1 for e in self._todays() if e.score >= int(score))

    def preview(self, score: int, nick: Sequence[int], n: int = TOP_N) -> list[dict[str, Any]]:
        """Today's top ``n`` as they will be once a run with ``score`` points is added (that run marked ``mine``)."""
        rows = self.entries()
        rank = self.rank_of(score)
        if rank > 0:
            rows.insert(rank - 1, {"score": int(score), "nick": _nick(nick), "time": self._now_utc(), "visit": "",
                                   "best_streak": 0, "passes": 0, "misses": 0, "players": 1, "mine": True})
        return tag_repeats(rows)[:max(0, int(n))]

    # ------------------------------------------------------------------ writing
    def add(self, score: int, nick: Sequence[int], visit: str = "", **stats: Any) -> int:
        """Put a finished run on the board; returns its rank today (0 for a run without points, which is not
        ranked). ``stats``: ``best_streak``, ``passes``, ``misses``, ``players``."""
        if int(score) <= 0:
            return 0
        entry = BoardEntry(score=int(score), nick=_nick(nick), t_utc=self._now_utc(), visit=str(visit or ""),
                           best_streak=_int(stats.get("best_streak")), passes=_int(stats.get("passes")),
                           misses=_int(stats.get("misses")), players=max(1, _int(stats.get("players"), 1)))
        with self._lock:
            if entry.visit and any(e.visit == entry.visit for e in self._entries):
                _log.debug("wall run of visit %s is already on the board", entry.visit)
            else:
                self._entries.append(entry)
            todays = ranked(self._todays())
        return next((i + 1 for i, e in enumerate(todays) if e is entry), 0)

    def reset(self, store: Any = None) -> bool:
        """Clear today's board (the administrator's reset). The runs stay in the records; ``store`` gets a
        ``wall_board_reset`` event so the board stays cleared after a restart. True when the event was stored."""
        stamp = self._now_utc()
        with self._lock:
            self._reset_utc = stamp
        if store is None:
            return False
        try:
            from ...data import EventRecord

            return bool(store.add_event(EventRecord(kind=RESET_EVENT, data={"reset_utc": stamp})))
        except Exception:  # noqa: BLE001 - the in-memory board is cleared anyway
            _log.exception("the wall board reset could not be recorded")
            return False

    def load(self, store: Any) -> None:
        """Read today's runs (after today's last reset) from ``store``; blocking - call it off the GUI thread. Runs
        added in memory meanwhile are kept."""
        today = self._today()
        resets = [str(r.get("t_utc") or "") for r in store.rows("event", today, today, where={"kind": RESET_EVENT})]
        reset = max((s for s in resets if _local_day(s) == today), default="")
        found = runs_from_rows(store.rows("attempt", today, today, where={"exercise_id": WALL_EXERCISE_ID}), reset)
        with self._lock:
            if reset > self._reset_utc:
                self._reset_utc = reset
            known = {e.visit for e in found if e.visit}
            self._entries = found + [e for e in self._entries if not e.visit or e.visit not in known]
            self.loaded = True


# ---------------------------------------------------------------------------------------------------------- export
def board_rows(store: Any, start: date | None, end: date | None) -> list[dict[str, Any]]:
    """Every Pose Wall run of the date range with its rank on its day's board (runs before that day's last reset
    keep their record but have no rank), newest day first."""
    attempts = store.rows("attempt", start, end, where={"exercise_id": WALL_EXERCISE_ID})
    resets: dict[date, str] = {}
    for r in store.rows("event", start, end, where={"kind": RESET_EVENT}):
        day = _local_day(str(r.get("t_utc") or ""))
        if day is not None:
            resets[day] = max(resets.get(day, ""), str(r.get("t_utc") or ""))
    by_day: dict[date, list[BoardEntry]] = {}
    for run in runs_from_rows(attempts):
        day = _local_day(run.t_utc)
        if day is not None:
            by_day.setdefault(day, []).append(run)
    out: list[dict[str, Any]] = []
    for day in sorted(by_day, reverse=True):
        reset = resets.get(day, "")
        on_board = ranked([e for e in by_day[day] if not reset or e.t_utc > reset])
        rank_of = {id(e): i + 1 for i, e in enumerate(on_board)}
        for e in ranked(by_day[day]):
            local = datetime.fromisoformat(e.t_utc.replace("Z", "+00:00")).astimezone()
            out.append({"day": day.isoformat(), "rank": rank_of.get(id(e), ""), "time": local.strftime("%H:%M:%S"),
                        "score": e.score, "best_streak": e.best_streak, "passes": e.passes, "misses": e.misses,
                        "players": e.players, "nick_adjective": e.nick[0], "nick_animal": e.nick[1],
                        "visit": e.visit})
    return out


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path, nickname: Callable[[list[int]], str] | None = None) -> Path:
    """Write board rows (``board_rows``) as CSV, UTF-8 with a byte-order mark (opens in Excel with Korean text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            parts = [_int(row.get("nick_adjective")), _int(row.get("nick_animal"))]
            writer.writerow(dict(row, nickname=nickname(parts) if nickname is not None else ""))
    tmp.replace(path)
    return path


__all__ = ["WALL_EXERCISE_ID", "RESET_EVENT", "TOP_N", "RANK_SHOWN", "UNRANKED_OUTCOMES", "CSV_COLUMNS", "BoardEntry",
           "WallBoard",
           "runs_from_rows", "ranked", "board_rows", "write_csv", "utc_stamp"]
