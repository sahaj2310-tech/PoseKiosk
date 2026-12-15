"""Reports: the numbers the project has to state, computed from the kiosk database.

Every function takes a :class:`~posekiosk.data.store.DataStore` and an optional date range and returns plain dictionaries
(JSON-serialisable, ready for the admin screen and for :mod:`posekiosk.data.export`). All of them work on an empty or
missing database and on partial data: a figure that cannot be computed is ``None``, a count is ``0``, and nothing
raises.

Date ranges follow :func:`posekiosk.data.schema.resolve_range` (a ``date`` means the whole local day, ``end`` inclusive for
dates and exclusive for instants) and :func:`posekiosk.data.schema.range_filter` (a range selects sessions by their start;
what belongs to a session comes with it; rows without a session are selected by their own time).

Definitions (they are repeated in the exported KPI report so that the report is self-contained):

* **Throughput.** ``fps_pipeline`` is the rate of distinct camera frames fully processed. Each ``perf_sample`` row is
  one window of about 5 s. *Median* and *1 % low* (the 1st percentile) are taken over the windows, unweighted, with
  linear interpolation between order statistics - the method of ``numpy.percentile`` and of Excel's ``PERCENTILE.INC``,
  so the figures can be reproduced from the exported CSV. The *shares of time* at or above 15 and 10 FPS and the mean
  are weighted by each window's length (``interval_s``). The KPI uses the windows in which at least one person was in
  view (all windows if the people count was never recorded) and passes when the median is at least 15 FPS and the
  1 % low is at least 10 FPS.
* **Response latency** is frame arrival at the application to presentation of the UI frame that shows that frame's
  result. Where every window carries a latency histogram the figures are percentiles of *all* presented frames of the
  period (exact to one 2 ms bin). Otherwise the median is the median of the window medians and the p95 is the 95th
  percentile of the window p95 values, which errs on the high side. The engine-side processing latency (arrival to
  result published) is reported next to it but never substituted for it.
* **Participation.** A session's participants are its participant rows, or its ``participant_count`` if it has none.
  The completion rate is sessions that ended with ``end_reason = 'completed'`` over all sessions started in the range
  (a session cut short by a crash counts as not completed). Days are local calendar days.
* **Exercise outcome.** The pass rate is passed attempts over graded attempts (those with a pass / fail verdict). The
  cannot-see rate is the share of attempts during which the kiosk had to say it could not see the person well enough
  (the attempt's own count if recorded, else ``cannot_see`` events tied to the attempt or falling inside it).
* **Satisfaction** is the mean of the 1..5 ratings, compared with the 4.5 target.
* **Reliability.** The ``perf_sample`` rows are the heartbeat. A stretch between two consecutive heartbeats is *up* if
  they are at most ``max_gap_s`` apart, the later one is healthy (camera ok, frames being processed) and no crash,
  restart or camera loss was logged in between. A longer gap is *planned* if a ``stop`` was logged in it, a *power-off*
  if it exceeds ``off_gap_s`` (the kiosk was switched off without a clean stop; not counted against uptime, but
  reported), and otherwise an *outage*. Uptime = up time / (up time + down time); the longest uninterrupted run is
  the longest unbroken sequence of up stretches. The distance between two heartbeats is measured on the machine's
  monotonic clock (``perf_sample.t_mono``) when both have it, both belong to one boot of Windows (the later one's boot
  time - wall time less monotonic stamp - is not after the earlier heartbeat) and it agrees with the wall clock to
  within ``CLOCK_STEP_MAX_S``: a step of the wall clock (a Windows time sync stepped it +28.7 s in the stability run of
  2026-11-15) is then not booked as an interruption. Otherwise (older rows, a restart of Windows) the wall clock is
  used.
"""
from __future__ import annotations

import bisect
import logging
import math
import sqlite3
import statistics
from array import array
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date, datetime, tzinfo
from typing import Any, Final, TypeVar

from . import schema
from .store import DataStore, LatencyHistogram

_log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------- targets and thresholds
TARGET_FPS: Final = 15.0  #: deck KPI: real-time processing at 15 FPS or more
FLOOR_FPS: Final = 10.0  #: deck: 10 FPS is the absolute floor
TARGET_LATENCY_MS: Final = 100.0  #: deck KPI: response latency of 100 ms or less (read as p95, see the KPI protocol)
TARGET_ACCURACY: Final = 0.90  #: deck KPI: joint recognition accuracy of 90 % or more
TARGET_PEOPLE: Final = 2  #: deck KPI: at least two people at once (duel mode)
TARGET_SATISFACTION: Final = 4.5  #: deck KPI: satisfaction of 4.5 / 5 or more
MIN_PERF_SAMPLES: Final = 120  #: windows needed before throughput / latency are judged (10 min of 5 s windows)
MIN_SURVEY_RESPONSES: Final = 10  #: answers needed before satisfaction is judged
DEFAULT_INTERVAL_S: Final = 5.0  #: assumed window length when no sample of the range recorded its own
MAX_GAP_S: Final = 20.0  #: heartbeats further apart than this are an interruption
OFF_GAP_S: Final = 1800.0  #: an interruption longer than this without a logged stop is a power-off, not an outage
#: Two heartbeats whose monotonic stamps differ from their wall-clock distance by at most this much are measured with
#: the monotonic clock (the difference is a step of the wall clock, e.g. a time sync); a larger difference means the
#: monotonic clock started over or stood still (a restart of Windows, sleep), and the wall clock is used.
CLOCK_STEP_MAX_S: Final = 600.0

PASS: Final = "pass"
FAIL: Final = "fail"
INSUFFICIENT: Final = "insufficient-data"

#: Default targets of :func:`kpi_summary`; pass a mapping with any of these keys to override.
KPI_TARGETS: Final[dict[str, float]] = {
    "throughput_fps": TARGET_FPS,
    "throughput_floor_fps": FLOOR_FPS,
    "joint_accuracy": TARGET_ACCURACY,
    "latency_ms": TARGET_LATENCY_MS,
    "simultaneous_people": float(TARGET_PEOPLE),
    "satisfaction": TARGET_SATISFACTION,
}

T = TypeVar("T")
RangeBound = datetime | date | str | None


# ------------------------------------------------------------------------------------------------------------ statistics
def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q``-th percentile (0..100) with linear interpolation between order statistics; ``None`` if empty.

    Same method as ``numpy.percentile`` (default) and Excel ``PERCENTILE.INC``.
    """
    count = len(values)
    if count == 0:
        return None
    ordered = sorted(values)
    position = (count - 1) * min(max(float(q), 0.0), 100.0) / 100.0
    lower = int(math.floor(position))
    upper = min(lower + 1, count - 1)
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))


def _mean(values: Sequence[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _stdev(values: Sequence[float]) -> float | None:
    return float(statistics.stdev(values)) if len(values) >= 2 else None


def _ratio(part: float, whole: float) -> float | None:
    return float(part) / float(whole) if whole else None


def _number(value: Any) -> float | None:
    """A finite float from a database cell, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _whole(value: Any) -> int | None:
    number = _number(value)
    return None if number is None else int(number)


# ---------------------------------------------------------------------------------------------------------- data access
class _Source:
    """Read access for one report run: one connection, one snapshot, and no exceptions from queries."""

    def __init__(self, store: DataStore | None, conn: sqlite3.Connection | None) -> None:
        self._store = store
        self._conn = conn
        if conn is not None:
            try:
                conn.execute("BEGIN")  # every query of the report sees the same state of the database
            except sqlite3.Error:
                pass

    def each(self, sql: str, params: Sequence[Any] = ()) -> Iterator[tuple[Any, ...]]:
        """Rows of a query, one at a time; simply ends early if the database cannot deliver."""
        if self._conn is None:
            return
        try:
            yield from self._conn.execute(sql, params)
        except sqlite3.Error as exc:
            if self._store is not None:
                self._store.note_read_error(exc)

    def all(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        """All rows of a query (empty on any problem)."""
        return list(self.each(sql, params))


def _run(store: DataStore, compute: Callable[[_Source], T]) -> T:
    """Run ``compute`` on a read snapshot; if anything unexpected happens, on no data at all."""
    try:
        with store.reading() as conn:
            return compute(_Source(store, conn))
    except Exception:  # noqa: BLE001 - a report must never take the admin screen down
        _log.exception("posekiosk.data: report failed; returning the empty report")
        return compute(_Source(None, None))


# ============================================================================================================ throughput
def throughput(
    store: DataStore, start: RangeBound = None, end: RangeBound = None, *, tz: tzinfo | None = None
) -> dict[str, Any]:
    """Frame-rate statistics over the performance samples of the range.

    Keys: ``samples``, ``duration_s``, ``fps_median``, ``fps_low_1pct``, ``fps_mean``, ``fps_min``, ``fps_max``,
    ``share_ge_15``, ``share_ge_10`` for all windows; the same block under ``with_people`` (at least one person in
    view) and ``with_two_or_more``; plus ``fps_camera_median``, ``processed_share`` (processed / delivered camera
    frames), ``fps_present_median``, ``people_max``, ``target_fps``, ``floor_fps``.
    """
    lo, hi = schema.resolve_range(start, end, tz)
    return _run(store, lambda src: _throughput(src, lo, hi))


def _fps_block(fps: Sequence[float], weights: Sequence[float]) -> dict[str, Any]:
    count = len(fps)
    total = float(sum(weights))
    block: dict[str, Any] = {
        "samples": count, "duration_s": total, "fps_median": _median(fps), "fps_low_1pct": percentile(fps, 1.0),
        "fps_mean": None, "fps_min": None, "fps_max": None, "share_ge_15": None, "share_ge_10": None,
    }
    if count and total > 0.0:
        block["fps_mean"] = sum(f * w for f, w in zip(fps, weights)) / total
        block["fps_min"] = float(min(fps))
        block["fps_max"] = float(max(fps))
        block["share_ge_15"] = sum(w for f, w in zip(fps, weights) if f >= TARGET_FPS) / total
        block["share_ge_10"] = sum(w for f, w in zip(fps, weights) if f >= FLOOR_FPS) / total
    return block


def _crowd(people: Any, engaged: Any) -> int:
    """People in front of the kiosk for a sample: the larger of the two counts, -1 if neither was recorded."""
    counts = [c for c in (_whole(people), _whole(engaged)) if c is not None]
    return max(counts) if counts else -1


def _throughput(src: _Source, lo: str | None, hi: str | None) -> dict[str, Any]:
    condition, params = schema.range_filter("perf_sample", lo, hi)
    fps = array("d")
    weights = array("d")
    crowd = array("i")
    camera = array("d")
    presented: list[float] = []
    for row in src.each(
        "SELECT fps_pipeline, fps_camera, interval_s, people, engaged, fps_present FROM perf_sample "
        f"WHERE {condition} ORDER BY t_utc, id", params,
    ):
        rate = _number(row[0])
        if rate is None:
            continue
        interval = _number(row[2])
        fps.append(rate)
        weights.append(interval if interval is not None and interval > 0.0 else math.nan)
        crowd.append(_crowd(row[3], row[4]))
        delivered = _number(row[1])
        camera.append(delivered if delivered is not None else math.nan)
        shown = _number(row[5])
        if shown is not None:
            presented.append(shown)
    known = [w for w in weights if not math.isnan(w)]
    fallback = statistics.median(known) if known else DEFAULT_INTERVAL_S
    for index, weight in enumerate(weights):
        if math.isnan(weight):
            weights[index] = fallback

    result = _fps_block(fps, weights)
    for key, least in (("with_people", 1), ("with_two_or_more", 2)):
        chosen = [i for i, c in enumerate(crowd) if c >= least]
        result[key] = _fps_block([fps[i] for i in chosen], [weights[i] for i in chosen])
    delivered_rows = [i for i, c in enumerate(camera) if not math.isnan(c)]
    delivered_frames = sum(camera[i] * weights[i] for i in delivered_rows)
    result["fps_camera_median"] = _median([camera[i] for i in delivered_rows])
    result["processed_share"] = _ratio(sum(fps[i] * weights[i] for i in delivered_rows), delivered_frames)
    result["fps_present_median"] = _median(presented)
    result["people_max"] = max(crowd) if len(crowd) and max(crowd) >= 0 else None
    result["target_fps"] = TARGET_FPS
    result["floor_fps"] = FLOOR_FPS
    return result


# =============================================================================================================== latency
def latency(
    store: DataStore, start: RangeBound = None, end: RangeBound = None, *, tz: tzinfo | None = None
) -> dict[str, Any]:
    """Response-latency statistics (frame arrival to presentation) over the range.

    Keys: ``samples`` (windows with presentation timing), ``frames``, ``median_ms``, ``p95_ms``, ``p99_ms``,
    ``max_ms``, ``method`` (``"histogram"`` = percentiles of all presented frames, ``"windows"`` = from per-window
    figures, ``None`` = not measured); the same block under ``with_people``; under ``handover`` the same block for
    frame arrival to the application taking the result (before drawing; the measure used before the frame swap was
    timed); ``excluded_frames`` (engine start-up frames left out of both); ``processing`` with the engine-side figures
    (``samples``, ``median_ms``, ``p95_ms``, ``stages_ms``); ``target_ms``.
    """
    lo, hi = schema.resolve_range(start, end, tz)
    return _run(store, lambda src: _latency(src, lo, hi))


class _LatencyWindows:
    """Collects the presentation-latency figures of the windows of one scope."""

    def __init__(self) -> None:
        self.samples = 0
        self.with_histogram = 0
        self.frames = 0
        self.medians: list[float] = []
        self.p95s: list[float] = []
        self.peaks: list[float] = []
        self.pooled = LatencyHistogram()

    def add(self, p50: float | None, p95: float | None, peak: float | None, frames: int | None, histogram: Any) -> None:
        window = LatencyHistogram()
        has_histogram = window.merge(histogram) and window.n > 0
        if not has_histogram and p95 is None:
            return  # this window carries no presentation timing
        self.samples += 1
        if has_histogram:
            self.with_histogram += 1
            self.pooled.merge(window)
            p50 = p50 if p50 is not None else window.percentile(50.0)
            p95 = p95 if p95 is not None else window.percentile(95.0)
            frames = frames if frames is not None else window.n
        if p50 is not None:
            self.medians.append(p50)
        if p95 is not None:
            self.p95s.append(p95)
        if peak is not None:
            self.peaks.append(peak)
        self.frames += frames or 0

    def block(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "samples": self.samples, "frames": self.frames or None, "median_ms": None, "p95_ms": None, "p99_ms": None,
            "max_ms": max(self.peaks) if self.peaks else None, "method": None,
        }
        if self.samples == 0:
            return result
        if self.with_histogram == self.samples:
            result.update(method="histogram", frames=self.pooled.n, median_ms=self.pooled.percentile(50.0),
                          p95_ms=self.pooled.percentile(95.0), p99_ms=self.pooled.percentile(99.0))
            if result["max_ms"] is None:
                result["max_ms"] = self.pooled.max_ms
        else:
            result.update(method="windows", median_ms=_median(self.medians), p95_ms=percentile(self.p95s, 95.0))
        return result


def _latency(src: _Source, lo: str | None, hi: str | None) -> dict[str, Any]:
    condition, params = schema.range_filter("perf_sample", lo, hi)
    everything = _LatencyWindows()
    with_people = _LatencyWindows()
    handover = _LatencyWindows()
    excluded = legacy = 0
    engine_p95: list[float] = []
    stages: dict[str, list[float]] = {}
    for row in src.each(
        "SELECT latency_ms_p50, latency_ms_p95, latency_ms_max, latency_n, latency_hist, ms_p95_total, stage_ms, "
        "people, engaged, handover_ms_p50, handover_ms_p95, handover_hist, latency_excluded, t_mono "
        f"FROM perf_sample WHERE {condition} ORDER BY t_utc, id", params,
    ):
        figures = (_number(row[0]), _number(row[1]), _number(row[2]), _whole(row[3]), row[4])
        everything.add(*figures)
        # A window written before schema 3 (no monotonic stamp, no hand-over figures) measured arrival -> hand-over
        # under latency_*: the earlier, lower measure (about 6 ms at the median on the live run of 2026-11-16).
        if (row[13] is None and row[9] is None and row[11] is None
                and (_number(row[0]) is not None or row[4] is not None)):
            legacy += 1
        if _crowd(row[7], row[8]) >= 1:
            with_people.add(*figures)
        handover.add(_number(row[9]), _number(row[10]), None, None, row[11])
        excluded += _whole(row[12]) or 0
        published = _number(row[5])
        if published is not None:
            engine_p95.append(published)
        per_stage = schema.loads(row[6])
        if isinstance(per_stage, Mapping):
            for name, value in per_stage.items():
                number = _number(value)
                if number is not None:
                    stages.setdefault(str(name), []).append(number)
    result = everything.block()
    result["with_people"] = with_people.block()
    # The earlier measure (arrival -> the application took the result, before drawing), reported next to the KPI.
    result["handover"] = handover.block()
    result["excluded_frames"] = excluded  # start-up frames the engine flagged ("warmup"), in neither figure
    result["handover_windows"] = legacy  # windows of the KPI figures that hold the hand-over measure (pre-schema 3)
    result["processing"] = {
        "samples": max(len(engine_p95), len(stages.get("total", ()))),
        "median_ms": _median(stages.get("total", [])),
        "p95_ms": percentile(engine_p95, 95.0),
        "stages_ms": {name: _median(values) for name, values in sorted(stages.items())},
    }
    result["target_ms"] = TARGET_LATENCY_MS
    return result


# ========================================================================================================= participation
def participation(
    store: DataStore, start: RangeBound = None, end: RangeBound = None, *, tz: tzinfo | None = None
) -> dict[str, Any]:
    """How much the kiosk was used.

    Keys: ``sessions``, ``participants``, ``completed``, ``completion_rate``, ``mean_duration_s``,
    ``median_duration_s``, ``total_duration_s``, ``max_participants``, ``sessions_with_two_or_more``, ``days_active``,
    ``sessions_per_active_day``, ``by_mode`` ``{mode: {sessions, participants, completed, completion_rate,
    mean_duration_s}}``, ``by_day`` ``[{date, sessions, participants}]`` (local days, ascending), ``by_language``,
    ``by_end_reason``.
    """
    lo, hi = schema.resolve_range(start, end, tz)
    zone = tz if tz is not None else schema.local_tz()
    return _run(store, lambda src: _participation(src, lo, hi, zone))


def _participation(src: _Source, lo: str | None, hi: str | None, zone: tzinfo) -> dict[str, Any]:
    condition, params = schema.range_filter("session", lo, hi)
    sessions = src.all(
        "SELECT started_utc, duration_s, mode, language, participant_count, end_reason, "
        "(SELECT COUNT(*) FROM participant WHERE participant.session_id = session.id) "
        f"FROM session WHERE {condition} ORDER BY started_utc, id", params,
    )
    durations: list[float] = []
    by_mode: dict[str, dict[str, Any]] = {}
    by_day: dict[str, dict[str, int]] = {}
    by_language: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    participants = completed = most = multi = 0
    for started_utc, duration_s, mode, language, declared, reason, rows in sessions:
        people = int(rows) if rows else max(0, _whole(declared) or 0)
        participants += people
        most = max(most, people)
        multi += people >= 2
        done = reason == "completed"
        completed += done
        duration = _number(duration_s)
        if duration is not None and duration >= 0.0:
            durations.append(duration)
        group = by_mode.setdefault(str(mode or "unknown"), {"sessions": 0, "participants": 0, "completed": 0, "_d": []})
        group["sessions"] += 1
        group["participants"] += people
        group["completed"] += done
        if duration is not None and duration >= 0.0:
            group["_d"].append(duration)
        moment = schema.parse_utc(started_utc)
        day = moment.astimezone(zone).date().isoformat() if moment is not None else "unknown"
        slot = by_day.setdefault(day, {"sessions": 0, "participants": 0})
        slot["sessions"] += 1
        slot["participants"] += people
        by_language[str(language or "unknown")] = by_language.get(str(language or "unknown"), 0) + 1
        by_reason[str(reason or "unknown")] = by_reason.get(str(reason or "unknown"), 0) + 1
    for group in by_mode.values():
        spans = group.pop("_d")
        group["completion_rate"] = _ratio(group["completed"], group["sessions"])
        group["mean_duration_s"] = _mean(spans)
    days = [day for day in by_day if day != "unknown"]
    return {
        "sessions": len(sessions),
        "participants": participants,
        "completed": completed,
        "completion_rate": _ratio(completed, len(sessions)),
        "mean_duration_s": _mean(durations),
        "median_duration_s": _median(durations),
        "total_duration_s": float(sum(durations)),
        "max_participants": most if sessions else None,
        "sessions_with_two_or_more": multi,
        "days_active": len(days),
        "sessions_per_active_day": _ratio(sum(by_day[d]["sessions"] for d in days), len(days)),
        "by_mode": dict(sorted(by_mode.items())),
        "by_day": [{"date": day, **by_day[day]} for day in sorted(by_day)],
        "by_language": dict(sorted(by_language.items())),
        "by_end_reason": dict(sorted(by_reason.items())),
    }


# ====================================================================================================== exercise outcome
def exercise_outcomes(
    store: DataStore, start: RangeBound = None, end: RangeBound = None, *, tz: tzinfo | None = None
) -> dict[str, Any]:
    """Results per exercise.

    Returns ``{"attempts": n, "exercises": [block, ...], "overall": block}`` with one block per ``exercise_id``
    (ascending). A block has ``exercise_id``, ``attempts``, ``graded``, ``passed``, ``pass_rate``, ``score``
    (``n``, ``mean``, ``median``, ``stdev``, ``min``, ``p25``, ``p75``, ``max``, ``histogram`` - ten counts for
    0-0.1 ... 0.9-1.0), ``mean_personal_score``, ``mean_reach``, ``mean_asymmetry``, ``mean_coverage``,
    ``cannot_see``, ``cannot_see_rate``, ``mean_duration_s``, ``mean_hold_completion``, ``outcomes``.
    """
    lo, hi = schema.resolve_range(start, end, tz)
    return _run(store, lambda src: _exercise_outcomes(src, lo, hi))


class _Attempts:
    """Accumulates the attempts of one exercise (or of all exercises)."""

    def __init__(self, exercise_id: str | None) -> None:
        self.exercise_id = exercise_id
        self.attempts = self.graded = self.passed = self.cannot_see = 0
        self.scores: list[float] = []
        self.personal: list[float] = []
        self.reach: list[float] = []
        self.asymmetry: list[float] = []
        self.coverage: list[float] = []
        self.durations: list[float] = []
        self.holds: list[float] = []
        self.outcomes: dict[str, int] = {}

    def add(self, item: Mapping[str, Any], flagged: bool) -> None:
        self.attempts += 1
        self.cannot_see += flagged
        if item["passed"] is not None:
            self.graded += 1
            self.passed += bool(item["passed"])
        for name, bucket in (("score", self.scores), ("personal_score", self.personal), ("peak_reach", self.reach),
                             ("asymmetry", self.asymmetry), ("mean_coverage", self.coverage),
                             ("duration_s", self.durations)):
            value = _number(item[name])
            if value is not None:
                bucket.append(value)
        held, required = _number(item["hold_s"]), _number(item["hold_required_s"])
        if held is not None and required is not None and required > 0.0:
            self.holds.append(min(1.0, max(0.0, held / required)))
        outcome = str(item["outcome"] or "unknown")
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1

    def block(self) -> dict[str, Any]:
        histogram = [0] * 10
        for score in self.scores:
            histogram[min(9, max(0, int(score * 10.0)))] += 1
        result: dict[str, Any] = {} if self.exercise_id is None else {"exercise_id": self.exercise_id}
        result.update({
            "attempts": self.attempts,
            "graded": self.graded,
            "passed": self.passed,
            "pass_rate": _ratio(self.passed, self.graded),
            "score": {
                "n": len(self.scores), "mean": _mean(self.scores), "median": _median(self.scores),
                "stdev": _stdev(self.scores), "min": min(self.scores) if self.scores else None,
                "p25": percentile(self.scores, 25.0), "p75": percentile(self.scores, 75.0),
                "max": max(self.scores) if self.scores else None, "histogram": histogram,
            },
            "mean_personal_score": _mean(self.personal),
            "mean_reach": _mean(self.reach),
            "mean_asymmetry": _mean(self.asymmetry),
            "mean_coverage": _mean(self.coverage),
            "cannot_see": self.cannot_see,
            "cannot_see_rate": _ratio(self.cannot_see, self.attempts),
            "mean_duration_s": _mean(self.durations),
            "mean_hold_completion": _mean(self.holds),
            "outcomes": dict(sorted(self.outcomes.items())),
        })
        return result


_ATTEMPT_FIELDS: tuple[str, ...] = (
    "id", "exercise_id", "session_id", "started_utc", "ended_utc", "duration_s", "score", "personal_score", "passed",
    "peak_reach", "asymmetry", "mean_coverage", "cannot_see_count", "outcome", "hold_s", "hold_required_s",
)


def _exercise_outcomes(src: _Source, lo: str | None, hi: str | None) -> dict[str, Any]:
    condition, params = schema.range_filter("attempt", lo, hi)
    attempts = src.all(
        f"SELECT {', '.join('a.' + name for name in _ATTEMPT_FIELDS)}, p.slot "
        f"FROM (SELECT * FROM attempt WHERE {condition}) AS a LEFT JOIN participant AS p ON p.id = a.participant_id "
        "ORDER BY a.started_utc, a.id", params,
    )
    # Where the kiosk said "cannot see": events tied to an attempt, and events that only name the session.
    condition, params = schema.range_filter("event", lo, hi)
    tied: set[str] = set()
    loose: dict[str, list[tuple[str, int | None]]] = {}
    for session_id, attempt_id, slot, t_utc in src.each(
        f"SELECT session_id, attempt_id, slot, t_utc FROM event WHERE kind = ? AND {condition}",
        [schema.EVENT_CANNOT_SEE, *params],
    ):
        if attempt_id:
            tied.add(str(attempt_id))
        elif session_id and isinstance(t_utc, str):
            loose.setdefault(str(session_id), []).append((t_utc, _whole(slot)))

    per_exercise: dict[str, _Attempts] = {}
    overall = _Attempts(None)
    for row in attempts:
        item: dict[str, Any] = dict(zip(_ATTEMPT_FIELDS, row))
        player = _whole(row[-1])
        recorded = _whole(item["cannot_see_count"])
        if recorded is not None:
            flagged = recorded > 0
        elif item["id"] in tied:
            flagged = True
        else:
            begin = item["started_utc"] or ""
            finish = item["ended_utc"] or "9999"
            flagged = any(
                begin <= moment <= finish and (slot is None or player is None or slot == player)
                for moment, slot in loose.get(str(item["session_id"]), ())
            )
        name = str(item["exercise_id"])
        per_exercise.setdefault(name, _Attempts(name)).add(item, flagged)
        overall.add(item, flagged)
    return {
        "attempts": overall.attempts,
        "exercises": [per_exercise[name].block() for name in sorted(per_exercise)],
        "overall": overall.block(),
    }


# ========================================================================================================== satisfaction
def satisfaction(
    store: DataStore,
    start: RangeBound = None,
    end: RangeBound = None,
    *,
    tz: tzinfo | None = None,
    target: float = TARGET_SATISFACTION,
) -> dict[str, Any]:
    """Satisfaction survey results.

    Keys: ``count``, ``mean``, ``median``, ``stdev``, ``ci95`` (``[low, high]`` of the mean, normal approximation,
    ``None`` below two answers), ``distribution`` ``{1: n, ..., 5: n}``, ``share_4_or_5``, ``target``,
    ``meets_target`` (``None`` without answers).
    """
    lo, hi = schema.resolve_range(start, end, tz)
    return _run(store, lambda src: _satisfaction(src, lo, hi, float(target)))


def _satisfaction(src: _Source, lo: str | None, hi: str | None, target: float) -> dict[str, Any]:
    condition, params = schema.range_filter("survey", lo, hi)
    ratings = [int(r) for (r,) in src.each(f"SELECT rating FROM survey WHERE {condition}", params)
               if isinstance(r, int) and 1 <= r <= 5]
    count = len(ratings)
    mean = _mean(ratings)
    spread = _stdev(ratings)
    interval = None
    if mean is not None and spread is not None:
        half = 1.96 * spread / math.sqrt(count)
        interval = [max(1.0, mean - half), min(5.0, mean + half)]
    return {
        "count": count,
        "mean": mean,
        "median": _median(ratings),
        "stdev": spread,
        "ci95": interval,
        "distribution": {score: ratings.count(score) for score in range(1, 6)},
        "share_4_or_5": _ratio(sum(1 for r in ratings if r >= 4), count),
        "target": target,
        "meets_target": None if mean is None else mean >= target,
    }


# =========================================================================================================== reliability
def reliability(
    store: DataStore,
    start: RangeBound = None,
    end: RangeBound = None,
    *,
    tz: tzinfo | None = None,
    max_gap_s: float = MAX_GAP_S,
    off_gap_s: float = OFF_GAP_S,
) -> dict[str, Any]:
    """Uptime and faults (see the module docstring for the definition).

    Keys: ``heartbeats``, ``first_utc``, ``last_utc``, ``operating_s``, ``up_s``, ``down_s``, ``uptime`` (fraction or
    ``None``), ``longest_run_s``, ``runs``, ``outages``, ``planned_stops``, ``power_offs``, ``starts``, ``stops``,
    ``crashes``, ``restarts``, ``camera_faults``, ``degraded``, ``data_recoveries``, ``by_component``
    ``{component: {kind: n}}``, ``max_gap_s``, ``off_gap_s``, ``clock_steps`` (heartbeat gaps that the wall clock
    alone would have booked as an interruption but the monotonic clock showed were not).
    """
    lo, hi = schema.resolve_range(start, end, tz)
    gap = max(0.0, float(max_gap_s))
    return _run(store, lambda src: _reliability(src, lo, hi, gap, max(gap, float(off_gap_s))))


# Stored timestamp -> whole milliseconds since 1970. Integer arithmetic keeps the sums of intervals exact; a
# floating-point Julian day would be off by tens of microseconds per timestamp. NULL for text that is not a time.
_EPOCH_MS_SQL = "(CAST(strftime('%s', t_utc) AS INTEGER) * 1000 + CAST(substr(t_utc, 21, 3) AS INTEGER))"


def _reliability(src: _Source, lo: str | None, hi: str | None, max_gap_s: float, off_gap_s: float) -> dict[str, Any]:
    condition, params = schema.range_filter("health", lo, hi)
    kinds: dict[str, int] = {}
    by_component: dict[str, dict[str, int]] = {}
    faults: list[int] = []
    stops: list[int] = []
    recoveries = 0
    for moment, component, kind in src.each(
        f"SELECT {_EPOCH_MS_SQL}, component, kind FROM health WHERE {condition} ORDER BY t_utc, id", params
    ):
        kind, component = str(kind), str(component)
        kinds[kind] = kinds.get(kind, 0) + 1
        group = by_component.setdefault(component, {})
        group[kind] = group.get(kind, 0) + 1
        recoveries += component == "data" and kind == "degraded"
        when = _whole(moment)
        if when is None:
            continue
        if kind in schema.HEALTH_FAULT_KINDS:
            faults.append(when)
        elif kind == "stop":
            stops.append(when)
    faults.sort()
    stops.sort()
    condition, params = schema.range_filter("event", lo, hi)
    lost_events = src.all(f"SELECT COUNT(*) FROM event WHERE kind = ? AND {condition}",
                          [schema.EVENT_CAMERA_LOST, *params])
    camera_events = int(lost_events[0][0]) if lost_events else 0

    condition, params = schema.range_filter("perf_sample", lo, hi)
    max_gap, off_gap = max_gap_s * 1000.0, off_gap_s * 1000.0
    step_max = CLOCK_STEP_MAX_S * 1000.0
    beats = 0
    first = last = None
    previous: int | None = None
    previous_mono: float | None = None
    up = down = run = longest = 0  # milliseconds
    runs = outages = planned = power_offs = clock_steps = 0
    in_run = in_outage = False
    # Rows of monotonically stamped heartbeats are taken in the order they were written (id): after the wall clock
    # stepped back, wall-time order would interleave the rows before and after the step.
    unstamped = src.all(f"SELECT COUNT(*) FROM perf_sample WHERE t_mono IS NULL AND {condition}", params)
    order = "id" if unstamped and int(unstamped[0][0] or 0) == 0 else "t_utc, id"
    for moment, stamp, fps, camera_ok, mono in src.each(
        f"SELECT {_EPOCH_MS_SQL}, t_utc, fps_pipeline, camera_ok, t_mono FROM perf_sample WHERE {condition} "
        f"ORDER BY {order}", params
    ):
        now = _whole(moment)
        if now is None:
            continue
        beats += 1
        first = stamp if first is None or stamp < first else first
        last = stamp if last is None or stamp > last else last
        now_mono = _number(mono)
        span = None if previous is None else now - previous
        # Same boot: this heartbeat's machine started (its wall time less its monotonic stamp) before the previous
        # heartbeat was written. After a restart of Windows it started later - also when the earlier boot was short
        # and the monotonic clock of the new one has already passed the old stamp (a crash loop). A forward step of
        # the wall clock larger than the previous stamp (seconds after boot) also reads as a new boot: the wall clock
        # is then used, which can only book an interruption, never hide one.
        same_boot = (previous is not None and now_mono is not None
                     and now - now_mono * 1000.0 <= previous)
        if (span is not None and same_boot and previous_mono is not None and now_mono is not None
                and now_mono >= previous_mono):
            mono_span = int(round((now_mono - previous_mono) * 1000.0))
            if abs(span - mono_span) <= step_max:  # the difference is a step of the wall clock: the monotonic is right
                if abs(span - mono_span) > max_gap:
                    clock_steps += 1
                span = mono_span
        if span is not None and span >= 0:
            rate = _number(fps)
            healthy = (camera_ok is None or bool(camera_ok)) and (rate is None or rate > 0.0)
            faulted = bisect.bisect_right(faults, now) > bisect.bisect_right(faults, previous)
            if span <= max_gap and healthy and not faulted:
                up += span
                run += span
                runs += not in_run
                in_run, in_outage = True, False
                longest = max(longest, run)
            else:
                in_run, run = False, 0
                stopped = bisect.bisect_right(stops, now) > bisect.bisect_left(stops, previous)
                if span > max_gap and stopped:
                    planned += 1
                    in_outage = False
                elif span > off_gap:
                    power_offs += 1
                    in_outage = False
                else:
                    down += span
                    outages += not in_outage
                    in_outage = True
        previous = now
        previous_mono = now_mono
    return {
        "heartbeats": beats,
        "first_utc": first,
        "last_utc": last,
        "operating_s": (up + down) / 1000.0,
        "up_s": up / 1000.0,
        "down_s": down / 1000.0,
        "uptime": _ratio(up, up + down),
        "longest_run_s": longest / 1000.0,
        "runs": runs,
        "outages": outages,
        "planned_stops": planned,
        "power_offs": power_offs,
        "starts": kinds.get("start", 0),
        "stops": kinds.get("stop", 0),
        "crashes": kinds.get("crash", 0),
        "restarts": kinds.get("restart", 0),
        "camera_faults": max(kinds.get("camera_lost", 0), camera_events),
        "degraded": kinds.get("degraded", 0),
        "data_recoveries": recoveries,
        "by_component": {name: dict(sorted(group.items())) for name, group in sorted(by_component.items())},
        "max_gap_s": max_gap_s,
        "off_gap_s": off_gap_s,
        "clock_steps": clock_steps,
    }


# ========================================================================================================== measurements
def measurements(store: DataStore, end: RangeBound = None, *, tz: tzinfo | None = None) -> dict[str, dict[str, Any]]:
    """The most recent externally measured value per key, as known at ``end`` (default: now).

    ``{key: {"value", "n", "method", "t_utc", "details"}}``. Values measured after ``end`` are ignored; there is no
    lower bound, because a validation run is usually done once, before or after the field period.
    """
    _, hi = schema.resolve_range(None, end, tz)
    return _run(store, lambda src: _measurements(src, hi))


def _measurements(src: _Source, hi: str | None) -> dict[str, dict[str, Any]]:
    condition, params = schema.range_filter("measurement", None, hi)
    latest: dict[str, dict[str, Any]] = {}
    for key, value, count, method, t_utc, details in src.each(
        f"SELECT key, value, n, method, t_utc, details FROM measurement WHERE {condition} ORDER BY t_utc, id", params
    ):
        number = _number(value)
        if number is not None:
            latest[str(key)] = {"value": number, "n": _whole(count), "method": method, "t_utc": t_utc,
                                "details": schema.loads(details)}
    return dict(sorted(latest.items()))


# =========================================================================================================== KPI summary
def kpi_summary(
    store: DataStore,
    start: RangeBound = None,
    end: RangeBound = None,
    *,
    tz: tzinfo | None = None,
    targets: Mapping[str, float] | None = None,
    min_perf_samples: int = MIN_PERF_SAMPLES,
    min_survey_responses: int = MIN_SURVEY_RESPONSES,
) -> dict[str, dict[str, Any]]:
    """The five KPIs of the company deck with measured value, target and verdict.

    Returns ``{kpi: entry}`` in the order of the deck: ``throughput_fps``, ``joint_accuracy``, ``latency_ms``,
    ``simultaneous_people``, ``satisfaction``. Each entry has

    * ``label`` and ``label_ko`` - the KPI's name in English and in the deck's Korean wording,
    * ``measured`` - the measured value or ``None``, ``unit``,
    * ``target`` and ``comparison`` (``">="`` or ``"<="``),
    * ``status`` - ``"pass"``, ``"fail"`` or ``"insufficient-data"``,
    * ``n`` - how many observations the value rests on, ``basis`` - one sentence saying what was measured,
    * ``detail`` - supporting figures (for throughput the 1 % low and the 10 FPS floor it is held against).

    A KPI is ``insufficient-data`` when nothing was measured or when there are fewer observations than
    ``min_perf_samples`` performance windows (10 minutes by default) / ``min_survey_responses`` answers. Joint
    accuracy cannot be derived from kiosk logs: it is taken from the latest ``measurement`` row with key
    ``joint_accuracy`` (recorded by the offline validation protocol) and is ``insufficient-data`` until one exists.
    """
    lo, hi = schema.resolve_range(start, end, tz)
    zone = tz if tz is not None else schema.local_tz()
    goal = {**KPI_TARGETS, **{k: float(v) for k, v in (targets or {}).items() if k in KPI_TARGETS}}

    def compute(src: _Source) -> dict[str, dict[str, Any]]:
        return _kpis(
            _throughput(src, lo, hi), _latency(src, lo, hi), _participation(src, lo, hi, zone),
            _satisfaction(src, lo, hi, goal["satisfaction"]), _measurements(src, hi), goal,
            max(1, int(min_perf_samples)), max(1, int(min_survey_responses)),
        )

    return _run(store, compute)


def _entry(
    label: str, label_ko: str, measured: float | None, unit: str, target: float, comparison: str, status: str,
    count: int, basis: str, detail: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "label": label, "label_ko": label_ko, "measured": measured, "unit": unit, "target": target,
        "comparison": comparison, "status": status, "n": count, "basis": basis, "detail": dict(detail or {}),
    }


def _kpis(
    fps: Mapping[str, Any], lat: Mapping[str, Any], people: Mapping[str, Any], survey: Mapping[str, Any],
    measured: Mapping[str, Mapping[str, Any]], goal: Mapping[str, float], min_perf: int, min_survey: int,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}

    # ---- throughput: windows with somebody in view if the people count was recorded, else all windows
    scoped = fps["with_people"]["samples"] > 0
    block = fps["with_people"] if scoped else fps
    count = int(block["samples"])
    median, low = block["fps_median"], block["fps_low_1pct"]
    if count < min_perf or median is None or low is None:
        status = INSUFFICIENT
    else:
        status = PASS if median >= goal["throughput_fps"] and low >= goal["throughput_floor_fps"] else FAIL
    result["throughput_fps"] = _entry(
        "Throughput", "실시간 처리 속도", median, "FPS", goal["throughput_fps"], ">=", status, count,
        "median of fps_pipeline over ~5 s windows " + ("with at least one person in view" if scoped else "(all windows)")
        + f"; passes only if the 1 % low is also >= {goal['throughput_floor_fps']:g} FPS",
        {
            "scope": "with_people" if scoped else "all", "fps_low_1pct": low, "floor_fps": goal["throughput_floor_fps"],
            "share_ge_15": block["share_ge_15"], "share_ge_10": block["share_ge_10"],
            "duration_s": block["duration_s"], "with_two_or_more": fps["with_two_or_more"],
        },
    )

    # ---- joint accuracy: only an offline validation run can measure it
    accuracy = measured.get(schema.MEASUREMENT_JOINT_ACCURACY)
    value: float | None = None
    if accuracy is not None:
        value = float(accuracy["value"])
        if 1.0 < value <= 100.0:
            value /= 100.0  # recorded as a percentage
        if not 0.0 <= value <= 1.0:
            value = None  # whatever was recorded, it is not an accuracy
    if accuracy is None or value is None:
        result["joint_accuracy"] = _entry(
            "Joint recognition accuracy", "관절 인식 정확도", None, "fraction", goal["joint_accuracy"], ">=",
            INSUFFICIENT, 0,
            "not derivable from kiosk logs; record the result of the offline validation protocol as a "
            f"measurement with key '{schema.MEASUREMENT_JOINT_ACCURACY}'",
        )
    else:
        result["joint_accuracy"] = _entry(
            "Joint recognition accuracy", "관절 인식 정확도", value, "fraction", goal["joint_accuracy"], ">=",
            PASS if value >= goal["joint_accuracy"] else FAIL, int(accuracy.get("n") or 0),
            f"offline validation: {accuracy.get('method') or 'method not recorded'} ({accuracy.get('t_utc')})",
            {"method": accuracy.get("method"), "measured_utc": accuracy.get("t_utc")},
        )

    # ---- response latency: frame arrival -> presentation, p95
    scoped = lat["with_people"]["samples"] > 0
    block = lat["with_people"] if scoped else lat
    count = int(block["samples"])
    p95 = block["p95_ms"]
    if count < min_perf or p95 is None:
        status = INSUFFICIENT
    else:
        status = PASS if p95 <= goal["latency_ms"] else FAIL
    if count == 0:
        engine = lat["processing"]["p95_ms"]
        basis = "presentation latency was not recorded" + (
            f"; engine-side processing p95 is {engine:.1f} ms (excludes rendering, so it is not the KPI)"
            if engine is not None else "")
    else:
        basis = "p95 of frame arrival to presentation, " + (
            "over all presented frames" if block["method"] == "histogram"
            else "as the 95th percentile of the per-window p95 values (errs high)")
    result["latency_ms"] = _entry(
        "Response latency", "응답 지연", p95, "ms", goal["latency_ms"], "<=", status, count, basis,
        {
            "scope": "with_people" if scoped else "all", "method": block["method"], "median_ms": block["median_ms"],
            "p99_ms": block["p99_ms"], "max_ms": block["max_ms"], "frames": block["frames"],
            "processing_p95_ms": lat["processing"]["p95_ms"],
        },
    )

    # ---- simultaneous people: the largest number of participants registered in one session
    sessions = int(people["sessions"])
    most = people["max_participants"]
    duels = int(people["by_mode"].get("duel", {}).get("sessions", 0))
    if sessions == 0 or most is None:
        status = INSUFFICIENT
    elif most >= goal["simultaneous_people"]:
        status = PASS
    else:
        status = FAIL if duels > 0 else INSUFFICIENT
    result["simultaneous_people"] = _entry(
        "Simultaneous people", "동시 인식 인원", None if most is None else float(most), "people",
        goal["simultaneous_people"], ">=", status, sessions,
        "largest number of participants in one session" + ("" if duels or status == PASS else "; no duel session in the range"),
        {
            "sessions_with_two_or_more": people["sessions_with_two_or_more"], "duel_sessions": duels,
            "fps_median_with_two_or_more": fps["with_two_or_more"]["fps_median"],
            "samples_with_two_or_more": fps["with_two_or_more"]["samples"],
        },
    )

    # ---- satisfaction
    count = int(survey["count"])
    mean = survey["mean"]
    if count < min_survey or mean is None:
        status = INSUFFICIENT
    else:
        status = PASS if mean >= goal["satisfaction"] else FAIL
    result["satisfaction"] = _entry(
        "User satisfaction", "참여자 만족도", mean, "/ 5", goal["satisfaction"], ">=", status, count,
        "mean of the 1-5 ratings given at the end of a session",
        {"ci95": survey["ci95"], "distribution": survey["distribution"], "share_4_or_5": survey["share_4_or_5"]},
    )
    return result


# =========================================================================================================== full report
def full_report(
    store: DataStore,
    start: RangeBound = None,
    end: RangeBound = None,
    *,
    tz: tzinfo | None = None,
    targets: Mapping[str, float] | None = None,
    min_perf_samples: int = MIN_PERF_SAMPLES,
    min_survey_responses: int = MIN_SURVEY_RESPONSES,
) -> dict[str, Any]:
    """Every report for one range, computed on one snapshot of the database.

    Keys: ``range`` (``start_utc``, ``end_utc``, ``utc_offset``), ``generated_utc``, ``schema_version``, ``criteria``
    (the thresholds the verdicts and the reliability figures were computed with), ``kpi`` (:func:`kpi_summary`),
    ``throughput``, ``latency``, ``participation``, ``exercises``, ``satisfaction``, ``reliability``,
    ``measurements``.
    """
    lo, hi = schema.resolve_range(start, end, tz)
    zone = tz if tz is not None else schema.local_tz()
    goal = {**KPI_TARGETS, **{k: float(v) for k, v in (targets or {}).items() if k in KPI_TARGETS}}
    min_perf = max(1, int(min_perf_samples))
    min_survey = max(1, int(min_survey_responses))

    def compute(src: _Source) -> dict[str, Any]:
        fps = _throughput(src, lo, hi)
        lat = _latency(src, lo, hi)
        people = _participation(src, lo, hi, zone)
        survey = _satisfaction(src, lo, hi, goal["satisfaction"])
        external = _measurements(src, hi)
        return {
            "range": {"start_utc": lo, "end_utc": hi, "utc_offset": schema.utc_offset(zone)},
            "generated_utc": store.now_utc(),
            "schema_version": schema.SCHEMA_VERSION,
            "criteria": {"min_perf_samples": min_perf, "min_survey_responses": min_survey, "max_gap_s": MAX_GAP_S,
                         "off_gap_s": OFF_GAP_S, "targets": dict(goal)},
            "kpi": _kpis(fps, lat, people, survey, external, goal, min_perf, min_survey),
            "throughput": fps,
            "latency": lat,
            "participation": people,
            "exercises": _exercise_outcomes(src, lo, hi),
            "satisfaction": survey,
            "reliability": _reliability(src, lo, hi, MAX_GAP_S, OFF_GAP_S),
            "measurements": external,
        }

    return _run(store, compute)


__all__ = [
    "TARGET_FPS", "FLOOR_FPS", "TARGET_LATENCY_MS", "TARGET_ACCURACY", "TARGET_PEOPLE", "TARGET_SATISFACTION",
    "MIN_PERF_SAMPLES", "MIN_SURVEY_RESPONSES", "DEFAULT_INTERVAL_S", "MAX_GAP_S", "OFF_GAP_S",
    "PASS", "FAIL", "INSUFFICIENT", "KPI_TARGETS",
    "percentile", "throughput", "latency", "participation", "exercise_outcomes", "satisfaction", "reliability",
    "measurements", "kpi_summary", "full_report",
]
