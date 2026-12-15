"""Exports: every table as CSV for a date range, plus a self-contained Markdown KPI report.

:func:`export` writes one folder ``<data root>/exports/<YYYYMMDD-HHMMSS>/`` (local time) containing

* ``<table>.csv`` for every table of the schema - UTF-8 **with BOM**, so Excel opens Korean text correctly; JSON
  columns are written as JSON text; binary trace arrays are left out of ``trace.csv`` and written as numbers to
  ``trace_frames.csv`` (one row per stored frame: ``x<i>``, ``y<i>``, ``c<i>`` per landmark);
* ``columns.csv`` - the data dictionary (table, column, type, description);
* ``kpi_report.md`` - the KPI report with its definitions, readable without any other document;
* ``manifest.json`` - range, schema version and row counts.

The date range follows the same rule as the reports (:func:`posekiosk.data.schema.range_filter`): sessions are selected
by their start time and bring everything that belongs to them, so an export never contains half a session.

Nothing here raises: problems are collected in :attr:`ExportResult.errors` and logged. Exports contain visitor-derived
data; they live inside the data root, are removed by the retention purge when they are older than the retention
period, and by ``DataStore.wipe_participant_data``.

Text cells that begin with ``=``, ``+``, ``-`` or ``@`` are prefixed with an apostrophe so that a spreadsheet program
does not execute them as formulas (numbers are unaffected).
"""
from __future__ import annotations

import csv
import json
import logging
import math
import sqlite3
import sys
from array import array
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

from . import reports, schema
from .store import DataStore

_log = logging.getLogger(__name__)

REPORT_FILENAME = "kpi_report.md"
MANIFEST_FILENAME = "manifest.json"
DICTIONARY_FILENAME = "columns.csv"
TRACE_FRAMES_FILENAME = "trace_frames.csv"

_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
RangeBound = datetime | date | str | None


@dataclass(slots=True)
class ExportResult:
    """What an export produced."""

    directory: Path | None = None  #: the export folder, ``None`` if it could not be created
    files: dict[str, int] = field(default_factory=dict)  #: CSV file name -> number of data rows
    report: Path | None = None  #: the Markdown KPI report
    errors: list[str] = field(default_factory=list)  #: what went wrong, if anything

    @property
    def ok(self) -> bool:
        """True if the folder exists and nothing went wrong."""
        return self.directory is not None and not self.errors


# ================================================================================================================ export
def export(
    store: DataStore,
    start: RangeBound = None,
    end: RangeBound = None,
    *,
    tz: tzinfo | None = None,
    now: datetime | None = None,
) -> ExportResult:
    """Write the CSV files, the data dictionary, the KPI report and the manifest for a date range.

    ``start`` / ``end`` as in :func:`posekiosk.data.schema.resolve_range` (dates are whole local days, both inclusive).
    ``tz`` is the zone that defines "day" and in which the report shows times (default: the machine's zone); ``now``
    names the folder (default: the current local time). Never raises; see :class:`ExportResult`.
    """
    result = ExportResult()
    try:
        zone = tz if tz is not None else schema.local_tz()
        lo, hi = schema.resolve_range(start, end, zone)
        moment = now if now is not None else datetime.now(zone)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=zone)
        folder = _new_folder(store.exports_dir, moment.astimezone(zone))
    except Exception as exc:  # noqa: BLE001 - never raise into the admin screen
        _log.exception("posekiosk.data: export could not start")
        result.errors.append(f"could not create the export folder: {exc}")
        return result
    result.directory = folder

    try:
        with store.reading() as conn:
            if conn is not None:
                try:
                    conn.execute("BEGIN")  # one snapshot for all tables
                except sqlite3.Error:
                    pass
            for table in schema.TABLES:
                _guarded(result, f"{table}.csv", lambda t=table: _write_table(conn, t, lo, hi, folder / f"{t}.csv"))
            _guarded(result, TRACE_FRAMES_FILENAME,
                     lambda: _write_trace_frames(conn, lo, hi, folder / TRACE_FRAMES_FILENAME))
    except Exception as exc:  # noqa: BLE001
        _log.exception("posekiosk.data: export of the tables failed")
        result.errors.append(f"tables: {exc}")
    _guarded(result, DICTIONARY_FILENAME, lambda: _write_dictionary(folder / DICTIONARY_FILENAME))

    try:
        report = reports.full_report(store, start, end, tz=zone)
        (folder / REPORT_FILENAME).write_text(render_kpi_report(report), encoding="utf-8", newline="\n")
        result.report = folder / REPORT_FILENAME
    except Exception as exc:  # noqa: BLE001
        _log.exception("posekiosk.data: KPI report could not be written")
        result.errors.append(f"{REPORT_FILENAME}: {exc}")

    try:
        manifest = {
            "generated_utc": store.now_utc(),
            "range": {"start_utc": lo, "end_utc": hi, "utc_offset": schema.utc_offset(zone)},
            "schema_version": schema.SCHEMA_VERSION,
            "database": store.path.name,
            "files": result.files,
            "report": REPORT_FILENAME if result.report is not None else None,
            "errors": result.errors,
            "notes": [
                "CSV files are UTF-8 with a byte-order mark; timestamps are UTC (YYYY-MM-DDTHH:MM:SS.mmmZ).",
                "A date range selects sessions by start time; rows that belong to a session are exported with it.",
                "Text cells starting with = + - @ are prefixed with an apostrophe (spreadsheet formula guard).",
                "columns.csv describes every column.",
            ],
        }
        (folder / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    except Exception as exc:  # noqa: BLE001
        _log.exception("posekiosk.data: export manifest could not be written")
        result.errors.append(f"{MANIFEST_FILENAME}: {exc}")
    if result.errors:
        _log.warning("posekiosk.data: export to %s finished with %d problem(s)", folder, len(result.errors))
    else:
        _log.info("posekiosk.data: exported %d rows in %d files to %s", sum(result.files.values()), len(result.files), folder)
    return result


def write_kpi_report(
    store: DataStore,
    path: Path,
    start: RangeBound = None,
    end: RangeBound = None,
    *,
    tz: tzinfo | None = None,
) -> bool:
    """Write only the Markdown KPI report for a range to ``path``. Returns False (and logs) if that failed."""
    try:
        text = render_kpi_report(reports.full_report(store, start, end, tz=tz))
        Path(path).write_text(text, encoding="utf-8", newline="\n")
        return True
    except Exception:  # noqa: BLE001
        _log.exception("posekiosk.data: KPI report could not be written to %s", path)
        return False


def _new_folder(parent: Path, moment: datetime) -> Path:
    """Create and return a new folder named after ``moment``; a serial number is appended if the name is taken."""
    parent.mkdir(parents=True, exist_ok=True)
    stamp = f"{moment:%Y%m%d-%H%M%S}"
    for serial in range(1, 1000):
        folder = parent / (stamp if serial == 1 else f"{stamp}-{serial}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise OSError(f"no free export folder name for {stamp}")


def _guarded(result: ExportResult, name: str, write: Any) -> None:
    """Run one file writer; record its row count or its failure."""
    try:
        result.files[name] = int(write())
    except Exception as exc:  # noqa: BLE001 - one unreadable table must not cost the other files
        _log.exception("posekiosk.data: could not export %s", name)
        result.errors.append(f"{name}: {type(exc).__name__}: {exc}")


def _cell(value: Any) -> Any:
    """A database value as a CSV cell."""
    if value is None:
        return ""
    if isinstance(value, str):
        return "'" + value if value.startswith(_FORMULA_STARTS) else value
    if isinstance(value, float):
        return value if math.isfinite(value) else ""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ""
    return value


def _open_csv(path: Path) -> Any:
    return open(path, "w", encoding="utf-8-sig", newline="")


def _write_table(conn: sqlite3.Connection | None, table: str, lo: str | None, hi: str | None, path: Path) -> int:
    spec = schema.TABLES[table]
    columns = [name for name in spec.column_names if name not in spec.blob_columns]
    condition, params = schema.range_filter(table, lo, hi)
    sql = f"SELECT {', '.join(columns)} FROM {table} WHERE {condition} ORDER BY {schema.order_by(table)}"
    rows = 0
    with _open_csv(path) as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        if conn is not None:
            for row in conn.execute(sql, params):
                writer.writerow([_cell(value) for value in row])
                rows += 1
    return rows


def _write_trace_frames(conn: sqlite3.Connection | None, lo: str | None, hi: str | None, path: Path) -> int:
    condition, params = schema.range_filter("trace", lo, hi)
    widest = 0
    if conn is not None:
        found = conn.execute(f"SELECT MAX(n_landmarks) FROM trace WHERE {condition}", params).fetchone()
        widest = int(found[0]) if found and found[0] else 0
    header = ["trace_id", "frame", "t_s"]
    for index in range(widest):
        header += [f"x{index}", f"y{index}", f"c{index}"]
    rows = 0
    with _open_csv(path) as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        if conn is not None and widest:
            cursor = conn.execute(
                f"SELECT id, hz, n_frames, n_landmarks, xy, conf FROM trace WHERE {condition} "
                f"ORDER BY {schema.order_by('trace')}", params)
            for trace in cursor:
                for line in _trace_lines(*trace, width=widest):
                    writer.writerow(line)
                    rows += 1
    return rows


def _trace_lines(
    trace_id: Any, hz: Any, frames: Any, landmarks: Any, xy: Any, conf: Any, *, width: int
) -> Iterator[list[Any]]:
    """The frames of one stored trace as CSV rows; nothing if the row is inconsistent."""
    if not isinstance(xy, (bytes, bytearray)) or not isinstance(frames, int) or not isinstance(landmarks, int):
        return
    if frames <= 0 or landmarks <= 0 or len(xy) != frames * landmarks * 2 * 4:
        return
    values = array("f")
    values.frombytes(bytes(xy))
    if sys.byteorder != "little":
        values.byteswap()
    confidence = conf if isinstance(conf, (bytes, bytearray)) and len(conf) == frames * landmarks else None
    rate = float(hz) if isinstance(hz, (int, float)) and hz > 0 else 0.0
    for frame in range(frames):
        line: list[Any] = [trace_id, frame, round(frame / rate, 4) if rate else ""]
        base = frame * landmarks * 2
        for landmark in range(landmarks):
            x, y = values[base + 2 * landmark], values[base + 2 * landmark + 1]
            line.append(round(x, 2) if math.isfinite(x) else "")
            line.append(round(y, 2) if math.isfinite(y) else "")
            line.append("" if confidence is None else round(confidence[frame * landmarks + landmark] / 255.0, 3))
        line += [""] * (3 * (width - landmarks))
        yield line


def _write_dictionary(path: Path) -> int:
    rows = schema.data_dictionary()
    with _open_csv(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=["table", "column", "type", "json", "since", "description"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# ====================================================================================================== Markdown report
_VERDICT = {reports.PASS: "PASS", reports.FAIL: "FAIL", reports.INSUFFICIENT: "INSUFFICIENT DATA"}
_NA = "n/a"


def _num(value: Any, digits: int = 1, unit: str = "") -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return _NA
    text = f"{value:,.{digits}f}".replace(",", " ")
    return f"{text} {unit}".strip()


def _count(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return _NA
    return f"{int(value):,}".replace(",", " ")


def _pct(value: Any, digits: int = 1) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return _NA
    return f"{value * 100.0:.{digits}f} %"


def _span(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not math.isfinite(seconds):
        return _NA
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    def clean(cell: Any) -> str:
        return str(cell).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(clean(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(clean(c) for c in row) + " |" for row in rows]
    return lines


def _zone(offset: Any) -> timezone:
    """``+HH:MM`` -> a fixed-offset zone (UTC if unreadable)."""
    try:
        text = str(offset)
        sign = -1 if text.startswith("-") else 1
        hours, minutes = text.lstrip("+-").split(":")
        return timezone(sign * timedelta(hours=int(hours), minutes=int(minutes)))
    except (ValueError, TypeError):
        return timezone.utc


def _local(stamp: Any, zone: timezone) -> str:
    moment = schema.parse_utc(stamp)
    return _NA if moment is None else f"{moment.astimezone(zone):%Y-%m-%d %H:%M}"


def _kpi_measured(entry: Mapping[str, Any]) -> str:
    value, unit = entry.get("measured"), entry.get("unit")
    if value is None:
        return _NA
    if unit == "fraction":
        return _pct(value)
    if unit == "people":
        return _count(value)
    if unit == "/ 5":
        return _num(value, 2, "/ 5")
    return _num(value, 1, str(unit or ""))


def _kpi_target(entry: Mapping[str, Any]) -> str:
    sign = "≥" if entry.get("comparison") == ">=" else "≤"
    target, unit = entry.get("target"), entry.get("unit")
    if unit == "fraction":
        return f"{sign} {_pct(target, 0)}"
    if unit == "people":
        return f"{sign} {_count(target)}"
    if unit == "/ 5":
        return f"{sign} {_num(target, 1, '/ 5')}"
    return f"{sign} {_num(target, 0, str(unit or ''))}"


def render_kpi_report(report: Mapping[str, Any]) -> str:
    """Render the result of :func:`posekiosk.data.reports.full_report` as a self-contained Markdown document.

    The document states the period, the five deck KPIs with target and verdict, the supporting tables, and how every
    number is computed. Missing figures are shown as ``n/a``; an empty report is still a valid document.
    """
    span = report.get("range", {})
    zone = _zone(span.get("utc_offset"))
    offset = span.get("utc_offset") or "+00:00"
    begin, finish = span.get("start_utc"), span.get("end_utc")
    if begin is None and finish is None:
        period = "all recorded data"
    else:
        period = (f"{_local(begin, zone) if begin else 'the first record'} to "
                  f"{_local(finish, zone) + ' (exclusive)' if finish else 'the last record'}")
    kpi: Mapping[str, Mapping[str, Any]] = report.get("kpi", {})
    out: list[str] = [
        "# PoseKiosk - KPI report",
        "",
        f"- Period: {period} (UTC{offset})",
        f"- Generated: {_local(report.get('generated_utc'), zone)} (UTC{offset})",
        f"- Database schema: version {report.get('schema_version', _NA)}",
        "",
        "## 1. KPI summary",
        "",
    ]
    out += _table(
        ["KPI", "Measured", "Target", "Verdict", "Observations"],
        [[f"{e.get('label')} ({e.get('label_ko')})", _kpi_measured(e), _kpi_target(e),
          _VERDICT.get(str(e.get("status")), str(e.get("status"))), _count(e.get("n"))] for e in kpi.values()],
    )
    out += ["", "What each value is based on:", ""]
    out += [f"- **{e.get('label')}**: {e.get('basis')}." for e in kpi.values()]
    floor = kpi.get("throughput_fps", {}).get("detail", {})
    if floor:
        out.append(f"- Throughput floor: 1 % low {_num(floor.get('fps_low_1pct'), 1, 'FPS')} against the "
                   f"{_num(floor.get('floor_fps'), 0, 'FPS')} floor.")
    out += ["", "Verdicts: PASS and FAIL compare the measured value with the target; INSUFFICIENT DATA means that "
            "nothing, or too little, was measured in the period to judge.", ""]

    # ---------------------------------------------------------------------------------------------------- throughput
    fps: Mapping[str, Any] = report.get("throughput", {})
    out += ["## 2. Throughput", ""]
    scopes = [("All windows", fps), ("At least one person in view", fps.get("with_people", {})),
              ("Two or more people", fps.get("with_two_or_more", {}))]
    out += _table(
        ["Scope", "Windows", "Time", "Median FPS", "1 % low", "Mean FPS", "Time at ≥ 15 FPS", "Time at ≥ 10 FPS"],
        [[name, _count(b.get("samples")), _span(b.get("duration_s")), _num(b.get("fps_median")),
          _num(b.get("fps_low_1pct")), _num(b.get("fps_mean")), _pct(b.get("share_ge_15")), _pct(b.get("share_ge_10"))]
         for name, b in scopes],
    )
    out += [
        "",
        f"- Camera delivery: median {_num(fps.get('fps_camera_median'), 1, 'FPS')}; "
        f"share of delivered frames that were processed: {_pct(fps.get('processed_share'))}.",
        f"- Results shown on screen: median {_num(fps.get('fps_present_median'), 1, 'per second')}.",
        f"- Most people in view at once: {_count(fps.get('people_max'))}.",
        "",
    ]

    # ------------------------------------------------------------------------------------------------------- latency
    lat: Mapping[str, Any] = report.get("latency", {})
    out += ["## 3. Response latency (frame arrival to presentation)", ""]
    out += _table(
        ["Scope", "Windows", "Frames", "Median ms", "p95 ms", "p99 ms", "Max ms", "Method"],
        [[name, _count(b.get("samples")), _count(b.get("frames")), _num(b.get("median_ms")), _num(b.get("p95_ms")),
          _num(b.get("p99_ms")), _num(b.get("max_ms")), b.get("method") or _NA]
         for name, b in (("All windows", lat), ("At least one person in view", lat.get("with_people", {})),
                         ("Hand-over (to the application, before drawing)", lat.get("handover", {})))],
    )
    out += [
        "",
        "- The KPI is frame arrival to the frame swap that showed the result. The hand-over row is frame arrival to "
        "the application taking the result, before it is drawn: the measure used before the frame swap was timed, kept "
        "for comparison.",
        f"- Engine start-up frames left out of both (captured while the engine prepared its models): "
        f"{_count(lat.get('excluded_frames'))}.",
    ]
    if lat.get("handover_windows"):
        out.append(
            f"- {_count(lat.get('handover_windows'))} of the windows above were recorded before the frame swap was "
            "timed (database schema below 3): their figures are the hand-over measure, about 6 ms lower at the "
            "median (live run 2026-11-16: 14 against 20 ms), so the KPI figures of this period read low.")
    processing: Mapping[str, Any] = lat.get("processing", {})
    out += [
        "",
        f"- Engine-side processing (frame arrival to result published, excludes rendering): median "
        f"{_num(processing.get('median_ms'), 1, 'ms')}, p95 {_num(processing.get('p95_ms'), 1, 'ms')} "
        f"over {_count(processing.get('samples'))} windows.",
    ]
    stages: Mapping[str, Any] = processing.get("stages_ms", {})
    if stages:
        out += ["", "Median time per pipeline stage:", ""]
        out += _table(["Stage", "Median ms"], [[name, _num(value, 2)] for name, value in stages.items()])
    out.append("")

    # ------------------------------------------------------------------------------------------------- participation
    people: Mapping[str, Any] = report.get("participation", {})
    out += [
        "## 4. Participation",
        "",
        f"- Sessions: {_count(people.get('sessions'))} on {_count(people.get('days_active'))} day(s) "
        f"({_num(people.get('sessions_per_active_day'))} per active day).",
        f"- Participants: {_count(people.get('participants'))}; most in one session: "
        f"{_count(people.get('max_participants'))}; sessions with two or more: "
        f"{_count(people.get('sessions_with_two_or_more'))}.",
        f"- Completed sessions: {_count(people.get('completed'))} ({_pct(people.get('completion_rate'))}).",
        f"- Session length: mean {_span(people.get('mean_duration_s'))}, median "
        f"{_span(people.get('median_duration_s'))}; total play time {_span(people.get('total_duration_s'))}.",
        "",
    ]
    by_mode: Mapping[str, Mapping[str, Any]] = people.get("by_mode", {})
    if by_mode:
        out += _table(
            ["Mode", "Sessions", "Participants", "Completed", "Completion rate", "Mean length"],
            [[mode, _count(b.get("sessions")), _count(b.get("participants")), _count(b.get("completed")),
              _pct(b.get("completion_rate")), _span(b.get("mean_duration_s"))] for mode, b in by_mode.items()],
        )
        out.append("")
    by_day: Sequence[Mapping[str, Any]] = people.get("by_day", [])
    if by_day:
        out += _table(["Day", "Sessions", "Participants"],
                      [[d.get("date"), _count(d.get("sessions")), _count(d.get("participants"))] for d in by_day])
        out.append("")

    # ----------------------------------------------------------------------------------------------------- exercises
    exercises: Mapping[str, Any] = report.get("exercises", {})
    blocks: list[Mapping[str, Any]] = list(exercises.get("exercises", []))
    out += ["## 5. Exercise outcomes", ""]
    if blocks:
        rows = blocks + [{**exercises.get("overall", {}), "exercise_id": "All exercises"}]
        out += _table(
            ["Exercise", "Attempts", "Graded", "Pass rate", "Mean score", "Median score", "Mean reach",
             "Mean asymmetry", "Cannot-see rate"],
            [[b.get("exercise_id"), _count(b.get("attempts")), _count(b.get("graded")), _pct(b.get("pass_rate")),
              _pct(b.get("score", {}).get("mean")), _pct(b.get("score", {}).get("median")), _pct(b.get("mean_reach")),
              _num(b.get("mean_asymmetry"), 3), _pct(b.get("cannot_see_rate"))] for b in rows],
        )
        out += ["", "Score distribution (number of attempts per score band):", ""]
        bands = [f"{low}-{low + 10} %" for low in range(0, 100, 10)]
        out += _table(["Exercise", *bands],
                      [[b.get("exercise_id"), *(b.get("score", {}).get("histogram") or [0] * 10)] for b in rows])
    else:
        out.append("No attempts were recorded in the period.")
    out.append("")

    # -------------------------------------------------------------------------------------------------- satisfaction
    survey: Mapping[str, Any] = report.get("satisfaction", {})
    interval = survey.get("ci95")
    out += [
        "## 6. Satisfaction",
        "",
        f"- Answers: {_count(survey.get('count'))}; mean {_num(survey.get('mean'), 2, '/ 5')} "
        f"(target {_num(survey.get('target'), 1, '/ 5')}); median {_num(survey.get('median'), 1)}.",
        "- 95 % interval of the mean (normal approximation): "
        + (f"{_num(interval[0], 2)} to {_num(interval[1], 2)}." if interval else f"{_NA}."),
        f"- Share of ratings 4 or 5: {_pct(survey.get('share_4_or_5'))}.",
        "",
    ]
    distribution: Mapping[Any, Any] = survey.get("distribution", {})
    if distribution:
        out += _table(["Rating", *[str(k) for k in distribution]], [["Answers", *[_count(v) for v in distribution.values()]]])
        out.append("")

    # --------------------------------------------------------------------------------------------------- reliability
    rel: Mapping[str, Any] = report.get("reliability", {})
    out += [
        "## 7. Reliability",
        "",
        f"- Uptime: {_pct(rel.get('uptime'), 2)} ({_span(rel.get('up_s'))} up of {_span(rel.get('operating_s'))} "
        f"operating time; {_count(rel.get('heartbeats'))} heartbeats).",
        f"- Longest uninterrupted run: {_span(rel.get('longest_run_s'))} ({_count(rel.get('runs'))} run(s)).",
        f"- Outages: {_count(rel.get('outages'))} ({_span(rel.get('down_s'))} down); planned stops: "
        f"{_count(rel.get('planned_stops'))}; power-offs without a clean stop: {_count(rel.get('power_offs'))}.",
        f"- Crashes: {_count(rel.get('crashes'))}; restarts: {_count(rel.get('restarts'))}; camera faults: "
        f"{_count(rel.get('camera_faults'))}; degraded-mode entries: {_count(rel.get('degraded'))}; database "
        f"recoveries: {_count(rel.get('data_recoveries'))}.",
        f"- Steps of the wall clock not booked as interruptions (the machine's monotonic clock showed the kiosk "
        f"running through them, e.g. a time sync): {_count(rel.get('clock_steps'))}.",
        "",
    ]
    components: Mapping[str, Mapping[str, Any]] = rel.get("by_component", {})
    if components:
        out += _table(["Component", "Logged events"],
                      [[name, ", ".join(f"{kind} x {n}" for kind, n in kinds.items())] for name, kinds in components.items()])
        out.append("")

    # -------------------------------------------------------------------------------------------------- measurements
    external: Mapping[str, Mapping[str, Any]] = report.get("measurements", {})
    out += ["## 8. Values measured outside the kiosk", ""]
    if external:
        out += _table(
            ["Key", "Value", "Samples", "Method", "Measured (UTC)"],
            [[key, _num(m.get("value"), 4), _count(m.get("n")), m.get("method") or _NA, m.get("t_utc") or _NA]
             for key, m in external.items()],
        )
    else:
        out.append("None recorded. Joint recognition accuracy comes from the offline validation protocol and is "
                   "entered as a measurement with key `joint_accuracy`.")
    out += ["", "## 9. How the numbers are computed", ""]
    out += _definitions(report)
    return "\n".join(out) + "\n"


def _definitions(report: Mapping[str, Any]) -> list[str]:
    """The closing section of the report: what every figure means, with the thresholds that were actually used."""
    criteria: Mapping[str, Any] = report.get("criteria", {})
    targets: Mapping[str, Any] = criteria.get("targets", reports.KPI_TARGETS)
    fps = _num(targets.get("throughput_fps", reports.TARGET_FPS), 0, "FPS")
    floor = _num(targets.get("throughput_floor_fps", reports.FLOOR_FPS), 0, "FPS")
    windows = _count(criteria.get("min_perf_samples", reports.MIN_PERF_SAMPLES))
    answers = _count(criteria.get("min_survey_responses", reports.MIN_SURVEY_RESPONSES))
    gap = _span(criteria.get("max_gap_s", reports.MAX_GAP_S))
    off = _span(criteria.get("off_gap_s", reports.OFF_GAP_S))
    return [
        "- **Data.** All figures come from the kiosk's own local database. It stores no images, no video and no "
        "names; participants are random identifiers that exist for one session only. Timestamps are stored in UTC; "
        "days in this report are local calendar days.",
        "- **Period.** A period selects sessions by their start time; attempts, repetitions, surveys and events are "
        "counted with the session they belong to. Performance samples and the health log are selected by their own "
        "time.",
        "- **Throughput.** The pipeline reports the rate of distinct camera frames it fully processed, one window of "
        "about 5 seconds at a time. Median and 1 % low (1st percentile) are taken over the windows with linear "
        "interpolation (the method of Excel's PERCENTILE.INC), so they can be reproduced from `perf_sample.csv`. "
        "Shares of time and the mean are weighted by window length. The KPI uses the windows with at least one "
        f"person in view (all windows if the people count was not recorded) and passes when the median is at least "
        f"{fps} and the 1 % low is at least {floor}.",
        "- **Response latency** is the time from the arrival of a camera frame at the application to the "
        "presentation of the screen frame that shows its result. Method `histogram`: percentiles over all presented "
        f"frames, exact to {schema.LATENCY_BIN_MS:g} ms. Method `windows`: median of the window medians and 95th "
        "percentile of the window p95 values, which errs on the high side. It does not include the camera's internal "
        "delay or the display's; optical glass-to-glass latency has to be measured with an instrument and can be "
        "listed in section 8.",
        "- **Joint recognition accuracy** cannot be read from logs. It is measured on an annotated validation set "
        "and entered as a measurement; until then the KPI shows INSUFFICIENT DATA.",
        "- **Simultaneous people** is the largest number of participants registered in a single session.",
        "- **Completion rate** is the share of sessions that ran to their end; a session cut short by a visitor "
        "leaving, a timeout or a fault counts as not completed.",
        "- **Pass rate** is passed attempts over graded attempts. Scores, reach and coverage are fractions of the "
        "authored target shown here as percentages. The cannot-see rate is the share of attempts during which the "
        "kiosk had to tell the visitor it could not see them well enough.",
        "- **Satisfaction** is the mean of the 1-5 ratings; the interval is the normal approximation and is only "
        "indicative for few answers.",
        "- **Reliability.** Each performance sample is a heartbeat. Time between two heartbeats counts as up when "
        f"they are at most {gap} apart, the camera was working and no crash, restart or camera loss was logged in "
        f"between. A longer gap is a planned stop if a stop was logged in it, a power-off if it lasted more than "
        f"{off} (the kiosk was switched off; not counted against uptime), and otherwise an outage. Uptime is up time "
        "over up time plus down time.",
        f"- **Verdicts.** Throughput and latency are judged from at least {windows} windows, satisfaction from at "
        f"least {answers} answers; below that the verdict is INSUFFICIENT DATA.",
    ]

__all__ = [
    "REPORT_FILENAME", "MANIFEST_FILENAME", "DICTIONARY_FILENAME", "TRACE_FRAMES_FILENAME", "ExportResult",
    "export", "write_kpi_report", "render_kpi_report",
]
