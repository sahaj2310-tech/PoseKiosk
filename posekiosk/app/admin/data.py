"""Data & reports for the admin area (UI_DESIGN section 7): KPI summary, today's counts, export, purge, log tails.

Plain Python over :mod:`posekiosk.data` (no Qt). Every function is safe to call from a worker thread: the data store
opens its own short-lived read connections, and its maintenance runs on its own writer thread.
"""
from __future__ import annotations

import json
import logging
import math
from collections import deque
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

RANGES: tuple[str, ...] = ("today", "week", "month", "all", "custom")
KPI_ORDER: tuple[str, ...] = ("throughput_fps", "joint_accuracy", "latency_ms", "simultaneous_people", "satisfaction")
STATUS_MAP = {"pass": "pass", "fail": "fail", "insufficient-data": "insufficient"}


# ------------------------------------------------------------------------------------------------------------ ranges
def resolve_range(preset: str, start_text: str = "", end_text: str = "",
                  today: date | None = None) -> tuple[date | None, date | None, str]:
    """``(start, end, error_key)`` of a range preset; dates are whole local days, both inclusive."""
    today = today or date.today()
    if preset == "today":
        return today, today, ""
    if preset == "week":
        return today - timedelta(days=6), today, ""
    if preset == "month":
        return today - timedelta(days=29), today, ""
    if preset == "all":
        return None, None, ""
    start = _parse_date(start_text)
    end = _parse_date(end_text)
    if (start_text.strip() and start is None) or (end_text.strip() and end is None):
        return None, None, "admin.data.err.date_format"
    if start is not None and end is not None and end < start:
        return None, None, "admin.data.err.date_order"
    return start, end, ""


def _parse_date(text: str) -> date | None:
    text = (text or "").strip().replace("/", "-").replace(".", "-")
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------------------- KPIs
def kpi_rows(store: Any, start: date | None, end: date | None, tz: tzinfo | None = None,
             **kwargs: Any) -> list[dict[str, Any]]:
    """The deck's five KPIs for a range, ready for the page: measured value, target, verdict and the evidence."""
    from ...data import reports

    summary = reports.kpi_summary(store, start, end, tz=tz, **kwargs)
    rows = []
    for key in KPI_ORDER:
        entry = summary.get(key)
        if not isinstance(entry, dict):
            continue
        measured = entry.get("measured")
        target = float(entry.get("target") or 0.0)
        comparison = str(entry.get("comparison") or ">=")
        status = STATUS_MAP.get(str(entry.get("status")), "insufficient")
        rows.append({
            "key": key, "labelKey": f"admin.data.kpi.{key}", "unit": str(entry.get("unit") or ""),
            "measured": None if measured is None or not _finite(measured) else float(measured),
            "display": format_value(key, measured), "target": target, "targetDisplay": format_value(key, target),
            "comparison": comparison, "status": status, "n": int(entry.get("n") or 0),
            "basis": str(entry.get("basis") or ""), "label": str(entry.get("label") or key),
            "labelKo": str(entry.get("label_ko") or ""), "gauge": gauge(measured, target, comparison),
            "detail": _plain(entry.get("detail") or {}),
        })
    return rows


def format_value(key: str, value: Any) -> str:
    """Display text of a KPI value (no unit)."""
    if value is None or not _finite(value):
        return "-"
    v = float(value)
    if key == "joint_accuracy":
        return f"{v * 100:.1f}"
    if key == "simultaneous_people":
        return f"{v:.0f}"
    if key == "satisfaction":
        return f"{v:.2f}"
    if key == "latency_ms":
        return f"{v:.0f}"
    return f"{v:.1f}"


def gauge(measured: Any, target: float, comparison: str) -> float:
    """Where the measured value sits on a gauge whose 0.75 mark is the target (0..1; -1 = nothing measured).

    For ``>=`` KPIs bigger is better (target at 75 % of the bar); for ``<=`` KPIs (latency) the bar shows how much of
    the allowed budget is left, so a full bar is always good.
    """
    if measured is None or not _finite(measured) or target <= 0:
        return -1.0
    v = float(measured)
    if comparison == "<=":
        return max(0.0, min(1.0, 0.75 * (2.0 - v / target) if v <= 2 * target else 0.0))
    return max(0.0, min(1.0, 0.75 * v / target))


def participation_summary(store: Any, start: date | None, end: date | None, tz: tzinfo | None = None) -> dict[str, Any]:
    from ...data import reports

    p = reports.participation(store, start, end, tz=tz)
    s = reports.satisfaction(store, start, end, tz=tz)
    by_mode = {str(k): int(v.get("sessions", 0)) for k, v in (p.get("by_mode") or {}).items()}
    return {
        "sessions": int(p.get("sessions") or 0), "participants": int(p.get("participants") or 0),
        "completed": int(p.get("completed") or 0), "completionRate": _round(p.get("completion_rate"), 3),
        "meanDurationS": _round(p.get("mean_duration_s"), 1), "byMode": by_mode,
        "daysActive": int(p.get("days_active") or 0),
        "surveyCount": int(s.get("count") or 0), "surveyMean": _round(s.get("mean"), 2),
        "distribution": {str(k): int(v) for k, v in (s.get("distribution") or {}).items()},
    }


def today_counts(store: Any, today: date | None = None, tz: tzinfo | None = None) -> dict[str, Any]:
    day = today or date.today()
    return participation_summary(store, day, day, tz=tz)


# ---------------------------------------------------------------------------------------------- export and purge
def export(store: Any, start: date | None, end: date | None, tz: tzinfo | None = None) -> dict[str, Any]:
    from ...data import export as data_export

    result = data_export.export(store, start, end, tz=tz)
    folder = result.directory
    return {"ok": bool(result.ok), "folder": str(folder) if folder else "", "files": len(result.files),
            "rows": int(sum(result.files.values())), "report": str(result.report) if result.report else "",
            "errors": list(result.errors)[:5]}


def purge(store: Any, older_than_days: float) -> dict[str, Any]:
    """Retention purge: sessions that started more than ``older_than_days`` days ago, with all that belongs to them."""
    result = store.purge(float(older_than_days))
    return _maintenance(result)


def wipe(store: Any) -> dict[str, Any]:
    """Remove every visitor-derived row and every export (operational logs stay)."""
    result = store.wipe_participant_data(everything=False, files=True)
    return _maintenance(result)


def _maintenance(result: Any) -> dict[str, Any]:
    rows = dict(getattr(result, "rows", {}) or {})
    return {"ok": bool(getattr(result, "ok", False)), "rows": int(sum(int(v) for v in rows.values())),
            "tables": {str(k): int(v) for k, v in rows.items()}, "files": len(getattr(result, "files", []) or []),
            "error": str(getattr(result, "error", "") or "")}


def wall_board_export(store: Any, start: date | None, end: date | None,
                      nicknames: dict[tuple[int, int], str] | None = None,
                      folder: Path | None = None) -> dict[str, Any]:
    """Every Pose Wall run of the range with its place on its day's board, as ``wall_board_<stamp>.csv`` in the
    exports folder (``posekiosk.app.session.board``: the database is the board's only source). ``nicknames`` maps the
    stored (adjective, animal) indices to the text written next to them."""
    from ..session import board as wall

    rows = wall.board_rows(store, start, end)
    target = Path(folder) if folder is not None else Path(getattr(store, "exports_dir", Path(".")))
    path = target / f"wall_board_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    names = dict(nicknames or {})
    wall.write_csv(rows, path, lambda parts: names.get((int(parts[0]), int(parts[1])), ""))
    return {"ok": True, "path": str(path), "folder": str(path.parent), "rows": len(rows)}


def table_counts(store: Any) -> dict[str, int]:
    from ...data import schema

    return {name: int(store.count(name)) for name in ("session", "participant", "attempt", "survey", "perf_sample",
                                                      "health", "event") if name in schema.TABLES}


# --------------------------------------------------------------------------------------------------------- logs
def tail_lines(path: Path, n: int = 40, max_bytes: int = 64 * 1024) -> list[str]:
    """The last ``n`` lines of a text file (reads at most ``max_bytes`` from its end); empty when missing."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]  # the first line was cut
    return [ln for ln in lines if ln.strip()][-n:]


def health_tail(log_dir: Path | None, store: Any = None, n: int = 8) -> list[dict[str, Any]]:
    """Latest health events, newest first: the supervisor's ``health.log`` (JSON lines), else the ``health`` table.

    With the log, the table's ``degraded`` rows are merged in: the engine's NPU loss (``engine_degraded``) and the data
    store's fallback are written to the database only, never to the supervisor's log, so the dashboard would not
    show them otherwise. (Timestamps of both are ``YYYY-MM-DDTHH:MM:SS.mmmZ``, so they sort as text.)"""
    out: list[tuple[str, dict[str, Any]]] = []
    if log_dir is not None:
        for line in reversed(tail_lines(Path(log_dir) / "health.log", n * 3)):
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                out.append((str(entry.get("t_utc") or ""), _health_entry(
                    entry.get("t_utc"), entry.get("component"), entry.get("kind"),
                    {k: v for k, v in entry.items() if k not in ("t_utc", "component", "kind")})))
            if len(out) >= n:
                break
    if store is not None:
        try:
            rows = (store.rows("health", newest_first=True, limit=n, where={"kind": "degraded"}) if out
                    else store.rows("health", newest_first=True, limit=n))
            for row in rows:
                out.append((str(row.get("t_utc") or ""), _health_entry(row.get("t_utc"), row.get("component"),
                                                                       row.get("kind"), row.get("data"))))
        except Exception:  # noqa: BLE001 - the dashboard shows what it can
            _log.debug("health rows unavailable", exc_info=True)
    out.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in out[:n]]


def _health_entry(t_utc: Any, component: Any, kind: Any, data: Any) -> dict[str, Any]:
    detail = ""
    if isinstance(data, dict):
        for key in ("reason", "detail", "message", "error"):
            if data.get(key):
                detail = str(data[key])[:120]
                break
        if data.get("reason") == "npu_lost":  # the engine's NPU loss: say what took over
            dev = data.get("devices") if isinstance(data.get("devices"), dict) else {}
            detail = (f"npu_lost: {str(data.get('detail') or '')[:80]} -> {dev.get('pose', '?')}"
                      + ("; restart when idle" if data.get("restart_when_idle") else "")
                      + ("; NPU off from the next start" if data.get("quarantined_from_next_start") else ""))[:160]
    return {"time": local_time_text(t_utc), "component": str(component or "?"), "kind": str(kind or "?"),
            "detail": detail, "bad": str(kind) in ("crash", "camera_lost", "degraded")}


def local_time_text(t_utc: Any) -> str:
    """``HH:MM:SS`` (today) or ``MM-DD HH:MM`` in local time for a stored UTC stamp; the input when unparsable."""
    if not t_utc:
        return ""
    text = str(t_utc).replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return str(t_utc)[:19]
    local = moment.astimezone()
    if local.date() == date.today():
        return local.strftime("%H:%M:%S")
    return local.strftime("%m-%d %H:%M")


class LogRing:
    """The last ``n`` log records received from the engine (``log`` messages), for the diagnostics page."""

    def __init__(self, n: int = 200) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=n)

    def add(self, fields: dict[str, Any]) -> None:
        self._items.append({"time": datetime.now().strftime("%H:%M:%S"),
                            "level": str(fields.get("level", "INFO")).upper()[:8],
                            "source": str(fields.get("source", ""))[:24],
                            "message": str(fields.get("message", ""))[:400]})

    def items(self, n: int = 40) -> list[dict[str, Any]]:
        return list(self._items)[-n:]

    def __len__(self) -> int:
        return len(self._items)


def parse_log_line(line: str) -> dict[str, Any]:
    """Split a ``logging_setup`` file line into ``{time, level, source, message}`` (best effort)."""
    parts = line.split(" ", 4)
    level = next((p for p in parts[:4] if p in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")), "")
    if level:
        i = parts.index(level)
        time_text = " ".join(parts[:i])[-12:]
        rest = " ".join(parts[i + 1:])
        source, _, message = rest.partition(": ") if ": " in rest else ("", "", rest)
        return {"time": time_text, "level": level, "source": source[:32], "message": message[:400]}
    return {"time": "", "level": "", "source": "", "message": line[:400]}


# ---------------------------------------------------------------------------------------------------------- helpers
def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _round(value: Any, digits: int) -> float | None:
    return round(float(value), digits) if value is not None and _finite(value) else None


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


__all__ = ["RANGES", "KPI_ORDER", "resolve_range", "kpi_rows", "format_value", "gauge", "participation_summary",
           "today_counts", "export", "purge", "wipe", "wall_board_export", "table_counts", "tail_lines", "health_tail",
           "LogRing", "parse_log_line", "local_time_text"]
