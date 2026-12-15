"""The kiosk's local data store: a write-behind SQLite database that can neither stall nor crash the application.

Everything the KPI report is computed from goes through :class:`DataStore`. The table layout and the privacy rules are
documented in :mod:`posekiosk.data.schema`; this module is about *how* rows get to disk and back.

How it works
------------
* **Lazy.** Creating a ``DataStore`` touches nothing. The data root and the database file are created by the first
  write; a read on a missing database simply returns nothing.
* **Write-behind.** Every ``save_*`` / ``add_*`` call validates its record, turns it into one small queued operation
  and returns at once - ids are random tokens made in the caller's thread, so the caller never waits for SQLite. One
  background thread (``posekiosk-data-writer``) owns the only write connection and commits the queue in batches (by
  default at most 0.5 s after the first queued row, or 500 rows). A slow or stuck disk therefore delays the commit,
  never the UI thread.
* **One writer, any number of readers.** WAL mode lets readers (the admin report view, an export, another process) run
  while the writer commits. Readers use their own short-lived read-only connections and are tolerant: on any problem
  they log and return an empty result.
* **Fail soft.** No public method raises. A row that violates a constraint is skipped and counted, the rest of the
  batch is committed. If the database is *locked* by another connection, rows wait in memory (bounded) and are retried
  with back-off; if they still cannot be written when the store is closed they are parked in
  ``<root>/posekiosk.pending.jsonl`` and replayed on the next start. If the database file is *read-only*, *corrupted* or
  of an *incompatible layout*, it is moved aside (``posekiosk.sqlite.readonly-…`` / ``.corrupt-…`` / ``.incompatible-…``),
  a fresh database is started, and a ``health`` row (component ``data``, kind ``degraded``) records what happened. If
  nothing can be written at all (data root unusable), rows are kept in memory up to the queue limit and then dropped
  with an error in the log; the application keeps running.

Durability trade-off (``synchronous=NORMAL``)
---------------------------------------------
The database runs in WAL mode with ``synchronous=NORMAL``: a commit is written to the WAL file but not flushed to the
device; flushes happen at checkpoints. The consequences, chosen deliberately for a kiosk that logs every few seconds:

* The database can not be corrupted by a crash or a power cut (WAL guarantees consistency in this mode).
* An **application crash** loses nothing that was committed - only rows still in the in-memory queue, i.e. at most
  the last ``flush_interval_s`` (0.5 s) of rows, more only while the database was unavailable.
* A **power cut or operating-system crash** can also roll back the commits since the last checkpoint. The writer runs
  a checkpoint every ``checkpoint_interval_s`` (30 s) and on ``close()``, so the exposure is about half a minute of the
  most recent rows.

``synchronous=FULL`` would close that half-minute window at the price of a device flush on every commit; for
append-only measurements that are meaningful only in aggregate this is not worth the extra writes.

Privacy
-------
No call accepts images, names or identifiers of real people (see the schema module). Guards on top of that: binary
values inside JSON fields are dropped, JSON fields are size-limited so that bulk keypoint data cannot end up in a
``details`` field by accident, ``declared_group`` only accepts a short category word, and keypoint traces are ignored
unless traces were explicitly enabled. :meth:`DataStore.purge` enforces a retention period and
:meth:`DataStore.wipe_participant_data` removes every visitor-derived row and file.
"""
from __future__ import annotations

import atexit
import base64
import functools
import json
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from . import schema

_log = logging.getLogger(__name__)

#: Environment variable that overrides the default data root.
ENV_DATA_ROOT = "POSEKIOSK_DATA_ROOT"
#: File (inside the data root) that keeps rows which could not be written before the store was closed.
PENDING_FILENAME = "posekiosk.pending.jsonl"
#: Folder (inside the data root) that receives exports.
EXPORTS_DIRNAME = "exports"
#: Longest JSON text accepted for one JSON column; larger values are replaced by a marker.
MAX_JSON_CHARS = 32_768
#: Most frames stored for one keypoint trace (after down-sampling).
MAX_TRACE_FRAMES = 6_000
#: Name of an export folder inside ``exports/``: local time ``YYYYMMDD-HHMMSS`` plus an optional serial number.
EXPORT_DIR_PATTERN = re.compile(r"\d{8}-\d{6}(-\d+)?")

_WAL_SIZE_LIMIT = 16 * 1024 * 1024  # bytes kept allocated for the WAL file after a checkpoint
_MAX_QUARANTINES = 5  # per store instance; a guard against moving files aside in a loop
_AUTO_PURGE_EVERY_S = 24 * 3600.0
_READ_FLUSH_S = 1.0  # how long a read waits for the store's own queued rows
_EPS = 1e-6

TimeLike = datetime | date | float | int | str | None
P = ParamSpec("P")
R = TypeVar("R")


def default_data_root() -> Path:
    """The data root used when none is given: ``$POSEKIOSK_DATA_ROOT`` if set, else ``<project>/var``."""
    override = os.environ.get(ENV_DATA_ROOT)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "var"


def new_id(prefix: str = "") -> str:
    """A fresh random identifier: ``prefix`` + 16 hex digits (64 random bits, nothing derived from the visitor).

    The leading letter keeps spreadsheet programs from reading an all-digit id as a number.
    """
    return f"{prefix}{secrets.token_hex(8)}"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ====================================================================================================== record types
@dataclass(slots=True)
class SessionRecord:
    """A session row. Save it when the session starts and again (same ``id``) when more is known."""

    mode: str  #: course | duel | game | quiz
    language: str | None = None  #: ko | en
    participant_count: int | None = None
    app_version: str | None = None  #: default: the installed ``posekiosk`` version
    engine: Any = None  #: JSON-able summary of models / devices
    camera: Any = None  #: JSON-able summary of the camera
    started_utc: TimeLike = None  #: default: now
    ended_utc: TimeLike = None
    duration_s: float | None = None  #: default: measured with the monotonic clock between first save and end
    end_reason: str | None = None  #: completed | abandoned | timeout | error | admin | shutdown
    details: Any = None
    id: str | None = None  #: assigned by the store on first save


@dataclass(slots=True)
class ParticipantRecord:
    """An anonymous participant of one session."""

    session_id: str
    slot: int = 0  #: 0 = first / left player, 1 = second / right player
    stature_m: float | None = None
    proportions: Any = None  #: JSON-able summary of body proportions
    declared_group: str | None = None  #: a category word such as ``teen`` or ``adult``, only if the UI asked
    joined_utc: TimeLike = None  #: default: now
    details: Any = None
    id: str | None = None  #: assigned by the store on first save


@dataclass(slots=True)
class AttemptRecord:
    """One exercise attempt. Save it at the start (optional) and again with the result (same ``id``)."""

    session_id: str
    exercise_id: str
    participant_id: str | None = None
    exercise_hash: str | None = None  #: ``CompiledExercise.source_hash``
    side: str | None = None  #: none | left | right | both
    started_utc: TimeLike = None  #: default: now (or end minus duration when the record already carries a result)
    ended_utc: TimeLike = None  #: default: now once the record carries a result
    duration_s: float | None = None  #: default: monotonic time since the first save
    score: float | None = None  #: 0..1
    personal_score: float | None = None  #: 0..1
    passed: bool | None = None
    repetitions: int | None = None
    repetitions_target: int | None = None
    peak_reach: float | None = None
    hold_s: float | None = None
    hold_required_s: float | None = None
    asymmetry: float | None = None
    mean_coverage: float | None = None  #: 0..1
    cannot_see_count: int | None = None
    alpha: float | None = None  #: range-adaptation factor
    outcome: str | None = None  #: completed | abandoned | timeout | skipped | error
    details: Any = None
    id: str | None = None  #: assigned by the store on first save


@dataclass(slots=True)
class RepRecord:
    """One repetition (per side) of an attempt."""

    attempt_id: str
    index: int  #: repetition number, starting at 0 (column ``idx``)
    side: str = "none"  #: none | left | right
    score: float | None = None
    reach: float | None = None
    form: float | None = None
    hold_s: float | None = None
    duration_s: float | None = None
    t_utc: TimeLike = None  #: default: now


@dataclass(slots=True)
class EventRecord:
    """A discrete happening (join, leave, cannot-see, timeout, error ...)."""

    kind: str
    session_id: str | None = None
    slot: int | None = None
    attempt_id: str | None = None
    data: Any = None
    t_utc: TimeLike = None  #: default: now

    @classmethod
    def from_engine(
        cls, fields: Mapping[str, Any], *, session_id: str | None = None, attempt_id: str | None = None
    ) -> EventRecord:
        """Build a record from the fields of an engine ``event`` message (``kind``, ``slot``, ``data``).

        The engine's ``t_ns`` is a monotonic clock value and means nothing as wall time, so the row is stamped when it
        is added.
        """
        slot = fields.get("slot")
        return cls(
            kind=str(fields.get("kind", "")), session_id=session_id, attempt_id=attempt_id,
            slot=slot if isinstance(slot, int) and not isinstance(slot, bool) and slot >= 0 else None,
            data=fields.get("data"),
        )


@dataclass(slots=True)
class PerfSample:
    """Performance of the pipeline over one window of roughly 5 seconds."""

    fps_camera: float | None = None
    fps_pipeline: float | None = None
    stage_ms: Any = None  #: {stage: median milliseconds}
    ms_p95_total: float | None = None  #: frame arrival -> result published, engine side
    dropped: int | None = None
    people: int | None = None  #: people in view
    devices: Any = None
    memory_mb: float | None = None
    interval_s: float | None = None  #: default: monotonic time since the previous sample
    engaged: int | None = None  #: people taking part
    camera_ok: bool | None = None
    mode: str | None = None  #: engine mode
    fps_present: float | None = None  #: results shown per second, application side
    latency_ms_p50: float | None = None  #: frame arrival -> presentation (the frame swap that showed the result)
    latency_ms_p95: float | None = None
    latency_ms_max: float | None = None
    latency_n: int | None = None
    latency_hist: Any = None  #: ``LatencyHistogram.to_json()``
    t_utc: TimeLike = None  #: default: now
    #: monotonic clock (s) when the row was made; default: the time it is stored, when ``t_utc`` is left to default
    t_mono: float | None = None
    handover_ms_p50: float | None = None  #: frame arrival -> the application took the result (the earlier measure)
    handover_ms_p95: float | None = None
    handover_hist: Any = None  #: ``LatencyHistogram.to_json()``
    latency_excluded: int | None = None  #: start-up frames left out of the latency figures

    @classmethod
    def from_status(
        cls, status: Mapping[str, Any], *, interval_s: float | None = None, t_utc: TimeLike = None
    ) -> PerfSample:
        """Build a sample from the fields of one engine ``status`` message (``posekiosk.core.protocol.STATUS_FIELDS``).

        Tolerant of missing fields. For the usual case - one row per 5 s from 1 Hz status messages plus the
        application's presentation timing - use :class:`PerfAggregator` instead.
        """
        people, engaged = _people_counts(status.get("people"))
        camera = status.get("camera")
        stages = status.get("ms")
        return cls(
            fps_camera=status.get("fps_camera"), fps_pipeline=status.get("fps_pipeline"),
            stage_ms=stages if isinstance(stages, Mapping) else None, ms_p95_total=status.get("ms_p95_total"),
            dropped=status.get("dropped"), people=people, engaged=engaged, devices=status.get("devices"),
            memory_mb=status.get("memory_mb"),
            camera_ok=camera.get("ok") if isinstance(camera, Mapping) else None,
            mode=status.get("mode"), interval_s=interval_s, t_utc=t_utc,
        )


@dataclass(slots=True)
class SurveyRecord:
    """One answer to the satisfaction question."""

    rating: int  #: 1 (lowest) .. 5 (highest)
    session_id: str | None = None
    participant_id: str | None = None
    answers: Any = None  #: JSON-able answers to further multiple-choice questions
    t_utc: TimeLike = None  #: default: now


@dataclass(slots=True)
class CalibrationRecord:
    """One camera calibration result."""

    camera: Any = None  #: JSON-able camera model
    diagnostics: Any = None
    applied: bool = False
    t_utc: TimeLike = None  #: default: now


@dataclass(slots=True)
class HealthRecord:
    """One entry of the life-cycle / fault log."""

    component: str  #: supervisor | engine | app | camera | data
    kind: str  #: start | stop | crash | restart | camera_lost | camera_restored | degraded | maintenance
    data: Any = None
    t_utc: TimeLike = None  #: default: now


@dataclass(slots=True)
class MeasurementRecord:
    """A KPI value measured outside the running kiosk (for example joint accuracy from the validation protocol)."""

    key: str  #: for example ``joint_accuracy``
    value: float
    n: int | None = None
    method: str | None = None
    details: Any = None
    t_utc: TimeLike = None  #: default: now


@dataclass(slots=True)
class TraceRecord:
    """Keypoints of one attempt for a study. Ignored unless traces are enabled; stored down-sampled, numbers only."""

    session_id: str
    xy: Any  #: array-like [T, L, 2], landmark pixels in the unmirrored image, at ``source_hz``
    source_hz: float
    conf: Any = None  #: array-like [T, L] in 0..1
    attempt_id: str | None = None
    participant_id: str | None = None
    landmarks: Sequence[str] | None = None  #: names of the L landmarks
    image_size: tuple[int, int] | None = None  #: (width, height) the coordinates refer to
    t_utc: TimeLike = None  #: time of the first frame; default: now
    id: str | None = None  #: assigned by the store


@dataclass(slots=True)
class MaintenanceResult:
    """What a purge or wipe removed."""

    ok: bool = False
    rows: dict[str, int] = field(default_factory=dict)  #: table -> rows removed
    files: list[str] = field(default_factory=list)  #: files and folders removed, relative to the data root
    error: str | None = None


@dataclass(slots=True)
class StoreStats:
    """A snapshot of the store's condition for the admin diagnostics screen."""

    state: str  #: idle | open | locked | unavailable | closed
    path: str
    queued: int  #: rows waiting in memory
    written: int  #: rows committed since the store was created
    rejected: int  #: rows skipped because they violated a constraint
    dropped: int  #: rows lost (queue overflow, or nowhere to park them at close)
    parked: int  #: rows written to the pending journal at close
    recoveries: int  #: times a broken database file was moved aside
    last_error: str | None


# ============================================================================================================ helpers
class _Gate:
    """Lets a repeating log line through once per period and counts what it held back."""

    def __init__(self, period_s: float = 30.0) -> None:
        self._period = period_s
        self._seen: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def __call__(self, key: str) -> int | None:
        """Number of repeats held back if a line for ``key`` may be logged now, else ``None``."""
        now = time.monotonic()
        with self._lock:
            last, held = self._seen.get(key, (-math.inf, 0))
            if now - last >= self._period:
                self._seen[key] = (now, 0)
                return held
            self._seen[key] = (last, held + 1)
            return None


_gate = _Gate()


def _complain(name: str, value: Any) -> None:
    """Log (rate-limited) that a field value was not usable.

    Only numbers are shown. Refused text is described by type and length, never quoted: a value that was rejected
    because it might be personal (a name typed into a category field) must not end up in the log file instead.
    """
    held = _gate(f"value:{name}")
    if held is None:
        return
    if value is None or isinstance(value, (bool, int, float)):
        shown = repr(value)
    else:
        try:
            shown = f"{type(value).__name__} of length {len(value)}"
        except TypeError:
            shown = type(value).__name__
    _log.warning("posekiosk.data: ignoring unusable value for %s (%s)%s", name, shown,
                 f" ({held} similar suppressed)" if held else "")


def _warn(key: str, message: str, *args: Any) -> None:
    """Log a warning at most once per rate-limit period for ``key``."""
    if _gate(key) is not None:
        _log.warning(message, *args)


def _number(value: Any, name: str, lo: float | None = None, hi: float | None = None) -> float | None:
    """A finite float within ``[lo, hi]``, else ``None``. NaN / infinity mean "no value" and pass silently."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        _complain(name, value)
        return None
    if not math.isfinite(number):
        return None
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        _complain(name, value)
        return None
    return number


def _unit(value: Any, name: str) -> float | None:
    """A fraction in ``[0, 1]`` (rounding noise just outside is clipped); anything else is refused, never clamped.

    Refusing matters for research data: a score of ``83`` is a caller that passed a percentage, and storing ``1.0``
    for it would fabricate a result.
    """
    number = _number(value, name)
    if number is None:
        return None
    if -_EPS <= number <= 1.0 + _EPS:
        return min(1.0, max(0.0, number))
    _complain(name, value)
    return None


def _integer(value: Any, name: str, lo: int | None = None, hi: int | None = None) -> int | None:
    """A whole number within ``[lo, hi]``, else ``None``."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        _complain(name, value)
        return None
    if not math.isfinite(number):
        return None
    if number != math.floor(number) or (lo is not None and number < lo) or (hi is not None and number > hi):
        _complain(name, value)
        return None
    return int(number)


def _flag(value: Any) -> int | None:
    return None if value is None else int(bool(value))


_WORD = re.compile(r"[a-z0-9][a-z0-9_.:+-]*")
_IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")


def _word(value: Any, name: str, max_len: int = 48) -> str | None:
    """A lower-case vocabulary word (``course``, ``cannot_see`` ...), else ``None``."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if len(text) > max_len or _WORD.fullmatch(text) is None:
        _complain(name, value)
        return None
    return text


def _ident(value: Any, name: str = "id") -> str | None:
    """A row identifier as handed out by the store (or a caller's own random token), else ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    if _IDENT.fullmatch(text) is None:
        _complain(name, value)
        return None
    return text


def _text(value: Any, max_len: int = 200) -> str | None:
    """Printable text without control characters, shortened to ``max_len``."""
    if value is None:
        return None
    text = "".join(ch for ch in str(value) if ch.isprintable()).strip()
    return text[:max_len] or None


def _plain(value: Any, depth: int = 0) -> Any:
    """Reduce a value to plain JSON data. Never raises; drops binary payloads and non-finite numbers."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None  # privacy: nothing binary (an image, an audio clip) may ride along inside a JSON field
    if depth > 16:
        return None
    if isinstance(value, Mapping):
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [_plain(v, depth + 1) for v in value]
    if isinstance(value, datetime):
        return schema.utc_iso(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value), depth + 1)
    to_list = getattr(value, "tolist", None)  # NumPy arrays and scalars
    if callable(to_list):
        return _plain(to_list(), depth + 1)
    return str(value)


def _json(value: Any, name: str) -> str | None:
    """JSON text for a JSON column, or ``None``. Oversized values are replaced by a marker."""
    if value is None:
        return None
    try:
        text = json.dumps(_plain(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        _complain(name, exc)
        return None
    if len(text) > MAX_JSON_CHARS:
        _warn(f"large:{name}", "posekiosk.data: %s is too large to store (%d characters, limit %d); replaced by a marker",
              name, len(text), MAX_JSON_CHARS)
        return json.dumps({"omitted": "too_large", "chars": len(text)}, separators=(",", ":"))
    return text


def _people_counts(value: Any) -> tuple[int | None, int | None]:
    """``(in view, engaged)`` from the engine's ``people`` status field, whatever shape it has."""
    def whole(item: Any) -> int | None:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0:
            return None
        return int(item)

    if isinstance(value, Mapping):
        view = next((whole(value[k]) for k in ("in_view", "view", "seen", "visible", "total", "count") if k in value), None)
        engaged = next((whole(value[k]) for k in ("engaged", "players", "playing", "active") if k in value), None)
        return view, engaged
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(",", "/").split("/")]
        try:
            value = [float(p) for p in parts if p]
        except ValueError:
            return None, None
    if isinstance(value, (list, tuple)):
        numbers = [whole(v) for v in value]
        if not numbers:
            return None, None
        return numbers[0], (numbers[-1] if len(numbers) >= 2 else None)
    return whole(value), None


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _close_quietly(conn: sqlite3.Connection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass


class _CorruptError(sqlite3.DatabaseError):
    """The integrity check found the database damaged."""


class _SchemaError(sqlite3.DatabaseError):
    """The database lacks tables or columns this build needs and migrations cannot add them."""


def _classify(exc: BaseException) -> str:
    """Sort an SQLite failure into what the store must do about it.

    ``row``: this statement / row is at fault, the database is fine; ``busy``: locked by another connection, wait;
    ``readonly`` / ``corrupt`` / ``schema``: the file cannot be used, move it aside; ``io``: the environment failed
    (disk full, I/O error, cannot open), wait and retry.
    """
    if isinstance(exc, _SchemaError):
        return "schema"
    if isinstance(exc, _CorruptError):
        return "corrupt"
    if isinstance(exc, (sqlite3.IntegrityError, sqlite3.ProgrammingError, sqlite3.InterfaceError, sqlite3.DataError)):
        return "row"
    code = getattr(exc, "sqlite_errorcode", None)
    primary = code & 0xFF if isinstance(code, int) else None
    if primary is None:
        text = str(exc).lower()
        if "locked" in text or "busy" in text:
            primary = 5
        elif "readonly" in text or "read-only" in text:
            primary = 8
        elif "malformed" in text or "not a database" in text:
            primary = 11
        elif "disk" in text or "unable to open" in text or "i/o" in text:
            primary = 10
    if primary in (5, 6):  # SQLITE_BUSY, SQLITE_LOCKED
        return "busy"
    if primary == 8:  # SQLITE_READONLY
        return "readonly"
    if primary in (11, 26):  # SQLITE_CORRUPT, SQLITE_NOTADB
        return "corrupt"
    if primary in (3, 7, 9, 10, 13, 14, 15, 17, 22, 23):  # PERM NOMEM INTERRUPT IOERR FULL CANTOPEN PROTOCOL SCHEMA NOLFS AUTH
        return "io"
    return "row"


def _never_raises(default: Callable[[], Any]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator for the public API: log any unexpected exception and return ``default()`` instead of raising."""

    def wrap(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return fn(*args, **kwargs)
            except Exception:  # noqa: BLE001 - the whole point: the data layer must never take the kiosk down
                _log.exception("posekiosk.data: %s failed; continuing without it", fn.__name__)
                return default()

        return guarded

    return wrap


# ---------------------------------------------------------------------------------------------------- queued operations
_UPSERT, _INSERT, _REPLACE, _END_SESSION = "upsert", "insert", "replace", "end_session"
_FLUSH, _CALL, _STOP = "flush", "call", "stop"
_DATA_KINDS = frozenset((_UPSERT, _INSERT, _REPLACE, _END_SESSION))
_DONE, _RETRY_NOW, _RETRY_LATER = "done", "retry_now", "retry_later"

_SESSION_COLS = ("id", "started_utc", "ended_utc", "duration_s", "mode", "language", "participant_count",
                 "app_version", "engine", "camera", "end_reason", "details")
_PARTICIPANT_COLS = ("id", "session_id", "slot", "joined_utc", "stature_m", "proportions", "declared_group", "details")
_ATTEMPT_COLS = ("id", "session_id", "participant_id", "exercise_id", "exercise_hash", "side", "started_utc",
                 "ended_utc", "duration_s", "score", "personal_score", "passed", "repetitions", "repetitions_target",
                 "peak_reach", "hold_s", "hold_required_s", "asymmetry", "mean_coverage", "cannot_see_count", "alpha",
                 "outcome", "details")
_REP_COLS = ("attempt_id", "idx", "side", "score", "reach", "form", "hold_s", "duration_s", "t_utc")
_EVENT_COLS = ("session_id", "t_utc", "kind", "slot", "attempt_id", "data")
_PERF_COLS = ("t_utc", "interval_s", "fps_camera", "fps_pipeline", "fps_present", "stage_ms", "ms_p95_total",
              "latency_ms_p50", "latency_ms_p95", "latency_ms_max", "latency_n", "latency_hist", "dropped", "people",
              "engaged", "camera_ok", "mode", "devices", "memory_mb", "t_mono", "handover_ms_p50", "handover_ms_p95",
              "handover_hist", "latency_excluded")
_SURVEY_COLS = ("session_id", "participant_id", "t_utc", "rating", "answers")
_CALIBRATION_COLS = ("t_utc", "camera", "diagnostics", "applied")
_HEALTH_COLS = ("t_utc", "component", "kind", "data")
_MEASUREMENT_COLS = ("t_utc", "key", "value", "n", "method", "details")
_TRACE_COLS = ("id", "session_id", "attempt_id", "participant_id", "t_utc", "hz", "n_frames", "n_landmarks",
               "width_px", "height_px", "landmarks", "xy", "conf")
_END_SESSION_COLS = ("ended_utc", "duration_s", "end_reason", "participant_count", "id")

# Columns whose first stored value wins when a row is saved again (a later save must not move the start of a session).
_KEEP_FIRST: dict[str, frozenset[str]] = {
    "session": frozenset({"started_utc"}),
    "participant": frozenset({"session_id", "joined_utc"}),
    "attempt": frozenset({"session_id", "started_utc"}),
    "trace": frozenset({"session_id", "t_utc"}),
}

_END_SESSION_SQL = """UPDATE session SET
    duration_s = COALESCE(duration_s, ?2,
        MAX(0.0, ROUND((julianday(COALESCE(ended_utc, ?1)) - julianday(started_utc)) * 86400.0, 3))),
    ended_utc = COALESCE(ended_utc, ?1),
    end_reason = COALESCE(end_reason, ?3),
    participant_count = COALESCE(?4, MAX(COALESCE(participant_count, 0),
        (SELECT COUNT(*) FROM participant WHERE participant.session_id = session.id)))
WHERE id = ?5"""


class _Op:
    """One queued unit of work for the writer thread."""

    __slots__ = ("kind", "table", "columns", "values", "t", "event", "ok", "fn", "result")

    def __init__(self, kind: str, table: str = "", columns: tuple[str, ...] = (), values: tuple[Any, ...] = ()) -> None:
        self.kind = kind
        self.table = table
        self.columns = columns
        self.values = values
        self.t = 0.0  # monotonic time of queuing
        self.event: threading.Event | None = None  # set when the writer is done with the operation
        self.ok = False
        self.fn: Callable[[sqlite3.Connection], Any] | None = None  # for _CALL
        self.result: Any = None


def _statement(kind: str, table: str, columns: tuple[str, ...]) -> str:
    """SQL text for a queued data operation. Table and column names come from this module, never from callers."""
    if kind == _END_SESSION:
        return _END_SESSION_SQL
    names = ", ".join(columns)
    marks = ", ".join("?" * len(columns))
    if kind == _INSERT:
        return f"INSERT INTO {table} ({names}) VALUES ({marks})"
    if kind == _REPLACE:
        return f"INSERT OR REPLACE INTO {table} ({names}) VALUES ({marks})"
    keep = _KEEP_FIRST.get(table, frozenset())
    updates = ", ".join(
        f"{c} = COALESCE({table}.{c}, excluded.{c})" if c in keep else f"{c} = COALESCE(excluded.{c}, {table}.{c})"
        for c in columns if c != "id"
    )
    return f"INSERT INTO {table} ({names}) VALUES ({marks}) ON CONFLICT (id) DO UPDATE SET {updates}"


_live: weakref.WeakSet[DataStore] = weakref.WeakSet()


@atexit.register
def _close_all_at_exit() -> None:
    """Flush every store that is still open when the interpreter exits (the writer is a daemon thread)."""
    for store in list(_live):
        store.close(timeout=3.0)


# ============================================================================================================ the store
class DataStore:
    """Typed, fail-soft access to the kiosk database. See the module docstring for the guarantees.

    Typical use by the application (every call returns immediately)::

        store = DataStore()                                   # <project>/var/posekiosk.sqlite, nothing opened yet
        sid = store.save_session(SessionRecord(mode="course", language="ko", engine=..., camera=...))
        pid = store.save_participant(ParticipantRecord(session_id=sid, slot=0, stature_m=1.62))
        attempt = AttemptRecord(session_id=sid, participant_id=pid, exercise_id="neck_side_tilt")
        aid = store.save_attempt(attempt)                     # row exists even if the app dies mid-exercise
        store.add_rep(RepRecord(attempt_id=aid, index=0, side="left", score=0.8, reach=0.9))
        attempt.score, attempt.passed, attempt.outcome = 0.83, True, "completed"
        store.save_attempt(attempt)                           # same id: fills in the result
        store.add_survey(SurveyRecord(rating=5, session_id=sid))
        store.end_session(sid, "completed")
        ...
        store.close()                                         # also done automatically at interpreter exit

    Arguments: ``root`` is the data root (default ``<project>/var`` or ``$POSEKIOSK_DATA_ROOT``); ``readonly=True`` gives a
    store that never writes, creates or migrates anything (for looking at a copied database). ``flush_interval_s`` and
    ``max_batch`` bound how long rows wait for their commit; ``max_queue`` bounds the rows held in memory while the
    database is unavailable. ``busy_timeout_s`` is how long SQLite waits for a lock inside the writer thread before
    the batch is put back. ``retention_days``, if given, makes the writer purge old sessions automatically (at start
    and then daily). ``clock`` (returns an aware ``datetime``) exists for tests.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        filename: str = schema.DB_FILENAME,
        readonly: bool = False,
        flush_interval_s: float = 0.5,
        max_batch: int = 500,
        max_queue: int = 20_000,
        busy_timeout_s: float = 2.0,
        retry_min_s: float = 0.25,
        retry_max_s: float = 30.0,
        checkpoint_interval_s: float = 30.0,
        traces_enabled: bool = False,
        trace_hz: float = 5.0,
        retention_days: float | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        try:
            self._root = Path(root) if root is not None else default_data_root()
        except TypeError:
            _log.error("posekiosk.data: unusable data root %r; using the default", root)
            self._root = default_data_root()
        self._path = self._root / (Path(str(filename)).name or schema.DB_FILENAME)
        self._readonly = bool(readonly)
        self._flush_interval_s = max(0.0, float(flush_interval_s))
        self._max_batch = max(1, int(max_batch))
        self._max_queue = max(self._max_batch, int(max_queue))
        self._busy_timeout_s = max(0.0, float(busy_timeout_s))
        self._retry_min_s = max(0.01, float(retry_min_s))
        self._retry_max_s = max(self._retry_min_s, float(retry_max_s))
        self._checkpoint_interval_s = max(1.0, float(checkpoint_interval_s))
        self._traces_enabled = bool(traces_enabled)
        self._trace_hz = min(60.0, max(0.5, float(trace_hz)))
        self._retention_days = None if retention_days is None else max(0.0, float(retention_days))
        self._clock: Callable[[], datetime] = clock if clock is not None else _utc_now

        # queue, shared between callers and the writer thread; every field below is guarded by _cv
        self._cv = threading.Condition(threading.Lock())
        self._queue: deque[_Op] = deque()
        self._running = False  # a writer thread exists and will look at the queue again
        self._urgent = 0  # queued operations somebody is waiting for (flush, close, maintenance)
        self._working = False  # the writer has taken work from the queue and is not done with it
        self._inflight = 0  # rows taken from the queue and not yet committed or put back
        self._retry_at = 0.0  # monotonic time before which the writer does not touch the database again
        self._stop_deadline: float | None = None  # a close() is waiting until then
        self._thread: threading.Thread | None = None

        # writer thread only
        self._conn: sqlite3.Connection | None = None
        self._sql: dict[tuple[str, str, tuple[str, ...]], str] = {}
        self._failures = 0  # consecutive failed attempts, drives the back-off
        self._dirty = False  # commits since the last checkpoint
        self._last_checkpoint = 0.0
        self._last_auto_purge: float | None = None
        self._exit_when_idle = False
        self._quarantines = 0
        self._pending_health: list[tuple[str, str, str, str | None]] = []
        self._verify_queued = False

        # caller-side bookkeeping, guarded by _lock
        self._lock = threading.Lock()
        self._starts: dict[str, float] = {}  # id -> monotonic time of the first save (for durations)
        self._last_perf: float | None = None
        self._schema_ready = False

        # statistics (plain counters; written by the writer thread, read by anyone)
        self._state = "idle"
        self._written = 0
        self._rejected = 0
        self._dropped = 0
        self._parked = 0
        self._last_error: str | None = None

    # ------------------------------------------------------------------------------------------------------ properties
    @property
    def root(self) -> Path:
        """The data root: the only folder this store ever writes to."""
        return self._root

    @property
    def path(self) -> Path:
        """The database file."""
        return self._path

    @property
    def pending_path(self) -> Path:
        """The journal of rows that could not be written before the last close (normally absent)."""
        return self._root / PENDING_FILENAME

    @property
    def exports_dir(self) -> Path:
        """Where exports are written: ``<root>/exports``."""
        return self._root / EXPORTS_DIRNAME

    @property
    def readonly(self) -> bool:
        """True if this store never writes."""
        return self._readonly

    @property
    def traces_enabled(self) -> bool:
        """True while keypoint traces are being accepted (off unless an administrator turned them on)."""
        return self._traces_enabled

    def __repr__(self) -> str:
        return f"DataStore({str(self._path)!r}, state={self._state!r})"

    def __enter__(self) -> DataStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def now_utc(self) -> str:
        """The store's clock as a stored-format timestamp."""
        return schema.utc_iso(self._clock())

    @_never_raises(lambda: StoreStats("unknown", "", 0, 0, 0, 0, 0, 0, None))
    def stats(self) -> StoreStats:
        """Counters and current state, for the admin diagnostics screen."""
        with self._cv:
            queued = sum(1 for op in self._queue if op.kind in _DATA_KINDS) + self._inflight
        return StoreStats(
            state=self._state, path=str(self._path), queued=queued, written=self._written, rejected=self._rejected,
            dropped=self._dropped, parked=self._parked, recoveries=self._quarantines, last_error=self._last_error,
        )

    # ------------------------------------------------------------------------------------------------------- write API
    @_never_raises(lambda: new_id("s"))
    def save_session(self, record: SessionRecord) -> str:
        """Insert a session, or update it if ``record.id`` is already stored; returns the id (also set on the record).

        On update, values that are ``None`` leave the stored value alone and the stored start time is never changed.
        Without an explicit ``duration_s`` the duration is the monotonic time between the first save and the save that
        carries an end (``end_reason`` or ``ended_utc``).
        """
        sid = _ident(record.id, "session.id") or new_id("s")
        record.id = sid
        now_mono = time.monotonic()
        started = self._stamp(record.started_utc, "session.started_utc")
        reason = _word(record.end_reason, "session.end_reason", 24)
        ended = None
        if record.ended_utc is not None or reason is not None:
            ended = self._stamp(record.ended_utc, "session.ended_utc")
        duration = self._duration(sid, record.duration_s, record.started_utc, record.ended_utc, ended is not None,
                                  now_mono, "session.duration_s")
        mode = _word(record.mode, "session.mode", 24)
        if mode is None:
            mode = "unknown"
        elif mode not in schema.MODES:
            self._unknown_word("session.mode", mode, schema.MODES)
        if reason is not None and reason not in schema.END_REASONS:
            self._unknown_word("session.end_reason", reason, schema.END_REASONS)
        values = (
            sid, started, ended, duration, mode, _word(record.language, "session.language", 16),
            _integer(record.participant_count, "session.participant_count", 0, 1000),
            _text(record.app_version if record.app_version is not None else _app_version(), 64),
            _json(record.engine, "session.engine"), _json(record.camera, "session.camera"), reason,
            _json(record.details, "session.details"),
        )
        self._submit(_Op(_UPSERT, "session", _SESSION_COLS, values))
        return sid

    @_never_raises(lambda: False)
    def end_session(
        self,
        session_id: str,
        end_reason: str = "completed",
        *,
        participant_count: int | None = None,
        ended_utc: TimeLike = None,
        duration_s: float | None = None,
    ) -> bool:
        """Mark a session as ended. Returns False only if the call could not be queued.

        The first end wins: calling this twice does not move the end time. ``duration_s`` defaults to the monotonic
        time since the session was first saved by this store (wall-clock difference if that is unknown), and
        ``participant_count`` to the number of participant rows of the session.
        """
        sid = _ident(session_id, "session.id")
        if sid is None:
            return False
        reason = _word(end_reason, "session.end_reason", 24) or "completed"
        if reason not in schema.END_REASONS:
            self._unknown_word("session.end_reason", reason, schema.END_REASONS)
        ended = self._stamp(ended_utc, "session.ended_utc")
        duration = self._duration(sid, duration_s, None, ended_utc, True, time.monotonic(), "session.duration_s")
        count = _integer(participant_count, "session.participant_count", 0, 1000)
        return self._submit(_Op(_END_SESSION, "session", _END_SESSION_COLS, (ended, duration, reason, count, sid)))

    @_never_raises(lambda: new_id("p"))
    def save_participant(self, record: ParticipantRecord) -> str:
        """Insert or update an anonymous participant; returns the id (also set on the record)."""
        pid = _ident(record.id, "participant.id") or new_id("p")
        record.id = pid
        session_id = _ident(record.session_id, "participant.session_id")
        if session_id is None:
            _complain("participant.session_id", record.session_id)
            return pid
        values = (
            pid, session_id, _integer(record.slot, "participant.slot", 0, 64) or 0,
            self._stamp(record.joined_utc, "participant.joined_utc"),
            _number(record.stature_m, "participant.stature_m", 0.3, 2.6),
            _json(record.proportions, "participant.proportions"),
            _word(record.declared_group, "participant.declared_group", 24),
            _json(record.details, "participant.details"),
        )
        self._submit(_Op(_UPSERT, "participant", _PARTICIPANT_COLS, values))
        return pid

    @_never_raises(lambda: new_id("a"))
    def save_attempt(self, record: AttemptRecord, reps: Sequence[RepRecord] | None = None) -> str:
        """Insert or update an attempt (and optionally its repetitions); returns the id (also set on the record).

        Call it when the exercise starts and again with the result, or once at the end. A record "carries a result"
        when ``score``, ``passed``, ``outcome`` or ``ended_utc`` is set; then the end time defaults to now and the
        duration to the monotonic time since the first save. For a single save at the end, give ``duration_s`` (the
        start time is then derived) or ``started_utc``.
        """
        aid = _ident(record.id, "attempt.id") or new_id("a")
        record.id = aid
        session_id = _ident(record.session_id, "attempt.session_id")
        exercise_id = _text(record.exercise_id, 128)
        if session_id is None or exercise_id is None:
            _complain("attempt.session_id / exercise_id", (record.session_id, record.exercise_id))
            return aid
        now_mono = time.monotonic()
        outcome = _word(record.outcome, "attempt.outcome", 24)
        if outcome is not None and outcome not in schema.ATTEMPT_OUTCOMES:
            self._unknown_word("attempt.outcome", outcome, schema.ATTEMPT_OUTCOMES)
        finished = (record.ended_utc is not None or record.score is not None or record.passed is not None
                    or outcome is not None)
        ended = self._stamp(record.ended_utc, "attempt.ended_utc") if finished else None
        duration = self._duration(aid, record.duration_s, record.started_utc, record.ended_utc, finished, now_mono,
                                  "attempt.duration_s")
        if record.started_utc is None and ended is not None and duration is not None:
            end_moment = schema.parse_utc(ended)
            started = schema.utc_iso(end_moment - timedelta(seconds=duration)) if end_moment else self._stamp(None, "")
        else:
            started = self._stamp(record.started_utc, "attempt.started_utc")
        side = _word(record.side, "attempt.side", 16)
        values = (
            aid, session_id, _ident(record.participant_id, "attempt.participant_id"), exercise_id,
            _text(record.exercise_hash, 128), side, started, ended, duration,
            _unit(record.score, "attempt.score"), _unit(record.personal_score, "attempt.personal_score"),
            _flag(record.passed), _integer(record.repetitions, "attempt.repetitions", 0, 100_000),
            _integer(record.repetitions_target, "attempt.repetitions_target", 0, 100_000),
            _number(record.peak_reach, "attempt.peak_reach", 0.0, 10.0),
            _number(record.hold_s, "attempt.hold_s", 0.0, 86_400.0),
            _number(record.hold_required_s, "attempt.hold_required_s", 0.0, 86_400.0),
            _number(record.asymmetry, "attempt.asymmetry", -100.0, 100.0),
            _unit(record.mean_coverage, "attempt.mean_coverage"),
            _integer(record.cannot_see_count, "attempt.cannot_see_count", 0, 1_000_000),
            _number(record.alpha, "attempt.alpha", 0.0, 10.0), outcome, _json(record.details, "attempt.details"),
        )
        self._submit(_Op(_UPSERT, "attempt", _ATTEMPT_COLS, values))
        for rep in reps or ():
            self._queue_rep(rep, aid)
        return aid

    @_never_raises(lambda: False)
    def add_rep(self, record: RepRecord) -> bool:
        """Store one repetition result. Saving the same (attempt, index, side) again replaces it."""
        return self._queue_rep(record, None)

    @_never_raises(lambda: False)
    def add_event(self, record: EventRecord) -> bool:
        """Store a discrete happening (join, leave, cannot-see, timeout, error ...)."""
        kind = _word(record.kind, "event.kind", 48)
        if kind is None:
            _complain("event.kind", record.kind)
            return False
        values = (
            _ident(record.session_id, "event.session_id"), self._stamp(record.t_utc, "event.t_utc"), kind,
            _integer(record.slot, "event.slot", 0, 64), _ident(record.attempt_id, "event.attempt_id"),
            _json(record.data, "event.data"),
        )
        return self._submit(_Op(_INSERT, "event", _EVENT_COLS, values))

    @_never_raises(lambda: False)
    def add_perf_sample(self, record: PerfSample) -> bool:
        """Store one performance sample (about every 5 s; this is also the heartbeat for the uptime report)."""
        now_mono = time.monotonic()
        with self._lock:
            previous, self._last_perf = self._last_perf, now_mono
        interval = _number(record.interval_s, "perf_sample.interval_s", 0.0, 86_400.0)
        if interval is None and record.t_utc is None and previous is not None and 0.0 < now_mono - previous <= 120.0:
            interval = round(now_mono - previous, 3)
        if interval is not None and interval <= 0.0:
            interval = None
        histogram = record.latency_hist
        if isinstance(histogram, LatencyHistogram):
            histogram = histogram.to_json()
        handover = record.handover_hist
        if isinstance(handover, LatencyHistogram):
            handover = handover.to_json()
        # The heartbeat's monotonic stamp (reports.reliability measures gaps with it). A row with an explicit wall
        # time (an import, a test) gets one only if it says so itself: now_mono would not belong to that time.
        t_mono = record.t_mono if record.t_mono is not None else (now_mono if record.t_utc is None else None)
        values = (
            self._stamp(record.t_utc, "perf_sample.t_utc"), interval,
            _number(record.fps_camera, "perf_sample.fps_camera", 0.0, 10_000.0),
            _number(record.fps_pipeline, "perf_sample.fps_pipeline", 0.0, 10_000.0),
            _number(record.fps_present, "perf_sample.fps_present", 0.0, 10_000.0),
            _json(record.stage_ms, "perf_sample.stage_ms"),
            _number(record.ms_p95_total, "perf_sample.ms_p95_total", 0.0, 3.6e6),
            _number(record.latency_ms_p50, "perf_sample.latency_ms_p50", 0.0, 3.6e6),
            _number(record.latency_ms_p95, "perf_sample.latency_ms_p95", 0.0, 3.6e6),
            _number(record.latency_ms_max, "perf_sample.latency_ms_max", 0.0, 3.6e6),
            _integer(record.latency_n, "perf_sample.latency_n", 0, 10**9),
            _json(histogram, "perf_sample.latency_hist"),
            _integer(record.dropped, "perf_sample.dropped", 0, 10**12),
            _integer(record.people, "perf_sample.people", 0, 10_000),
            _integer(record.engaged, "perf_sample.engaged", 0, 10_000),
            _flag(record.camera_ok), _word(record.mode, "perf_sample.mode", 24),
            _json(record.devices, "perf_sample.devices"),
            _number(record.memory_mb, "perf_sample.memory_mb", 0.0, 1e7),
            _number(t_mono, "perf_sample.t_mono", 0.0, 1e12),
            _number(record.handover_ms_p50, "perf_sample.handover_ms_p50", 0.0, 3.6e6),
            _number(record.handover_ms_p95, "perf_sample.handover_ms_p95", 0.0, 3.6e6),
            _json(handover, "perf_sample.handover_hist"),
            _integer(record.latency_excluded, "perf_sample.latency_excluded", 0, 10**9),
        )
        return self._submit(_Op(_INSERT, "perf_sample", _PERF_COLS, values))

    @_never_raises(lambda: False)
    def add_survey(self, record: SurveyRecord) -> bool:
        """Store one satisfaction answer. A rating that is not a whole number from 1 to 5 is refused (not clamped)."""
        rating = _integer(record.rating, "survey.rating", 1, 5)
        if rating is None:
            _complain("survey.rating", record.rating)
            return False
        values = (
            _ident(record.session_id, "survey.session_id"), _ident(record.participant_id, "survey.participant_id"),
            self._stamp(record.t_utc, "survey.t_utc"), rating, _json(record.answers, "survey.answers"),
        )
        return self._submit(_Op(_INSERT, "survey", _SURVEY_COLS, values))

    @_never_raises(lambda: False)
    def add_calibration(self, record: CalibrationRecord) -> bool:
        """Store a camera calibration result (applied or not)."""
        values = (
            self._stamp(record.t_utc, "calibration.t_utc"), _json(record.camera, "calibration.camera"),
            _json(record.diagnostics, "calibration.diagnostics"), int(bool(record.applied)),
        )
        return self._submit(_Op(_INSERT, "calibration", _CALIBRATION_COLS, values))

    @_never_raises(lambda: False)
    def add_health(self, record: HealthRecord) -> bool:
        """Store a life-cycle or fault entry (start, stop, crash, restart, camera_lost, camera_restored, degraded)."""
        component = _word(record.component, "health.component", 24)
        kind = _word(record.kind, "health.kind", 24)
        if component is None or kind is None:
            _complain("health.component / kind", (record.component, record.kind))
            return False
        if kind not in schema.HEALTH_KINDS:
            self._unknown_word("health.kind", kind, schema.HEALTH_KINDS)
        values = (self._stamp(record.t_utc, "health.t_utc"), component, kind, _json(record.data, "health.data"))
        return self._submit(_Op(_INSERT, "health", _HEALTH_COLS, values))

    @_never_raises(lambda: False)
    def add_measurement(self, record: MeasurementRecord) -> bool:
        """Store a KPI value measured outside the kiosk, e.g. ``joint_accuracy`` from the validation protocol."""
        key = _word(record.key, "measurement.key", 64)
        value = _number(record.value, "measurement.value")
        if key is None or value is None:
            _complain("measurement.key / value", (record.key, record.value))
            return False
        values = (
            self._stamp(record.t_utc, "measurement.t_utc"), key, value,
            _integer(record.n, "measurement.n", 0, 10**12), _text(record.method, 160),
            _json(record.details, "measurement.details"),
        )
        return self._submit(_Op(_INSERT, "measurement", _MEASUREMENT_COLS, values))

    @_never_raises(lambda: None)
    def add_trace(self, record: TraceRecord) -> str | None:
        """Store the keypoint trace of an attempt - only while traces are enabled; returns the trace id or ``None``.

        The trace is reduced to about ``trace_hz`` frames per second by keeping every n-th frame, and stored as
        numbers only (float32 pixel coordinates, uint8 confidences).
        """
        if not self._traces_enabled:
            return None
        session_id = _ident(record.session_id, "trace.session_id")
        encoded = _encode_trace(record, self._trace_hz)
        if session_id is None or encoded is None:
            _warn("trace", "posekiosk.data: keypoint trace ignored (no session id, or the arrays are not [T, L, 2] numbers)")
            return None
        hz, frames, landmarks, xy_bytes, conf_bytes = encoded
        tid = _ident(record.id, "trace.id") or new_id("t")
        record.id = tid
        names = None
        if record.landmarks is not None and len(record.landmarks) == landmarks:
            names = _json([str(n) for n in record.landmarks], "trace.landmarks")
        width = height = None
        if record.image_size is not None and len(record.image_size) == 2:
            width = _integer(record.image_size[0], "trace.width_px", 1, 100_000)
            height = _integer(record.image_size[1], "trace.height_px", 1, 100_000)
        values = (
            tid, session_id, _ident(record.attempt_id, "trace.attempt_id"),
            _ident(record.participant_id, "trace.participant_id"), self._stamp(record.t_utc, "trace.t_utc"),
            hz, frames, landmarks, width, height, names, xy_bytes, conf_bytes,
        )
        self._submit(_Op(_UPSERT, "trace", _TRACE_COLS, values))
        return tid

    @_never_raises(lambda: False)
    def set_traces_enabled(self, enabled: bool) -> bool:
        """Switch keypoint traces on or off (an administrator's decision for a study). The switch is logged as an event."""
        enabled = bool(enabled)
        if enabled == self._traces_enabled:
            return True
        self._traces_enabled = enabled
        _log.warning("posekiosk.data: keypoint traces %s", "ENABLED (study mode)" if enabled else "disabled")
        self.add_event(EventRecord(kind="trace_recording", data={"enabled": enabled, "hz": self._trace_hz}))
        return True

    # ----------------------------------------------------------------------------------------------- flushing, closing
    @_never_raises(lambda: False)
    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until everything queued so far is committed. False if that did not happen within ``timeout`` seconds."""
        if self._readonly:
            return True
        if threading.current_thread() is self._thread:
            return False
        with self._cv:
            if not self._queue and not self._working:
                return True
        marker = _Op(_FLUSH)
        marker.event = threading.Event()
        if not self._submit(marker):
            return False
        return marker.event.wait(max(0.0, float(timeout))) and marker.ok

    @_never_raises(lambda: False)
    def close(self, timeout: float = 5.0) -> bool:
        """Commit what is queued, checkpoint, and stop the writer thread. True if nothing was left behind.

        If the database stays unavailable for ``timeout`` seconds, the remaining rows are parked in the pending
        journal and replayed on the next start. The store stays usable: a later write simply starts the writer again.
        """
        if self._readonly or threading.current_thread() is self._thread:
            return self._readonly
        budget = max(0.0, float(timeout))
        with self._cv:
            if not self._running:
                return not self._queue
            marker = _Op(_STOP)
            marker.event = threading.Event()
            marker.t = time.monotonic()
            self._queue.append(marker)
            self._urgent += 1
            self._stop_deadline = marker.t + budget
            self._cv.notify_all()
        finished = marker.event.wait(budget + self._busy_timeout_s + 2.0)
        thread = self._thread
        if finished and thread is not None:
            thread.join(1.0)
        return finished and marker.ok

    # ----------------------------------------------------------------------------------------------------- maintenance
    @_never_raises(lambda: MaintenanceResult(error="internal error"))
    def purge(
        self,
        older_than_days: float,
        *,
        operational_days: float | None = None,
        files: bool = True,
        wait_s: float = 30.0,
    ) -> MaintenanceResult:
        """Retention purge: delete every session that started more than ``older_than_days`` days ago.

        With a session go its participants, attempts, repetitions, surveys, traces and events. Events and surveys
        that belong to no session are deleted by their own age. ``operational_days`` (default: keep) applies a
        separate limit to performance samples, the health log and calibrations (the calibration currently in use is
        always kept; ``measurement`` rows are never purged). With ``files`` the export folders and moved-aside
        database copies older than the limit are removed too. The deletion runs on the writer thread after
        everything already queued; the call waits up to ``wait_s`` seconds for the result.
        """
        days = _number(older_than_days, "purge.older_than_days", 0.0)
        if days is None:
            return MaintenanceResult(error="older_than_days must be a non-negative number")
        operational = _number(operational_days, "purge.operational_days", 0.0)
        now = self._clock()
        cutoff = now - timedelta(days=days)
        operational_cutoff = None if operational is None else now - timedelta(days=operational)
        return self._maintenance(lambda conn: self._purge(conn, cutoff, operational_cutoff, files), wait_s)

    @_never_raises(lambda: MaintenanceResult(error="internal error"))
    def wipe_participant_data(
        self, *, everything: bool = False, files: bool = True, wait_s: float = 60.0
    ) -> MaintenanceResult:
        """Remove all visitor-derived data: sessions, participants, attempts, repetitions, events, surveys, traces.

        With ``files`` (default) the copies outside the database go too: the pending journal, moved-aside database
        files and every export folder. ``everything=True`` also clears performance samples, the health log,
        calibrations and measurements. Deleted pages are overwritten (``secure_delete``), the WAL is truncated and the
        file is rebuilt (``VACUUM``); what the storage device itself may retain is outside the reach of software.
        A ``health`` row of kind ``maintenance`` records that the wipe took place.
        """
        return self._maintenance(lambda conn: self._wipe(conn, everything, files), wait_s)

    @_never_raises(lambda: MaintenanceResult(error="internal error"))
    def delete_traces(self, wait_s: float = 30.0) -> MaintenanceResult:
        """Remove all keypoint traces (end of a study) and leave everything else in place."""
        return self._maintenance(self._delete_traces, wait_s)

    # -------------------------------------------------------------------------------------------------------- read API
    @contextmanager
    def reading(self, *, flush: bool = True) -> Iterator[sqlite3.Connection | None]:
        """A short-lived read-only connection for reports and exports, or ``None`` if there is nothing to read.

        With ``flush`` the store first waits briefly for its own queued rows, so a caller sees what it just wrote.
        The connection is closed on exit. Errors raised by the caller's own queries propagate to the caller; report
        them with :meth:`note_read_error` so that a damaged database gets checked.
        """
        conn = self._reader(flush)
        try:
            yield conn
        finally:
            _close_quietly(conn)

    @_never_raises(list)
    def query(
        self, sql: str, params: Sequence[Any] | Mapping[str, Any] = (), *, flush: bool = True
    ) -> list[dict[str, Any]]:
        """Run one read-only SQL query and return the rows as dictionaries; an empty list on any problem."""
        with self.reading(flush=flush) as conn:
            if conn is None:
                return []
            try:
                cursor = conn.execute(sql, params)
                names = [column[0] for column in cursor.description or ()]
                return [dict(zip(names, row)) for row in cursor]
            except sqlite3.Error as exc:
                self.note_read_error(exc)
                return []

    @_never_raises(list)
    def rows(
        self,
        table: str,
        start: datetime | date | str | None = None,
        end: datetime | date | str | None = None,
        *,
        tz: tzinfo | None = None,
        where: Mapping[str, Any] | None = None,
        limit: int | None = None,
        newest_first: bool = False,
    ) -> list[dict[str, Any]]:
        """Rows of ``table`` as dictionaries with their JSON columns decoded.

        ``start`` / ``end`` select a date range as described in :func:`posekiosk.data.schema.resolve_range` and
        :func:`posekiosk.data.schema.range_filter`; ``where`` adds ``column = value`` conditions (unknown columns are
        ignored). Unknown tables, a missing or unreadable database and undecodable JSON never raise.
        """
        spec = schema.TABLES.get(table)
        if spec is None:
            return []
        lo, hi = schema.resolve_range(start, end, tz)
        condition, params = schema.range_filter(table, lo, hi)
        for name, value in (where or {}).items():
            if name in spec.column_names:
                condition += f" AND {name} IS ?"
                params.append(value)
        sql = (f"SELECT {', '.join(spec.column_names)} FROM {table} WHERE {condition} "
               f"ORDER BY {schema.order_by(table, newest_first)}")
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))
        return [schema.decode_row(table, row) for row in self.query(sql, params)]

    @_never_raises(lambda: 0)
    def count(self, table: str) -> int:
        """Number of rows in ``table`` (0 if it cannot be read)."""
        if table not in schema.TABLES:
            return 0
        found = self.query(f"SELECT COUNT(*) AS n FROM {table}")
        return int(found[0]["n"]) if found else 0

    @_never_raises(lambda: None)
    def latest_calibration(self, applied_only: bool = True) -> dict[str, Any] | None:
        """The most recent calibration row (by default the most recent one that was applied), or ``None``."""
        found = self.rows("calibration", where={"applied": 1} if applied_only else None, limit=1, newest_first=True)
        return found[0] if found else None

    @_never_raises(lambda: None)
    def get_meta(self, key: str) -> str | None:
        """A fact about the database file (``created_utc``, ``last_purge_utc``, ``last_wipe_utc``), or ``None``."""
        found = self.query("SELECT value FROM meta WHERE key = ?", (str(key),))
        return None if not found or found[0]["value"] is None else str(found[0]["value"])

    @_never_raises(dict)
    def pragmas(self, wait_s: float = 5.0) -> dict[str, Any]:
        """Settings of the write connection, for diagnostics: ``journal_mode``, ``synchronous`` (1 = NORMAL),
        ``foreign_keys``, ``secure_delete`` and ``user_version``. Opens the database; empty if it is unavailable."""
        names = ("journal_mode", "synchronous", "foreign_keys", "secure_delete", "user_version")
        ok, result = self._call(lambda conn: {n: conn.execute(f"PRAGMA {n}").fetchone()[0] for n in names}, wait_s)
        return dict(result) if ok and isinstance(result, dict) else {}

    @_never_raises(lambda: None)
    def note_read_error(self, exc: BaseException) -> None:
        """Tell the store that a read failed. If it looks like damage, the writer checks the file and recovers."""
        kind = _classify(exc)
        held = _gate(f"read:{kind}")
        if held is not None:
            _log.warning("posekiosk.data: read failed (%s: %s)%s", type(exc).__name__, exc,
                         f" ({held} similar suppressed)" if held else "")
        if kind != "corrupt" or self._readonly or self._verify_queued:
            return
        self._verify_queued = True
        check = _Op(_CALL)
        check.fn = self._verify
        self._submit(check)

    # ================================================================================================ caller-side internals
    def _stamp(self, value: TimeLike, name: str) -> str:
        """A stored-format timestamp for ``value`` (now if it is ``None`` or unusable)."""
        if value is not None:
            try:
                return schema.utc_iso(value)
            except (ValueError, OverflowError, OSError):
                _complain(name, value)
        return schema.utc_iso(self._clock())

    def _duration(
        self, key: str, given: Any, started: TimeLike, ended: TimeLike, finished: bool, now_mono: float, name: str
    ) -> float | None:
        """Duration for a session / attempt row: explicit, else monotonic since the first save, else wall clock."""
        with self._lock:
            first = self._starts.get(key)
            if first is None and not finished and started is None:
                if len(self._starts) >= 4096:  # rows that were never ended; forget the oldest
                    del self._starts[next(iter(self._starts))]
                self._starts[key] = now_mono
            if finished:
                self._starts.pop(key, None)
        duration = _number(given, name, 0.0, 365 * 86_400.0)
        if duration is not None or not finished:
            return duration
        if first is not None and ended is None:
            return round(max(0.0, now_mono - first), 3)
        if started is not None and ended is not None:
            begin, finish = self._parse(started), self._parse(ended)
            if begin is not None and finish is not None and finish >= begin:
                return round((finish - begin).total_seconds(), 3)
        return None

    @staticmethod
    def _parse(value: TimeLike) -> datetime | None:
        try:
            return schema.parse_utc(schema.utc_iso(value))
        except (ValueError, OverflowError, OSError):
            return None

    @staticmethod
    def _unknown_word(name: str, value: str, known: Sequence[str]) -> None:
        _warn(f"word:{name}:{value}", "posekiosk.data: %s = %r is not one of %s; stored as given", name, value,
              ", ".join(known))

    def _queue_rep(self, record: RepRecord, attempt_id: str | None) -> bool:
        aid = attempt_id or _ident(record.attempt_id, "rep.attempt_id")
        index = _integer(record.index, "rep.index", 0, 1_000_000)
        if aid is None or index is None:
            _complain("rep.attempt_id / index", (record.attempt_id, record.index))
            return False
        values = (
            aid, index, _word(record.side, "rep.side", 16) or "none", _unit(record.score, "rep.score"),
            _number(record.reach, "rep.reach", 0.0, 10.0), _unit(record.form, "rep.form"),
            _number(record.hold_s, "rep.hold_s", 0.0, 86_400.0),
            _number(record.duration_s, "rep.duration_s", 0.0, 86_400.0), self._stamp(record.t_utc, "rep.t_utc"),
        )
        return self._submit(_Op(_REPLACE, "rep", _REP_COLS, values))

    def _submit(self, op: _Op) -> bool:
        """Queue an operation for the writer thread; never blocks on the database."""
        if self._readonly:
            return False
        start = False
        with self._cv:
            if op.kind in _DATA_KINDS and len(self._queue) >= self._max_queue:
                self._dropped += 1
                dropped = self._dropped
            else:
                dropped = 0
                op.t = time.monotonic()
                self._queue.append(op)
                if op.event is not None:
                    self._urgent += 1
                if not self._running:
                    self._running = True
                    start = True
                self._cv.notify_all()
        if dropped:
            held = _gate("overflow")
            if held is not None:
                _log.error("posekiosk.data: write queue is full (%d rows); dropping new rows (%d dropped so far) - "
                           "the database has been unavailable for too long", self._max_queue, dropped)
            return False
        if start:
            self._start_writer()
        return True

    def _start_writer(self) -> None:
        thread = threading.Thread(target=self._writer_main, name="posekiosk-data-writer", daemon=True)
        self._thread = thread
        _live.add(self)
        try:
            thread.start()
        except RuntimeError:
            # The interpreter is shutting down and refuses new threads: write what is queued right here.
            self._thread = threading.current_thread()
            try:
                self._writer_main(linger=False)
            finally:
                self._thread = None

    def _call(self, fn: Callable[[sqlite3.Connection], Any], wait_s: float) -> tuple[bool, Any]:
        """Run ``fn(connection)`` on the writer thread, after everything already queued. ``(ok, result or error)``."""
        if self._readonly:
            return False, "store is read-only"
        if threading.current_thread() is self._thread:
            return False, "cannot be called from the writer thread"
        op = _Op(_CALL)
        op.fn = fn
        op.event = threading.Event()
        if not self._submit(op):
            return False, "could not be queued"
        if not op.event.wait(max(0.0, float(wait_s))):
            return False, "timed out; the operation is still queued"
        return op.ok, op.result

    def _maintenance(self, fn: Callable[[sqlite3.Connection], MaintenanceResult], wait_s: float) -> MaintenanceResult:
        ok, result = self._call(fn, wait_s)
        if ok and isinstance(result, MaintenanceResult):
            return result
        return MaintenanceResult(error=str(result) if result is not None else "failed")

    def _reader(self, flush: bool) -> sqlite3.Connection | None:
        conn: sqlite3.Connection | None = None
        try:
            if flush and not self._readonly and self._state not in ("locked", "unavailable"):
                # See our own queued rows. Pointless while the database cannot be written: then read what is there.
                self.flush(_READ_FLUSH_S)
            if not self._path.is_file():
                return None
            if not self._readonly and not self._schema_ready:
                # An existing file may be of an older schema version: let the writer open (and migrate) it first.
                self._call(lambda _conn: None, self._busy_timeout_s + 3.0)
            conn = sqlite3.connect(self._path.resolve().as_uri() + "?mode=ro", uri=True,
                                   timeout=self._busy_timeout_s, check_same_thread=False)
            conn.execute("PRAGMA query_only = ON")
            return conn
        except Exception as exc:  # noqa: BLE001 - a reader must never raise into the caller
            _close_quietly(conn)
            self.note_read_error(exc)
            return None

    # ================================================================================================ writer thread
    def _writer_main(self, linger: bool = True) -> None:
        """Body of the writer thread: take work from the queue until told to stop. Never raises."""
        self._exit_when_idle = not linger
        while True:
            work: list[_Op] | None = None
            try:
                work = self._next_work()
                if work is None:
                    # Idle and asked to stop. Release the connection first and only then give up the writer role:
                    # once _running is False another thread may be started, and it must not find a half-closed one.
                    if self._conn is not None:
                        self._checkpoint("TRUNCATE")
                        self._close_connection()
                    if self._state != "unavailable":
                        self._state = "closed"
                    with self._cv:
                        if not self._queue:
                            self._running = False
                            return
                elif not work:
                    self._housekeeping()
                elif work[0].kind == _STOP:
                    self._handle_stop(work[0])
                elif work[0].kind == _CALL:
                    self._handle_call(work[0])
                else:
                    self._handle_batch(work)
            except Exception:  # noqa: BLE001 - a bug here must cost one batch, not the writer
                _log.exception("posekiosk.data: writer thread hit an unexpected error; the current batch is dropped")
                with self._cv:
                    self._inflight = 0
                for op in work or ():
                    if op.kind in _DATA_KINDS:
                        self._dropped += 1
                    self._resolve(op, False, "internal error")
            finally:
                if work:
                    with self._cv:
                        self._working = False

    def _next_work(self) -> list[_Op] | None:
        """Block until there is something to do. ``[]`` means housekeeping, ``None`` means idle and asked to stop."""
        with self._cv:
            while True:
                now = time.monotonic()
                if self._queue:
                    head = self._queue[0]
                    if head.kind in (_CALL, _STOP):
                        self._working = True
                        return [self._queue.popleft()]
                    wait = 0.0
                    if self._retry_at > now:  # the database was unavailable a moment ago: back off
                        wait = self._retry_at - now
                        if self._stop_deadline is not None:
                            wait = min(wait, max(0.0, self._stop_deadline - now))
                    elif head.kind in _DATA_KINDS and self._urgent <= 0 and len(self._queue) < self._max_batch:
                        wait = head.t + self._flush_interval_s - now  # let a batch build up
                    if wait > 0.0:
                        self._cv.wait(wait)
                        continue
                    batch: list[_Op] = []
                    while self._queue and len(batch) < self._max_batch and self._queue[0].kind not in (_CALL, _STOP):
                        batch.append(self._queue.popleft())
                    self._inflight = sum(1 for op in batch if op.kind in _DATA_KINDS)
                    self._working = True
                    return batch
                if self._exit_when_idle:
                    return None
                if self._dirty and self._conn is not None:
                    due = self._last_checkpoint + self._checkpoint_interval_s - now
                    if due <= 0.0:
                        return []
                    self._cv.wait(due)
                else:
                    self._cv.wait()

    def _resolve(self, op: _Op, ok: bool, result: Any = None) -> None:
        op.ok = ok
        if result is not None or op.result is None:
            op.result = result
        if op.event is not None:
            with self._cv:
                self._urgent = max(0, self._urgent - 1)
            op.event.set()

    def _handle_batch(self, batch: list[_Op]) -> None:
        outcome = self._write_batch(batch)
        if outcome == _DONE:
            with self._cv:
                self._inflight = 0
            self._failures = 0
            self._maybe_auto_purge()
            return
        # The database is unavailable: put the rows back in front and try again later.
        with self._cv:
            self._queue.extendleft(reversed(batch))
            self._inflight = 0
            now = time.monotonic()
            if outcome == _RETRY_NOW:
                self._retry_at = 0.0
            else:
                self._failures += 1
                delay = min(self._retry_max_s, self._retry_min_s * 2.0 ** min(self._failures - 1, 16))
                self._retry_at = now + delay
            give_up = self._stop_deadline is not None and now >= self._stop_deadline
        if give_up:
            self._abandon()

    def _write_batch(self, batch: list[_Op]) -> str:
        if any(op.kind in _DATA_KINDS for op in batch):
            conn = self._connection()
            if conn is None:
                return _RETRY_LATER
            try:
                conn.execute("BEGIN IMMEDIATE")
                written, rejected = self._apply(conn, batch)
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                self._rollback(conn)
                return self._after_database_error(exc, f"{self._inflight} row(s) wait in memory")
            self._written += written
            self._rejected += rejected
            self._dirty = self._dirty or written > 0
            self._state = "open"
        for op in batch:  # everything queued before a flush marker is now on disk (or was refused as a row)
            if op.kind == _FLUSH:
                self._resolve(op, True)
        return _DONE

    def _apply(self, conn: sqlite3.Connection, ops: Sequence[_Op]) -> tuple[int, int]:
        """Execute data operations inside the open transaction. A row at fault is skipped; other errors propagate."""
        written = rejected = 0
        for op in ops:
            if op.kind not in _DATA_KINDS:
                continue
            key = (op.kind, op.table, op.columns)
            sql = self._sql.get(key)
            if sql is None:
                sql = self._sql[key] = _statement(*key)
            try:
                cursor = conn.execute(sql, op.values)
            except sqlite3.Error as exc:
                if _classify(exc) != "row":
                    raise
                rejected += 1
                held = _gate(f"reject:{op.table}")
                if held is not None:
                    _log.warning("posekiosk.data: a %s row was refused by the database (%s: %s)%s", op.table,
                                 type(exc).__name__, exc, f" ({held} similar suppressed)" if held else "")
                continue
            if op.kind == _END_SESSION and cursor.rowcount == 0:
                rejected += 1
                _log.warning("posekiosk.data: end_session for unknown session %s ignored", op.values[-1])
            else:
                written += 1
        return written, rejected

    def _handle_call(self, op: _Op) -> None:
        conn = self._connection()
        if conn is None or op.fn is None:
            self._resolve(op, False, "database unavailable")
            return
        try:
            result = op.fn(conn)
        except sqlite3.Error as exc:
            self._rollback(conn)
            self._after_database_error(exc, "a maintenance step failed")
            self._resolve(op, False, f"{type(exc).__name__}: {exc}")
            return
        self._dirty = True
        self._resolve(op, True, result)

    def _handle_stop(self, op: _Op) -> None:
        if self._conn is not None:
            self._checkpoint("TRUNCATE")
            self._close_connection()
        with self._cv:
            self._stop_deadline = None
        self._exit_when_idle = True
        self._state = "closed"
        self._resolve(op, True)

    def _abandon(self) -> None:
        """A close is waiting and the database stays unavailable: park the queued rows on disk and let go."""
        with self._cv:
            ops = list(self._queue)
            self._queue.clear()
            self._stop_deadline = None
            self._retry_at = 0.0
        self._exit_when_idle = True
        self._park([op for op in ops if op.kind in _DATA_KINDS])
        for op in ops:
            if op.kind not in _DATA_KINDS:
                self._resolve(op, False, "database unavailable")

    def _housekeeping(self) -> None:
        if self._conn is not None and self._dirty:
            self._checkpoint("PASSIVE")
        self._maybe_auto_purge()

    # ------------------------------------------------------------------------------------------- connection and recovery
    def _connection(self) -> sqlite3.Connection | None:
        """The write connection, opening (and if necessary repairing) the database first. ``None`` if unavailable."""
        if self._conn is not None:
            return self._conn
        for attempt in range(2):  # the second round runs on a fresh file after a broken one was moved aside
            try:
                self._conn = self._open()
            except (sqlite3.Error, OSError) as exc:
                kind = _classify(exc) if isinstance(exc, sqlite3.Error) else "io"
                self._last_error = f"{type(exc).__name__}: {exc}"
                if attempt == 0 and kind in ("corrupt", "readonly", "schema") and self._quarantine(kind, exc):
                    continue
                self._state = "locked" if kind == "busy" else "unavailable"
                held = _gate(f"open:{kind}")
                if held is not None:
                    _log.error("posekiosk.data: cannot open %s (%s); rows are kept in memory and the open is retried%s",
                               self._path, self._last_error, f" ({held} similar suppressed)" if held else "")
                return None
            self._schema_ready = True
            self._state = "open"
            self._last_checkpoint = time.monotonic()
            return self._conn
        return None

    def _open(self) -> sqlite3.Connection:
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._path
        if not path.exists():
            # A write-ahead log without its database must never be replayed into a new file.
            for suffix in ("-wal", "-shm"):
                Path(f"{path}{suffix}").unlink(missing_ok=True)
        unclean = _file_size(Path(f"{path}-wal")) > 0  # no clean close last time (or another process has it open)
        conn = sqlite3.connect(os.fspath(path), timeout=self._busy_timeout_s, isolation_level=None,
                               check_same_thread=False)
        try:
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute(f"PRAGMA journal_size_limit = {_WAL_SIZE_LIMIT:d}")
            if unclean:
                verdict = conn.execute("PRAGMA quick_check(1)").fetchone()
                if verdict is None or str(verdict[0]).strip().lower() != "ok":
                    raise _CorruptError(f"integrity check failed: {verdict[0] if verdict else 'no result'}")
            try:
                before, after = schema.migrate(conn)
            except sqlite3.Error as exc:
                if _classify(exc) != "row":
                    raise
                # A migration step does not apply: the file holds somebody else's tables, not an older version of ours.
                raise _SchemaError(f"migration failed: {exc}") from exc
            problems = schema.verify(conn)
            if problems:
                raise _SchemaError("; ".join(problems))
            self._after_open(conn)
        except BaseException:
            _close_quietly(conn)
            raise
        if mode is None or str(mode[0]).lower() != "wal":
            _log.warning("posekiosk.data: %s is not in WAL mode (%s); readers may block the writer", path, mode)
        if after != before:
            _log.info("posekiosk.data: database schema %s -> %s (%s)", before, after, path)
        return conn

    def _after_open(self, conn: sqlite3.Connection) -> None:
        """First writes on a newly opened database: prove it is writable, log pending health rows, replay the journal."""
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('created_utc', ?)", (self.now_utc(),))
            for row in self._pending_health:
                conn.execute(_statement(_INSERT, "health", _HEALTH_COLS), row)
            conn.execute("COMMIT")
        except BaseException:
            self._rollback(conn)
            raise
        self._pending_health.clear()
        self._replay_parked(conn)

    def _after_database_error(self, exc: sqlite3.Error, context: str) -> str:
        """Decide what to do after a statement outside the per-row guard failed. Returns a retry outcome."""
        kind = _classify(exc)
        self._last_error = f"{type(exc).__name__}: {exc}"
        if kind == "busy":
            self._state = "locked"
            held = _gate("busy")
            if held is not None:
                _log.warning("posekiosk.data: database is locked by another connection; %s%s", context,
                             f" ({held} similar suppressed)" if held else "")
            return _RETRY_LATER
        self._close_connection()
        if kind in ("corrupt", "readonly", "schema") and self._quarantine(kind, exc):
            self._connection()  # start the fresh database now: the incident is on record even if nothing else follows
            return _RETRY_NOW
        self._state = "unavailable"
        held = _gate(f"db:{kind}")
        if held is not None:
            _log.error("posekiosk.data: database error (%s); %s%s", self._last_error, context,
                       f" ({held} similar suppressed)" if held else "")
        return _RETRY_LATER

    def _quarantine(self, kind: str, exc: BaseException) -> bool:
        """Move an unusable database file (and its WAL files) aside so that a fresh one can be started.

        Returns True if the path is now free. The moved file is kept for manual recovery; nothing is deleted except
        WAL files that cannot be moved (they must not be replayed into the new database).
        """
        if self._quarantines >= _MAX_QUARANTINES:
            return False
        _close_quietly(self._conn)
        self._conn = None
        label = {"corrupt": "corrupt", "readonly": "readonly", "schema": "incompatible"}[kind]
        stamp = f"{self._clock().astimezone(timezone.utc):%Y%m%dT%H%M%SZ}"
        target = self._path.with_name(f"{self._path.name}.{label}-{stamp}")
        serial = 1
        while target.exists():
            serial += 1
            target = self._path.with_name(f"{self._path.name}.{label}-{stamp}-{serial}")
        moved: str | None = None
        failure: OSError | None = None
        for pause in (0.0, 0.05, 0.25):  # a scanner or a just-closed handle may hold the file for a moment
            if pause:
                time.sleep(pause)
            try:
                os.replace(self._path, target)
                moved = target.name
                failure = None
                break
            except FileNotFoundError:
                failure = None  # somebody else already moved it; the path is free
                break
            except OSError as err:
                failure = err
        if failure is not None:
            held = _gate("quarantine")
            if held is not None:
                _log.error("posekiosk.data: database %s is unusable (%s) and cannot be moved aside (%s)", self._path, exc,
                           failure)
            return False
        # The file is out of the way: from here on the incident is on record, whatever happens to the WAL files.
        self._quarantines += 1
        self._schema_ready = False
        details = {"reason": f"database_{label}", "moved_to": moved, "error": f"{type(exc).__name__}: {exc}"[:300]}
        self._pending_health.append((self.now_utc(), "data", "degraded", _json(details, "health.data")))
        _log.error("posekiosk.data: database %s was %s (%s); moved aside as %s and starting a fresh database",
                   self._path.name, label, exc, moved or "(already gone)")
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self._path}{suffix}")
            try:
                if moved is not None:
                    os.replace(sidecar, Path(f"{target}{suffix}"))
                else:
                    sidecar.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
            except OSError:
                try:
                    sidecar.unlink(missing_ok=True)
                except OSError as err:
                    # _open() tries again to remove it and refuses to start a database next to a foreign WAL.
                    _log.error("posekiosk.data: stale %s cannot be removed (%s); no new database can be started yet",
                               sidecar.name, err)
                    return False
        return True

    def _close_connection(self) -> None:
        _close_quietly(self._conn)
        self._conn = None

    @staticmethod
    def _rollback(conn: sqlite3.Connection) -> None:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _checkpoint(self, mode: str) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            conn.execute(f"PRAGMA wal_checkpoint({mode})").fetchall()
        except sqlite3.Error as exc:
            _log.debug("posekiosk.data: checkpoint (%s) did not run: %s", mode, exc)
        self._dirty = False
        self._last_checkpoint = time.monotonic()

    def _verify(self, conn: sqlite3.Connection) -> None:
        """Integrity check requested after a failed read; a damaged file is moved aside by the error handler."""
        self._verify_queued = False
        verdict = conn.execute("PRAGMA quick_check(1)").fetchone()
        if verdict is None or str(verdict[0]).strip().lower() != "ok":
            raise _CorruptError(f"integrity check failed: {verdict[0] if verdict else 'no result'}")

    # ------------------------------------------------------------------------------------------------ pending journal
    def _park(self, ops: Sequence[_Op]) -> None:
        """Append rows that could not be written to the pending journal (replayed by the next start)."""
        if not ops:
            return
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            with open(self.pending_path, "a", encoding="utf-8", newline="\n") as handle:
                for op in ops:
                    values = [{"b64": base64.b64encode(v).decode("ascii")} if isinstance(v, bytes) else v
                              for v in op.values]
                    handle.write(json.dumps({"k": op.kind, "t": op.table, "c": list(op.columns), "v": values},
                                            ensure_ascii=False, separators=(",", ":")))
                    handle.write("\n")
        except (OSError, TypeError, ValueError) as exc:
            self._dropped += len(ops)
            _log.error("posekiosk.data: %d row(s) could not be written and could not be parked (%s); they are lost",
                       len(ops), exc)
            return
        self._parked += len(ops)
        _log.warning("posekiosk.data: database unavailable at close; %d row(s) parked in %s for the next start",
                     len(ops), self.pending_path.name)

    def _replay_parked(self, conn: sqlite3.Connection) -> None:
        """Write the rows of the pending journal (if any) and remove it."""
        path = self.pending_path
        if not path.is_file():
            return
        ops: list[_Op] = []
        skipped = 0
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if len(ops) >= self._max_queue:
                        skipped += 1
                        continue
                    op = _parked_op(line)
                    if op is None:
                        skipped += bool(line.strip())
                    else:
                        ops.append(op)
        except (OSError, UnicodeError) as exc:
            _log.error("posekiosk.data: pending journal %s is unreadable (%s)", path.name, exc)
        written = rejected = 0
        if ops:
            conn.execute("BEGIN IMMEDIATE")
            try:
                written, rejected = self._apply(conn, ops)
                conn.execute("COMMIT")
            except BaseException:
                self._rollback(conn)
                raise  # the journal stays; the next open tries again
        self._written += written
        self._rejected += rejected
        try:
            path.unlink()
        except OSError:
            try:
                path.write_bytes(b"")  # cannot delete: at least make sure it is not replayed twice
            except OSError as exc:
                _log.error("posekiosk.data: pending journal %s cannot be removed (%s)", path.name, exc)
        _log.warning("posekiosk.data: replayed %d parked row(s) from the previous run (%d refused, %d unreadable)",
                     written, rejected, skipped)

    # --------------------------------------------------------------------------------------- maintenance (writer thread)
    def _maybe_auto_purge(self) -> None:
        if self._retention_days is None or self._conn is None:
            return
        now = time.monotonic()
        if self._last_auto_purge is not None and now - self._last_auto_purge < _AUTO_PURGE_EVERY_S:
            return
        self._last_auto_purge = now
        conn = self._conn
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'last_purge_utc'").fetchone()
            last = schema.parse_utc(row[0]) if row else None
            current = self._clock()
            if last is not None and timedelta(0) <= current - last < timedelta(hours=20):
                return
            self._purge(conn, current - timedelta(days=self._retention_days), None, True)
        except sqlite3.Error as exc:
            self._rollback(conn)
            _log.warning("posekiosk.data: automatic retention purge did not run (%s)", exc)

    def _purge(
        self, conn: sqlite3.Connection, cutoff: datetime, operational_cutoff: datetime | None, files: bool
    ) -> MaintenanceResult:
        cut = schema.utc_iso(cutoff)
        tables = list(schema.PARTICIPANT_TABLES)
        if operational_cutoff is not None:
            tables += ["perf_sample", "health", "calibration"]
        conn.execute("BEGIN IMMEDIATE")
        try:
            before = _row_counts(conn, tables)
            conn.execute("DELETE FROM session WHERE started_utc < ?", (cut,))  # children follow by ON DELETE CASCADE
            conn.execute("DELETE FROM event WHERE session_id IS NULL AND t_utc < ?", (cut,))
            conn.execute("DELETE FROM survey WHERE session_id IS NULL AND t_utc < ?", (cut,))
            if operational_cutoff is not None:
                op_cut = schema.utc_iso(operational_cutoff)
                conn.execute("DELETE FROM perf_sample WHERE t_utc < ?", (op_cut,))
                conn.execute("DELETE FROM health WHERE t_utc < ?", (op_cut,))
                conn.execute(
                    "DELETE FROM calibration WHERE t_utc < ? AND id NOT IN "
                    "(SELECT id FROM calibration WHERE applied = 1 ORDER BY t_utc DESC, id DESC LIMIT 1)", (op_cut,))
            after = _row_counts(conn, tables)
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_purge_utc', ?)", (self.now_utc(),))
            conn.execute("COMMIT")
        except BaseException:
            self._rollback(conn)
            raise
        removed = {name: before[name] - after[name] for name in tables if before[name] != after[name]}
        self._dirty = True
        self._checkpoint("TRUNCATE")  # deleted rows must not live on in the write-ahead log
        gone = self._remove_files(cutoff) if files else []
        if removed or gone:
            self._log_maintenance(conn, {"action": "purge", "before_utc": cut, "rows": removed, "files": len(gone)})
            _log.info("posekiosk.data: retention purge removed %s and %d file(s)", removed or "no rows", len(gone))
        return MaintenanceResult(ok=True, rows=removed, files=gone)

    def _wipe(self, conn: sqlite3.Connection, everything: bool, files: bool) -> MaintenanceResult:
        tables = list(schema.PARTICIPANT_TABLES) + (list(schema.OPERATIONAL_TABLES) if everything else [])
        conn.execute("BEGIN IMMEDIATE")
        try:
            before = _row_counts(conn, tables)
            for name in tables:
                conn.execute(f"DELETE FROM {name}")
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_wipe_utc', ?)", (self.now_utc(),))
            conn.execute("COMMIT")
        except BaseException:
            self._rollback(conn)
            raise
        removed = {name: count for name, count in before.items() if count}
        with self._lock:
            self._starts.clear()
        self._dirty = True
        self._checkpoint("TRUNCATE")
        try:
            conn.execute("VACUUM")  # rebuild the file so that no freed page keeps old content
        except sqlite3.Error as exc:
            _log.warning("posekiosk.data: VACUUM after wipe did not run (%s); freed pages were still zeroed", exc)
        self._checkpoint("TRUNCATE")
        gone = self._remove_files(None) if files else []
        self._log_maintenance(conn, {"action": "wipe", "everything": everything, "rows": removed, "files": len(gone)})
        _log.warning("posekiosk.data: participant data wiped (%s, %d file(s))", removed or "no rows", len(gone))
        return MaintenanceResult(ok=True, rows=removed, files=gone)

    def _delete_traces(self, conn: sqlite3.Connection) -> MaintenanceResult:
        conn.execute("BEGIN IMMEDIATE")
        try:
            count = conn.execute("SELECT COUNT(*) FROM trace").fetchone()[0]
            conn.execute("DELETE FROM trace")
            conn.execute("COMMIT")
        except BaseException:
            self._rollback(conn)
            raise
        self._dirty = True
        self._checkpoint("TRUNCATE")
        if count:
            self._log_maintenance(conn, {"action": "delete_traces", "rows": {"trace": count}})
        return MaintenanceResult(ok=True, rows={"trace": count} if count else {})

    def _log_maintenance(self, conn: sqlite3.Connection, details: Mapping[str, Any]) -> None:
        try:
            conn.execute(_statement(_INSERT, "health", _HEALTH_COLS),
                         (self.now_utc(), "data", "maintenance", _json(details, "health.data")))
            self._dirty = True
        except sqlite3.Error as exc:
            _log.warning("posekiosk.data: could not record the maintenance entry (%s)", exc)

    def _remove_files(self, cutoff: datetime | None) -> list[str]:
        """Delete visitor-derived files under the data root: all of them, or those older than ``cutoff``.

        Only three kinds of path are ever touched: export folders named like a timestamp inside ``exports/``,
        moved-aside copies of the database file, and (for a full wipe) the pending journal.
        """
        removed: list[str] = []
        limit = None if cutoff is None else cutoff.timestamp()
        try:
            folders = [p for p in self.exports_dir.iterdir() if p.is_dir() and not p.is_symlink()
                       and EXPORT_DIR_PATTERN.fullmatch(p.name)]
        except OSError:
            folders = []
        for folder in folders:
            try:
                if limit is not None and folder.stat().st_mtime >= limit:
                    continue
                shutil.rmtree(folder)
                removed.append(f"{EXPORTS_DIRNAME}/{folder.name}")
            except OSError as exc:
                _log.warning("posekiosk.data: could not remove export folder %s (%s)", folder.name, exc)
        prefix = self._path.name + "."
        try:
            copies = [p for p in self._root.iterdir() if p.is_file() and p.name.startswith(prefix)
                      and p.name[len(prefix):].startswith(("corrupt-", "readonly-", "incompatible-"))]
        except OSError:
            copies = []
        if cutoff is None:
            copies.append(self.pending_path)
        for path in copies:
            try:
                if limit is not None and path.stat().st_mtime >= limit:
                    continue
                if path.exists():
                    path.chmod(0o666)  # a read-only copy cannot be deleted on Windows otherwise
                    path.unlink()
                    removed.append(path.name)
            except OSError as exc:
                _log.warning("posekiosk.data: could not remove %s (%s)", path.name, exc)
        return sorted(removed)


def _row_counts(conn: sqlite3.Connection, tables: Sequence[str]) -> dict[str, int]:
    return {name: int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]) for name in tables}


def _parked_op(line: str) -> _Op | None:
    """Rebuild a data operation from one line of the pending journal; ``None`` if the line is not a valid one.

    The journal is data, not code: the table and column names it mentions are checked against the schema and the SQL
    is rebuilt from them.
    """
    try:
        item = json.loads(line)
        kind, table, columns, values = item["k"], item["t"], tuple(item["c"]), item["v"]
    except (ValueError, KeyError, TypeError):
        return None
    spec = schema.TABLES.get(table) if isinstance(table, str) else None
    if kind not in _DATA_KINDS or spec is None or not isinstance(values, list) or len(values) != len(columns):
        return None
    if kind == _END_SESSION:
        if table != "session" or columns != _END_SESSION_COLS:
            return None
    elif not columns or any(c not in spec.column_names for c in columns):
        return None
    restored: list[Any] = []
    for value in values:
        if isinstance(value, dict):
            try:
                restored.append(base64.b64decode(value["b64"], validate=True))
            except (KeyError, TypeError, ValueError):
                return None
        elif value is None or isinstance(value, (str, int, float)):
            restored.append(value)
        else:
            return None
    return _Op(kind, table, columns, tuple(restored))


def _app_version() -> str | None:
    try:
        from posekiosk import __version__
    except Exception:  # noqa: BLE001 - version is a nicety
        return None
    return str(__version__)


# ============================================================================================================== traces
def _encode_trace(record: TraceRecord, target_hz: float) -> tuple[float, int, int, bytes, bytes | None] | None:
    """Down-sample a trace and pack it as ``(hz, frames, landmarks, xy bytes, conf bytes)``; ``None`` if unusable."""
    try:
        import numpy as np  # deferred: processes that never store traces (the supervisor) need no NumPy
    except Exception:  # noqa: BLE001 - ImportError, or the OS refusing to load the binary
        return None
    source_hz = _number(record.source_hz, "trace.source_hz", 0.1, 1000.0)
    if source_hz is None:
        return None
    try:
        xy = np.asarray(record.xy, dtype=np.float32)
        conf = None if record.conf is None else np.asarray(record.conf, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if xy.ndim != 3 or xy.shape[2] != 2 or xy.shape[0] == 0 or xy.shape[1] == 0:
        return None
    if conf is not None and conf.shape != xy.shape[:2]:
        conf = None
    step = max(1, int(round(source_hz / target_hz)))
    xy = xy[::step][:MAX_TRACE_FRAMES]
    xy_bytes = np.ascontiguousarray(xy, dtype="<f4").tobytes()
    conf_bytes = None
    if conf is not None:
        conf = np.nan_to_num(conf[::step][:MAX_TRACE_FRAMES], nan=0.0, posinf=1.0, neginf=0.0)
        conf_bytes = np.ascontiguousarray(np.clip(np.rint(conf * 255.0), 0, 255).astype(np.uint8)).tobytes()
    return round(source_hz / step, 4), int(xy.shape[0]), int(xy.shape[1]), xy_bytes, conf_bytes


def decode_trace(row: Mapping[str, Any]) -> tuple[Any, Any] | None:
    """Unpack a ``trace`` row into ``(xy float32[T, L, 2], conf float32[T, L] in 0..1 or None)`` NumPy arrays.

    Returns ``None`` if the row is not a consistent trace (or NumPy is unavailable).
    """
    try:
        import numpy as np

        frames, landmarks = int(row["n_frames"]), int(row["n_landmarks"])
        xy = np.frombuffer(row["xy"], dtype="<f4")
        if frames <= 0 or landmarks <= 0 or xy.size != frames * landmarks * 2:
            return None
        conf = None
        raw = row.get("conf")
        if raw is not None and len(raw) == frames * landmarks:
            conf = np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(frames, landmarks) / 255.0
        return xy.reshape(frames, landmarks, 2).astype(np.float32), conf
    except Exception:  # noqa: BLE001 - tolerant reader
        return None


# ================================================================================================== measuring helpers
class LatencyHistogram:
    """Fixed-width histogram of latencies in milliseconds.

    Recording one value is a dictionary increment, so the application can feed it once per presented frame. The
    histograms of all performance samples can be added up, which gives the percentiles of the *whole* period - the
    numbers the latency KPI is defined on - exact to within one bin (2 ms), which percentiles of per-window
    percentiles can not.
    """

    __slots__ = ("bin_ms", "limit_ms", "_counts", "_n", "_max")

    def __init__(self, bin_ms: float = schema.LATENCY_BIN_MS, limit_ms: float = 2000.0) -> None:
        self.bin_ms = float(bin_ms) if bin_ms and bin_ms > 0 else schema.LATENCY_BIN_MS
        self.limit_ms = max(self.bin_ms, float(limit_ms))  #: larger values are counted in the last bin
        self._counts: dict[int, int] = {}
        self._n = 0
        self._max = 0.0

    def add(self, latency_ms: float, count: int = 1) -> None:
        """Record ``count`` observations of ``latency_ms``. Negative and non-finite values are ignored."""
        if not (0.0 <= latency_ms < math.inf) or count <= 0:
            return
        index = int(min(latency_ms, self.limit_ms) / self.bin_ms)
        self._counts[index] = self._counts.get(index, 0) + count
        self._n += count
        if latency_ms > self._max:
            self._max = float(latency_ms)

    def clear(self) -> None:
        """Forget everything recorded."""
        self._counts.clear()
        self._n = 0
        self._max = 0.0

    @property
    def n(self) -> int:
        """Number of observations."""
        return self._n

    @property
    def max_ms(self) -> float | None:
        """Largest observation (exact when recorded here; bin upper edge for merged histograms)."""
        return self._max if self._n else None

    def percentile(self, q: float) -> float | None:
        """The ``q``-th percentile (0..100), interpolated linearly inside the bin that contains it."""
        if self._n <= 0:
            return None
        rank = min(max(float(q), 0.0), 100.0) / 100.0 * self._n
        seen = 0
        for index in sorted(self._counts):
            count = self._counts[index]
            if seen + count >= rank:
                return (index + max(0.0, rank - seen) / count) * self.bin_ms
            seen += count
        return (max(self._counts) + 1) * self.bin_ms

    def merge(self, other: LatencyHistogram | Mapping[str, Any] | str | None) -> bool:
        """Add another histogram (an object, its ``to_json()`` form, or that form as JSON text). False if unusable.

        A histogram with a different bin width is re-binned by bin centre.
        """
        if isinstance(other, str):
            other = schema.loads(other)
        if isinstance(other, LatencyHistogram):
            width, counts, top = other.bin_ms, dict(other._counts), other._max
        elif isinstance(other, Mapping) and isinstance(other.get("counts"), Mapping):
            try:
                width = float(other.get("bin_ms", schema.LATENCY_BIN_MS))
                counts = {int(k): int(v) for k, v in other["counts"].items()}
            except (TypeError, ValueError):
                return False
            top = None
        else:
            return False
        if not (width > 0.0) or any(k < 0 or v < 0 for k, v in counts.items()):
            return False
        filled = [index for index, count in counts.items() if count > 0]
        for index in filled:
            target = index if width == self.bin_ms else int((index + 0.5) * width / self.bin_ms)
            target = min(target, int(self.limit_ms / self.bin_ms))
            self._counts[target] = self._counts.get(target, 0) + counts[index]
            self._n += counts[index]
        if filled:
            self._max = max(self._max, top if top is not None else (max(filled) + 1) * width)
        return True

    def to_json(self) -> dict[str, Any] | None:
        """The stored form ``{"bin_ms": w, "counts": {"<bin index>": count}}``; ``None`` when empty."""
        if self._n <= 0:
            return None
        return {"bin_ms": self.bin_ms, "counts": {str(k): self._counts[k] for k in sorted(self._counts)}}


class PerfAggregator:
    """Folds the engine's ~1 Hz ``status`` messages and the application's per-frame presentation latencies into one
    :class:`PerfSample` per period, with the aggregation rules the KPI report assumes.

    Usage in the application::

        perf = PerfAggregator()                       # one row every 5 s
        ...
        perf.add_presentation(latency_ms)             # each time a result is shown: buffer swap - frame arrival
        perf.add_handover(latency_ms)                 # each frame the GUI takes over: hand-over - frame arrival
        perf.add_excluded()                           # each start-up frame left out of both (engine "warmup")
        perf.add_status(status_fields)                # each engine status message
        sample = perf.poll()
        if sample is not None:
            store.add_perf_sample(sample)

    Rules: frame rates are the mean of the per-second rates (equal windows, so this equals frames / time);
    stage times are the median of the per-second medians; ``ms_p95_total`` is the *largest* per-second p95 (an upper
    estimate); people counts are the largest seen; ``camera_ok`` is false if any status in the window reported the
    camera as not ok; ``fps_present`` is presented results / elapsed time; presentation latency comes from a
    :class:`LatencyHistogram` of the window. A window in which nothing arrived produces no sample - that gap is what
    the reliability report counts as downtime.
    """

    def __init__(self, period_s: float = 5.0, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._period = max(0.1, float(period_s))
        self._clock = clock
        self._hist = LatencyHistogram()
        self._handover = LatencyHistogram()
        self._excluded = 0
        self._start = self._clock()
        self._fps_camera: list[float] = []
        self._fps_pipeline: list[float] = []
        self._p95: list[float] = []
        self._stages: dict[str, list[float]] = {}
        self._people: int | None = None
        self._engaged: int | None = None
        self._camera_ok: bool | None = None
        self._last: Mapping[str, Any] | None = None

    def add_status(self, status: Mapping[str, Any]) -> None:
        """Take in the fields of one engine ``status`` message. Malformed fields are skipped."""
        if not isinstance(status, Mapping):
            return
        try:
            self._last = status
            for name, bucket in (("fps_camera", self._fps_camera), ("fps_pipeline", self._fps_pipeline),
                                 ("ms_p95_total", self._p95)):
                value = _quiet_number(status.get(name))
                if value is not None:
                    bucket.append(value)
            stages = status.get("ms")
            if isinstance(stages, Mapping):
                for stage, value in stages.items():
                    number = _quiet_number(value)
                    if number is not None:
                        self._stages.setdefault(str(stage), []).append(number)
            people, engaged = _people_counts(status.get("people"))
            if people is not None:
                self._people = people if self._people is None else max(self._people, people)
            if engaged is not None:
                self._engaged = engaged if self._engaged is None else max(self._engaged, engaged)
            camera = status.get("camera")
            if isinstance(camera, Mapping) and camera.get("ok") is not None:
                ok = bool(camera.get("ok"))
                self._camera_ok = ok if self._camera_ok is None else (self._camera_ok and ok)
        except Exception:  # noqa: BLE001 - a malformed status message must not disturb the caller
            _log.debug("posekiosk.data: unusable status message ignored", exc_info=True)

    def add_presentation(self, latency_ms: float) -> None:
        """Record that one result was shown ``latency_ms`` after its camera frame arrived (the frame swap: the KPI)."""
        self._hist.add(latency_ms)

    def add_handover(self, latency_ms: float) -> None:
        """Record that the application took one frame's result ``latency_ms`` after the frame arrived (before it was
        drawn: the earlier measure, kept alongside)."""
        self._handover.add(latency_ms)

    def add_excluded(self, n: int = 1) -> None:
        """Count frames left out of the latency figures (the engine's start-up ``warmup`` frames)."""
        self._excluded += max(0, int(n))

    def poll(self, *, force: bool = False) -> PerfSample | None:
        """Return the sample of the finished window, or ``None`` if the period has not elapsed (or nothing arrived)."""
        now = self._clock()
        elapsed = now - self._start
        if elapsed < self._period and not force:
            return None
        sample: PerfSample | None = None
        if self._last is not None or self._hist.n or self._handover.n:
            last = self._last or {}
            sample = PerfSample(
                fps_camera=_mean(self._fps_camera), fps_pipeline=_mean(self._fps_pipeline),
                stage_ms={stage: round(_median(values), 3) for stage, values in self._stages.items()} or None,
                ms_p95_total=max(self._p95) if self._p95 else None,
                dropped=last.get("dropped"), people=self._people, engaged=self._engaged,
                devices=last.get("devices"), memory_mb=last.get("memory_mb"),
                interval_s=round(elapsed, 3) if elapsed > 0 else None, camera_ok=self._camera_ok,
                mode=last.get("mode"),
            )
            if self._hist.n:
                sample.fps_present = round(self._hist.n / elapsed, 3) if elapsed > 0 else None
                sample.latency_ms_p50 = _rounded(self._hist.percentile(50.0))
                sample.latency_ms_p95 = _rounded(self._hist.percentile(95.0))
                sample.latency_ms_max = _rounded(self._hist.max_ms)
                sample.latency_n = self._hist.n
                sample.latency_hist = self._hist.to_json()
            if self._handover.n:
                sample.handover_ms_p50 = _rounded(self._handover.percentile(50.0))
                sample.handover_ms_p95 = _rounded(self._handover.percentile(95.0))
                sample.handover_hist = self._handover.to_json()
            if self._excluded:
                sample.latency_excluded = self._excluded
        self._start = now
        self._excluded = 0
        self._handover.clear()
        self._hist.clear()
        self._fps_camera, self._fps_pipeline, self._p95, self._stages = [], [], [], {}
        self._people = self._engaged = self._camera_ok = self._last = None
        return sample


def _quiet_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


__all__ = [
    "ENV_DATA_ROOT", "PENDING_FILENAME", "EXPORTS_DIRNAME", "EXPORT_DIR_PATTERN", "MAX_JSON_CHARS", "MAX_TRACE_FRAMES",
    "default_data_root", "new_id", "DataStore", "StoreStats", "MaintenanceResult",
    "SessionRecord", "ParticipantRecord", "AttemptRecord", "RepRecord", "EventRecord", "PerfSample", "SurveyRecord",
    "CalibrationRecord", "HealthRecord", "MeasurementRecord", "TraceRecord",
    "LatencyHistogram", "PerfAggregator", "decode_trace",
]
