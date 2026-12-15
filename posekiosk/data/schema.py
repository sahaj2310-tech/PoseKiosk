"""SQLite schema of the local data layer: tables, columns, migrations and the timestamp format.

Everything the KPI report is computed from lives in one SQLite file, ``<data root>/posekiosk.sqlite`` (WAL mode, foreign
keys on). This module is the single place where the layout is defined and documented:

* :data:`TABLES` describes every table and column (type, meaning, which columns hold JSON). The store builds its SQL
  from it, the exporter writes it out as the data dictionary, and a test checks it against the real database.
* :data:`MIGRATIONS` holds the frozen DDL of every schema version. ``PRAGMA user_version`` records the version of a
  database file; :func:`migrate` applies the missing steps, each in its own transaction. Migrations only ever *add*
  (tables, nullable columns, indexes), so an older build can still write to a database created by a newer one.

Privacy rules that shape the schema (minors use the kiosk; Korean PIPA):

* No images or video, no names, no contact details, no identifier of a real person - there is no column that could hold
  one. ``session`` / ``participant`` / ``attempt`` ids are random tokens created per session; a returning visitor gets
  new ids and cannot be linked to an earlier visit.
* What is stored about a visitor is what the exercise scoring produced: scores, repetition counts, a stature estimate
  and a few body-proportion ratios. A self-declared group is stored only if the UI ever asks for it.
* Keypoint traces (table ``trace``) are written only while an administrator has switched them on for a study, and then
  only as down-sampled numeric arrays.

Conventions:

* Timestamps are UTC text ``YYYY-MM-DDTHH:MM:SS.mmmZ`` (fixed width, so text order is time order); see :func:`utc_iso`.
  Durations come from the monotonic clock and are stored in seconds.
* Scores, reach, coverage and similar ratios are fractions in ``[0, 1]`` (not percentages).
* JSON columns hold UTF-8 JSON text (Korean text is stored as is, not escaped).
* Vocabulary columns (``mode``, ``end_reason``, ``kind`` ...) are lower-case words. The known values are listed in this
  module; unknown values are stored as given so that a new kind never needs a migration.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Final

#: Version written to ``PRAGMA user_version`` by this build.
SCHEMA_VERSION: Final = 3

#: Default file name of the database inside the data root.
DB_FILENAME: Final = "posekiosk.sqlite"

# ---------------------------------------------------------------------------------------------------------- vocabulary
#: ``session.mode``
MODES: Final = ("course", "duel", "game", "quiz")
#: ``session.end_reason``. Only ``completed`` counts toward the completion rate.
END_REASONS: Final = ("completed", "abandoned", "timeout", "error", "admin", "shutdown")
#: ``attempt.outcome``
ATTEMPT_OUTCOMES: Final = ("completed", "abandoned", "timeout", "skipped", "error")
#: ``attempt.side`` / ``rep.side``
SIDES: Final = ("none", "left", "right", "both")
#: ``health.kind``. ``maintenance`` marks purges and wipes carried out by the data layer itself.
HEALTH_KINDS: Final = (
    "start", "stop", "crash", "restart", "camera_lost", "camera_restored", "degraded", "maintenance",
)
#: ``health.kind`` values that interrupt an uninterrupted run (see ``reports.reliability``).
HEALTH_FAULT_KINDS: Final = ("crash", "restart", "camera_lost")
#: ``event.kind`` used by the reports. Engine event kinds (``posekiosk.core.protocol.EVENTS``) are stored unchanged.
EVENT_CANNOT_SEE: Final = "cannot_see"
EVENT_CAMERA_LOST: Final = "camera_lost"
#: ``measurement.key`` of the joint-recognition accuracy measured with the offline validation protocol (fraction 0..1).
MEASUREMENT_JOINT_ACCURACY: Final = "joint_accuracy"
#: Width in milliseconds of one bin of ``perf_sample.latency_hist``.
LATENCY_BIN_MS: Final = 2.0


# ------------------------------------------------------------------------------------------------------- table catalogue
@dataclass(frozen=True, slots=True)
class Column:
    """One column of a table."""

    name: str
    type: str  #: SQLite storage class: TEXT, INTEGER, REAL or BLOB
    doc: str
    json: bool = False  #: the text is JSON
    since: int = 1  #: schema version that introduced the column


@dataclass(frozen=True, slots=True)
class Table:
    """One table: its columns in storage order and how its rows relate to sessions and to time."""

    name: str
    doc: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]  #: primary key columns
    time_column: str | None = None  #: the row's own timestamp
    session_column: str | None = None  #: column holding the id of the session the row belongs to
    session_optional: bool = False  #: rows may exist without a session (then ``time_column`` places them)
    parent: tuple[str, str] | None = None  #: ``(column, table)`` for rows that reach their session through another table
    participant_data: bool = False  #: derived from visitors; removed by ``DataStore.wipe_participant_data``
    since: int = 1  #: schema version that introduced the table

    @property
    def column_names(self) -> tuple[str, ...]:
        """Column names in storage order."""
        return tuple(c.name for c in self.columns)

    @property
    def json_columns(self) -> frozenset[str]:
        """Names of the columns that hold JSON text."""
        return frozenset(c.name for c in self.columns if c.json)

    @property
    def blob_columns(self) -> frozenset[str]:
        """Names of the columns that hold binary numeric arrays."""
        return frozenset(c.name for c in self.columns if c.type == "BLOB")


def _col(name: str, type_: str, doc: str, *, json: bool = False, since: int = 1) -> Column:
    return Column(name, type_, doc, json, since)


_TABLES: tuple[Table, ...] = (
    Table(
        "meta",
        "Key/value facts about the database file itself (creation time, last purge, last wipe).",
        (
            _col("key", "TEXT", "Name of the fact."),
            _col("value", "TEXT", "Its value as text."),
        ),
        key=("key",),
    ),
    Table(
        "session",
        "One visit: from the moment visitors join until the kiosk returns to the attract screen.",
        (
            _col("id", "TEXT", "Random identifier created for this session ('s' + 16 hex digits)."),
            _col("started_utc", "TEXT", "When the session started (UTC)."),
            _col("ended_utc", "TEXT", "When it ended (UTC); empty if the application stopped before the session did."),
            _col("duration_s", "REAL", "Length of the session in seconds, from the monotonic clock."),
            _col("mode", "TEXT", "What was played: course | duel | game | quiz."),
            _col("language", "TEXT", "Visitor language of the session: ko | en."),
            _col("participant_count", "INTEGER", "Number of people who took part."),
            _col("app_version", "TEXT", "Version of the kiosk software."),
            _col("engine", "TEXT", "Summary of the perception engine: models, precision, devices, resolution.", json=True),
            _col("camera", "TEXT", "Summary of the camera: device, mode, calibration state.", json=True),
            _col("end_reason", "TEXT", "Why it ended: completed | abandoned | timeout | error | admin | shutdown."),
            _col("details", "TEXT", "Anything else the session logic wants to keep (never personal data).", json=True),
        ),
        key=("id",),
        time_column="started_utc",
        participant_data=True,
    ),
    Table(
        "participant",
        "One anonymous person in one session. The same person in a later session is a new participant.",
        (
            _col("id", "TEXT", "Random identifier created for this session ('p' + 16 hex digits)."),
            _col("session_id", "TEXT", "The session this person took part in."),
            _col("slot", "INTEGER", "Player slot: 0 = first / left player, 1 = second / right player."),
            _col("joined_utc", "TEXT", "When the person joined (UTC)."),
            _col("stature_m", "REAL", "Estimated body height in metres."),
            _col("proportions", "TEXT", "Summary of body proportions (segment-length ratios).", json=True),
            _col("declared_group", "TEXT", "Self-declared group (for example teen | adult), only if the UI asks; else empty."),
            _col("details", "TEXT", "Anything else (never personal data).", json=True),
        ),
        key=("id",),
        time_column="joined_utc",
        session_column="session_id",
        participant_data=True,
    ),
    Table(
        "attempt",
        "One exercise performed by one participant, with its result.",
        (
            _col("id", "TEXT", "Random identifier ('a' + 16 hex digits)."),
            _col("session_id", "TEXT", "The session."),
            _col("participant_id", "TEXT", "The participant; empty if unknown."),
            _col("exercise_id", "TEXT", "Identifier of the exercise in the library."),
            _col("exercise_hash", "TEXT", "Hash of the authored exercise file that was compiled, so results stay attributable after edits."),
            _col("side", "TEXT", "Sides performed: none | left | right | both."),
            _col("started_utc", "TEXT", "When the attempt started (UTC)."),
            _col("ended_utc", "TEXT", "When it ended (UTC); empty while running or if it was cut short by a stop."),
            _col("duration_s", "REAL", "Length in seconds, from the monotonic clock."),
            _col("score", "REAL", "Final score against the authored target, 0..1."),
            _col("personal_score", "REAL", "Final score against the range-adapted (personal) target, 0..1."),
            _col("passed", "INTEGER", "1 if the score reached the exercise's pass mark, 0 if not, empty if not graded."),
            _col("repetitions", "INTEGER", "Repetitions completed."),
            _col("peak_reach", "REAL", "Best sustained reach toward the goal pose, 0..1 (may slightly exceed 1)."),
            _col("hold_s", "REAL", "Hold time achieved, seconds."),
            _col("hold_required_s", "REAL", "Hold time the exercise asks for, seconds."),
            _col("asymmetry", "REAL", "Left/right difference, 0 = symmetric."),
            _col("mean_coverage", "REAL", "Mean share of the scored body parts the camera could measure, 0..1."),
            _col("alpha", "REAL", "Range-adaptation factor applied to the target, 0.6..1 (1 = not adapted)."),
            _col("details", "TEXT", "Per-leg results, cues shown, anything else.", json=True),
            _col("repetitions_target", "INTEGER", "Repetitions the exercise asks for.", since=2),
            _col("cannot_see_count", "INTEGER", "How often the kiosk had to say it could not see the person well enough.", since=2),
            _col("outcome", "TEXT", "How the attempt ended: completed | abandoned | timeout | skipped | error.", since=2),
        ),
        key=("id",),
        time_column="started_utc",
        session_column="session_id",
        participant_data=True,
    ),
    Table(
        "rep",
        "One repetition (per side) inside an attempt.",
        (
            _col("attempt_id", "TEXT", "The attempt."),
            _col("idx", "INTEGER", "Repetition number, starting at 0."),
            _col("side", "TEXT", "none | left | right."),
            _col("score", "REAL", "Score of the repetition, 0..1."),
            _col("reach", "REAL", "Sustained peak reach, 0..1."),
            _col("form", "REAL", "Form (constraints kept and path followed), 0..1."),
            _col("hold_s", "REAL", "Hold time achieved, seconds."),
            _col("duration_s", "REAL", "Length of the repetition, seconds."),
            _col("t_utc", "TEXT", "When the repetition was completed (UTC).", since=2),
        ),
        key=("attempt_id", "idx", "side"),
        parent=("attempt_id", "attempt"),
        participant_data=True,
    ),
    Table(
        "event",
        "Discrete happenings: joins, leaves, cannot-see, timeouts, errors. Engine events are stored with their own kind.",
        (
            _col("id", "INTEGER", "Row number."),
            _col("session_id", "TEXT", "The session it happened in; empty outside sessions."),
            _col("t_utc", "TEXT", "When it happened (UTC)."),
            _col("kind", "TEXT", "What happened, for example player_joined | player_left | cannot_see | leg_timeout | error."),
            _col("data", "TEXT", "Details of the event.", json=True),
            _col("slot", "INTEGER", "Player slot concerned, if any.", since=2),
            _col("attempt_id", "TEXT", "Attempt during which it happened, if any.", since=2),
        ),
        key=("id",),
        time_column="t_utc",
        session_column="session_id",
        session_optional=True,
        participant_data=True,
    ),
    Table(
        "perf_sample",
        "Performance of the pipeline, one row roughly every 5 seconds while the application runs. Also the heartbeat "
        "from which uptime is computed.",
        (
            _col("id", "INTEGER", "Row number."),
            _col("t_utc", "TEXT", "End of the sampling window (UTC)."),
            _col("fps_camera", "REAL", "Frames per second delivered by the camera."),
            _col("fps_pipeline", "REAL", "Distinct camera frames fully processed per second."),
            _col("stage_ms", "TEXT", "Median milliseconds per pipeline stage: capture_to_start, decode, detect, pose, post, evaluate, publish, total.", json=True),
            _col("ms_p95_total", "REAL", "95th percentile of frame arrival to result published (engine side), milliseconds."),
            _col("dropped", "INTEGER", "Camera frames skipped because a newer one arrived, as reported by the engine."),
            _col("people", "INTEGER", "People in view (largest count in the window)."),
            _col("devices", "TEXT", "Which accelerator runs which model, and any degradation reasons.", json=True),
            _col("memory_mb", "REAL", "Resident memory of the engine process, megabytes."),
            _col("interval_s", "REAL", "Length of the window this row summarises, seconds.", since=2),
            _col("engaged", "INTEGER", "People taking part (largest count in the window).", since=2),
            _col("camera_ok", "INTEGER", "1 if the camera delivered frames for the whole window, 0 if not.", since=2),
            _col("mode", "TEXT", "Engine mode at the end of the window: idle | attract | menu | calibrate | play | studio.", since=2),
            _col("fps_present", "REAL", "Distinct results shown on screen per second (application side).", since=2),
            _col("latency_ms_p50", "REAL", "Median of frame arrival to presentation in the window, milliseconds.", since=2),
            _col("latency_ms_p95", "REAL", "95th percentile of frame arrival to presentation in the window, milliseconds.", since=2),
            _col("latency_ms_max", "REAL", "Largest frame arrival to presentation in the window, milliseconds.", since=2),
            _col("latency_n", "INTEGER", "Number of presented results the latency figures are based on.", since=2),
            _col("latency_hist", "TEXT", "Histogram of frame arrival to presentation: {bin_ms, counts: {bin index: count}}.", json=True, since=2),
            _col("t_mono", "REAL", "Monotonic clock of the machine when the row was written, seconds since Windows started (the same clock in every process). Gaps between heartbeats are measured with it, so a step of the wall clock (time sync) is not an outage.", since=3),
            _col("handover_ms_p50", "REAL", "Median of frame arrival to the application taking the frame's result (before drawing), milliseconds. The measure used before the presentation (frame swap) was timed; kept for comparison.", since=3),
            _col("handover_ms_p95", "REAL", "95th percentile of frame arrival to the application taking the frame's result, milliseconds.", since=3),
            _col("handover_hist", "TEXT", "Histogram of frame arrival to the application taking the frame's result: {bin_ms, counts: {bin index: count}}.", json=True, since=3),
            _col("latency_excluded", "INTEGER", "Frames left out of the latency figures because the engine flagged them as start-up frames (captured while it prepared its models).", since=3),
        ),
        key=("id",),
        time_column="t_utc",
    ),
    Table(
        "survey",
        "One answer to the satisfaction question at the end of a session.",
        (
            _col("id", "INTEGER", "Row number."),
            _col("session_id", "TEXT", "The session; empty if the answer was given outside a session."),
            _col("t_utc", "TEXT", "When it was answered (UTC)."),
            _col("rating", "INTEGER", "Satisfaction, 1 (lowest) to 5 (highest)."),
            _col("answers", "TEXT", "Answers to any further multiple-choice questions.", json=True),
            _col("participant_id", "TEXT", "The participant who answered, if known.", since=2),
        ),
        key=("id",),
        time_column="t_utc",
        session_column="session_id",
        session_optional=True,
        participant_data=True,
    ),
    Table(
        "calibration",
        "Every camera calibration result, applied or not.",
        (
            _col("id", "INTEGER", "Row number."),
            _col("t_utc", "TEXT", "When the calibration finished (UTC)."),
            _col("camera", "TEXT", "The estimated camera model (focal length, height, pitch ...).", json=True),
            _col("diagnostics", "TEXT", "Residuals, number of samples, priors used.", json=True),
            _col("applied", "INTEGER", "1 if this result was put into use."),
        ),
        key=("id",),
        time_column="t_utc",
    ),
    Table(
        "health",
        "Life-cycle and fault log of the kiosk processes and the camera.",
        (
            _col("id", "INTEGER", "Row number."),
            _col("t_utc", "TEXT", "When it happened (UTC)."),
            _col("component", "TEXT", "supervisor | engine | app | camera | data."),
            _col("kind", "TEXT", "start | stop | crash | restart | camera_lost | camera_restored | degraded | maintenance."),
            _col("data", "TEXT", "Exit code, reason, anything else.", json=True),
        ),
        key=("id",),
        time_column="t_utc",
        since=2,
    ),
    Table(
        "measurement",
        "KPI values measured outside the running kiosk (for example joint accuracy from the validation protocol), "
        "recorded here so that the KPI report is complete. Never purged automatically.",
        (
            _col("id", "INTEGER", "Row number."),
            _col("t_utc", "TEXT", "When the value was measured (UTC)."),
            _col("key", "TEXT", "What was measured, for example joint_accuracy | latency_glass_to_glass_ms."),
            _col("value", "REAL", "The value (accuracy as a fraction 0..1)."),
            _col("n", "INTEGER", "Number of samples behind the value."),
            _col("method", "TEXT", "Protocol used, for example 'PCK@0.2 reference-torso'."),
            _col("details", "TEXT", "Confidence interval, breakdowns, file hashes.", json=True),
        ),
        key=("id",),
        time_column="t_utc",
        since=2,
    ),
    Table(
        "trace",
        "Keypoint trace of one attempt. Only written while an administrator has enabled traces for a study; "
        "down-sampled numeric arrays only, never pixels.",
        (
            _col("id", "TEXT", "Random identifier ('t' + 16 hex digits)."),
            _col("session_id", "TEXT", "The session."),
            _col("attempt_id", "TEXT", "The attempt; empty if the trace is not tied to one."),
            _col("participant_id", "TEXT", "The participant, if known."),
            _col("t_utc", "TEXT", "Time of the first stored frame (UTC)."),
            _col("hz", "REAL", "Sampling rate of the stored frames after down-sampling."),
            _col("n_frames", "INTEGER", "Number of stored frames T."),
            _col("n_landmarks", "INTEGER", "Number of landmarks per frame L."),
            _col("width_px", "INTEGER", "Width of the coordinate space: the camera's horizontal resolution."),
            _col("height_px", "INTEGER", "Height of the coordinate space: the camera's vertical resolution."),
            _col("landmarks", "TEXT", "Names of the L landmarks, in order.", json=True),
            _col("xy", "BLOB", "float32 little-endian [T, L, 2]: landmark pixels in the unmirrored image."),
            _col("conf", "BLOB", "uint8 [T, L]: landmark confidence x 255; may be empty."),
        ),
        key=("id",),
        time_column="t_utc",
        session_column="session_id",
        participant_data=True,
        since=2,
    ),
)

#: Every table of the current schema, by name, in dependency order (parents before children).
TABLES: Final[dict[str, Table]] = {t.name: t for t in _TABLES}

#: Tables that hold visitor-derived rows, children first (the order in which a wipe empties them).
PARTICIPANT_TABLES: Final = ("trace", "rep", "attempt", "survey", "event", "participant", "session")
#: Tables about the machine rather than about visitors.
OPERATIONAL_TABLES: Final = ("perf_sample", "health", "calibration", "measurement")

# ------------------------------------------------------------------------------------------------------------ migrations
# Frozen DDL: never edit a published step, add a new one. Steps must be additive (see the module docstring).
_V1: tuple[str, ...] = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY NOT NULL, value TEXT) WITHOUT ROWID",
    """CREATE TABLE session (
        id                TEXT PRIMARY KEY NOT NULL,
        started_utc       TEXT NOT NULL,
        ended_utc         TEXT,
        duration_s        REAL,
        mode              TEXT NOT NULL,
        language          TEXT,
        participant_count INTEGER,
        app_version       TEXT,
        engine            TEXT,
        camera            TEXT,
        end_reason        TEXT,
        details           TEXT
    )""",
    "CREATE INDEX session_started_idx ON session (started_utc)",
    """CREATE TABLE participant (
        id             TEXT PRIMARY KEY NOT NULL,
        session_id     TEXT NOT NULL REFERENCES session (id) ON DELETE CASCADE,
        slot           INTEGER NOT NULL DEFAULT 0,
        joined_utc     TEXT,
        stature_m      REAL,
        proportions    TEXT,
        declared_group TEXT,
        details        TEXT
    )""",
    "CREATE INDEX participant_session_idx ON participant (session_id)",
    """CREATE TABLE attempt (
        id              TEXT PRIMARY KEY NOT NULL,
        session_id      TEXT NOT NULL REFERENCES session (id) ON DELETE CASCADE,
        participant_id  TEXT REFERENCES participant (id) ON DELETE SET NULL,
        exercise_id     TEXT NOT NULL,
        exercise_hash   TEXT,
        side            TEXT,
        started_utc     TEXT NOT NULL,
        ended_utc       TEXT,
        duration_s      REAL,
        score           REAL,
        personal_score  REAL,
        passed          INTEGER,
        repetitions     INTEGER,
        peak_reach      REAL,
        hold_s          REAL,
        hold_required_s REAL,
        asymmetry       REAL,
        mean_coverage   REAL,
        alpha           REAL,
        details         TEXT
    )""",
    "CREATE INDEX attempt_session_idx ON attempt (session_id)",
    "CREATE INDEX attempt_participant_idx ON attempt (participant_id)",
    "CREATE INDEX attempt_exercise_idx ON attempt (exercise_id)",
    """CREATE TABLE rep (
        attempt_id TEXT NOT NULL REFERENCES attempt (id) ON DELETE CASCADE,
        idx        INTEGER NOT NULL,
        side       TEXT NOT NULL DEFAULT 'none',
        score      REAL,
        reach      REAL,
        form       REAL,
        hold_s     REAL,
        duration_s REAL,
        PRIMARY KEY (attempt_id, idx, side)
    ) WITHOUT ROWID""",
    """CREATE TABLE event (
        id         INTEGER PRIMARY KEY,
        session_id TEXT REFERENCES session (id) ON DELETE CASCADE,
        t_utc      TEXT NOT NULL,
        kind       TEXT NOT NULL,
        data       TEXT
    )""",
    "CREATE INDEX event_time_idx ON event (t_utc)",
    "CREATE INDEX event_session_idx ON event (session_id)",
    """CREATE TABLE perf_sample (
        id           INTEGER PRIMARY KEY,
        t_utc        TEXT NOT NULL,
        fps_camera   REAL,
        fps_pipeline REAL,
        stage_ms     TEXT,
        ms_p95_total REAL,
        dropped      INTEGER,
        people       INTEGER,
        devices      TEXT,
        memory_mb    REAL
    )""",
    "CREATE INDEX perf_sample_time_idx ON perf_sample (t_utc)",
    """CREATE TABLE survey (
        id         INTEGER PRIMARY KEY,
        session_id TEXT REFERENCES session (id) ON DELETE CASCADE,
        t_utc      TEXT NOT NULL,
        rating     INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
        answers    TEXT
    )""",
    "CREATE INDEX survey_session_idx ON survey (session_id)",
    "CREATE INDEX survey_time_idx ON survey (t_utc)",
    """CREATE TABLE calibration (
        id          INTEGER PRIMARY KEY,
        t_utc       TEXT NOT NULL,
        camera      TEXT,
        diagnostics TEXT,
        applied     INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX calibration_time_idx ON calibration (t_utc)",
)

_V2: tuple[str, ...] = (
    # attempt: target repetitions, cannot-see count and outcome make the per-exercise report independent of events.
    "ALTER TABLE attempt ADD COLUMN repetitions_target INTEGER",
    "ALTER TABLE attempt ADD COLUMN cannot_see_count INTEGER",
    "ALTER TABLE attempt ADD COLUMN outcome TEXT",
    "ALTER TABLE rep ADD COLUMN t_utc TEXT",
    "ALTER TABLE event ADD COLUMN slot INTEGER",
    "ALTER TABLE event ADD COLUMN attempt_id TEXT",
    "CREATE INDEX event_kind_idx ON event (kind, t_utc)",
    # perf_sample: window length (time-weighted shares), heartbeat health, and the presentation-side measurements that
    # the latency KPI is defined on (frame arrival -> presentation).
    "ALTER TABLE perf_sample ADD COLUMN interval_s REAL",
    "ALTER TABLE perf_sample ADD COLUMN engaged INTEGER",
    "ALTER TABLE perf_sample ADD COLUMN camera_ok INTEGER",
    "ALTER TABLE perf_sample ADD COLUMN mode TEXT",
    "ALTER TABLE perf_sample ADD COLUMN fps_present REAL",
    "ALTER TABLE perf_sample ADD COLUMN latency_ms_p50 REAL",
    "ALTER TABLE perf_sample ADD COLUMN latency_ms_p95 REAL",
    "ALTER TABLE perf_sample ADD COLUMN latency_ms_max REAL",
    "ALTER TABLE perf_sample ADD COLUMN latency_n INTEGER",
    "ALTER TABLE perf_sample ADD COLUMN latency_hist TEXT",
    "ALTER TABLE survey ADD COLUMN participant_id TEXT",
    """CREATE TABLE health (
        id        INTEGER PRIMARY KEY,
        t_utc     TEXT NOT NULL,
        component TEXT NOT NULL,
        kind      TEXT NOT NULL,
        data      TEXT
    )""",
    "CREATE INDEX health_time_idx ON health (t_utc)",
    """CREATE TABLE measurement (
        id      INTEGER PRIMARY KEY,
        t_utc   TEXT NOT NULL,
        key     TEXT NOT NULL,
        value   REAL NOT NULL,
        n       INTEGER,
        method  TEXT,
        details TEXT
    )""",
    "CREATE INDEX measurement_key_idx ON measurement (key, t_utc)",
    """CREATE TABLE trace (
        id             TEXT PRIMARY KEY NOT NULL,
        session_id     TEXT NOT NULL REFERENCES session (id) ON DELETE CASCADE,
        attempt_id     TEXT REFERENCES attempt (id) ON DELETE CASCADE,
        participant_id TEXT,
        t_utc          TEXT NOT NULL,
        hz             REAL NOT NULL,
        n_frames       INTEGER NOT NULL,
        n_landmarks    INTEGER NOT NULL,
        width_px       INTEGER,
        height_px      INTEGER,
        landmarks      TEXT,
        xy             BLOB NOT NULL,
        conf           BLOB
    )""",
    "CREATE INDEX trace_session_idx ON trace (session_id)",
    "CREATE INDEX trace_attempt_idx ON trace (attempt_id)",
)

_V3: tuple[str, ...] = (
    # perf_sample: the monotonic clock for the uptime report's gaps (a wall-clock step is not an outage), the earlier
    # latency measure (arrival -> hand-over to the GUI) next to the KPI's (arrival -> frame swap), and the start-up
    # frames left out of both.
    "ALTER TABLE perf_sample ADD COLUMN t_mono REAL",
    "ALTER TABLE perf_sample ADD COLUMN handover_ms_p50 REAL",
    "ALTER TABLE perf_sample ADD COLUMN handover_ms_p95 REAL",
    "ALTER TABLE perf_sample ADD COLUMN handover_hist TEXT",
    "ALTER TABLE perf_sample ADD COLUMN latency_excluded INTEGER",
)

#: DDL of every schema version: ``MIGRATIONS[n]`` takes a database from version ``n - 1`` to ``n``.
#: Version 1 holds the tables named in docs/ARCHITECTURE.md section 12; version 2 adds the health log, externally
#: measured KPI values, optional study traces and the presentation-latency columns of the KPI protocol; version 3 the
#: monotonic heartbeat clock and the hand-over latency next to the frame-swap latency.
MIGRATIONS: Final[dict[int, tuple[str, ...]]] = {1: _V1, 2: _V2, 3: _V3}


def user_version(conn: sqlite3.Connection) -> int:
    """Schema version recorded in the database file (0 for a new, empty file)."""
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row else 0


def migrate(conn: sqlite3.Connection, target: int | None = None) -> tuple[int, int]:
    """Apply the missing migration steps and return ``(version before, version after)``.

    Each step runs in its own ``BEGIN IMMEDIATE`` transaction together with the ``user_version`` update, so a step is
    either applied completely or not at all, and two processes that start at the same moment cannot both apply it (the
    version is read again once the write lock is held). A database that is already newer than this build is left
    untouched. ``conn`` must be in autocommit mode (``isolation_level=None``) with no transaction open.

    ``target`` (default: :data:`SCHEMA_VERSION`) exists so that tests can build a database of an older version.
    """
    goal = SCHEMA_VERSION if target is None else int(target)
    if not 0 <= goal <= SCHEMA_VERSION:
        raise ValueError(f"unknown schema version {goal}")
    before = user_version(conn)
    current = before
    while current < goal:
        conn.execute("BEGIN IMMEDIATE")
        try:
            current = user_version(conn)
            if current < goal:
                for statement in MIGRATIONS[current + 1]:
                    conn.execute(statement)
                current += 1
                conn.execute(f"PRAGMA user_version = {current:d}")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return before, current


def table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """Names of the columns ``table`` really has in this database file, in storage order (empty if it is missing)."""
    if table not in TABLES:
        return []
    return [str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")]


def verify(conn: sqlite3.Connection) -> list[str]:
    """Check that every table and column this build writes exists; return the problems found (empty = usable).

    Extra tables and columns are fine: they come from a newer build, whose migrations are additive.
    """
    problems: list[str] = []
    for table in TABLES.values():
        present = set(table_columns(conn, table.name))
        if not present:
            problems.append(f"table {table.name} is missing")
            continue
        missing = [name for name in table.column_names if name not in present]
        if missing:
            problems.append(f"table {table.name} lacks column(s) {', '.join(missing)}")
    return problems


def decode_row(table: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Turn the JSON columns of a stored row back into Python values.

    Tolerant: text that is not valid JSON is returned unchanged, unknown tables and columns pass through.
    """
    spec = TABLES.get(table)
    out = dict(row)
    if spec is None:
        return out
    for name in spec.json_columns:
        out[name] = loads(out.get(name))
    return out


def loads(text: Any) -> Any:
    """Parse the content of a JSON column; anything unparsable is returned as it is stored."""
    if not isinstance(text, str) or not text:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


# ----------------------------------------------------------------------------------------------------------------- time
def utc_iso(value: datetime | date | float | int | str | None = None) -> str:
    """Format a point in time as stored in the database: ``YYYY-MM-DDTHH:MM:SS.mmmZ`` (UTC, milliseconds).

    Accepts an aware ``datetime``; a naive ``datetime`` or a ``date`` (taken as local time, like ``datetime.now()``);
    POSIX seconds; an ISO-8601 string (without an offset: UTC); or ``None`` for now. Raises ``ValueError`` for
    anything else.
    """
    if value is None:
        moment = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.astimezone()
    elif isinstance(value, date):
        moment = datetime(value.year, value.month, value.day).astimezone()
    elif isinstance(value, bool):
        raise ValueError("a boolean is not a time")
    elif isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(float(value), timezone.utc)
    elif isinstance(value, str):
        parsed = parse_utc(value)
        if parsed is None:
            raise ValueError(f"not an ISO-8601 time: {value!r}")
        moment = parsed
    else:
        raise ValueError(f"cannot interpret {type(value).__name__} as a time")
    moment = moment.astimezone(timezone.utc)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{moment.microsecond // 1000:03d}Z"


def parse_utc(text: Any) -> datetime | None:
    """Parse a stored timestamp (or any ISO-8601 text) into an aware UTC ``datetime``; ``None`` if it is not one."""
    if isinstance(text, datetime):
        return (text if text.tzinfo is not None else text.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        moment = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def local_tz() -> tzinfo:
    """The machine's current local time zone as a fixed offset (the kiosk never moves between zones)."""
    zone = datetime.now().astimezone().tzinfo
    return zone if zone is not None else timezone.utc


def utc_offset(zone: tzinfo | None = None) -> str:
    """The current offset of ``zone`` (default: the machine's zone) from UTC as ``+HH:MM``."""
    offset = datetime.now(zone if zone is not None else local_tz()).utcoffset()
    minutes = int(offset.total_seconds() // 60) if offset is not None else 0
    sign = "-" if minutes < 0 else "+"
    return f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def resolve_range(
    start: datetime | date | str | None = None,
    end: datetime | date | str | None = None,
    tz: tzinfo | None = None,
) -> tuple[str | None, str | None]:
    """Turn a user-facing date range into the half-open UTC interval ``[lo, hi)`` used by every query.

    * ``None`` leaves that side open.
    * A ``date`` (or a ``YYYY-MM-DD`` string) means the whole local day: as ``start`` its first instant, as ``end`` the
      first instant of the *next* day, so ``(date(2026, 11, 14), date(2026, 11, 14))`` selects exactly that day.
    * A ``datetime`` (or full ISO string) is an instant; ``end`` is exclusive. Naive values are local time in ``tz``.

    ``tz`` is the time zone that defines "day" (default: the machine's local zone). Unparsable input is treated as an
    open side rather than raising: a report over too much data is better than no report.
    """
    zone = tz if tz is not None else local_tz()
    return _range_bound(start, zone, is_end=False), _range_bound(end, zone, is_end=True)


def _range_bound(value: datetime | date | str | None, zone: tzinfo, *, is_end: bool) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text)
        except ValueError:
            return None
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=zone)
    elif isinstance(value, date):
        day = value + timedelta(days=1) if is_end else value
        moment = datetime(day.year, day.month, day.day, tzinfo=zone)
    else:
        return None
    return utc_iso(moment)


# ---------------------------------------------------------------------------------------------------------- range filter
def _time_condition(column: str, lo: str | None, hi: str | None) -> tuple[str, list[Any]]:
    parts: list[str] = []
    params: list[Any] = []
    if lo is not None:
        parts.append(f"{column} >= ?")
        params.append(lo)
    if hi is not None:
        parts.append(f"{column} < ?")
        params.append(hi)
    return (" AND ".join(parts) if parts else "1"), params


def range_filter(table: str, lo: str | None, hi: str | None) -> tuple[str, list[Any]]:
    """SQL condition (without ``WHERE``) and its parameters selecting the rows of ``table`` in ``[lo, hi)``.

    One rule everywhere - reports, readers and exports: **a date range selects sessions by their start time, and
    everything that belongs to a session comes with it** (participants, attempts, repetitions, surveys, traces and the
    session's events), so an export never contains half a session. Rows that belong to no session (performance
    samples, health log, calibrations, measurements, events outside sessions) are selected by their own timestamp.

    ``lo`` / ``hi`` are stored-format UTC strings from :func:`resolve_range`. The table name must be one of
    :data:`TABLES` (``ValueError`` otherwise); nothing from the caller is ever pasted into the SQL text.
    """
    spec = TABLES.get(table)
    if spec is None:
        raise ValueError(f"unknown table {table!r}")
    if lo is None and hi is None:
        return "1", []
    session_sql, session_params = _time_condition("started_utc", lo, hi)
    if table == "session":
        return session_sql, session_params
    if spec.parent is not None:
        column, parent = spec.parent
        parent_sql, parent_params = range_filter(parent, lo, hi)
        return f"{column} IN (SELECT id FROM {parent} WHERE {parent_sql})", parent_params
    if spec.session_column is not None:
        in_range = f"{spec.session_column} IN (SELECT id FROM session WHERE {session_sql})"
        if spec.session_optional and spec.time_column is not None:
            own_sql, own_params = _time_condition(spec.time_column, lo, hi)
            return f"({in_range} OR ({spec.session_column} IS NULL AND {own_sql}))", session_params + own_params
        return in_range, session_params
    if spec.time_column is not None:
        return _time_condition(spec.time_column, lo, hi)
    return "1", []


def order_by(table: str, newest_first: bool = False) -> str:
    """``ORDER BY`` expression that lists the rows of ``table`` in time order (then by key, to be deterministic)."""
    spec = TABLES.get(table)
    if spec is None:
        raise ValueError(f"unknown table {table!r}")
    direction = " DESC" if newest_first else ""
    columns = ([spec.time_column] if spec.time_column else []) + [k for k in spec.key if k != spec.time_column]
    return ", ".join(f"{name}{direction}" for name in columns)


def data_dictionary() -> list[dict[str, Any]]:
    """The documented schema as rows ``{table, column, type, json, since, description}`` (exported with every CSV set)."""
    rows: list[dict[str, Any]] = []
    for table in TABLES.values():
        for column in table.columns:
            rows.append({
                "table": table.name, "column": column.name, "type": column.type, "json": int(column.json),
                "since": column.since, "description": column.doc,
            })
    return rows


__all__ = [
    "SCHEMA_VERSION", "DB_FILENAME", "MODES", "END_REASONS", "ATTEMPT_OUTCOMES", "SIDES", "HEALTH_KINDS",
    "HEALTH_FAULT_KINDS", "EVENT_CANNOT_SEE", "EVENT_CAMERA_LOST", "MEASUREMENT_JOINT_ACCURACY", "LATENCY_BIN_MS",
    "Column", "Table", "TABLES", "PARTICIPANT_TABLES", "OPERATIONAL_TABLES", "MIGRATIONS",
    "user_version", "migrate", "table_columns", "verify", "decode_row", "loads",
    "utc_iso", "parse_utc", "local_tz", "utc_offset", "resolve_range", "range_filter", "order_by", "data_dictionary",
]
