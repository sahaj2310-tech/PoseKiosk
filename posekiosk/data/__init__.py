"""Local data layer: the SQLite store, the KPI reports and the exports (docs/ARCHITECTURE.md section 12).

* :mod:`posekiosk.data.schema` - tables, columns, migrations, the timestamp format, the privacy rules.
* :mod:`posekiosk.data.store` - :class:`DataStore`: typed, queued, fail-soft writes; tolerant reads; purge and wipe.
* :mod:`posekiosk.data.reports` - throughput, latency, participation, exercise outcome, satisfaction, reliability and
  :func:`~posekiosk.data.reports.kpi_summary`.
* :mod:`posekiosk.data.export` - CSV export of every table and the Markdown KPI report.

Standard library only at import time (NumPy is loaded on demand, and only for keypoint traces), so the supervisor can
log health events through the same store without pulling in the numeric stack.

Quick tour::

    from posekiosk.data import DataStore, SessionRecord, HealthRecord, PerfAggregator, reports, export

    store = DataStore()                                        # <project>/var/posekiosk.sqlite; nothing is opened yet
    store.add_health(HealthRecord("app", "start"))
    sid = store.save_session(SessionRecord(mode="duel", language="ko"))
    ...
    store.end_session(sid, "completed")
    summary = reports.kpi_summary(store, "2026-11-01", "2026-11-30")
    result = export.export(store, "2026-11-01", "2026-11-30")  # var/exports/<timestamp>/
    store.close()
"""
from __future__ import annotations

from . import export, reports, schema
from .export import ExportResult
from .schema import SCHEMA_VERSION
from .store import (
    AttemptRecord,
    CalibrationRecord,
    DataStore,
    EventRecord,
    HealthRecord,
    LatencyHistogram,
    MaintenanceResult,
    MeasurementRecord,
    ParticipantRecord,
    PerfAggregator,
    PerfSample,
    RepRecord,
    SessionRecord,
    StoreStats,
    SurveyRecord,
    TraceRecord,
    decode_trace,
    default_data_root,
    new_id,
)

__all__ = [
    "schema", "reports", "export", "SCHEMA_VERSION",
    "DataStore", "StoreStats", "MaintenanceResult", "ExportResult",
    "SessionRecord", "ParticipantRecord", "AttemptRecord", "RepRecord", "EventRecord", "PerfSample", "SurveyRecord",
    "CalibrationRecord", "HealthRecord", "MeasurementRecord", "TraceRecord",
    "LatencyHistogram", "PerfAggregator", "decode_trace", "default_data_root", "new_id",
]
