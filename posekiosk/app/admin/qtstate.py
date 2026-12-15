"""Small Qt helpers of the administrator area: dict-backed state objects and background jobs.

* :func:`state_class` builds a ``QObject`` subclass with one read-only Qt property per field, each with its **own**
  notify signal (``<field>Changed``), like ``Kiosk.session``: a page that shows the zone never re-evaluates bindings on
  the library list. ``set(**values)`` changes fields and emits only the signals of fields whose value changed.
* :class:`Jobs` runs slow work (PIN hashing, database reports, library scans, exports) off the GUI thread. Each job
  runs in its own short-lived daemon thread (jobs are rare and must never outlive the application), and its result is
  handed back to the GUI thread through a queued ``Signal(object)`` received by a ``@Slot(object)`` on a ``QObject``
  that lives in the GUI thread (research note R7 section 7.2). Nothing Qt-related is touched in the worker.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

_log = logging.getLogger(__name__)


class _StateBase(QObject):
    """Fields live in ``self._data``; :meth:`set` emits ``<field>Changed`` for every field that changed."""

    changed = Signal()
    _defaults: dict[str, Any] = {}

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._data: dict[str, Any] = {k: _fresh(v) for k, v in self._defaults.items()}

    def get(self, key: str) -> Any:
        return self._data[key]

    def set(self, **values: Any) -> list[str]:
        """Change fields; returns the names of the fields whose value changed."""
        changed: list[str] = []
        for key, value in values.items():
            if key not in self._data:
                raise KeyError(key)
            if not _same(self._data[key], value):
                self._data[key] = value
                changed.append(key)
        for key in changed:
            getattr(self, f"{key}Changed").emit()
        if changed:
            self.changed.emit()
        return changed

    def snapshot(self) -> dict[str, Any]:
        """A plain copy of every field (tests, logging)."""
        return {k: _fresh(v) for k, v in self._data.items()}


def state_class(name: str, fields: dict[str, tuple[Any, Any]], base: type = _StateBase) -> type:
    """A ``QObject`` class with read-only properties ``fields = {name: (qt_type, default)}``.

    Subclass the result to add slots: ``class ZoneModel(state_class("ZoneState", {...})): ...``.
    """
    namespace: dict[str, Any] = {"_defaults": {k: v for k, (_t, v) in fields.items()}}
    for key, (qt_type, _default) in fields.items():
        signal = Signal()
        namespace[f"{key}Changed"] = signal
        namespace[key] = Property(qt_type, (lambda k: lambda self: self._data[k])(key), notify=signal)
    return type(name, (base,), namespace)


def _fresh(value: Any) -> Any:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b) and type(a) is type(b)
    except Exception:  # noqa: BLE001 - e.g. NumPy arrays: treat as changed
        return False


# ------------------------------------------------------------------------------------------------------------- jobs
class Jobs(QObject):
    """Run callables off the GUI thread; deliver ``on_done(result)`` / ``on_error(exc)`` on the GUI thread.

    ``busy`` counts running jobs by tag so a page can show a spinner for "its" work. After :meth:`close` no result is
    delivered any more (the application is going away).
    """

    _done = Signal(object)
    busyChanged = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._closed = False
        self._running: dict[str, int] = {}
        self._lock = threading.Lock()
        self._threads: set[threading.Thread] = set()
        self._done.connect(self._deliver)

    def submit(self, fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None,
               on_error: Callable[[BaseException], None] | None = None, tag: str = "") -> bool:
        """Start ``fn`` in a daemon thread. Returns False when the jobs are closed."""
        if self._closed:
            return False
        self._running[tag] = self._running.get(tag, 0) + 1
        self.busyChanged.emit()

        def run() -> None:
            try:
                outcome: tuple[bool, Any] = (True, fn())
            except BaseException as exc:  # noqa: BLE001 - reported on the GUI thread
                outcome = (False, exc)
            try:
                if not self._closed:
                    self._done.emit((tag, on_done, on_error, outcome))
            except RuntimeError:  # the QObject is already gone (interpreter shutdown)
                pass
            finally:
                with self._lock:
                    self._threads.discard(threading.current_thread())

        thread = threading.Thread(target=run, name=f"posekiosk-admin-{tag or 'job'}", daemon=True)
        with self._lock:
            self._threads.add(thread)
        thread.start()
        return True

    def run_now(self, fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None,
                on_error: Callable[[BaseException], None] | None = None) -> None:
        """Synchronous variant with the same callbacks (tests and trivial work)."""
        try:
            result = fn()
        except BaseException as exc:  # noqa: BLE001
            if on_error is not None:
                on_error(exc)
            else:
                _log.exception("admin job failed")
            return
        if on_done is not None:
            on_done(result)

    def busy(self, tag: str = "") -> bool:
        if tag:
            return self._running.get(tag, 0) > 0
        return any(n > 0 for n in self._running.values())

    def wait(self, timeout: float = 5.0) -> bool:
        """Join the running job threads (shutdown, tests). True when all finished in time."""
        import time

        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                threads = list(self._threads)
            if not threads:
                return True
            for t in threads:
                t.join(max(0.0, deadline - time.monotonic()))
            if time.monotonic() >= deadline:
                with self._lock:
                    return not any(t.is_alive() for t in self._threads)

    def close(self) -> None:
        self._closed = True

    @Slot(object)
    def _deliver(self, item: Any) -> None:
        tag, on_done, on_error, (ok, value) = item
        self._running[tag] = max(0, self._running.get(tag, 0) - 1)
        self.busyChanged.emit()
        if self._closed:
            return
        try:
            if ok:
                if on_done is not None:
                    on_done(value)
            elif on_error is not None:
                on_error(value)
            else:
                _log.error("admin job %s failed: %s", tag or "?", value, exc_info=value)
        except Exception:  # noqa: BLE001 - a broken callback must not break the event loop
            _log.exception("admin job callback %s failed", tag or "?")


__all__ = ["state_class", "Jobs"]
