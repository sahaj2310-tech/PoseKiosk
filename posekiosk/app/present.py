"""Frame arrival -> frame swap: the response-latency KPI as docs/KPI_PROTOCOL.md section 3 defines it.

"From frame arrival (host QPC time when the capture call returns) to the presentation of the overlay drawn from that
frame (QPC time of the frame swap in the app)." Until 2026-11-16 the application measured to the moment its GUI thread
took the frame's result (the *hand-over*), before anything was drawn; that figure is kept alongside
(``perf_sample.handover_*``).

How a frame is followed to the screen:

1. ``Kiosk._on_frame`` hands the frame's result to the scene (properties, skeleton items, video) and calls
   :meth:`SwapTimer.handed` with the frame id and its arrival time (``t_capture_ns``, the engine's monotonic clock -
   the same QPC clock on this machine).
2. ``QQuickWindow.beforeSynchronizing`` - the scene graph copies the scene's state: the frame handed last is now on its
   way to the screen (with the threaded render loop the GUI thread is blocked during the copy, so nothing newer can
   slip in).
3. ``QQuickWindow.frameSwapped`` - that state was presented: latency = swap time - arrival.

A frame that was replaced by a newer one before a synchronisation, or whose synchronisation changed nothing that had to
be drawn (no swap followed before the next one), was never shown and is not counted. Frames the engine flagged as
start-up frames (``warmup``: captured while it prepared its models) are left out and counted separately.

Both window signals are connected directly: with the threaded render loop they arrive on the render thread, so the
timer only records under a lock; the GUI thread collects the results (:meth:`SwapTimer.take`).
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any

_log = logging.getLogger(__name__)

#: Results kept until the GUI thread collects them (about 2 minutes at 30 fps; older ones are dropped).
MAX_PENDING = 4096


class SwapTimer:
    """Pairs handed-over frames with the frame swaps that presented them (module docstring)."""

    def __init__(self, clock: Any = time.monotonic_ns) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._handed: tuple[int, int, bool] | None = None  #: (frame id, t_capture_ns, warmup), not yet synchronised
        self._syncing: tuple[int, int, bool] | None = None  #: synchronised, waiting for its swap
        self._done: collections.deque[tuple[int, float, bool]] = collections.deque(maxlen=MAX_PENDING)
        self.swaps = 0  #: frame swaps seen (diagnostics)
        self.presented = 0  #: frames whose swap was timed
        #: thread the swaps were seen on (the render thread with the threaded loop; the GUI thread with the basic loop)
        self.swap_thread: int | None = None
        self.gui_thread = threading.get_ident()
        self._windows: list[Any] = []

    # ------------------------------------------------------------------ GUI thread
    def handed(self, frame_id: int, t_capture_ns: int, warmup: bool = False) -> None:
        """The scene now shows this frame's result (``Kiosk._on_frame``)."""
        if t_capture_ns <= 0:
            return
        with self._lock:
            self._handed = (int(frame_id), int(t_capture_ns), bool(warmup))

    def take(self) -> list[tuple[int, float, bool]]:
        """The frames presented since the last call: ``(frame id, arrival -> swap ms, warmup)``."""
        with self._lock:
            out = list(self._done)
            self._done.clear()
        return out

    def attach(self, window: Any) -> bool:
        """Follow ``window`` (a ``QQuickWindow``); False when it has no such signals."""
        try:
            from PySide6.QtCore import Qt

            direct = Qt.ConnectionType.DirectConnection
            window.beforeSynchronizing.connect(self.on_sync, direct)
            window.frameSwapped.connect(self.on_swap, direct)
        except (AttributeError, RuntimeError, TypeError) as exc:
            _log.warning("frame swaps cannot be timed (%s); the latency KPI has no presentation figures", exc)
            return False
        self._windows.append(window)
        return True

    def describe(self) -> dict[str, Any]:
        """Counters for logs and tests."""
        with self._lock:
            return {"swaps": self.swaps, "presented": self.presented, "attached": bool(self._windows),
                    "render_thread": None if self.swap_thread is None else self.swap_thread != self.gui_thread}

    def detach(self) -> None:
        if self._windows:
            _log.info("frame swaps: %s", self.describe())
        for window in self._windows:
            for name, slot in (("beforeSynchronizing", self.on_sync), ("frameSwapped", self.on_swap)):
                try:
                    getattr(window, name).disconnect(slot)
                except (AttributeError, RuntimeError, TypeError):
                    pass
        self._windows.clear()

    # ------------------------------------------------------------------ render thread (or GUI thread: basic loop)
    def on_sync(self) -> None:
        """``beforeSynchronizing``: the frame handed last goes to the screen with this render."""
        with self._lock:
            # A frame synchronised before and not swapped since was never shown (its state changed nothing that had
            # to be drawn): it is replaced, never counted late with the swap of a later render (an animation).
            self._syncing, self._handed = self._handed, None

    def on_swap(self) -> None:
        """``frameSwapped``: what was synchronised is on the screen now."""
        now = self._clock()
        with self._lock:
            self.swaps += 1
            if self.swap_thread is None:
                self.swap_thread = threading.get_ident()
            item, self._syncing = self._syncing, None
            if item is None:
                return
            fid, t_capture, warmup = item
            self._done.append((fid, (now - t_capture) / 1e6, warmup))
            self.presented += 1


__all__ = ["SwapTimer", "MAX_PENDING"]
