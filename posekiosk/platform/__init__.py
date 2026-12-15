"""Windows integration for the kiosk processes (docs/ARCHITECTURE.md sections 12 and 13.5).

Three modules, all standard library + ``ctypes`` only, so the supervisor can import them even when Smart App Control
is refusing every unsigned binary:

* :mod:`posekiosk.platform.win` - single-instance guard with a message channel from later launches, per-process tuning
  (priority class, power-throttling / EcoQoS opt-out, timer resolution, keep-awake power requests, error-dialog
  suppression, CPU-set layout and soft core preference), thread helpers (priority, QoS, MMCSS, CPU sets), window
  helpers by ``HWND`` (topmost, foreground, cursor, edge gestures, hang check) and
  :func:`~posekiosk.platform.win.tune_process` with exit-time undo.
* :mod:`posekiosk.platform.displays` - read-only monitor enumeration (geometry, work area, mode, refresh, orientation,
  DPI, EDID name, connection) and :func:`~posekiosk.platform.displays.choose_kiosk_display`.
* :mod:`posekiosk.platform.sysinfo` - process / system memory, handle counts, CPU load (machine, per logical processor,
  per process), uptimes, power source and processor frequency limits without ``psutil``, plus the cheap
  :class:`~posekiosk.platform.sysinfo.Sampler` for the 1 Hz status message.

Nothing in this package changes machine-wide or persistent state: there are no registry writes, power-plan changes,
scheduled tasks or policies (those belong to the reversible handover scripts, R6 section 12). Every setting is scoped
to the calling process, one of its threads, or a window it names, and disappears when the process exits. Every
public function is fail-soft: a missing API or a refusal is logged and reported as ``False`` / ``None`` / an empty
result, never raised.

The modules are imported explicitly (``from posekiosk.platform import win``); importing the package itself loads nothing.
"""
from __future__ import annotations

__all__ = ["displays", "sysinfo", "win"]
