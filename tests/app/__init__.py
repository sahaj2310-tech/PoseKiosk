"""Tests of the Qt application layer (posekiosk/app). Headless: offscreen platform, software scene graph, no camera.

Importing this package sets the environment before any Qt module is loaded, so every test in it runs without a GPU and
without disturbing benchmarks running on the machine.
"""
from __future__ import annotations

import os
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parents[2] / "posekiosk" / "app" / "assets" / "fonts"

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("QT_QPA_FONTDIR", str(FONT_DIR))
os.environ.setdefault("QML_DISABLE_DISK_CACHE", "1")


def qt_app():
    """The process-wide QGuiApplication (created on first use)."""
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


def spin(seconds: float, until=None) -> bool:
    """Run the Qt event loop for up to ``seconds``; stop early when ``until()`` becomes true. Returns ``until()``."""
    import time

    from PySide6.QtCore import QCoreApplication, QEventLoop

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until is not None else True
