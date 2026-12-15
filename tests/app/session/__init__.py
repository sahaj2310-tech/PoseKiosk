"""Tests of the visitor-flow package (posekiosk.app.session). The pure parts run without Qt; the application tests run the
whole app headless in a child process (offscreen platform, software scene graph), like tests/app/test_app_boot.py."""
from __future__ import annotations

from .. import qt_app, spin  # noqa: F401 - re-exported; importing tests.app sets the headless environment
