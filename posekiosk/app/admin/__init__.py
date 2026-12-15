"""The administrator area of the kiosk (UI_DESIGN section 7, APP_CONTRACT section 7, package ``admin``).

``register(ctx)`` is called by :func:`posekiosk.app.application.register_extensions` after the core singletons exist and
before QML loads. It merges this package's text catalogues (``admin.*`` keys), creates the :class:`~.backend.Admin`
object and registers it as the QML singleton ``Admin`` of ``Posekiosk.Native 1.0``, and installs the simulator's admin
commands (calibration, recording, camera, zone, library reload) so that every page works without a camera.

Modules: :mod:`.pin` (PIN flow), :mod:`.calibration` (wizard, diagnostics, floor grid), :mod:`.zone` (play zone),
:mod:`.courses` (``courses.json``), :mod:`.library` (exercise files), :mod:`.settings` (configuration values),
:mod:`.data` (KPI report, export, purge, logs) - all plain Python and unit-tested without Qt - and the Qt layer
:mod:`.models`, :mod:`.backend`, :mod:`.simext`. QML lives in ``posekiosk/app/admin/qml`` and is shown by
``posekiosk/app/qml/screens/AdminScreen.qml``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
I18N_DIR = PACKAGE_DIR / "i18n"
QML_DIR = PACKAGE_DIR / "qml"


def register(ctx: Any) -> Any:
    """Register the ``Admin`` singleton (APP_CONTRACT 7). Returns the object (also kept as ``ctx.admin``)."""
    from PySide6.QtQml import qmlRegisterSingletonInstance

    from .backend import Admin

    if getattr(ctx, "i18n", None) is not None:
        ctx.i18n.catalogues.add_directory(I18N_DIR)
    admin = Admin(ctx)
    qmlRegisterSingletonInstance(Admin, "Posekiosk.Native", 1, 0, "Admin", admin)
    ctx.admin = admin  # the QML engine does not own a singleton instance: keep it alive with the context
    try:
        from . import simext

        simext.install()
    except Exception:  # noqa: BLE001 - without the simulator hooks only the simulated admin commands are missing
        _log.debug("simulator admin commands not installed", exc_info=True)
    return admin


__all__ = ["register", "I18N_DIR", "QML_DIR"]
