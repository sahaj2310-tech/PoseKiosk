"""The visitor flow package (docs/APP_CONTRACT.md 7 and 7.1; docs/UI_DESIGN.md section 6).

* :mod:`.library` - exercise files and ``courses.json`` compiled into exercise infos, courses and pools (no Qt);
* :mod:`.flow` - :class:`~.flow.VisitorFlow`, the attract -> ... -> goodbye state machine (no Qt);
* :mod:`.results` - scores and result cards (no Qt);
* :mod:`.records` - :class:`~.records.VisitRecorder`, everything a visit stores through ``posekiosk.data`` (no Qt);
* :mod:`.board` - :class:`~.board.WallBoard`, today's Pose Wall board read from the database (no Qt; the games
  package and the admin Data page use the recorder's board);
* :mod:`.service` - :class:`~.service.Session`, the Qt host plugged into ``Kiosk`` and the QML singleton ``Session``;
* ``qml/`` - session components used by the visitor screens; ``i18n/`` - the package's ``session.*`` strings.

``register(ctx)`` is called by ``posekiosk.app.application.register_extensions`` before QML loads.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
_INSTANCE: Any = None


def instance() -> Any:
    """The running :class:`~.service.Session` (None before ``register``)."""
    return _INSTANCE


def register(ctx: Any) -> Any:
    """Create the ``Session`` service, plug it into ``ctx.kiosk`` and register it to QML as ``Session``."""
    global _INSTANCE
    from PySide6.QtQml import qmlRegisterSingletonInstance

    from .service import Session

    if ctx.i18n is not None and hasattr(ctx.i18n, "catalogues"):
        ctx.i18n.catalogues.add_directory(PACKAGE_DIR / "i18n")
    paths = getattr(ctx, "paths", None)
    data_root = getattr(paths, "data_root", None)
    project_root = getattr(paths, "project_root", None)

    def games_lookup() -> Any:
        games = getattr(ctx, "games", None)
        if games is not None:
            return games
        try:
            import importlib

            module = importlib.import_module("posekiosk.app.games")
        except Exception:  # noqa: BLE001 - the games package is optional
            return None
        found = getattr(module, "instance", None)
        if callable(found):
            try:
                return found()
            except Exception:  # noqa: BLE001
                return None
        return getattr(module, "GAMES", None)

    session = Session(ctx.kiosk, ctx.link, ctx.i18n, ctx.audio, ctx.config, data_root=data_root,
                      project_root=project_root, games_lookup=games_lookup, parent=ctx.kiosk)
    qmlRegisterSingletonInstance(Session, "Posekiosk.Native", 1, 0, "Session", session)
    ctx.session = session
    _INSTANCE = session
    return session


__all__ = ["register", "instance", "PACKAGE_DIR"]
