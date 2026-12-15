"""The games package (docs/APP_CONTRACT.md 7): entertainment content of the kiosk.

* :mod:`.wall` - Pose Wall rules: timing, judging window, lives, streak multipliers, speed-up (pure Python);
* :mod:`.wallshape` - the wall's geometry: body-shaped openings from the ghost landmarks (pure NumPy);
* :mod:`.quiz` - the body-quiz bank (``data/quiz_bank.json``, Korean and English) and one quiz round (pure Python);
* :mod:`.content` - wall poses and answer poses from the exercise library and ``courses.json`` (pure Python);
* :mod:`.service` - :class:`~.service.Games`, the QML singleton ``Games`` the session drives;
* :mod:`.items` - ``PoseWallItem``, the wall drawn over the mirror;
* ``qml/`` - the Pose Wall and quiz components used by ``WallScreen.qml`` / ``QuizScreen.qml``; ``i18n/`` - the
  package's ``games.*`` strings.

``register(ctx)`` is called by ``posekiosk.app.application.register_extensions`` before QML loads.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
QML_DIR = PACKAGE_DIR / "qml"
_INSTANCE: Any = None


def instance() -> Any:
    """The running :class:`~.service.Games` (None before ``register``)."""
    return _INSTANCE


def library_dirs(paths: Any) -> list[Path]:
    """Library folders (built-in first, then the administrator's) for ``courses.json``."""
    dirs: list[Path] = []
    project_root = getattr(paths, "project_root", None)
    data_root = getattr(paths, "data_root", None)
    dirs.append(Path(project_root) / "library" if project_root is not None else PACKAGE_DIR.parents[2] / "library")
    if data_root is not None:
        dirs.append(Path(data_root) / "library")
    return dirs


def register(ctx: Any) -> Any:
    """Create the ``Games`` service, register it (QML singleton ``Games``) and ``PoseWallItem`` in ``Posekiosk.Native``."""
    global _INSTANCE
    from PySide6.QtQml import qmlRegisterSingletonInstance, qmlRegisterType

    from .items import PoseWallItem
    from .service import Games

    if getattr(ctx, "i18n", None) is not None and hasattr(ctx.i18n, "catalogues"):
        ctx.i18n.catalogues.add_directory(PACKAGE_DIR / "i18n")
    paths = getattr(ctx, "paths", None)
    seed = getattr(getattr(ctx, "opt", None), "seed", None)
    simulated = getattr(ctx, "sim", None) is not None or bool(getattr(getattr(ctx, "opt", None), "sim", None))

    def session_board() -> Any:
        """Today's Pose Wall board of the visitor session (the database's), looked up when needed."""
        return getattr(getattr(getattr(ctx, "session", None), "recorder", None), "board", None)

    games = Games(ctx.kiosk, ctx.link, ctx.i18n, ctx.audio, data_root=getattr(paths, "data_root", None),
                  library_dirs=library_dirs(paths), parent=ctx.kiosk,
                  seed=int(seed) if (simulated and seed is not None) else None, board=session_board)
    qmlRegisterSingletonInstance(Games, "Posekiosk.Native", 1, 0, "Games", games)
    qmlRegisterType(PoseWallItem, "Posekiosk.Native", 1, 0, "PoseWallItem")
    ctx.games = games
    _INSTANCE = games
    app = getattr(ctx, "app", None)
    if app is not None and hasattr(app, "aboutToQuit"):
        app.aboutToQuit.connect(games.shutdown)
    return games


__all__ = ["register", "instance", "library_dirs", "PACKAGE_DIR", "QML_DIR"]
