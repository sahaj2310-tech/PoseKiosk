"""Native Qt Quick items of the kiosk app (APP_CONTRACT section 2): ``VideoFeed``, ``SkeletonItem``, ``MannequinItem``.

``posekiosk.app.application.register_types()`` calls :func:`register_types` to expose them in the QML module
``Posekiosk.Native 1.0`` (the module also holds the ``Kiosk``, ``I18n`` and ``Audio`` singletons registered there).
Submodules are imported lazily so that importing this package costs nothing until the types are needed.
"""
from __future__ import annotations

import logging

_log = logging.getLogger(__name__)

QML_URI = "Posekiosk.Native"
QML_MAJOR = 1
QML_MINOR = 0

_registered: set[str] = set()


def register_types(uri: str = QML_URI, major: int = QML_MAJOR, minor: int = QML_MINOR) -> None:
    """Register ``VideoFeed``, ``SkeletonItem`` and ``MannequinItem`` with QML (idempotent per URI).

    Must run after ``QGuiApplication`` exists and before QML that imports the module is loaded.
    """
    if uri in _registered:
        return
    from PySide6.QtQml import qmlRegisterType

    from .mannequin import MannequinItem
    from .skeleton import SkeletonItem
    from .video import VideoFeed

    qmlRegisterType(VideoFeed, uri, major, minor, "VideoFeed")
    qmlRegisterType(SkeletonItem, uri, major, minor, "SkeletonItem")
    qmlRegisterType(MannequinItem, uri, major, minor, "MannequinItem")
    _registered.add(uri)
    _log.debug("registered native items in %s %d.%d", uri, major, minor)


__all__ = ["register_types", "QML_URI", "QML_MAJOR", "QML_MINOR"]
