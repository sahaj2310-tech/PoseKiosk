"""``PoseWallItem``: one part of the Pose Wall drawn over the mirror (QML type of ``Posekiosk.Native``).

Properties: ``part`` (``slab`` | ``rim`` | ``glow`` | ``cracks``), ``slot`` (the player whose opening this wall has:
-1 = every player's, as on one shared mirror; 0 / 1 = that player only, one wall per per-player cell), the image
mapping of the mirror it lies on (``sourceRect``, ``mirrored``, ``sourceWidth``, ``sourceHeight`` - bind them to the
``MirrorView``, or to the mapping latched when the wall arrived, as ``WallView`` does), ``tint``, ``rimColor0`` /
``rimColor1`` (the outline of the first / second opening drawn), ``glowColor``, ``crackColor``, ``crackSeed``.

The openings come from the ``Games`` service (ghost landmarks of the wall pose, image pixels); the distance field and
the outline are computed once per ghost and mapping and shared by every part (:mod:`.wallshape`). Geometry is built
on the GUI thread in ``updatePolish`` (``VertexBufferItem``) - and only while the item is shown (a hidden part, e.g.
the glow or the cracks at opacity 0, rebuilds when it appears); animate ``opacity`` / ``scale`` in QML for the
approach, the pass flash and the crash - they cost nothing on the render thread. ``build_count`` (VertexBufferItem)
counts the builds (tests).

The parts build in item coordinates (``VertexBufferItem.source_space`` stays False): the opening's distance field is a
grid over the item, and ``WallView`` keeps the mapping still for the life of a wall (latched when it arrives,
re-latched only after a 3 % drift of the crop), so a wall builds once per opening plus the odd re-latch - the
transform-node mode would save little here.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PySide6.QtCore import Property, QRectF, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtQuick import QQuickItem

from ..items.skeleton import VertexBufferItem
from ..render import stroke_geo as sg
from . import wallshape as ws

_log = logging.getLogger(__name__)
_PARTS = ("slab", "rim", "glow", "cracks")
_FIELD_CACHE: dict[tuple, ws.OpeningField] = {}


def _rgb(c: QColor) -> tuple[float, float, float]:
    return (c.redF(), c.greenF(), c.blueF())


def field_for(games: Any, rect: tuple[float, float, float, float], size: tuple[float, float],
              mirrored: bool, cell: float, slot: int = -1) -> ws.OpeningField:
    """The opening field of the current openings in one item mapping (cached; every part of the wall shares it).
    ``slot`` >= 0 keeps only that player's opening (the wall of one per-player cell)."""
    version = int(getattr(games, "openings_version", 0)) if games is not None else 0
    key = (id(games), version, tuple(round(v, 1) for v in rect), (round(size[0], 1), round(size[1], 1)), bool(mirrored),
           round(cell, 2), int(slot))
    hit = _FIELD_CACHE.get(key)
    if hit is not None:
        return hit
    openings = []
    for s, (xy, conf) in sorted((games.openings() if games is not None else {}).items()):
        if slot >= 0 and int(s) != slot:
            continue
        pts = sg.map_points(xy, rect, size, mirrored)
        openings.append(ws.body_capsules(pts, conf, margin=1.08))
    f = ws.opening_field(size[0], size[1], openings, cell)
    if len(_FIELD_CACHE) > 12:
        _FIELD_CACHE.clear()
    _FIELD_CACHE[key] = f
    return f


class PoseWallItem(VertexBufferItem):
    """One part of the Pose Wall (see the module docstring)."""

    partChanged = Signal()
    sourceRectChanged = Signal()
    mirroredChanged = Signal()
    sourceWidthChanged = Signal()
    sourceHeightChanged = Signal()
    tintChanged = Signal()
    rimColor0Changed = Signal()
    rimColor1Changed = Signal()
    glowColorChanged = Signal()
    crackColorChanged = Signal()
    crackSeedChanged = Signal()
    cellChanged = Signal()
    slotChanged = Signal()

    def __init__(self, parent: QQuickItem | None = None) -> None:
        super().__init__(parent)
        self._part = "slab"
        self._slot = -1
        self._rect = QRectF()
        self._mirrored = True
        self._sw = 0
        self._sh = 0
        # Aurora Night defaults (Theme.grape glass, lavender-white rims, Theme.aqua pass flash, Theme.amber cracks);
        # WallView.qml sets every one of them from the Theme.
        self._tint = QColor("#7A64B0")
        self._rim0 = QColor("#EEEBFF")
        self._rim1 = QColor("#EEEBFF")
        self._glow = QColor("#E2C285")
        self._crack = QColor("#D08A55")
        self._seed = 0
        self._cell = 30.0
        self._games: Any = None
        self._connect_games()

    def _connect_games(self) -> None:
        try:
            from .service import Games

            games = Games.instance()
        except Exception:  # noqa: BLE001 - the item draws nothing without the service
            games = None
        if games is not None and games is not self._games:
            self._games = games
            games.openingsChanged.connect(self._on_openings)

    @Slot()
    def _on_openings(self) -> None:
        self.invalidate()

    def _release(self) -> None:
        """Let go of the games service and the geometry (the item left its window or is being destroyed; the
        ``VertexBufferItem`` release hook calls this): no more rebuilds for a wall nobody sees."""
        games, self._games = self._games, None
        if games is not None:
            try:
                games.openingsChanged.disconnect(self._on_openings)
            except (RuntimeError, TypeError):  # already gone, or never connected
                pass
        parent_release = getattr(super(), "_release", None)
        if callable(parent_release):
            parent_release()

    # ------------------------------------------------------------------ geometry
    def _mapping(self) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
        r = self._rect
        if r.width() > 0 and r.height() > 0:
            rect = (r.x(), r.y(), r.width(), r.height())
        else:
            rect = (0.0, 0.0, float(max(self._sw, 1)), float(max(self._sh, 1)))
        return rect, (max(self.width(), 1.0), max(self.height(), 1.0))

    def build_vertices(self) -> np.ndarray:
        if self.width() < 2 or self.height() < 2:
            return sg.empty_vertices()
        self._connect_games()
        rect, size = self._mapping()
        f = field_for(self._games, rect, size, self._mirrored, self._cell, self._slot)
        feather = 1.0 / max(self.device_scale(), 1e-6)
        look = ws.WallLook(tint=_rgb(self._tint), rims=[_rgb(self._rim0), _rgb(self._rim1)],
                           glow_colour=_rgb(self._glow), crash_colour=_rgb(self._crack), crack_seed=self._seed,
                           feather=feather)
        if self._part == "slab":
            return ws.slab_vertices(f, look)
        if self._part == "rim":
            return ws.rim_vertices(f, look)
        if self._part == "glow":
            return ws.glow_vertices(f, look)
        return ws.crack_vertices(f, look)

    # ------------------------------------------------------------------ properties
    def _set(self, attr: str, value: Any, signal: Signal) -> None:
        if getattr(self, attr) == value:
            return
        setattr(self, attr, value)
        signal.emit()
        self.invalidate()

    def _get_part(self) -> str:
        return self._part

    def _set_part(self, v: str) -> None:
        v = str(v)
        if v not in _PARTS:
            _log.warning("PoseWallItem: unknown part %r (expected one of %s)", v, ", ".join(_PARTS))
            return
        self._set("_part", v, self.partChanged)

    part = Property(str, _get_part, _set_part, notify=partChanged)

    def _get_slot(self) -> int:
        return self._slot

    def _set_slot(self, v: int) -> None:
        self._set("_slot", int(v) if int(v) in (0, 1) else -1, self.slotChanged)

    slot = Property(int, _get_slot, _set_slot, notify=slotChanged)

    def _get_rect(self) -> QRectF:
        return QRectF(self._rect)

    def _set_rect(self, v: QRectF) -> None:
        self._set("_rect", QRectF(v), self.sourceRectChanged)

    sourceRect = Property(QRectF, _get_rect, _set_rect, notify=sourceRectChanged)

    def _get_mirrored(self) -> bool:
        return self._mirrored

    def _set_mirrored(self, v: bool) -> None:
        self._set("_mirrored", bool(v), self.mirroredChanged)

    mirrored = Property(bool, _get_mirrored, _set_mirrored, notify=mirroredChanged)

    def _get_sw(self) -> int:
        return self._sw

    def _set_sw(self, v: int) -> None:
        self._set("_sw", int(v), self.sourceWidthChanged)

    sourceWidth = Property(int, _get_sw, _set_sw, notify=sourceWidthChanged)

    def _get_sh(self) -> int:
        return self._sh

    def _set_sh(self, v: int) -> None:
        self._set("_sh", int(v), self.sourceHeightChanged)

    sourceHeight = Property(int, _get_sh, _set_sh, notify=sourceHeightChanged)

    def _get_tint(self) -> QColor:
        return QColor(self._tint)

    def _set_tint(self, v: QColor) -> None:
        self._set("_tint", QColor(v), self.tintChanged)

    tint = Property(QColor, _get_tint, _set_tint, notify=tintChanged)

    def _get_rim0(self) -> QColor:
        return QColor(self._rim0)

    def _set_rim0(self, v: QColor) -> None:
        self._set("_rim0", QColor(v), self.rimColor0Changed)

    rimColor0 = Property(QColor, _get_rim0, _set_rim0, notify=rimColor0Changed)

    def _get_rim1(self) -> QColor:
        return QColor(self._rim1)

    def _set_rim1(self, v: QColor) -> None:
        self._set("_rim1", QColor(v), self.rimColor1Changed)

    rimColor1 = Property(QColor, _get_rim1, _set_rim1, notify=rimColor1Changed)

    def _get_glow(self) -> QColor:
        return QColor(self._glow)

    def _set_glow(self, v: QColor) -> None:
        self._set("_glow", QColor(v), self.glowColorChanged)

    glowColor = Property(QColor, _get_glow, _set_glow, notify=glowColorChanged)

    def _get_crack(self) -> QColor:
        return QColor(self._crack)

    def _set_crack(self, v: QColor) -> None:
        self._set("_crack", QColor(v), self.crackColorChanged)

    crackColor = Property(QColor, _get_crack, _set_crack, notify=crackColorChanged)

    def _get_seed(self) -> int:
        return self._seed

    def _set_seed(self, v: int) -> None:
        self._set("_seed", int(v), self.crackSeedChanged)

    crackSeed = Property(int, _get_seed, _set_seed, notify=crackSeedChanged)

    def _get_cell(self) -> float:
        return self._cell

    def _set_cell(self, v: float) -> None:
        self._set("_cell", max(8.0, float(v)), self.cellChanged)

    cell = Property(float, _get_cell, _set_cell, notify=cellChanged)


__all__ = ["PoseWallItem", "field_for"]
