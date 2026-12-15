"""``SkeletonItem``: one person's skeleton, ghost or silhouette drawn as antialiased triangles (APP_CONTRACT 2.3).

Threading model (docs/research R7 sections 5, 7.4 and 13):

* All geometry is built on the **GUI thread** with NumPy (:mod:`posekiosk.app.render.stroke_geo`), lazily in
  ``updatePolish`` so several property changes in one frame cost one rebuild.
* The **render thread** only runs ``updatePaintNode``: it takes the prepared vertex array under a lock, (re)allocates
  the ``QSGGeometry`` if the vertex count changed, ``memmove``-s the bytes and marks the node dirty. It never reads any
  other Python state.
* The attribute set returned by ``QSGGeometry.defaultAttributes_ColoredPoint2D()`` is kept alive at module level (a
  temporary crashed 5 of 6 runs in R7).
* The scene graph owns every node: the root returned from ``updatePaintNode`` passes to C++, a geometry node below a
  transform node is handed over with :func:`hand_to_scene_graph`, and no node wrapper is kept between calls (each call
  finds the nodes again from ``old``). A Python-owned node below a returned root was deleted by its wrapper while the
  render thread drew it - the access violation of the 2026-11-15 stability run when an admin page with the live
  picture was left.
* No Python callable is connected to a render-thread signal.

``VertexBufferItem`` is the reusable base for every item that draws a ColoredPoint2D triangle list
(``MannequinItem`` and the games' ``PoseWallItem`` derive from it as well).

Memory: PySide6 6.12 keeps the Python wrapper of every QML-created Python item after its C++ object is gone
(``research/tmp/fe_audit/wrapper_leak2.py``: any QQuickItem subclass, with or without connections). The wrappers
cannot be freed from here, so what they hold is: when an item leaves its window (``releaseResources``, or
``windowChanged`` to no window) or on an explicit :meth:`VertexBufferItem.release`, :meth:`VertexBufferItem._release`
stops timers and drops vertex buffers, meshes and pose arrays. Subclasses extend ``_release`` for their own state.
"""
from __future__ import annotations

import ctypes
import logging
import math
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import Property, QPointF, QRectF, Signal, Slot
from PySide6.QtGui import QColor, QMatrix4x4
from PySide6.QtQuick import (QQuickItem, QSGGeometry, QSGGeometryNode, QSGNode, QSGTransformNode,
                             QSGVertexColorMaterial)

from ...core.skeleton_def import NUM_LANDMARKS, NUM_SEGMENTS
from ..render import stroke_geo as sg

_log = logging.getLogger(__name__)

#: Must outlive every QSGGeometry that uses it (R7 13.1): module-level, never a temporary.
_ATTRS = QSGGeometry.defaultAttributes_ColoredPoint2D()


def _load_release_ownership() -> Any:
    """``Shiboken::Object::releaseOwnership(PyObject*)`` from the shiboken6 library, or None.

    PySide6 gives the scene graph the node *returned* by ``updatePaintNode`` (ownership moves to C++), but a node that
    is only appended below it (``appendChildNode``) stays owned by its Python wrapper: when that wrapper goes away the
    C++ node is deleted, wherever the scene graph still uses it. This is the call PySide itself makes when a
    typesystem rule moves ownership to C++; there is no Python-level API for it (``shiboken6.invalidate`` does not
    stop the deletion of a non-QObject).

    Loaded with ``ctypes.PyDLL``, not ``CDLL``: a ``CDLL`` call releases the GIL, and ``releaseOwnership`` changes Python
    object state (the wrapper's parent info, ``Py_INCREF`` of a C++-wrapper object) - it runs on the render thread
    while the GUI thread runs Python."""
    try:
        import os

        import shiboken6

        lib = ctypes.PyDLL(os.path.join(os.path.dirname(shiboken6.__file__), "shiboken6.abi3.dll"))
        fn = getattr(lib, "?releaseOwnership@Object@Shiboken@@YAXPEAU_object@@@Z")
        fn.argtypes = [ctypes.py_object]
        fn.restype = None
        return fn
    except (OSError, AttributeError, ImportError):
        return None


_release_ownership = _load_release_ownership()
#: Fallback when the library call is unavailable: wrappers kept for the life of the process, so that Python never
#: deletes a node the scene graph owns (a few hundred bytes per node created; logged once). When the scene graph
#: deletes such a node, the C++ destructor of the Python-created node (a shiboken wrapper class) invalidates the kept
#: wrapper, so clearing this list at interpreter exit deletes nothing twice (tests/app/test_items_offscreen.py).
_kept_wrappers: list[Any] = []


def hand_to_scene_graph(node: QSGNode) -> None:
    """Give ``node`` (created in Python, now part of a returned subtree with ``OwnedByParent``) to the scene graph:
    Python must never delete it.

    Without this the wrapper deletes the node when its last reference goes - on the GUI thread (an item leaving its
    window drops its references) while the render thread draws it, or a second time after the scene graph deleted it
    with its parent. Both were the native access violations of the 2026-11-15 stability run on leaving an admin page
    with the live picture (``QSGBatchRenderer::Renderer::prepareRenderMergedBatch`` ->
    ``QSGGeometryNode::activeMaterial`` on a deleted node, render thread)."""
    if _release_ownership is not None:
        _release_ownership(node)
        return
    if not _kept_wrappers:
        _log.warning("shiboken6 releaseOwnership unavailable: scene-graph node wrappers are kept for the process life")
    _kept_wrappers.append(node)


def qcolor_rgba(c: QColor) -> sg.RGBA:
    """QColor -> straight-alpha float tuple."""
    return (c.redF(), c.greenF(), c.blueF(), c.alphaF())


def rgba_qcolor(rgba: sg.RGBA) -> QColor:
    """Straight-alpha float tuple -> QColor."""
    c = QColor()
    c.setRgbF(*(float(min(max(v, 0.0), 1.0)) for v in rgba))
    return c


class VertexBufferItem(QQuickItem):
    """A QQuickItem whose content is one triangle list in ``QSGGeometry::ColoredPoint2D`` layout.

    Subclasses implement :meth:`build_vertices` (GUI thread) and call :meth:`invalidate` whenever an input changes.

    ``source_space`` (class attribute): False = :meth:`build_vertices` returns item coordinates (rebuilt whenever the
    mapping changes); True = it returns **image pixels** (:meth:`build_source_vertices`) and the base class maps them
    through a ``QSGTransformNode`` derived from :meth:`source_transform` (crop, mirroring, scale), so a moving crop
    costs no rebuild; strokes are rebuilt only when the scale changes by more than ``RESCALE_TOLERANCE``.
    """

    #: Build in image pixels and map through a transform node (see the class docstring).
    source_space = False
    #: Relative scale change that triggers a rebuild of source-space strokes (their widths are in item units).
    RESCALE_TOLERANCE = 0.10

    def __init__(self, parent: QQuickItem | None = None) -> None:
        super().__init__(parent)
        self.setFlag(QQuickItem.Flag.ItemHasContents, True)
        self._lock = threading.Lock()
        self._pending: np.ndarray = sg.empty_vertices()
        self._serial = 0  # bumped on every new buffer; the render thread copies only when it changed
        self._copied_serial = -1
        self._stale = False  # an update arrived while hidden; rebuild when shown
        # No wrapper of a scene-graph node is kept between updatePaintNode calls: the scene graph owns the nodes and
        # deletes them when it likes (item removed, graph invalidated); each call finds them again from ``old``.
        #: source space: (sx, sy, tx, ty) of image px -> item units, the scale the strokes were built for, and the
        #: serial of the transform (the render thread sets the matrix only when it changed)
        self._xform = (1.0, 1.0, 0.0, 0.0)
        self._built_scale = 0.0
        self._xform_serial = 0
        self._copied_xform = -1
        #: Diagnostics (read from tests): number of render-thread uploads and the last vertex count; rebuilds done.
        self.upload_count = 0
        self.last_vertex_count = 0
        self.build_ms = 0.0
        self.build_count = 0
        self._watched_window = None
        self.widthChanged.connect(self._on_size_changed)
        self.heightChanged.connect(self._on_size_changed)
        self.windowChanged.connect(self._on_window_changed)
        self.visibleChanged.connect(self._on_visible_changed)

    # ------------------------------------------------------------------------------------------------ GUI thread
    def invalidate(self) -> None:
        """Request a rebuild before the next frame (coalesced; deferred while the item is hidden)."""
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        self.polish()

    def build_vertices(self) -> np.ndarray:  # pragma: no cover - abstract
        """Return the vertex buffer for the current state (``float32[N, 3]``)."""
        return sg.empty_vertices()

    def device_scale(self) -> float:
        """Device pixels per item unit (includes every ancestor's scale and the window's device pixel ratio)."""
        win = self.window()
        dpr = float(win.effectiveDevicePixelRatio()) if win is not None else 1.0
        o = self.mapToScene(QPointF(0.0, 0.0))
        ex = self.mapToScene(QPointF(1.0, 0.0))
        ey = self.mapToScene(QPointF(0.0, 1.0))
        sx = math.hypot(ex.x() - o.x(), ex.y() - o.y())
        sy = math.hypot(ey.x() - o.x(), ey.y() - o.y())
        s = 0.5 * (sx + sy)
        return s * dpr if s > 1e-9 and math.isfinite(s) else dpr

    def rebuild_now(self) -> None:
        """Build and publish vertices immediately (GUI thread)."""
        import time

        t0 = time.perf_counter()
        try:
            verts = self.build_vertices()
        except Exception:  # never let a geometry bug take the UI down
            _log.exception("%s: building vertices failed", type(self).__name__)
            verts = sg.empty_vertices()
        self.build_ms = (time.perf_counter() - t0) * 1000.0
        self.build_count += 1
        verts = np.ascontiguousarray(verts, dtype=np.float32)
        with self._lock:
            self._pending = verts
            self._serial += 1
        self.update()

    def updatePolish(self) -> None:  # noqa: N802 - Qt override, GUI thread before sync
        self.rebuild_now()

    # ------------------------------------------------------------------------------------------- source space
    def source_transform(self) -> tuple[float, float, float, float]:
        """Source-space items: ``(sx, sy, tx, ty)`` mapping image px to item units (``x' = sx x + tx``)."""
        return (1.0, 1.0, 0.0, 0.0)

    def source_scale(self) -> float:
        """Item units per image pixel of the current mapping."""
        sx, sy, _tx, _ty = self._xform
        return 0.5 * (abs(sx) + abs(sy))

    def mapping_changed(self) -> None:
        """The crop, mirroring or size changed. Item-space items rebuild; source-space items only move their
        transform node, and rebuild when the scale moved by more than ``RESCALE_TOLERANCE`` since the last build."""
        if not self.source_space:
            self.invalidate()
            return
        xf = self.source_transform()
        if xf == self._xform:
            return
        with self._lock:
            self._xform = xf
            self._xform_serial += 1
        k = self.source_scale()
        if self._built_scale <= 0 or abs(k / self._built_scale - 1.0) > self.RESCALE_TOLERANCE:
            self.invalidate()
        else:
            self.update()

    # Size, window and visibility changes arrive through the item's own signals: PySide6 6.12 does not dispatch a
    # Python ``itemChange`` override (ItemChangeData is a union), so signals are the reliable route. Receivers are
    # ``@Slot``s (undecorated bound methods did not always dispatch, see MannequinItem._tick).
    @Slot()
    def _on_size_changed(self) -> None:
        self.mapping_changed()

    @Slot()
    def _on_window_resized(self) -> None:
        self.invalidate()  # the canvas scale (hence the feather) follows the window

    @Slot()
    def _on_window_changed(self) -> None:
        win = self.window()
        old = self._watched_window
        if old is not None and old is not win:
            self._watched_window = None
            for signal in (old.widthChanged, old.heightChanged):
                try:
                    signal.disconnect(self._on_window_resized)
                except (RuntimeError, TypeError):  # the window is being destroyed, or never connected
                    pass
        if win is None:  # removed from the scene (a Loader unloads it): drop everything heavy at once
            self._release()
            return
        if win is not self._watched_window:
            self._watched_window = win
            win.widthChanged.connect(self._on_window_resized)  # the canvas scale (hence the feather) follows it
            win.heightChanged.connect(self._on_window_resized)
        self._on_window_attached()
        if self.source_space:
            self._xform = self.source_transform()
        self.invalidate()

    def _on_window_attached(self) -> None:
        """Hook: the item has (again) a window; restore what :meth:`_release` dropped if it can."""

    @Slot()
    def _on_visible_changed(self) -> None:
        if self._stale and self.isVisible():
            self.invalidate()

    # ----------------------------------------------------------------------------------------------- releasing
    def releaseResources(self) -> None:  # noqa: N802 - Qt override (GUI thread, the item leaves its window)
        self._release()

    @Slot()
    def release(self) -> None:
        """Drop the item's buffers and pose data now (explicit use: a screen that knows the item is done); it draws
        nothing until it gets new input."""
        self._release()
        self.update()

    def _release(self) -> None:
        """Overridable: stop timers and drop vertex buffers, meshes and pose arrays (subclasses call super)."""
        with self._lock:
            self._pending = sg.empty_vertices()
            self._serial += 1
        self._stale = True
        if self.window() is None:  # the scene graph deletes the nodes; the next window gets fresh ones
            self._copied_serial = -1
            self._copied_xform = -1

    def holds_buffers(self) -> bool:
        """True while the item keeps any vertex data or pose arrays (leak checks: a released item holds none)."""
        return bool(self._pending.shape[0])

    # --------------------------------------------------------------------------------------------- render thread
    def updatePaintNode(self, old: QSGNode | None, _data: QQuickItem.UpdatePaintNodeData) -> QSGNode | None:  # noqa: N802
        with self._lock:
            verts = self._pending
            serial = self._serial
            xform = self._xform
            xserial = self._xform_serial
        root = old
        node: QSGGeometryNode | None
        xnode: QSGTransformNode | None
        if root is None:
            # First call, or the scene graph deleted our previous nodes (item moved to another window, graph
            # invalidated): start afresh. The returned root passes to the scene graph (PySide moves its ownership
            # to C++); a geometry node below a transform node is handed over explicitly (hand_to_scene_graph).
            node = QSGGeometryNode()
            geo = QSGGeometry(_ATTRS, 0)
            geo.setDrawingMode(QSGGeometry.DrawingMode.DrawTriangles)
            geo.setVertexDataPattern(QSGGeometry.DataPattern.StreamPattern)
            node.setGeometry(geo)  # (the node owns it from here: PySide moves its ownership)
            node.setFlag(QSGNode.Flag.OwnsGeometry)
            node.setMaterial(QSGVertexColorMaterial())
            node.setFlag(QSGNode.Flag.OwnsMaterial)
            self._copied_serial = -1
            self._copied_xform = -1
            if self.source_space:  # image px -> item units in a transform node above the geometry
                xnode = QSGTransformNode()
                xnode.appendChildNode(node)
                xnode.setFlag(QSGNode.Flag.OwnedByParent)
                node.setFlag(QSGNode.Flag.OwnedByParent)
                hand_to_scene_graph(node)
                root = xnode
            else:
                xnode = None
                root = node
        elif self.source_space:
            xnode = root if isinstance(root, QSGTransformNode) else None
            child = root.firstChild() if xnode is not None else None
            node = child if isinstance(child, QSGGeometryNode) else None
        else:
            xnode = None
            node = root if isinstance(root, QSGGeometryNode) else None
        if xnode is not None and xserial != self._copied_xform:
            sx, sy, tx, ty = xform
            xnode.setMatrix(QMatrix4x4(sx, 0.0, 0.0, tx, 0.0, sy, 0.0, ty, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
            xnode.markDirty(QSGNode.DirtyStateBit.DirtyMatrix)
            self._copied_xform = xserial
        geo = node.geometry() if node is not None else None
        if geo is None or node is None or serial == self._copied_serial:
            return root
        n = int(verts.shape[0])
        if geo.vertexCount() != n:
            geo.allocate(n)
        if n:
            ctypes.memmove(int(geo.vertexData()), verts.ctypes.data, verts.nbytes)
        geo.markVertexDataDirty()
        node.markDirty(QSGNode.DirtyStateBit.DirtyGeometry)
        # Render-side bookkeeping only (never read by the GUI thread while rendering; tests read it afterwards).
        with self._lock:
            self._copied_serial = serial
            self.upload_count += 1
            self.last_vertex_count = n
        return root


_STYLES = ("live", "ghost", "silhouette")
_HEADS = ("circle", "line")
_DEFAULT_BASE = {"live": sg.TEXT, "ghost": sg.VIOLET, "silhouette": sg.MUTED}


class SkeletonItem(VertexBufferItem):
    """Skeleton / ghost strokes for one person (APP_CONTRACT 2.3).

    QML properties: ``sourceRect`` (image pixels shown on the item; empty = the whole ``sourceWidth x sourceHeight``
    image), ``mirrored``, ``sourceWidth``, ``sourceHeight``, ``strokeWidth`` (canvas units), ``style``
    (``live`` | ``ghost`` | ``silhouette``), ``baseColor``, ``goodColor``, ``warnColor``, ``opacityScale``,
    ``contextOpacity`` (ghost: alpha of the inactive goal segments drawn thin under the active limbs; 0 = active
    limbs only), ``headStyle`` (``circle``, the default: the head as a circle outline; ``line``: ear line + face).

    Python-only: :meth:`set_pose` (GUI thread, cheap) and :meth:`clear`; slot ``release()``. For the ghost's
    breathing animate the item's ``opacity`` in QML (render-thread cheap); ``opacityScale`` is baked into the vertex
    colours.

    Source space: the strokes are built in image pixels once per pose and mapped by a transform node, so the crop
    easing every frame (auto-framing) moves the node instead of rebuilding the geometry; a zoom of more than 10 %
    rebuilds (stroke widths are in canvas units).
    """

    source_space = True

    sourceRectChanged = Signal()
    mirroredChanged = Signal()
    sourceWidthChanged = Signal()
    sourceHeightChanged = Signal()
    strokeWidthChanged = Signal()
    styleChanged = Signal()
    baseColorChanged = Signal()
    goodColorChanged = Signal()
    warnColorChanged = Signal()
    opacityScaleChanged = Signal()
    hasPoseChanged = Signal()
    contextOpacityChanged = Signal()
    headStyleChanged = Signal()

    def __init__(self, parent: QQuickItem | None = None) -> None:
        super().__init__(parent)
        self._source_rect = QRectF()
        self._mirrored = False
        self._src_w = 1920
        self._src_h = 1080
        self._stroke = 6.0
        self._style = "live"
        self._context = 0.0
        self._head = "circle"
        self._base: sg.RGBA | None = None
        self._good: sg.RGBA = sg.AQUA
        self._warn: sg.RGBA = sg.AMBER
        self._opacity_scale = 1.0
        self._xy: np.ndarray | None = None
        self._conf: np.ndarray | None = None
        self._closeness: np.ndarray | None = None
        self._active: np.ndarray | None = None

    # ------------------------------------------------------------------------------------------------ pose input
    def set_pose(
        self,
        xy: np.ndarray | None,
        conf: np.ndarray | None = None,
        closeness: np.ndarray | None = None,
        active: np.ndarray | None = None,
    ) -> None:
        """Set the person to draw (GUI thread). ``xy`` = ``float32[NUM_LANDMARKS, 2]`` unmirrored image pixels.

        ``conf`` ``float32[NUM_LANDMARKS]`` (None = all confident), ``closeness`` ``float32[NUM_SEGMENTS]`` (None =
        unscored), ``active`` ``bool[NUM_SEGMENTS]`` (None = all). ``None`` for ``xy`` clears the item.
        """
        had = self._xy is not None
        if xy is None:
            self._xy = None
        else:
            a = np.asarray(xy, dtype=np.float32)
            if a.shape != (NUM_LANDMARKS, 2):
                raise ValueError(f"xy must be [{NUM_LANDMARKS}, 2], got {a.shape}")
            self._xy = a
            self._conf = None if conf is None else np.asarray(conf, dtype=np.float32).reshape(NUM_LANDMARKS)
            self._closeness = None if closeness is None else np.asarray(closeness, np.float32).reshape(NUM_SEGMENTS)
            self._active = None if active is None else np.asarray(active).astype(bool).reshape(NUM_SEGMENTS)
        if had != (self._xy is not None):
            self.hasPoseChanged.emit()
        self.invalidate()

    def clear(self) -> None:
        """Draw nothing until the next :meth:`set_pose`."""
        self.set_pose(None)

    def _release(self) -> None:
        had = self._xy is not None
        self._xy = self._conf = self._closeness = self._active = None
        super()._release()
        if had:
            self.hasPoseChanged.emit()

    def holds_buffers(self) -> bool:
        return super().holds_buffers() or self._xy is not None

    def effective_source_rect(self) -> tuple[float, float, float, float]:
        r = self._source_rect
        if r.isValid() and r.width() > 0 and r.height() > 0:
            return (r.x(), r.y(), r.width(), r.height())
        return (0.0, 0.0, float(self._src_w), float(self._src_h))

    def stroke_style(self, scale: float = 1.0) -> sg.StrokeStyle:
        """The :class:`StrokeStyle` the current properties describe (feather from the current device scale). With
        ``scale`` (item units per unit of the geometry, source space) the widths are given in geometry units."""
        k = max(float(scale), 1e-6)
        feather = 1.0 / max(self.device_scale(), 1e-6) / k
        base = self._base or _DEFAULT_BASE[self._style]
        kw = {"feather": feather, "base": base, "good": self._good, "warn": self._warn, "opacity": self._opacity_scale,
              "head": self._head}
        if self._style == "ghost":
            return sg.StrokeStyle.ghost(self._stroke / k, context_alpha=self._context, **kw)
        if self._style == "silhouette":
            kw["opacity"] = 0.6 * self._opacity_scale
            return sg.StrokeStyle.silhouette(self._stroke / k, **kw)
        return sg.StrokeStyle.live(self._stroke / k, **kw)

    def source_transform(self) -> tuple[float, float, float, float]:
        """Image px -> item units for the current crop, size and mirroring (``x' = sx x + tx``, ``y' = sy y + ty``)."""
        rx, ry, rw, rh = self.effective_source_rect()
        w, h = float(self.width()), float(self.height())
        kx = w / rw if rw > 0 else 0.0
        ky = h / rh if rh > 0 else 0.0
        if self._mirrored:
            return (-kx, ky, w + kx * rx, -ky * ry)
        return (kx, ky, -kx * rx, -ky * ry)

    def build_vertices(self) -> np.ndarray:
        if self._xy is None or self.width() <= 0 or self.height() <= 0 or self._opacity_scale <= 0:
            return sg.empty_vertices()
        with self._lock:
            self._xform = self.source_transform()
            self._xform_serial += 1
        k = self.source_scale()
        if k <= 0:
            return sg.empty_vertices()
        self._built_scale = k
        # image pixels; the transform node maps them (no culling to the crop: the crop moves without a rebuild)
        return sg.build_skeleton(self._xy, self._conf, self._closeness, self._active, self.stroke_style(k))

    # ------------------------------------------------------------------------------------------------ properties
    def _set(self, attr: str, value: object, signal: Signal, mapping: bool = False) -> None:
        if getattr(self, attr) == value:
            return
        setattr(self, attr, value)
        signal.emit()
        if mapping:  # the crop / mirroring: the transform node follows, no rebuild below the rescale tolerance
            self.mapping_changed()
        else:
            self.invalidate()

    def _get_source_rect(self) -> QRectF:
        return QRectF(self._source_rect)

    def _set_source_rect(self, r: QRectF) -> None:
        self._set("_source_rect", QRectF(r), self.sourceRectChanged, mapping=True)

    sourceRect = Property(QRectF, _get_source_rect, _set_source_rect, notify=sourceRectChanged)

    def _get_mirrored(self) -> bool:
        return self._mirrored

    def _set_mirrored(self, v: bool) -> None:
        self._set("_mirrored", bool(v), self.mirroredChanged, mapping=True)

    mirrored = Property(bool, _get_mirrored, _set_mirrored, notify=mirroredChanged)

    def _get_src_w(self) -> int:
        return self._src_w

    def _set_src_w(self, v: int) -> None:
        self._set("_src_w", max(int(v), 1), self.sourceWidthChanged, mapping=True)

    sourceWidth = Property(int, _get_src_w, _set_src_w, notify=sourceWidthChanged)

    def _get_src_h(self) -> int:
        return self._src_h

    def _set_src_h(self, v: int) -> None:
        self._set("_src_h", max(int(v), 1), self.sourceHeightChanged, mapping=True)

    sourceHeight = Property(int, _get_src_h, _set_src_h, notify=sourceHeightChanged)

    def _get_context(self) -> float:
        return self._context

    def _set_context(self, v: float) -> None:
        self._set("_context", min(max(float(v), 0.0), 1.0), self.contextOpacityChanged)

    #: Ghost: alpha of the inactive goal segments (thin, under the active limbs); 0 = the active limbs only.
    contextOpacity = Property(float, _get_context, _set_context, notify=contextOpacityChanged)

    def _get_head(self) -> str:
        return self._head

    def _set_head(self, v: str) -> None:
        v = str(v)
        if v not in _HEADS:
            _log.warning("SkeletonItem: unknown headStyle %r (expected one of %s)", v, ", ".join(_HEADS))
            return
        self._set("_head", v, self.headStyleChanged)

    #: "circle" (default): the head as a circle outline; "line": the ear line and the face stroke.
    headStyle = Property(str, _get_head, _set_head, notify=headStyleChanged)

    def _get_stroke(self) -> float:
        return self._stroke

    def _set_stroke(self, v: float) -> None:
        self._set("_stroke", max(float(v), 0.1), self.strokeWidthChanged)

    strokeWidth = Property(float, _get_stroke, _set_stroke, notify=strokeWidthChanged)

    def _get_style(self) -> str:
        return self._style

    def _set_style(self, v: str) -> None:
        v = str(v)
        if v not in _STYLES:
            _log.warning("SkeletonItem: unknown style %r (expected one of %s)", v, ", ".join(_STYLES))
            return
        self._set("_style", v, self.styleChanged)

    style = Property(str, _get_style, _set_style, notify=styleChanged)

    def _get_base(self) -> QColor:
        return rgba_qcolor(self._base or _DEFAULT_BASE[self._style])

    def _set_base(self, c: QColor) -> None:
        self._set("_base", qcolor_rgba(QColor(c)), self.baseColorChanged)

    baseColor = Property(QColor, _get_base, _set_base, notify=baseColorChanged)

    def _get_good(self) -> QColor:
        return rgba_qcolor(self._good)

    def _set_good(self, c: QColor) -> None:
        self._set("_good", qcolor_rgba(QColor(c)), self.goodColorChanged)

    goodColor = Property(QColor, _get_good, _set_good, notify=goodColorChanged)

    def _get_warn(self) -> QColor:
        return rgba_qcolor(self._warn)

    def _set_warn(self, c: QColor) -> None:
        self._set("_warn", qcolor_rgba(QColor(c)), self.warnColorChanged)

    warnColor = Property(QColor, _get_warn, _set_warn, notify=warnColorChanged)

    def _get_opacity_scale(self) -> float:
        return self._opacity_scale

    def _set_opacity_scale(self, v: float) -> None:
        self._set("_opacity_scale", min(max(float(v), 0.0), 1.0), self.opacityScaleChanged)

    opacityScale = Property(float, _get_opacity_scale, _set_opacity_scale, notify=opacityScaleChanged)

    def _get_has_pose(self) -> bool:
        return self._xy is not None

    hasPose = Property(bool, _get_has_pose, notify=hasPoseChanged)


__all__ = ["VertexBufferItem", "SkeletonItem", "qcolor_rgba", "rgba_qcolor"]
