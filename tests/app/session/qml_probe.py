"""Read the live QML scene from Python without Python wrappers of its items.

Walking ``window.contentItem().childItems()`` from Python breaks in this application: PySide6 6.12 keeps the Python
wrappers of destroyed QML items, a new item allocated at a recycled address is then handed out as that stale wrapper
("Internal C++ object already deleted"), and whole subtrees silently go missing. The probe walks the scene in QML's
own JavaScript instead (a small QtObject with a function, created once in the application's engine) and returns plain
data: for every item whose ``objectName`` is asked for, its scene rectangle, visibility and opacity (its own and the
effective one), a few named properties, and the texts under it with their rendered pixel size.

Used by the visitor screen tests and by tour_shots.py / engine_walk.py (imported by file path: this module does not
import the ``tests.app`` package, so it does not switch Qt to the offscreen platform).
"""
from __future__ import annotations

from typing import Any

_QML = b"""
import QtQuick
QtObject {
    function _texts(item, out) {
        if (!item || !item.visible)
            return
        if (typeof item.text === "string" && item.font !== undefined && item.text.trim().length > 0
                && item.contentWidth !== undefined) {
            const px = item.fontInfo !== undefined ? item.fontInfo.pixelSize : item.font.pixelSize
            out.push({ "text": item.text, "px": px, "set": item.font.pixelSize, "name": item.objectName,
                       "role": item.role !== undefined ? item.role : "" })
        }
        const kids = item.children
        for (let i = 0; i < kids.length; i++)
            _texts(kids[i], out)
    }
    function _effective(item) {
        let o = 1, it = item
        while (it) {
            if (!it.visible)
                return 0
            o *= it.opacity
            it = it.parent
        }
        return o
    }
    function _walk(item, names, props, out) {
        if (!item)
            return
        if (names.indexOf(item.objectName) >= 0) {
            const p = item.mapToItem(null, 0, 0)
            const q = item.mapToItem(null, item.width, item.height)
            const rec = { "name": item.objectName, "x": Math.min(p.x, q.x), "y": Math.min(p.y, q.y),
                          "w": Math.abs(q.x - p.x), "h": Math.abs(q.y - p.y), "visible": item.visible,
                          "opacity": item.opacity, "effective": _effective(item), "texts": [] }
            for (let j = 0; j < props.length; j++)
                if (item[props[j]] !== undefined)
                    rec[props[j]] = item[props[j]]
            _texts(item, rec.texts)
            out.push(rec)
        }
        const kids = item.children
        for (let i = 0; i < kids.length; i++)
            _walk(kids[i], names, props, out)
    }
    function probe(win, names, props) {
        const out = []
        _walk(win.contentItem, names, props, out)
        return out
    }
    function _find(item, name) {
        if (!item)
            return null
        if (item.objectName === name)
            return item
        const kids = item.children
        for (let i = 0; i < kids.length; i++) {
            const f = _find(kids[i], name)
            if (f)
                return f
        }
        return null
    }
    function _r(r) { return [r.x, r.y, r.width, r.height] }
    /** The mirror stage's view of the players (MirrorMap functions) and the Pose Wall's views. */
    function scene(win) {
        const st = _find(win.contentItem, "mirrorStage")
        const out = { "players": [], "walls": [] }
        if (st) {
            for (let s = 0; s < 2; s++)
                out.players.push({ "slot": s, "body": _r(st.bodyRectOf(s)), "head": _r(st.headRectOf(s)),
                                   "ghost": _r(st.ghostRectOf(s)) })
        }
        const walls = []
        _collect(win.contentItem, "wallView", walls)
        for (let i = 0; i < walls.length; i++) {
            const w = walls[i]
            if (!w.visible)
                continue
            const tl = w.mapToItem(null, 0, 0), br = w.mapToItem(null, w.width, w.height)
            out.walls.push({ "cellSlot": w.cellSlot, "focus": [w.focusPt.x, w.focusPt.y], "s": w.s,
                             "map": _r(w.mapRect), "w": w.width, "h": w.height,
                             "mirrored": w.view ? w.view.mirrored : true,
                             "scene": [tl.x, tl.y, br.x - tl.x, br.y - tl.y] })
        }
        return out
    }
    /** Mark the paths of every QtQuick.Shapes Shape dirty: a grab of a never-shown window builds a fresh scene graph,
        the Shape gets a new, empty node, and its renderer fills a node only for paths marked dirty since the last
        sync - so a Shape that did not change since the previous grab drew nothing (the top bar's and the plinth's
        icons). Nudging each ShapePath's `scale` and putting it back re-processes the path (DirtyPath); toggling the
        Shape's `asynchronous` alone re-syncs nothing. Returns how many Shapes. */
    function refreshShapes(win) {
        let n = 0
        const stack = [win.contentItem]
        while (stack.length > 0) {
            const it = stack.pop()
            if (!it)
                continue
            if (it.asynchronous !== undefined && it.preferredRendererType !== undefined && it.data !== undefined) {
                let touched = false
                for (let d = 0; d < it.data.length; d++) {
                    const sp = it.data[d]
                    if (sp && sp.strokeColor !== undefined && sp.pathElements !== undefined && sp.scale !== undefined) {
                        const s = sp.scale
                        sp.scale = Qt.size(s.width * 1.001 + 0.001, s.height)
                        sp.scale = s
                        touched = true
                    }
                }
                if (!touched) {
                    it.asynchronous = true
                    it.asynchronous = false
                }
                n++
            }
            const kids = it.children
            for (let i = 0; i < kids.length; i++)
                stack.push(kids[i])
        }
        return n
    }
    /** The items named `name` themselves (for Python items, whose wrappers are the live objects). */
    function find(win, name) {
        const out = []
        _collect(win.contentItem, name, out)
        return out
    }
    function _collect(item, name, out) {
        if (!item)
            return
        if (item.objectName === name)
            out.push(item)
        const kids = item.children
        for (let i = 0; i < kids.length; i++)
            _collect(kids[i], name, out)
    }
}
"""

_PROBES: dict[int, Any] = {}


def _probe_object(ctx: Any) -> Any:
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlComponent

    engine = ctx.engine
    obj = _PROBES.get(id(engine))
    if obj is None:
        comp = QQmlComponent(engine)
        comp.setData(_QML, QUrl("probe.qml"))
        obj = comp.create()
        if obj is None:
            raise RuntimeError("probe: " + "; ".join(e.toString() for e in comp.errors()))
        _PROBES[id(engine)] = obj
        _PROBES[-id(engine)] = comp  # keep the component alive as well
    return obj


def _call(ctx: Any, fn: str, *args: Any) -> Any:
    from PySide6.QtCore import Q_ARG, Q_RETURN_ARG, QMetaObject, Qt

    out = QMetaObject.invokeMethod(_probe_object(ctx), fn, Qt.ConnectionType.DirectConnection,
                                   Q_RETURN_ARG("QVariant"), *[Q_ARG("QVariant", a) for a in args])
    return out.toVariant() if hasattr(out, "toVariant") else out


def probe(ctx: Any, names: list[str] | tuple[str, ...], props: list[str] | tuple[str, ...] = ()) -> list[dict]:
    """Records (see the module docstring) of the items named ``names`` in the application's window, in scene
    (canvas) coordinates; ``props``: extra item properties to copy when the item has them."""
    return [dict(r) for r in _call(ctx, "probe", ctx.window, list(names), list(props)) or []]


def find(ctx: Any, name: str) -> list[Any]:
    """The items named ``name`` as objects. Meant for the application's Python items (MannequinItem, SkeletonItem,
    PoseWallItem ...), whose Python objects are the live items; plain QML items may come back as stale wrappers."""
    return list(_call(ctx, "find", ctx.window, name) or [])


def refresh_shapes(ctx: Any) -> int:
    """Re-process every vector Shape before a grab of a never-shown window (see ``refreshShapes``)."""
    return int(_call(ctx, "refreshShapes", ctx.window) or 0)


def scene(ctx: Any) -> dict:
    """The mirror stage's boxes of both players (``players``: body, head, ghost rectangles, canvas units - MirrorMap)
    and every Pose Wall view (``walls``: cellSlot, focus, scale s, the latched image mapping, its size and its scene
    rectangle)."""
    out = _call(ctx, "scene", ctx.window)
    return dict(out) if out else {"players": [], "walls": []}
