"""Helpers for headless drivers of the administrator area and the Pose Studio (run in a child process by the tests:
QML type registration and the QGuiApplication are process-wide).

A driver is a Python file or ``-c`` string that imports this module, calls :func:`boot`, drives the application and
prints ``REPORT <json>``; :func:`run_driver` starts it with the offscreen platform and the software scene graph and
returns the report. Items are found and measured on the QML side (:meth:`App.js`): with PySide6 6.12 the Python
wrappers of QML-created items can go stale after a few page switches although the items are alive.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PIN = "2468"

#: JS: scene centre, size and a few properties of the first visible item with objectName `name` (or "{}")
FIND_JS = r"""(function (name) {
    function walk(it, op) {
        if (!it || !it.visible) return null
        op *= it.opacity
        if (op < 0.05) return null
        if (it.objectName === name) return it
        for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i], op); if (r) return r }
        return null
    }
    const it = walk(contentItem, 1)
    if (!it) return "{}"
    const p = it.mapToItem(null, it.width / 2, it.height / 2)
    const o = it.mapToItem(null, 0, 0)
    return JSON.stringify({ x: p.x, y: p.y, left: o.x, top: o.y, w: it.width, h: it.height,
                            text: it.text !== undefined ? String(it.text) : "" })
})(%s)"""


#: JS: every visible, enabled touch target (TapHandler / DragHandler / MouseArea / text input) as
#: {type, label, cy, x, y, w, h}, clipped to the enclosing clip rectangles (a target scrolled out of a page is skipped).
TARGETS_JS = r"""(function () {
    const out = []
    function tn(o) { const s = String(o); const i = s.indexOf("("); return i > 0 ? s.substring(0, i) : s }
    function rect(it) {
        const a = it.mapToItem(null, 0, 0), b = it.mapToItem(null, it.width, it.height)
        return { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y) }
    }
    function inter(r, c) {
        if (!c) return r
        const x1 = Math.max(r.x, c.x), y1 = Math.max(r.y, c.y)
        const x2 = Math.min(r.x + r.w, c.x + c.w), y2 = Math.min(r.y + r.h, c.y + c.h)
        return { x: x1, y: y1, w: Math.max(0, x2 - x1), h: Math.max(0, y2 - y1) }
    }
    function label(it) {
        const acc = []
        function texts(n, d) {
            if (!n || d > 6 || acc.length > 2) return
            if (tn(n).indexOf("QQuickText") === 0 && n.visible && n.text) acc.push(String(n.text))
            for (let i = 0; i < n.children.length; i++) texts(n.children[i], d + 1)
        }
        texts(it, 0)
        return acc.join(" | ").substring(0, 60)
    }
    function owner(it) {
        let n = it, k = 0
        while (n && k < 4) { const t = tn(n); if (t.indexOf("_QML") > 0) return t.replace(/_QML(TYPE)?_\d+/, ""); n = n.parent; k++ }
        return tn(it)
    }
    function walk(it, op, clip) {
        if (!it || !it.visible || !it.enabled) return
        op *= it.opacity
        if (op < 0.05) return
        const r = rect(it)
        const vis = inter(r, clip)
        let c = clip
        if (it.clip) c = inter(r, clip || r)
        const t = tn(it)
        let kind = ""
        if (t.indexOf("QQuickMouseArea") === 0) kind = "mouse"
        else if (t.indexOf("QQuickTextInput") === 0 || (t.indexOf("QQuickTextEdit") === 0 && !it.readOnly)) kind = "input"
        else {
            const res = it.resources || []
            for (let i = 0; i < res.length; i++) {
                const rt = tn(res[i])
                if ((rt.indexOf("QQuickTapHandler") === 0 || rt.indexOf("QQuickDragHandler") === 0) && res[i].enabled) { kind = "handler"; break }
            }
        }
        if (kind && vis.w > 1 && vis.h > 1)
            out.push({ type: owner(it), kind: kind, label: label(kind === "mouse" && it.parent ? it.parent : it),
                       cy: vis.y + vis.h / 2, x: vis.x, y: vis.y, w: vis.w, h: vis.h })
        for (let i = 0; i < it.children.length; i++) walk(it.children[i], op, c)
    }
    walk(contentItem, 1, null)
    return JSON.stringify(out)
})()"""


def run_driver(driver: str, tmp_path: Path, *args: str, timeout: int = 200) -> dict[str, Any]:
    """Run ``driver`` (code) in a child process: argv = [tmp_path, ROOT, *args]; returns its REPORT."""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1",
               QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"), PYTHONPATH=str(ROOT),
               PYTHONIOENCODING="utf-8", QT_ENABLE_HIGHDPI_SCALING="0", QSG_RENDER_LOOP="basic")
    done = subprocess.run([sys.executable, "-c", driver, str(tmp_path), str(ROOT), *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-4000:]}"
    return json.loads(lines[-1][len("REPORT "):])


class App:
    """A booted application with helpers (see :func:`boot`)."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self.kiosk = ctx.kiosk
        self.admin = getattr(ctx, "admin", None)

    @property
    def window(self) -> Any:
        return self.ctx.window  # never cache the wrapper (it can go stale)

    def spin(self, seconds: float, until: Any = None) -> bool:
        from PySide6.QtCore import QCoreApplication, QEventLoop

        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            if until is not None and until():
                return True
            time.sleep(0.005)
        return bool(until()) if until is not None else True

    def js(self, code: str) -> Any:
        from PySide6.QtQml import QQmlExpression

        e = QQmlExpression(self.ctx.engine.rootContext(), self.window, code)
        v = e.evaluate()
        if e.hasError():
            raise RuntimeError(e.error().toString())
        return v[0] if isinstance(v, tuple) else v

    def find(self, name: str) -> dict[str, Any]:
        return json.loads(self.js(FIND_JS % json.dumps(name)))

    def targets(self) -> list[dict[str, Any]]:
        return json.loads(self.js(TARGETS_JS))

    def unlock(self) -> bool:
        self.kiosk.go("admin")
        self.spin(1.0)
        for d in PIN:
            self.admin.pin.press(d)
        self.admin.pin.submit()
        return self.spin(10, lambda: self.admin.unlocked)

    def click(self, x: float, y: float) -> None:
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        QTest.mouseClick(self.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(int(x), int(y)))

    def key(self, key: Any) -> None:
        from PySide6.QtTest import QTest

        QTest.keyClick(self.window, key)

    def close(self) -> None:
        self.ctx.shutdown()
        self.ctx.release()


def boot(data_dir: str | Path, *, sim: str = "tour", size: str = "1337x3840", lang: str = "ko", mode: str | None = None,
         overrides: list[str] | None = None) -> App:
    """Start the application (PIN 2468, no forced change) on `size` and show its window."""
    import threading

    threading.Timer(170, lambda: os._exit(9)).start()  # watchdog: never hang a test run
    from posekiosk.core.security import hash_pin

    data = Path(data_dir)
    cfg = data / "config.json"
    if not cfg.exists():
        cfg.write_text(json.dumps({"app": {"admin_pin_hash": hash_pin(PIN, iterations=1000),
                                           "admin_pin_must_change": False}}), encoding="utf-8")
    from posekiosk.app.application import AppContext, Options

    kw: dict[str, Any] = dict(sim=sim, preview=size, mute=True, configure_logging=False, show=False, rotate="0",
                              data_dir=str(data), lang=lang, overrides=list(overrides or []))
    if mode:
        kw["mode"] = mode
    ctx = AppContext(Options(**kw)).build()
    ctx.window.show()
    ctx.window.requestActivate()
    return App(ctx)


def report(data: dict[str, Any]) -> None:
    """Print the REPORT line (with the Qt warnings seen) and leave the process at once."""
    from posekiosk.app.application import qt_messages

    data.setdefault("qt_warnings", list(qt_messages))
    print("REPORT " + json.dumps(data, ensure_ascii=False), flush=True)
    sys.stdout.flush()
    os._exit(0)
