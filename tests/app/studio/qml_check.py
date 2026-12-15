"""Compile every QML file of the Pose Studio inside the real application's engine and list the errors per file.

Development tool and helper of ``test_studio_screen.py``: the application is built exactly as ``python -m posekiosk.app
--sim studio --mode studio`` (offscreen platform, software scene graph, window never shown), then each file under
``posekiosk/app/studio/qml`` and the ``StudioScreen.qml`` wrapper is compiled on its own with ``QQmlComponent`` - so one
broken file does not hide the errors of the others, as it does when the screen is loaded as a whole.

    python tests/app/studio/qml_check.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
STUDIO_QML = ROOT / "posekiosk" / "app" / "studio" / "qml"
SCREEN = ROOT / "posekiosk" / "app" / "qml" / "screens" / "StudioScreen.qml"


def check() -> dict[str, list[str]]:
    """``{file name: [errors]}`` for every studio QML file (empty lists when it compiles)."""
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlComponent

    from posekiosk.app.application import AppContext, Options

    ctx = AppContext(Options(sim="studio", preview="1337x3840", mute=True, configure_logging=False, show=False,
                             rotate="0", mode="studio", data_dir=tempfile.mkdtemp(prefix="studio_qml_"))).build()
    out: dict[str, list[str]] = {}
    try:
        for path in sorted(STUDIO_QML.glob("*.qml")) + [SCREEN]:
            comp = QQmlComponent(ctx.engine, QUrl.fromLocalFile(str(path)))
            out[path.name] = [e.toString() for e in comp.errors()]
    finally:
        ctx.shutdown()
        ctx.release()
    return out


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    os.environ.setdefault("QML_DISABLE_DISK_CACHE", "1")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    result = check()
    bad = {k: v for k, v in result.items() if v}
    print("QMLCHECK " + json.dumps({"files": len(result), "errors": bad}, ensure_ascii=False))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
