"""Guard the run-time dependency allow-list (docs/ARCHITECTURE.md section 13.3 and 13.4).

The kiosk runs offline under Smart App Control, which lets unsigned native binaries load only on a cloud verdict that
expires after about a day. Product code may therefore depend at run time only on signed components plus NumPy, and on
LGPL Qt modules only. These tests fail as soon as product code reaches for anything else.
"""
from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "posekiosk"

#: Third-party packages that must never be imported by product code at run time.
FORBIDDEN_MODULES = {
    "cv2", "scipy", "psutil", "PIL", "numba", "llvmlite", "mediapipe", "onnxruntime", "onnx", "nncf",
    "torch", "tensorflow", "matplotlib", "pandas", "sklearn", "skimage", "huggingface_hub", "requests",
}
#: Qt modules that are GPLv3-or-commercial in Qt 6.12 (the product is proprietary: LGPL modules only).
FORBIDDEN_QT = {
    "QtQuick3D", "QtQuick3DPhysics", "QtGraphs", "QtGraphsWidgets", "QtCharts", "QtDataVisualization", "QtHttpServer",
    "QtNetworkAuth", "QtVirtualKeyboard", "QtLottie", "QtCanvasPainter", "Qt3DCore", "Qt3DRender",
}
FORBIDDEN_QML = re.compile(
    r"^\s*import\s+(QtQuick3D|QtGraphs|QtCharts|QtDataVisualization|QtQuick\.VirtualKeyboard|QtQuick\.Timeline"
    r"|Qt\.labs\.lottieqt|QtLottie|QtCanvasPainter|Qt3D)\b",
    re.MULTILINE,
)
#: Development-only tooling may use anything; it is never imported by the running kiosk.
DEV_ONLY_DIRS = ("devtools",)


def _product_files() -> list[pathlib.Path]:
    files = []
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).parts
        if rel and rel[0] in DEV_ONLY_DIRS:
            continue
        files.append(path)
    return files


def _imports(path: pathlib.Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.lineno, node.module))
            if node.module == "PySide6":
                found += [(node.lineno, f"PySide6.{alias.name}") for alias in node.names]
    return found


def test_no_forbidden_third_party_imports_anywhere_in_product_code():
    offenders = []
    for path in _product_files():
        for lineno, module in _imports(path):
            top = module.split(".")[0]
            if top in FORBIDDEN_MODULES:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno} imports {module}")
    assert not offenders, "run-time allow-list violated:\n  " + "\n  ".join(offenders)


def test_no_gpl_only_qt_modules_in_python_or_qml():
    offenders = []
    for path in _product_files():
        for lineno, module in _imports(path):
            parts = module.split(".")
            if parts[0] == "PySide6" and len(parts) > 1 and parts[1] in FORBIDDEN_QT:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno} imports {module}")
    for path in PACKAGE.rglob("*.qml"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in FORBIDDEN_QML.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line} {match.group(0).strip()}")
    assert not offenders, "GPL-only Qt modules used:\n  " + "\n  ".join(offenders)


_PROBE = r"""
import importlib, importlib.abc, pkgutil, sys
FORBIDDEN = set(sys.argv[1].split(","))
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in FORBIDDEN:
            raise ImportError("blocked by the run-time allow-list: " + name)
        return None
sys.meta_path.insert(0, Block())
import posekiosk
bad = []
skip = tuple(s for s in sys.argv[2].split(",") if s)
for mod in pkgutil.walk_packages(posekiosk.__path__, "posekiosk."):
    if any(mod.name == s or mod.name.startswith(s + ".") for s in skip) or mod.name.endswith(".__main__"):
        continue
    try:
        importlib.import_module(mod.name)
    except ImportError as exc:
        if "blocked by the run-time allow-list" in str(exc):
            bad.append(mod.name + " -> " + str(exc))
    except Exception:
        pass  # unrelated start-up conditions are covered by each package's own tests
print("\n".join(bad))
"""


def test_every_product_module_imports_with_forbidden_packages_blocked():
    """Simulate the offline kiosk: the forbidden packages cannot be loaded at all, yet everything must still import."""
    skip = ",".join(f"posekiosk.{d}" for d in DEV_ONLY_DIRS)
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, ",".join(sorted(FORBIDDEN_MODULES)), skip],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    blocked = [line for line in done.stdout.splitlines() if line.strip()]
    assert not blocked, "modules that cannot start without forbidden packages:\n  " + "\n  ".join(blocked)
