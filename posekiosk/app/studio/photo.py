"""Import a pose from a photo (Pose Studio, UI_DESIGN 8: "From the camera ... Also import from a photo").

* **Which photos.** Only images in the administrator's Pictures and Downloads folders (and their subfolders one level
  down) are offered: the studio is reached only through the admin PIN, and its picker never browses the rest of the
  disk. :func:`allowed` checks every path against those folders again before a file is read.
* **Decoding.** Qt's ``QImage`` (no extra library), converted to RGB and scaled so that the longest side is at most
  ``posekiosk.core.protocol.MAX_IMAGE_SIDE`` (1920) - the size the engine's ``pose_from_image`` accepts.
* **Privacy.** The photo is held in memory only to send it to the engine, which finds the person and fits the
  mannequin to them; neither the app nor the engine writes it anywhere. The studio says so on screen.

Pure Python plus ``PySide6.QtGui.QImage`` (reentrant: safe on the studio's worker threads).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)

IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff")
#: Larger files are not offered (a photo of a person is a few megabytes; this keeps a stray huge file from being read).
MAX_FILE_BYTES = 60 * 1024 * 1024
#: At most this many photos per folder are listed (newest first).
MAX_LISTED = 300
try:
    from ...core.protocol import MAX_IMAGE_SIDE
except Exception:  # pragma: no cover - the protocol module is part of the product
    MAX_IMAGE_SIDE = 1920

#: Folder keys in the order the picker shows them.
FOLDERS: tuple[str, ...] = ("pictures", "downloads")


def photo_roots() -> dict[str, Path]:
    """The folders the picker may show: the user's Pictures and Downloads (those that exist).

    ``POSEKIOSK_PHOTO_DIRS`` (paths separated by ``;``) replaces them - for tests and for kiosks that keep the photos
    elsewhere; the folders are named ``folder1``, ``folder2``, ..."""
    override = os.environ.get("POSEKIOSK_PHOTO_DIRS", "").strip()
    if override:
        out = {f"folder{i + 1}": Path(p) for i, p in enumerate(s for s in override.split(";") if s.strip())}
        return {k: v for k, v in out.items() if v.is_dir()}
    roots: dict[str, Path] = {}
    try:
        from PySide6.QtCore import QStandardPaths

        for key, location in (("pictures", QStandardPaths.StandardLocation.PicturesLocation),
                              ("downloads", QStandardPaths.StandardLocation.DownloadLocation)):
            text = QStandardPaths.writableLocation(location)
            if text and Path(text).is_dir():
                roots[key] = Path(text)
    except Exception:  # noqa: BLE001 - no Qt: the usual Windows folders
        home = Path.home()
        for key, name in (("pictures", "Pictures"), ("downloads", "Downloads")):
            if (home / name).is_dir():
                roots[key] = home / name
    return roots


def allowed(path: str | os.PathLike[str], roots: dict[str, Path] | None = None) -> bool:
    """True when ``path`` is an image file inside one of the picker's folders (links resolved first)."""
    try:
        p = Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    for root in (roots if roots is not None else photo_roots()).values():
        try:
            p.relative_to(root.resolve())
            return True
        except (ValueError, OSError):
            continue
    return False


def list_photos(root: Path, limit: int = MAX_LISTED) -> list[dict[str, Any]]:
    """Images in ``root`` and its subfolders one level down, newest first: ``{name, path, folder, bytes, modified}``."""
    found: list[tuple[float, Path, int]] = []

    def scan(directory: Path, depth: int) -> None:
        try:
            entries = list(os.scandir(directory))
        except OSError:
            return
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth > 0 and not entry.name.startswith("."):
                        scan(Path(entry.path), depth - 1)
                elif entry.name.lower().endswith(IMAGE_SUFFIXES):
                    st = entry.stat()
                    if 0 < st.st_size <= MAX_FILE_BYTES:
                        found.append((st.st_mtime, Path(entry.path), int(st.st_size)))
            except OSError:
                continue

    scan(Path(root), 1)
    found.sort(key=lambda item: -item[0])
    out = []
    for mtime, path, size in found[:max(0, int(limit))]:
        rel = path.parent.relative_to(root) if path.parent != Path(root) else Path("")
        out.append({"name": path.name, "path": str(path), "folder": str(rel) if str(rel) != "." else "",
                    "bytes": size, "modified": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                    "url": path.resolve().as_uri()})
    return out


def read_image(path: str | os.PathLike[str], max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Decode an image file to RGB ``uint8[H, W, 3]`` with its longest side at most ``max_side`` (Qt, any thread).
    Raises ``ValueError`` when the file is not a readable image."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QImageReader

    reader = QImageReader(str(path))
    reader.setAutoTransform(True)  # honour the camera's EXIF orientation (a portrait photo stays upright)
    image = reader.read()
    if image.isNull():
        raise ValueError(f"not a readable image: {reader.errorString()}")
    if max(image.width(), image.height()) > max_side:
        image = image.scaled(max_side, max_side, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h, stride = image.width(), image.height(), image.bytesPerLine()
    if w < 16 or h < 16:
        raise ValueError("the image is too small")
    raw = np.frombuffer(image.constBits(), dtype=np.uint8, count=stride * h).reshape(h, stride)
    # Always a copy: without row padding the slice is a view of the QImage's memory, which goes when it does.
    return raw[:, : w * 3].reshape(h, w, 3).copy()


def quality_key(quality: Any, residual: Any = None) -> str:
    """``good`` / ``ok`` / ``poor`` from the engine's ``quality`` (0..1), else from the fit ``residual``."""
    try:
        q = float(quality)
        return "good" if q >= 0.75 else "ok" if q >= 0.5 else "poor"
    except (TypeError, ValueError):
        pass
    try:
        r = float(residual)
    except (TypeError, ValueError):
        return "ok"
    return "good" if r < 0.035 else "ok" if r < 0.07 else "poor"


__all__ = ["IMAGE_SUFFIXES", "MAX_FILE_BYTES", "MAX_LISTED", "MAX_IMAGE_SIDE", "FOLDERS", "photo_roots", "allowed",
           "list_photos", "read_image", "quality_key"]
