"""The engine's view of the exercise library: authored files compiled against the current camera.

Compilation depends on the calibrated camera (visibility, recommended facing), so compiled exercises are cached per
camera and rebuilt lazily after a calibration change. The posekit package does the actual work; if it is unavailable
(or a file is broken) the engine keeps running with whatever compiled successfully and reports the problems.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
from dataclasses import dataclass, field

from ..core.camera import CameraModel
from ..core.types import CompiledExercise

log = logging.getLogger(__name__)


@dataclass(slots=True)
class LibraryEntry:
    id: str
    path: pathlib.Path
    source: dict
    builtin: bool
    error: str = ""


@dataclass(slots=True)
class Library:
    """Discovers ``*.exercise.json`` files and compiles them on demand for a camera."""

    dirs: list[pathlib.Path]
    entries: dict[str, LibraryEntry] = field(default_factory=dict)
    courses: dict = field(default_factory=dict)
    _compiled: dict[tuple[str, str], CompiledExercise] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def reload(self) -> list[str]:
        """Rescan the library directories. Later directories override earlier ones (user over built-in)."""
        self.entries.clear()
        self._compiled.clear()
        self.problems = []
        for i, d in enumerate(self.dirs):
            if not d.exists():
                continue
            for path in sorted(d.glob("*.exercise.json")):
                try:
                    src = json.loads(path.read_text(encoding="utf-8"))
                    ex_id = str(src.get("id") or path.name.split(".")[0])
                    self.entries[ex_id] = LibraryEntry(ex_id, path, src, builtin=(i == 0))
                except Exception as exc:  # noqa: BLE001 - a broken file must not stop the kiosk
                    self.problems.append(f"{path.name}: {exc}")
            courses = d / "courses.json"
            if courses.exists():
                try:
                    self.courses = json.loads(courses.read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    self.problems.append(f"{courses.name}: {exc}")
        return sorted(self.entries)

    @staticmethod
    def camera_key(camera: CameraModel) -> str:
        return hashlib.sha1(json.dumps(camera.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def compiled(self, ex_id: str, camera: CameraModel) -> CompiledExercise | None:
        key = (ex_id, self.camera_key(camera))
        if key in self._compiled:
            return self._compiled[key]
        entry = self.entries.get(ex_id)
        if entry is None:
            return None
        try:
            from ..posekit import compiler, io  # imported lazily: the library is optional for the engine

            exercise = io.exercise_from_dict(entry.source) if hasattr(io, "exercise_from_dict") else io.load_exercise(entry.path)
            result = compiler.compile_exercise(exercise, camera)
        except Exception as exc:  # noqa: BLE001
            entry.error = str(exc).splitlines()[0][:300]
            log.warning("cannot compile %s: %s", ex_id, entry.error)
            return None
        self._compiled[key] = result
        return result

    def describe(self) -> list[dict]:
        out = []
        for ex_id, e in sorted(self.entries.items()):
            s = e.source
            out.append({"id": ex_id, "name": s.get("name", {}), "category": s.get("category", ""),
                        "difficulty": s.get("difficulty", 1), "facing": s.get("facing", "auto"),
                        "builtin": e.builtin, "error": e.error})
        return out


def default_library(project_root: pathlib.Path, user_dir: pathlib.Path | None) -> Library:
    dirs = [project_root / "library"]
    if user_dir is not None:
        dirs.append(user_dir)
    lib = Library(dirs)
    lib.reload()
    return lib


__all__ = ["Library", "LibraryEntry", "default_library"]
