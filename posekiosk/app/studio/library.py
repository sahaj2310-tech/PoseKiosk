"""The exercise library as the Pose Studio sees it (pure Python; file I/O through :mod:`posekiosk.posekit.io`).

Built-in exercises ship in ``<project>/library``; what an administrator saves goes to the user library
(``posekiosk.core.paths``: ``<data root>/library``) with version history (the previous five saves are kept). A user file
with the id of a built-in exercise replaces it - that is how a built-in exercise is edited without touching the
shipped file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...posekit import io as pio
from ...posekit.schema import Exercise, ExerciseValidationError, ValidationIssue, is_valid_id, resolve_poses
from .document import Origin, StudioDocument, slugify, unique_name


@dataclass(slots=True)
class Entry:
    """One exercise offered in the studio's "open" list."""

    id: str
    name: dict[str, str]
    category: str
    builtin: bool  #: only the shipped file exists
    custom: bool  #: a user file exists (new, or replacing a built-in)
    ok: bool
    path: str
    keyframes: int = 0
    versions: int = 0
    problem: str = ""
    thumb: list[float] | None = None  #: the most expressive key pose, 96 quaternion numbers (w, x, y, z per joint)
    sides: str = "none"
    seconds: float = 0.0  #: one pass through the timeline

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": dict(self.name), "category": self.category, "builtin": self.builtin,
                "custom": self.custom, "ok": self.ok, "path": self.path, "keyframes": self.keyframes,
                "versions": self.versions, "problem": self.problem, "thumb": list(self.thumb or []),
                "sides": self.sides, "seconds": self.seconds}


def thumbnail_pose(ex: Exercise) -> list[float] | None:
    """The key pose that shows an exercise best: the one farthest from standing (sum of joint rotation angles)."""
    try:
        poses = resolve_poses(ex)
    except Exception:  # noqa: BLE001 - a thumbnail is never worth an error
        return None
    best: tuple[float, list[float]] | None = None
    for pose in poses.values():
        q = np.asarray(pose.quat, dtype=np.float64)
        dev = float(np.sum(2.0 * np.arccos(np.clip(np.abs(q[:, 0]), 0.0, 1.0))))
        if best is None or dev > best[0]:
            best = (dev, [round(float(v), 5) for v in q.reshape(-1)])
    return best[1] if best is not None else None


def list_entries(builtin_dir: str | os.PathLike[str] | None = None,
                 user_dir: str | os.PathLike[str] | None = None) -> list[Entry]:
    """Every exercise of both libraries (user files replace built-ins), custom ones first, then by id."""
    out: list[Entry] = []
    udir = Path(user_dir) if user_dir is not None else pio.user_library_dir()
    for item in pio.discover_library(builtin_dir, udir):
        ex = item.exercise
        problem = ""
        if not item.ok and item.errors:
            problem = item.errors[0].ko
        versions = 0
        if not item.builtin and pio.history_dir(udir, item.id).is_dir():
            versions = len(pio.list_versions(item.id, udir))
        seconds = 0.0
        if ex is not None:
            seconds = float(sum(e.seconds for e in ex.timeline))
        out.append(Entry(
            id=item.id, name=dict(ex.name) if ex else {"ko": item.id, "en": item.id},
            category=ex.category if ex else "full", builtin=item.builtin, custom=not item.builtin, ok=item.ok,
            path=str(item.path), keyframes=len(ex.keyframes) if ex else 0, versions=versions, problem=problem,
            thumb=thumbnail_pose(ex) if ex is not None else None, sides=ex.sides if ex else "none", seconds=seconds,
        ))
    out.sort(key=lambda e: (not e.custom, e.id))
    return out


def find(exercise_id: str, builtin_dir: str | os.PathLike[str] | None = None,
         user_dir: str | os.PathLike[str] | None = None) -> tuple[Exercise, Origin]:
    """Load exercise ``exercise_id`` (the user file if there is one). Raises ``KeyError`` / ``ExerciseValidationError``."""
    udir = Path(user_dir) if user_dir is not None else pio.user_library_dir()
    bdir = Path(builtin_dir) if builtin_dir is not None else pio.builtin_library_dir()
    if is_valid_id(exercise_id):
        # Fast path: the file named after the id (one read instead of parsing the whole library).
        for directory, builtin in ((udir, False), (bdir, True)):
            path = pio.exercise_path(directory, exercise_id)
            if path.is_file():
                ex = pio.load_exercise(path)
                if ex.id == exercise_id:
                    return ex, Origin(exercise_id=ex.id, path=str(path), builtin=builtin, saved=not builtin)
    for item in pio.discover_library(bdir, udir):
        if item.id != exercise_id:
            continue
        if item.exercise is None:
            raise ExerciseValidationError(item.issues, item.path.name)
        return item.exercise, Origin(exercise_id=item.id, path=str(item.path), builtin=item.builtin,
                                     saved=not item.builtin)
    raise KeyError(exercise_id)


def open_document(exercise_id: str, builtin_dir: str | os.PathLike[str] | None = None,
                  user_dir: str | os.PathLike[str] | None = None) -> StudioDocument:
    ex, origin = find(exercise_id, builtin_dir, user_dir)
    doc = StudioDocument.from_exercise(ex, origin)
    if origin.saved:
        doc.history.mark_clean()
    return doc


def taken_ids(builtin_dir: str | os.PathLike[str] | None = None,
              user_dir: str | os.PathLike[str] | None = None) -> set[str]:
    return {item.id for item in pio.discover_library(builtin_dir, user_dir)}


def duplicate_document(doc: StudioDocument, taken: set[str]) -> StudioDocument:
    """A copy of ``doc`` as a new, unsaved exercise with a free id."""
    base = doc.state.meta.id or "custom"
    new_id = unique_name(f"{base}_copy"[:60], taken)
    return doc.duplicate_as(new_id, {"ko": " (복사본)", "en": " (copy)"})


def suggest_id(doc: StudioDocument, taken: set[str]) -> str:
    """An id for a never-saved document from its English (or Korean) name; keeps the current id otherwise."""
    m = doc.state.meta
    if doc.origin.saved or doc.origin.builtin:
        return m.id
    name = (m.name.get("en") or "").strip()
    base = slugify(name) if name else m.id
    if base == m.id:
        return m.id
    return unique_name(base, taken - {m.id})


@dataclass(slots=True)
class SaveResult:
    ok: bool
    path: str = ""
    exercise_id: str = ""
    versions: int = 0
    issues: list[ValidationIssue] | None = None
    error: str = ""


def taken_ids_fast(builtin_dir: str | os.PathLike[str] | None = None,
                   user_dir: str | os.PathLike[str] | None = None) -> set[str]:
    """Ids in use, from the file names alone (no parsing: cheap enough for the GUI thread)."""
    out: set[str] = set()
    for directory in (Path(builtin_dir) if builtin_dir is not None else pio.builtin_library_dir(),
                      Path(user_dir) if user_dir is not None else pio.user_library_dir()):
        if directory.is_dir():
            out.update(p.name[: -len(pio.EXERCISE_SUFFIX)] for p in directory.glob(f"*{pio.EXERCISE_SUFFIX}"))
    return out


def save_document(doc: StudioDocument, user_dir: str | os.PathLike[str] | None = None) -> SaveResult:
    """Validate and write ``doc`` to the user library (previous version kept in the history)."""
    try:
        ex = doc.to_exercise()
    except Exception as exc:  # noqa: BLE001 - reported to the author
        return SaveResult(False, error=str(exc))
    return save_exercise_file(ex, user_dir)


def save_exercise_file(ex: Exercise, user_dir: str | os.PathLike[str] | None = None) -> SaveResult:
    """Validate and write an exercise to the user library (safe to call from a worker thread)."""
    directory = Path(user_dir) if user_dir is not None else pio.user_library_dir()
    try:
        path = pio.save_exercise(ex, directory=directory)
    except ExerciseValidationError as exc:
        return SaveResult(False, issues=exc.errors or exc.issues, error=str(exc).splitlines()[0])
    except OSError as exc:
        return SaveResult(False, error=f"{type(exc).__name__}: {exc}")
    versions = len(pio.list_versions(ex.id, directory))
    return SaveResult(True, str(path), ex.id, versions)


# ------------------------------------------------------------------------------------------------- version history
def list_versions(exercise_id: str, user_dir: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """The kept older versions of an exercise of the user library, newest first (safe on a worker thread):
    ``{version, saved (local "YYYY-MM-DD HH:MM", with seconds when two share the minute), savedIso, name, keyframes,
    seconds, sides, thumb, ok, problem}``. ``saved`` is when the version stopped being the current one."""
    directory = Path(user_dir) if user_dir is not None else pio.user_library_dir()
    if not is_valid_id(str(exercise_id)):
        return []
    found = pio.list_versions(str(exercise_id), directory)
    minutes = [v.saved_utc.astimezone().strftime("%Y-%m-%d %H:%M") for v in found]
    out: list[dict[str, Any]] = []
    for v, minute in zip(found, minutes):
        local = v.saved_utc.astimezone()
        label = local.strftime("%Y-%m-%d %H:%M:%S") if minutes.count(minute) > 1 else minute
        row: dict[str, Any] = {"version": v.version, "saved": label,
                               "savedIso": local.isoformat(timespec="seconds"), "name": {}, "keyframes": 0,
                               "seconds": 0.0, "sides": "none", "thumb": [], "ok": True, "problem": ""}
        try:
            ex = pio.load_exercise(v.path)
            row.update(name=dict(ex.name), keyframes=len(ex.keyframes), sides=ex.sides,
                       seconds=float(sum(e.seconds for e in ex.timeline)), thumb=list(thumbnail_pose(ex) or []))
        except ExerciseValidationError as exc:
            row.update(ok=False, problem=(exc.errors[0].ko if exc.errors else str(exc).splitlines()[0]))
        except OSError as exc:
            row.update(ok=False, problem=f"{type(exc).__name__}: {exc}")
        out.append(row)
    return out


def count_versions(exercise_id: str, user_dir: str | os.PathLike[str] | None = None) -> int:
    """How many older versions of an exercise of the user library are kept (a directory listing; worker thread)."""
    if not is_valid_id(str(exercise_id)):
        return 0
    try:
        return len(pio.list_versions(str(exercise_id), Path(user_dir) if user_dir is not None else
                                     pio.user_library_dir()))
    except OSError:
        return 0


def restore_version(exercise_id: str, version: str, user_dir: str | os.PathLike[str] | None = None) -> SaveResult:
    """Make a kept older version current again (safe on a worker thread). The restore is a new save: the version
    that was current goes to the history like any save, so nothing is lost and a restore can itself be undone."""
    directory = Path(user_dir) if user_dir is not None else pio.user_library_dir()
    try:
        path = pio.restore_version(str(exercise_id), str(version), directory)
    except ExerciseValidationError as exc:
        return SaveResult(False, issues=exc.errors or exc.issues, error=str(exc).splitlines()[0])
    except (OSError, ValueError) as exc:
        return SaveResult(False, error=f"{type(exc).__name__}: {exc}")
    return SaveResult(True, str(path), str(exercise_id), len(pio.list_versions(str(exercise_id), directory)))


__all__ = ["Entry", "list_entries", "thumbnail_pose", "find", "open_document", "taken_ids", "taken_ids_fast",
           "duplicate_document", "suggest_id", "SaveResult", "save_document", "save_exercise_file", "list_versions",
           "count_versions", "restore_version"]
