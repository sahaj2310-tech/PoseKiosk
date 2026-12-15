"""Exercise files: canonical text, loading and saving, content hashes, library discovery and version history.

File format: ``<id>.exercise.json``, UTF-8, the ``posekiosk.exercise/1`` document of :mod:`posekiosk.posekit.schema`.

Canonical text (:func:`dumps_exercise`)
--------------------------------------
Files written here diff cleanly: keys in canonical order (``schema, id, name, category, ...``), two-space indentation,
one joint, one timeline step, one relation and one cue per line (small objects of plain values stay on one line),
numbers in canonical form (``25`` not ``25.0``, at most 8 decimals, never ``-0`` or an exponent), non-ASCII text
written as itself, a final newline. Loading and saving a file therefore changes nothing, and two files with the same
content are byte-identical.

Content hash (:func:`source_hash`)
----------------------------------
SHA-256 of the canonical text, first 16 hex digits. It identifies the exact authored content a compiled exercise or a
recorded result came from (``CompiledExercise.source_hash``); key order, whitespace and number spelling in the source
file do not change it.

Library (:func:`discover_library`)
----------------------------------
Built-in exercises live in ``<project>\\library\\``, admin-authored ones in the user library directory of
:mod:`posekiosk.core.paths` (``<data root>\\library\\``, by default ``<project>\\var\\library\\``). A user file with the same
id replaces the built-in one. Broken files are reported with their issues, never raised.

Version history (:func:`save_exercise`)
---------------------------------------
Saving over an existing file first copies the previous content to ``<dir>\\.history\\<id>\\<id>@<UTC stamp>.json``;
the newest :data:`HISTORY_KEEP` (5) previous versions are kept. Saving identical content is a no-op. Writes are atomic
(a power cut leaves the old or the new file, never a torn one) and serialised across processes.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import numbers
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import (
    Exercise,
    ExerciseValidationError,
    ValidationIssue,
    exercise_to_dict,
    format_number,
    is_valid_id,
    make_issue,
    parse_exercise,
    validate_exercise,
)

_log = logging.getLogger(__name__)

EXERCISE_SUFFIX = ".exercise.json"
HISTORY_DIR = ".history"
#: Previous versions kept per exercise.
HISTORY_KEEP = 5
#: Hex digits of the content hash.
HASH_LENGTH = 16
_INLINE_WIDTH = 100
_INDENT = "  "
_STAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"
_STAMP_RE = re.compile(r"^\d{8}T\d{12}Z$")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------------------------- canonical JSON text
def _is_scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, bool, numbers.Real))


def _is_empty(v: Any) -> bool:
    return isinstance(v, (Mapping, list, tuple)) and len(v) == 0


def _scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, numbers.Real):
        return format_number(v)
    return json.dumps(v, ensure_ascii=False)


def _key(k: Any) -> str:
    return json.dumps(str(k), ensure_ascii=False)


def _flat(v: Mapping[str, Any] | list[Any] | tuple[Any, ...]) -> bool:
    items = v.values() if isinstance(v, Mapping) else v
    for x in items:
        if _is_scalar(x) or _is_empty(x):
            continue
        if isinstance(x, (list, tuple)) and all(_is_scalar(y) for y in x):
            continue
        return False
    return True


def _inline(v: Any) -> str:
    if _is_scalar(v):
        return _scalar(v)
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{_key(k)}: {_inline(x)}" for k, x in v.items()) + "}"
    return "[" + ", ".join(_inline(x) for x in v) + "]"


def _dump(v: Any, level: int, prefix: int) -> str:
    if _is_scalar(v):
        return _scalar(v)
    if not isinstance(v, (Mapping, list, tuple)):
        raise TypeError(f"cannot write {type(v).__name__} to an exercise file")
    if _is_empty(v):
        return "{}" if isinstance(v, Mapping) else "[]"
    inline = _inline(v)
    if _flat(v) and prefix + len(inline) <= _INLINE_WIDTH:
        return inline
    pad = _INDENT * (level + 1)
    if isinstance(v, Mapping):
        lines = []
        for k, x in v.items():
            head = f"{pad}{_key(k)}: "
            lines.append(head + _dump(x, level + 1, len(head)))
        return "{\n" + ",\n".join(lines) + "\n" + _INDENT * level + "}"
    return "[\n" + ",\n".join(pad + _dump(x, level + 1, len(pad)) for x in v) + "\n" + _INDENT * level + "]"


def dump_json(value: Any) -> str:
    """Canonical JSON text of a document (see the module docstring), ending with a newline."""
    return _dump(value, 0, 0) + "\n"


def dumps_exercise(exercise: Exercise) -> str:
    """The canonical file text of an exercise."""
    return dump_json(exercise_to_dict(exercise))


# --------------------------------------------------------------------------------------------------------- reading
class _BadNumber(ValueError):
    pass


def _reject_constant(name: str) -> Any:
    raise _BadNumber(name)


def decode_json(text: str) -> tuple[Any, list[ValidationIssue]]:
    """Decode JSON text strictly: duplicate keys and ``NaN`` / ``Infinity`` are reported as issues.

    Returns ``(data, issues)``; ``data`` is ``None`` when the text is not valid JSON.
    """
    duplicates: list[str] = []

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in items:
            if k in out:
                duplicates.append(k)
            out[k] = v
        return out

    if text.startswith("﻿"):
        text = text[1:]
    try:
        data = json.loads(text, object_pairs_hook=pairs, parse_constant=_reject_constant)
    except _BadNumber as exc:
        return None, [make_issue("", "json_number", got=str(exc))]
    except json.JSONDecodeError as exc:
        return None, [make_issue("", "json", line=exc.lineno, col=exc.colno, detail=exc.msg)]
    issues = [make_issue("", "duplicate_key", key=k) for k in dict.fromkeys(duplicates)]
    return data, issues


def check_exercise_text(text: str) -> tuple[Exercise | None, list[ValidationIssue]]:
    """Validate file text without raising (for editors): ``(exercise or None, every issue)``."""
    data, issues = decode_json(text)
    if data is None:
        return None, issues
    exercise, more = parse_exercise(data)
    issues = issues + more
    if any(i.severity == "error" for i in issues):
        return None, issues
    return exercise, issues


def loads_exercise(text: str, source: str = "") -> Exercise:
    """Parse and validate file text. Raises :class:`ExerciseValidationError` listing every error."""
    exercise, issues = check_exercise_text(text)
    if exercise is None:
        raise ExerciseValidationError(issues, source)
    for issue in issues:
        _log.debug("%s: %s", source or exercise.id, issue)
    return exercise


def exercise_from_dict(data: Mapping[str, Any], source: str = "") -> Exercise:
    """Validate a decoded document (e.g. ``json.load`` output). Raises :class:`ExerciseValidationError`."""
    exercise, issues = parse_exercise(data)
    if exercise is None:
        raise ExerciseValidationError(issues, source or str(data.get("id", "")) if isinstance(data, Mapping) else source)
    return exercise


def _read_text(path: Path) -> tuple[str | None, list[ValidationIssue]]:
    from ..core.paths import read_bytes_retry

    try:
        raw = read_bytes_retry(path)
    except OSError as exc:
        return None, [make_issue("", "unreadable", detail=f"{type(exc).__name__}: {exc}")]
    try:
        return raw.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        return None, [make_issue("", "encoding")]


def load_exercise(path: str | os.PathLike[str]) -> Exercise:
    """Read and validate one ``*.exercise.json`` file. Raises :class:`ExerciseValidationError` (also for I/O errors)."""
    p = Path(path)
    text, issues = _read_text(p)
    if text is None:
        raise ExerciseValidationError(issues, p.name)
    return loads_exercise(text, p.name)


def source_hash(exercise: Exercise | Mapping[str, Any]) -> str:
    """Content hash of an exercise: the first :data:`HASH_LENGTH` hex digits of SHA-256 of its canonical text."""
    ex = exercise if isinstance(exercise, Exercise) else exercise_from_dict(exercise)
    return hashlib.sha256(dumps_exercise(ex).encode("utf-8")).hexdigest()[:HASH_LENGTH]


# ---------------------------------------------------------------------------------------------------- directories
def builtin_library_dir() -> Path:
    """``<project>\\library``: exercises that ship with the software (never written at run time)."""
    try:
        from ..core.paths import get_paths

        return get_paths().builtin_library_dir
    except Exception:  # noqa: BLE001 - the paths module is optional for this package
        return _PROJECT_ROOT / "library"


def user_library_dir() -> Path:
    """The administrator's library directory (``posekiosk.core.paths``; fallback ``<project>\\var\\library``)."""
    try:
        from ..core.paths import get_paths

        return get_paths().user_library_dir
    except Exception:  # noqa: BLE001
        return _PROJECT_ROOT / "var" / "library"


def exercise_path(directory: str | os.PathLike[str], exercise_id: str) -> Path:
    """Where the exercise ``exercise_id`` lives in ``directory``."""
    if not is_valid_id(exercise_id):
        raise ValueError(f"invalid exercise id {exercise_id!r}")
    return Path(directory) / f"{exercise_id}{EXERCISE_SUFFIX}"


# ------------------------------------------------------------------------------------------------------- discovery
@dataclass(slots=True)
class LibraryItem:
    """One exercise file found in a library directory."""

    id: str  #: exercise id (the file name stem when the file is too broken to tell)
    path: Path
    builtin: bool  #: found in the built-in library
    exercise: Exercise | None = None  #: ``None`` when the file has errors
    issues: list[ValidationIssue] = field(default_factory=list)  #: errors and warnings
    source_hash: str = ""  #: content hash (empty when the file has errors)
    replaces: Path | None = None  #: the built-in file this user file overrides

    @property
    def ok(self) -> bool:
        """The file loaded without errors."""
        return self.exercise is not None

    @property
    def errors(self) -> list[ValidationIssue]:
        """The issues that kept the file from loading."""
        return [i for i in self.issues if i.severity == "error"]


def _load_item(path: Path, builtin: bool) -> LibraryItem:
    stem = path.name[: -len(EXERCISE_SUFFIX)] if path.name.endswith(EXERCISE_SUFFIX) else path.stem
    text, issues = _read_text(path)
    exercise = None
    if text is not None:
        exercise, issues = check_exercise_text(text)
    if exercise is None:
        return LibraryItem(id=stem, path=path, builtin=builtin, issues=issues)
    if exercise.id != stem:
        issues = issues + [make_issue("id", "file_name", "warning", file=path.name, expected=f"{exercise.id}{EXERCISE_SUFFIX}")]
    return LibraryItem(id=exercise.id, path=path, builtin=builtin, exercise=exercise, issues=issues,
                       source_hash=source_hash(exercise))


def _scan(directory: Path, builtin: bool) -> dict[str, LibraryItem]:
    found: dict[str, LibraryItem] = {}
    if not directory.is_dir():
        return found
    for path in sorted(directory.glob(f"*{EXERCISE_SUFFIX}")):
        if not path.is_file():
            continue
        item = _load_item(path, builtin)
        other = found.get(item.id)
        if other is not None:
            # Two files claim one id: the one whose name matches the id wins, else the first in name order.
            keep, drop = (item, other) if path.name == f"{item.id}{EXERCISE_SUFFIX}" else (other, item)
            keep.issues.append(make_issue("id", "duplicate_id", "warning", other=drop.path.name))
            item = keep
        found[item.id] = item
    return found


def discover_library(
    builtin_dir: str | os.PathLike[str] | None = None,
    user_dir: str | os.PathLike[str] | None = None,
    *,
    include_user: bool = True,
) -> list[LibraryItem]:
    """Every exercise file of the built-in and the user library, sorted by id (user files replace built-ins).

    ``builtin_dir`` / ``user_dir`` default to :func:`builtin_library_dir` / :func:`user_library_dir`. Missing
    directories are simply empty. Files that cannot be loaded are returned with ``exercise = None`` and their issues.
    """
    items = _scan(Path(builtin_dir) if builtin_dir is not None else builtin_library_dir(), builtin=True)
    if include_user:
        user = _scan(Path(user_dir) if user_dir is not None else user_library_dir(), builtin=False)
        for ex_id, item in user.items():
            base = items.get(ex_id)
            if base is not None:
                item.replaces = base.path
            items[ex_id] = item
    for item in items.values():
        if not item.ok:
            _log.warning("exercise file %s cannot be used: %s", item.path, item.errors[0] if item.errors else "?")
    return [items[k] for k in sorted(items)]


# ------------------------------------------------------------------------------------------------- version history
@dataclass(frozen=True, slots=True)
class ExerciseVersion:
    """A previous version of an exercise kept by :func:`save_exercise`."""

    exercise_id: str
    version: str  #: sortable UTC time stamp, e.g. ``20261114T101500123456Z``
    path: Path
    saved_utc: _dt.datetime  #: when this version was replaced by a newer one


def history_dir(directory: str | os.PathLike[str], exercise_id: str) -> Path:
    """Where previous versions of ``exercise_id`` saved in ``directory`` are kept."""
    if not is_valid_id(exercise_id):
        raise ValueError(f"invalid exercise id {exercise_id!r}")
    return Path(directory) / HISTORY_DIR / exercise_id


def _parse_stamp(stamp: str) -> _dt.datetime:
    return _dt.datetime.strptime(stamp, _STAMP_FORMAT).replace(tzinfo=_dt.UTC)


def list_versions(exercise_id: str, directory: str | os.PathLike[str] | None = None) -> list[ExerciseVersion]:
    """Previous versions of an exercise, newest first."""
    hdir = history_dir(directory if directory is not None else user_library_dir(), exercise_id)
    out: list[ExerciseVersion] = []
    if not hdir.is_dir():
        return out
    prefix = f"{exercise_id}@"
    for path in hdir.glob(f"{prefix}*.json"):
        stamp = path.name[len(prefix): -len(".json")]
        if not _STAMP_RE.match(stamp):
            continue
        out.append(ExerciseVersion(exercise_id, stamp, path, _parse_stamp(stamp)))
    out.sort(key=lambda v: v.version, reverse=True)
    return out


def load_version(exercise_id: str, version: str, directory: str | os.PathLike[str] | None = None) -> Exercise:
    """Load one previous version (see :func:`list_versions`)."""
    if not _STAMP_RE.match(version):
        raise ValueError(f"invalid version {version!r}")
    hdir = history_dir(directory if directory is not None else user_library_dir(), exercise_id)
    return load_exercise(hdir / f"{exercise_id}@{version}.json")


def _push_history(directory: Path, exercise_id: str, data: bytes, keep: int) -> None:
    from ..core.paths import atomic_write_bytes

    hdir = history_dir(directory, exercise_id)
    hdir.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now(_dt.UTC)
    existing = list_versions(exercise_id, directory)
    if existing and now <= existing[0].saved_utc:  # the clock went back: keep the order of saves anyway
        now = existing[0].saved_utc + _dt.timedelta(microseconds=1)
    stamp = now.strftime(_STAMP_FORMAT)
    atomic_write_bytes(hdir / f"{exercise_id}@{stamp}.json", data)
    for old in list_versions(exercise_id, directory)[max(keep, 0):]:
        try:
            old.path.unlink()
        except OSError as exc:  # a locked file is pruned next time
            _log.warning("cannot prune old version %s: %s", old.path, exc)


def save_exercise(
    exercise: Exercise | Mapping[str, Any],
    path: str | os.PathLike[str] | None = None,
    *,
    directory: str | os.PathLike[str] | None = None,
    keep: int = HISTORY_KEEP,
) -> Path:
    """Write an exercise in canonical form and keep the previous version in the history. Returns the file path.

    ``path`` defaults to ``<directory>\\<id>.exercise.json`` with ``directory`` defaulting to the user library. The
    exercise is validated first (:class:`ExerciseValidationError` on errors). Identical content is not written again
    and adds no history entry; otherwise the old file is copied to the history (the newest ``keep`` previous versions
    are kept) and the new text replaces it atomically.
    """
    from ..core.paths import atomic_write_text, interprocess_lock, read_bytes_retry

    ex = exercise if isinstance(exercise, Exercise) else exercise_from_dict(exercise)
    issues = validate_exercise(ex)
    if any(i.severity == "error" for i in issues):
        raise ExerciseValidationError(issues, ex.id)
    text = dumps_exercise(ex)
    target = Path(path) if path is not None else exercise_path(
        directory if directory is not None else user_library_dir(), ex.id)
    data = text.encode("utf-8")
    with interprocess_lock(target):
        old: bytes | None = None
        if target.exists():
            try:
                old = read_bytes_retry(target)
            except OSError as exc:
                _log.warning("cannot read the previous version of %s: %s", target, exc)
        if old == data:
            return target
        if old is not None and keep > 0:
            _push_history(target.parent, ex.id, old, keep)
        atomic_write_text(target, text)
    _log.info("saved exercise %s to %s", ex.id, target)
    return target


def restore_version(
    exercise_id: str, version: str, directory: str | os.PathLike[str] | None = None, keep: int = HISTORY_KEEP
) -> Path:
    """Make a previous version current again (the current one goes to the history). Returns the file path."""
    exercise = load_version(exercise_id, version, directory)
    return save_exercise(exercise, directory=directory if directory is not None else user_library_dir(), keep=keep)


__all__ = [
    "EXERCISE_SUFFIX", "HISTORY_DIR", "HISTORY_KEEP", "HASH_LENGTH", "dump_json", "dumps_exercise", "decode_json",
    "check_exercise_text", "loads_exercise", "exercise_from_dict", "load_exercise", "source_hash",
    "builtin_library_dir", "user_library_dir", "exercise_path", "LibraryItem", "discover_library", "ExerciseVersion",
    "history_dir", "list_versions", "load_version", "save_exercise", "restore_version",
]
