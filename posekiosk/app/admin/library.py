"""Exercise library for the admin area (UI_DESIGN section 7 "Library"). Plain Python, no Qt.

Two views of the library are merged:

* the **files**: built-in ``library/*.exercise.json`` and the administrator's ``<data root>/library``, read with
  :func:`posekiosk.posekit.discover_library` (validation issues in Korean and English, user files replacing built-ins);
* what the **engine** announced in ``hello`` (``Kiosk.exercises``: the simulator's and the engine's own entries, with
  compile errors when the engine reports them).

Enabled / disabled lives in ``courses.json`` (:mod:`posekiosk.app.admin.courses`): a disabled exercise stays in the
library but is never offered to visitors. Duplicating writes a copy into the user library; deleting moves a custom
file into ``<user library>/.trash`` (nothing is destroyed by a mistaken click); built-in files are never touched.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from ...core.paths import read_bytes_retry

_log = logging.getLogger(__name__)

TRASH_DIR = ".trash"
SUFFIX = ".exercise.json"
CATEGORIES: tuple[str, ...] = ("neck", "shoulder", "trunk", "hip", "leg", "balance", "full")
#: Engine ``region`` names (the simulator) mapped to file categories.
REGION_TO_CATEGORY = {"neck": "neck", "shoulders": "shoulder", "trunk": "trunk", "hips": "hip", "legs": "leg",
                      "balance": "balance", "full": "full"}
#: Categories mapped to the coach mannequin's highlight regions.
CATEGORY_TO_REGION = {"neck": "neck", "shoulder": "shoulders", "trunk": "trunk", "hip": "hips", "leg": "legs",
                      "balance": "legs", "full": ""}
#: Exercise ids (posekiosk.posekit.schema): a letter, then letters, digits and underscores; also safe as file names.
_ID_RE = re.compile(r"[a-z][a-z0-9_]{1,63}")


def scan(builtin_dir: Path, user_dir: Path, engine: list[dict[str, Any]], disabled: set[str] | None = None,
         pools: dict[str, list[str]] | None = None, course_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Every exercise known from the files or the engine, sorted builtin-first then by id.

    Entries: ``{id, name, about, category, facing, difficulty, builtin, custom, replaces, file, engine, engineError,
    errors, warnings, issues, enabled, inCourse, inDuel, inWall, keys, legs, holdS, sides, repetitions, canEdit,
    canDelete, canDuplicate}``.
    """
    disabled = disabled or set()
    pools = pools or {}
    course_ids = course_ids or set()
    files: dict[str, Any] = {}
    try:
        from ...posekit.io import discover_library

        for item in discover_library(builtin_dir, user_dir):
            files[item.id] = item
    except Exception:  # noqa: BLE001 - the posekit is optional for the admin screens
        _log.exception("exercise files could not be read")
    by_engine = {str(e.get("id")): e for e in engine or [] if e.get("id")}
    out: list[dict[str, Any]] = []
    for ex_id in sorted(set(files) | set(by_engine)):
        item = files.get(ex_id)
        eng = by_engine.get(ex_id, {})
        entry = _entry(ex_id, item, eng)
        entry["enabled"] = ex_id not in disabled
        entry["inCourse"] = ex_id in course_ids
        entry["inDuel"] = ex_id in (pools.get("duel") or [])
        entry["inWall"] = ex_id in (pools.get("wall") or [])
        out.append(entry)
    out.sort(key=lambda e: (not e["builtin"], e["category"] not in CATEGORIES,
                            CATEGORIES.index(e["category"]) if e["category"] in CATEGORIES else 99, e["id"]))
    return out


def _entry(ex_id: str, item: Any, eng: dict[str, Any]) -> dict[str, Any]:
    ex = getattr(item, "exercise", None)
    issues = []
    for issue in getattr(item, "issues", []) or []:
        issues.append({"severity": issue.severity, "ko": issue.ko, "en": issue.en, "path": issue.path,
                       "code": issue.code})
    if eng.get("error"):
        issues.append({"severity": "error", "ko": str(eng["error"]), "en": str(eng["error"]), "path": "",
                       "code": "engine"})
    builtin = bool(getattr(item, "builtin", False)) if item is not None else bool(eng.get("builtin", False))
    name = dict(ex.name) if ex is not None else dict(eng.get("name") or {})
    about = dict(ex.about) if ex is not None else dict(eng.get("about") or {})
    category = ex.category if ex is not None else str(eng.get("category") or
                                                      REGION_TO_CATEGORY.get(str(eng.get("region", "")), "full"))
    timeline = list(ex.timeline) if ex is not None else []
    legs = len(timeline) if timeline else len(eng.get("legs") or [])
    hold = sum(t.seconds for t in timeline if t.kind == "hold") if timeline else sum(
        float(leg.get("seconds", 0.0)) for leg in eng.get("legs") or [] if leg.get("kind") == "hold")
    keys = list(ex.keyframes) if ex is not None else list((eng.get("poses") or {}).keys())
    has_file = item is not None and getattr(item, "path", None) is not None
    return {
        "id": ex_id,
        "name": name or {"ko": ex_id, "en": ex_id},
        "about": about,
        "category": category if category in CATEGORIES else "full",
        "region": CATEGORY_TO_REGION.get(category, ""),
        "facing": ex.facing if ex is not None else str(eng.get("facing") or "auto"),
        "difficulty": int(ex.difficulty) if ex is not None else int(eng.get("difficulty") or 1),
        "builtin": builtin,
        "custom": has_file and not builtin,
        "replaces": bool(getattr(item, "replaces", None)) if item is not None else False,
        "file": str(item.path) if has_file else "",
        "engine": bool(eng),
        "engineError": str(eng.get("error") or ""),
        "errors": sum(1 for i in issues if i["severity"] == "error"),
        "warnings": sum(1 for i in issues if i["severity"] != "error"),
        "issues": issues,
        "keys": keys,
        "legs": legs,
        "holdS": round(float(hold), 1),
        "sides": ex.sides if ex is not None else ("alternate" if any(
            leg.get("side") in ("left", "right") for leg in eng.get("legs") or []) else "none"),
        "repetitions": int(ex.repetitions) if ex is not None else int(eng.get("repetitions") or 1),
        "canEdit": has_file or bool(eng.get("poses")),
        "canDelete": has_file and not builtin,
        "canDuplicate": has_file and ex is not None,
    }


def preview(builtin_dir: Path, user_dir: Path, ex_id: str, engine: list[dict[str, Any]]) -> dict[str, Any]:
    """Poses for the thumbnail mannequin: ``{start: spec, goal: spec, keys: [...], legs: [...]}``.

    The goal is the first key a timeline step moves to that is not the starting pose; ``inherit`` is resolved by
    merging the parent's joints under the child's.
    """
    source = read_source(builtin_dir, user_dir, ex_id)
    labels: dict[str, dict[str, str]] = {}
    if source is not None:
        frames = source.get("keyframes") or {}
        specs = {k: resolve_spec(frames, k) for k in frames}
        for k, frame in frames.items():
            label = frame.get("label") if isinstance(frame, dict) else None
            if isinstance(label, dict):
                labels[str(k)] = {lang: str(text) for lang, text in label.items() if str(text).strip()}
        timeline = source.get("timeline") or []
        legs = []
        for step in timeline:
            if "move" in step and isinstance(step["move"], list) and len(step["move"]) == 2:
                legs.append({"kind": "move", "start": str(step["move"][0]), "goal": str(step["move"][1]),
                             "seconds": float(step.get("seconds", 2.0))})
            elif "hold" in step:
                legs.append({"kind": "hold", "start": str(step["hold"]), "goal": str(step["hold"]),
                             "seconds": float(step.get("seconds", 3.0))})
    else:
        eng = next((e for e in engine if e.get("id") == ex_id), {})
        specs = {str(k): dict(v or {}) for k, v in (eng.get("poses") or {}).items()}
        legs = [dict(leg) for leg in eng.get("legs") or []]
    start = legs[0]["start"] if legs else (next(iter(specs), ""))
    goal = next((leg["goal"] for leg in legs if leg.get("goal") and leg["goal"] != start), "")
    if not goal:
        goal = next((k for k in specs if k != start), start)
    # the key poses' display names (as the studio shows them); {} when the file has none - the page then says
    # "start pose -> goal pose" (raw keyframe ids are never shown)
    return {"start": specs.get(start, {}), "goal": specs.get(goal, {}), "startKey": start, "goalKey": goal,
            "startName": labels.get(start, {}), "goalName": labels.get(goal, {}), "keys": list(specs), "legs": legs}


def resolve_spec(frames: dict[str, Any], key: str, _chain: tuple[str, ...] = ()) -> dict[str, Any]:
    """The pose spec of keyframe ``key`` with ``inherit`` applied (cycles and unknown parents are ignored)."""
    frame = frames.get(key)
    if not isinstance(frame, dict) or key in _chain:
        return {}
    base: dict[str, Any] = {}
    parent = frame.get("inherit")
    if isinstance(parent, str) and parent in frames:
        base = resolve_spec(frames, parent, _chain + (key,))
    pose = frame.get("pose") if isinstance(frame.get("pose"), dict) else {}
    merged = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for joint, angles in pose.items():
        merged[joint] = dict(angles) if isinstance(angles, dict) else angles
    return merged


def read_source(builtin_dir: Path, user_dir: Path, ex_id: str) -> dict[str, Any] | None:
    """The JSON document of an exercise (user file first), or None."""
    if not _ID_RE.fullmatch(ex_id or ""):
        return None
    for directory in (user_dir, builtin_dir):
        path = Path(directory) / f"{ex_id}{SUFFIX}"
        try:
            data = json.loads(read_bytes_retry(path).decode("utf-8-sig"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            _log.warning("cannot read %s: %s", path, exc)
            return None
        return data if isinstance(data, dict) else None
    return None


def fresh_id(base: str, taken: set[str]) -> str:
    """``<base>_copy``, ``<base>_copy2``, ... not in ``taken`` (always a valid exercise id)."""
    stem = re.sub(r"[^a-z0-9_]", "_", base.lower())[:50] or "exercise"
    if not stem[0].isalpha() or not stem.isascii():
        stem = "x" + stem
    candidate = f"{stem}_copy"
    n = 2
    while candidate in taken:
        candidate = f"{stem}_copy{n}"
        n += 1
    return candidate


def duplicate(builtin_dir: Path, user_dir: Path, ex_id: str, taken: set[str],
              suffix: dict[str, str]) -> str:
    """Copy an exercise into the user library under a new id; returns the new id. Raises ``ValueError`` when there
    is no file to copy, posekit's validation error when the copy is invalid."""
    source = read_source(builtin_dir, user_dir, ex_id)
    if source is None:
        raise ValueError(f"no exercise file for {ex_id!r}")
    from ...posekit.io import save_exercise

    new_id = fresh_id(ex_id, set(taken) | {ex_id})
    copy = dict(source)
    copy["id"] = new_id
    name = dict(copy.get("name") or {})
    copy["name"] = {lang: f"{name.get(lang) or ex_id}{suffix.get(lang, '')}" for lang in ("ko", "en")}
    copy.pop("_source", None)
    copy["_copied_from"] = ex_id
    save_exercise(copy, directory=user_dir)
    return new_id


def delete(user_dir: Path, ex_id: str, now: _dt.datetime | None = None) -> Path:
    """Move a custom exercise into ``<user library>/.trash``; returns where it went. Raises ``ValueError`` for an id
    that is not a custom file (built-ins cannot be deleted)."""
    if not _ID_RE.fullmatch(ex_id or ""):
        raise ValueError(f"invalid exercise id {ex_id!r}")
    path = Path(user_dir) / f"{ex_id}{SUFFIX}"
    if not path.is_file():
        raise ValueError(f"{ex_id!r} is not a custom exercise")
    stamp = (now or _dt.datetime.now(_dt.UTC)).strftime("%Y%m%dT%H%M%SZ")
    trash = Path(user_dir) / TRASH_DIR
    trash.mkdir(parents=True, exist_ok=True)
    target = trash / f"{ex_id}@{stamp}{SUFFIX}"
    n = 1
    while target.exists():
        target = trash / f"{ex_id}@{stamp}-{n}{SUFFIX}"
        n += 1
    os.replace(path, target)
    _log.info("exercise %s moved to %s", ex_id, target)
    return target


def compile_warnings(builtin_dir: Path, user_dir: Path, ex_id: str, camera: dict[str, Any] | None) -> dict[str, Any]:
    """Compile an exercise against the current camera (slow: run it off the GUI thread). Returns
    ``{ok, facingDeg, warnings: [{code, ko, en}], error}``."""
    source = read_source(builtin_dir, user_dir, ex_id)
    if source is None:
        return {"ok": False, "facingDeg": None, "warnings": [], "error": "no_file"}
    try:
        import math

        from ...core.camera import CameraModel
        from ...posekit.compiler import compile_report

        cam = CameraModel.from_dict(camera) if camera else None
        report = compile_report(source, cam)
        facing = getattr(report.compiled, "facing", None)
        return {"ok": True, "facingDeg": None if facing is None else round(math.degrees(float(facing)), 1),
                "warnings": [{"code": w.code, "ko": w.ko, "en": w.en} for w in report.warnings], "error": ""}
    except Exception as exc:  # noqa: BLE001 - shown on the page, never raised into the UI
        _log.warning("compile check of %s failed: %s", ex_id, exc)
        return {"ok": False, "facingDeg": None, "warnings": [], "error": str(exc).splitlines()[0][:200]}


__all__ = ["scan", "preview", "resolve_spec", "read_source", "fresh_id", "duplicate", "delete", "compile_warnings",
           "CATEGORIES", "TRASH_DIR"]
