"""Courses and pools (UI_DESIGN section 7 "Courses"): ``courses.json`` in the user library directory.

The engine reads ``courses.json`` from its library directories after ``reload_library`` (the user directory wins,
:mod:`posekiosk.engine.library`) and passes it on in ``hello``; the visitor flow reads the same files
(``posekiosk.app.session.library.parse_courses``, APP_CONTRACT 7.1). Format ``posekiosk.courses/1`` as this module writes
it (the built-in ``library/courses.json`` is the reference document)::

    {
      "schema": "posekiosk.courses/1",
      "courses": [                                    # ordered lists of exercises with rests
        {"id": "walkup_90s", "name": {"ko": "...", "en": "..."}, "about": {...}, "audience": "walkup",
         "items": [{"exercise": "neck_side_tilt", "hold_scale": 0.5, "rest_s": 3.0}, ...],
         "_disabled_items": [{"at": 2, "exercise": "x", ...}]}      # switched-off exercises and where they were
      ],
      "default": "walkup_90s",                        # the course the visitor's "stretching course" plays
      "course": ["neck_side_tilt", ...],              # = the default course's exercises
      "duel": ["..."], "wall": ["..."],               # pools of the duel and the Pose Wall
      "disabled": ["..."],                            # exercises never offered to visitors
      ...                                             # other keys (gates, timing, wall_poses ...) are kept as they are
    }

A **disabled** exercise is left out of every list a visitor flow reads (``items``, ``course``, ``duel``, ``wall``), so
no reader needs to know about ``disabled``; the admin keeps where it was under ``_disabled_items`` (and the
``_disabled_pools`` map) so that switching it on again puts it back in place. Keys of courses and items that this
module does not edit (``about``, ``audience``, ``budget_seconds``, ``repetitions``, ``hold_scale``, ``gate`` ...)
are carried through unchanged.

:class:`CoursesDoc` is plain Python: load (user file, else built-in file, else derived from the library the engine
announced), edit, validate, save atomically.
"""
from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...core.paths import atomic_write_text, read_bytes_retry

_log = logging.getLogger(__name__)

SCHEMA_ID = "posekiosk.courses/1"
FILENAME = "courses.json"
POOLS: tuple[str, ...] = ("duel", "wall")
ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
MAX_REST_S = 30.0
DEFAULT_REST_S = 3.0
MAX_COURSES = 12
MAX_ITEMS = 24


@dataclass
class CourseItem:
    exercise: str
    rest_s: float | None = None  #: None = the visitor flow's default transition
    extra: dict[str, Any] = field(default_factory=dict)  #: keys this module does not edit (repetitions, gate ...)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"exercise": self.exercise}
        out.update({k: v for k, v in self.extra.items() if k not in ("exercise", "rest_s", "at")})
        if self.rest_s is not None:
            out["rest_s"] = round(float(self.rest_s), 1)
        return out

    @classmethod
    def from_raw(cls, raw: Any) -> CourseItem | None:
        if isinstance(raw, str) and raw.strip():
            return cls(raw.strip())
        if isinstance(raw, dict):
            ex = raw.get("exercise") or raw.get("id") or raw.get("exercise_id")
            if ex:
                rest = raw.get("rest_s")
                extra = {k: v for k, v in raw.items() if k not in ("exercise", "id", "exercise_id", "rest_s", "at")}
                return cls(str(ex), None if rest is None else _rest(rest), extra)
        return None


@dataclass
class Course:
    id: str
    name: dict[str, str] = field(default_factory=dict)
    items: list[CourseItem] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  #: about, audience, budget_seconds ... carried through

    def to_dict(self, disabled: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
        name = {lang: " ".join(str(text).split()) for lang, text in self.name.items() if str(text).strip()}
        out: dict[str, Any] = {"id": self.id, "name": name}
        out.update({k: v for k, v in self.extra.items() if k not in ("id", "name", "items", "_disabled_items")})
        out["items"] = [i.to_dict() for i in self.items if i.exercise not in disabled]
        hidden = [{"at": n, **i.to_dict()} for n, i in enumerate(self.items) if i.exercise in disabled]
        if hidden:
            out["_disabled_items"] = hidden
        return out

    @property
    def exercise_ids(self) -> list[str]:
        return [i.exercise for i in self.items]


@dataclass
class CoursesDoc:
    courses: list[Course] = field(default_factory=list)
    default: str = ""
    pools: dict[str, list[str]] = field(default_factory=lambda: {p: [] for p in POOLS})
    disabled: list[str] = field(default_factory=list)
    source: str = "new"  #: user | builtin | derived | new
    extra: dict[str, Any] = field(default_factory=dict)  #: unknown top-level keys, kept on save

    # ------------------------------------------------------------------ load
    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "user") -> CoursesDoc:
        doc = cls(source=source)
        if not isinstance(data, dict):
            return doc
        entries = data.get("courses") or []
        if isinstance(entries, dict):  # {id: entry}
            entries = [dict(v, id=v.get("id", k)) if isinstance(v, dict) else {"id": k, "items": v}
                       for k, v in entries.items()]
        for raw in entries:
            if not isinstance(raw, dict):
                continue
            cid = str(raw.get("id") or "").strip().lower()
            if not ID_RE.fullmatch(cid) or any(c.id == cid for c in doc.courses):
                cid = doc._fresh_id("course")
            name = raw.get("name") if isinstance(raw.get("name"), dict) else {}
            listed = next((raw[k] for k in ("items", "exercises", "sequence", "steps", "ids") if k in raw), [])
            items = [i for i in (CourseItem.from_raw(it) for it in listed or []) if i is not None]
            # switched-off exercises go back where they were
            hidden = sorted((h for h in raw.get("_disabled_items") or [] if isinstance(h, dict)),
                            key=lambda h: int(h.get("at", 1 << 30)) if str(h.get("at", "")).lstrip("-").isdigit()
                            else 1 << 30)
            for h in hidden:
                item = CourseItem.from_raw(h)
                if item is not None:
                    at = h.get("at")
                    pos = int(at) if isinstance(at, int) and 0 <= at <= len(items) else len(items)
                    items.insert(pos, item)
            extra = {k: v for k, v in raw.items()
                     if k not in ("id", "name", "items", "exercises", "sequence", "steps", "ids", "_disabled_items",
                                  "default")}
            doc.courses.append(Course(cid, {str(k): str(v) for k, v in name.items()}, items[:MAX_ITEMS], extra))
            if raw.get("default") is True and not data.get("default"):
                doc.default = cid
        if not doc.courses and isinstance(data.get("course"), list):  # a flat file: one unnamed course
            doc.courses.append(Course("basic", {}, [CourseItem(str(i)) for i in data["course"] if i][:MAX_ITEMS]))
        default = data.get("default") or data.get("default_course")
        if isinstance(default, str) and default:
            doc.default = default
        if doc.courses and all(c.id != doc.default for c in doc.courses):
            doc.default = doc.courses[0].id
        pools_src = data.get("pools") if isinstance(data.get("pools"), dict) else {}
        hidden_pools = data.get("_disabled_pools") if isinstance(data.get("_disabled_pools"), dict) else {}
        doc.disabled = _unique(str(i) for i in (data.get("disabled") or []) if i)
        for pool in POOLS:
            listed = data.get(pool) if data.get(pool) is not None else pools_src.get(pool)
            members = _unique(_entry_id(i) for i in (listed or []) if _entry_id(i))
            for h in hidden_pools.get(pool) or []:
                if isinstance(h, dict) and h.get("exercise") and str(h["exercise"]) not in members:
                    at = h.get("at")
                    pos = int(at) if isinstance(at, int) and 0 <= at <= len(members) else len(members)
                    members.insert(pos, str(h["exercise"]))
            doc.pools[pool] = members
        known = {"schema", "courses", "default", "course", "disabled", "_disabled_pools", *POOLS}
        doc.extra = {k: v for k, v in data.items() if k not in known}
        return doc

    @classmethod
    def derive(cls, library: list[dict[str, Any]], hello: dict[str, Any] | None = None,
               default_name: dict[str, str] | None = None) -> CoursesDoc:
        """A starting document from what the engine announced: its course and pools, else the library roles.
        ``default_name`` names the one course it creates (the caller takes it from the text catalogues)."""
        hello = hello or {}
        ids = [str(e.get("id")) for e in library if e.get("id")]
        raw = hello.get("courses") if isinstance(hello.get("courses"), dict) else {}
        if raw.get("courses") or raw.get("course"):
            doc = cls.from_dict(raw, source="derived")
            return doc
        course = [str(i) for i in (hello.get("course") or []) if str(i) in ids]
        if not course:
            course = [str(e["id"]) for e in library if "course" in (e.get("roles") or ["course"])][:6]
        doc = cls(source="derived")
        doc.courses = [Course("basic", dict(default_name or {}), [CourseItem(i) for i in course])]
        doc.default = "basic"
        for pool in POOLS:
            listed = [str(i) for i in (hello.get(pool) or []) if str(i) in ids]
            if not listed:
                listed = [str(e["id"]) for e in library if pool in (e.get("roles") or [])]
            doc.pools[pool] = listed
        return doc

    @classmethod
    def load(cls, user_dir: Path, builtin_dir: Path | None, library: list[dict[str, Any]],
             hello: dict[str, Any] | None = None, default_name: dict[str, str] | None = None) -> CoursesDoc:
        """The user file, else the built-in file, else a document derived from the library."""
        for directory, source in ((user_dir, "user"), (builtin_dir, "builtin")):
            if directory is None:
                continue
            path = Path(directory) / FILENAME
            try:
                data = json.loads(read_bytes_retry(path).decode("utf-8-sig"))
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as exc:
                _log.warning("%s cannot be read (%s); starting from the library", path, exc)
                continue
            return cls.from_dict(data, source=source)
        return cls.derive(library, hello, default_name)

    # ------------------------------------------------------------------ save
    def to_dict(self) -> dict[str, Any]:
        disabled = frozenset(self.disabled)
        default = self.course(self.default) or (self.courses[0] if self.courses else None)
        out: dict[str, Any] = {"schema": SCHEMA_ID}
        comment = self.extra.get("_comment")
        if comment is not None:
            out["_comment"] = comment
        out["default"] = default.id if default else ""
        out["course"] = [i for i in (default.exercise_ids if default else []) if i not in disabled]
        out["courses"] = [c.to_dict(disabled) for c in self.courses]
        hidden_pools: dict[str, list[dict[str, Any]]] = {}
        for pool in POOLS:
            members = self.pools.get(pool, [])
            out[pool] = [i for i in members if i not in disabled]
            hidden = [{"at": n, "exercise": i} for n, i in enumerate(members) if i in disabled]
            if hidden:
                hidden_pools[pool] = hidden
        out["disabled"] = list(self.disabled)
        if hidden_pools:
            out["_disabled_pools"] = hidden_pools
        out.update({k: v for k, v in self.extra.items() if k not in out})
        return out

    def save(self, user_dir: Path) -> Path:
        path = Path(user_dir) / FILENAME
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(path, text)
        self.source = "user"
        _log.info("courses saved to %s (%d courses)", path, len(self.courses))
        return path

    def copy(self) -> CoursesDoc:
        return deepcopy(self)

    # ------------------------------------------------------------------ queries
    def course(self, course_id: str) -> Course | None:
        return next((c for c in self.courses if c.id == course_id), None)

    def index_of(self, course_id: str) -> int:
        return next((i for i, c in enumerate(self.courses) if c.id == course_id), -1)

    def is_enabled(self, exercise_id: str) -> bool:
        return exercise_id not in self.disabled

    # ------------------------------------------------------------------ edits (each returns True when it changed)
    def add_course(self, name: dict[str, str] | None = None) -> str:
        if len(self.courses) >= MAX_COURSES:
            return ""
        cid = self._fresh_id("course")
        self.courses.append(Course(cid, dict(name or {}), []))
        if not self.default:
            self.default = cid
        return cid

    def remove_course(self, index: int) -> bool:
        if not 0 <= index < len(self.courses) or len(self.courses) <= 1:
            return False
        removed = self.courses.pop(index)
        if self.default == removed.id:
            self.default = self.courses[0].id
        return True

    def rename_course(self, index: int, language: str, text: str) -> bool:
        if not 0 <= index < len(self.courses) or language not in ("ko", "en"):
            return False
        # kept as typed (a field being edited must accept a space between words); tidied when saved
        text = str(text).replace("\n", " ").replace("\r", " ")[:40]
        if self.courses[index].name.get(language, "") == text:
            return False
        self.courses[index].name[language] = text
        return True

    def set_default(self, index: int) -> bool:
        if not 0 <= index < len(self.courses) or self.default == self.courses[index].id:
            return False
        self.default = self.courses[index].id
        return True

    def add_item(self, index: int, exercise_id: str, at: int = -1) -> bool:
        if not 0 <= index < len(self.courses) or not exercise_id:
            return False
        items = self.courses[index].items
        if len(items) >= MAX_ITEMS:
            return False
        item = CourseItem(str(exercise_id))
        if 0 <= at <= len(items):
            items.insert(at, item)
        else:
            items.append(item)
        return True

    def remove_item(self, index: int, item: int) -> bool:
        if not 0 <= index < len(self.courses) or not 0 <= item < len(self.courses[index].items):
            return False
        self.courses[index].items.pop(item)
        return True

    def move_item(self, index: int, item: int, to: int) -> bool:
        if not 0 <= index < len(self.courses):
            return False
        items = self.courses[index].items
        if not 0 <= item < len(items):
            return False
        to = max(0, min(len(items) - 1, to))
        if to == item:
            return False
        items.insert(to, items.pop(item))
        return True

    def set_rest(self, index: int, item: int, seconds: float | None) -> bool:
        """Extra rest after an item in seconds; a negative value or None = the visitor flow's default."""
        if not 0 <= index < len(self.courses) or not 0 <= item < len(self.courses[index].items):
            return False
        value = None if seconds is None or float(seconds) < 0 else _rest(seconds)
        if self.courses[index].items[item].rest_s == value:
            return False
        self.courses[index].items[item].rest_s = value
        return True

    def toggle_pool(self, pool: str, exercise_id: str, on: bool | None = None) -> bool:
        if pool not in POOLS or not exercise_id:
            return False
        members = self.pools.setdefault(pool, [])
        present = exercise_id in members
        want = (not present) if on is None else bool(on)
        if want == present:
            return False
        if want:
            members.append(exercise_id)
        else:
            members.remove(exercise_id)
        return True

    def set_enabled(self, exercise_id: str, enabled: bool) -> bool:
        if not exercise_id or self.is_enabled(exercise_id) == bool(enabled):
            return False
        if enabled:
            self.disabled.remove(exercise_id)
        else:
            self.disabled.append(exercise_id)
        return True

    def forget_exercise(self, exercise_id: str) -> bool:
        """Remove every reference to an exercise that was deleted."""
        changed = False
        for c in self.courses:
            before = len(c.items)
            c.items = [i for i in c.items if i.exercise != exercise_id]
            changed |= len(c.items) != before
        for pool in POOLS:
            if exercise_id in self.pools.get(pool, []):
                self.pools[pool].remove(exercise_id)
                changed = True
        if exercise_id in self.disabled:
            self.disabled.remove(exercise_id)
            changed = True
        return changed

    # ------------------------------------------------------------------ validation
    def issues(self, known_ids: set[str] | None = None, front_ids: set[str] | None = None) -> list[dict[str, Any]]:
        """Problems as ``{key, args, level}`` (catalogue keys ``admin.courses.issue.*``). ``known_ids``: exercises of
        the library; ``front_ids``: those that can be judged from the front (duel / wall content)."""
        out: list[dict[str, Any]] = []

        def add(code: str, level: str = "warn", **args: Any) -> None:
            out.append({"key": f"admin.courses.issue.{code}", "args": args, "level": level})

        if not self.courses:
            add("no_course", "error")
        disabled = set(self.disabled)
        for c in self.courses:
            label = c.name.get("ko") or c.name.get("en") or c.id
            if not c.items:
                add("empty_course", "warn", course=label)
            for it in c.items:
                if known_ids is not None and it.exercise not in known_ids:
                    add("unknown_exercise", "warn", course=label, exercise=it.exercise)
                elif it.exercise in disabled:
                    add("disabled_in_course", "warn", course=label, exercise=it.exercise)
        default = self.course(self.default)
        if default is not None and not [i for i in default.exercise_ids if i not in disabled]:
            add("default_empty", "error")
        for pool, need in (("duel", 1), ("wall", 3)):
            members = [i for i in self.pools.get(pool, []) if i not in disabled]
            if known_ids is not None:
                members = [i for i in members if i in known_ids]
            if len(members) < need:
                add(f"{pool}_small", "warn", n=len(members), need=need)
            if front_ids is not None:
                for i in members:
                    if i not in front_ids:
                        add("not_front", "warn", pool=pool, exercise=i)
        return out

    # ------------------------------------------------------------------ helpers
    def _fresh_id(self, stem: str) -> str:
        taken = {c.id for c in self.courses}
        n = 1
        while f"{stem}{n}" in taken:
            n += 1
        return f"{stem}{n}"


def _entry_id(value: Any) -> str:
    """An exercise id from a pool entry (``"id"``, ``"id#key"`` or ``{"exercise" | "id": id}``)."""
    if isinstance(value, dict):
        value = value.get("exercise") or value.get("id") or ""
    return str(value or "").strip().split("#", 1)[0]


def _rest(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return DEFAULT_REST_S
    if v != v:  # NaN
        return DEFAULT_REST_S
    return round(max(0.0, min(MAX_REST_S, v)), 1)


def _unique(values: Any) -> list[str]:
    out: list[str] = []
    for v in values:
        if v not in out:
            out.append(v)
    return out


__all__ = ["CoursesDoc", "Course", "CourseItem", "POOLS", "FILENAME", "SCHEMA_ID", "MAX_REST_S"]
