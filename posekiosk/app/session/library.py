"""The exercise library and the courses the visitor flow offers (pure Python; no Qt).

Sources, best first (docs/APP_CONTRACT.md 7.1):

1. **Exercise files**: ``library/*.exercise.json`` (built-in) and ``<data>/library/*.exercise.json`` (admin-authored;
   a user file replaces a built-in one with the same id). Each is compiled with :mod:`posekiosk.posekit` against the
   nominal camera, which gives the exact key poses of both sides (generated mirror keys ``<key>~m`` included), the legs
   of one repetition and the recommended facing. Compiling one exercise takes about 30 ms; results are cached per file
   version, so the simulator and the session share the work when they run in one process.
2. **courses.json** in the same folders: named, ordered courses and the duel / wall / quiz pools. The parser accepts
   the shapes listed in APP_CONTRACT 7.1 and ignores ids it does not know.
3. The engine's ``hello``: the simulator sends full exercise infos (``exercises``), the engine only ids and names
   (``library``) plus the raw ``courses``.

Without ``courses.json`` a course of about four minutes is built from the front-observable exercises, ordered from the
neck down, and the duel and wall pools are the front-observable exercises of difficulty 1-3.

An *exercise info* is the plain dictionary QML and the flow use (6.1 ``Kiosk.exercises`` entries plus extras)::

    {id, name{ko,en}, about{ko,en}, region, category, difficulty, roles[], poses{key: pose spec},
     legs[{kind, start, goal, seconds, side, returning, facing_deg, facing_range_deg}], repetitions, sides,
     facing (authored), facingDeg (resolved), frontal, turns (the plan turns the visitor between the sides),
     seconds (nominal length), minutes, cues{id: {ko,en}}, labels{key: {ko,en}}, demo{from, to},
     sideDemo{left|right|none: {from, to}}, aspect (frontal width / height of the widest goal pose),
     split (two-player layout for it: rows | columns), warnings[codes], builtin}
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

#: Exercise-file category -> body region used by the screens and the results profile.
REGION_OF_CATEGORY: dict[str, str] = {
    "neck": "neck", "shoulder": "shoulders", "shoulders": "shoulders", "trunk": "trunk", "hip": "hips",
    "hips": "hips", "leg": "legs", "legs": "legs", "balance": "balance", "full": "full",
}
#: Order of the regions from the head down (fallback course order and the results profile).
REGION_ORDER: tuple[str, ...] = ("neck", "shoulders", "trunk", "hips", "legs", "balance", "full")
#: A resolved facing within this many degrees of the screen counts as front-observable (walk-up / duel content).
FRONT_DEG = 30.0
#: Length a course aims for ("about 4 minutes", UI_DESIGN 6.4).
COURSE_TARGET_S = 240.0
COURSE_MIN_ITEMS = 3
COURSE_MAX_ITEMS = 6
POOL_ROLES: tuple[str, ...] = ("duel", "wall", "quiz")
EXERCISE_SUFFIX = ".exercise.json"
COURSES_FILE = "courses.json"


#: Frontal aspect (width / height of the figure seen from the camera, limbs with their thickness) above which a goal
#: pose counts as wide (arms or legs out): two-player screens then stack the players' pictures ("rows"); narrower
#: poses go side by side ("columns"). On the tower a columns cell is about 600 x 2400 units and a rows cell about
#: 1217 x 1190; with the framing's margins a pose wider than about 0.6 of its height is drawn taller in a rows cell
#: (standing 0.27, side bend 0.48, goalpost 0.57 | side lunge 0.66, star 0.75, forward lunge 0.82).
WIDE_ASPECT = 0.62


#: Default seconds between two course items (intro, ready, result) when courses.json gives no ``timing``.
TRANSITION_S = 11.0
TURN_EXTRA_S = 1.5
#: The result card after each item (flow.COURSE_RESULT_S, part of TRANSITION_S) and the longest rest an item may ask
#: for with ``rest_s`` (flow.REST_MAX_S).
RESULT_CARD_S = 4.0
REST_MAX_S = 60.0


# ------------------------------------------------------------------------------------------------------------ records
@dataclass(slots=True)
class Course:
    """A named, ordered list of exercise ids, with optional per-item overrides from ``courses.json``.

    ``items[i]`` belongs to ``exercises[i]``: ``{"exercise", "repetitions"?, "hold_scale"?, "gate"?}``.
    ``audience`` is ``walkup`` (offered on the visitor menu) or ``class`` (staffed use, offered only when an
    administrator lists it in ``content.default_course_ids``)."""

    id: str
    name: dict[str, str]
    exercises: list[str]
    about: dict[str, str] = field(default_factory=dict)
    default: bool = False
    items: list[dict[str, Any]] = field(default_factory=list)
    audience: str = "walkup"
    budget_s: float | None = None

    def item(self, index: int) -> dict[str, Any]:
        if 0 <= index < len(self.items):
            return dict(self.items[index])
        return {"exercise": self.exercises[index]} if 0 <= index < len(self.exercises) else {}

    def to_dict(self, lib: Library | None = None) -> dict[str, Any]:
        seconds = lib.course_seconds(self) if lib is not None else 0.0
        # What the menu says the course takes: the authored budget when there is one (a course called "90-second
        # stretch" is announced as 90 s, not as the estimate's "about 2 minutes"), else the estimate.
        duration = float(self.budget_s) if self.budget_s else seconds
        return {"id": self.id, "name": dict(self.name), "about": dict(self.about), "exercises": list(self.exercises),
                "count": len(self.exercises), "seconds": round(seconds, 1),
                "minutes": max(1, int(round(seconds / 60.0))) if seconds > 0 else 0, "default": self.default,
                "audience": self.audience, "duration_s": round(duration, 1)}


@dataclass(slots=True)
class Library:
    """Exercise infos (in library order), courses and pools."""

    exercises: dict[str, dict[str, Any]] = field(default_factory=dict)
    courses: list[Course] = field(default_factory=list)
    pools: dict[str, list[str]] = field(default_factory=dict)
    #: Where the content came from: ``files``, ``hello``, ``files+hello`` or ``empty``.
    source: str = "empty"
    problems: list[str] = field(default_factory=list)
    #: True when ``courses`` / ``pools`` came from a courses file (not derived).
    authored_courses: bool = False
    #: The authored exercise documents (what an inline ``start_exercise`` with course overrides is built from).
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: ``courses.json`` extras: ``gates`` (notices for items such as head-down folds), ``timing``, ``wall_poses``.
    gates: dict[str, Any] = field(default_factory=dict)
    timing: dict[str, Any] = field(default_factory=dict)
    wall_poses: list[dict[str, Any]] = field(default_factory=list)
    #: Exercises switched off by an administrator (``courses.json`` ``disabled``): left out of everything above.
    disabled: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ queries
    def info(self, exercise_id: str) -> dict[str, Any]:
        return self.exercises.get(str(exercise_id), {})

    def item_seconds(self, item: Mapping[str, Any]) -> float:
        """Nominal length of one course item, after its overrides (repetitions, hold_scale)."""
        info = self.info(str(item.get("exercise", "")))
        legs = [leg for leg in info.get("legs") or [] if isinstance(leg, Mapping)]
        if not legs:
            return float(info.get("seconds", 0.0) or 0.0)
        scale = float(item.get("hold_scale", 1.0) or 1.0)
        reps = int(item.get("repetitions", info.get("repetitions", 1)) or 1)
        one = sum(float(leg.get("seconds", 0.0)) * (scale if leg.get("kind") == "hold" else 1.0) for leg in legs)
        return one * max(1, reps)

    def course_seconds(self, course: Course) -> float:
        """Nominal course length: item lengths plus the transitions (courses.json ``timing``)."""
        transition = float(self.timing.get("transition_seconds", TRANSITION_S) or 0.0)
        turn = float(self.timing.get("turn_extra_seconds", TURN_EXTRA_S) or 0.0)
        total = 0.0
        for i, ex_id in enumerate(course.exercises):
            item = course.item(i)
            total += self.item_seconds(item) + transition
            if not self.info(ex_id).get("frontal", True):
                total += turn
            try:  # a rest longer than the result card (admin "rest_s") lengthens the course
                total += max(0.0, min(REST_MAX_S, float(item.get("rest_s") or 0.0)) - RESULT_CARD_S)
            except (TypeError, ValueError):
                pass
        return total

    def document_for(self, item: Mapping[str, Any]) -> dict[str, Any] | None:
        """The exercise document with the item's overrides applied, or None when the item has none (then the engine
        runs the exercise by id)."""
        ex_id = str(item.get("exercise", ""))
        reps = item.get("repetitions")
        scale = item.get("hold_scale")
        doc = self.documents.get(ex_id)
        if doc is None or (reps is None and scale is None):
            return None
        out = json.loads(json.dumps(doc))
        if reps is not None:
            out["repetitions"] = max(1, int(reps))
        if scale is not None:
            factor = max(0.1, float(scale))
            for entry in out.get("timeline") or []:
                if isinstance(entry, dict) and "hold" in entry and "seconds" in entry:
                    entry["seconds"] = round(max(2.0, float(entry["seconds"]) * factor), 2)
        return out

    def gate(self, item: Mapping[str, Any]) -> dict[str, Any]:
        """The notice of the item's gate (``{"title": {ko, en}, "notice": {ko, en}}``), {} when it has none."""
        name = str(item.get("gate", "") or "")
        spec = self.gates.get(name) if name else None
        if not isinstance(spec, Mapping):
            return {}
        return {"id": name, "title": _bi(spec.get("title")), "notice": _bi(spec.get("notice"))}

    def has(self, exercise_id: str) -> bool:
        return str(exercise_id) in self.exercises

    def ids(self) -> list[str]:
        return list(self.exercises)

    def to_list(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self.exercises.values()]

    def seconds(self, ids: Iterable[str]) -> float:
        return float(sum(float(self.info(i).get("seconds", 0.0) or 0.0) for i in ids))

    def item_of(self, course: Course | None, index: int) -> dict[str, Any]:
        return course.item(index) if course is not None else {}

    def course(self, course_id: str | None = None, preferred: Sequence[str] = ()) -> Course | None:
        """The course with ``course_id``; else the first of ``preferred`` that exists; else the default one."""
        by_id = {c.id: c for c in self.courses}
        if course_id and course_id in by_id:
            return by_id[course_id]
        for cid in preferred:
            if cid in by_id:
                return by_id[cid]
        return next((c for c in self.courses if c.default), self.courses[0] if self.courses else None)

    def offered(self, preferred: Sequence[str] = ()) -> list[Course]:
        """Courses offered on the menu: ``preferred`` ids in that order when given (content.default_course_ids),
        otherwise every walk-up course (``audience`` other than ``class``), the default one first."""
        if preferred:
            by_id = {c.id: c for c in self.courses}
            chosen = [by_id[c] for c in preferred if c in by_id]
            if chosen:
                return chosen
        walkup = [c for c in self.courses if c.audience != "class"] or list(self.courses)
        return sorted(walkup, key=lambda c: (not c.default,))

    def pool(self, role: str) -> list[str]:
        ids = [i for i in self.pools.get(role, []) if i in self.exercises]
        if ids:
            return ids
        if role in ("duel", "wall", "quiz"):
            return default_pool(self.exercises)
        return []


# ------------------------------------------------------------------------------------------------------- compiling
_CACHE: dict[tuple[str, int, int], tuple[Any, Any]] = {}
_CACHE_LOCK = threading.Lock()


def compile_file(path: Path) -> tuple[Any, Any]:
    """``(Exercise, CompiledExercise)`` of one file, compiled for the nominal camera; cached per file version.

    Raises whatever the loader / compiler raises (the caller records it as a problem)."""
    st = path.stat()
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    from ...posekit import compile_exercise, load_exercise, nominal_camera

    exercise = load_exercise(path)
    compiled = compile_exercise(exercise, nominal_camera())
    with _CACHE_LOCK:
        _CACHE[key] = (exercise, compiled)
    return exercise, compiled


def _spec(pose: Any) -> dict[str, Any]:
    from ...kinematics.anatomy import spec_from_pose

    return spec_from_pose(pose)


def _bi(value: Any) -> dict[str, str]:
    """A ``{ko, en}`` mapping from a mapping or a plain string."""
    if isinstance(value, Mapping):
        return {str(k): str(v) for k, v in value.items() if v is not None}
    if value is None:
        return {}
    return {"ko": str(value), "en": str(value)}


def _warning_codes(warnings: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for w in warnings or ():
        text = str(getattr(w, "code", "") or w)
        if text.startswith("[") and "]" in text:
            text = text[1:text.index("]")]
        out.append(text.split()[0] if text else "")
    return [w for w in out if w]


def info_from_compiled(compiled: Any, exercise: Any = None, builtin: bool = True) -> dict[str, Any]:
    """The exercise info of a :class:`~posekiosk.core.types.CompiledExercise` (and its authored :class:`Exercise`)."""
    cycle = list(compiled.cycle)
    keys: list[str] = []
    for leg in cycle:
        keys += [leg.start, leg.goal]
    keys += [k for k in compiled.poses if k not in keys]
    poses = {}
    for k in dict.fromkeys(keys):
        if k in compiled.poses:
            try:
                poses[k] = _spec(compiled.poses[k].pose)
            except Exception:  # noqa: BLE001 - a pose that cannot be written as a spec is left out of the coach
                _log.debug("pose %s/%s has no spec form", compiled.id, k, exc_info=True)
    facing_deg = math.degrees(float(compiled.facing))
    facing_deg = (facing_deg + 180.0) % 360.0 - 180.0
    span = getattr(compiled, "facing_range", None) or (compiled.facing, compiled.facing)

    def leg_facing(leg: Any) -> tuple[float, list[float]]:
        """The heading planned for one leg (degrees; the leg's own where the plan turns the visitor between the
        sides, else the exercise's) - the rows of the engine's ``start_exercise`` reply (APP_CONTRACT 7.F)."""
        f = getattr(leg, "facing", None)
        r = getattr(leg, "facing_range", None)
        f = compiled.facing if f is None else f
        r = span if r is None else r
        return (round((math.degrees(float(f)) + 180.0) % 360.0 - 180.0, 1),
                [round(math.degrees(float(v)), 1) for v in r])

    legs = []
    for leg in cycle:
        f_deg, f_range = leg_facing(leg)
        legs.append({"kind": leg.kind, "start": leg.start, "goal": leg.goal, "seconds": round(float(leg.seconds), 3),
                     "side": leg.side, "returning": bool(leg.returning), "facing_deg": f_deg,
                     "facing_range_deg": f_range})
    reps = max(1, int(compiled.repetitions))
    seconds = sum(float(leg.seconds) for leg in cycle) * reps
    category = str(getattr(compiled, "category", "") or "full")
    info: dict[str, Any] = {
        "id": compiled.id, "name": _bi(compiled.name), "about": _bi(compiled.about), "category": category,
        "region": REGION_OF_CATEGORY.get(category, "full"), "difficulty": int(getattr(compiled, "difficulty", 1) or 1),
        "roles": [], "poses": poses, "legs": legs, "repetitions": reps,
        "sides": str(getattr(exercise, "sides", "none") or "none") if exercise is not None else _sides_of(legs),
        "facing": str(getattr(exercise, "facing", "auto") or "auto") if exercise is not None else "auto",
        "facingDeg": round(facing_deg, 1), "frontal": abs(facing_deg) <= FRONT_DEG,
        "seconds": round(seconds, 1), "minutes": round(seconds / 60.0, 1),
        "cues": {str(k): _bi(v) for k, v in (getattr(compiled, "cues", None) or {}).items()},
        "labels": {}, "warnings": _warning_codes(getattr(compiled, "warnings", [])), "builtin": bool(builtin),
    }
    if exercise is not None:
        info["labels"] = {k: _bi(kf.label) for k, kf in exercise.keyframes.items() if getattr(kf, "label", None)}
    info.update(_demos(legs))
    info["turns"] = turns_between_sides(legs)
    return with_shape(info)


def turns_between_sides(legs: Sequence[Mapping[str, Any]]) -> bool:
    """The plan turns the visitor between the sides: the legs' planned facings differ (by more than 20 degrees)."""
    facings = [float(leg["facing_deg"]) for leg in legs if isinstance(leg, Mapping) and leg.get("facing_deg") is not None]
    return bool(facings) and max(facings) - min(facings) > 20.0


def _sides_of(legs: Sequence[Mapping[str, Any]]) -> str:
    sides = {str(leg.get("side", "none")) for leg in legs}
    return "alternate" if {"left", "right"} <= sides else "none"


def _demos(legs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The coach's demonstration path: the first forward move (overall and per side)."""
    demo: dict[str, Any] = {}
    side_demo: dict[str, dict[str, str]] = {}
    for leg in legs:
        if leg.get("kind") != "move" or leg.get("returning"):
            continue
        path = {"from": str(leg["start"]), "to": str(leg["goal"])}
        demo = demo or path
        side_demo.setdefault(str(leg.get("side", "none")), path)
    if not demo:  # holds only: show the held pose
        held = next((leg for leg in legs if leg.get("kind") == "hold"), None)
        if held is not None:
            demo = {"from": str(held["start"]), "to": str(held["goal"])}
            side_demo[str(held.get("side", "none"))] = demo
    return {"demo": demo, "sideDemo": side_demo}


# --------------------------------------------------------------------------------------------------------- pose shape
_ASPECT_CACHE: dict[str, float] = {}
_ASPECT_LOCK = threading.Lock()


def pose_aspect(spec: Mapping[str, Any] | None, facing_deg: float = 0.0) -> float:
    """Width / height of a pose seen from the camera: the coach figure's solids (limbs with their thickness, torso,
    head, hands and feet; :func:`posekiosk.app.render.mannequin_geo.solids`) of the pose at unit stature, turned by
    ``facing_deg`` (+ = toward the visitor's own left). About 0.3 standing with the arms down, about 1 in a T pose.
    0.0 when the pose cannot be built."""
    key = json.dumps([spec or {}, round(float(facing_deg), 1)], sort_keys=True, default=str)
    with _ASPECT_LOCK:
        hit = _ASPECT_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        import numpy as np

        from ...kinematics.anatomy import pose_from_spec
        from ...kinematics.fk import grounded_joints
        from ..render.mannequin_geo import solids

        joints, _rot, landmarks = grounded_joints(pose_from_spec(dict(spec or {})).quat)
        sol = solids(np.asarray(joints, np.float32), np.asarray(landmarks, np.float32))
        a = math.radians(float(facing_deg))
        turn = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]],
                        dtype=np.float32)
        pts = [sol.tube_a, sol.tube_b, sol.loft_centre]
        rad = [sol.tube_ra, sol.tube_rb, np.maximum(sol.loft_a, np.maximum(sol.loft_bp, sol.loft_bn))]
        xs, ys = [], []
        for p, r in zip(pts, rad):
            q = np.asarray(p, np.float32) @ turn.T
            xs += [q[:, 0] - r, q[:, 0] + r]
            ys += [q[:, 1] - r, q[:, 1] + r]
        x, y = np.concatenate(xs), np.concatenate(ys)
        width, height = float(x.max() - x.min()), float(y.max() - y.min())
        aspect = round(width / height, 3) if height > 1e-6 and math.isfinite(width / height) else 0.0
    except Exception:  # noqa: BLE001 - a pose the figure cannot build has no shape; callers fall back to columns
        _log.debug("pose aspect unavailable", exc_info=True)
        aspect = 0.0
    with _ASPECT_LOCK:
        if len(_ASPECT_CACHE) > 512:
            _ASPECT_CACHE.clear()
        _ASPECT_CACHE[key] = aspect
    return aspect


def goal_aspect(info: Mapping[str, Any]) -> float:
    """The widest frontal aspect among an exercise's goal poses (the poses its legs move to or hold), at its facing:
    what a two-player screen must fit side by side."""
    poses = info.get("poses") if isinstance(info.get("poses"), Mapping) else {}
    goals = [str(leg.get("goal")) for leg in info.get("legs") or [] if isinstance(leg, Mapping) and leg.get("goal")]
    keys = [k for k in dict.fromkeys(goals) if k in poses] or [k for k in poses if k != "neutral"]
    facing = float(info.get("facingDeg", 0.0) or 0.0)
    return max((pose_aspect(poses[k], facing) for k in keys), default=0.0)


def split_for(aspect: float) -> str:
    """The two-player layout for a goal pose of this frontal aspect: ``rows`` when wide (arms out), else ``columns``."""
    return "rows" if float(aspect or 0.0) > WIDE_ASPECT else "columns"


def with_shape(info: dict[str, Any]) -> dict[str, Any]:
    """Add ``aspect`` (:func:`goal_aspect`) and ``split`` (:func:`split_for`) to an exercise info (in place)."""
    if "aspect" not in info:
        info["aspect"] = goal_aspect(info)
    info["split"] = split_for(info["aspect"])
    return info


def info_from_document(doc: Mapping[str, Any], builtin: bool = True) -> dict[str, Any]:
    """A best-effort info straight from an exercise document (no compiler): used only when compiling failed."""
    from ...kinematics.anatomy import mirror_spec

    ex_id = str(doc.get("id", ""))
    keyframes = doc.get("keyframes") if isinstance(doc.get("keyframes"), Mapping) else {}
    poses: dict[str, Any] = {}
    for key, kf in keyframes.items():
        spec = dict(kf.get("pose") or {}) if isinstance(kf, Mapping) else {}
        parent = kf.get("inherit") if isinstance(kf, Mapping) else None
        if parent and isinstance(keyframes.get(parent), Mapping):
            spec = {**dict(keyframes[parent].get("pose") or {}), **spec}
        poses[str(key)] = spec
    sides = str(doc.get("sides", "none") or "none")
    drafts: list[dict[str, Any]] = []
    prev_start = None
    for entry in doc.get("timeline") or []:
        if not isinstance(entry, Mapping):
            continue
        seconds = float(entry.get("seconds", 1.0) or 1.0)
        if "move" in entry and isinstance(entry["move"], Sequence) and len(entry["move"]) == 2:
            a, b = (str(k) for k in entry["move"])
            drafts.append({"kind": "move", "start": a, "goal": b, "seconds": seconds, "returning": False})
            prev_start = a
        elif "hold" in entry:
            k = str(entry["hold"])
            drafts.append({"kind": "hold", "start": prev_start or k, "goal": k, "seconds": seconds,
                           "returning": False})
    home = drafts[0]["start"] if drafts else ""
    for d in drafts:
        d["returning"] = d["kind"] == "move" and d["goal"] == home
    legs: list[dict[str, Any]] = []
    if sides in ("alternate", "left_then_right"):
        legs += [dict(d, side="left") for d in drafts]
        for d in drafts:
            m = {k: (k if k == home else f"{k}~m") for k in (d["start"], d["goal"])}
            legs.append(dict(d, side="right", start=m[d["start"]], goal=m[d["goal"]]))
        for key in list(poses):
            if key != home:
                poses[f"{key}~m"] = mirror_spec(poses[key])
    else:
        legs = [dict(d, side="none") for d in drafts]
    reps = max(1, int(doc.get("repetitions", 1) or 1))
    seconds = sum(float(leg["seconds"]) for leg in legs) * reps
    category = str(doc.get("category", "full") or "full")
    facing = str(doc.get("facing", "auto") or "auto")
    facing_deg = {"left": 90.0, "right": -90.0, "back": 180.0}.get(facing, 0.0)
    cues = doc.get("cues") if isinstance(doc.get("cues"), Mapping) else {}
    info = {
        "id": ex_id, "name": _bi(doc.get("name")), "about": _bi(doc.get("about")), "category": category,
        "region": REGION_OF_CATEGORY.get(category, "full"), "difficulty": int(doc.get("difficulty", 1) or 1),
        "roles": [], "poses": poses, "legs": legs, "repetitions": reps, "sides": sides, "facing": facing,
        "facingDeg": facing_deg, "frontal": abs(facing_deg) <= FRONT_DEG, "seconds": round(seconds, 1),
        "minutes": round(seconds / 60.0, 1), "cues": {str(k): _bi(v) for k, v in cues.items()},
        "labels": {str(k): _bi(kf.get("label")) for k, kf in keyframes.items()
                   if isinstance(kf, Mapping) and kf.get("label")},
        "warnings": ["not_compiled"], "builtin": bool(builtin),
    }
    info.update(_demos(legs))
    info["turns"] = False
    return with_shape(info)


# ------------------------------------------------------------------------------------------------------------ courses
def _ids(items: Any) -> list[str]:
    """Exercise ids from a list of ids / ``{"id" | "exercise" | "exercise_id": id}`` entries (``id#key`` -> id)."""
    out: list[str] = []
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        return out
    for item in items:
        if isinstance(item, Mapping):
            item = item.get("id") or item.get("exercise") or item.get("exercise_id") or ""
        text = str(item or "").strip()
        if text:
            out.append(text.split("#", 1)[0])
    return out


_ITEM_KEYS = ("repetitions", "hold_scale", "gate", "rest_s")


def _items(raw: Any) -> list[dict[str, Any]]:
    """Course items with their overrides: ``[{"exercise": id, "repetitions"?, "hold_scale"?, "gate"?}]``."""
    out: list[dict[str, Any]] = []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return out
    for entry in raw:
        ids = _ids([entry])
        if not ids:
            continue
        item: dict[str, Any] = {"exercise": ids[0]}
        if isinstance(entry, Mapping):
            for key in _ITEM_KEYS:
                if entry.get(key) is not None:
                    item[key] = entry[key]
        out.append(item)
    return out


def _course_entry(cid: str, entry: Any, position: int) -> Course | None:
    if isinstance(entry, Mapping):
        raw = None
        for key in ("exercises", "items", "sequence", "steps", "ids"):
            if key in entry:
                raw = entry[key]
                break
        items = _items(raw)
        name = _bi(entry.get("name") or entry.get("title") or cid)
        budget = entry.get("budget_seconds")
        return Course(id=str(entry.get("id") or cid or f"course{position + 1}"), name=name,
                      exercises=[i["exercise"] for i in items], items=items,
                      about=_bi(entry.get("about") or entry.get("description")), default=bool(entry.get("default")),
                      audience=str(entry.get("audience", "walkup") or "walkup"),
                      budget_s=float(budget) if isinstance(budget, (int, float)) else None)
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        items = _items(entry)
        return Course(id=cid or f"course{position + 1}", name=_bi(cid or f"course {position + 1}"),
                      exercises=[i["exercise"] for i in items], items=items)
    return None


def _pose_ref(entry: Any) -> dict[str, Any] | None:
    """A Pose Wall pose: ``"exercise#key"`` or ``{"exercise", "key", "mirror"?}`` -> ``{exercise, key, mirror}``."""
    if isinstance(entry, str):
        ex_id, _, key = entry.partition("#")
        return {"exercise": ex_id.strip(), "key": key.strip(), "mirror": False} if ex_id.strip() else None
    if isinstance(entry, Mapping) and entry.get("exercise"):
        return {"exercise": str(entry["exercise"]), "key": str(entry.get("key", "") or ""),
                "mirror": bool(entry.get("mirror", False))}
    return None


def _gate_policy(gates: Mapping[str, Any], gate: str, audience: str) -> str:
    """What a course of ``audience`` does with an item behind ``gate``: ``skip`` or ``ask`` (show the notice)."""
    spec = gates.get(gate) if gate else None
    if not isinstance(spec, Mapping):
        return "ask"
    return str(spec.get(audience) or spec.get("walkup" if audience != "class" else "class") or "ask")


def parse_courses(doc: Any, known: Iterable[str] | None = None) -> tuple[list[Course], dict[str, list[str]], list[str]]:
    """Courses and pools from a ``courses.json`` document. Returns ``(courses, pools, problems)``.

    Accepted: ``{"courses": [entry] | {id: entry}, "duel": [...], "wall": [...], "quiz": [...], "pools": {...},
    "default": id}`` or a bare list of entries; an entry is ``{"id", "name", "about", "exercises" | "items" | ...,
    "default"}`` or a list of ids. Unknown exercise ids are dropped (reported), empty courses are skipped.
    """
    problems: list[str] = []
    known_set = set(known) if known is not None else None
    raw: list[Course] = []
    pools: dict[str, list[str]] = {}
    default_id = ""
    entries: Any = doc
    if isinstance(doc, Mapping):
        entries = doc.get("courses", [])
        for role in POOL_ROLES:
            src = doc.get(role)
            if src is None and isinstance(doc.get("pools"), Mapping):
                src = doc["pools"].get(role)
            if src is not None:
                pools[role] = _ids(src)
        d = doc.get("default") or doc.get("default_course")
        if isinstance(d, str):
            default_id = d
        elif isinstance(d, (list, tuple)):
            raw.append(Course(id="default", name=_bi({"ko": "기본 코스", "en": "Basic course"}), exercises=_ids(d),
                              default=True))
    if isinstance(entries, Mapping):
        items = list(entries.items())
    elif isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
        items = [("", e) for e in entries]
    else:
        items = []
    for i, (cid, entry) in enumerate(items):
        course = _course_entry(str(cid), entry, i)
        if course is not None:
            raw.append(course)
    gates = doc.get("gates") if isinstance(doc, Mapping) and isinstance(doc.get("gates"), Mapping) else {}
    courses: list[Course] = []
    seen: set[str] = set()
    for course in raw:
        if course.id in seen:
            problems.append(f"course {course.id!r} is listed twice; the first one is used")
            continue
        seen.add(course.id)
        items = course.items or [{"exercise": i} for i in course.exercises]
        if known_set is not None:
            missing = [i["exercise"] for i in items if i["exercise"] not in known_set]
            if missing:
                problems.append(f"course {course.id!r}: unknown exercise(s) {', '.join(missing)}")
            items = [i for i in items if i["exercise"] in known_set]
        # gated items (e.g. head-down folds): a walk-up course leaves them out when the gate says so
        items = [i for i in items if not i.get("gate")
                 or _gate_policy(gates, str(i["gate"]), course.audience) != "skip"]
        kept: list[dict[str, Any]] = []
        for i in items:  # an exercise appears once per course
            if all(k["exercise"] != i["exercise"] for k in kept):
                kept.append(i)
        course.items = kept
        course.exercises = [i["exercise"] for i in kept]
        if course.exercises:
            courses.append(course)
    if default_id:
        for c in courses:
            c.default = c.id == default_id
    if courses and not any(c.default for c in courses):
        courses[0].default = True
    if known_set is not None:
        for role, ids in pools.items():
            missing = [i for i in ids if i not in known_set]
            if missing:
                problems.append(f"{role} pool: unknown exercise(s) {', '.join(missing)}")
            pools[role] = list(dict.fromkeys(i for i in ids if i in known_set))
    return courses, pools, problems


def default_pool(exercises: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Front-observable upper-body and trunk exercises of difficulty 1-3 (duel / wall content when no pool is
    authored): walk-up content stays away from one-leg balance, folds and lunges (PROJECT_CONTEXT 7.7)."""
    ids = [i for i, e in exercises.items() if e.get("frontal", True) and int(e.get("difficulty", 1) or 1) <= 3
           and e.get("region") not in ("balance", "legs")]
    return ids or list(exercises)[:4]


def fallback_course(exercises: Mapping[str, Mapping[str, Any]], target_s: float = COURSE_TARGET_S) -> Course | None:
    """About four minutes of front-observable exercises, from the neck down, easiest first."""
    if not exercises:
        return None
    order = {r: i for i, r in enumerate(REGION_ORDER)}
    ranked = sorted(exercises.values(), key=lambda e: (not e.get("frontal", True), order.get(e.get("region"), 99),
                                                       int(e.get("difficulty", 1) or 1), str(e.get("id"))))
    chosen: list[str] = []
    total = 0.0
    for e in ranked:
        seconds = float(e.get("seconds", 40.0) or 40.0)
        if len(chosen) >= COURSE_MIN_ITEMS and (total + seconds > target_s or len(chosen) >= COURSE_MAX_ITEMS):
            break
        chosen.append(str(e["id"]))
        total += seconds
    if not chosen:
        return None
    # present them in body order rather than by observability
    chosen.sort(key=lambda i: (order.get(exercises[i].get("region"), 99), int(exercises[i].get("difficulty", 1) or 1)))
    return Course(id="auto", name={"ko": "오늘의 스트레칭", "en": "Today's stretch"}, exercises=chosen, default=True)


def assign_roles(lib: Library) -> None:
    """``roles`` of every info from the courses and pools."""
    in_course = {i for c in lib.courses for i in c.exercises}
    for ex_id, info in lib.exercises.items():
        roles = []
        if ex_id in in_course:
            roles.append("course")
        for role in POOL_ROLES:
            if ex_id in lib.pool(role):
                roles.append(role)
        info["roles"] = roles


# ------------------------------------------------------------------------------------------------------------ loading
def library_dirs(project_root: Path | None = None, data_root: Path | None = None) -> list[Path]:
    """Built-in folder first, then the administrator's folder under the data root."""
    root = project_root or Path(__file__).resolve().parents[3]
    dirs = [root / "library"]
    if data_root is not None:
        dirs.append(Path(data_root) / "library")
    return dirs


def scan(dirs: Sequence[Path]) -> tuple[dict[str, tuple[Path, bool]], list[tuple[Path, Any]], list[str]]:
    """Exercise files by id (later folders win) and the courses documents found, in folder order."""
    files: dict[str, tuple[Path, bool]] = {}
    courses: list[tuple[Path, Any]] = []
    problems: list[str] = []
    for i, d in enumerate(dirs):
        try:
            if not d.is_dir():
                continue
            paths = sorted(d.glob("*" + EXERCISE_SUFFIX))
        except OSError as exc:
            problems.append(f"{d}: {exc}")
            continue
        for path in paths:
            ex_id = path.name[: -len(EXERCISE_SUFFIX)]
            files[ex_id] = (path, i == 0)
        cpath = d / COURSES_FILE
        if cpath.is_file():
            try:
                courses.append((cpath, json.loads(cpath.read_text(encoding="utf-8"))))
            except (OSError, ValueError) as exc:
                problems.append(f"{cpath.name}: {exc}")
    return files, courses, problems


def load_library(dirs: Sequence[Path], compile_exercises: bool = True) -> Library:
    """Read and compile every exercise file and the courses documents of ``dirs``.

    Never raises: broken files are listed in ``problems`` and left out (or described from the document alone when
    only the compiler failed).
    """
    files, course_docs, problems = scan(dirs)
    exercises: dict[str, dict[str, Any]] = {}
    documents: dict[str, dict[str, Any]] = {}
    for _ex_id, (path, builtin) in files.items():
        info = None
        doc: Any = None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"{path.name}: {exc}")
        if compile_exercises and doc is not None:
            try:
                exercise, compiled = compile_file(path)
                info = info_from_compiled(compiled, exercise, builtin)
            except Exception as exc:  # noqa: BLE001 - one broken file must not take the library down
                problems.append(f"{path.name}: {str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__}")
        if info is None and isinstance(doc, Mapping) and doc.get("id") and doc.get("timeline"):
            info = info_from_document(doc, builtin)
        if info is not None and info.get("id"):
            exercises[str(info["id"])] = info
            if isinstance(doc, Mapping):
                documents[str(info["id"])] = dict(doc)
    lib = Library(exercises=exercises, source="files" if exercises else "empty", problems=problems,
                  documents=documents)
    _apply_courses(lib, course_docs)
    return lib


def disabled_ids(course_docs: Sequence[tuple[Path, Any]]) -> set[str]:
    """Exercises an administrator switched off (``courses.json`` ``"disabled"``, APP_CONTRACT 7.2): the list of the
    last folder that has one (the user library over the built-in one)."""
    out: set[str] = set()
    for _path, doc in course_docs:
        if isinstance(doc, Mapping) and isinstance(doc.get("disabled"), list):
            out = set(_ids(doc["disabled"]))
    return out


def _apply_courses(lib: Library, course_docs: Sequence[tuple[Path, Any]]) -> None:
    merged: dict[str, Course] = {}
    pools: dict[str, list[str]] = {}
    # Switched-off exercises leave the visitor library altogether: no course, pool, fallback, quiz or wall pose.
    off = disabled_ids(course_docs)
    lib.disabled = sorted(off)
    for ex_id in off:
        lib.exercises.pop(ex_id, None)
        lib.documents.pop(ex_id, None)
    known = set(lib.exercises) | off  # an "unknown exercise" that is merely switched off is not a problem
    for path, doc in course_docs:
        courses, doc_pools, problems = parse_courses(doc, known)
        lib.problems += [f"{path.name}: {p}" for p in problems]
        for c in courses:
            if off:
                c.items = [i for i in (c.items or [{"exercise": e} for e in c.exercises]) if i["exercise"] not in off]
                c.exercises = [i["exercise"] for i in c.items]
            if c.exercises:
                merged[c.id] = c
        pools.update({k: [i for i in v if i not in off] for k, v in doc_pools.items() if v})
        if isinstance(doc, Mapping):
            if isinstance(doc.get("gates"), Mapping):
                lib.gates.update({str(k): v for k, v in doc["gates"].items()})
            if isinstance(doc.get("timing"), Mapping):
                lib.timing.update(doc["timing"])
            poses = doc.get("wall_poses")
            if isinstance(poses, list):
                lib.wall_poses = [p for p in (_pose_ref(entry) for entry in poses)
                                  if p is not None and p["exercise"] in lib.exercises]
    if merged:
        lib.courses = list(merged.values())
        if not any(c.default for c in lib.courses):
            lib.courses[0].default = True
        elif sum(c.default for c in lib.courses) > 1:  # a user file may name its own default
            last = [c for c in lib.courses if c.default][-1]
            for c in lib.courses:
                c.default = c is last
        lib.authored_courses = True
    elif lib.exercises:
        auto = fallback_course(lib.exercises)
        lib.courses = [auto] if auto is not None else []
    lib.pools = pools
    assign_roles(lib)


def from_hello(hello: Mapping[str, Any]) -> Library:
    """A library from the engine's ``hello``: full infos from the simulator, ids and names from the engine."""
    exercises: dict[str, dict[str, Any]] = {}
    for e in hello.get("exercises") or []:
        if isinstance(e, Mapping) and e.get("id"):
            info = dict(e)
            info.setdefault("region", REGION_OF_CATEGORY.get(str(info.get("category", "")), info.get("region", "full")))
            info.setdefault("category", info.get("region", "full"))
            info.setdefault("difficulty", 1)
            info.setdefault("roles", [])
            info.setdefault("poses", {})
            info.setdefault("legs", [])
            info.setdefault("repetitions", 1)
            facing = info.get("facingDeg", {"left": 90.0, "right": -90.0, "back": 180.0}.get(str(info.get("facing")), 0.0))
            info.setdefault("facingDeg", float(facing))
            info.setdefault("frontal", abs(float(info["facingDeg"])) <= FRONT_DEG)
            seconds = info.get("seconds")
            if seconds is None:
                seconds = sum(float(leg.get("seconds", 0.0)) for leg in info["legs"] if isinstance(leg, Mapping))
                seconds *= max(1, int(info.get("repetitions", 1) or 1))
                info["seconds"] = round(seconds, 1)
            info.setdefault("minutes", round(float(info["seconds"]) / 60.0, 1))
            info.setdefault("cues", {})
            info.setdefault("labels", {})
            if "demo" not in info:
                info.update(_demos(info["legs"]))
            info.setdefault("turns", turns_between_sides(info["legs"]))
            exercises[str(info["id"])] = with_shape(info)
    for e in hello.get("library") or []:  # the engine: ids, names, categories only
        if isinstance(e, Mapping) and e.get("id") and str(e["id"]) not in exercises and not e.get("error"):
            category = str(e.get("category", "full") or "full")
            exercises[str(e["id"])] = {
                "id": str(e["id"]), "name": _bi(e.get("name")), "about": {}, "category": category,
                "region": REGION_OF_CATEGORY.get(category, "full"), "difficulty": int(e.get("difficulty", 1) or 1),
                "roles": [], "poses": {}, "legs": [], "repetitions": 1, "sides": "none",
                "facing": str(e.get("facing", "auto")), "facingDeg": 0.0, "frontal": True, "seconds": 40.0,
                "minutes": 0.7, "cues": {}, "labels": {}, "demo": {}, "sideDemo": {}, "warnings": ["no_file"],
                "builtin": bool(e.get("builtin", True)), "turns": False, "aspect": 0.0, "split": "columns",
            }
    lib = Library(exercises=exercises, source="hello" if exercises else "empty")
    docs: list[tuple[Path, Any]] = []
    if hello.get("courses"):
        docs.append((Path(COURSES_FILE), hello["courses"]))
    _apply_courses(lib, docs)
    _apply_hello_lists(lib, hello)
    return lib


def _apply_hello_lists(lib: Library, hello: Mapping[str, Any]) -> None:
    """The simulator's / old engines' plain ``course`` / ``duel`` / ``wall`` lists, where nothing better exists."""
    course = [i for i in _ids(hello.get("course") or []) if i in lib.exercises]
    if course and not lib.authored_courses:
        lib.courses = [Course(id="engine", name={"ko": "오늘의 스트레칭", "en": "Today's stretch"}, exercises=course,
                              default=True)]
    for role in ("duel", "wall"):
        ids = [i for i in _ids(hello.get(role) or []) if i in lib.exercises]
        if ids and not lib.pools.get(role):
            lib.pools[role] = ids
    assign_roles(lib)


def merge(files: Library, hello: Mapping[str, Any] | None) -> Library:
    """The library the flow uses: exercise files first, ``hello`` for whatever the files do not provide.

    A simulator ``hello`` that names its own ``course`` (a short tour) overrides the course (``scenario`` set); a real
    engine's lists only fill gaps.
    """
    if not hello:
        return files
    from_engine = from_hello(hello)
    if not files.exercises:
        return from_engine
    out = Library(exercises={k: dict(v) for k, v in files.exercises.items()}, courses=list(files.courses),
                  pools={k: list(v) for k, v in files.pools.items()}, source="files+hello",
                  problems=list(files.problems), authored_courses=files.authored_courses,
                  documents=files.documents, gates=dict(files.gates), timing=dict(files.timing),
                  wall_poses=list(files.wall_poses), disabled=list(files.disabled))
    off = set(files.disabled)
    for ex_id, info in from_engine.exercises.items():
        if ex_id not in out.exercises and ex_id not in off:  # the engine lists switched-off files too
            out.exercises[ex_id] = info
    scenario_course = [i for i in _ids(hello.get("course") or []) if i in out.exercises]
    if hello.get("simulated") and hello.get("scenario") and scenario_course and not out.authored_courses:
        out.courses = [Course(id="scenario", name={"ko": "오늘의 스트레칭", "en": "Today's stretch"},
                              exercises=scenario_course, default=True)]
    elif not out.authored_courses and from_engine.authored_courses:
        out.courses, out.authored_courses = from_engine.courses, True
    for role, ids in from_engine.pools.items():
        if ids and not out.pools.get(role):
            out.pools[role] = [i for i in ids if i in out.exercises]
    if not out.courses:
        auto = fallback_course(out.exercises)
        out.courses = [auto] if auto is not None else []
    assign_roles(out)
    return out


def describe(lib: Library) -> str:
    """One log line about the library."""
    course = lib.course()
    return (f"{len(lib.exercises)} exercises from {lib.source}, {len(lib.courses)} course(s)"
            f"{f' (default {course.id}: {len(course.exercises)} items, {lib.course_seconds(course):.0f} s)' if course else ''}"
            f", duel {len(lib.pool('duel'))}, wall {len(lib.pool('wall'))}"
            f"{f', {len(lib.problems)} problem(s)' if lib.problems else ''}")


def env_library_dirs() -> list[Path] | None:
    """``POSEKIOSK_LIBRARY_DIRS`` (os.pathsep-separated) overrides the folders (tests)."""
    raw = os.environ.get("POSEKIOSK_LIBRARY_DIRS")
    if not raw:
        return None
    return [Path(p) for p in raw.split(os.pathsep) if p.strip()]


__all__ = [
    "REGION_OF_CATEGORY", "REGION_ORDER", "FRONT_DEG", "COURSE_TARGET_S", "WIDE_ASPECT", "Course", "Library",
    "compile_file", "info_from_compiled", "info_from_document", "parse_courses", "disabled_ids", "default_pool",
    "fallback_course", "assign_roles", "pose_aspect", "goal_aspect", "split_for", "with_shape", "turns_between_sides",
    "library_dirs", "scan", "load_library", "from_hello", "merge", "describe", "env_library_dirs",
]
