"""The compile report of the Pose Studio (pure Python; no Qt).

UI_DESIGN section 8 "Compile report": recommended facing with a top-view arrow, a bar per active element showing how
well the camera will see it from that facing, the compiler's warnings in plain language with a "show me" that selects
the joint concerned, and an estimated difficulty.

The input is the reply to the engine command ``preview_exercise {exercise}`` (the engine compiles against the
calibrated camera; the simulator answers the same command), or - when no engine is reachable - the same reply built
here from :func:`posekiosk.posekit.compiler.compile_report` with the nominal kiosk camera (:func:`local_preview`).
Reply layout (``posekiosk.engine.pipeline._cmd_preview_exercise``)::

    {"compiled": {"id", "facing_deg", "facing_range_deg": [lo, hi], "legs": [{kind, start, goal, seconds, side}],
                  "poses": [keys], "repetitions", "pass_score"},
     "warnings": [{"code", "ko", "en", "key", "start", "goal"}],
     "view": ViewPlan as JSON (headings, omega, facing_index, legs: [LegView as JSON]),
     "camera": CameraModel.to_dict()}
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...core.skeleton_def import SEGMENT_NAMES
from ...kinematics.limits import limit_violations
from ...kinematics.poseops import is_identity_pose
from ...posekit.schema import source_key
from .document import DocState
from .manipulate import JOINT_HANDLE, LANDMARK_HANDLE, SEGMENT_HANDLE

#: An element is listed when its salience reaches this (weak elements would only clutter the bars).
MIN_SALIENCE = 0.2
MAX_ELEMENTS = 6


@dataclass(slots=True)
class Element:
    name: str  #: segment name or relation label
    kind: str  #: "segment" | "relation"
    seen: float  #: 0..1 how well the camera sees it move from the recommended facing (vis x seen share)
    salience: float  #: 0..1 how much the move asks of it
    handle: str  #: stage handle that shows it ("" if none)
    a: str = ""  #: relation landmarks (when known)
    b: str = ""


@dataclass(slots=True)
class Part:
    """A body part a warning is about: a scoring segment, a relation between two landmarks, or a joint."""

    kind: str  #: "segment" | "relation" | "joint"
    name: str  #: segment / joint name, or the relation's label
    a: str = ""  #: relation landmarks
    b: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "name": self.name, "a": self.a, "b": self.b}


@dataclass(slots=True)
class Warning_:
    """One compiler finding, structured so the studio can say it in plain words (``studio.warn.<variant>``); ``ko`` /
    ``en`` keep the compiler's own technical sentence as a fallback."""

    code: str
    ko: str
    en: str
    key: str  #: authored keyframe concerned ("" if none)
    beat: int  #: beat to select for "show me" (-1 = none)
    handle: str  #: handle to select ("" = none)
    variant: str = ""  #: code, or a more specific form (``indistinguishable_hidden``)
    parts: list[Part] = field(default_factory=list)
    mirrored: bool = False  #: found on the generated right side (shown on its authored twin)


@dataclass(slots=True)
class Report:
    """What the report panel shows."""

    ok: bool
    error: str = ""
    facing_deg: float = 0.0
    range_deg: tuple[float, float] = (-30.0, 30.0)
    headings_deg: list[float] = field(default_factory=list)
    omega: list[float] = field(default_factory=list)  #: observability per heading, 0..1 (normalised to the max)
    elements: list[Element] = field(default_factory=list)
    warnings: list[Warning_] = field(default_factory=list)
    #: every relation the compiler found in the authored key poses: ``(label, a, b)`` (a / b empty when unknown)
    relations: list[tuple[str, str, str]] = field(default_factory=list)
    difficulty: int = 1
    legs: int = 0
    nominal_camera: bool = False  #: compiled locally against the nominal camera (no engine / no calibration)
    best_deg: float = 0.0  #: the heading the camera sees best (differs from ``facing_deg`` for an authored facing)
    camera_height_m: float = 1.9  #: the camera the report was compiled for
    camera_pitch_deg: float = 20.0


# ================================================================================================= reply -> model
def _arr(value: Any, default: float = 0.0) -> np.ndarray:
    """JSON list (possibly nested, possibly with nulls) -> float64 array."""
    def clean(v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if v is None:
            return default
        if isinstance(v, bool):
            return float(v)
        try:
            f = float(v)
        except (TypeError, ValueError):
            return default
        return f if math.isfinite(f) else default
    return np.asarray(clean(value if value is not None else []), dtype=np.float64)


def _beat_of(state: DocState, key: str, prefer_late: bool = True) -> int:
    """The beat that shows authored key ``key`` (generated keys map to their source; ``~rest`` to beat 0)."""
    src = source_key(key) if key else ""
    if not src or src.startswith("~"):
        return 0 if src else -1
    hits = [i for i, b in enumerate(state.beats) if b.key == src]
    if not hits:
        return -1
    if prefer_late:
        later = [i for i in hits if i > 0]
        return later[0] if later else hits[0]
    return hits[0]


def _is_return_leg(state: DocState, goal: str) -> bool:
    src = source_key(goal)
    if src.startswith("~"):
        return True
    if state.beats and src == state.beats[0].key:
        return True
    try:
        return is_identity_pose(state.key_pose(src).quat, tol=1e-3)
    except KeyError:
        return False


def _relation_ends(state: DocState, label: str) -> tuple[str, str]:
    """Landmarks of a relation label: ``a-b`` itself, or the label of an authored entry (exercise or key-pose level)."""
    rels = state.scoring.relations
    if isinstance(rels, list):
        for r in rels:
            if r.label and r.label == label:
                return r.a, r.b
    for _key, kp in state.keys:
        for r in (kp.scoring.relations if kp.scoring is not None else None) or []:
            if r.label and r.label == label:
                return r.a, r.b
    parts = label.split("-")
    if len(parts) == 2 and all(p in LANDMARK_HANDLE or p.startswith(("l_", "r_")) for p in parts):
        return parts[0], parts[1]
    return "", ""


def build_report(reply: Mapping[str, Any] | None, state: DocState, *, nominal_camera: bool = False) -> Report:
    """The report model of a ``preview_exercise`` reply for the document ``state`` it was computed from."""
    if not reply:
        return Report(ok=False, error="empty")
    if "error" in reply and not reply.get("view"):
        return Report(ok=False, error=str(reply.get("error") or "error"))
    compiled = reply.get("compiled") or {}
    view = reply.get("view") or {}
    headings = _arr(view.get("headings"))
    omega = _arr(view.get("omega"))
    h = int(view.get("facing_index", 0) or 0)
    facing_deg = float(compiled.get("facing_deg", math.degrees(float(view.get("facing", 0.0) or 0.0))))
    rng = compiled.get("facing_range_deg") or [math.degrees(v) for v in (view.get("facing_range") or [-0.5, 0.5])]
    top = float(omega.max()) if omega.size else 1.0
    best = int(view.get("best_index", h) or 0)
    best_deg = math.degrees(float(headings[best])) if 0 <= best < headings.size else facing_deg
    cam = reply.get("camera") or {}
    rep = Report(
        ok=True, facing_deg=_wrap_deg(facing_deg), range_deg=(float(rng[0]), float(rng[1])),
        headings_deg=[round(math.degrees(float(v)), 2) for v in headings],
        omega=[round(float(v) / top, 4) if top > 1e-9 else 0.0 for v in omega],
        legs=len(compiled.get("legs") or []), nominal_camera=nominal_camera, best_deg=_wrap_deg(best_deg),
        camera_height_m=float(cam.get("height_m", 1.9) or 1.9), camera_pitch_deg=float(cam.get("pitch_deg", 20.0) or 0.0),
    )
    legs = [lv for lv in (view.get("legs") or []) if isinstance(lv, Mapping)]
    rep.elements = _elements(legs, state, h)
    seen_labels: dict[str, tuple[str, str, str]] = {}
    for lv in legs:
        if "~" in str(lv.get("goal", "")).replace("~rest", ""):
            continue  # the mirrored side repeats the authored relations with swapped names
        for label in lv.get("rel_labels") or []:
            label = str(label)
            if label not in seen_labels:
                a, b = _relation_ends(state, label)
                seen_labels[label] = (label, a, b)
    rep.relations = list(seen_labels.values())
    rep.warnings = [_warning(w, state, legs, h) for w in (reply.get("warnings") or []) if isinstance(w, Mapping)]
    rep.difficulty = estimate_difficulty(state, legs)
    return rep


def _elements(legs: Sequence[Mapping[str, Any]], state: DocState, h: int) -> list[Element]:
    best: dict[str, Element] = {}
    authored = [lv for lv in legs if "~" not in str(lv.get("goal", "")).replace("~rest", "")]
    forward = [lv for lv in authored if not _is_return_leg(state, str(lv.get("goal", "")))] or authored
    for lv in forward:
        active = _arr(lv.get("active")).astype(bool)
        sal = _arr(lv.get("salience"))
        vis = _arr(lv.get("vis"))
        seen = _arr(lv.get("seen"))
        if vis.ndim == 2 and 0 <= h < vis.shape[0]:
            for s in np.flatnonzero(active):
                if s >= len(SEGMENT_NAMES) or sal[s] < MIN_SALIENCE:
                    continue
                name = SEGMENT_NAMES[int(s)]
                value = float(np.clip(vis[h, s] * seen[h, s], 0.0, 1.0))
                cur = best.get(name)
                if cur is None or sal[s] > cur.salience:
                    best[name] = Element(name, "segment", round(value, 3), round(float(sal[s]), 3),
                                         SEGMENT_HANDLE.get(name, ""))
        labels = list(lv.get("rel_labels") or [])
        r_active = _arr(lv.get("rel_active")).astype(bool)
        r_sal = _arr(lv.get("rel_salience"))
        r_vis = _arr(lv.get("rel_vis"))
        r_seen = _arr(lv.get("rel_seen"))
        if labels and r_vis.ndim == 2 and 0 <= h < r_vis.shape[0]:
            for r, label in enumerate(labels):
                if r >= r_active.size or not r_active[r] or r_sal[r] < MIN_SALIENCE:
                    continue
                a, b = _relation_ends(state, str(label))
                value = float(np.clip(r_vis[h, r] * r_seen[h, r], 0.0, 1.0))
                cur = best.get(str(label))
                if cur is None or r_sal[r] > cur.salience:
                    best[str(label)] = Element(str(label), "relation", round(value, 3), round(float(r_sal[r]), 3),
                                               LANDMARK_HANDLE.get(a, ""), a, b)
    ranked = sorted(best.values(), key=lambda e: (-e.salience, e.name))
    return ranked[:MAX_ELEMENTS]


#: Compiler thresholds the report re-applies to name the parts a warning is about (posekiosk.posekit.compiler).
HIDDEN_SALIENCE = 0.5
HIDDEN_VISIBILITY = 0.5


def _warning(w: Mapping[str, Any], state: DocState, legs: Sequence[Mapping[str, Any]], h: int) -> Warning_:
    code = str(w.get("code", ""))
    key = str(w.get("key") or "")
    goal = str(w.get("goal") or "")
    target = key or goal
    beat = _beat_of(state, target) if target else -1
    handle = ""
    variant = code
    parts: list[Part] = []
    src = source_key(target) if target else ""
    mirrored = bool(target) and "~" in target.replace("~rest", "")
    if code == "joint_limit" and src and state.has_key(src):
        violations = limit_violations(state.key_pose(src).pose())
        if violations:
            handle = JOINT_HANDLE.get(next(iter(violations)), "")
            parts = [Part("joint", j) for j in violations]
    elif code == "balance":
        handle = "pelvis"
    elif code in ("hidden", "indistinguishable") and target:
        leg = next((lv for lv in legs if str(lv.get("goal")) == target
                    and (code == "hidden" or str(lv.get("start")) == str(w.get("start") or lv.get("start")))), None)
        if leg is not None:
            handle = _focus_handle(leg, state, h, hidden=code == "hidden")
            if code == "hidden":
                parts = _hidden_parts(leg, state, h)
            elif not _any_visible_active(leg, h):
                variant = "indistinguishable_hidden"
    if mirrored:
        parts = [_mirror_part(p) for p in parts]  # about the generated right side: name the authored twin
        if handle:
            handle = _mirror_handle(handle)
    return Warning_(code, str(w.get("ko", "")), str(w.get("en", "")), src if src and not src.startswith("~") else "",
                    beat, handle, variant, parts, mirrored)


def _hidden_parts(leg: Mapping[str, Any], state: DocState, h: int) -> list[Part]:
    """The active, salient elements of ``leg`` predicted hidden at heading index ``h`` (the compiler's rule)."""
    out: list[Part] = []
    active = _arr(leg.get("active")).astype(bool)
    sal = _arr(leg.get("salience"))
    vis = _arr(leg.get("vis"))
    if vis.ndim == 2 and 0 <= h < vis.shape[0] and active.size == sal.size == vis.shape[1]:
        for s in np.flatnonzero(active & (sal >= HIDDEN_SALIENCE) & (vis[h] < HIDDEN_VISIBILITY)):
            if s < len(SEGMENT_NAMES):
                out.append(Part("segment", SEGMENT_NAMES[int(s)]))
    labels = [str(x) for x in (leg.get("rel_labels") or [])]
    r_active = _arr(leg.get("rel_active")).astype(bool)
    r_sal = _arr(leg.get("rel_salience"))
    r_vis = _arr(leg.get("rel_vis"))
    if labels and r_vis.ndim == 2 and 0 <= h < r_vis.shape[0]:
        for r, label in enumerate(labels):
            if r < r_active.size and r_active[r] and r_sal[r] >= HIDDEN_SALIENCE and r_vis[h, r] < HIDDEN_VISIBILITY:
                a, b = _relation_ends(state, label)
                out.append(Part("relation", label, a, b))
    return _merge_hand_parts(out)


def _merge_hand_parts(parts: list[Part]) -> list[Part]:
    """A hand and its forearm hidden together read as one part ("left hand"), not two."""
    names = {p.name for p in parts if p.kind == "segment"}
    out = []
    for p in parts:
        if p.kind == "segment" and p.name.endswith("_forearm") and p.name.replace("_forearm", "_hand") in names:
            continue
        out.append(p)
    return out


def _any_visible_active(leg: Mapping[str, Any], h: int) -> bool:
    active = _arr(leg.get("active")).astype(bool)
    vis = _arr(leg.get("vis"))
    seen = vis.ndim == 2 and 0 <= h < vis.shape[0] and bool(np.any(active & (vis[h] >= HIDDEN_VISIBILITY)))
    r_active = _arr(leg.get("rel_active")).astype(bool)
    r_vis = _arr(leg.get("rel_vis"))
    if r_vis.ndim == 2 and 0 <= h < r_vis.shape[0] and r_active.size == r_vis.shape[1]:
        seen = seen or bool(np.any(r_active & (r_vis[h] >= HIDDEN_VISIBILITY)))
    return seen


def _mirror_name(name: str) -> str:
    if name.startswith("l_"):
        return "r_" + name[2:]
    if name.startswith("r_"):
        return "l_" + name[2:]
    return name


def _mirror_part(p: Part) -> Part:
    return Part(p.kind, _mirror_name(p.name) if p.kind != "relation" else p.name, _mirror_name(p.a),
                _mirror_name(p.b))


def _mirror_handle(handle: str) -> str:
    if handle.startswith("l_"):
        return "r_" + handle[2:]
    if handle.startswith("r_"):
        return "l_" + handle[2:]
    return handle


def _focus_handle(leg: Mapping[str, Any], state: DocState, h: int, hidden: bool) -> str:
    active = _arr(leg.get("active")).astype(bool)
    sal = _arr(leg.get("salience"))
    vis = _arr(leg.get("vis"))
    if vis.ndim == 2 and 0 <= h < vis.shape[0] and active.any():
        cand = np.flatnonzero(active & (vis[h] < 0.5)) if hidden else np.flatnonzero(active)
        if cand.size:
            s = int(cand[np.argmax(sal[cand])])
            if s < len(SEGMENT_NAMES):
                return SEGMENT_HANDLE.get(SEGMENT_NAMES[s], "")
    labels = list(leg.get("rel_labels") or [])
    r_active = _arr(leg.get("rel_active")).astype(bool)
    for r, label in enumerate(labels):
        if r < r_active.size and r_active[r]:
            a, _b = _relation_ends(state, str(label))
            if a:
                return LANDMARK_HANDLE.get(a, "")
    return ""


def estimate_difficulty(state: DocState, legs: Sequence[Mapping[str, Any]] = ()) -> int:
    """1 (easy) .. 5 (hard): balance on one foot, long holds, large ranges, deep folds or squats."""
    from ...core.skeleton_def import JOINT_INDEX
    from ...kinematics import ik
    from ...kinematics.anatomy import from_quat

    score = 1
    used = {b.key for b in state.beats}
    one_foot = deep = False
    for key, kp in state.keys:
        if key not in used:
            continue
        fr = ik.body_frames(kp.quat)
        if not all(fr.support):
            one_foot = True
        pelvis = from_quat("pelvis", kp.quat[0])["flexion"]
        knees = max(from_quat(j, kp.quat[JOINT_INDEX[j]])["flexion"] for j in ("l_knee", "r_knee"))
        if pelvis > 55.0 or knees > 95.0:
            deep = True
    score += int(one_foot) + int(deep)
    if max((b.hold_s for b in state.beats), default=0.0) >= 15.0:
        score += 1
    big = 0.0
    for lv in legs:
        exc = _arr(lv.get("excursion"))
        act = _arr(lv.get("active")).astype(bool)
        if exc.size and act.size == exc.size and act.any():
            big = max(big, float(np.degrees(exc[act]).max()))
    if big > 75.0:
        score += 1
    return int(min(max(score, 1), 5))


def _wrap_deg(d: float) -> float:
    return float((d + 180.0) % 360.0 - 180.0)


# ================================================================================================ local compile
def jsonable(obj: Any) -> Any:
    """Dataclasses, arrays and NumPy scalars as JSON values (non-finite floats as None, like the engine)."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: jsonable(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def preview_reply(report: Any) -> dict[str, Any]:
    """The ``preview_exercise`` reply for a :class:`posekiosk.posekit.compiler.CompileReport` (engine layout)."""
    c = report.compiled
    return {
        "compiled": {
            "id": c.id, "facing_deg": round(math.degrees(c.facing), 1),
            "facing_range_deg": [round(math.degrees(v), 1) for v in c.facing_range],
            "legs": [{"kind": p.kind, "start": p.start, "goal": p.goal, "seconds": p.seconds, "side": p.side}
                     for p in c.cycle],
            "poses": sorted(c.poses), "repetitions": c.repetitions, "pass_score": c.pass_score,
        },
        "warnings": [{"code": w.code, "ko": w.ko, "en": w.en, "key": w.key, "start": w.start, "goal": w.goal}
                     for w in report.warnings],
        "view": jsonable(report.view),
        "camera": report.camera.to_dict(),
    }


def local_preview(exercise: Mapping[str, Any], camera: Any = None) -> dict[str, Any]:
    """Compile here (no engine): the same reply as the engine's, against ``camera`` or the nominal kiosk camera."""
    from ...posekit.compiler import compile_report

    return preview_reply(compile_report(dict(exercise), camera))


__all__ = ["Element", "Part", "Warning_", "Report", "build_report", "estimate_difficulty", "jsonable", "preview_reply",
           "local_preview", "MIN_SALIENCE", "MAX_ELEMENTS", "HIDDEN_SALIENCE", "HIDDEN_VISIBILITY"]
