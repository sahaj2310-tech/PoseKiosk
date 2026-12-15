"""The Pose Studio document: the exercise being edited (pure Python, no Qt).

docs/UI_DESIGN.md section 8, docs/ARCHITECTURE.md section 8. A :class:`StudioDocument` holds one exercise as the editor
sees it and converts it to and from :class:`posekiosk.posekit.schema.Exercise`, which is what is saved, previewed and run.

State
-----
:class:`DocState` is an immutable snapshot (frozen dataclasses; the containers inside are never mutated, every edit
builds a new state that shares the unchanged parts):

* ``keys``: the key poses, ``(key, KeyPose)`` in authoring order. A :class:`KeyPose` is a full pose (one quaternion
  per joint, read-only array) plus an optional display label and the per-keyframe scoring block of a loaded file
  (kept as it was).
* ``beats``: the timeline as the strip shows it - an ordered list of visits to key poses. Beat 0 is where a
  repetition starts; every later beat is reached by a ``move`` of ``move_s`` seconds from the previous beat and may
  then ``hold`` for ``hold_s`` seconds. A key pose may be visited more than once (``start -> pose -> start``). This
  maps one-to-one onto the file's ``timeline`` for every exercise whose steps are continuous (all of the library);
  a loaded timeline that jumps between poses is converted with a move in place of the jump (``notes`` says so).
* ``sides``, ``repetitions``, ``scoring`` (exercise-level :class:`ScoringSpec`) and ``meta`` (id, names, category,
  difficulty, description, facing, cue phrases, preserved ``_*`` keys).

History
-------
Every edit goes through :meth:`StudioDocument.commit`, which records ``(before, after)`` on an undo stack. Edits that
belong to one gesture carry the same ``merge`` key (a drag, one slider pull, a stepper held down) and collapse into a
single undo step until the gesture is sealed (:meth:`StudioDocument.seal`). The stack tracks the saved state, so
``dirty`` is exact even after undoing back to it. Undo and redo also restore the selection the edit was made with.
"""
from __future__ import annotations

import copy
import itertools
import math
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ...core.skeleton_def import JOINT_INDEX, NUM_JOINTS, SEGMENT_GROUPS, SEGMENT_INDEX
from ...core.types import Pose
from ...kinematics.anatomy import ANGLE_NAMES, SLOT_NAMES, decompose_pose, spec_from_pose, to_quat
from ...kinematics.limits import JOINT_LIMITS, limit_arrays
from ...kinematics.poseops import is_identity_pose
from ...posekit.schema import (
    CATEGORIES,
    FACINGS,
    RANGES,
    SIDES,
    Exercise,
    Keyframe,
    KeyScoring,
    RelationSpec,
    ScoringSpec,
    TimelineEntry,
    canonical_number,
    exercise_to_dict,
    is_valid_id,
    resolve_poses,
)

DEFAULT_MOVE_S = 2.0
DEFAULT_HOLD_S = 5.0
MOVE_RANGE = (0.5, 30.0)  #: editor range of a move (the file allows 0.05 s; a stretch never moves that fast)
HOLD_RANGE = (0.0, 120.0)  #: 0 = no hold
REPS_RANGE = (int(RANGES["repetitions"][0]), int(RANGES["repetitions"][1]))
IMPORTANCE_RANGE = RANGES["importance"]
TOLERANCE_RANGE = RANGES["tolerance_deg"]
DEAD_RANGE = RANGES["dead_deg"]
_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
#: Placeholder names used when a draft without a name is previewed or tried (never saved).
DRAFT_ID = "studio_draft"
DRAFT_NAME = {"ko": "새 운동", "en": "New exercise"}


# ============================================================================================================ state
def _frozen_quat(q: Any) -> np.ndarray:
    a = np.array(q, dtype=np.float32).reshape(NUM_JOINTS, 4)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, slots=True, eq=False)
class KeyPose:
    """One key pose: full joint quaternions (read-only) plus display label and loaded per-key scoring."""

    quat: np.ndarray  #: float32[NUM_JOINTS, 4], read-only
    label: Mapping[str, str] = field(default_factory=dict)
    scoring: KeyScoring | None = None

    @classmethod
    def of(cls, pose: Pose | np.ndarray, label: Mapping[str, str] | None = None,
           scoring: KeyScoring | None = None) -> KeyPose:
        q = pose.quat if isinstance(pose, Pose) else pose
        return cls(_frozen_quat(q), dict(label or {}), scoring)

    def pose(self) -> Pose:
        return Pose(np.array(self.quat, dtype=np.float32))

    def with_quat(self, q: Any) -> KeyPose:
        return KeyPose(_frozen_quat(q), self.label, self.scoring)

    def same(self, other: KeyPose) -> bool:
        return (np.array_equal(self.quat, other.quat) and dict(self.label) == dict(other.label)
                and self.scoring == other.scoring)


@dataclass(frozen=True, slots=True)
class Beat:
    """One visit of the timeline (see the module docstring)."""

    key: str
    move_s: float = DEFAULT_MOVE_S  #: seconds of the move into this beat (unused for beat 0)
    hold_s: float = 0.0  #: seconds to hold this pose (0 = no hold)
    move_return: bool | None = None  #: file ``return`` of the move into this beat (None = compiler decides)
    move_weight: float | None = None  #: file ``weight`` of that move
    hold_weight: float | None = None  #: file ``weight`` of the hold


@dataclass(frozen=True, slots=True)
class Meta:
    """Exercise-level descriptive fields."""

    id: str = ""
    name: Mapping[str, str] = field(default_factory=dict)
    category: str = "full"
    difficulty: int = 1
    about: Mapping[str, str] = field(default_factory=dict)
    facing: str = "auto"
    cues: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class DocState:
    """An immutable snapshot of the document (see the module docstring)."""

    meta: Meta
    keys: tuple[tuple[str, KeyPose], ...]
    beats: tuple[Beat, ...]
    sides: str = "none"
    repetitions: int = 1
    scoring: ScoringSpec = field(default_factory=ScoringSpec)

    # ------------------------------------------------------------------ lookups
    def key_names(self) -> list[str]:
        return [k for k, _ in self.keys]

    def key_pose(self, key: str) -> KeyPose:
        for k, kp in self.keys:
            if k == key:
                return kp
        raise KeyError(key)

    def has_key(self, key: str) -> bool:
        return any(k == key for k, _ in self.keys)

    def with_key(self, key: str, kp: KeyPose) -> DocState:
        if self.has_key(key):
            return replace(self, keys=tuple((k, kp if k == key else v) for k, v in self.keys))
        return replace(self, keys=self.keys + ((key, kp),))

    def without_unused_keys(self) -> DocState:
        used = {b.key for b in self.beats}
        return replace(self, keys=tuple((k, v) for k, v in self.keys if k in used))


def _same_state(a: DocState, b: DocState) -> bool:
    if a is b:
        return True
    if (a.meta != b.meta or a.beats != b.beats or a.sides != b.sides or a.repetitions != b.repetitions
            or a.scoring != b.scoring or len(a.keys) != len(b.keys)):
        return False
    return all(ka == kb and (va is vb or va.same(vb)) for (ka, va), (kb, vb) in zip(a.keys, b.keys, strict=True))


# ====================================================================================================== timeline
def beats_from_timeline(timeline: Iterable[TimelineEntry]) -> tuple[list[Beat], list[str]]:
    """Convert a file timeline into beats. Returns ``(beats, notes)``; notes name the simplifications made."""
    beats: list[Beat] = []
    notes: list[str] = []
    for e in timeline:
        if e.kind == "move":
            a, b = e.keys[0], e.keys[-1]
            if not beats:
                beats.append(Beat(a))
            elif beats[-1].key != a:
                notes.append("discontinuous")
                beats.append(Beat(a, move_s=DEFAULT_MOVE_S))
            beats.append(Beat(b, move_s=float(e.seconds), move_return=e.returning, move_weight=e.weight))
        else:
            k = e.keys[0]
            if not beats:
                beats.append(Beat(k, hold_s=float(e.seconds), hold_weight=e.weight))
            elif beats[-1].key == k:
                last = beats[-1]
                if last.hold_s > 0:
                    notes.append("merged_holds")
                beats[-1] = replace(last, hold_s=last.hold_s + float(e.seconds),
                                    hold_weight=last.hold_weight if last.hold_weight is not None else e.weight)
            else:
                notes.append("discontinuous")
                beats.append(Beat(k, move_s=DEFAULT_MOVE_S, hold_s=float(e.seconds), hold_weight=e.weight))
    return beats, sorted(set(notes))


def timeline_from_beats(beats: Iterable[Beat]) -> list[TimelineEntry]:
    """The file timeline of a beat list (inverse of :func:`beats_from_timeline` for continuous timelines)."""
    out: list[TimelineEntry] = []
    seq = list(beats)
    if not seq:
        return out
    first = seq[0]
    if first.hold_s > 0:
        out.append(TimelineEntry("hold", (first.key,), canonical_number(first.hold_s), None, first.hold_weight))
    for prev, b in itertools.pairwise(seq):
        if b.key != prev.key:
            out.append(TimelineEntry("move", (prev.key, b.key), canonical_number(b.move_s), b.move_return,
                                     b.move_weight))
        if b.hold_s > 0:
            out.append(TimelineEntry("hold", (b.key,), canonical_number(b.hold_s), None, b.hold_weight))
    if not out:  # a single pose without a hold is not an exercise yet: hold it
        out.append(TimelineEntry("hold", (first.key,), DEFAULT_HOLD_S, None, None))
    return out


def pose_deviation(quat: np.ndarray) -> float:
    """How far a pose is from neutral standing: the sum of the joints' rotation angles (radians)."""
    q = np.asarray(quat, dtype=np.float64)
    return float(np.sum(2.0 * np.arccos(np.clip(np.abs(q[:, 0]), 0.0, 1.0))))


def main_beat(state: DocState) -> int:
    """The beat that shows the exercise best (its key pose is farthest from standing; the first such beat)."""
    best, index = -1.0, 0
    for i, b in enumerate(state.beats):
        dev = pose_deviation(state.key_pose(b.key).quat)
        if dev > best + 1e-6:
            best, index = dev, i
    return index


def cycle_seconds(state: DocState) -> float:
    """Duration of one pass through the beats (one side), in seconds."""
    total = state.beats[0].hold_s if state.beats else 0.0
    for b in state.beats[1:]:
        total += b.move_s + b.hold_s
    return float(total)


def total_seconds(state: DocState) -> float:
    """Approximate duration of the whole exercise (sides and repetitions included)."""
    one = cycle_seconds(state)
    sides = 2 if state.sides != "none" else 1
    return float(one * sides * max(1, state.repetitions))


# ================================================================================================== conversion
def state_from_exercise(ex: Exercise) -> tuple[DocState, list[str]]:
    """The editor state of a validated exercise, and notes about anything simplified on the way."""
    poses = resolve_poses(ex)
    keys = tuple((k, KeyPose.of(poses[k], kf.label, copy.deepcopy(kf.scoring))) for k, kf in ex.keyframes.items())
    beats, notes = beats_from_timeline(ex.timeline)
    if not beats:
        beats = [Beat(keys[0][0], hold_s=DEFAULT_HOLD_S)]
    meta = Meta(id=ex.id, name=dict(ex.name), category=ex.category, difficulty=int(ex.difficulty), about=dict(ex.about),
                facing=ex.facing, cues={k: dict(v) for k, v in ex.cues.items()}, extra=copy.deepcopy(dict(ex.extra)))
    used = {b.key for b in beats}
    if any(k not in used for k, _ in keys):
        notes.append("unused_keys")
    state = DocState(meta=meta, keys=keys, beats=tuple(beats), sides=ex.sides, repetitions=int(ex.repetitions),
                     scoring=copy.deepcopy(ex.scoring))
    return state, sorted(set(notes))


_RANGE_EPS_DEG = 0.05  #: a written angle this close outside its range is the IK resting on the stop: clamp it


def _geodesic_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def _fit_range(joint: str, angles: Mapping[str, float]) -> dict[str, float] | None:
    """``angles`` moved into the per-angle ranges the file format checks (360-degree images, float noise at a stop),
    or None when some angle cannot be."""
    out: dict[str, float] = {}
    for name, v in angles.items():
        lo, hi = JOINT_LIMITS[joint][name]
        v = float(v)
        for cand in (v, v + 360.0, v - 360.0):
            if lo - _RANGE_EPS_DEG <= cand <= hi + _RANGE_EPS_DEG:
                v = min(max(cand, lo), hi)
                break
        else:
            return None
        if v != 0.0:
            out[name] = round(v, 3) + 0.0
    return out


def spec_for_file(pose: Pose) -> dict[str, dict[str, Any]]:
    """The sparse authored form of ``pose`` that the file format accepts.

    :func:`posekiosk.kinematics.anatomy.spec_from_pose` writes the canonical angle description, which for some rotations
    lies outside the per-angle ranges the schema checks even though the rotation itself is inside the limits (another
    description is: ``abduction -180`` is ``abduction 180``; a shoulder that is inside only in the limit-box reading).
    Such joints are rewritten in the description closest to the limit box, and as a raw quaternion when no angle
    description inside the ranges reproduces the rotation within 0.25 degree.
    """
    quat = np.asarray(pose.quat, dtype=np.float32)
    spec = spec_from_pose(pose)
    boxed: np.ndarray | None = None
    out: dict[str, dict[str, Any]] = {}
    for joint, entry in spec.items():
        if "q" in entry:
            out[joint] = entry
            continue
        fitted = _fit_range(joint, entry)
        j = JOINT_INDEX[joint]
        if fitted is not None and _geodesic_deg(to_quat(joint, **fitted), quat[j]) <= 0.25:
            if fitted:
                out[joint] = fitted
            continue
        if boxed is None:
            lo, hi = limit_arrays()
            boxed = decompose_pose(quat, lo, hi)
        slots = SLOT_NAMES[j]
        alt = _fit_range(joint, {name: float(boxed[j, slots.index(name)]) for name in ANGLE_NAMES[joint]})
        if alt is not None and _geodesic_deg(to_quat(joint, **alt), quat[j]) <= 0.25:
            if alt:
                out[joint] = alt
            continue
        q = quat[j] if quat[j, 0] >= 0.0 else -quat[j]
        out[joint] = {"q": [round(float(v), 8) + 0.0 for v in q]}
    return out


def exercise_from_state(state: DocState, *, draft: bool = False) -> Exercise:
    """The :class:`Exercise` of a state. ``draft`` fills a missing id / name with placeholders (preview, try-it)."""
    m = state.meta
    ex_id = m.id if is_valid_id(m.id) else (DRAFT_ID if draft else m.id)
    given = {lang: str(text).strip() for lang, text in m.name.items() if str(text).strip()}
    name = dict(given)
    if draft:
        for lang in ("ko", "en"):
            if not name.get(lang):
                other = given.get("en" if lang == "ko" else "ko")
                name[lang] = other or DRAFT_NAME[lang]
    keyframes: dict[str, Keyframe] = {}
    used = {b.key for b in state.beats}
    for key, kp in state.keys:
        if key not in used:
            continue
        label = {lang: text for lang, text in kp.label.items() if str(text).strip()}
        keyframes[key] = Keyframe(pose=spec_for_file(kp.pose()), label=label, scoring=copy.deepcopy(kp.scoring))
    cues = {cid: {lang: str(t) for lang, t in texts.items() if str(t).strip()} for cid, texts in m.cues.items()}
    cues = {cid: texts for cid, texts in cues.items() if texts}
    about = {lang: str(t) for lang, t in m.about.items() if str(t).strip()}
    return Exercise(
        id=ex_id, name=name, keyframes=keyframes, timeline=timeline_from_beats(state.beats), category=m.category,
        difficulty=int(m.difficulty), about=about, facing=m.facing, sides=state.sides,
        repetitions=int(state.repetitions), scoring=copy.deepcopy(state.scoring), cues=cues,
        extra=copy.deepcopy(dict(m.extra)),
    )


def template_state(template: str = "hold", pose: Pose | None = None, exercise_id: str = "") -> DocState:
    """A new exercise: neutral standing plus one pose (``pose`` or neutral, to be shaped), as ``template`` says.

    * ``hold``: move to the pose, hold it 10 s, come back (one side);
    * ``sides``: the same, 5 s per side, done on the left and then mirrored on the right (``sides: alternate``);
    * ``repeat``: a movement - to the pose and back, 1 s pause at the top, 5 repetitions.
    """
    start = KeyPose.of(Pose.rest(), {})
    goal = KeyPose.of(pose if pose is not None else Pose.rest(), {})
    if template == "sides":
        beats = (Beat("start"), Beat("pose", move_s=2.5, hold_s=5.0), Beat("start", move_s=2.0))
        sides, reps = "alternate", 1
    elif template == "repeat":
        beats = (Beat("start"), Beat("pose", move_s=2.0, hold_s=1.0), Beat("start", move_s=2.0))
        sides, reps = "none", 5
    else:
        beats = (Beat("start"), Beat("pose", move_s=2.5, hold_s=10.0), Beat("start", move_s=2.0))
        sides, reps = "none", 1
    meta = Meta(id=exercise_id or new_exercise_id(), name={"ko": "", "en": ""}, category="full", difficulty=1,
                about={}, facing="auto", cues={}, extra={})
    return DocState(meta=meta, keys=(("start", start), ("pose", goal)), beats=beats, sides=sides, repetitions=reps,
                    scoring=ScoringSpec())


def new_exercise_id(now: float | None = None) -> str:
    """A fresh, valid id for an exercise that has no name yet (``custom_YYYYMMDD_HHMMSS``)."""
    t = time.localtime(now if now is not None else time.time())
    return time.strftime("custom_%Y%m%d_%H%M%S", t)


def slugify(text: str, fallback: str = "custom") -> str:
    """A valid exercise id from a (usually English) name: lowercase ASCII words joined by ``_``."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    slug = "_".join(words)[:56].strip("_")
    if not slug or not slug[0].isalpha():
        slug = f"{fallback}_{slug}" if slug else fallback
    return slug if is_valid_id(slug) else fallback


def unique_name(base: str, taken: Iterable[str], pattern: str = "{base}_{n}") -> str:
    """``base`` if it is free, else ``base_2``, ``base_3``, ..."""
    used = set(taken)
    if base not in used:
        return base
    for n in itertools.count(2):
        cand = pattern.format(base=base, n=n)
        if cand not in used:
            return cand
    raise AssertionError("unreachable")


def new_key(state: DocState, stem: str = "pose") -> str:
    """A key name not used yet in ``state`` (``pose``, ``pose2``, ...)."""
    names = set(state.key_names())
    if stem not in names:
        return stem
    for n in itertools.count(2):
        cand = f"{stem}{n}"
        if cand not in names:
            return cand
    raise AssertionError("unreachable")


# =========================================================================================================== undo
@dataclass(slots=True)
class _Entry:
    label: str
    before: DocState
    after: DocState
    merge: str | None
    sealed: bool
    serial: int
    sel_before: tuple[int, str]
    sel_after: tuple[int, str]


class UndoStack:
    """Snapshot undo/redo with gesture merging and a clean (saved) marker."""

    def __init__(self, limit: int = 200) -> None:
        self.limit = int(limit)
        self._entries: list[_Entry] = []
        self._index = 0  # entries[:index] are applied
        self._serial = itertools.count(1)
        self._clean: int | None = 0  # serial of the top entry when clean (0 = the empty stack); None = unreachable

    def push(self, label: str, before: DocState, after: DocState, merge: str | None, sel_before: tuple[int, str],
             sel_after: tuple[int, str]) -> None:
        del self._entries[self._index:]
        top = self._entries[-1] if self._entries else None
        if top is not None and merge is not None and not top.sealed and top.merge == merge:
            top.after = after
            top.sel_after = sel_after
            top.serial = next(self._serial)
        else:
            if top is not None:
                top.sealed = True
            self._entries.append(_Entry(label, before, after, merge, False, next(self._serial), sel_before, sel_after))
            if len(self._entries) > self.limit:
                dropped = self._entries.pop(0)
                if self._clean == dropped.serial or self._clean == 0:
                    self._clean = None  # the saved state fell off the bottom of the stack
        self._index = len(self._entries)

    def seal(self) -> None:
        if self._index and self._entries:
            self._entries[self._index - 1].sealed = True

    def undo(self) -> _Entry | None:
        if self._index == 0:
            return None
        self._index -= 1
        entry = self._entries[self._index]
        entry.sealed = True
        return entry

    def redo(self) -> _Entry | None:
        if self._index >= len(self._entries):
            return None
        entry = self._entries[self._index]
        self._index += 1
        return entry

    def clear(self) -> None:
        self._entries.clear()
        self._index = 0
        self._clean = 0

    def mark_clean(self) -> None:
        self.seal()
        self._clean = self._entries[self._index - 1].serial if self._index else 0

    @property
    def clean(self) -> bool:
        top = self._entries[self._index - 1].serial if self._index else 0
        return self._clean is not None and top == self._clean

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._entries)

    @property
    def undo_label(self) -> str:
        return self._entries[self._index - 1].label if self._index else ""

    @property
    def redo_label(self) -> str:
        return self._entries[self._index].label if self.can_redo else ""

    def __len__(self) -> int:
        return len(self._entries)


# ======================================================================================================= document
@dataclass(slots=True)
class Origin:
    """Where the document came from (for saving and the title)."""

    exercise_id: str = ""
    path: str = ""
    builtin: bool = False
    saved: bool = False  #: the document exists in the user library under ``meta.id``


class StudioDocument:
    """The exercise being edited, with selection and history (see the module docstring)."""

    def __init__(self, state: DocState, origin: Origin | None = None, notes: Iterable[str] = ()) -> None:
        if not state.beats:
            raise ValueError("a document needs at least one beat")
        self._state = state
        self.history = UndoStack()
        self.origin = origin or Origin()
        self.notes: list[str] = list(notes)
        self.selected_beat = min(1, len(state.beats) - 1)
        self.selected_handle = ""
        #: bumped on every change of the state (edits, undo, redo)
        self.revision = 0

    # ------------------------------------------------------------------ construction
    @classmethod
    def new(cls, template: str = "hold", pose: Pose | None = None) -> StudioDocument:
        return cls(template_state(template, pose), Origin())

    @classmethod
    def from_exercise(cls, ex: Exercise, origin: Origin | None = None) -> StudioDocument:
        state, notes = state_from_exercise(ex)
        doc = cls(state, origin or Origin(exercise_id=ex.id), notes)
        doc.selected_beat = main_beat(state)
        return doc

    def duplicate_as(self, exercise_id: str, name_suffix: Mapping[str, str] | None = None) -> StudioDocument:
        """A copy of this document under a new id (an unsaved new exercise, fresh history)."""
        m = self._state.meta
        name = dict(m.name)
        for lang, suffix in (name_suffix or {}).items():
            if name.get(lang):
                name[lang] = name[lang] + suffix
        state = replace(self._state, meta=replace(m, id=exercise_id, name=name))
        doc = StudioDocument(state, Origin(exercise_id=exercise_id), self.notes)
        doc.selected_beat = self.selected_beat
        return doc

    # ------------------------------------------------------------------ state and history
    @property
    def state(self) -> DocState:
        return self._state

    @property
    def dirty(self) -> bool:
        return not self.history.clean

    def selection(self) -> tuple[int, str]:
        return self.selected_beat, self.selected_handle

    def commit(self, new: DocState, label: str, merge: str | None = None, select: int | None = None) -> bool:
        """Make ``new`` the current state (one undo step, merged with the previous one when ``merge`` matches) and
        optionally select beat ``select``. Returns False when nothing changed."""
        if _same_state(new, self._state):
            if select is not None:
                self.select_beat(select)
            return False
        before = self._state
        sel = self.selection()
        self._state = new
        if select is not None:
            self.selected_beat = int(select)
        self._clamp_selection()
        self.history.push(label, before, new, merge, sel, self.selection())
        self.revision += 1
        return True

    def seal(self) -> None:
        """End the current gesture: the next edit starts a new undo step."""
        self.history.seal()

    def undo(self) -> bool:
        entry = self.history.undo()
        if entry is None:
            return False
        self._state = entry.before
        self.selected_beat, self.selected_handle = entry.sel_before
        self._clamp_selection()
        self.revision += 1
        return True

    def redo(self) -> bool:
        entry = self.history.redo()
        if entry is None:
            return False
        self._state = entry.after
        self.selected_beat, self.selected_handle = entry.sel_after
        self._clamp_selection()
        self.revision += 1
        return True

    def mark_saved(self, exercise_id: str | None = None, path: str = "") -> None:
        self.history.mark_clean()
        self.origin.saved = True
        self.origin.builtin = False
        if exercise_id:
            self.origin.exercise_id = exercise_id
        if path:
            self.origin.path = path

    def _clamp_selection(self) -> None:
        n = len(self._state.beats)
        self.selected_beat = int(min(max(self.selected_beat, 0), n - 1))

    # ------------------------------------------------------------------ selection
    def select_beat(self, index: int) -> None:
        self.selected_beat = int(index)
        self._clamp_selection()

    def select_handle(self, handle: str) -> None:
        self.selected_handle = str(handle or "")

    @property
    def selected_key(self) -> str:
        return self._state.beats[self.selected_beat].key

    def pose(self, key: str | None = None) -> Pose:
        return self._state.key_pose(key or self.selected_key).pose()

    # ------------------------------------------------------------------ pose edits
    def set_pose(self, pose: Pose | np.ndarray, label: str = "pose", merge: str | None = None,
                 key: str | None = None) -> bool:
        """Replace the pose of ``key`` (default: the selected beat's key)."""
        k = key or self.selected_key
        kp = self._state.key_pose(k)
        q = pose.quat if isinstance(pose, Pose) else pose
        return self.commit(self._state.with_key(k, kp.with_quat(q)), label, merge)

    def set_key_label(self, key: str, lang: str, text: str) -> bool:
        kp = self._state.key_pose(key)
        label = dict(kp.label)
        text = str(text).strip()
        if text:
            label[lang] = text
        else:
            label.pop(lang, None)
        return self.commit(self._state.with_key(key, KeyPose(kp.quat, label, kp.scoring)), "label", f"label:{key}:{lang}")

    # ------------------------------------------------------------------ beats
    def add_beat(self, after: int | None = None, pose: Pose | None = None) -> int:
        """Insert a new key pose after beat ``after`` (default: the selected beat), a copy of that beat's pose unless
        ``pose`` is given (R10: "duplicate as next key"). Selects and returns the new beat's index."""
        s = self._state
        i = self.selected_beat if after is None else int(after)
        i = min(max(i, 0), len(s.beats) - 1)
        key = new_key(s)
        src = s.key_pose(s.beats[i].key)
        kp = KeyPose.of(pose if pose is not None else src.pose(), {})
        beats = list(s.beats)
        beats.insert(i + 1, Beat(key, move_s=DEFAULT_MOVE_S, hold_s=0.0))
        self.commit(replace(s.with_key(key, kp), beats=tuple(beats)), "add_pose", select=i + 1)
        return self.selected_beat

    def add_return_beat(self) -> int:
        """Append a visit back to the first beat's pose (``... -> start``), unless the timeline already ends there."""
        s = self._state
        first = s.beats[0].key
        if s.beats[-1].key == first:
            self.select_beat(len(s.beats) - 1)
            return self.selected_beat
        new = replace(s, beats=s.beats + (Beat(first, move_s=DEFAULT_MOVE_S),))
        self.commit(new, "add_return", select=len(new.beats) - 1)
        return self.selected_beat

    def duplicate_beat(self, index: int | None = None) -> int:
        return self.add_beat(index)

    def delete_beat(self, index: int | None = None) -> bool:
        """Remove a beat (the last remaining beat cannot go). Key poses no longer visited are dropped; a removal that
        would put the same pose twice in a row merges those two visits."""
        s = self._state
        i = self.selected_beat if index is None else int(index)
        if len(s.beats) <= 1 or not 0 <= i < len(s.beats):
            return False
        beats = list(s.beats)
        del beats[i]
        beats = _merge_repeats(beats)
        new = replace(s, beats=tuple(beats)).without_unused_keys()
        return self.commit(new, "delete_pose", select=min(i, len(beats) - 1))

    def move_beat(self, index: int, delta: int) -> int:
        """Swap a beat with its neighbour (``delta`` = -1 or +1). Returns the beat's new index."""
        s = self._state
        i, j = int(index), int(index) + (1 if delta > 0 else -1)
        if not (0 <= i < len(s.beats) and 0 <= j < len(s.beats)):
            return i
        beats = list(s.beats)
        a, b = beats[i], beats[j]
        # Timing stays with the position in the sequence; the poses swap places.
        beats[i] = replace(b, move_s=a.move_s, move_return=a.move_return, move_weight=a.move_weight)
        beats[j] = replace(a, move_s=b.move_s, move_return=b.move_return, move_weight=b.move_weight)
        if any(p.key == q.key for p, q in itertools.pairwise(beats)):
            return i  # would move a pose onto itself
        self.commit(replace(s, beats=tuple(beats)), "reorder", select=j)
        return j

    def set_move_seconds(self, index: int, seconds: float) -> bool:
        return self._set_beat(index, "move_s", _clip(seconds, *MOVE_RANGE), "move_time")

    def set_hold_seconds(self, index: int, seconds: float) -> bool:
        v = _clip(seconds, *HOLD_RANGE)
        return self._set_beat(index, "hold_s", 0.0 if v < 0.25 else v, "hold_time")

    def _set_beat(self, index: int, attr: str, value: float, label: str) -> bool:
        s = self._state
        i = int(index)
        if not 0 <= i < len(s.beats):
            return False
        beats = list(s.beats)
        beats[i] = replace(beats[i], **{attr: round(float(value), 2)})
        return self.commit(replace(s, beats=tuple(beats)), label, f"{label}:{i}")

    def set_repetitions(self, n: int) -> bool:
        n = int(min(max(int(n), REPS_RANGE[0]), REPS_RANGE[1]))
        return self.commit(replace(self._state, repetitions=n), "repetitions", "repetitions")

    def set_sides(self, sides: str) -> bool:
        if sides not in SIDES:
            raise ValueError(f"sides must be one of {SIDES}")
        return self.commit(replace(self._state, sides=sides), "sides")

    # ------------------------------------------------------------------ scoring
    def _scoring(self, **changes: Any) -> ScoringSpec:
        sc = copy.deepcopy(self._state.scoring)
        for k, v in changes.items():
            setattr(sc, k, v)
        return sc

    def set_override(self, field_name: str, name: str, value: float | None) -> bool:
        """Set (or with ``None`` clear back to auto) an ``importance`` / ``dead_deg`` / ``tolerance_deg`` override for
        a segment or segment group."""
        rng = {"importance": IMPORTANCE_RANGE, "dead_deg": DEAD_RANGE, "tolerance_deg": TOLERANCE_RANGE}[field_name]
        if name not in SEGMENT_INDEX and name not in SEGMENT_GROUPS:
            raise ValueError(f"unknown segment or group {name!r}")
        current = dict(getattr(self._state.scoring, field_name) or {})
        if value is None:
            current.pop(name, None)
        else:
            current[name] = canonical_number(round(_clip(value, *rng), 3))
        sc = self._scoring(**{field_name: current or None})
        return self.commit(replace(self._state, scoring=sc), field_name, f"{field_name}:{name}")

    def override(self, field_name: str, name: str) -> float | None:
        values = getattr(self._state.scoring, field_name) or {}
        v = values.get(name)
        return None if v is None else float(v)

    def relation_entry(self, a: str, b: str) -> RelationSpec | None:
        rels = self._state.scoring.relations
        if not isinstance(rels, list):
            return None
        for r in rels:
            if {r.a, r.b} == {a, b} and not r.keys:
                return r
        return None

    def keyed_relations(self, a: str, b: str, label: str = "") -> list[tuple[str, int]]:
        """Key-pose-level relation entries (``keyframes.<key>.scoring.relations``) for the pair ``a``-``b`` or with the
        author's ``label``: ``[(key, index)]``."""
        out: list[tuple[str, int]] = []
        for key, kp in self._state.keys:
            rels = kp.scoring.relations if kp.scoring is not None else None
            for i, r in enumerate(rels or []):
                if (label and r.label == label) or ({r.a, r.b} == {a, b} and a and b):
                    out.append((key, i))
        return out

    def relation_state(self, a: str, b: str, label: str = "") -> tuple[bool, bool, bool]:
        """``(enabled, critical, editable)`` of the relation the report shows as ``label`` between ``a`` and ``b``."""
        keyed = self.keyed_relations(a, b, label)
        if keyed:
            entries = [self._state.key_pose(k).scoring.relations[i] for k, i in keyed]  # type: ignore[union-attr]
            return (not all(r.weight == 0 for r in entries), any(bool(r.critical) for r in entries), True)
        entry = self.relation_entry(a, b) if a and b else None
        editable = bool(a and b) and self._state.scoring.relations != "none"
        return (not (entry and entry.remove), bool(entry and entry.critical), editable)

    def set_relation(self, a: str, b: str, *, enabled: bool | None = None, critical: bool | None = None,
                     label: str = "") -> bool:
        """Switch an (inferred or authored) relation between landmarks ``a`` and ``b`` off or on, or mark it critical.

        A relation authored on key poses is edited there: switched off it keeps its entry with weight 0 (so it can be
        switched on again), ``critical`` applies to every entry of the pair or label. Otherwise the exercise-level
        entry for the pair is edited (``remove`` / ``critical``); an entry that no longer says anything is dropped,
        and ``"auto"`` comes back when no entry is left.
        """
        keyed = self.keyed_relations(a, b, label)
        if keyed:
            return self._set_keyed_relation(keyed, enabled, critical)
        sc = copy.deepcopy(self._state.scoring)
        rels = list(sc.relations) if isinstance(sc.relations, list) else []
        if sc.relations == "none":
            return False
        idx = next((i for i, r in enumerate(rels) if {r.a, r.b} == {a, b} and not r.keys), None)
        entry = rels[idx] if idx is not None else RelationSpec(a=a, b=b, label=label)
        if enabled is not None:
            entry.remove = not enabled
        if critical is not None:
            entry.critical = True if critical else None
        meaningful = (entry.remove or entry.critical is not None or entry.radius is not None
                      or entry.tolerance is not None or entry.weight is not None)
        if idx is not None:
            if meaningful:
                rels[idx] = entry
            else:
                del rels[idx]
        elif meaningful:
            rels.append(entry)
        sc.relations = rels if rels else "auto"
        return self.commit(replace(self._state, scoring=sc), "relation")

    def _set_keyed_relation(self, keyed: list[tuple[str, int]], enabled: bool | None, critical: bool | None) -> bool:
        targets: dict[str, list[int]] = {}
        for key, i in keyed:
            targets.setdefault(key, []).append(i)
        keys = []
        for key, kp in self._state.keys:
            if key in targets and kp.scoring is not None and kp.scoring.relations:
                ks = copy.deepcopy(kp.scoring)
                for i in targets[key]:
                    r = ks.relations[i]  # type: ignore[index]
                    if enabled is not None:
                        r.weight = None if enabled else 0.0
                    if critical is not None:
                        r.critical = True if critical else None
                kp = KeyPose(kp.quat, kp.label, ks)
            keys.append((key, kp))
        return self.commit(replace(self._state, keys=tuple(keys)), "relation")

    def set_pass_score(self, value: float) -> bool:
        sc = self._scoring(pass_score=canonical_number(round(_clip(value, 0.3, 0.98), 3)))
        return self.commit(replace(self._state, scoring=sc), "pass_score", "pass_score")

    def set_safe_overshoot(self, value: float) -> bool:
        sc = self._scoring(safe_overshoot=canonical_number(round(_clip(value, 0.0, 1.0), 3)))
        return self.commit(replace(self._state, scoring=sc), "safe_overshoot", "safe_overshoot")

    def set_difficulty_scale(self, value: float) -> bool:
        sc = self._scoring(difficulty_scale=canonical_number(round(_clip(value, *RANGES["difficulty_scale"]), 3)))
        return self.commit(replace(self._state, scoring=sc), "difficulty_scale", "difficulty_scale")

    # ------------------------------------------------------------------ meta
    def set_meta(self, **fields: Any) -> bool:
        m = self._state.meta
        changes: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "category" and v not in CATEGORIES:
                raise ValueError(f"category must be one of {CATEGORIES}")
            if k == "facing" and v not in FACINGS:
                raise ValueError(f"facing must be one of {FACINGS}")
            if k == "difficulty":
                v = int(min(max(int(v), 1), 5))
            if k in ("name", "about"):
                v = {lang: str(t) for lang, t in dict(v).items()}
            if k not in Meta.__dataclass_fields__ or k in ("cues", "extra"):
                raise ValueError(f"unknown meta field {k!r}")
            changes[k] = v
        merge = "meta:" + ",".join(sorted(changes))
        return self.commit(replace(self._state, meta=replace(m, **changes)), "meta", merge)

    def set_text(self, field_name: str, lang: str, text: str) -> bool:
        """Set one language of ``name`` or ``about``."""
        m = self._state.meta
        texts = dict(getattr(m, field_name))
        texts[lang] = str(text)
        return self.commit(replace(self._state, meta=replace(m, **{field_name: texts})), field_name,
                           f"{field_name}:{lang}")

    def set_cue(self, cue_id: str, lang: str, text: str) -> bool:
        m = self._state.meta
        cues = {k: dict(v) for k, v in m.cues.items()}
        entry = cues.setdefault(cue_id, {})
        if str(text).strip():
            entry[lang] = str(text)
        else:
            entry.pop(lang, None)
        if not entry:
            cues.pop(cue_id, None)
        return self.commit(replace(self._state, meta=replace(m, cues=cues)), "cue", f"cue:{cue_id}:{lang}")

    # ------------------------------------------------------------------ conversion
    def to_exercise(self, *, draft: bool = False) -> Exercise:
        return exercise_from_state(self._state, draft=draft)

    def to_dict(self, *, draft: bool = False) -> dict[str, Any]:
        return exercise_to_dict(self.to_exercise(draft=draft))


def _merge_repeats(beats: list[Beat]) -> list[Beat]:
    out: list[Beat] = []
    for b in beats:
        if out and out[-1].key == b.key:
            out[-1] = replace(out[-1], hold_s=out[-1].hold_s + b.hold_s)
        else:
            out.append(b)
    return out


def _clip(v: float, lo: float, hi: float) -> float:
    v = float(v)
    if not math.isfinite(v):
        return lo
    return min(max(v, lo), hi)


__all__ = [
    "DEFAULT_MOVE_S", "DEFAULT_HOLD_S", "MOVE_RANGE", "HOLD_RANGE", "REPS_RANGE", "DRAFT_ID", "KeyPose", "Beat",
    "Meta", "DocState", "UndoStack", "Origin", "StudioDocument", "beats_from_timeline", "timeline_from_beats",
    "cycle_seconds", "total_seconds", "state_from_exercise", "exercise_from_state", "template_state",
    "new_exercise_id", "slugify", "unique_name", "new_key", "spec_for_file",
]
