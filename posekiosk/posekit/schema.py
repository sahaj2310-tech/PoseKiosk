"""The authored exercise format ``posekiosk.exercise/1`` (docs/ARCHITECTURE.md section 8).

An exercise file is what an administrator authors in the pose studio (or by hand): key poses of the canonical
mannequin, a timeline of moves and holds between them, how the timeline is repeated and mirrored, and optional scoring
overrides. This module defines the in-memory form (dataclasses), the strict validator and the canonical document form;
:mod:`posekiosk.posekit.io` reads and writes files, :mod:`posekiosk.posekit.compiler` turns an :class:`Exercise` into a
``CompiledExercise``.

Validation
----------
:func:`parse_exercise` checks a decoded JSON document and returns *every* problem it finds at once, each as a
:class:`ValidationIssue` with a path (``keyframes.left.pose.l_elbw``), a machine-readable code and a message in Korean
and in English that an administrator can act on ("unknown joint 'l_elbw' (did you mean 'l_elbow'?)"). Errors block
loading; warnings (a keyframe the timeline never uses, a timeline that jumps between poses) do not. A joint written in
anatomical angles is checked against the range table of :mod:`posekiosk.kinematics.limits` the way that module judges a
rotation: it is valid when *some* description of it is inside the limits - either angle branch, and for shoulders and
hips either reading (normative or flexion-first) - so every pose ``posekiosk.kinematics.anatomy.spec_from_pose`` writes for
an in-limit pose validates. Only for a joint outside the limits by every reading are the authored angles outside their
own ranges reported. Raw quaternions are checked by the compiler, which reports them as warnings.

Canonical form
--------------
Numbers are rounded to :data:`DECIMALS` decimal places when parsed (:func:`canonical_number`), so a document that has
been loaded once is in canonical form and survives any number of save / load round trips unchanged. Joints are kept in
skeleton order and angles in the order of ``anatomy.ANGLE_NAMES``; override maps list segment groups first, then
segments, both in skeleton-table order; cue ids are sorted. Keyframes and timeline steps keep the author's order.
:func:`exercise_to_dict` returns the document with every key in canonical order.

Conventions (normative for authors)
-----------------------------------
* A keyframe pose is a sparse map ``joint -> anatomical angles in degrees`` (``{"lateral": 25}``) or a raw quaternion
  (``{"q": [w, x, y, z]}``); unlisted joints are neutral, or taken from the keyframe named by ``inherit``.
* The authored timeline is the **left** side. ``sides`` mirrors it for the right side; the compiler generates the
  mirrored keyframes under the keys ``<key>~m`` (``~`` is therefore not allowed in authored names).
* A ``hold`` is measured from the pose it was approached from: the start of the ``move`` that led into it.
* ``facing``: ``front`` faces the screen; ``left`` / ``right`` mean turned 90 degrees toward the visitor's own left /
  right (so the right / left side of the body faces the camera); ``back``; ``any`` (no preference); ``auto`` lets the
  compiler's view planning choose (:mod:`posekiosk.posekit.viewplan`).
* Override maps (``importance``, ``dead_deg``, ``tolerance_deg``) accept segment names and segment group names
  (``limb``, ``trunk``, ``head``, ``foot``, ``hand``); a segment entry wins over its group's entry, and a keyframe's own
  ``scoring`` block wins over the exercise-level one.
* ``scoring.relations`` is ``"auto"`` (the contacts the pose makes, and placements between two limbs it moves, inferred
  by the compiler), ``"none"`` (no inference) or a list of entries merged over the inferred ones. An entry for a pair
  the compiler inferred changes its parameters (``radius``, ``tolerance``, ``weight``, ``critical``) or removes it
  (``"remove": true``), in every keyframe or only in those listed in ``keys``. An entry for a pair that was not
  inferred **adds** a relation - only to the keyframes it names in ``keys`` (an entry in a keyframe's own ``scoring``
  block names its keyframe), with the expected offset taken from that keyframe's geometry. A relation an entry names
  has ``weight`` 1 unless the entry gives one. Radii and tolerances are fractions of stature.
* Keys of the top-level object that start with ``_`` (``"_comment"``) are ignored by the compiler and preserved.
"""
from __future__ import annotations

import difflib
import math
import numbers
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.skeleton_def import (
    END_JOINTS,
    JOINT_INDEX,
    JOINT_NAMES,
    LANDMARK_INDEX,
    LANDMARK_NAMES,
    SEGMENT_GROUPS,
    SEGMENT_INDEX,
    SEGMENT_NAMES,
)
from ..core.types import Pose
from ..kinematics.anatomy import ANGLE_NAMES, pose_from_spec, to_quat
from ..kinematics.limits import JOINT_LIMITS, limit_violations

SCHEMA_ID = "posekiosk.exercise/1"
CATEGORIES: tuple[str, ...] = ("neck", "shoulder", "trunk", "hip", "leg", "balance", "full")
FACINGS: tuple[str, ...] = ("auto", "front", "left", "right", "back", "any")
SIDES: tuple[str, ...] = ("none", "alternate", "left_then_right")
#: Languages every visitor-facing text must provide.
LANGUAGES: tuple[str, ...] = ("ko", "en")
#: Suffix of generated mirror keys (``"left" -> "left~m"``).
MIRROR_SUFFIX = "~m"
#: Key of the generated neutral standing pose (used when a hold has nothing else to be measured from).
REST_KEY = "~rest"
#: Decimal places kept for every number of a document.
DECIMALS = 8
#: Canonical order of the top-level keys (unknown ``_*`` keys follow, sorted).
FIELD_ORDER: tuple[str, ...] = (
    "schema", "id", "name", "category", "difficulty", "about", "facing", "keyframes", "timeline", "sides",
    "repetitions", "scoring", "cues",
)
_SCORING_FIELDS: tuple[str, ...] = (
    "importance", "dead_deg", "tolerance_deg", "relations", "critical", "safe_overshoot", "difficulty_scale", "pass",
)
_KEY_SCORING_FIELDS: tuple[str, ...] = ("importance", "dead_deg", "tolerance_deg", "relations", "critical")
_KEYFRAME_FIELDS: tuple[str, ...] = ("pose", "inherit", "label", "scoring")
_ENTRY_FIELDS: tuple[str, ...] = ("move", "hold", "seconds", "return", "weight")
_RELATION_FIELDS: tuple[str, ...] = ("a", "b", "radius", "tolerance", "weight", "critical", "remove", "keys", "label")

#: Allowed ranges of numeric fields: (low, high).
RANGES: dict[str, tuple[float, float]] = {
    "difficulty": (1, 5),
    "repetitions": (1, 50),
    "seconds": (0.05, 600.0),
    "entry_weight": (0.0, 10.0),
    "importance": (0.0, 10.0),
    "dead_deg": (0.0, 45.0),
    "tolerance_deg": (0.5, 90.0),
    "safe_overshoot": (0.0, 1.0),
    "difficulty_scale": (0.25, 4.0),
    "pass": (0.0, 1.0),
    "radius": (0.0, 0.5),
    "tolerance": (0.005, 0.5),
    "relation_weight": (0.0, 10.0),
    "quaternion": (-1e6, 1e6),
}

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
_CUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_LANG_RE = re.compile(r"^[a-z]{2}(-[A-Za-z0-9]{2,8})?$")

Severity = Literal["error", "warning"]


# ------------------------------------------------------------------------------------------------------------ numbers
def format_number(value: float | int) -> str:
    """Canonical text of a number: integers as they are, floats with at most :data:`DECIMALS` decimals, no exponent,
    no trailing zeros, no negative zero (``25.0 -> "25"``, ``-0.0 -> "0"``, ``0.1 + 0.2 -> "0.3"``)."""
    if isinstance(value, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(value, numbers.Integral):
        return str(int(value))
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{x!r} cannot be written to an exercise file")
    text = f"{x:.{DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "", "-") else text


def canonical_number(value: float | int) -> float:
    """The float an exercise file stores for ``value`` (``float(format_number(value))``)."""
    return float(format_number(float(value)))


# --------------------------------------------------------------------------------------------------- data classes
@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One problem found in an exercise document."""

    path: str  #: where in the document, e.g. ``keyframes.left.pose.l_elbw`` or ``timeline[2].move[1]``
    code: str  #: machine-readable kind, e.g. ``unknown_joint``
    ko: str  #: message in Korean
    en: str  #: message in English
    severity: Severity = "error"

    def message(self, lang: str = "ko") -> str:
        """The message in ``lang`` (``"ko"`` or ``"en"``)."""
        return self.ko if lang == "ko" else self.en

    def __str__(self) -> str:
        return f"{self.path or '(document)'}: {self.ko} / {self.en}"


class ExerciseValidationError(ValueError):
    """An exercise document has errors. ``issues`` lists all of them (and any warnings found on the way).

    The first line of the message names the source and the first error in both languages, so a one-line log entry or
    an admin status line is already useful; every further error follows on its own line.
    """

    def __init__(self, issues: Iterable[ValidationIssue], source: str = "") -> None:
        self.issues: list[ValidationIssue] = list(issues)
        self.source = source
        errors = self.errors
        where = source or "exercise"
        if errors:
            head = f"{where}: {len(errors)} error(s); {errors[0]}"
            lines = [head] + [f"  {issue}" for issue in errors[1:]]
        else:
            lines = [f"{where}: invalid exercise"]
        super().__init__("\n".join(lines))

    @property
    def errors(self) -> list[ValidationIssue]:
        """The issues that block loading."""
        return [i for i in self.issues if i.severity == "error"]


@dataclass(slots=True)
class RelationSpec:
    """An authored relation entry (``scoring.relations`` item). Lengths are fractions of stature.

    ``None`` fields keep the inferred value (for an inferred pair) or take the compiler default (for a new one).
    """

    a: str  #: landmark name
    b: str  #: landmark name
    radius: float | None = None  #: full-marks distance from the expected offset
    tolerance: float | None = None  #: width of the decay beyond the radius
    weight: float | None = None  #: importance
    critical: bool | None = None  #: a clear failure caps the score
    remove: bool = False  #: drop the inferred relation of this pair
    keys: tuple[str, ...] = ()  #: exercise level only: keyframes the entry applies to (empty = all)
    label: str = ""  #: name used by cues (default ``"<a>-<b>"``)


@dataclass(slots=True)
class KeyScoring:
    """Per-keyframe scoring overrides (merged over the exercise-level ones). ``None`` = nothing to override."""

    importance: dict[str, float] | None = None
    dead_deg: dict[str, float] | None = None
    tolerance_deg: dict[str, float] | None = None
    relations: list[RelationSpec] | None = None
    critical: list[str] | None = None


@dataclass(slots=True)
class ScoringSpec:
    """Exercise-level scoring options (section 8). ``None`` maps mean ``"auto"`` (compiler defaults)."""

    importance: dict[str, float] | None = None
    dead_deg: dict[str, float] | None = None
    tolerance_deg: dict[str, float] | None = None
    relations: str | list[RelationSpec] = "auto"  #: ``"auto"``, ``"none"`` or entries merged over the inferred ones
    critical: list[str] = field(default_factory=list)  #: segment names whose clear failure caps the score
    safe_overshoot: float = 0.15
    difficulty_scale: float = 1.0  #: multiplies every tolerance scale
    pass_score: float = 0.7  #: file key ``"pass"``


@dataclass(slots=True)
class Keyframe:
    """One authored key pose."""

    pose: dict[str, dict[str, Any]] = field(default_factory=dict)  #: joint -> {angle: degrees} or {"q": [w, x, y, z]}
    inherit: str | None = None  #: keyframe whose pose fills the joints not listed here
    label: dict[str, str] = field(default_factory=dict)  #: optional display name per language
    scoring: KeyScoring | None = None


@dataclass(slots=True)
class TimelineEntry:
    """One timeline step: ``move`` from ``keys[0]`` to ``keys[1]``, or ``hold`` ``keys[0]``."""

    kind: Literal["move", "hold"]
    keys: tuple[str, ...]
    seconds: float  #: move: nominal duration; hold: required hold time
    returning: bool | None = None  #: file key ``"return"``; ``None`` = decided by the compiler
    weight: float | None = None  #: share in the repetition score; ``None`` = compiler default

    @property
    def start(self) -> str:
        """The key the step starts from (for a hold: the held key itself)."""
        return self.keys[0]

    @property
    def goal(self) -> str:
        """The key the step ends at."""
        return self.keys[-1]


@dataclass(slots=True)
class Exercise:
    """An authored exercise (``*.exercise.json``), validated and in canonical form."""

    id: str
    name: dict[str, str]
    keyframes: dict[str, Keyframe]
    timeline: list[TimelineEntry]
    category: str = "full"
    difficulty: int = 1
    about: dict[str, str] = field(default_factory=dict)
    facing: str = "auto"
    sides: str = "none"
    repetitions: int = 1
    scoring: ScoringSpec = field(default_factory=ScoringSpec)
    cues: dict[str, dict[str, str]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)  #: preserved top-level ``_*`` keys
    schema: str = SCHEMA_ID


# ------------------------------------------------------------------------------------------------------- messages
@dataclass(frozen=True, slots=True)
class _Bi:
    ko: str
    en: str


_NO_HINT = _Bi("", "")
_T_OBJECT = _Bi("객체 { }", "an object { }")
_T_LIST = _Bi("목록 [ ]", "a list [ ]")
_T_TEXT = _Bi("문자열", "a text string")
_T_NUMBER = _Bi("숫자", "a number")
_T_BOOL = _Bi("true 또는 false", "true or false")
_LANG_NAMES = {"ko": _Bi("한국어", "Korean"), "en": _Bi("영어", "English")}

#: code -> (Korean template, English template). Placeholders may be plain values or ``_Bi`` pairs.
_MESSAGES: dict[str, tuple[str, str]] = {
    "json": ("JSON 문법 오류 (줄 {line}, 열 {col}): {detail}", "JSON syntax error (line {line}, column {col}): {detail}"),
    "json_number": ("JSON에 쓸 수 없는 숫자입니다: {got}", "number not allowed in JSON: {got}"),
    "duplicate_key": ("한 객체 안에 같은 이름이 두 번 있습니다: '{key}'", "the key '{key}' appears twice in one object"),
    "type": ("{expected} 값이어야 합니다 (현재: {got})", "must be {expected} (got {got})"),
    "missing": ("필수 항목이 없습니다: '{field}'", "required field '{field}' is missing"),
    "unknown_field": ("알 수 없는 항목입니다: '{field}'{hint}", "unknown field '{field}'{hint}"),
    "schema": ("지원하지 않는 형식입니다: {got} ('{expected}' 이어야 합니다)", "unsupported format {got} (expected '{expected}')"),
    "id": (
        "ID 형식이 잘못되었습니다: {got} (영문 소문자로 시작하고 소문자·숫자·밑줄만 쓰는 2~64자)",
        "invalid id {got}: use 2-64 lowercase letters, digits or underscores, starting with a letter",
    ),
    "language": ("{lang} 문구가 없습니다 ('{lang_code}')", "the {lang} text ('{lang_code}') is missing"),
    "language_code": ("언어 코드가 잘못되었습니다: '{lang_code}'", "invalid language code '{lang_code}'"),
    "choice": ("허용되지 않는 값입니다: {got} (가능한 값: {choices})", "{got} is not allowed (choose one of: {choices})"),
    "range": ("허용 범위를 벗어났습니다: {got} (허용 {lo} ~ {hi})", "{got} is out of range (allowed {lo} to {hi})"),
    "integer": ("정수여야 합니다 (현재: {got})", "must be a whole number (got {got})"),
    "key_name": (
        "키프레임 이름 형식이 잘못되었습니다: {got} (영문자로 시작, 영문자·숫자·밑줄·하이픈만, 48자 이내; '~'는 자동 생성 이름에 예약됨)",
        "invalid keyframe name {got}: start with a letter, then letters, digits, '_' or '-', at most 48 "
        "('~' is reserved for generated names)",
    ),
    "unknown_joint": ("알 수 없는 관절입니다: '{joint}'{hint}", "unknown joint '{joint}'{hint}"),
    "end_joint": ("끝점 관절에는 회전을 줄 수 없습니다: '{joint}'", "'{joint}' is an end point and cannot be rotated"),
    "unknown_angle": (
        "'{joint}' 관절에는 '{angle}' 각도가 없습니다 (가능한 각도: {valid}){hint}",
        "joint '{joint}' has no angle '{angle}' (valid: {valid}){hint}",
    ),
    "angle_range": (
        "해부학적 가동 범위를 벗어난 각도입니다: {joint} {angle} = {value}° (허용 {lo}° ~ {hi}°)",
        "angle outside the anatomical range: {joint} {angle} = {value} deg (allowed {lo} to {hi} deg)",
    ),
    "quaternion": (
        "쿼터니언은 [w, x, y, z] 네 개의 유한한 숫자여야 하며 모두 0일 수 없습니다",
        "a quaternion must be four finite numbers [w, x, y, z], not all zero",
    ),
    "q_mixed": ("'q'(쿼터니언)와 해부학적 각도를 함께 쓸 수 없습니다: '{joint}'", "'{joint}': 'q' cannot be combined with anatomical angles"),
    "unknown_keyframe": ("없는 키프레임을 가리킵니다: '{key}'{hint}", "refers to an unknown keyframe '{key}'{hint}"),
    "inherit_cycle": ("키프레임 상속이 순환합니다: {chain}", "keyframe inheritance goes round in a loop: {chain}"),
    "timeline_entry": (
        "타임라인 단계에는 'move' 또는 'hold' 중 정확히 하나가 있어야 합니다",
        "a timeline step needs exactly one of 'move' or 'hold'",
    ),
    "move_keys": ("'move'에는 [시작, 끝] 두 키프레임 이름이 필요합니다", "'move' needs two keyframe names [from, to]"),
    "move_same": (
        "시작과 끝이 같은 이동입니다: '{key}' (자세를 유지하려면 'hold'를 쓰세요)",
        "a move from '{key}' to itself (use 'hold' to stay in a pose)",
    ),
    "return_hold": ("'return'은 'move' 단계에만 쓸 수 있습니다", "'return' applies to 'move' steps only"),
    "empty": ("비어 있습니다: 하나 이상 필요합니다", "is empty: at least one entry is required"),
    "unknown_segment": ("알 수 없는 신체 분절입니다: '{name}'{hint}", "unknown body segment '{name}'{hint}"),
    "unknown_landmark": ("알 수 없는 신체 지점입니다: '{name}'{hint}", "unknown landmark '{name}'{hint}"),
    "relation_same": ("관계의 두 지점이 같습니다: '{name}'", "a relation needs two different landmarks (got '{name}' twice)"),
    "duplicate": ("중복된 항목입니다: '{name}'", "'{name}' is listed twice"),
    "cue_id": ("큐 ID 형식이 잘못되었습니다: {got}", "invalid cue id {got}"),
    "label": ("이름 형식이 잘못되었습니다: {got} (영문자·숫자·밑줄·점·하이픈)", "invalid label {got} (letters, digits, '_', '.', '-')"),
    "keys_level": (
        "'keys'는 운동 전체의 scoring.relations 항목에만 쓸 수 있습니다",
        "'keys' is only allowed in exercise-level scoring.relations entries",
    ),
    # files (posekiosk.posekit.io)
    "unreadable": ("파일을 읽을 수 없습니다: {detail}", "cannot read the file: {detail}"),
    "encoding": ("UTF-8 텍스트 파일이 아닙니다", "not a UTF-8 text file"),
    # warnings
    "unused_keyframe": ("타임라인에서 쓰이지 않는 키프레임입니다: '{key}'", "keyframe '{key}' is not used by the timeline"),
    "discontinuous": (
        "타임라인이 '{end}' 자세에서 끝났는데 다음 단계는 '{start}' 자세에서 시작합니다",
        "the timeline is at '{end}' but the next step starts from '{start}'",
    ),
    "file_name": (
        "파일 이름이 ID와 다릅니다: '{file}' ('{expected}' 이어야 합니다)",
        "the file name '{file}' does not match the id (expected '{expected}')",
    ),
    "duplicate_id": ("같은 ID를 쓰는 파일이 또 있습니다: '{other}' (무시됨)", "another file uses the same id: '{other}' (ignored)"),
}


def _issue(path: str, code: str, severity: Severity = "error", **kw: Any) -> ValidationIssue:
    ko_t, en_t = _MESSAGES[code]
    ko = ko_t.format(**{k: (v.ko if isinstance(v, _Bi) else v) for k, v in kw.items()})
    en = en_t.format(**{k: (v.en if isinstance(v, _Bi) else v) for k, v in kw.items()})
    return ValidationIssue(path, code, ko, en, severity)


def make_issue(path: str, code: str, severity: Severity = "error", **values: Any) -> ValidationIssue:
    """A :class:`ValidationIssue` from the bilingual message table (used by :mod:`posekiosk.posekit.io`)."""
    return _issue(path, code, severity, **values)


def is_valid_id(text: str) -> bool:
    """True when ``text`` is a valid exercise id (also safe as a file name)."""
    return isinstance(text, str) and bool(_ID_RE.match(text))


def _show(value: Any) -> str:
    """Short, human-readable rendering of a JSON value for messages."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, numbers.Real):
        try:
            return format_number(value)
        except ValueError:
            return str(value)
    if isinstance(value, str):
        return f"'{value}'" if len(value) <= 40 else f"'{value[:37]}...'"
    if isinstance(value, Mapping):
        return "{...}"
    if isinstance(value, (list, tuple)):
        return "[...]"
    return type(value).__name__


def _hint(name: str, candidates: Iterable[str]) -> _Bi:
    close = difflib.get_close_matches(str(name), list(candidates), n=1, cutoff=0.6)
    if not close:
        return _NO_HINT
    return _Bi(f" (혹시 '{close[0]}'?)", f" (did you mean '{close[0]}'?)")


def _join(path: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else key


# --------------------------------------------------------------------------------------------------------- parsing
class _Parser:
    """Collects issues while turning a decoded JSON document into an :class:`Exercise`."""

    def __init__(self) -> None:
        self.issues: list[ValidationIssue] = []

    # ------------------------------------------------------------------ reporting
    def error(self, path: str, code: str, **kw: Any) -> None:
        self.issues.append(_issue(path, code, "error", **kw))

    def warn(self, path: str, code: str, **kw: Any) -> None:
        self.issues.append(_issue(path, code, "warning", **kw))

    def type_error(self, path: str, expected: _Bi, got: Any) -> None:
        self.error(path, "type", expected=expected, got=_show(got))

    # ------------------------------------------------------------------ primitives
    def mapping(self, path: str, value: Any) -> Mapping[str, Any] | None:
        if isinstance(value, Mapping):
            return value
        self.type_error(path, _T_OBJECT, value)
        return None

    def fields(self, path: str, obj: Mapping[str, Any], allowed: tuple[str, ...], top: bool = False) -> None:
        for key in obj:
            if key in allowed or (top and isinstance(key, str) and key.startswith("_")):
                continue
            self.error(_join(path, str(key)), "unknown_field", field=key, hint=_hint(str(key), allowed))

    def text(self, path: str, value: Any) -> str | None:
        if isinstance(value, str):
            return value
        self.type_error(path, _T_TEXT, value)
        return None

    def boolean(self, path: str, value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        self.type_error(path, _T_BOOL, value)
        return None

    def number(self, path: str, value: Any, rng: tuple[float, float], integer: bool = False) -> float | int | None:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            self.type_error(path, _T_NUMBER, value)
            return None
        if not isinstance(value, numbers.Integral):
            value = float(value)
            if not math.isfinite(value):
                self.error(path, "json_number", got=_show(value))
                return None
        if integer:
            if isinstance(value, float) and not value.is_integer():
                self.error(path, "integer", got=_show(value))
                return None
            value = int(value)
        lo, hi = rng
        if not lo <= value <= hi:
            self.error(path, "range", got=_show(value), lo=_show(lo), hi=_show(hi))
            return None
        return value if integer else canonical_number(value)

    def choice(self, path: str, value: Any, choices: tuple[str, ...]) -> str | None:
        if not isinstance(value, str):
            self.type_error(path, _T_TEXT, value)
            return None
        if value not in choices:
            self.error(path, "choice", got=_show(value), choices=", ".join(choices))
            return None
        return value

    def languages(self, path: str, value: Any, need: Severity | None) -> dict[str, str]:
        """A ``{language: text}`` map; ``need`` says how a missing Korean or English text is reported."""
        obj = self.mapping(path, value)
        if obj is None:
            return {}
        out: dict[str, str] = {}
        for code, text in obj.items():
            sub = _join(path, str(code))
            if not isinstance(code, str) or not _LANG_RE.match(code):
                self.error(sub, "language_code", lang_code=code)
                continue
            checked = self.text(sub, text)
            if checked is not None:
                out[code] = checked
        if need is not None:
            for code in LANGUAGES:
                if not out.get(code, "").strip():
                    issue = _issue(_join(path, code), "language", need, lang=_LANG_NAMES[code], lang_code=code)
                    self.issues.append(issue)
        return _ordered_languages(out)

    # ------------------------------------------------------------------ poses
    def pose(self, path: str, value: Any) -> dict[str, dict[str, Any]]:
        obj = self.mapping(path, value)
        if obj is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for joint, entry in obj.items():
            jpath = _join(path, str(joint))
            if joint not in JOINT_INDEX:
                self.error(jpath, "unknown_joint", joint=joint, hint=_hint(str(joint), ANGLE_NAMES))
                continue
            if joint in END_JOINTS:
                self.error(jpath, "end_joint", joint=joint)
                continue
            spec = self.mapping(jpath, entry)
            if spec is None:
                continue
            if "q" in spec:
                if len(spec) != 1:
                    self.error(jpath, "q_mixed", joint=joint)
                    continue
                q = self.quaternion(_join(jpath, "q"), spec["q"])
                if q is not None:
                    out[joint] = {"q": q}
                continue
            angles: dict[str, float] = {}
            valid = ANGLE_NAMES[joint]
            for name, raw in spec.items():
                apath = _join(jpath, str(name))
                if name not in valid:
                    self.error(apath, "unknown_angle", joint=joint, angle=name, valid=", ".join(valid),
                               hint=_hint(str(name), valid))
                    continue
                v = self.number(apath, raw, (-360.0, 360.0))
                if v is None:
                    continue
                angles[name] = float(v)
            out[joint] = {n: angles[n] for n in valid if n in angles}
        self.joint_ranges(path, out)
        return {j: out[j] for j in JOINT_NAMES if j in out}

    def joint_ranges(self, path: str, pose: dict[str, dict[str, Any]]) -> None:
        """Range of motion of every joint written in angles, judged as :mod:`posekiosk.kinematics.limits` judges it: the
        rotation is inside the limits when *some* description of it is (either branch, and for shoulders and hips
        either reading). For a joint that is not, every authored angle outside its own range is reported (and drops
        out of the pose). This is what lets the studio's ``spec_from_pose`` always write a valid file."""
        joints = [j for j, entry in pose.items() if entry and "q" not in entry]
        if not joints:
            return
        quat = Pose.rest().quat
        for joint in joints:
            quat[JOINT_INDEX[joint]] = to_quat(joint, **pose[joint])
        for joint, excess in limit_violations(quat).items():
            if joint not in joints:
                continue
            entry = pose[joint]
            outside = [name for name, v in entry.items() if not (JOINT_LIMITS[joint][name][0] - 1e-9 <= v
                                                                 <= JOINT_LIMITS[joint][name][1] + 1e-9)]
            for name in outside or [n for n in excess if n in entry] or list(entry):
                lo, hi = JOINT_LIMITS[joint][name]
                self.error(_join(_join(path, joint), name), "angle_range", joint=joint, angle=name,
                           value=_show(entry[name]), lo=_show(lo), hi=_show(hi))
            for name in outside:
                del entry[name]

    def quaternion(self, path: str, value: Any) -> list[float] | None:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            self.error(path, "quaternion")
            return None
        nums: list[float] = []
        for v in value:
            if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)):
                self.error(path, "quaternion")
                return None
            nums.append(canonical_number(v))
        if math.sqrt(sum(v * v for v in nums)) < 1e-6:
            self.error(path, "quaternion")
            return None
        return nums

    # ------------------------------------------------------------------ scoring
    def override_map(self, path: str, value: Any, rng: tuple[float, float]) -> dict[str, float] | None:
        if value == "auto" or value is None:
            return None
        obj = self.mapping(path, value)
        if obj is None:
            return None
        out: dict[str, float] = {}
        names = SEGMENT_GROUPS + SEGMENT_NAMES
        for name, raw in obj.items():
            sub = _join(path, str(name))
            if name not in SEGMENT_INDEX and name not in SEGMENT_GROUPS:
                self.error(sub, "unknown_segment", name=name, hint=_hint(str(name), names))
                continue
            v = self.number(sub, raw, rng)
            if v is not None:
                out[name] = float(v)
        return _ordered_overrides(out) or None

    def segment_list(self, path: str, value: Any) -> list[str] | None:
        if not isinstance(value, (list, tuple)):
            self.type_error(path, _T_LIST, value)
            return None
        out: list[str] = []
        for i, name in enumerate(value):
            sub = _join(path, i)
            if not isinstance(name, str):
                self.type_error(sub, _T_TEXT, name)
                continue
            if name not in SEGMENT_INDEX:
                self.error(sub, "unknown_segment", name=name, hint=_hint(name, SEGMENT_NAMES))
                continue
            if name in out:
                self.error(sub, "duplicate", name=name)
                continue
            out.append(name)
        return sorted(out, key=SEGMENT_INDEX.__getitem__)

    def relation(self, path: str, value: Any, allow_keys: bool) -> RelationSpec | None:
        obj = self.mapping(path, value)
        if obj is None:
            return None
        self.fields(path, obj, _RELATION_FIELDS)
        ok = True
        names: list[str] = []
        for end in ("a", "b"):
            if end not in obj:
                self.error(_join(path, end), "missing", field=end)
                ok = False
                continue
            name = self.text(_join(path, end), obj[end])
            if name is None:
                ok = False
                continue
            if name not in LANDMARK_INDEX:
                self.error(_join(path, end), "unknown_landmark", name=name, hint=_hint(name, LANDMARK_NAMES))
                ok = False
                continue
            names.append(name)
        if ok and names[0] == names[1]:
            self.error(path, "relation_same", name=names[0])
            ok = False
        spec = RelationSpec(a=names[0] if len(names) > 0 else "", b=names[1] if len(names) > 1 else "")
        if "radius" in obj:
            v = self.number(_join(path, "radius"), obj["radius"], RANGES["radius"])
            ok = ok and v is not None
            spec.radius = None if v is None else float(v)
        if "tolerance" in obj:
            v = self.number(_join(path, "tolerance"), obj["tolerance"], RANGES["tolerance"])
            ok = ok and v is not None
            spec.tolerance = None if v is None else float(v)
        if "weight" in obj:
            v = self.number(_join(path, "weight"), obj["weight"], RANGES["relation_weight"])
            ok = ok and v is not None
            spec.weight = None if v is None else float(v)
        if "critical" in obj:
            b = self.boolean(_join(path, "critical"), obj["critical"])
            ok = ok and b is not None
            spec.critical = b
        if "remove" in obj:
            b = self.boolean(_join(path, "remove"), obj["remove"])
            ok = ok and b is not None
            spec.remove = bool(b)
        if "keys" in obj:
            if not allow_keys:
                self.error(_join(path, "keys"), "keys_level")
                ok = False
            elif not isinstance(obj["keys"], (list, tuple)):
                self.type_error(_join(path, "keys"), _T_LIST, obj["keys"])
                ok = False
            else:
                keys: list[str] = []
                for i, k in enumerate(obj["keys"]):
                    t = self.text(_join(_join(path, "keys"), i), k)
                    if t is None:
                        ok = False
                    elif t not in keys:
                        keys.append(t)
                spec.keys = tuple(keys)
        if "label" in obj:
            label = self.text(_join(path, "label"), obj["label"])
            if label is not None and not _LABEL_RE.match(label):
                self.error(_join(path, "label"), "label", got=_show(label))
                label = None
            ok = ok and label is not None
            spec.label = label or ""
        return spec if ok else None

    def relations(self, path: str, value: Any, allow_keys: bool) -> list[RelationSpec] | None:
        if not isinstance(value, (list, tuple)):
            self.type_error(path, _T_LIST, value)
            return None
        out = []
        for i, entry in enumerate(value):
            rel = self.relation(_join(path, i), entry, allow_keys)
            if rel is not None:
                out.append(rel)
        return out

    def scoring(self, path: str, value: Any) -> ScoringSpec:
        spec = ScoringSpec()
        obj = self.mapping(path, value)
        if obj is None:
            return spec
        self.fields(path, obj, _SCORING_FIELDS)
        spec.importance = self.override_map(_join(path, "importance"), obj.get("importance"), RANGES["importance"])
        spec.dead_deg = self.override_map(_join(path, "dead_deg"), obj.get("dead_deg"), RANGES["dead_deg"])
        spec.tolerance_deg = self.override_map(_join(path, "tolerance_deg"), obj.get("tolerance_deg"), RANGES["tolerance_deg"])
        rel = obj.get("relations", "auto")
        if rel in ("auto", "none"):
            spec.relations = rel
        elif isinstance(rel, str):
            self.error(_join(path, "relations"), "choice", got=_show(rel), choices="auto, none, [...]")
        else:
            parsed = self.relations(_join(path, "relations"), rel, allow_keys=True)
            spec.relations = parsed if parsed is not None else "auto"
        if "critical" in obj:
            spec.critical = self.segment_list(_join(path, "critical"), obj["critical"]) or []
        for name, attr in (("safe_overshoot", "safe_overshoot"), ("difficulty_scale", "difficulty_scale"), ("pass", "pass_score")):
            if name in obj:
                v = self.number(_join(path, name), obj[name], RANGES[name])
                if v is not None:
                    setattr(spec, attr, float(v))
        return spec

    def key_scoring(self, path: str, value: Any) -> KeyScoring | None:
        obj = self.mapping(path, value)
        if obj is None:
            return None
        self.fields(path, obj, _KEY_SCORING_FIELDS)
        ks = KeyScoring(
            importance=self.override_map(_join(path, "importance"), obj.get("importance"), RANGES["importance"]),
            dead_deg=self.override_map(_join(path, "dead_deg"), obj.get("dead_deg"), RANGES["dead_deg"]),
            tolerance_deg=self.override_map(_join(path, "tolerance_deg"), obj.get("tolerance_deg"), RANGES["tolerance_deg"]),
        )
        if "relations" in obj:
            ks.relations = self.relations(_join(path, "relations"), obj["relations"], allow_keys=False)
        if "critical" in obj:
            ks.critical = self.segment_list(_join(path, "critical"), obj["critical"])
        empty = all(getattr(ks, f) is None for f in _KEY_SCORING_FIELDS)
        return None if empty else ks

    # ------------------------------------------------------------------ structure
    def keyframe(self, path: str, value: Any) -> Keyframe | None:
        obj = self.mapping(path, value)
        if obj is None:
            return None
        self.fields(path, obj, _KEYFRAME_FIELDS)
        kf = Keyframe(pose=self.pose(_join(path, "pose"), obj.get("pose", {})))
        if "inherit" in obj and obj["inherit"] is not None:
            kf.inherit = self.text(_join(path, "inherit"), obj["inherit"])
        if "label" in obj:
            kf.label = self.languages(_join(path, "label"), obj["label"], need="warning")
        if "scoring" in obj:
            kf.scoring = self.key_scoring(_join(path, "scoring"), obj["scoring"])
        return kf

    def entry(self, path: str, value: Any) -> TimelineEntry | None:
        obj = self.mapping(path, value)
        if obj is None:
            return None
        self.fields(path, obj, _ENTRY_FIELDS)
        has_move, has_hold = "move" in obj, "hold" in obj
        if has_move == has_hold:
            self.error(path, "timeline_entry")
            return None
        keys: tuple[str, ...] | None = None
        kind: Literal["move", "hold"]
        if has_move:
            kind = "move"
            raw = obj["move"]
            if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(k, str) for k in raw):
                keys = (str(raw[0]), str(raw[1]))
            else:
                self.error(_join(path, "move"), "move_keys")
        else:
            kind = "hold"
            held = self.text(_join(path, "hold"), obj["hold"])
            keys = None if held is None else (held,)
        seconds = None
        if "seconds" not in obj:
            self.error(_join(path, "seconds"), "missing", field="seconds")
        else:
            seconds = self.number(_join(path, "seconds"), obj["seconds"], RANGES["seconds"])
        returning = None
        if "return" in obj:
            if kind == "hold":
                self.error(_join(path, "return"), "return_hold")
            else:
                returning = self.boolean(_join(path, "return"), obj["return"])
        weight = None
        if "weight" in obj:
            weight = self.number(_join(path, "weight"), obj["weight"], RANGES["entry_weight"])
        if keys is None or seconds is None:
            return None
        return TimelineEntry(kind, keys, float(seconds), returning, None if weight is None else float(weight))

    # ------------------------------------------------------------------ the document
    def document(self, data: Any) -> Exercise | None:
        obj = self.mapping("", data)
        if obj is None:
            return None
        self.fields("", obj, FIELD_ORDER, top=True)
        for req in ("schema", "id", "name", "keyframes", "timeline"):
            if req not in obj:
                self.error(req, "missing", field=req)
        if "schema" in obj and obj["schema"] != SCHEMA_ID:
            self.error("schema", "schema", got=_show(obj["schema"]), expected=SCHEMA_ID)
        ex_id = ""
        if "id" in obj:
            t = self.text("id", obj["id"])
            if t is not None and not _ID_RE.match(t):
                self.error("id", "id", got=_show(t))
            ex_id = t or ""
        name = self.languages("name", obj["name"], need="error") if "name" in obj else {}
        category = self.choice("category", obj.get("category", "full"), CATEGORIES) or "full"
        difficulty = self.number("difficulty", obj.get("difficulty", 1), RANGES["difficulty"], integer=True)
        about = self.languages("about", obj["about"], need="warning") if "about" in obj else {}
        facing = self.choice("facing", obj.get("facing", "auto"), FACINGS) or "auto"
        sides = self.choice("sides", obj.get("sides", "none"), SIDES) or "none"
        reps = self.number("repetitions", obj.get("repetitions", 1), RANGES["repetitions"], integer=True)

        keyframes: dict[str, Keyframe] = {}
        if "keyframes" in obj:
            kobj = self.mapping("keyframes", obj["keyframes"])
            if kobj is not None and not kobj:
                self.error("keyframes", "empty")
            for key, value in (kobj or {}).items():
                path = _join("keyframes", str(key))
                if not isinstance(key, str) or not _KEY_RE.match(key):
                    self.error(path, "key_name", got=_show(key))
                    continue
                kf = self.keyframe(path, value)
                if kf is not None:
                    keyframes[key] = kf

        timeline: list[TimelineEntry] = []
        positions: list[int] = []  # index of each parsed step in the document (for messages)
        if "timeline" in obj:
            raw = obj["timeline"]
            if not isinstance(raw, (list, tuple)):
                self.type_error("timeline", _T_LIST, raw)
            elif not raw:
                self.error("timeline", "empty")
            else:
                for i, value in enumerate(raw):
                    entry = self.entry(_join("timeline", i), value)
                    if entry is not None:
                        timeline.append(entry)
                        positions.append(i)

        scoring = self.scoring("scoring", obj["scoring"]) if "scoring" in obj else ScoringSpec()
        cues: dict[str, dict[str, str]] = {}
        if "cues" in obj:
            cobj = self.mapping("cues", obj["cues"])
            for cid, text in (cobj or {}).items():
                path = _join("cues", str(cid))
                if not isinstance(cid, str) or not _CUE_RE.match(cid):
                    self.error(path, "cue_id", got=_show(cid))
                    continue
                cues[cid] = self.languages(path, text, need="error")
        extra = {k: obj[k] for k in sorted(obj) if isinstance(k, str) and k.startswith("_")}

        self.cross_check(keyframes, timeline, positions, scoring, sides, int(reps or 1), obj)
        if any(i.severity == "error" for i in self.issues):
            return None
        return Exercise(
            id=ex_id, name=name, keyframes=keyframes, timeline=timeline, category=category,
            difficulty=int(difficulty or 1), about=about, facing=facing, sides=sides, repetitions=int(reps or 1),
            scoring=scoring, cues={k: cues[k] for k in sorted(cues)}, extra=extra,
        )

    def cross_check(
        self, keyframes: dict[str, Keyframe], timeline: list[TimelineEntry], positions: list[int], scoring: ScoringSpec,
        sides: str, repetitions: int, raw: Mapping[str, Any],
    ) -> None:
        """References between parts of the document: inheritance, timeline keys, relation keys, continuity."""
        known = list(keyframes)
        raw_kf = raw.get("keyframes") if isinstance(raw.get("keyframes"), Mapping) else {}
        bad_names = {k for k in (raw_kf or {}) if k not in keyframes}  # reported already; do not report twice
        # Inheritance: references and loops.
        for key, kf in keyframes.items():
            if kf.inherit is None:
                continue
            if kf.inherit not in keyframes:
                if kf.inherit not in bad_names:
                    self.error(_join(_join("keyframes", key), "inherit"), "unknown_keyframe", key=kf.inherit,
                               hint=_hint(kf.inherit, known))
                continue
        reported: set[frozenset[str]] = set()
        for key in keyframes:
            chain = [key]
            cur = keyframes[key].inherit
            while cur is not None and cur in keyframes:
                if cur in chain:
                    loop = chain[chain.index(cur):] + [cur]
                    sig = frozenset(loop)
                    if sig not in reported:
                        reported.add(sig)
                        self.error(_join(_join("keyframes", key), "inherit"), "inherit_cycle", chain=" -> ".join(loop))
                    break
                chain.append(cur)
                cur = keyframes[cur].inherit
        # Timeline references.
        for i, entry in enumerate(timeline):
            path = _join("timeline", positions[i])
            for j, key in enumerate(entry.keys):
                sub = _join(_join(path, entry.kind), j) if entry.kind == "move" else _join(path, "hold")
                if key not in keyframes and key not in bad_names:
                    self.error(sub, "unknown_keyframe", key=key, hint=_hint(key, known))
            if entry.kind == "move" and entry.keys[0] == entry.keys[1]:
                self.error(_join(path, "move"), "move_same", key=entry.keys[0])
        # Relation entries restricted to keyframes.
        if isinstance(scoring.relations, list):
            for i, rel in enumerate(scoring.relations):
                for j, key in enumerate(rel.keys):
                    if key not in keyframes and key not in bad_names:
                        self.error(f"scoring.relations[{i}].keys[{j}]", "unknown_keyframe", key=key, hint=_hint(key, known))
        if any(i.severity == "error" for i in self.issues) or not timeline:
            return
        # Warnings: unused keyframes and jumps between steps.
        used = {k for e in timeline for k in e.keys}
        bases = {kf.inherit for kf in keyframes.values() if kf.inherit}
        for key in keyframes:
            if key not in used and key not in bases:
                self.warn(_join("keyframes", key), "unused_keyframe", key=key)
        for i in range(1, len(timeline)):
            prev, cur = timeline[i - 1], timeline[i]
            if cur.kind == "move" and cur.start != prev.goal:
                self.warn(_join("timeline", positions[i]), "discontinuous", end=prev.goal, start=cur.start)
        repeats = repetitions > 1 or sides != "none"
        first, last = timeline[0], timeline[-1]
        if repeats and len(timeline) > 1 and first.kind == "move" and first.start != last.goal:
            self.warn(_join("timeline", 0), "discontinuous", end=last.goal, start=first.start)


def parse_exercise(data: Any) -> tuple[Exercise | None, list[ValidationIssue]]:
    """Validate a decoded JSON document and build the :class:`Exercise`.

    Returns ``(exercise, issues)``; ``exercise`` is ``None`` when any issue is an error. Every problem in the document
    is reported, not only the first.
    """
    parser = _Parser()
    exercise = parser.document(data)
    return exercise, parser.issues


def validate_exercise(exercise: Exercise) -> list[ValidationIssue]:
    """Every issue of an :class:`Exercise` built in code (it is checked through its document form)."""
    return parse_exercise(exercise_to_dict(exercise))[1]


# -------------------------------------------------------------------------------------------- canonical document
def _ordered_languages(texts: Mapping[str, str]) -> dict[str, str]:
    order = [c for c in LANGUAGES if c in texts] + sorted(c for c in texts if c not in LANGUAGES)
    return {c: texts[c] for c in order}


def _ordered_overrides(values: Mapping[str, float]) -> dict[str, float]:
    groups = [g for g in SEGMENT_GROUPS if g in values]
    segments = [s for s in SEGMENT_NAMES if s in values]
    return {k: values[k] for k in groups + segments}


def _pose_to_dict(pose: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for joint in [j for j in JOINT_NAMES if j in pose] + sorted(j for j in pose if j not in JOINT_INDEX):
        entry = pose[joint]
        if "q" in entry:
            out[joint] = {"q": [float(v) for v in entry["q"]]}
        else:
            names = ANGLE_NAMES.get(joint, ())
            order = [n for n in names if n in entry] + sorted(n for n in entry if n not in names)
            out[joint] = {n: entry[n] for n in order}
    return out


def _relation_to_dict(rel: RelationSpec) -> dict[str, Any]:
    d: dict[str, Any] = {"a": rel.a, "b": rel.b}
    if rel.radius is not None:
        d["radius"] = rel.radius
    if rel.tolerance is not None:
        d["tolerance"] = rel.tolerance
    if rel.weight is not None:
        d["weight"] = rel.weight
    if rel.critical is not None:
        d["critical"] = rel.critical
    if rel.remove:
        d["remove"] = True
    if rel.keys:
        d["keys"] = list(rel.keys)
    if rel.label:
        d["label"] = rel.label
    return d


def _overrides_to_value(values: Mapping[str, float] | None) -> Any:
    return "auto" if not values else _ordered_overrides(values)


def _key_scoring_to_dict(ks: KeyScoring) -> dict[str, Any]:
    d: dict[str, Any] = {}
    if ks.importance:
        d["importance"] = _ordered_overrides(ks.importance)
    if ks.dead_deg:
        d["dead_deg"] = _ordered_overrides(ks.dead_deg)
    if ks.tolerance_deg:
        d["tolerance_deg"] = _ordered_overrides(ks.tolerance_deg)
    if ks.relations is not None:
        d["relations"] = [_relation_to_dict(r) for r in ks.relations]
    if ks.critical is not None:
        d["critical"] = sorted(ks.critical, key=lambda s: SEGMENT_INDEX.get(s, 10**6))
    return d


def exercise_to_dict(exercise: Exercise) -> dict[str, Any]:
    """The document form of an exercise, every key in canonical order (plain JSON types only)."""
    ex = exercise
    keyframes: dict[str, Any] = {}
    for key, kf in ex.keyframes.items():
        d: dict[str, Any] = {"pose": _pose_to_dict(kf.pose)}
        if kf.inherit:
            d["inherit"] = kf.inherit
        if kf.label:
            d["label"] = _ordered_languages(kf.label)
        if kf.scoring is not None:
            ks = _key_scoring_to_dict(kf.scoring)
            if ks:
                d["scoring"] = ks
        keyframes[key] = d
    timeline: list[dict[str, Any]] = []
    for e in ex.timeline:
        d = {"move": [e.keys[0], e.keys[-1]]} if e.kind == "move" else {"hold": e.keys[0]}
        d["seconds"] = e.seconds
        if e.returning is not None:
            d["return"] = e.returning
        if e.weight is not None:
            d["weight"] = e.weight
        timeline.append(d)
    sc = ex.scoring
    if isinstance(sc.relations, str):
        relations: Any = sc.relations
    else:
        relations = [_relation_to_dict(r) for r in sc.relations]
    scoring = {
        "importance": _overrides_to_value(sc.importance),
        "dead_deg": _overrides_to_value(sc.dead_deg),
        "tolerance_deg": _overrides_to_value(sc.tolerance_deg),
        "relations": relations,
        "critical": sorted(sc.critical, key=lambda s: SEGMENT_INDEX.get(s, 10**6)),
        "safe_overshoot": sc.safe_overshoot,
        "difficulty_scale": sc.difficulty_scale,
        "pass": sc.pass_score,
    }
    doc: dict[str, Any] = {
        "schema": ex.schema,
        "id": ex.id,
        "name": _ordered_languages(ex.name),
        "category": ex.category,
        "difficulty": ex.difficulty,
        "about": _ordered_languages(ex.about),
        "facing": ex.facing,
        "keyframes": keyframes,
        "timeline": timeline,
        "sides": ex.sides,
        "repetitions": ex.repetitions,
        "scoring": scoring,
        "cues": {cid: _ordered_languages(ex.cues[cid]) for cid in sorted(ex.cues)},
    }
    for key in sorted(ex.extra):
        doc[key] = ex.extra[key]
    return doc


# --------------------------------------------------------------------------------------------------- pose helpers
def resolve_poses(exercise: Exercise) -> dict[str, Pose]:
    """Every authored keyframe as a full :class:`Pose`, with ``inherit`` applied (authoring order)."""
    out: dict[str, Pose] = {}

    def build(key: str, chain: tuple[str, ...]) -> Pose:
        if key in out:
            return out[key]
        if key in chain:
            loop = " -> ".join(chain[chain.index(key):] + (key,))
            raise ExerciseValidationError([_issue(_join(_join("keyframes", key), "inherit"), "inherit_cycle", chain=loop)],
                                          exercise.id)
        kf = exercise.keyframes[key]
        base = build(kf.inherit, chain + (key,)) if kf.inherit else None
        pose = pose_from_spec(kf.pose, base)
        out[key] = pose
        return pose

    for key in exercise.keyframes:
        build(key, ())
    return {k: out[k] for k in exercise.keyframes}


def mirror_key(key: str) -> str:
    """Generated key of the mirror image of keyframe ``key``."""
    return key + MIRROR_SUFFIX


def source_key(key: str) -> str:
    """The authored key a (possibly generated mirror) key comes from."""
    return key[: -len(MIRROR_SUFFIX)] if key.endswith(MIRROR_SUFFIX) else key


def mirror_name(name: str) -> str:
    """Left/right mirror of a landmark, segment, or ``"<a>-<b>"`` label (``l_wrist-r_elbow -> r_wrist-l_elbow``)."""

    def one(token: str) -> str:
        if token.startswith("l_"):
            return "r_" + token[2:]
        if token.startswith("r_"):
            return "l_" + token[2:]
        return token

    return "-".join(one(t) for t in name.split("-"))


def mirror_overrides(values: Mapping[str, float] | None) -> dict[str, float] | None:
    """An override map for the mirrored side (segment names swapped, group names unchanged)."""
    if values is None:
        return None
    return _ordered_overrides({mirror_name(k) if k in SEGMENT_INDEX else k: v for k, v in values.items()})


def mirror_relation(spec: RelationSpec) -> RelationSpec:
    """A relation entry for the mirrored side (landmarks and label swapped left/right; ``keys`` unchanged)."""
    return RelationSpec(
        a=mirror_name(spec.a), b=mirror_name(spec.b), radius=spec.radius, tolerance=spec.tolerance, weight=spec.weight,
        critical=spec.critical, remove=spec.remove, keys=spec.keys, label=mirror_name(spec.label) if spec.label else "",
    )


def mirror_key_scoring(ks: KeyScoring | None) -> KeyScoring | None:
    """Per-keyframe overrides for the mirrored keyframe."""
    if ks is None:
        return None
    return KeyScoring(
        importance=mirror_overrides(ks.importance), dead_deg=mirror_overrides(ks.dead_deg),
        tolerance_deg=mirror_overrides(ks.tolerance_deg),
        relations=None if ks.relations is None else [mirror_relation(r) for r in ks.relations],
        critical=None if ks.critical is None else sorted((mirror_name(s) for s in ks.critical), key=SEGMENT_INDEX.__getitem__),
    )


__all__ = [
    "SCHEMA_ID", "CATEGORIES", "FACINGS", "SIDES", "LANGUAGES", "MIRROR_SUFFIX", "REST_KEY", "DECIMALS", "FIELD_ORDER",
    "RANGES", "Severity", "ValidationIssue", "ExerciseValidationError", "RelationSpec", "KeyScoring", "ScoringSpec",
    "Keyframe", "TimelineEntry", "Exercise", "format_number", "canonical_number", "make_issue", "is_valid_id",
    "parse_exercise", "validate_exercise",
    "exercise_to_dict", "resolve_poses", "mirror_key", "source_key", "mirror_name", "mirror_overrides",
    "mirror_relation", "mirror_key_scoring",
]
