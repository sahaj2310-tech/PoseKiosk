"""Application state for QML: ``Kiosk`` (root), ``PlayerState``, ``RunnerState``, ``StatusState``, ``SessionState``.

docs/APP_CONTRACT.md sections 2.1, 6.1, 6.2 and 7.1 fix the names. ``Kiosk`` is the hub between the engine and the
screens: frames, players, runners, people, the hand cursor, navigation (``go`` / ``back`` / ``choose``) and the
offline / admin modes. The visitor flow itself (attract -> ... -> goodbye) lives in the session package
(``posekiosk.app.session``), which plugs into the kiosk with :meth:`Kiosk.attach_flow`; the kiosk calls its ``flow_*``
hooks synchronously on the GUI thread (mode switches, the 20 Hz tick, every frame, events, replies, selections,
status messages and the presentation latency of every frame).

Frame handling (:meth:`Kiosk._on_frame`) is the heart of the lock-step promise: for every ``frame`` message one slot on
the GUI thread fetches the pixels of exactly that frame, hands them to every registered ``VideoFeed``, updates players
and runners, calls ``set_pose`` on every registered ``SkeletonItem`` and only then emits ``frameAdvanced``. Video and
overlays therefore always show the same frame (docs/UI_DESIGN.md 4, "lock-step").

Skeletons drawn **over the video** (registered with ``registered=True``, the default: the live and ghost skeletons of
the mirror and of every split cell, the duel and wall overlays, the frozen best moment) get the engine's smoothed
landmarks of exactly the frame on screen (``xy_s``, ahead 0; the raw ``xy`` when the engine sends no ``xy_s``). They
never run ahead of the picture: a skeleton predicted by the camera delay leads the limbs it is drawn on, which reads as
a fault. ``LOCKSTEP_LEAD_S`` would allow at most the smoothing filter's lag (one frame) should a slow-motion check
show the smoothed pose trailing the limbs; it is 0. Skeletons in views **without video** (``registered=False``) are
latency-compensated instead: ``xy_s + vxy * (frame age + hello.camera_delay_ms)``, at most 150 ms ahead
(:func:`prediction_s`, :func:`predicted`).

Time inside the flow comes from :meth:`Kiosk.now`, a monotonic clock that can run faster than real time (``speed``)
so the automated tests can walk the whole flow in seconds.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import Property, QObject, QRectF, QTimer, Signal, Slot
from PySide6.QtGui import QVector3D

try:
    import shiboken6

    def _alive(obj: object) -> bool:
        return obj is not None and shiboken6.isValid(obj)
except ImportError:  # pragma: no cover
    def _alive(obj: object) -> bool:
        return obj is not None

try:
    from ..geometry.filters import OneEuroFilter
except Exception:  # noqa: BLE001 - the cursor falls back to a plain exponential filter
    OneEuroFilter = None  # type: ignore[assignment,misc]

from ..core import protocol
from ..core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS, NUM_SEGMENTS, SEGMENT_NAMES

_log = logging.getLogger(__name__)
#: Segments of the visitor's own left / right side (``RunnerState.activeSide``).
_SEG_LEFT = np.array([n.startswith("l_") for n in SEGMENT_NAMES], dtype=bool)
_SEG_RIGHT = np.array([n.startswith("r_") for n in SEGMENT_NAMES], dtype=bool)
_LM_HEAD = (LANDMARK_INDEX["head_top"], LANDMARK_INDEX["ear_mid"], LANDMARK_INDEX["nose"])
_LM_EARS = (LANDMARK_INDEX["l_ear"], LANDMARK_INDEX["r_ear"])
_LM_ARMS = (LANDMARK_INDEX["l_shoulder"], LANDMARK_INDEX["r_shoulder"], LANDMARK_INDEX["l_wrist"],
            LANDMARK_INDEX["r_wrist"])
#: A pointing hand: the wrist above the shoulder line plus this many shoulder widths (image y grows downward). The
#: pointing box of the engine ends 0.3 widths below the shoulders; hands on the hips sit about 2 widths below them.
CURSOR_RAISE = 0.6
#: ... and it stays a pointing hand until the wrist sinks below this (hysteresis against flicker).
CURSOR_DROP = 0.95

MODES: tuple[str, ...] = ("attract", "approach", "join", "menu", "notice", "course", "duel", "wall", "quiz", "results",
                          "survey", "goodbye", "admin", "studio", "offline")
SESSION_MODES = ("menu", "notice", "course", "duel", "wall", "quiz")
PLAY_MODES = ("course", "duel", "wall", "quiz")
#: Engine mode (``set_mode``) for each kiosk mode; the screen name travels along as ``screen``.
ENGINE_MODE = {"attract": "attract", "approach": "attract", "join": "attract", "menu": "menu", "notice": "calibrate",
               "course": "play", "duel": "play", "wall": "play", "results": "menu", "survey": "menu",
               "goodbye": "attract", "admin": "idle", "studio": "studio", "quiz": "play", "offline": "idle"}
#: Player 1 / player 2 accents (Theme.aqua = cyan, Theme.coral = pink).
PLAYER_COLORS = ("#E2C285", "#E7A0B0")

OFFLINE_AFTER_S = 2.0
DWELL_S = 1.2
DWELL_GRACE_S = 0.15
HAND_SWITCH_S = 0.4
CUE_MIN_S = 1.2
#: Skeletons in views without video are drawn at most this far ahead of their camera frame (latency compensation).
PREDICT_MAX_S = 0.150
#: Lead of skeletons drawn over the video (``registered=True``) beyond the landmarks of the frame on screen: 0. At most
#: the smoothing filter's lag (one frame, 0.033 s) may ever go here, never the camera delay (docs/UI_DESIGN.md 4).
LOCKSTEP_LEAD_S = 0.0
#: Presentation latencies outside this range mean the two clocks are not comparable (not recorded).
LATENCY_VALID_MS = (0.0, 5000.0)


def _prop(type_: Any, attr: str, notify: Signal) -> Property:
    """A read-only Qt property backed by ``self.<attr>``."""
    return Property(type_, lambda self: getattr(self, attr), notify=notify)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _i(value: Any, default: int = 0) -> int:
    """An int from an engine field (None, text and non-finite numbers give ``default``)."""
    return int(_f(value, float(default)))


def _s(value: Any, default: str = "") -> str:
    """Text from an engine field (None gives ``default``, not "None")."""
    return default if value is None else str(value)


def _list(value: Any) -> list[Any]:
    """A list field of an engine message (anything else: empty)."""
    return list(value) if isinstance(value, (list, tuple)) else []


def _vec3(value: Any) -> QVector3D:
    """A cue direction ``[x, y, z]`` (anything else: the zero vector)."""
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return QVector3D(_f(value[0]), _f(value[1]), _f(value[2]))
    return QVector3D()


def cue_key_of(cue: Any) -> str:
    """The catalogue key of one engine cue: its ``key``; a cue that only names its ``kind`` (cue kinds a newer engine
    adds) becomes ``<kind>`` or ``<kind>.<side|direction>``, which ``I18n.cue`` turns into the closest phrase it has
    (never raw text)."""
    if not isinstance(cue, dict):
        return ""
    key = _s(cue.get("key")).strip()
    if key:
        return key
    kind = _s(cue.get("kind")).strip()
    if not kind:
        return ""
    detail = next((_s(cue.get(k)).strip() for k in ("side", "direction", "to") if isinstance(cue.get(k), str)), "")
    return f"{kind}.{detail}" if detail else kind


def _first_cue(cues: Any) -> dict[str, Any] | None:
    """The cue to show from a frame's ``cues``: the first entry (by the engine's priority order) that names a cue; a
    single cue mapping instead of a list is accepted too."""
    if isinstance(cues, dict):
        return cues if cue_key_of(cues) else None
    if isinstance(cues, (list, tuple)):
        return next((c for c in cues if isinstance(c, dict) and cue_key_of(c)), None)
    return None


# ------------------------------------------------------------------------------------------------------------ status
class StatusState(QObject):
    """Engine health, from ``status`` messages (about once a second)."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._fps_camera = 0.0
        self._fps_pipeline = 0.0
        self._ms_total = 0.0
        self._ms_p95 = 0.0
        self._dropped = 0
        self._pose_device = ""
        self._camera_ok = False
        self._camera_name = ""
        self._memory_mb = 0.0
        self._present_ms = 0.0

    fpsCamera = _prop(float, "_fps_camera", changed)
    fpsPipeline = _prop(float, "_fps_pipeline", changed)
    msTotal = _prop(float, "_ms_total", changed)
    msP95 = _prop(float, "_ms_p95", changed)
    dropped = _prop(int, "_dropped", changed)
    poseDevice = _prop(str, "_pose_device", changed)
    cameraOk = _prop(bool, "_camera_ok", changed)
    cameraName = _prop(str, "_camera_name", changed)
    memoryMb = _prop(float, "_memory_mb", changed)
    #: Median capture-to-presentation latency of the application over the last second (ms).
    presentMs = _prop(float, "_present_ms", changed)

    def apply(self, fields: dict[str, Any]) -> None:
        ms = fields.get("ms") or {}
        cam = fields.get("camera") or {}
        dev = fields.get("devices") or {}
        self._fps_camera = _f(fields.get("fps_camera"))
        self._fps_pipeline = _f(fields.get("fps_pipeline"))
        self._ms_total = _f(ms.get("total") if isinstance(ms, dict) else 0.0)
        self._ms_p95 = _f(fields.get("ms_p95_total"))
        self._dropped = int(_f(fields.get("dropped")))
        self._pose_device = str(dev.get("pose", "")) if isinstance(dev, dict) else ""
        self._camera_ok = bool(cam.get("ok", False)) if isinstance(cam, dict) else False
        self._camera_name = str(cam.get("device", "")) if isinstance(cam, dict) else ""
        self._memory_mb = _f(fields.get("memory_mb"))
        self.changed.emit()

    def set_present_ms(self, value: float) -> None:
        if abs(value - self._present_ms) >= 0.5:
            self._present_ms = float(value)
            self.changed.emit()


# ------------------------------------------------------------------------------------------- per-property notification
class _FieldsBase(QObject):
    """Base of ``PlayerState`` / ``RunnerState``: every Qt property has its **own** ``<name>Changed`` signal, emitted
    only when that value changed (a 30 Hz frame re-evaluates only the bindings whose value moved; a constant nickname
    never re-notifies). ``changed`` is emitted once after any change, for Python observers."""

    changed = Signal()
    #: ``(attribute, signal name)`` per property; filled in by :func:`_notifying`.
    _FIELDS: tuple[tuple[str, str], ...] = ()

    def _snapshot(self) -> list[Any]:
        return [getattr(self, attr) for attr, _sig in self._FIELDS]

    def _notify(self, before: list[Any]) -> None:
        fired = False
        for (attr, sig), old in zip(self._FIELDS, before):
            if getattr(self, attr) != old:
                getattr(self, sig).emit()
                fired = True
        if fired:
            self.changed.emit()


def _notifying(name: str, base: type, fields: dict[str, tuple[Any, str]]) -> type:
    """``base`` with one read-only Qt property per ``fields`` entry (``{qml name: (qt type, attribute)}``), each with
    its own notify signal ``<qml name>Changed``."""
    namespace: dict[str, Any] = {"__doc__": base.__doc__, "__module__": __name__,
                                 "_FIELDS": tuple((attr, f"{key}Changed") for key, (_t, attr) in fields.items())}
    for key, (qt_type, attr) in fields.items():
        signal = Signal()
        namespace[f"{key}Changed"] = signal
        namespace[key] = Property(qt_type, (lambda a: lambda self: getattr(self, a))(attr), notify=signal)
    return type(name, (base,), namespace)


# ------------------------------------------------------------------------------------------------------------ player
class _PlayerBase(_FieldsBase):
    """One participant slot (0 = P1 aqua, 1 = P2 coral). Properties: :data:`PLAYER_FIELDS`."""

    def __init__(self, slot: int, nickname: Callable[[int], str], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._slot = slot
        self._nickname_of = nickname
        self._present = False
        self._track_id = -1
        self._nickname = ""
        self._color = PLAYER_COLORS[slot % len(PLAYER_COLORS)]
        self._engaged = False
        self._in_zone = False
        self._quality = 0.0
        self._stature = 0.0
        self._heading = 0.0
        self._cursor_x = 0.5
        self._cursor_y = 0.5
        self._cursor_active = False
        self._bbox = QRectF()
        self._join_progress = 0.0
        self._body_evidence = -1.0
        self._hand = ""
        self._hand_candidate = ""
        self._hand_since = 0.0
        self._last_t = -1.0
        #: Anonymous body-proportion summary from the engine's ``player_joined`` event (stored with the participant).
        self.proportions: Any = None
        self._filter = OneEuroFilter((2,), min_cutoff=1.4, beta=2.5, conf_lo=0.0, conf_hi=0.0,
                                     reset_gap_s=0.5) if OneEuroFilter is not None else None
        self._ema = np.array([0.5, 0.5], dtype=np.float32)

    def apply(self, person: dict[str, Any], now: float, xy: np.ndarray | None = None,
              conf: np.ndarray | None = None) -> None:
        """One ``people[]`` entry of a frame; ``xy`` / ``conf`` are this person's landmarks (image px), when known.
        Fields the app does not know are ignored; missing or malformed ones take their defaults."""
        before = self._snapshot()
        self._apply(person, now, xy, conf)
        self._notify(before)

    def _apply(self, person: dict[str, Any], now: float, xy: np.ndarray | None,
               conf: np.ndarray | None) -> None:
        tid = _i(person.get("track_id"), -1)
        if tid != self._track_id:
            self._track_id = tid
            self._nickname = self._nickname_of(tid)
            self._hand = ""
            self.proportions = None
        self._present = True
        self._engaged = bool(person.get("engaged", False))
        self._in_zone = bool(person.get("in_zone", False))
        self._quality = _f(person.get("quality"))
        self._stature = _f(person.get("stature_m"))
        self._heading = _f(person.get("heading"))
        self._join_progress = _f(person.get("join_progress", person.get("join")))
        evidence = person.get("body_evidence")
        self._body_evidence = min(1.0, max(0.0, _f(evidence))) if evidence is not None else -1.0
        bb = person.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            self._bbox = QRectF(_f(bb[0]), _f(bb[1]), max(0.0, _f(bb[2]) - _f(bb[0])), max(0.0, _f(bb[3]) - _f(bb[1])))
        self._update_cursor(person.get("hand_cursor"), now, xy, conf)

    def _hand_raised(self, xy: np.ndarray | None, conf: np.ndarray | None) -> bool | None:
        """Whether a wrist is raised into the pointing box: above the shoulder line plus ``CURSOR_RAISE`` shoulder
        widths (to activate) or ``CURSOR_DROP`` widths (to stay active). None when the landmarks cannot tell."""
        if xy is None or conf is None or len(xy) < NUM_LANDMARKS or len(conf) < NUM_LANDMARKS:
            return None
        ls, rs = _LM_ARMS[0], _LM_ARMS[1]
        if min(float(conf[ls]), float(conf[rs])) < 0.4:
            return None
        width = float(np.hypot(*(xy[ls] - xy[rs])))
        if not math.isfinite(width) or width < 4.0:
            return None
        line = 0.5 * float(xy[ls][1] + xy[rs][1]) + (CURSOR_DROP if self._cursor_active else CURSOR_RAISE) * width
        return any(float(conf[w]) >= 0.4 and float(xy[w][1]) <= line for w in _LM_ARMS[2:])

    def _update_cursor(self, hc: Any, now: float, xy: np.ndarray | None = None,
                       conf: np.ndarray | None = None) -> None:
        """Pick the dominant hand (the higher active one; switching needs HAND_SWITCH_S), accelerate and filter.

        Two engine conventions (APP_CONTRACT 7.1): ``{l, r: [u, v, active]}`` per hand in a shoulder-anchored reach
        box (the simulator), or ``{x, y, active}`` already chosen, mirrored and filtered by the engine. The engine
        gates ``active`` itself with the same raised-hand rule (``CURSOR_RAISE`` / ``CURSOR_DROP``, APP_CONTRACT 7.E);
        the app asks for a deliberately raised hand (``_hand_raised``) a second time, so a visitor standing at ease
        never selects a tile by accident - also with an engine that still calls a wrist above the hip line active
        (found against the real engine, 2026-11-15)."""
        if isinstance(hc, dict) and "x" in hc and "y" in hc:
            if not bool(hc.get("active", False)) or self._hand_raised(xy, conf) is False:
                self._cursor_active = False
                self._hand = ""
                return
            self._cursor_x = float(np.clip(_f(hc.get("x"), 0.5), 0.0, 1.0))
            self._cursor_y = float(np.clip(_f(hc.get("y"), 0.5), 0.0, 1.0))
            self._cursor_active = True
            self._hand = "r"
            return
        hands = {}
        if isinstance(hc, dict):
            for key in ("l", "r"):
                entry = hc.get(key)
                if isinstance(entry, (list, tuple)) and len(entry) >= 3 and bool(entry[2]):
                    hands[key] = (_f(entry[0], 0.5), _f(entry[1], 0.5))
        if not hands:
            self._cursor_active = False
            self._hand = ""
            self._hand_candidate = ""
            return
        best = min(hands, key=lambda k: hands[k][1])  # smaller v = higher hand
        if self._hand not in hands:
            self._hand, self._hand_candidate = best, ""
        elif best != self._hand:
            if self._hand_candidate != best:
                self._hand_candidate, self._hand_since = best, now
            elif now - self._hand_since >= HAND_SWITCH_S:
                self._hand, self._hand_candidate = best, ""
        else:
            self._hand_candidate = ""
        u, v = hands[self._hand]
        gain = 1.15  # light acceleration: a slightly smaller movement reaches the edge tiles
        raw = np.array([0.5 + (u - 0.5) * gain, 0.5 + (v - 0.5) * gain], dtype=np.float32)
        raw = np.clip(raw, 0.0, 1.0)
        if self._filter is not None:
            sm = self._filter.update(raw, now)
        else:
            a = 0.35
            self._ema = (1 - a) * self._ema + a * raw
            sm = self._ema
        self._cursor_x, self._cursor_y = float(sm[0]), float(sm[1])
        self._cursor_active = True

    def refresh_nickname(self) -> None:
        if self._track_id >= 0:
            before = self._snapshot()
            self._nickname = self._nickname_of(self._track_id)
            self._notify(before)

    def clear(self) -> None:
        if self._present:
            before = self._snapshot()
            self._present = False
            self._engaged = False
            self._cursor_active = False
            self._track_id = -1
            self._nickname = ""
            self._hand = ""
            self._body_evidence = -1.0
            self.proportions = None
            self._notify(before)


#: PlayerState properties: QML name -> (Qt type, attribute). ``bodyEvidence``: how far the engine has measured this
#: person's body proportions, 0..1 (the tracker's ``body_evidence``); -1 when the engine does not report it.
PLAYER_FIELDS: dict[str, tuple[Any, str]] = {
    "slot": (int, "_slot"), "present": (bool, "_present"), "trackId": (int, "_track_id"),
    "nickname": (str, "_nickname"), "color": (str, "_color"), "engaged": (bool, "_engaged"),
    "inZone": (bool, "_in_zone"), "quality": (float, "_quality"), "statureM": (float, "_stature"),
    "heading": (float, "_heading"), "cursorX": (float, "_cursor_x"), "cursorY": (float, "_cursor_y"),
    "cursorActive": (bool, "_cursor_active"), "bbox": (QRectF, "_bbox"), "joinProgress": (float, "_join_progress"),
    "hand": (str, "_hand"), "bodyEvidence": (float, "_body_evidence"),
}
PlayerState = _notifying("PlayerState", _PlayerBase, PLAYER_FIELDS)


# ------------------------------------------------------------------------------------------------------------ runner
class _RunnerBase(_FieldsBase):
    """Live state of the exercise runner of one player (``runners[]`` of a frame, camelCase). Properties:
    :data:`RUNNER_FIELDS` (APP_CONTRACT 2.1, 6.1 and the runner v2 fields of 7.F / 8.3)."""

    def __init__(self, slot: int, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._slot = slot
        self._active = False
        self._exercise_id = ""
        self._leg = 0
        self._leg_count = 0
        self._kind = ""
        self._side = "none"
        self._phase = 0.0
        self._score = 0.0
        self._score_abs = 0.0
        self._achievement = 0.0
        self._compliance = 1.0
        self._coverage = 0.0
        self._can_see = True
        self._hold_s = 0.0
        self._hold_need_s = 0.0
        self._reps = 0
        self._reps_total = 0
        self._heading = 0.0
        self._facing_ok = True
        self._done = False
        self._in_pose = False
        self._goal = ""
        self._cue_key = ""
        self._cue_element = ""
        self._cue_authored = ""
        self._cue_dir = QVector3D()
        self._cue_since = -1e9
        self._cue_distance = 0.0
        self._cue_deg = 0.0
        # runner v2 (APP_CONTRACT 7.F): defaults when the engine omits a field
        self._facing_target = 0.0
        self._has_facing_target = False
        self._turning = False
        self._hold_rate = 1.0
        self._view_limited = False
        self._leg_time_s = 0.0
        self._leg_timeout_s = 0.0
        self._active_side = "none"
        self._ghost_box = QRectF()
        self.closeness = np.zeros(NUM_SEGMENTS, dtype=np.float32)
        self.active_segments = np.zeros(NUM_SEGMENTS, dtype=bool)

    def apply(self, r: dict[str, Any], closeness: np.ndarray | None, active: np.ndarray | None, now: float,
              ghost: np.ndarray | None = None, ghost_depth: np.ndarray | None = None) -> None:
        """One ``runners[]`` entry (with this runner's rows of ``seg_closeness``, ``seg_active``, ``ghost_xy`` and
        ``ghost_depth``). Fields and cue kinds the app does not know (a newer engine adds some) are ignored; missing
        or malformed values take their defaults, so an unexpected message never stops the frame."""
        before = self._snapshot()
        self._apply(r, closeness, active, now, ghost, ghost_depth)
        self._notify(before)

    def _apply(self, r: dict[str, Any], closeness: np.ndarray | None, active: np.ndarray | None, now: float,
               ghost: np.ndarray | None, ghost_depth: np.ndarray | None) -> None:
        self._active = True
        self._exercise_id = _s(r.get("exercise_id"))
        self._leg = _i(r.get("leg"))
        self._leg_count = _i(r.get("leg_count"))
        self._kind = _s(r.get("kind"))
        self._side = _s(r.get("side"), "none") or "none"
        self._phase = _f(r.get("phase"))
        self._score = _f(r.get("score"))
        self._score_abs = _f(r.get("score_abs", r.get("score")), self._score)
        self._achievement = _f(r.get("achievement"))
        self._compliance = _f(r.get("compliance"), 1.0)
        self._coverage = _f(r.get("coverage"))
        self._can_see = bool(r.get("can_see", True))
        self._hold_s = _f(r.get("hold_s"))
        self._hold_need_s = _f(r.get("hold_need_s"))
        self._reps = _i(r.get("reps"))
        self._reps_total = _i(r.get("reps_total"))
        self._heading = _f(r.get("heading"))
        self._facing_ok = bool(r.get("facing_ok", True))
        self._done = bool(r.get("done", False))
        self._in_pose = bool(r.get("in_pose", False))
        self._goal = _s(r.get("goal"))
        # runner v2 (7.F); every field has its default when the engine omits it
        target = r.get("facing_target")
        self._has_facing_target = target is not None and math.isfinite(_f(target, math.nan))
        self._facing_target = _f(target) if self._has_facing_target else 0.0
        self._turning = bool(r.get("turning", False))
        self._hold_rate = _f(r.get("hold_rate"), 1.0)
        self._view_limited = bool(r.get("view_limited", False))
        self._leg_time_s = _f(r.get("leg_time_s"))
        self._leg_timeout_s = _f(r.get("leg_timeout_s"))
        if closeness is not None:
            self.closeness = np.asarray(closeness, dtype=np.float32)
        if active is not None:
            self.active_segments = np.asarray(active).astype(bool)
            self._active_side = _active_side(self.active_segments)
        self._ghost_box = _box_of(ghost, ghost_depth)
        first = _first_cue(r.get("cues"))
        key = cue_key_of(first) if first else ""
        # one cue at a time, each shown for at least CUE_MIN_S (UI_DESIGN section 4, CueBanner)
        if key != self._cue_key and now - self._cue_since >= CUE_MIN_S:
            self._cue_key = key
            self._cue_since = now
            if first:
                self._cue_element = _s(first.get("element"))
                self._cue_authored = _s(first.get("authored"))
                self._cue_dir = _vec3(first.get("dir"))
            else:
                self._cue_element = ""
                self._cue_authored = ""
                self._cue_dir = QVector3D()
                self._cue_distance = self._cue_deg = 0.0
        if first and key == self._cue_key:  # the shown cue's measures follow the visitor (a step back shortens it)
            self._cue_distance = max(0.0, _f(first.get("distance")))
            self._cue_deg = _f(first.get("deg"))

    def clear(self) -> None:
        if self._active:
            before = self._snapshot()
            self._active = False
            self._done = False
            self._score = 0.0
            self._score_abs = 0.0
            self._cue_key = ""
            self._cue_element = ""
            self._cue_authored = ""
            self._cue_since = -1e9
            self._cue_distance = self._cue_deg = 0.0
            self._turning = False
            self._hold_rate = 1.0
            self._view_limited = False
            self._has_facing_target = False
            self._ghost_box = QRectF()
            self._active_side = "none"
            self._notify(before)


#: RunnerState properties: QML name -> (Qt type, attribute). ``cueAuthored``: authored cue id of the exercise attached
#: to the shown cue ("" = use the generic phrase for ``cueKey``). Runner v2 (7.F): ``facingTarget`` (rad, the leg's
#: planned heading; ``hasFacingTarget`` false when the engine does not send it), ``turning``, ``holdRate`` (s/s),
#: ``viewLimited``, ``legTimeS`` / ``legTimeoutS``; the shown cue's ``cueDistance`` (m) and ``cueDeg``;
#: ``activeSide`` (the visitor's own side the leg moves, from ``seg_active``: left | right | both | none) and
#: ``ghostBox`` (image-pixel box of the goal pose, from ``ghost_xy``; empty without a ghost).
RUNNER_FIELDS: dict[str, tuple[Any, str]] = {
    "slot": (int, "_slot"), "active": (bool, "_active"), "exerciseId": (str, "_exercise_id"), "leg": (int, "_leg"),
    "legCount": (int, "_leg_count"), "kind": (str, "_kind"), "side": (str, "_side"), "phase": (float, "_phase"),
    "score": (float, "_score"), "scoreAbs": (float, "_score_abs"), "achievement": (float, "_achievement"),
    "compliance": (float, "_compliance"), "coverage": (float, "_coverage"), "canSee": (bool, "_can_see"),
    "holdS": (float, "_hold_s"), "holdNeedS": (float, "_hold_need_s"), "reps": (int, "_reps"),
    "repsTotal": (int, "_reps_total"), "heading": (float, "_heading"), "facingOk": (bool, "_facing_ok"),
    "done": (bool, "_done"), "inPose": (bool, "_in_pose"), "goal": (str, "_goal"), "cueKey": (str, "_cue_key"),
    "cueElement": (str, "_cue_element"), "cueAuthored": (str, "_cue_authored"), "cueDir": (QVector3D, "_cue_dir"),
    "cueDistance": (float, "_cue_distance"), "cueDeg": (float, "_cue_deg"),
    "facingTarget": (float, "_facing_target"), "hasFacingTarget": (bool, "_has_facing_target"),
    "turning": (bool, "_turning"), "holdRate": (float, "_hold_rate"), "viewLimited": (bool, "_view_limited"),
    "legTimeS": (float, "_leg_time_s"), "legTimeoutS": (float, "_leg_timeout_s"),
    "activeSide": (str, "_active_side"), "ghostBox": (QRectF, "_ghost_box"),
}
RunnerState = _notifying("RunnerState", _RunnerBase, RUNNER_FIELDS)


def _active_side(active: np.ndarray) -> str:
    """The visitor's own side(s) a leg moves: ``left`` | ``right`` | ``both`` | ``none`` (from ``seg_active``)."""
    if active.shape != _SEG_LEFT.shape:
        return "none"
    left, right = bool(np.any(active & _SEG_LEFT)), bool(np.any(active & _SEG_RIGHT))
    return "both" if left and right else "left" if left else "right" if right else "none"


def _box_of(points: np.ndarray | None, depth: np.ndarray | None = None) -> QRectF:
    """Image-pixel box around the finite ``points`` (the ghost's landmarks with ``depth`` > 0.05 when given), rounded
    to whole pixels so that sub-pixel jitter does not re-notify; empty when there is nothing to box."""
    if points is None:
        return QRectF()
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    ok = np.isfinite(pts).all(axis=1)
    if depth is not None:
        d = np.asarray(depth, dtype=np.float32).reshape(-1)
        if d.shape[0] == pts.shape[0]:
            ok &= d > 0.05
    if not np.any(ok):
        return QRectF()
    lo = np.floor(pts[ok].min(axis=0))
    hi = np.ceil(pts[ok].max(axis=0))
    return QRectF(float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1]))


# ----------------------------------------------------------------------------------------------------------- session
#: Session fields: name -> (Qt property type, default). Mutable defaults are copied on every reset.
SESSION_FIELDS: dict[str, tuple[Any, Any]] = {
    "stage": (str, ""), "stageTime": (float, 0.0), "stageDuration": (float, 0.0), "stageProgress": (float, 0.0),
    "pendingMode": (str, ""),
    "exercise": ("QVariantMap", {}), "exerciseIndex": (int, 0), "exerciseCount": (int, 0),
    "courseItems": ("QVariantList", []), "lastScore": (float, 0.0), "lastStars": (int, 0),
    "results": ("QVariantMap", {}),
    "round": (int, 0), "roundCount": (int, 0), "wins": ("QVariantList", [0, 0]), "means": ("QVariantList", [0.0, 0.0]),
    "roundWinner": (int, -1), "countdown": (int, 0),
    "wallProgress": (float, 0.0), "wallPeriod": (float, 5.0), "wallScore": (int, 0),
    "wallStreak": (int, 0), "wallBest": (int, 0), "wallLives": (int, 3), "wallLast": (str, ""),
    "wallCount": (int, 0),
    "waitFriend": (int, 0), "paused": (bool, False), "surveyRating": (int, 0), "approachHint": (str, ""),
    "visibility": (str, ""), "sideNotice": (str, ""),
    #: Image-pixel box ``[x, y, w, h]`` around the best moment of the last exercise (empty when there is none).
    "bestBox": ("QVariantList", []), "bestScore": (float, 0.0),
    # --- wave 3 (session package, APP_CONTRACT 7.1)
    #: The hand cursor may reach "그만하기" now (touch / mouse always may).
    "canQuit": (bool, False),
    #: Courses offered on the menu (``[{id, name, about, exercises, count, minutes, default}]``).
    "courseChoices": ("QVariantList", []), "courseId": (str, ""), "courseName": ("QVariantMap", {}),
    #: Body check (notice): ``notice.too_close`` | ``notice.too_far`` | ``notice.not_visible`` | "".
    "bodyHint": (str, ""),
    #: Duel rounds so far: ``[{round, exercise, name, means: [a, b], winner, replay}]``; the last verdict is a replay.
    "roundHistory": ("QVariantList", []), "roundReplay": (bool, False),
    #: The play mode of the current visit (course | duel | wall), "" outside a visit.
    "visitMode": (str, ""),
    #: The next step of the course is a body-quiz round.
    "quizNext": (bool, False),
    #: Seconds until the session ends while the players are away (0 = not leaving).
    "leaving": (int, 0),
    #: Who runs the Pose Wall: ``games`` (the games package) or ``session`` (the built-in wall).
    "wallSource": (str, ""),
    #: The current course item's gate notice (``{id, title: {ko, en}, notice: {ko, en}}``; {} for none).
    "gate": ("QVariantMap", {}),
}


class _SessionBase(QObject):
    """What the screens of the current visit need beyond players and runners.

    Every field is a read-only Qt property with its **own** notify signal (``<name>Changed``), so the 20 Hz updates of
    ``stageTime`` / ``stageProgress`` never re-evaluate bindings on ``exercise``, ``results`` or ``courseItems``
    (whose maps and lists would otherwise arrive in QML as new objects and restart animations and repeaters).
    ``changed`` is emitted once after any change, for Python observers.
    """

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._data: dict[str, Any] = {k: _fresh(v) for k, (_t, v) in SESSION_FIELDS.items()}

    def reset(self) -> None:
        """Back to the defaults (emits the signals of the fields that change)."""
        self.set(**{k: _fresh(v) for k, (_t, v) in SESSION_FIELDS.items()})

    def get(self, key: str) -> Any:
        return self._data[key]

    def set(self, **values: Any) -> None:
        changed: list[str] = []
        for key, value in values.items():
            if key not in self._data:
                raise KeyError(key)
            if self._data[key] != value:
                self._data[key] = value
                changed.append(key)
        for key in changed:
            getattr(self, f"{key}Changed").emit()
        if changed:
            self.changed.emit()


def _fresh(value: Any) -> Any:
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value


def _session_class() -> type:
    namespace: dict[str, Any] = {"__doc__": _SessionBase.__doc__}
    for key, (qt_type, _default) in SESSION_FIELDS.items():
        signal = Signal()
        namespace[f"{key}Changed"] = signal
        namespace[key] = Property(qt_type, (lambda k: lambda self: self._data[k])(key), notify=signal)
    return type("SessionState", (_SessionBase,), namespace)


SessionState = _session_class()


# ------------------------------------------------------------------------------------------------------------- kiosk
class Kiosk(QObject):
    """Root application state and actions (QML singleton ``Kiosk`` of ``Posekiosk.Native``)."""

    modeChanged = Signal()
    languageChanged = Signal()
    aspectClassChanged = Signal()
    canvasScaleChanged = Signal()
    playersChanged = Signal()
    runnersChanged = Signal()
    peopleChanged = Signal()
    engineConnectedChanged = Signal()
    frameIdChanged = Signal()
    sourceSizeChanged = Signal()
    simulatedChanged = Signal()
    exercisesChanged = Signal()
    cursorChanged = Signal()
    adminChanged = Signal()
    zoneChanged = Signal()
    eventRaised = Signal(str, int, "QVariant")
    frameAdvanced = Signal()
    commandReplied = Signal(int, bool, "QVariant")
    targetChosen = Signal(str)
    surveySubmitted = Signal(int)

    _instance: Kiosk | None = None

    def __init__(self, link: QObject | None = None, i18n: QObject | None = None, audio: QObject | None = None,
                 config: Any = None, initial_mode: str = "attract", speed: float = 1.0,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        Kiosk._instance = self
        self._link = link
        self._i18n = i18n
        self._audio = audio
        self._config = config
        self._speed = max(0.01, float(speed))
        self._t0 = time.monotonic()
        self._mode = initial_mode if initial_mode in MODES else "attract"
        self._previous = "attract"
        self._mode_since = 0.0
        self._aspect = "tower"
        self._canvas_scale = 1.0
        self._players = [PlayerState(0, self._nickname, self), PlayerState(1, self._nickname, self)]
        self._runners = [RunnerState(0, self), RunnerState(1, self)]
        self._player_slots: tuple[int, ...] = ()
        self._runner_slots: tuple[int, ...] = ()
        self._people: list[dict[str, Any]] = []
        self._status = StatusState(self)
        self._session = SessionState(self)
        self._connected = False
        self._frame_id = -1
        self._source_w = 0
        self._source_h = 0
        self._simulated = bool(getattr(link, "simulated", False))
        self._exercises: list[dict[str, Any]] = []
        self._hello: dict[str, Any] = {}
        #: Light-to-arrival delay of the camera (``hello.camera_delay_ms``, seconds, capped at ``PREDICT_MAX_S``).
        self._camera_delay_s = 0.0
        self._zone = {"xMin": -1.0, "xMax": 1.0, "zMin": -3.5, "zMax": -1.5}
        self._feeds: dict[int, QObject] = {}
        self._skeletons: dict[int, tuple[QObject, int, str]] = {}
        self._warned_feed = False
        self._video_frames = 0
        #: The pixels last shown: (pixels, format, frame id). A feed that registers late gets them at once.
        self._last_video: tuple[np.ndarray, str, int] | None = None
        # cursor / dwell
        self._targets: list[dict[str, Any]] = []
        self._cursor = (0.5, 0.5)
        self._cursor_active = False
        self._cursor_slot = -1
        self._hover = ""
        self._dwell = 0.0
        self._hover_lost = 0.0
        self._last_frame_t = self.now()
        self._last_activity = 0.0
        # best moment of the current exercise per slot: (score, xy, conf, closeness, active)
        self._best: dict[int, tuple[float, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
        self._best_capture = False
        self._best_shown = False
        # presentation latency (ms) of the recent frames, for StatusState.presentMs: frame arrival -> frame swap
        # (posekiosk.app.present, the KPI); arrival -> hand-over to the scene where no swap is timed (no window)
        self._latencies: list[float] = []
        self._handovers: list[float] = []
        self._latency_t = 0.0
        from .present import SwapTimer

        self.swap = SwapTimer()
        self._pending_replies: dict[int, str] = {}
        self._admin_unlocked = False
        #: The visitor flow (posekiosk.app.session.Session) or None.
        self._flow: Any = None
        self._offline_timer = QTimer(self)
        self._offline_timer.setSingleShot(True)
        self._offline_timer.timeout.connect(self._go_offline)
        self._ticker = QTimer(self)
        self._ticker.setInterval(50)
        self._ticker.timeout.connect(self._tick)
        self._ticker.start()
        self._read_config()
        if link is not None:
            link.helloReceived.connect(self._on_hello)
            link.frameReceived.connect(self._on_frame)
            link.eventReceived.connect(self._on_event)
            link.statusReceived.connect(self._on_status)
            link.replyReceived.connect(self._on_reply)
            link.connectedChanged.connect(self._on_connected)
        if i18n is not None and hasattr(i18n, "languageChanged"):
            i18n.languageChanged.connect(self._on_language)
        self._offline_timer.start(int(OFFLINE_AFTER_S * 1000 / self._speed))

    @classmethod
    def instance(cls) -> Kiosk | None:
        """The Kiosk of this process (for Python items that register themselves)."""
        inst = cls._instance
        return inst if _alive(inst) else None

    # ------------------------------------------------------------------ the flow
    def attach_flow(self, flow: Any) -> None:
        """Plug the visitor flow in (``posekiosk.app.session.Session``) and enter the current mode through it."""
        self._flow = flow
        start = getattr(flow, "flow_start", None)
        if callable(start):
            start(self._mode)

    @property
    def flow(self) -> Any:
        return self._flow

    def _hook(self, name: str, *args: Any) -> Any:
        flow = self._flow
        if flow is None:
            return None
        fn = getattr(flow, name, None)
        if fn is None:
            return None
        try:
            return fn(*args)
        except Exception:  # noqa: BLE001 - a flow bug must not take the kiosk down
            _log.exception("visitor flow: %s failed", name)
            return None

    def set_exercises(self, exercises: list[dict[str, Any]]) -> None:
        """The exercise library the screens use (set by the session package from files + hello)."""
        self._exercises = [dict(e) for e in exercises if isinstance(e, dict)]
        self.exercisesChanged.emit()

    # ------------------------------------------------------------------ clock and config
    def now(self) -> float:
        """Flow time in seconds (monotonic, scaled by ``speed``)."""
        return (time.monotonic() - self._t0) * self._speed

    def _cfg(self, key: str, default: Any) -> Any:
        if self._config is None:
            return default
        try:
            value = self._config.get(key)
        except Exception:  # noqa: BLE001 - a missing or invalid key falls back to the default
            return default
        return default if value is None else value

    def _read_config(self) -> None:
        x0, x1 = float(self._cfg("zone.x_min", -1.0)), float(self._cfg("zone.x_max", 1.0))
        d0, d1 = float(self._cfg("zone.distance_min", 1.5)), float(self._cfg("zone.distance_max", 3.5))
        self._zone = {"xMin": x0, "xMax": x1, "zMin": -d1, "zMax": -d0}

    # ------------------------------------------------------------------ properties
    def _get_mode(self) -> str:
        return self._mode

    def _get_language(self) -> str:
        return str(getattr(self._i18n, "language", "ko")) if self._i18n is not None else "ko"

    def _get_aspect(self) -> str:
        return self._aspect

    def _set_aspect(self, value: str) -> None:
        if value != self._aspect and value in ("tower", "portrait", "landscape"):
            self._aspect = value
            self.aspectClassChanged.emit()

    def _get_scale(self) -> float:
        return self._canvas_scale

    def _set_scale(self, value: float) -> None:
        value = _f(value, 1.0)
        if abs(value - self._canvas_scale) > 1e-6:
            self._canvas_scale = value
            self.canvasScaleChanged.emit()

    def _get_players(self) -> list[QObject]:
        return [self._players[s] for s in self._player_slots]

    def _get_runners(self) -> list[QObject]:
        return [self._runners[s] for s in self._runner_slots]

    mode = Property(str, _get_mode, notify=modeChanged)
    previousMode = Property(str, lambda s: s._previous, notify=modeChanged)
    language = Property(str, _get_language, notify=languageChanged)
    aspectClass = Property(str, _get_aspect, _set_aspect, notify=aspectClassChanged)
    canvasScale = Property(float, _get_scale, _set_scale, notify=canvasScaleChanged)
    players = Property("QVariantList", _get_players, notify=playersChanged)
    runners = Property("QVariantList", _get_runners, notify=runnersChanged)
    people = Property("QVariantList", lambda s: s._people, notify=peopleChanged)
    status = Property(QObject, lambda s: s._status, constant=True)
    session = Property(QObject, lambda s: s._session, constant=True)
    player0 = Property(QObject, lambda s: s._players[0], constant=True)
    player1 = Property(QObject, lambda s: s._players[1], constant=True)
    runner0 = Property(QObject, lambda s: s._runners[0], constant=True)
    runner1 = Property(QObject, lambda s: s._runners[1], constant=True)
    playerCount = Property(int, lambda s: len(s._player_slots), notify=playersChanged)
    engineConnected = Property(bool, lambda s: s._connected, notify=engineConnectedChanged)
    frameId = Property(int, lambda s: s._frame_id, notify=frameIdChanged)
    sourceWidth = Property(int, lambda s: s._source_w, notify=sourceSizeChanged)
    sourceHeight = Property(int, lambda s: s._source_h, notify=sourceSizeChanged)
    simulated = Property(bool, lambda s: s._simulated, notify=simulatedChanged)
    exercises = Property("QVariantList", lambda s: s._exercises, notify=exercisesChanged)
    zone = Property("QVariantMap", lambda s: s._zone, notify=zoneChanged)
    cursorX = Property(float, lambda s: s._cursor[0], notify=cursorChanged)
    cursorY = Property(float, lambda s: s._cursor[1], notify=cursorChanged)
    cursorActive = Property(bool, lambda s: s._cursor_active, notify=cursorChanged)
    cursorSlot = Property(int, lambda s: s._cursor_slot, notify=cursorChanged)
    hoverTarget = Property(str, lambda s: s._hover, notify=cursorChanged)
    dwell = Property(float, lambda s: s._dwell, notify=cursorChanged)
    adminUnlocked = Property(bool, lambda s: s._admin_unlocked, notify=adminChanged)
    videoFrames = Property(int, lambda s: s._video_frames, notify=frameIdChanged)

    # ------------------------------------------------------------------ slots: navigation
    @Slot(str)
    def go(self, mode: str) -> None:
        """Switch to ``mode``; the visitor flow runs its entry actions (it may move on at once)."""
        if mode not in MODES:
            _log.warning("go(%r): unknown mode", mode)
            return
        if mode == self._mode:
            return
        old = self._mode
        self._hook("flow_exit", old)
        if old == "admin" and mode != "studio":
            self.adminLock()
        self._previous, self._mode = old, mode
        self._mode_since = self.now()
        self._last_activity = self._mode_since
        _log.info("mode %s -> %s", old, mode)
        self.clearTargets()
        self._send("set_mode", {"mode": ENGINE_MODE[mode], "screen": mode})
        self._hook("flow_enter", mode)
        if self._mode == mode:  # the flow may already have moved on (and announced that switch itself)
            self.modeChanged.emit()

    @Slot()
    def back(self) -> None:
        target = {"approach": "attract", "join": "attract", "menu": "attract", "notice": "menu", "course": "menu",
                  "duel": "menu", "wall": "menu", "quiz": "course", "results": "goodbye", "survey": "goodbye",
                  "admin": "attract", "studio": "admin", "goodbye": "attract"}.get(self._mode, "attract")
        self.go(target)

    @Slot(str)
    def setLanguage(self, code: str) -> None:
        if self._i18n is not None:
            self._i18n.setLanguage(code)

    @Slot(str, "QVariant", result=int)
    @Slot(str, result=int)
    def command(self, name: str, args: Any = None) -> int:
        """Send an engine command; the reply arrives as ``commandReplied(id, ok, data)``. -1 if not sent.

        ``reload_library`` (the studio after a save, the admin after editing courses or switching exercises off) also
        makes the visitor flow rescan the exercise files and ``courses.json``, so new content reaches visitors without
        a restart (the flow reads the files itself; the engine re-reads its own copy)."""
        if hasattr(args, "toVariant"):
            args = args.toVariant()
        msg_id = self._send(name, args if isinstance(args, dict) else {})
        if name == "reload_library":
            self._hook("flow_reload_library")
        return msg_id

    def command_arrays(self, name: str, args: dict[str, Any] | None, arrays: dict[str, np.ndarray]) -> int:
        """Send an engine command that carries arrays (Python only; ``pose_from_image`` sends its photo as
        ``{"image": uint8[H, W, 3]}``). -1 when it was not sent: no engine, a command the protocol does not know, a
        message over its size limit, or a link that cannot carry arrays (logged)."""
        if self._link is None:
            return -1
        try:
            msg_id = int(self._link.send(name, dict(args or {}), arrays=dict(arrays)))
        except TypeError:  # a link from before commands could carry arrays
            _log.warning("command %s not sent: this engine link cannot carry arrays", name)
            return -1
        if msg_id >= 0:
            self._pending_replies[msg_id] = name
        return msg_id

    def set_zone(self, zone: dict[str, Any]) -> None:
        """Show a new play zone at once (``{xMin, xMax, zMin, zMax}``, world z negative in front of the kiosk); the
        admin's zone page calls this when it applies a zone (the engine is told separately with ``set_zone``)."""
        try:
            new = {k: float(zone[k]) for k in ("xMin", "xMax", "zMin", "zMax")}
        except (KeyError, TypeError, ValueError):
            _log.warning("set_zone(%r): needs xMin, xMax, zMin, zMax", zone)
            return
        if new != self._zone:
            self._zone = new
            self.zoneChanged.emit()

    def set_admin_unlocked(self, unlocked: bool) -> None:
        """Grant or end the unlocked administrator state. The admin package owns the PIN check (APP_CONTRACT 7.2)
        and keeps the state while the Pose Studio is open; ``adminLock()`` ends it too."""
        unlocked = bool(unlocked)
        if unlocked != self._admin_unlocked:
            self._admin_unlocked = unlocked
            self.adminChanged.emit()

    @Slot(str, result=bool)
    def adminUnlock(self, pin: str) -> bool:
        ok = False
        try:
            from ..core.paths import get_paths
            from ..core.security import AdminAuth

            if self._config is not None:
                ok = bool(AdminAuth(self._config, get_paths().admin_lock_file).verify(pin).ok)
        except Exception:  # noqa: BLE001 - no config / store: the admin area stays locked
            _log.exception("admin PIN check unavailable")
        if ok != self._admin_unlocked:
            self._admin_unlocked = ok
            self.adminChanged.emit()
        _log.info("admin unlock %s", "accepted" if ok else "refused")
        return ok

    @Slot()
    def adminLock(self) -> None:
        if self._admin_unlocked:
            self._admin_unlocked = False
            self.adminChanged.emit()

    @Slot("QVariant", result="QVariantMap")
    def exerciseInfo(self, exercise_id: Any) -> dict[str, Any]:
        return next((dict(e) for e in self._exercises if e.get("id") == str(exercise_id)), {})

    # ------------------------------------------------------------------ slots: items register themselves
    @Slot(QObject)
    def registerVideoFeed(self, feed: QObject) -> None:
        if _alive(feed):
            self._feeds[id(feed)] = feed
            if self._last_video is not None:
                self._push_frame(feed, *self._last_video)

    @Slot()
    def refreshVideo(self) -> None:  # noqa: N802 - QML API
        """Push the frame on screen again to every feed (a video output that was re-created shows it at once)."""
        if self._last_video is None:
            return
        for key, feed in list(self._feeds.items()):
            if _alive(feed):
                self._push_frame(feed, *self._last_video)
            else:
                self._feeds.pop(key, None)

    @Slot(QObject)
    def unregisterVideoFeed(self, feed: QObject) -> None:
        """The feed's view is going (QML ``Component.onDestruction``): stop feeding it and let it drop its frames at
        once (PySide keeps the wrapper of a QML-created feed for the life of the process)."""
        self._feeds.pop(id(feed), None)
        release = getattr(feed, "release", None)
        if callable(release) and _alive(feed):
            try:
                release()
            except RuntimeError:  # (already being deleted)
                pass

    @Slot(QObject, int, str)
    @Slot(QObject, int, str, bool)
    def registerSkeleton(self, item: QObject, slot: int, role: str, registered: bool = True) -> None:
        """``role``: ``live`` (player in ``slot``), ``ghost`` (runner goal of ``slot``), ``person`` (``slot``-th
        person in view, bystanders included) or ``best`` (the frozen best moment of the last exercise of ``slot``,
        set once when an exercise ends; see ``session.bestBox``).

        ``registered`` (default true): the item is drawn over the video, so it gets the landmarks of exactly the frame
        on screen (``xy_s``, never predicted ahead of the picture). False for views without video (an attract
        silhouette, a preview without a mirror): those are drawn latency-compensated (:func:`prediction_s`)."""
        if _alive(item):
            self._skeletons[id(item)] = (item, int(slot), str(role), bool(registered))
            if role == "best" and self._best_shown:
                self._push_best(item, int(slot))

    @Slot(QObject)
    def unregisterSkeleton(self, item: QObject) -> None:
        self._skeletons.pop(id(item), None)

    # ------------------------------------------------------------------ slots: pointing targets
    @Slot("QVariantList")
    def setTargets(self, targets: list[Any]) -> None:
        """Targets for the hand cursor as ``{name, x, y, w, h}`` in 0..1 of the screen's pointing area."""
        clean = []
        for t in targets or []:
            if hasattr(t, "toVariant"):
                t = t.toVariant()
            if isinstance(t, dict) and "name" in t:
                clean.append({"name": str(t["name"]), "x": _f(t.get("x")), "y": _f(t.get("y")),
                              "w": _f(t.get("w")), "h": _f(t.get("h"))})
        self._targets = clean
        if self._hover and all(t["name"] != self._hover for t in clean):
            self._set_hover("", 0.0)

    @Slot()
    def clearTargets(self) -> None:
        self._targets = []
        self._set_hover("", 0.0)

    @Slot(str)
    def choose(self, name: str) -> None:
        """A target was selected (dwell, touch, mouse or keyboard); the visitor flow decides what it does."""
        self._last_activity = self.now()
        self.targetChosen.emit(name)
        self._play("select")
        rating_before = int(self._session.get("surveyRating"))
        if self._flow is not None:
            self._hook("flow_choose", name, self._cursor_slot if self._cursor_active else -1)
        elif name == "language" and self._i18n is not None:
            self._i18n.setLanguage(self._i18n.otherLanguage())
        rating = int(self._session.get("surveyRating"))
        if name.startswith("star") and rating != rating_before and rating > 0:
            self.surveySubmitted.emit(rating)

    # ------------------------------------------------------------------ engine messages
    @Slot(bool)
    def _on_connected(self, up: bool) -> None:
        if up == self._connected:
            return
        self._connected = up
        self.engineConnectedChanged.emit()
        if up:
            self._offline_timer.stop()
            if self._mode == "offline":
                self.go("attract")
        else:
            self._offline_timer.start(int(OFFLINE_AFTER_S * 1000 / self._speed))

    @Slot()
    def _go_offline(self) -> None:
        if self._connected:
            return
        if self._mode not in ("admin", "studio"):
            self.go("offline")
        self._forget_people()

    def _forget_people(self) -> None:
        """Forget what the engine said about people, players and runners: it has been away for ``OFFLINE_AFTER_S`` and
        may have restarted, so its next frames say who is there (an engine that kept its players engaged says so in
        its first frame). Without this a player engaged before an engine restart carried the visitor flow from
        attract straight to the menu, with nobody engaged (seen against the real engine). A shorter blip keeps all."""
        for s in (0, 1):
            self._players[s].clear()
            self._runners[s].clear()
        self._people = []
        if self._player_slots:
            self._player_slots = ()
            self.playersChanged.emit()
        if self._runner_slots:
            self._runner_slots = ()
            self.runnersChanged.emit()
        self.peopleChanged.emit()
        self._update_cursor(self.now())
        self._hook("flow_frame")  # the visitor flow sees nobody now, not only with the next engine's first frame

    @property
    def hello(self) -> dict[str, Any]:
        """The engine's last ``hello`` (camera, library, ``camera_delay_ms`` ...)."""
        return dict(self._hello)

    def _check_protocol(self, value: Any) -> None:
        """Warn once per engine protocol that differs from the app's (``protocol.PROTOCOL_VERSION``, APP_CONTRACT 4): an
        older engine lacks what the app expects, a newer one may send a field in a form the app misreads."""
        seen = getattr(self, "_protocols_warned", None)
        if seen is None:
            seen = self._protocols_warned = set()
        if value == protocol.PROTOCOL_VERSION or repr(value) in seen:
            return
        seen.add(repr(value))
        _log.warning("the engine speaks protocol %r, this app protocol %d (posekiosk.core.protocol.PROTOCOL_VERSION): "
                     "update the %s", value, protocol.PROTOCOL_VERSION,
                     "engine" if isinstance(value, int) and value < protocol.PROTOCOL_VERSION else "application")

    @Slot(object)
    def _on_hello(self, fields: dict[str, Any]) -> None:
        self._hello = dict(fields)
        frames = fields.get("frames") or fields.get("frame_ring") or {}
        if not isinstance(frames, dict):
            frames = {}
        w = _i(frames.get("image_width"))
        h = _i(frames.get("image_height"))
        delay = fields.get("camera_delay_ms")
        self._camera_delay_s = min(PREDICT_MAX_S, max(0.0, _f(delay) / 1000.0)) if delay is not None else 0.0
        if (w, h) != (self._source_w, self._source_h):
            self._source_w, self._source_h = w, h
            self.sourceSizeChanged.emit()
        sim = bool(fields.get("simulated", False))
        if sim != self._simulated:
            self._simulated = sim
            self.simulatedChanged.emit()
        exercises = fields.get("exercises")
        listed = [dict(e) for e in (exercises if isinstance(exercises, list) else []) if isinstance(e, dict)]
        if listed or not self._exercises:
            self._exercises = listed
            self.exercisesChanged.emit()
        zone = fields.get("zone")
        if isinstance(zone, dict) and {"x_min", "x_max", "z_min", "z_max"} <= set(zone):
            z_min, z_max = _f(zone["z_min"]), _f(zone["z_max"])
            if z_min > 0 and z_max > 0:  # the engine reports distances (positive); the app's floor z is negative
                z_min, z_max = -z_max, -z_min
            self._zone = {"xMin": _f(zone["x_min"]), "xMax": _f(zone["x_max"]), "zMin": z_min, "zMax": z_max}
            self.zoneChanged.emit()
        library = fields.get("library")
        _log.info("engine hello: %s %s, protocol %s, %d exercises listed, image %dx%d, camera delay %.0f ms",
                  fields.get("engine"), fields.get("version") or fields.get("engine_version"), fields.get("protocol"),
                  len(listed) or (len(library) if isinstance(library, list) else 0), w, h, self._camera_delay_s * 1000)
        self._check_protocol(fields.get("protocol"))
        self._send("set_players", {"count": 2})
        self._send("set_mode", {"mode": ENGINE_MODE[self._mode], "screen": self._mode})
        self._hook("flow_hello", dict(fields))

    @Slot(object, object)
    def _on_frame(self, fields: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """One engine frame. Fields the app does not know are ignored and malformed entries are read as empty, so a
        newer engine (scoring v2 adds runner fields and cue kinds) never stops the frame."""
        now = self.now()
        arrays = arrays if isinstance(arrays, dict) else {}
        fid = _i(fields.get("frame_id"), -1)
        # 1. pixels of exactly this frame
        if self._feeds and self._link is not None:
            pixels = self._link.frame_pixels(fid)
            if pixels is not None:
                fmt = getattr(self._link, "pixel_format", "nv12")
                self._last_video = (pixels, fmt, fid)
                for key, feed in list(self._feeds.items()):
                    if not _alive(feed):
                        self._feeds.pop(key, None)
                        continue
                    try:
                        self._push_frame(feed, pixels, fmt, fid)
                    except RuntimeError as exc:  # one broken picture must not stop the people, players and overlays
                        _log.warning("video feed dropped: %s", exc)
                        self._feeds.pop(key, None)
                self._video_frames += 1
        # 2. people, players, runners (a malformed entry keeps its place: the arrays are stacked in the same order)
        people = [p if isinstance(p, dict) else {} for p in _list(fields.get("people"))]
        xy = arrays.get("xy")
        conf = arrays.get("conf")
        self._people = [self._person_entry(i, p, xy, conf) for i, p in enumerate(people)]
        by_slot = {_i(p.get("slot"), -1): i for i, p in enumerate(people)
                   if p.get("engaged") and _i(p.get("slot"), -1) >= 0}
        for s in (0, 1):
            if s in by_slot:
                j = by_slot[s]
                self._players[s].apply(people[j], now, _row(xy, j), _row(conf, j))
            else:
                self._players[s].clear()
        slots = tuple(s for s in (0, 1) if s in by_slot)
        if slots != self._player_slots:
            self._player_slots = slots
            self.playersChanged.emit()
        runners = [r if isinstance(r, dict) else {} for r in _list(fields.get("runners"))]
        r_index = {}
        for i, r in enumerate(runners):
            s = _i(r.get("slot"), -1)
            if s in (0, 1):
                r_index[s] = i
        closeness = arrays.get("seg_closeness")
        active = arrays.get("seg_active")
        ghost_xy = arrays.get("ghost_xy")
        ghost_depth = arrays.get("ghost_depth")
        xy_s = arrays.get("xy_s")
        for s in (0, 1):
            if s in r_index:
                i = r_index[s]
                self._runners[s].apply(runners[i], _row(closeness, i), _row(active, i), now, _row(ghost_xy, i),
                                       _row(ghost_depth, i))
                if self._best_capture and s in by_slot and xy is not None and conf is not None:
                    score = self._runners[s]._score_abs
                    if score > self._best.get(s, (-1.0,))[0]:
                        j = by_slot[s]
                        c, a = _row(closeness, i), _row(active, i)
                        # the landmarks the mirror showed at that moment (lock-step: xy_s of the frame)
                        self._best[s] = (score, np.array(shown_landmarks(xy, xy_s, j)), np.array(conf[j]),
                                         None if c is None else np.array(c), None if a is None else np.array(a))
            else:
                self._runners[s].clear()
        rslots = tuple(s for s in self._player_slots if s in r_index)
        if rslots != self._runner_slots:
            self._runner_slots = rslots
            self.runnersChanged.emit()
        # 3. overlays of exactly this frame (lock-step; only views without video are predicted to now)
        t_capture = _i(fields.get("t_capture_ns"))
        if self._skeletons:
            self._update_skeletons(by_slot, r_index, xy, conf, arrays, t_capture)
        if fid != self._frame_id:
            self._frame_id = fid
            self.frameIdChanged.emit()
        self.peopleChanged.emit()
        self._update_cursor(now)
        self._last_frame_t = now
        self._hook("flow_frame")
        self.frameAdvanced.emit()
        warmup = bool(fields.get("warmup", False))
        self.swap.handed(fid, t_capture, warmup)  # the next frame swap presents it (posekiosk.app.present)
        self._note_latency(t_capture, warmup)

    def attach_window(self, window: Any) -> bool:
        """Time the frame swaps of ``window`` (the kiosk's QQuickWindow): the latency KPI (posekiosk.app.present)."""
        return self.swap.attach(window)

    def _note_latency(self, t_capture_ns: int, warmup: bool = False) -> None:
        """Capture -> hand-over to the scene, on the engine's monotonic clock (same machine): the earlier latency
        measure, kept alongside the KPI's frame-swap figure. A start-up frame of the engine (``warmup``) is counted
        as left out of both."""
        if t_capture_ns <= 0:
            return
        if warmup:
            self._hook("flow_latency_excluded")
            return
        ms = (time.monotonic_ns() - t_capture_ns) / 1e6
        if not (LATENCY_VALID_MS[0] <= ms <= LATENCY_VALID_MS[1]):
            return
        self._hook("flow_handover", ms)
        self._handovers.append(ms)
        self._update_present_ms()

    def _collect_swaps(self) -> None:
        """Frames presented since the last tick (frame swaps timed on the render thread): the latency KPI."""
        for _fid, ms, warmup in self.swap.take():
            if warmup or not (LATENCY_VALID_MS[0] <= ms <= LATENCY_VALID_MS[1]):
                continue  # (start-up frames were counted at their hand-over)
            self._hook("flow_presented", ms)
            self._latencies.append(ms)
        self._update_present_ms()

    def _update_present_ms(self) -> None:
        t = time.monotonic()
        if t - self._latency_t < 1.0:
            return
        values = self._latencies or self._handovers  # the swap figure; the hand-over one only without a window
        if values:
            self._latency_t = t
            self._status.set_present_ms(float(np.median(values)))
        self._latencies.clear()
        self._handovers.clear()

    @staticmethod
    def _person_entry(i: int, p: dict[str, Any], xy: np.ndarray | None, conf: np.ndarray | None) -> dict[str, Any]:
        """One ``Kiosk.people`` entry: ids, floor position (m), image box and head circle (image px)."""
        root = p.get("root_w")
        root = root if isinstance(root, (list, tuple)) and len(root) >= 1 else [0.0, 0.0, 0.0]
        bb = p.get("bbox")
        bb = bb if isinstance(bb, (list, tuple)) and len(bb) == 4 else [0.0, 0.0, 0.0, 0.0]
        evidence = p.get("body_evidence")
        entry = {
            "trackId": _i(p.get("track_id"), -1), "slot": _i(p.get("slot"), -1),
            "engaged": bool(p.get("engaged", False)), "inZone": bool(p.get("in_zone", False)),
            "x": _f(root[0]), "z": _f(root[2] if len(root) > 2 else 0.0),
            "joinProgress": _f(p.get("join_progress", p.get("join"))),
            "bx": _f(bb[0]), "by": _f(bb[1]), "bw": max(0.0, _f(bb[2]) - _f(bb[0])),
            "bh": max(0.0, _f(bb[3]) - _f(bb[1])), "hx": 0.0, "hy": 0.0, "hr": 0.0,
            "bodyEvidence": min(1.0, max(0.0, _f(evidence))) if evidence is not None else -1.0,
        }
        if xy is not None and conf is not None and i < len(xy):
            top, ear, nose = _LM_HEAD
            if conf[i, top] > 0 and conf[i, ear] > 0:
                hx, hy = (xy[i, top] + xy[i, ear]) * 0.5
                r = float(np.hypot(*(xy[i, top] - xy[i, ear]))) * 1.35
                entry.update(hx=float(hx), hy=float(hy), hr=max(r, 8.0))
            else:
                # The real engine gives the crown (head_top) no confidence: the head from the ears and the nose, as
                # the skeleton draws it (centre between the ears, 0.6 x their distance, at least 0.9 x ear-to-nose),
                # grown to take in the crown above it (MirrorMap.headRect: what a HUD must not cover).
                le, re = _LM_EARS
                ears = conf[i, le] > 0 and conf[i, re] > 0
                mid = xy[i, ear] if conf[i, ear] > 0 else ((xy[i, le] + xy[i, re]) * 0.5 if ears else None)
                if mid is not None and np.all(np.isfinite(mid)):
                    r = 0.6 * float(np.hypot(*(xy[i, le] - xy[i, re]))) if ears else 0.0
                    if conf[i, nose] > 0:
                        r = max(r, 0.9 * float(np.hypot(*(xy[i, nose] - mid))))
                    if r > 0 and math.isfinite(r):
                        entry.update(hx=float(mid[0]), hy=float(mid[1] - 0.35 * r), hr=max(1.35 * r, 8.0))
        return entry

    def _update_skeletons(self, by_slot: dict[int, int], r_index: dict[int, int], xy: np.ndarray | None,
                          conf: np.ndarray | None, arrays: dict[str, np.ndarray], t_capture_ns: int = 0) -> None:
        ghost = arrays.get("ghost_xy")
        gdepth = arrays.get("ghost_depth")
        closeness = arrays.get("seg_closeness")
        active = arrays.get("seg_active")
        xy_s = arrays.get("xy_s")
        vxy = arrays.get("vxy")
        ahead = 0.0  # views without video only (registered=False)
        if xy_s is not None and vxy is not None and t_capture_ns > 0:
            ahead = prediction_s(time.monotonic_ns() - t_capture_ns, self._camera_delay_s)
        empty_xy = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
        empty_conf = np.zeros(NUM_LANDMARKS, dtype=np.float32)
        for key, (item, slot, role, registered) in list(self._skeletons.items()):
            if not _alive(item):
                self._skeletons.pop(key, None)
                continue
            if role == "best":  # frozen: set once per exercise by best_freeze()
                continue
            p_xy, p_conf, c, a = empty_xy, empty_conf, None, None
            if role in ("live", "person"):
                i = by_slot.get(slot, -1) if role == "live" else slot
                if xy is not None and conf is not None and 0 <= i < len(xy):
                    if registered:  # over the video: exactly the frame on screen
                        p_xy = shown_landmarks(xy, xy_s, i, vxy, LOCKSTEP_LEAD_S)
                    else:
                        p_xy = predicted(xy, xy_s, vxy, i, ahead)
                    p_conf = conf[i]
                    if role == "live" and slot in r_index:
                        c, a = _row(closeness, r_index[slot]), _row(active, r_index[slot])
            elif role == "ghost" and slot in r_index and ghost is not None:
                r = r_index[slot]
                p_xy = ghost[r]
                p_conf = (gdepth[r] > 0.05).astype(np.float32) if gdepth is not None else np.ones(NUM_LANDMARKS,
                                                                                                   np.float32)
                c, a = _row(closeness, r), _row(active, r)
            try:
                item.set_pose(p_xy, p_conf, c, None if a is None else a.astype(bool))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.warning("skeleton item rejected a pose (%s); unregistering it", exc)
                self._skeletons.pop(key, None)

    def _push_frame(self, feed: QObject, pixels: np.ndarray, fmt: str, fid: int) -> None:
        """``VideoFeed.push_frame(pixels, fmt, width, height, frame_id)`` (posekiosk.app.items.video)."""
        push = getattr(feed, "push_frame", None)
        if push is None:
            if not self._warned_feed:
                self._warned_feed = True
                _log.warning("VideoFeed %s has no push_frame(); video is not shown", type(feed).__name__)
            return
        w, h = self._source_w, self._source_h
        if fmt == "nv12" and pixels.ndim == 2:
            h = pixels.shape[0] * 2 // 3
            w = pixels.shape[1]
        elif pixels.ndim == 3:
            h, w = pixels.shape[:2]
        push(pixels, fmt, int(w), int(h), int(fid))

    @Slot(object)
    def _on_event(self, fields: dict[str, Any]) -> None:
        kind = _s(fields.get("kind"))
        slot = _i(fields.get("slot"), -1)
        data = fields.get("data")
        data = data if isinstance(data, dict) else {}  # an event of a newer engine without a mapping: no data
        self._last_activity = self.now()
        if kind == "player_joined" and 0 <= slot <= 1 and isinstance(data, dict):
            sig = data.get("signature")
            props = {"signature": sig} if isinstance(sig, list) else None
            if data.get("stature_m") is not None:
                props = dict(props or {}, stature_m=_f(data.get("stature_m")))
            self._players[slot].proportions = props
        self._hook("flow_event", kind, slot, data)
        self.eventRaised.emit(kind, slot, data)

    @Slot(object)
    def _on_status(self, fields: dict[str, Any]) -> None:
        self._status.apply(fields)
        self._hook("flow_status", dict(fields))

    @Slot(object)
    def _on_reply(self, fields: dict[str, Any]) -> None:
        msg_id = int(_f(fields.get("id"), -1))
        ok = bool(fields.get("ok", False))
        cmd = self._pending_replies.pop(msg_id, "?")
        if not ok:
            _log.warning("engine refused %s: %s", cmd, fields.get("error"))
        data = fields.get("data") if ok else {"error": fields.get("error")}
        self._hook("flow_reply", msg_id, ok, data)
        self.commandReplied.emit(msg_id, ok, data)

    # ------------------------------------------------------------------ cursor and dwell
    def _update_cursor(self, now: float) -> None:
        dt = max(0.0, min(0.2, now - self._last_frame_t))
        pointer = next((p for p in (self._players[s] for s in self._player_slots) if p._cursor_active), None)
        active = pointer is not None
        pos = (pointer._cursor_x, pointer._cursor_y) if pointer is not None else self._cursor
        slot = pointer._slot if pointer is not None else -1
        hit = ""
        if active:
            self._last_activity = now
            for t in self._targets:
                if t["x"] <= pos[0] <= t["x"] + t["w"] and t["y"] <= pos[1] <= t["y"] + t["h"]:
                    hit = t["name"]
                    break
        changed = active != self._cursor_active or pos != self._cursor or slot != self._cursor_slot
        self._cursor, self._cursor_active, self._cursor_slot = pos, active, slot
        if hit and hit == self._hover:
            self._hover_lost = 0.0
            self._set_hover(hit, min(1.0, self._dwell + dt / DWELL_S))
            if self._dwell >= 1.0:
                name = hit
                self._set_hover("", 0.0)
                self.choose(name)
                return
        elif hit:
            self._set_hover(hit, 0.0)
            self._play("tick")
        elif self._hover:
            self._hover_lost += dt
            if self._hover_lost > DWELL_GRACE_S:
                self._set_hover("", 0.0)
        if changed:
            self.cursorChanged.emit()

    def _set_hover(self, name: str, dwell: float) -> None:
        if name != self._hover or abs(dwell - self._dwell) > 1e-4:
            self._hover, self._dwell = name, dwell
            self.cursorChanged.emit()

    # ------------------------------------------------------------------ best moment (no photo: landmarks only)
    def best_reset(self) -> None:
        """Forget the best moment (a new exercise starts)."""
        self._best = {}
        self._best_capture = False
        self._best_shown = False
        self._session.set(bestBox=[], bestScore=0.0)

    def best_capture(self) -> None:
        """Start keeping the frame with the highest absolute score of every player."""
        self._best_capture = True

    def best_freeze(self) -> None:
        """Stop capturing and freeze the best moment into every ``best`` skeleton item (UI_DESIGN 6.6 / 9)."""
        self._best_capture = False
        self._show_best()

    def _show_best(self) -> None:
        self._best_shown = bool(self._best)
        box: list[float] = []
        score = 0.0
        first = min(self._best) if self._best else None
        if first is not None:
            score, xy, conf = self._best[first][:3]
            seen = xy[conf > 0.3] if np.any(conf > 0.3) else xy
            x0, y0 = (float(v) for v in np.min(seen, axis=0))
            x1, y1 = (float(v) for v in np.max(seen, axis=0))
            box = [round(x0, 1), round(y0, 1), round(max(1.0, x1 - x0), 1), round(max(1.0, y1 - y0), 1)]
        self._session.set(bestBox=box, bestScore=float(score))
        for item, slot, role, _registered in list(self._skeletons.values()):
            if role == "best" and _alive(item):
                self._push_best(item, slot)

    def _push_best(self, item: QObject, slot: int) -> None:
        best = self._best.get(slot)
        try:
            if best is None:
                item.set_pose(np.zeros((NUM_LANDMARKS, 2), np.float32), np.zeros(NUM_LANDMARKS, np.float32))
            else:
                _score, xy, conf, c, a = best
                item.set_pose(xy, conf, c, None if a is None else a.astype(bool))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _log.warning("best-moment item rejected a pose (%s)", exc)

    # ------------------------------------------------------------------ flow plumbing
    def _send(self, name: str, args: dict[str, Any] | None = None) -> int:
        if self._link is None:
            return -1
        msg_id = int(self._link.send(name, args or {}))
        if msg_id >= 0:
            self._pending_replies[msg_id] = name
            if len(self._pending_replies) > 512:  # replies that never came (engine restarts): keep the map small
                for key in list(self._pending_replies)[:256]:
                    self._pending_replies.pop(key, None)
        return msg_id

    def _play(self, name: str) -> None:
        if self._audio is not None:
            self._audio.play(name)

    def _stage(self, stage: str, duration: float = 0.0) -> None:
        """Set the stage of the current mode (development tools and screen tests freeze the flow and call this)."""
        flow = getattr(self._flow, "flow", None)
        if flow is not None and hasattr(flow, "_stage"):
            flow._stage(stage, duration)
        else:
            self._session.set(stage=stage, stageTime=0.0, stageDuration=float(duration), stageProgress=0.0)

    @Slot()
    def _tick(self) -> None:
        self._collect_swaps()
        self._hook("flow_tick")

    # ------------------------------------------------------------------ language
    @Slot()
    def _on_language(self) -> None:
        for p in self._players:
            p.refresh_nickname()
        self.languageChanged.emit()

    @staticmethod
    def nick_parts(track_id: int) -> list[int]:
        """Indices of the adjective and the animal of a nickname (stored instead of the text: language-neutral)."""
        if track_id < 0:
            return [0, 0]
        return [(track_id * 7 + 3) % 12, (track_id * 5 + 1) % 12]

    def _nickname(self, track_id: int) -> str:
        if track_id < 0:
            return ""
        adj, animal = self.nick_parts(track_id)
        if self._i18n is None:
            return f"#{track_id}"
        return self._i18n.t("nick.format", {"adj": self._i18n.t(f"nick.adj.{adj}"),
                                            "animal": self._i18n.t(f"nick.animal.{animal}")})

    # ------------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        self._ticker.stop()
        self._offline_timer.stop()
        self.swap.detach()
        self._collect_swaps()
        self._hook("shutdown")
        self._feeds.clear()
        self._skeletons.clear()
        self._last_video = None
        if Kiosk._instance is self:
            Kiosk._instance = None


def prediction_s(age_ns: int, camera_delay_s: float = 0.0) -> float:
    """How far ahead of its frame a skeleton **without video** (``registered=False``) is drawn: the frame's age since
    it arrived (``age_ns``) plus the camera's light-to-arrival delay (``hello.camera_delay_ms``) - the pose shows the
    scene of that long ago - capped at ``PREDICT_MAX_S`` (a longer extrapolation of the landmark velocities
    overshoots). Skeletons over the video are never predicted (:func:`shown_landmarks`)."""
    return min(PREDICT_MAX_S, max(0.0, age_ns / 1e9 + max(0.0, camera_delay_s)))


def predicted(xy: np.ndarray, xy_s: np.ndarray | None, vxy: np.ndarray | None, i: int, ahead_s: float) -> np.ndarray:
    """Landmarks of person ``i`` drawn ``ahead_s`` after their capture: ``xy_s + vxy * ahead`` (smoothed and
    latency-compensated) when the engine sends both arrays, otherwise the raw landmarks."""
    if xy_s is None or vxy is None or i >= len(xy_s) or i >= len(vxy):
        return xy[i]
    out = np.asarray(xy_s[i], dtype=np.float32) + np.asarray(vxy[i], dtype=np.float32) * np.float32(ahead_s)
    return np.where(np.isfinite(out), out, xy[i]).astype(np.float32)


def shown_landmarks(xy: np.ndarray, xy_s: np.ndarray | None, i: int, vxy: np.ndarray | None = None,
                    lead_s: float = 0.0) -> np.ndarray:
    """Landmarks of person ``i`` as drawn over the video of the same frame (lock-step): the engine's smoothed
    ``xy_s`` (plus ``vxy * lead_s``, at most the filter lag, normally 0), the raw ``xy`` where ``xy_s`` is missing or
    not finite."""
    if xy_s is None or i >= len(xy_s):
        return np.asarray(xy[i], dtype=np.float32)
    out = np.asarray(xy_s[i], dtype=np.float32)
    if lead_s > 0.0 and vxy is not None and i < len(vxy):
        out = out + np.asarray(vxy[i], dtype=np.float32) * np.float32(min(lead_s, 0.034))
    return np.where(np.isfinite(out), out, xy[i]).astype(np.float32)


def _row(arr: np.ndarray | None, i: int) -> np.ndarray | None:
    if arr is None or i >= len(arr):
        return None
    return arr[i]


def _stars(score: float) -> int:
    return 3 if score >= 0.85 else 2 if score >= 0.6 else 1


__all__ = ["Kiosk", "PlayerState", "RunnerState", "StatusState", "SessionState", "MODES", "ENGINE_MODE",
           "SESSION_FIELDS", "PLAYER_FIELDS", "RUNNER_FIELDS", "predicted", "prediction_s", "shown_landmarks",
           "cue_key_of", "LOCKSTEP_LEAD_S"]
