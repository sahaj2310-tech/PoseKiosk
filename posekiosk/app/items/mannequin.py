"""``MannequinItem``: the coach / Pose Studio figure (APP_CONTRACT 2.4).

Draws the canonical skeleton as shaded, depth-sorted capsules through the same ``QSGGeometryNode`` technique as
``SkeletonItem`` (geometry from :mod:`posekiosk.app.render.mannequin_geo`, built on the GUI thread in ``updatePolish``;
the render thread only copies bytes).

Pose input: ``setPoseSpec(spec)`` (the sparse exercise-file form, via ``posekiosk.kinematics.anatomy.pose_from_spec``),
``setQuaternions(bytes)`` (``float32[24, 4]`` w, x, y, z) or, from Python, :meth:`set_pose`. ``playPath(specA, specB,
seconds)`` animates between two poses with ease-in-out timing along an anatomically plausible path
(:class:`posekiosk.app.render.pose_path.PosePath`: anatomical angles inside the joint limits, arms that do not cross, joined
hands that stay joined - per-joint slerp swung the arms across the chest on the way to "arms up"). With ``loop``
(default) it goes A -> B -> A ... with ``holdSeconds`` pauses at B (and at A, unless ``startHoldSeconds`` >= 0 sets
that pause on its own).

Cost on the GUI thread (a tick = path pose + forward kinematics + mesh, about 4 ms): the animation is driven by the
window's frame clock (``QQuickWindow.afterAnimating``, emitted on the GUI thread before each frame's sync; no
render-thread signal), at most ``maxFps`` ticks a second (0 = auto: 30 for figures under 1200 units tall, 60 for
larger ones) and only while something changes: no tick, no kinematics and no mesh while the item is hidden, faded out
(effective opacity 0), out of a window, inside a pause of the loop, or holding the end of a finished non-looping
path. The highlight's 0.5 Hz breathing alone rebuilds at 15 Hz. A one-shot timer wakes the clock at the next change
(end of a pause, next tick when no other animation renders frames); on a window that is never exposed (screenshot
tools) that timer ticks directly.

Interactive mode draws joint handles; mouse or touch on a handle emits ``handlePressed(joint)``, then
``handleDragged(joint, rayOrigin, rayDir)`` (body frame of the displayed figure: unit stature, feet on the floor,
pelvis above the origin, plus the display offset) and ``handleReleased(joint)``. Dragging empty space orbits the view
(``yaw`` / ``pitch``); a tap on empty space emits ``backgroundClicked()``.

Pose Studio additions (interactive parts, owned by the studio package): ``set_pose(quat, offset)`` draws the figure
translated by a *display offset* (so feet planted during a pelvis drag stay where they were on the screen while the
grounded pose underneath re-centres), ``selectedHandle`` draws one handle as selected, ``handlePositions`` /
``handleRadius`` (notify ``handlesMoved``) give the on-screen position of every handle for QML overlays (pins,
selection ring, limit arcs), ``projectPoint(p)`` maps a display-frame point to item coordinates,
:meth:`view_forward` is the viewing direction (the studio's depth control) and ``fitZoom(margin, top, bottom, yaw,
pitch)`` the zoom that frames the pose shown (automatic framing: a standing figure fills the height, arms-out poses the
width, clear of overlay bands at the top and bottom).
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
from PySide6.QtCore import Property, QByteArray, QPointF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QHoverEvent, QMouseEvent, QTouchEvent, QVector3D
from PySide6.QtQuick import QQuickItem

from ...core.rot import qslerp
from ...core.skeleton_def import NUM_JOINTS
from ..render import mannequin_geo as mg
from ..render.pose_path import PosePath
from .skeleton import VertexBufferItem, qcolor_rgba, rgba_qcolor

_log = logging.getLogger(__name__)

try:  # optional: the anatomy helpers turn exercise-file specs into quaternions
    from ...kinematics.anatomy import pose_from_spec as _pose_from_spec
except Exception:  # pragma: no cover - the kinematics package is part of the product, this is only a guard
    _pose_from_spec = None
    _log.warning("posekiosk.kinematics.anatomy unavailable: setPoseSpec accepts only raw quaternions")

try:
    from ...kinematics.fk import grounded_joints as _grounded_joints
except Exception:  # pragma: no cover
    _grounded_joints = None
    _log.warning("posekiosk.kinematics.fk unavailable: MannequinItem cannot pose the figure")

_STYLES = ("coach", "thumbnail", "studio")
_PULSE_HZ = 10.0  # highlight breathing alone (a 0.5 Hz pulse needs no more)
_MIN_MOVE_PX = 0.6  # a tick whose joints move less than this on screen keeps the last mesh (ease-in / ease-out ends)
_AUTO_TALL = 1200.0  # figures at least this tall (item units) tick at 60 Hz, smaller ones at 30 Hz
_DIM_RECHECK_MS = 250  # visible but faded out (a parent may fade in again): look again this often
_FRAME_EARLY_S = 0.004  # a frame this close before the next due tick takes it
_MOUSE_PICK_PX = 22.0  # minimum pick radius in device pixels for a mouse
_TOUCH_PICK_PX = 44.0  # ... and for a finger


def _rest_quat() -> np.ndarray:
    q = np.zeros((NUM_JOINTS, 4), dtype=np.float32)
    q[:, 0] = 1.0
    return q


def spec_to_quat(spec: Any) -> np.ndarray:
    """Exercise-file pose spec (mapping, JSON text, or ``{"q": ...}`` entries) -> ``float32[24, 4]``.

    Also accepts a ``{"pose": spec}`` / ``{"joints": spec}`` wrapper and a flat list of 96 numbers.
    """
    if spec is None:
        return _rest_quat()
    if isinstance(spec, (bytes, bytearray, QByteArray)):
        spec = bytes(spec).decode("utf-8")
    if isinstance(spec, str):
        spec = json.loads(spec) if spec.strip() else {}
    if isinstance(spec, (list, tuple, np.ndarray)):
        arr = np.asarray(spec, dtype=np.float32).reshape(NUM_JOINTS, 4)
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
    if not isinstance(spec, Mapping):
        raise ValueError(f"unsupported pose spec of type {type(spec).__name__}")
    for key in ("pose", "joints"):
        inner = spec.get(key)
        if isinstance(inner, Mapping) and len(spec) <= 3:
            spec = inner
            break
    if _pose_from_spec is not None:
        return np.asarray(_pose_from_spec(spec).quat, dtype=np.float32)
    from ...core.skeleton_def import JOINT_INDEX  # fallback: raw quaternions only

    q = _rest_quat()
    for joint, entry in spec.items():
        if isinstance(entry, Mapping) and "q" in entry:
            v = np.asarray(entry["q"], dtype=np.float32)
            q[JOINT_INDEX[joint]] = v / max(float(np.linalg.norm(v)), 1e-9)
    return q


def ease_in_out(t: float) -> float:
    """Smooth cubic ease-in-out on [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0


class MannequinItem(VertexBufferItem):
    """Shaded 3D-looking figure for the coach, thumbnails and the Pose Studio."""

    yawChanged = Signal()
    pitchChanged = Signal()
    orthographicChanged = Signal()
    zoomChanged = Signal()
    mirroredChanged = Signal()
    accentChanged = Signal()
    highlightChanged = Signal()
    interactiveChanged = Signal()
    showFloorChanged = Signal()
    showCameraChanged = Signal()
    drawStyleChanged = Signal()
    loopChanged = Signal()
    holdSecondsChanged = Signal()
    startHoldSecondsChanged = Signal()
    playingChanged = Signal()
    highlightPulseChanged = Signal()
    poseChanged = Signal()
    pathFinished = Signal()
    handlePressed = Signal(str)
    handleDragged = Signal(str, QVector3D, QVector3D)
    handleReleased = Signal(str)
    backgroundClicked = Signal()
    selectedHandleChanged = Signal()
    handlesMoved = Signal()
    maxFpsChanged = Signal()
    highlightColorChanged = Signal()

    def __init__(self, parent: QQuickItem | None = None) -> None:
        super().__init__(parent)
        self._yaw = 0.0
        self._pitch = 6.0
        self._ortho = False
        self._zoom = 1.0
        self._mirrored = False
        self._accent = (0x19 / 255.0, 0xE3 / 255.0, 0xC2 / 255.0, 1.0)
        self._highlight: list[str] = []
        self._hl_mask = np.zeros(len(mg.PART_NAMES), dtype=bool)
        self._hl_colour = (1.0, 0x7A / 255.0, 0x3D / 255.0, 1.0)  # Theme.stretch
        self._interactive = False
        self._show_floor = True
        self._show_camera = False
        self._draw_style = "coach"
        self._loop = True
        self._hold_s = 0.6
        self._start_hold_s = -1.0  # < 0: the pause at pose A equals holdSeconds
        self._pulse = True
        self._quat = _rest_quat()
        self._joints: np.ndarray | None = None
        self._landmarks: np.ndarray | None = None
        self._mesh: mg.Mesh | None = None
        self._hover = ""
        self._active = ""
        self._orbit: tuple[float, float, float, float] | None = None
        # Pose Studio: display offset, selected handle, handle positions for overlays, tap detection.
        self._offset = np.zeros(3, dtype=np.float32)
        self._selected = ""
        self._handle_cache: tuple[dict[str, QPointF], float] | None = None
        self._orbit_moved = False
        # Path animation state (GUI thread only).
        self._path_a = self._quat
        self._path_b = self._quat
        self._path: PosePath | None = None
        self._path_s = 1.0
        self._path_t0 = -1.0
        self._last_k = -1.0
        self._t_origin = time.monotonic()
        # Frame-clock driver (see the module docstring).
        self._max_fps = 0
        self._last_tick = -1e9
        self._frames_win: Any = None  # the window whose afterAnimating drives the ticks
        self._needs_build = False
        self._built_joints: np.ndarray | None = None  # joints of the last mesh (sub-pixel moves keep it)
        self._built_at = 0.0  # monotonic time of the last mesh (the pulse's own rate)
        self._built_k = -1.0  # path position of the last mesh
        #: Twice the largest on-screen joint travel of the whole path (item units): |dk| x this bounds a step's motion.
        self._path_extent = 0.0
        self._wake = QTimer(self)
        self._wake.setSingleShot(True)
        self._wake.timeout.connect(self._on_wake)
        self._timer = self._wake  # the name older probes and tests look at ("no tick once posed": inactive)
        #: Diagnostics (perf probes, tests): ticks run and their GUI-thread time.
        self.tick_count = 0
        self.tick_ms = 0.0
        self.visibleChanged.connect(self._reschedule)
        self.opacityChanged.connect(self._reschedule)
        self.heightChanged.connect(self._reschedule)
        self._update_fk()

    # ------------------------------------------------------------------------------------------------------ poses
    def set_pose(self, quat: np.ndarray, offset: np.ndarray | None = None) -> None:
        """Show a pose given as local joint quaternions ``float32[24, 4]`` (GUI thread), optionally translated by a
        display ``offset`` (body-frame metres of a unit-stature figure; Pose Studio)."""
        q = np.asarray(quat, dtype=np.float32).reshape(NUM_JOINTS, 4)
        self._quat = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        if offset is not None:
            off = np.asarray(offset, dtype=np.float32).reshape(3)
            self._offset = off if np.all(np.isfinite(off)) else np.zeros(3, dtype=np.float32)
        self._update_fk()
        self.poseChanged.emit()
        self.invalidate()

    def display_offset(self) -> np.ndarray:
        """The translation the figure is drawn with (see :meth:`set_pose`)."""
        return self._offset.copy()

    def quaternions(self) -> np.ndarray:
        """The pose currently shown."""
        return self._quat.copy()

    def joints(self) -> np.ndarray | None:
        """Grounded joint positions of the figure shown (unit stature), ``[24, 3]``."""
        return None if self._joints is None else self._joints.copy()

    def landmarks(self) -> np.ndarray | None:
        """Grounded landmarks of the figure shown, ``[32, 3]``."""
        return None if self._landmarks is None else self._landmarks.copy()

    def _update_fk(self) -> None:
        if _grounded_joints is None:
            self._joints = self._landmarks = None
            return
        pos, _rot, lm = _grounded_joints(self._quat)
        self._joints = np.asarray(pos, dtype=np.float32) + self._offset
        self._landmarks = np.asarray(lm, dtype=np.float32) + self._offset

    @Slot("QVariant")
    def setPoseSpec(self, spec: Any) -> None:  # noqa: N802 - QML API
        """Show an exercise-file pose spec (``{"l_shoulder": {"flexion": 90}, ...}``)."""
        try:
            q = spec_to_quat(_plain(spec))
        except Exception:
            _log.exception("MannequinItem.setPoseSpec: bad spec")
            return
        self.stop()
        self.set_pose(q)

    @Slot(QByteArray)
    def setQuaternions(self, data: QByteArray | bytes) -> None:  # noqa: N802 - QML API
        """Show raw quaternions: ``float32[24, 4]`` (w, x, y, z) as bytes."""
        raw = bytes(data)
        if len(raw) != NUM_JOINTS * 4 * 4:
            _log.error("setQuaternions expects %d bytes, got %d", NUM_JOINTS * 16, len(raw))
            return
        self.stop()
        self.set_pose(np.frombuffer(raw, dtype="<f4").reshape(NUM_JOINTS, 4))

    @Slot("QVariant", "QVariant", float)
    def playPath(self, spec_a: Any, spec_b: Any, seconds: float) -> None:  # noqa: N802 - QML API
        """Animate from pose A to pose B over ``seconds`` (looping back and forth when ``loop`` is set)."""
        try:
            qa = spec_to_quat(_plain(spec_a))
            qb = spec_to_quat(_plain(spec_b))
        except Exception:
            _log.exception("MannequinItem.playPath: bad spec")
            return
        self.play_quaternions(qa, qb, seconds)

    def play_quaternions(self, qa: np.ndarray, qb: np.ndarray, seconds: float) -> None:
        """Python form of :meth:`playPath`."""
        self._path_a = np.asarray(qa, dtype=np.float32).reshape(NUM_JOINTS, 4)
        self._path_b = np.asarray(qb, dtype=np.float32).reshape(NUM_JOINTS, 4)
        try:
            self._path = PosePath(self._path_a, self._path_b)
        except Exception:  # noqa: BLE001 - an odd pose still animates, along the plain per-joint slerp
            _log.exception("MannequinItem: no anatomical path between these poses; using slerp")
            self._path = None
        self._path_s = max(float(seconds), 0.05)
        self._path_extent = self._extent_of(self._path_a, self._path_b)
        was = self._path_running()
        self._path_t0 = time.monotonic()
        self._last_k = -1.0
        self._built_k = -1.0
        self._last_tick = -1e9
        if not was:
            self.playingChanged.emit()
        self._apply_path(0.0)
        self._build_if_needed()
        self._reschedule()

    @Slot()
    def stop(self) -> None:
        """Stop a running path animation (the current pose stays; a highlight keeps breathing)."""
        was = self._path_running()
        self._path_t0 = -1.0
        self._reschedule()
        if was:
            self.playingChanged.emit()

    def _needs_pulse_timer(self) -> bool:
        return self._pulse and bool(np.any(self._hl_mask))

    def _path_running(self) -> bool:
        return self._path_t0 >= 0.0

    # --------------------------------------------------------------------------------------- frame-clock driver
    def _fps(self) -> float:
        if self._max_fps > 0:
            return float(self._max_fps)
        return 60.0 if self.height() >= _AUTO_TALL else 30.0

    def _effective_opacity(self) -> float:
        o, item = 1.0, self
        while item is not None:
            o *= float(item.opacity())
            if o <= 0.01:
                return 0.0
            item = item.parentItem()
        return o

    def _can_draw(self) -> bool:
        return (self.window() is not None and self.isVisible() and self.width() > 1 and self.height() > 1
                and self._effective_opacity() > 0.01)

    def _needs_ticks(self) -> bool:
        return self._path_running() or self._needs_pulse_timer()

    def _phase(self, elapsed: float) -> tuple[float, bool, float]:
        """``(k, moving, seconds until the current pause ends)`` of the path at ``elapsed`` seconds."""
        s = self._path_s
        hold = self._hold_s
        hold_a = self._start_hold_s if self._start_hold_s >= 0.0 else hold
        if not self._loop:
            return (1.0 if elapsed >= s else ease_in_out(elapsed / s)), True, 0.0
        cycle = 2.0 * s + hold + hold_a
        t = math.fmod(max(elapsed, 0.0), cycle)
        if t < s:
            return ease_in_out(t / s), True, 0.0
        if t < s + hold:
            return 1.0, False, s + hold - t
        if t < 2.0 * s + hold:
            return 1.0 - ease_in_out((t - s - hold) / s), True, 0.0
        return 0.0, False, cycle - t

    def _next_due(self, now: float) -> float:
        """Monotonic time of the next tick (inf = nothing to do)."""
        due = math.inf
        if self._path_running():
            _k, moving, pause = self._phase(now - self._path_t0)
            due = self._last_tick + 1.0 / self._fps() if moving else now + pause
        if self._needs_pulse_timer():
            due = min(due, self._last_tick + 1.0 / _PULSE_HZ)
        return due

    @Slot()
    def _reschedule(self) -> None:
        """Start, move or stop the frame clock for the current state (cheap; called on every relevant change)."""
        if not self._needs_ticks():
            self._detach_frames()
            self._wake.stop()
            return
        if not self._can_draw():
            # Hidden, faded out or without a window: no ticks at all. A visible item whose parent faded it out may
            # come back without a signal of its own, so look again now and then; a hidden one waits for visibleChanged.
            self._detach_frames()
            if self.window() is not None and self.isVisible():
                self._wake.start(_DIM_RECHECK_MS)
            else:
                self._wake.stop()
            return
        win = self.window()
        if self._frames_win is not win:
            self._detach_frames()
            win.afterAnimating.connect(self._on_frame)
            self._frames_win = win
        self._arm(time.monotonic())

    def _detach_frames(self) -> None:
        win = self._frames_win
        self._frames_win = None
        if win is not None:
            try:
                win.afterAnimating.disconnect(self._on_frame)
            except (RuntimeError, TypeError):
                pass

    def _arm(self, now: float) -> None:
        due = self._next_due(now)
        if math.isfinite(due):
            self._wake.start(int(max(0.0, due - now) * 1000.0))
        else:
            self._wake.stop()

    @Slot()
    def _on_wake(self) -> None:
        """The next tick is due (or a faded item looks again): ask the window for a frame - the tick then runs on the
        frame clock - or, on a window that is never exposed, tick here."""
        if not self._needs_ticks():
            self._reschedule()
            return
        if not self._can_draw():
            self._reschedule()
            return
        win = self.window()
        if self._frames_win is None:
            self._reschedule()
        if win is not None and win.isExposed():
            win.update()
            # if no frame comes (an occluded window), the next wake ticks directly
            self._wake.start(max(1, int(1000.0 / self._fps()) * 2))
        else:
            self._run_tick(time.monotonic())
            self._arm(time.monotonic())

    @Slot()
    def _on_frame(self) -> None:
        """``afterAnimating`` of the window (GUI thread, before this frame's sync)."""
        if not self._needs_ticks() or not self._can_draw():
            self._reschedule()
            return
        now = time.monotonic()
        if now + _FRAME_EARLY_S >= self._next_due(now):
            self._run_tick(now)
        self._arm(now)

    def _run_tick(self, now: float) -> None:
        t0 = time.perf_counter()
        self._last_tick = now
        if self._path_running():
            self._apply_path(now - self._path_t0)
        elif self._needs_pulse_timer():
            self._needs_build = True
        self._build_if_needed()
        self.tick_count += 1
        self.tick_ms += (time.perf_counter() - t0) * 1000.0

    def _build_if_needed(self) -> None:
        """Build the mesh now (it is drawn in this frame's sync) when the pose or the pulse changed."""
        if not self._needs_build:
            return
        self._needs_build = False
        if self.isVisible():
            self._stale = False
            self.rebuild_now()
        else:
            self._stale = True

    def _extent_of(self, qa: np.ndarray, qb: np.ndarray) -> float:
        """Twice the largest joint travel between two poses, in item units (0 = unknown: never skip a step). The
        path between them is not a straight line, so the factor 2 keeps the bound on the safe side."""
        if _grounded_joints is None:
            return 0.0
        try:
            ja = np.asarray(_grounded_joints(qa)[0], dtype=np.float32)
            jb = np.asarray(_grounded_joints(qb)[0], dtype=np.float32)
        except Exception:  # noqa: BLE001 - no bound: every step is computed
            return 0.0
        return 2.0 * float(np.abs(jb - ja).max()) * max(self.height(), 1.0) * self._zoom

    def _pulse_due(self) -> bool:
        """The highlight's breathing wants a new mesh (at most ``_PULSE_HZ`` a second)."""
        return self._needs_pulse_timer() and time.monotonic() - self._built_at >= 1.0 / _PULSE_HZ - 0.004

    def _moved_px(self) -> float:
        """How far (item units, about pixels) the joints moved since the mesh was last built."""
        built = self._built_joints
        if built is None or self._joints is None or built.shape != self._joints.shape:
            return math.inf
        scale = max(self.height(), 1.0) * self._zoom
        return float(np.abs(self._joints - built).max()) * scale

    def build_vertices(self) -> np.ndarray:
        self._built_joints = None if self._joints is None else self._joints.copy()
        self._built_at = time.monotonic()
        self._built_k = self._last_k
        return self._build_mesh()

    def path_pose(self, k: float) -> np.ndarray:
        """The pose ``k`` (0..1) of the way along the current path (``float32[24, 4]``)."""
        if self._path is not None:
            return self._path.at(k)
        return np.asarray(qslerp(self._path_a, self._path_b, np.float32(k)), dtype=np.float32)

    def _apply_path(self, elapsed: float) -> None:
        k, _moving, _pause = self._phase(elapsed)
        finishing = not self._loop and elapsed >= self._path_s
        # A step too small to see (the creeping ends of the eased move) costs no pose, kinematics or mesh at all.
        if (not finishing and self._path_extent > 0.0 and abs(k - self._built_k) * self._path_extent < _MIN_MOVE_PX
                and k != self._last_k and not self._pulse_due()):
            return
        if k != self._last_k:  # pauses keep the pose: no FK, no rebuild (the pulse still breathes)
            self._last_k = k
            self._quat = self.path_pose(k)
            self._update_fk()
            self.poseChanged.emit()
            # Near the ends of the eased move the joints creep by fractions of a pixel: keep the last mesh then
            # (the last step of a path, every visible move and the pulse at its own rate still rebuild).
            if finishing or self._moved_px() >= _MIN_MOVE_PX or self._pulse_due():
                self._needs_build = True
        elif self._pulse_due():
            self._needs_build = True
        if not self._loop and elapsed >= self._path_s:
            self._path_t0 = -1.0
            self.playingChanged.emit()
            self.pathFinished.emit()

    # ------------------------------------------------------------------------------------------------ releasing
    def _release(self) -> None:
        self._wake.stop()
        self._detach_frames()
        self._mesh = None
        self._path = None
        self._joints = None
        self._landmarks = None
        self._built_joints = None
        self._handle_cache = None
        super()._release()

    def _on_window_attached(self) -> None:
        if self._joints is None:
            self._update_fk()
        self._reschedule()

    def holds_buffers(self) -> bool:
        return super().holds_buffers() or self._mesh is not None or self._joints is not None or self._path is not None

    # ------------------------------------------------------------------------------------------------- geometry
    def view(self) -> mg.View:
        """The orbit camera for the current properties and size."""
        return mg.View(
            width=max(self.width(), 1.0), height=max(self.height(), 1.0), yaw_deg=self._yaw, pitch_deg=self._pitch,
            zoom=self._zoom, orthographic=self._ortho, mirrored=self._mirrored,
        )

    def style_object(self) -> mg.MannequinStyle:
        feather = 1.0 / max(self.device_scale(), 1e-6)
        accent = self._accent[:3]
        pulse = 1.0
        if self._pulse and np.any(self._hl_mask):
            pulse = 0.72 + 0.28 * math.sin((time.monotonic() - self._t_origin) * math.pi)  # 0.5 Hz breathing
        kw: dict[str, Any] = {
            "accent": accent, "feather": feather, "highlight": self._hl_mask, "highlight_strength": pulse,
            "highlight_colour": self._hl_colour[:3],
            "floor": self._show_floor, "camera_marker": self._show_camera,
            "handles": mg.HANDLE_JOINTS if self._interactive else (), "hover": self._hover,
            "active": self._active or self._selected,
        }
        if self._draw_style == "thumbnail":
            return mg.MannequinStyle.thumbnail(**kw)
        if self._draw_style == "studio":
            return mg.MannequinStyle.studio(**kw)
        return mg.MannequinStyle.coach(**kw)

    def _build_mesh(self) -> np.ndarray:
        if self._joints is None or self._landmarks is None or self.width() <= 1 or self.height() <= 1:
            self._mesh = None
            return np.zeros((0, 3), dtype=np.float32)
        self._mesh = mg.build(self._joints, self._landmarks, self.view(), self.style_object())
        return self._mesh.vertices

    def handle_at(self, pos: QPointF, touch: bool = False) -> str:
        """Name of the handle under an item-coordinate position ('' if none)."""
        mesh = self._mesh
        if mesh is None or not mesh.handle_names:
            return ""
        min_px = _TOUCH_PICK_PX if touch else _MOUSE_PICK_PX
        radius = max(mesh.handle_radius * 1.15, min_px / max(self.device_scale(), 1e-6))
        i = mg.pick((pos.x(), pos.y()), mesh.handle_xy, radius, mesh.handle_depth)
        return mesh.handle_names[i] if i >= 0 else ""

    def pointer_ray(self, pos: QPointF) -> tuple[QVector3D, QVector3D]:
        """Ray through an item position in the figure's body frame."""
        o, d = mg.ray((pos.x(), pos.y()), self.view())
        return QVector3D(*map(float, o)), QVector3D(*map(float, d))

    # ------------------------------------------------------------------------------------- Pose Studio overlays
    def invalidate(self) -> None:
        super().invalidate()
        if getattr(self, "_interactive", False):
            self._handle_cache = None
            self.handlesMoved.emit()

    def view_forward(self) -> np.ndarray:
        """Unit viewing direction (from the eye into the scene) in the figure's body frame."""
        return np.asarray(mg.camera(self.view()).rot[2], dtype=np.float64)

    def _handle_layout(self) -> tuple[dict[str, QPointF], float]:
        if self._handle_cache is None:
            out: dict[str, QPointF] = {}
            radius = 0.0
            if self._joints is not None and self._landmarks is not None and self.width() > 1 and self.height() > 1:
                names = tuple(mg.HANDLE_JOINTS)
                pts = mg.handle_points(self._joints, self._landmarks, names)
                view = self.view()
                xy, _depth = mg.project(pts, view)
                for i, n in enumerate(names):
                    out[n] = QPointF(float(xy[i, 0]), float(xy[i, 1]))
                cam = mg.camera(view)
                feather = 1.0 / max(self.device_scale(), 1e-6)
                radius = max(0.042 * mg.stature_of(self._joints) * cam.scale, 9.0 * feather)
            self._handle_cache = (out, float(radius))
        return self._handle_cache

    def _get_handle_positions(self) -> dict[str, QPointF]:
        return dict(self._handle_layout()[0])

    handlePositions = Property("QVariantMap", _get_handle_positions, notify=handlesMoved)
    handleRadius = Property(float, lambda s: s._handle_layout()[1], notify=handlesMoved)

    @Slot(QVector3D, result=QPointF)
    def projectPoint(self, p: QVector3D) -> QPointF:  # noqa: N802 - QML API
        """A display-frame point (unit stature, same frame as the rays) in item coordinates."""
        xy, _ = mg.project(np.array([[p.x(), p.y(), p.z()]], dtype=np.float32), self.view())
        return QPointF(float(xy[0, 0]), float(xy[0, 1]))

    def project_points(self, points: np.ndarray) -> np.ndarray:
        """Display-frame points ``[N, 3]`` -> item coordinates ``[N, 2]``."""
        xy, _ = mg.project(np.asarray(points, dtype=np.float32).reshape(-1, 3), self.view())
        return xy

    @Slot(float, float, float, float, float, result=float)
    def fitZoom(self, margin: float = 0.86, top: float = 0.0, bottom: float = 0.0,  # noqa: N802 - QML API
                yaw: float = float("nan"), pitch: float = float("nan")) -> float:
        """The zoom at which the figure shown fills ``margin`` of the item (width or height, whichever binds) seen
        from ``yaw`` / ``pitch`` (degrees; NaN = the current view), keeping ``top`` / ``bottom`` item units free for
        overlays (captions, tool bars). Pose Studio framing: a standing figure fills the height, arms-out poses the
        width. Returns the current zoom when the item has no size yet."""
        if self._landmarks is None or self.width() <= 1 or self.height() <= 1:
            return float(self._zoom)
        view = self.view()
        view.zoom = 1.0
        if math.isfinite(yaw):
            view.yaw_deg = float(yaw)
        if math.isfinite(pitch):
            view.pitch_deg = min(max(float(pitch), -89.0), 89.0)
        pts = np.concatenate((self._landmarks, self._joints if self._joints is not None else self._landmarks))
        xy, depth = mg.project(pts, view)
        ok = np.isfinite(xy).all(axis=1) & (depth > 0)
        if not np.any(ok):
            return float(self._zoom)
        cam = mg.camera(view)
        dx = np.abs(xy[ok, 0] - cam.cx).max()
        dy_top = np.maximum(cam.cy - xy[ok, 1], 0.0).max()
        dy_bottom = np.maximum(xy[ok, 1] - cam.cy, 0.0).max()
        k = max(0.1, min(1.0, float(margin)))
        up = max(cam.cy - max(float(top), 0.0), 0.1 * self.height())  # room above / below the look-at point
        down = max(self.height() - cam.cy - max(float(bottom), 0.0), 0.1 * self.height())
        limits = [0.5 * k * self.width() / max(float(dx), 1e-3)]
        limits.append(k * up / max(float(dy_top), 1e-3))
        limits.append(k * down / max(float(dy_bottom), 1e-3))
        return float(min(max(min(limits), 0.4), 3.0))

    def _get_selected(self) -> str:
        return self._selected

    def _set_selected(self, name: str) -> None:
        name = str(name or "")
        if name != self._selected:
            self._selected = name
            self.selectedHandleChanged.emit()
            self.invalidate()

    selectedHandle = Property(str, _get_selected, _set_selected, notify=selectedHandleChanged)

    # ------------------------------------------------------------------------------------------------- pointer
    def _press(self, pos: QPointF, touch: bool) -> bool:
        if not self._interactive:
            return False
        name = self.handle_at(pos, touch)
        if name:
            self._active = name
            self.invalidate()
            self.handlePressed.emit(name)
            o, d = self.pointer_ray(pos)
            self.handleDragged.emit(name, o, d)
            return True
        self._orbit = (pos.x(), pos.y(), self._yaw, self._pitch)
        self._orbit_moved = False
        return True

    def _move(self, pos: QPointF) -> None:
        if self._active:
            o, d = self.pointer_ray(pos)
            self.handleDragged.emit(self._active, o, d)
        elif self._orbit is not None:
            x0, y0, yaw0, pitch0 = self._orbit
            if not self._orbit_moved and math.hypot(pos.x() - x0, pos.y() - y0) * self.device_scale() < 8.0:
                return  # a tap, not a turn (yet)
            self._orbit_moved = True
            k = 180.0 / max(self.width(), 1.0)
            self._set_yaw(yaw0 - (pos.x() - x0) * k * (-1.0 if self._mirrored else 1.0))
            self._set_pitch(min(max(pitch0 + (pos.y() - y0) * k * 0.6, -30.0), 80.0))

    def _pointer_release(self) -> None:
        """A press ends (mouse / touch up, grab lost). Until 2026-11-16 this was also called ``_release`` and so
        replaced the buffer release above: a MannequinItem that left its window kept its mesh, path and joints."""
        name = self._active
        tapped = self._orbit is not None and not self._orbit_moved
        self._active = ""
        self._orbit = None
        self._orbit_moved = False
        if name:
            self.invalidate()
            self.handleReleased.emit(name)
        elif tapped:
            self.backgroundClicked.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._press(event.position(), False):
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._move(event.position())
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._pointer_release()
        event.accept()

    def hoverMoveEvent(self, event: QHoverEvent) -> None:  # noqa: N802
        if self._interactive and not self._active:
            name = self.handle_at(event.position())
            if name != self._hover:
                self._hover = name
                self.setCursor(Qt.CursorShape.OpenHandCursor if name else Qt.CursorShape.ArrowCursor)
                self.invalidate()
        event.accept()

    def hoverLeaveEvent(self, event: QHoverEvent) -> None:  # noqa: N802
        if self._hover:
            self._hover = ""
            self.invalidate()
        event.accept()

    def touchEvent(self, event: QTouchEvent) -> None:  # noqa: N802
        points = event.points()
        if not points:
            event.ignore()
            return
        p = points[0]
        t = event.type()
        if t == QTouchEvent.Type.TouchBegin:
            if self._press(p.position(), True):
                event.accept()
            else:
                event.ignore()
            return
        if t == QTouchEvent.Type.TouchUpdate:
            self._move(p.position())
        elif t in (QTouchEvent.Type.TouchEnd, QTouchEvent.Type.TouchCancel):
            self._pointer_release()
        event.accept()

    def touchUngrabEvent(self) -> None:  # noqa: N802
        self._pointer_release()

    def mouseUngrabEvent(self) -> None:  # noqa: N802
        self._pointer_release()

    # ------------------------------------------------------------------------------------------------ properties
    def _set(self, attr: str, value: object, signal: Signal) -> None:
        if getattr(self, attr) == value:
            return
        setattr(self, attr, value)
        signal.emit()
        self.invalidate()

    def _get_yaw(self) -> float:
        return self._yaw

    def _set_yaw(self, v: float) -> None:
        v = float(v)
        self._set("_yaw", v if math.isfinite(v) else 0.0, self.yawChanged)

    yaw = Property(float, _get_yaw, _set_yaw, notify=yawChanged)

    def _get_pitch(self) -> float:
        return self._pitch

    def _set_pitch(self, v: float) -> None:
        v = float(v)
        self._set("_pitch", min(max(v, -89.0), 89.0) if math.isfinite(v) else 0.0, self.pitchChanged)

    pitch = Property(float, _get_pitch, _set_pitch, notify=pitchChanged)

    def _get_ortho(self) -> bool:
        return self._ortho

    def _set_ortho(self, v: bool) -> None:
        self._set("_ortho", bool(v), self.orthographicChanged)

    orthographic = Property(bool, _get_ortho, _set_ortho, notify=orthographicChanged)

    def _get_zoom(self) -> float:
        return self._zoom

    def _set_zoom(self, v: float) -> None:
        v = float(v)
        self._set("_zoom", min(max(v, 0.05), 20.0) if math.isfinite(v) else 1.0, self.zoomChanged)

    zoom = Property(float, _get_zoom, _set_zoom, notify=zoomChanged)

    def _get_mirrored(self) -> bool:
        return self._mirrored

    def _set_mirrored(self, v: bool) -> None:
        self._set("_mirrored", bool(v), self.mirroredChanged)

    mirrored = Property(bool, _get_mirrored, _set_mirrored, notify=mirroredChanged)

    def _get_accent(self) -> QColor:
        return rgba_qcolor(self._accent)

    def _set_accent(self, c: QColor) -> None:
        self._set("_accent", qcolor_rgba(QColor(c)), self.accentChanged)

    accent = Property(QColor, _get_accent, _set_accent, notify=accentChanged)

    def _get_highlight(self) -> list[str]:
        return list(self._highlight)

    def _set_highlight(self, names: list[str]) -> None:
        names = [str(n) for n in (names or [])]
        if names == self._highlight:
            return
        self._highlight = names
        self._hl_mask = mg.highlight_mask(names)
        self.highlightChanged.emit()
        self.invalidate()
        self._reschedule()

    highlight = Property("QStringList", _get_highlight, _set_highlight, notify=highlightChanged)

    def _get_hl_colour(self) -> QColor:
        return rgba_qcolor(self._hl_colour)

    def _set_hl_colour(self, c: QColor) -> None:
        self._set("_hl_colour", qcolor_rgba(QColor(c)), self.highlightColorChanged)

    #: Colour of the stretch highlight (an emissive rim and a halo); default Theme.stretch (#FF7A3D).
    highlightColor = Property(QColor, _get_hl_colour, _set_hl_colour, notify=highlightColorChanged)

    def _get_interactive(self) -> bool:
        return self._interactive

    def _set_interactive(self, v: bool) -> None:
        v = bool(v)
        if v == self._interactive:
            return
        self._interactive = v
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton if v else Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(v)
        self.setAcceptTouchEvents(v)
        if not v:
            self._hover = self._active = ""
        self.interactiveChanged.emit()
        self.invalidate()

    interactive = Property(bool, _get_interactive, _set_interactive, notify=interactiveChanged)

    def _get_show_floor(self) -> bool:
        return self._show_floor

    def _set_show_floor(self, v: bool) -> None:
        self._set("_show_floor", bool(v), self.showFloorChanged)

    showFloor = Property(bool, _get_show_floor, _set_show_floor, notify=showFloorChanged)

    def _get_show_camera(self) -> bool:
        return self._show_camera

    def _set_show_camera(self, v: bool) -> None:
        self._set("_show_camera", bool(v), self.showCameraChanged)

    showCamera = Property(bool, _get_show_camera, _set_show_camera, notify=showCameraChanged)

    def _get_draw_style(self) -> str:
        return self._draw_style

    def _set_draw_style(self, v: str) -> None:
        v = str(v)
        if v not in _STYLES:
            _log.warning("MannequinItem: unknown drawStyle %r (expected one of %s)", v, ", ".join(_STYLES))
            return
        self._set("_draw_style", v, self.drawStyleChanged)

    drawStyle = Property(str, _get_draw_style, _set_draw_style, notify=drawStyleChanged)

    def _get_loop(self) -> bool:
        return self._loop

    def _set_loop(self, v: bool) -> None:
        self._set("_loop", bool(v), self.loopChanged)

    loop = Property(bool, _get_loop, _set_loop, notify=loopChanged)

    def _get_hold(self) -> float:
        return self._hold_s

    def _set_hold(self, v: float) -> None:
        self._set("_hold_s", max(float(v), 0.0), self.holdSecondsChanged)

    holdSeconds = Property(float, _get_hold, _set_hold, notify=holdSecondsChanged)

    def _get_start_hold(self) -> float:
        return self._start_hold_s

    def _set_start_hold(self, v: float) -> None:
        v = float(v)
        self._set("_start_hold_s", v if math.isfinite(v) and v >= 0.0 else -1.0, self.startHoldSecondsChanged)

    #: Pause at pose A of a looping path (seconds); a negative value (default) uses ``holdSeconds``.
    startHoldSeconds = Property(float, _get_start_hold, _set_start_hold, notify=startHoldSecondsChanged)

    def _get_pulse(self) -> bool:
        return self._pulse

    def _set_pulse(self, v: bool) -> None:
        self._set("_pulse", bool(v), self.highlightPulseChanged)
        self._reschedule()

    highlightPulse = Property(bool, _get_pulse, _set_pulse, notify=highlightPulseChanged)

    def _get_playing(self) -> bool:
        return self._path_running()

    playing = Property(bool, _get_playing, notify=playingChanged)

    def _get_max_fps(self) -> int:
        return self._max_fps

    def _set_max_fps(self, v: int) -> None:
        v = max(0, min(int(v), 240))
        if v != self._max_fps:
            self._max_fps = v
            self.maxFpsChanged.emit()
            self._reschedule()

    #: Most animation ticks per second; 0 (default) = auto: 30 for figures under 1200 units tall, 60 for larger ones.
    maxFps = Property(int, _get_max_fps, _set_max_fps, notify=maxFpsChanged)


def _plain(v: Any) -> Any:
    """QJSValue / QVariant wrappers -> plain Python containers."""
    to_variant = getattr(v, "toVariant", None)
    if callable(to_variant):
        v = to_variant()
    return v


__all__ = ["MannequinItem", "spec_to_quat", "ease_in_out"]
