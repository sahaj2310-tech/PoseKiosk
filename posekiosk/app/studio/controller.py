"""``StudioController``: the QML singleton ``Studio`` (docs/APP_CONTRACT.md section 7, docs/UI_DESIGN.md section 8).

The controller owns the :class:`~posekiosk.app.studio.document.StudioDocument` being edited and connects it to the screen:

* the **stage**: one interactive ``MannequinItem`` (``attachStage``). Its handle signals drive
  :mod:`posekiosk.app.studio.manipulate`; drag events are coalesced to one solve per GUI-loop turn, every solve is one
  undo step merged per gesture, and the pose goes back to the item with the display offset that keeps planted feet
  still on the screen;
* the **engine**, only through ``Kiosk.command`` and ``Kiosk.commandReplied`` / ``Kiosk.eventRaised``:
  ``preview_exercise`` (the compile report, ~300 ms after each edit; compiled here against the nominal camera when no
  engine can answer), ``capture_pose`` ("capture my pose"), ``engage`` + ``start_exercise {slot: 0, exercise}`` /
  ``stop_exercise`` ("try it"), ``reload_library`` after a save, ``pose_from_image`` ("import from a photo": a photo
  from the administrator's Pictures or Downloads folder, decoded with Qt to RGB at most 1920 pixels long, sent as the
  array ``image``; the result becomes a new key pose; the photo is never stored, :mod:`posekiosk.app.studio.photo`);
* the **library**: open, duplicate, save with version history, restore a kept older version (a restore is a new save,
  so the version it replaces is kept too); file work runs on short-lived worker threads whose results come back as a
  queued signal.

Everything here runs on the GUI thread except those workers, and nothing blocks it for more than a few milliseconds.
"""
from __future__ import annotations

import itertools
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Property, QByteArray, QObject, QTimer, Signal, Slot
from PySide6.QtGui import QVector3D

from ...core.skeleton_def import JOINT_INDEX, SEGMENT_GROUP, SEGMENT_INDEX, SEGMENT_NAMES
from ...core.types import Pose
from ...kinematics.anatomy import pose_from_spec
from ...posekit.compiler import GROUP_DEFAULTS
from ...posekit.schema import CATEGORIES, FACINGS, SIDES
from . import library, manipulate, photo, player, presets
from .document import (
    HOLD_RANGE,
    MOVE_RANGE,
    DocState,
    StudioDocument,
    cycle_seconds,
    total_seconds,
)
from .report import Report, build_report, local_preview

try:
    import shiboken6

    def _alive(obj: object) -> bool:
        return obj is not None and shiboken6.isValid(obj)
except ImportError:  # pragma: no cover
    def _alive(obj: object) -> bool:
        return obj is not None

_log = logging.getLogger(__name__)

REPORT_DELAY_MS = 300
CAPTURE_SECONDS = 1.0
#: How long the engine may take to find the pose in a photo before the studio gives up waiting.
PHOTO_TIMEOUT_S = 25.0
ADMIN_TOUCH_S = 5.0  #: how often the studio tells the admin area it is still in use while nobody touches the mouse
DEPTH_STEP = 0.03  #: unit stature per nudge of the depth control (about 5 cm)
PLAY_TICK_MS = 16
TRY_TICK_MS = 200
RECOVERY_DIR = ".recovery"  #: under the user library: copies of unsaved work kept when the admin area closed itself
RECOVERY_KEEP = 5


def _prop(type_: Any, getter: Any, notify: Signal) -> Property:
    return Property(type_, getter, notify=notify)


class StudioController(QObject):
    """The Pose Studio's state and actions for QML (see the module docstring)."""

    documentChanged = Signal()  # presence, meta, dirty, undo/redo, sides, repetitions, scoring values
    beatsChanged = Signal()  # the strip: beats, timing, labels
    posesChanged = Signal()  # per-beat pose revisions (thumbnails)
    selectionChanged = Signal()
    poseChanged = Signal()  # the selected pose itself: angle rows, pins
    reportChanged = Signal()
    optionsChanged = Signal()
    captureChanged = Signal()
    tryChanged = Signal()
    playChanged = Signal()
    libraryChanged = Signal()
    limitChanged = Signal()
    draggingChanged = Signal()
    saveChanged = Signal()
    homeChanged = Signal()
    versionsChanged = Signal()
    photoChanged = Signal()
    toast = Signal(str, str)  #: (catalogue key or text, kind: info | success | warning)
    focus = Signal(str)  #: "show me": pulse this handle
    _workDone = Signal(str, object)  # internal: (job, (ok, payload)) from a worker thread

    def __init__(self, ctx: Any = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx
        self._kiosk = getattr(ctx, "kiosk", None)
        self._i18n = getattr(ctx, "i18n", None)
        self._audio = getattr(ctx, "audio", None)
        self._doc: StudioDocument | None = None
        self._home = False
        self._admin_touch_t = 0.0
        self._stage: Any = None
        self._offset = np.zeros(3, dtype=np.float64)
        self._drag: manipulate.Drag | None = None
        self._drag_serial = itertools.count(1)
        self._drag_tag = ""
        self._drag_changed = False
        self._pending_ray: tuple[np.ndarray, np.ndarray] | None = None
        self._pin_overrides: dict[str, bool] = {}
        self._symmetric = False
        self._limit: dict[str, Any] = {}
        self._seen_keys: dict[str, Any] = {}
        self._pose_revs: dict[str, int] = {}
        self._rev = itertools.count(1)
        # report
        self._report: Report | None = None
        self._report_state = "idle"
        self._report_req: tuple[int, DocState] | None = None
        self._report_stale = False
        self._report_local = False
        self._report_timer = QTimer(self)
        self._report_timer.setSingleShot(True)
        self._report_timer.setInterval(REPORT_DELAY_MS)
        self._report_timer.timeout.connect(self._request_report)
        # drag coalescing
        self._drag_timer = QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(0)
        self._drag_timer.timeout.connect(self._process_drag)
        # play preview
        self._playing = False
        self._schedule: list[player.Segment] = []
        self._play_t0 = 0.0
        self._play_info: dict[str, Any] = {"beat": -1, "progress": 0.0, "side": "none", "rep": 0, "t": 0.0}
        self._play_emit_t = 0.0
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(PLAY_TICK_MS)
        self._play_timer.timeout.connect(self._play_tick)
        # capture
        self._capture_state = "idle"
        self._capture_msg = ""
        self._capture_req = -1
        self._capture_timer = QTimer(self)
        self._capture_timer.setSingleShot(True)
        self._capture_timer.timeout.connect(self._capture_timeout)
        # try it
        self._trying = False
        self._try_state = ""
        self._try_msg = ""
        self._try_req = -1
        self._try_exercise: dict[str, Any] | None = None
        self._try_info: dict[str, Any] = {}
        self._try_engage_t = 0.0
        self._try_result = -1.0
        self._try_timer = QTimer(self)
        self._try_timer.setInterval(TRY_TICK_MS)
        self._try_timer.timeout.connect(self._try_tick)
        # library and save
        self._library: list[dict[str, Any]] = []
        self._library_loading = False
        self._saving = False
        self._save_error = ""
        self._save_rev = -1
        # version history
        self._versions: list[dict[str, Any]] = []
        self._versions_for = ""
        self._versions_loading = False
        self._restoring = False
        self._history_count = 0  #: kept older versions of the open (saved) exercise: the header shows its button
        self._history_for = ""
        # import from a photo
        self._photo_state = ""  # "" | "listing" | "reading" | "done" | "error"
        self._photo_msg = ""
        self._photo_result: dict[str, Any] = {}
        self._photo_files: list[dict[str, Any]] = []
        self._photo_folder = ""
        self._photo_req = -1
        self._photo_mirror = False
        self._photo_url = ""  #: the photo being read (a file of the allowed folders; only shown, never copied)
        self._photo_pose: Pose | None = None  #: the pose found in the photo, until it is used or dropped
        self._photo_timer = QTimer(self)
        self._photo_timer.setSingleShot(True)
        self._photo_timer.timeout.connect(self._photo_timeout)
        self._workDone.connect(self._on_work_done)
        k = self._kiosk
        if k is not None:
            k.commandReplied.connect(self._on_reply)
            k.eventRaised.connect(self._on_event)
            k.modeChanged.connect(self._on_mode)

    # =========================================================================================== properties
    def _doc_value(self, fn: Any, default: Any) -> Any:
        return fn(self._doc) if self._doc is not None else default

    hasDocument = _prop(bool, lambda s: s._doc is not None, documentChanged)
    exerciseId = _prop(str, lambda s: s._doc_value(lambda d: d.state.meta.id, ""), documentChanged)
    nameKo = _prop(str, lambda s: s._doc_value(lambda d: str(d.state.meta.name.get("ko", "")), ""), documentChanged)
    nameEn = _prop(str, lambda s: s._doc_value(lambda d: str(d.state.meta.name.get("en", "")), ""), documentChanged)
    aboutKo = _prop(str, lambda s: s._doc_value(lambda d: str(d.state.meta.about.get("ko", "")), ""), documentChanged)
    aboutEn = _prop(str, lambda s: s._doc_value(lambda d: str(d.state.meta.about.get("en", "")), ""), documentChanged)
    category = _prop(str, lambda s: s._doc_value(lambda d: d.state.meta.category, "full"), documentChanged)
    difficulty = _prop(int, lambda s: s._doc_value(lambda d: int(d.state.meta.difficulty), 1), documentChanged)
    facing = _prop(str, lambda s: s._doc_value(lambda d: d.state.meta.facing, "auto"), documentChanged)
    dirty = _prop(bool, lambda s: s._doc_value(lambda d: d.dirty, False), documentChanged)
    canUndo = _prop(bool, lambda s: s._doc_value(lambda d: d.history.can_undo, False), documentChanged)
    canRedo = _prop(bool, lambda s: s._doc_value(lambda d: d.history.can_redo, False), documentChanged)
    undoLabel = _prop(str, lambda s: s._doc_value(lambda d: d.history.undo_label, ""), documentChanged)
    redoLabel = _prop(str, lambda s: s._doc_value(lambda d: d.history.redo_label, ""), documentChanged)
    isBuiltin = _prop(bool, lambda s: s._doc_value(lambda d: d.origin.builtin, False), documentChanged)
    isSaved = _prop(bool, lambda s: s._doc_value(lambda d: d.origin.saved, False), documentChanged)
    sides = _prop(str, lambda s: s._doc_value(lambda d: d.state.sides, "none"), documentChanged)
    repetitions = _prop(int, lambda s: s._doc_value(lambda d: int(d.state.repetitions), 1), documentChanged)
    cycleSeconds = _prop(float, lambda s: s._doc_value(lambda d: cycle_seconds(d.state), 0.0), documentChanged)
    totalSeconds = _prop(float, lambda s: s._doc_value(lambda d: total_seconds(d.state), 0.0), documentChanged)
    passScore = _prop(float, lambda s: s._doc_value(lambda d: float(d.state.scoring.pass_score), 0.7), documentChanged)
    safeOvershoot = _prop(float, lambda s: s._doc_value(lambda d: float(d.state.scoring.safe_overshoot), 0.15),
                          documentChanged)
    categories = Property("QStringList", lambda s: list(CATEGORIES), constant=True)
    facings = Property("QStringList", lambda s: [f for f in FACINGS if f != "back"], constant=True)
    sideModes = Property("QStringList", lambda s: list(SIDES), constant=True)
    presetIds = Property("QStringList", lambda s: list(presets.PRESET_IDS), constant=True)
    templateIds = Property("QStringList", lambda s: list(presets.TEMPLATE_IDS), constant=True)
    snapTargets = Property("QStringList", lambda s: list(manipulate.SNAP_TARGETS), constant=True)
    moveRange = Property("QVariantList", lambda s: list(MOVE_RANGE), constant=True)
    holdRange = Property("QVariantList", lambda s: list(HOLD_RANGE), constant=True)

    def _get_cues(self) -> list[dict[str, str]]:
        if self._doc is None:
            return []
        cues = self._doc.state.meta.cues
        order = ["start", "hold", "switch", "safety"] + sorted(k for k in cues if k not in ("start", "hold", "switch",
                                                                                            "safety"))
        return [{"id": cid, "ko": str(cues.get(cid, {}).get("ko", "")), "en": str(cues.get(cid, {}).get("en", ""))}
                for cid in order]

    cues = _prop("QVariantList", _get_cues, documentChanged)

    # ------------------------------------------------------------------ beats (the strip)
    def _get_beats(self) -> list[dict[str, Any]]:
        if self._doc is None:
            return []
        s = self._doc.state
        first = s.beats[0].key
        out = []
        for i, b in enumerate(s.beats):
            kp = s.key_pose(b.key)
            out.append({
                "index": i, "key": b.key, "labelKo": str(kp.label.get("ko", "")),
                "labelEn": str(kp.label.get("en", "")), "moveS": float(b.move_s), "holdS": float(b.hold_s),
                "first": i == 0, "returns": i > 0 and b.key == first,
                "number": [k for k, _ in s.keys].index(b.key) + 1,
            })
        return out

    beats = _prop("QVariantList", _get_beats, beatsChanged)
    beatCount = _prop(int, lambda s: len(s._doc.state.beats) if s._doc is not None else 0, beatsChanged)

    def _get_pose_revs(self) -> list[int]:
        if self._doc is None:
            return []
        return [int(self._pose_revs.get(b.key, 0)) for b in self._doc.state.beats]

    beatPoseRevs = _prop("QVariantList", _get_pose_revs, posesChanged)

    @Slot(int, result=QByteArray)
    def beatPose(self, index: int) -> QByteArray:  # noqa: N802 - QML API
        """Quaternions of beat ``index`` as bytes for ``MannequinItem.setQuaternions`` (thumbnails)."""
        if self._doc is None or not 0 <= index < len(self._doc.state.beats):
            return QByteArray()
        q = self._doc.state.key_pose(self._doc.state.beats[index].key).quat
        return QByteArray(np.ascontiguousarray(q, dtype="<f4").tobytes())

    @Slot(str, result=QByteArray)
    def goalPose(self, goal_key: str) -> QByteArray:  # noqa: N802 - QML API
        """The key pose a running try-it leg aims at (``RunnerState.goal``), as quaternions: the engine's compiled key
        (``"left"``, ``"left~m"`` for the mirrored side, ``"~rest"``) or the simulator's namespaced form
        (``"studio:<id>:left~m"``). Empty when it is not a pose of this document."""
        if self._doc is None or not goal_key:
            return QByteArray()
        key = str(goal_key).rsplit(":", 1)[-1]
        mirrored = key.endswith("~m")
        if mirrored:
            key = key[:-2]
        if key == "~rest":
            pose = Pose.rest()
        elif self._doc.state.has_key(key):
            pose = self._doc.state.key_pose(key).pose()
        else:
            return QByteArray()
        if mirrored:
            pose = manipulate.mirror_flip(pose)
        return QByteArray(np.ascontiguousarray(pose.quat, dtype="<f4").tobytes())

    @Slot(str, result=QByteArray)
    def presetPose(self, preset_id: str) -> QByteArray:  # noqa: N802 - QML API
        """Quaternions of a preset (the preset menu's thumbnails)."""
        if preset_id not in presets.PRESET_IDS:
            return QByteArray()
        q = presets.preset_pose(preset_id).quat
        return QByteArray(np.ascontiguousarray(q, dtype="<f4").tobytes())

    @Slot(result=QByteArray)
    def mirroredPose(self) -> QByteArray:  # noqa: N802 - QML API
        """The selected pose mirrored (the right-side preview of a two-sided exercise)."""
        if self._doc is None:
            return QByteArray()
        q = manipulate.mirror_flip(self._doc.pose()).quat
        return QByteArray(np.ascontiguousarray(q, dtype="<f4").tobytes())

    # ------------------------------------------------------------------ selection
    selectedBeat = _prop(int, lambda s: s._doc.selected_beat if s._doc is not None else -1, selectionChanged)
    selectedKey = _prop(str, lambda s: s._doc.selected_key if s._doc is not None else "", selectionChanged)
    selectedHandle = _prop(str, lambda s: s._doc.selected_handle if s._doc is not None else "", selectionChanged)
    selectedLimb = _prop(str, lambda s: manipulate.HANDLE_LIMB.get(s._doc.selected_handle, "") if s._doc else "",
                         selectionChanged)

    def _get_angles(self) -> list[dict[str, Any]]:
        if self._doc is None or not self._doc.selected_handle:
            return []
        return manipulate.angle_rows(self._doc.pose(), self._doc.selected_handle)

    angles = _prop("QVariantList", _get_angles, poseChanged)

    def _get_segments(self) -> list[dict[str, Any]]:
        if self._doc is None or not self._doc.selected_handle:
            return []
        out = []
        for seg in manipulate.HANDLE_SEGMENTS.get(self._doc.selected_handle, ()):
            group = SEGMENT_GROUP[SEGMENT_INDEX[seg]]
            dead, tau, imp = GROUP_DEFAULTS[group]
            oi = self._doc.override("importance", seg)
            ot = self._doc.override("tolerance_deg", seg)
            out.append({"segment": seg, "group": group, "importance": imp if oi is None else oi,
                        "importanceAuto": oi is None, "tolerance": tau if ot is None else ot,
                        "toleranceAuto": ot is None, "defaultImportance": imp, "defaultTolerance": tau})
        return out

    segments = _prop("QVariantList", _get_segments, documentChanged)

    def _get_pins(self) -> list[str]:
        if self._doc is None:
            return []
        return sorted(manipulate.effective_pins(self._doc.pose(), self._pin_overrides))

    pins = _prop("QStringList", _get_pins, poseChanged)
    planted = _prop("QStringList", lambda s: sorted(manipulate.supporting_limbs(s._doc.pose())) if s._doc else [],
                    poseChanged)

    def _get_symmetric(self) -> bool:
        return self._symmetric

    def _set_symmetric(self, on: bool) -> None:
        if bool(on) != self._symmetric:
            self._symmetric = bool(on)
            self.optionsChanged.emit()

    symmetric = Property(bool, _get_symmetric, _set_symmetric, notify=optionsChanged)
    limit = _prop("QVariantMap", lambda s: dict(s._limit), limitChanged)
    dragging = _prop(bool, lambda s: s._drag is not None, draggingChanged)

    # ------------------------------------------------------------------ report
    def _get_report(self) -> dict[str, Any]:
        rep = self._report
        out: dict[str, Any] = {"state": self._report_state, "ok": bool(rep and rep.ok),
                               "error": rep.error if rep else "", "nominal": bool(rep and rep.nominal_camera)}
        if rep is None or not rep.ok:
            return out
        out.update({
            "facingDeg": rep.facing_deg, "rangeLo": rep.range_deg[0], "rangeHi": rep.range_deg[1],
            "bestDeg": rep.best_deg, "headingsDeg": list(rep.headings_deg), "omega": list(rep.omega),
            "difficulty": rep.difficulty, "cameraHeight": rep.camera_height_m, "cameraPitch": rep.camera_pitch_deg,
            "elements": [{"name": e.name, "kind": e.kind, "seen": e.seen, "salience": e.salience, "handle": e.handle,
                          "a": e.a, "b": e.b} for e in rep.elements],
            "warnings": [{"code": w.code, "variant": w.variant or w.code, "ko": w.ko, "en": w.en, "key": w.key,
                          "beat": w.beat, "handle": w.handle, "mirrored": w.mirrored,
                          "parts": [p.to_dict() for p in w.parts]} for w in rep.warnings],
        })
        return out

    report = _prop("QVariantMap", _get_report, reportChanged)

    def _get_relations(self) -> list[dict[str, Any]]:
        if self._doc is None:
            return []
        rows: dict[str, dict[str, Any]] = {}
        for label, a, b in (self._report.relations if self._report and self._report.ok else []):
            enabled, critical, editable = self._doc.relation_state(a, b, label)
            rows[label] = {"label": label, "a": a, "b": b, "enabled": enabled, "critical": critical,
                           "editable": editable}
        rels = self._doc.state.scoring.relations
        for r in rels if isinstance(rels, list) else []:
            if r.remove and not r.keys:
                label = r.label or f"{r.a}-{r.b}"
                rows.setdefault(label, {"label": label, "a": r.a, "b": r.b, "enabled": False,
                                        "critical": bool(r.critical), "editable": True})
        return list(rows.values())

    relations = _prop("QVariantList", _get_relations, reportChanged)

    # ------------------------------------------------------------------ modes
    captureState = _prop(str, lambda s: s._capture_state, captureChanged)
    captureMessage = _prop(str, lambda s: s._capture_msg, captureChanged)
    captureSeconds = Property(float, lambda s: CAPTURE_SECONDS, constant=True)
    trying = _prop(bool, lambda s: s._trying, tryChanged)
    tryState = _prop(str, lambda s: s._try_state, tryChanged)
    tryMessage = _prop(str, lambda s: s._try_msg, tryChanged)
    tryInfo = _prop("QVariantMap", lambda s: dict(s._try_info), tryChanged)
    playing = _prop(bool, lambda s: s._playing, playChanged)
    playBeat = _prop(int, lambda s: int(s._play_info["beat"]), playChanged)
    playProgress = _prop(float, lambda s: float(s._play_info["progress"]), playChanged)
    playSide = _prop(str, lambda s: str(s._play_info["side"]), playChanged)
    playRep = _prop(int, lambda s: int(s._play_info["rep"]), playChanged)
    playTime = _prop(float, lambda s: float(s._play_info["t"]), playChanged)
    library = _prop("QVariantList", lambda s: list(s._library), libraryChanged)
    libraryLoading = _prop(bool, lambda s: s._library_loading, libraryChanged)
    saving = _prop(bool, lambda s: s._saving, saveChanged)
    saveError = _prop(str, lambda s: s._save_error, saveChanged)
    #: Kept older versions of ``versionsFor`` (newest first, see ``library.list_versions``).
    versions = _prop("QVariantList", lambda s: list(s._versions), versionsChanged)
    versionsFor = _prop(str, lambda s: s._versions_for, versionsChanged)
    versionsLoading = _prop(bool, lambda s: s._versions_loading, versionsChanged)
    restoring = _prop(bool, lambda s: s._restoring, versionsChanged)
    #: How many older versions of the open exercise are kept (0: no earlier version to go back to).
    historyCount = _prop(int, lambda s: s._history_count, versionsChanged)
    #: Import from a photo: state ("" | "listing" | "reading" | "done" | "error"), message key, the result
    #: (``{quality, qualityKey, people, warnings: [{code, ko, en}], residual}``), the photos of the folder shown.
    photoState = _prop(str, lambda s: s._photo_state, photoChanged)
    photoMessage = _prop(str, lambda s: s._photo_msg, photoChanged)
    photoResult = _prop("QVariantMap", lambda s: dict(s._photo_result), photoChanged)
    photoFiles = _prop("QVariantList", lambda s: list(s._photo_files), photoChanged)
    photoFolder = _prop(str, lambda s: s._photo_folder, photoChanged)
    photoMirror = _prop(bool, lambda s: s._photo_mirror, photoChanged)

    def _get_photo_folders(self) -> list[dict[str, str]]:
        return [{"key": k, "path": str(p)} for k, p in photo.photo_roots().items()]

    photoFolders = _prop("QVariantList", _get_photo_folders, photoChanged)

    # =========================================================================================== documents
    def document(self) -> StudioDocument | None:
        """The document being edited (Python API for tests and tools)."""
        return self._doc

    def _set_document(self, doc: StudioDocument | None) -> None:
        self._end_modes()
        self._doc = doc
        self._offset = np.zeros(3)
        self._set_drag(None)
        self._limit = {}
        self._pin_overrides = {}
        self._seen_keys = {}
        self._report = None
        self._report_state = "idle"
        self._report_req = None
        self._report_stale = False
        self._save_error = ""
        self._sync_pose_revs()
        self._emit_all()
        self._push_stage()
        self._home = False
        self.homeChanged.emit()  # homeVisible also depends on whether there is a document
        if doc is not None:
            self._schedule_report(0)
        self._count_history()

    def _count_history(self) -> None:
        """Count the kept older versions of the open exercise in the background (``historyCount``)."""
        doc = self._doc
        ex_id = str(doc.state.meta.id) if doc is not None and doc.origin.saved else ""
        self._history_for = ex_id
        if not ex_id:
            if self._history_count:
                self._history_count = 0
                self.versionsChanged.emit()
            return
        self._run_async("history", lambda: (ex_id, library.count_versions(ex_id)))

    def _go_studio(self) -> None:
        k = self._kiosk
        if k is not None and getattr(k, "mode", "") != "studio":
            k.go("studio")

    @Slot(str)
    def newExercise(self, template: str = "hold") -> None:  # noqa: N802 - QML API
        """Start a new exercise from a template (``hold`` | ``sides`` | ``repeat``) and open the studio."""
        if template not in presets.TEMPLATE_IDS:
            template = "hold"
        self._set_document(StudioDocument.new(template))
        self._go_studio()

    @Slot(str, str)
    def newFromPreset(self, template: str, preset_id: str) -> None:  # noqa: N802 - QML API
        pose = presets.preset_pose(preset_id) if preset_id in presets.PRESET_IDS else None
        self._set_document(StudioDocument.new(template if template in presets.TEMPLATE_IDS else "hold", pose))
        self._go_studio()

    @Slot(str, result=bool)
    def openExercise(self, exercise_id: str) -> bool:  # noqa: N802 - QML API
        """Open exercise ``exercise_id`` of the library (user file first) and switch to the studio."""
        try:
            doc = library.open_document(str(exercise_id))
        except KeyError:
            self.toast.emit("studio.toast.not_found", "warning")
            return False
        except Exception as exc:  # noqa: BLE001 - a broken file is reported, not raised into QML
            _log.warning("cannot open exercise %s: %s", exercise_id, exc)
            self.toast.emit("studio.toast.open_failed", "warning")
            return False
        self._set_document(doc)
        if doc.notes:
            self.toast.emit("studio.toast.simplified", "info")
        self._go_studio()
        return True

    @Slot(str, result=bool)
    def open(self, exercise_id: str) -> bool:
        """Open ``exercise_id`` (:meth:`openExercise`); ``""`` shows the start sheet to begin a new exercise (the
        administrator area's "new" button, APP_CONTRACT 7)."""
        if not str(exercise_id or "").strip():
            self._set_home(True)
            self._go_studio()
            return True
        return self.openExercise(exercise_id)

    def _get_home(self) -> bool:
        return self._home or self._doc is None

    def _set_home(self, on: bool) -> None:
        on = bool(on)
        if on != self._home:
            self._home = on
            self.homeChanged.emit()

    homeVisible = Property(bool, _get_home, _set_home, notify=homeChanged)

    @Slot()
    def showHome(self) -> None:  # noqa: N802 - QML API
        """Show the start sheet (new exercise / open from the library)."""
        self._set_home(True)

    @Slot()
    def hideHome(self) -> None:  # noqa: N802 - QML API
        self._set_home(False)

    @Slot(str, result=bool)
    def duplicateExercise(self, exercise_id: str) -> bool:  # noqa: N802 - QML API
        try:
            doc = library.open_document(str(exercise_id))
        except Exception:  # noqa: BLE001
            self.toast.emit("studio.toast.open_failed", "warning")
            return False
        self._set_document(library.duplicate_document(doc, library.taken_ids_fast()))
        self._go_studio()
        return True

    @Slot()
    def duplicateCurrent(self) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            self._set_document(library.duplicate_document(self._doc, library.taken_ids_fast()))
            self.toast.emit("studio.toast.duplicated", "info")

    @Slot()
    def closeDocument(self) -> None:  # noqa: N802 - QML API
        self._set_document(None)

    @Slot()
    def refreshLibrary(self) -> None:  # noqa: N802 - QML API
        if self._library_loading:
            return
        self._library_loading = True
        self.libraryChanged.emit()
        self._run_async("library", lambda: [e.to_dict() for e in library.list_entries()])

    @Slot()
    def exit(self) -> None:
        """Leave the studio (back to the administrator area)."""
        self._end_modes()
        k = self._kiosk
        if k is not None:
            k.go("admin")

    @Slot(result=str)
    def saveRecovery(self) -> str:  # noqa: N802 - QML API
        """Keep a recovery copy of the open exercise's unsaved changes (the administrator area calls this when it
        closes itself after a long time without input): ``<user library>/.recovery/<id>-<time>.json``, a draft
        export (``StudioDocument.to_dict(draft=True)``, so names may still be missing); the newest
        ``RECOVERY_KEEP`` are kept. The document also stays open in memory. Returns the path, or "" when there was
        nothing to keep or it could not be written."""
        doc = self._doc
        if doc is None or not doc.dirty:
            return ""
        try:
            from ...core.paths import atomic_write_text
            from ...posekit import io as pio

            text = pio.dump_json(doc.to_dict(draft=True))
            directory = Path(pio.user_library_dir()) / RECOVERY_DIR
            directory.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%S")
            path = directory / f"{doc.state.meta.id or 'draft'}-{stamp}.json"
            atomic_write_text(path, text)
            for old in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[RECOVERY_KEEP:]:
                old.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 - a recovery copy must never break the caller
            _log.exception("the recovery copy of the open exercise could not be written")
            return ""
        _log.info("unsaved studio changes kept in %s", path)
        return str(path)

    # =========================================================================================== history
    @Slot()
    def undo(self) -> None:
        if self._doc is not None and self._drag is None and self._doc.undo():
            self._after_history()

    @Slot()
    def redo(self) -> None:
        if self._doc is not None and self._drag is None and self._doc.redo():
            self._after_history()

    def _after_history(self) -> None:
        self._stop_play()
        self._offset = np.zeros(3)
        self._limit = {}
        self._sync_pose_revs()
        self._emit_all()
        self._push_stage()
        self._schedule_report()

    # =========================================================================================== selection
    @Slot(int)
    def selectBeat(self, index: int) -> None:  # noqa: N802 - QML API
        if self._doc is None or self._drag is not None:
            return
        self._stop_play()
        if index != self._doc.selected_beat:
            self._doc.seal()
            self._doc.select_beat(index)
            self._offset = np.zeros(3)
            self.selectionChanged.emit()
            self.poseChanged.emit()
            self.documentChanged.emit()
            self._push_stage()

    @Slot(str)
    def selectHandle(self, handle: str) -> None:  # noqa: N802 - QML API
        if self._doc is None:
            return
        handle = handle if handle in manipulate.HANDLES else ""
        if handle != self._doc.selected_handle:
            self._doc.select_handle(handle)
            self.selectionChanged.emit()
            self.poseChanged.emit()
            self.documentChanged.emit()

    @Slot()
    def clearSelection(self) -> None:  # noqa: N802 - QML API
        self.selectHandle("")

    # =========================================================================================== the stage
    @Slot(QObject)
    def attachStage(self, item: QObject) -> None:  # noqa: N802 - QML API
        """The interactive mannequin of the studio screen (connects its handle signals)."""
        if item is self._stage:
            return
        self.detachStage(self._stage)
        self._stage = item
        if item is None:
            return
        item.handlePressed.connect(self._on_press)
        item.handleDragged.connect(self._on_drag)
        item.handleReleased.connect(self._on_release)
        item.backgroundClicked.connect(self._on_background)
        self._push_stage()

    @Slot(QObject)
    def detachStage(self, item: QObject | None) -> None:  # noqa: N802 - QML API
        if item is None or item is not self._stage:
            return
        try:
            item.handlePressed.disconnect(self._on_press)
            item.handleDragged.disconnect(self._on_drag)
            item.handleReleased.disconnect(self._on_release)
            item.backgroundClicked.disconnect(self._on_background)
        except (RuntimeError, TypeError):  # already gone with the item
            pass
        self._stage = None
        self._set_drag(None)

    def _live_stage(self) -> Any:
        return self._stage if _alive(self._stage) else None

    def _push_stage(self) -> None:
        st = self._live_stage()
        if st is None or self._playing:
            return
        if self._doc is None:
            st.set_pose(Pose.rest().quat, np.zeros(3))
            return
        st.set_pose(self._doc.pose().quat, self._offset)

    def _view_dir(self) -> np.ndarray:
        st = self._live_stage()
        if st is not None and hasattr(st, "view_forward"):
            return st.view_forward()
        return np.array([0.0, 0.0, -1.0])

    # ------------------------------------------------------------------ handle drags
    @Slot(str)
    def _on_press(self, handle: str) -> None:
        if self._doc is None or self._trying:
            return
        self._stop_play()
        self._doc.seal()
        if handle != self._doc.selected_handle:
            self._doc.select_handle(handle)
            self.selectionChanged.emit()
        self._begin_drag(handle)

    def _set_drag(self, drag: manipulate.Drag | None) -> None:
        was = self._drag is not None
        self._drag = drag
        if was != (drag is not None):
            self.draggingChanged.emit()

    def _begin_drag(self, handle: str) -> None:
        assert self._doc is not None
        self._drag_tag = f"drag:{next(self._drag_serial)}"
        self._drag_changed = False
        self._pending_ray = None
        self._set_drag(manipulate.begin_drag(self._doc.pose(), handle, self._view_dir(), self._offset,
                                             self._pin_overrides, self._symmetric))
        self.limitChanged.emit()

    @Slot(str, QVector3D, QVector3D)
    def _on_drag(self, handle: str, origin: Any, direction: Any) -> None:
        if self._drag is None or handle != self._drag.handle:
            return
        self._pending_ray = (np.array([origin.x(), origin.y(), origin.z()]),
                             np.array([direction.x(), direction.y(), direction.z()]))
        if not self._drag_timer.isActive():
            self._drag_timer.start()

    @Slot()
    def _process_drag(self) -> None:
        drag, ray = self._drag, self._pending_ray
        self._pending_ray = None
        if drag is None or ray is None or self._doc is None:
            return
        self._apply_drag(drag.ray_target(*ray))

    def _apply_drag(self, target: np.ndarray) -> None:
        drag = self._drag
        if drag is None or self._doc is None:
            return
        res = manipulate.drag_to(drag, target)
        if res.blocked == "no_pins" and not self._limit.get("blocked"):
            self.toast.emit("studio.toast.no_pins", "info")
        self._offset = res.offset
        # Thumbnails, the report and the document flags catch up when the gesture ends (_end_gesture); during the
        # drag only the stage and the angle rows follow (documentChanged once, for dirty / undo).
        changed = self._doc.set_pose(res.pose, "drag", merge=self._drag_tag)
        self._set_limit(res)
        if changed:
            self.poseChanged.emit()
            if not self._drag_changed:
                self._drag_changed = True
                self.documentChanged.emit()
        self._push_stage()

    def _set_limit(self, res: manipulate.DragResult) -> None:
        new: dict[str, Any] = {}
        st = self._live_stage()
        if res.limit is not None and st is not None:
            xy = st.project_points(np.stack((res.limit.achieved, res.limit.wanted)))
            dx, dy = float(xy[1, 0] - xy[0, 0]), float(xy[1, 1] - xy[0, 1])
            if math.hypot(dx, dy) > 1.0:
                new = {"handle": res.limit.handle, "angle": math.degrees(math.atan2(dy, dx)),
                       "x": float(xy[0, 0]), "y": float(xy[0, 1])}
        if res.blocked:
            new["blocked"] = res.blocked
        if new != self._limit:
            self._limit = new
            self.limitChanged.emit()

    @Slot(str)
    def _on_release(self, handle: str) -> None:
        if self._drag is None:
            return
        if self._pending_ray is not None:
            self._drag_timer.stop()
            self._process_drag()
        self._set_drag(None)
        self._end_gesture()

    def _end_gesture(self) -> None:
        if self._doc is None:
            return
        self._doc.seal()
        self._limit = {}
        self.limitChanged.emit()
        self._sync_pose_revs()
        self.documentChanged.emit()
        self._schedule_report()

    @Slot()
    def _on_background(self) -> None:
        self.clearSelection()

    # ------------------------------------------------------------------ depth control
    @Slot(result=bool)
    def depthBegin(self) -> bool:  # noqa: N802 - QML API
        """Start moving the selected handle toward / away from the viewer (the depth control)."""
        if self._doc is None or not self._doc.selected_handle or self._trying:
            return False
        self._stop_play()
        self._doc.seal()
        self._begin_drag(self._doc.selected_handle)
        return True

    @Slot(float)
    def depthDrag(self, amount: float) -> None:  # noqa: N802 - QML API
        """Total displacement since ``depthBegin`` in unit stature (+ toward the viewer)."""
        if self._drag is not None:
            self._apply_drag(self._drag.depth_target(float(amount)))

    @Slot()
    def depthEnd(self) -> None:  # noqa: N802 - QML API
        if self._drag is not None:
            self._set_drag(None)
            self._end_gesture()

    @Slot(int)
    def nudgeDepth(self, direction: int) -> None:  # noqa: N802 - QML API
        if self.depthBegin():
            self.depthDrag(DEPTH_STEP * (1 if direction > 0 else -1))
            self.depthEnd()

    # =========================================================================================== pose tools
    def _edit_pose(self, pose: Pose, label: str, merge: str | None = None) -> bool:
        if self._doc is None:
            return False
        self._stop_play()
        changed = self._doc.set_pose(pose, label, merge)
        self._offset = np.zeros(3)
        if changed:
            self._sync_pose_revs()
            self.poseChanged.emit()
            self.documentChanged.emit()
            self._push_stage()
            self._schedule_report()
        return changed

    @Slot(str)
    def togglePin(self, limb: str) -> None:  # noqa: N802 - QML API
        if self._doc is None or limb not in manipulate.LIMB_END:
            return
        on = limb in manipulate.effective_pins(self._doc.pose(), self._pin_overrides)
        self._pin_overrides[limb] = not on
        self.poseChanged.emit()

    @Slot()
    def togglePinSelected(self) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            limb = manipulate.HANDLE_LIMB.get(self._doc.selected_handle, "")
            if limb:
                self.togglePin(limb)

    @Slot(str)
    def mirrorCopy(self, source_side: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and source_side in ("l", "r"):
            self._edit_pose(manipulate.mirror_copy(self._doc.pose(), source_side), f"mirror_{source_side}")

    @Slot()
    def mirrorFlip(self) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            self._edit_pose(manipulate.mirror_flip(self._doc.pose()), "mirror_flip")

    @Slot(str)
    def snapHand(self, target: str) -> None:  # noqa: N802 - QML API
        if self._doc is None or target not in manipulate.SNAP_TARGETS:
            return
        handle = self._doc.selected_handle
        side = handle[0] if handle in ("l_wrist", "r_wrist", "l_elbow", "r_elbow") else ""
        if not side:
            self.toast.emit("studio.toast.pick_hand", "info")
            return
        before = self._doc.pose()
        pose, residual = manipulate.snap_hand(before, side, target)
        if self._symmetric and target in ("hip", "knee", "head", "instep"):
            pose = manipulate.symmetrize(before, pose)
        self._edit_pose(pose, f"snap_{target}")
        self._doc.select_handle(f"{side}_wrist")
        self.selectionChanged.emit()
        if residual > 0.02:
            self.toast.emit("studio.toast.snap_far", "info")

    @Slot()
    def resetSelected(self) -> None:  # noqa: N802 - QML API
        if self._doc is None:
            return
        joints = manipulate.RESET_JOINTS.get(self._doc.selected_handle)
        if not joints:
            self.resetPose()
            return
        before = self._doc.pose()
        pose = manipulate.reset_joints(before, joints)
        if self._symmetric:
            pose = manipulate.symmetrize(before, pose)
        self._edit_pose(pose, "reset_joint")

    @Slot()
    def resetPose(self) -> None:  # noqa: N802 - QML API
        self._edit_pose(Pose.rest(), "reset_pose")

    @Slot(str)
    def applyPreset(self, preset_id: str) -> None:  # noqa: N802 - QML API
        if preset_id in presets.PRESET_IDS:
            self._edit_pose(presets.preset_pose(preset_id), f"preset_{preset_id}")

    @Slot(str, str, float)
    def setAngle(self, joint: str, angle: str, value: float) -> None:  # noqa: N802 - QML API
        if self._doc is None or joint not in JOINT_INDEX:
            return
        try:
            before = self._doc.pose()
            pose = manipulate.set_joint_angle(before, joint, angle, value)
        except ValueError:
            return
        if self._symmetric:
            pose = manipulate.symmetrize(before, pose)
        self._edit_pose(pose, "angle", merge=f"angle:{joint}:{angle}")

    @Slot()
    def endGesture(self) -> None:  # noqa: N802 - QML API
        """A slider / stepper gesture ended: the next edit is a new undo step."""
        if self._doc is not None:
            self._doc.seal()
            self._sync_pose_revs()

    # =========================================================================================== beats
    def _after_structure(self) -> None:
        self._stop_play()
        self._offset = np.zeros(3)
        self._sync_pose_revs()
        self._emit_all()
        self._push_stage()
        self._schedule_report()

    @Slot()
    def addBeat(self) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            self._doc.add_beat()
            self._after_structure()

    @Slot(str)
    def addBeatFromPreset(self, preset_id: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and preset_id in presets.PRESET_IDS:
            self._doc.add_beat(pose=presets.preset_pose(preset_id))
            self._after_structure()

    @Slot()
    def addReturn(self) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            self._doc.add_return_beat()
            self._after_structure()

    @Slot(int)
    def duplicateBeat(self, index: int) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            self._doc.duplicate_beat(index)
            self._after_structure()

    @Slot(int)
    def deleteBeat(self, index: int) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.delete_beat(index):
            self._after_structure()

    @Slot(int, int)
    def moveBeat(self, index: int, delta: int) -> None:  # noqa: N802 - QML API
        if self._doc is not None:
            self._doc.move_beat(index, delta)
            self._after_structure()

    @Slot(int, float)
    def setMoveSeconds(self, index: int, seconds: float) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.set_move_seconds(index, seconds):
            self._after_timing()

    @Slot(int, float)
    def setHoldSeconds(self, index: int, seconds: float) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.set_hold_seconds(index, seconds):
            self._after_timing()

    @Slot(int)
    def setRepetitions(self, n: int) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.set_repetitions(n):
            self._after_timing()

    @Slot(str)
    def setSides(self, sides: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and sides in SIDES and self._doc.set_sides(sides):
            self._after_timing()

    @Slot(int, str, str)
    def setBeatLabel(self, index: int, lang: str, text: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and 0 <= index < len(self._doc.state.beats):
            if self._doc.set_key_label(self._doc.state.beats[index].key, lang, text):
                self.beatsChanged.emit()
                self.documentChanged.emit()

    def _after_timing(self) -> None:
        if self._playing:
            self._restart_play()
        self.beatsChanged.emit()
        self.documentChanged.emit()
        self._schedule_report()

    # =========================================================================================== scoring
    def _after_scoring(self) -> None:
        self.documentChanged.emit()
        self.reportChanged.emit()
        self._schedule_report()

    @Slot(str, float)
    def setImportance(self, segment: str, value: float) -> None:  # noqa: N802 - QML API
        """Importance override for ``segment`` (a negative value goes back to auto)."""
        if self._doc is not None and segment in SEGMENT_INDEX:
            if self._doc.set_override("importance", segment, None if value < 0 else value):
                self._after_scoring()

    @Slot(str, float)
    def setTolerance(self, segment: str, value: float) -> None:  # noqa: N802 - QML API
        """Tolerance override in degrees for ``segment`` (negative = auto)."""
        if self._doc is not None and segment in SEGMENT_INDEX:
            if self._doc.set_override("tolerance_deg", segment, None if value < 0 else value):
                self._after_scoring()

    def _relation_ends(self, label: str) -> tuple[str, str]:
        for row in self._get_relations():
            if row["label"] == label:
                return str(row["a"]), str(row["b"])
        return "", ""

    @Slot(str, bool)
    def setRelationEnabled(self, label: str, on: bool) -> None:  # noqa: N802 - QML API
        a, b = self._relation_ends(label)
        if self._doc is not None and a and b and self._doc.set_relation(a, b, enabled=bool(on), label=label):
            self._after_scoring()

    @Slot(str, bool)
    def setRelationCritical(self, label: str, on: bool) -> None:  # noqa: N802 - QML API
        a, b = self._relation_ends(label)
        if self._doc is not None and a and b and self._doc.set_relation(a, b, critical=bool(on), label=label):
            self._after_scoring()

    @Slot(float)
    def setPassScore(self, value: float) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.set_pass_score(value):
            self._after_scoring()

    @Slot(float)
    def setSafeOvershoot(self, value: float) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.set_safe_overshoot(value):
            self._after_scoring()

    # =========================================================================================== meta
    def _after_meta(self) -> None:
        self._save_error = ""
        self.saveChanged.emit()
        self.documentChanged.emit()
        self._schedule_report()

    @Slot(str, str)
    def setName(self, lang: str, text: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and lang in ("ko", "en") and self._doc.set_text("name", lang, text):
            self._after_meta()

    @Slot(str, str)
    def setAbout(self, lang: str, text: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and lang in ("ko", "en") and self._doc.set_text("about", lang, text):
            self._after_meta()

    @Slot(str)
    def setCategory(self, value: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and value in CATEGORIES and self._doc.set_meta(category=value):
            self._after_meta()

    @Slot(int)
    def setDifficulty(self, value: int) -> None:  # noqa: N802 - QML API
        if self._doc is not None and self._doc.set_meta(difficulty=int(value)):
            self._after_meta()

    @Slot(str)
    def setFacing(self, value: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and value in FACINGS and self._doc.set_meta(facing=value):
            self._after_meta()

    @Slot(str, str, str)
    def setCue(self, cue_id: str, lang: str, text: str) -> None:  # noqa: N802 - QML API
        if self._doc is not None and lang in ("ko", "en") and cue_id and self._doc.set_cue(cue_id, lang, text):
            self.documentChanged.emit()

    # =========================================================================================== report
    def _schedule_report(self, delay_ms: int = REPORT_DELAY_MS) -> None:
        if self._doc is None:
            return
        if self._report_state in ("ready", "error"):
            self._report_state = "stale"
            self.reportChanged.emit()
        self._report_timer.start(max(0, int(delay_ms)))

    @Slot()
    def _request_report(self) -> None:
        if self._doc is None:
            return
        if self._report_req is not None:  # one at a time: ask again when the current answer is in
            self._report_stale = True
            return
        state = self._doc.state
        try:
            exercise = self._doc.to_dict(draft=True)
        except Exception as exc:  # noqa: BLE001 - reported in the panel
            self._report = Report(ok=False, error=str(exc))
            self._report_state = "error"
            self.reportChanged.emit()
            return
        self._report_state = "pending" if self._report is None else "stale"
        self._report_stale = False
        rid = -1
        k = self._kiosk
        if k is not None and getattr(k, "engineConnected", False):
            rid = int(k.command("preview_exercise", {"exercise": exercise}))
        if rid >= 0:
            self._report_req = (rid, state)
            self._report_local = False
        else:
            self._report_req = (-2, state)
            self._report_local = True
            self._run_async("report", lambda: local_preview(exercise))
        self.reportChanged.emit()

    def _report_done(self, ok: bool, data: Any, state: DocState, nominal: bool) -> None:
        self._report_req = None
        if ok and isinstance(data, dict):
            rep = build_report(data, state, nominal_camera=nominal)
        else:
            rep = Report(ok=False, error=str(data.get("error") if isinstance(data, dict) else data))
        if not rep.ok and not nominal and self._doc is not None:
            # The engine could not compile (no camera frames yet, ...): compile here against the nominal camera.
            self._report_req = (-2, state)
            exercise = self._doc.to_dict(draft=True) if self._doc.state is state else None
            if exercise is not None:
                self._run_async("report", lambda: local_preview(exercise))
                return
            self._report_req = None
        self._report = rep
        self._report_state = "ready" if rep.ok else "error"
        if self._report_stale or (self._doc is not None and self._doc.state is not state):
            self._report_stale = False
            self._schedule_report()
        self.reportChanged.emit()

    @Slot(int)
    def showWarning(self, index: int) -> None:  # noqa: N802 - QML API
        """"Show me": select the beat and the joint a warning is about."""
        rep = self._report
        if rep is None or not rep.ok or not 0 <= index < len(rep.warnings):
            return
        w = rep.warnings[index]
        self._show(w.beat, w.handle)

    @Slot(str)
    def showElement(self, name: str) -> None:  # noqa: N802 - QML API
        rep = self._report
        if rep is None:
            return
        e = next((x for x in rep.elements if x.name == name), None)
        if e is not None:
            beat = self._doc.selected_beat if self._doc is not None else -1
            self._show(beat, e.handle)

    def _show(self, beat: int, handle: str) -> None:
        if self._doc is None:
            return
        if beat >= 0:
            self.selectBeat(beat)
        if handle:
            self.selectHandle(handle)
            self.focus.emit(handle)

    # =========================================================================================== play
    @Slot()
    def play(self) -> None:
        if self._doc is None or self._trying:
            return
        self._schedule = player.build_schedule(self._doc.state)
        if not self._schedule:
            return
        self._playing = True
        self._play_t0 = time.monotonic()
        self._play_timer.start()
        self._play_tick()
        self.playChanged.emit()

    @Slot()
    def stopPlay(self) -> None:  # noqa: N802 - QML API
        self._stop_play()

    @Slot()
    def togglePlay(self) -> None:  # noqa: N802 - QML API
        if self._playing:
            self._stop_play()
        else:
            self.play()

    def _restart_play(self) -> None:
        if self._doc is None:
            return
        t = time.monotonic() - self._play_t0
        self._schedule = player.build_schedule(self._doc.state)
        total = player.duration(self._schedule)
        self._play_t0 = time.monotonic() - (t % total if total > 0 else 0.0)

    def _stop_play(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._play_timer.stop()
        self._play_info = {"beat": -1, "progress": 0.0, "side": "none", "rep": 0, "t": 0.0}
        self.playChanged.emit()
        self._push_stage()

    @Slot()
    def _play_tick(self) -> None:
        if not self._playing:
            return
        t = time.monotonic() - self._play_t0
        s = player.sample(self._schedule, t)
        st = self._live_stage()
        if s is None or st is None:
            if st is None:
                self._stop_play()
            return
        st.set_pose(s.quat, np.zeros(3))
        self._keep_admin_alive()
        info = {"beat": s.beat, "progress": round(s.progress, 3), "side": s.side, "rep": s.rep,
                "t": round(t % max(player.duration(self._schedule), 1e-6), 2)}
        now = time.monotonic()
        if info["beat"] != self._play_info["beat"] or info["side"] != self._play_info["side"] \
                or now - self._play_emit_t > 0.1:
            self._play_info = info
            self._play_emit_t = now
            self.playChanged.emit()

    # =========================================================================================== capture
    @Slot()
    def startCapture(self) -> None:  # noqa: N802 - QML API
        """Begin "capture my pose": the screen counts down 3-2-1 and then calls :meth:`capture`."""
        if self._doc is None or self._trying or self._capture_state in ("countdown", "capturing"):
            return
        self._stop_play()
        self._keep_admin_alive()
        self._capture_state = "countdown"
        self._capture_msg = ""
        self.captureChanged.emit()

    @Slot()
    def capture(self) -> None:
        if self._doc is None or self._capture_state not in ("countdown", "idle", "error"):
            return
        k = self._kiosk
        args: dict[str, Any] = {"seconds": CAPTURE_SECONDS}
        if k is not None and getattr(k.player0, "present", False):
            args["slot"] = 0
        rid = int(k.command("capture_pose", args)) if k is not None else -1
        if rid < 0:
            self._capture_failed("studio.capture.no_engine")
            return
        self._capture_req = rid
        self._capture_state = "capturing"
        self._capture_timer.start(int((CAPTURE_SECONDS + 8.0) * 1000))
        self.captureChanged.emit()

    @Slot()
    def cancelCapture(self) -> None:  # noqa: N802 - QML API
        self._capture_timer.stop()
        self._capture_req = -1
        if self._capture_state != "idle":
            self._capture_state = "idle"
            self._capture_msg = ""
            self.captureChanged.emit()

    @Slot()
    def _capture_timeout(self) -> None:
        if self._capture_state == "capturing":
            self._capture_failed("studio.capture.timeout")

    def _capture_failed(self, message_key: str, detail: str = "") -> None:
        self._capture_timer.stop()
        self._capture_req = -1
        self._capture_state = "error"
        self._capture_msg = message_key
        self.captureChanged.emit()
        self.toast.emit(message_key, "warning")
        if detail:
            _log.info("capture failed: %s", detail)

    def _capture_done(self, ok: bool, data: Any) -> None:
        self._capture_timer.stop()
        self._capture_req = -1
        if not ok or not isinstance(data, dict) or not isinstance(data.get("pose"), dict):
            err = str(data.get("error", "")) if isinstance(data, dict) else ""
            key = "studio.capture.nobody" if "nobody" in err or "left" in err else "studio.capture.failed"
            self._capture_failed(key, err)
            return
        try:
            pose = pose_from_spec(data["pose"])
        except (ValueError, TypeError, KeyError) as exc:
            self._capture_failed("studio.capture.failed", str(exc))
            return
        self._capture_state = "idle"
        residual = float(data.get("residual", 0.0) or 0.0)
        # the engine's quality (landmark confidence times the fit) when it sends one, else the fit residual alone
        self._capture_msg = photo.quality_key(data.get("quality"), residual)
        self._edit_pose(pose, "capture")
        self.captureChanged.emit()
        self.toast.emit("studio.capture.done_" + self._capture_msg, "success")

    # =========================================================================================== try it
    @Slot()
    def tryIt(self) -> None:  # noqa: N802 - QML API
        """Run the exercise being edited on the live mirror (the admin performs it), with the visitor overlays."""
        if self._doc is None or self._trying:
            return
        self._stop_play()
        self.cancelCapture()
        try:
            self._try_exercise = self._doc.to_dict(draft=True)
        except Exception as exc:  # noqa: BLE001
            self.toast.emit("studio.try.invalid", "warning")
            _log.info("try-it refused: %s", exc)
            return
        self._trying = True
        self._try_state = "waiting"
        self._try_msg = ""
        self._try_info = {}
        self._try_req = -1
        self._try_result = -1.0
        self._try_engage_t = 0.0
        self._try_timer.start()
        self._try_attempt()
        self.tryChanged.emit()

    def _try_attempt(self) -> None:
        k = self._kiosk
        if k is None or not getattr(k, "engineConnected", False):
            self._set_try("waiting", "studio.try.no_engine")
            return
        if getattr(k.player0, "present", False):
            rid = int(k.command("start_exercise", {"slot": 0, "exercise": self._try_exercise}))
            if rid < 0:
                self._set_try("waiting", "studio.try.no_engine")
                return
            self._try_req = rid
            self._set_try("starting", "")
            return
        people = list(getattr(k, "people", []) or [])
        if not people:
            self._set_try("waiting", "studio.try.stand")
            return
        now = time.monotonic()
        if now - self._try_engage_t > 1.0:
            self._try_engage_t = now
            pick = sorted(people, key=lambda p: (not p.get("inZone", False), abs(float(p.get("x", 0.0)))))[0]
            k.command("engage", {"track_id": int(pick.get("trackId", -1))})
        self._set_try("waiting", "studio.try.joining")

    def _set_try(self, state: str, message: str) -> None:
        if (state, message) != (self._try_state, self._try_msg):
            self._try_state, self._try_msg = state, message
            self.tryChanged.emit()

    @Slot()
    def _try_tick(self) -> None:
        if not self._trying:
            self._try_timer.stop()
            return
        self._keep_admin_alive()
        if self._try_state == "waiting":
            self._try_attempt()
            return
        r = getattr(self._kiosk, "runner0", None)
        if r is None:
            return
        closeness = np.asarray(getattr(r, "closeness", np.zeros(0)), dtype=np.float32)
        active = np.asarray(getattr(r, "active_segments", np.zeros(0)), dtype=bool)
        elements = []
        if closeness.size == len(SEGMENT_NAMES) and active.size == closeness.size:
            for s in np.flatnonzero(active)[:8]:
                elements.append({"name": SEGMENT_NAMES[int(s)], "value": round(float(closeness[s]), 3)})
        info = {
            "active": bool(r.active), "score": float(r.score), "achievement": float(r.achievement),
            "compliance": float(r.compliance), "coverage": float(r.coverage),
            "headingDeg": round(math.degrees(float(r.heading)), 1), "leg": int(r.leg), "legCount": int(r.legCount),
            "kind": str(r.kind), "side": str(r.side), "reps": int(r.reps), "repsTotal": int(r.repsTotal),
            "canSee": bool(r.canSee), "facingOk": bool(r.facingOk), "holdS": float(r.holdS),
            "holdNeedS": float(r.holdNeedS), "elements": elements, "result": self._try_result,
            "goal": str(getattr(r, "goal", "") or ""),
        }
        if info != self._try_info:
            self._try_info = info
            self.tryChanged.emit()

    @Slot()
    def stopTry(self) -> None:  # noqa: N802 - QML API
        """Back to editing (stops the runner)."""
        if not self._trying:
            return
        self._trying = False
        self._try_timer.stop()
        self._try_req = -1
        self._try_state = ""
        self._try_msg = ""
        k = self._kiosk
        if k is not None and getattr(k, "engineConnected", False):
            k.command("stop_exercise", {"slot": 0})
        self.tryChanged.emit()
        self._push_stage()
        self._schedule_report()

    @Slot()
    def retryTry(self) -> None:  # noqa: N802 - QML API
        self.stopTry()
        self.tryIt()

    # =========================================================================================== save
    @Slot(result=bool)
    def save(self) -> bool:
        """Validate and save to the user library (version history kept), then ask the engine to reload."""
        doc = self._doc
        if doc is None or self._saving:
            return False
        m = doc.state.meta
        if not str(m.name.get("ko", "")).strip() or not str(m.name.get("en", "")).strip():
            self._save_error = "studio.save.need_names"
            self.saveChanged.emit()
            return False
        new_id = library.suggest_id(doc, library.taken_ids_fast())
        if new_id != m.id:
            doc.set_meta(id=new_id)
            self.documentChanged.emit()
        try:
            ex = doc.to_exercise()
        except Exception as exc:  # noqa: BLE001
            self._save_error = str(exc)
            self.saveChanged.emit()
            return False
        self._saving = True
        self._save_error = ""
        self._save_rev = doc.revision
        self.saveChanged.emit()
        self._run_async("save", lambda: library.save_exercise_file(ex))
        return True

    def _save_done(self, ok: bool, result: Any) -> None:
        self._saving = False
        doc = self._doc
        if ok and isinstance(result, library.SaveResult) and result.ok:
            if doc is not None:
                if doc.revision == self._save_rev:
                    doc.mark_saved(result.exercise_id, result.path)
                else:
                    doc.origin.saved = True
                    doc.origin.builtin = False
            k = self._kiosk
            if k is not None and getattr(k, "engineConnected", False):
                k.command("reload_library", {})
            self.toast.emit("studio.save.done", "success")
            self.documentChanged.emit()
            self._count_history()  # the save kept the version before it
            if self._library:
                self.refreshLibrary()
        else:
            if isinstance(result, library.SaveResult):
                lang = getattr(self._i18n, "language", "ko") if self._i18n is not None else "ko"
                issues = result.issues or []
                self._save_error = issues[0].message(lang) if issues else (result.error or "studio.save.failed")
            else:
                self._save_error = str(result) or "studio.save.failed"
            self.toast.emit("studio.save.failed", "warning")
        self.saveChanged.emit()

    # =========================================================================================== version history
    @Slot(str)
    def listVersions(self, exercise_id: str = "") -> None:  # noqa: N802 - QML API
        """Load the kept older versions of ``exercise_id`` (default: the open exercise) in the background."""
        ex_id = str(exercise_id or (self._doc.state.meta.id if self._doc is not None else ""))
        self._versions_for = ex_id
        self._versions = []
        self._versions_loading = bool(ex_id)
        self.versionsChanged.emit()
        if ex_id:
            self._run_async("versions", lambda: (ex_id, library.list_versions(ex_id)))

    @Slot(str, str)
    def restoreVersion(self, exercise_id: str, version: str) -> None:  # noqa: N802 - QML API
        """Make a kept older version current again (after the author confirmed it). It is saved as a new version - the
        one it replaces goes to the history - then the engine reloads the library and the studio opens it."""
        if self._restoring or not exercise_id or not version:
            return
        self._restoring = True
        self.versionsChanged.emit()
        self._run_async("restore", lambda: library.restore_version(str(exercise_id), str(version)))

    def _restore_done(self, ok: bool, result: Any) -> None:
        self._restoring = False
        if ok and isinstance(result, library.SaveResult) and result.ok:
            k = self._kiosk
            if k is not None and getattr(k, "engineConnected", False):
                k.command("reload_library", {})
            self._set_document(None)
            self.openExercise(result.exercise_id)
            self.toast.emit("studio.versions.restored", "success")
            self.listVersions(result.exercise_id)
            self.refreshLibrary()
        else:
            detail = result.error if isinstance(result, library.SaveResult) else str(result)
            _log.warning("restore failed: %s", detail)
            self.toast.emit("studio.versions.restore_failed", "warning")
        self.versionsChanged.emit()

    # =========================================================================================== import from a photo
    @Slot(str)
    def browsePhotos(self, folder: str = "") -> None:  # noqa: N802 - QML API
        """List the photos of one of the allowed folders (``photoFolders``: Pictures, Downloads) in the background."""
        roots = photo.photo_roots()
        key = folder if folder in roots else next(iter(roots), "")
        self._photo_folder = key
        self._photo_files = []
        if not key:
            self._photo_state, self._photo_msg = "error", "studio.photo.no_folders"
            self.photoChanged.emit()
            return
        self._photo_state, self._photo_msg = "listing", ""
        self.photoChanged.emit()
        root = roots[key]
        self._run_async("photos", lambda: (key, photo.list_photos(root)))

    @Slot(bool)
    def setPhotoMirror(self, on: bool) -> None:  # noqa: N802 - QML API
        """The photo is a mirrored selfie (left and right are swapped back when the pose is read)."""
        if bool(on) != self._photo_mirror:
            self._photo_mirror = bool(on)
            self.photoChanged.emit()

    @Slot(str)
    def importPhoto(self, path: str) -> None:  # noqa: N802 - QML API
        """Read the pose in a photo of the allowed folders and add it as a new key pose. The photo is decoded in the
        background, sent to the engine once (``pose_from_image``) and never stored."""
        if self._doc is None or self._photo_state == "reading":
            return
        text = str(path or "")
        if text.startswith("file:"):
            from PySide6.QtCore import QUrl

            text = QUrl(text).toLocalFile()
        if not photo.allowed(text):
            self._photo_failed("studio.photo.not_allowed", text)
            return
        self._stop_play()
        self._keep_admin_alive()
        self._photo_url = Path(text).resolve().as_uri()  # the sheet shows the photo beside the pose found in it
        self._photo_state, self._photo_msg, self._photo_result = "reading", "", {"url": self._photo_url}
        self.photoChanged.emit()
        self._run_async("photo_read", lambda: photo.read_image(text))

    @Slot()
    def cancelPhoto(self) -> None:  # noqa: N802 - QML API
        self._photo_timer.stop()
        self._photo_req = -1
        if self._photo_state == "reading":
            self._photo_state, self._photo_msg = "", ""
            self.photoChanged.emit()

    @Slot()
    def resetPhoto(self) -> None:  # noqa: N802 - QML API
        """Back to choosing a photo (the sheet opens afresh, "another photo"): the last result is cleared and a read
        still running is abandoned (its answer is ignored); the folder's list stays."""
        self._photo_timer.stop()
        self._photo_req = -1
        self._photo_pose = None
        if self._photo_state in ("reading", "done", "error") or self._photo_result or self._photo_msg:
            self._photo_state, self._photo_msg, self._photo_result = "", "", {}
            self.photoChanged.emit()

    def _photo_send(self, image: np.ndarray) -> None:
        if self._photo_state != "reading":  # cancelled while decoding
            return
        k = self._kiosk
        send = getattr(k, "command_arrays", None) if k is not None else None
        rid = -1
        if callable(send) and getattr(k, "engineConnected", True):
            rid = int(send("pose_from_image", {"mirror": bool(self._photo_mirror)}, {"image": image}))
        if rid < 0:
            self._photo_failed("studio.photo.no_engine")
            return
        self._photo_req = rid
        self._photo_timer.start(int(PHOTO_TIMEOUT_S * 1000))

    @Slot()
    def _photo_timeout(self) -> None:
        if self._photo_state == "reading":
            self._photo_failed("studio.photo.timeout")

    def _photo_failed(self, message_key: str, detail: str = "") -> None:
        # Told in the photo sheet itself (no toast: the sheet is the only place a photo is imported from).
        self._photo_timer.stop()
        self._photo_req = -1
        self._photo_state, self._photo_msg = "error", message_key
        self.photoChanged.emit()
        if detail:
            _log.info("photo import: %s (%s)", message_key, detail)

    def _photo_done(self, ok: bool, data: Any) -> None:
        self._photo_timer.stop()
        self._photo_req = -1
        data = data if isinstance(data, dict) else {}
        warnings = [w for w in (data.get("warnings") or []) if isinstance(w, dict)]
        people = data.get("people")
        people = len(people) if isinstance(people, list) else int(people) if isinstance(people, (int, float)) else -1
        result = {"quality": data.get("quality"), "qualityKey": photo.quality_key(data.get("quality"),
                                                                                  data.get("residual")),
                  "people": people, "residual": data.get("residual"), "url": self._photo_url,
                  "warnings": [{"code": str(w.get("code", "")), "ko": str(w.get("ko", "") or ""),
                                "en": str(w.get("en", "") or "")} for w in warnings]}
        if not ok:
            err = str(data.get("error", ""))
            self._photo_result = result
            self._photo_failed("studio.photo.failed", err)
            return
        spec = data.get("pose")
        if not isinstance(spec, dict):
            self._photo_result = result
            self._photo_failed("studio.photo.no_person" if people == 0 or any(w["code"] == "no_person" for w in
                                                                                result["warnings"])
                               else "studio.photo.failed")
            return
        try:
            pose = pose_from_spec(spec)
        except (ValueError, TypeError, KeyError) as exc:
            self._photo_failed("studio.photo.failed", str(exc))
            return
        if self._doc is None:
            return
        # A preview first: the sheet shows the pose found beside the photo; it becomes a key pose only when the author
        # says "use this pose" (usePhoto). Another photo, discard or closing the sheet add nothing.
        self._photo_pose = pose
        result["pose"] = dict(spec)
        self._photo_state, self._photo_msg, self._photo_result = "done", "studio.photo.done_" + result["qualityKey"], \
            result
        self.photoChanged.emit()

    @Slot(result=bool)
    def usePhoto(self) -> bool:  # noqa: N802 - QML API
        """Add the pose found in the photo (the preview) as a new key pose after the selected one: one undo step.
        Returns False when there is no preview to use."""
        pose = self._photo_pose
        if self._doc is None or pose is None or self._photo_state != "done":
            return False
        self._stop_play()
        self._doc.add_beat(pose=pose)
        self._after_structure()
        self._photo_pose = None
        self._photo_state, self._photo_msg, self._photo_result = "", "", {}
        self.photoChanged.emit()
        self.toast.emit("studio.photo.added", "success")
        return True

    @Slot()
    def discardPhoto(self) -> None:  # noqa: N802 - QML API
        """Drop the pose found in the photo (nothing is added); back to choosing a photo."""
        self.resetPhoto()

    # =========================================================================================== engine traffic
    @Slot(int, bool, "QVariant")
    def _on_reply(self, msg_id: int, ok: bool, data: Any) -> None:
        if hasattr(data, "toVariant"):
            data = data.toVariant()
        if self._report_req is not None and msg_id == self._report_req[0]:
            self._report_done(bool(ok), data, self._report_req[1], nominal=False)
        elif msg_id == self._capture_req and self._capture_req >= 0:
            self._capture_done(bool(ok), data)
        elif msg_id == self._photo_req and self._photo_req >= 0:
            self._photo_done(bool(ok), data)
        elif msg_id == self._try_req and self._try_req >= 0:
            self._try_req = -1
            if not self._trying:
                return
            if ok:
                self._set_try("running", "")
            else:
                err = str(data.get("error", "")) if isinstance(data, dict) else ""
                _log.info("try-it start refused: %s", err)
                self._set_try("waiting" if "player" in err else "error",
                              "studio.try.stand" if "player" in err else "studio.try.failed")

    @Slot(str, int, "QVariant")
    def _on_event(self, kind: str, slot: int, data: Any) -> None:
        if not self._trying or slot != 0:
            return
        if hasattr(data, "toVariant"):
            data = data.toVariant()
        if kind == "exercise_complete":
            summary = data.get("summary") if isinstance(data, dict) else None
            score = summary.get("score") if isinstance(summary, dict) else None
            self._try_result = float(score) if isinstance(score, (int, float)) else -1.0
            self._set_try("done", "")
        elif kind == "player_left":
            self._set_try("waiting", "studio.try.stand")

    @Slot()
    def _on_mode(self) -> None:
        mode = getattr(self._kiosk, "mode", "")
        if mode != "studio":
            self._end_modes()
        elif self._doc is not None:
            self._push_stage()
            self._schedule_report(0)

    def _end_modes(self) -> None:
        self._stop_play()
        if self._trying:
            self.stopTry()
        self.cancelCapture()
        self.cancelPhoto()
        if self._drag is not None:
            self._set_drag(None)
            self._end_gesture()

    # =========================================================================================== plumbing
    def _keep_admin_alive(self) -> None:
        """The administrator area closes itself after a while without mouse or keyboard input; an author performing
        in front of the camera (try it, capture) or watching the preview is not idle. Tell the area (APP_CONTRACT 7.1:
        looked up lazily on the context), at most every few seconds."""
        now = time.monotonic()
        if now - self._admin_touch_t < ADMIN_TOUCH_S:
            return
        self._admin_touch_t = now
        touch = getattr(getattr(self._ctx, "admin", None), "touch", None)
        if callable(touch):
            try:
                touch()
            except Exception:  # noqa: BLE001 - never let the admin area break the studio
                _log.debug("admin keep-alive failed", exc_info=True)

    def _run_async(self, job: str, fn: Any) -> None:
        def work() -> None:
            try:
                result: tuple[bool, Any] = (True, fn())
            except Exception as exc:  # noqa: BLE001 - delivered to the GUI thread and reported there
                _log.debug("studio job %s failed", job, exc_info=True)
                result = (False, exc)
            try:
                self._workDone.emit(job, result)
            except RuntimeError:  # the controller is gone (application shutting down)
                pass

        threading.Thread(target=work, name=f"studio-{job}", daemon=True).start()

    @Slot(str, object)
    def _on_work_done(self, job: str, result: Any) -> None:
        ok, payload = result
        if job == "report":
            req = self._report_req
            state = req[1] if req is not None else (self._doc.state if self._doc else None)
            if state is None:
                return
            if ok:
                self._report_done(True, payload, state, nominal=True)
            else:
                self._report_req = None
                self._report = Report(ok=False, error=str(payload))
                self._report_state = "error"
                self.reportChanged.emit()
        elif job == "library":
            self._library_loading = False
            if ok:
                self._library = list(payload)
            self.libraryChanged.emit()
        elif job == "save":
            self._save_done(ok, payload)
        elif job == "versions":
            ex_id, rows = payload if ok else (self._versions_for, [])
            if ex_id == self._versions_for:
                self._versions = list(rows)
                self._versions_loading = False
                self.versionsChanged.emit()
        elif job == "restore":
            self._restore_done(ok, payload)
        elif job == "history":
            ex_id, count = payload if ok else (self._history_for, 0)
            if ex_id == self._history_for and int(count) != self._history_count:
                self._history_count = int(count)
                self.versionsChanged.emit()
        elif job == "photos":
            key, rows = payload if ok else (self._photo_folder, [])
            if key == self._photo_folder:
                self._photo_files = list(rows)
                if self._photo_state == "listing":
                    self._photo_state = ""
                self.photoChanged.emit()
        elif job == "photo_read":
            if ok and isinstance(payload, np.ndarray):
                self._photo_send(payload)
            elif self._photo_state == "reading":
                self._photo_failed("studio.photo.unreadable", str(payload))

    def _sync_pose_revs(self) -> None:
        """Bump the revision of every key pose whose content object changed (thumbnails redraw only those)."""
        if self._doc is None:
            self._pose_revs.clear()
            self._seen_keys.clear()
            self.posesChanged.emit()
            return
        changed = False
        current = dict(self._doc.state.keys)
        for key, kp in current.items():
            if self._seen_keys.get(key) is not kp:
                self._seen_keys[key] = kp
                self._pose_revs[key] = next(self._rev)
                changed = True
        for key in [k for k in self._seen_keys if k not in current]:
            del self._seen_keys[key]
            self._pose_revs.pop(key, None)
            changed = True
        if changed:
            self.posesChanged.emit()

    def _emit_all(self) -> None:
        self.documentChanged.emit()
        self.beatsChanged.emit()
        self.posesChanged.emit()
        self.selectionChanged.emit()
        self.poseChanged.emit()
        self.reportChanged.emit()
        self.limitChanged.emit()
        self.saveChanged.emit()

    def shutdown(self) -> None:
        """Stop timers (application shutdown)."""
        for t in (self._report_timer, self._drag_timer, self._play_timer, self._capture_timer, self._try_timer,
                  self._photo_timer):
            t.stop()


__all__ = ["StudioController", "REPORT_DELAY_MS", "CAPTURE_SECONDS", "DEPTH_STEP", "PHOTO_TIMEOUT_S"]
