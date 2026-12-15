"""The ``Studio`` controller without QML: a fake Kiosk (records commands, replies like the engine) and a real, windowless
``MannequinItem`` as the stage. Drags go through the item's handle signals exactly as the pointer would send them."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

from tests.app import qt_app, spin
from tests.app.studio import drain_workers

pytest.importorskip("PySide6")

from PySide6.QtCore import Property, QObject, Signal  # noqa: E402
from PySide6.QtGui import QVector3D  # noqa: E402

from posekiosk.app.studio import library, presets  # noqa: E402
from posekiosk.app.studio.report import local_preview  # noqa: E402
from posekiosk.core.skeleton_def import JOINT_INDEX  # noqa: E402
from posekiosk.kinematics import ik  # noqa: E402


class _Player(QObject):
    present = True


class _Runner(QObject):
    def __init__(self) -> None:
        super().__init__()
        self.active, self.score, self.achievement, self.compliance, self.coverage = True, 0.5, 0.6, 1.0, 0.9
        self.heading, self.leg, self.legCount, self.kind, self.side = 0.0, 1, 4, "hold", "left"
        self.reps, self.repsTotal, self.canSee, self.facingOk, self.holdS, self.holdNeedS = 0, 2, True, True, 1.0, 3.0
        self.goal = "studio:x:pose~m"  # the simulator's namespaced key of the mirrored (right) side
        self.closeness = np.zeros(20, dtype=np.float32)
        self.active_segments = np.zeros(20, dtype=bool)


class FakeKiosk(QObject):
    commandReplied = Signal(int, bool, "QVariant")
    eventRaised = Signal(str, int, "QVariant")
    modeChanged = Signal()

    def __init__(self, connected: bool = True) -> None:
        super().__init__()
        self._mode = "studio"
        self.engineConnected = connected
        self.player0 = _Player()
        self.runner0 = _Runner()
        self.people: list[dict[str, Any]] = []
        self.sent: list[tuple[int, str, dict[str, Any]]] = []
        self._next = 1

    def _get_mode(self) -> str:
        return self._mode

    mode = Property(str, _get_mode, notify=modeChanged)

    def go(self, mode: str) -> None:
        self._mode = mode
        self.modeChanged.emit()

    def command(self, name: str, args: dict[str, Any]) -> int:
        i = self._next
        self._next += 1
        self.sent.append((i, name, dict(args)))
        return i

    def last(self, name: str) -> tuple[int, dict[str, Any]]:
        for i, n, a in reversed(self.sent):
            if n == name:
                return i, a
        raise AssertionError(f"no {name!r} command was sent; sent: {[n for _, n, _ in self.sent]}")


class Ctx:
    def __init__(self, kiosk: FakeKiosk) -> None:
        self.kiosk, self.i18n, self.audio, self.app = kiosk, None, None, None


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    qt_app()
    from posekiosk.app.items.mannequin import MannequinItem
    from posekiosk.app.studio.controller import StudioController
    from posekiosk.posekit import io as pio

    monkeypatch.setattr(pio, "user_library_dir", lambda: tmp_path)
    kiosk = FakeKiosk()
    ctrl = StudioController(Ctx(kiosk))
    stage = MannequinItem()
    stage.setWidth(1200)
    stage.setHeight(1800)
    stage.setProperty("mirrored", True)
    stage.setProperty("interactive", True)
    ctrl.attachStage(stage)
    yield ctrl, kiosk, stage
    ctrl.shutdown()
    ctrl.detachStage(stage)
    drain_workers()  # the controller is released here, on the GUI thread (not by a finishing job's thread)


def _answer_preview(ctrl, kiosk) -> None:
    """Answer the latest preview_exercise like the engine would (compiled here)."""
    rid, args = kiosk.last("preview_exercise")
    kiosk.commandReplied.emit(rid, True, local_preview(args["exercise"]))


def _drag(stage, handle: str, delta: tuple[float, float]) -> None:
    """Press a handle where the stage draws it, move the pointer by ``delta`` item units, release."""
    from PySide6.QtCore import QPointF

    p = stage.handlePositions[handle]
    stage.handlePressed.emit(handle)
    for k in np.linspace(0.0, 1.0, 6):
        o, d = stage.pointer_ray(QPointF(p.x() + k * delta[0], p.y() + k * delta[1]))
        stage.handleDragged.emit(handle, o, d)
        spin(0.02)
    stage.handleReleased.emit(handle)
    spin(0.02)


def test_open_select_and_report_round_trip(studio):
    ctrl, kiosk, _stage = studio
    assert ctrl.openExercise("standing_side_bend") and ctrl.hasDocument and not ctrl.homeVisible
    assert kiosk.mode == "studio" and ctrl.selectedBeat == 1  # the first pose that is not neutral standing
    spin(0.45, lambda: any(n == "preview_exercise" for _, n, _ in kiosk.sent))  # ~300 ms after opening
    _answer_preview(ctrl, kiosk)
    rep = ctrl.report
    assert rep["state"] == "ready" and rep["ok"] and not rep["nominal"]
    assert rep["elements"] and abs(rep["facingDeg"]) < 30
    assert all("variant" in w and "parts" in w for w in rep["warnings"])


def test_drag_a_hand_is_one_undo_step_and_only_moves_that_arm(studio):
    ctrl, kiosk, stage = studio
    ctrl.newFromPreset("hold", "t_pose")
    before = ctrl.document().pose().quat.copy()
    wrist0 = ik.body_frames(ctrl.document().pose()).pos[JOINT_INDEX["r_wrist"]]
    ctrl.selectHandle("r_wrist")
    _drag(stage, "r_wrist", (0.0, -240.0))  # the right hand up
    after = ctrl.document().pose().quat
    changed = {j for j in range(after.shape[0]) if not np.allclose(after[j], before[j], atol=1e-6)}
    assert changed and changed <= {JOINT_INDEX["r_shoulder"], JOINT_INDEX["r_elbow"]}
    wrist1 = ik.body_frames(ctrl.document().pose()).pos[JOINT_INDEX["r_wrist"]]
    assert wrist1[1] > wrist0[1] + 0.05
    assert ctrl.dirty and ctrl.canUndo and not ctrl.dragging
    assert len(ctrl.document().history) == 1  # the whole gesture is one step
    ctrl.undo()
    assert np.allclose(ctrl.document().pose().quat, before) and not ctrl.dirty


def test_pelvis_drag_keeps_the_feet_on_screen(studio):
    ctrl, _kiosk, stage = studio
    ctrl.newFromPreset("hold", "rest")
    feet = {a: stage.handlePositions[a] for a in ("l_ankle", "r_ankle")}
    _drag(stage, "pelvis", (0.0, 160.0))  # squat
    for a, p in feet.items():
        q = stage.handlePositions[a]
        assert abs(q.x() - p.x()) < 3 and abs(q.y() - p.y()) < 3, a
    assert stage.handlePositions["pelvis"].y() > feet["l_ankle"].y() - 1e9  # the figure is drawn


def test_pins_symmetric_mirror_snap_and_reset(studio):
    ctrl, _kiosk, _stage = studio
    ctrl.newFromPreset("hold", "rest")
    assert set(ctrl.pins) == {"l_leg", "r_leg"} and set(ctrl.planted) == {"l_leg", "r_leg"}
    ctrl.togglePin("l_arm")
    assert "l_arm" in ctrl.pins
    ctrl.togglePin("l_leg")
    assert "l_leg" not in ctrl.pins
    ctrl.selectHandle("l_wrist")
    ctrl.snapHand("hip")
    pose = ctrl.document().pose()
    assert ctrl.selectedHandle == "l_wrist"
    ctrl.mirrorCopy("l")
    fr = ik.body_frames(ctrl.document().pose())
    lw, rw = fr.pos[JOINT_INDEX["l_wrist"]], fr.pos[JOINT_INDEX["r_wrist"]]
    assert np.allclose(lw * np.array([-1, 1, 1]), rw, atol=1e-3)
    ctrl.resetSelected()  # the left arm back to neutral
    assert np.allclose(ctrl.document().pose().quat[JOINT_INDEX["l_shoulder"]], (1, 0, 0, 0), atol=1e-6)
    ctrl.undo()
    ctrl.undo()
    assert np.allclose(ctrl.document().pose().quat, pose.quat, atol=1e-6)
    ctrl.symmetric = True
    ctrl.setAngle("l_shoulder", "abduction", 90.0)
    q = ctrl.document().pose().quat
    assert not np.allclose(q[JOINT_INDEX["r_shoulder"]], (1, 0, 0, 0))  # mirrored to the right arm


def test_timeline_edits_and_play_preview(studio):
    ctrl, _kiosk, stage = studio
    ctrl.newFromPreset("repeat", "arms_up")
    ctrl.setMoveSeconds(1, 3.0)
    ctrl.setHoldSeconds(1, 2.0)
    ctrl.setRepetitions(3)
    ctrl.setSides("alternate")
    beats = ctrl.beats
    assert beats[1]["moveS"] == 3.0 and beats[1]["holdS"] == 2.0 and ctrl.repetitions == 3 and ctrl.sides == "alternate"
    ctrl.addBeat()
    assert ctrl.beatCount == 4 and ctrl.selectedBeat == 2
    ctrl.moveBeat(2, -1)
    assert ctrl.selectedBeat == 1
    ctrl.deleteBeat(1)
    assert ctrl.beatCount == 3
    ctrl.play()
    assert ctrl.playing
    seen = set()
    end = time.monotonic() + 1.2
    while time.monotonic() < end:
        spin(0.05)
        seen.add(ctrl.playBeat)
    ctrl.stopPlay()
    assert not ctrl.playing and len(seen) >= 1
    assert np.allclose(stage.quaternions(), ctrl.document().pose().quat, atol=1e-6)  # the stage shows the pose again


def test_capture_applies_the_engine_spec(studio):
    ctrl, kiosk, _stage = studio
    ctrl.newExercise("hold")
    ctrl.startCapture()
    assert ctrl.captureState == "countdown"
    ctrl.capture()  # the screen calls this after its 3-2-1
    rid, args = kiosk.last("capture_pose")
    assert args["seconds"] == 1.0 and ctrl.captureState == "capturing"
    spec = {"l_shoulder": {"abduction": 100.0}, "r_elbow": {"flexion": 60.0}}
    kiosk.commandReplied.emit(rid, True, {"pose": spec, "residual": 0.02, "frames": 30})
    assert ctrl.captureState == "idle" and ctrl.captureMessage == "good"
    q = ctrl.document().pose().quat
    assert not np.allclose(q[JOINT_INDEX["l_shoulder"]], (1, 0, 0, 0)) and ctrl.canUndo
    # A failed capture leaves the pose alone.
    ctrl.startCapture()
    ctrl.capture()
    rid, _ = kiosk.last("capture_pose")
    kiosk.commandReplied.emit(rid, False, {"error": "nobody in view"})
    assert ctrl.captureState == "error" and ctrl.captureMessage == "studio.capture.nobody"
    assert np.allclose(ctrl.document().pose().quat, q)


def test_try_it_sends_the_draft_and_reports_progress(studio):
    ctrl, kiosk, _stage = studio
    ctrl.newFromPreset("sides", "side_bend")
    ctrl.tryIt()
    rid, args = kiosk.last("start_exercise")
    assert args["slot"] == 0 and args["exercise"]["id"] and args["exercise"]["sides"] == "alternate"
    kiosk.commandReplied.emit(rid, True, {"exercise_id": args["exercise"]["id"]})
    assert ctrl.trying and ctrl.tryState == "running"
    spin(0.3)
    info = ctrl.tryInfo
    assert info["score"] == 0.5 and info["legCount"] == 4 and info["goal"].endswith("pose~m")
    mirrored = np.frombuffer(bytes(ctrl.goalPose(info["goal"])), dtype="<f4").reshape(24, 4)
    from posekiosk.kinematics.poseops import mirror_pose

    assert np.allclose(mirrored, mirror_pose(ctrl.document().state.key_pose("pose").pose()).quat, atol=1e-6)
    assert ctrl.goalPose("~rest").size() == 24 * 16 and ctrl.goalPose("nonsense").size() == 0
    kiosk.eventRaised.emit("exercise_complete", 0, {"summary": {"score": 0.82}})
    spin(0.25)
    assert ctrl.tryState == "done" and ctrl.tryInfo["result"] == pytest.approx(0.82)
    ctrl.stopTry()
    assert not ctrl.trying and kiosk.last("stop_exercise")[1] == {"slot": 0}


def test_save_writes_the_user_library_with_history(studio, tmp_path):
    ctrl, kiosk, _stage = studio
    ctrl.newFromPreset("hold", "arms_up")
    assert not ctrl.save() and ctrl.saveError == "studio.save.need_names"
    ctrl.setName("ko", "만세 버티기")
    ctrl.setName("en", "Arms up hold")
    ctrl.setCategory("shoulder")
    assert ctrl.save()
    spin(5.0, lambda: not ctrl.saving)
    assert ctrl.isSaved and not ctrl.dirty and ctrl.exerciseId == "arms_up_hold"
    assert (tmp_path / "arms_up_hold.exercise.json").is_file()
    assert kiosk.last("reload_library")
    ctrl.setHoldSeconds(1, 12)
    ctrl.save()
    spin(5.0, lambda: not ctrl.saving)
    assert len(library.pio.list_versions("arms_up_hold", tmp_path)) == 1  # the previous save is kept
    assert ctrl.openExercise("arms_up_hold") and ctrl.isSaved and ctrl.beats[1]["holdS"] == 12


def test_open_empty_shows_the_start_sheet_and_unknown_ids_are_reported(studio):
    ctrl, kiosk, _stage = studio
    kiosk.go("admin")
    assert ctrl.open("") and ctrl.homeVisible and kiosk.mode == "studio"
    toasts = []
    ctrl.toast.connect(lambda k, kind: toasts.append(k))
    assert not ctrl.openExercise("no_such_exercise") and toasts == ["studio.toast.not_found"]
    assert ctrl.duplicateExercise("standing_side_bend") and ctrl.exerciseId.startswith("standing_side_bend_copy")
    assert not ctrl.isSaved and not ctrl.isBuiltin


def test_stage_framing_fits_wide_and_tall_poses(studio):
    _ctrl, _kiosk, stage = studio
    stage.set_pose(presets.preset_pose("rest").quat)
    tall = stage.fitZoom(0.9, 0.0, 0.0, float("nan"), float("nan"))
    stage.set_pose(presets.preset_pose("t_pose").quat)
    wide = stage.fitZoom(0.9, 0.0, 0.0, float("nan"), float("nan"))
    assert wide < tall  # arms out need a smaller figure in a tall stage
    stage.setProperty("zoom", wide)
    xs = [p.x() for p in stage.handlePositions.values()]
    assert min(xs) > 0 and max(xs) < stage.width()  # every handle on the stage
    stage.set_pose(presets.preset_pose("rest").quat)
    assert stage.fitZoom(0.9, 400.0, 200.0, float("nan"), float("nan")) < tall  # room kept for captions and tools
    top_view = stage.fitZoom(0.9, 0.0, 0.0, 0.0, 80.0)
    assert top_view != pytest.approx(tall)  # framing follows the view it is asked for


def test_report_falls_back_to_a_local_compile_without_an_engine(studio):
    ctrl, kiosk, _stage = studio
    kiosk.engineConnected = False
    ctrl.newFromPreset("hold", "lunge")
    assert spin(8.0, lambda: ctrl.report.get("state") == "ready")
    rep = ctrl.report
    assert rep["ok"] and rep["nominal"] and abs(rep["facingDeg"]) >= 30
    assert not any(n == "preview_exercise" for _, n, _ in kiosk.sent)
