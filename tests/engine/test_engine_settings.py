"""Engine pieces that need neither models nor a camera: settings mapping, mode preferences, recordings, replay folders,
which stored calibration applies, runner parameters, the hold-time override and the exercise replies."""
from __future__ import annotations

import json
import math
import pathlib
import time
import types

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.config import Config
from posekiosk.core.types import BodyScale
from posekiosk.engine.pipeline import Engine, EngineConfig, camera_config_from_settings, leg_plan_rows
from posekiosk.engine.recorder import Recorder
from posekiosk.engine.sources import ReplaySource
from posekiosk.perception.capture import (
    CONTROLS_AFTER_FRAMES,
    FLAG_AUTO,
    FLAG_MANUAL,
    CameraConfig,
    CameraMode,
    CameraSource,
    ExposureHold,
    FrameStats,
    frame_stats,
    parse_mode_preference,
    prefer_modes,
)
from posekiosk.perception.imaging import Frame


# ----------------------------------------------------------------------------------------------- camera settings
def test_camera_config_from_settings_maps_every_capture_setting():
    s = Config()
    cam = camera_config_from_settings(s)
    assert cam.device is None and cam.rotation_deg == 0
    assert cam.controls["PowerlineFrequency"] == (2, False)  # 60 Hz, Korea
    s.update({"camera.device": "Logitech", "camera.rotation_deg": 90, "camera.power_line_hz": 50,
              "camera.preferred_modes": ["1280x720@60:NV12"]}, persist=False)
    cam = camera_config_from_settings(s)
    assert cam.device == "Logitech" and cam.rotation_deg == 90
    assert cam.controls["PowerlineFrequency"] == (1, False)
    assert cam.target_size == (1280, 720) and cam.target_fps == 60
    s.update({"camera.device": "1", "camera.power_line_hz": 0}, persist=False)
    cam = camera_config_from_settings(s)
    assert cam.device == 1 and "PowerlineFrequency" not in cam.controls


def test_saved_controls_map_onto_the_camera_configuration():
    """Every saved camera control reaches the CameraConfig the capture thread writes in each session."""
    s = Config()
    cam = camera_config_from_settings(s)
    assert cam.exposure_lock is False and cam.controls == {"PowerlineFrequency": (2, False)}
    s.update({"camera.exposure_lock": True, "camera.power_line_hz": 50}, persist=False)
    cam = camera_config_from_settings(s)
    assert cam.exposure_lock is True and cam.controls["PowerlineFrequency"] == (1, False)
    # a control written by hand (set_camera {controls}) stays when the settings are mapped again
    base = CameraConfig(controls={"BacklightCompensation": (15, False), "PowerlineFrequency": (1, False)})
    camera_config_from_settings(s, base)
    assert base.controls == {"BacklightCompensation": (15, False), "PowerlineFrequency": (1, False)}
    s.update({"camera.exposure_lock": False, "camera.power_line_hz": 60}, persist=False)
    camera_config_from_settings(s, base)
    assert base.exposure_lock is False and base.controls["PowerlineFrequency"] == (2, False)


class FakeCamera:
    """A UVC camera with automatic exposure and white balance whose picture follows its controls.

    ``reports_auto``: Get() returns what the automatic control uses (a well-behaved driver); otherwise the last manual
    value or the power-on default, like the development camera (research/notes/E4_capture.md 4.1). Long exposures
    repeat pictures at the nominal rate (E4 4.4).
    """

    def __init__(self, reports_auto: bool = True, wb_reports_auto: bool = True, has_controls=("Exposure",
                 "WhiteBalance", "PowerlineFrequency", "BacklightCompensation")) -> None:
        self.state = {"Exposure": [-5, FLAG_AUTO], "WhiteBalance": [6500, FLAG_AUTO], "PowerlineFrequency": [1, 0],
                      "BacklightCompensation": [10, FLAG_MANUAL]}
        self.auto_value = {"Exposure": -8, "WhiteBalance": 5000}  # what the automatic controls really use
        self.reports = {"Exposure": reports_auto, "WhiteBalance": wb_reports_auto}
        self.has = set(has_controls)
        self.writes: list[tuple[str, int, int]] = []

    def get(self, name: str) -> tuple[int, int]:
        if name not in self.has:
            raise KeyError(name)
        value, flags = self.state[name]
        if flags & FLAG_AUTO and self.reports.get(name, True) and name in self.auto_value:
            return self.auto_value[name], flags
        return value, flags

    def set(self, name: str, value: int, flags: int) -> None:
        if name not in self.has:
            raise KeyError(name)
        self.writes.append((name, int(value), int(flags)))
        self.state[name] = [int(value), int(flags)]

    def manual(self, name: str) -> bool:
        return bool(self.state[name][1] & FLAG_MANUAL)

    def stats(self) -> FrameStats:
        value, flags = self.state["Exposure"]
        luma, repeated = 47.0, False
        if flags & FLAG_MANUAL:
            luma = min(255.0, 47.0 * 2.0 ** (value - self.auto_value["Exposure"]))
            repeated = value >= -6  # longer than a frame period
        wb, wb_flags = self.state["WhiteBalance"]
        shift = 0.0 if not wb_flags & FLAG_MANUAL else (wb - self.auto_value["WhiteBalance"]) / 150.0
        return FrameStats(luma, 128.0 + shift, 128.0 - shift, repeated)


def _hold(cam: FakeCamera | None, want: bool, frames: int = 300, **kw) -> ExposureHold:
    hold = ExposureHold(want, **kw)
    for _ in range(frames):
        hold.step(cam, cam.stats() if cam is not None else FrameStats(47.0, 128.0, 128.0, False))
        if hold.done:
            break
    return hold


def test_exposure_lock_holds_what_a_well_behaved_camera_reports():
    cam = FakeCamera(reports_auto=True)
    hold = _hold(cam, True)
    assert hold.state == "held" and hold.locked and hold.reason == ""
    assert hold.values == {"Exposure": -8, "WhiteBalance": 5000}
    assert cam.manual("Exposure") and cam.manual("WhiteBalance") and cam.stats().luma == pytest.approx(47.0)
    assert hold.describe()["state"] == "held"


def test_exposure_lock_refuses_what_would_darken_or_slow_the_picture():
    """The development camera reports its power-on default while automatic: holding it brightens the picture four
    times and repeats every picture. The hold notices and goes back to automatic."""
    cam = FakeCamera(reports_auto=False)
    hold = _hold(cam, True)
    assert hold.state == "refused" and not hold.locked and "automatic" in hold.reason
    assert not cam.manual("Exposure") and not cam.manual("WhiteBalance")  # both back to automatic
    assert cam.stats().luma == pytest.approx(47.0)


def test_exposure_lock_keeps_exposure_but_not_a_white_balance_that_changes_the_colours():
    cam = FakeCamera(reports_auto=True, wb_reports_auto=False)  # white balance reports its 6500 K default
    hold = _hold(cam, True)
    assert hold.state == "held" and "white balance" in hold.reason
    assert cam.manual("Exposure") and not cam.manual("WhiteBalance")
    assert hold.values == {"Exposure": -8}


def test_exposure_lock_without_controls_or_set_by_hand():
    assert _hold(None, True).state == "unsupported"
    assert _hold(FakeCamera(has_controls=("PowerlineFrequency",)), True).state == "unsupported"
    cam = FakeCamera()
    hold = _hold(cam, True, skip={"Exposure"})
    assert hold.state == "manual" and cam.writes == []  # a hand-written exposure is left alone


def test_exposure_lock_off_sets_a_manual_camera_back_to_automatic():
    cam = FakeCamera()
    cam.state["Exposure"] = [-6, FLAG_MANUAL]  # e.g. left manual by another program
    hold = _hold(cam, False)
    assert hold.state == "off" and not cam.manual("Exposure")
    cam = FakeCamera()
    assert _hold(cam, False).state == "off" and cam.writes == []  # already automatic: nothing is written


def test_frame_stats_measure_brightness_colour_and_repeats():
    w, h = 96, 48
    data = np.concatenate((np.full(w * h, 100, np.uint8), np.tile(np.array([120, 140], np.uint8), w * h // 4)))
    stats, thumb = frame_stats(data, w, h)
    assert stats.luma == pytest.approx(100.0) and (stats.u, stats.v) == pytest.approx((120.0, 140.0))
    assert not stats.repeated
    again, _ = frame_stats(data, w, h, thumb)
    assert again.repeated


def _stats() -> FrameStats:
    return FrameStats(47.0, 128.0, 128.0, False)


def test_saved_controls_are_written_in_every_camera_session():
    """Controls only while frames flow (after CONTROLS_AFTER_FRAMES), the saved ones once per session - after the
    start, every reopen and every reconnect - and the queued ones as they come."""
    src = CameraSource(CameraConfig(controls={"PowerlineFrequency": (2, False)}, exposure_lock=False))
    cam = FakeCamera()
    src._new_session()
    for n in range(1, CONTROLS_AFTER_FRAMES):
        src._controls_step(cam, n, _stats())
    assert cam.writes == []  # the stream is not running long enough yet
    src._controls_step(cam, CONTROLS_AFTER_FRAMES, _stats())
    assert cam.writes == [("PowerlineFrequency", 2, 0x2)]
    assert src.describe()["controls"]["PowerlineFrequency"] == {"value": 2, "auto": False}
    src.set_control("BacklightCompensation", 15)  # set_camera {controls} while streaming
    src._controls_step(cam, CONTROLS_AFTER_FRAMES + 1, _stats())
    assert cam.writes[-1] == ("BacklightCompensation", 15, 0x2)
    for n in range(CONTROLS_AFTER_FRAMES + 2, 40):
        src._controls_step(cam, n, _stats())
    assert len(cam.writes) == 2  # nothing is written twice within a session
    cam.writes.clear()
    src._new_session()  # reconnect, or a reopen with another device or mode (the same CameraConfig)
    for n in range(1, CONTROLS_AFTER_FRAMES + 1):
        src._controls_step(cam, n, _stats())
    assert sorted(cam.writes) == [("BacklightCompensation", 15, 0x2), ("PowerlineFrequency", 2, 0x2)]


def test_the_exposure_lock_is_applied_in_every_session_and_when_it_changes():
    src = CameraSource(CameraConfig(controls={}, exposure_lock=True))
    cam = FakeCamera(reports_auto=True)
    src._new_session()
    for n in range(1, 200):
        src._controls_step(cam, n, cam.stats())
    assert src.describe()["exposure_locked"] and cam.manual("Exposure")
    src.set_exposure_lock(False)  # the administrator switched it off
    for n in range(200, 210):
        src._controls_step(cam, n, cam.stats())
    assert not src.describe()["exposure_locked"] and not cam.manual("Exposure")
    src.set_exposure_lock(True)
    src._new_session()  # the next session holds it again
    for n in range(1, 200):
        src._controls_step(cam, n, cam.stats())
    info = src.describe()
    assert info["exposure_locked"] and info["exposure_lock"]["state"] == "held" and cam.manual("Exposure")


def test_a_refused_lock_is_not_tried_in_every_session_but_when_asked_again():
    src = CameraSource(CameraConfig(controls={}, exposure_lock=True))
    src.status.device = "Dev camera"
    cam = FakeCamera(reports_auto=False)
    src._new_session()
    for n in range(1, 200):
        src._controls_step(cam, n, cam.stats())
    assert src.describe()["exposure_lock"]["state"] == "refused" and "Dev camera" in src.cfg.exposure_refused
    cam.writes.clear()
    src._new_session()  # a reconnect: the same camera is not put through another wrong second
    for n in range(1, 200):
        src._controls_step(cam, n, cam.stats())
    assert src.describe()["exposure_lock"]["state"] == "refused" and cam.writes == []
    cam.reports["Exposure"] = cam.reports["WhiteBalance"] = True  # e.g. a driver update
    src.set_exposure_lock(True)  # the administrator asks again
    for n in range(200, 400):
        src._controls_step(cam, n, cam.stats())
    assert src.describe()["exposure_lock"]["state"] == "held" and not src.cfg.exposure_refused


def test_engine_applies_changed_camera_settings_to_the_capture():
    s = Config()
    eng = Engine.__new__(Engine)
    eng.settings = s
    eng.tracker = None
    eng._camera_reinit = False
    eng.source = CameraSource(camera_config_from_settings(s))  # never started: no camera needed
    s.update({"camera.exposure_lock": True, "camera.power_line_hz": 50}, persist=False)
    eng._apply_settings(["camera.exposure_lock", "camera.power_line_hz"])
    assert eng.source.cfg.exposure_lock and eng.source._hold_reset
    assert eng.source._pending_controls == [("PowerlineFrequency", 1, False)]


def test_backlight_compensation_is_a_saved_control_of_every_session():
    """camera.backlight_compensation (the admin's toggle) is written in every camera session like the power-line
    frequency, so it survives a reopen, a reconnect and an engine restart; -1 leaves the driver's setting alone."""
    s = Config()
    assert "BacklightCompensation" not in camera_config_from_settings(s).controls  # default: the driver's own
    s.set("camera.backlight_compensation", 1, persist=False)
    assert camera_config_from_settings(s).controls["BacklightCompensation"] == (1, False)
    eng = Engine.__new__(Engine)
    eng.settings = s
    eng.tracker = None
    eng._camera_reinit = False
    eng.source = CameraSource(camera_config_from_settings(s))  # never started: no camera needed
    s.set("camera.backlight_compensation", 0, persist=False)
    eng._apply_settings(["camera.backlight_compensation"])  # the admin switched it off: written at once ...
    assert eng.source._pending_controls == [("BacklightCompensation", 0, False)]
    assert eng.source.cfg.controls["BacklightCompensation"] == (0, False)  # ... and in every later session
    s.set("camera.backlight_compensation", -1, persist=False)
    assert "BacklightCompensation" not in camera_config_from_settings(s).controls
    base = CameraConfig(controls={"BacklightCompensation": (15, False)})  # written with set_camera: left alone
    assert camera_config_from_settings(s, base).controls["BacklightCompensation"] == (15, False)


def test_mode_preferences():
    assert parse_mode_preference("1920x1080@30:MJPG") == (1920, 1080, 30.0, "MJPG")
    assert parse_mode_preference("1280x720") == (1280, 720, None, None)
    assert parse_mode_preference("full hd") is None
    modes = [CameraMode(0, 0, "MJPG", 1920, 1080, 30.0), CameraMode(0, 1, "NV12", 1920, 1080, 30.0, synthesized=True),
             CameraMode(0, 2, "YUY2", 1920, 1080, 5.0), CameraMode(0, 3, "MJPG", 1280, 720, 60.0)]
    assert prefer_modes(modes, ["1280x720@60"]).index == 3
    assert prefer_modes(modes, ["1920x1080@30"]).subtype == "NV12"  # cheapest way to NV12 at the wanted size/rate
    assert prefer_modes(modes, ["1920x1080@30:MJPG"]).index == 0
    assert prefer_modes(modes, ["3840x2160@30", "1280x720"]).index == 3  # first preference the camera can do
    assert prefer_modes(modes, ["640x480"]) is None


# ----------------------------------------------------------------------------------------------- recordings
def _frame(i: int, w: int = 32, h: int = 16) -> Frame:
    data = np.full(w * h * 3 // 2, i % 256, np.uint8)
    return Frame("nv12", data, w, h, frame_id=i, t_capture_ns=time.monotonic_ns())


def _fields(i: int) -> tuple[dict, dict]:
    return ({"frame_id": i, "t_capture_ns": i, "t_done_ns": i, "mode": "play",
             "people": [{"track_id": 1, "slot": 0, "engaged": True}], "runners": []},
            {"xy": np.full((1, 3, 2), 10.123, np.float32), "conf": np.full((1, 3), 0.98765, np.float32)})


def test_recorder_writes_stream_frames_and_summary(tmp_path):
    rec = Recorder(tmp_path, frames=True, frame_every=3, min_free_bytes=0, meta={"note": "unit"})
    for i in range(1, 10):
        f, a = _fields(i)
        rec.frame(f, a, _frame(i))
    rec.event({"kind": "rep_complete", "slot": 0, "t_ns": 5, "data": {}})
    summary = rec.stop()
    assert not summary["active"] and summary["frames_written"] == 3 and summary["dropped"] == 0
    lines = [json.loads(s) for s in (rec.path / "stream.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [ln["type"] for ln in lines].count("frame") == 9 and lines[-1]["type"] == "event"
    assert lines[0]["xy"][0][0] == [10.1, 10.1] and lines[0]["conf"][0][0] == 0.988
    assert lines[0]["frame_file"] == "00000001.npy" and "frame_file" not in lines[1]
    assert sorted(p.name for p in (rec.path / "frames").iterdir()) == ["00000001.npy", "00000004.npy", "00000007.npy"]
    meta = json.loads((rec.path / "meta.json").read_text(encoding="utf-8"))
    assert meta["note"] == "unit" and meta["summary"]["frames_written"] == 3 and "ended" in meta


def test_recorder_without_frames_never_writes_pixels(tmp_path):
    rec = Recorder(tmp_path, frames=False)
    f, a = _fields(1)
    rec.frame(f, a, _frame(1))
    rec.stop()
    assert not (rec.path / "frames").exists()
    assert "frame_file" not in (rec.path / "stream.jsonl").read_text(encoding="utf-8")


def test_recorder_ends_itself_at_its_limits(tmp_path):
    rec = Recorder(tmp_path, frames=True, frame_every=1, max_seconds=0.2, min_free_bytes=0)
    f, a = _fields(1)
    rec.frame(f, a, _frame(1))
    time.sleep(0.3)
    rec.frame(f, a, _frame(2))
    assert rec.finished.wait(3.0) and rec.reason == "time limit"
    small = Recorder(tmp_path, frames=True, frame_every=1, max_bytes=2000, min_free_bytes=0)
    for i in range(1, 30):
        f, a = _fields(i)
        small.frame(f, a, _frame(i, 64, 32))
    assert small.finished.wait(3.0) and small.reason == "size limit"
    assert small.summary()["frames_written"] < 29


def test_recorder_refuses_frames_on_a_full_disk(tmp_path):
    with pytest.raises(RuntimeError, match="free"):
        Recorder(tmp_path, frames=True, min_free_bytes=1 << 62)


# ----------------------------------------------------------------------------------------------- replay folders
def test_replay_source_plays_a_recording_folder_in_order(tmp_path):
    w, h = 32, 16
    for i in (3, 1, 2):
        np.save(tmp_path / f"{i:08d}.npy", np.full(w * h * 3 // 2, i, np.uint8))
    src = ReplaySource([tmp_path], w, h, fps=200.0).start()
    seen = [int(src.latest().data[0]) for _ in range(5)]
    assert seen == [1, 2, 3, 1, 2]
    with pytest.raises(ValueError, match="expected"):
        ReplaySource([tmp_path], 64, 64)


# ----------------------------------------------------------------------------------------------- calibration rules
class _Source:
    def __init__(self, rotation: int = 0, device: str = "Cam A") -> None:
        self.cfg = types.SimpleNamespace(rotation_deg=rotation, delay_ms=0.0)
        self.device = device

    def describe(self) -> dict:
        return {"device": self.device}


def _bare_engine(tmp_path, source) -> Engine:
    eng = Engine.__new__(Engine)  # no models: only the camera-model logic is exercised
    eng.cfg = EngineConfig(data_dir=tmp_path)
    eng.data_dir = tmp_path
    eng.source = source
    eng.calibration_note = ""
    return eng


def _store(tmp_path, cam: CameraModel, **tags) -> None:
    (tmp_path / "calibration.json").write_text(json.dumps(dict(cam.to_dict(), **tags)), encoding="utf-8")


def test_stored_calibration_applies_only_to_its_camera_and_rotation(tmp_path):
    calibrated = CameraModel.from_fov(1920, 1080, 78.0, 1.7, 12.0)
    calibrated.calibrated = True
    _store(tmp_path, calibrated, rotation_deg=0, device="Cam A")
    eng = _bare_engine(tmp_path, _Source(0, "Cam A"))
    cam = eng._initial_camera(1280, 720)  # same camera at another resolution: scaled
    assert cam.calibrated and abs(math.degrees(cam.hfov) - 78.0) < 0.01 and eng.calibration_note == ""
    eng = _bare_engine(tmp_path, _Source(0, "Cam B"))
    assert not eng._initial_camera(1920, 1080).calibrated and "another camera" in eng.calibration_note
    eng = _bare_engine(tmp_path, _Source(180, "Cam A"))
    assert not eng._initial_camera(1920, 1080).calibrated and "rotated" in eng.calibration_note
    _store(tmp_path, calibrated)  # an untagged (older) file still applies to an unrotated camera
    eng = _bare_engine(tmp_path, _Source(0, "Cam B"))
    assert eng._initial_camera(1920, 1080).calibrated


def test_portrait_frames_get_the_short_side_field_of_view(tmp_path):
    eng = _bare_engine(tmp_path, _Source(90))
    cam = eng._initial_camera(1080, 1920)
    expected = math.degrees(2 * math.atan(math.tan(math.radians(eng.cfg.hfov_deg) / 2) * 1080 / 1920))
    assert abs(math.degrees(cam.hfov) - expected) < 0.01 and not cam.calibrated


# ----------------------------------------------------------------------------------------------- runner settings
def test_runner_params_follow_settings_and_options():
    s = Config()
    s.update({"scoring.difficulty_scale": 1.6, "scoring.theta_in": 0.8, "scoring.theta_out": 0.6,
              "scoring.grace_s": 1.2, "scoring.adapt_range": True}, persist=False)
    fake = types.SimpleNamespace(settings=s)
    p = Engine._runner_params(fake, None)
    assert (p.tolerance_scale, p.theta_in, p.theta_out, p.t_grace_s, p.adapt_range) == (1.6, 0.8, 0.6, 1.2, True)
    p = Engine._runner_params(fake, {"difficulty_scale": 0.5, "adapt_range": False})
    assert abs(p.tolerance_scale - 0.8) < 1e-9 and p.adapt_range is False
    s.set("scoring.adapt_range", False, persist=False)
    assert Engine._runner_params(fake, {"adapt_range": True}).adapt_range is False  # options cannot override the admin


def test_hold_scale_combines_the_admin_setting_and_the_course_item():
    s = Config()
    fake = types.SimpleNamespace(settings=s)
    assert Engine._runner_params(fake, None).hold_time_scale == 1.0
    s.set("scoring.hold_scale", 1.5, persist=False)
    assert abs(Engine._runner_params(fake, {"hold_scale": 0.5}).hold_time_scale - 0.75) < 1e-9
    assert Engine._runner_params(fake, {"hold_scale": 0.0001}).hold_time_scale == 0.1  # bounded
    s.set("content.hold_seconds_override", 5.0, persist=False)
    assert Engine._runner_params(fake, {"hold_scale": 0.5}).hold_time_scale == 1.0  # the fixed hold length wins


def test_overrides_copy_the_exercise():
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from scoring import helpers

    ex = helpers.arm_raise_hold(hold_s=2.0)
    s = Config()
    fake = types.SimpleNamespace(settings=s)
    assert Engine._with_overrides(fake, ex) is ex and Engine._with_overrides(fake, ex, {"adapt_range": False}) is ex
    s.set("content.hold_seconds_override", 7.0, persist=False)
    out = Engine._with_overrides(fake, ex)
    holds = [p.seconds for p in out.cycle if p.kind == "hold"]
    assert holds and all(v == 7.0 for v in holds)
    assert [p.seconds for p in ex.cycle if p.kind == "hold"] == [2.0] * len(holds)  # the cached original is untouched
    reps = Engine._with_overrides(fake, ex, {"repetitions": 0})
    assert reps.repetitions == 1 and Engine._with_overrides(fake, ex, {"repetitions": 99}).repetitions == 20
    assert ex.repetitions == helpers.arm_raise_hold(hold_s=2.0).repetitions


# ----------------------------------------------------------------------------------------------- exercise replies
_LIBRARY = pathlib.Path(__file__).resolve().parents[2] / "library"
_LEVEL = CameraModel.from_fov(1920, 1080, 90.0, 1.2, 0.0)  # a level camera at chest height (tests/verify "low")
_TOTEM = CameraModel.from_fov(1920, 1080, 75.0, 1.9, 20.0)  # the nominal totem camera (tests/verify "high")


def _source(ex_id: str) -> dict:
    return json.loads((_LIBRARY / f"{ex_id}.exercise.json").read_text(encoding="utf-8"))


def _exercise_engine(camera: CameraModel) -> types.SimpleNamespace:
    """A stand-in with what ``start_exercise`` / ``preview_exercise`` use: one player in slot 0, the library compiled
    for ``camera`` (exercise-file dicts are compiled the way the engine's library does), the default settings."""
    from posekiosk.posekit.compiler import compile_exercise

    track = types.SimpleNamespace(body=types.SimpleNamespace(scale=BodyScale.default(1.7), version=1))
    fake = types.SimpleNamespace(settings=Config(), camera_model=camera, runners={})
    fake.tracker = types.SimpleNamespace(track_by_slot=lambda slot: track if slot == 0 else None)
    fake.library = types.SimpleNamespace(compiled=lambda ex_id, cam: compile_exercise(_source(ex_id), cam))
    fake._with_overrides = lambda c, options=None: Engine._with_overrides(fake, c, options)
    fake._runner_params = lambda options=None: Engine._runner_params(fake, options)
    return fake


def test_exercise_replies_carry_the_planned_facing_of_every_leg():
    """``start_exercise`` and ``preview_exercise`` list the legs with the facing planned for each (``facing_deg``,
    ``facing_range_deg``: the leg's own where the plan turns the visitor between the sides, else the exercise's) and say
    whether the sides can be told apart - what the app needs to announce a turn at a side change before the frames do.
    The side lunge on a level camera is planned side-on per side (+60 / -60 deg); the crossed-leg fold on the totem
    camera has sides the camera cannot tell apart."""
    fake = _exercise_engine(_LEVEL)
    data = Engine._cmd_start_exercise(fake, {"slot": 0, "exercise_id": "side_lunge", "options": {"hold_scale": 0.5}})
    json.dumps(data)  # plain data for the protocol
    legs = data["legs"]
    runner = fake.runners[0]
    assert len(legs) == data["leg_count"] == len(runner.exercise.cycle) == 6
    assert set(legs[0]) >= {"kind", "side", "goal", "seconds", "facing_deg", "facing_range_deg"}
    assert [leg["facing_deg"] for leg in legs] == [60.0] * 3 + [-60.0] * 3
    for leg, plan in zip(legs, runner.exercise.cycle):
        assert (leg["kind"], leg["side"], leg["start"], leg["goal"], leg["returning"]) == (
            plan.kind, plan.side, plan.start, plan.goal, plan.returning)
        lo, hi = leg["facing_range_deg"]
        assert lo <= leg["facing_deg"] <= hi
        assert leg["seconds"] == pytest.approx(plan.seconds * (0.5 if plan.kind == "hold" else 1.0), abs=1e-3)
    assert sum(leg["seconds"] for leg in legs) * data["reps"] == pytest.approx(data["seconds"], abs=0.05)
    assert data["sides_distinguishable"] is True and data["facing_deg"] == 60.0  # the exercise's: the first side's

    preview = Engine._cmd_preview_exercise(fake, {"exercise": _source("side_lunge")})
    json.dumps(preview)
    compiled = preview["compiled"]
    assert compiled["sides_distinguishable"] is True
    assert [leg["facing_deg"] for leg in compiled["legs"]] == [60.0] * 3 + [-60.0] * 3
    assert all(set(leg) >= {"kind", "start", "goal", "seconds", "side", "facing_range_deg"} for leg in compiled["legs"])

    # One facing for the whole exercise: every leg reports the exercise's; sides the camera confuses are reported.
    fold = _exercise_engine(_TOTEM)
    data = Engine._cmd_start_exercise(fold, {"slot": 0, "exercise_id": "crossed_leg_fold"})
    ex = fold.runners[0].exercise
    assert data["sides_distinguishable"] is False and not ex.sides_distinguishable
    assert {leg["facing_deg"] for leg in data["legs"]} == {round(math.degrees(ex.facing), 1)} == {data["facing_deg"]}
    assert all(leg["facing_range_deg"] == data["facing_range_deg"] for leg in data["legs"])
    assert leg_plan_rows(ex) == Engine._cmd_preview_exercise(fold, {"exercise": _source("crossed_leg_fold")})[
        "compiled"]["legs"]
