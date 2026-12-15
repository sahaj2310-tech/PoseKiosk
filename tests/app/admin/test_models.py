"""Pure helpers of the Qt models: the camera's describe() as labelled lines, the camera mode as a config value, and
the pose devices / self-test report of hello.pose; the camera page against a fake hub (the exposure lock is left to
the engine, backlight compensation is a saved setting, a calibration the engine did not apply changes nothing)."""
from __future__ import annotations

from posekiosk.app.admin.models import CAMERA_FIELDS, camera_rows, mode_config_text, pose_report
from posekiosk.app.admin.simext import SIM_POSE

DESCRIBE = {"ok": True, "device": "Logitech BRIO", "mode": "MJPG 1920x1080@30 s0", "fps": 29.97, "frames": 1234,
            "repeats_ratio": 0.0123, "reconnects": 1, "error": "", "delay_ms": 41.6, "rotation_deg": 90,
            "controls": {"PowerlineFrequency": {"value": 2, "auto": False}, "Exposure": {"value": -6, "auto": True}},
            "modes": [f"MJPG {w}x{h}@30 s0" for w, h in ((640, 360), (960, 540), (1280, 720), (1920, 1080),
                                                         (2560, 1440), (3840, 2160), (800, 600))],
            "devices": [{"name": "Logitech BRIO"}, "OBS Virtual Camera"], "exposure_locked": False,
            "future_field": 0.5, "empty": None}


def test_camera_rows_are_labelled_ordered_and_readable():
    rows = camera_rows(DESCRIBE)
    keys = [r["key"] for r in rows]
    assert keys[:len(CAMERA_FIELDS)] == [k for k in CAMERA_FIELDS if k in DESCRIBE]
    assert keys[-1] == "future_field" and "empty" not in keys  # unknown fields last, empty ones left out
    by = {r["key"]: r for r in rows}
    assert by["ok"]["valueKey"] == "admin.diag.cam.ok_yes" and by["ok"]["tone"] == "ok"
    assert by["error"]["valueKey"] == "admin.diag.cam.none" and by["error"]["tone"] == "neutral"
    assert by["fps"]["value"] == "30.0 fps" and by["repeats_ratio"]["value"] == "1.2 %"
    assert by["delay_ms"]["value"] == "42 ms" and by["rotation_deg"]["value"] == "90°"
    assert by["controls"]["value"] == "PowerlineFrequency=2, Exposure=-6 auto"
    assert by["devices"]["value"] == "Logitech BRIO, OBS Virtual Camera"
    assert by["modes"]["value"].endswith("(+1)") and by["modes"]["value"].count("MJPG") == 6
    assert by["future_field"]["labelKey"] == "" and by["future_field"]["value"] == "0.5"
    assert by["exposure_locked"]["valueKey"] == "admin.common.off"
    assert all(r["labelKey"] == f"admin.diag.cam.{r['key']}" for r in rows if r["key"] in CAMERA_FIELDS)
    broken = {r["key"]: r for r in camera_rows({"ok": False, "error": "device lost", "fps": "n/a"})}
    assert broken["ok"]["tone"] == "bad" and broken["error"]["value"] == "device lost"
    assert broken["error"]["tone"] == "warn" and broken["fps"]["value"] == "n/a"
    assert camera_rows({}) == []


class _CameraHub:
    """What CameraPage needs of the admin hub: settings, engine commands (answered by the test) and the store."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict, object]] = []
        self.saved: dict = {}
        self.changed: list[str] = []
        self.records: list = []
        hub = self

        class Config:
            def update(self, values):
                hub.saved.update(values)

            def get(self, key):
                return hub.saved.get(key)

        self.config = Config()

    def send(self, name, args, on_reply=None):
        self.sent.append((name, dict(args), on_reply))
        return len(self.sent)

    def notify(self, key, args=None, tone="info"):
        pass

    def store(self):
        return self

    def add_calibration(self, record):
        self.records.append(record)

    def config_changed(self, key, value, on_reply=None):
        self.changed.append(key)
        if on_reply is not None:
            on_reply(True, {"changed": [key]})


def _camera_page():
    from tests.app import qt_app

    from posekiosk.app.admin.models import CameraPage

    qt_app()
    hub = _CameraHub()
    return CameraPage(hub), hub


def test_exposure_lock_is_left_to_the_engine():
    """The engine holds exposure itself once camera.exposure_lock changes (set_config); an Exposure write of the admin
    would mark the control as set by hand and the engine's hold would leave it alone."""
    page, hub = _camera_page()
    page.on_status({"camera": dict(DESCRIBE)})  # the status lists an Exposure value
    page.setExposureLock(True)
    assert hub.saved == {"camera.exposure_lock": True} and hub.changed == ["camera.exposure_lock"]
    assert page.get("exposureLock") is True and not [s for s in hub.sent if s[0] == "set_camera"]
    page.setExposureLock(False)
    assert hub.saved == {"camera.exposure_lock": False} and not [s for s in hub.sent if s[0] == "set_camera"]


def test_backlight_compensation_is_saved_not_only_sent():
    """Backlight compensation is a setting now (camera.backlight_compensation): it survives an engine restart, and the
    engine writes it in every camera session (set_config)."""
    page, hub = _camera_page()
    page.setBacklight(True)
    assert hub.saved == {"camera.backlight_compensation": 1} and hub.changed == ["camera.backlight_compensation"]
    assert page.get("backlight") == 1 and not [s for s in hub.sent if s[0] == "set_camera"]
    page.setBacklight(False)
    assert hub.saved == {"camera.backlight_compensation": 0} and page.get("backlight") == 0


def test_a_calibration_the_engine_did_not_apply_changes_nothing():
    """apply -> {applied: false}: the engine kept its camera, so the page keeps its model and grid and records the
    attempt as not applied; an applied result is adopted and recorded as applied."""
    from posekiosk.core.camera import CameraModel

    page, hub = _camera_page()
    before = CameraModel.from_fov(960, 540, hfov_deg=75, height_m=1.9, pitch_deg=20).to_dict()
    page.set_camera_model(before)
    prior = CameraModel.from_fov(960, 540, hfov_deg=90, height_m=1.6, pitch_deg=10).to_dict()

    def run(answer):
        page.calibStart()
        hub.sent[-1][2](True, {})
        page.calibApply("", "", "")
        name, args, reply = hub.sent[-1]
        assert (name, args) == ("calibrate_camera", {"action": "apply"})
        reply(True, answer)

    run({"camera": prior, "diagnostics": {"success": False, "n_used": 1}, "applied": False})
    assert page.get("wizard")["stage"] == "result" and page.get("wizard")["result"]["verdict"] == "failed"
    assert page.camera_dict == before and hub.records[-1].applied is False
    assert "geometry.calibrated" not in hub.saved
    good = {"success": True, "identifiable": True, "rms_px": 1.0, "noise_scale": 1.0, "condition_number": 40.0,
            "depth_ratio": 2.0, "person_depth_ratio": 2.0, "sigma_hfov_deg": 0.8, "sigma_pitch_deg": 0.4,
            "n_inliers": 14, "n_used": 15, "pitch_deg": 10.0}
    run({"camera": prior, "diagnostics": good, "applied": True})
    assert page.camera_dict == prior and hub.records[-1].applied is True
    assert hub.saved.get("geometry.calibrated") is True


def test_mode_config_text():
    assert mode_config_text("MJPG 1920x1080@30 s0 (frame server)") == "1920x1080@30:MJPG"
    assert mode_config_text("NV12 960x540@30 s0") == "960x540@30:NV12"
    assert mode_config_text("rubbish") == ""


def test_pose_report_flattens_devices_and_self_tests():
    report = pose_report({"pose": SIM_POSE})
    # the engine's stages in pipeline order; the degraded list is not a device
    assert [d["stage"] for d in report["devices"]] == ["detector", "pose", "crop", "standby"]
    assert {f["kind"] for f in report["fused"]} == {"landmarks", "detector"}
    assert report["known"] and report["variant"] == "full"
    assert [t["model"] for t in report["selftests"]] == ["detector", "landmarks"]
    assert all(t["ok"] for t in report["selftests"]) and report["selftests"][0]["maxErr"] == 0.0012
    failed = pose_report({"pose": {"selftest": {"landmarks": {"attempts": [
        {"device": "NPU", "ok": False, "error": "compile failed"}, {"device": "GPU", "ok": True, "rel_err": [0.004]}]}}}})
    assert [(t["device"], t["ok"]) for t in failed["selftests"]] == [("NPU", False), ("GPU", True)]
    assert failed["selftests"][0]["error"] == "compile failed"
    empty = pose_report({})
    assert empty["devices"] == [] and empty["selftests"] == [] and not empty["known"]
