"""Backlight compensation on the admin camera page is tri-state: on (1), off (0) or left to the camera driver (-1, the
default of ``camera.backlight_compensation``).

Before, the page had an on/off toggle: "leave it to the driver" could not be chosen back, and the camera's own value
replaced the setting on the page (a driver value of 1 showed "on" although the kiosk had chosen nothing). Now the page
shows the saved setting, with the camera's current value as a caption, in Korean and in English; and the engine stops
writing a value it wrote for the setting once the setting is back at -1.
"""
from __future__ import annotations

import pytest

from posekiosk.core.config import Config
from posekiosk.engine.pipeline import camera_config_from_settings
from posekiosk.perception.capture import CameraConfig
from tests.app.admin.test_models import _camera_page


def test_the_page_offers_and_saves_all_three_choices():
    page, hub = _camera_page()
    assert page.get("backlight") == -1  # nothing saved yet: left to the camera
    for mode in (1, 0, -1):
        page.setBacklightMode(mode)
        assert hub.saved == {"camera.backlight_compensation": mode} and page.get("backlight") == mode
    page.setBacklightMode(5)  # not a choice: ignored
    assert hub.saved == {"camera.backlight_compensation": -1}
    page.setBacklight(True)  # the older on/off slot still works
    assert hub.saved == {"camera.backlight_compensation": 1}


def test_the_cameras_own_value_never_replaces_the_setting():
    page, hub = _camera_page()
    page.setBacklightMode(-1)
    page.on_status({"camera": {"ok": True, "controls": {"BacklightCompensation": {"value": 1, "auto": False}}}})
    assert page.get("backlight") == -1 and page.get("backlightCamera") == 1
    page.on_status({"camera": {"ok": True, "controls": {}}})  # a camera without the control
    assert page.get("backlight") == -1 and page.get("backlightCamera") == -1
    page.setBacklightMode(0)
    page.on_status({"camera": {"ok": True, "controls": {"BacklightCompensation": {"value": 0, "auto": False}}}})
    assert page.get("backlight") == 0 and page.get("backlightCamera") == 0


def test_back_to_the_driver_stops_writing_the_settings_value():
    s = Config()
    cam = CameraConfig()
    s.set("camera.backlight_compensation", 1, persist=False)
    camera_config_from_settings(s, cam)
    assert cam.controls["BacklightCompensation"] == (1, False)
    s.set("camera.backlight_compensation", -1, persist=False)
    camera_config_from_settings(s, cam)  # (the engine's set_config path re-reads the settings into its config)
    assert "BacklightCompensation" not in cam.controls
    written = CameraConfig(controls={"BacklightCompensation": (15, False)})  # written with set_camera: left alone
    camera_config_from_settings(s, written)
    assert written.controls["BacklightCompensation"] == (15, False)


DRIVER = r"""
import json, sys
from tests.app.admin.drive import boot, report

app = boot(sys.argv[1], size="1337x3840")
adm = app.admin
app.spin(4.0, lambda: app.kiosk.exercises and app.kiosk.engineConnected)
app.unlock()
adm.setPage("camera")
app.spin(1.5)
PROBE = r'''(function () {
    function walk(it) {
        if (!it || !it.visible) return null
        if (it.options !== undefined && it.options && it.options.length === 3 && it.options[2].key === "admin.cam.backlight_driver")
            return it
        for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i]); if (r) return r }
        return null
    }
    function selectedText(it) {
        if (!it) return null
        if (it.selected === true) {
            const acc = []
            ;(function texts(n) { if (n.text !== undefined && String(n.text).length) acc.push(String(n.text));
                                  for (let i = 0; i < n.children.length; i++) texts(n.children[i]) })(it)
            return acc.join(" ")
        }
        for (let i = 0; i < it.children.length; i++) { const r = selectedText(it.children[i]); if (r) return r }
        return null
    }
    const seg = walk(contentItem)
    if (!seg) return "{}"
    let row = seg.parent
    while (row && row.desc === undefined) row = row.parent
    return JSON.stringify({ index: seg.index, value: seg.value, selected: selectedText(seg),
                            caption: row ? String(row.desc) : null })
})()'''
out = []
# the camera itself reports compensation on (as a driver may), while the kiosk leaves it to the driver
app.kiosk.command("set_camera", {"controls": {"BacklightCompensation": [1, False]}})
app.spin(2.5, lambda: adm.camera.get("backlightCamera") == 1)
for mode in (-1, 1, 0, -1):
    adm.camera.setBacklightMode(mode)
    app.spin(0.6)
    for lang in ("ko", "en"):
        app.kiosk.setLanguage(lang)
        app.spin(0.5)
        state = json.loads(app.js(PROBE))
        out.append({"mode": mode, "lang": lang, "saved": app.ctx.config.get("camera.backlight_compensation"), **state})
app.kiosk.setLanguage("ko")
app.close()
report({"rows": out})
"""

EXPECTED = {("ko", 1): "켜짐", ("ko", 0): "꺼짐", ("ko", -1): "카메라 기본값",
            ("en", 1): "On", ("en", 0): "Off", ("en", -1): "Camera default"}


def test_the_camera_page_shows_the_setting_in_korean_and_english(tmp_path):
    from tests.app.admin.drive import run_driver

    r = run_driver(DRIVER, tmp_path)
    assert r["qt_warnings"] == [], r["qt_warnings"]
    rows = r["rows"]
    assert len(rows) == 8
    for row in rows:
        mode, lang = row["mode"], row["lang"]
        assert row["saved"] == mode, row
        assert row["value"] == mode and row["index"] == {1: 0, 0: 1, -1: 2}[mode], row
        assert row["selected"] == EXPECTED[(lang, mode)], row
        # the camera's own value as the caption, never as the choice
        assert row["caption"] == ("카메라의 현재 값: 1" if lang == "ko" else "The camera's current value: 1") \
            or mode != -1, row


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_the_new_strings_exist_in_both_catalogues(lang):
    import json
    from pathlib import Path

    cat = json.loads((Path(__file__).resolve().parents[3] / "posekiosk" / "app" / "admin" / "i18n" / f"{lang}.json")
                     .read_text(encoding="utf-8"))
    cam = cat["admin"]["cam"]
    assert cam["backlight_driver"] and "{value}" in cam["backlight_now"]
