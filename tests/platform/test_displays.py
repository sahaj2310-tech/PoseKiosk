"""Tests for posekiosk.platform.displays: read-only enumeration on this PC plus the display choice on synthetic layouts.

The exact-monitor assertions describe the development set-up (one MSI MAG 321CQ, 2560 x 1440 at about 144 Hz);
on the kiosk display, or any other machine, run with ``POSEKIOSK_TEST_HW=kiosk`` or ``POSEKIOSK_TEST_HW=any`` to keep only
the generic checks. Nothing here changes a display setting.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
from typing import Any

import pytest

from posekiosk.platform import displays
from posekiosk.platform.displays import MonitorInfo, choose_kiosk_display

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows platform layer")

HW = os.environ.get("POSEKIOSK_TEST_HW", "dev").strip().lower()
DEV_MONITOR = HW == "dev"

DEV = MonitorInfo.virtual(2560, 1440, primary=True, index=0, device="\\\\.\\DISPLAY1", name="MAG 321CQ E18")
BAR = MonitorInfo.virtual(3840, 1337, primary=False, index=1, device="\\\\.\\DISPLAY2", name="79in bar", x=2560)
BAR_ROTATED = MonitorInfo.virtual(1337, 3840, primary=True, index=0, device="\\\\.\\DISPLAY1", name="79in bar",
                                  orientation_deg=90)
PORTRAIT_TV = MonitorInfo.virtual(1080, 1920, primary=False, index=1, device="\\\\.\\DISPLAY3", name="TV",
                                  x=2560)


@pytest.fixture(autouse=True)
def _fresh_log_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(displays, "_warn_counts", {})
    monkeypatch.setattr(displays, "_reported_unavailable", set())


# ------------------------------------------------------------------------------------------------------- this PC
def test_struct_layouts_match_the_windows_headers() -> None:
    sizes = {
        displays._DevModeW: 220, displays._PathInfo: 72, displays._ModeInfo: 64, displays._SourceDeviceName: 84,
        displays._TargetDeviceName: 420, displays._DisplayDevice: 840, displays._MonitorInfoEx: 104,
    }
    assert {cls.__name__: ctypes.sizeof(cls) for cls in sizes} == {cls.__name__: n for cls, n in sizes.items()}


def test_list_monitors_reports_sane_values() -> None:
    monitors = displays.list_monitors()
    assert monitors, "at least one active monitor"
    assert sum(m.primary for m in monitors) == 1
    assert len({m.device for m in monitors}) == len(monitors)
    assert [m.index for m in monitors] == list(range(len(monitors)))
    for m in monitors:
        assert m.device.startswith("\\\\.\\DISPLAY")
        assert m.width > 0 and m.height > 0 and m.mode_width > 0 and m.mode_height > 0
        assert m.x <= m.work_x and m.y <= m.work_y  # the work area lies inside the monitor
        assert m.work_x + m.work_width <= m.x + m.width and m.work_y + m.work_height <= m.y + m.height
        assert 0 < m.work_width * m.work_height <= m.width * m.height
        assert m.orientation_deg in (0, 90, 180, 270)
        assert 20.0 <= m.refresh_hz <= 500.0
        assert m.dpi >= 96 and m.scale == pytest.approx(m.dpi / 96.0, abs=1e-3)
        assert m.bits_per_pixel in (0, 16, 24, 30, 32, 48, 64)
        assert m.name and m.adapter
        if m.primary:
            assert (m.x, m.y) == (0, 0)  # the primary monitor anchors the virtual desktop
    json.dumps(displays.describe_monitors(monitors))


@pytest.mark.skipif(not DEV_MONITOR, reason="development monitor only (POSEKIOSK_TEST_HW=dev)")
def test_the_development_monitor_is_seen_in_physical_pixels() -> None:
    monitors = displays.list_monitors()
    assert len(monitors) == 1
    m = monitors[0]
    assert (m.width, m.height) == (2560, 1440) == (m.mode_width, m.mode_height)  # not the 150 % virtualised size
    assert 140.0 <= m.refresh_hz <= 146.0
    assert m.primary and not m.portrait and m.orientation_deg == 0
    assert m.pnp_id.upper().startswith("MSI")
    size = m.physical_size_mm
    assert size is not None and 650 <= size[0] <= 750 and 360 <= size[1] <= 420  # a 32-inch 16:9 panel


def test_enumeration_restores_the_thread_dpi_awareness() -> None:
    user32 = ctypes.WinDLL("user32")
    get_context = user32.GetThreadDpiAwarenessContext
    get_context.restype = ctypes.c_void_p
    equal = user32.AreDpiAwarenessContextsEqual
    equal.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    equal.restype = ctypes.c_int
    awareness = user32.GetAwarenessFromDpiAwarenessContext
    awareness.argtypes = [ctypes.c_void_p]
    awareness.restype = ctypes.c_int
    before = get_context()
    displays.list_monitors()
    after = get_context()
    assert equal(before, after)
    assert awareness(before) == awareness(after)


def test_choose_kiosk_display_on_this_pc() -> None:
    choice = choose_kiosk_display()
    assert choice.monitor is not None
    assert choice.monitor in displays.list_monitors()
    assert choice.canvas_height >= choice.canvas_width  # the canvas is always made portrait
    json.dumps(choice.as_dict())
    if DEV_MONITOR:
        assert choice.reason == "only"
        assert choice.rotation_deg == 90 and (choice.canvas_width, choice.canvas_height) == (1440, 2560)
        assert not choice.bar_panel
        assert choose_kiosk_display("mag321").reason == "configured"  # name match ignores spaces and case
        assert choose_kiosk_display("DISPLAY1").reason == "configured"
        assert choose_kiosk_display("2560x1440").reason == "configured"


# ------------------------------------------------------------------------------------------- synthetic layouts
def test_unrotated_bar_panel_alone_is_turned_portrait() -> None:
    choice = choose_kiosk_display(monitors=[BAR])
    assert choice.monitor is BAR and choice.reason == "only"
    assert choice.rotation_deg == 90
    assert (choice.canvas_width, choice.canvas_height) == (1337, 3840)
    assert choice.bar_panel
    assert any("270" in note for note in choice.notes)  # the mounting direction is the operator's call


def test_bar_panel_rotated_by_windows_needs_no_rotation() -> None:
    choice = choose_kiosk_display(monitors=[BAR_ROTATED])
    assert choice.rotation_deg == 0
    assert (choice.canvas_width, choice.canvas_height) == (1337, 3840)
    assert choice.bar_panel
    assert BAR_ROTATED.native_size == (3840, 1337)
    assert any("already rotates" in note for note in choice.notes)


def test_the_tallest_display_wins_over_the_primary() -> None:
    for layout in ([DEV, BAR], [BAR, DEV]):
        choice = choose_kiosk_display(monitors=layout)
        assert choice.monitor is BAR and choice.reason == "tallest"
        assert choice.rotation_deg == 90 and choice.bar_panel


def test_equally_tall_displays_fall_back_to_the_primary() -> None:
    choice = choose_kiosk_display(monitors=[PORTRAIT_TV, DEV])  # both 16:9
    assert choice.monitor is DEV and choice.reason == "primary"
    assert choice.rotation_deg == 90 and not choice.bar_panel


@pytest.mark.parametrize(
    ("preference", "expected"),
    [
        ("DISPLAY2", BAR), ("\\\\.\\display2", BAR), (1, BAR), ("#0", DEV), ("primary", DEV),
        ("3840x1337", BAR), ("1337x3840", BAR), ("79 IN", BAR), ("mag 321", DEV),
    ],
)
def test_configured_preference_is_honoured(preference: Any, expected: MonitorInfo) -> None:
    choice = choose_kiosk_display(preference, monitors=[DEV, BAR])
    assert choice.monitor is expected and choice.reason == "configured"


@pytest.mark.parametrize("preference", [None, "", "auto", "AUTO", True])
def test_automatic_preference_values(preference: Any) -> None:
    choice = choose_kiosk_display(preference, monitors=[DEV, BAR])
    assert choice.monitor is BAR and choice.reason == "tallest"
    assert not any("not found" in note for note in choice.notes)


def test_unknown_preference_falls_back_with_a_note() -> None:
    choice = choose_kiosk_display("DISPLAY7", monitors=[DEV, BAR])
    assert choice.monitor is BAR and choice.reason == "tallest"
    assert any("'DISPLAY7' not found" in note for note in choice.notes)
    assert choose_kiosk_display(9, monitors=[DEV, BAR]).reason == "tallest"


def test_no_monitor_at_all() -> None:
    choice = choose_kiosk_display(monitors=[])
    assert choice.monitor is None and choice.reason == "none"
    assert (choice.rotation_deg, choice.canvas_width, choice.canvas_height) == (0, 0, 0)
    assert choice.as_dict()["device"] is None


def test_monitor_info_derived_values() -> None:
    assert BAR.elongation == pytest.approx(3840 / 1337)
    assert DEV.elongation == pytest.approx(16 / 9)
    assert BAR_ROTATED.portrait and not BAR.portrait
    assert DEV.physical_size_mm is None  # virtual monitors have no EDID
    info = BAR.as_dict()
    assert info["elongation"] == pytest.approx(2.872, abs=1e-3) and info["portrait"] is False
    json.dumps(info)


# ---------------------------------------------------------------------------------------------- failures swallowed
def test_failures_are_swallowed(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def boom(name: str) -> Any:
        raise RuntimeError(f"simulated failure in {name}")

    monkeypatch.setattr(displays, "_api", boom)
    with caplog.at_level(logging.WARNING, logger="posekiosk.platform.displays"):
        assert displays.list_monitors() == []
        choice = choose_kiosk_display()
        assert choice.monitor is None and choice.reason == "none"
        assert displays.describe_monitors() == []
    assert any("simulated failure" in r.getMessage() for r in caplog.records)


def test_unavailable_apis_give_empty_results(monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(displays, "_api", lambda name: None)
    with caplog.at_level(logging.INFO, logger="posekiosk.platform.displays"):
        assert displays.list_monitors() == []
        assert choose_kiosk_display().reason == "none"
    assert any("not available" in r.getMessage() for r in caplog.records)


def test_missing_enrichment_still_lists_monitors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without DPI, DisplayConfig and device-name APIs the core geometry is still reported."""
    real_api = displays._api
    missing = {"GetDpiForMonitor", "QueryDisplayConfig", "GetDisplayConfigBufferSizes",
               "DisplayConfigGetDeviceInfo", "EnumDisplayDevicesW"}
    monkeypatch.setattr(displays, "_api", lambda name: None if name in missing else real_api(name))
    monitors = displays.list_monitors()
    assert monitors and all(m.width > 0 and m.height > 0 and m.dpi == 96 for m in monitors)
    assert all(m.output == "" and m.pnp_id == "" for m in monitors)
