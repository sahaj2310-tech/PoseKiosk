"""The display check's decision logic (posekiosk/app/displayfit.py): the screen signature, the aspect classes (the same as
KioskCanvas), the rotation override, the fit modes, when the check asks, what a choice saves - and the Qt object's
countdown, highlight, remember and admin paths, against a fake shell and a real configuration in a temporary file."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from posekiosk.app import displayfit as df
from posekiosk.core.config import SCHEMA, Config

from . import qt_app

TOWER = df.ScreenFacts("LG 79BAR", 1337, 3840)
BAR = df.ScreenFacts("LG 79BAR", 3840, 1337, bar_panel=True)
DEV = df.ScreenFacts("MAG321CQ", 2560, 1440, device="\\\\.\\DISPLAY1")


# ------------------------------------------------------------------------------------------------------- signature
def test_the_signature_is_name_resolution_orientation_and_windows_rotation():
    assert TOWER.signature == "LG 79BAR|1337x3840|portrait|0"
    assert BAR.signature == "LG 79BAR|3840x1337|landscape|0"
    assert TOWER.orientation == "portrait" and BAR.orientation == "landscape"
    assert df.ScreenFacts("LG  79BAR ", 1337, 3840).signature == TOWER.signature  # spacing does not matter
    assert df.ScreenFacts("LG 79BAR", 1337, 3840, windows_deg=180).signature != TOWER.signature  # flipped by Windows
    assert df.ScreenFacts("", 1920, 1080, device="\\\\.\\DISPLAY2").signature.startswith("\\\\.\\DISPLAY2|")
    assert len({TOWER.signature, BAR.signature, DEV.signature}) == 3
    d = TOWER.as_dict()
    assert d["signature"] == TOWER.signature and d["width"] == 1337 and d["orientation"] == "portrait"
    # the remembered signature fits the setting's own rules
    SCHEMA["display.fit_screen"].validate(BAR.signature)


def test_aspect_classes_follow_kiosk_canvas():
    # KioskCanvas.qml: height / width > 2.2 tower, >= 1 / 1.3 portrait, else landscape
    kc = (Path(df.__file__).parent / "qml" / "Posekiosk" / "KioskCanvas.qml").read_text(encoding="utf-8")
    assert f"aspectRatio > {df.TOWER_RATIO}" in kc and f"aspectRatio >= 1 / {df.LANDSCAPE_RATIO}" in kc
    assert df.aspect_class(1337, 3840) == "tower"
    assert df.aspect_class(1080, 1920) == "portrait" and df.aspect_class(1280, 1024) == "portrait"
    assert df.aspect_class(2560, 1440) == "landscape"
    assert df.aspect_class(3840, 1337) == "landscape" and df.aspect_class(3840, 1337, 90) == "tower"
    assert df.aspect_class(3840, 1337, 270) == "tower" and df.aspect_class(1920, 1080, 180) == "landscape"
    assert df.is_bar(3840, 1337) and df.is_bar(1337, 3840) and not df.is_bar(3440, 1440)


# ------------------------------------------------------------------------------------------------------- the fit
def test_rotation_override_the_command_line_then_a_number_in_the_settings():
    assert df.rotation_override("config", "auto") is None  # the fit mode decides
    assert df.rotation_override("config", 270) == 270
    assert df.rotation_override("config", 0) == 0
    assert df.rotation_override("90", 270) == 90  # --rotate wins
    assert df.rotation_override("auto", 270) == "auto"  # --rotate auto: the automatic rotation
    assert df.rotation_override(None, None) is None and df.rotation_override("config", "bogus") is None


def test_fit_modes_give_rotation_and_reflow():
    assert df.fit("auto", 0) == (0, True)  # today's behaviour on an ordinary monitor
    assert df.fit("auto", 90) == (90, True)  # a bar panel reported landscape
    assert df.fit("tower", 90) == (90, False) and df.fit("tower", 0) == (0, False)
    assert df.fit("rotate_90", 0) == (90, True) and df.fit("rotate_270", 0) == (270, True)
    assert df.fit("nonsense", 90) == (90, True)  # unknown -> recommended
    # an explicit rotation wins over the mode's rotation; the re-flow part stays the mode's
    assert df.fit("rotate_90", 0, 270) == (270, True) and df.fit("tower", 90, 0) == (0, False)
    assert df.fit("rotate_270", 90, "auto") == (90, True)
    rows = {c["id"]: c for c in df.choices(90)}
    assert list(rows) == list(df.FIT_MODES) and rows["auto"]["recommended"]
    assert all(c["enabled"] for c in rows.values())
    pinned = {c["id"]: c for c in df.choices(90, 270)}
    assert not pinned["rotate_90"]["enabled"] and not pinned["rotate_270"]["enabled"] and pinned["tower"]["enabled"]


# --------------------------------------------------------------------------------------------------- the decision
def test_when_the_check_asks():
    sig = BAR.signature
    # on_change (default): first start, a changed screen -> ask with the recommended default; same screen -> silent
    assert df.decide("on_change", "", sig, "auto") == df.Decision(True, "first", "auto")
    assert df.decide("on_change", "", sig, "tower") == df.Decision(True, "first", "auto")
    assert df.decide("on_change", DEV.signature, sig, "tower") == df.Decision(True, "changed", "auto")
    assert df.decide("on_change", sig, sig, "tower") == df.Decision(False, "unchanged", "tower")
    # always: asks; an unchanged screen keeps its remembered mode as the default (an unattended restart keeps it)
    assert df.decide("always", sig, sig, "rotate_270") == df.Decision(True, "always", "rotate_270")
    assert df.decide("always", DEV.signature, sig, "rotate_270") == df.Decision(True, "always", "auto")
    # never: the stored mode applies silently, changed screen or not
    assert df.decide("never", DEV.signature, sig, "tower") == df.Decision(False, "never", "tower")
    assert df.decide("never", "", sig, "auto") == df.Decision(False, "never", "auto")
    # preview / simulator / test runs: never asked, unless forced
    assert df.decide("always", "", sig, "tower", skip="preview") == df.Decision(False, "skipped", "tower")
    assert df.decide("never", "", sig, "tower", skip="preview", forced=True) == df.Decision(True, "forced", "auto")
    assert df.decide("never", sig, sig, "tower", forced=True) == df.Decision(True, "forced", "tower")
    assert df.decide("always", "", sig, "auto", forced=False) == df.Decision(False, "skipped", "auto")
    # broken values fall back to the defaults
    assert df.decide("sometimes", "", sig, "upside") == df.Decision(True, "first", "auto")
    assert df.decide("on_change", sig, sig, "upside") == df.Decision(False, "unchanged", "auto")


def test_runs_that_never_ask_on_their_own():
    kiosk_env = {"QT_QPA_PLATFORM": "windows"}
    assert df.automatic_skip(environ=kiosk_env) == ""
    assert df.automatic_skip(preview=True, environ=kiosk_env) == "preview"
    assert df.automatic_skip(sim=True, environ=kiosk_env) == "simulator"
    assert df.automatic_skip(shot=True, environ=kiosk_env) == "screenshot"
    assert df.automatic_skip(gallery=True, environ=kiosk_env) == "gallery"
    assert df.automatic_skip(show=False, environ=kiosk_env) == "hidden window"
    assert df.automatic_skip(exit_after=True, environ=kiosk_env) == "timed run"
    assert df.automatic_skip(environ={"QT_QPA_PLATFORM": "offscreen"}) == "offscreen platform"
    assert df.automatic_skip(environ={"PYTEST_CURRENT_TEST": "x"}) == "pytest"
    assert df.automatic_skip() != ""  # this very test run


def test_what_a_choice_saves():
    assert df.to_save("tower", BAR.signature, True) == {"display.fit_mode": "tower", "display.fit_screen": BAR.signature}
    assert df.to_save("tower", BAR.signature, False) == {"display.fit_screen": ""}  # ask again next time
    cfg = Config()
    cfg.update(df.to_save("rotate_270", BAR.signature, True), persist=False)  # the schema takes every value
    assert cfg.get("display.fit_mode") == "rotate_270" and cfg.get("display.fit_screen") == BAR.signature


def test_the_settings_and_their_defaults():
    assert SCHEMA["display.fit_mode"].default == "auto" and SCHEMA["display.fit_mode"].choices == df.FIT_MODES
    assert SCHEMA["display.fit_prompt"].default == "on_change"
    assert SCHEMA["display.fit_prompt"].choices == df.PROMPT_POLICIES
    assert SCHEMA["display.fit_prompt_seconds"].default == df.DEFAULT_SECONDS == 20
    assert SCHEMA["display.fit_screen"].default == ""
    assert all(SCHEMA[k].runtime for k in ("display.fit_mode", "display.fit_prompt", "display.fit_screen"))
    assert SCHEMA["display.rotation_deg"].default == "auto"  # the explicit rotation stays opt-in


# --------------------------------------------------------------------------------------------------- the Qt object
class _Shell:
    def __init__(self) -> None:
        self.applied: list[tuple[int, bool]] = []

    def apply_fit(self, rotation: int, reflow: bool) -> None:
        self.applied.append((int(rotation), bool(reflow)))


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _fit(tmp_path: Path, decision: df.Decision, facts: df.ScreenFacts = BAR, override=None, seconds: float = 20):
    qt_app()
    user = tmp_path / "config.json"
    cfg = Config(user_file=user)
    shell, clock = _Shell(), _Clock()
    fit = df.DisplayFit(shell, cfg, facts, decision, auto_rot=90, override=override, seconds=seconds, clock=clock)
    return fit, shell, clock, user


def _saved(user: Path) -> dict:
    data = json.loads(user.read_text(encoding="utf-8")) if user.exists() else {}
    return data.get("display", {})


def test_the_countdown_confirms_the_default_by_itself(tmp_path):
    fit, shell, clock, user = _fit(tmp_path, df.Decision(True, "changed", "auto"))
    decided: list[tuple[str, str]] = []
    fit.decided.connect(lambda mode, how: decided.append((mode, how)))
    assert fit.property("open") and fit.property("defaultChoice") == "auto" and fit.property("reason") == "changed"
    fit.start()
    assert fit.property("secondsLeft") == 20
    clock.t += 12.2
    fit._tick()
    assert fit.property("secondsLeft") == 8 and fit.property("open")
    clock.t += 8.0
    fit._tick()
    assert not fit.property("open") and decided == [("auto", "timeout")]
    assert shell.applied[-1] == (90, True)  # the bar panel turned and re-flowed
    assert _saved(user) == {"fit_screen": BAR.signature}  # mode "auto" is the default: only the screen is written
    assert Config(user_file=user).get("display.fit_screen") == BAR.signature


def test_input_restarts_the_countdown_but_never_beyond_the_limit(tmp_path):
    fit, _shell, clock, _user = _fit(tmp_path, df.Decision(True, "first", "auto"))
    fit.start()
    clock.t += 15.0
    fit.touch()
    assert fit.property("secondsLeft") == 20
    clock.t = 1000.0 + df.MAX_OPEN_S - 5.0
    fit.touch()
    assert fit.property("secondsLeft") == 5  # capped: MAX_OPEN_S after it appeared
    clock.t += 5.0
    fit._tick()
    assert not fit.property("open")


def test_highlight_keys_and_a_confirmed_choice(tmp_path):
    fit, shell, clock, user = _fit(tmp_path, df.Decision(True, "first", "auto"))
    fit.start()
    fit.step(1)
    assert fit.property("current") == "tower"
    fit.step(5)
    assert fit.property("current") == "rotate_270"
    fit.step(-1)
    assert fit.property("current") == "rotate_90"
    assert shell.applied == []  # highlighting only previews (in the overlay); the kiosk canvas waits
    fit.highlight("tower")
    fit.confirm()
    assert not fit.property("open") and fit.property("mode") == "tower" and shell.applied[-1] == (90, False)
    assert _saved(user) == {"fit_mode": "tower", "fit_screen": BAR.signature}


def test_escape_takes_the_default_and_remember_off_asks_again(tmp_path):
    fit, shell, _clock, user = _fit(tmp_path, df.Decision(True, "always", "rotate_270"))
    fit.start()
    fit.highlight("tower")
    fit.setRemember(False)
    fit.chooseDefault()  # Esc: the default, not the highlighted choice
    assert fit.property("mode") == "rotate_270" and shell.applied[-1] == (270, True)
    assert _saved(user) == {}  # nothing remembered ("" is the default of fit_screen)
    fresh = Config(user_file=user)
    assert df.decide(fresh.get("display.fit_prompt"), fresh.get("display.fit_screen"), BAR.signature,
                     fresh.get("display.fit_mode")).ask


def test_a_pinned_rotation_disables_the_rotation_choices(tmp_path):
    fit, shell, _clock, _user = _fit(tmp_path, df.Decision(True, "first", "auto"), override=270)
    assert fit.property("pinnedRotation") == 270
    fit.start()
    fit.highlight("rotate_90")
    assert fit.property("current") == "auto"  # disabled: not highlighted
    fit.step(1)
    fit.step(1)
    assert fit.property("current") == "tower"  # the arrows skip disabled choices
    fit.choose("rotate_90")  # (a stale QML call) -> the default instead
    assert fit.property("mode") == "auto" and shell.applied[-1] == (270, True)


def test_admin_paths_show_again_and_apply_a_mode(tmp_path):
    fit, shell, _clock, user = _fit(tmp_path, df.Decision(False, "unchanged", "tower"))
    assert not fit.property("open")
    fit.start()  # nothing to start when closed
    assert not fit.property("open")
    fit.apply_mode("rotate_90")  # the Settings page saved display.fit_mode
    assert shell.applied[-1] == (90, True) and fit.property("mode") == "rotate_90"
    assert _saved(user) == {"fit_screen": BAR.signature}  # this screen is remembered with it
    fit.show("admin")
    assert fit.property("open") and fit.property("reason") == "admin"
    assert fit.property("defaultChoice") == "rotate_90" and fit.property("current") == "rotate_90"
    fit.chooseDefault()
    assert not fit.property("open") and fit.property("mode") == "rotate_90"


def test_without_a_configuration_a_choice_still_applies(tmp_path):
    qt_app()
    shell = _Shell()
    fit = df.DisplayFit(shell, None, DEV, df.Decision(True, "first", "auto"), auto_rot=0)
    fit.start()
    fit.choose("tower")
    assert shell.applied == [(0, False)] and not fit.property("open")


@pytest.mark.parametrize("mode", df.FIT_MODES)
def test_every_mode_has_its_texts_in_both_languages(mode):
    from posekiosk.app.i18n import Catalogues

    cat = Catalogues()
    for lang in ("ko", "en"):
        for key in (f"fit.option.{mode}.title", f"fit.option.{mode}.desc"):
            assert key in cat.tables[lang], (lang, key)
    for lang in ("ko", "en"):
        for key in [f"fit.reason.{r}" for r in ("first", "changed", "always", "admin", "forced")] + \
                   [f"fit.class.{c}" for c in ("tower", "portrait", "landscape", "fixed")]:
            assert key in cat.tables[lang], (lang, key)
