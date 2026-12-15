"""The start-up display check in the real application (headless child processes against the simulator).

* On a changed screen the overlay appears over the visitor experience and confirms "Fit to this screen" by itself when
  its countdown runs out; the screen is then remembered, and the next start on the same screen does not ask.
* ``display.fit_prompt = never`` never asks and applies the stored fit mode silently.
* Keyboard: Down + Enter picks "Keep the tower layout" (the kiosk canvas stops re-flowing); Esc takes the default and
  does not quit a preview.
* Admin Settings: the fit mode applies at once; "Check now" shows the check again; a new pose model asks whether to
  restart the engine, and "Restart now" sends ``shutdown {restart: true}``; the model in use (hello ``pose.variant``)
  is shown next to the choice.

A kiosk run would ask by itself; preview / simulator runs never do, so the drivers switch that automatic skip off
(``displayfit.automatic_skip``) to exercise the policy as on the kiosk.
"""
from __future__ import annotations

import json

from .admin.drive import run_driver

DRIVER = r"""
import json, os, sys, threading, time
threading.Timer(150, lambda: os._exit(9)).start()          # watchdog: never hang the test run
data, root, case = sys.argv[1], sys.argv[2], sys.argv[3]
from pathlib import Path
from posekiosk.core.security import hash_pin
import posekiosk.app.displayfit as displayfit
displayfit.automatic_skip = lambda **kw: ""                # behave like a kiosk run
from posekiosk.app.application import AppContext, Options, qt_messages
from tests.app.admin.drive import App, PIN, report

cfg = Path(data) / "config.json"
if not cfg.exists():
    display = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    cfg.write_text(json.dumps({"app": {"admin_pin_hash": hash_pin(PIN, iterations=1000), "admin_pin_must_change": False},
                               "display": display}), encoding="utf-8")
ctx = AppContext(Options(sim="attract", preview="1337x3840", mute=True, configure_logging=False, show=False,
                         data_dir=data, lang="ko", overrides=["display.fit_prompt_seconds=3"])).build()
ctx.window.show()
ctx.window.requestActivate()
app = App(ctx)
fit = ctx.display_fit
quits = []
ctx.engine.quit.connect(lambda: quits.append(1))
rep = {"open0": bool(fit.property("open")), "reason": fit.property("reason"), "signature": fit.facts.signature,
       "default": fit.property("defaultChoice"), "reflow0": bool(ctx.shell.property("reflow"))}
app.spin(0.8)
rep["overlay0"] = bool(app.find("displayCheck"))
rep["mode0"] = ctx.kiosk.mode

def saved():
    d = json.loads(cfg.read_text(encoding="utf-8"))
    return d.get("display", {})

if case == "countdown":
    t0 = time.monotonic()
    rep["closed"] = app.spin(10, lambda: not fit.property("open"))
    rep["after_s"] = round(time.monotonic() - t0, 2)
    app.spin(0.5)
    rep["overlay1"] = bool(app.find("displayCheck"))
    rep["mode"] = fit.property("mode")
    rep["saved"] = saved()
elif case == "silent":
    rep["mode"] = fit.property("mode")
elif case == "keys_admin":
    app.key(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.Key.Key_Down)
    app.spin(0.3)
    rep["highlighted"] = fit.property("current")
    rep["remember_card"] = bool(app.find("fitRemember"))
    from PySide6.QtCore import Qt
    app.key(Qt.Key.Key_Return)
    app.spin(0.5)
    rep["keys_closed"] = not fit.property("open")
    rep["keys_mode"] = fit.property("mode")
    rep["keys_reflow"] = bool(ctx.shell.property("reflow"))
    rep["keys_saved"] = saved()
    rep["overlay_after_keys"] = bool(app.find("displayCheck"))
    # the admin settings
    assert app.unlock()
    ctx.admin.setPage("settings")
    app.spin(1.5, lambda: ctx.kiosk.engineConnected)
    s = ctx.admin.settings
    s.setValue("display.fit_mode", "auto")
    app.spin(0.3)
    rep["admin_reflow"] = bool(ctx.shell.property("reflow"))
    rep["admin_saved"] = saved()
    app.js('''(function (name) {
        function walk(it) {
            if (!it || !it.visible) return null
            if (it.objectName === name) return it
            for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i]); if (r) return r }
            return null
        }
        const b = walk(contentItem)
        let p = b ? b.parent : null
        while (p && p.contentY === undefined) p = p.parent
        if (p) {
            const pt = b.mapToItem(p, 0, 0)
            p.contentY = Math.max(0, Math.min(p.contentHeight - p.height, p.contentY + pt.y - p.height / 3))
        }
        return ""
    })("fitCheckNow")''')  # scroll the page to the button
    app.spin(0.5)
    btn = app.find("fitCheckNow")
    rep["check_button"] = bool(btn)
    if btn:
        app.click(btn["x"], btn["y"])
    app.spin(0.8)
    rep["admin_open"] = bool(fit.property("open")) and fit.property("reason") == "admin"
    rep["admin_overlay"] = bool(app.find("displayCheck"))
    app.key(Qt.Key.Key_Escape)
    app.spin(0.8)
    rep["esc_closed"] = not fit.property("open")
    rep["esc_mode"] = fit.property("mode")
    rep["quit_signals"] = len(quits)
    rep["still_admin"] = ctx.kiosk.mode == "admin"
    # the pose model: the model in use, a new choice, the restart question, Restart now
    sent = []
    command = ctx.kiosk.command
    def spy(name, args=None):
        sent.append([name, args if isinstance(args, dict) else {}])
        return command(name, args)
    ctx.kiosk.command = spy
    app.spin(0.5)
    rep["model_in_use"] = s.property("modelInUse")
    rep["in_use_text"] = app.find("modelInUse").get("text", "")
    picked = app.js('''(function () {
        function walk(it) {
            if (!it || !it.visible) return null
            if (it.options !== undefined && it.options && it.options.length === 3 && it.options[2].value === "heavy") return it
            for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i]); if (r) return r }
            return null
        }
        const seg = walk(contentItem)
        if (!seg) return "none"
        const labels = seg.options.map(o => o.text).join("|")
        seg.picked("lite")
        return labels
    })()''')
    rep["model_labels"] = picked
    app.spin(0.8)
    rep["model_saved"] = json.loads(cfg.read_text(encoding="utf-8")).get("perception", {})
    rep["pending_text"] = app.find("modelInUse").get("text", "")
    confirm = app.find("confirmAnswer")
    rep["asked"] = bool(confirm)
    rep["cancel_text"] = app.js('''(function () {
        function walk(it) {
            if (!it || !it.visible) return null
            if (it.objectName === "cancelAnswer") return it
            for (let i = 0; i < it.children.length; i++) { const r = walk(it.children[i]); if (r) return r }
            return null
        }
        const b = walk(contentItem)
        return b ? String(b.label) : ""
    })()''')
    if confirm:
        app.click(confirm["x"], confirm["y"])
    app.spin(1.0)
    rep["sent"] = [c for c in sent if c[0] == "shutdown"]
ctx.shutdown()
report(rep)
"""


def _run(tmp_path, case: str, display: dict | None = None) -> dict:
    args = [case] + ([json.dumps(display)] if display is not None else [])
    return run_driver(DRIVER, tmp_path, *args, timeout=200)


def test_a_changed_screen_asks_and_the_countdown_fits_it_then_the_same_screen_is_not_asked(tmp_path):
    rep = _run(tmp_path, "countdown", {"fit_screen": "Old monitor|1920x1080|landscape|0", "fit_mode": "tower"})
    assert rep["open0"] and rep["reason"] == "changed" and rep["default"] == "auto"
    assert rep["reflow0"] is True  # the recommended fit is in force behind the question (not the old "tower")
    assert rep["overlay0"] and rep["mode0"] == "attract"  # over the visitor experience
    assert rep["closed"] and 2.0 <= rep["after_s"] <= 6.0, rep  # 3 s countdown
    assert not rep["overlay1"] and rep["mode"] == "auto"
    assert rep["saved"]["fit_screen"] == rep["signature"] and "fit_mode" not in rep["saved"]  # auto = default
    assert rep["qt_warnings"] == [], rep["qt_warnings"]
    again = _run(tmp_path, "silent")  # the same data folder: the screen is remembered
    assert not again["open0"] and again["reason"] == "unchanged" and not again["overlay0"]
    assert again["mode"] == "auto" and again["qt_warnings"] == []


def test_never_asks_and_applies_the_stored_fit(tmp_path):
    rep = _run(tmp_path, "silent", {"fit_prompt": "never", "fit_mode": "tower", "fit_screen": "Other|800x600|landscape|0"})
    assert not rep["open0"] and rep["reason"] == "never" and not rep["overlay0"]
    assert rep["mode"] == "tower" and rep["reflow0"] is False
    assert rep["qt_warnings"] == []


def test_keyboard_admin_settings_and_the_pose_model_restart(tmp_path):
    rep = _run(tmp_path, "keys_admin")
    # first start: asked; Down + Enter keeps the tower layout
    assert rep["open0"] and rep["reason"] == "first" and rep["overlay0"]
    assert rep["highlighted"] == "tower" and rep["remember_card"]
    assert rep["keys_closed"] and rep["keys_mode"] == "tower" and rep["keys_reflow"] is False
    assert rep["keys_saved"] == {"fit_mode": "tower", "fit_screen": rep["signature"]}
    assert not rep["overlay_after_keys"]
    # Settings: the fit mode applies at once and remembers the screen; Check now shows the check; Esc keeps the mode
    assert rep["admin_reflow"] is True and rep["admin_saved"] == {"fit_screen": rep["signature"]}
    assert rep["check_button"] and rep["admin_open"] and rep["admin_overlay"]
    assert rep["esc_closed"] and rep["esc_mode"] == "auto" and rep["quit_signals"] == 0 and rep["still_admin"]
    # the pose model: friendly labels, the model in use, the restart question with Later, Restart now
    assert rep["model_labels"] == "가벼움|표준|정확"
    assert rep["model_in_use"] == "full" and "표준" in rep["in_use_text"]
    assert rep["model_saved"].get("model_size") == "lite"
    assert "가벼움" in rep["pending_text"]  # saved, not yet in use
    assert rep["asked"] and rep["cancel_text"] == "나중에"
    assert rep["sent"] == [["shutdown", {"restart": True}]]
    assert rep["qt_warnings"] == [], rep["qt_warnings"]
