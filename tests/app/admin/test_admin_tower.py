"""The administrator area on the 1337 x 3840 tower, headless, in Korean and English (frontend product pass, package
admin-studio):

* unsaved drafts are never lost silently: a dirty course edit followed by a page change, lock, leave or the Pose
  Studio shows the Save / Discard / Cancel question; Cancel stays, Discard reloads, Save persists (the dialog's own
  buttons are clicked once); a zone draft that survives the idle close marks its navigation tile "not saved";
* tower ergonomics: every touch target of the shell and of each page (as scrolled to the top) is centred between
  canvas y 400 and 3000;
* the library detail shows no file id or raw key-pose id for any of the built-in exercises;
* the Data page's section switch reaches the Pose Wall board in one tap.
"""
from __future__ import annotations

import pytest

from tests.app.admin.drive import run_driver

DRIVER = r"""
import json, re, sys, time
from tests.app.admin.drive import boot, report
from PySide6.QtCore import Qt

app = boot(sys.argv[1], size="1337x3840", lang=sys.argv[3])
adm, k = app.admin, app.kiosk
out = {"band": {}, "drafts": [], "library": [], "data": {}}
app.spin(5.0, lambda: k.exercises and k.engineConnected)
assert app.unlock()

def shown(name):
    return bool(app.find(name))

def pending():
    return dict(adm.pending or {})

# ---------------------------------------------------------------- tower band: shell + every page at the top
PAGES = ("dashboard", "camera", "zone", "library", "courses", "settings", "data", "diagnostics")
for page in PAGES:
    adm.setPage(page)
    app.spin(2.5 if page in ("library", "data", "dashboard") else 1.5)
    out["band"][page] = [t for t in app.targets() if not (400 <= t["cy"] <= 3000)]

# ---------------------------------------------------------------- drafts
c = adm.courses
adm.setPage("courses"); app.spin(1.5)
c.removeItem(0); app.spin(0.3)
d = {"dirty_after_edit": c.dirty}
adm.setPage("dashboard"); app.spin(0.8)
d["page_asks"] = [pending().get("action"), shown("confirmAnswer"), shown("altAnswer"), shown("cancelAnswer")]
info = app.find("cancelAnswer")
app.click(info["x"], info["y"]); app.spin(0.8)          # Cancel: stay, the draft stays
d["cancel"] = [adm.page, c.dirty, pending() == {}, shown("confirmAnswer")]
adm.setPage("courses"); app.spin(1.2)                     # coming back does not reload the draft
d["reenter_keeps"] = c.dirty
adm.lock(); app.spin(0.8)
d["lock_asks"] = [pending().get("action"), adm.unlocked]
info = app.find("altAnswer")
app.click(info["x"], info["y"]); app.spin(1.0)          # Discard: reloaded, then locked
d["discard"] = [c.dirty, adm.unlocked]
app.unlock(); adm.setPage("courses"); app.spin(1.2)
c.removeItem(0); app.spin(0.3)
saved_count = len(c.courses[c.selected]["items"])
adm.leave(); app.spin(0.8)
d["leave_asks"] = [pending().get("action"), k.mode]
adm.resolvePending("save"); app.spin(1.5)               # Save: persisted, then left
d["save"] = [k.mode not in ("admin", "studio"), adm.unlocked]  # (the tour moves on from attract at once)
app.unlock(); adm.setPage("courses"); app.spin(1.5)
d["saved_persists"] = [c.dirty, len(c.courses[c.selected]["items"]) == saved_count]
c.removeItem(0); app.spin(0.3)
adm.openStudio(""); app.spin(0.8)
d["studio_asks"] = [pending().get("action"), k.mode]
adm.resolvePending("cancel"); app.spin(0.5)
d["studio_cancel"] = [k.mode, c.dirty]
adm.resolvePending("cancel")
c.revert(); app.spin(0.3)
# a zone draft survives the idle close and its tile says so
adm.setPage("zone"); app.spin(1.0)
z = adm.zone.draft
adm.zone.drag("far", 0.0, 0.5, z["xMin"], z["xMax"], z["dMin"], z["dMax"]); app.spin(0.3)
adm._last_input = time.monotonic() - 10_000             # nobody touched anything for a long time
app.spin(2.5, lambda: not adm.unlocked)
d["idle_closed"] = [adm.unlocked, k.mode not in ("admin", "studio"), adm.zone.dirty]
app.unlock(); app.spin(1.0)
d["badge"] = [adm.zone.dirty, shown("navUnsaved"), pending() == {}]
adm.setPage("dashboard"); app.spin(0.6)
d["badge_asks"] = pending().get("action")
adm.resolvePending("discard"); app.spin(0.8)
d["badge_discard"] = [adm.page, adm.zone.dirty]
out["drafts"] = d

# ---------------------------------------------------------------- library detail: names, never ids
adm.setPage("library"); app.spin(2.5, lambda: adm.library.items)
DETAIL_JS = r'''(function () {
    function find(it) { if (!it) return null; if (it.objectName === "libraryDetail") return it
        for (let i = 0; i < it.children.length; i++) { const r = find(it.children[i]); if (r) return r } return null }
    const card = find(contentItem), out = []
    function walk(it) { if (!it || !it.visible) return
        if (typeof it.text === "string" && it.truncated !== undefined && it.text.trim()) out.push(it.text.trim())
        for (let i = 0; i < it.children.length; i++) walk(it.children[i]) }
    walk(card)
    return JSON.stringify(out)
})()'''
for item in [i for i in adm.library.items if i.get("builtin")]:
    adm.library.select(item["id"])
    app.spin(1.0, lambda: adm.library.preview.get("goalKey") is not None and adm.library.detail.get("id") == item["id"])
    app.spin(0.3)
    texts = json.loads(app.js(DETAIL_JS))
    pv = adm.library.preview
    raw = f"{pv.get('startKey', '')} → {pv.get('goalKey', '')}"
    bad = [t for t in texts if item["id"] in t or raw in t or re.search(r"\b[a-z]+_[a-z_]+\b", t)]
    out["library"].append({"id": item["id"], "texts": len(texts), "bad": bad})

# ---------------------------------------------------------------- data page: one tap to the wall board
adm.setPage("data"); app.spin(1.5); app.spin(3.0, lambda: adm.data.kpis and app.find("dataSections"))
app.js(r'''(function () {
    function find(it) { if (!it) return null; if (it.objectName === "dataSections") return it
        for (let i = 0; i < it.children.length; i++) { const r = find(it.children[i]); if (r) return r } return null }
    find(contentItem).picked("wall") })()''')
app.spin(1.2)
wall = app.find("wallBoardCard")
out["data"] = {"switch": shown("dataSections"), "wall_top": wall.get("top", -1)}
# the contrast setting applies to the screens at once
adm.settings.setValue("display.contrast", "high"); app.spin(0.5)
out["contrast"] = [app.ctx.shell.contrast, app.ctx.config.get("display.contrast")]
adm.settings.setValue("display.contrast", "normal"); app.spin(0.3)
out["contrast"].append(app.ctx.shell.contrast)
app.close()
report(out)
"""


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_admin_area_on_the_tower(tmp_path, lang):
    r = run_driver(DRIVER, tmp_path, lang, timeout=240)
    # tower ergonomics
    for page, outside in r["band"].items():
        assert outside == [], (page, outside)
    # drafts
    d = r["drafts"]
    assert d["dirty_after_edit"]
    assert d["page_asks"] == ["page", True, True, True], d
    assert d["cancel"] == ["courses", True, True, False], d
    assert d["reenter_keeps"], d
    assert d["lock_asks"] == ["lock", True], d
    assert d["discard"] == [False, False], d
    assert d["leave_asks"] == ["leave", "admin"], d
    assert d["save"] == [True, False], d
    assert d["saved_persists"] == [False, True], d
    assert d["studio_asks"] == ["studio", "admin"] and d["studio_cancel"] == ["admin", True], d
    assert d["idle_closed"] == [False, True, True], d
    assert d["badge"] == [True, True, True], d
    assert d["badge_asks"] == "page" and d["badge_discard"] == ["dashboard", False], d
    # library detail: no file or key-pose ids
    assert len(r["library"]) >= 18, len(r["library"])
    assert all(x["texts"] > 3 and not x["bad"] for x in r["library"]), [x for x in r["library"] if x["bad"]]
    # data page: the wall board within reach after one tap
    assert r["data"]["switch"] and 400 <= r["data"]["wall_top"] <= 2600, r["data"]
    assert r["contrast"] == ["high", "high", "normal"], r["contrast"]
    assert r["qt_warnings"] == [], r["qt_warnings"]


def test_dashboard_and_data_page_do_not_share_a_latency_label():
    """The dashboard's per-frame processing time (p95) is not the KPI 'response latency' of the Data page."""
    import json
    from pathlib import Path

    from posekiosk.app.i18n import flatten

    root = Path(__file__).resolve().parents[3] / "posekiosk" / "app" / "admin" / "i18n"
    for lang in ("ko", "en"):
        cat = flatten(json.loads((root / f"{lang}.json").read_text(encoding="utf-8")))
        dash, kpi = cat["admin.dash.latency"], cat["admin.data.kpi.latency_ms"]
        assert dash != kpi and kpi not in dash and dash.split(" (")[0] not in kpi, (dash, kpi)
        assert cat["admin.dash.latency_target"] != cat.get("admin.data.target", "")
