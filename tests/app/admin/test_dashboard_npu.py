"""The dashboard's processors card in the real application (headless, simulator) while the simulator stages an NPU
fallback (POSEKIOSK_SIM_NPU): the state badge, the sentence and every reason are on screen in the visitor's language,
the stage lines name the processors, and not a single Qt / QML warning is printed."""
from __future__ import annotations

import pytest

from tests.app.admin.drive import run_driver

DRIVER = r"""
import json, sys
from tests.app.admin.drive import boot, report

lang = sys.argv[3]
app = boot(sys.argv[1], sim="tour", size="1337x3840", lang=lang)
adm = app.admin
app.spin(4.0, lambda: app.kiosk.exercises)
ok = app.unlock()
adm.setPage("dashboard")
app.spin(6.0, lambda: (adm.dash.get("status").get("processors") or {}).get("state"))
app.spin(1.5)
TEXTS = r'''(function () {
    const out = []
    function walk(it, op) {
        if (!it || !it.visible) return
        op *= it.opacity
        if (op < 0.05) return
        if (typeof it.text === "string" && it.truncated !== undefined && it.text.trim().length) out.push(it.text.trim())
        for (let i = 0; i < it.children.length; i++) walk(it.children[i], op)
    }
    walk(contentItem, 1.0)
    return JSON.stringify(out)
})()'''
texts = json.loads(app.js(TEXTS))
proc = dict(adm.dash.get("status").get("processors") or {})
report({"unlocked": ok, "texts": texts, "state": proc.get("state"), "detail": proc.get("detailKey"),
        "stages": [[s["stage"], s["device"]] for s in proc.get("stages") or []]})
"""

CASES = {
    ("lost", "en"): ["Processors (NPU and graphics)", "Graphics took over", "The NPU stopped answering at",
                     "Why the NPU stopped: infer timed out", "Finding people", "Body points"],
    ("quarantined", "ko"): ["프로세서 (NPU와 그래픽)", "NPU 쉬는 중", "24시간 안에 NPU 문제가 2번 있어서",
                            "24시간 안에 2번 문제가 있어 NPU 쉬는 중", "사람 찾기", "관절점"],
    ("unused", "en"): ["NPU not in use", "The person detector failed its start-up check on the NPU",
                       "The body-point network failed its start-up check on the NPU"],
}


@pytest.mark.parametrize("state,lang", list(CASES), ids=[f"{s}-{lang}" for s, lang in CASES])
def test_the_dashboard_says_the_npu_fallback_in_words(tmp_path, monkeypatch, state, lang):
    monkeypatch.setenv("POSEKIOSK_SIM_NPU", state)
    rep = run_driver(DRIVER, tmp_path, lang)
    assert rep["unlocked"] and rep["state"] == state
    assert rep["qt_warnings"] == [], rep["qt_warnings"]
    shown = "\n".join(rep["texts"])
    missing = [t for t in CASES[(state, lang)] if t not in shown]
    assert missing == [], (missing, rep["texts"])
    assert [s for s, _ in rep["stages"]] == ["detector", "pose"]  # no crop / standby lines without the NPU
    assert all(d == "SIM (fused)" for _, d in rep["stages"])
    if lang == "en":
        import re

        assert not [t for t in rep["texts"] if re.search("[가-힣]", t) and "한국어" not in t]
