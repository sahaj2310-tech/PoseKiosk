"""The dashboard's processors in plain words (models.processor_report) against the real engine's status - the engine
on a fake OpenVINO core whose NPU can fail (tests/engine/test_engine_npu.py) - and the simulator reporting the same
keys: devices per stage, the NPU's state, what the kiosk does about a loss, the reasons in words; the timing card's
nested stages; the engine's NPU loss in the dashboard's health log."""
from __future__ import annotations

import functools
import json

import pytest

from posekiosk.app.admin import I18N_DIR
from posekiosk.app.admin import simext
from posekiosk.app.admin.models import DEGRADED_REASONS, NPU_STATES, degraded_rows, processor_report
from posekiosk.app.i18n import Catalogues
from posekiosk.engine import npu as npu_mod
from tests.engine.test_engine_npu import _run_frames, make_engine  # noqa: F401 - make_engine is a fixture

LANGS = ("ko", "en")
#: Settings of an engine that does not use the NPU (dotted keys, as Config(cli=...) takes them).
NO_NPU = {"perception.devices.detector": ["GPU", "CPU"], "perception.devices.pose": ["GPU", "CPU"]}


def _catalogue() -> Catalogues:
    cat = Catalogues()
    cat.add_directory(I18N_DIR)
    return cat


def _keys(report: dict) -> list[str]:
    keys = [k for k in (report["stateKey"], report["detailKey"]) if k]
    keys += [r["key"] for r in report["reasons"] if r["key"]]
    keys += [f"admin.dash.dev.{s['stage']}" for s in report["stages"]]
    return keys


def _said(report: dict, cat: Catalogues) -> None:
    """Every text the report names exists in both languages, and every placeholder it fills is given."""
    for key in _keys(report):
        for lang in LANGS:
            assert key in cat.tables[lang], (lang, key)
    for lang in LANGS:
        if report["detailKey"]:
            text = cat.tables[lang][report["detailKey"]]
            assert "{" not in text.format_map(dict(report["args"])), text
        for r in report["reasons"]:
            if r["key"]:
                assert "{" not in cat.tables[lang][r["key"]].format_map(dict(r["args"]))


def test_the_engine_on_the_npu_then_after_a_loss_then_quarantined(make_engine):  # noqa: F811
    cat = _catalogue()
    eng, core, _, _ = make_engine()
    _run_frames(eng, 3)
    active = processor_report(eng.status_fields())
    assert active["state"] == "active" and active["tone"] == "ok" and active["known"]
    assert active["detailKey"] == "admin.dash.npu.detail.active" and active["reasons"] == []
    stages = {s["stage"]: s["device"] for s in active["stages"]}
    assert [s["stage"] for s in active["stages"]] == ["detector", "pose", "crop", "standby"]
    assert stages["detector"] == stages["pose"] == "NPU" and stages["standby"].endswith("(fused)")
    _said(active, cat)

    # a loss in the middle of a frame: the standby took over, the engine restarts when idle (loss 1 of 2)
    core.npu.fail_after(1, "timeout")
    _run_frames(eng, 2)
    lost = processor_report(eng.status_fields())
    assert lost["state"] == "lost" and lost["tone"] == "warn" and lost["restartPending"]
    assert lost["detailKey"] == "admin.dash.npu.detail.lost_restart"
    assert lost["args"]["n"] == 1 and lost["args"]["max"] == 2 and lost["args"]["time"] != "-"
    assert {s["stage"]: s["device"] for s in lost["stages"]} == {"detector": "GPU (fused)", "pose": "GPU (fused)"}
    assert [r["key"] for r in lost["reasons"]] == ["admin.dash.reason.npu_lost"]
    assert lost["reasons"][0]["args"]["detail"] and lost["timeouts"] >= 1
    _said(lost, cat)
    eng.ring.close()
    eng.ring = None


def test_the_second_loss_of_a_day_and_the_quarantined_start(make_engine):  # noqa: F811
    cat = _catalogue()
    eng, core, _, _ = make_engine()
    npu_mod.NpuLossBook(eng.data_dir / "run" / npu_mod.STATE_FILE).record("an earlier loss today")
    _run_frames(eng, 2)
    core.npu.fail_after(1, "raise")
    _run_frames(eng, 1)
    second = processor_report(eng.status_fields())
    assert second["detailKey"] == "admin.dash.npu.detail.lost_quarantine" and not second["restartPending"]
    assert second["args"]["n"] == 2 and second["args"]["max"] == 2
    _said(second, cat)
    eng.ring.close()
    eng.ring = None
    from tests.perception.fake_ov import FakeCore

    eng2, _, _, _ = make_engine(FakeCore())
    _run_frames(eng2, 2)
    quarantined = processor_report(eng2.status_fields())
    assert quarantined["state"] == "quarantined" and quarantined["tone"] == "warn"
    assert quarantined["detailKey"] == "admin.dash.npu.detail.quarantined"
    reason = quarantined["reasons"][0]
    assert reason["key"] == "admin.dash.reason.npu_quarantined" and reason["args"]["n"] == 2 and reason["args"]["until"]
    _said(quarantined, cat)


def _without_npu(monkeypatch) -> None:
    """Engines made from now on start both stages on the GPU (``python -m posekiosk.engine`` takes the first device of the
    ``perception.devices.*`` settings into ``EngineConfig``; the test engine is built from ``EngineConfig`` directly)."""
    from posekiosk.engine import pipeline

    config = pipeline.EngineConfig
    monkeypatch.setattr(pipeline, "EngineConfig", functools.partial(config, detector_device="GPU",
                                                                    landmark_device="GPU"))


def test_an_engine_without_the_npu_in_its_settings(make_engine, monkeypatch):  # noqa: F811
    _without_npu(monkeypatch)
    eng, _, _, _ = make_engine(settings=NO_NPU)
    _run_frames(eng, 2)
    report = processor_report(eng.status_fields())
    assert report["state"] == "unused" and report["tone"] == "neutral"
    assert [s["stage"] for s in report["stages"]] == ["detector", "pose"]  # crop and standby only with the NPU
    _said(report, cat=_catalogue())


@pytest.mark.parametrize("state", NPU_STATES)
def test_the_simulator_reports_the_engines_keys(make_engine, monkeypatch, tmp_path, state):  # noqa: F811
    """simext.processors has exactly the keys of the engine's ``devices`` and ``npu`` in each state, and the dashboard
    says the same about both."""
    settings = None
    if state == "unused":
        _without_npu(monkeypatch)
        settings = NO_NPU
    if state == "quarantined":  # two losses today (the book in the engine's data folder): it starts without the NPU
        book = npu_mod.NpuLossBook(tmp_path / "run" / npu_mod.STATE_FILE)
        book.record("loss 1")
        book.record("loss 2")
    eng, core, _, _ = make_engine(settings=settings)
    _run_frames(eng, 2)
    if state == "lost":
        core.npu.fail_after(1, "timeout")
        _run_frames(eng, 2)
    real = eng.status_fields()

    class Sim:
        t, frame_index = 75.0, 2250

    devices, npu = simext.processors(Sim(), state)
    assert sorted(devices) == sorted(real["devices"]) and sorted(npu) == sorted(real["npu"])
    assert isinstance(devices["degraded"], list) and npu["state"] == real["npu"]["state"] == state
    if state == "lost":
        assert sorted(npu["lost"]) == sorted(real["npu"]["lost"])
    ours, theirs = processor_report({"devices": devices, "npu": npu}), processor_report(real)
    for key in ("state", "tone", "stateKey", "detailKey"):
        assert ours[key] == theirs[key], key
    assert [s["stage"] for s in ours["stages"]] == [s["stage"] for s in theirs["stages"]]
    json.dumps([devices, npu])
    if eng.ring is not None:
        eng.ring.close()
        eng.ring = None


def test_the_simulator_stages_the_npu_state_from_its_environment(monkeypatch):
    from posekiosk.app.sim import SimOptions, SimulatedEngine
    from posekiosk.core import protocol

    sim = SimulatedEngine(SimOptions(scenario="course", use_ring=False, render=False, seed=3))
    _, hello, _ = protocol.decode(sim.hello())
    assert hello["pose"]["npu"]["state"] == "active" and hello["pose"]["devices"]["pose"] == "SIM"
    monkeypatch.setenv(simext.NPU_DEMO_ENV, "lost")
    status = None
    for _ in range(40):
        for m in sim.step()[0]:
            kind, fields, _ = protocol.decode(m)
            if kind == protocol.MSG_STATUS:
                status = fields
    assert status is not None and status["npu"]["state"] == "lost" and status["npu"]["restart_pending"]
    assert status["devices"]["pose"] == "SIM (fused)" and status["devices"]["degraded"][0].startswith("npu_lost")
    assert set(status["ms"]) == {"pose", "runners", "publish", "total", "landmarks", "detect"}  # the engine's stages
    monkeypatch.setenv(simext.NPU_DEMO_ENV, "nonsense")
    assert simext.npu_demo_state() == "active"


def test_every_degraded_reason_is_said_in_both_languages():
    cat = _catalogue()
    raw = ["npu_lost: infer timed out after 500 ms (watchdog)", "npu_quarantined: 2 NPU losses in 24 h, until 11-16 04:10",
           "npu_quarantined: something new", "npu_quarantine_over: restart pending",
           "npu_quarantine_over: the NPU is used from the next engine start", "npu_selftest_failed: detector",
           "npu_selftest_failed: pose", "npu_crop_unavailable: detector", "npu_crop_unavailable: pose"]
    rows = degraded_rows(raw[:6]) + degraded_rows(raw[6:])  # (the dashboard lists at most 6)
    assert len(degraded_rows(raw)) == 6
    assert all(r["key"] for r in rows) and len({r["key"] for r in rows}) == len(raw)
    assert set(DEGRADED_REASONS) == {r["text"].split(":")[0] for r in rows}  # every reason the engine gives
    for r in rows:
        for lang in LANGS:
            assert "{" not in cat.tables[lang][r["key"]].format_map(dict(r["args"])), (lang, r)
    other = degraded_rows(["camera_slow: 3 fps", 7])
    assert [(r["key"], r["text"]) for r in other] == [("", "camera_slow: 3 fps"), ("", "7")]
    assert degraded_rows(None) == [] and processor_report({})["state"] == "" and processor_report({})["stages"] == []


def test_the_timing_card_nests_the_network_calls_inside_pose():
    from tests.app import qt_app

    from posekiosk.app.admin.models import DashModel

    qt_app()
    dash = DashModel(None)  # type: ignore[arg-type] - on_status does not use the hub
    dash.on_status({"ms": {"pose": 14.0, "runners": 2.0, "publish": 0.5, "total": 18.0, "landmarks": 9.0,
                           "detect": 3.0, "future": 1.0}, "fps_pipeline": 15.0})
    assert [s["name"] for s in dash.get("stages")] == ["pose", "runners", "publish", "future"]
    assert [s["name"] for s in dash.get("stageParts")] == ["landmarks", "detect"]
    assert dash.get("status")["processors"]["state"] == ""
    cat = _catalogue()
    assert all(f"admin.stage.{n}" in cat.tables[lang] for n in ("pose", "runners", "publish", "landmarks", "detect")
               for lang in LANGS)


def test_a_different_engine_protocol_is_logged_once(caplog):
    """The engine and the simulator announce protocol.PROTOCOL_VERSION; the app warns once per different number."""
    from types import SimpleNamespace

    from posekiosk.app.sim import SimOptions, SimulatedEngine
    from posekiosk.app.state import Kiosk
    from posekiosk.core import protocol

    assert protocol.PROTOCOL_VERSION == 3  # 3: devices.pose (was landmarks), npu (docs/APP_CONTRACT.md 7.E)
    sim = SimulatedEngine(SimOptions(scenario="course", use_ring=False, render=False, seed=3))
    assert protocol.decode(sim.hello())[1]["protocol"] == protocol.PROTOCOL_VERSION
    kiosk = SimpleNamespace()
    with caplog.at_level("WARNING", logger="posekiosk.app.state"):
        for value in (protocol.PROTOCOL_VERSION, 2, 2, 4, None):
            Kiosk._check_protocol(kiosk, value)
    warned = [r.getMessage() for r in caplog.records if "protocol" in r.getMessage()]
    assert len(warned) == 3 and "update the engine" in warned[0] and "update the application" in warned[1]


def test_the_engines_npu_loss_reaches_the_dashboards_health_log(tmp_path):
    """The supervisor's health.log never carries the engine's degraded row (the engine writes it to the database), so
    the dashboard merges the database's degraded rows into the log's tail, newest first."""
    from posekiosk.app.admin import data as D

    log = tmp_path / "log"
    log.mkdir()
    lines = [json.dumps({"t_utc": "2026-11-15T01:00:00.000Z", "component": "engine", "kind": "start"}),
             json.dumps({"t_utc": "2026-11-15T01:30:00.000Z", "component": "engine", "kind": "stop",
                         "reason": "restart requested"})]
    (log / "health.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    class Store:
        def __init__(self) -> None:
            self.asked = []

        def rows(self, table, newest_first=False, limit=None, where=None):
            self.asked.append(where)
            rows = [{"t_utc": "2026-11-15T01:20:00.000Z", "component": "engine", "kind": "degraded",
                     "data": {"reason": "npu_lost", "detail": "infer timed out (watchdog)",
                              "devices": {"pose": "GPU (fused)"}, "restart_when_idle": True}},
                    {"t_utc": "2026-11-15T01:10:00.000Z", "component": "app", "kind": "start", "data": None}]
            return [r for r in rows if not where or all(r.get(k) == v for k, v in where.items())]

    store = Store()
    tail = D.health_tail(log, store, 8)
    assert [(t["component"], t["kind"]) for t in tail] == [("engine", "stop"), ("engine", "degraded"),
                                                          ("engine", "start")]
    assert store.asked == [{"kind": "degraded"}]
    assert tail[1]["bad"] and "GPU (fused)" in tail[1]["detail"] and "restart when idle" in tail[1]["detail"]
    # without the log, the table's rows as before
    assert [t["kind"] for t in D.health_tail(tmp_path / "none", Store(), 8)] == ["degraded", "start"]
