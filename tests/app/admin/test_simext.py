"""The simulated engine answers the admin commands like the engine: calibration with live progress and a real
estimate, zone, camera, recording with its time limit, library reload with a fresh hello."""
from __future__ import annotations

import json

import pytest

from posekiosk.app.sim import SimOptions, SimulatedEngine
from posekiosk.core import protocol
from posekiosk.core.paths import Paths, get_paths, set_paths


@pytest.fixture()
def sim(tmp_path):
    before = get_paths()
    set_paths(Paths.resolve(tmp_path / "data"))
    engine = SimulatedEngine(SimOptions(scenario="course", use_ring=False, render=False, seed=3))
    yield engine
    set_paths(before)


def ask(sim, cmd, args, msg_id=1):
    out = sim.handle_command(protocol.command(cmd, args, msg_id))
    kind, fields, _ = protocol.decode(out[0])
    assert kind == protocol.MSG_REPLY and fields["id"] == msg_id
    return fields


def run(sim, frames):
    events, hellos, status = [], [], []
    for _ in range(frames):
        msgs, _frame = sim.step()
        for m in msgs:
            kind, fields, _ = protocol.decode(m)
            if kind == protocol.MSG_EVENT:
                events.append(fields)
            elif kind == protocol.MSG_HELLO:
                hellos.append(fields)
            elif kind == protocol.MSG_STATUS:
                status.append(fields)
    return events, hellos, status


def test_calibration_collects_samples_and_estimates_the_camera(sim):
    run(sim, 30)  # the visitor is placed and seen
    assert ask(sim, "calibrate_camera", {"action": "start"})["ok"]
    events, _, _ = run(sim, 30 * 32)  # 32 simulated seconds: the visitor walks near, far and to the sides
    progress = [e["data"] for e in events if e["kind"] == "calibration_progress"]
    assert len(progress) > 20
    last = progress[-1]
    assert last["samples"] >= last["needed"] and last["size_ratio"] > 1.2 and last["ready"]
    reply = ask(sim, "calibrate_camera", {"action": "apply", "known_stature_m": None}, 2)
    assert reply["ok"], reply
    cam, diag = reply["data"]["camera"], reply["data"]["diagnostics"]
    assert cam["calibrated"] and abs(cam["pitch_deg"] - 20.0) < 4.0
    assert diag["success"] and diag["rms_px"] < 5.0 and "covariance" not in diag
    json.dumps(reply)
    _, hellos, _ = run(sim, 2)
    assert hellos and hellos[0]["camera"]["calibrated"]  # the engine announces its new camera
    assert ask(sim, "calibrate_camera", {"action": "reset"}, 3)["data"]["camera"]["calibrated"] is False
    assert not ask(sim, "calibrate_camera", {"action": "apply"}, 4)["ok"]  # nothing collected any more


def test_an_apply_with_too_few_samples_is_not_applied(sim):
    """Like the engine: a failed estimate (the prior camera) is neither stored nor used; the reply says applied:
    false and the camera stays as it was."""
    run(sim, 30)
    assert ask(sim, "calibrate_camera", {"action": "start"})["ok"]
    run(sim, 10)  # a third of a second: at most one sample
    reply = ask(sim, "calibrate_camera", {"action": "apply"}, 2)
    assert reply["ok"], reply
    data = reply["data"]
    assert data["applied"] is False and data["diagnostics"]["success"] is False
    assert data["camera"]["calibrated"] is False
    json.dumps(reply)
    _, hellos, _ = run(sim, 2)
    assert not hellos  # nothing new to announce
    from posekiosk.app.admin.calibration import CalibrationWizard

    wizard = CalibrationWizard()
    wizard.start()
    wizard.on_reply("start", True, {})
    wizard.apply()
    wizard.on_reply("apply", True, data)
    assert wizard.result["verdict"] == "failed" and wizard.result["applied"] is False


def test_zone_camera_and_status(sim):
    # like the engine: z_min / z_max are distances from the kiosk; the simulator keeps world z (negative)
    assert ask(sim, "set_zone", {"x_min": -0.6, "x_max": 0.6, "z_min": 1.5, "z_max": 3.2})["ok"]
    assert sim.opt.zone == (-0.6, 0.6, -3.2, -1.5)
    _, hello, _ = protocol.decode(sim.hello())  # announced the engine's way
    assert hello["zone"] == {"x_min": -0.6, "x_max": 0.6, "z_min": 1.5, "z_max": 3.2}
    # the older world-z spelling is still accepted
    assert ask(sim, "set_zone", {"x_min": -0.5, "x_max": 0.5, "z_min": -3.0, "z_max": -2.0})["ok"]
    assert sim.opt.zone == (-0.5, 0.5, -3.0, -2.0)
    assert not ask(sim, "set_zone", {"x_min": 1, "x_max": 0, "z_min": -3, "z_max": -2})["ok"]
    reply = ask(sim, "set_camera", {"rotation_deg": 90, "controls": {"BacklightCompensation": [1, False]}})
    assert reply["ok"] and reply["data"]["camera"]["width"] == 960
    _, _, status = run(sim, 40)
    cam = status[-1]["camera"]
    assert cam["modes"] and cam["devices"] and cam["rotation_deg"] == 90
    assert cam["controls"]["BacklightCompensation"] == {"value": 1, "auto": False}
    assert not ask(sim, "set_camera", {"rotation_deg": 45})["ok"]


def test_recording_writes_the_stream_and_stops_at_its_limit(sim):
    reply = ask(sim, "record", {"action": "start", "frames": False, "max_seconds": 1.0})
    assert reply["ok"]
    folder = reply["data"]["path"]
    events, _, _ = run(sim, 45)
    stopped = [e for e in events if e["kind"] == "recording_stopped"]
    assert stopped and stopped[0]["data"]["path"] == folder and stopped[0]["data"]["reason"] == "time limit"
    from pathlib import Path

    lines = (Path(folder) / "messages.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) > 20 and json.loads(lines[0])["type"] == "recording"
    assert not list(Path(folder).glob("*.npy"))  # no pixels without explicit permission
    reply = ask(sim, "record", {"action": "start"}, 2)
    assert ask(sim, "record", {"action": "stop"}, 3)["data"]["path"] == reply["data"]["path"]


def test_library_reload_reads_courses_and_resends_hello(sim, tmp_path):
    user = get_paths().user_library_dir
    ids = list(sim.library)
    (user / "courses.json").write_text(json.dumps({"course": ids[:2], "duel": ids[:1], "wall": ids[1:3]}),
                                       encoding="utf-8")
    reply = ask(sim, "reload_library", {})
    assert reply["ok"] and reply["data"]["exercises"] == ids
    _, hellos, _ = run(sim, 2)
    assert hellos[0]["course"] == ids[:2] and hellos[0]["duel"] == ids[:1] and hellos[0]["wall"] == ids[1:3]
    assert hellos[0]["pose"]["selftest"]["landmarks"]["attempts"][0]["ok"]
