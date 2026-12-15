"""End to end, through the real protocol: calibration progress, pose from a photo, the raised-hand cursor and what
happens to an app's runners when the app goes away.

The engine runs in a thread on ``--replay`` frames (``ReplaySource``) made from the deck stills: two people at one
distance - one standing upright (a still narrowed to 80 %, so that her feet are close enough together for the
calibration's "upright standing" check; every deck still is a wide exercise stance) and one with her hands on her hips.
The photo tests also use the local replay frames ``research/tmp/replay/*.npy`` (NV12, converted to RGB here). Needs the
converted BlazePose models and the stills (skipped elsewhere); nothing here is kept after the tests.
"""
from __future__ import annotations

import os
import pathlib
import secrets
import threading
import time
from multiprocessing.connection import Client

import numpy as np
import pytest

from posekiosk.core import protocol

ROOT = pathlib.Path(__file__).resolve().parents[2]
STILLS = ROOT / "_reference" / "deck_stills"
REPLAY = ROOT / "research" / "tmp" / "replay"
pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "ov" / "blazepose_detector.xml").exists() or not STILLS.exists(),
    reason="models or reference stills missing",
)
#: (still, left edge in the 1920 x 1080 frame, horizontal squeeze): both 546 px tall, i.e. at one distance
PEOPLE = (("e05_overhead_elbow_a", 450, 0.8), ("e07_side_bend_c_neutral", 1350, 1.0))
SIDE_BEND = {
    "schema": "posekiosk.exercise/1", "id": "services_side_bend", "name": {"ko": "옆구리 늘리기", "en": "Side bend"},
    "keyframes": {"neutral": {"pose": {}}, "bend": {"pose": {"spine": {"lateral": 15}, "chest": {"lateral": 15},
                                                              "r_shoulder": {"abduction": 160}}}},
    "timeline": [{"move": ["neutral", "bend"], "seconds": 2}, {"hold": "bend", "seconds": 30},
                 {"move": ["bend", "neutral"], "seconds": 2}],
    "sides": "alternate",
}


def to_nv12(rgb: np.ndarray) -> np.ndarray:
    yy = (0.257 * rgb[..., 0] + 0.504 * rgb[..., 1] + 0.098 * rgb[..., 2] + 16).astype(np.uint8)
    sub = rgb[::2, ::2].astype(np.float32)
    u = (-0.148 * sub[..., 0] - 0.291 * sub[..., 1] + 0.439 * sub[..., 2] + 128).astype(np.uint8)
    v = (0.439 * sub[..., 0] - 0.368 * sub[..., 1] - 0.071 * sub[..., 2] + 128).astype(np.uint8)
    return np.concatenate((yy.reshape(-1), np.stack((u, v), -1).reshape(-1)))


def nv12_to_rgb(data: np.ndarray, width: int = 1920, height: int = 1080) -> np.ndarray:
    """BT.601 limited range, as posekiosk.perception.imaging (chroma repeated to full size)."""
    d = np.asarray(data, dtype=np.uint8).reshape(-1)
    y = d[: width * height].reshape(height, width).astype(np.float32)
    uv = d[width * height :].reshape(height // 2, width // 2, 2).astype(np.float32)
    u = np.repeat(np.repeat(uv[..., 0], 2, 0), 2, 1) - 128.0
    v = np.repeat(np.repeat(uv[..., 1], 2, 0), 2, 1) - 128.0
    yy = (y - 16.0) * 1.164383
    rgb = np.stack((yy + 1.596027 * v, yy - 0.391762 * u - 0.812968 * v, yy + 2.017232 * u), -1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def compose() -> np.ndarray:
    from PIL import Image

    canvas = np.full((1080, 1920, 3), 228, np.uint8)
    for name, x0, squeeze in PEOPLE:
        width = int(round(980 * squeeze))
        image = np.asarray(Image.open(STILLS / f"{name}.png").convert("RGB").resize((width, 546), Image.BILINEAR))
        c0 = (width - 520) // 2 if squeeze < 1.0 else 180
        canvas[480:1026, x0 : x0 + 520] = image[:, c0 : c0 + 520]
    return to_nv12(canvas)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    from posekiosk.engine.pipeline import Engine, EngineConfig
    from posekiosk.engine.sources import ReplaySource

    folder = tmp_path_factory.mktemp("services")
    np.save(folder / "two_people.npy", compose())
    address = rf"\\.\pipe\posekiosk-services-{os.getpid()}-{secrets.token_hex(4)}"
    key = secrets.token_bytes(16)
    data_dir = folder / "var"
    data_dir.mkdir()
    eng = Engine(EngineConfig(address=address, authkey=key, data_dir=data_dir),
                 source=ReplaySource([folder / "two_people.npy"], 1920, 1080))
    th = threading.Thread(target=eng.run, daemon=True)
    th.start()
    yield eng, address, key
    try:
        conn = Client(address, family="AF_PIPE", authkey=key)
        conn.send_bytes(protocol.command("shutdown", {}, 999))
        end = time.monotonic() + 10.0
        while th.is_alive() and time.monotonic() < end:  # keep reading: the engine says hello to a new client
            if conn.poll(0.05):
                conn.recv_bytes()
        conn.close()
    except Exception:  # noqa: BLE001
        eng._stop = True
    th.join(timeout=10)


def connect(address: str, key: bytes):
    return Client(address, family="AF_PIPE", authkey=key)


def collect(conn, seconds: float) -> list[tuple[str, dict]]:
    out = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if conn.poll(0.05):
            kind, fields, _ = protocol.decode(conn.recv_bytes())
            out.append((kind, fields))
    return out


def request(conn, name: str, args: dict, msg_id: int, arrays: dict | None = None, seconds: float = 8.0):
    """Send a command; (reply, everything received meanwhile)."""
    conn.send_bytes(protocol.command(name, args, msg_id, arrays=arrays))
    seen = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if conn.poll(0.05):
            kind, fields, _ = protocol.decode(conn.recv_bytes())
            seen.append((kind, fields))
            if kind == protocol.MSG_REPLY and fields.get("id") == msg_id:
                return fields, seen
    raise AssertionError(f"no reply to {name}")


def frames(msgs) -> list[dict]:
    return [f for k, f in msgs if k == protocol.MSG_FRAME]


# --------------------------------------------------------------------------------------------- calibration progress
def test_calibration_reports_progress_while_people_stand_still(engine):
    eng, address, key = engine
    conn = connect(address, key)
    try:
        people = frames(collect(conn, 3.0))[-1]["people"]
        assert len(people) == 2, people
        reply, _ = request(conn, "calibrate_camera", {"action": "start"}, 1)
        assert reply["ok"]
        msgs = collect(conn, 3.0)
        progress = [f["data"] for k, f in msgs if k == protocol.MSG_EVENT and f["kind"] == "calibration_progress"]
        assert len(progress) >= 4  # about twice a second, plus one per accepted sample
        assert set(progress[0]) == {"samples", "needed", "persons", "size_ratio", "target_ratio", "lateral_span",
                                    "depth_bins", "ready"}
        assert progress[0]["samples"] == 0  # stillness needs two looks
        last = progress[-1]
        # one sample for the upright person standing still (the hands-on-hips stance is too wide to count), at one
        # distance: the samples grow, but the depth spread - and so readiness - does not come
        assert 1 <= last["samples"] <= 2 and last["persons"] == 1, progress
        assert (last["needed"], last["target_ratio"]) == (6, 1.3)
        assert last["size_ratio"] < 1.05 and last["ready"] is False and last["depth_bins"] >= 1
        assert 0.0 <= last["lateral_span"] <= 1.0
        # the wizard takes the result from the reply: apply answers with the camera and the diagnostics. One person at
        # one distance cannot calibrate: the engine says so in plain numbers (no NaN in the reply) and keeps its camera
        reply, seen = request(conn, "calibrate_camera", {"action": "apply"}, 2, seconds=20.0)
        assert reply["ok"], reply
        data = reply["data"]
        assert isinstance(data["camera"], dict) and data["diagnostics"]["success"] is False and data["applied"] is False
        assert not eng.camera_model.calibrated and not (eng.data_dir / "calibration.json").exists()
        from posekiosk.app.admin.calibration import CalibrationWizard

        wizard = CalibrationWizard()
        wizard.start()
        wizard.on_reply("start", True, {})
        for event in progress:
            wizard.on_event("calibration_progress", event)
        assert wizard.progress.samples == last["samples"] and wizard.progress_supported
        assert wizard.apply() == ("calibrate_camera", {"action": "apply"})
        wizard.on_reply("apply", True, data)
        assert wizard.stage == "result" and wizard.result["verdict"] == "failed"
        after = seen + collect(conn, 1.2)
        kinds = [f["kind"] for k, f in after if k == protocol.MSG_EVENT]
        assert "calibration_done" not in kinds
        assert kinds.count("calibration_progress") <= 1  # collecting stopped with apply
        assert request(conn, "calibrate_camera", {"action": "reset"}, 3)[0]["ok"]
    finally:
        conn.close()


# -------------------------------------------------------------------------------------------------- hand cursor
def test_hands_resting_on_the_hips_do_not_point(engine):
    eng, address, key = engine
    conn = connect(address, key)
    try:
        got = frames(collect(conn, 2.0))
        assert got
        for f in got:
            right = max(f["people"], key=lambda p: p["bbox"][0])  # the side-bend still: hands on the hips
            assert right["hand_cursor"]["active"] is False
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------- pose from a photo
def _photo(name: str) -> np.ndarray:
    path = REPLAY / f"{name}.npy"
    if not path.exists():
        pytest.skip(f"{path} is a local replay frame and not present here")
    return nv12_to_rgb(np.load(path))


def test_pose_from_a_photo_of_one_person(engine):
    eng, address, key = engine
    photo = _photo("one_person")  # the side-bend still at kiosk distance, on a light grey wall
    conn = connect(address, key)
    try:
        reply, _ = request(conn, "pose_from_image", {}, 11, {"image": photo})
        assert reply["ok"], reply
        data = reply["data"]
        assert data["people"] == 1 and isinstance(data["pose"], dict) and data["pose"]
        assert 0.0 < data["quality"] <= 1.0 and 0.0 < data["residual"] < 0.15
        assert not any(w["code"] in ("no_person", "several_people") for w in data["warnings"])
        x0, y0, x1, y1 = data["box"]
        assert 880 < x0 < x1 < 1140 and 580 < y0 < y1 < 1040  # around the person (the still sits at x 700-1220)
        assert data["ms"] < 3000  # bounded: one detection, one landmark pass, one fit
        # a mirrored selfie: flipped before the models see it, the box given back in the photo's own coordinates
        selfie = np.ascontiguousarray(photo[:, ::-1])
        mirrored, _ = request(conn, "pose_from_image", {"mirror": True}, 12, {"image": selfie})
        assert mirrored["ok"] and mirrored["data"]["people"] == 1
        mx0, _, mx1, _ = mirrored["data"]["box"]
        assert abs((1920 - mx1) - x0) < 25 and abs((1920 - mx0) - x1) < 25
        # the engine kept streaming
        assert frames(collect(conn, 0.5))
    finally:
        conn.close()


def test_pose_from_a_photo_of_two_people_uses_the_more_prominent(engine):
    eng, address, key = engine
    photo = _photo("two_people")
    conn = connect(address, key)
    try:
        reply, _ = request(conn, "pose_from_image", {}, 21, {"image": photo})
        assert reply["ok"], reply
        data = reply["data"]
        assert data["people"] == 2 and isinstance(data["pose"], dict)
        assert data["warnings"][0]["code"] == "several_people"
        assert "2" in data["warnings"][0]["ko"] and "2" in data["warnings"][0]["en"]
        assert data["box"][2] < 960  # the larger person, on the left
    finally:
        conn.close()


def test_pose_from_an_image_without_a_person_and_from_bad_images(engine):
    eng, address, key = engine
    conn = connect(address, key)
    try:
        wall = np.random.default_rng(5).integers(150, 210, size=(720, 1280, 3), dtype=np.uint8)
        reply, _ = request(conn, "pose_from_image", {}, 31, {"image": wall})
        assert reply["ok"]
        data = reply["data"]
        assert data["people"] == 0 and data["pose"] is None and data["residual"] is None and data["box"] is None
        assert [w["code"] for w in data["warnings"]] == ["no_person"] and data["warnings"][0]["ko"]
        for msg_id, arrays, words in ((32, {"image": np.zeros((10, protocol.MAX_IMAGE_SIDE + 1, 3), np.uint8)}, "1920"),
                                      (33, {"image": np.zeros((64, 64, 3), np.float32)}, "uint8"),
                                      (34, {"image": np.zeros((64, 64), np.uint8)}, "H x W x 3"),
                                      (35, None, "needs an array")):
            reply, _ = request(conn, "pose_from_image", {}, msg_id, arrays)
            assert not reply["ok"] and words in reply["error"], reply
    finally:
        conn.close()


# ----------------------------------------------------------------------------------------- the app goes away
def test_runners_end_when_the_app_is_gone_but_players_stay_engaged(engine):
    from posekiosk.engine.pipeline import APP_GONE_S

    eng, address, key = engine
    a = connect(address, key)
    people = frames(collect(a, 1.0))[-1]["people"]
    track_id = min(people, key=lambda p: p["bbox"][0])["track_id"]
    request(a, "release_players", {}, 41)
    assert request(a, "engage", {"track_id": track_id}, 42)[0]["data"]["ok"]
    reply, _ = request(a, "start_exercise", {"slot": 0, "exercise": SIDE_BEND}, 43)
    assert reply["ok"], reply
    assert any(f["runners"] for f in frames(collect(a, 1.0)))
    # a blip: the same app is back within APP_GONE_S - nothing it started is lost
    a.close()
    time.sleep(0.3)
    b = connect(address, key)
    msgs = collect(b, 1.5)
    assert any(k == protocol.MSG_HELLO for k, _ in msgs)
    assert frames(msgs)[-1]["runners"] and 0 in eng.runners
    # gone for good (a crash, a restart): after APP_GONE_S the runner stops; the player stays engaged
    b.close()
    time.sleep(APP_GONE_S + 1.0)
    assert not eng.runners
    assert [t.id for t in eng.tracker.players()] == [track_id]
    # the next app's first frames show the engaged player and no runner (so it resumes cleanly at the menu)
    c = connect(address, key)
    try:
        msgs = collect(c, 1.5)
        assert any(k == protocol.MSG_HELLO for k, _ in msgs)
        last = frames(msgs)[-1]
        assert last["runners"] == []
        assert [p["track_id"] for p in last["people"] if p["engaged"]] == [track_id]
        assert request(c, "release_players", {}, 44)[0]["ok"]
    finally:
        c.close()
