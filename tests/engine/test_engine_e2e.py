"""End to end: the real engine in a thread, fed NV12 frames of two people, talked to through the real protocol.

Needs the converted BlazePose models and the reference stills (skipped elsewhere).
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
from posekiosk.core.frames import FrameRing
from posekiosk.perception.imaging import Frame

ROOT = pathlib.Path(__file__).resolve().parents[2]
STILLS = ROOT / "_reference" / "deck_stills"
pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "ov" / "blazepose_detector.xml").exists() or not STILLS.exists(),
    reason="models or reference stills missing",
)


def _composite() -> np.ndarray:
    from PIL import Image

    canvas = np.full((1080, 1920, 3), 230, np.uint8)
    for name, x0 in (("e07_side_bend_c_neutral", 330), ("e05_overhead_elbow_a", 1000)):
        im = Image.open(STILLS / f"{name}.png").convert("RGB").resize((980, 546), Image.BILINEAR)
        canvas[480:1026, x0 : x0 + 520] = np.asarray(im)[:, 180:700]
    rgb = canvas
    yy = (0.257 * rgb[..., 0] + 0.504 * rgb[..., 1] + 0.098 * rgb[..., 2] + 16).astype(np.uint8)
    sub = rgb[::2, ::2].astype(np.float32)
    u = (-0.148 * sub[..., 0] - 0.291 * sub[..., 1] + 0.439 * sub[..., 2] + 128).astype(np.uint8)
    v = (0.439 * sub[..., 0] - 0.368 * sub[..., 1] - 0.071 * sub[..., 2] + 128).astype(np.uint8)
    return np.concatenate((yy.reshape(-1), np.stack((u, v), -1).reshape(-1)))


class StillSource:
    """Delivers the same NV12 image as a 30 fps stream."""

    def __init__(self, data: np.ndarray, w: int = 1920, h: int = 1080) -> None:
        self.data, self.w, self.h = data, w, h
        self.n = 0
        self.t0 = time.monotonic()

    def start(self):
        return self

    def stop(self):
        pass

    def latest(self, after_id: int = 0, timeout: float = 0.5):
        target = self.t0 + (self.n + 1) / 30.0
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(min(delay, timeout))
        self.n += 1
        return Frame("nv12", self.data, self.w, self.h, frame_id=self.n, t_capture_ns=time.monotonic_ns())

    def describe(self):
        return {"ok": True, "device": "stills", "mode": "NV12 1920x1080@30", "fps": 30.0}


@pytest.fixture(scope="module")
def engine_and_client():
    from posekiosk.engine.pipeline import Engine, EngineConfig

    address = rf"\\.\pipe\posekiosk-test-{os.getpid()}-{secrets.token_hex(4)}"
    key = secrets.token_bytes(16)
    data_dir = ROOT / "research" / "tmp" / "engine_test_var"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "calibration.json").unlink(missing_ok=True)
    eng = Engine(EngineConfig(address=address, authkey=key, data_dir=data_dir), source=StillSource(_composite()))
    th = threading.Thread(target=eng.run, daemon=True)
    th.start()
    conn = Client(address, family="AF_PIPE", authkey=key)
    yield eng, conn
    try:
        conn.send_bytes(protocol.command("shutdown", {}, 999))
    except Exception:  # noqa: BLE001
        pass
    th.join(timeout=10)
    conn.close()


def _collect(conn, seconds: float) -> list[tuple[str, dict, dict]]:
    out = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if conn.poll(0.05):
            kind, fields, arrays = protocol.decode(conn.recv_bytes())
            out.append((kind, fields, {k: np.array(v) for k, v in arrays.items()}))
    return out


def test_handshake_frames_ring_and_commands(engine_and_client):
    eng, conn = engine_and_client
    msgs = _collect(conn, 4.0)
    kinds = [m[0] for m in msgs]
    assert "hello" in kinds and "frame" in kinds and "status" in kinds
    hello = next(f for k, f, _ in msgs if k == "hello")
    assert hello["frame_ring"]["format"] == "nv12" and hello["frame_ring"]["image_width"] == 1920
    assert len(hello["landmarks"]) > 30 and len(hello["segments"]) > 10
    frames = [(f, a) for k, f, a in msgs if k == "frame"]
    assert len(frames) > 30  # ~30 fps for ~3 s after start-up
    last_f, last_a = frames[-1]
    assert len(last_f["people"]) == 2, last_f["people"]
    assert last_a["xy"].shape == (2, len(hello["landmarks"]), 2) and last_a["conf"].mean() > 0.5
    # the pixels of a recent frame are in the shared-memory ring under the same id
    ring = FrameRing.attach(hello["frame_ring"]["name"])
    try:
        latest = ring.read_latest()
        assert latest is not None and latest[0].shape == (1620, 1920, 1)
    finally:
        ring.close()
    status = [f for k, f, _ in msgs if k == "status"][-1]
    assert status["fps_pipeline"] > 20 and status["people"]["in_view"] == 2
    # commands round-trip
    conn.send_bytes(protocol.command("ping", {}, 7))
    replies = [f for k, f, _ in _collect(conn, 1.0) if k == "reply"]
    assert any(r["id"] == 7 and r["ok"] for r in replies)


def test_engage_and_run_an_exercise(engine_and_client):
    import sys

    sys.path.insert(0, str(ROOT / "tests"))
    from scoring import helpers

    eng, conn = engine_and_client
    frames = [f for k, f, _ in _collect(conn, 1.0) if k == "frame"]
    track_id = frames[-1]["people"][0]["track_id"]
    conn.send_bytes(protocol.command("engage", {"track_id": track_id}, 11))
    replies = [f for k, f, _ in _collect(conn, 1.0) if k == "reply" and f["id"] == 11]
    assert replies and replies[0]["ok"] and replies[0]["data"]["ok"]
    # inject a hand-built compiled exercise into the engine's library cache
    ex = helpers.arm_raise_hold(hold_s=2.0)
    from posekiosk.engine.library import LibraryEntry

    eng.library.entries[ex.id] = LibraryEntry(ex.id, ROOT, {"id": ex.id}, True)
    eng.library._compiled[(ex.id, eng.library.camera_key(eng.camera_model))] = ex
    conn.send_bytes(protocol.command("start_exercise", {"slot": 0, "exercise_id": ex.id}, 12))
    msgs = _collect(conn, 2.0)
    rep = [f for k, f, _ in msgs if k == "reply" and f["id"] == 12]
    assert rep and rep[0]["ok"], rep
    frames = [(f, a) for k, f, a in msgs if k == "frame" and f["runners"]]
    assert frames, "no runner state arrived"
    f, a = frames[-1]
    r = f["runners"][0]
    assert r["slot"] == 0 and r["exercise_id"] == ex.id and 0.0 <= r["score"] <= 1.0
    assert a["ghost_xy"].shape[0] == 1 and np.isfinite(a["ghost_xy"]).all()
    conn.send_bytes(protocol.command("stop_exercise", {"slot": 0}, 13))
    rep = [f for k, f, _ in _collect(conn, 1.0) if k == "reply" and f["id"] == 13]
    assert rep and rep[0]["ok"] and rep[0]["data"]["summary"] is not None


SIDE_BEND = {
    "schema": "posekiosk.exercise/1", "id": "studio_side_bend", "name": {"ko": "옆구리 늘리기", "en": "Side bend"},
    "keyframes": {
        "neutral": {"pose": {}},
        "bend": {"pose": {"spine": {"lateral": 15}, "chest": {"lateral": 15},
                          "r_shoulder": {"abduction": 160}}},
    },
    "timeline": [{"move": ["neutral", "bend"], "seconds": 2}, {"hold": "bend", "seconds": 3},
                 {"move": ["bend", "neutral"], "seconds": 2}],
    "sides": "alternate",
}


def test_studio_preview_try_it_and_capture(engine_and_client):
    eng, conn = engine_and_client
    # preview: compiled against the engine's camera, with a recommended facing and structured warnings
    conn.send_bytes(protocol.command("preview_exercise", {"exercise": SIDE_BEND}, 21))
    rep = [f for k, f, _ in _collect(conn, 3.0) if k == "reply" and f["id"] == 21]
    assert rep and rep[0]["ok"], rep
    data = rep[0]["data"]
    assert data["compiled"]["id"] == "studio_side_bend" and len(data["compiled"]["legs"]) >= 3
    assert abs(data["compiled"]["facing_deg"]) <= 45  # a side bend is best seen from the front
    assert isinstance(data["warnings"], list)
    # try it: run the unsaved exercise on the engaged player
    conn.send_bytes(protocol.command("start_exercise", {"slot": 0, "exercise": SIDE_BEND}, 22))
    msgs = _collect(conn, 1.5)
    rep = [f for k, f, _ in msgs if k == "reply" and f["id"] == 22]
    assert rep and rep[0]["ok"], rep
    assert any(f["runners"] and f["runners"][0]["exercise_id"] == "studio_side_bend" for k, f, _ in msgs if k == "frame")
    conn.send_bytes(protocol.command("stop_exercise", {"slot": 0}, 23))
    _collect(conn, 0.5)
    # capture: the reply arrives after the ~1 s averaging window, with an editable pose spec
    conn.send_bytes(protocol.command("capture_pose", {"seconds": 1.0}, 24))
    rep = [f for k, f, _ in _collect(conn, 3.0) if k == "reply" and f["id"] == 24]
    assert rep and rep[0]["ok"], rep
    cap = rep[0]["data"]
    assert isinstance(cap["pose"], dict) and cap["frames"] >= 5 and cap["residual"] < 0.08


def _reply(conn, name: str, args: dict, msg_id: int, seconds: float = 1.5) -> dict:
    conn.send_bytes(protocol.command(name, args, msg_id))
    rep = [f for k, f, _ in _collect(conn, seconds) if k == "reply" and f["id"] == msg_id]
    assert rep, f"no reply to {name}"
    assert rep[0]["ok"], rep[0]
    return rep[0].get("data") or {}


def test_duel_engages_two_players_and_release_resets(engine_and_client):
    """The app runs a duel with set_mode "play" + set_players 2; both people must be able to become players."""
    eng, conn = engine_and_client
    _reply(conn, "release_players", {}, 31)
    _reply(conn, "set_mode", {"mode": "play", "screen": "duel"}, 32)
    assert _reply(conn, "set_players", {"count": 2}, 33)["count"] == 2
    people = [f for k, f, _ in _collect(conn, 0.5) if k == "frame"][-1]["people"]
    assert len(people) == 2
    for i, person in enumerate(people):
        assert _reply(conn, "engage", {"track_id": person["track_id"]}, 34 + i)["ok"]
    people = [f for k, f, _ in _collect(conn, 0.5) if k == "frame"][-1]["people"]
    assert sorted(p["slot"] for p in people if p["engaged"]) == [0, 1], people
    _reply(conn, "release_players", {}, 36)
    assert eng.wanted_players == 1
    people = [f for k, f, _ in _collect(conn, 0.5) if k == "frame"][-1]["people"]
    assert not any(p["engaged"] for p in people)


def test_settings_reach_new_runners(engine_and_client):
    eng, conn = engine_and_client
    people = [f for k, f, _ in _collect(conn, 0.5) if k == "frame"][-1]["people"]
    _reply(conn, "engage", {"track_id": people[0]["track_id"]}, 41)
    try:
        assert _reply(conn, "set_config", {"path": "scoring.difficulty_scale", "value": 1.5}, 42)["changed"]
        data = _reply(conn, "start_exercise", {"slot": 0, "exercise": SIDE_BEND,
                                               "options": {"difficulty_scale": 0.5, "adapt_range": False}}, 43)
        assert abs(data["tolerance_scale"] - 0.75) < 1e-6 and data["adapt_range"] is False
        _reply(conn, "stop_exercise", {"slot": 0}, 44)
    finally:
        _reply(conn, "set_config", {"path": "scoring.difficulty_scale", "value": 1.0}, 45)
        _reply(conn, "release_players", {}, 46)


def test_record_stream_and_frames_until_the_time_limit(engine_and_client):
    import json
    import shutil

    eng, conn = engine_and_client
    conn.send_bytes(protocol.command("record", {"action": "start", "frames": True, "frame_every": 10,
                                                "max_seconds": 1.0, "note": "test"}, 51))
    msgs = _collect(conn, 3.5)  # the reply, ~1 s of frames, then the event of the time limit
    rep = [f for k, f, _ in msgs if k == "reply" and f["id"] == 51]
    assert rep and rep[0]["ok"], rep
    data = rep[0]["data"]
    path = pathlib.Path(data["path"])
    try:
        assert data["recording"]["active"] and path.is_dir()
        stopped = [f for k, f, _ in msgs if k == "event" and f["kind"] == "recording_stopped"]
        assert stopped and stopped[0]["data"]["reason"] == "time limit"
        assert eng.recorder is None
        lines = (path / "stream.jsonl").read_text(encoding="utf-8").splitlines()
        frames = [json.loads(s) for s in lines if '"type":"frame"' in s]
        assert len(frames) >= 15 and len(frames[0]["xy"]) == 2
        files = sorted((path / "frames").glob("*.npy"))
        assert 2 <= len(files) <= 5
        assert np.load(files[0]).size == 1920 * 1080 * 3 // 2
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        assert meta["summary"]["frames_written"] == len(files) and meta["note"] == "test"
        assert _reply(conn, "record", {"action": "status"}, 52)["recording"] is None
    finally:
        shutil.rmtree(path, ignore_errors=True)
