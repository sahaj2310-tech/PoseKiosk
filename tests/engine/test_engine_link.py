"""The engine's side of the app link without models: commands that carry arrays, the size limit, the receiver thread
(a large command while the engine streams frames must not dead-lock), connection numbers, what the engine stops
when the app goes away, and the photo's mannequin fit answered from a worker thread (posekiosk.engine.server,
posekiosk.engine.pipeline)."""
from __future__ import annotations

import os
import secrets
import threading
import time
import types
from multiprocessing.connection import Client

import numpy as np
import pytest

from posekiosk.core import protocol
from posekiosk.engine.pipeline import APP_GONE_S, Engine
from posekiosk.engine.server import EngineServer


# ------------------------------------------------------------------------------------------------------- protocol
def test_commands_carry_arrays_and_respect_the_size_limit():
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    kind, fields, arrays = protocol.decode(protocol.command("pose_from_image", {"mirror": True}, 9, {"image": image}))
    assert kind == protocol.MSG_COMMAND and fields == {"id": 9, "cmd": "pose_from_image", "args": {"mirror": True}}
    assert np.array_equal(arrays["image"], image) and arrays["image"].dtype == np.uint8
    assert protocol.decode(protocol.command("ping", {}, 1))[2] == {}  # plain commands are unchanged
    # the largest photo the engine takes stays well below the limit; anything above the limit is refused at once
    largest = protocol.MAX_IMAGE_SIDE * protocol.MAX_IMAGE_SIDE * 3
    assert largest < 0.4 * protocol.MAX_COMMAND_BYTES
    with pytest.raises(ValueError, match="at most"):
        protocol.command("pose_from_image", {}, 2, {"image": np.zeros(protocol.MAX_COMMAND_BYTES + 1, np.uint8)})
    assert "pose_from_image" in protocol.COMMANDS and "calibration_progress" in protocol.EVENT_FIELDS


# --------------------------------------------------------------------------------------------------------- server
def _server() -> tuple[EngineServer, str, bytes]:
    address = rf"\\.\pipe\posekiosk-link-test-{os.getpid()}-{secrets.token_hex(4)}"
    key = secrets.token_bytes(12)
    return EngineServer(address, key), address, key


def _wait(cond, seconds: float = 3.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


def test_server_queues_commands_with_their_arrays_and_numbers_connections():
    srv, address, key = _server()
    try:
        a = Client(address, family="AF_PIPE", authkey=key)
        assert _wait(lambda: srv.connected and srv.generation == 1)
        assert srv.last_gap_s is None and srv.lost_at is None
        image = np.full((8, 8, 3), 7, np.uint8)
        a.send_bytes(protocol.command("pose_from_image", {}, 1, {"image": image}))
        a.send_bytes(protocol.command("ping", {}, 2))
        got: list[dict] = []
        assert _wait(lambda: got.extend(srv.poll_commands()) or len(got) == 2)
        assert got[0]["cmd"] == "pose_from_image" and np.array_equal(got[0]["arrays"]["image"], image)
        assert got[1] == {"id": 2, "cmd": "ping", "args": {}, "connection": 1}  # no "arrays" key without arrays
        a.close()
        assert _wait(lambda: not srv.connected and srv.lost_at is not None)  # the receiver noticed at once
        time.sleep(0.3)
        b = Client(address, family="AF_PIPE", authkey=key)
        assert _wait(lambda: srv.connected and srv.generation == 2)
        assert srv.last_gap_s is not None and 0.25 <= srv.last_gap_s < 3.0 and srv.lost_at is None
        b.close()
    finally:
        srv.close()


def test_commands_and_replies_of_a_replaced_connection_never_reach_the_new_client():
    srv, address, key = _server()
    try:
        a = Client(address, family="AF_PIPE", authkey=key)
        assert _wait(lambda: srv.generation == 1)
        a.send_bytes(protocol.command("capture_pose", {}, 41))
        a.send_bytes(protocol.command("ping", {}, 42))
        assert _wait(lambda: srv.received == 2)
        first = srv.poll_commands(limit=1, generation=1)  # the engine is busy with a's first command ...
        assert [c["cmd"] for c in first] == ["capture_pose"] and first[0]["connection"] == 1
        b = Client(address, family="AF_PIPE", authkey=key)  # ... when a restarted app connects (ids start again)
        assert _wait(lambda: srv.generation == 2)
        b.send_bytes(protocol.command("set_mode", {"mode": "attract"}, 41))
        assert _wait(lambda: srv.received == 3)
        # the reply to a's command must not reach b, which used id 41 for something else
        assert not srv.send(protocol.reply(41, True, {"pose": {}}), connection=first[0]["connection"])
        assert srv.stale == 1 and not b.poll(0.2)
        got = srv.poll_commands(generation=2)  # the engine has taken note of the new connection
        assert [(c["cmd"], c["connection"]) for c in got] == [("set_mode", 2)]  # a's queued ping was dropped
        assert srv.send(protocol.reply(41, True, {}), connection=2) and b.poll(1.0)
        b.close()
        a.close()
    finally:
        srv.close()


def test_garbage_is_dropped_and_the_next_command_still_arrives():
    import json
    import struct

    srv, address, key = _server()
    try:
        a = Client(address, family="AF_PIPE", authkey=key)
        assert _wait(lambda: srv.connected)
        head = json.dumps("not an object").encode()
        a.send_bytes(b"\x05\x00")  # too short
        a.send_bytes(struct.pack("<I", len(head)) + head)  # a header that is not an object
        a.send_bytes(protocol.command("ping", {}, 3))
        got: list[dict] = []
        assert _wait(lambda: got.extend(srv.poll_commands()) or len(got) == 1)
        assert got[0]["cmd"] == "ping" and srv.rejected == 2 and srv.connected
        a.close()
    finally:
        srv.close()


def test_an_oversized_message_costs_the_client_its_connection():
    srv, address, key = _server()
    try:
        a = Client(address, family="AF_PIPE", authkey=key)
        assert _wait(lambda: srv.connected)
        try:
            a.send_bytes(b"\0" * (protocol.MAX_COMMAND_BYTES + 1024))
        except OSError:
            pass  # the engine may close the pipe before the writer has finished
        assert _wait(lambda: not srv.connected and srv.rejected == 1, 10.0)
        assert srv.poll_commands() == []
        a.close()
    finally:
        srv.close()


def test_a_large_command_while_the_engine_streams_frames_does_not_deadlock():
    """The app's link sends and reads on one thread; the engine sends frames from its loop. Before the receiver thread a
    multi-megabyte command (a photo) and frame messages of a few kilobytes blocked both sides for ever."""
    srv, address, key = _server()
    stop = threading.Event()
    seen: list[str] = []

    def engine_loop() -> None:  # like Engine.run: poll commands, then send a frame
        n = 0
        while not stop.is_set():
            seen.extend(c["cmd"] for c in srv.poll_commands())
            time.sleep(0.03)
            srv.send_msg(protocol.MSG_FRAME, {"frame_id": n}, {"xy": np.zeros(15000, np.float32)})  # 60 KB
            n += 1

    loop = threading.Thread(target=engine_loop, daemon=True)
    try:
        conn = Client(address, family="AF_PIPE", authkey=key)
        loop.start()
        photo = protocol.command("pose_from_image", {}, 1, {"image": np.zeros((1920, 1920, 3), np.uint8)})
        outbox = [photo]
        done = threading.Event()

        def app_link() -> None:  # like EngineLink._serve: send the outbox, then read, on one thread
            t_end = time.monotonic() + 5.0
            time.sleep(0.5)
            try:
                while time.monotonic() < t_end and not done.is_set():
                    while outbox:
                        conn.send_bytes(outbox.pop())
                    if conn.poll(0.02):
                        while conn.poll(0):
                            conn.recv_bytes()
                    if "pose_from_image" in seen:
                        done.set()
            except (OSError, EOFError):
                pass  # the pipe was closed under a dead-locked link (the test then fails)

        app = threading.Thread(target=app_link, daemon=True)
        app.start()
        ok = done.wait(8.0)
        app.join(2.0)
        conn.close()  # also frees both ends of a dead-locked pipe, so a regression fails instead of hanging
        assert ok, "the photo command did not reach the engine: the link is dead-locked"
    finally:
        stop.set()
        loop.join(2.0)
        srv.close()


# ------------------------------------------------------------------------------------------------------- the link
def test_the_app_link_sends_arrays_with_a_command():
    from posekiosk.app.link import EngineLink

    link = EngineLink()
    link._connected = True  # as after a connection (no pipe needed to build and queue a command)
    image = np.full((4, 5, 3), 9, np.uint8)
    msg_id = link.send("pose_from_image", {"mirror": False}, arrays={"image": image})
    assert msg_id > 0
    kind, fields, arrays = protocol.decode(link._outbox.popleft())
    assert fields["cmd"] == "pose_from_image" and fields["id"] == msg_id and np.array_equal(arrays["image"], image)
    assert link.send("ping") > 0 and protocol.decode(link._outbox.popleft())[2] == {}  # the old call still works
    too_big = np.zeros(protocol.MAX_COMMAND_BYTES, np.uint8)
    assert link.send("pose_from_image", {}, arrays={"image": too_big}) == -1 and not link._outbox


# ------------------------------------------------------------------------------------- what the app leaves behind
class _Server:
    def __init__(self) -> None:
        self.generation = 1
        self.connected = True
        self.lost_at: float | None = None
        self.last_gap_s: float | None = None

    def lose(self, at: float) -> None:
        self.connected, self.lost_at = False, at

    def reconnect(self, gap: float) -> None:
        self.generation += 1
        self.connected, self.lost_at, self.last_gap_s = True, None, gap


def _engine() -> Engine:
    eng = Engine.__new__(Engine)  # no models, no camera: only the link bookkeeping
    eng.server = _Server()
    eng.tracker = types.SimpleNamespace(players=lambda: [object()])  # one engaged player
    eng.runners = {0: types.SimpleNamespace(exercise=types.SimpleNamespace(id="neck_side_tilt"))}
    eng.identifiers = {1: object()}
    eng._captures = [{"cmd": {"id": 5}}]
    eng._calibrating, eng._calib = True, object()
    eng._link_generation = 0
    eng._app_gone_handled = False
    eng._watch_link(0.0)  # the first connection
    return eng


def test_what_the_app_started_ends_once_it_has_been_gone_for_a_while():
    eng = _engine()
    eng.server.lose(at=10.0)
    eng._watch_link(10.0 + APP_GONE_S - 0.1)
    assert eng.runners and eng.identifiers and eng._calibrating  # a blip: nothing happens yet
    eng._watch_link(10.0 + APP_GONE_S + 0.1)
    assert not eng.runners and not eng.identifiers and not eng._calibrating and eng._calib is None
    assert eng._captures == [] and eng._app_gone_handled
    eng.server.reconnect(gap=5.0)
    assert eng._watch_link(20.0) == 2 and not eng._app_gone_handled


def test_a_quick_reconnection_keeps_the_runners_but_not_the_pending_replies():
    eng = _engine()
    eng.server.lose(at=10.0)
    eng.server.reconnect(gap=0.4)
    assert eng._watch_link(10.4) == 2
    assert eng.runners and eng.identifiers and eng._calibrating  # the app never noticed
    assert eng._captures == []  # its pending replies could reach another client under a reused id


class _Replies(_Server):
    """A server that keeps what the engine sends (decoded) with the connection it was meant for."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[dict, int | None]] = []

    def send(self, blob: bytes, connection: int | None = None) -> bool:
        self.sent.append((protocol.decode(blob)[1], connection))
        return True


def test_the_mannequin_fit_of_a_photo_does_not_hold_up_the_camera_loop(monkeypatch):
    """pose_from_image runs the models on the engine thread (a few ms) and the mannequin fit (0.1-0.25 s) on a worker:
    the command returns to the camera loop at once and the reply follows on the connection the command came from."""
    from posekiosk.engine import posefit

    eng = Engine.__new__(Engine)  # no models: the person finder is replaced below
    eng.server = _Replies()
    eng.pose = object()
    eng.cfg = types.SimpleNamespace(max_people=4)
    eng._fit_lock = threading.Lock()
    release = threading.Event()
    found = {"pose": None, "residual": None, "quality": 0.0, "warnings": [], "people": 1, "box": [1.0, 2.0, 3.0, 4.0]}

    def image_person(model, image, *, mirror=False, max_people=4):
        assert model is eng.pose and image.shape == (64, 80, 3) and mirror is True and max_people == 4
        if image[0, 0, 0] == 9:  # nobody in it: complete at once
            return dict(found, people=0, box=None, warnings=[posefit.warning("no_person")], ms=3.0), None

        def fit():
            if image[0, 0, 0] == 5:
                raise RuntimeError("the fit diverged")
            assert release.wait(5.0)
            return dict(found, pose={"l_shoulder": {"abduction": 90.0}}, residual=0.03, quality=0.9, ms=250.0)

        return dict(found), fit

    monkeypatch.setattr(posefit, "image_person", image_person)
    image = np.zeros((64, 80, 3), np.uint8)
    t0 = time.perf_counter()
    eng._handle({"id": 7, "cmd": "pose_from_image", "args": {"mirror": True}, "arrays": {"image": image},
                 "connection": 3})
    assert time.perf_counter() - t0 < 0.5 and eng.server.sent == []  # back to the camera loop; the fit runs on
    release.set()
    end = time.monotonic() + 5.0
    while not eng.server.sent and time.monotonic() < end:
        time.sleep(0.01)
    (reply, connection), = eng.server.sent
    assert reply["id"] == 7 and reply["ok"] and connection == 3
    assert reply["data"]["quality"] == 0.9 and reply["data"]["pose"] == {"l_shoulder": {"abduction": 90.0}}
    # nobody in the photo: answered at once, on the engine thread
    eng.server.sent.clear()
    nobody = image.copy()
    nobody[0, 0, 0] = 9
    eng._handle({"id": 8, "cmd": "pose_from_image", "args": {"mirror": True}, "arrays": {"image": nobody},
                 "connection": 3})
    (reply, _), = eng.server.sent
    assert reply["id"] == 8 and reply["ok"] and reply["data"]["warnings"][0]["code"] == "no_person"
    # a fit that fails is reported like any failed command
    eng.server.sent.clear()
    broken = image.copy()
    broken[0, 0, 0] = 5
    eng._handle({"id": 9, "cmd": "pose_from_image", "args": {"mirror": True}, "arrays": {"image": broken},
                 "connection": 3})
    end = time.monotonic() + 5.0
    while not eng.server.sent and time.monotonic() < end:
        time.sleep(0.01)
    (reply, _), = eng.server.sent
    assert reply["id"] == 9 and not reply["ok"] and "diverged" in reply["error"]
    # tools that call the handler directly still get the reply back
    release.set()
    assert Engine._cmd_pose_from_image(eng, {"mirror": True}, {"image": image})["quality"] == 0.9


def test_a_long_absence_seen_only_at_the_reconnection_still_ends_the_runners():
    eng = _engine()
    eng.server.lose(at=10.0)
    eng.server.reconnect(gap=3.5)  # the engine loop was busy all along and sees the new connection first
    eng._watch_link(13.6)
    assert not eng.runners and not eng.identifiers and not eng._calibrating
