"""The engine ↔ app transport contracts: message codec and shared-memory frame ring."""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np
import pytest

from posekiosk.core import protocol
from posekiosk.core.frames import FrameRing


# ---------------------------------------------------------------------------------------------------------------- codec
def test_codec_roundtrip_with_arrays():
    xy = np.arange(2 * 32 * 2, dtype=np.float32).reshape(2, 32, 2)
    active = np.array([[1, 0, 1]], dtype=np.uint8)
    blob = protocol.encode(
        protocol.MSG_FRAME,
        {"frame_id": 42, "people": [{"track_id": 3, "slot": 0}], "note": "한글 ok", "score": np.float32(0.5)},
        {"xy": xy, "seg_active": active},
    )
    kind, fields, arrays = protocol.decode(blob)
    assert kind == protocol.MSG_FRAME
    assert fields["frame_id"] == 42 and fields["people"][0]["track_id"] == 3 and fields["note"] == "한글 ok"
    assert fields["score"] == pytest.approx(0.5)
    assert np.array_equal(arrays["xy"], xy) and arrays["xy"].dtype == np.float32
    assert np.array_equal(arrays["seg_active"], active)
    assert not arrays["xy"].flags.writeable  # views into the message, not copies


def test_codec_without_arrays_and_command_helpers():
    kind, fields, arrays = protocol.decode(protocol.command("start_exercise", {"slot": 0, "exercise_id": "neck"}, 7))
    assert kind == protocol.MSG_COMMAND and fields["cmd"] == "start_exercise" and fields["id"] == 7 and arrays == {}
    kind, fields, _ = protocol.decode(protocol.reply(7, ok=False, error="unknown exercise"))
    assert kind == protocol.MSG_REPLY and fields == {"id": 7, "ok": False, "error": "unknown exercise"}
    with pytest.raises(ValueError):
        protocol.command("no_such_command")


def test_codec_rejects_malformed_input():
    good = protocol.encode("frame", {"a": 1}, {"v": np.zeros(4, dtype=np.float32)})
    with pytest.raises(ValueError):
        protocol.decode(good[:3])
    with pytest.raises(ValueError):
        protocol.decode(good[:-5])  # payload shorter than the header claims
    with pytest.raises(ValueError):
        protocol.encode("frame", {"x": float("nan")})  # NaN is not valid JSON


def test_empty_and_zero_size_arrays_survive():
    blob = protocol.encode("frame", {}, {"xy": np.zeros((0, 32, 2), dtype=np.float32)})
    _, _, arrays = protocol.decode(blob)
    assert arrays["xy"].shape == (0, 32, 2)


# ----------------------------------------------------------------------------------------------------------- frame ring
def _ring_name() -> str:
    return f"posekiosk_test_{os.getpid()}_{np.random.default_rng().integers(1 << 30)}"


def test_ring_publish_and_read_by_id():
    with FrameRing.create(_ring_name(), 64, 48, 3, slots=3) as ring:
        assert ring.read_latest() is None
        frames = [np.full((48, 64, 3), i, dtype=np.uint8) for i in range(1, 6)]
        for i, f in enumerate(frames, start=1):
            ring.publish(f, frame_id=100 + i, t_capture_ns=i * 1000)
        latest = ring.read_latest()
        assert latest is not None and latest[1].frame_id == 105 and int(latest[0][0, 0, 0]) == 5
        # The three most recent frames are still addressable, older ones are gone.
        for fid, value in ((105, 5), (104, 4), (103, 3)):
            got = ring.read(fid)
            assert got is not None and int(got[0][10, 10, 1]) == value and got[1].t_capture_ns == (fid - 100) * 1000
        assert ring.read(102) is None and ring.read(999) is None
        assert ring.published == 5


def test_ring_rejects_wrong_frame_shape():
    with FrameRing.create(_ring_name(), 64, 48, 3) as ring:
        with pytest.raises(ValueError):
            ring.publish(np.zeros((48, 64, 4), dtype=np.uint8), 1, 0)
        with pytest.raises(ValueError):
            ring.publish(np.zeros((48, 64, 3), dtype=np.float32), 1, 0)


def _reader(name: str, queue: "mp.Queue") -> None:
    ring = FrameRing.attach(name)
    try:
        got = ring.read_latest()
        described = ring.describe()
        queue.put((None if got is None else (got[1].frame_id, int(got[0].sum())), described["width"], described["height"]))
    finally:
        ring.close()


def test_ring_is_visible_from_another_process():
    name = _ring_name()
    with FrameRing.create(name, 32, 24, 3) as ring:
        frame = np.ones((24, 32, 3), dtype=np.uint8)
        ring.publish(frame, frame_id=7, t_capture_ns=123)
        ctx = mp.get_context("spawn")
        queue: mp.Queue = ctx.Queue()
        proc = ctx.Process(target=_reader, args=(name, queue))
        proc.start()
        result = queue.get(timeout=30)
        proc.join(timeout=30)
        assert result == ((7, 24 * 32 * 3), 32, 24)


def test_reader_never_returns_a_torn_frame():
    """Simulate a write in progress: the sequence counter is odd, so the slot must be refused."""
    import struct

    with FrameRing.create(_ring_name(), 16, 16, 3, slots=2) as ring:
        ring.publish(np.full((16, 16, 3), 9, dtype=np.uint8), 1, 0)
        slot_off = 64  # first slot header
        seq = struct.unpack_from("<Q", ring._shm.buf, slot_off)[0]
        struct.pack_into("<Q", ring._shm.buf, slot_off, seq + 1)  # writer has started touching the slot
        assert ring.read(1) is None and ring.read_latest() is None
        struct.pack_into("<Q", ring._shm.buf, slot_off, seq + 2)  # writer finished
        assert ring.read(1) is not None
