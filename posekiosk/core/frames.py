"""Shared-memory frame ring: the engine publishes camera frames, the app reads them without a socket copy.

Layout (little-endian), see docs/ARCHITECTURE.md section 10::

    header   64 bytes   magic 'ONLF', version, width, height, channels, slots, published (count of frames ever written)
    slot[i]  32 bytes   seq, frame_id, t_capture_ns, t_publish_ns
    data[i]  width * height * channels bytes (uint8, row-major, BGR)

Each slot is guarded by a sequence counter: the writer makes it odd before touching the slot and even afterwards; a
reader copies the pixels and accepts them only if the counter was even and unchanged around the copy. There is one
writer. Readers never block the writer, and a reader that asks for a specific ``frame_id`` gets exactly that frame or
``None`` - so video and overlay can always be drawn from the same instant.
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

MAGIC = b"ONLF"
VERSION = 1
_HEADER = struct.Struct("<4sIIIIIQ32x")  # magic, version, width, height, channels, slots, published + padding = 64 bytes
_SLOT = struct.Struct("<QQqq")  # seq, frame_id, t_capture_ns, t_publish_ns = 32 bytes
assert _HEADER.size == 64 and _SLOT.size == 32


@dataclass(slots=True, frozen=True)
class FrameMeta:
    frame_id: int
    t_capture_ns: int
    t_publish_ns: int


class FrameRing:
    """A fixed-size ring of the most recent frames in named shared memory."""

    def __init__(self, shm: shared_memory.SharedMemory, owner: bool) -> None:
        self._shm = shm
        self._owner = owner
        magic, version, width, height, channels, slots, _ = _HEADER.unpack_from(shm.buf, 0)
        if magic != MAGIC or version != VERSION:
            raise ValueError(f"not an POSEKIOSK frame ring (magic={magic!r}, version={version})")
        self.width, self.height, self.channels, self.slots = int(width), int(height), int(channels), int(slots)
        self._frame_bytes = self.width * self.height * self.channels
        self._slot_table = _HEADER.size
        self._data = self._slot_table + self.slots * _SLOT.size
        self._views = [
            np.ndarray(
                (self.height, self.width, self.channels), dtype=np.uint8, buffer=shm.buf,
                offset=self._data + i * self._frame_bytes,
            )
            for i in range(self.slots)
        ]

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, name: str, width: int, height: int, channels: int = 3, slots: int = 3) -> "FrameRing":
        if slots < 2:
            raise ValueError("a frame ring needs at least 2 slots")
        size = _HEADER.size + slots * _SLOT.size + slots * width * height * channels
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)  # the OS hands out zero-filled pages
        _HEADER.pack_into(shm.buf, 0, MAGIC, VERSION, width, height, channels, slots, 0)
        return cls(shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> "FrameRing":
        return cls(shared_memory.SharedMemory(name=name, create=False), owner=False)

    @property
    def name(self) -> str:
        return self._shm.name

    def describe(self) -> dict:
        """What a reader needs to attach (sent in the engine's ``hello`` message)."""
        return {"name": self.name, "width": self.width, "height": self.height, "channels": self.channels, "slots": self.slots}

    def close(self) -> None:
        self._views = []
        try:
            self._shm.close()
        finally:
            if self._owner:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> "FrameRing":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ writer
    @property
    def published(self) -> int:
        return int(struct.unpack_from("<Q", self._shm.buf, 24)[0])

    def publish(self, frame: np.ndarray, frame_id: int, t_capture_ns: int) -> None:
        """Copy ``frame`` (uint8, exactly ``height x width x channels``) into the next slot. Single writer only."""
        if frame.shape != (self.height, self.width, self.channels) or frame.dtype != np.uint8:
            raise ValueError(f"frame must be uint8 {(self.height, self.width, self.channels)}, got {frame.dtype} {frame.shape}")
        count = self.published
        slot = count % self.slots
        off = self._slot_table + slot * _SLOT.size
        seq = struct.unpack_from("<Q", self._shm.buf, off)[0]
        struct.pack_into("<Q", self._shm.buf, off, seq + 1)  # odd: slot is being written
        np.copyto(self._views[slot], frame)
        _SLOT.pack_into(self._shm.buf, off, seq + 2, int(frame_id), int(t_capture_ns), time.monotonic_ns())
        struct.pack_into("<Q", self._shm.buf, 24, count + 1)

    # ------------------------------------------------------------------ readers
    def _read_slot(self, slot: int, out: np.ndarray | None) -> tuple[np.ndarray, FrameMeta] | None:
        off = self._slot_table + slot * _SLOT.size
        seq0, frame_id, t_cap, t_pub = _SLOT.unpack_from(self._shm.buf, off)
        if seq0 == 0 or seq0 & 1:
            return None
        if out is None:
            out = np.empty((self.height, self.width, self.channels), dtype=np.uint8)
        np.copyto(out, self._views[slot])
        seq1 = struct.unpack_from("<Q", self._shm.buf, off)[0]
        if seq1 != seq0:
            return None
        return out, FrameMeta(int(frame_id), int(t_cap), int(t_pub))

    def read_latest(self, out: np.ndarray | None = None, retries: int = 3) -> tuple[np.ndarray, FrameMeta] | None:
        """The newest complete frame, or None if nothing has been published yet."""
        for _ in range(max(retries, 1)):
            count = self.published
            if count == 0:
                return None
            got = self._read_slot((count - 1) % self.slots, out)
            if got is not None:
                return got
        return None

    def read(self, frame_id: int, out: np.ndarray | None = None, retries: int = 2) -> tuple[np.ndarray, FrameMeta] | None:
        """The frame with exactly this id if it is still in the ring, else None."""
        for _ in range(max(retries, 1)):
            for slot in range(self.slots):
                off = self._slot_table + slot * _SLOT.size
                seq, fid, _, _ = _SLOT.unpack_from(self._shm.buf, off)
                if fid == frame_id and seq and not seq & 1:
                    got = self._read_slot(slot, out)
                    if got is not None and got[1].frame_id == frame_id:
                        return got
        return None


__all__ = ["FrameRing", "FrameMeta", "MAGIC", "VERSION"]
