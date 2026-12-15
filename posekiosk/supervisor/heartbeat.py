"""Heartbeat channel between the supervisor and the processes it runs (docs/ARCHITECTURE.md section 3).

Child side - the engine and the application call one function wherever their main loop makes progress::

    from posekiosk.supervisor import heartbeat

    if heartbeat.beat("engine", {"fps": 29.7, "state": "idle"}):
        ...  # the supervisor asks for an orderly exit: finish the frame, release the camera, exit with 0

* :func:`beat` costs a few microseconds, never blocks and never raises. Outside a supervisor (no ``POSEKIOSK_HEARTBEAT``
  in the environment) it returns ``False`` at once, so the engine and the application run unchanged on their own.
* ``component`` names one loop that is expected to keep beating. The process role (``"engine"``, ``"app"``) is the
  usual name; a process may beat for further loops (``"engine.capture"``), up to :data:`MAX_COMPONENTS`. Every
  component that has beaten once is watched: if any of them stays silent for ``kiosk.watchdog_s`` the supervisor
  treats the process as hung, kills it and restarts it. A loop that ends on purpose calls :func:`retire` first.
* ``payload``: ``fps`` (a number) and ``state`` (``"idle"`` while nobody takes part, ``"session"`` while a visitor
  session runs - the nightly restart waits for idle). A value stays in force until a later beat carries the key
  again. Other small JSON-able values (up to about 40 bytes encoded) are shown in the supervisor's status file.
* :func:`stop_requested` (also the return value of :func:`beat`) turns true when the supervisor asks the process to
  exit in order. The supervisor kills a process that is still running ``stop_timeout_s`` after asking.

Transport, and why
------------------
The channel is one small block of named shared memory per supervised process (Windows: a page-file backed mapping
named ``Local\\posekiosk-hb-...``; elsewhere a memory-mapped file), created by the supervisor before it starts the process
and named in ``POSEKIOSK_HEARTBEAT``. Localhost UDP was the alternative. Shared memory is the simpler robust choice:

* a beat is a few stores into memory - no system call, so it cannot block, cannot fail once mapped, and cannot be
  lost, dropped or reordered by a socket buffer, a firewall rule or a security product;
* the block always holds the latest state, so a supervisor that was busy or suspended for a while reads the truth
  afterwards instead of draining a backlog of datagrams, or concluding from missing ones that a healthy child hung;
* the same block carries the one message the supervisor sends back (the orderly-stop request): no second channel;
* nothing listens on a port: no port to collide on, and no other local program can inject beats over the network.

The costs - a sequence lock so that the supervisor never reads a half-written record, liveness judged from a counter
that must keep changing rather than from arrivals, a fixed number of component slots - stay inside this module.

Supervisor side: :class:`HeartbeatChannel` creates a block, reads it and asks for a stop; :class:`HeartbeatMonitor`
keeps track of which component changed when, measured with the supervisor's own clock, so the clocks of the two
processes never have to agree.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import secrets
import struct
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import ENV_HEARTBEAT, ENV_ROLE

#: Activity a process reports while nobody takes part.
STATE_IDLE = "idle"
#: Activity a process reports while a visitor session runs.
STATE_SESSION = "session"

MAGIC = b"POSEKHB1"
VERSION = 1
#: Loops one process can report on (slots in its block).
MAX_COMPONENTS = 8
HEADER_SIZE = 64
SLOT_SIZE = 128
#: Size in bytes of one heartbeat block.
BLOCK_SIZE = HEADER_SIZE + MAX_COMPONENTS * SLOT_SIZE
NAME_BYTES = 24
STATE_BYTES = 16
#: Longest encoded JSON of the extra payload values that is carried.
EXTRA_BYTES = 40

_WINDOWS = os.name == "nt"
_CONTROL_STOP = 0x1
_SLOT_IN_USE = 0x1
_SLOT_RETIRED = 0x2

# Header (64 bytes): magic, version, slot count, slot size, reserved, control flags (offset 16), stop count,
# supervisor pid, reserved, creation time (ns since the epoch), role; 8 bytes spare.
_HEADER = struct.Struct("<8sHHHHIIIIq16s")
_CONTROL_OFFSET = 16
_CONTROL = struct.Struct("<I")
# Slot (128 bytes): sequence number (odd while the record is being written), then the body: beat count, the child's
# monotonic clock in ns, pid, flags, fps (NaN = unknown), extra length, 2 + 4 reserved bytes, name, state, extra JSON.
_SEQ = struct.Struct("<Q")
_BODY = struct.Struct(f"<QqIIdHHI{NAME_BYTES}s{STATE_BYTES}s{EXTRA_BYTES}s")
if _HEADER.size > HEADER_SIZE or _SEQ.size + _BODY.size != SLOT_SIZE:  # pragma: no cover - layout guard
    raise RuntimeError("heartbeat block layout is inconsistent")


# ------------------------------------------------------------------------------------------------------- shared memory
def make_channel_name(role: str) -> str:
    """A fresh, unguessable name for the heartbeat block of one process start."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in str(role))[:16] or "child"
    token = secrets.token_hex(6)
    if _WINDOWS:
        return f"Local\\posekiosk-hb-{os.getpid()}-{token}-{safe}"
    return os.path.join(tempfile.gettempdir(), f"posekiosk-hb-{os.getpid()}-{token}-{safe}.bin")


def _open_block(name: str, *, create: bool) -> mmap.mmap:
    """Map the block called ``name``. Raises OSError / ValueError when that is impossible."""
    if _WINDOWS:
        # A page-file backed mapping: it lives while either side holds it; opening an unknown name yields a fresh,
        # zeroed block whose missing magic tells the child that nobody supervises it.
        return mmap.mmap(-1, BLOCK_SIZE, tagname=name)
    flags = os.O_RDWR | (os.O_CREAT | os.O_TRUNC if create else 0)
    fd = os.open(name, flags, 0o600)
    try:
        if create:
            os.ftruncate(fd, BLOCK_SIZE)
        return mmap.mmap(fd, BLOCK_SIZE)
    finally:
        os.close(fd)


def _encode_text(value: Any, size: int) -> bytes:
    try:
        return str(value).encode("ascii", "replace")[:size]
    except Exception:  # noqa: BLE001 - a value without a usable text form must not cost the beat itself
        return b"?"


def _decode_text(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", "replace")


def _to_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _encode_extra(values: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(values, separators=(",", ":"), ensure_ascii=True, default=str).encode("ascii")
    except Exception:  # noqa: BLE001 - an unencodable extra is dropped; the beat itself still counts
        return b""
    return text if len(text) <= EXTRA_BYTES else b""


# ---------------------------------------------------------------------------------------------------------- child side
class _Writer:
    """The child's view of its block. Only the supervised process writes its slots; the supervisor only reads them."""

    __slots__ = ("_block", "_slots", "_pid", "_lock", "_index", "_names", "_seq", "_beats", "_values", "_closed")

    def __init__(self, block: mmap.mmap, slots: int) -> None:
        self._block = block
        self._slots = slots
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._index: dict[Any, int] = {}
        self._names: list[bytes] = []
        self._seq: list[int] = []
        self._beats: list[int] = []
        self._values: list[list[Any]] = []  # per slot: [fps, state bytes, extra bytes]
        self._closed = False

    def stop_requested(self) -> bool:
        try:
            return bool(_CONTROL.unpack_from(self._block, _CONTROL_OFFSET)[0] & _CONTROL_STOP)
        except (ValueError, TypeError, struct.error):  # closed underneath us
            return False

    def beat(self, component: Any, payload: Mapping[str, Any] | None) -> bool:
        if not self._lock.acquire(False):  # another thread is writing right now: skipping one beat is harmless
            return self.stop_requested()
        try:
            if self._closed:
                return False
            slot = self._index.get(component)
            if slot is None:
                slot = self._claim(component)
            if slot >= 0:
                values = self._values[slot]
                if payload:
                    others: dict[str, Any] | None = None
                    for key, value in payload.items():
                        if key == "fps":
                            values[0] = _to_float(value)
                        elif key == "state":
                            values[1] = _encode_text(value, STATE_BYTES)
                        else:
                            if others is None:
                                others = {}
                            others[str(key)] = value
                    if others is not None:
                        values[2] = _encode_extra(others)
                self._write(slot, _SLOT_IN_USE, True)
        finally:
            self._lock.release()
        return self.stop_requested()

    def retire(self, component: Any) -> None:
        if not self._lock.acquire(timeout=0.2):
            return
        try:
            slot = self._index.get(component)
            if slot is not None and slot >= 0 and not self._closed:
                self._write(slot, _SLOT_IN_USE | _SLOT_RETIRED, False)
        finally:
            self._lock.release()

    def close(self) -> None:
        acquired = self._lock.acquire(timeout=0.5)
        try:
            self._closed = True
            try:
                self._block.close()
            except (BufferError, ValueError, OSError):
                pass
        finally:
            if acquired:
                self._lock.release()

    def _claim(self, component: Any) -> int:
        slot = len(self._names)
        if slot >= self._slots:
            self._index[component] = -1  # no room: this component is not reported (and not watched)
            return -1
        self._index[component] = slot
        self._names.append(_encode_text(component, NAME_BYTES))
        self._seq.append(0)
        self._beats.append(0)
        self._values.append([math.nan, b"", b""])
        return slot

    def _write(self, slot: int, flags: int, count: bool) -> None:
        offset = HEADER_SIZE + slot * SLOT_SIZE
        seq = self._seq[slot] + 1
        _SEQ.pack_into(self._block, offset, seq)  # odd: the record is being written
        if count:
            self._beats[slot] += 1
        fps, state, extra = self._values[slot]
        _BODY.pack_into(
            self._block, offset + _SEQ.size, self._beats[slot], time.monotonic_ns(), self._pid, flags, fps,
            len(extra), 0, 0, self._names[slot], state, extra,
        )
        _SEQ.pack_into(self._block, offset, seq + 1)  # even: the record is complete
        self._seq[slot] = seq + 1


_module_lock = threading.Lock()
_writer: _Writer | None = None
_looked = False


def _attach(name: str) -> _Writer | None:
    name = (name or "").strip()
    if not name:
        return None
    try:
        block = _open_block(name, create=False)
    except (OSError, ValueError):
        return None
    try:
        magic, version, slots, slot_size = _HEADER.unpack_from(block, 0)[:4]
        if magic != MAGIC or version != VERSION or slot_size != SLOT_SIZE or not 1 <= slots <= MAX_COMPONENTS:
            block.close()
            return None
    except (ValueError, struct.error):
        block.close()
        return None
    return _Writer(block, slots)


def _current() -> _Writer | None:
    global _writer, _looked
    if _looked:
        return _writer
    if not _module_lock.acquire(False):  # another thread is attaching at this very moment
        return None
    try:
        if not _looked:
            _writer = _attach(os.environ.get(ENV_HEARTBEAT, ""))
            _looked = True
        return _writer
    finally:
        _module_lock.release()


def beat(component: str | None = None, payload: Mapping[str, Any] | None = None, **fields: Any) -> bool:
    """Report that ``component`` made progress; returns True once the supervisor asks this process to stop.

    ``component`` defaults to the process role (``POSEKIOSK_ROLE``). ``payload`` (and/or keyword ``fields``) may carry
    ``fps`` and ``state`` (``"idle"`` / ``"session"``) plus a few small extra values. Costs a few microseconds, never
    blocks, never raises; a no-op returning False when the process is not supervised.
    """
    writer = _writer if _looked else _current()
    if writer is None:
        return False
    try:
        if component is None:
            component = os.environ.get(ENV_ROLE) or "main"
        if fields:
            merged = dict(payload) if payload else {}
            merged.update(fields)
            payload = merged
        return writer.beat(component, payload)
    except Exception:  # noqa: BLE001 - a heartbeat must never be the reason a frame loop dies
        return False


def stop_requested() -> bool:
    """True once the supervisor has asked this process to exit in order (always False when unsupervised)."""
    writer = _writer if _looked else _current()
    if writer is None:
        return False
    try:
        return writer.stop_requested()
    except Exception:  # noqa: BLE001
        return False


def retire(component: str) -> None:
    """Stop watching ``component``: call it before a beating loop ends on purpose. Never raises."""
    writer = _writer if _looked else _current()
    if writer is None:
        return
    try:
        writer.retire(component)
    except Exception:  # noqa: BLE001
        pass


def supervised() -> bool:
    """True when beats from this process reach a supervisor."""
    return (_writer if _looked else _current()) is not None


def connect(name: str | None = None) -> bool:
    """Attach this process to the heartbeat block ``name`` (default: ``POSEKIOSK_HEARTBEAT``); True if that worked.

    Not needed normally - the first :func:`beat` attaches on its own. For tests and for a process whose environment
    is set up after start. Any previous attachment is dropped.
    """
    global _writer, _looked
    with _module_lock:
        previous = _writer
        _writer = _attach(os.environ.get(ENV_HEARTBEAT, "") if name is None else name)
        _looked = True
    if previous is not None and previous is not _writer:
        previous.close()
    return _writer is not None


def disconnect() -> None:
    """Detach from the heartbeat block; later beats are no-ops until :func:`connect` is called."""
    global _writer, _looked
    with _module_lock:
        previous, _writer, _looked = _writer, None, True
    if previous is not None:
        previous.close()


# ----------------------------------------------------------------------------------------------------- supervisor side
@dataclass(frozen=True, slots=True)
class BeatRecord:
    """The latest report of one component, as found in the block."""

    component: str
    beats: int  #: beats so far; liveness is judged from this counter changing
    t_ns: int  #: the child's ``time.monotonic_ns()`` at the last beat (information only)
    pid: int  #: process id of the beating process (the interpreter, not a launcher in front of it)
    retired: bool
    fps: float | None
    state: str
    extra: dict[str, Any] | None


class HeartbeatChannel:
    """The supervisor's side of one child's heartbeat block: create it, read it, ask for an orderly stop.

    Create the channel before starting the process and put :attr:`name` into its environment as
    ``POSEKIOSK_HEARTBEAT``; keep the channel open while the process runs. Raises OSError when the block cannot be made.
    """

    def __init__(self, role: str, name: str | None = None) -> None:
        self.role = role
        self.name = name or make_channel_name(role)
        self._block: mmap.mmap | None = _open_block(self.name, create=True)
        self._block[0:BLOCK_SIZE] = bytes(BLOCK_SIZE)
        _HEADER.pack_into(
            self._block, 0, MAGIC, VERSION, MAX_COMPONENTS, SLOT_SIZE, 0, 0, 0, os.getpid(), 0, time.time_ns(),
            _encode_text(role, 16),
        )
        self._last: dict[int, BeatRecord] = {}

    def read(self) -> list[BeatRecord]:
        """Every component that has reported so far (a torn read keeps the previous record of that slot)."""
        block = self._block
        if block is None:
            return list(self._last.values())
        records: list[BeatRecord] = []
        for slot in range(MAX_COMPONENTS):
            record = self._read_slot(block, slot)
            if record is None:
                record = self._last.get(slot)
            else:
                self._last[slot] = record
            if record is not None:
                records.append(record)
        return records

    def request_stop(self) -> None:
        """Ask the process to exit in order (it sees the request in :func:`beat` / :func:`stop_requested`)."""
        block = self._block
        if block is None:
            return
        control = _CONTROL.unpack_from(block, _CONTROL_OFFSET)[0]
        _CONTROL.pack_into(block, _CONTROL_OFFSET, control | _CONTROL_STOP)
        count = _CONTROL.unpack_from(block, _CONTROL_OFFSET + 4)[0]
        _CONTROL.pack_into(block, _CONTROL_OFFSET + 4, (count + 1) & 0xFFFFFFFF)

    def stop_requested(self) -> bool:
        """True after :meth:`request_stop`."""
        block = self._block
        return block is not None and bool(_CONTROL.unpack_from(block, _CONTROL_OFFSET)[0] & _CONTROL_STOP)

    def close(self) -> None:
        """Release the block (the child keeps its own mapping alive for as long as it runs)."""
        block, self._block = self._block, None
        if block is not None:
            try:
                block.close()
            except (BufferError, ValueError, OSError):
                pass
        if not _WINDOWS:
            try:
                os.unlink(self.name)
            except OSError:
                pass

    @staticmethod
    def _read_slot(block: mmap.mmap, slot: int) -> BeatRecord | None:
        offset = HEADER_SIZE + slot * SLOT_SIZE
        for _ in range(8):
            first = _SEQ.unpack_from(block, offset)[0]
            if first == 0:
                return None  # never written
            if first & 1:
                continue  # being written right now
            body = _BODY.unpack_from(block, offset + _SEQ.size)
            if _SEQ.unpack_from(block, offset)[0] == first:
                return _decode(body)
        return None

    def __enter__(self) -> HeartbeatChannel:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _decode(body: tuple[Any, ...]) -> BeatRecord | None:
    beats, t_ns, pid, flags, fps, extra_len, _, _, name, state, extra = body
    if not flags & _SLOT_IN_USE:
        return None
    extra_values: dict[str, Any] | None = None
    if extra_len:
        try:
            decoded = json.loads(extra[: min(int(extra_len), EXTRA_BYTES)].decode("ascii"))
            extra_values = decoded if isinstance(decoded, dict) else {"value": decoded}
        except (ValueError, UnicodeDecodeError):
            extra_values = None
    return BeatRecord(
        component=_decode_text(name), beats=int(beats), t_ns=int(t_ns), pid=int(pid), retired=bool(flags & _SLOT_RETIRED),
        fps=None if math.isnan(fps) else float(fps), state=_decode_text(state), extra=extra_values,
    )


class HeartbeatMonitor:
    """Liveness of one child, judged from its heartbeat counters with the supervisor's own clock.

    Call :meth:`poll` regularly. A component is *silent* for as long as its beat counter has not changed between
    polls; :meth:`silence` names the watched component that has been silent longest.
    """

    def __init__(self, channel: HeartbeatChannel, clock: Callable[[], float] = time.monotonic) -> None:
        self.channel = channel
        self._clock = clock
        self._changed: dict[str, tuple[int, float]] = {}  # component -> (beat count, when it last changed)
        self.records: dict[str, BeatRecord] = {}
        self.first_beat: float | None = None  #: supervisor time of the first beat seen
        self.last_beat: float | None = None  #: supervisor time of the latest beat seen (any component)

    @property
    def has_beaten(self) -> bool:
        """True once any component has beaten."""
        return self.first_beat is not None

    def poll(self, now: float | None = None) -> None:
        """Read the block and note which components beat since the last poll."""
        moment = self._clock() if now is None else now
        for record in self.channel.read():
            seen = self._changed.get(record.component)
            if seen is None or record.beats != seen[0]:
                self._changed[record.component] = (record.beats, moment)
                if record.beats > 0:
                    if self.first_beat is None:
                        self.first_beat = moment
                    self.last_beat = moment
            self.records[record.component] = record

    def silence(self, now: float) -> tuple[str, float] | None:
        """``(component, seconds)`` of the watched component silent the longest; None while nothing is watched."""
        worst: tuple[str, float] | None = None
        for name, (beats, changed) in self._changed.items():
            record = self.records.get(name)
            if record is None or record.retired or beats <= 0:
                continue
            age = now - changed
            if worst is None or age > worst[1]:
                worst = (name, age)
        return worst

    def forgive(self, now: float) -> None:
        """Count every silence from ``now`` again (the supervisor itself was not running for a while)."""
        for name, (beats, _) in list(self._changed.items()):
            self._changed[name] = (beats, now)
        if self.last_beat is not None:
            self.last_beat = now

    def activity(self) -> str:
        """``"session"`` if any component reports a session, else the first reported state (``""`` if none)."""
        states = [r.state for r in self.records.values() if not r.retired and r.state]
        if STATE_SESSION in states:
            return STATE_SESSION
        return states[0] if states else ""

    def fps(self, prefer: str = "") -> float | None:
        """The fps of component ``prefer`` if it reports one, else of the first component that does."""
        record = self.records.get(prefer)
        if record is not None and record.fps is not None:
            return record.fps
        for record in self.records.values():
            if record.fps is not None and not record.retired:
                return record.fps
        return None

    def pids(self) -> list[int]:
        """Process ids that have beaten (normally exactly one: the interpreter of the child)."""
        return sorted({r.pid for r in self.records.values() if r.pid})

    def describe(self, now: float) -> dict[str, Any]:
        """A JSON-able summary for the status file."""
        components: dict[str, Any] = {}
        for name, record in self.records.items():
            changed = self._changed.get(name)
            components[name] = {
                "beats": record.beats,
                "silent_s": None if changed is None else round(max(0.0, now - changed[1]), 3),
                "fps": None if record.fps is None else round(record.fps, 2),
                "state": record.state or None,
                "retired": record.retired,
                "extra": record.extra,
            }
        return {
            "beating": self.has_beaten,
            "age_s": None if self.last_beat is None else round(max(0.0, now - self.last_beat), 3),
            "state": self.activity() or None,
            "fps": self.fps(self.channel.role),
            "pids": self.pids(),
            "components": components,
        }


__all__ = [
    "STATE_IDLE", "STATE_SESSION", "MAGIC", "VERSION", "MAX_COMPONENTS", "BLOCK_SIZE", "EXTRA_BYTES",
    "make_channel_name", "beat", "stop_requested", "retire", "supervised", "connect", "disconnect", "BeatRecord",
    "HeartbeatChannel", "HeartbeatMonitor",
]
