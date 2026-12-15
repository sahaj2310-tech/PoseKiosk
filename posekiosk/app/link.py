"""EngineLink: the application's connection to the engine process or to the in-process simulator.

docs/APP_CONTRACT.md section 4, docs/ARCHITECTURE.md section 10.

* One Python **reader thread** owns the pipe: it connects (with back-off), sends queued commands, receives messages and
  decodes them with :func:`posekiosk.core.protocol.decode`. It never touches a Qt object other than emitting one internal
  signal, which is delivered to the GUI thread as a queued call.
* On the GUI thread the queued messages are drained in order and re-emitted as the public signals
  ``helloReceived``, ``frameReceived``, ``eventReceived``, ``statusReceived``, ``replyReceived``, ``logReceived`` and
  ``connectedChanged``. Frame messages are coalesced: if the GUI has not consumed a frame before the next one arrives,
  only the newest is delivered (events, replies and status messages are never dropped).
* Pixels travel separately through the shared-memory :class:`posekiosk.core.frames.FrameRing` announced in ``hello``;
  :meth:`EngineLink.frame_pixels` fetches exactly the frame a ``frame`` message describes, so video and overlays are
  always drawn from the same instant.

The simulator speaks the same protocol over an in-process ``multiprocessing.Pipe`` (and its own frame ring), so the
codec, the reader thread and the ring are exercised exactly as with the real engine.
"""
from __future__ import annotations

import collections
import logging
import multiprocessing.connection as mpc
import os
import threading
import time
from typing import Any, Protocol

import numpy as np
from PySide6.QtCore import Property, QObject, Signal, Slot

from ..core import protocol
from ..core.frames import FrameRing

_log = logging.getLogger(__name__)

# The supervisor passes POSEKIOSK_IPC_ADDR / POSEKIOSK_IPC_KEY (fresh per start); the older POSEKIOSK_ENGINE_* names are still
# honoured. Without either, the defaults match ``python -m posekiosk.engine`` run by hand (development).
DEFAULT_ADDRESS = (os.environ.get("POSEKIOSK_IPC_ADDR") or os.environ.get("POSEKIOSK_ENGINE_ADDRESS")
                   or r"\\.\pipe\posekiosk-engine")
DEFAULT_AUTHKEY = (os.environ.get("POSEKIOSK_IPC_KEY") or os.environ.get("POSEKIOSK_ENGINE_AUTHKEY")
                   or "posekiosk-dev").encode("utf-8")

#: Reconnect delays: 0.25 s doubling up to this ceiling.
BACKOFF_FIRST_S = 0.25
BACKOFF_MAX_S = 2.0
POLL_S = 0.02  #: reader poll interval; also the worst-case extra latency of a queued command
#: Once an engine has spoken on a connection, this much silence means it hung: the connection is dropped and
#: re-established (the engine sends frames continuously and status messages every second).
LIVENESS_S = 4.0


def backoff_delay(attempt: int, first: float = BACKOFF_FIRST_S, ceiling: float = BACKOFF_MAX_S) -> float:
    """Delay before reconnect attempt ``attempt`` (0-based): 0.25, 0.5, 1, 2, 2, ... seconds."""
    return float(min(first * (2.0 ** max(0, attempt)), ceiling))


class SimulatorLike(Protocol):
    """What :meth:`EngineLink.use_simulator` needs from a simulator.

    A simulator may also offer ``accepting() -> bool``: after its connection dropped, the link asks it with back-off
    and calls :meth:`start` with a fresh pipe once it is ready again (like a client reconnecting to a restarted
    engine). Without it the link stays disconnected after the first drop.
    """

    def start(self, conn: mpc.Connection) -> None: ...

    def stop(self) -> None: ...

    def frame_pixels(self, frame_id: int) -> np.ndarray | None: ...


class EngineLink(QObject):
    """Connection to the engine (or the simulator) with Qt signals on the GUI thread."""

    helloReceived = Signal(object)  #: dict
    frameReceived = Signal(object, object)  #: dict fields, dict[str, ndarray] arrays
    eventReceived = Signal(object)  #: dict {kind, slot, t_ns, data}
    statusReceived = Signal(object)  #: dict
    replyReceived = Signal(object)  #: dict {id, ok, data | error}
    logReceived = Signal(object)  #: dict {level, source, message}
    connectedChanged = Signal(bool)
    _inbox = Signal()  # internal: emitted by the reader thread, delivered queued to _drain

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._queue: collections.deque[tuple[str, Any, Any]] = collections.deque()
        self._qlock = threading.Lock()
        self._scheduled = False
        self._outbox: collections.deque[bytes] = collections.deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        self._next_id = 1
        self._ring: FrameRing | None = None
        self._ring_format = "nv12"
        self._image_size = (0, 0)
        self._sim: SimulatorLike | None = None
        self._address: str | None = None
        self._authkey: bytes = DEFAULT_AUTHKEY
        self.stats = {"frames": 0, "coalesced": 0, "messages": 0, "bad": 0, "connects": 0, "stalls": 0}
        self._inbox.connect(self._drain)

    # ------------------------------------------------------------------ properties
    def _get_connected(self) -> bool:
        return self._connected

    connected = Property(bool, _get_connected, notify=connectedChanged)

    @property
    def simulated(self) -> bool:
        return self._sim is not None

    @property
    def image_size(self) -> tuple[int, int]:
        """(width, height) of the camera image announced in ``hello`` (0, 0 before that)."""
        return self._image_size

    @property
    def pixel_format(self) -> str:
        return self._ring_format

    # ------------------------------------------------------------------ start / stop
    def connect_to(self, address: str = DEFAULT_ADDRESS, authkey: bytes = DEFAULT_AUTHKEY) -> None:
        """Connect to a running engine and keep reconnecting with back-off until :meth:`stop`."""
        self._check_idle()
        self._address, self._authkey = address, authkey
        self._thread = threading.Thread(target=self._run_client, name="posekiosk-link", daemon=True)
        self._thread.start()

    def use_simulator(self, sim: SimulatorLike) -> None:
        """Run against an in-process simulator over a real (in-process) pipe."""
        self._check_idle()
        mine, theirs = mpc.Pipe(duplex=True)
        self._sim = sim
        sim.start(theirs)
        self._thread = threading.Thread(target=self._run_pipe, args=(mine,), name="posekiosk-link-sim", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the reader (and the simulator), close the pipe and the frame ring. Idempotent."""
        self._stop.set()
        if self._sim is not None:
            try:
                self._sim.stop()
            except Exception:  # noqa: BLE001 - shutdown must continue
                _log.exception("simulator did not stop cleanly")
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
            if self._thread.is_alive():
                _log.warning("engine link reader did not stop within %.1f s", timeout)
        self._thread = None
        self._close_ring()

    def _check_idle(self) -> None:
        if self._thread is not None:
            raise RuntimeError("EngineLink is already running")
        self._stop.clear()

    # ------------------------------------------------------------------ commands
    def send(self, cmd: str, args: dict[str, Any] | None = None, arrays: dict[str, np.ndarray] | None = None) -> int:
        """Queue a command for the engine; returns its id (the reply carries the same id), or -1 if not connected.

        ``arrays`` travel with the command (e.g. ``pose_from_image`` sends its photo as ``{"image": uint8[H, W, 3]}``);
        a command larger than ``protocol.MAX_COMMAND_BYTES`` is refused here (-1, logged).
        """
        msg_id = self._next_id
        self._next_id += 1
        try:
            blob = protocol.command(cmd, _plain(args or {}), msg_id, arrays=arrays)
        except (ValueError, TypeError) as exc:
            _log.warning("command %s rejected: %s", cmd, exc)
            return -1
        if not self._connected:
            _log.debug("command %s dropped: engine not connected", cmd)
            return -1
        self._outbox.append(blob)
        return msg_id

    # ------------------------------------------------------------------ frames
    def frame_pixels(self, frame_id: int) -> np.ndarray | None:
        """Pixels of exactly this frame (NV12 as ``[h*3/2, w]`` uint8, BGR as ``[h, w, 3]``), or None."""
        ring = self._ring
        if ring is not None:
            try:
                got = ring.read(int(frame_id))
            except (ValueError, OSError, BufferError) as exc:  # ring vanished under us
                _log.warning("frame ring read failed: %s", exc)
                self._close_ring()
                return None
            if got is None:
                return None
            arr = got[0]
            if self._ring_format == "nv12":
                return arr.reshape(ring.height, ring.width)
            return arr
        if self._sim is not None:
            return self._sim.frame_pixels(int(frame_id))
        return None

    def _attach_ring(self, info: dict[str, Any] | None) -> None:
        self._close_ring()
        if not info:
            return
        self._ring_format = str(info.get("format", "nv12")).lower()
        w = int(info.get("image_width", info.get("width", 0)))
        h = int(info.get("image_height", info.get("height", 0)))
        self._image_size = (w, h)
        name = info.get("name")
        if not name:
            return
        try:
            self._ring = FrameRing.attach(str(name))
            _log.info("attached frame ring %s (%dx%d %s, %d slots)", name, w, h, self._ring_format, self._ring.slots)
        except (OSError, ValueError) as exc:
            _log.warning("cannot attach frame ring %s: %s", name, exc)
            self._ring = None

    def _close_ring(self) -> None:
        ring, self._ring = self._ring, None
        if ring is not None:
            try:
                ring.close()
            except (OSError, BufferError) as exc:  # pragma: no cover
                _log.debug("frame ring close: %s", exc)

    # ------------------------------------------------------------------ reader thread
    def _run_client(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            try:
                conn = mpc.Client(self._address, authkey=self._authkey)
            except (OSError, EOFError, mpc.AuthenticationError) as exc:
                delay = backoff_delay(attempt)
                if attempt == 0 or attempt % 10 == 0:
                    _log.info("engine not reachable at %s (%s); retrying in %.2f s", self._address,
                              type(exc).__name__, delay)
                attempt += 1
                self._stop.wait(delay)
                continue
            attempt = 0
            self.stats["connects"] += 1
            _log.info("connected to the engine at %s", self._address)
            self._serve(conn)
            if not self._stop.is_set():
                _log.warning("engine connection lost; reconnecting")
                self._stop.wait(backoff_delay(0))

    def _run_pipe(self, conn: mpc.Connection) -> None:
        attempt = 0
        while not self._stop.is_set():
            self.stats["connects"] += 1
            self._serve(conn)
            # The simulated engine went away: reconnect the way a client reconnects to a restarted engine.
            conn = None
            while conn is None and not self._stop.is_set():
                self._stop.wait(backoff_delay(attempt))
                attempt += 1
                sim = self._sim
                ready = getattr(sim, "accepting", None)
                if self._stop.is_set() or sim is None or ready is None or not ready():
                    continue
                mine, theirs = mpc.Pipe(duplex=True)
                try:
                    sim.start(theirs)
                except Exception:  # noqa: BLE001 - keep trying, as with an engine that refuses connections
                    _log.exception("simulator restart failed")
                    mine.close()
                    theirs.close()
                    continue
                if self._stop.is_set():  # stop() ran while the simulator was restarting: undo the restart
                    sim.stop()
                    mine.close()
                    return
                _log.info("reconnected to the simulator")
                conn, attempt = mine, 0

    def _serve(self, conn: mpc.Connection) -> None:
        self._outbox.clear()
        self._post("_link", True, None)
        last_rx: float | None = None
        try:
            while not self._stop.is_set():
                while self._outbox:
                    conn.send_bytes(self._outbox.popleft())
                if not conn.poll(POLL_S):
                    if last_rx is not None and time.monotonic() - last_rx > LIVENESS_S:
                        _log.warning("engine silent for %.1f s; dropping the connection", time.monotonic() - last_rx)
                        self.stats["stalls"] += 1
                        break
                    continue
                while conn.poll(0) and not self._stop.is_set():
                    data = conn.recv_bytes()
                    last_rx = time.monotonic()
                    try:
                        kind, fields, arrays = protocol.decode(data)
                    except (ValueError, UnicodeDecodeError) as exc:
                        self.stats["bad"] += 1
                        _log.warning("malformed engine message dropped: %s", exc)
                        continue
                    self._post(kind, fields, arrays)
        except (EOFError, OSError, BrokenPipeError) as exc:
            if not self._stop.is_set():
                _log.info("engine pipe closed: %s", type(exc).__name__)
        finally:
            try:
                conn.close()
            except OSError:  # pragma: no cover
                pass
            self._post("_link", False, None)

    def _post(self, kind: str, fields: Any, arrays: Any) -> None:
        with self._qlock:
            if kind == protocol.MSG_FRAME and self._queue and self._queue[-1][0] == protocol.MSG_FRAME:
                self._queue[-1] = (kind, fields, arrays)  # coalesce: only the newest frame is worth drawing
                self.stats["coalesced"] += 1
            else:
                self._queue.append((kind, fields, arrays))
            if self._scheduled:
                return
            self._scheduled = True
        self._inbox.emit()

    # ------------------------------------------------------------------ GUI thread
    @Slot()
    def _drain(self) -> None:
        with self._qlock:
            items = list(self._queue)
            self._queue.clear()
            self._scheduled = False
        for kind, fields, arrays in items:
            self.stats["messages"] += 1
            try:
                self._dispatch(kind, fields, arrays)
            except Exception:  # noqa: BLE001 - one bad message must not stop the stream
                _log.exception("handling %s message failed", kind)

    def _dispatch(self, kind: str, fields: Any, arrays: Any) -> None:
        if kind == "_link":
            if bool(fields) != self._connected:
                self._connected = bool(fields)
                if not self._connected:
                    self._close_ring()
                self.connectedChanged.emit(self._connected)
            return
        if kind == protocol.MSG_FRAME:
            self.stats["frames"] += 1
            self.frameReceived.emit(fields, arrays)
        elif kind == protocol.MSG_HELLO:
            # The simulator announces the ring as ``frames``, the engine as ``frame_ring`` (APP_CONTRACT 7.1).
            self._attach_ring(fields.get("frames") or fields.get("frame_ring"))
            self.helloReceived.emit(fields)
        elif kind == protocol.MSG_EVENT:
            self.eventReceived.emit(fields)
        elif kind == protocol.MSG_STATUS:
            self.statusReceived.emit(fields)
        elif kind == protocol.MSG_REPLY:
            self.replyReceived.emit(fields)
        elif kind == protocol.MSG_LOG:
            self.logReceived.emit(fields)
            level = getattr(logging, str(fields.get("level", "INFO")).upper(), logging.INFO)
            _log.log(level, "[engine:%s] %s", fields.get("source", "?"), fields.get("message", ""))
        else:
            _log.debug("ignoring unknown message type %r", kind)


def _plain(value: Any) -> Any:
    """Turn QML values (QJSValue-converted dicts/lists, QPointF and the like) into JSON-able Python data."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    to_variant = getattr(value, "toVariant", None)
    if callable(to_variant):
        return _plain(to_variant())
    return str(value)


__all__ = ["EngineLink", "backoff_delay", "DEFAULT_ADDRESS", "DEFAULT_AUTHKEY", "BACKOFF_FIRST_S", "BACKOFF_MAX_S"]
