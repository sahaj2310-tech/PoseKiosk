"""Engine side of the engine ↔ app link (docs/ARCHITECTURE.md section 10).

One authenticated local pipe (``multiprocessing.connection``) to one client at a time. Accepting runs in a background
thread so the pipeline never blocks on a missing app; sending never raises (a broken client is dropped and a new one is
accepted). A receiver thread per connection reads commands as soon as they arrive and queues them; the pipeline takes
them without blocking (:meth:`EngineServer.poll_commands`).

Why a receiver thread: the app reads and writes its end of the pipe from one thread (``posekiosk.app.link``). While it
writes a large command - a photo for ``pose_from_image`` is several megabytes - it reads nothing, so the engine's next
frame messages fill the pipe and the engine blocks in ``send``. An engine that read commands only between its own
sends would then never reach the command that would free the app, and both sides would wait for ever (reproduced with
6 KB frame messages and a 6 MB command). A thread of its own drains the pipe at once, whatever the pipeline is doing.

Connections are numbered (:attr:`EngineServer.generation`). A queued command remembers its connection (``"connection"``
in the command dict); once a newer connection exists, commands of the older one still waiting are dropped, and a reply
is only delivered on the connection its command came from (``send(..., connection=)``) - otherwise it would reach a
different client under an id that client may have used for something else. :attr:`EngineServer.lost_at` and
:attr:`EngineServer.last_gap_s` tell the pipeline how long the app has been, or was, away (``posekiosk.engine.pipeline``
stops runners once the app has been gone for 2 s).
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from multiprocessing.connection import Connection, Listener

from ..core import protocol

log = logging.getLogger(__name__)

#: How long a receiver thread waits for data before it looks at its stop flag again (seconds).
RECEIVE_POLL_S = 0.1


class EngineServer:
    def __init__(self, address: str, authkey: bytes, on_connect=None) -> None:
        self.address = address
        self.authkey = authkey
        self.on_connect = on_connect  #: called (in the accept thread) with no arguments after a client connected
        self._listener = Listener(address, family="AF_PIPE" if address.startswith("\\\\") else None, authkey=authkey)
        self._conn: Connection | None = None
        self._lock = threading.Lock()  #: guards the connection bookkeeping; never held during pipe I/O
        self._send_lock = threading.Lock()  #: one writer at a time
        self._inbox: collections.deque[tuple[int, dict]] = collections.deque()  #: (connection number, command)
        self._stop = threading.Event()
        self.generation = 0  #: number of the current (or last) connection; 0 before the first client
        self.lost_at: float | None = None  #: monotonic time the current connection was found gone; None while connected
        #: seconds the app was away before the current connection was accepted (None for the first connection)
        self.last_gap_s: float | None = None
        self.sent = 0
        self.dropped = 0
        self.received = 0
        self.rejected = 0  #: malformed or oversized messages from the app
        self.stale = 0  #: replies not delivered because their command came on an earlier connection
        self._thread = threading.Thread(target=self._accept_loop, name="engine-accept", daemon=True)
        self._thread.start()

    @property
    def connected(self) -> bool:
        return self._conn is not None

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn = self._listener.accept()
            except Exception as exc:  # noqa: BLE001 - authentication failure or shutdown
                if self._stop.is_set():
                    return
                log.warning("client rejected: %s", exc)
                continue
            now = time.monotonic()
            with self._lock:
                old = self._conn
                self.generation += 1
                generation = self.generation
                if generation == 1:
                    self.last_gap_s = None
                elif old is not None or self.lost_at is None:
                    self.last_gap_s = 0.0  # replaced while the previous client still counted as connected
                else:
                    self.last_gap_s = max(0.0, now - self.lost_at)
                self.lost_at = None
                self._conn = conn
            if old is not None:
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    pass
            threading.Thread(target=self._receive_loop, args=(conn, generation), name=f"engine-recv-{generation}",
                             daemon=True).start()
            log.info("app connected (connection %d)", generation)
            if self.on_connect is not None:
                try:
                    self.on_connect()
                except Exception as exc:  # noqa: BLE001
                    log.warning("on_connect failed: %s", exc)

    def _receive_loop(self, conn: Connection, generation: int) -> None:
        """Read the commands of one connection until it closes, is replaced or the server stops."""
        while not self._stop.is_set() and self._conn is conn:
            try:
                if not conn.poll(RECEIVE_POLL_S):
                    continue
                data = conn.recv_bytes(protocol.MAX_COMMAND_BYTES)
            except (EOFError, OSError) as exc:
                if "bad message length" in str(exc):
                    self.rejected += 1
                    log.warning("the app sent a message larger than %d bytes; dropping the connection",
                                protocol.MAX_COMMAND_BYTES)
                self._drop(conn, type(exc).__name__)
                return
            try:
                kind, fields, arrays = protocol.decode(data)
                if not isinstance(fields, dict):
                    raise ValueError("the header is not an object")
            except Exception as exc:  # noqa: BLE001 - garbage must never end the receiver
                self.rejected += 1
                log.warning("malformed app message dropped: %s", str(exc)[:200])
                continue
            if kind != protocol.MSG_COMMAND:
                continue
            if arrays:
                fields["arrays"] = arrays  # read-only views into ``data``, which they keep alive
            fields["connection"] = generation
            self._inbox.append((generation, fields))
            self.received += 1

    def _drop(self, conn: Connection, reason: str) -> None:
        """Forget ``conn`` if it is still the current connection (it broke), and close it."""
        with self._lock:
            current = self._conn is conn
            if current:
                self._conn = None
                self.lost_at = time.monotonic()
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        if current:
            log.info("app disconnected (%s)", reason)

    def send(self, blob: bytes, connection: int | None = None) -> bool:
        """Send one encoded message to the app; with ``connection`` only if that connection is still the current one
        (replies). Never raises."""
        conn = self._conn
        if conn is None:
            return False
        if connection is not None and connection != self.generation:
            self.stale += 1
            return False
        try:
            with self._send_lock:
                conn.send_bytes(blob)
            self.sent += 1
            return True
        except Exception:  # noqa: BLE001 - client went away
            self.dropped += 1
            self._drop(conn, "send failed")
            return False

    def send_msg(self, msg_type: str, fields: dict | None = None, arrays: dict | None = None) -> bool:
        return self.send(protocol.encode(msg_type, fields, arrays))

    def poll_commands(self, limit: int = 32, generation: int | None = None) -> list[dict]:
        """Commands received since the last call (decoded ``command`` fields), never blocking.

        Each command dict also has ``"connection"`` (the connection number to reply on) and, if it carried arrays,
        ``"arrays"``. ``generation``: the connection the caller is handling (default: the latest). Commands of older
        connections are dropped; those of that connection are returned even when it has just closed (they may still
        matter, e.g. ``shutdown``; their replies go nowhere); commands of a newer connection stay queued for a call
        that names it, so the caller can first take note of the new connection.
        """
        out: list[dict] = []
        stale = 0
        current = self.generation if generation is None else int(generation)
        while self._inbox and len(out) < limit:
            g, fields = self._inbox[0]
            if g > current:
                break
            self._inbox.popleft()
            if g < current:
                stale += 1
                continue
            out.append(fields)
        if stale:
            log.info("dropped %d command(s) of an earlier connection", stale)
        return out

    def close(self) -> None:
        self._stop.set()
        try:
            self._listener.close()
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


__all__ = ["EngineServer", "RECEIVE_POLL_S"]
