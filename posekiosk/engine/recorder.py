"""Administrator test recordings: the engine's results stream and, only on request, camera frames, written to disk.

Nothing is recorded unless an administrator starts it (protocol command ``record``). A recording is a folder under
the data root's ``recordings`` directory holding:

* ``meta.json`` - when, engine version, camera status and model, pose devices, options; rewritten with a summary at
  the end;
* ``stream.jsonl`` - one line per processed frame (frame id, capture time, people, landmark pixels rounded to 0.1 px
  and confidences to 0.001, runner states) and one line per event; no pixels;
* ``frames/<frame id>.npy`` - **only with frames on** (the admin page shows a privacy warning first): raw NV12 camera
  frames, every ``frame_every``-th frame, for accuracy annotation (docs/KPI_PROTOCOL.md) or to replay a session through
  the engine (``python -m posekiosk.engine --replay <recording>\\frames``).

Writing happens on a background thread through a bounded queue: when the disk cannot keep up, items are dropped and
counted instead of slowing the pipeline. A recording ends by itself after ``max_seconds`` or once ``max_bytes`` have
been written, and refuses to start frames when the disk has less than ``min_free_bytes`` free.
"""
from __future__ import annotations

import json
import logging
import pathlib
import queue
import shutil
import threading
import time
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

_STOP = object()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    return value


class Recorder:
    """One recording. Create it to start; call :meth:`frame` / :meth:`event` from the pipeline; :meth:`stop` ends it."""

    def __init__(self, root: pathlib.Path, *, frames: bool = False, frame_every: int = 15,
                 max_seconds: float = 300.0, max_bytes: int = 1_500_000_000, min_free_bytes: int = 4_000_000_000,
                 meta: dict | None = None) -> None:
        root = pathlib.Path(root)
        root.mkdir(parents=True, exist_ok=True)
        if frames:
            free = shutil.disk_usage(root).free
            if free < min_free_bytes:
                raise RuntimeError(f"only {free / 1e9:.1f} GB free on the data disk; frames need at least "
                                   f"{min_free_bytes / 1e9:.1f} GB")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = root / stamp
        n = 2
        while path.exists():
            path = root / f"{stamp}-{n}"
            n += 1
        path.mkdir()
        if frames:
            (path / "frames").mkdir()
        self.path = path
        self.frames_on = bool(frames)
        self.frame_every = max(1, int(frame_every))
        self.max_seconds = float(max_seconds)
        self.max_bytes = int(max_bytes)
        self.meta = dict(meta or {})
        self.meta.update({"format": "posekiosk.recording/1", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                          "frames": self.frames_on, "frame_every": self.frame_every,
                          "max_seconds": self.max_seconds, "max_bytes": self.max_bytes})
        self._write_meta()
        self.t0 = time.monotonic()
        self.lines = 0
        self.frames_written = 0
        self.bytes = 0
        self.dropped = 0
        self._seen = 0
        self._pending_npy = 0  #: frames queued but not yet on disk
        self.max_pending_frames = 8  #: about 25 MB of 1080p NV12 at most waiting in memory
        self.reason = ""
        self.finished = threading.Event()  #: set once the recording has ended (stop, time or size limit, error)
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._stream = open(self.path / "stream.jsonl", "w", encoding="utf-8", newline="\n")
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()
        log.info("recording to %s (frames %s)", self.path, "on" if self.frames_on else "off")

    # ------------------------------------------------------------------------------------------------ producer side
    @property
    def active(self) -> bool:
        return not self.finished.is_set() and not self.reason

    def frame(self, fields: dict, arrays: dict, frame: object | None = None) -> None:
        """Record one processed frame (the fields and arrays of the ``frame`` message, and optionally its pixels)."""
        if not self.active:
            return
        if time.monotonic() - self.t0 > self.max_seconds:
            self._end("time limit")
            return
        line = {"type": "frame", "frame_id": fields.get("frame_id"), "t_capture_ns": fields.get("t_capture_ns"),
                "t_done_ns": fields.get("t_done_ns"), "mode": fields.get("mode"),
                "people": fields.get("people", []), "runners": fields.get("runners", [])}
        if "xy" in arrays:  # rounded in float64 so the JSON reads 10.1, not 10.100000381469727
            line["xy"] = np.round(np.asarray(arrays["xy"], dtype=np.float64), 1)
        if "conf" in arrays:
            line["conf"] = np.round(np.asarray(arrays["conf"], dtype=np.float64), 3)
        self._seen += 1
        if self.frames_on and frame is not None and (self._seen - 1) % self.frame_every == 0:
            if self._pending_npy >= self.max_pending_frames:  # the disk is behind: skip these pixels, keep the line
                self.dropped += 1
            else:
                data = np.array(np.asarray(frame.data, dtype=np.uint8).reshape(-1), copy=True)
                name = f"{int(fields.get('frame_id', self._seen)):08d}.npy"
                line["frame_file"] = name
                line["image"] = [int(frame.width), int(frame.height)]
                self._pending_npy += 1
                if not self._put(("npy", name, data)):
                    self._pending_npy -= 1
                    line.pop("frame_file")
        self._put(("line", line))

    def event(self, fields: dict) -> None:
        if self.active:
            self._put(("line", {"type": "event", **fields}))

    def stop(self, reason: str = "stopped by the administrator", timeout: float = 10.0) -> dict:
        """End the recording, wait for the writer, and return the summary."""
        self._end(reason)
        self._thread.join(timeout)
        return self.summary()

    def summary(self) -> dict:
        return {"path": str(self.path), "seconds": round(time.monotonic() - self.t0, 1), "lines": self.lines,
                "frames_written": self.frames_written, "bytes": self.bytes, "dropped": self.dropped,
                "frames": self.frames_on, "active": self.active, "reason": self.reason}

    # ------------------------------------------------------------------------------------------------ internals
    def _end(self, reason: str) -> None:
        if not self.reason:
            self.reason = reason
            try:
                self._q.put_nowait(_STOP)
            except queue.Full:  # the writer notices ``reason`` once it has drained the queue
                pass

    def _put(self, item: tuple) -> bool:
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _write_meta(self) -> None:
        (self.path / "meta.json").write_text(json.dumps(_jsonable(self.meta), indent=1, ensure_ascii=False),
                                             encoding="utf-8")

    def _run(self) -> None:
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.25)
                except queue.Empty:
                    if self.reason:
                        break
                    continue
                if item is _STOP:
                    break
                kind = item[0]
                if kind == "npy":
                    self._pending_npy -= 1
                    if self.reason == "size limit":  # out of budget: no more pixels, but finish the queued lines
                        continue
                if kind == "line":
                    text = json.dumps(_jsonable(item[1]), separators=(",", ":"), ensure_ascii=False)
                    self._stream.write(text + "\n")
                    self.lines += 1
                    self.bytes += len(text) + 1
                elif kind == "npy":
                    if self.bytes + item[2].nbytes > self.max_bytes:
                        self._end("size limit")
                        continue
                    np.save(self.path / "frames" / item[1], item[2])
                    self.frames_written += 1
                    self.bytes += item[2].nbytes + 128
                if self.bytes > self.max_bytes:
                    self._end("size limit")
        except Exception as exc:  # noqa: BLE001 - a full disk must never take the engine down
            log.exception("recording failed")
            if not self.reason:
                self.reason = f"error: {exc}"[:200]
        finally:
            try:
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.meta["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            self.meta["summary"] = {k: v for k, v in self.summary().items() if k != "active"}
            try:
                self._write_meta()
            except Exception:  # noqa: BLE001
                pass
            self.finished.set()
            log.info("recording ended (%s): %s", self.reason or "stopped", self.path)


__all__ = ["Recorder"]
