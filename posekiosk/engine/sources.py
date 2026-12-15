"""Frame sources other than a live camera, for development and testing.

``ReplaySource`` loops NV12 frames stored as ``.npy`` arrays (raw NV12 buffers, ``uint8[H*3/2*W]`` or
``uint8[H*3/2, W]``) at a fixed rate, stamped with the current monotonic time, so the whole engine - pose model on the
GPU, tracking, runners, frame ring, protocol - can run without a camera. Two kinds of input:

* single ``.npy`` files (stills, e.g. from ``research/bench/live/03_make_replay.py``): each is shown for
  ``still_seconds`` before the next one;
* directories, e.g. the ``frames`` folder of an administrator test recording (``posekiosk.engine.recorder``): every
  ``.npy`` inside, in name order, one per frame, read lazily (memory-mapped) so long recordings need little memory.
"""
from __future__ import annotations

import pathlib
import threading
import time

import numpy as np

from ..perception.imaging import Frame


class ReplaySource:
    def __init__(self, paths: list[pathlib.Path], width: int, height: int, fps: float = 30.0,
                 still_seconds: float = 2.0) -> None:
        if not paths:
            raise ValueError("ReplaySource needs at least one .npy file or directory")
        self.need = width * height * 3 // 2
        #: (path, frames to show it for); directory entries show each file for one frame
        self.items: list[tuple[pathlib.Path, int]] = []
        hold = max(1, int(round(fps * still_seconds)))
        for p in paths:
            p = pathlib.Path(p)
            if p.is_dir():
                files = sorted(p.glob("*.npy"))
                if not files:
                    raise ValueError(f"{p}: no .npy frames inside")
                self.items.extend((f, 1) for f in files)
            else:
                self.items.append((p, hold))
        self._check(self.items[0][0])
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self._cycle = sum(n for _, n in self.items)
        self._cache: dict[pathlib.Path, np.ndarray] = {}
        self._n = 0
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self.cfg = type("ReplayCfg", (), {"delay_ms": 0.0, "rotation_deg": 0})()

    def _check(self, path: pathlib.Path) -> np.ndarray:
        data = np.load(str(path), mmap_mode="r").reshape(-1)
        if data.size != self.need:
            raise ValueError(f"{path.name}: expected {self.need} bytes of NV12, got {data.size}")
        return data

    def _frame_data(self, n: int) -> np.ndarray:
        k = n % self._cycle
        for path, count in self.items:
            if k < count:
                break
            k -= count
        data = self._cache.get(path)
        if data is None:
            data = np.ascontiguousarray(self._check(path), dtype=np.uint8)
            if len(self.items) <= 64:  # stills: keep them; long recordings: read each frame when it is due
                self._cache[path] = data
        return data

    def start(self) -> "ReplaySource":
        self._t0 = time.monotonic()
        return self

    def stop(self) -> None:
        pass

    def latest(self, after_id: int = 0, timeout: float = 0.5) -> Frame | None:
        with self._lock:
            target = self._t0 + (self._n + 1) / self.fps
            delay = target - time.monotonic()
            if delay > timeout:
                time.sleep(timeout)
                return None
            if delay > 0:
                time.sleep(delay)
            data = self._frame_data(self._n)
            self._n += 1
            return Frame("nv12", data, self.width, self.height, frame_id=self._n, t_capture_ns=time.monotonic_ns())

    def describe(self) -> dict:
        return {"ok": True, "device": "replay", "mode": f"NV12 {self.width}x{self.height}@{self.fps:g} (replay)",
                "fps": self.fps, "frames": self._n, "repeats_ratio": 0.0, "reconnects": 0, "error": "",
                "controls": {}, "modes": [], "devices": ["replay"], "rotation_deg": 0, "delay_ms": 0.0}


__all__ = ["ReplaySource"]
