"""``VideoFeed``: pushes engine frames into a QML ``VideoOutput`` (APP_CONTRACT 2.2).

QML: ``VideoOutput { id: out }  VideoFeed { id: feed; videoSink: out.videoSink }``; Python calls
:meth:`VideoFeed.push_frame` with every frame (normally on the GUI thread from the engine link; ``QVideoSink`` is
documented thread-safe, so a worker thread may call it too - property notifications are then queued).

Each frame is copied into a **Qt-owned** ``QVideoFrame`` (map ``WriteOnly``, copy plane by plane honouring
``bytesPerLine``, unmap) so its lifetime is independent of the shared-memory ring the pixels came from. The frames
come from a ring of ``RING`` (3) pre-allocated frames of the current size and format, reused in turn (a 1080p NV12
frame is 3 MB: allocating one per frame churned the heap); the copy stays on the GUI thread, in the same slot as the
overlays, so video and skeletons show the same frame. NV12 is passed through untouched (the GPU converts to RGB);
BGR is widened to BGRX while copying; BGRA is copied as is. The feed never mirrors or crops - ``VideoOutput`` /
``MirrorView`` do.

Several pictures of the same video (the split mirror's cells) add their sinks with :meth:`VideoFeed.addSink`: every
sink gets the same ``QVideoFrame`` (shared by reference), so the pixels are copied once per engine frame whatever the
number of pictures; each visible picture uploads its texture.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
import weakref

import numpy as np
from PySide6.QtCore import Property, QObject, QSize, Signal, Slot
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat, QVideoSink

_log = logging.getLogger(__name__)

PF = QVideoFrameFormat.PixelFormat
#: Accepted ``fmt`` strings -> Qt pixel formats of the frame we allocate.
FORMATS: dict[str, QVideoFrameFormat.PixelFormat] = {
    "nv12": PF.Format_NV12,
    "bgr": PF.Format_BGRX8888,
    "bgr24": PF.Format_BGRX8888,
    "bgrx": PF.Format_BGRX8888,
    "bgra": PF.Format_BGRA8888,
}


def _copy_rows(dst_plane: memoryview, rows: int, bpl: int, src: np.ndarray) -> None:
    """Copy ``src [rows, row_bytes]`` into a mapped plane with stride ``bpl`` (contiguous fast path when equal)."""
    dst = np.frombuffer(dst_plane, dtype=np.uint8)
    row_bytes = src.shape[1]
    if bpl == row_bytes:
        dst[: rows * bpl] = src.reshape(-1)
    else:
        dst[: rows * bpl].reshape(rows, bpl)[:, :row_bytes] = src
    del dst  # no view may outlive unmap()


def fill_frame(frame: QVideoFrame, pixels: np.ndarray, fmt: str, width: int, height: int) -> bool:
    """Copy ``pixels`` into an already allocated ``frame`` of matching format and size. Returns success."""
    if not frame.map(QVideoFrame.MapMode.WriteOnly):
        _log.error("VideoFeed: QVideoFrame.map(WriteOnly) failed")
        return False
    try:
        if fmt == "nv12":
            plane = pixels.reshape(height * 3 // 2, width)
            _copy_rows(frame.bits(0), height, frame.bytesPerLine(0), plane[:height])
            _copy_rows(frame.bits(1), height // 2, frame.bytesPerLine(1), plane[height:])
        elif fmt in ("bgr", "bgr24"):
            src = pixels.reshape(height, width, 3)
            bpl = frame.bytesPerLine(0)
            dst = np.frombuffer(frame.bits(0), dtype=np.uint8)
            px = dst[: height * bpl].reshape(height, bpl)[:, : width * 4].reshape(height, width, 4)
            px[..., :3] = src
            px[..., 3] = 255
            del px, dst
        else:  # bgra / bgrx: four bytes per pixel already
            _copy_rows(frame.bits(0), height, frame.bytesPerLine(0), pixels.reshape(height, width * 4))
    finally:
        frame.unmap()
    return True


#: Pre-allocated frames reused in turn (at least 3: one shown, one being uploaded, one being filled).
RING = 3


def checked_pixels(pixels: np.ndarray, fmt: str, width: int, height: int) -> np.ndarray | None:
    """``pixels`` as a C-contiguous uint8 array when they match ``fmt`` and the size, else None (logged)."""
    if FORMATS.get(fmt) is None:
        _log.error("VideoFeed: unsupported pixel format %r", fmt)
        return None
    arr = np.asarray(pixels)
    if arr.dtype != np.uint8:
        _log.error("VideoFeed: pixels must be uint8, got %s", arr.dtype)
        return None
    need = {"nv12": width * height * 3 // 2, "bgr": width * height * 3, "bgr24": width * height * 3}.get(
        fmt, width * height * 4)
    if width <= 0 or height <= 0 or arr.size != need or (fmt == "nv12" and (width % 2 or height % 2)):
        _log.error("VideoFeed: %s frame %dx%d needs %d bytes (even size for NV12), got %d", fmt, width, height, need,
                   arr.size)
        return None
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)


def new_frame(fmt: str, width: int, height: int) -> QVideoFrame | None:
    """An empty Qt-owned ``QVideoFrame`` of this format and size (None when it cannot be allocated)."""
    frame = QVideoFrame(QVideoFrameFormat(QSize(width, height), FORMATS[fmt]))
    if not frame.isValid():
        _log.error("VideoFeed: could not allocate a %dx%d %s frame", width, height, fmt)
        return None
    return frame


def make_frame(pixels: np.ndarray, fmt: str, width: int, height: int) -> QVideoFrame | None:
    """A new Qt-owned ``QVideoFrame`` holding a copy of ``pixels`` (``None`` on bad input)."""
    fmt = fmt.lower()
    width, height = int(width), int(height)
    arr = checked_pixels(pixels, fmt, width, height)
    if arr is None:
        return None
    frame = new_frame(fmt, width, height)
    if frame is None:
        return None
    return frame if fill_frame(frame, arr, fmt, width, height) else None


class VideoFeed(QObject):
    """Owns the link to a ``VideoOutput``'s sink and pushes frames into it.

    Properties: ``videoSink`` (QVideoSink, set from QML), ``active`` (when false frames are dropped and the output is
    cleared), read-only ``frameId``, ``frameWidth``, ``frameHeight``, ``frameCount``, ``lastPushMs``.
    """

    videoSinkChanged = Signal()
    activeChanged = Signal()
    frameIdChanged = Signal()
    frameSizeChanged = Signal()
    framePushed = Signal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sink: QVideoSink | None = None
        self._extra: list[QVideoSink] = []
        self._active = True
        self._frame_id = -1
        self._size = (0, 0)
        self._count = 0
        self._last_ms = 0.0
        self._lock = threading.Lock()
        # frame ring: (format, width, height) and the pre-allocated frames reused in turn
        self._ring_key: tuple[str, int, int] | None = None
        self._ring: list[QVideoFrame] = []
        self._ring_next = 0
        self._last_frame: QVideoFrame | None = None
        #: Diagnostics: frames allocated so far (stays at RING per size and format).
        self.allocations = 0
        # PySide6 6.12 keeps the Python wrapper of every QML-created Python object after its C++ object is gone (see
        # posekiosk.app.items.skeleton): a feed of a page that was left kept its frame ring - three 1080p NV12 frames,
        # about 9 MB - for the life of the process (2026-11-15 stability run, app memory +130-190 MB/h: every admin
        # page with the live picture made a new feed). When the C++ object goes, the wrapper lets go of everything.
        self.destroyed.connect(functools.partial(_feed_destroyed, weakref.ref(self)))

    def _ring_frame(self, fmt: str, width: int, height: int) -> QVideoFrame | None:
        key = (fmt, width, height)
        if key != self._ring_key:
            self._ring_key, self._ring, self._ring_next = key, [], 0
        if len(self._ring) < RING:
            frame = new_frame(fmt, width, height)
            if frame is None:
                return None
            self.allocations += 1
            self._ring.append(frame)
            return frame
        frame = self._ring[self._ring_next]
        self._ring_next = (self._ring_next + 1) % RING
        return frame

    # ---------------------------------------------------------------------------------------------- pushing
    @Slot(object, str, int, int, int, result=bool)
    def push_frame(self, pixels: np.ndarray, fmt: str, width: int, height: int, frame_id: int = -1) -> bool:
        """Copy one frame into the next frame of the ring and show it on every sink.

        ``pixels``: NV12 as ``uint8[height * 3 / 2, width]`` (or flat), BGR ``uint8[height, width, 3]`` or BGRA
        ``uint8[height, width, 4]``; ``fmt``: ``"nv12"``, ``"bgr"`` or ``"bgra"``. Returns True when shown.
        """
        sink = self._sink
        if not self._active or (sink is None and not self._extra):
            return False
        t0 = time.perf_counter()
        fmt = fmt.lower()
        width, height = int(width), int(height)
        arr = checked_pixels(pixels, fmt, width, height)
        if arr is None:
            return False
        frame = self._ring_frame(fmt, width, height)
        if frame is None or not fill_frame(frame, arr, fmt, width, height):
            return False
        if frame_id >= 0:
            frame.setStartTime(int(frame_id))
        if sink is not None:
            try:
                sink.setVideoFrame(frame)
            except RuntimeError:  # its VideoOutput is gone (the wrapper says so): forget it, never stop the frame
                _log.warning("VideoFeed: the video sink was deleted; it is no longer fed")
                self._sink = None
        for extra in list(self._extra):
            try:
                extra.setVideoFrame(frame)
            except RuntimeError:
                self._extra = [s for s in self._extra if s is not extra]
        self._last_frame = frame
        ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._count += 1
            self._last_ms = ms
            size_changed = self._size != (int(width), int(height))
            self._size = (int(width), int(height))
            id_changed = frame_id != self._frame_id
            self._frame_id = int(frame_id)
        if size_changed:
            self.frameSizeChanged.emit()
        if id_changed:
            self.frameIdChanged.emit()
        self.framePushed.emit(int(frame_id))
        return True

    @Slot()
    def clear(self) -> None:
        """Blank the output (every sink) and free the frame ring."""
        if self._sink is not None:
            self._sink.setVideoFrame(QVideoFrame())
        for extra in self._extra:
            extra.setVideoFrame(QVideoFrame())
        self._last_frame = None
        self._ring_key, self._ring, self._ring_next = None, [], 0

    @Slot()
    def release(self) -> None:
        """Let go of every frame and sink without touching them (the feed is being destroyed, or its page is gone:
        a sink may already be deleted). Pushing again re-creates the ring."""
        self._drop()

    def _drop(self) -> None:
        self._sink = None
        self._extra = []
        self._last_frame = None
        self._ring_key, self._ring, self._ring_next = None, [], 0

    def holds_frames(self) -> bool:
        """True while the feed keeps any frame (leak checks: a released feed keeps none)."""
        return bool(self._ring) or self._last_frame is not None

    @Slot(QObject)
    def addSink(self, sink: QObject) -> None:  # noqa: N802 - QML API
        """Show the same frames on another ``QVideoSink`` (VideoOutput.videoSink) too; it gets the current frame at
        once. No second pixel copy: every sink shares the frame."""
        if not isinstance(sink, QVideoSink) or sink is self._sink or any(s is sink for s in self._extra):
            return
        self._extra.append(sink)
        if self._last_frame is not None and self._active:
            sink.setVideoFrame(self._last_frame)

    @Slot(QObject)
    def removeSink(self, sink: QObject) -> None:  # noqa: N802 - QML API
        """Stop feeding a sink added with :meth:`addSink`."""
        self._extra = [s for s in self._extra if s is not sink]

    def sink_count(self) -> int:
        """Sinks fed by this feed (the main one and the extra ones)."""
        return (1 if self._sink is not None else 0) + len(self._extra)

    # ---------------------------------------------------------------------------------------------- properties
    def _get_sink(self) -> QObject | None:
        return self._sink

    def _set_sink(self, sink: QObject | None) -> None:
        if sink is not None and not isinstance(sink, QVideoSink):
            _log.error("VideoFeed.videoSink must be a QVideoSink (VideoOutput.videoSink), got %s", type(sink).__name__)
            return
        if sink is self._sink:
            return
        self._sink = sink
        self.videoSinkChanged.emit()

    # Declared as QObject: PySide cannot register "QVideoSink*" as a property type; QML assigns VideoOutput.videoSink.
    videoSink = Property(QObject, _get_sink, _set_sink, notify=videoSinkChanged)

    def _get_active(self) -> bool:
        return self._active

    def _set_active(self, v: bool) -> None:
        v = bool(v)
        if v == self._active:
            return
        self._active = v
        if not v:
            self.clear()
        self.activeChanged.emit()

    active = Property(bool, _get_active, _set_active, notify=activeChanged)

    def _get_frame_id(self) -> int:
        return self._frame_id

    frameId = Property(int, _get_frame_id, notify=frameIdChanged)

    def _get_w(self) -> int:
        return self._size[0]

    frameWidth = Property(int, _get_w, notify=frameSizeChanged)

    def _get_h(self) -> int:
        return self._size[1]

    frameHeight = Property(int, _get_h, notify=frameSizeChanged)

    def _get_count(self) -> int:
        return self._count

    frameCount = Property(int, _get_count, notify=frameIdChanged)

    def _get_last_ms(self) -> float:
        return self._last_ms

    lastPushMs = Property(float, _get_last_ms, notify=frameIdChanged)


def _feed_destroyed(ref: weakref.ref, *_: object) -> None:
    """``VideoFeed.destroyed``: the C++ object is going; drop what the (kept) Python wrapper holds."""
    feed = ref()
    if feed is not None:
        feed._drop()


__all__ = ["VideoFeed", "make_frame", "new_frame", "fill_frame", "checked_pixels", "FORMATS", "RING"]
