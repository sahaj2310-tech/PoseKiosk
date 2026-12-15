"""Camera capture: Media Foundation Source Reader in a dedicated thread, NV12 frames, newest-frame mailbox.

Design (measured basis: research/notes/E4_capture.md):

* **Explicit mode choice.** Every native type of every stream is enumerated and ranked (``rank_modes``): frame-rate
  tier first, then size close to the target, then how cheaply we can obtain NV12 (native NV12 / YUY2 < NV12 that the
  Windows Frame Server synthesises from MJPEG < MJPEG decoded in-process < H.264). NV12 is what the rest of the
  system consumes (fused GPU crops, Qt video output), so no JPEG decoding happens in our process when avoidable.
* **Newest frame wins.** The reader thread copies each sample into a one-slot mailbox; consumers always get the newest
  frame and never a backlog (the Source Reader itself queues about five samples).
* **Timestamps** are host arrival times (``time.monotonic_ns``, QueryPerformanceCounter based); device timestamps
  repeat and jump on real cameras. A per-camera constant for the light-to-arrival delay is kept in ``delay_ms``.
* **Controls are written only while frames flow** (an idle write of Brightness / Contrast / Sharpness crashes the dev
  camera's firmware). ``CameraConfig.controls`` (the saved settings, e.g. the power-line frequency, which defaults to
  60 Hz for Korea, plus whatever ``set_control`` wrote) is applied once frames flow in every session - after the
  start, every reopen (another device or mode) and every reconnect - and ``CameraConfig.exposure_lock`` is applied
  by :class:`ExposureHold` in every session as well.
* **Repeated-picture monitor**: some cameras keep the nominal rate but repeat pictures under long exposures; the share
  of repeats is reported so the caller can react (e.g. lock exposure).
* **Watchdog**: read errors or a silent device lead to close → wait for the device → reopen with the same mode.
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .imaging import Frame

log = logging.getLogger(__name__)

UNCOMPRESSED = {"NV12": 0, "YUY2": 1}
#: Frames of a session before any control is written (the stream must be running; see the module docstring).
CONTROLS_AFTER_FRAMES = 10
#: UVC control flags (``posekiosk.perception.mf.FLAG_AUTO`` / ``FLAG_MANUAL``; repeated here, so this module needs no
#: comtypes).
FLAG_AUTO, FLAG_MANUAL = 0x1, 0x2
#: The controls ``camera.exposure_lock`` holds.
HOLD_CONTROLS = ("Exposure", "WhiteBalance")


@dataclass(slots=True, frozen=True)
class CameraMode:
    stream: int
    index: int
    subtype: str
    width: int
    height: int
    fps: float
    synthesized: bool = False  #: NV12 that the Frame Server derives from a compressed type of the same stream

    def label(self) -> str:
        tag = " (frame server)" if self.synthesized else ""
        return f"{self.subtype} {self.width}x{self.height}@{self.fps:g} s{self.stream}{tag}"


def modes_from_types(types: list[dict]) -> list[CameraMode]:
    """Native types → modes, flagging NV12 types that duplicate an MJPEG type of the same stream, size and rate."""
    video = [t for t in types if t.get("major") == "Video" and t.get("width") and t.get("fps")]
    mjpg = {(t["stream"], t["width"], t["height"], round(t["fps"], 2)) for t in video if t["subtype"] == "MJPG"}
    out = []
    for t in video:
        key = (t["stream"], t["width"], t["height"], round(t["fps"], 2))
        out.append(CameraMode(t["stream"], t["index"], t["subtype"], t["width"], t["height"], float(t["fps"]),
                              synthesized=t["subtype"] == "NV12" and key in mjpg))
    return out


def _codec_cost(m: CameraMode) -> int:
    if m.subtype in UNCOMPRESSED and not m.synthesized:
        return 0
    if m.synthesized:
        return 1
    if m.subtype == "MJPG":
        return 2
    if m.subtype in ("H264", "HEVC"):
        return 4
    return 3


def rank_modes(modes: list[CameraMode], target_fps: float = 30.0, target_size: tuple[int, int] = (1920, 1080),
               min_fps: float = 15.0, min_short_side: int = 480) -> list[CameraMode]:
    """Order modes best-first (rule of E4 section 8, adapted to an NV12 pipeline)."""
    tw, th = target_size

    def key(m: CameraMode):
        usable = m.fps >= min_fps and min(m.width, m.height) >= min_short_side
        reaches = m.fps >= 0.9 * target_fps
        # distance to the wanted size; smaller than wanted costs twice as much as larger
        dw = (tw - m.width) * 2 if m.width < tw else (m.width - tw)
        dh = (th - m.height) * 2 if m.height < th else (m.height - th)
        return (not usable, not reaches, dw + dh, _codec_cost(m), -m.fps, m.stream, m.index)

    return sorted(modes, key=key)


def parse_mode_preference(text: str) -> tuple[int, int, float | None, str | None] | None:
    """``"WIDTHxHEIGHT[@FPS][:FOURCC]"`` (the ``camera.preferred_modes`` format) → (width, height, fps, fourcc).

    Returns None for text that does not follow the format.
    """
    body, _, fourcc = str(text).strip().partition(":")
    size, _, fps = body.partition("@")
    w, _, h = size.lower().partition("x")
    try:
        return int(w), int(h), (float(fps) if fps else None), (fourcc.strip().upper() or None)
    except ValueError:
        return None


def prefer_modes(modes: list[CameraMode], preferences: list[str], target_fps: float = 30.0,
                 target_size: tuple[int, int] = (1920, 1080)) -> CameraMode | None:
    """The best mode matching the first preference that any mode matches (None when none does).

    Within one preference the general ranking decides, so "1920x1080@30" picks NV12 over MJPEG when both exist.
    """
    ranked = rank_modes(modes, target_fps, target_size)
    for text in preferences:
        pref = parse_mode_preference(text)
        if pref is None:
            continue
        w, h, fps, fourcc = pref
        for m in ranked:
            if (m.width, m.height) != (w, h):
                continue
            if fps is not None and m.fps < 0.9 * fps:
                continue
            if fourcc is not None and m.subtype.upper() != fourcc:
                continue
            return m
    return None


def yuy2_to_nv12(buf: np.ndarray, width: int, height: int) -> np.ndarray:
    """Packed YUY2 (Y0 U Y1 V) → NV12, keeping every other chroma row (4:2:2 → 4:2:0)."""
    a = np.asarray(buf, dtype=np.uint8).reshape(height, width * 2)
    y = a[:, 0::2]
    u = a[0::2, 1::4]
    v = a[0::2, 3::4]
    uv = np.empty((height // 2, width), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.concatenate((y.reshape(-1), uv.reshape(-1)))


def rotate_nv12(data: np.ndarray, width: int, height: int, degrees: int) -> tuple[np.ndarray, int, int]:
    """Rotate an NV12 frame by a multiple of 90 degrees (clockwise). Returns (data, width, height)."""
    k = (-(degrees // 90)) % 4  # np.rot90 rotates counter-clockwise
    if k == 0:
        return data, width, height
    y = data[: width * height].reshape(height, width)
    uv = data[width * height :].reshape(height // 2, width // 2, 2)
    y2 = np.ascontiguousarray(np.rot90(y, k))
    uv2 = np.ascontiguousarray(np.rot90(uv, k))
    return np.concatenate((y2.reshape(-1), uv2.reshape(-1))), y2.shape[1], y2.shape[0]


@dataclass(slots=True, frozen=True)
class FrameStats:
    """What the exposure hold looks at in every frame (measured on sparse thumbnails, cheap)."""

    luma: float  #: mean Y, 0..255
    u: float  #: mean U, 0..255 (128 = neutral)
    v: float  #: mean V
    repeated: bool  #: the picture repeats the previous one (a long exposure at a nominal frame rate)


def frame_stats(data: np.ndarray, width: int, height: int,
                prev_thumb: np.ndarray | None = None) -> tuple[FrameStats, np.ndarray]:
    """Statistics of one NV12 frame and its luma thumbnail (for the next call's repeat check)."""
    thumb = data[: width * height].reshape(height, width)[::24, ::24].astype(np.int16)
    uv = data[width * height : width * height + width * (height // 2)].reshape(height // 2, width // 2, 2)[::12, ::12]
    repeated = prev_thumb is not None and prev_thumb.shape == thumb.shape and float(
        np.abs(thumb - prev_thumb).mean()) < 0.05
    mean_uv = uv.reshape(-1, 2).mean(axis=0) if uv.size else np.array([128.0, 128.0])
    return FrameStats(float(thumb.mean()), float(mean_uv[0]), float(mean_uv[1]), bool(repeated)), thumb


class ExposureHold:
    """``camera.exposure_lock``: hold exposure and white balance at what the automatic control chose - verified.

    One instance per camera session (and per change of the setting), stepped once per frame on the capture thread,
    because controls may only be written while frames flow.

    UVC drivers differ in what they report while in automatic mode: some return the value the automatic control is
    using, others the last manual value or the power-on default. The development camera returned -13 throughout 20 s of
    automatic operation, and writing a reported value back as a manual one gave a black picture or 7.5 real pictures
    per second (research/notes/E4_capture.md sections 4.1, 4.4, 4.5). So a hold is only kept after checking the
    picture: brightness, colour and the share of repeated pictures are measured just before the write and about a
    second after it; when brightness or repeats changed noticeably everything goes back to automatic, when only the
    colour changed white balance does, and :attr:`reason` says why in plain words.

    With the lock off, a control the camera reports as manual is set back to automatic (once per session); controls
    written by hand (``set_camera {controls}``, listed in ``skip``) are left alone.

    States: ``release`` -> ``off`` (lock off); ``start`` -> ``settle`` -> ``verify`` -> ``held`` | ``refused``
    (lock on); ``unsupported`` (no exposure control) and ``manual`` (exposure was set by hand).
    """

    SETTLE_FRAMES = 60  #: ~2 s of automatic operation before the reference (re-convergence takes > 1.5 s, E4 4.1)
    BASE_FRAMES = 15  #: reference window: the last frames before the write
    VERIFY_DELAY = 30  #: ~1 s after the write: exposure shows within 0.1-0.8 s, white balance after ~0.7 s (E4 4.1)
    VERIFY_FRAMES = 15  #: measurement window after the delay
    LUMA_TOL = 0.25  #: relative change of the mean brightness that refuses the hold ...
    LUMA_TOL_ABS = 8.0  #: ... but never less than this many grey levels (dark scenes are noisy in relative terms)
    CHROMA_TOL = 4.0  #: change of the mean U or V (levels) that refuses the white-balance hold
    REPEAT_RISE = 0.25  #: rise of the repeated-picture share that refuses the hold (exposure too long for the rate)

    def __init__(self, want: bool, skip: frozenset[str] | set[str] = frozenset(), refused: str = "") -> None:
        self.want = bool(want)
        self.skip = frozenset(skip)
        self.state = "start" if self.want else "release"
        self.reason = ""
        self.values: dict[str, int] = {}  #: control -> value held
        self._n = 0
        self._recent: collections.deque[FrameStats] = collections.deque(
            maxlen=max(self.BASE_FRAMES, self.VERIFY_FRAMES))
        self._base: tuple[float, float, float, float] | None = None
        if self.want and "Exposure" in self.skip:
            self._finish("manual", "exposure was set by hand (set_camera); the lock leaves it alone")
        elif self.want and refused:  # this camera refused it earlier in this run: no second wrong second
            self.state, self.reason = "refused", refused

    @property
    def locked(self) -> bool:
        return self.state == "held"

    @property
    def done(self) -> bool:
        return self.state in ("off", "held", "refused", "unsupported", "manual")

    def describe(self) -> dict:
        return {"wanted": self.want, "state": self.state, "reason": self.reason, "values": dict(self.values)}

    # ------------------------------------------------------------------------------------------------------- steps
    def step(self, controls: object | None, stats: FrameStats | None) -> None:
        """Advance by one frame; ``controls`` is the camera's ``mf.Controls`` (None when it has none)."""
        if self.done:
            return
        names = [n for n in HOLD_CONTROLS if n not in self.skip]
        if controls is None:
            self._finish("unsupported" if self.want else "off", "the camera offers no exposure control"
                         if self.want else "")
            return
        if self.state == "release":
            for name in names:
                cur = self._read(controls, name)
                if cur is not None and cur[1] & FLAG_MANUAL and self._write(controls, name, cur[0], auto=True):
                    log.info("camera %s set back to automatic (exposure lock off)", name)
            self._finish("off", "")
            return
        if stats is not None:
            self._recent.append(stats)
        self._n += 1
        if self.state == "start":
            exposure = self._read(controls, "Exposure")
            if exposure is None:
                self._finish("unsupported", "the camera offers no exposure control")
                return
            for name in names:  # measure the reference with the automatic controls running
                cur = exposure if name == "Exposure" else self._read(controls, name)
                if cur is not None and cur[1] & FLAG_MANUAL:
                    self._write(controls, name, cur[0], auto=True)
            self._goto("settle")
        elif self.state == "settle":
            if self._n < self.SETTLE_FRAMES or len(self._recent) < self.BASE_FRAMES:
                return
            self._base = self._window(self.BASE_FRAMES)
            self.values = {}
            for name in names:
                cur = self._read(controls, name)
                if cur is not None and self._write(controls, name, cur[0], auto=False):
                    self.values[name] = cur[0]
            if "Exposure" not in self.values:
                self._revert(controls)
                self._finish("unsupported", "the camera refused a fixed exposure")
                return
            self._goto("verify")
        elif self.state == "verify":
            if self._n < self.VERIFY_DELAY + self.VERIFY_FRAMES or self._base is None:
                return
            luma0, u0, v0, rep0 = self._base
            luma1, u1, v1, rep1 = self._window(self.VERIFY_FRAMES)
            if abs(luma1 - luma0) > max(self.LUMA_TOL_ABS, self.LUMA_TOL * luma0):
                self._revert(controls)
                self._finish("refused", f"the picture became {'darker' if luma1 < luma0 else 'brighter'} when the "
                             "exposure was fixed (the camera does not report its automatic exposure); exposure stays "
                             "automatic")
                return
            if rep1 - rep0 > self.REPEAT_RISE:
                self._revert(controls)
                self._finish("refused", "pictures started to repeat when the exposure was fixed (too long for the "
                             "frame rate); exposure stays automatic")
                return
            note = ""
            if "WhiteBalance" in self.values and max(abs(u1 - u0), abs(v1 - v0)) > self.CHROMA_TOL:
                self._revert(controls, ("WhiteBalance",))
                note = "the colours changed when the white balance was fixed; white balance stays automatic"
            self._finish("held", note)

    # ------------------------------------------------------------------------------------------------- helpers
    def _goto(self, state: str) -> None:
        self.state = state
        self._n = 0

    def _finish(self, state: str, reason: str) -> None:
        self.state = state
        self.reason = reason
        if reason and state != "off":
            log.info("camera exposure lock: %s - %s", state, reason)

    def _window(self, n: int) -> tuple[float, float, float, float]:
        last = list(self._recent)[-n:]
        return (float(np.median([s.luma for s in last])), float(np.median([s.u for s in last])),
                float(np.median([s.v for s in last])), float(np.mean([s.repeated for s in last])))

    def _revert(self, controls: object, names: tuple[str, ...] | None = None) -> None:
        for name in list(names or self.values):
            value = self.values.pop(name, None)
            if value is not None:
                self._write(controls, name, value, auto=True)

    @staticmethod
    def _read(controls: object, name: str) -> tuple[int, int] | None:
        try:
            value, flags = controls.get(name)
            return int(value), int(flags)
        except Exception:  # noqa: BLE001 - unsupported control or a driver error
            return None

    @staticmethod
    def _write(controls: object, name: str, value: int, auto: bool) -> bool:
        try:
            controls.set(name, int(value), FLAG_AUTO if auto else FLAG_MANUAL)
            return True
        except Exception as exc:  # noqa: BLE001 - refused value or unsupported mode
            log.info("camera %s could not be set %s: %s", name, "automatic" if auto else "manual",
                     str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__)
            return False


@dataclass(slots=True)
class CameraConfig:
    device: str | int | None = None  #: friendly-name substring or index; None = first camera
    target_fps: float = 30.0
    target_size: tuple[int, int] = (1920, 1080)
    mode_label: str | None = None  #: force a mode by its ``CameraMode.label()``
    preferred_modes: list[str] = field(default_factory=list)  #: "WxH[@FPS][:FOURCC]" tried in order (settings)
    rotation_deg: int = 0  #: clockwise rotation applied to frames (camera mounted sideways / upside down)
    #: written once frames flow, in every session: {name: (value, auto)} (``posekiosk.perception.mf`` control names)
    controls: dict[str, tuple[int, bool]] = field(default_factory=lambda: {"PowerlineFrequency": (2, False)})
    #: the entries of ``controls`` that came from a saved setting (``posekiosk.engine.pipeline.camera_config_from_settings``):
    #: a setting changed to "leave it to the camera" removes its own entry, never one written with ``set_camera``
    settings_controls: dict[str, tuple[int, bool]] = field(default_factory=dict)
    #: hold exposure and white balance where the camera allows (``ExposureHold``); False sets them back to automatic
    exposure_lock: bool = False
    #: device name -> why its lock was refused in this run: later sessions (reconnects, reopens) do not try again, each
    #: try costs about a second of a wrong picture; asking for the lock again (``set_exposure_lock``) clears it
    exposure_refused: dict[str, str] = field(default_factory=dict)
    delay_ms: float = 110.0  #: light-to-arrival delay of the camera (E4: ~105-143 ms for the dev camera, MJPEG 1080p30)
    stall_timeout_s: float = 2.0
    reopen_backoff_s: float = 1.0


@dataclass(slots=True)
class CameraStatus:
    ok: bool = False
    device: str = ""
    mode: str = ""
    fps: float = 0.0
    frames: int = 0
    repeats_ratio: float = 0.0
    reconnects: int = 0
    last_error: str = ""
    controls: dict = field(default_factory=dict)


class CameraSource:
    """A camera delivering NV12 ``Frame`` objects from a background thread. ``latest()`` returns the newest frame."""

    def __init__(self, cfg: CameraConfig | None = None) -> None:
        self.cfg = cfg or CameraConfig()
        self.status = CameraStatus()
        self._lock = threading.Condition()
        self._frame: Frame | None = None
        self._next_id = 1
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pending_controls: list[tuple[str, int, bool]] = []
        self._applied_initial = False  #: ``cfg.controls`` written in this session
        self._hold: ExposureHold | None = None  #: ``cfg.exposure_lock`` in this session (capture thread)
        self._hold_reset = False  #: the lock setting changed: start a new hold
        self.modes: list[CameraMode] = []
        self.mode: CameraMode | None = None
        self.devices: list[str] = []  #: friendly names of every camera found at the last (re)open
        self._arrivals: list[int] = []
        self._prev_thumb: np.ndarray | None = None
        self._repeat_hist: list[bool] = []
        self._last_stats: FrameStats | None = None

    # ------------------------------------------------------------------------------------------------ public API
    def start(self) -> "CameraSource":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        with self._lock:
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None

    def latest(self, after_id: int = 0, timeout: float = 0.5) -> Frame | None:
        """Newest frame with ``frame_id > after_id``; waits up to ``timeout`` seconds for one."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while not self._stop.is_set():
                f = self._frame
                if f is not None and f.frame_id > after_id:
                    return f
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._lock.wait(remaining)
        return None

    def set_control(self, name: str, value: int, auto: bool = False) -> None:
        """Queue a control write; it is applied by the capture thread while frames are flowing, and again in every
        later session (it is kept in ``cfg.controls``)."""
        with self._lock:
            self._pending_controls.append((name, int(value), bool(auto)))
            self.cfg.controls[name] = (int(value), bool(auto))

    def set_exposure_lock(self, on: bool) -> None:
        """Hold exposure and white balance (verified, see :class:`ExposureHold`) or set them back to automatic; applied
        by the capture thread while frames are flowing, and in every later session."""
        on = bool(on)
        with self._lock:
            self.cfg.exposure_lock = on
            if on:
                self.cfg.exposure_refused.clear()  # asked (again): every camera gets a fresh try
            hold = self._hold
            # a change starts over; asking again for a lock that was refused tries again; a running or kept hold stays
            if hold is None or hold.want != on or (on and hold.done and not hold.locked):
                self._hold_reset = True

    def describe(self) -> dict:
        s = self.status
        hold = self._hold
        return {"ok": s.ok, "device": s.device, "mode": s.mode, "fps": round(s.fps, 2), "frames": s.frames,
                "repeats_ratio": round(s.repeats_ratio, 3), "reconnects": s.reconnects, "error": s.last_error,
                "controls": dict(s.controls), "modes": [m.label() for m in self.modes[:12]],
                "devices": list(self.devices), "rotation_deg": int(self.cfg.rotation_deg) % 360,
                "delay_ms": float(self.cfg.delay_ms),
                "exposure_locked": bool(hold is not None and hold.locked),
                "exposure_lock": hold.describe() if hold is not None else {
                    "wanted": bool(self.cfg.exposure_lock), "state": "pending", "reason": "", "values": {}}}

    # ------------------------------------------------------------------------------------------------ internals
    def _choose_device(self, devices: list[dict]) -> dict | None:
        if not devices:
            return None
        pref = self.cfg.device
        if isinstance(pref, int) and 0 <= pref < len(devices):
            return devices[pref]
        if isinstance(pref, str) and pref:
            for d in devices:
                if pref.lower() in (d.get("name") or "").lower():
                    return d
        return devices[0]

    def _choose_mode(self) -> CameraMode | None:
        ranked = rank_modes(self.modes, self.cfg.target_fps, self.cfg.target_size)
        if self.cfg.mode_label:
            for m in ranked:
                if m.label() == self.cfg.mode_label:
                    return m
        preferred = prefer_modes(self.modes, list(self.cfg.preferred_modes), self.cfg.target_fps, self.cfg.target_size)
        if preferred is not None:
            return preferred
        return ranked[0] if ranked else None

    def _open(self, mf: object):
        devices = mf.enum_video_devices()
        self.devices = [str(d.get("name") or "") for d in devices]
        dev = self._choose_device(devices)
        if dev is None:
            raise RuntimeError("no camera found")
        source = dev["activate"].ActivateObject(mf.byref(mf.IMFMediaSource._iid_)).QueryInterface(mf.IMFMediaSource)
        attrs = mf.create_attributes(4)
        attrs.SetUINT32(mf.byref(mf.MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS), 0)
        attrs.SetUINT32(mf.byref(mf.MF_SOURCE_READER_DISABLE_DXVA), 1)
        attrs.SetUINT32(mf.byref(mf.MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING), 1)
        attrs.SetUINT32(mf.byref(mf.MF_LOW_LATENCY), 1)
        reader = mf.POINTER(mf.IMFSourceReader)()
        mf._check(mf._mfrw.MFCreateSourceReaderFromMediaSource(source, attrs, mf.byref(reader)), "create reader")
        self.modes = modes_from_types(mf.native_types(reader))
        mode = self._choose_mode()
        if mode is None:
            raise RuntimeError("camera offers no usable video mode")
        reader.SetStreamSelection(mf.MF_SOURCE_READER_ALL_STREAMS, 0)
        reader.SetStreamSelection(mode.stream, 1)
        reader.SetCurrentMediaType(mode.stream, None, reader.GetNativeMediaType(mode.stream, mode.index))
        out_fmt = mode.subtype
        if mode.subtype not in UNCOMPRESSED:
            mt = mf.POINTER(mf.IMFMediaType)()
            mf._check(mf._mfplat.MFCreateMediaType(mf.byref(mt)), "MFCreateMediaType")
            mt.SetGUID(mf.byref(mf.MF_MT_MAJOR_TYPE), mf.byref(mf.MFMediaType_Video))
            mt.SetGUID(mf.byref(mf.MF_MT_SUBTYPE), mf.byref(mf.video_format_guid("NV12")))
            mt.SetUINT64(mf.byref(mf.MF_MT_FRAME_SIZE), (mode.width << 32) | mode.height)
            reader.SetCurrentMediaType(mode.stream, None, mt)
            out_fmt = "NV12"
        controls = None
        try:
            controls = mf.Controls(source)
        except Exception as exc:  # noqa: BLE001
            log.info("camera controls unavailable: %s", exc)
        self.mode = mode
        self.status.device = dev.get("name") or ""
        self.status.mode = mode.label()
        log.info("camera %r opened: %s -> %s", self.status.device, mode.label(), out_fmt)
        return source, reader, mode, out_fmt, controls

    def _apply_controls(self, controls: object, items: list[tuple[str, int, bool]]) -> None:
        for name, value, auto in items:
            try:
                flags = 0x1 if auto else 0x2
                controls.set(name, value, flags)
                self.status.controls[name] = {"value": value, "auto": auto}
            except Exception as exc:  # noqa: BLE001 - unsupported control or refused value
                self.status.controls[name] = {"error": str(exc).splitlines()[0][:120]}

    def _publish(self, data: np.ndarray, width: int, height: int, t_ns: int) -> None:
        if self.cfg.rotation_deg % 360:
            data, width, height = rotate_nv12(data, width, height, self.cfg.rotation_deg)
        comparable = self._prev_thumb is not None
        stats, thumb = frame_stats(data, width, height, self._prev_thumb)
        if comparable and self._prev_thumb.shape == thumb.shape:
            self._repeat_hist.append(stats.repeated)
            if len(self._repeat_hist) > 90:
                self._repeat_hist.pop(0)
            self.status.repeats_ratio = sum(self._repeat_hist) / len(self._repeat_hist)
        self._prev_thumb = thumb
        self._last_stats = stats
        self._arrivals.append(t_ns)
        if len(self._arrivals) > 31:
            self._arrivals.pop(0)
        if len(self._arrivals) >= 2:
            span = (self._arrivals[-1] - self._arrivals[0]) / 1e9
            self.status.fps = (len(self._arrivals) - 1) / span if span > 0 else 0.0
        with self._lock:
            self._frame = Frame("nv12", data, width, height, frame_id=self._next_id, t_capture_ns=t_ns)
            self._next_id += 1
            self.status.frames += 1
            self._lock.notify_all()

    def _run(self) -> None:
        import comtypes

        from . import mf

        try:
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        except OSError:
            pass  # already initialised in this thread
        mf.startup()
        try:
            while not self._stop.is_set():
                try:
                    self._session(mf)
                except Exception as exc:  # noqa: BLE001 - any camera failure: report, wait, reopen
                    self.status.ok = False
                    self.status.last_error = str(exc).splitlines()[0][:200]
                    log.warning("camera failure: %s", self.status.last_error)
                if not self._stop.is_set():
                    self.status.reconnects += 1
                    self._stop.wait(self.cfg.reopen_backoff_s)
        finally:
            mf.shutdown()

    def _controls_step(self, controls: object | None, frames_in_session: int, stats: FrameStats | None) -> None:
        """Camera controls for one frame of a session (capture thread): once frames have flowed for a little while,
        write ``cfg.controls`` (once per session), then queued ``set_control`` writes, and step the exposure hold."""
        if frames_in_session < CONTROLS_AFTER_FRAMES:
            return
        with self._lock:
            pending = list(self._pending_controls)
            self._pending_controls.clear()
            if not self._applied_initial:
                # a snapshot under the lock: the engine thread may change cfg.controls at any time
                pending = [(n, int(v), bool(a)) for n, (v, a) in self.cfg.controls.items()] + pending
                self._applied_initial = True
            if self._hold is None or self._hold_reset:
                self._hold = ExposureHold(bool(self.cfg.exposure_lock),
                                          skip=frozenset(self.cfg.controls) & set(HOLD_CONTROLS),
                                          refused=self.cfg.exposure_refused.get(self.status.device, ""))
                self._hold_reset = False
            hold = self._hold
        if controls is not None and pending:
            self._apply_controls(controls, pending)
        was = hold.state
        try:
            hold.step(controls, stats)
        except Exception:  # noqa: BLE001 - the lock must never cost the camera its stream
            log.exception("exposure hold failed")
            hold.state, hold.reason = "unsupported", "internal error (see the engine log)"
        if hold.state == "refused" and was != "refused":
            with self._lock:
                self.cfg.exposure_refused[self.status.device] = hold.reason

    def _new_session(self) -> None:
        """A camera session begins (the start, a reopen with another device or mode, a reconnect): the controls and
        the exposure lock are written again once frames flow."""
        with self._lock:
            self._applied_initial = False
            self._hold = None
            self._prev_thumb = None

    def _session(self, mf: object) -> None:
        source, reader, mode, out_fmt, controls = self._open(mf)
        frames_in_session = 0
        self._new_session()
        try:
            while not self._stop.is_set():
                _stream, flags, _ts, sample = reader.ReadSample(mode.stream, 0)
                t_ns = time.monotonic_ns()
                if flags & 0x1:  # MF_SOURCE_READERF_ERROR
                    raise RuntimeError("camera reported a stream error")
                if flags & 0x2:  # end of stream
                    raise RuntimeError("camera stream ended")
                if not sample:
                    continue
                buf = sample.ConvertToContiguousBuffer()
                ptr, _maxlen, cur = buf.Lock()
                try:
                    raw = np.ctypeslib.as_array((mf.c_ubyte * cur).from_address(ptr)).copy()
                finally:
                    buf.Unlock()
                w, h = mode.width, mode.height
                if out_fmt == "YUY2":
                    data = yuy2_to_nv12(raw, w, h)
                else:
                    need = w * h * 3 // 2
                    if raw.size < need:
                        continue  # truncated sample
                    data = raw[:need]
                self._publish(data, w, h, t_ns)
                frames_in_session += 1
                self.status.ok = True
                self.status.last_error = ""
                self._controls_step(controls, frames_in_session, self._last_stats)
        finally:
            self.status.ok = False
            try:
                reader.Flush(mode.stream)
            except Exception:  # noqa: BLE001
                pass
            try:
                source.Shutdown()
            except Exception:  # noqa: BLE001
                pass


__all__ = ["CameraMode", "modes_from_types", "rank_modes", "parse_mode_preference", "prefer_modes", "yuy2_to_nv12",
           "rotate_nv12", "FrameStats", "frame_stats", "ExposureHold", "CameraConfig", "CameraStatus", "CameraSource",
           "CONTROLS_AFTER_FRAMES", "HOLD_CONTROLS", "FLAG_AUTO", "FLAG_MANUAL"]
