"""Read-only monitor enumeration and the choice of the kiosk display - standard library and ``ctypes`` only.

Nothing here changes a display setting. :func:`list_monitors` reports every active monitor in physical pixels: it
reads the geometry under a per-monitor-DPI awareness context that is set on the calling thread only for the
duration of the call and then restored (a DPI-unaware process would otherwise see a scaled, virtualised desktop:
1707 x 960 instead of 2560 x 1440 on the development monitor at 150 %).

:func:`choose_kiosk_display` picks the display the kiosk should use and reports how the user-interface canvas has
to be rotated to be as tall as possible. The final panel is a 3840 x 1337 "bar" LCD mounted portrait; Windows may
report it unrotated (landscape), in which case the canvas must be turned by 90 degrees (or 270, depending on how the
panel is mounted - configure ``display.rotation_deg`` when the image is upside down). Nothing is tied to the
development monitor (docs/ARCHITECTURE.md section 11, PROJECT_CONTEXT section 2).

Fail-soft like the rest of :mod:`posekiosk.platform`: no function raises; failures are logged and give empty results.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import re
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

_log = logging.getLogger(__name__)

#: True on Windows; elsewhere the enumeration is empty.
IS_WINDOWS = sys.platform == "win32"
#: A monitor whose long side is at least this many times its short side counts as a stretched "bar" panel
#: (the kiosk panel is 3840 / 1337 = 2.87; 21:9 ultrawide monitors are 2.33-2.39).
BAR_RATIO = 2.5
#: Two monitors whose elongation differs by less than this fraction count as equally tall.
TIE_MARGIN = 0.02

# ----------------------------------------------------------------------------------------------------------- logging
_WARN_LIMIT = 5
_warn_counts: dict[str, int] = {}
_warn_lock = threading.Lock()
_reported_unavailable: set[str] = set()


def _warn(key: str, msg: str, *args: object) -> None:
    with _warn_lock:
        count = _warn_counts.get(key, 0) + 1
        if key in _warn_counts or len(_warn_counts) < 1024:
            _warn_counts[key] = count
    _log.log(logging.WARNING if count <= _WARN_LIMIT else logging.DEBUG, msg, *args)


def _unavailable(what: str) -> None:
    with _warn_lock:
        first = what not in _reported_unavailable
        _reported_unavailable.add(what)
    if first:
        _log.info("%s is not available on this system (%s)", what, sys.platform)


def _failsoft(default: Callable[[], Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # the package contract: never raise into the caller
                _warn(f"exc:{fn.__name__}", "%s failed: %r", fn.__name__, exc)
                return default()

        return wrapper

    return decorate


# ---------------------------------------------------------------------------------------------------- ctypes plumbing
_DWORD = ctypes.c_ulong
_WORD = ctypes.c_ushort
_LONG = ctypes.c_long
_UINT = ctypes.c_uint
_UINT32 = ctypes.c_uint32
_BOOL = ctypes.c_int
_HANDLE = ctypes.c_void_p
_LPARAM = ctypes.c_ssize_t


class _Rect(ctypes.Structure):
    _fields_ = [("left", _LONG), ("top", _LONG), ("right", _LONG), ("bottom", _LONG)]


class _MonitorInfoEx(ctypes.Structure):
    _fields_ = [("cbSize", _DWORD), ("rcMonitor", _Rect), ("rcWork", _Rect), ("dwFlags", _DWORD),
                ("szDevice", ctypes.c_wchar * 32)]


class _PointL(ctypes.Structure):
    _fields_ = [("x", _LONG), ("y", _LONG)]


class _DevModeW(ctypes.Structure):
    """``DEVMODEW`` with the display branch of its unions (220 bytes)."""

    _fields_ = [
        ("dmDeviceName", ctypes.c_wchar * 32), ("dmSpecVersion", _WORD), ("dmDriverVersion", _WORD),
        ("dmSize", _WORD), ("dmDriverExtra", _WORD), ("dmFields", _DWORD),
        ("dmPosition", _PointL), ("dmDisplayOrientation", _DWORD), ("dmDisplayFixedOutput", _DWORD),
        ("dmColor", ctypes.c_short), ("dmDuplex", ctypes.c_short), ("dmYResolution", ctypes.c_short),
        ("dmTTOption", ctypes.c_short), ("dmCollate", ctypes.c_short), ("dmFormName", ctypes.c_wchar * 32),
        ("dmLogPixels", _WORD), ("dmBitsPerPel", _DWORD), ("dmPelsWidth", _DWORD), ("dmPelsHeight", _DWORD),
        ("dmDisplayFlags", _DWORD), ("dmDisplayFrequency", _DWORD), ("dmICMMethod", _DWORD),
        ("dmICMIntent", _DWORD), ("dmMediaType", _DWORD), ("dmDitherType", _DWORD), ("dmReserved1", _DWORD),
        ("dmReserved2", _DWORD), ("dmPanningWidth", _DWORD), ("dmPanningHeight", _DWORD),
    ]


class _DisplayDevice(ctypes.Structure):
    _fields_ = [("cb", _DWORD), ("DeviceName", ctypes.c_wchar * 32), ("DeviceString", ctypes.c_wchar * 128),
                ("StateFlags", _DWORD), ("DeviceID", ctypes.c_wchar * 128), ("DeviceKey", ctypes.c_wchar * 128)]


class _Luid(ctypes.Structure):
    _fields_ = [("LowPart", _DWORD), ("HighPart", _LONG)]


class _Rational(ctypes.Structure):
    _fields_ = [("Numerator", _UINT32), ("Denominator", _UINT32)]


class _PathSourceInfo(ctypes.Structure):
    _fields_ = [("adapterId", _Luid), ("id", _UINT32), ("modeInfoIdx", _UINT32), ("statusFlags", _UINT32)]


class _PathTargetInfo(ctypes.Structure):
    _fields_ = [("adapterId", _Luid), ("id", _UINT32), ("modeInfoIdx", _UINT32), ("outputTechnology", ctypes.c_int),
                ("rotation", ctypes.c_int), ("scaling", ctypes.c_int), ("refreshRate", _Rational),
                ("scanLineOrdering", ctypes.c_int), ("targetAvailable", _BOOL), ("statusFlags", _UINT32)]


class _PathInfo(ctypes.Structure):  # DISPLAYCONFIG_PATH_INFO, 72 bytes
    _fields_ = [("sourceInfo", _PathSourceInfo), ("targetInfo", _PathTargetInfo), ("flags", _UINT32)]


class _ModeInfo(ctypes.Structure):  # DISPLAYCONFIG_MODE_INFO, 64 bytes (mode payload not needed here)
    _fields_ = [("infoType", ctypes.c_int), ("id", _UINT32), ("adapterId", _Luid), ("_mode", ctypes.c_uint64 * 6)]


class _DeviceInfoHeader(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("size", _UINT32), ("adapterId", _Luid), ("id", _UINT32)]


class _SourceDeviceName(ctypes.Structure):
    _fields_ = [("header", _DeviceInfoHeader), ("viewGdiDeviceName", ctypes.c_wchar * 32)]


class _TargetDeviceName(ctypes.Structure):
    _fields_ = [("header", _DeviceInfoHeader), ("flags", _UINT32), ("outputTechnology", ctypes.c_int),
                ("edidManufactureId", _WORD), ("edidProductCodeId", _WORD), ("connectorInstance", _UINT32),
                ("monitorFriendlyDeviceName", ctypes.c_wchar * 64), ("monitorDevicePath", ctypes.c_wchar * 128)]


_MONITORENUMPROC: Any = (
    ctypes.WINFUNCTYPE(_BOOL, _HANDLE, _HANDLE, ctypes.POINTER(_Rect), _LPARAM) if IS_WINDOWS else None
)

_PROTOTYPES: dict[str, tuple[str, Any, tuple[Any, ...]]] = {
    "EnumDisplayMonitors": ("user32", _BOOL, (_HANDLE, ctypes.POINTER(_Rect), _MONITORENUMPROC, _LPARAM)),
    "GetMonitorInfoW": ("user32", _BOOL, (_HANDLE, ctypes.POINTER(_MonitorInfoEx))),
    "EnumDisplaySettingsExW": ("user32", _BOOL, (ctypes.c_wchar_p, _DWORD, ctypes.POINTER(_DevModeW), _DWORD)),
    "EnumDisplayDevicesW": ("user32", _BOOL, (ctypes.c_wchar_p, _DWORD, ctypes.POINTER(_DisplayDevice), _DWORD)),
    "SetThreadDpiAwarenessContext": ("user32", _HANDLE, (_HANDLE,)),
    "GetDisplayConfigBufferSizes": ("user32", _LONG, (_UINT32, ctypes.POINTER(_UINT32), ctypes.POINTER(_UINT32))),
    "QueryDisplayConfig": ("user32", _LONG, (_UINT32, ctypes.POINTER(_UINT32), ctypes.POINTER(_PathInfo),
                                             ctypes.POINTER(_UINT32), ctypes.POINTER(_ModeInfo), ctypes.c_void_p)),
    "DisplayConfigGetDeviceInfo": ("user32", _LONG, (ctypes.c_void_p,)),
    "GetDpiForMonitor": ("shcore", _LONG, (_HANDLE, ctypes.c_int, ctypes.POINTER(_UINT), ctypes.POINTER(_UINT))),
}
_dlls: dict[str, Any] = {}
_bound: dict[str, Any] = {}
_bind_lock = threading.Lock()


def _api(name: str) -> Any:
    """The bound function ``name`` (private ``WinDLL`` instances, prototypes from ``_PROTOTYPES``) or None."""
    try:
        return _bound[name]
    except KeyError:
        pass
    with _bind_lock:
        if name in _bound:
            return _bound[name]
        dll_name, restype, argtypes = _PROTOTYPES[name]
        if dll_name not in _dlls:
            lib = None
            if IS_WINDOWS:
                try:
                    lib = ctypes.WinDLL(dll_name, use_last_error=True)
                except OSError as exc:
                    _log.info("%s.dll cannot be loaded: %s", dll_name, exc)
            _dlls[dll_name] = lib
        fn = None
        if _dlls[dll_name] is not None:
            try:
                fn = getattr(_dlls[dll_name], name)
                fn.restype = restype
                fn.argtypes = argtypes
            except AttributeError:
                fn = None
        _bound[name] = fn
        return fn


_ENUM_CURRENT_SETTINGS = 0xFFFFFFFF
_MONITORINFOF_PRIMARY = 0x1
_DM_BITSPERPEL = 0x00040000
_DM_PELSWIDTH = 0x00080000
_DM_PELSHEIGHT = 0x00100000
_DM_DISPLAYFREQUENCY = 0x00400000
_DM_DISPLAYORIENTATION = 0x00000080
_MDT_EFFECTIVE_DPI = 0
_MDT_RAW_DPI = 2
_QDC_ONLY_ACTIVE_PATHS = 0x2
_ERROR_INSUFFICIENT_BUFFER = 122
_DISPLAYCONFIG_GET_SOURCE_NAME = 1
_DISPLAYCONFIG_GET_TARGET_NAME = 2
_DPI_CONTEXTS = (-4, -3)  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, then PER_MONITOR_AWARE
_ROTATIONS = {1: 0, 2: 90, 3: 180, 4: 270}  # DISPLAYCONFIG_ROTATION -> degrees clockwise
_OUTPUTS = {
    0xFFFFFFFF: "other", 0: "vga", 1: "s-video", 2: "composite", 3: "component", 4: "dvi", 5: "hdmi", 6: "lvds",
    8: "d-jpn", 9: "sdi", 10: "displayport", 11: "displayport-embedded", 12: "udi", 13: "udi-embedded",
    14: "sdtv-dongle", 15: "miracast", 16: "indirect-wired", 17: "indirect-virtual", 0x80000000: "internal",
}


# ------------------------------------------------------------------------------------------------------------- types
@dataclass(frozen=True, slots=True)
class MonitorInfo:
    """One active monitor as Windows reports it. Pixel values are physical pixels of the virtual desktop."""

    index: int  #: position in :func:`list_monitors` (left to right, then top to bottom)
    device: str  #: GDI device name, e.g. ``\\\\.\\DISPLAY1`` (stable while the cabling does not change)
    name: str  #: monitor name from its EDID (e.g. ``MAG321CQ``), else the driver's description
    adapter: str  #: graphics adapter description
    pnp_id: str  #: EDID manufacturer + product code, e.g. ``MSI3DE0`` ("" when unknown)
    primary: bool
    x: int  #: desktop rectangle (left, top, width, height)
    y: int
    width: int
    height: int
    work_x: int  #: work area: the desktop rectangle without the taskbar
    work_y: int
    work_width: int
    work_height: int
    mode_width: int  #: current display mode as reported (after any rotation Windows applies itself)
    mode_height: int
    refresh_hz: float  #: 0 when unknown
    bits_per_pixel: int
    orientation_deg: int  #: 0 / 90 / 180 / 270 clockwise, as the driver reports it
    dpi: int  #: effective DPI (96 = 100 % scale)
    scale: float  #: dpi / 96
    raw_dpi: int | None  #: physical pixels per inch from the EDID, if the driver knows it
    output: str  #: connection: "hdmi", "displayport", "internal", ... ("" when unknown)

    @property
    def portrait(self) -> bool:
        """True when the desktop rectangle is taller than wide."""
        return self.height > self.width

    @property
    def elongation(self) -> float:
        """Long side over short side (1.78 for 16:9, 2.87 for the 3840 x 1337 kiosk bar), orientation-free."""
        short, long_ = sorted((max(self.width, 0), max(self.height, 0)))
        return long_ / short if short > 0 else 1.0

    @property
    def native_size(self) -> tuple[int, int]:
        """The mode size in the panel's own (unrotated) orientation."""
        w, h = self.mode_width or self.width, self.mode_height or self.height
        return (h, w) if self.orientation_deg in (90, 270) else (w, h)

    @property
    def physical_size_mm(self) -> tuple[float, float] | None:
        """``(width, height)`` of the desktop rectangle in millimetres, from the EDID's DPI; None when unknown."""
        if not self.raw_dpi or not 20 <= self.raw_dpi <= 1000:
            return None
        return round(self.width / self.raw_dpi * 25.4, 1), round(self.height / self.raw_dpi * 25.4, 1)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready description for logs and the admin display page."""
        out = asdict(self)
        out.update(portrait=self.portrait, elongation=round(self.elongation, 3),
                   physical_size_mm=self.physical_size_mm)
        return out

    @classmethod
    def virtual(cls, width: int, height: int, *, primary: bool = True, index: int = 0, device: str = "",
                name: str = "virtual", orientation_deg: int = 0, refresh_hz: float = 60.0,
                x: int = 0, y: int = 0) -> MonitorInfo:
        """A monitor that is not attached: for ``--preview WxH`` runs and for tests of :func:`choose_kiosk_display`."""
        return cls(
            index=index, device=device or f"\\\\.\\VIRTUAL{index + 1}", name=name, adapter="", pnp_id="",
            primary=primary, x=x, y=y, width=int(width), height=int(height), work_x=x, work_y=y,
            work_width=int(width), work_height=int(height), mode_width=int(width), mode_height=int(height),
            refresh_hz=float(refresh_hz), bits_per_pixel=32, orientation_deg=int(orientation_deg), dpi=96,
            scale=1.0, raw_dpi=None, output="",
        )


@dataclass(frozen=True, slots=True)
class KioskDisplay:
    """The display chosen for the kiosk and how to fit the user-interface canvas to it."""

    monitor: MonitorInfo | None  #: None when no monitor was found
    reason: str  #: "configured" | "only" | "tallest" | "primary" | "none"
    rotation_deg: int  #: clockwise rotation of the canvas that makes it as tall as possible (0 or 90)
    canvas_width: int  #: canvas size in monitor pixels after that rotation
    canvas_height: int
    bar_panel: bool  #: the monitor is a stretched bar (elongation >= BAR_RATIO), like the 3840 x 1337 panel
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready description for the log."""
        return {
            "device": None if self.monitor is None else self.monitor.device,
            "name": None if self.monitor is None else self.monitor.name,
            "reason": self.reason, "rotation_deg": self.rotation_deg,
            "canvas": [self.canvas_width, self.canvas_height], "bar_panel": self.bar_panel,
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------------------------------------------- enumeration
@contextmanager
def _per_monitor_dpi() -> Iterator[bool]:
    """Make the calling thread per-monitor DPI aware for a block, then restore its previous awareness."""
    set_context = _api("SetThreadDpiAwarenessContext")
    previous = None
    if set_context is not None:
        for context in _DPI_CONTEXTS:
            previous = set_context(ctypes.c_void_p(context))
            if previous:
                break
    if not previous:
        _warn("dpi_context", "per-monitor DPI awareness unavailable: monitor sizes may be scaled by Windows")
    try:
        yield bool(previous)
    finally:
        if previous and set_context is not None:
            set_context(ctypes.c_void_p(previous))


def _current_mode(device: str) -> _DevModeW | None:
    enum_settings = _api("EnumDisplaySettingsExW")
    if enum_settings is None:
        _unavailable("EnumDisplaySettingsExW")
        return None
    mode = _DevModeW()
    mode.dmSize = ctypes.sizeof(_DevModeW)
    if not enum_settings(device, _ENUM_CURRENT_SETTINGS, ctypes.byref(mode), 0):
        _warn(f"mode:{device}", "current display mode of %s cannot be read (error %d)", device,
              ctypes.get_last_error())
        return None
    return mode


def _monitor_dpi(monitor: int) -> tuple[int, int | None]:
    get_dpi = _api("GetDpiForMonitor")
    if get_dpi is None:
        _unavailable("GetDpiForMonitor")
        return 96, None
    x, y = _UINT(0), _UINT(0)
    effective = int(x.value) if get_dpi(monitor, _MDT_EFFECTIVE_DPI, ctypes.byref(x), ctypes.byref(y)) == 0 else 96
    raw = int(x.value) if get_dpi(monitor, _MDT_RAW_DPI, ctypes.byref(x), ctypes.byref(y)) == 0 else None
    return effective or 96, raw or None


def _display_devices() -> dict[str, tuple[str, str, str]]:
    """GDI device name (upper case) -> (adapter description, monitor PnP id, monitor description)."""
    enum_devices = _api("EnumDisplayDevicesW")
    if enum_devices is None:
        _unavailable("EnumDisplayDevicesW")
        return {}
    out: dict[str, tuple[str, str, str]] = {}
    for i in range(64):
        adapter = _DisplayDevice()
        adapter.cb = ctypes.sizeof(_DisplayDevice)
        if not enum_devices(None, i, ctypes.byref(adapter), 0):
            break
        monitor = _DisplayDevice()
        monitor.cb = ctypes.sizeof(_DisplayDevice)
        pnp, description = "", ""
        if enum_devices(adapter.DeviceName, 0, ctypes.byref(monitor), 0):
            description = monitor.DeviceString
            parts = monitor.DeviceID.split("\\")
            if len(parts) > 1 and parts[0].upper() == "MONITOR":
                pnp = parts[1]
        out[adapter.DeviceName.upper()] = (adapter.DeviceString, pnp, description)
    return out


def _display_config() -> dict[str, dict[str, Any]]:
    """GDI device name (upper case) -> EDID name, connection, rotation and exact refresh rate (QueryDisplayConfig)."""
    fns = [_api(n) for n in ("GetDisplayConfigBufferSizes", "QueryDisplayConfig", "DisplayConfigGetDeviceInfo")]
    if any(fn is None for fn in fns):
        _unavailable("QueryDisplayConfig")
        return {}
    sizes, query, device_info = fns
    paths: Any = None
    count = _UINT32(0)
    for _attempt in range(3):
        count, modes_count = _UINT32(0), _UINT32(0)
        status = sizes(_QDC_ONLY_ACTIVE_PATHS, ctypes.byref(count), ctypes.byref(modes_count))
        if status != 0:
            _warn("GetDisplayConfigBufferSizes", "GetDisplayConfigBufferSizes failed (%d)", status)
            return {}
        paths = (_PathInfo * max(count.value, 1))()
        modes = (_ModeInfo * max(modes_count.value, 1))()
        status = query(_QDC_ONLY_ACTIVE_PATHS, ctypes.byref(count), paths, ctypes.byref(modes_count), modes, None)
        if status == _ERROR_INSUFFICIENT_BUFFER:  # the topology changed in between
            continue
        if status != 0:
            _warn("QueryDisplayConfig", "QueryDisplayConfig failed (%d)", status)
            return {}
        break
    else:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for i in range(count.value):
        path = paths[i]
        source = _SourceDeviceName()
        source.header.type = _DISPLAYCONFIG_GET_SOURCE_NAME
        source.header.size = ctypes.sizeof(_SourceDeviceName)
        source.header.adapterId = path.sourceInfo.adapterId
        source.header.id = path.sourceInfo.id
        if device_info(ctypes.byref(source)) != 0:
            continue
        target = _TargetDeviceName()
        target.header.type = _DISPLAYCONFIG_GET_TARGET_NAME
        target.header.size = ctypes.sizeof(_TargetDeviceName)
        target.header.adapterId = path.targetInfo.adapterId
        target.header.id = path.targetInfo.id
        name, technology = "", path.targetInfo.outputTechnology
        if device_info(ctypes.byref(target)) == 0:
            name, technology = target.monitorFriendlyDeviceName, target.outputTechnology
        rate = path.targetInfo.refreshRate
        out[source.viewGdiDeviceName.upper()] = {
            "name": name,
            "output": _OUTPUTS.get(technology & 0xFFFFFFFF, ""),
            "rotation_deg": _ROTATIONS.get(path.targetInfo.rotation, 0),
            "refresh_hz": rate.Numerator / rate.Denominator if rate.Denominator else 0.0,
        }
    return out


@_failsoft(list)
def list_monitors() -> list[MonitorInfo]:
    """Every active monitor, left to right then top to bottom. Empty when nothing can be read. Read-only."""
    enum_monitors, monitor_info = _api("EnumDisplayMonitors"), _api("GetMonitorInfoW")
    if enum_monitors is None or monitor_info is None:
        _unavailable("EnumDisplayMonitors")
        return []
    found: list[dict[str, Any]] = []
    with _per_monitor_dpi():
        handles: list[int] = []

        def visit(monitor: int | None, _hdc: int | None, _rect: Any, _lparam: int) -> int:
            if monitor:
                handles.append(int(monitor))
            return 1

        callback = _MONITORENUMPROC(visit)
        if not enum_monitors(None, None, callback, 0):
            _warn("EnumDisplayMonitors", "EnumDisplayMonitors failed (error %d)", ctypes.get_last_error())
        for handle in handles:
            info = _MonitorInfoEx()
            info.cbSize = ctypes.sizeof(_MonitorInfoEx)
            if not monitor_info(handle, ctypes.byref(info)):
                _warn("GetMonitorInfoW", "GetMonitorInfoW failed (error %d)", ctypes.get_last_error())
                continue
            dpi, raw_dpi = _monitor_dpi(handle)
            found.append({"info": info, "mode": _current_mode(info.szDevice), "dpi": dpi, "raw_dpi": raw_dpi})
        config = _display_config()
    devices = _display_devices()
    monitors: list[MonitorInfo] = []
    for entry in sorted(found, key=lambda e: (e["info"].rcMonitor.left, e["info"].rcMonitor.top)):
        info, mode = entry["info"], entry["mode"]
        device = info.szDevice
        cfg = config.get(device.upper(), {})
        adapter, pnp, description = devices.get(device.upper(), ("", "", ""))
        r, w = info.rcMonitor, info.rcWork
        fields = mode.dmFields if mode is not None else 0
        mode_w = int(mode.dmPelsWidth) if fields & _DM_PELSWIDTH else r.right - r.left
        mode_h = int(mode.dmPelsHeight) if fields & _DM_PELSHEIGHT else r.bottom - r.top
        refresh = float(cfg.get("refresh_hz") or 0.0)
        if refresh <= 0 and fields & _DM_DISPLAYFREQUENCY and mode is not None and mode.dmDisplayFrequency > 1:
            refresh = float(mode.dmDisplayFrequency)
        if fields & _DM_DISPLAYORIENTATION and mode is not None:
            orientation = int(mode.dmDisplayOrientation) % 4 * 90
        else:
            orientation = int(cfg.get("rotation_deg", 0))
        monitors.append(MonitorInfo(
            index=len(monitors), device=device, name=cfg.get("name") or description or adapter, adapter=adapter,
            pnp_id=pnp, primary=bool(info.dwFlags & _MONITORINFOF_PRIMARY),
            x=r.left, y=r.top, width=r.right - r.left, height=r.bottom - r.top,
            work_x=w.left, work_y=w.top, work_width=w.right - w.left, work_height=w.bottom - w.top,
            mode_width=mode_w, mode_height=mode_h, refresh_hz=round(refresh, 3),
            bits_per_pixel=int(mode.dmBitsPerPel) if mode is not None and fields & _DM_BITSPERPEL else 0,
            orientation_deg=orientation, dpi=entry["dpi"], scale=round(entry["dpi"] / 96.0, 3),
            raw_dpi=entry["raw_dpi"], output=cfg.get("output", ""),
        ))
    return monitors


def describe_monitors(monitors: Sequence[MonitorInfo] | None = None) -> list[dict[str, Any]]:
    """JSON-ready descriptions of ``monitors`` (default: :func:`list_monitors`), for the start-up log."""
    try:
        return [m.as_dict() for m in (list_monitors() if monitors is None else monitors)]
    except Exception as exc:
        _warn("exc:describe_monitors", "describe_monitors failed: %r", exc)
        return []


# ----------------------------------------------------------------------------------------------------------- choice
def _match(preference: str, monitors: Sequence[MonitorInfo]) -> MonitorInfo | None:
    """The monitor named by a configured preference (see :func:`choose_kiosk_display`)."""
    text = preference.strip()
    low = text.lower()
    if low in ("primary", "main"):
        return next((m for m in monitors if m.primary), None)
    number = re.fullmatch(r"#?(\d{1,2})", text)
    if number:
        index = int(number.group(1))
        return next((m for m in monitors if m.index == index), None)
    device = low if low.startswith("\\\\.\\") else "\\\\.\\" + low
    for m in monitors:
        if m.device.lower() == device:
            return m
    size = re.fullmatch(r"(\d{3,5})\s*[x*]\s*(\d{3,5})", low)
    if size:
        wanted = sorted((int(size.group(1)), int(size.group(2))))
        for m in monitors:
            if sorted((m.width, m.height)) == wanted or sorted((m.mode_width, m.mode_height)) == wanted:
                return m
        return None
    squeezed = "".join(low.split())  # "MAG321" also finds "MAG 321CQ E18"
    for m in monitors:
        names = ("".join(n.lower().split()) for n in (m.name, m.pnp_id, m.adapter))
        if squeezed and any(squeezed in n for n in names):
            return m
    return None


def choose_kiosk_display(
    preference: str | int | None = None,
    monitors: Sequence[MonitorInfo] | None = None,
    *,
    bar_ratio: float = BAR_RATIO,
) -> KioskDisplay:
    """Pick the kiosk display and the canvas rotation that makes the user interface as tall as possible.

    Order: the configured ``preference``; else the most elongated ("tallest") monitor when it is clearly more
    elongated than the others; else the primary monitor. A preference may be ``"primary"``, an index from
    :func:`list_monitors` (``1`` or ``"#1"``), a device name (``"DISPLAY2"``), a mode (``"3840x1337"``, either
    orientation) or part of the monitor or adapter name (``"MAG321"``). ``None``, ``""`` and ``"auto"`` mean
    automatic. An unknown preference falls back to the automatic choice with a note.

    ``rotation_deg`` is 90 when the chosen monitor is reported landscape (the canvas then has the monitor's height
    as its width), else 0. Whether the panel needs 90 or 270 depends on how it is mounted, which software cannot
    see; ``display.rotation_deg`` overrides. On an ordinary landscape monitor the app may prefer a preview window
    to a rotation (``bar_panel`` tells the two cases apart). Read-only; never raises.
    """
    try:
        candidates = list(list_monitors() if monitors is None else monitors)
        notes: list[str] = []
        if not candidates:
            return KioskDisplay(None, "none", 0, 0, 0, False, ("no monitor found",))
        chosen: MonitorInfo | None = None
        reason = ""
        wanted = "" if preference is None or isinstance(preference, bool) else str(preference).strip()
        if wanted and wanted.lower() != "auto":
            chosen = _match(wanted, candidates)
            if chosen is not None:
                reason = "configured"
            else:
                notes.append(f"configured display {wanted!r} not found; chose automatically")
        if chosen is None:
            primary = next((m for m in candidates if m.primary), candidates[0])
            if len(candidates) == 1:
                chosen, reason = candidates[0], "only"
            else:
                ranked = sorted(candidates, key=lambda m: -m.elongation)
                if ranked[0].elongation > ranked[1].elongation * (1.0 + TIE_MARGIN):
                    chosen, reason = ranked[0], "tallest"
                else:
                    chosen, reason = primary, "primary"
        w, h = chosen.width, chosen.height
        bar = chosen.elongation >= bar_ratio
        if w > h:
            rotation, canvas_w, canvas_h = 90, h, w
            notes.append(
                f"{chosen.name or chosen.device} is reported landscape ({w}x{h}): turn the canvas 90 degrees "
                "(270 if the panel is mounted the other way round) to make it portrait"
            )
            if not bar:
                notes.append("an ordinary landscape monitor, not a bar panel: a preview window may suit better")
        else:
            rotation, canvas_w, canvas_h = 0, w, h
        if chosen.orientation_deg:
            notes.append(f"Windows already rotates this display by {chosen.orientation_deg} degrees")
        return KioskDisplay(chosen, reason, rotation, canvas_w, canvas_h, bar, tuple(notes))
    except Exception as exc:
        _warn("exc:choose_kiosk_display", "choose_kiosk_display failed: %r", exc)
        return KioskDisplay(None, "none", 0, 0, 0, False, (f"display choice failed: {exc!r}",))


__all__ = [
    "IS_WINDOWS", "BAR_RATIO", "TIE_MARGIN", "MonitorInfo", "KioskDisplay", "list_monitors", "describe_monitors",
    "choose_kiosk_display",
]
