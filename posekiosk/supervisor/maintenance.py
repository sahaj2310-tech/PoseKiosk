"""The calm full-screen notice the supervisor shows while the kiosk application cannot be kept running.

"잠시 점검 중입니다 / Back in a moment" on a dark background, one borderless window per monitor. Plain Win32 through
``ctypes`` - no Qt, no tkinter - so the supervisor can show it even when the application's own stack is what fails
(a broken Qt install, a binary that Smart App Control refuses, a driver that crashes the GPU).

Behaviour that matters on an unattended public kiosk:

* **Never steals focus.** The windows are created with ``WS_EX_NOACTIVATE`` and shown with ``SW_SHOWNOACTIVATE``;
  clicks do not activate them (``MA_NOACTIVATE``). Whatever had the keyboard keeps it - a healthy application that
  is starting underneath, or the console of a developer who presses Ctrl+C.
* **Stays on top** (``WS_EX_TOPMOST``, re-asserted every few seconds without activation) and hides the mouse pointer.
* **Never blocks supervision.** :meth:`MaintenanceScreen.show` starts a thread that owns the windows and runs their
  message loop; :meth:`MaintenanceScreen.hide` posts a close request and waits a bounded time for that thread.
* **Keeps the display on** while it is shown (a thread execution-state request that ends with the thread).
* **Fails soft.** Without an interactive desktop (a service session, a locked workstation) ``show`` logs and the
  supervisor carries on without the notice.

Text is drawn with the bundled Pretendard font when it can be loaded privately, else Malgun Gothic (part of every
Windows 10/11). ``rotation_deg`` turns the text for a panel that Windows reports unrotated (``display.rotation_deg``).
"""
from __future__ import annotations

import ctypes
import itertools
import logging
import math
import os
import struct
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)
_WINDOWS = os.name == "nt"

#: The notice in Korean (first line) and English (second line).
MESSAGE_KO = "잠시 점검 중입니다"
MESSAGE_EN = "Back in a moment"
DEFAULT_LINES: tuple[str, ...] = (MESSAGE_KO, MESSAGE_EN)

#: Colours as (red, green, blue).
BACKGROUND_RGB = (16, 22, 30)
PRIMARY_RGB = (236, 240, 244)
SECONDARY_RGB = (150, 162, 176)

_FONT_DIR = Path(__file__).resolve().parents[1] / "app" / "assets" / "fonts"
_FONT_FILES = ("Pretendard-SemiBold.otf", "Pretendard-Regular.otf")
_FACES = ("Pretendard SemiBold", "Pretendard", "Malgun Gothic", "Segoe UI")

# Win32 constants
_WS_POPUP = 0x80000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_SW_SHOWNOACTIVATE = 4
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_HWND_TOPMOST = -1
_WM_DESTROY = 0x0002
_WM_PAINT = 0x000F
_WM_CLOSE = 0x0010
_WM_QUERYENDSESSION = 0x0011
_WM_ERASEBKGND = 0x0014
_WM_SETCURSOR = 0x0020
_WM_MOUSEACTIVATE = 0x0021
_WM_DISPLAYCHANGE = 0x007E
_WM_TIMER = 0x0113
_WM_APP_CLOSE = 0x8000 + 0x4F4E  # WM_APP + private code: the only way this window is meant to close
_MA_NOACTIVATE = 3
_CS_VREDRAW = 0x0001
_CS_HREDRAW = 0x0002
_TRANSPARENT = 1
_TA_CENTER = 6
_TA_BASELINE = 24
_FW_NORMAL = 400
_FW_SEMIBOLD = 600
_DEFAULT_CHARSET = 1
_OUT_TT_PRECIS = 4
_CLIP_DEFAULT_PRECIS = 0
_ANTIALIASED_QUALITY = 4
_FF_SWISS = 0x20
_FR_PRIVATE = 0x10
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002
_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
_BI_RGB = 0
_DIB_RGB_COLORS = 0
_TIMER_ID = 1

_class_counter = itertools.count(1)


def _rgb(colour: Sequence[int]) -> int:
    """COLORREF (0x00BBGGRR) of an (r, g, b) triple."""
    r, g, b = (max(0, min(255, int(c))) for c in colour)
    return r | (g << 8) | (b << 16)


class _Api:
    """The user32 / gdi32 / kernel32 functions used here, with full prototypes (handles are 64-bit)."""

    def __init__(self) -> None:
        from ctypes import wintypes as w

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        lresult = ctypes.c_ssize_t
        self.WNDPROC = ctypes.WINFUNCTYPE(lresult, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        self.MONITORENUMPROC = ctypes.WINFUNCTYPE(w.BOOL, w.HMONITOR, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", w.UINT), ("style", w.UINT), ("lpfnWndProc", self.WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", w.HINSTANCE), ("hIcon", w.HICON), ("hCursor", w.HANDLE),
                ("hbrBackground", w.HBRUSH), ("lpszMenuName", w.LPCWSTR), ("lpszClassName", w.LPCWSTR),
                ("hIconSm", w.HICON),
            ]

        class PAINTSTRUCT(ctypes.Structure):
            _fields_ = [
                ("hdc", w.HDC), ("fErase", w.BOOL), ("rcPaint", w.RECT), ("fRestore", w.BOOL),
                ("fIncUpdate", w.BOOL), ("rgbReserved", ctypes.c_byte * 32),
            ]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", w.DWORD), ("rcMonitor", w.RECT), ("rcWork", w.RECT), ("dwFlags", w.DWORD)]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", w.DWORD), ("biWidth", w.LONG), ("biHeight", w.LONG), ("biPlanes", w.WORD),
                ("biBitCount", w.WORD), ("biCompression", w.DWORD), ("biSizeImage", w.DWORD),
                ("biXPelsPerMeter", w.LONG), ("biYPelsPerMeter", w.LONG), ("biClrUsed", w.DWORD),
                ("biClrImportant", w.DWORD),
            ]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", w.DWORD * 3)]

        self.w = w
        self.WNDCLASSEXW = WNDCLASSEXW
        self.PAINTSTRUCT = PAINTSTRUCT
        self.MONITORINFO = MONITORINFO
        self.BITMAPINFO = BITMAPINFO

        def fn(dll: Any, name: str, restype: Any, *argtypes: Any) -> Any:
            function = getattr(dll, name)
            function.restype = restype
            function.argtypes = argtypes
            return function

        pr = ctypes.POINTER
        self.RegisterClassExW = fn(user32, "RegisterClassExW", w.ATOM, pr(WNDCLASSEXW))
        self.UnregisterClassW = fn(user32, "UnregisterClassW", w.BOOL, w.LPCWSTR, w.HINSTANCE)
        self.CreateWindowExW = fn(
            user32, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID,
        )
        self.DefWindowProcW = fn(user32, "DefWindowProcW", lresult, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        self.DestroyWindow = fn(user32, "DestroyWindow", w.BOOL, w.HWND)
        self.ShowWindow = fn(user32, "ShowWindow", w.BOOL, w.HWND, ctypes.c_int)
        self.SetWindowPos = fn(
            user32, "SetWindowPos", w.BOOL, w.HWND, w.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            w.UINT,
        )
        self.GetMessageW = fn(user32, "GetMessageW", w.BOOL, pr(w.MSG), w.HWND, w.UINT, w.UINT)
        self.TranslateMessage = fn(user32, "TranslateMessage", w.BOOL, pr(w.MSG))
        self.DispatchMessageW = fn(user32, "DispatchMessageW", lresult, pr(w.MSG))
        self.PostMessageW = fn(user32, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        self.PostQuitMessage = fn(user32, "PostQuitMessage", None, ctypes.c_int)
        self.BeginPaint = fn(user32, "BeginPaint", w.HDC, w.HWND, pr(PAINTSTRUCT))
        self.EndPaint = fn(user32, "EndPaint", w.BOOL, w.HWND, pr(PAINTSTRUCT))
        self.GetClientRect = fn(user32, "GetClientRect", w.BOOL, w.HWND, pr(w.RECT))
        self.FillRect = fn(user32, "FillRect", ctypes.c_int, w.HDC, pr(w.RECT), w.HBRUSH)
        self.InvalidateRect = fn(user32, "InvalidateRect", w.BOOL, w.HWND, pr(w.RECT), w.BOOL)
        self.SetCursor = fn(user32, "SetCursor", w.HANDLE, w.HANDLE)
        self.SetTimer = fn(user32, "SetTimer", ctypes.c_size_t, w.HWND, ctypes.c_size_t, w.UINT, w.LPVOID)
        self.KillTimer = fn(user32, "KillTimer", w.BOOL, w.HWND, ctypes.c_size_t)
        self.EnumDisplayMonitors = fn(
            user32, "EnumDisplayMonitors", w.BOOL, w.HDC, pr(w.RECT), self.MONITORENUMPROC, w.LPARAM
        )
        self.GetMonitorInfoW = fn(user32, "GetMonitorInfoW", w.BOOL, w.HMONITOR, pr(MONITORINFO))
        self.GetSystemMetrics = fn(user32, "GetSystemMetrics", ctypes.c_int, ctypes.c_int)
        self.IsWindow = fn(user32, "IsWindow", w.BOOL, w.HWND)
        self.GetForegroundWindow = fn(user32, "GetForegroundWindow", w.HWND)
        self.GetDC = fn(user32, "GetDC", w.HDC, w.HWND)
        self.ReleaseDC = fn(user32, "ReleaseDC", ctypes.c_int, w.HWND, w.HDC)
        try:
            self.SetThreadDpiAwarenessContext: Any = fn(
                user32, "SetThreadDpiAwarenessContext", w.HANDLE, w.HANDLE
            )
        except AttributeError:  # older than Windows 10 1607
            self.SetThreadDpiAwarenessContext = None

        self.CreateSolidBrush = fn(gdi32, "CreateSolidBrush", w.HBRUSH, w.COLORREF)
        self.CreateFontW = fn(
            gdi32, "CreateFontW", w.HFONT, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.LPCWSTR,
        )
        self.SelectObject = fn(gdi32, "SelectObject", w.HGDIOBJ, w.HDC, w.HGDIOBJ)
        self.DeleteObject = fn(gdi32, "DeleteObject", w.BOOL, w.HGDIOBJ)
        self.SetTextColor = fn(gdi32, "SetTextColor", w.COLORREF, w.HDC, w.COLORREF)
        self.SetBkMode = fn(gdi32, "SetBkMode", ctypes.c_int, w.HDC, ctypes.c_int)
        self.SetTextAlign = fn(gdi32, "SetTextAlign", w.UINT, w.HDC, w.UINT)
        self.TextOutW = fn(gdi32, "TextOutW", w.BOOL, w.HDC, ctypes.c_int, ctypes.c_int, w.LPCWSTR, ctypes.c_int)
        self.GetTextExtentPoint32W = fn(
            gdi32, "GetTextExtentPoint32W", w.BOOL, w.HDC, w.LPCWSTR, ctypes.c_int, pr(w.SIZE)
        )
        self.GetTextFaceW = fn(gdi32, "GetTextFaceW", ctypes.c_int, w.HDC, ctypes.c_int, w.LPWSTR)
        self.AddFontResourceExW = fn(gdi32, "AddFontResourceExW", ctypes.c_int, w.LPCWSTR, w.DWORD, w.LPVOID)
        self.RemoveFontResourceExW = fn(gdi32, "RemoveFontResourceExW", w.BOOL, w.LPCWSTR, w.DWORD, w.LPVOID)
        self.CreateCompatibleDC = fn(gdi32, "CreateCompatibleDC", w.HDC, w.HDC)
        self.DeleteDC = fn(gdi32, "DeleteDC", w.BOOL, w.HDC)
        self.CreateDIBSection = fn(
            gdi32, "CreateDIBSection", w.HBITMAP, w.HDC, pr(BITMAPINFO), w.UINT, pr(w.LPVOID), w.HANDLE, w.DWORD
        )
        self.GdiFlush = fn(gdi32, "GdiFlush", w.BOOL)

        self.GetModuleHandleW = fn(kernel32, "GetModuleHandleW", w.HMODULE, w.LPCWSTR)
        self.SetThreadExecutionState = fn(kernel32, "SetThreadExecutionState", w.DWORD, w.DWORD)


_api_instance: _Api | None = None
_api_lock = threading.Lock()


def _api() -> _Api | None:
    """The Win32 functions, loaded once; None where they do not exist."""
    global _api_instance
    if not _WINDOWS:
        return None
    with _api_lock:
        if _api_instance is None:
            try:
                _api_instance = _Api()
            except (OSError, AttributeError) as exc:
                _log.error("maintenance screen unavailable: Win32 functions cannot be loaded (%s)", exc)
                return None
        return _api_instance


def monitor_rects() -> list[tuple[int, int, int, int]]:
    """``(x, y, width, height)`` of every monitor in physical pixels (primary screen only if enumeration fails)."""
    api = _api()
    if api is None:
        return []
    found: list[tuple[int, int, int, int]] = []

    def callback(monitor: Any, dc: Any, rect: Any, data: Any) -> bool:
        try:
            info = api.MONITORINFO()
            info.cbSize = ctypes.sizeof(info)
            if api.GetMonitorInfoW(monitor, ctypes.byref(info)):
                r = info.rcMonitor
                if r.right > r.left and r.bottom > r.top:
                    found.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        except Exception:  # noqa: BLE001 - never let an exception cross the C callback boundary
            pass
        return True

    try:
        api.EnumDisplayMonitors(None, None, api.MONITORENUMPROC(callback), 0)
    except OSError:
        found.clear()
    if not found:
        width, height = api.GetSystemMetrics(_SM_CXSCREEN), api.GetSystemMetrics(_SM_CYSCREEN)
        if width > 0 and height > 0:
            found.append((0, 0, width, height))
    return found


class MaintenanceScreen:
    """Full-screen, topmost, non-activating notice windows, owned by a thread of their own.

    ``lines`` are drawn centred (the first larger). ``rect`` = ``(x, y, width, height)`` replaces the per-monitor
    windows by one window there (tests use an off-screen rectangle). ``topmost`` False leaves the z-order alone.
    ``rotation_deg`` (0, 90, 180, 270, clockwise) turns the text for a panel that Windows reports unrotated.
    """

    def __init__(
        self,
        lines: Sequence[str] = DEFAULT_LINES,
        *,
        rect: tuple[int, int, int, int] | None = None,
        topmost: bool = True,
        rotation_deg: int = 0,
        background: Sequence[int] = BACKGROUND_RGB,
        primary: Sequence[int] = PRIMARY_RGB,
        secondary: Sequence[int] = SECONDARY_RGB,
        reassert_s: float = 5.0,
    ) -> None:
        self.lines = tuple(str(line) for line in lines) or DEFAULT_LINES
        self.rect = rect
        self.topmost = bool(topmost)
        self.rotation_deg = int(rotation_deg) % 360 if int(rotation_deg) % 90 == 0 else 0
        self._background = _rgb(background)
        self._colours = (_rgb(primary), _rgb(secondary))
        self._reassert_ms = max(250, int(reassert_s * 1000))
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._windows: tuple[int, ...] = ()
        self._closing = False
        self._alive = 0
        self._brush: Any = None
        self._face: str | None = None
        self._fonts_loaded: list[str] = []
        self._wndproc_ref: Any = None
        self._error_logged = False

    # ------------------------------------------------------------------ public
    @property
    def windows(self) -> tuple[int, ...]:
        """Handles of the notice windows while they exist."""
        return self._windows

    @property
    def visible(self) -> bool:
        """True while the notice thread runs (from :meth:`show` until :meth:`hide` has finished)."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def show(self) -> bool:
        """Show the notice; returns at once (the windows appear a moment later). False where it cannot be shown."""
        if _api() is None:
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._closing = False
            self._ready.clear()
            self._windows = ()
            self._thread = threading.Thread(target=self._run, name="posekiosk-maintenance-screen", daemon=True)
            self._thread.start()
        return True

    def wait_ready(self, timeout: float = 5.0) -> bool:
        """Wait until the windows exist; True if they do."""
        return self._ready.wait(timeout) and bool(self._windows)

    def hide(self, timeout: float = 3.0) -> bool:
        """Close the notice and wait up to ``timeout`` seconds for its thread. True when it is gone."""
        with self._lock:
            thread = self._thread
            self._closing = True
            windows = self._windows
        if thread is None:
            return True
        api = _api()
        if api is not None:
            for hwnd in windows:
                api.PostMessageW(hwnd, _WM_APP_CLOSE, 0, 0)
        thread.join(max(0.0, timeout))
        gone = not thread.is_alive()
        if gone:
            with self._lock:
                if self._thread is thread:
                    self._thread = None
        else:
            _log.warning("maintenance screen thread did not finish within %.1f s", timeout)
        return gone

    def render_bmp(self, width: int, height: int) -> bytes:
        """The notice painted into a ``width`` x ``height`` 32-bit BMP image (for previews and tests)."""
        api = _api()
        if api is None:
            raise OSError("the maintenance screen needs Windows")
        width, height = max(1, int(width)), max(1, int(height))
        loaded = self._load_fonts(api)
        self._face = None  # decided afresh: the private fonts may not have loaded this time
        screen_dc = api.GetDC(None)
        memory_dc = api.CreateCompatibleDC(screen_dc)
        info = api.BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(info.bmiHeader)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height  # top-down rows
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = _BI_RGB
        bits = api.w.LPVOID()
        bitmap = api.CreateDIBSection(memory_dc, ctypes.byref(info), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
        brush = api.CreateSolidBrush(self._background)
        try:
            if not bitmap or not bits.value:
                raise OSError("cannot create a bitmap for the preview")
            previous = api.SelectObject(memory_dc, bitmap)
            self._paint(api, memory_dc, width, height, brush)
            api.GdiFlush()
            pixels = ctypes.string_at(bits.value, width * height * 4)
            api.SelectObject(memory_dc, previous)
        finally:
            api.DeleteObject(brush)
            if bitmap:
                api.DeleteObject(bitmap)
            api.DeleteDC(memory_dc)
            api.ReleaseDC(None, screen_dc)
            self._unload_fonts(api, loaded)
        header = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, _BI_RGB, len(pixels), 2835, 2835, 0, 0)
        return struct.pack("<2sIHHI", b"BM", 14 + len(header) + len(pixels), 0, 0, 14 + len(header)) + header + pixels

    # ------------------------------------------------------------------ the window thread
    def _run(self) -> None:
        api = _api()
        if api is None:
            self._ready.set()
            return
        class_name = f"POSEKIOSKMaintenance{os.getpid()}_{next(_class_counter)}"
        instance = api.GetModuleHandleW(None)
        registered = False
        loaded: list[str] = []
        created: list[int] = []
        try:
            if api.SetThreadDpiAwarenessContext is not None:
                api.SetThreadDpiAwarenessContext(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            api.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED)
            loaded = self._load_fonts(api)
            self._face = None  # decided afresh: the private fonts may not have loaded this time
            self._brush = api.CreateSolidBrush(self._background)
            self._wndproc_ref = api.WNDPROC(self._wndproc)
            window_class = api.WNDCLASSEXW()
            window_class.cbSize = ctypes.sizeof(window_class)
            window_class.style = _CS_HREDRAW | _CS_VREDRAW
            window_class.lpfnWndProc = self._wndproc_ref
            window_class.hInstance = instance
            window_class.hCursor = None
            window_class.hbrBackground = self._brush
            window_class.lpszClassName = class_name
            if not api.RegisterClassExW(ctypes.byref(window_class)):
                raise OSError(f"RegisterClassExW failed (error {ctypes.get_last_error()})")
            registered = True
            ex_style = _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE | (_WS_EX_TOPMOST if self.topmost else 0)
            rects = [self.rect] if self.rect is not None else monitor_rects()
            for x, y, width, height in rects:
                hwnd = api.CreateWindowExW(
                    ex_style, class_name, "POSEKIOSK", _WS_POPUP, x, y, width, height, None, None, instance, None
                )
                if hwnd:
                    created.append(hwnd)
                else:
                    _log.warning("maintenance window could not be created (error %d)", ctypes.get_last_error())
            if not created:
                raise OSError("no maintenance window could be created (no interactive desktop?)")
            self._alive = len(created)
            for hwnd in created:
                api.ShowWindow(hwnd, _SW_SHOWNOACTIVATE)
                if self.topmost:
                    api.SetWindowPos(
                        hwnd, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_SHOWWINDOW
                    )
                    api.SetTimer(hwnd, _TIMER_ID, self._reassert_ms, None)
            with self._lock:
                self._windows = tuple(created)
                closing = self._closing
            self._ready.set()
            _log.info("maintenance screen shown on %d window(s)", len(created))
            if closing:  # hide() was called while the windows were being made
                for hwnd in created:
                    api.PostMessageW(hwnd, _WM_APP_CLOSE, 0, 0)
            message = api.w.MSG()
            while True:
                result = api.GetMessageW(ctypes.byref(message), None, 0, 0)
                if result == 0 or result == -1:
                    break
                api.TranslateMessage(ctypes.byref(message))
                api.DispatchMessageW(ctypes.byref(message))
        except Exception as exc:  # noqa: BLE001 - the notice is a nicety; supervision goes on without it
            _log.error("maintenance screen failed: %s", exc)
        finally:
            for hwnd in created:
                if api.IsWindow(hwnd):
                    api.DestroyWindow(hwnd)
            if registered:
                api.UnregisterClassW(class_name, instance)
            if self._brush:
                api.DeleteObject(self._brush)
                self._brush = None
            self._unload_fonts(api, loaded)
            api.SetThreadExecutionState(_ES_CONTINUOUS)
            with self._lock:
                self._windows = ()
            self._ready.set()
            _log.info("maintenance screen closed")

    def _wndproc(self, hwnd: Any, message: int, wparam: int, lparam: int) -> int:
        api = _api_instance
        assert api is not None
        try:
            if message == _WM_PAINT:
                paint = api.PAINTSTRUCT()
                dc = api.BeginPaint(hwnd, ctypes.byref(paint))
                try:
                    rect = api.w.RECT()
                    api.GetClientRect(hwnd, ctypes.byref(rect))
                    self._paint(api, dc, rect.right - rect.left, rect.bottom - rect.top, self._brush)
                finally:
                    api.EndPaint(hwnd, ctypes.byref(paint))
                return 0
            if message == _WM_ERASEBKGND:
                return 1  # everything is painted in WM_PAINT
            if message == _WM_SETCURSOR:
                api.SetCursor(None)  # no mouse pointer over the notice
                return 1
            if message == _WM_MOUSEACTIVATE:
                return _MA_NOACTIVATE
            if message == _WM_TIMER:
                if self.topmost:
                    api.SetWindowPos(hwnd, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)
                return 0
            if message == _WM_DISPLAYCHANGE:
                api.InvalidateRect(hwnd, None, True)
            if message == _WM_CLOSE:
                return 0  # not ours to close: only the supervisor removes the notice
            if message == _WM_APP_CLOSE:
                api.DestroyWindow(hwnd)
                return 0
            if message == _WM_QUERYENDSESSION:
                return 1  # never stand in the way of a system shutdown
            if message == _WM_DESTROY:
                api.KillTimer(hwnd, _TIMER_ID)
                self._alive -= 1
                if self._alive <= 0:
                    api.PostQuitMessage(0)
                return 0
        except Exception as exc:  # noqa: BLE001 - never let an exception cross the C callback boundary
            if not self._error_logged:
                self._error_logged = True
                _log.error("maintenance window procedure failed: %s", exc)
        return int(api.DefWindowProcW(hwnd, message, wparam, lparam))

    # ------------------------------------------------------------------ drawing
    def _load_fonts(self, api: _Api) -> list[str]:
        loaded: list[str] = []
        for name in _FONT_FILES:
            path = _FONT_DIR / name
            try:
                if path.is_file() and api.AddFontResourceExW(str(path), _FR_PRIVATE, None) > 0:
                    loaded.append(str(path))
            except OSError:
                pass
        return loaded

    def _unload_fonts(self, api: _Api, loaded: Sequence[str]) -> None:
        for path in loaded:
            try:
                api.RemoveFontResourceExW(path, _FR_PRIVATE, None)
            except OSError:
                pass

    def _font(self, api: _Api, dc: Any, height: int, weight: int, escapement: int) -> Any:
        """A font of ``height`` pixels from the first face this machine really has (checked, not assumed)."""
        faces = (self._face,) if self._face else _FACES
        for face in faces:
            font = api.CreateFontW(
                -max(8, int(height)), 0, escapement, escapement, weight, 0, 0, 0, _DEFAULT_CHARSET, _OUT_TT_PRECIS,
                _CLIP_DEFAULT_PRECIS, _ANTIALIASED_QUALITY, _FF_SWISS, face,
            )
            if not font:
                continue
            if self._face:
                return font
            previous = api.SelectObject(dc, font)
            buffer = ctypes.create_unicode_buffer(64)
            api.GetTextFaceW(dc, 64, buffer)
            api.SelectObject(dc, previous)
            if buffer.value.lower() == face.lower():
                self._face = face
                return font
            api.DeleteObject(font)
        return api.CreateFontW(
            -max(8, int(height)), 0, escapement, escapement, weight, 0, 0, 0, _DEFAULT_CHARSET, _OUT_TT_PRECIS,
            _CLIP_DEFAULT_PRECIS, _ANTIALIASED_QUALITY, _FF_SWISS, None,
        )

    def _paint(self, api: _Api, dc: Any, width: int, height: int, brush: Any) -> None:
        rect = api.w.RECT(0, 0, width, height)
        api.FillRect(dc, ctypes.byref(rect), brush)
        if width <= 0 or height <= 0 or not self.lines:
            return
        rotation = self.rotation_deg
        across, down = (height, width) if rotation in (90, 270) else (width, height)
        base = max(12.0, min(across, down) * 0.06)
        sizes = [base] + [base * 0.62] * (len(self.lines) - 1)
        gap = base * 0.55
        block = sum(sizes) + gap * (len(sizes) - 1)
        escapement = ((360 - rotation) % 360) * 10  # GDI turns text counterclockwise; our rotation is clockwise
        angle = math.radians(rotation)
        sin_a, cos_a = math.sin(angle), math.cos(angle)
        api.SetBkMode(dc, _TRANSPARENT)
        api.SetTextAlign(dc, _TA_CENTER | _TA_BASELINE)
        top = -block / 2.0
        for index, (text, size) in enumerate(zip(self.lines, sizes)):
            weight = _FW_SEMIBOLD if index == 0 else _FW_NORMAL
            font = self._font(api, dc, size, weight, escapement)
            previous = api.SelectObject(dc, font)
            extent = api.w.SIZE()
            if api.GetTextExtentPoint32W(dc, text, len(text), ctypes.byref(extent)) and extent.cx > across * 0.86:
                api.SelectObject(dc, previous)
                api.DeleteObject(font)
                font = self._font(api, dc, size * across * 0.86 / extent.cx, weight, escapement)
                previous = api.SelectObject(dc, font)
            baseline = top + size * 0.82
            # Content offset (0, baseline) below the centre, turned clockwise by the rotation onto the screen.
            x = width / 2.0 - baseline * sin_a
            y = height / 2.0 + baseline * cos_a
            api.SetTextColor(dc, self._colours[0 if index == 0 else 1])
            api.TextOutW(dc, int(round(x)), int(round(y)), text, len(text))
            api.SelectObject(dc, previous)
            api.DeleteObject(font)
            top += size + gap


__all__ = [
    "MESSAGE_KO", "MESSAGE_EN", "DEFAULT_LINES", "BACKGROUND_RGB", "PRIMARY_RGB", "SECONDARY_RGB", "MaintenanceScreen",
    "monitor_rects",
]
