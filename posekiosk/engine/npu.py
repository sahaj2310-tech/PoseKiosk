"""The engine's memory of NPU losses: quarantine, and the restart that gets a lost NPU back (R_npu_study 8.4).

A lost NPU cannot be reopened in the process that lost it, but a fresh process gets a healthy one (measured 3-7 s;
research/notes/R_npu_study.md 5.2). So the engine runs on the GPU standby at once and restarts itself (exit code 10)
at the next idle attract moment. To stop that from becoming a loop, every loss is written to
``<data>\\run\\npu_state.json`` and an engine that finds ``perception.npu_max_losses_per_day`` losses in the last 24
hours starts without the NPU (quarantine) until the oldest of them is a day old; an engine running in quarantine then
restarts at the next idle attract moment to use the NPU again (``posekiosk.engine.pipeline``).

The same file guards against the one failure the guard in ``posekiosk.perception.blazepose`` cannot catch: a call on a
lost NPU aborts the process (0xC0000409) without any Python exception. An engine that uses the NPU (its start-up
self-tests included) marks the file ``running``; an orderly exit clears the mark, and so does a loss once it is booked
(the incident counts once). A new engine that still finds the mark counts the previous run as a loss ("ended without
an orderly exit while using the NPU") - but only when it ended in the same Windows sign-in: a mark left behind by a
restart of the PC (the nightly ``shutdown /r /f``), a power cut or a sign-out (the way to reach Windows from the kiosk)
is the end of the Windows session, not of the NPU, and is only logged. Within one sign-in an unclean end counts only
when it happened **inside an NPU call** (:class:`NpuInflight`: a 64-byte memory-mapped file that the NPU guard of
``posekiosk.perception.blazepose`` sets before every call into the NPU plugin - start, wait, outputs, compile, releasing
dead NPU objects - and clears after it; the operating system keeps its last state when the process dies). An abort
or a hang inside such a call (the supervisor kills the hung engine) is an NPU loss; an end anywhere else - a crash
outside the NPU, Task Manager, the supervisor's kill of an engine hung in other code - is logged and not counted.
Without readable in-flight information (no file, another process's) the end counts, the safe side. The mark is
refreshed about once a minute (``touch_running``), so such a loss is dated within a minute of the end, not at the next
start. (2026-11-15 stability run: an engine killed on purpose plus one transient watchdog timeout quarantined the NPU
for the day; the guard now also gives a late request one more watchdog window.)
"""
from __future__ import annotations

import json
import logging
import mmap
import os
import pathlib
import struct
import time

from ..core.paths import atomic_write_text

log = logging.getLogger(__name__)

#: Losses older than this no longer count.
LOSS_WINDOW_S = 24 * 3600.0
#: Losses kept in the file (older ones are dropped even inside the window).
KEEP_LOSSES = 20
#: The engine restarts to regain a lost NPU only after the app has shown attract this long with nobody engaged.
RESTART_IDLE_S = 10.0
STATE_FILE = "npu_state.json"
#: The in-flight flag (beside STATE_FILE): see :class:`NpuInflight`.
INFLIGHT_FILE = "npu_inflight.bin"


class NpuInflight:
    """A persistent "this process is inside an NPU call right now" flag (``<data>\\run\\npu_inflight.bin``).

    64 bytes, memory-mapped: ``enter(what)`` / ``leave()`` are a few stores into memory (no system call: they run
    around every NPU request, about 70 per second), and because the pages belong to a file the operating system
    keeps their last content when the process aborts or is killed - the next engine reads it with :meth:`read`.
    Layout: magic ``POSEKNPI``, pid, in-flight flag, calls entered, time of the last enter (Unix seconds), name of
    the call. Never raises; without a usable file it does nothing (and the next start counts an unclean end)."""

    MAGIC = b"POSEKNPI"
    _LAYOUT = struct.Struct("<8sIIQd24s")  # 52 bytes of 64
    SIZE = 64

    def __init__(self, path: str | os.PathLike[str], clock=time.time) -> None:
        self.path = pathlib.Path(path)
        self._clock = clock
        self._map: mmap.mmap | None = None
        self._pid = os.getpid()
        self._calls = 0
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "r+b" if self.path.exists() else "w+b") as f:
                if os.fstat(f.fileno()).st_size != self.SIZE:
                    f.truncate(self.SIZE)
                f.seek(0)
                f.write(bytes(self.SIZE))
                f.flush()
                self._map = mmap.mmap(f.fileno(), self.SIZE)
            self._store(0, b"")
        except (OSError, ValueError) as exc:
            log.warning("NPU in-flight flag unavailable (%s): an unclean end of this engine counts as an NPU loss", exc)
            self._map = None

    def _store(self, flag: int, what: bytes) -> None:
        m = self._map
        if m is not None:
            self._LAYOUT.pack_into(m, 0, self.MAGIC, self._pid, flag, self._calls, self._clock(), what)

    def enter(self, what: str) -> None:
        """An NPU call starts (``what``: start_async, wait, compile ...)."""
        self._calls += 1
        try:
            self._store(1, str(what).encode("ascii", "replace")[:24])
        except (ValueError, TypeError, struct.error):
            pass

    def leave(self) -> None:
        """The NPU call returned (or raised)."""
        try:
            m = self._map
            if m is not None:
                struct.pack_into("<I", m, 12, 0)
        except (ValueError, TypeError, struct.error):
            pass

    def close(self) -> None:
        m, self._map = self._map, None
        if m is not None:
            try:
                m.close()
            except (BufferError, ValueError, OSError):
                pass

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> dict | None:
        """The flag as the last process left it: ``{pid, in_flight, calls, t_unix, what}``, or None (no file, other
        content)."""
        try:
            raw = pathlib.Path(path).read_bytes()[: cls._LAYOUT.size]
            magic, pid, flag, calls, t, what = cls._LAYOUT.unpack(raw)
        except (OSError, ValueError, struct.error):
            return None
        if magic != cls.MAGIC:
            return None
        return {"pid": int(pid), "in_flight": bool(flag), "calls": int(calls), "t_unix": float(t),
                "what": what.split(b"\x00", 1)[0].decode("ascii", "replace")}


def windows_signin() -> str | None:
    """The Windows sign-in this process runs in, as ``"<session id>:<logon time>"`` (``WTSQuerySessionInformation``);
    every sign-in - also the automatic one after each restart of the PC - has its own. None where unknown."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class WTSINFOW(ctypes.Structure):
            _fields_ = [("State", ctypes.c_int), ("SessionId", wintypes.DWORD)] + [
                (n, wintypes.DWORD) for n in ("InBytes", "OutBytes", "InFrames", "OutFrames", "InCompressed",
                                              "OutCompressed")] + [
                ("WinStationName", wintypes.WCHAR * 32), ("Domain", wintypes.WCHAR * 17),
                ("UserName", wintypes.WCHAR * 21), ("ConnectTime", ctypes.c_longlong),
                ("DisconnectTime", ctypes.c_longlong), ("LastInputTime", ctypes.c_longlong),
                ("LogonTime", ctypes.c_longlong), ("CurrentTime", ctypes.c_longlong)]

        wts = ctypes.WinDLL("wtsapi32")
        query = wts.WTSQuerySessionInformationW
        query.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                          ctypes.POINTER(wintypes.DWORD))
        query.restype = wintypes.BOOL
        wts.WTSFreeMemory.argtypes = (ctypes.c_void_p,)
        buf, size = ctypes.c_void_p(), wintypes.DWORD()
        # WTS_CURRENT_SERVER_HANDLE, WTS_CURRENT_SESSION, WTSSessionInfo
        if not query(None, 0xFFFFFFFF, 24, ctypes.byref(buf), ctypes.byref(size)) or not buf.value:
            return None
        try:
            if size.value < ctypes.sizeof(WTSINFOW):
                return None
            info = ctypes.cast(buf, ctypes.POINTER(WTSINFOW)).contents
            return f"{int(info.SessionId)}:{int(info.LogonTime)}"
        finally:
            wts.WTSFreeMemory(buf)
    except Exception:  # noqa: BLE001 - unknown: the boot time decides alone
        return None


def boot_unix() -> float | None:
    """When Windows last started, as a Unix time (``GetTickCount64``; Fast Startup is off on the kiosk), or None."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        tick = ctypes.WinDLL("kernel32").GetTickCount64
        tick.restype = ctypes.c_ulonglong
        return time.time() - tick() / 1000.0
    except Exception:  # noqa: BLE001
        return None


class NpuLossBook:
    """Read and write ``npu_state.json``: ``{"losses": [{"t_unix", "time", "reason"}], "running": {"pid", "t_unix",
    "t_alive", "signin", "boot_unix"} | null}``.

    Never raises: an unreadable file counts as empty (and is rewritten on the next change). ``signin`` and ``boot`` are
    the functions that tell the Windows sign-in and the boot time (replaceable in tests)."""

    def __init__(self, path: str | os.PathLike[str], clock=time.time, signin=None, boot=None) -> None:
        self.path = pathlib.Path(path)
        #: the in-flight flag the NPU guard keeps (:class:`NpuInflight`); read by :meth:`take_unclean_exit`
        self.inflight_path = self.path.with_name(INFLIGHT_FILE)
        self._clock = clock
        self._signin = signin if signin is not None else lambda: windows_signin()
        self._boot = boot if boot is not None else lambda: boot_unix()

    # ------------------------------------------------------------------------------------------------ file
    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"losses": [], "running": None}
        except (OSError, ValueError) as exc:
            log.warning("unreadable %s (%s): starting from an empty NPU history", self.path.name, exc)
            return {"losses": [], "running": None}
        if not isinstance(data, dict):
            return {"losses": [], "running": None}
        losses = [x for x in data.get("losses") or []
                  if isinstance(x, dict) and isinstance(x.get("t_unix"), (int, float))]
        running = data.get("running") if isinstance(data.get("running"), dict) else None
        return {"losses": losses, "running": running}

    def _write(self, data: dict) -> None:
        data = dict(data, note="NPU losses of the engine (posekiosk.engine.npu); delete this file to forget them")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self.path, json.dumps(data, indent=1))
        except OSError as exc:
            log.warning("could not write %s: %s", self.path, exc)

    # ------------------------------------------------------------------------------------------------ queries
    def recent(self) -> list[dict]:
        """Losses of the last 24 hours, oldest first."""
        now = self._clock()
        return sorted((x for x in self._read()["losses"] if now - float(x["t_unix"]) < LOSS_WINDOW_S),
                      key=lambda x: float(x["t_unix"]))

    def quarantine_until(self, limit: int) -> float | None:
        """Unix time until which the NPU stays unused (``limit`` or more losses in 24 h), else None."""
        recent = self.recent()
        if limit < 1 or len(recent) < limit:
            return None
        # the NPU comes back once fewer than ``limit`` losses remain in the window
        return float(recent[len(recent) - limit]["t_unix"]) + LOSS_WINDOW_S

    # ------------------------------------------------------------------------------------------------ changes
    def record(self, reason: str, t_unix: float | None = None) -> int:
        """Store one loss (at ``t_unix``, default now); returns the number of losses in the last 24 hours."""
        data = self._read()
        now = self._clock()
        t = now if t_unix is None else min(float(t_unix), now)
        losses = [x for x in data["losses"] if now - float(x["t_unix"]) < LOSS_WINDOW_S]
        losses.append({"t_unix": round(t, 3), "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)),
                       "reason": str(reason)[:300]})
        losses.sort(key=lambda x: float(x["t_unix"]))
        data["losses"] = [x for x in losses if now - float(x["t_unix"]) < LOSS_WINDOW_S][-KEEP_LOSSES:]
        self._write(data)
        return len(data["losses"])

    def ended_with_windows(self, mark: dict) -> str | None:
        """Why a ``running`` mark left behind is no NPU loss - Windows restarted or lost power, or the sign-in it ran in
        ended - or None when it is (the same sign-in, or nothing tells otherwise)."""
        boot = self._boot()
        try:
            rebooted = boot is not None and float(mark.get("t_unix") or 0.0) < boot
        except (TypeError, ValueError):
            rebooted = False
        signin, theirs = self._signin(), mark.get("signin")
        if signin and theirs:  # exact (no clock involved): decides when both are known
            if signin == theirs:
                return None
            return ("the PC restarted or lost power while it ran" if rebooted
                    else "the Windows sign-in it ran in ended (sign-out) while it ran")
        return "the PC restarted or lost power while it ran" if rebooted else None

    def take_unclean_exit(self) -> dict | None:
        """At start: the ``running`` mark of a previous engine that used the NPU and did not exit in order, else None.
        The mark is cleared either way. It comes back with ``counted`` - recorded as a loss (dated at its last sign of
        life, ``t_alive``, or at the NPU call it ended in) - and ``cause``. Not counted: a mark from another Windows
        sign-in or an earlier boot (the PC restarted, lost power, the sign-in ended), and an end outside every NPU call
        (the in-flight flag of that very process says no call was running). ``in_flight`` carries what the flag said."""
        data = self._read()
        mark = data.get("running")
        if not mark:
            return None
        data["running"] = None
        self._write(data)
        try:
            pid = int(mark.get("pid", -1))
        except (TypeError, ValueError):
            pid = -1
        if pid == os.getpid():
            return None
        why_not = self.ended_with_windows(mark)
        if why_not is not None:
            return dict(mark, counted=False, cause=why_not)
        flag = NpuInflight.read(self.inflight_path)
        if flag is not None and flag["pid"] != pid:
            flag = None  # another process's flag: no information about this end
        if flag is not None and not flag["in_flight"]:
            return dict(mark, counted=False, in_flight=flag,
                        cause=f"the previous engine (pid {pid}) ended without an orderly exit, but outside every NPU "
                              f"call ({flag['calls']} calls made): a crash or kill elsewhere, not an NPU loss")
        if flag is not None:
            cause = (f"the previous engine (pid {pid}) ended inside an NPU call ({flag['what']}, started "
                     f"{time.strftime('%H:%M:%S', time.localtime(flag['t_unix']))})")
            when = flag["t_unix"]
        else:
            cause = (f"the previous engine (pid {pid}) ended without an orderly exit while using the NPU (no in-flight "
                     f"information: counted)")
            alive = mark.get("t_alive")
            when = float(alive) if isinstance(alive, (int, float)) else None
        self.record(cause, when)
        return dict(mark, counted=True, cause=cause, in_flight=flag)

    def mark_running(self) -> None:
        """Mark "this process uses the NPU" (cleared by ``clear_running`` on an orderly exit)."""
        data = self._read()
        now = round(self._clock(), 3)
        boot = self._boot()
        data["running"] = {"pid": os.getpid(), "t_unix": now, "t_alive": now, "signin": self._signin(),
                           "boot_unix": None if boot is None else round(boot, 1)}
        self._write(data)

    def touch_running(self) -> None:
        """Refresh the mark's last sign of life (``t_alive``): a loss booked for it at the next start is dated there."""
        data = self._read()
        mark = data.get("running")
        if mark and mark.get("pid") == os.getpid():
            mark["t_alive"] = round(self._clock(), 3)
            self._write(data)

    def clear_running(self) -> None:
        """Clear this process's mark (an orderly end; a mark of another process stays for ``take_unclean_exit``)."""
        data = self._read()
        mark = data.get("running")
        if mark and mark.get("pid") == os.getpid():
            data["running"] = None
            self._write(data)


def without_npu(first: str, preferences: list | None) -> str:
    """The device to use instead of the NPU: the first non-NPU entry of the stage's preference list, else the GPU."""
    if str(first).split(".")[0].upper() != "NPU":
        return first
    for dev in preferences or []:
        if str(dev).split(".")[0].upper() != "NPU":
            return str(dev).upper()
    return "GPU"


__all__ = ["NpuLossBook", "NpuInflight", "without_npu", "windows_signin", "boot_unix", "LOSS_WINDOW_S",
           "RESTART_IDLE_S", "STATE_FILE", "INFLIGHT_FILE", "KEEP_LOSSES"]
