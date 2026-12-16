"""Stability-run monitor: one CSV row every 30 s, flushed and fsynced (not collected by pytest).

    python research/bench/stability/monitor.py --data-dir var/stability --out research/results/stability/<date>

Standard library and ctypes only, so it keeps sampling when the kiosk's own code is broken. Per sample:

* per role (supervisor, engine, app - every process of the role: the venv launcher chain and the interpreter):
  private bytes, working set, handles, threads, CPU (percent of one core over the interval), GDI / USER objects,
  GPU 3D / compute / NPU utilisation and GPU dedicated / shared memory (Windows performance counters "GPU Engine" and
  "GPU Process Memory"), priority class of the main process;
* the machine: CPU (percent of all 8 logical processors), the CPU used by everything that is not the stack (the other
  agents' load), the three busiest other processes, memory load, available memory, commit charge, system handles and
  threads, GPU and NPU utilisation per engine type, GPU shared memory;
* the supervisor's status file (state, starts, crashes, hangs, maintenance, heartbeat fps) and its age;
* the stability driver's latest 30-s window (app_windows.jsonl: engine fps / stage latency / NPU state, app frame
  intervals, GUI-thread stalls, visitor phase), and its age;
* new WARNING / ERROR / CRITICAL lines in the kiosk logs (Qt warnings separately); every new ERROR, CRITICAL, traceback
  or fatal line is also copied to log_errors.txt;
* how late the sample itself was (a frozen machine shows as a late or a missing row).

Stops when <out>/monitor.stop exists or after --hours.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import pathlib
import re
import sys
import time
import traceback
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32 = ctypes.WinDLL("user32", use_last_error=True)
pdh = ctypes.WinDLL("pdh")

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
TH32CS_SNAPPROCESS = 0x00000002
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
NCPU = os.cpu_count() or 8
PRIORITY_NAMES = {0x40: "idle", 0x4000: "below_normal", 0x20: "normal", 0x8000: "above_normal", 0x80: "high",
                  0x100: "realtime"}


class FILETIME(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

    def value(self) -> int:
        return (self.hi << 32) | self.lo


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                       "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                       "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
        (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                          "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


class PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
                                       "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
                                       "KernelNonpaged", "PageSize")] + [
        ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD)]


k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
k32.OpenProcess.restype = wintypes.HANDLE
k32.CloseHandle.argtypes = (wintypes.HANDLE,)
k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD)
k32.GetProcessHandleCount.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(FILETIME),) * 4
k32.GetSystemTimes.argtypes = (ctypes.POINTER(FILETIME),) * 3
k32.GetPriorityClass.argtypes = (wintypes.HANDLE,)
k32.GetPriorityClass.restype = wintypes.DWORD
k32.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(MEMORYSTATUSEX),)
k32.K32GetPerformanceInfo.argtypes = (ctypes.POINTER(PERFORMANCE_INFORMATION), wintypes.DWORD)
k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                           ctypes.POINTER(wintypes.DWORD))
user32.GetGuiResources.argtypes = (wintypes.HANDLE, wintypes.DWORD)
user32.GetGuiResources.restype = wintypes.DWORD


# ------------------------------------------------------------------------------------------------ processes
def snapshot() -> dict[int, tuple[int, int, str]]:
    """pid -> (parent pid, threads, exe name) of every process."""
    out: dict[int, tuple[int, int, str]] = {}
    h = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not h or h == INVALID_HANDLE_VALUE:
        return out
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = k32.Process32FirstW(h, ctypes.byref(e))
        while ok:
            out[int(e.th32ProcessID)] = (int(e.th32ParentProcessID), int(e.cntThreads), e.szExeFile)
            ok = k32.Process32NextW(h, ctypes.byref(e))
    finally:
        k32.CloseHandle(h)
    return out


def proc_info(pid: int, gui: bool = False) -> dict | None:
    """Memory, handles, CPU time, priority (and GDI / USER objects) of one process, or None."""
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        out: dict = {}
        mem = PROCESS_MEMORY_COUNTERS_EX()
        mem.cb = ctypes.sizeof(mem)
        if k32.K32GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb):
            out["private"] = int(mem.PrivateUsage)
            out["ws"] = int(mem.WorkingSetSize)
            out["peak_ws"] = int(mem.PeakWorkingSetSize)
        count = wintypes.DWORD()
        if k32.GetProcessHandleCount(h, ctypes.byref(count)):
            out["handles"] = int(count.value)
        c, e, kt, ut = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
            out["created"] = c.value()
            out["cpu"] = kt.value() + ut.value()
        out["priority"] = PRIORITY_NAMES.get(int(k32.GetPriorityClass(h)), "?")
        if gui:
            out["gdi"] = int(user32.GetGuiResources(h, 0))
            out["user"] = int(user32.GetGuiResources(h, 1))
        return out
    finally:
        k32.CloseHandle(h)


def proc_cpu(pid: int) -> tuple[int, int] | None:
    """(creation time, kernel + user time) in 100-ns units, or None."""
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        c, e, kt, ut = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
            return c.value(), kt.value() + ut.value()
        return None
    finally:
        k32.CloseHandle(h)


def system_times() -> tuple[int, int]:
    """(idle, total) processor time in 100-ns units, summed over all processors."""
    idle, kern, user = FILETIME(), FILETIME(), FILETIME()
    k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    return idle.value(), kern.value() + user.value()  # kernel time includes idle time


# ------------------------------------------------------------------------------------------------ PDH (GPU / NPU)
PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_NOCAP100 = 0x00008000
PDH_MORE_DATA = 0x800007D2


class PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", PDH_FMT_COUNTERVALUE)]


pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE))
pdh.PdhOpenQueryW.restype = wintypes.LONG
pdh.PdhAddEnglishCounterW.argtypes = (wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t,
                                      ctypes.POINTER(wintypes.HANDLE))
pdh.PdhAddEnglishCounterW.restype = wintypes.LONG
pdh.PdhCollectQueryData.argtypes = (wintypes.HANDLE,)
pdh.PdhCollectQueryData.restype = wintypes.LONG
pdh.PdhGetFormattedCounterArrayW.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                             ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
pdh.PdhGetFormattedCounterArrayW.restype = wintypes.LONG

INSTANCE_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+(?:_eng_(\d+)_engtype_(\w+))?", re.I)
ADAPTER_RE = re.compile(r"luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys", re.I)


class Gpu:
    """Wildcard PDH counters: GPU Engine utilisation, GPU Process Memory, GPU Adapter Memory."""

    PATHS = {
        "util": r"\GPU Engine(*)\Utilization Percentage",
        "pded": r"\GPU Process Memory(*)\Dedicated Usage",
        "pshr": r"\GPU Process Memory(*)\Shared Usage",
        "ashr": r"\GPU Adapter Memory(*)\Shared Usage",
        "aded": r"\GPU Adapter Memory(*)\Dedicated Usage",
    }

    def __init__(self) -> None:
        self.query = wintypes.HANDLE()
        self.counters: dict[str, wintypes.HANDLE] = {}
        self.ok = pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) == 0
        if self.ok:
            for key, path in self.PATHS.items():
                h = wintypes.HANDLE()
                if pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(h)) == 0:
                    self.counters[key] = h
            pdh.PdhCollectQueryData(self.query)
        self.gpu_luid: str | None = None
        self.npu_luid: str | None = None

    def _array(self, h: wintypes.HANDLE) -> list[tuple[str, float]]:
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        status = pdh.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if (status & 0xFFFFFFFF) != PDH_MORE_DATA or size.value == 0:
            return []
        buf = (ctypes.c_byte * size.value)()
        status = pdh.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(count), buf)
        if status != 0:
            return []
        items = ctypes.cast(buf, ctypes.POINTER(PDH_FMT_COUNTERVALUE_ITEM_W))
        out = []
        for i in range(count.value):
            it = items[i]
            if it.FmtValue.CStatus in (0, 1):  # PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA
                out.append((str(it.szName), float(it.FmtValue.doubleValue)))
        return out

    def sample(self, roles: dict[str, set[int]]) -> dict:
        """Utilisation per engine type (machine and per role) and memory (adapter and per role)."""
        out: dict = {}
        if not self.ok or pdh.PdhCollectQueryData(self.query) != 0:
            return out
        engines: dict[tuple[str, str, str], float] = {}  # (luid, eng, type) -> sum over processes
        role_util: dict[tuple[str, str, str], float] = {}  # (role, luid, type) -> sum
        types_by_luid: dict[str, set[str]] = {}
        pid_role = {pid: role for role, pids in roles.items() for pid in pids}
        if "util" in self.counters:
            for name, value in self._array(self.counters["util"]):
                m = INSTANCE_RE.search(name)
                if not m or m.group(3) is None:
                    continue
                pid, luid, eng, typ = int(m.group(1)), m.group(2).lower(), m.group(3), m.group(4).lower()
                types_by_luid.setdefault(luid, set()).add(typ)
                engines[(luid, eng, typ)] = engines.get((luid, eng, typ), 0.0) + value
                role = pid_role.get(pid)
                if role:
                    role_util[(role, luid, typ)] = role_util.get((role, luid, typ), 0.0) + value
        for luid, types in types_by_luid.items():
            if types == {"neural"}:
                self.npu_luid = luid
            elif "compute" in types or "videodecode" in types:
                self.gpu_luid = luid
        g, n = self.gpu_luid, self.npu_luid
        if g:
            per_type: dict[str, float] = {}
            for (luid, _eng, typ), v in engines.items():
                if luid == g:
                    per_type[typ] = max(per_type.get(typ, 0.0), v)
            out["gpu_util_max"] = round(max(per_type.values(), default=0.0), 1)
            # (OpenVINO's GPU plugin runs on the Arc GPU's "neural" engine type, not on "compute")
            for typ, col in (("3d", "gpu_3d"), ("compute", "gpu_compute"), ("neural", "gpu_neural"),
                             ("copy", "gpu_copy"), ("videoprocessing", "gpu_vproc")):
                out[col] = round(per_type.get(typ, 0.0), 1)
        if n:
            out["npu_util"] = round(max((v for (luid, _e, _t), v in engines.items() if luid == n), default=0.0), 1)
        for role in roles:
            if g:
                out[f"{role}_gpu3d"] = round(role_util.get((role, g, "3d"), 0.0), 1)
                out[f"{role}_gpucomp"] = round(role_util.get((role, g, "compute"), 0.0)
                                               + role_util.get((role, g, "neural"), 0.0), 1)
            if n:
                out[f"{role}_npu"] = round(sum(v for (r, luid, _t), v in role_util.items() if r == role and luid == n), 1)
        for key, col in (("pded", "gpuded_mb"), ("pshr", "gpushr_mb")):
            if key not in self.counters:
                continue
            sums: dict[str, float] = {}
            for name, value in self._array(self.counters[key]):
                m = INSTANCE_RE.search(name)
                if not m:
                    continue
                role = pid_role.get(int(m.group(1)))
                if role:
                    sums[role] = sums.get(role, 0.0) + value
            for role in roles:
                out[f"{role}_{col}"] = round(sums.get(role, 0.0) / 2**20, 1)
        for key, col in (("ashr", "gpu_shared_mb"), ("aded", "gpu_dedicated_mb")):
            if key in self.counters and g:
                for name, value in self._array(self.counters[key]):
                    m = ADAPTER_RE.search(name)
                    if m and m.group(1).lower() == g:
                        out[col] = round(value / 2**20, 1)
        return out


# ------------------------------------------------------------------------------------------------ logs
LEVEL_RE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} (WARNING|ERROR|CRITICAL)\s+(\S+)\s+(\S+):")
BAD_RE = re.compile(r"Traceback \(most recent call last\)|Fatal Python error|Windows fatal exception|"
                    r"access violation|exited with code|could not be started", re.I)


class LogTail:
    """New lines of one log file since the last call (follows rotation by size)."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0
        self.partial = b""

    def new_lines(self) -> list[str]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.offset:  # rotated
            self.offset, self.partial = 0, b""
        if size == self.offset:
            return []
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read(min(size - self.offset, 8 * 2**20))
                self.offset = f.tell()
        except OSError:
            return []
        data = self.partial + data
        lines = data.split(b"\n")
        self.partial = lines.pop()
        return [ln.decode("utf-8", "replace").rstrip("\r") for ln in lines]


# ------------------------------------------------------------------------------------------------ main
ROLES = ("supervisor", "engine", "app")
DRIVER_KEYS = (
    "cycle", "phase", "mode", "stage", "players", "people_in_view", "connected", "eng_fps_mean", "eng_fps_min",
    "eng_ms_total", "eng_ms_p95_max", "eng_ms_pose", "eng_ms_landmarks", "eng_ms_detect", "eng_ms_runners",
    "eng_ms_publish", "lat_engine_p50", "lat_engine_p95", "lat_engine_max", "lat_gui_p50", "lat_gui_p95",
    "lat_gui_max", "npu_state", "npu_detector", "npu_pose", "npu_inferences", "npu_timeouts", "npu_wait_p50",
    "npu_wait_p99", "npu_losses_24h", "npu_quarantined", "eng_memory_mb", "frames_n", "frame_p50", "frame_p95",
    "frame_p99", "frame_max", "frames_gt50", "frames_gt100", "frames_gt250", "frames_gt1000", "gui_late_max",
    "gui_late_gt200", "link_coalesced", "link_stalls", "link_connects", "qt_warning", "qt_critical", "py_warnings",
    "failed_replies", "app_uptime_s")
FIELDS = (
    ["t_local", "t_unix", "elapsed_min", "sample_late_s", "cpu_total_pct", "cpu_others_pct", "cpu_monitor_core_pct",
     "top_others", "others_python_n", "others_python_core_pct"]
    + [f"{r}_{k}" for r in ROLES for k in ("n", "pid", "private_mb", "main_private_mb", "ws_mb", "handles", "threads",
                                          "cpu_core_pct", "priority")]
    + ["app_gdi", "app_user", "mem_load_pct", "mem_avail_mb", "commit_mb", "commit_limit_mb", "sys_handles",
       "sys_threads", "sys_procs", "kernel_nonpaged_mb", "gpu_util_max", "gpu_3d", "gpu_compute", "gpu_neural",
       "gpu_copy", "gpu_vproc", "npu_util", "gpu_shared_mb", "gpu_dedicated_mb"]
    + [f"{r}_{k}" for r in ROLES for k in ("gpu3d", "gpucomp", "npu", "gpuded_mb", "gpushr_mb")]
    + ["status_age_s", "sup_state", "sup_uptime_s", "maintenance"]
    + [f"{r}_{k}" for r in ("engine", "app") for k in ("state", "attempts", "crashes", "hangs", "uptime_s", "hb_fps",
                                                      "hb_age_s")]
    + ["drv_age_s"] + [f"drv_{k}" for k in DRIVER_KEYS]
    + [f"log_{r}_{k}" for r in ROLES for k in ("warn", "err")]
    + ["log_app_qt_warn", "log_engine_console_bad", "log_app_console_bad", "monitor_errors", "note", "monitor_error"])


def read_json(path: pathlib.Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def last_jsonl(path: pathlib.Path) -> dict | None:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 256 * 1024))
            lines = f.read().splitlines()
        for line in reversed(lines):
            try:
                return json.loads(line)
            except ValueError:
                continue
    except OSError:
        pass
    return None


def role_pids(status: dict | None, snap: dict[int, tuple[int, int, str]]) -> dict[str, set[int]]:
    """Processes per role: the supervisor's interpreter and its launcher chain, each child's job processes."""
    roles: dict[str, set[int]] = {r: set() for r in ROLES}
    if not status:
        return roles
    sup = status.get("pid")
    if isinstance(sup, int) and sup in snap:
        roles["supervisor"].add(sup)
        parent = snap[sup][0]
        for _ in range(4):  # the venv launcher chain above the interpreter
            if parent in snap and snap[parent][2].lower() in ("python.exe", "pythonw.exe"):
                roles["supervisor"].add(parent)
                parent = snap[parent][0]
            else:
                break
    for role in ("engine", "app"):
        child = (status.get("children") or {}).get(role) or {}
        for pid in child.get("processes") or []:
            if isinstance(pid, int) and pid in snap:
                roles[role].add(pid)
    return roles


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--csv-name", default="stability.csv")
    a = ap.parse_args(argv)
    data = a.data_dir.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_file = data / "run" / "status.json"
    driver_file = out / "app_windows.jsonl"
    faults_file = out / "faults.jsonl"
    stop_file = out / "monitor.stop"
    errors_file = out / "log_errors.txt"
    log_dir = data / "log"
    tails = {name: LogTail(log_dir / f"{name}.log") for name in ("supervisor", "engine", "app")}
    console_tails = {name: LogTail(log_dir / f"{name}.console.log") for name in ("engine", "app")}
    crash_sizes: dict[str, int] = {}
    gpu = Gpu()
    me = os.getpid()
    snap0 = snapshot()
    mine = {me}
    parent = snap0.get(me, (0, 0, ""))[0]
    for _ in range(4):  # this monitor's own launcher chain is not "others"
        if parent in snap0 and snap0[parent][2].lower() in ("python.exe", "pythonw.exe"):
            mine.add(parent)
            parent = snap0[parent][0]
        else:
            break
    prev_cpu: dict[int, tuple[int, int]] = {}  # pid -> (created, cpu)
    for pid in snap0:
        v = proc_cpu(pid)
        if v:
            prev_cpu[pid] = v
    prev_sys = system_times()
    prev_t = time.monotonic()
    faults_seen = 0
    csv_path = out / a.csv_name
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    f = open(csv_path, "a", newline="", encoding="utf-8")
    writer: csv.DictWriter | None = None
    t_start = time.monotonic()
    next_due = t_start + a.interval
    errors = 0
    while True:
        delay = next_due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        late = time.monotonic() - next_due
        next_due += a.interval
        while next_due < time.monotonic():  # starved for more than an interval: skip, the row says how late
            next_due += a.interval
        row: dict = {"t_local": time.strftime("%Y-%m-%d %H:%M:%S"), "t_unix": round(time.time(), 1),
                     "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2), "sample_late_s": round(late, 2)}
        try:
            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now
            snap = snapshot()
            status = read_json(status_file)
            roles = role_pids(status, snap)
            stack = set().union(*roles.values())
            # ---- per process CPU (everything, for "others")
            cpu_now: dict[int, tuple[int, int]] = {}
            used: dict[int, float] = {}
            for pid in snap:
                v = proc_cpu(pid)
                if not v:
                    continue
                cpu_now[pid] = v
                old = prev_cpu.get(pid)
                base = old[1] if old and old[0] == v[0] else 0
                used[pid] = max(0, v[1] - base) / 1e7 / dt * 100.0  # percent of one core
            prev_cpu = cpu_now
            idle, total = system_times()
            d_idle, d_total = idle - prev_sys[0], total - prev_sys[1]
            prev_sys = (idle, total)
            busy_pct = 100.0 * (1.0 - d_idle / d_total) if d_total > 0 else 0.0
            row["cpu_total_pct"] = round(busy_pct, 1)
            stack_cores = sum(used.get(pid, 0.0) for pid in stack)
            others = {pid: u for pid, u in used.items() if pid not in stack and pid not in mine and pid != 0}
            row["cpu_others_pct"] = round(max(0.0, busy_pct - stack_cores / NCPU), 1)
            row["cpu_monitor_core_pct"] = round(sum(used.get(pid, 0.0) for pid in mine), 2)
            top = sorted(others.items(), key=lambda kv: -kv[1])[:3]
            row["top_others"] = " ".join(f"{snap[pid][2]}:{pid}:{u:.0f}" for pid, u in top if pid in snap)
            py_others = [u for pid, u in others.items() if pid in snap and snap[pid][2].lower().startswith("python")]
            row["others_python_n"] = len(py_others)
            row["others_python_core_pct"] = round(sum(py_others), 1)
            # ---- per role
            for role in ROLES:
                pids = roles[role]
                row[f"{role}_n"] = len(pids)
                tot = {"private": 0, "ws": 0, "handles": 0, "threads": 0}
                main_pid, main_private, prio, gdi, usr = None, -1, "", "", ""
                for pid in pids:
                    info = proc_info(pid, gui=(role == "app"))
                    if not info:
                        continue
                    for k in ("private", "ws", "handles"):
                        tot[k] += info.get(k, 0)
                    tot["threads"] += snap[pid][1]
                    if info.get("private", 0) > main_private:
                        main_pid, main_private = pid, info.get("private", 0)
                        prio = info.get("priority", "")
                        gdi, usr = info.get("gdi", ""), info.get("user", "")
                row[f"{role}_pid"] = main_pid if main_pid is not None else ""
                row[f"{role}_private_mb"] = round(tot["private"] / 2**20, 1) if pids else ""
                row[f"{role}_main_private_mb"] = round(main_private / 2**20, 1) if main_private >= 0 else ""
                row[f"{role}_ws_mb"] = round(tot["ws"] / 2**20, 1) if pids else ""
                row[f"{role}_handles"] = tot["handles"] if pids else ""
                row[f"{role}_threads"] = tot["threads"] if pids else ""
                row[f"{role}_cpu_core_pct"] = round(sum(used.get(pid, 0.0) for pid in pids), 1) if pids else ""
                row[f"{role}_priority"] = prio
                if role == "app":
                    row["app_gdi"], row["app_user"] = gdi, usr
            # ---- machine memory
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                row["mem_load_pct"] = int(ms.dwMemoryLoad)
                row["mem_avail_mb"] = round(ms.ullAvailPhys / 2**20)
            pi = PERFORMANCE_INFORMATION()
            pi.cb = ctypes.sizeof(pi)
            if k32.K32GetPerformanceInfo(ctypes.byref(pi), pi.cb):
                row["commit_mb"] = round(pi.CommitTotal * pi.PageSize / 2**20)
                row["commit_limit_mb"] = round(pi.CommitLimit * pi.PageSize / 2**20)
                row["sys_handles"] = int(pi.HandleCount)
                row["sys_threads"] = int(pi.ThreadCount)
                row["sys_procs"] = int(pi.ProcessCount)
                row["kernel_nonpaged_mb"] = round(pi.KernelNonpaged * pi.PageSize / 2**20)
            # ---- GPU / NPU
            row.update(gpu.sample(roles))
            # ---- supervisor status
            if status:
                try:
                    row["status_age_s"] = round(time.time() - status_file.stat().st_mtime, 1)
                except OSError:
                    row["status_age_s"] = ""
                row["sup_state"] = status.get("state", "")
                row["sup_uptime_s"] = status.get("uptime_s", "")
                row["maintenance"] = int(bool((status.get("maintenance") or {}).get("active")))
                for role in ("engine", "app"):
                    c = (status.get("children") or {}).get(role) or {}
                    row[f"{role}_state"] = c.get("state", "")
                    row[f"{role}_attempts"] = c.get("attempts", "")
                    row[f"{role}_crashes"] = c.get("crashes", "")
                    row[f"{role}_hangs"] = c.get("hangs", "")
                    row[f"{role}_uptime_s"] = c.get("uptime_s", "")
                    hb = c.get("heartbeat") or {}
                    row[f"{role}_hb_fps"] = hb.get("fps", "")
                    row[f"{role}_hb_age_s"] = hb.get("age_s", "")
            # ---- the driver's window
            d = last_jsonl(driver_file)
            if d and d.get("kind") == "window":
                row["drv_age_s"] = round(time.time() - float(d.get("t_unix", 0)), 1)
                for key in DRIVER_KEYS:
                    row[f"drv_{key}"] = d.get(key, "")
            # ---- logs
            for name, tail in tails.items():
                warn = err = qt = 0
                for line in tail.new_lines():
                    m = LEVEL_RE.match(line)
                    if m:
                        if m.group(1) == "WARNING":
                            warn += 1
                            if m.group(3) == "posekiosk.qt":
                                qt += 1
                        else:
                            err += 1
                            _append(errors_file, f"[{name}] {line[:500]}")
                    elif BAD_RE.search(line):
                        _append(errors_file, f"[{name}] {line[:500]}")
                row[f"log_{name}_warn"] = warn
                row[f"log_{name}_err"] = err
                if name == "app":
                    row["log_app_qt_warn"] = qt
            for name, tail in console_tails.items():
                bad = 0
                for line in tail.new_lines():
                    if BAD_RE.search(line) and not LEVEL_RE.match(line):
                        bad += 1
                        _append(errors_file, f"[{name}.console] {line[:500]}")
                row[f"log_{name}_console_bad"] = bad
            for crash in log_dir.glob("*.crash.log"):
                try:
                    size = crash.stat().st_size
                except OSError:
                    continue
                if size != crash_sizes.get(crash.name, size if row["elapsed_min"] < 1 else 0):
                    _append(errors_file, f"[crash log] {crash.name} grew to {size} bytes")
                crash_sizes[crash.name] = size
            # ---- faults injected by the operator
            try:
                lines = faults_file.read_text(encoding="utf-8").splitlines() if faults_file.exists() else []
            except OSError:
                lines = []
            if len(lines) > faults_seen:
                row["note"] = " | ".join(x[:120] for x in lines[faults_seen:])
                faults_seen = len(lines)
        except Exception as exc:  # noqa: BLE001 - the monitor never stops for a bad sample
            errors += 1
            row["monitor_error"] = f"{type(exc).__name__}: {exc}"[:200]
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
        row["monitor_errors"] = errors
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
        if stop_file.exists() or time.monotonic() - t_start > a.hours * 3600:
            break
    f.close()
    return 0


def _append(path: pathlib.Path, text: str) -> None:
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
