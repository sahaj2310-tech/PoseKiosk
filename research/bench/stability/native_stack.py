"""Run a command under a minimal Win32 debugger and print the native stack of every access violation (no WinDbg).

    python research/bench/stability/native_stack.py [--all-first-chance] -- <program> <args...>

Not collected by pytest; standard library and ctypes only (dbghelp.dll from System32). The command and every process
it starts (the venv launcher starts the real interpreter) run under ``DEBUG_PROCESS``. On an access violation
(0xC0000005) the faulting thread's context is read and walked with ``StackWalk64``; each frame is printed as
``module!symbol+0xoffset`` - symbols are the DLLs' exports (Qt exports most of its classes, private ones included),
since the Qt / PySide binaries ship without PDBs. By default only second-chance violations (unhandled: the crash) and
the first first-chance one are reported; ``--all-first-chance`` reports every one. Then the exception is passed on,
so the program crashes exactly as it would without the debugger. The exit code is the program's.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
dbghelp = ctypes.WinDLL("dbghelp", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)

DEBUG_PROCESS = 0x1
CREATE_NEW_CONSOLE = 0x10
INFINITE = 0xFFFFFFFF
DBG_CONTINUE = 0x00010002
DBG_EXCEPTION_NOT_HANDLED = 0x80010001
EXCEPTION_DEBUG_EVENT, CREATE_THREAD_DEBUG_EVENT, CREATE_PROCESS_DEBUG_EVENT = 1, 2, 3
EXIT_THREAD_DEBUG_EVENT, EXIT_PROCESS_DEBUG_EVENT, LOAD_DLL_DEBUG_EVENT = 4, 5, 6
ACCESS_VIOLATION = 0xC0000005
THREAD_ALL_ACCESS = 0x1FFFFF
CONTEXT_FULL = 0x10000B
IMAGE_FILE_MACHINE_AMD64 = 0x8664
SYMOPT_UNDNAME, SYMOPT_DEFERRED_LOADS, SYMOPT_EXACT_SYMBOLS = 0x2, 0x4, 0x400


class EXCEPTION_RECORD(ctypes.Structure):
    _fields_ = [("ExceptionCode", wintypes.DWORD), ("ExceptionFlags", wintypes.DWORD),
                ("ExceptionRecord", ctypes.c_void_p), ("ExceptionAddress", ctypes.c_void_p),
                ("NumberParameters", wintypes.DWORD), ("ExceptionInformation", ctypes.c_size_t * 15)]


class EXCEPTION_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("ExceptionRecord", EXCEPTION_RECORD), ("dwFirstChance", wintypes.DWORD)]


class CREATE_PROCESS_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("hFile", wintypes.HANDLE), ("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("lpBaseOfImage", ctypes.c_void_p), ("dwDebugInfoFileOffset", wintypes.DWORD),
                ("nDebugInfoSize", wintypes.DWORD), ("lpThreadLocalBase", ctypes.c_void_p),
                ("lpStartAddress", ctypes.c_void_p), ("lpImageName", ctypes.c_void_p), ("fUnicode", wintypes.WORD)]


class LOAD_DLL_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("hFile", wintypes.HANDLE), ("lpBaseOfDll", ctypes.c_void_p), ("dwDebugInfoFileOffset", wintypes.DWORD),
                ("nDebugInfoSize", wintypes.DWORD), ("lpImageName", ctypes.c_void_p), ("fUnicode", wintypes.WORD)]


class EXIT_PROCESS_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("dwExitCode", wintypes.DWORD)]


class _U(ctypes.Union):
    _fields_ = [("Exception", EXCEPTION_DEBUG_INFO), ("CreateProcessInfo", CREATE_PROCESS_DEBUG_INFO),
                ("LoadDll", LOAD_DLL_DEBUG_INFO), ("ExitProcess", EXIT_PROCESS_DEBUG_INFO),
                ("_pad", ctypes.c_byte * 160)]


class DEBUG_EVENT(ctypes.Structure):
    _fields_ = [("dwDebugEventCode", wintypes.DWORD), ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD), ("u", _U)]


class ADDRESS64(ctypes.Structure):
    _fields_ = [("Offset", ctypes.c_uint64), ("Segment", wintypes.WORD), ("Mode", ctypes.c_int)]


class KDHELP64(ctypes.Structure):
    _fields_ = [("Thread", ctypes.c_uint64), ("ThCallbackStack", wintypes.DWORD), ("ThCallbackBStore", wintypes.DWORD),
                ("NextCallback", wintypes.DWORD), ("FramePointer", wintypes.DWORD),
                ("KiCallUserMode", ctypes.c_uint64), ("KeUserCallbackDispatcher", ctypes.c_uint64),
                ("SystemRangeStart", ctypes.c_uint64), ("KiUserExceptionDispatcher", ctypes.c_uint64),
                ("StackBase", ctypes.c_uint64), ("StackLimit", ctypes.c_uint64), ("BuildVersion", wintypes.DWORD),
                ("RetpolineStubFunctionTableSize", wintypes.DWORD), ("RetpolineStubFunctionTable", ctypes.c_uint64),
                ("RetpolineStubOffset", wintypes.DWORD), ("RetpolineStubSize", wintypes.DWORD),
                ("Reserved0", ctypes.c_uint64 * 2)]


class STACKFRAME64(ctypes.Structure):
    _fields_ = [("AddrPC", ADDRESS64), ("AddrReturn", ADDRESS64), ("AddrFrame", ADDRESS64), ("AddrStack", ADDRESS64),
                ("AddrBStore", ADDRESS64), ("FuncTableEntry", ctypes.c_void_p), ("Params", ctypes.c_uint64 * 4),
                ("Far", wintypes.BOOL), ("Virtual", wintypes.BOOL), ("Reserved", ctypes.c_uint64 * 3),
                ("KdHelp", KDHELP64)]


class SYMBOL_INFO(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wintypes.ULONG), ("TypeIndex", wintypes.ULONG), ("Reserved", ctypes.c_uint64 * 2),
                ("Index", wintypes.ULONG), ("Size", wintypes.ULONG), ("ModBase", ctypes.c_uint64),
                ("Flags", wintypes.ULONG), ("Value", ctypes.c_uint64), ("Address", ctypes.c_uint64),
                ("Register", wintypes.ULONG), ("Scope", wintypes.ULONG), ("Tag", wintypes.ULONG),
                ("NameLen", wintypes.ULONG), ("MaxNameLen", wintypes.ULONG), ("Name", ctypes.c_char * 1024)]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE), ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD)]


k32.WaitForDebugEvent.argtypes = [ctypes.POINTER(DEBUG_EVENT), wintypes.DWORD]
k32.ContinueDebugEvent.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD]
k32.OpenThread.restype = wintypes.HANDLE
k32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.GetThreadContext.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
dbghelp.SymInitializeW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.BOOL]
dbghelp.SymRefreshModuleList.argtypes = [wintypes.HANDLE]
dbghelp.SymCleanup.argtypes = [wintypes.HANDLE]
dbghelp.SymSetOptions.argtypes = [wintypes.DWORD]
dbghelp.SymFromAddr.argtypes = [wintypes.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                                ctypes.POINTER(SYMBOL_INFO)]
dbghelp.SymGetModuleBase64.restype = ctypes.c_uint64
dbghelp.SymGetModuleBase64.argtypes = [wintypes.HANDLE, ctypes.c_uint64]
dbghelp.StackWalk64.argtypes = [wintypes.DWORD, wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(STACKFRAME64),
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]

_FTA = ctypes.cast(dbghelp.SymFunctionTableAccess64, ctypes.c_void_p)
_GMB = ctypes.cast(dbghelp.SymGetModuleBase64, ctypes.c_void_p)


def _module_name(hproc: int, base: int) -> str:
    buf = ctypes.create_unicode_buffer(520)
    if base and psapi.GetModuleFileNameExW(hproc, ctypes.c_void_p(base), buf, 520):
        return buf.value.rsplit("\\", 1)[-1]
    return "?"


def describe(hproc: int, addr: int) -> str:
    base = dbghelp.SymGetModuleBase64(hproc, addr)
    module = _module_name(hproc, base)
    sym = SYMBOL_INFO()
    sym.SizeOfStruct = 88  # sizeof(SYMBOL_INFO) with Name[1]
    sym.MaxNameLen = 1000
    disp = ctypes.c_uint64(0)
    if dbghelp.SymFromAddr(hproc, addr, ctypes.byref(disp), ctypes.byref(sym)):
        return f"{module}!{sym.Name.decode('ascii', 'replace')}+0x{disp.value:x}"
    return f"{module}+0x{addr - base:x}" if base else f"0x{addr:x}"


def walk(hproc: int, tid: int, limit: int = 48) -> list[str]:
    hthread = k32.OpenThread(THREAD_ALL_ACCESS, False, tid)
    if not hthread:
        return [f"(cannot open thread {tid})"]
    try:
        raw = (ctypes.c_byte * (1232 + 16))()
        addr = (ctypes.addressof(raw) + 15) & ~15
        ctypes.c_uint32.from_address(addr + 48).value = CONTEXT_FULL
        if not k32.GetThreadContext(hthread, ctypes.c_void_p(addr)):
            return [f"(GetThreadContext failed: {ctypes.get_last_error()})"]
        rsp = ctypes.c_uint64.from_address(addr + 152).value
        rbp = ctypes.c_uint64.from_address(addr + 160).value
        rip = ctypes.c_uint64.from_address(addr + 248).value
        frame = STACKFRAME64()
        for field, value in (("AddrPC", rip), ("AddrFrame", rbp), ("AddrStack", rsp)):
            a = getattr(frame, field)
            a.Offset, a.Mode = value, 3
        out = []
        for _ in range(limit):
            if not dbghelp.StackWalk64(IMAGE_FILE_MACHINE_AMD64, hproc, hthread, ctypes.byref(frame),
                                       ctypes.c_void_p(addr), None, _FTA, _GMB, None):
                break
            if not frame.AddrPC.Offset:
                break
            out.append(describe(hproc, frame.AddrPC.Offset))
        return out
    finally:
        k32.CloseHandle(hthread)


def main(argv: list[str]) -> int:
    all_first = False
    if argv and argv[0] == "--all-first-chance":
        all_first, argv = True, argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print(__doc__)
        return 2
    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    pi = PROCESS_INFORMATION()
    cmd = subprocess.list2cmdline(argv)
    if not k32.CreateProcessW(None, ctypes.create_unicode_buffer(cmd), None, None, True, DEBUG_PROCESS, None, None,
                              ctypes.byref(si), ctypes.byref(pi)):
        print(f"CreateProcess failed: {ctypes.get_last_error()}", file=sys.stderr)
        return 2
    root_pid = pi.dwProcessId
    processes: dict[int, int] = {}
    reported_first = set()
    exit_code = 0
    dbghelp.SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS)
    ev = DEBUG_EVENT()
    while True:
        if not k32.WaitForDebugEvent(ctypes.byref(ev), INFINITE):
            break
        status = DBG_CONTINUE
        code = ev.dwDebugEventCode
        if code == CREATE_PROCESS_DEBUG_EVENT:
            info = ev.u.CreateProcessInfo
            processes[ev.dwProcessId] = info.hProcess
            if info.hFile:
                k32.CloseHandle(info.hFile)
            dbghelp.SymInitializeW(info.hProcess, None, False)
        elif code == LOAD_DLL_DEBUG_EVENT:
            if ev.u.LoadDll.hFile:
                k32.CloseHandle(ev.u.LoadDll.hFile)
        elif code == EXCEPTION_DEBUG_EVENT:
            rec = ev.u.Exception.ExceptionRecord
            first = bool(ev.u.Exception.dwFirstChance)
            if rec.ExceptionCode == 0x80000003 or rec.ExceptionCode == 0x4000001F:  # initial breakpoint(s)
                status = DBG_CONTINUE
            else:
                status = DBG_EXCEPTION_NOT_HANDLED
                report = rec.ExceptionCode == ACCESS_VIOLATION and (
                    not first or all_first or ev.dwProcessId not in reported_first)
                if report:
                    if first:
                        reported_first.add(ev.dwProcessId)
                    hproc = processes.get(ev.dwProcessId)
                    dbghelp.SymRefreshModuleList(hproc)
                    kind = ("read", "write", "?", "?", "?", "?", "?", "?", "execute")
                    op = kind[rec.ExceptionInformation[0]] if rec.NumberParameters >= 2 else "?"
                    target = rec.ExceptionInformation[1] if rec.NumberParameters >= 2 else 0
                    print(f"\n=== {'first' if first else 'SECOND'}-chance access violation in pid {ev.dwProcessId} "
                          f"thread {ev.dwThreadId} (0x{ev.dwThreadId:x}): {op} of 0x{target:x} at "
                          f"{describe(hproc, rec.ExceptionAddress or 0)}", flush=True)
                    for i, line in enumerate(walk(hproc, ev.dwThreadId)):
                        print(f"  #{i:02d} {line}", flush=True)
        elif code == EXIT_PROCESS_DEBUG_EVENT:
            if ev.dwProcessId == root_pid:
                exit_code = ev.u.ExitProcess.dwExitCode
            hproc = processes.pop(ev.dwProcessId, None)
            if hproc:
                dbghelp.SymCleanup(hproc)
            if not processes:
                k32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE)
                break
        k32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, status)
    print(f"=== program exited with 0x{exit_code:x}", flush=True)
    return exit_code if exit_code < 256 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
