"""Set this process to BelowNormal priority (checked) and 2 BLAS threads. Import first."""
import ctypes
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
if sys.platform == "win32":
    k = ctypes.WinDLL("kernel32", use_last_error=True)  # own instance: does not retype ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    k.SetPriorityClass.restype = ctypes.c_int
    k.GetPriorityClass.argtypes = (ctypes.c_void_p,)
    k.GetPriorityClass.restype = ctypes.c_uint32
    h = k.GetCurrentProcess()
    ok = k.SetPriorityClass(h, 0x4000)
    pc = k.GetPriorityClass(h)
    if not ok or pc != 0x4000:
        raise SystemExit(f"could not set BelowNormal priority (ok={ok}, class={pc:#x})")
