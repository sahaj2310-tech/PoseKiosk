"""Seconds since the last keyboard / mouse input of this session, every few seconds, to a CSV (not pytest).

    python research/bench/stability/input_idle.py --out <res>/input_idle.csv [--interval 2] [--until-file <res>/orchestrator.done]

A presence hint for the empty-room camera check that needs no image: input to the kiosk PC means a person at it, in
the room. (Synthetic input from automation would count too.) Stops when --until-file exists or after --max-min.
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import time
from ctypes import wintypes


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def idle_s() -> float:
    info = LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return -1.0
    now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
    return ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--until-file", type=pathlib.Path, default=None)
    ap.add_argument("--max-min", type=float, default=60.0)
    a = ap.parse_args()
    t0 = time.monotonic()
    new = not a.out.exists()
    with open(a.out, "a", encoding="utf-8") as f:
        if new:
            f.write("t_local,t_unix,input_idle_s\n")
        while time.monotonic() - t0 < a.max_min * 60:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{time.time():.1f},{idle_s():.1f}\n")
            f.flush()
            if a.until_file is not None and a.until_file.exists():
                break
            time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
