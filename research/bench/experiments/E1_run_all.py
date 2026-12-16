"""Run patent experiment E1 end to end, one script after the other (never in parallel: the PC is shared).

    .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_run_all.py [--quick]

1. E1_viewplan.py  - parts 1-2 (compiler view plans over the camera grid, plane-of-motion rules, ablations), ~3 min;
2. E1_grading.py   - part 3 (grading accuracy by heading rule, sensitivity, runner path, other cameras), ~25 min;
3. E1_report.py    - markdown tables for the README (full run only).

``--quick`` runs the reduced grids (< 2 min each) into research/results/experiments/E1/{viewplan,grading}/quick/.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
HERE = Path(__file__).resolve().parent


def main() -> int:
    quick = "--quick" in sys.argv[1:]
    steps = ["E1_viewplan.py", "E1_grading.py"] + ([] if quick else ["E1_report.py"])
    for s in steps:
        t0 = time.time()
        cmd = [sys.executable, "-W", "ignore", str(HERE / s)] + (["--quick"] if quick and s != "E1_report.py" else [])
        print(f"== {' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd)
        print(f"== {s}: exit {rc} after {time.time() - t0:.0f} s", flush=True)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
