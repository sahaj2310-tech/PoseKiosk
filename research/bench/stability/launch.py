"""Start the kiosk supervisor the way scripts/run_kiosk.ps1 does, for a stability run (not collected by pytest).

    python research/bench/stability/launch.py --data-dir var/stability --engine-replay research/tmp/replay/two_people.npy
        [--app-child=-m|posekiosk.app|--preview] [--no-maintenance-screen] [--tuning NAME=VALUE ...]

    (without --engine-replay the engine opens the real camera - the live-camera check of 2026-11-16)

* interpreter: ``.venv\\Scripts\\pythonw.exe -X faulthandler -m posekiosk.supervisor --data-dir <dir>`` like run_kiosk.ps1
  (the supervisor then starts its children with the console twin, python.exe, as on the kiosk);
* environment: POSEKIOSK_DATA_DIR / POSEKIOSK_DATA_ROOT = the data folder, PYTHONNOUSERSITE=1, PYTHONUTF8=1, no PYTHONHOME /
  PYTHONPATH (run_kiosk.ps1);
* the engine child gets ``--replay`` (no camera); the app child can be replaced (the stability driver);
* the supervisor is detached from this console (its own process group, no window), so the caller may exit.

Prints one JSON line: the supervisor launcher's pid and the command line.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path, required=True)
    ap.add_argument("--engine-replay", type=pathlib.Path, default=None,
                    help="NV12 .npy frames for the engine; omitted: the engine opens the real camera (camera.* settings)")
    ap.add_argument("--app-child", default=None, help="JSON list: the app child's arguments after the interpreter")
    ap.add_argument("--no-maintenance-screen", action="store_true")
    ap.add_argument("--tuning", action="append", default=[])
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--console", action="store_true", help="python.exe instead of pythonw.exe (debugging)")
    a = ap.parse_args(argv)

    venv = ROOT / ".venv" / "Scripts"
    interpreter = venv / ("python.exe" if a.console else "pythonw.exe")
    data_dir = a.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    engine = ["-m", "posekiosk.engine"]
    if a.engine_replay is not None:
        engine += ["--replay", str(a.engine_replay.resolve())]
    args = [str(interpreter), "-X", "faulthandler", "-m", "posekiosk.supervisor", "--data-dir", str(data_dir),
            "--child", "engine=" + json.dumps(engine)]
    if a.app_child:
        # JSON, or "|"-separated (Windows PowerShell 5.1 strips the quotes of JSON passed to a native program)
        text = a.app_child.strip()
        app = json.loads(text) if text.startswith("[") else [x for x in text.split("|") if x]
        if not isinstance(app, list) or not all(isinstance(x, str) for x in app):
            ap.error("--app-child must be a JSON list of strings")
        args += ["--child", "app=" + json.dumps(app)]
    if a.no_maintenance_screen:
        args.append("--no-maintenance-screen")
    for item in a.tuning:
        args += ["--tuning", item]
    for item in a.overrides:
        args += ["--set", item]
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONHOME", "PYTHONPATH")}
    env.update(POSEKIOSK_DATA_DIR=str(data_dir), POSEKIOSK_DATA_ROOT=str(data_dir), PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    flags = 0x00000200 | 0x08000000  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    if not a.console:
        flags |= 0x00000008  # DETACHED_PROCESS
    proc = subprocess.Popen(args, cwd=str(ROOT), env=env, creationflags=flags, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    print(json.dumps({"pid": proc.pid, "argv": args}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
