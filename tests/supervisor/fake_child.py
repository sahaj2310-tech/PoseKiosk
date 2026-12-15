"""Stand-in for the engine or the application in the supervisor tests; runs through the real interpreter.

    python fake_child.py --role engine --mode run [options]

Modes:
  run      beat until the supervisor asks for a stop, then exit with --stop-code
  exit     beat for --after seconds, then exit with --code
  crash    beat for --after seconds, then die from an unhandled exception (exit code 1, traceback on stderr)
  hang     beat for --after seconds, then stop beating and sleep (stop requests are ignored, as a hung loop would)
  ignore   beat, but ignore stop requests, Ctrl+C and Ctrl+Break: only a kill ends it
  nobeat   never beat; exit with --stop-code once a stop is requested
  restart  beat for --after seconds, then exit with 10 (restart me)

Options:
  --behaviour-file F  JSON {"mode": ..., "after": ..., "code": ..., "state": ...} read at start; it overrides the
                      options, so a test can change what the next start of the same command does
  --pid-file F        append "<pid> <creation time>" of this interpreter (not of the venv launcher), one line per
                      start; pid and creation time together identify a process even after its pid is reused
  --state-file F      the heartbeat state is re-read from F while running (lets a test end a "session")
  --events F          append "<epoch> <role> <event> <pid>" lines: start, stop_seen, exit
  --env-file F        append one JSON line with the POSEKIOSK_* and PYTHON* environment variables this start received
                      (plus "sys.executable")
  --grandchild F      start a sleeping grandchild; F gets its "<pid> <creation time>", F.launcher the same for the
                      venv launcher in front of it
  --print N           print N numbered lines to stdout and N to stderr at start
  --lifetime S        hard limit: the process (and its grandchild) ends after S seconds whatever happens
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posekiosk.supervisor import heartbeat  # noqa: E402 - needs the project root on the path first
from posekiosk.supervisor.supervisor import process_created  # noqa: E402

_GRANDCHILD = (
    "import os, sys, time\n"
    "sys.path.insert(0, sys.argv[3])\n"
    "from posekiosk.supervisor.supervisor import process_created\n"
    "open(sys.argv[1], 'w').write(f'{os.getpid()} {process_created(os.getpid())}')\n"
    "time.sleep(float(sys.argv[2]))\n"
)


def _event(path: str | None, role: str, name: str) -> None:
    if not path:
        return
    line = f"{time.time():.6f} {role} {name} {os.getpid()}\n"
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="child")
    parser.add_argument("--mode", default="run",
                        choices=("run", "exit", "crash", "hang", "ignore", "nobeat", "restart"))
    parser.add_argument("--after", type=float, default=0.0)
    parser.add_argument("--code", type=int, default=3)
    parser.add_argument("--stop-code", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--state", default="idle")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--behaviour-file")
    parser.add_argument("--pid-file")
    parser.add_argument("--state-file")
    parser.add_argument("--events")
    parser.add_argument("--env-file")
    parser.add_argument("--grandchild")
    parser.add_argument("--print", dest="lines", type=int, default=0)
    parser.add_argument("--lifetime", type=float, default=30.0)
    args = parser.parse_args()

    # Whatever happens, this process ends after its lifetime: a failed test can never leave it behind.
    killer = threading.Timer(args.lifetime, os._exit, (99,))
    killer.daemon = True
    killer.start()

    if args.behaviour_file:
        try:
            behaviour = json.loads(Path(args.behaviour_file).read_text(encoding="utf-8"))
            for key, value in behaviour.items():
                setattr(args, key, value)
        except (OSError, ValueError):
            pass
    if args.pid_file:
        with open(args.pid_file, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {process_created(os.getpid())}\n")
    if args.env_file:
        seen = {k: v for k, v in os.environ.items() if k.startswith(("POSEKIOSK_", "PYTHON"))}
        seen["sys.executable"] = sys.executable
        with open(args.env_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(seen) + "\n")
    if args.grandchild:
        grandchild = subprocess.Popen(
            [sys.executable, "-c", _GRANDCHILD, args.grandchild, str(args.lifetime), str(ROOT)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        Path(args.grandchild + ".launcher").write_text(
            f"{grandchild.pid} {process_created(grandchild.pid)}", encoding="utf-8"
        )
    for index in range(args.lines):
        print(f"{args.role} stdout line {index}")
        print(f"{args.role} stderr line {index}", file=sys.stderr)
    _event(args.events, args.role, "start")

    if args.mode == "ignore":
        for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
            number = getattr(signal, name, None)
            if number is not None:
                try:
                    signal.signal(number, signal.SIG_IGN)
                except (OSError, ValueError):
                    pass

    payload = {"fps": args.fps, "state": args.state}
    started = time.monotonic()
    while True:
        elapsed = time.monotonic() - started
        if args.state_file:
            try:
                payload["state"] = Path(args.state_file).read_text(encoding="utf-8").strip() or args.state
            except OSError:
                pass
        if args.mode == "nobeat":
            if heartbeat.stop_requested():
                _event(args.events, args.role, "stop_seen")
                return args.stop_code
        else:
            stop = heartbeat.beat(args.role, payload)
            if stop and args.mode not in ("ignore", "hang"):
                _event(args.events, args.role, "stop_seen")
                _event(args.events, args.role, "exit")
                return args.stop_code
        if elapsed >= args.after:
            if args.mode == "exit":
                _event(args.events, args.role, "exit")
                return args.code
            if args.mode == "restart":
                _event(args.events, args.role, "exit")
                return 10
            if args.mode == "crash":
                _event(args.events, args.role, "exit")
                raise RuntimeError(f"{args.role}: simulated crash")
            if args.mode == "hang":
                _event(args.events, args.role, "hang")
                time.sleep(args.lifetime + 5)
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
