"""Unattended timeline of a long stability soak (the 8-hour soak of 2026-11-16; not collected by pytest).

    python research/bench/stability/orchestrate.py --data-dir var/stability3
        --out research/results/stability/2026-11-16-8h [--replay-min 440] [--camera-min 45]
        [--kill-app-min 25] [--kill-engine-min 50]

1. a fresh data folder (config.json: the test PIN of the earlier runs, master volume 0);
2. the supervisor as ``launch.py`` starts it: engine on replay frames (``two_people.npy``), app = ``stability_app.py``
   (visitor cycles on the 1337x3840 tower layout); ``monitor.py`` (one CSV row every 30 s, flushed);
3. faults, each written to faults.jsonl first: the app interpreter killed at --kill-app-min, the engine interpreter
   at --kill-engine-min (TerminateProcess, as Stop-Process -Force);
4. at --replay-min: an orderly stop (``python -m posekiosk.supervisor --stop``), then the same data folder on the REAL
   camera (engine without --replay) with ``stability_app.py --observe`` (hands off: idle attract in an empty room;
   every mode / people change is logged) for --camera-min;
5. the supervisor killed (no-orphan check), the monitor stopped, ``orchestrator.done`` written.

Every step goes to orchestrator.log in --out. The process ends by itself; it starts nothing it does not stop.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import sys
import time
from ctypes import wintypes

ROOT = pathlib.Path(__file__).resolve().parents[3]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
HERE = pathlib.Path(__file__).resolve().parent
PIN_CONFIG = {"app": {"admin_pin_hash": "pbkdf2_sha256$1000$Gzitmjz9k6ezakRY8+fXzw==$/tyhtfOgEud+swWoIKv5Fst3M7xVEvlYPHO5mqU0KYM=",
                      "admin_pin_must_change": False}, "audio": {"volume": {"master": 0.0}}}

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
k32.OpenProcess.restype = wintypes.HANDLE
k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
k32.CloseHandle.argtypes = (wintypes.HANDLE,)


def alive(pid: int) -> bool:
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = wintypes.DWORD()
        return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def terminate(pid: int) -> bool:
    h = k32.OpenProcess(0x0001 | 0x1000, False, pid)  # PROCESS_TERMINATE
    if not h:
        return False
    try:
        return bool(k32.TerminateProcess(h, 1))
    finally:
        k32.CloseHandle(h)


class Run:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.data = a.data_dir.resolve()
        self.out = a.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.monitor: subprocess.Popen | None = None

    def log(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} +{(time.monotonic() - self.t0) / 60:7.2f} min  {text}"
        with open(self.out / "orchestrator.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def status(self) -> dict:
        try:
            return json.loads((self.data / "run" / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def stack_pids(self, st: dict) -> list[int]:
        pids = [st.get("pid")] if isinstance(st.get("pid"), int) else []
        for role in ("engine", "app"):
            c = (st.get("children") or {}).get(role) or {}
            pids += [p for p in (c.get("processes") or []) if isinstance(p, int)]
        return [p for p in pids if alive(p)]

    def fault(self, record: dict) -> None:
        record = {"t_unix": round(time.time(), 3), "t": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with open(self.out / "faults.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.log(f"fault: {json.dumps(record)}")

    def sleep_until(self, minutes: float) -> None:
        while True:
            left = self.t0 + minutes * 60 - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 30.0))

    def launch(self, camera: bool) -> None:
        app = [str(HERE / "stability_app.py"), "--out", str(self.out)] + (["--observe"] if camera else [])
        cmd = [str(PY), str(HERE / "launch.py"), "--data-dir", str(self.data), "--app-child", json.dumps(app),
               "--no-maintenance-screen"]
        if not camera:
            cmd += ["--engine-replay", str(ROOT / "research" / "tmp" / "replay" / "two_people.npy")]
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        name = "launch_camera.json" if camera else "launch.json"
        (self.out / name).write_text(r.stdout, encoding="utf-8")
        self.log(f"launched ({'real camera, observe' if camera else 'replay two_people.npy'}): rc={r.returncode} "
                 f"{r.stdout.strip()[:300]} {r.stderr.strip()[:300]}")

    def kill_child(self, role: str, minute: float) -> None:
        self.sleep_until(minute)
        for _ in range(60):
            st = self.status()
            child = (st.get("children") or {}).get(role) or {}
            hb = child.get("heartbeat") or {}
            pids = [p for p in (hb.get("pids") or []) if isinstance(p, int) and alive(p)]
            if child.get("state") == "running" and hb.get("beating") and pids:
                target = pids[0]
                before = self.stack_pids(st)
                extra = {}
                if role == "engine":
                    try:
                        extra["npu_inflight_file_bytes"] = (self.data / "run" / "npu_inflight.bin").read_bytes().hex()
                    except OSError:
                        extra["npu_inflight_file_bytes"] = None
                self.fault({"what": f"kill {role}", "pid": target, "how": "TerminateProcess (as Stop-Process -Force) "
                            f"on the {role} interpreter (the heartbeat pid)", "stack_pids_before": before,
                            "child_uptime_s": child.get("uptime_s"), **extra})
                ok = terminate(target)
                self.log(f"kill {role} pid {target}: {ok}")
                return
            time.sleep(10)
        self.log(f"kill {role}: no running, beating {role} found in 10 min; skipped")

    def orderly_stop(self) -> None:
        st = self.status()
        before = self.stack_pids(st)
        self.fault({"what": "segment switch: orderly supervisor stop (python -m posekiosk.supervisor --stop)",
                    "stack_pids_before": before})
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONHOME", "PYTHONPATH")}
        env.update(POSEKIOSK_DATA_DIR=str(self.data), POSEKIOSK_DATA_ROOT=str(self.data), PYTHONNOUSERSITE="1",
                   PYTHONUTF8="1")
        t = time.monotonic()
        r = subprocess.run([str(PY), "-m", "posekiosk.supervisor", "--stop", "--data-dir", str(self.data), "--timeout",
                            "90"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=150)
        dt = time.monotonic() - t
        left = [p for p in before if alive(p)]
        self.log(f"orderly stop: rc={r.returncode} in {dt:.2f} s; still alive {left}; out={r.stdout.strip()[:400]} "
                 f"err={r.stderr.strip()[:400]}")
        try:
            (self.out / "logs").mkdir(exist_ok=True)
            (self.out / "logs" / "status_at_switch.json").write_text(
                (self.data / "run" / "status.json").read_text(encoding="utf-8"), encoding="utf-8")
        except OSError:
            pass
        for p in left:  # nothing must be left over before the camera segment
            terminate(p)
            self.log(f"orderly stop left pid {p}: terminated")

    def kill_supervisor(self) -> None:
        st = self.status()
        before = self.stack_pids(st)
        sup = st.get("pid")
        self.fault({"what": "kill supervisor (end of run, no-orphan test)", "pid": sup,
                    "how": "TerminateProcess on the supervisor interpreter; its job objects must take the engine and "
                           "the app with them", "stack_pids_before": before})
        terminate(int(sup))
        t = time.monotonic()
        left = before
        while time.monotonic() - t < 10:
            left = [p for p in before if alive(p)]
            if not left:
                break
            time.sleep(0.01)
        self.log(f"kill supervisor {sup}: gone after {time.monotonic() - t:.2f} s; left {left}")
        for p in left:
            terminate(p)
            self.log(f"orphan {p} terminated")
        try:
            (self.out / "logs").mkdir(exist_ok=True)
            (self.out / "logs" / "status_at_end.json").write_text(
                (self.data / "run" / "status.json").read_text(encoding="utf-8"), encoding="utf-8")
        except OSError:
            pass

    def main(self) -> int:
        a = self.a
        self.data.mkdir(parents=True, exist_ok=True)
        cfg = self.data / "config.json"
        if not cfg.exists():
            cfg.write_text(json.dumps(PIN_CONFIG), encoding="utf-8")
        self.log(f"start: data {self.data}, out {self.out}, replay {a.replay_min} min, camera {a.camera_min} min, "
                 f"kill app at {a.kill_app_min}, engine at {a.kill_engine_min}; orchestrator pid {os.getpid()}")
        self.launch(camera=False)
        flags = 0x00000200 | 0x08000000  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        self.monitor = subprocess.Popen(
            [str(PY), str(HERE / "monitor.py"), "--data-dir", str(self.data), "--out", str(self.out), "--hours",
             str(round((a.replay_min + a.camera_min) / 60 + 0.5, 2))], cwd=str(ROOT), creationflags=flags,
            stdin=subprocess.DEVNULL, stdout=open(self.out / "monitor.stdout.txt", "ab"),
            stderr=open(self.out / "monitor.stderr.txt", "ab"))
        self.log(f"monitor pid {self.monitor.pid}")
        try:
            self.kill_child("app", a.kill_app_min)
            self.kill_child("engine", a.kill_engine_min)
            self.sleep_until(a.replay_min)
            self.orderly_stop()
            time.sleep(5)
            self.fault({"what": "switch to the real camera (empty room, hands-off attract)"})
            self.launch(camera=True)
            self.sleep_until(a.replay_min + a.camera_min)
            self.kill_supervisor()
        except Exception as exc:  # noqa: BLE001
            self.log(f"orchestrator error: {type(exc).__name__}: {exc}")
            st = self.status()
            for p in self.stack_pids(st):
                terminate(p)
        finally:
            (self.out / "monitor.stop").write_text("stop\n", encoding="utf-8")
            try:
                self.monitor.wait(timeout=90)
            except subprocess.TimeoutExpired:
                self.monitor.kill()
            self.log(f"monitor exited {self.monitor.returncode}")
            (self.out / "orchestrator.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"), encoding="utf-8")
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--replay-min", type=float, default=440.0)
    ap.add_argument("--camera-min", type=float, default=45.0)
    ap.add_argument("--kill-app-min", type=float, default=25.0)
    ap.add_argument("--kill-engine-min", type=float, default=50.0)
    return Run(ap.parse_args(argv)).main()


if __name__ == "__main__":
    sys.exit(main())
