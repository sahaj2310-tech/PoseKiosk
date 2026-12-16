"""Step 5: end to end through the product engine on replay, with the device settings set through the environment.

The engine reads ``perception.devices.detector`` and ``perception.devices.pose`` (there is no "landmark" key); the
environment form is ``POSEKIOSK_CFG__PERCEPTION__DEVICES__DETECTOR`` / ``POSEKIOSK_CFG__PERCEPTION__DEVICES__POSE`` (names
are case-insensitive; a list may be written as JSON or comma-separated). Each configuration: start
``python -m posekiosk.engine --replay research/tmp/replay/two_people.npy`` with its own pipe and a data directory under
research/tmp/npu, listen as the app would for SECONDS, read status (fps, per-stage ms, devices, memory) and hello
(pose devices, fused graphs, self-tests), send shutdown, stop the process, and collect the warnings of its log.
Output: research/results/npu/07_engine_e2e.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from multiprocessing.connection import Client

import numpy as np

from common import REPLAY, ROOT, TMP, env_info, load_snapshot, pct, save

sys.path.insert(0, str(ROOT))
from posekiosk.core import protocol  # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
KEY = "npu-study"
DET, POSE = "POSEKIOSK_CFG__PERCEPTION__DEVICES__DETECTOR", "POSEKIOSK_CFG__PERCEPTION__DEVICES__POSE"
CONFIGS = {
    "default": {},
    "detector_npu": {DET: '["NPU","GPU","CPU"]'},
    "detector_gpu": {DET: '["GPU","CPU"]'},
    "pose_npu": {POSE: '["NPU","GPU","CPU"]'},
    "both_npu": {DET: '["NPU","GPU","CPU"]', POSE: '["NPU","GPU","CPU"]'},
}


def run(name: str, extra_env: dict) -> dict:
    stamp = time.strftime("%H%M%S")
    data = TMP / f"engine_{name}_{stamp}"
    data.mkdir(parents=True, exist_ok=True)
    address = rf"\\.\pipe\posekiosk-npu-study-{name}-{stamp}"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("POSEKIOSK_CFG__")}
    env.update(extra_env)
    t_start = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "posekiosk.engine", "--replay", str(REPLAY / "two_people.npy"),
                             "--address", address, "--authkey", KEY, "--data-dir", str(data)],
                            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rec: dict = {"config": name, "env": extra_env, "data_dir": str(data.relative_to(ROOT))}
    conn = None
    while time.perf_counter() - t_start < 120 and proc.poll() is None:
        try:
            conn = Client(address, family="AF_PIPE", authkey=KEY.encode())
            break
        except (FileNotFoundError, OSError):
            time.sleep(0.25)
    rec["connect_s"] = round(time.perf_counter() - t_start, 2)
    statuses, hello, kinds, people, frame_lat = [], None, {}, [], []
    first_frame_s = None
    if conn is not None:
        end = time.monotonic() + SECONDS
        while time.monotonic() < end and proc.poll() is None:
            try:
                if not conn.poll(0.05):
                    continue
                kind, fields, _ = protocol.decode(conn.recv_bytes())
            except (EOFError, OSError):
                break
            kinds[kind] = kinds.get(kind, 0) + 1
            if kind == "frame":
                if first_frame_s is None:
                    first_frame_s = round(time.perf_counter() - t_start, 2)
                people.append(len(fields.get("people", [])))
                if fields.get("t_done_ns") and fields.get("t_capture_ns"):
                    frame_lat.append((fields["t_done_ns"] - fields["t_capture_ns"]) / 1e6)
            elif kind == "status":
                statuses.append(fields)
            elif kind == "hello":
                hello = fields
        try:
            conn.send_bytes(protocol.command("shutdown", {}, 1))
        except OSError:
            pass
    try:
        out_text, _ = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        out_text, _ = proc.communicate(timeout=10)
        rec["killed"] = True
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass
    rec["exit_code"] = proc.returncode
    rec["first_frame_s"] = first_frame_s
    rec["messages"] = kinds
    rec["people_per_frame"] = {str(k): int(v) for k, v in zip(*np.unique(people, return_counts=True))} if people else {}
    rec["frame_latency_ms"] = pct(frame_lat)
    steady = statuses[3:] if len(statuses) > 5 else statuses
    if steady:
        rec["fps_pipeline"] = pct([s.get("fps_pipeline") or 0 for s in steady], (50,))
        for stage in ("pose", "runners", "publish", "total"):
            rec[f"ms_{stage}_median_of_status"] = pct([s["ms"].get(stage) or 0 for s in steady if s.get("ms")], (50, 95))
        rec["ms_p95_total"] = pct([s.get("ms_p95_total") or 0 for s in steady], (50,))
        rec["memory_mb_first_last"] = [steady[0].get("memory_mb"), steady[-1].get("memory_mb")]
        rec["devices_status"] = steady[-1].get("devices")
        rec["dropped"] = steady[-1].get("dropped")
    if hello is not None:
        rec["hello_pose"] = hello.get("pose")
    log_dir = data / "log"
    lines = []
    for f in sorted(log_dir.glob("engine*.log")):
        lines += f.read_text(encoding="utf-8", errors="replace").splitlines()
    keys = ("WARNING", "ERROR", "CRITICAL", "self-test", "fused", "Traceback", "DEVICE_LOST", "NPU")
    rec["log_notable"] = [l[:300] for l in lines if any(k in l for k in keys)][:40]
    crash = list(log_dir.glob("*.crash.log"))
    rec["crash_log"] = [c.read_text(encoding="utf-8", errors="replace")[-1500:] for c in crash if c.stat().st_size]
    rec["stdout_tail"] = (out_text or "").splitlines()[-12:]
    return rec


def main() -> None:
    out: dict = {"env": env_info(), "seconds": SECONDS, "load": load_snapshot(), "runs": {}}
    for name, extra in CONFIGS.items():
        if ONLY and name not in ONLY:
            continue
        rec = run(name, extra)
        out["runs"][name] = rec
        print(name, json.dumps({k: rec.get(k) for k in ("exit_code", "first_frame_s", "fps_pipeline",
                                                         "ms_pose_median_of_status", "ms_total_median_of_status",
                                                         "devices_status", "people_per_frame")}), flush=True)
        for l in rec["log_notable"][:12]:
            print("    ", l[:220], flush=True)
    save("07_engine_e2e.json" if not ONLY else f"07_engine_e2e_{'_'.join(ONLY)}.json", out)


if __name__ == "__main__":
    main()
