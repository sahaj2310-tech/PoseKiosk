"""The engine process with its default devices (both networks on the NPU) on replay frames, as the app would see it.

Runs ``python -m posekiosk.engine --replay two_people.npy`` for about ten seconds with its own pipe and data folder: exit
code 0 after ``shutdown``, two people in the frames, status and hello name the NPU for both stages with crops on the
GPU and the fused GPU graphs as standby, and the log shows that no fused / NV12 graph was compiled for the NPU (the
crash loop of R_npu_study section 6). Needs the NPU, the GPU, the models and the local replay frames (never copied into
the repository: ``POSEKIOSK_REPLAY_DIR`` or ``research/tmp/replay``).
"""
from __future__ import annotations

import os
import pathlib
import secrets
import subprocess
import sys
import time
from multiprocessing.connection import Client

import pytest

from posekiosk.core import protocol

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPLAY = pathlib.Path(os.environ.get("POSEKIOSK_REPLAY_DIR") or ROOT / "research" / "tmp" / "replay")


def _have_npu() -> bool:
    try:
        import openvino as ov

        return {"NPU", "GPU"} <= set(ov.Core().available_devices)
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(
    not (REPLAY / "two_people.npy").exists() or not (ROOT / "models" / "ov" / "blazepose_detector.xml").exists()
    or not _have_npu(), reason="needs the replay frames, the models, the NPU and the GPU")


def test_engine_on_replay_runs_both_networks_on_the_npu(tmp_path):
    address = rf"\\.\pipe\posekiosk-npu-e2e-{os.getpid()}-{secrets.token_hex(4)}"
    key = secrets.token_hex(8)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("POSEKIOSK_CFG__")}
    proc = subprocess.Popen([sys.executable, "-m", "posekiosk.engine", "--replay", str(REPLAY / "two_people.npy"),
                             "--address", address, "--authkey", key, "--data-dir", str(tmp_path)],
                            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    conn = None
    try:
        t0 = time.monotonic()
        while conn is None and time.monotonic() - t0 < 90 and proc.poll() is None:
            try:
                conn = Client(address, family="AF_PIPE", authkey=key.encode())
            except OSError:
                time.sleep(0.25)
        assert conn is not None, f"no engine (exit {proc.poll()})"
        hello, statuses, people = None, [], []
        end = time.monotonic() + 12.0
        while time.monotonic() < end and proc.poll() is None:
            if not conn.poll(0.05):
                continue
            kind, fields, _ = protocol.decode(conn.recv_bytes())
            if kind == "hello":
                hello = fields
            elif kind == "status":
                statuses.append(fields)
            elif kind == "frame":
                people.append(len(fields["people"]))
        conn.send_bytes(protocol.command("shutdown", {}, 1))
        t1 = time.monotonic()
        while proc.poll() is None and time.monotonic() - t1 < 30:  # keep reading: a full pipe would block the engine
            try:
                if conn.poll(0.05):
                    conn.recv_bytes()
            except (EOFError, OSError):
                break
        assert proc.wait(timeout=30) == 0
    finally:
        if conn is not None:
            conn.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    assert hello is not None and statuses and len(people) > 150
    assert people[-1] == 2 and sum(p == 2 for p in people) > 0.9 * len(people)
    status = statuses[-1]
    devices = status["devices"]
    assert devices["detector"] == "NPU" and devices["pose"] == "NPU", devices
    assert devices["crop"] == "GPU" and devices["standby"] == "GPU (fused)" and devices["degraded"] == []
    assert status["npu"]["state"] == "active" and status["npu"]["inferences"] > 300 and status["npu"]["timeouts"] == 0
    assert status["fps_pipeline"] > 25 and "landmarks" in status["ms"]
    assert hello["pose"]["devices"]["pose"] == "NPU" and hello["pose"]["npu"]["losses_24h"] == 0
    logs = sorted((tmp_path / "log").glob("engine*.log"))
    log_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
    assert "fused landmarks 1920x1080 on GPU" in log_text and "fused detector 1920x1080 on GPU" in log_text
    assert "on NPU: self-test" not in log_text and "DEVICE_LOST" not in log_text
    assert "parity self-test ok" in log_text
    assert not list((tmp_path / "log").glob("*.crash.log"))


def test_ctrl_break_ends_the_npu_engine_in_order(tmp_path):
    """A console event ends the engine through its ``finally``: exit 0 and no NPU mark left behind, so the next start
    books no NPU loss (before: exit 0xC000013A, the mark stayed and counted as a loss)."""
    import json
    import signal

    address = rf"\\.\pipe\posekiosk-npu-break-{os.getpid()}-{secrets.token_hex(4)}"
    key = secrets.token_hex(8)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("POSEKIOSK_CFG__")}
    proc = subprocess.Popen([sys.executable, "-m", "posekiosk.engine", "--replay", str(REPLAY / "two_people.npy"),
                             "--address", address, "--authkey", key, "--data-dir", str(tmp_path)],
                            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    state = tmp_path / "run" / "npu_state.json"
    conn = None
    try:
        t0 = time.monotonic()
        while conn is None and time.monotonic() - t0 < 90 and proc.poll() is None:
            try:
                conn = Client(address, family="AF_PIPE", authkey=key.encode())
            except OSError:
                time.sleep(0.25)
        assert conn is not None, f"no engine (exit {proc.poll()})"
        active = False
        end = time.monotonic() + 30.0
        while time.monotonic() < end and proc.poll() is None and not active:
            if conn.poll(0.05):
                kind, fields, _ = protocol.decode(conn.recv_bytes())
                active = kind == "status" and fields["npu"]["state"] == "active" and fields["npu"]["inferences"] > 30
        assert active and json.loads(state.read_text(encoding="utf-8"))["running"]["pid"] > 0
        os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
        t1 = time.monotonic()
        while proc.poll() is None and time.monotonic() - t1 < 30:  # keep reading: a full pipe would block the engine
            try:
                if conn.poll(0.05):
                    conn.recv_bytes()
            except (EOFError, OSError):
                break
        assert proc.wait(timeout=30) == 0
    finally:
        if conn is not None:
            conn.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    book = json.loads(state.read_text(encoding="utf-8"))
    assert book["running"] is None and book["losses"] == []
