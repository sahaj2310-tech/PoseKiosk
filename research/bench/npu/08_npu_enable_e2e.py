"""Step 8: the product engine after npu-enable, on replay, with the new NPU default against the old GPU default.

Configurations (set through the environment, as an administrator's config.json would):
  gpu_old      perception.devices.pose = detector = ["GPU", "CPU"]: both stages on the fused GPU graphs - what the
               engine actually ran before npu-enable (its detector setting said NPU, but camera frames always used the
               fused GPU detector; R_npu_study 0.6)
  npu_default  the new defaults: both networks on the NPU, crops on the GPU (f32), fused GPU graphs as standby
  npu_cpucrop  the same with perception.npu_crop_device = CPU
Phases: ``alone`` (this script is the engine's client and reads every status and frame message) and ``with_app``
(``python -m posekiosk.app --preview --engine <pipe>`` is the client, rendering on the same iGPU; the stage times then come
from the app's own perf_sample rows, which it writes every 5 s from the engine's status messages). Every run: a fresh
engine (``python -m posekiosk.engine --replay research/tmp/replay/two_people.npy``, HIGH priority as in the product), WARM
seconds to settle, SECONDS measured: fps, status ``ms`` medians per stage (pose = whole tracker update; landmarks /
detect = the network calls), frame latency (alone), process CPU per frame, the engine's and the app's GPU / NPU busy %
(Windows "GPU Engine" counters, research/bench/npu/util_counters.py), memory, and the system load (other agents use
this PC). Configurations are interleaved and repeated ROUNDS times (order reversed in every other round).
Output: research/results/npu/08_npu_enable_e2e.json (numbers only).
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client

import numpy as np
import psutil

from common import REPLAY, ROOT, TMP, env_info, load_snapshot, pct, save
from util_counters import LUIDS

sys.path.insert(0, str(ROOT))
from posekiosk.core import protocol  # noqa: E402

_ARGS = [a for a in sys.argv[1:] if a != "summary"]  # [SECONDS [ROUNDS [config,config]]] or "summary"
SECONDS = float(_ARGS[0]) if _ARGS else 30.0
ROUNDS = int(_ARGS[1]) if len(_ARGS) > 1 else 2
ONLY = _ARGS[2].split(",") if len(_ARGS) > 2 and _ARGS[2] else None
WARM = 10.0
DET, POSE = "POSEKIOSK_CFG__PERCEPTION__DEVICES__DETECTOR", "POSEKIOSK_CFG__PERCEPTION__DEVICES__POSE"
CONFIGS = {
    "gpu_old": {DET: '["GPU","CPU"]', POSE: '["GPU","CPU"]'},
    "npu_default": {},
    "npu_cpucrop": {"POSEKIOSK_CFG__PERCEPTION__NPU_CROP_DEVICE": "CPU"},
}


def real_pid(launcher: subprocess.Popen) -> int:
    """The venv launcher starts the real interpreter as a child: that child does the work."""
    try:
        kids = psutil.Process(launcher.pid).children(recursive=True)
        return kids[0].pid if kids else launcher.pid
    except Exception:  # noqa: BLE001
        return launcher.pid


def counters(samples: int, pids: dict[str, int], out: dict) -> None:
    """Mean GPU-engine utilisation per adapter / engine type over ``samples`` seconds, for each named pid."""
    cmd = ("$s = Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 1 -MaxSamples %d; "
           "$s | ForEach-Object { $_.CounterSamples | Where-Object { $_.CookedValue -gt 0 } | "
           "ForEach-Object { $_.InstanceName + '=' + $_.CookedValue } ; '---' }" % samples)
    try:
        text = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                              timeout=60 + 2 * samples).stdout
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        return
    n = max(1, text.count("---"))
    agg: dict[str, dict[str, float]] = {name: {} for name in pids}
    total: dict[str, float] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        inst, val = line.rsplit("=", 1)
        try:
            if not 0.0 <= float(val) <= 100.0:  # the counters occasionally report garbage (seen: 6e12 %)
                out["dropped_samples"] = out.get("dropped_samples", 0) + 1
                continue
        except ValueError:
            continue
        luid = inst.split("_luid_")[1].split("_phys")[0][-4:] if "_luid_" in inst else "?"
        key = LUIDS.get(luid, luid) + "/" + inst.split("engtype_")[-1]
        total[key] = total.get(key, 0.0) + float(val)
        for name, pid in pids.items():
            if inst.startswith(f"pid_{pid}_"):
                agg[name][key] = agg[name].get(key, 0.0) + float(val)
    for name, d in agg.items():
        d = {k: round(v / n, 2) for k, v in sorted(d.items())}
        out[name] = {"by_engine": d, "GPU": round(sum(v for k, v in d.items() if k.startswith("GPU/")), 2),
                     "NPU": round(sum(v for k, v in d.items() if k.startswith("NPU/")), 2)}
    out["all_processes"] = {k: round(v / n, 2) for k, v in sorted(total.items())}


def cpu_s(pid: int) -> float:
    try:
        t = psutil.Process(pid).cpu_times()
        return t.user + t.system
    except Exception:  # noqa: BLE001
        return float("nan")


def rss_mb(pid: int) -> float | None:
    try:
        return round(psutil.Process(pid).memory_info().rss / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def connect(address: str, key: str, proc: subprocess.Popen, timeout: float = 120.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout and proc.poll() is None:
        try:
            return Client(address, family="AF_PIPE", authkey=key.encode())
        except OSError:
            time.sleep(0.25)
    return None


def shutdown(address: str, key: str, proc: subprocess.Popen) -> int | None:
    """Send ``shutdown`` and keep reading until the engine has exited (a client that stops reading fills the pipe -
    the hello alone is larger than its buffer - and the engine then waits in its send for ever)."""
    conn = connect(address, key, proc, 15.0)
    if conn is not None:
        try:
            conn.send_bytes(protocol.command("shutdown", {}, 1))
        except OSError:
            pass
    t0 = time.monotonic()
    while proc.poll() is None and time.monotonic() - t0 < 30:
        try:
            if conn is not None and conn.poll(0.05):
                conn.recv_bytes()
            elif conn is None:
                time.sleep(0.05)
        except (EOFError, OSError):
            conn = None
    try:
        code = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = None
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass
    return code


def stop_app(app: subprocess.Popen) -> None:
    try:
        kids = psutil.Process(app.pid).children(recursive=True)
    except Exception:  # noqa: BLE001
        kids = []
    for p in kids:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    app.terminate()
    try:
        app.wait(timeout=15)
    except subprocess.TimeoutExpired:
        app.kill()
    for p in kids:
        try:
            p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass


def summarise_status(statuses: list[dict]) -> dict:
    out: dict = {"n_status": len(statuses)}
    if not statuses:
        return out
    out["fps_pipeline"] = pct([s.get("fps_pipeline") or 0.0 for s in statuses], (50,))
    for stage in ("pose", "landmarks", "detect", "runners", "publish", "total"):
        vals = [s["ms"][stage] for s in statuses if isinstance(s.get("ms"), dict) and s["ms"].get(stage) is not None]
        if vals:
            out[f"ms_{stage}"] = pct(vals, (50, 95))
    out["ms_p95_total"] = pct([s.get("ms_p95_total") or 0.0 for s in statuses], (50,))
    last = statuses[-1]
    out["devices"] = last.get("devices")
    out["npu"] = {k: last.get("npu", {}).get(k) for k in ("state", "inferences", "timeouts", "wait_ms_p50",
                                                         "wait_ms_p99")}
    out["memory_mb"] = [statuses[0].get("memory_mb"), last.get("memory_mb")]
    return out


def perf_rows(db: os.PathLike, t_from: str, t_to: str) -> list[dict]:
    rows = []
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for t, fps, stage_ms, p95, devices, mem in con.execute(
                "SELECT t_utc, fps_pipeline, stage_ms, ms_p95_total, devices, memory_mb FROM perf_sample "
                "WHERE t_utc >= ? AND t_utc <= ? ORDER BY t_utc", (t_from, t_to)):
            rows.append({"t_utc": t, "fps_pipeline": fps, "ms": json.loads(stage_ms or "{}"), "ms_p95_total": p95,
                         "devices": json.loads(devices or "null"), "memory_mb": mem})
        con.close()
    except Exception as exc:  # noqa: BLE001
        rows.append({"error": str(exc)})
    return rows


def utc_now() -> str:
    from posekiosk.data.schema import utc_iso  # the store's own timestamp format

    return utc_iso()


def run(name: str, phase: str, rnd: int) -> dict:
    stamp = time.strftime("%H%M%S")
    data = TMP / f"e2e08_{name}_{phase}_{rnd}_{stamp}"
    data.mkdir(parents=True, exist_ok=True)
    address = rf"\\.\pipe\posekiosk-npu08-{name}-{phase}-{rnd}-{stamp}"
    key = f"npu08-{os.getpid()}-{stamp}"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("POSEKIOSK_CFG__")}
    env.update(CONFIGS[name])
    rec: dict = {"config": name, "phase": phase, "round": rnd, "env": CONFIGS[name], "load_before": load_snapshot()}
    t_start = time.perf_counter()
    eng = subprocess.Popen([sys.executable, "-m", "posekiosk.engine", "--replay", str(REPLAY / "two_people.npy"),
                            "--address", address, "--authkey", key, "--data-dir", str(data / "engine")],
                           cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    app = None
    statuses: list[dict] = []
    lat: list[float] = []
    people: list[int] = []
    try:
        if phase == "alone":
            conn = connect(address, key, eng)
            if conn is None:
                rec["error"] = f"no engine (exit {eng.poll()})"
                return rec
            rec["connect_s"] = round(time.perf_counter() - t_start, 1)
            epid = real_pid(eng)
            t_end_warm = time.monotonic() + WARM
            while time.monotonic() < t_end_warm:
                if conn.poll(0.05):
                    conn.recv_bytes()
            util: dict = {}
            th = threading.Thread(target=counters, args=(int(SECONDS) - 2, {"engine": epid}, util))
            c0, t0 = cpu_s(epid), time.monotonic()
            th.start()
            while time.monotonic() - t0 < SECONDS:
                if not conn.poll(0.05):
                    continue
                kind, fields, _ = protocol.decode(conn.recv_bytes())
                if kind == "status":
                    statuses.append(fields)
                elif kind == "frame":
                    people.append(len(fields.get("people", [])))
                    lat.append((fields["t_done_ns"] - fields["t_capture_ns"]) / 1e6)
            c1, t1 = cpu_s(epid), time.monotonic()
            th.join(timeout=120)
            conn.close()
            frames = len(lat)
        else:
            appdata = data / "app"
            app_env = dict(env, POSEKIOSK_IPC_KEY=key)
            time.sleep(1.0)
            app = subprocess.Popen([sys.executable, "-m", "posekiosk.app", "--preview", "--engine", address, "--mute",
                                    "--data-dir", str(appdata), "--exit-after", str(int(WARM + SECONDS + 120))],
                                   cwd=str(ROOT), env=app_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(WARM + 8.0)  # engine compile + app start + settle
            epid, apid = real_pid(eng), real_pid(app)
            rec["app_running"] = app.poll() is None
            util = {}
            th = threading.Thread(target=counters, args=(int(SECONDS) - 2, {"engine": epid, "app": apid}, util))
            c0, a0, t0 = cpu_s(epid), cpu_s(apid), time.monotonic()
            t_from = utc_now()
            th.start()
            time.sleep(SECONDS)
            c1, a1, t1 = cpu_s(epid), cpu_s(apid), time.monotonic()
            t_to = utc_now()
            th.join(timeout=120)
            rec["app_cpu_pct_of_core"] = round((a1 - a0) / (t1 - t0) * 100.0, 1)
            rec["app_rss_mb"] = rss_mb(apid)
            stop_app(app)
            app = None
            time.sleep(1.5)
            rows = perf_rows(appdata / "posekiosk.sqlite", t_from, t_to)
            rec["perf_rows"] = len(rows)
            statuses = [r for r in rows if "error" not in r]
            if len(rows) != len(statuses):
                rec["perf_error"] = rows[-1]
            fps = np.median([s["fps_pipeline"] or 0.0 for s in statuses]) if statuses else 0.0
            frames = fps * (t1 - t0)
        rec["seconds"] = round(t1 - t0, 1)
        rec["engine_rss_mb"] = rss_mb(epid)
        rec["cpu_pct_of_core"] = round((c1 - c0) / (t1 - t0) * 100.0, 1)
        rec["cpu_ms_per_frame"] = round((c1 - c0) * 1e3 / max(frames, 1.0), 2)
        rec["busy"] = util
        rec["status"] = summarise_status(statuses)
        if lat:
            rec["frame_latency_ms"] = pct(lat)
            rec["people_per_frame"] = {str(k): int(v) for k, v in zip(*np.unique(people, return_counts=True))}
    finally:
        if app is not None:
            stop_app(app)
        rec["engine_exit"] = shutdown(address, key, eng)
        rec["load_after"] = load_snapshot()
        log_dir = data / "engine" / "log"
        lines = []
        for f in sorted(log_dir.glob("engine*.log")):
            lines += f.read_text(encoding="utf-8", errors="replace").splitlines()
        rec["log_notable"] = [ln[:260] for ln in lines if any(k in ln for k in ("WARNING", "ERROR", "parity", "frames:"))][:20]
    return rec


def summary(path=None) -> dict:
    """Median over the rounds per (phase, configuration) of the numbers the notes quote; GPU / NPU busy readings above
    100 % (a counter glitch) are left out. ``python 08_npu_enable_e2e.py summary`` adds it to the JSON and prints it."""
    from common import RESULTS

    path = path or RESULTS / "08_npu_enable_e2e.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    table: dict = {}
    for phase in ("alone", "with_app"):
        for name in CONFIGS:
            runs = [r for r in data["runs"] if r.get("phase") == phase and r.get("config") == name and "status" in r]
            if not runs:
                continue

            def med(get):
                vals = [v for v in (get(r) for r in runs) if isinstance(v, (int, float)) and np.isfinite(v)]
                return round(float(np.median(vals)), 2) if vals else None

            def busy(r, who, dev):
                v = r.get("busy", {}).get(who, {}).get(dev) if isinstance(r.get("busy", {}).get(who), dict) else None
                return v if isinstance(v, (int, float)) and 0 <= v <= 100 else None

            st = lambda r, k, q="p50": (r["status"].get(k) or {}).get(q)  # noqa: E731
            table[f"{phase}/{name}"] = {
                "runs": len(runs), "fps": med(lambda r: st(r, "fps_pipeline")),
                "landmarks_ms": med(lambda r: st(r, "ms_landmarks")), "detect_ms": med(lambda r: st(r, "ms_detect")),
                "pose_ms": med(lambda r: st(r, "ms_pose")), "total_ms": med(lambda r: st(r, "ms_total")),
                "p95_total_ms": med(lambda r: st(r, "ms_p95_total")),
                "frame_latency_p50_p95_p99": [med(lambda r, q=q: (r.get("frame_latency_ms") or {}).get(q))
                                              for q in ("p50", "p95", "p99")] if phase == "alone" else None,
                "cpu_ms_per_frame": med(lambda r: r.get("cpu_ms_per_frame")),
                "engine_gpu_pct": med(lambda r: busy(r, "engine", "GPU")),
                "engine_npu_pct": med(lambda r: busy(r, "engine", "NPU")),
                "app_gpu_pct": med(lambda r: busy(r, "app", "GPU")) if phase == "with_app" else None,
                "engine_rss_mb": med(lambda r: r.get("engine_rss_mb")),
                "system_cpu_pct": med(lambda r: r.get("load_before", {}).get("cpu_percent_1s")),
                "devices": runs[-1]["status"].get("devices"),
                "exit_codes": [r.get("engine_exit") for r in runs],
            }
    data["summary"] = table
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for k, v in table.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "devices"}))
    return table


def main() -> None:
    out: dict = {"env": env_info(), "seconds": SECONDS, "warm_s": WARM, "rounds": ROUNDS, "runs": []}
    names = [n for n in CONFIGS if not ONLY or n in ONLY]
    for rnd in range(1, ROUNDS + 1):
        order = names if rnd % 2 else list(reversed(names))
        for phase in ("alone", "with_app"):
            for name in order:
                rec = run(name, phase, rnd)
                out["runs"].append(rec)
                st = rec.get("status", {})
                print(rnd, phase, name, "exit", rec.get("engine_exit"), "fps", st.get("fps_pipeline", {}).get("p50"),
                      "landmarks", st.get("ms_landmarks", {}).get("p50"), "detect", st.get("ms_detect", {}).get("p50"),
                      "pose", st.get("ms_pose", {}).get("p50"), "total", st.get("ms_total", {}).get("p50"),
                      "p95", st.get("ms_p95_total", {}).get("p50"), "cpu/frame", rec.get("cpu_ms_per_frame"),
                      "busy", json.dumps({k: (v.get("GPU"), v.get("NPU")) for k, v in rec.get("busy", {}).items()
                                          if isinstance(v, dict) and "GPU" in v}),
                      "load", rec["load_before"].get("cpu_percent_1s"), flush=True)
                save("08_npu_enable_e2e.json", out)  # after every run: a partial result survives an interruption
    save("08_npu_enable_e2e.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
    else:
        main()
