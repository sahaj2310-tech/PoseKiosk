"""Step 9: a real NPU loss inside the product engine (npu-enable): the guard, the standby, the restart, the quarantine.

Fault injector: the real one of 06_fallback.py - an NV12 graph run on the NPU kills its context (DEVICE_LOST, R_npu_study
1). It is fired from inside the pipeline thread's next NPU wait (``NpuGuard.wait`` wrapped), so the first exception of
the lost device reaches the product's guard exactly as a spontaneous loss would; the product's own NPU request that
was in flight is then never touched again. Never run this in a test suite (it resets this process's NPU context; other
processes and a fresh process are unaffected, 06_fallback.json).

Sequence, each step a separate process with the engine on replay (two people) and one shared data folder:
  1. victim A: NPU default; fault after 8 s; expected: no abort, the same frame served by the standby, people tracked
     on, ``engine_degraded``, loss 1 recorded, exit code 10 (restart) after 10 s idle in attract
  2. fresh   : a new engine gets the NPU back (one loss is below the limit of 2)
  3. victim B: second loss within 24 h: no restart (runs on the standby until stopped), quarantine announced
  4. fresh   : the next engine starts quarantined (no NPU at all), status says so
Output: research/results/npu/10_guard_fault.json (numbers and log lines only).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading
import time

from common import DET_XML, REPLAY, ROOT, TMP, B, H, W, env_info, pct, save


def child(kind: str, data_dir: str) -> None:
    import numpy as np

    from posekiosk.core.config import Config
    from posekiosk.engine.pipeline import Engine, EngineConfig
    from posekiosk.engine.sources import ReplaySource

    trace: list = []
    events: list = []
    state: dict = {"fire": False, "fired": False}
    cfg = EngineConfig(address=rf"\\.\pipe\posekiosk-guard10-{os.getpid()}", authkey=b"guard10",
                       data_dir=pathlib.Path(data_dir), settings=Config())
    t_build = time.perf_counter()
    eng = Engine(cfg, source=ReplaySource([REPLAY / "two_people.npy"], W, H))
    state["build_s"] = round(time.perf_counter() - t_build, 2)
    state["start_devices"] = eng.pose.stage_devices()
    state["start_npu"] = eng.npu_fields()
    real_event = eng._event

    def event(kind_, slot, t_ns, data, record=True):
        events.append({"kind": kind_, "t": time.monotonic(), "data": data})
        return real_event(kind_, slot, t_ns, data, record)

    eng._event = event
    real_process = eng.process

    def process(frame):
        t0 = time.perf_counter()
        fields = real_process(frame)
        trace.append((round(time.monotonic(), 4), round((time.perf_counter() - t0) * 1e3, 2), len(fields["people"]),
                      eng.pose.stage_devices().get("pose")))
        return fields

    eng.process = process
    if kind == "victim":
        core = eng.pose.core
        bad = core.compile_model(B.build_fused_detector(core, DET_XML, H, W), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
        bad_req = bad.create_infer_request()
        feed = {"frame": np.zeros((1, H * 3 // 2, W, 1), np.uint8),
                "grid": B.sampling_grid(B.Roi(540, 540, 1080, 0.0), W, H, B.DETECTOR_SIZE)}
        guard = eng.pose.guard
        real_wait = guard.wait

        def wait(request, t_start=None):
            if state["fire"] and not state["fired"]:
                state["fired"] = True
                state["fault_t"] = time.monotonic()
                t0 = time.perf_counter()
                bad_req.start_async(feed)  # kills the NPU context (R_npu_study 1)
                try:
                    done = bad_req.wait_for(guard.watchdog_ms)
                    state["fault"] = f"no exception (wait_for returned {done})"
                except Exception as exc:  # noqa: BLE001 - the expected DEVICE_LOST
                    state["fault_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                    state["fault"] = B._first_line(exc, 200)
                    raise guard.mark(f"wait: {state['fault']}") from exc
                raise guard.mark(f"injected: {state['fault']}")
            return real_wait(request, t_start)

        guard.wait = wait

        def arm():
            time.sleep(8.0)
            state["fire"] = True

        threading.Thread(target=arm, daemon=True).start()

    def stop_later(seconds: float):
        time.sleep(seconds)
        state["stopped_by_timer"] = True
        eng._stop = True

    threading.Thread(target=stop_later, args=(45.0 if kind == "victim" else 10.0,), daemon=True).start()
    t_run = time.monotonic()
    code = eng.run()
    out = {"kind": kind, "exit_code_returned": code, "run_s": round(time.monotonic() - t_run, 1),
           "state": {k: v for k, v in state.items() if k not in ("fire",)}, "events": events,
           "end_devices": eng.pose.stage_devices(), "end_npu": eng.npu_fields(),
           "npu_state_file": json.loads((eng.data_dir / "run" / "npu_state.json").read_text(encoding="utf-8"))
           if (eng.data_dir / "run" / "npu_state.json").exists() else None}
    if trace:
        ft = state.get("fault_t")
        before = [t for t in trace if ft is None or t[0] < ft]
        after = [t for t in trace if ft is not None and t[0] >= ft]
        out["frames"] = {"before": len(before), "after": len(after)}
        out["frame_ms_before"] = pct([t[1] for t in before[30:]])
        if after:
            out["fault_frame"] = {"ms": after[0][1], "people": after[0][2], "pose_device_after": after[0][3]}
            out["frame_ms_after"] = pct([t[1] for t in after[5:]])
            out["people_after"] = sorted({t[2] for t in after})
            done = [t[0] for t in trace]
            k = len(before)
            out["max_gap_ms_around_fault"] = round(max(b - a for a, b in zip(done[max(k - 5, 0):k + 5],
                                                                             done[max(k - 4, 1):k + 6])) * 1e3, 1)
        out["devices_seen"] = sorted({str(t[3]) for t in trace})
    print("RESULT " + json.dumps(out, default=str), flush=True)
    sys.stdout.flush()
    os._exit(code)


def run_child(kind: str, data_dir) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-u", __file__, kind, str(data_dir)], cwd=str(ROOT), capture_output=True,
                       text=True, timeout=300)
    res = next((json.loads(line[7:]) for line in reversed(p.stdout.splitlines()) if line.startswith("RESULT ")),
               {"error": "no result", "stdout_tail": p.stdout.splitlines()[-10:]})
    res["process_exit_code"] = p.returncode
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    log_lines = []
    for f in sorted((data_dir / "log").glob("engine*.log")):
        log_lines += f.read_text(encoding="utf-8", errors="replace").splitlines()
    res["log_tail"] = [ln[:300] for ln in log_lines if any(k in ln for k in ("ERROR", "WARNING", "NPU", "exit"))][-14:]
    res["crash_logs"] = [c.name for c in (data_dir / "log").glob("*.crash.log") if c.stat().st_size]
    return res


def main() -> None:
    data = TMP / f"guard10_{time.strftime('%H%M%S')}"
    data.mkdir(parents=True, exist_ok=True)
    out: dict = {"env": env_info(), "steps": {}}
    for step, kind in (("1_victim_first_loss", "victim"), ("2_fresh_after_restart", "fresh"),
                       ("3_victim_second_loss", "victim"), ("4_fresh_quarantined", "fresh")):
        res = run_child(kind, data)
        out["steps"][step] = res
        print(step, "exit", res.get("process_exit_code"), "devices", res.get("end_devices"), "fault",
              res.get("state", {}).get("fault"), res.get("state", {}).get("fault_ms"), "fault frame",
              res.get("fault_frame"), "gap", res.get("max_gap_ms_around_fault"), flush=True)
        save("10_guard_fault.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] in ("victim", "fresh"):
        child(sys.argv[1], sys.argv[2])
    else:
        main()
