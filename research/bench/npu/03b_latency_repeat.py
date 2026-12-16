"""Step 2b: the latency runs of 03_latency.py repeated in interleaved rounds (A B C ... A B C ...), so that every device
sees the same background load (other agents keep this PC's CPU near 100 % and its GPU busy during the study), and at
the HIGH priority class the product engine runs at (environment NPU_STUDY_PRIORITY=high for the children).

Per configuration: the median over rounds of p50 / p95 / p99, and the best round's p50 (least disturbed).
Output: research/results/npu/03b_latency_repeat.json
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from common import env_info, load_snapshot, save

HERE = pathlib.Path(__file__).resolve().parent
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
JOBS = [("lat", "det", "GPU-f16"), ("lat", "det", "NPU-f16"), ("lat", "det", "CPU-f32"),
        ("lat", "lm_full", "GPU-f16"), ("lat", "lm_full", "NPU-f16"), ("lat", "lm_full", "CPU-f32"),
        ("lat", "lm_lite", "GPU-f16"), ("lat", "lm_lite", "NPU-f16"),
        ("lat", "lm_heavy", "GPU-f16"), ("lat", "lm_heavy", "NPU-f16"),
        ("fused", "det"), ("fused", "lm")]


def run(args) -> dict:
    env = dict(os.environ, NPU_STUDY_PRIORITY="high")
    p = subprocess.run([sys.executable, "-u", str(HERE / "03_latency.py"), *args], capture_output=True, text=True,
                       timeout=600, env=env)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": f"exit {p.returncode}", "stderr_tail": (p.stderr or "").splitlines()[-4:]}


def main() -> None:
    out: dict = {"env": env_info(), "rounds": ROUNDS, "priority": "HIGH", "loads": [], "raw": {}, "summary": {}}
    for r in range(ROUNDS):
        out["loads"].append(load_snapshot())
        for job in JOBS:
            key = "/".join(job[1:]) if job[0] == "lat" else f"fused_{job[1]}/GPU-f16"
            rec = run(list(job))
            out["raw"].setdefault(key, []).append(rec)
            s = rec.get("sync_ms", {})
            print(r, key, s.get("p50"), s.get("p95"), s.get("p99"), rec.get("async_ips"), rec.get("first_compile_s"),
                  rec.get("error", ""), flush=True)
    for key, recs in out["raw"].items():
        good = [x for x in recs if "sync_ms" in x]
        if not good:
            out["summary"][key] = {"error": recs[0].get("error")}
            continue
        med = lambda f: round(float(np.median([f(x) for x in good])), 3)  # noqa: E731
        out["summary"][key] = {
            "p50_ms": med(lambda x: x["sync_ms"]["p50"]), "p95_ms": med(lambda x: x["sync_ms"]["p95"]),
            "p99_ms": med(lambda x: x["sync_ms"]["p99"]), "best_round_p50_ms": round(min(x["sync_ms"]["p50"] for x in good), 3),
            "first_compile_s": med(lambda x: x["first_compile_s"]),
            "async_ips": {n: med(lambda x, n=n: x["async_ips"][n]) for n in ("1", "2", "4")} if "async_ips" in good[0] else None,
            "rss_mb_compiled": med(lambda x: x["mem_compiled"]["rss_mb"] - x["mem_start"]["rss_mb"]),
            "private_mb_compiled": med(lambda x: x["mem_compiled"]["private_mb"] - x["mem_start"]["private_mb"]),
            "rounds_ok": len(good)}
    save("03b_latency_repeat.json", out)
    for k, v in out["summary"].items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
