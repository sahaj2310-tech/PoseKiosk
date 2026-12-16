"""Windows 'GPU Engine' utilisation counters (they also list the NPU, as engine type 'neural' on its own adapter).

Adapter LUIDs on this PC (OpenVINO DEVICE_LUID): GPU 0x...e52a, NPU 0x...e8e8.
"""
from __future__ import annotations

import subprocess

LUIDS = {"e8e8": "NPU", "e52a": "GPU"}


def engine_util(samples: int = 3, pid: int | None = None) -> dict:
    """Mean over ``samples`` one-second samples of the utilisation summed over processes, per adapter/engine type."""
    cmd = ("$s = Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 1 -MaxSamples %d; "
           "$s | ForEach-Object { $_.CounterSamples | Where-Object { $_.CookedValue -gt 0 } | "
           "ForEach-Object { $_.InstanceName + '=' + $_.CookedValue } ; '---' }" % samples)
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                             timeout=30 + 2 * samples).stdout
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    agg: dict[str, float] = {}
    n = max(1, out.count("---"))
    for line in out.splitlines():
        if "=" not in line:
            continue
        inst, val = line.rsplit("=", 1)
        luid = inst.split("_luid_")[1].split("_phys")[0][-4:] if "_luid_" in inst else "?"
        eng = inst.split("engtype_")[-1]
        name = LUIDS.get(luid, luid) + "/" + eng
        agg[name] = agg.get(name, 0.0) + float(val)
        if pid is not None and inst.startswith(f"pid_{pid}_"):
            agg["own:" + name] = agg.get("own:" + name, 0.0) + float(val)
    return {k: round(v / n, 1) for k, v in sorted(agg.items())}


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(engine_util(int(sys.argv[1]) if len(sys.argv) > 1 else 3,
                                 int(sys.argv[2]) if len(sys.argv) > 2 else None)))
