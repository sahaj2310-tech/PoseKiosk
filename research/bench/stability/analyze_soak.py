"""Long-soak additions to analyze.py: per-hour tables, app level-off, swap-KPI latency, empty-room check (not pytest).

    python research/bench/stability/analyze_soak.py --res research/results/stability/2026-11-16-8h
        --data-dir var/stability3

Run after analyze.py (it adds a "soak" section to <res>/summary.json and writes plot_memory_cycles.png).

* segments from faults.jsonl: "replay" (start -> the orderly stop), "camera" (the switch to the real camera -> the
  end-of-run supervisor kill);
* memory per clock hour since the start, per role: mean / min / max / last of the main process's private bytes, and
  the pids seen;
* the app's (and engine's) private bytes at every cycle start (the first phase's start: the same point of the walk
  each time), per-cycle deltas, and the slope per hour of each hour of every process lifetime: where it levels off;
* the response-latency KPI (frame arrival -> frame swap, posekiosk.app.present, perf_sample.latency_hist) and the earlier
  hand-over measure, merged exactly per segment, per hour and per engine mode; start-up frames left out;
* the driver's windows per hour (engine fps, capture -> engine / -> GUI thread percentiles from the merged histograms);
* camera segment: every mode / people event of ``stability_app.py --observe``, the app log's mode switches, the
  tracker's admission-gate minute lines, perf_sample windows with people > 0.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import re
import sqlite3
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze import hist_merge, hist_summary, num, slope  # noqa: E402


def utc_iso(t_unix: float) -> str:
    return dt.datetime.fromtimestamp(t_unix, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def local(t_unix: float) -> str:
    return dt.datetime.fromtimestamp(t_unix).strftime("%Y-%m-%d %H:%M:%S")


def kpi_block(rows: list[dict], column: str) -> dict:
    merged: Counter = Counter()
    bin_ms = 2.0
    for r in rows:
        if not r.get(column):
            continue
        try:
            h = json.loads(r[column])
        except ValueError:
            continue
        bin_ms = float(h.get("bin_ms", bin_ms))
        for k, v in (h.get("counts") or {}).items():
            merged[int(k)] += int(v)
    n = sum(merged.values())
    out: dict = {"frames": n, "bin_ms": bin_ms, "note": "upper bin edges (conservative)"}
    if not n:
        return out
    for q in (50, 95, 99, 99.9):
        need, run = n * q / 100.0, 0
        for b in sorted(merged):
            run += merged[b]
            if run >= need:
                out[f"p{q:g}"] = round((b + 1) * bin_ms, 1)
                break
    out["max_bin_upper"] = round((max(merged) + 1) * bin_ms, 1)
    for thr in (50, 100, 250):
        out[f"share_ge{thr}ms"] = round(sum(v for b, v in merged.items() if b * bin_ms >= thr) / n, 6)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=pathlib.Path, required=True)
    ap.add_argument("--data-dir", type=pathlib.Path, required=True)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    res, data = a.res.resolve(), a.data_dir.resolve()
    rows = list(csv.DictReader(open(res / "stability.csv", encoding="utf-8")))
    windows = [json.loads(x) for x in open(res / "app_windows.jsonl", encoding="utf-8") if x.strip()]
    windows = [w for w in windows if w.get("kind") == "window"]
    events = [json.loads(x) for x in open(res / "driver_events.jsonl", encoding="utf-8") if x.strip()]
    faults = [json.loads(x) for x in open(res / "faults.jsonl", encoding="utf-8") if x.strip()]
    t0, t_end = num(rows[0]["t_unix"]), num(rows[-1]["t_unix"])
    switch = next((f["t_unix"] for f in faults if f["what"].startswith("segment switch")), None)
    cam0 = next((f["t_unix"] for f in faults if f["what"].startswith("switch to the real camera")), None)
    end_kill = next((f["t_unix"] for f in faults if f["what"].startswith("kill supervisor")), None)
    seg = {"replay": (t0 - 120, switch or t_end)}
    if cam0:
        seg["camera"] = (cam0, end_kill or t_end)
    soak: dict = {"segments": {k: {"from": local(v[0]), "to": local(v[1]), "minutes": round((v[1] - v[0]) / 60, 1)}
                               for k, v in seg.items()}}
    soak["segments"]["replay"]["from"] = rows[0]["t_local"]

    # ---- memory per clock hour since the start
    per_hour: dict = {}
    for role in ("supervisor", "engine", "app"):
        hours: dict = defaultdict(list)
        for r in rows:
            v = num(r.get(f"{role}_main_private_mb"))
            if v is None:
                continue
            h = int((num(r["t_unix"]) - t0) // 3600)
            hours[h].append((v, r.get(f"{role}_pid"), num(r.get(f"{role}_handles")), num(r.get(f"{role}_threads"))))
        per_hour[role] = {
            f"h{h}": {"mean_mb": round(sum(x[0] for x in vs) / len(vs), 1), "min_mb": min(x[0] for x in vs),
                      "max_mb": max(x[0] for x in vs), "last_mb": vs[-1][0], "pids": sorted({x[1] for x in vs}),
                      "handles_max": max((x[2] or 0) for x in vs), "threads_max": max((x[3] or 0) for x in vs),
                      "samples": len(vs)}
            for h, vs in sorted(hours.items())}
    soak["memory_per_hour"] = per_hour

    # ---- values at cycle starts and per-hour slopes of every lifetime
    def nearest(t: float) -> dict | None:
        best = min(rows, key=lambda r: abs(num(r["t_unix"]) - t))
        return best if abs(num(best["t_unix"]) - t) <= 45 else None

    first_phase = next((e["phase"] for e in events if e.get("kind") == "phase_start"), "visitor")
    cyc = [e for e in events if e.get("kind") == "phase_start" and e.get("phase") == first_phase]
    at_cycles: dict = {"engine": [], "app": []}
    for e in cyc:
        r = nearest(float(e["t_unix"]))
        if not r:
            continue
        for role in ("engine", "app"):
            v = num(r.get(f"{role}_main_private_mb"))
            if v is not None:
                at_cycles[role].append({"t": r["t_local"], "h": round((num(r["t_unix"]) - t0) / 3600, 2),
                                        "cycle": e.get("cycle"), "pid": r.get(f"{role}_pid"), "mb": v})
    for role, pts in at_cycles.items():
        for i, p in enumerate(pts):
            if i and pts[i - 1]["pid"] == p["pid"]:
                p["delta_mb"] = round(p["mb"] - pts[i - 1]["mb"], 1)
    soak["private_mb_at_cycle_start"] = at_cycles
    lifetimes: dict = {}
    for role in ("supervisor", "engine", "app"):
        segs: dict = defaultdict(list)
        for r in rows:
            pid, v = r.get(f"{role}_pid"), num(r.get(f"{role}_main_private_mb"))
            if pid and v is not None:
                segs[pid].append((num(r["t_unix"]), v))
        out = []
        for pid, pts in segs.items():
            life = {"pid": int(pid), "from": local(pts[0][0]), "to": local(pts[-1][0]),
                    "hours": round((pts[-1][0] - pts[0][0]) / 3600, 2), "first_mb": pts[0][1], "last_mb": pts[-1][1],
                    "max_mb": max(v for _, v in pts)}
            hourly = []
            h = 0
            while pts[0][0] + h * 3600 < pts[-1][0]:
                part = [((t - pts[0][0]) / 3600, v) for t, v in pts if h * 3600 <= t - pts[0][0] < (h + 1) * 3600]
                s = slope(part) if len(part) >= 30 else None
                hourly.append({"hour_of_life": h, "mean_mb": round(sum(v for _, v in part) / len(part), 1) if part else None,
                               "slope_mb_per_h": round(s, 1) if s is not None else None})
                h += 1
            life["hourly"] = hourly
            out.append(life)
        lifetimes[role] = out
    soak["lifetimes"] = lifetimes

    # ---- KPI latency (perf_sample)
    db = data / "posekiosk.sqlite"
    if db.exists():
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        prow = [dict(r) for r in con.execute("SELECT * FROM perf_sample ORDER BY id")]
        kpi: dict = {}

        def in_seg(r, lo, hi):
            return utc_iso(lo) <= (r.get("t_utc") or "")[:19] <= utc_iso(hi)

        for name, (lo, hi) in seg.items():
            rs = [r for r in prow if in_seg(r, lo, hi)]
            fpsp = sorted(r["fps_present"] for r in rs if r.get("fps_present") is not None)
            fpsq = sorted(r["fps_pipeline"] for r in rs if r.get("fps_pipeline") is not None)
            kpi[name] = {"windows": len(rs), "swap_ms": kpi_block(rs, "latency_hist"),
                         "handover_ms": kpi_block(rs, "handover_hist"),
                         "latency_max_ms": max((r["latency_ms_max"] or 0) for r in rs) if rs else None,
                         "excluded_startup_frames": sum((r.get("latency_excluded") or 0) for r in rs),
                         "fps_present_median": fpsp[len(fpsp) // 2] if fpsp else None,
                         "fps_present_min": fpsp[0] if fpsp else None,
                         "fps_pipeline_median": fpsq[len(fpsq) // 2] if fpsq else None,
                         "fps_pipeline_min": fpsq[0] if fpsq else None,
                         "people_windows_gt0": sum(1 for r in rs if (r.get("people") or 0) > 0),
                         "engaged_windows_gt0": sum(1 for r in rs if (r.get("engaged") or 0) > 0),
                         "camera_ok_share": round(sum(1 for r in rs if r.get("camera_ok")) / len(rs), 4) if rs else None}
            if name == "replay":
                by_mode = defaultdict(list)
                for r in rs:
                    by_mode[r.get("mode") or "?"].append(r)
                kpi[name]["swap_ms_by_mode"] = {m: kpi_block(v, "latency_hist") for m, v in sorted(by_mode.items())}
                hourly = {}
                for h in range(0, int((hi - t0) // 3600) + 1):
                    part = [r for r in rs if in_seg(r, t0 + h * 3600, t0 + (h + 1) * 3600)]
                    if part:
                        hourly[f"h{h}"] = {"swap": kpi_block(part, "latency_hist"),
                                           "handover": kpi_block(part, "handover_hist")}
                kpi[name]["per_hour"] = hourly
        soak["kpi_latency"] = kpi
        if "camera" in seg:
            lo, hi = seg["camera"]
            soak["camera_perf_people"] = [{"t_utc": r["t_utc"], "people": r["people"], "engaged": r.get("engaged"),
                                           "mode": r.get("mode")} for r in prow
                                          if in_seg(r, lo, hi) and (r.get("people") or 0) > 0][:50]
        con.close()

    # ---- driver windows per hour
    wh: dict = defaultdict(list)
    for w in windows:
        wh[int((float(w["t_unix"]) - t0) // 3600)].append(w)
    drv = {}
    for h, ws in sorted(wh.items()):
        fps = sorted(float(w["eng_fps_mean"]) for w in ws if w.get("eng_fps_mean") is not None)
        drv[f"h{h}"] = {"windows": len(ws), "fps_median": fps[len(fps) // 2] if fps else None,
                        "fps_min_window": fps[0] if fps else None,
                        "lat_engine": hist_summary(hist_merge(w.get("h_lat_engine") for w in ws), 500),
                        "lat_gui": hist_summary(hist_merge(w.get("h_lat_gui") for w in ws), 500),
                        "frame_interval": hist_summary(hist_merge(w.get("h_frame") for w in ws), 1000),
                        "gui_late_max": max((float(w.get("gui_late_max") or 0) for w in ws), default=None),
                        "phases": dict(Counter(w.get("phase") for w in ws))}
    soak["driver_per_hour"] = drv

    # ---- camera segment: the empty-room check
    if "camera" in seg:
        lo, hi = seg["camera"]
        cam_events = [e for e in events if lo <= float(e.get("t_unix", 0)) <= hi + 5]
        app_log = data / "log" / "app.log"
        modes = []
        if app_log.exists():
            for ln in open(app_log, encoding="utf-8", errors="replace"):
                if ln[:19] >= local(lo) and ln[:19] <= local(hi) and "posekiosk.app.state: mode " in ln:
                    modes.append(ln.strip()[:200])
        gate, totals = [], {"started": 0, "confirmed": 0, "dropped": 0, "degenerate": 0}
        pat = re.compile(r"(\d+) tracks started, (\d+) confirmed as people, (\d+) dropped unconfirmed, (\d+) frames")
        eng_log = data / "log" / "engine.log"
        if eng_log.exists():
            for ln in open(eng_log, encoding="utf-8", errors="replace"):
                if local(lo) <= ln[:19] <= local(hi) and "tracker in the last" in ln:
                    gate.append(ln.strip()[:240])
                    m = pat.search(ln)
                    if m:
                        for k, v in zip(totals, m.groups()):
                            totals[k] += int(v)
        cw = [w for w in windows if lo <= float(w["t_unix"]) <= hi + 5]
        soak["camera_check"] = {
            "driver_events": [e for e in cam_events if e.get("kind") in ("mode", "people", "app_start", "ready",
                                                                           "app_exit")],
            "mode_events": sum(1 for e in cam_events if e.get("kind") == "mode"),
            "people_events": sum(1 for e in cam_events if e.get("kind") == "people"),
            "app_log_mode_switches": modes,
            "tracker_gate_minutes": len(gate), "tracker_gate_totals": totals, "tracker_gate_lines": gate[:30],
            "windows": len(cw), "window_modes": dict(Counter(w.get("mode") for w in cw)),
            "window_people_max": max((int(w.get("people_in_view") or 0) for w in cw), default=None),
            "window_players_max": max((int(w.get("players") or 0) for w in cw), default=None),
            "fps_median": sorted(float(w["eng_fps_mean"]) for w in cw if w.get("eng_fps_mean"))[len(cw) // 2]
            if cw else None,
            "npu": dict(Counter(f"{w.get('npu_detector')}/{w.get('npu_pose')}/{w.get('npu_state')}" for w in cw)),
        }

    summary_path = res / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["soak"] = soak
    summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    if not a.no_plots:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
        from PySide6.QtGui import QGuiApplication

        from analyze import plot

        _app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
        marks = [((float(f["t_unix"]) - t0) / 3600, f["what"][:24], "#d00") for f in faults]
        panels = []
        for role in ("app", "engine"):
            by_pid: dict = defaultdict(list)
            for p in at_cycles[role]:
                by_pid[p["pid"]].append((p["h"], p["mb"]))
            panels.append({"title": f"{role}: private MB of the main process at each cycle start (one series per "
                                    f"process lifetime)", "ylabel": "MB", "style": "step", "gap": 1.0,
                           "series": [(f"pid {pid}", pts) for pid, pts in by_pid.items()]})
        panels.append({"title": "Response-latency KPI per hour (frame arrival -> frame swap, ms): p50 / p95 / p99",
                       "ylabel": "ms", "style": "step", "gap": 1.5,
                       "series": [(q, [(int(h[1:]) + 0.5, v["swap"].get(q)) for h, v in
                                       (soak.get("kpi_latency", {}).get("replay", {}).get("per_hour") or {}).items()])
                                  for q in ("p50", "p95", "p99")]})
        plot(res / "plot_memory_cycles.png", panels, marks=marks)
    print(json.dumps({k: soak[k] for k in ("segments",)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
