"""Analyse a stability run: summary.json and PNG plots (standard library + PySide6 for drawing; not run by pytest).

    python research/bench/stability/analyze.py --res research/results/stability/<date> --data-dir var/stability
        [--quiet-from "2026-11-16 00:30:00"] [--quiet-to ...] [--quiet-others-pct 10]

Inputs in --res: stability.csv (monitor.py), app_windows.jsonl and driver_events.jsonl (stability_app.py),
faults.jsonl (operator). From --data-dir: log\\supervisor.log, log\\engine.log, posekiosk.sqlite (perf_sample).
Outputs in --res: summary.json, plot_*.png.

* Memory / handle / thread growth: least-squares slope per process lifetime (a pid of a role), after a warm-up, in
  units per hour; also the change between the second half-hour and the last half-hour of each long lifetime.
* Distributions: the drivers' sparse 1-ms histograms merged exactly over the windows of each class - "loaded" (other
  agents' CPU >= the threshold), "calm" (below it) and the explicit quiet window (--quiet-from / --quiet-to).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def parse_local(text: str) -> float:
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


def slope(points: list[tuple[float, float]]) -> float | None:
    """Least-squares slope dy/dx."""
    n = len(points)
    if n < 3:
        return None
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    if sxx <= 0:
        return None
    return sum((p[0] - mx) * (p[1] - my) for p in points) / sxx


def hist_merge(hists) -> Counter:
    c: Counter = Counter()
    for h in hists:
        for k, v in (h or {}).items():
            c[int(k)] += int(v)
    return c


def hist_pct(c: Counter, q: float) -> float | None:
    n = sum(c.values())
    if n == 0:
        return None
    target = q * (n - 1)
    acc = 0
    for b in sorted(c):
        acc += c[b]
        if acc > target:
            return float(b) + 0.5  # bin centre (1-ms bins)
    return float(max(c)) + 0.5


def hist_summary(c: Counter, cap: int) -> dict:
    n = sum(c.values())
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for q in (0.5, 0.9, 0.95, 0.99, 0.999):
        out[f"p{str(q * 100).rstrip('0').rstrip('.')}"] = hist_pct(c, q)
    out["max_bin"] = max(c)
    for thr in (34, 50, 100, 250, 1000):
        if thr <= cap:
            out[f"share_ge{thr}"] = round(sum(v for b, v in c.items() if b >= thr) / n, 6)
            out[f"n_ge{thr}"] = sum(v for b, v in c.items() if b >= thr)
    return out


# ------------------------------------------------------------------------------------------------ plotting (Qt)
COLORS = ["#2a6fdb", "#e0532b", "#2a9d5b", "#8e44ad", "#c9a227", "#16a2b8", "#7f7f7f", "#d63384"]


def plot(path: pathlib.Path, panels: list[dict], width: int = 1500, panel_h: int = 330, marks=None, shade=None,
         t0: float | None = None) -> None:
    """panels: {"title", "ylabel", "series": [(label, [(x_hours, y)])], "ylog": bool, "ymin": float|None}."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

    height = panel_h * len(panels)
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor("white"))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    font = QFont("Segoe UI", 9)
    p.setFont(font)
    for i, panel in enumerate(panels):
        top = i * panel_h
        left, right, ptop, pbot = 80, width - 200, top + 30, top + panel_h - 40
        series = [(lab, [(x, y) for x, y in pts if y is not None]) for lab, pts in panel["series"]]
        xs = [x for _, pts in series for x, _ in pts]
        ys = [y for _, pts in series for _, y in pts]
        if not xs:
            continue
        xmin, xmax = panel.get("xmin", min(xs)), panel.get("xmax", max(xs))
        ylog = panel.get("ylog", False)
        if ylog:
            ys = [y for y in ys if y > 0]
        ymin = panel.get("ymin", min(ys) if ys else 0.0)
        ymax = panel.get("ymax", max(ys) if ys else 1.0)
        if ylog:
            ymin = max(ymin, min(ys) if ys else 1.0, 1e-3)
            lo, hi = math.log10(ymin), math.log10(max(ymax, ymin * 10))
        else:
            if ymax == ymin:
                ymax = ymin + 1.0
            pad = (ymax - ymin) * 0.05
            lo, hi = ymin - (pad if "ymin" not in panel else 0), ymax + pad
        if xmax == xmin:
            xmax = xmin + 1.0

        def X(x):
            return left + (x - xmin) / (xmax - xmin) * (right - left)

        def Y(y):
            v = math.log10(max(y, 1e-9)) if ylog else y
            return pbot - (v - lo) / (hi - lo) * (pbot - ptop)

        p.setPen(QPen(QColor("#222"), 1))
        bold = QFont(font)
        bold.setBold(True)
        p.setFont(bold)
        p.drawText(QPointF(left, top + 20), panel["title"])
        p.setFont(font)
        if shade:
            for a, b, col in shade:
                p.fillRect(QRectF(X(max(a, xmin)), ptop, max(0.0, X(min(b, xmax)) - X(max(a, xmin))), pbot - ptop),
                           QColor(col))
        p.setPen(QPen(QColor("#999"), 1))
        p.drawRect(QRectF(left, ptop, right - left, pbot - ptop))
        # y ticks
        for k in range(6):
            v = lo + (hi - lo) * k / 5
            yv = 10 ** v if ylog else v
            yy = pbot - (pbot - ptop) * k / 5
            p.setPen(QPen(QColor("#eee"), 1))
            p.drawLine(QPointF(left, yy), QPointF(right, yy))
            p.setPen(QPen(QColor("#444"), 1))
            label = f"{yv:.3g}"
            p.drawText(QRectF(0, yy - 8, left - 6, 16), int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       label)
        # x ticks
        span = xmax - xmin
        step = 0.25 if span <= 2 else (0.5 if span <= 5 else 1.0)
        if panel.get("xstep"):
            step = panel["xstep"]
        xv = math.ceil(xmin / step) * step
        while xv <= xmax + 1e-9:
            xx = X(xv)
            p.setPen(QPen(QColor("#eee"), 1))
            p.drawLine(QPointF(xx, ptop), QPointF(xx, pbot))
            p.setPen(QPen(QColor("#444"), 1))
            text = panel.get("xfmt", lambda v: f"{v:g} h")(xv)
            p.drawText(QRectF(xx - 40, pbot + 4, 80, 16), int(Qt.AlignmentFlag.AlignHCenter), text)
            xv += step
        p.drawText(QRectF(left, pbot + 20, right - left, 16), int(Qt.AlignmentFlag.AlignHCenter),
                   panel.get("xlabel", "hours since start"))
        p.save()
        p.translate(14, (ptop + pbot) / 2)
        p.rotate(-90)
        p.drawText(QRectF(-120, -10, 240, 20), int(Qt.AlignmentFlag.AlignHCenter), panel.get("ylabel", ""))
        p.restore()
        if marks:
            for x, label, col in marks:
                if xmin <= x <= xmax:
                    p.setPen(QPen(QColor(col), 1, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(X(x), ptop), QPointF(X(x), pbot))
                    p.drawText(QPointF(X(x) + 3, ptop + 12), label)
        for j, (label, pts) in enumerate(series):
            col = QColor(panel.get("colors", COLORS)[j % len(COLORS)])
            pen = QPen(col, 1.6)
            p.setPen(pen)
            style = panel.get("style", "line")
            prev = None
            gap = panel.get("gap", 0.05)
            for x, y in pts:
                if ylog and y <= 0:
                    prev = None
                    continue
                pt = QPointF(X(x), Y(min(max(y, 10 ** lo if ylog else lo), 10 ** hi if ylog else hi)))
                if style == "step" or style == "dots":
                    p.drawEllipse(pt, 1.6, 1.6)
                if prev is not None and x - prev[0] <= gap and style != "dots":
                    p.drawLine(prev[1], pt)
                prev = (x, pt)
            p.fillRect(QRectF(right + 14, ptop + 8 + j * 18, 14, 4), col)
            p.setPen(QPen(QColor("#222"), 1))
            p.drawText(QPointF(right + 34, ptop + 14 + j * 18), label)
    p.end()
    img.save(str(path))


# ------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=pathlib.Path, required=True)
    ap.add_argument("--data-dir", type=pathlib.Path, required=True)
    ap.add_argument("--quiet-from", default=None)
    ap.add_argument("--quiet-to", default=None)
    ap.add_argument("--quiet-others-pct", type=float, default=10.0)
    ap.add_argument("--window", action="append", default=[], metavar="NAME=FROM,TO",
                    help='an extra named time window, local "YYYY-MM-DD HH:MM:SS" times (repeatable)')
    ap.add_argument("--warmup-min", type=float, default=15.0)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    if os.name == "nt":  # below normal: the machine is shared and the kiosk under test must keep its share
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
            print(f"warning: SetPriorityClass failed (error {ctypes.get_last_error()})", file=sys.stderr)
    res, data = a.res.resolve(), a.data_dir.resolve()
    rows = list(csv.DictReader(open(res / "stability.csv", encoding="utf-8")))
    # PDH now and then returns a wrapped "GPU Engine" value (~6e12 %): utilisation above 100 % is no measurement
    util_cols = [c for c in (rows[0].keys() if rows else []) if c in ("gpu_util_max", "gpu_3d", "gpu_compute",
                 "gpu_neural", "gpu_copy", "gpu_vproc", "npu_util") or c.endswith(("_gpu3d", "_gpucomp", "_npu"))]
    pdh_glitches = 0
    for r in rows:
        for c in util_cols:
            v = num(r.get(c))
            if v is not None and v > 100.5:
                r[c] = ""
                pdh_glitches += 1
    windows = [json.loads(x) for x in open(res / "app_windows.jsonl", encoding="utf-8") if x.strip()]
    windows = [w for w in windows if w.get("kind") == "window"]
    events = [json.loads(x) for x in open(res / "driver_events.jsonl", encoding="utf-8") if x.strip()]
    faults = []
    if (res / "faults.jsonl").exists():
        faults = [json.loads(x) for x in open(res / "faults.jsonl", encoding="utf-8") if x.strip()]
    t0 = num(rows[0]["t_unix"])
    t_end = num(rows[-1]["t_unix"])
    H = lambda t: (t - t0) / 3600.0  # noqa: E731
    q_from = parse_local(a.quiet_from) if a.quiet_from else None
    q_to = parse_local(a.quiet_to) if a.quiet_to else (t_end if q_from else None)
    summary: dict = {"start_local": rows[0]["t_local"], "end_local": rows[-1]["t_local"],
                     "hours": round((t_end - t0) / 3600.0, 3), "samples": len(rows), "windows": len(windows)}

    # ---- sampling health (freeze evidence)
    lates = [num(r["sample_late_s"]) or 0.0 for r in rows]
    gaps = [num(rows[i]["t_unix"]) - num(rows[i - 1]["t_unix"]) for i in range(1, len(rows))]
    summary["sampling"] = {"late_max_s": max(lates), "gap_max_s": round(max(gaps), 1) if gaps else None,
                           "gaps_over_45s": sum(1 for g in gaps if g > 45),
                           "status_age_max_s": max((num(r["status_age_s"]) or 0.0) for r in rows),
                           "driver_age_max_s": max((num(r["drv_age_s"]) or 0.0) for r in rows),
                           "monitor_errors": int(num(rows[-1]["monitor_errors"]) or 0),
                           "pdh_utilisation_glitches_dropped": pdh_glitches}
    # wall-clock steps (time sync): the wall clock moved by more than the monotonic sample clock
    steps = []
    for i in range(1, len(rows)):
        dw = num(rows[i]["t_unix"]) - num(rows[i - 1]["t_unix"])
        dm = ((num(rows[i]["elapsed_min"]) or 0) - (num(rows[i - 1]["elapsed_min"]) or 0)) * 60.0
        if abs(dw - dm) > 5.0:
            steps.append({"at": rows[i]["t_local"], "wall_minus_monotonic_s": round(dw - dm, 1)})
    summary["sampling"]["wall_clock_steps"] = steps

    # ---- growth per role and process lifetime
    growth: dict = {}
    for role in ("supervisor", "engine", "app"):
        segs: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            pid = r.get(f"{role}_pid")
            if pid:
                segs[pid].append(r)
        out = []
        for pid, seg in segs.items():
            ts = [num(r["t_unix"]) for r in seg]
            dur_h = (ts[-1] - ts[0]) / 3600.0
            entry = {"pid": int(pid), "from": seg[0]["t_local"], "to": seg[-1]["t_local"], "hours": round(dur_h, 3)}
            for col in ("main_private_mb", "private_mb", "ws_mb", "handles", "threads", "gpushr_mb", "gpuded_mb"):
                pts = [(H(num(r["t_unix"])), num(r[f"{role}_{col}"])) for r in seg]
                pts = [(x, y) for x, y in pts if y is not None]
                if not pts:
                    continue
                warm = [(x, y) for x, y in pts if (x - pts[0][0]) * 60 >= a.warmup_min]
                s = slope(warm) if len(warm) >= 10 else None
                entry[col] = {"first": pts[0][1], "last": pts[-1][1], "min": min(y for _, y in pts),
                              "max": max(y for _, y in pts),
                              "slope_per_h_after_warmup": round(s, 2) if s is not None else None}
                if dur_h >= 1.0:  # second half-hour vs last half-hour
                    a1 = [y for x, y in pts if 0.5 <= x - pts[0][0] < 1.0]
                    a2 = [y for x, y in pts if x >= pts[-1][0] - 0.5]
                    if a1 and a2:
                        entry[col]["mean_0.5-1h"] = round(sum(a1) / len(a1), 1)
                        entry[col]["mean_last_0.5h"] = round(sum(a2) / len(a2), 1)
            if role == "app":
                for col in ("app_gdi", "app_user"):
                    vals = [num(r[col]) for r in seg if num(r[col]) is not None]
                    if vals:
                        entry[col] = {"first": vals[0], "last": vals[-1], "max": max(vals)}
            out.append(entry)
        growth[role] = out
    summary["growth"] = growth

    # ---- machine
    def col(name):
        return [num(r[name]) for r in rows if num(r[name]) is not None]

    def stats(vals):
        if not vals:
            return None
        s = sorted(vals)
        return {"min": s[0], "p50": s[len(s) // 2], "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1],
                "mean": round(sum(s) / len(s), 2)}

    summary["machine"] = {k: stats(col(k)) for k in (
        "cpu_total_pct", "cpu_others_pct", "engine_cpu_core_pct", "app_cpu_core_pct", "supervisor_cpu_core_pct",
        "mem_load_pct", "mem_avail_mb", "commit_mb", "sys_handles", "sys_threads", "kernel_nonpaged_mb",
        "gpu_util_max", "gpu_3d", "gpu_neural", "npu_util", "gpu_shared_mb", "app_gpu3d", "engine_gpucomp",
        "engine_npu", "others_python_core_pct")}
    sys_h = [(H(num(r["t_unix"])), num(r["sys_handles"])) for r in rows if num(r["sys_handles"]) is not None]
    commit = [(H(num(r["t_unix"])), num(r["commit_mb"])) for r in rows if num(r["commit_mb"]) is not None]
    knp = [(H(num(r["t_unix"])), num(r["kernel_nonpaged_mb"])) for r in rows if num(r["kernel_nonpaged_mb"]) is not None]
    summary["machine_trends_per_h"] = {"sys_handles": round(slope(sys_h) or 0, 1),
                                       "commit_mb": round(slope(commit) or 0, 1),
                                       "kernel_nonpaged_mb": round(slope(knp) or 0, 2)}

    # ---- supervisor events
    sup_log = data / "log" / "supervisor.log"
    sup_events = []
    if sup_log.exists():
        pat = re.compile(r"^(\S+ \S+) (\w+)\s+supervisor \S+: (.*)$")
        for line in open(sup_log, encoding="utf-8", errors="replace"):
            m = pat.match(line.rstrip())
            if m and re.search(r"started (engine|app)|failed after|killing|not responding|stopped|asked to be "
                               r"restarted|maintenance|paused|exited with code 0|starts again|back-off", m.group(3)):
                sup_events.append({"t": m.group(1), "level": m.group(2), "msg": m.group(3)[:300]})
    summary["supervisor_events"] = sup_events
    last = rows[-1]
    summary["restarts"] = {role: {"attempts": num(last.get(f"{role}_attempts")),
                                  "crashes": num(last.get(f"{role}_crashes")),
                                  "hangs": num(last.get(f"{role}_hangs"))} for role in ("engine", "app")}

    # ---- engine log: NPU minutes, losses, warnings
    eng_log = data / "log" / "engine.log"
    npu_minutes, npu_events = [], []
    if eng_log.exists():
        pat = re.compile(r"NPU (\w+): (\d+) inferences in the last (\d+) s \(([\d.]+)/s\), wait p50 ([\d.]+) / p99 "
                         r"([\d.]+) ms, watchdog timeouts (\d+)")
        for line in open(eng_log, encoding="utf-8", errors="replace"):
            m = pat.search(line)
            if m:
                npu_minutes.append({"t": line[:19], "state": m.group(1), "rate": float(m.group(4)),
                                    "p50": float(m.group(5)), "p99": float(m.group(6)), "timeouts": int(m.group(7))})
            elif re.search(r"NPU|npu|quarantin|standby|degraded|unclean|orderly exit", line) and re.search(
                    r"WARNING|ERROR|CRITICAL|lost|quarantin|previous engine", line):
                npu_events.append(line.strip()[:300])
    if npu_minutes:
        p99s = sorted(m["p99"] for m in npu_minutes)
        p50s = sorted(m["p50"] for m in npu_minutes)
        summary["npu"] = {"minutes": len(npu_minutes), "states": dict(Counter(m["state"] for m in npu_minutes)),
                          "rate_per_s_median": sorted(m["rate"] for m in npu_minutes)[len(npu_minutes) // 2],
                          "wait_p50_median_ms": p50s[len(p50s) // 2], "wait_p99_median_ms": p99s[len(p99s) // 2],
                          "wait_p99_max_ms": p99s[-1], "timeouts_total": sum(m["timeouts"] for m in npu_minutes)}
    summary["npu_events"] = npu_events[:40]
    devices = Counter((w.get("npu_detector"), w.get("npu_pose"), w.get("npu_state")) for w in windows)
    summary["npu_devices_by_window"] = {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in devices.items()}

    # ---- distributions: classify windows by the monitor row nearest in time
    row_t = [(num(r["t_unix"]), r) for r in rows]

    def nearest_row(t):
        best = min(row_t, key=lambda tr: abs(tr[0] - t))
        return best[1] if abs(best[0] - t) <= 45 else None

    classes: dict[str, list[dict]] = {"all": [], "loaded": [], "calm": [], "quiet_window": []}
    named: dict[str, tuple[float, float]] = {}
    for item in a.window:
        name, _, span = item.partition("=")
        lo_s, _, hi_s = span.partition(",")
        named[name.strip()] = (parse_local(lo_s.strip()), parse_local(hi_s.strip()))
        classes[name.strip()] = []
    for w in windows:
        t = float(w["t_unix"])
        r = nearest_row(t)
        others = num(r["cpu_others_pct"]) if r else None
        classes["all"].append(w)
        if others is not None:
            (classes["calm"] if others < a.quiet_others_pct else classes["loaded"]).append(w)
        if q_from is not None and q_from <= t <= (q_to or t_end) + 1:
            classes["quiet_window"].append(w)
        for name, (lo_t, hi_t) in named.items():
            if lo_t <= t <= hi_t:
                classes[name].append(w)
    dist: dict = {}
    for name, ws in classes.items():
        if not ws:
            continue
        fps = sorted(float(w["eng_fps_mean"]) for w in ws if w.get("eng_fps_mean") is not None)
        fmin = [float(w["eng_fps_min"]) for w in ws if w.get("eng_fps_min") is not None]
        stage = {}
        for key in ("eng_ms_total", "eng_ms_pose", "eng_ms_landmarks", "eng_ms_detect", "eng_ms_runners",
                    "eng_ms_publish", "eng_ms_p95_max", "npu_wait_p50", "npu_wait_p99"):
            vals = sorted(float(w[key]) for w in ws if w.get(key) is not None)
            if vals:
                stage[key] = {"median": vals[len(vals) // 2], "p95": vals[int(0.95 * (len(vals) - 1))],
                              "max": vals[-1]}
        dist[name] = {
            "windows": len(ws),
            "frame_interval_ms": hist_summary(hist_merge(w.get("h_frame") for w in ws), 1000),
            "latency_engine_ms": hist_summary(hist_merge(w.get("h_lat_engine") for w in ws), 500),
            "latency_gui_ms": hist_summary(hist_merge(w.get("h_lat_gui") for w in ws), 500),
            "gui_timer_late_ms": hist_summary(hist_merge(w.get("h_late") for w in ws), 1000),
            "engine_fps_window_mean": {"median": fps[len(fps) // 2], "min": fps[0], "p5": fps[int(0.05 * (len(fps) - 1))]}
            if fps else None,
            "engine_fps_status_min": min(fmin) if fmin else None,
            "stage_ms_window_means": stage,
            "frames_per_window_median": sorted(int(w.get("frames_n") or 0) for w in ws)[len(ws) // 2],
            "link_coalesced": sum(int(w.get("link_coalesced") or 0) for w in ws),
            "link_frames": sum(int(w.get("link_frames") or 0) for w in ws),
            "link_stalls": sum(int(w.get("link_stalls") or 0) for w in ws),
            "link_drops": sum(int(w.get("link_drops") or 0) for w in ws),
            "qt_warning": sum(int(w.get("qt_warning") or 0) for w in ws),
            "qt_critical": sum(int(w.get("qt_critical") or 0) for w in ws),
            "py_warnings": sum(int(w.get("py_warnings") or 0) for w in ws),
            "failed_replies": sum(int(w.get("failed_replies") or 0) for w in ws),
        }
        if name != "all":
            rs = [nearest_row(float(w["t_unix"])) for w in ws]
            rs = [r for r in rs if r]
            dist[name]["cpu_others_pct_mean"] = round(sum(num(r["cpu_others_pct"]) or 0 for r in rs) / max(1, len(rs)), 1)
    summary["distributions"] = dist
    summary["thresholds"] = {"calm_if_others_cpu_below_pct": a.quiet_others_pct,
                             "quiet_window": [a.quiet_from, a.quiet_to], "windows": a.window}
    warnings_seen = Counter()
    for w in windows:
        for text in w.get("warnings_recent") or []:
            warnings_seen[re.sub(r"\d+(\.\d+)?", "#", text)[:160]] += 1
    summary["app_warnings_top"] = warnings_seen.most_common(15)

    # ---- phases
    ends = [e for e in events if e.get("kind") == "phase_end"]
    by_phase: dict = defaultdict(lambda: {"runs": 0, "ok": 0, "seconds": []})
    for e in ends:
        b = by_phase[e["phase"]]
        b["runs"] += 1
        b["ok"] += int(bool(e.get("ok")))
        b["seconds"].append(e.get("seconds") or 0)
    summary["phases"] = {k: {"runs": v["runs"], "ok": v["ok"], "median_s": sorted(v["seconds"])[len(v["seconds"]) // 2]}
                         for k, v in by_phase.items()}
    summary["phase_failures"] = [e for e in ends if not e.get("ok")][:30]
    summary["phase_notes"] = Counter(n for e in ends for n in (e.get("notes") or [])
                                     if "failed" in n or "did not" in n or "forcing" in n).most_common(20)
    # ---- memory change attributed to each phase (phase start -> next phase start, same process only)
    starts = [e for e in events if e.get("kind") == "phase_start"]
    attrib: dict = defaultdict(lambda: defaultdict(list))
    first_seen: set = set()  # the first run of a phase in a process loads its screens: warm-up, not counted
    for i, e in enumerate(starts):
        t_a = float(e["t_unix"])
        t_b = float(starts[i + 1]["t_unix"]) if i + 1 < len(starts) else t_end
        ra, rb = nearest_row(t_a), nearest_row(t_b)
        if not ra or not rb:
            continue
        for role in ("engine", "app"):
            if ra.get(f"{role}_pid") and ra.get(f"{role}_pid") == rb.get(f"{role}_pid"):
                key = (role, ra[f"{role}_pid"], e["phase"])
                if key not in first_seen:
                    first_seen.add(key)
                    continue
                va, vb = num(ra[f"{role}_main_private_mb"]), num(rb[f"{role}_main_private_mb"])
                if va is not None and vb is not None:
                    attrib[role][e["phase"]].append(vb - va)
    summary["memory_per_phase_mb"] = {
        role: {ph: {"n": len(v), "mean": round(sum(v) / len(v), 1), "median": sorted(v)[len(v) // 2]}
               for ph, v in sorted(d.items())} for role, d in attrib.items()}
    summary["app_starts"] = [e for e in events if e.get("kind") in ("app_start", "app_exit")]
    summary["cycles_completed"] = max((int(e.get("cycle", 0)) for e in ends), default=0)
    summary["faults"] = faults

    # ---- the KPI database's own perf rows (cross-check)
    db = data / "posekiosk.sqlite"
    if db.exists():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            cur = con.execute("SELECT count(*), avg(fps_pipeline), min(fps_pipeline), avg(latency_ms_p50), "
                              "max(latency_ms_p95), max(latency_ms_max), avg(fps_present) FROM perf_sample")
            n, fps_avg, fps_min, lat50, lat95, latmax, present = cur.fetchone()
            hist_c: Counter = Counter()
            for (h,) in con.execute("SELECT latency_hist FROM perf_sample WHERE latency_hist IS NOT NULL"):
                try:
                    v = json.loads(h)
                except ValueError:
                    continue
                if isinstance(v, dict) and isinstance(v.get("counts"), dict):  # {"bin_ms": 2.0, "counts": {bin: n}}
                    v = v["counts"]
                if isinstance(v, list):
                    for i, cnt in enumerate(v):
                        hist_c[i] += int(cnt or 0)
                elif isinstance(v, dict):
                    for k, cnt in v.items():
                        try:
                            hist_c[int(float(k))] += int(cnt or 0)
                        except (TypeError, ValueError):
                            continue
            kpi = {"perf_rows": n, "fps_pipeline_avg": fps_avg, "fps_pipeline_min": fps_min,
                   "latency_p50_avg_ms": lat50, "latency_p95_max_ms": lat95, "latency_max_ms": latmax,
                   "fps_present_avg": present}
            if hist_c:
                tot = sum(hist_c.values())
                acc, p50, p95 = 0, None, None
                for b in sorted(hist_c):
                    acc += hist_c[b]
                    if p50 is None and acc >= 0.5 * tot:
                        p50 = b * 2 + 1
                    if p95 is None and acc >= 0.95 * tot:
                        p95 = b * 2 + 1
                kpi.update(latency_hist_n=tot, latency_hist_p50_ms=p50, latency_hist_p95_ms=p95)
            for table in ("session", "attempt", "survey", "event", "health"):
                try:
                    kpi[f"rows_{table}"] = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                except sqlite3.Error:
                    pass
            con.close()
            summary["kpi_db"] = kpi
        except sqlite3.Error as exc:
            summary["kpi_db"] = {"error": str(exc)}
    (res / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    if a.no_plots:
        return 0
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # the offscreen platform has no system fonts of its own
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    from PySide6.QtGui import QGuiApplication

    _app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    marks = [(H(float(f["t_unix"])), f.get("what", "fault"), "#d00") for f in faults if f.get("t_unix")]
    for r_prev, r in zip(rows, rows[1:]):
        for role in ("engine", "app"):
            p0, p1 = num(r_prev.get(f"{role}_attempts")), num(r.get(f"{role}_attempts"))
            if p0 is not None and p1 is not None and p1 > p0:
                marks.append((H(num(r["t_unix"])), f"{role} restart", "#888"))
    shade = [(H(q_from), H(q_to or t_end), "#e8f4ff")] if q_from else None

    def series(name, scale=1.0):
        return [(H(num(r["t_unix"])), (num(r[name]) * scale) if num(r[name]) is not None else None) for r in rows]

    def wseries(key):
        return [(H(float(w["t_unix"])), float(w[key]) if w.get(key) is not None else None) for w in windows]

    plot(res / "plot_memory.png", [
        {"title": "Private memory of the main process (MB)", "ylabel": "MB",
         "series": [("engine", series("engine_main_private_mb")), ("app", series("app_main_private_mb")),
                    ("supervisor x10", series("supervisor_main_private_mb", 10.0))]},
        {"title": "Working set, all processes of the role (MB)", "ylabel": "MB",
         "series": [("engine", series("engine_ws_mb")), ("app", series("app_ws_mb"))]},
        {"title": "GPU memory (shared, MB): per role and the whole adapter", "ylabel": "MB",
         "series": [("engine", series("engine_gpushr_mb")), ("app", series("app_gpushr_mb")),
                    ("adapter", series("gpu_shared_mb"))]},
        {"title": "Machine: available physical memory and commit charge (MB)", "ylabel": "MB",
         "series": [("available", series("mem_avail_mb")), ("commit", series("commit_mb"))]},
    ], marks=marks, shade=shade)
    plot(res / "plot_handles_threads.png", [
        {"title": "Handles per role", "ylabel": "handles",
         "series": [("engine", series("engine_handles")), ("app", series("app_handles")),
                    ("supervisor", series("supervisor_handles"))]},
        {"title": "Threads per role", "ylabel": "threads",
         "series": [("engine", series("engine_threads")), ("app", series("app_threads")),
                    ("supervisor", series("supervisor_threads"))]},
        {"title": "App GDI / USER objects", "ylabel": "objects",
         "series": [("GDI", series("app_gdi")), ("USER", series("app_user"))]},
    ], marks=marks, shade=shade)
    plot(res / "plot_cpu_gpu.png", [
        {"title": "CPU (% of the 8 logical processors)", "ylabel": "%", "ymin": 0.0,
         "series": [("total", series("cpu_total_pct")), ("other agents", series("cpu_others_pct")),
                    ("engine", series("engine_cpu_core_pct", 1 / 8)), ("app", series("app_cpu_core_pct", 1 / 8))]},
        {"title": "GPU and NPU utilisation (%)", "ylabel": "%", "ymin": 0.0,
         "series": [("GPU 3D (app render)", series("gpu_3d")), ("GPU neural (OpenVINO crops / standby)",
                                                              series("gpu_neural")),
                    ("NPU", series("npu_util"))]},
    ], marks=marks, shade=shade)
    plot(res / "plot_engine.png", [
        {"title": "Engine frames per second (30-s window mean and minimum of status messages)", "ylabel": "fps",
         "series": [("mean", wseries("eng_fps_mean")), ("min", wseries("eng_fps_min"))]},
        {"title": "Latency per frame (ms): capture -> engine done, capture -> app GUI thread (window p50 / p95)",
         "ylabel": "ms", "ylog": True,
         "series": [("engine p50", wseries("lat_engine_p50")), ("engine p95", wseries("lat_engine_p95")),
                    ("GUI p50", wseries("lat_gui_p50")), ("GUI p95", wseries("lat_gui_p95")),
                    ("GUI max", wseries("lat_gui_max"))]},
        {"title": "Engine stage times (ms, window mean of status medians)", "ylabel": "ms",
         "series": [("total", wseries("eng_ms_total")), ("pose (tracker)", wseries("eng_ms_pose")),
                    ("landmarks", wseries("eng_ms_landmarks")), ("detect", wseries("eng_ms_detect")),
                    ("runners", wseries("eng_ms_runners")), ("publish", wseries("eng_ms_publish"))]},
        {"title": "NPU request wait (ms, engine status p50 / p99)", "ylabel": "ms",
         "series": [("p50", wseries("npu_wait_p50")), ("p99", wseries("npu_wait_p99"))]},
    ], marks=marks, shade=shade)
    plot(res / "plot_frames.png", [
        {"title": "App GUI frame interval (ms, afterAnimating): p50 / p99 / max per 30-s window", "ylabel": "ms",
         "ylog": True, "series": [("p50", wseries("frame_p50")), ("p99", wseries("frame_p99")),
                                  ("max", wseries("frame_max"))]},
        {"title": "Frames longer than 50 ms per window; GUI timer lateness max (ms)", "ylabel": "count / ms",
         "series": [("frames > 50 ms", wseries("frames_gt50")), ("GUI timer late max", wseries("gui_late_max"))]},
    ], marks=marks, shade=shade)
    # histograms
    hist_panels = []
    for key, cap, title in (("h_frame", 120, "App frame interval (ms)"), ("h_lat_engine", 80, "Capture -> engine done (ms)"),
                            ("h_lat_gui", 120, "Capture -> app GUI thread (ms)")):
        ser = []
        for name in ["loaded", "calm", "quiet_window", *named]:
            ws = classes.get(name) or []
            if not ws:
                continue
            c = hist_merge(w.get(key) for w in ws)
            n = sum(c.values())
            if not n:
                continue
            ser.append((f"{name} (n={n})", [(b, c.get(b, 0) / n) for b in range(0, cap + 1)]))
        if ser:
            hist_panels.append({"title": f"{title}: share per 1-ms bin", "ylabel": "share", "ylog": True,
                                "series": ser, "xlabel": "ms", "xfmt": lambda v: f"{v:g}", "gap": 1.5,
                                "xstep": 10, "xmin": 0, "xmax": cap})
    if hist_panels:
        plot(res / "plot_histograms.png", hist_panels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
