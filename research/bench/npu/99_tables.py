"""Print the key tables of the NPU study (markdown) from research/results/npu/*.json, for R_npu_study.md."""
from __future__ import annotations

import json

from common import RESULTS


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))


def parity():
    for variant in ("full", "lite", "heavy"):
        d = load(f"02_parity_{variant}.json")
        if not d:
            continue
        print(f"\n### Landmarks ({variant}): error vs CPU FP32 of the same graph, {d['landmark_cases']} crops, "
              f"{d['people']} people\n")
        print("| graph / device | 2D px p50 | 2D px p95 | 2D px max | world mm p95 | world mm max | visibility p95 | "
              "max ratio to noise | verdict |")
        print("|---|---|---|---|---|---|---|---|---|")
        for k, s in d["landmarks"].items():
            v = d["verdicts"].get(k, {})
            print(f"| {k} | {f(s['px_vis']['p50'], 3)} | {f(s['px_vis']['p95'], 3)} | {f(s['px_vis']['max'], 2)} | "
                  f"{f(s['world_mm']['p95'], 1)} | {f(s['world_mm']['max'], 1)} | {f(s['dvis']['p95'], 4)} | "
                  f"{f(v.get('max_ratio'), 3)} | {'PASS' if v.get('pass') else ('-' if not v else 'FAIL')} |")
    d = load("02_parity_full.json")
    if d:
        print("\n### Detector: product-level detections per frame vs CPU FP32 of the same graph\n")
        print("| graph / device | IoU p1 | score diff p95 | keypoint px p95 | people-set changes | verdict |")
        print("|---|---|---|---|---|---|")
        for k, s in d["detector"]["frame_level"].items():
            v = d["verdicts"].get(f"detector/{k}", {})
            print(f"| {k} | {f(s['iou'].get('p1'), 4)} | {f(s['dscore'].get('p95'), 4)} | {f(s['kp_px'].get('p95'), 3)} | "
                  f"{s['people_set_changes']} | {'PASS' if v.get('pass') else ('-' if not v else 'FAIL')} |")
        print("\nTile level (raw outputs):\n")
        print("| graph / device | rel L2 boxes p95 | rel L2 scores p95 | max logit diff (likely anchors) p95 | NaN |")
        print("|---|---|---|---|---|")
        for k, s in d["detector"]["tile_level"].items():
            print(f"| {k} | {f(s['rel_boxes']['p95'], 4)} | {f(s['rel_scores']['p95'], 4)} | "
                  f"{f(s['dlogit_strong_max']['p95'], 4)} | {s['nan_inputs']} |")


def latency():
    d = load("03b_latency_repeat.json")
    if d:
        print(f"\n### Latency, interleaved rounds ({d['rounds']}), single synchronous request\n")
        print("| model / device | p50 ms | p95 ms | p99 ms | best-round p50 | async inf/s (1/2/4 req) | first compile s | "
              "process memory +MB (private) |")
        print("|---|---|---|---|---|---|---|---|")
        for k, s in d["summary"].items():
            if "error" in s:
                print(f"| {k} | error {s['error']} |")
                continue
            a = s.get("async_ips")
            print(f"| {k} | {f(s['p50_ms'])} | {f(s['p95_ms'])} | {f(s['p99_ms'])} | {f(s['best_round_p50_ms'])} | "
                  f"{'/'.join(f(a[n], 0) for n in ('1', '2', '4')) if a else '-'} | {f(s['first_compile_s'])} | "
                  f"{f(s['private_mb_compiled'], 0)} |")
    d = load("03_latency.json")
    if d:
        print("\n### Host-side preparation (CPU, NumPy / product code)\n")
        for k, v in d["prep"].items():
            print(f"- {k}: p50 {f(v['p50'])} ms, p95 {f(v['p95'])} ms")
        print("\n### Blob cache\n")
        for c in d["cache"]:
            runs = c["runs"]
            print(f"- {c['device']} {c['model']}: cold {runs[0].get('compile_s')} s, warm "
                  f"{[r.get('compile_s') for r in runs[1:]]} s, loaded from cache {[r.get('LOADED_FROM_CACHE') for r in runs[1:]]}, "
                  f"bit-equal to fresh {[r.get('bitwise_equal_to_fresh') for r in runs[1:]]}, blob {c['blob_mb']} MB")


def concurrency():
    d = load("04_concurrency.json")
    if d:
        for phase, p in d["phases"].items():
            print(f"\n### Product loop at HIGH priority, 2 people, 30 frames/s - {phase} (CPU {p['load']['cpu_percent_1s']} %)\n")
            print("| configuration | late frames | tracking frame p50 / p95 / p99 ms | detection frame p50 / p95 ms | "
                  "CPU ms/frame | own GPU busy % | own NPU busy % | app GPU % |")
            print("|---|---|---|---|---|---|---|---|")
            for k, r in p["configs"].items():
                t, dd, u = r["track_ms"], r["detect_ms"], r.get("own_busy", {})
                a = r.get("app_busy") or {}
                print(f"| {k} | {r['late_frames']} | {f(t.get('p50'))} / {f(t.get('p95'))} / {f(t.get('p99'))} | "
                      f"{f(dd.get('p50'))} / {f(dd.get('p95'))} | {r['cpu_ms_per_frame']} | {u.get('GPU/neural', 0)} | "
                      f"{u.get('NPU/neural', 0)} | {sum(v for v in a.values() if isinstance(v, (int, float))) if a else '-'} |")
    d = load("04d_crop_options.json")
    if d:
        print("\n### Crop options for the NPU path (HIGH priority, paced 30 Hz, median of 3 rounds)\n")
        print("| path | p50 ms | p95 ms | p99 ms | CPU ms/call | own GPU busy % | own NPU busy % |")
        print("|---|---|---|---|---|---|---|")
        for k, s in d["summary"].items():
            b = d.get("device_busy_pct_30hz", {}).get(k, {})
            print(f"| {k} | {s['p50']} | {s['p95']} | {s['p99']} | {s['cpu_ms_per_call']} | {b.get('GPU/neural', 0)} | "
                  f"{b.get('NPU/neural', 0)} |")
        print("\nCrop accuracy vs the product NumPy warp (max abs pixel difference on 0..255; landmark px difference):")
        for k, v in d["crop_accuracy_vs_numpy_warp"].items():
            print(f"- {k}: max {max(x['pixel_maxabs_0_255'] for x in v):.3f}, landmark max "
                  f"{max(x.get('landmark_px_max', 0) for x in v):.4f} px")
    d = load("04c_priority_pacing.json")
    if d:
        print("\n### Priority / pacing (median of 3 rounds; 2 people)\n")
        print("| path, priority, pacing | p50 | p95 | p99 |")
        print("|---|---|---|---|")
        for k, v in d["summary"].items():
            print(f"| {k} | {v['p50']} | {v['p95']} | {v['p99']} |")


def soak():
    d = load("05_soak.json")
    if not d:
        return
    print("\n### Soak\n")
    r = d.get("result") or {}
    print(f"exit {d['exit_code']}, crashed {d['crashed']}, wall {d['wall_s']} s, totals {r.get('totals')}, "
          f"errors {len(r.get('errors', []))}")
    print("drift:", json.dumps(d.get("drift")))
    par = r.get("parity", [])
    if par:
        print("parity checks:", len(par), "lm px max range", min(p["lm_px_max"] for p in par), max(p["lm_px_max"] for p in par),
              "det logit max range", min(p["det_logit_max"] for p in par), max(p["det_logit_max"] for p in par))


def e2e():
    for name in ("07_engine_e2e.json",):
        d = load(name)
        if not d:
            continue
        print("\n### Engine end to end (replay two_people)\n")
        print("| config | exit | first frame s | fps | pose ms p50 | total ms p50 | p95 total | devices (status) | people/frame |")
        print("|---|---|---|---|---|---|---|---|---|")
        for k, r in d["runs"].items():
            print(f"| {k} | {r.get('exit_code')} | {r.get('first_frame_s')} | {(r.get('fps_pipeline') or {}).get('p50')} | "
                  f"{(r.get('ms_pose_median_of_status') or {}).get('p50')} | {(r.get('ms_total_median_of_status') or {}).get('p50')} | "
                  f"{(r.get('ms_p95_total') or {}).get('p50')} | {r.get('devices_status')} | {r.get('people_per_frame')} |")


if __name__ == "__main__":
    parity()
    latency()
    concurrency()
    soak()
    e2e()
