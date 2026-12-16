"""Segment-length bias and spread of the body-scale estimators (first version vs v2) over the kiosk's operating range.

Each synthetic visitor (E2 body model: adult or about-6-year-old child proportions with 3 % individual jitter, plus a
static 2 deg posture perturbation, heading N(0, 5 deg) and lateral offset U(-0.4, 0.4) m) performs E2's join sequence
(90 frames at 30 fps: neutral, right hand raised overhead, neutral) in front of the kiosk camera (1.9 m high, 75 deg,
1920 x 1080). Grid: pitch 0 / 10 / 20 / 28 deg x distance 1.5 / 2.0 / 2.5 / 3.2 m x stature 1.10-1.95 m (7 levels) x
proportions adult / child x pixel noise 0 / 2 / 5 px (i.i.d. per frame) / heavy (t3 at 5 px + 3 % gross outliers),
``--seeds`` visitors per cell. Three pipelines see the same observations, each with its own floor locator (they are
coupled through the scale): ``legacy`` (frozen first version), ``v2`` (called as the patent harnesses call it) and
``v2kw`` (called as the v2 tracker calls it, with ``root_w`` and ``t_s``).

Reported per segment: estimated / true length of the *published* BodyScale (what the matcher receives), measured on
the rest pose with the product FK (E2's ``ratio_*`` definition); bias = mean ratio - 1, spread = SD.

Run: ``python research/bench/body_scale/length_check.py [--quick] [--seeds 3] [--workers 2]``.
Writes research/results/body_scale_v2/length_check/{rows.csv, summary.json, tables.md}.
"""
from __future__ import annotations

import common as C  # noqa: I001 - sets thread limits and sys.path first

import argparse
import csv
import itertools
import math
import multiprocessing as mp
import time
import zlib

import numpy as np

from posekiosk.core.types import Pose
from posekiosk.scoring.synth import world_landmarks

PITCHES = (0.0, 10.0, 20.0, 28.0)
DISTANCES = (1.5, 2.0, 2.5, 3.2)
STATURES = (1.10, 1.25, 1.40, 1.55, 1.70, 1.85, 1.95)
PROFILES = ("adult", "child")
NOISE_KEYS = ("0px", "2px", "5px", "heavy")
FPS = 30.0


def run_cell(task: tuple) -> list[dict]:
    pitch, dist, stature, profile, noise_key, seeds, portrait, framed = task
    C.set_low_priority()
    cam = C.portrait_camera(pitch) if portrait else C.camera(pitch)
    noise = C.NOISES[noise_key]
    seq = C.join_sequence(90)
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([20261115, zlib.crc32(f"{pitch}|{dist}|{stature}|{profile}|{noise_key}".encode()),
                                     seed])
        scale = C.make_body(stature, profile, rng)
        true_len = C.segment_lengths(scale)
        lateral = float(rng.uniform(-0.4, 0.4))
        heading = math.radians(float(rng.normal(0.0, 5.0)))
        root = np.array([lateral, 0.0, -dist], np.float32)
        base = C.perturb(Pose.rest().quat, 2.0, rng)
        zrng = np.random.default_rng([20261115, 5, zlib.crc32(f"{pitch}|{dist}|{stature}|{profile}|{noise_key}".encode()),
                                      seed])  # its own stream: the other pipelines see the same pixels as before
        pipes = {k: C.Pipeline(k) for k in C.ESTIMATORS}
        for i, q in enumerate(seq):
            # the join gesture on top of the visitor's own static posture
            lm = world_landmarks(C.qnormalize(C.qmul(base, q)), scale, root, heading)
            t = i / FPS
            obs = C.observe(lm, cam, stature, rng, noise, None, t, i, zrng=zrng)
            if framed:
                C.frame(obs, cam)
            for p in pipes.values():
                p.step(obs, cam, t)
        for k, p in pipes.items():
            est_len = C.segment_lengths(p.body.scale)
            row = {"pitch": pitch, "distance": dist, "stature": stature, "profile": profile, "noise": noise_key,
                   "seed": seed, "estimator": k, "lateral": round(lateral, 3),
                   "heading_deg": round(math.degrees(heading), 2), "version": p.body.version,
                   "stature_est": float(p.last.stature_m) if p.last is not None else math.nan,
                   "evidence": float(p.body.evidence),
                   "us_per_call": 1e6 * p.seconds / max(p.calls, 1)}
            for s, e, tr in zip(C.SEGMENTS, est_len, true_len):
                row[f"r_{s}"] = float(e / tr)
            if k != "legacy":
                post = p.body.posterior()
                for name, s in (("upper_arm", "l_upper_arm"), ("forearm", "l_forearm"), ("thigh", "l_thigh"),
                                ("shin", "l_shin"), ("trunk", "trunk"), ("shoulder_line", "shoulder_line"),
                                ("pelvis_line", "pelvis_line"), ("neck", "neck"), ("ear_line", "ear_line")):
                    row[f"p_{s}"] = post[name][0] / float(true_len[C.SEGMENTS.index(s)])
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------- analysis
def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) if r.get(key, "") != "" else np.nan for r in rows])


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for est in C.ESTIMATORS:
        er = [r for r in rows if r["estimator"] == est]
        out[est] = {}
        for nk in NOISE_KEYS:
            nr = [r for r in er if r["noise"] == nk]
            if not nr:
                continue
            seg = {}
            cells: dict[tuple, list[dict]] = {}
            for r in nr:
                cells.setdefault((r["pitch"], r["distance"], r["stature"], r["profile"]), []).append(r)
            for s in C.SEGMENTS:
                v = col(nr, f"r_{s}")
                cell_bias = [np.nanmean(col(cr, f"r_{s}")) - 1.0 for cr in cells.values()]
                worst = max(cell_bias, key=abs)
                seg[s] = {"bias": float(np.nanmean(v) - 1.0), "sd": float(np.nanstd(v)),
                          "worst_cell_bias": float(worst),
                          "p01": float(np.nanpercentile(v, 1) - 1.0), "p99": float(np.nanpercentile(v, 99) - 1.0),
                          "p05": float(np.nanpercentile(v, 5) - 1.0), "p95": float(np.nanpercentile(v, 95) - 1.0),
                          "max_abs": float(np.nanmax(np.abs(v - 1.0)))}
                for factor, levels in (("pitch", PITCHES), ("distance", DISTANCES), ("profile", PROFILES),
                                       ("stature", STATURES)):
                    seg[s][f"by_{factor}"] = {str(lv): float(np.nanmean(col([r for r in nr if r[factor] == lv],
                                                                             f"r_{s}")) - 1.0) for lv in levels}
            stat_err = col(nr, "stature_est") / col(nr, "stature") - 1.0
            out[est][nk] = {"segments": seg, "n": len(nr), "stature_bias": float(np.nanmean(stat_err)),
                            "stature_sd": float(np.nanstd(stat_err)),
                            "versions_mean": float(np.nanmean(col(nr, "version"))),
                            "us_per_call_median": float(np.nanmedian(col(nr, "us_per_call")))}
    return out


def pct(v: float) -> str:
    return "-" if v != v else f"{100 * v:+.1f}"


def tables(summary: dict, n_seeds: int) -> str:
    L = ["# Body-scale length check (generated)", "",
         f"E2 join sequence (90 frames, 30 fps); {n_seeds} visitors per cell of pitch {PITCHES} deg x distance "
         f"{DISTANCES} m x stature {STATURES} m x proportions {PROFILES}. Ratio = estimated / true segment length of "
         "the published BodyScale. Bias and spread in % (pooled over all cells); worst cell = the cell (pitch x distance"
         " x stature x proportions) whose mean bias is largest in magnitude.", ""]
    segs = C.SEGMENTS
    for nk in NOISE_KEYS:
        if not any(summary.get(est, {}).get(nk) for est in C.ESTIMATORS):
            continue
        L.append(f"## Noise {C.NOISES[nk].label}")
        L.append("")
        L.append("| estimator | " + " | ".join(segs) + " |")
        L.append("|---|" + "---|" * len(segs))
        for est in C.ESTIMATORS:
            s = summary.get(est, {}).get(nk)
            if not s:
                continue
            cells = [f"{pct(s['segments'][g]['bias'])} +- {100 * s['segments'][g]['sd']:.1f}" for g in segs]
            L.append(f"| {est} bias +- SD | " + " | ".join(cells) + " |")
            cells = [pct(s["segments"][g]["worst_cell_bias"]) for g in segs]
            L.append(f"| {est} worst cell | " + " | ".join(cells) + " |")
            cells = [f"{pct(s['segments'][g]['p01'])}..{pct(s['segments'][g]['p99'])}" for g in segs]
            L.append(f"| {est} 1st..99th percentile | " + " | ".join(cells) + " |")
            cells = [f"{100 * s['segments'][g]['max_abs']:.1f}" for g in segs]
            L.append(f"| {est} largest error | " + " | ".join(cells) + " |")
        L.append("")
        for est in C.ESTIMATORS:
            s = summary.get(est, {}).get(nk)
            if s:
                L.append(f"- {est}: stature bias {pct(s['stature_bias'])} % (SD {100 * s['stature_sd']:.1f}), versions per "
                         f"visitor {s['versions_mean']:.1f}, observe() median {s['us_per_call_median']:.0f} us")
        L.append("")
    for factor, levels in (("pitch", PITCHES), ("distance", DISTANCES), ("profile", PROFILES), ("stature", STATURES)):
        for nk in ("0px", "5px"):
            if not any(summary.get(est, {}).get(nk) for est in C.ESTIMATORS):
                continue
            L.append(f"## Bias by {factor}, noise {C.NOISES[nk].label} (%)")
            L.append("")
            L.append("| estimator | " + factor + " | " + " | ".join(segs) + " |")
            L.append("|---|---|" + "---|" * len(segs))
            for est in ("legacy", "v2"):
                s = summary.get(est, {}).get(nk)
                if not s:
                    continue
                for lv in levels:
                    L.append(f"| {est} | {lv} | " + " | ".join(pct(s['segments'][g][f'by_{factor}'][str(lv)]) for g in segs)
                             + " |")
            L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--portrait", action="store_true", help="camera mounted sideways (frames rotated to 1080 x 1920)")
    ap.add_argument("--noises", default=",".join(NOISE_KEYS), help="noise levels, e.g. 0px,5px")
    ap.add_argument("--framed", action="store_true",
                    help="the product's framing: landmarks outside the image get 10 %% confidence (feet, legs close by)")
    args = ap.parse_args()
    C.set_low_priority()
    out_dir = C.RESULTS / ("length_check" + ("_quick" if args.quick else "") + ("_portrait" if args.portrait else "")
                           + ("_framed" if args.framed else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    pitches, dists, statures = (PITCHES, DISTANCES, STATURES) if not args.quick else ((0.0, 28.0), (1.5, 3.2), (1.10, 1.95))
    seeds = list(range(args.seeds if not args.quick else 1))
    noises = [n for n in args.noises.split(",") if n in NOISE_KEYS]
    tasks = [(p, d, s, pr, nk, seeds, args.portrait, args.framed)
             for p, d, s, pr, nk in itertools.product(pitches, dists, statures, PROFILES, noises)]
    t0 = time.time()
    rows: list[dict] = []
    if args.workers > 1:
        with mp.get_context("spawn").Pool(min(args.workers, 2)) as pool:
            for i, rr in enumerate(pool.imap_unordered(run_cell, tasks, chunksize=2)):
                rows.extend(rr)
                if (i + 1) % max(1, len(tasks) // 10) == 0:
                    print(f"  {i + 1}/{len(tasks)} cells, {time.time() - t0:.0f} s", flush=True)
    else:
        for i, task in enumerate(tasks):
            rows.extend(run_cell(task))
    rows.sort(key=lambda r: (r["noise"], r["pitch"], r["distance"], r["stature"], r["profile"], r["seed"], r["estimator"]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    summary["meta"] = {"seconds": round(time.time() - t0, 1), "n_rows": len(rows), "seeds_per_cell": len(seeds),
                       "provenance": C.provenance()}
    C.dump_json(out_dir / "summary.json", summary)
    md = tables(summary, len(seeds))
    if args.portrait:
        md = md.replace("(generated)", "(generated; camera mounted sideways: 1080 x 1920 portrait frames, same lens)", 1)
    if args.framed:
        md = md.replace("(generated", "(generated; product framing: landmarks outside the image at 10 % confidence", 1)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
