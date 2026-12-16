"""E1 verification (adversarial review, 2026-11-14 record): reproducibility of E1 from its own scripts.

Runs the *unmodified* E1 scripts in-process with their output folder redirected to
``research/results/experiments/E1/verification/repro/`` (module attribute ``OUT``; the original result files are never
touched), then compares:

1. ``--quick`` of E1_viewplan.py and E1_grading.py against the stored E1 ``*/quick/`` outputs (every CSV / JSON data
   file byte for byte, timing fields excluded);
2. the *full* Part 1-2 grid (E1_viewplan.py, about 2.5 min) against the published viewplan outputs;
3. a *reduced full* Part 3 configuration (E1_grading.py --n 30 --n-sens 10 --boot 200): every raw scored observation
   (camera, variant, path, exercise, slot, cond, pose, visitor) is looked up in the published raw file - with the
   same seeds the first visitors must reproduce exactly;
4. Part 1 counts quoted in the README recomputed from the published grid CSV (246/1296, 9/18, 702/702, distinct
   kiosk recommendations, warnings), plus how many of the 246 differences are larger than one grid step or fall
   outside the kiosk plan's own acceptable range.

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_verify_repro.py [--quick]   (--quick: steps 1 and 4 only)
"""
from __future__ import annotations

import ctypes
import os

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import E1_common as C  # noqa: E402
import E1_grading as G  # noqa: E402
import E1_viewplan as VP  # noqa: E402

E1 = C.RESULTS_DIR
OUT = E1 / "verification" / "repro"


def read_csv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def same_file(a: Path, b: Path) -> bool:
    if a.suffix == ".gz":
        with gzip.open(a, "rb") as fa, gzip.open(b, "rb") as fb:
            return fa.read() == fb.read()
    return a.read_bytes() == b.read_bytes()


def compare_dirs(new: Path, old: Path, names: list[str]) -> dict:
    res = {}
    for nm in names:
        a, b = new / nm, old / nm
        if not a.exists() or not b.exists():
            res[nm] = "missing"
            continue
        res[nm] = "identical" if same_file(a, b) else "DIFFERENT"
    return res


def run_main(module, out_dir: Path, argv: list[str]) -> float:
    t0 = time.time()
    module.OUT = out_dir
    saved = sys.argv
    sys.argv = [module.__file__] + argv
    try:
        rc = module.main()
    finally:
        sys.argv = saved
    if rc:
        raise RuntimeError(f"{module.__name__} returned {rc}")
    return time.time() - t0


def raw_index(path: Path) -> dict:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        ix = {k: i for i, k in enumerate(hdr)}
        for r in rd:
            key = tuple(r[ix[k]] for k in ("camera", "variant", "path", "exercise", "slot", "cond", "pose", "visitor"))
            out[key] = (r[ix["score"]], r[ix["coverage"]], r[ix["achievement"]], r[ix["psi_true_deg"]])
    return out


def part1_counts() -> dict:
    rows = [r for r in read_csv(E1 / "viewplan" / "E1_viewplan_grid.csv") if r["ablation"] == "full"]
    by = {(r["camera"], r["exercise"]): r for r in rows}
    exs = sorted({r["exercise"] for r in rows})
    kiosk = sorted({r["camera"] for r in rows if r["kind"] == "kiosk"})
    out: dict = {}
    n_diff = n_diff_gt15 = n_out_range = 0
    ex_diff = set()
    for cam in kiosk:
        r0 = by[(cam, exs[0])]
        lvl = f"level_h1.3_p0_f{float(r0['hfov_deg']):.0f}_d{float(r0['dist_m']):.1f}"
        for ex in exs:
            rk, rl = by[(cam, ex)], by[(lvl, ex)]
            a, b = float(rk["rec_deg"]), float(rl["rec_deg"])
            d = C.ang_diff_deg(a, b)
            if d > 1.0:
                n_diff += 1
                ex_diff.add(ex)
                if d > 15.0 + 1e-6:
                    n_diff_gt15 += 1
                lo, hi = float(rk["range_lo_deg"]), float(rk["range_hi_deg"])
                if not any(lo - 1e-6 <= b + k <= hi + 1e-6 for k in (-360.0, 0.0, 360.0)):
                    n_out_range += 1
    out["kiosk_pairs_rec_ne_level"] = n_diff
    out["kiosk_pairs_total"] = len(kiosk) * len(exs)
    out["exercises_with_any_difference"] = len(ex_diff)
    out["pairs_differing_by_more_than_15deg"] = n_diff_gt15
    out["pairs_where_level_rec_outside_kiosk_acceptable_range"] = n_out_range
    # unique (mounting, exercise) pairs: the lens never matters, so the 1296 count each mounting twice
    out["unique_mounting_pairs_differing"] = n_diff // 2
    # distinct recs within the kiosk grid
    vary = {ex: sorted({float(by[(c, ex)]["rec_deg"]) for c in kiosk}) for ex in exs}
    out["exercises_whose_rec_varies_over_kiosk_grid"] = sorted(ex for ex, v in vary.items() if len(v) > 1)
    big = []
    for ex, v in vary.items():
        if len(v) > 1:
            span = max(C.ang_diff_deg(a, b) for a in v for b in v)
            big.append((ex, span))
    out["span_of_kiosk_recs_deg"] = dict(big)
    # lens
    same = tot = 0
    for r in rows:
        if float(r["hfov_deg"]) == 70.0:
            twin = r["camera"].replace("_f70_", "_f90_")
            tot += 1
            same += int(C.ang_diff_deg(float(r["rec_deg"]), float(by[(twin, r["exercise"])]["rec_deg"])) < 1.0)
    out["lens_same"] = f"{same}/{tot}"
    # warnings
    warn = defaultdict(lambda: [0, 0])
    for r in rows:
        if "indistinguishable" in r["warnings"]:
            warn[r["exercise"]][0 if r["kind"] == "kiosk" else 1] += 1
    out["indistinguishable_warning_kiosk_level"] = {k: f"{v[0]}/72 kiosk, {v[1]}/6 level" for k, v in warn.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rep: dict = {"date_run": time.strftime("%Y-%m-%d %H:%M:%S")}
    rep["part1_counts_from_published_csv"] = part1_counts()
    print(json.dumps(rep["part1_counts_from_published_csv"], indent=1), flush=True)

    # 1. quick runs vs stored quick outputs
    t = run_main(VP, OUT / "viewplan", ["--quick"])
    rep["quick_viewplan_s"] = round(t, 1)
    rep["quick_viewplan_vs_stored"] = compare_dirs(OUT / "viewplan" / "quick", E1 / "viewplan" / "quick",
                                                   ["E1_viewplan_grid.csv", "E1_plane_rule.csv", "E1_omega_curves.json",
                                                    "E1_exercise_summary.json", "E1_viewplan_summary.md"])
    t = run_main(G, OUT / "grading", ["--quick"])
    rep["quick_grading_s"] = round(t, 1)
    rep["quick_grading_vs_stored"] = compare_dirs(OUT / "grading" / "quick", E1 / "grading" / "quick",
                                                  ["E1_grading_raw.csv.gz", "E1_grading_by_exercise.csv",
                                                   "E1_grading_pooled.csv", "E1_grading_differences.csv",
                                                   "E1_grading_by_side.csv", "E1_heading_conditions_main.csv"])
    print(rep["quick_viewplan_vs_stored"], rep["quick_grading_vs_stored"], flush=True)

    if not args.quick:
        # 2. full Part 1-2
        t = run_main(VP, OUT / "viewplan_full", [])
        rep["full_viewplan_s"] = round(t, 1)
        rep["full_viewplan_vs_published"] = compare_dirs(OUT / "viewplan_full", E1 / "viewplan",
                                                         ["E1_viewplan_grid.csv", "E1_plane_rule.csv",
                                                          "E1_omega_curves.json", "E1_exercise_summary.json",
                                                          "E1_viewplan_summary.md"])
        print(rep["full_viewplan_vs_published"], flush=True)
        # 3. reduced full Part 3
        t = run_main(G, OUT / "grading_reduced", ["--n", "30", "--n-sens", "10", "--boot", "200"])
        rep["reduced_grading_s"] = round(t, 1)
        new = raw_index(OUT / "grading_reduced" / "E1_grading_raw.csv.gz")
        old = raw_index(E1 / "grading" / "E1_grading_raw.csv.gz")
        miss = sum(1 for k in new if k not in old)
        diff = [(k, new[k], old[k]) for k in new if k in old and new[k] != old[k]]
        rep["reduced_raw_rows"] = len(new)
        rep["reduced_rows_missing_in_published"] = miss
        rep["reduced_rows_differing_from_published"] = len(diff)
        rep["reduced_first_differences"] = [str(x) for x in diff[:10]]
        by_key = defaultdict(lambda: [0, 0])
        for k in new:
            by_key[(k[1], k[2])][0] += 1
            if k in old and new[k] == old[k]:
                by_key[(k[1], k[2])][1] += 1
        rep["reduced_identical_by_variant_path"] = {f"{a}/{b}": f"{v[1]}/{v[0]}" for (a, b), v in by_key.items()}
        print({k: rep[k] for k in ("reduced_raw_rows", "reduced_rows_missing_in_published",
                                   "reduced_rows_differing_from_published")}, flush=True)
    rep["posekiosk_sha256"] = C.posekiosk_file_hashes()
    rep["harness_sha256"] = C.file_hashes([Path(__file__), Path(C.__file__), Path(G.__file__), Path(VP.__file__)])
    rep["runtime_s"] = round(time.time() - t_start, 1)
    C.write_json(OUT / ("repro_quick.json" if args.quick else "repro_summary.json"), rep)
    print(f"done in {time.time() - t_start:.0f} s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
