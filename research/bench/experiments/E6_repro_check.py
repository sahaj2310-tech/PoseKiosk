"""Reproducibility check of the main E6 wall run against the code as it stands now.

Run first ``python E6_wall.py --variant main --visitors 3 --tag main_repro`` (a seed-matched subset: visitors 0-2 of
every cell, all POSEKIOSK arms on visitors 0 and 2, as in the main run), then this script. It compares every field of
those trials with the same trials of ``wall_main/trials.csv`` and writes ``repro_check.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import csv
import json


def main() -> None:
    main_rows = {(r["visitor"], r["kind"]): r for r in csv.DictReader(open(C.RESULTS_DIR / "wall_main" / "trials.csv", encoding="utf-8"))}
    rep = list(csv.DictReader(open(C.RESULTS_DIR / "wall_main_repro" / "trials.csv", encoding="utf-8")))
    n_same = 0
    diffs = []
    max_abs = 0.0
    for r in rep:
        m = main_rows.get((r["visitor"], r["kind"]))
        if m is None:
            diffs.append(f"missing in main: {r['visitor']} {r['kind']}")
            continue
        same = True
        for k, v in r.items():
            if k not in m:
                continue
            if v != m[k]:
                try:
                    d = abs(float(v) - float(m[k]))
                    max_abs = max(max_abs, d)
                    if d > 0:
                        same = False
                        diffs.append(f"{r['visitor']} {r['kind']} {k}: main {m[k]} now {v}")
                except ValueError:
                    same = False
                    diffs.append(f"{r['visitor']} {r['kind']} {k}: main {m[k]!r} now {v!r}")
        n_same += same
    s = json.loads((C.RESULTS_DIR / "wall_main_repro" / "summary.json").read_text(encoding="utf-8"))
    prov = s.get("provenance", {})
    md = (f"Seed-matched re-run of {len(rep)} main-run trials with the code at {prov.get('run_started', '?')}: "
          f"{n_same} identical in every field, largest numeric difference {max_abs:.3g}.\n\n"
          + ("Differences:\n\n" + "\n".join(f"- {d}" for d in diffs[:50]) if diffs else "No differences.") + "\n")
    (C.RESULTS_DIR / "repro_check.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
