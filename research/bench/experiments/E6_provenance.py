"""Render the provenance of every E6 run (product-file and library hashes, mid-run changes) as markdown.

Writes ``research/results/experiments/E6/provenance.md``. Run after the experiments: ``python E6_provenance.py``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import json


def main() -> None:
    runs = sorted(p for p in C.RESULTS_DIR.glob("*/summary.json"))
    files: dict[str, dict[str, str]] = {}
    lib: dict[str, dict[str, str]] = {}
    lines = ["| run | started | ended | product files changed while it ran | library files changed while it ran |",
             "|---|---|---|---|---|"]
    for p in runs:
        s = json.loads(p.read_text(encoding="utf-8"))
        run = p.parent.name
        prov = s.get("provenance")
        used = s.get("posekiosk_sha256", {})
        if prov:
            start = prov.get("posekiosk_sha256_at_start", {})
            for f, h in used.items():
                files.setdefault(f, {})[run] = start.get(f) or h
            lines.append(f"| {run} | {prov['run_started']} | {prov['run_ended']} | "
                         f"{', '.join(prov['posekiosk_changed_during_run']) or 'none'} | "
                         f"{', '.join(prov['library_changed_during_run']) or 'none'} |")
        else:  # the first run predates the start snapshot: end-of-run hashes; times from its output file
            import time as _t

            for f, h in used.items():
                files.setdefault(f, {})[run + "*"] = h
            end = (p.parent / "trials.csv").stat().st_mtime
            start = end - float(s.get("timing_s", {}).get("simulation", 0.0))
            lines.append(f"| {run} | {_t.strftime('%Y-%m-%d %H:%M:%S', _t.localtime(start))} (from duration) | "
                         f"{_t.strftime('%Y-%m-%d %H:%M:%S', _t.localtime(end))} | no start snapshot; by modification "
                         "time: posekiosk/posekit/viewplan.py (23:17:52), posekiosk/app/games/wall.py (23:23:09) - see README 5 | none |")
        for row in s.get("library", []):
            lib.setdefault(row["file"], {})[run] = row["sha256"]
    out = ["### Runs", ""] + lines + ["", "### Product files imported (SHA-256 of the content that ran)", "",
                                      "Runs marked * predate the start-of-run snapshot: their hash is the end-of-run "
                                      "content (see the runs table for the two files edited during that run).", ""]
    out.append("| file | SHA-256 | runs |")
    out.append("|---|---|---|")
    for f in sorted(files):
        hashes = files[f]
        uniq = sorted(set(hashes.values()))
        for h in uniq:
            rr = sorted(r for r, x in hashes.items() if x == h)
            out.append(f"| `{f}` | `{h}` | {', '.join(rr) if len(uniq) > 1 else 'all'} |")
    out += ["", "### Library files read", "", "| file | SHA-256 | runs |", "|---|---|---|"]
    for f in sorted(lib):
        hashes = lib[f]
        uniq = sorted(set(hashes.values()))
        for h in uniq:
            rr = sorted(r for r, x in hashes.items() if x == h)
            out.append(f"| `{f}` | `{h}` | {', '.join(rr) if len(uniq) > 1 else 'all'} |")
    md = "\n".join(out)
    (C.RESULTS_DIR / "provenance.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
