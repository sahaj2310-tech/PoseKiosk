"""Render the provenance appendix of the E4 / E5 lab records from their run_info.json (no simulation).

Replaces the line ``<!-- PROVENANCE -->`` in ``research/results/experiments/<E4|E5>/README.md`` with: run times, the
library check, the exercise files used with SHA-256, every ``posekiosk`` source file loaded with SHA-256, the harness
files with SHA-256, the environment and the harness self-check. Re-running replaces the previous appendix.

Usage::

    python research\\bench\\experiments\\E4E5_records.py
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "2"
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "research" / "results" / "patent"
START = "<!-- PROVENANCE -->"
END = "<!-- /PROVENANCE -->"


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render(info: dict) -> str:
    lines = [START, "", "## Appendix - provenance (generated from run_info.json by E4E5_records.py)", ""]
    lines += [f"* Run started {info['started']}, finished {info['finished']} (local time); simulation "
              f"{info['simulation_seconds']} s, total {info['total_seconds']} s; quick mode: {info['quick']}.",
              f"* Library freshness check before the run: {json.dumps(info['library_wait'])}. Files changed during "
              f"the run: {info['library_changed_during_run'] or 'none'}.",
              f"* Harness self-check (noise-free, neck_side_tilt, camera P20_20): "
              f"{json.dumps({k: round(v, 4) for k, v in info.get('harness_self_check', {}).items()})}"]
    if "posekiosk_changed_during_run" in info:
        ch = info["posekiosk_changed_during_run"]
        lines.append("* posekiosk hashes below were taken after the imports, before the simulation (the code executed). "
                     "Compared with a second snapshot at the end of the run, files changed during the run: "
                     + ("none." if not ch else "; ".join(f"{c['file']} ({c['change']})" for c in ch)))
    else:
        lines.append("* posekiosk hashes below were taken at the end of the run (this run predates the start/end "
                     "snapshot). See the README body for the check of file modification times.")
    if info.get("reanalysed"):
        for r in info["reanalysed"]:
            lines.append(f"* Analysis re-run at {r['at']}: {r['note']}; harness then "
                         f"{json.dumps(r['harness_sha256'])}")
    lines.append("")
    env = info["environment"]
    lines += ["### Environment", "", table(["item", "value"], [[k, str(v).replace("|", "/")] for k, v in env.items()]),
              ""]
    lines += ["### Exercise files used (library/)", ""]
    lines.append(table(["exercise id", "file", "SHA-256"],
                       [[e["id"], e["file"], e["sha256"]] for e in info["exercises_used"]]))
    lines += ["", "State of every file in library/ at the start of the run:", ""]
    lines.append(table(["file", "bytes", "modified", "SHA-256"],
                       [[f["file"], f["bytes"], f["mtime"], f["sha256"]] for f in info["library_files_before"]]))
    lines += ["", "### posekiosk source files loaded by the run", ""]
    lines.append(table(["file", "SHA-256"], [[k, v] for k, v in info["posekiosk_sha256"].items()]))
    lines += ["", "### Harness files", ""]
    lines.append(table(["file", "SHA-256"], [[k, v] for k, v in info["harness_sha256"].items()]))
    lines += ["", "### Cameras", ""]
    lines.append(table(["name", "model"], [[k, json.dumps(v)] for k, v in info["cameras"].items()]))
    lines += ["", "### Parameters", "", "```json", json.dumps(info["parameters"], indent=1), "```", "", END]
    return "\n".join(lines)


def main() -> None:
    for exp in ("E4", "E5"):
        d = RES / exp
        info_p, readme = d / "run_info.json", d / "README.md"
        if not info_p.exists() or not readme.exists():
            print(f"{exp}: missing run_info.json or README.md, skipped")
            continue
        info = json.loads(info_p.read_text(encoding="utf-8"))
        text = readme.read_text(encoding="utf-8")
        block = render(info)
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            text = head + block + tail
        elif START in text:
            text = text.replace(START, block)
        else:
            text = text.rstrip() + "\n\n" + block + "\n"
        readme.write_text(text, encoding="utf-8")
        print(f"{exp}: provenance appendix written")


if __name__ == "__main__":
    main()
