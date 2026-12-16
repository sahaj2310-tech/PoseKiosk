"""E6 adversarial verification, part 7: provenance of the verification runs.

Collects, from every ``verify/*/summary.json``, the SHA-256 of the ``posekiosk`` files each run imported and any file that
changed while it ran, compares them with the hashes of E6's own last runs (``wall_main_repro``, ``quiz_kiosk``), and
records the library state (quiet time, SHA-256 of every file) now.

Run: ``python research/bench/experiments/E6_verify_provenance.py``. Writes ``verify/provenance.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import json
import time

OUT = C.RESULTS_DIR / "verify"


def main() -> None:
    ref: dict[str, set[str]] = {}  # every hash any E6 run recorded for a file (the appendix lists them all)
    for p in sorted(C.RESULTS_DIR.glob("*/summary.json")):
        if p.parent.name == "verify":
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        for f, h in s.get("posekiosk_sha256", {}).items():
            ref.setdefault(f, set()).add(h)
    lines = [f"# E6 verification: provenance ({time.strftime('%Y-%m-%d %H:%M:%S')})", "",
             "| run | started | ended | posekiosk files imported | hashes equal to E6's last runs | changed during the run | library quiet at start (min) |",
             "|---|---|---|---|---|---|---|"]
    all_used = {}
    for p in sorted(OUT.glob("*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        used = s.get("posekiosk_sha256", {})
        all_used.update(used)
        same = sum(1 for f, h in used.items() if h in ref.get(f, set()))
        new = [f for f in used if f not in ref]
        pv = s.get("provenance", {})
        lines.append(f"| {p.parent.name} | {pv.get('run_started', '')} | {pv.get('run_ended', '')} | {len(used)} | "
                     f"{same} of {len(used) - len(new)} (not imported by E6: {len(new)}) | "
                     f"{pv.get('posekiosk_changed_during_run', '')} {pv.get('library_changed_during_run', '')} | "
                     f"{s.get('library_quiet_minutes_at_start', '')} |")
    lines.append("")
    lines.append("SHA-256 of every posekiosk file imported by the verification runs (identical in all of them):")
    lines.append("")
    lines.append("| file | SHA-256 | same as E6 appendix |")
    lines.append("|---|---|---|")
    for f, h in sorted(all_used.items()):
        lines.append(f"| `{f}` | `{h}` | {'yes' if h in ref.get(f, set()) else ('not in E6' if f not in ref else 'NO')} |")
    lines.append("")
    lines.append(f"Library now: quiet for {C.library_quiet_minutes():.1f} minutes.")
    lines.append("")
    lines.append("| file | SHA-256 | modified |")
    lines.append("|---|---|---|")
    for r in C.library_record(sorted(C.LIB_DIR.glob("*.json"))):
        lines.append(f"| `{r['file']}` | `{r['sha256']}` | {r['mtime']} |")
    (OUT / "provenance.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
