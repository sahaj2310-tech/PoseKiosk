"""Side-by-side comparison of generated markdown tables: a first run's tables against a re-run's (no simulation).

Every table of the re-run file is matched to the table of the original file under the same heading (and at the same
position under it); rows are matched by their first cell (in order of occurrence when a first cell repeats) and
columns by their header. Each cell of the output reads ``original -> final`` when the two differ and stays as it is
when they agree; rows or columns present in one file only are marked. Used for the final re-run (4f5ab85) of the
patent experiments: ``research/results/experiments/<E>/final_4f5ab85/comparison/``.

    python research/bench/experiments/final_compare.py ORIGINAL.md FINAL.md OUT.md [--title TEXT]
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

ARROW = " -> "


def parse(path: Path) -> list[tuple[str, int, list[str], list[list[str]]]]:
    """Tables of a markdown file: (heading, index under that heading, header, rows)."""
    out = []
    heading = "(top)"
    count: dict[str, int] = defaultdict(int)
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^#+ ", ln):
            heading = ln.lstrip("#").strip()
            i += 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = _cells(ln)
            rows = []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                r = _cells(lines[i])
                if len(r) > len(header):  # a '|' inside the first cell (e.g. "|sin tilt|"): rejoin it
                    extra = len(r) - len(header)
                    raw = _cells(lines[i], strip=False)
                    r = ["|".join(raw[:extra + 1]).strip()] + r[extra + 1:]
                rows.append(r)
                i += 1
            out.append((heading, count[heading], header, rows))
            count[heading] += 1
            continue
        i += 1
    return out


def _cells(line: str, strip: bool = True) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")] if strip else s.split("|")


def _keyed(rows: list[list[str]]) -> dict[tuple[str, int], list[str]]:
    seen: dict[str, int] = defaultdict(int)
    out = {}
    for r in rows:
        k = r[0] if r else ""
        out[(k, seen[k])] = r
        seen[k] += 1
    return out


def merge(orig: list, final: list) -> tuple[list[str], int, int]:
    """Markdown lines of the merged tables, number of cells compared and number that differ."""
    by_key = {(h, k): (hd, rows) for h, k, hd, rows in orig}
    lines: list[str] = []
    n_cells = n_diff = 0
    last_heading = None
    for h, k, hd, rows in final:
        if h != last_heading:
            lines += ["", f"### {h}", ""]
            last_heading = h
        o = by_key.get((h, k))
        if o is None:
            lines += ["*(table not in the original)*", ""]
            lines += ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
            lines += ["| " + " | ".join(r) + " |" for r in rows]
            lines.append("")
            continue
        ohd, orows = o
        col_o = {c: j for j, c in enumerate(ohd)}
        okey = _keyed(orows)
        fkey = _keyed(rows)
        out_rows = []
        for key, r in fkey.items():
            orow = okey.get(key)
            cells = []
            for j, c in enumerate(hd):
                v = r[j] if j < len(r) else ""
                if j == 0:
                    cells.append(v if orow is not None else f"{v} *(new)*")
                    continue
                if orow is None or c not in col_o or col_o[c] >= len(orow):
                    cells.append(v)
                    continue
                ov = orow[col_o[c]]
                n_cells += 1
                if ov == v:
                    cells.append(v)
                else:
                    n_diff += 1
                    cells.append(f"{ov}{ARROW}{v}")
            out_rows.append(cells)
        for key, orow in okey.items():
            if key not in fkey:
                out_rows.append([f"{orow[0]} *(gone)*"] + [""] * (len(hd) - 1))
        extra = [c for c in ohd if c not in hd]
        lines += ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
        lines += ["| " + " | ".join(r) + " |" for r in out_rows]
        if extra:
            lines.append(f"\n*(columns only in the original: {', '.join(extra)})*")
        lines.append("")
    gone = [(h, k) for h, k, _, _ in orig if (h, k) not in {(a, b) for a, b, _, _ in final}]
    if gone:
        lines += ["", "### Tables only in the original", ""] + [f"* {h} (table {k + 1})" for h, k in gone]
    return lines, n_cells, n_diff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("original", type=Path)
    ap.add_argument("final", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    body, n, d = merge(parse(a.original), parse(a.final))
    root = Path(__file__).resolve().parents[3]

    def rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return str(p)
    head = [f"# {a.title or 'Comparison'}", "",
            f"Original: `{rel(a.original)}`; final: `{rel(a.final)}`. Cells read `original{ARROW}final` where they "
            f"differ ({d} of {n} matched cells). Generated by `research/bench/experiments/final_compare.py`.", ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    print(f"{a.out}: {d} of {n} cells differ")


if __name__ == "__main__":
    main()
