"""SHA-256 manifest of research/results/body_scale_v2 (the convention of research/results/experiments).

Files over 1 MB stay on this PC: they are listed in that folder's .gitignore, and their hashes in MANIFEST.sha256 fix
their content at the commit. Run after compare.py.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

RES = Path(__file__).resolve().parents[3] / "research" / "results" / "body_scale_v2"
LIMIT = 1 << 20


def main() -> None:
    files = sorted(p for p in RES.rglob("*") if p.is_file() and p.name not in ("MANIFEST.sha256", ".gitignore"))
    lines = [f"# SHA-256 manifest of research/results/body_scale_v2, written {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
             "# Files over 1 MB stay on this PC and are not in git; their hashes here fix their content at this commit.",
             "# sha256  bytes  path"]
    big = []
    for p in files:
        rel = p.relative_to(RES).as_posix()
        data = p.read_bytes()
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {len(data)}  {rel}")
        if len(data) > LIMIT:
            big.append("/" + rel)
    (RES / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RES / ".gitignore").write_text("# raw data over 1 MB: kept locally, hashed in MANIFEST.sha256\n" + "\n".join(big) + "\n",
                                    encoding="utf-8")
    print(f"{len(files)} files, {len(big)} over 1 MB ignored")


if __name__ == "__main__":
    main()
