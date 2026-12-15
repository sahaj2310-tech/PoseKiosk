"""Source and documentation text is clean UTF-8: no mojibake of UTF-8 punctuation read as cp1252.

(Scoring v2 review round 2: an edit through a cp1252 round trip turned the arrow of posekiosk/scoring/grade.py's module
docstring, "baseline→goal", into "baselineâ†’goal".)
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: UTF-8 bytes of common punctuation (→ – — ’ “ ” ° …) decoded as cp1252 begin with these.
MOJIBAKE = ("â†", "â€", "Â°", "â\u0080")
FILES = sorted(p for d in ("posekiosk", "docs", "library") for p in (ROOT / d).rglob("*")
               if p.suffix in (".py", ".md", ".json", ".qml") and p.is_file())


@pytest.mark.parametrize("path", FILES, ids=[str(p.relative_to(ROOT)) for p in FILES])
def test_text_is_clean_utf8(path: Path):
    text = path.read_text(encoding="utf-8")
    assert not text.startswith("﻿"), "byte-order mark"
    bad = [m for m in MOJIBAKE if m in text]
    assert not bad, f"mojibake {bad!r}"
