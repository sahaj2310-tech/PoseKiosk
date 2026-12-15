"""The documents name the vault folders vault_sync.ps1 really writes: the kiosk data root is copied to
``files\\data-root\\data-root`` (``files\\data-root`` is the parent of every data root copied), superseded copies sit
below the name of their copy, database snapshots below ``project`` / ``data-root`` (scripts/README.md section 10,
docs/HANDOVER.md 5.7)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8-sig")


def test_the_sync_script_writes_the_data_root_one_folder_down():
    script = _read("scripts/vault_sync.ps1")
    assert "DataCopy = (Join-Path $VaultRoot 'files\\data-root')" in script
    assert "$label = if ($i -eq 1) { 'data-root' } else { 'data-root-' + $i }" in script
    assert "Sync-Tree $d.Label $d.Path (Join-Path $script:P.DataCopy $d.Label)" in script
    assert "$supRoot = Join-Path $script:P.Superseded" in script and "+ '\\' + $Label)" in script
    assert "$dest = Join-Path (Join-Path $dayDir $db.Label) $rel" in script and "Label = 'project'" in script


def test_the_documents_name_the_folders_the_script_writes():
    readme = _read("scripts/README.md")
    for doc in (readme, _read("docs/HANDOVER.md"), _read("docs/HANDOVER.ko.md")):
        assert "files\\data-root\\data-root" in doc
    assert "| `files\\data-root` |" not in readme  # the old row: the copy is one folder further down
    assert readme.count("| `files\\data-root\\data-root` |") == 2  # Korean and English tables
    assert readme.count("files\\superseded\\<") >= 2 and "\\<working-tree or data-root>`" in readme
    assert "`db\\<date>\\<time>\\<project or data-root>`" in readme
