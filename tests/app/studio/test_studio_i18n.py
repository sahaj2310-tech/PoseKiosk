"""The Pose Studio's catalogues (``posekiosk/app/studio/i18n``): well-formed, Korean and English identical in keys, and
complete for every key the package's QML, JavaScript and Python use - literally or by family (handles, joints,
angles, segments, landmarks, categories, facings, presets, snap targets, warnings ...)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from posekiosk.app.i18n import flatten
from posekiosk.app.studio import I18N_DIR, PACKAGE_DIR, manipulate, presets
from posekiosk.core.skeleton_def import CONTACT_CANDIDATES, SEGMENT_NAMES
from posekiosk.kinematics.anatomy import ANGLE_NAMES
from posekiosk.posekit.schema import CATEGORIES, FACINGS

_KEY = re.compile(r"""["'](studio\.[A-Za-z0-9_.]+)["']""")
_PREFIX = re.compile(r"""["'](studio\.[A-Za-z0-9_.]+\.)["']\s*\+""")


def _load(lang: str) -> dict[str, str]:
    def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        keys = [k for k, _ in pairs]
        dupes = {k for k in keys if keys.count(k) > 1}
        assert not dupes, f"{lang}.json repeats keys {sorted(dupes)} in one object (json keeps only the last)"
        return dict(pairs)

    text = (I18N_DIR / f"{lang}.json").read_text(encoding="utf-8")
    return flatten(json.loads(text, object_pairs_hook=no_duplicates))


KO = _load("ko")
EN = _load("en")


def _sources() -> list[Path]:
    return sorted(p for p in PACKAGE_DIR.rglob("*") if p.suffix in (".qml", ".js", ".py") and "__pycache__" not in p.parts)


def test_languages_have_the_same_keys_and_no_empty_texts() -> None:
    assert set(KO) == set(EN), (sorted(set(KO) - set(EN)), sorted(set(EN) - set(KO)))
    assert all(v.strip() for v in KO.values()) and all(v.strip() for v in EN.values())
    assert all(k.startswith("studio.") for k in KO)


def test_every_literal_key_exists() -> None:
    missing: dict[str, list[str]] = {}
    for path in _sources():
        for key in _KEY.findall(path.read_text(encoding="utf-8")):
            if key.endswith((".", "_", ".js")):  # a family prefix (checked below) or the studio.js import
                continue
            if key not in KO:
                missing.setdefault(key, []).append(path.name)
    assert not missing, missing


def test_every_key_prefix_is_a_family_in_the_catalogue() -> None:
    for path in _sources():
        for prefix in _PREFIX.findall(path.read_text(encoding="utf-8")):
            assert any(k.startswith(prefix) for k in KO), f"{path.name}: no keys under {prefix!r}"


@pytest.mark.parametrize("family,names", [
    ("studio.handle.", manipulate.HANDLES),
    ("studio.joint.", sorted({j for js in manipulate.PANEL_JOINTS.values() for j in js})),
    ("studio.angle.", sorted({a for js in manipulate.PANEL_JOINTS.values() for j in js for a in ANGLE_NAMES[j]})),
    ("studio.segment.", SEGMENT_NAMES),
    ("studio.landmark.", sorted({n for pair in CONTACT_CANDIDATES for n in pair} | set(manipulate.LANDMARK_HANDLE))),
    ("studio.category.", CATEGORIES),
    ("studio.facing.", FACINGS),
    ("studio.preset.", presets.PRESET_IDS),
    ("studio.snap.", manipulate.SNAP_TARGETS),
    ("studio.view.", ("front", "side", "three_quarter", "top")),
    ("studio.home.template.", tuple(presets.TEMPLATE_IDS) + tuple(f"{t}_sub" for t in presets.TEMPLATE_IDS)),
    ("studio.save.cue.", ("start", "hold", "switch", "safety")),
    ("studio.capture.done_", ("good", "ok", "poor")),
    ("studio.photo.done_", ("good", "ok", "poor")),
    ("studio.photo.folder.", ("pictures", "downloads", "folder1", "folder2", "folder3")),
    ("studio.warn.", ("no_motion", "indistinguishable", "indistinguishable_hidden", "hidden", "joint_limit", "balance",
                      "facing_poor", "no_visibility_model")),
])
def test_families_are_complete(family: str, names) -> None:
    missing = [n for n in names if f"{family}{n}" not in KO]
    assert not missing, f"{family}: {missing}"


def test_templates_fill_their_placeholders() -> None:
    from posekiosk.app.i18n import render

    args = {"pose": "X", "parts": "Y", "facing": "Z", "best": "W", "n": 2, "total": 3, "s": 1.5, "deg": 45,
            "once": 7.5, "name": "N", "part": "P", "score": 88, "i": 1, "r": 0, "t": 2, "a": "A", "b": "B",
            "date": "2026-11-15 09:30", "q": "80%", "seconds": 12, "what": "W", "kind": "K"}
    for table in (KO, EN):
        for key, text in table.items():
            out = render(text, args)
            assert "{" not in out, f"{key}: {out}"
