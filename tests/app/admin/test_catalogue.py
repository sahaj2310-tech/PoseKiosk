"""The administrator's own text catalogues: both languages carry the same keys and placeholders, nothing silently
collides with the shared catalogues, and every literal text key the admin QML and Python code uses exists in Korean and
in English (a missing key would show up on screen as ``admin.something``)."""
from __future__ import annotations

import re
from pathlib import Path

from posekiosk.app.admin import I18N_DIR
from posekiosk.app.i18n import Catalogues, load_catalogue, placeholders

ADMIN = Path(__file__).resolve().parents[3] / "posekiosk" / "app" / "admin"
LANGS = ("ko", "en")
# "admin.x.y" anywhere in a string literal, plus keys of other namespaces handed to the translation helpers
ADMIN_KEY = re.compile(r"""["'](admin(?:\.[a-z0-9_]+)+)["']""")
OTHER_KEY = re.compile(r"""(?:\b(?:Adm\.tk?|I18n\.t|i18n\.t|tr)\(\s*|\bkey:\s*)["']([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+)["']""")


def _catalogue() -> Catalogues:
    cat = Catalogues()
    cat.add_directory(I18N_DIR)
    return cat


def test_both_languages_have_the_same_keys_and_placeholders():
    ko, en = load_catalogue("ko", I18N_DIR), load_catalogue("en", I18N_DIR)
    assert sorted(set(ko) ^ set(en)) == []
    assert all(key.startswith("admin.") for key in ko)
    for key in ko:
        assert ko[key].strip() and en[key].strip(), key
        assert placeholders(ko[key]) == placeholders(en[key]), (key, ko[key], en[key])


def test_no_key_collides_with_a_different_shared_text():
    shared = Catalogues()
    for lang in LANGS:
        own = load_catalogue(lang, I18N_DIR)
        clashes = [k for k, text in own.items() if k in shared.tables[lang] and shared.tables[lang][k] != text]
        assert clashes == [], (lang, clashes)


def test_every_literal_key_in_the_code_exists_in_both_languages():
    cat = _catalogue()
    sources = sorted(ADMIN.rglob("*.qml")) + sorted(p for p in ADMIN.rglob("*.py") if "__pycache__" not in p.parts)
    used: set[tuple[str, str]] = set()
    for path in sources:
        text = path.read_text(encoding="utf-8")
        used.update((path.name, key) for key in ADMIN_KEY.findall(text))
        used.update((path.name, key) for key in OTHER_KEY.findall(text))
    assert len(used) > 300  # the scan works
    missing = sorted((name, key) for name, key in used
                     if not all(key in cat.tables[lang] for lang in LANGS))
    assert missing == []


def test_every_composed_key_exists_in_both_languages():
    """Keys built at run time ("admin.calib.note." + code ...) for every value their domain can take."""
    from posekiosk.app.admin import calibration, courses, data, settings, zone
    from posekiosk.app.admin.models import CAMERA_FIELDS
    from posekiosk.core.security import REASONS
    from posekiosk.data.reports import KPI_TARGETS
    from posekiosk.posekit.schema import CATEGORIES, FACINGS, SIDES

    def codes(module, pattern: str) -> set[str]:
        found = set(re.findall(pattern, Path(module.__file__).read_text(encoding="utf-8")))
        assert found, (module.__name__, pattern)
        return found

    keys: set[str] = set()
    keys |= {f"admin.calib.note.{c}" for c in codes(calibration, r'note\("([a-z_]+)"')}
    keys |= {f"admin.calib.err.{n}" for n in ("not_collecting", *calibration.KNOWN_LIMITS)}
    keys |= {f"admin.calib.guide.{s}" for s in (*calibration.STEPS, "ready")}
    keys |= {f"admin.calib.verdict.{v}" for v in ("good", "usable", "poor", "failed")}
    keys |= {f"admin.courses.issue.{c}" for c in codes(courses, r'add\("([a-z_]+)"') | {"duel_small", "wall_small"}}
    keys |= {f"admin.courses.source.{s}" for s in ("user", "builtin", "derived", "new")}
    keys |= {f"admin.pin.problem.{r}" for r in REASONS if r not in ("ok", "wrong_pin", "locked", "not_saved")}
    keys |= {f"admin.zone.issue.{c}" for c in ("invalid", "x_limit", "d_limit", "too_narrow", "too_shallow")}
    keys |= {f"admin.zone.warn.{c}" for c in ("outside_view", "too_near", "very_wide")}
    assert set(zone.issues(zone.Zone(-9, 9, 0.1, 0.2))) <= {k.rsplit(".", 1)[1] for k in keys if ".zone.issue." in k}
    assert set(data.KPI_ORDER) <= set(KPI_TARGETS)  # the page shows the report's KPIs (not its 10 fps floor)
    keys |= {f"admin.data.kpi.{k}" for k in data.KPI_ORDER}
    keys |= {f"admin.data.basis.{k}" for k in data.KPI_ORDER}
    keys |= {f"admin.data.status.{s}" for s in data.STATUS_MAP.values()}
    keys |= {f"admin.data.table.{t}" for t in ("session", "attempt", "survey", "perf_sample")}
    keys |= {f"admin.cat.{c}" for c in CATEGORIES}
    keys |= {f"admin.lib.facing.{f}" for f in FACINGS}
    keys |= {f"admin.lib.sides.{s}" for s in SIDES}
    keys |= {f"admin.set.lang.{lang}" for lang in LANGS}
    for spec in settings.SPECS:
        keys |= {spec.label_key, spec.desc_key}
    keys |= {f"admin.diag.cam.{f}" for f in (*CAMERA_FIELDS, "ok_yes", "ok_no", "none")}
    keys |= {f"admin.diag.store_state.{s}" for s in ("idle", "open", "closed", "locked", "unavailable")}
    keys |= {f"admin.diag.path.{p}" for p in ("data_root", "config_file", "database_file", "log_dir",
                                              "user_library_dir", "recordings_dir", "exports_dir")}
    keys |= {f"admin.diag.sys.{s}" for s in ("python", "qt", "os")}
    cat = _catalogue()
    missing = sorted(k for k in keys if not all(k in cat.tables[lang] for lang in LANGS))
    assert missing == []
