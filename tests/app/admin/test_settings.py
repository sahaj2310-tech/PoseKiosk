"""Settings round trip: values an administrator changes are validated by the configuration schema, saved to the user
file and read back by a fresh configuration (what the next start of the kiosk sees)."""
from __future__ import annotations

import pytest

from posekiosk.app.admin.settings import SPECS, SettingsBook
from posekiosk.core.config import SCHEMA, Config


def test_every_spec_is_a_runtime_setting_of_the_schema():
    for spec in SPECS:
        assert spec.key in SCHEMA, spec.key
        setting = SCHEMA[spec.key]
        assert setting.runtime, spec.key
        if spec.control in ("slider", "optional_slider"):
            assert setting.minimum is None or spec.minimum >= setting.minimum, spec.key
            assert setting.maximum is None or spec.maximum <= setting.maximum, spec.key
    assert {"scoring.difficulty_scale", "scoring.hold_scale", "app.idle_timeout_s", "scoring.adapt_range",
            "app.survey_enabled", "app.default_language", "audio.effects", "audio.speech"} <= {s.key for s in SPECS}


def test_round_trip_through_the_user_file(tmp_path):
    user = tmp_path / "config.json"
    book = SettingsBook(Config(user_file=user))
    assert book.set("scoring.difficulty_scale", 1.25) == (True, "", "")
    assert book.set("scoring.hold_scale", 0.62) == (True, "", "")  # snapped to the 0.1 step
    assert book.set("app.idle_timeout_s", 61.0)[0]
    assert book.set("app.survey_enabled", False)[0]
    assert book.set("content.duel_rounds", 5.0)[0]
    assert book.set("content.hold_seconds_override", 12.0)[0]
    assert book.set("app.default_language", "en")[0]
    fresh = Config(user_file=user)
    assert fresh.get("scoring.difficulty_scale") == 1.25
    assert fresh.get("scoring.hold_scale") == pytest.approx(0.6)
    assert fresh.get("app.idle_timeout_s") == 60.0
    assert fresh.get("app.survey_enabled") is False
    assert fresh.get("content.duel_rounds") == 5 and isinstance(fresh.get("content.duel_rounds"), int)
    assert fresh.get("content.hold_seconds_override") == 12.0
    assert fresh.get("app.default_language") == "en"
    items = {i["key"]: i for i in SettingsBook(fresh).items()}
    assert items["scoring.difficulty_scale"]["value"] == 1.25 and not items["scoring.difficulty_scale"]["isDefault"]
    assert items["scoring.difficulty_scale"]["source"] == "user" and items["scoring.difficulty_scale"]["reversed"]
    assert items["app.default_language"]["choices"] == ["ko", "en"]
    # an optional value switched off is stored as null
    assert book.set("content.hold_seconds_override", None)[0]
    assert Config(user_file=user).get("content.hold_seconds_override") is None
    # back to the default removes the override from the file
    assert book.reset("scoring.difficulty_scale")[0]
    assert Config(user_file=user).get("scoring.difficulty_scale") == 1.0
    assert "difficulty_scale" not in user.read_text(encoding="utf-8")


def test_values_the_schema_refuses(tmp_path):
    book = SettingsBook(Config(user_file=tmp_path / "config.json"))
    ok, key, detail = book.set("scoring.difficulty_scale", 7.0)
    assert not ok and key == "admin.set.err.invalid" and "at most" in detail
    ok, key, _ = book.set("app.default_language", "fr")
    assert not ok and key == "admin.set.err.invalid"  # a rule: the default must be one of the languages
    ok, key, _ = book.set("no.such.key", 1)
    assert not ok and key == "admin.set.err.unknown"
    assert Config(user_file=tmp_path / "config.json").get("scoring.difficulty_scale") == 1.0


def test_without_configuration_nothing_is_offered():
    book = SettingsBook(None)
    assert book.items() == [] and book.set("app.survey_enabled", True)[0] is False
