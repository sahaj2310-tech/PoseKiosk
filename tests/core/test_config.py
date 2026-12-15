"""Layered configuration: schema, validation, layering, fail-soft loading, atomic saving, listeners, snapshots."""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import threading
from pathlib import Path

import numpy as np
import pytest

from posekiosk.core import config as config_module
from posekiosk.core.config import (
    ENV_PREFIX,
    SCHEMA,
    Config,
    ConfigError,
    ConfigKeyError,
    ConfigLockedError,
    ConfigSchemaError,
    ConfigValueError,
    Rule,
    Schema,
    Setting,
    add_cli_arguments,
    load_config,
    overrides_to_environ,
)
from posekiosk.core.paths import PROJECT_ROOT, Paths

DEFAULT_FILE = PROJECT_ROOT / "config" / "default.json"


def write_user(tmp_path: Path, content: dict | bytes) -> tuple[Path, Config]:
    """Write a user file (dict -> JSON, bytes -> raw) and return (path, Config loaded from it)."""
    path = tmp_path / "config.json"
    path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode("utf-8"))
    return path, Config(user_file=path)


def stored(path: Path) -> dict:
    """The user file as written, without comment keys."""
    def strip(node: dict) -> dict:
        return {k: strip(v) if isinstance(v, dict) else v for k, v in node.items() if not k.startswith("_")}
    return strip(json.loads(path.read_text(encoding="utf-8")))


def files(directory: Path) -> list[str]:
    """What is in a directory, not counting the (empty, permanent) lock file that guards saving."""
    return sorted(entry.name for entry in directory.iterdir() if entry.name != "config.json.lock")


# --------------------------------------------------------------------------------------------------------------- schema
def test_schema_covers_the_briefed_sections_and_defaults():
    sections = {key.split(".")[0] for key in SCHEMA.keys()}
    assert {"app", "display", "camera", "geometry", "zone", "perception", "scoring", "content", "audio", "data",
            "kiosk", "privacy"} <= sections
    config = Config()
    expected = {
        "app.default_language": "ko", "app.languages": ["ko", "en"], "app.admin_pin_must_change": True,
        "app.survey_enabled": True, "app.attract.enabled": True,
        "display.rotation_deg": "auto", "display.design_width": 1337, "display.design_height": 3840,
        "display.always_on_top": True, "display.hide_cursor": True, "display.contrast": "normal",
        "app.restart_private_mb": 1500,
        "camera.rotation_deg": 0, "camera.mirror_display": True, "camera.power_line_hz": 60,
        "geometry.hfov_deg": 75.0, "geometry.height_m": 1.9, "geometry.pitch_deg": 20.0, "geometry.calibrated": False,
        "zone.x_min": -1.0, "zone.x_max": 1.0, "zone.distance_min": 1.5, "zone.distance_max": 3.5,
        "perception.backend": "blazepose", "perception.allow_restricted_models": False,
        "perception.devices.pose": ["NPU", "GPU", "CPU"], "perception.npu_crop_device": "GPU",
        "perception.npu_watchdog_ms": 500.0, "perception.npu_restart_on_loss": True,
        "perception.npu_max_losses_per_day": 2,
        "scoring.theta_in": 0.7, "scoring.theta_out": 0.55, "scoring.difficulty_scale": 1.0,
        "content.hold_seconds_override": None, "data.store_traces": False,
        "privacy.notice_required": True, "privacy.never_store_frames": True,
    }
    for key, value in expected.items():
        assert config.get(key) == value, key
    assert isinstance(config.get("app.title.ko"), str) and isinstance(config.get("app.title.en"), str)
    assert config.get("app.idle_timeout_s") > 0 and config.get("kiosk.watchdog_s") > 0
    assert config.get("data.retention_days") >= 0 and config.get("content.duel_rounds") >= 1
    assert config.get("perception.governor_budget_ms") > 0 and config.get("perception.model_size")
    assert config.get("perception.devices.pose") and config.get("perception.devices.detector")
    assert 0.0 <= config.get("audio.volume.master") <= 1.0
    # frames are never stored, and no administrator can change that while the kiosk runs
    assert SCHEMA["privacy.never_store_frames"].runtime is False
    assert SCHEMA["app.admin_pin_hash"].secret is True
    # the NPU's crop device and watchdog are read once at engine start; the loss policy is read at each loss
    assert SCHEMA["perception.npu_crop_device"].runtime is False and SCHEMA["perception.npu_watchdog_ms"].runtime is False
    assert SCHEMA["perception.npu_crop_device"].choices == ("GPU", "CPU")
    assert SCHEMA["perception.npu_max_losses_per_day"].minimum == 1
    assert config.issues == ()


def test_every_setting_is_declared_properly():
    for setting in SCHEMA:
        assert setting.description and "\n" not in setting.description, setting.key
        assert setting.validate(setting.default) == setting.default, setting.key
        assert setting.constraint_text(), setting.key
    assert SCHEMA.violated(SCHEMA.defaults()) == []
    assert len(SCHEMA.keys()) == len(set(SCHEMA.keys())) == len(SCHEMA)


def test_default_file_is_the_rendered_schema():
    on_disk = json.loads(DEFAULT_FILE.read_text(encoding="utf-8"))
    rendered = json.loads(SCHEMA.render_document())
    # order matters too (it is documentation): compare the serialised forms
    assert json.dumps(on_disk, ensure_ascii=False) == json.dumps(rendered, ensure_ascii=False), (
        "config/default.json is out of date: run  python -m posekiosk.core.config --write-default"
    )
    # every setting is documented right next to its value
    def walk(node, prefix=""):
        for name, value in node.items():
            if name.startswith("_"):
                continue
            key = f"{prefix}{name}"
            if key in SCHEMA:
                assert SCHEMA[key].description in node["_" + name], key
            else:
                assert isinstance(value, dict) and value["_"], key
                walk(value, key + ".")
    walk(on_disk)
    config = Config(defaults_file=DEFAULT_FILE)
    assert config.issues == ()
    assert config.to_dict(include_secrets=True) == SCHEMA.nest(SCHEMA.defaults())
    assert config_module.main(["--check"]) == 0


@pytest.mark.parametrize(
    "settings, rules, sections, fragment",
    [
        ([Setting("a.b", "int", 5, "x", minimum=10)], (), {"a": "A"}, "default is not valid"),
        ([Setting("a.b", "float", 5, "x")], (), {"a": "A"}, "canonical form"),
        ([Setting("a.b", "int", 5, "x"), Setting("a.b", "int", 6, "y")], (), {"a": "A"}, "declared twice"),
        ([Setting("A.b", "int", 5, "x")], (), {"a": "A"}, "lower-case"),
        ([Setting("ab", "int", 5, "x")], (), {}, "lower-case"),
        ([Setting("a.b", "int", 5, "x"), Setting("a.b.c", "int", 5, "x")], (), {"a": "A"}, "both a setting and a section"),
        ([Setting("a.b", "int", 5, "")], (), {"a": "A"}, "one-line description"),
        ([Setting("a.b", "int", 5, "x")], (), {}, "has no description"),
        ([Setting("a.b", "enum", "x", "x")], (), {"a": "A"}, "needs choices"),
        ([Setting("a.b", "str", "x", "x", pattern="(")], (), {"a": "A"}, "does not compile"),
        ([Setting("a.b", "int", 5, "x")], (Rule(("a.zzz",), "r", lambda v: True),), {"a": "A"}, "unknown settings"),
        ([Setting("a.lo", "int", 5, "x"), Setting("a.hi", "int", 1, "x")],
         (Rule(("a.lo", "a.hi"), "lo below hi", lambda v: v["a.lo"] < v["a.hi"]),), {"a": "A"}, "defaults break the rule"),
    ],
)
def test_schema_mistakes_fail_when_the_schema_is_built(settings, rules, sections, fragment):
    with pytest.raises(ConfigSchemaError) as caught:
        Schema(settings, rules, sections)
    assert fragment in str(caught.value)


# ---------------------------------------------------------------------------------------------------------- get and set
def test_dotted_get_set_and_sections(tmp_path):
    config = Config(user_file=tmp_path / "config.json")
    assert config.get("camera.rotation_deg") == 0 and config["camera.rotation_deg"] == 0
    assert "camera.rotation_deg" in config and "camera.nope" not in config
    assert config.set("camera.rotation_deg", 90) is True
    assert config.get("camera.rotation_deg") == 90 and config.source("camera.rotation_deg") == "user"
    assert config.default("camera.rotation_deg") == 0

    zone = config.get("zone")
    assert zone == {"x_min": -1.0, "x_max": 1.0, "distance_min": 1.5, "distance_max": 3.5}
    zone["x_min"] = 99.0  # a copy: changing it changes nothing
    assert config.get("zone.x_min") == -1.0
    assert config.get("audio")["volume"]["music"] == config.get("audio.volume.music")
    assert config.get("perception.devices") == {"detector": ["NPU", "GPU", "CPU"], "pose": ["NPU", "GPU", "CPU"]}
    devices = config.get("perception.devices.pose")
    devices.append("GPU.1")
    assert config.get("perception.devices.pose") == ["NPU", "GPU", "CPU"]

    # a whole section can be set with a nested mapping
    config.set("zone", {"x_min": -0.6, "x_max": 0.6})
    assert config.get("zone.x_min") == -0.6 and config.get("zone.distance_max") == 3.5
    config.set("audio", {"volume": {"master": 0.5}, "music": False})
    assert config.get("audio.volume.master") == 0.5 and config.get("audio.music") is False
    assert set(config.keys()) == set(SCHEMA.keys())


def test_unknown_keys_are_errors_with_a_hint():
    config = Config()
    with pytest.raises(ConfigKeyError) as caught:
        config.get("camera.rotation")
    assert "did you mean 'camera.rotation_deg'" in str(caught.value)
    assert isinstance(caught.value, KeyError) and isinstance(caught.value, ConfigError)
    for call in (lambda: config.set("kiosk.watchdog_seconds", 5), lambda: config.default("nope.nope"),
                 lambda: config.source("nope.nope"), lambda: config.get(""), lambda: config.reset("nope"),
                 lambda: config.subscribe(lambda *a: None, "camera.nope"), lambda: config.set("zone", {"x_mni": 0.0})):
        with pytest.raises(ConfigKeyError):
            call()


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("camera.rotation_deg", 90.0, 90),  # a whole-number float is fine for an integer
        ("geometry.height_m", 2, 2.0),  # an integer is fine for a float
        ("geometry.hfov_deg", np.float32(74.5), 74.5),  # NumPy scalars become built-in numbers
        ("content.duel_rounds", np.int64(5), 5),
        ("camera.exposure_lock", np.bool_(True), True),
        ("display.rotation_deg", 270.0, 270),  # mixed enum: numbers and the word "auto"
        ("display.rotation_deg", "auto", "auto"),
        ("display.contrast", "high", "high"),
        ("content.hold_seconds_override", 15, 15.0),
        ("content.hold_seconds_override", None, None),
        ("perception.devices.pose", ("GPU.0", "CPU"), ["GPU.0", "CPU"]),
        ("camera.preferred_modes", ["3840x2160@30:H264", "640x480"], ["3840x2160@30:H264", "640x480"]),
        ("kiosk.nightly_restart_time", "", ""),
        ("kiosk.nightly_restart_time", "23:59", "23:59"),
        ("app.title.ko", "스트레칭 미러", "스트레칭 미러"),
    ],
)
def test_accepted_values_are_canonical(key, value, expected):
    config = Config()
    config.set(key, value)
    got = config.get(key)
    assert got == expected and type(got) is type(expected)
    json.dumps(config.to_dict())  # always serialisable


@pytest.mark.parametrize(
    "key, value",
    [
        ("camera.rotation_deg", 45), ("camera.rotation_deg", "90"), ("camera.rotation_deg", True),
        ("camera.rotation_deg", 90.5), ("camera.rotation_deg", None),
        ("geometry.height_m", float("nan")), ("geometry.height_m", float("inf")), ("geometry.height_m", 99.0),
        ("geometry.height_m", "1.9"), ("geometry.height_m", False),
        ("camera.mirror_display", 1), ("camera.mirror_display", "true"),
        ("display.rotation_deg", "landscape"), ("display.rotation_deg", 45), ("display.rotation_deg", True),
        ("display.contrast", "max"), ("display.contrast", True),
        ("app.title.en", "x" * 81), ("app.title.en", "two\nlines"), ("app.title.en", 5), ("app.title.en", "bad \ud800"),
        ("camera.device", "cam\udfff"),
        ("app.languages", []), ("app.languages", ["ko", "ko"]), ("app.languages", "ko"), ("app.languages", ["korean"]),
        ("perception.devices.pose", ["TPU"]), ("perception.devices.pose", [1]),
        ("camera.preferred_modes", ["1920 x 1080"]), ("kiosk.nightly_restart_time", "24:00"),
        ("kiosk.nightly_restart_time", "4am"), ("content.duel_rounds", 0), ("content.hold_seconds_override", 0.2),
        ("logging.level", "LOUD"), ("app.admin_pin_hash", "1234"), ("audio.volume.master", 1.5),
    ],
)
def test_unacceptable_values_are_refused_and_change_nothing(key, value):
    config = Config()
    before = config.to_dict(include_secrets=True)
    with pytest.raises(ConfigValueError) as caught:
        config.set(key, value)
    assert isinstance(caught.value, ValueError) and caught.value.key == key
    assert config.to_dict(include_secrets=True) == before


def test_rules_between_settings():
    config = Config()
    with pytest.raises(ConfigValueError):
        config.set("zone.x_min", 2.0)  # would be right of x_max
    with pytest.raises(ConfigValueError):
        config.set("scoring.theta_out", 0.9)  # hysteresis would be inverted
    with pytest.raises(ConfigValueError):
        config.set("app.default_language", "ja")  # not an offered language
    with pytest.raises(ConfigValueError):
        config.set("app.languages", ["en"])  # would orphan the default language
    assert config.get("zone.x_min") == -1.0 and config.get("app.languages") == ["ko", "en"]
    # changing both sides in one step is fine
    config.update({"zone.x_min": 2.0, "zone.x_max": 3.0})
    config.update({"app.languages": ["en"], "app.default_language": "en"})
    assert config.get("zone.x_max") == 3.0 and config.get("app.default_language") == "en"


def test_update_is_all_or_nothing(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path)
    seen: list[str] = []
    config.subscribe(lambda key, old, new: seen.append(key))
    with pytest.raises(ConfigValueError):
        config.update({"audio.music": False, "audio.volume.master": 7.0})
    with pytest.raises(ConfigLockedError):
        config.update({"audio.music": False, "privacy.never_store_frames": False})
    with pytest.raises(ConfigKeyError):
        config.update({"audio.music": False, "audio.nope": 1})
    assert config.get("audio.music") is True and seen == [] and not path.exists()


# ------------------------------------------------------------------------------------------------------------ user file
def test_user_file_holds_only_what_differs_from_the_defaults(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path)
    assert not path.exists()  # nothing is written until something changes
    config.set("camera.rotation_deg", 90)
    config.set("app.title.ko", "스트레칭 거울")
    config.set("audio.volume.music", 0.35)  # equal to the default: not stored
    assert stored(path) == {"camera": {"rotation_deg": 90}, "app": {"title": {"ko": "스트레칭 거울"}}}
    assert "스트레칭 거울" in path.read_text(encoding="utf-8")  # readable UTF-8, not escapes
    assert json.loads(path.read_text(encoding="utf-8"))["_"]  # carries a note for whoever opens it
    assert config.overrides() == {"camera.rotation_deg": 90, "app.title.ko": "스트레칭 거울"}

    config.set("camera.rotation_deg", 0)  # back to the default: removed from the file
    assert stored(path) == {"app": {"title": {"ko": "스트레칭 거울"}}}
    assert config.source("camera.rotation_deg") == "default"

    again = Config(user_file=path)  # "restart"
    assert again.get("app.title.ko") == "스트레칭 거울" and again.get("camera.rotation_deg") == 0
    assert again.issues == ()
    # no temporary files are left behind; the only companion is the empty lock file that serialises saving
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["config.json", "config.json.lock"]
    assert (tmp_path / "config.json.lock").stat().st_size == 0


def test_reset_to_defaults(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path, cli={"audio.volume.music": 0.1})
    config.update({"audio.volume.master": 0.2, "audio.music": False, "camera.rotation_deg": 180})
    assert config.reset("audio.volume.master") is True
    assert config.get("audio.volume.master") == 0.8 and config.get("audio.music") is False
    config.reset("audio")
    assert config.get("audio.music") is True and config.get("audio.volume.music") == 0.35  # start-up override gone too
    assert stored(path) == {"camera": {"rotation_deg": 180}}
    config.reset()
    assert stored(path) == {} and config.overrides() == {}


def test_wrong_entries_in_the_user_file_are_reported_and_ignored(tmp_path):
    path, config = write_user(tmp_path, {
        "_comment": "hand-edited",
        "camera": {"rotation_deg": 90, "rotation": 180, "mirror_display": "yes", "_note": "ignored"},
        "geometry": {"height_m": 55.0, "pitch_deg": 12},
        "zone": {"x_min": 4.0},  # valid alone, but right of the default x_max
        "scoring": 5,
        "audio": {"volume": {"master": 0.4, "musik": 0.1}},
        "telemetry": {"upload": True},
        "app": {"admin_pin_hash": "not-a-hash"},
    })
    # what is usable is used
    assert config.get("camera.rotation_deg") == 90
    assert config.get("geometry.pitch_deg") == 12.0
    assert config.get("audio.volume.master") == 0.4
    # everything else keeps its default
    assert config.get("camera.mirror_display") is True
    assert config.get("geometry.height_m") == 1.9
    assert config.get("zone.x_min") == -1.0
    assert config.get("scoring.theta_in") == 0.7
    problems = {issue.key: issue.problem for issue in config.issues}
    assert set(problems) == {"camera.rotation", "camera.mirror_display", "geometry.height_m", "zone.x_min", "scoring",
                             "audio.volume.musik", "telemetry", "app.admin_pin_hash"}
    assert all(issue.source == "user" for issue in config.issues)
    assert "unknown setting" in problems["camera.rotation"] and "camera.rotation_deg" in problems["camera.rotation"]
    assert "at most 4" in problems["geometry.height_m"]
    assert "rule" in problems["zone.x_min"]
    assert "not-a-hash" not in problems["app.admin_pin_hash"]  # a secret is never echoed
    # the file was valid JSON: it stays where it is, nothing is set aside
    assert [entry.name for entry in tmp_path.iterdir()] == ["config.json"]
    # the next save keeps the good values and drops the rejected ones
    config.set("camera.rotation_deg", 180)
    assert stored(path) == {"camera": {"rotation_deg": 180}, "geometry": {"pitch_deg": 12.0},
                            "audio": {"volume": {"master": 0.4}}}


@pytest.mark.parametrize(
    "content",
    [
        b'{"camera": {"rotation_deg": 9',  # half-written
        b"",  # empty after a power cut
        b"   \r\n",
        b"[1, 2, 3]",  # valid JSON, not an object
        b"null",
        b"\x00\x00\x00\x00\x00\x00\x00\x00",  # zero-filled blocks
        b"\xff\xfe\xfd garbage \x80",
        b'{"camera": {"rotation_deg": 90}} trailing',
        b"[" * 100_000,  # nested deeper than any parser accepts
    ],
)
def test_a_damaged_user_file_never_stops_the_kiosk(tmp_path, content, caplog):
    path = tmp_path / "config.json"
    path.write_bytes(content)
    with caplog.at_level(logging.WARNING, logger="posekiosk.core.config"):
        config = Config(user_file=path)
    assert config.to_dict(include_secrets=True) == SCHEMA.nest(SCHEMA.defaults())  # running on defaults
    aside = sorted(entry.name for entry in tmp_path.iterdir())
    assert len(aside) == 1 and aside[0].startswith("config.damaged-") and aside[0].endswith(".json")
    assert (tmp_path / aside[0]).read_bytes() == content  # the evidence is kept, byte for byte
    assert len(config.issues) == 1 and config.issues[0].source == "user" and aside[0] in config.issues[0].problem
    assert any("configuration problem" in record.getMessage() for record in caplog.records)
    # and the kiosk can be configured again straight away
    assert config.set("camera.rotation_deg", 270) is True
    assert stored(path) == {"camera": {"rotation_deg": 270}}
    assert Config(user_file=path).get("camera.rotation_deg") == 270


def test_oversized_and_unreadable_user_files(tmp_path, monkeypatch):
    monkeypatch.setattr("posekiosk.core.paths.time.sleep", lambda seconds: None)  # do not wait out the retries
    path = tmp_path / "config.json"
    path.write_bytes(b" " * (config_module._MAX_FILE_BYTES + 1))
    config = Config(user_file=path)
    assert config.get("camera.rotation_deg") == 0 and len(config.issues) == 1
    assert any(entry.name.startswith("config.damaged-") for entry in tmp_path.iterdir())

    folder = tmp_path / "folder" / "config.json"
    folder.mkdir(parents=True)  # a directory where the file should be: cannot be read, cannot be moved, must not crash
    config = Config(user_file=folder)
    assert config.get("camera.rotation_deg") == 0 and len(config.issues) == 1
    assert config.set("camera.rotation_deg", 90) is False  # in effect, but it could not be saved
    assert config.get("camera.rotation_deg") == 90 and folder.is_dir()


def test_only_the_newest_damaged_copies_are_kept(tmp_path):
    path = tmp_path / "config.json"
    for round_number in range(8):
        path.write_bytes(b"{ broken %d" % round_number)
        stamp = (1_800_000_000 + round_number) * 10**9  # distinct, increasing file times whatever the clock tick
        os.utime(path, ns=(stamp, stamp))
        assert Config(user_file=path).issues
    kept = [entry for entry in tmp_path.iterdir() if entry.name.startswith("config.damaged-")]
    assert len(kept) == 5
    assert {entry.read_bytes() for entry in kept} == {b"{ broken %d" % n for n in range(3, 8)}


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-32"])
def test_user_file_written_by_windows_tools(tmp_path, encoding):
    text = json.dumps({"app": {"title": {"ko": "거울"}}, "camera": {"rotation_deg": 90}}, ensure_ascii=False)
    _, config = write_user(tmp_path, text.encode(encoding))
    assert config.issues == () and config.get("app.title.ko") == "거울" and config.get("camera.rotation_deg") == 90


def test_problems_in_the_defaults_file_fall_back_to_the_embedded_defaults(tmp_path):
    missing = Config(defaults_file=tmp_path / "no_such_default.json")
    assert missing.to_dict(include_secrets=True) == SCHEMA.nest(SCHEMA.defaults())
    assert len(missing.issues) == 1 and missing.issues[0].source == "defaults"

    tree = json.loads(SCHEMA.render_document())
    tree["kiosk"]["watchdog_s"] = 20.0  # a site-specific factory default
    tree["camera"]["rotation_deg"] = 33  # a mistake
    del tree["audio"]["music"]  # an old file that lacks a newer setting
    tree["zone"]["x_min"] = 3.0  # breaks x_min < x_max
    custom = tmp_path / "default.json"
    custom.write_text(json.dumps(tree), encoding="utf-8")
    config = Config(defaults_file=custom, user_file=tmp_path / "config.json")
    assert config.get("kiosk.watchdog_s") == 20.0 and config.default("kiosk.watchdog_s") == 20.0
    assert config.get("camera.rotation_deg") == 0 and config.get("audio.music") is True and config.get("zone.x_min") == -1.0
    assert {issue.key for issue in config.issues} == {"camera.rotation_deg", "audio.music", "zone.x_min"}
    # "differs from the defaults" refers to the defaults in force
    config.set("kiosk.watchdog_s", 10.0)
    assert stored(tmp_path / "config.json") == {"kiosk": {"watchdog_s": 10.0}}
    config.set("kiosk.watchdog_s", 20.0)
    assert stored(tmp_path / "config.json") == {}

    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    assert Config(defaults_file=broken).get("camera.rotation_deg") == 0
    assert broken.exists() and len(list(tmp_path.glob("broken*"))) == 1  # a built-in file is never moved


# -------------------------------------------------------------------------------------------------------------- layers
def test_layers_defaults_user_environment_command_line(tmp_path, caplog):
    path, _ = write_user(tmp_path, {"camera": {"rotation_deg": 90}, "audio": {"music": False, "speech": False}})
    environ = {
        ENV_PREFIX + "CAMERA__ROTATION_DEG": "180",
        ENV_PREFIX.lower() + "audio__volume__master": "0.25",  # Windows environment names are case-insensitive
        ENV_PREFIX + "AUDIO__SPEECH": "on",
        ENV_PREFIX + "NO__SUCH__KEY": "1",
        ENV_PREFIX + "GEOMETRY__HEIGHT_M": "tall",
        "UNRELATED": "x",
    }
    cli = ["camera.rotation_deg=270", "display.rotation_deg=auto", "perception.devices.pose=CPU,GPU",
           "app.languages=[\"en\", \"ko\"]", "content.hold_seconds_override=10", "camera.device=1",
           "kiosk.nightly_restart_time=", "nonsense", "zone.x_max=-3"]
    with caplog.at_level(logging.INFO, logger="posekiosk.core.config"):
        config = Config(user_file=path, environ=environ, cli=cli)
    assert config.get("camera.rotation_deg") == 270 and config.source("camera.rotation_deg") == "command_line"
    assert config.get("audio.volume.master") == 0.25 and config.source("audio.volume.master") == "environment"
    assert config.get("audio.speech") is True and config.source("audio.speech") == "environment"
    assert config.get("audio.music") is False and config.source("audio.music") == "user"
    assert config.get("audio.effects") is True and config.source("audio.effects") == "default"
    assert config.get("perception.devices.pose") == ["CPU", "GPU"]
    assert config.get("app.languages") == ["en", "ko"]
    assert config.get("content.hold_seconds_override") == 10.0
    assert config.get("camera.device") == "1"  # a text setting keeps its text even if it looks like a number
    assert config.get("kiosk.nightly_restart_time") == ""
    assert config.get("zone.x_max") == 1.0  # the override broke a rule and was dropped
    reported = {(issue.source, issue.key) for issue in config.issues}
    assert reported == {("environment", "no.such.key"), ("environment", "geometry.height_m"),
                        ("command_line", "nonsense"), ("command_line", "zone.x_max")}
    assert any("override from command_line: camera.rotation_deg = 270" in record.getMessage() for record in caplog.records)
    # start-up overrides are never written back
    config.set("audio.effects", False)
    assert stored(path) == {"camera": {"rotation_deg": 90}, "audio": {"music": False, "speech": False, "effects": False}}


def test_a_typed_mapping_can_be_given_instead_of_command_line_text():
    config = Config(cli={"camera.rotation_deg": 90, "audio.music": False, "geometry.height_m": "2.1", "zone.x_min": "x"})
    assert config.get("camera.rotation_deg") == 90 and config.get("audio.music") is False
    assert config.get("geometry.height_m") == 2.1
    assert [(issue.source, issue.key) for issue in config.issues] == [("command_line", "zone.x_min")]


def test_an_administrator_change_supersedes_a_start_up_override(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path, cli=["audio.volume.master=0.1"])
    assert config.get("audio.volume.master") == 0.1
    config.set("audio.volume.master", 0.9)
    assert config.get("audio.volume.master") == 0.9 and config.source("audio.volume.master") == "user"
    assert stored(path) == {"audio": {"volume": {"master": 0.9}}}


def test_text_forms_accepted_from_environment_and_command_line():
    cases = {
        "camera.exposure_lock": [("yes", True), ("OFF", False), ("1", True), ("false", False)],
        "camera.rotation_deg": [("90", 90), (" 180 ", 180), ("270.0", 270)],
        "geometry.pitch_deg": [("17.5", 17.5), ("-3", -3.0)],
        "display.rotation_deg": [("auto", "auto"), ('"auto"', "auto"), ("90", 90)],
        "content.hold_seconds_override": [("null", None), ("", None), ("12", 12.0)],
        "perception.devices.detector": [("CPU", ["CPU"]), ("GPU, CPU", ["GPU", "CPU"]), ('["NPU"]', ["NPU"])],
        "content.default_course_ids": [("", []), ("[]", []), ("basic,neck_shoulder", ["basic", "neck_shoulder"])],
        "app.title.en": [("Stretch Mirror", "Stretch Mirror"), ('"2026"', "2026"), ("2026", "2026")],
    }
    for key, pairs in cases.items():
        for text, expected in pairs:
            assert SCHEMA[key].parse_text(text) == expected, (key, text)
    for key, text in [("camera.exposure_lock", "maybe"), ("camera.rotation_deg", "ninety"), ("camera.rotation_deg", "45"),
                      ("display.rotation_deg", "sideways"), ("perception.devices.pose", "GPU,TPU")]:
        with pytest.raises(ConfigValueError):
            SCHEMA[key].parse_text(text)


def test_overrides_travel_to_a_child_process_through_the_environment():
    overrides = {"camera.rotation_deg": 90, "app.title.ko": "거울 \"A\"", "display.rotation_deg": "auto",
                 "perception.devices.pose": ["CPU"], "content.hold_seconds_override": None, "audio.music": False,
                 "camera.device": "0", "geometry.height_m": "2.2"}  # the last one is raw --set text
    environ = overrides_to_environ(overrides)
    assert environ[ENV_PREFIX + "CAMERA__ROTATION_DEG"] == "90"
    assert all(name.startswith(ENV_PREFIX) and isinstance(value, str) for name, value in environ.items())
    child = Config(environ=environ)
    assert child.issues == ()
    for key, value in overrides.items():
        assert child.get(key) == (2.2 if key == "geometry.height_m" else value), key


def test_command_line_options():
    parser = argparse.ArgumentParser()
    add_cli_arguments(parser)
    assert parser.parse_args([]).data_dir is None and parser.parse_args([]).config_overrides == []
    args = parser.parse_args(["--data-dir", "D:\\kiosk", "--set", "camera.rotation_deg=90", "--set", "audio.music=false"])
    assert args.data_dir == "D:\\kiosk"
    config = Config(cli=args.config_overrides)
    assert config.get("camera.rotation_deg") == 90 and config.get("audio.music") is False


def test_load_config_uses_the_project_defaults_and_the_data_root(tmp_path):
    paths = Paths.resolve(tmp_path / "키오스크 데이터")  # a data folder may well have a Korean name
    config = load_config(paths, environ={})
    assert config.issues == () and config.set("app.title.ko", "거울") is True
    assert load_config(paths, environ={}).get("app.title.ko") == "거울"

    paths = Paths.resolve(tmp_path / "data")
    config = load_config(paths, environ={}, cli=["camera.rotation_deg=90"])
    assert config.issues == () and config.user_file == tmp_path / "data" / "config.json"
    assert config.get("camera.rotation_deg") == 90
    config.set("audio.music", False)
    assert stored(tmp_path / "data" / "config.json") == {"audio": {"music": False}}
    assert load_config(paths, environ={}).get("audio.music") is False


# ------------------------------------------------------------------------------------------------- run-time protection
def test_protected_settings_cannot_be_changed_while_running(tmp_path, caplog):
    path = tmp_path / "config.json"
    config = Config(user_file=path)
    for key, value in [("privacy.never_store_frames", False), ("perception.allow_restricted_models", True),
                       ("display.design_width", 1080)]:
        with pytest.raises(ConfigLockedError):
            config.set(key, value)
        with pytest.raises(ConfigLockedError):
            config.set(key, value, persist=False)
    with pytest.raises(ConfigLockedError):
        config.set("privacy", {"never_store_frames": False})
    assert config.get("privacy.never_store_frames") is True and not path.exists()

    # a deliberate edit of the file (or the command line) does change it at the next start - and is logged loudly
    path.write_text(json.dumps({"privacy": {"never_store_frames": False}}), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="posekiosk.core.config"):
        restarted = Config(user_file=path)
    assert restarted.get("privacy.never_store_frames") is False
    assert any("protected setting privacy.never_store_frames" in record.getMessage() for record in caplog.records)
    assert Config(cli=["privacy.never_store_frames=false"]).get("privacy.never_store_frames") is False

    # resetting a section leaves protected settings alone; resetting one by name is refused
    restarted.set("privacy.notice_required", False)
    restarted.reset("privacy")
    assert restarted.get("privacy.notice_required") is True and restarted.get("privacy.never_store_frames") is False
    restarted.reset()
    assert restarted.get("privacy.never_store_frames") is False
    with pytest.raises(ConfigLockedError):
        restarted.reset("privacy.never_store_frames")
    assert stored(path) == {"privacy": {"never_store_frames": False}}


def test_changes_that_are_not_persisted_stay_in_this_process(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path)
    seen: list[tuple] = []
    config.subscribe(lambda key, old, new: seen.append((key, old, new)))
    assert config.set("camera.rotation_deg", 90, persist=False) is True
    assert config.get("camera.rotation_deg") == 90 and config.source("camera.rotation_deg") == "runtime"
    assert seen == [("camera.rotation_deg", 0, 90)] and not path.exists()
    assert Config(user_file=path).get("camera.rotation_deg") == 0


# ----------------------------------------------------------------------------------------------------------- listeners
def test_listeners(caplog):
    config = Config()
    everything: list[tuple] = []
    audio: list[tuple] = []
    one: list[tuple] = []
    stop_everything = config.subscribe(lambda key, old, new: everything.append((key, old, new)))
    config.subscribe(lambda key, old, new: audio.append((key, old, new)), "audio")
    config.subscribe(lambda key, old, new: one.append((key, config.get(key))), "audio.volume.music")

    def broken(key, old, new):
        raise RuntimeError("listener bug")

    config.subscribe(broken)
    with caplog.at_level(logging.ERROR, logger="posekiosk.core.config"):
        config.set("audio.volume.music", 0.5)
    assert any("listener" in record.getMessage() for record in caplog.records)  # logged, not raised
    config.set("audio.volume.music", 0.5)  # no change: nobody is called
    config.set("camera.rotation_deg", 90)
    config.update({"audio.music": False, "audio.effects": False})
    assert everything == [("audio.volume.music", 0.35, 0.5), ("camera.rotation_deg", 0, 90),
                          ("audio.music", True, False), ("audio.effects", True, False)]
    assert audio == [("audio.volume.music", 0.35, 0.5), ("audio.music", True, False), ("audio.effects", True, False)]
    assert one == [("audio.volume.music", 0.5)]  # the new value is already visible inside the callback
    stop_everything()
    stop_everything()  # harmless twice
    config.set("camera.rotation_deg", 180)
    assert len(everything) == 4


def test_a_listener_may_change_the_configuration():
    config = Config()
    order: list[str] = []

    def follow(key, old, new):
        order.append(key)
        if key == "audio.music" and new is False:
            config.set("audio.volume.music", 0.0)

    config.subscribe(follow)
    config.set("audio.music", False)
    assert order == ["audio.music", "audio.volume.music"] and config.get("audio.volume.music") == 0.0


def test_listener_gets_copies_of_lists():
    config = Config()
    received: list[list[str]] = []
    config.subscribe(lambda key, old, new: received.append(new), "perception.devices.pose")
    config.set("perception.devices.pose", ["CPU"])
    received[0].append("GPU")
    assert config.get("perception.devices.pose") == ["CPU"]


# -------------------------------------------------------------------------------------------------------------- saving
def test_a_failed_save_keeps_the_old_file_and_is_retried(tmp_path, monkeypatch, caplog):
    path = tmp_path / "config.json"
    config = Config(user_file=path)
    config.set("camera.rotation_deg", 90)
    before = path.read_bytes()

    def disk_full(target, text, encoding="utf-8"):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(config_module, "atomic_write_text", disk_full)
    with caplog.at_level(logging.ERROR, logger="posekiosk.core.config"):
        assert config.set("audio.music", False) is False  # in effect, not on disk
    assert config.get("audio.music") is False and path.read_bytes() == before
    assert any("cannot save the configuration" in record.getMessage() for record in caplog.records)
    assert config.save() is False
    monkeypatch.undo()
    assert config.save() is True  # the pending change is written as soon as the disk allows
    assert stored(path) == {"camera": {"rotation_deg": 90}, "audio": {"music": False}}
    assert config.save() is True and files(tmp_path) == ["config.json"]


def test_real_atomic_replace_failure_leaves_no_torn_file(tmp_path, monkeypatch):
    from posekiosk.core import paths as paths_module

    path = tmp_path / "config.json"
    config = Config(user_file=path)
    config.set("camera.rotation_deg", 90)
    before = path.read_bytes()

    def refuse(source, destination):
        raise PermissionError("held open by another program")

    monkeypatch.setattr(paths_module.os, "replace", refuse)
    monkeypatch.setattr(paths_module.time, "sleep", lambda seconds: None)
    assert config.set("camera.rotation_deg", 180) is False
    monkeypatch.undo()
    assert path.read_bytes() == before and files(tmp_path) == ["config.json"]
    assert config.save() is True and stored(path) == {"camera": {"rotation_deg": 180}}


def test_saving_keeps_what_someone_else_wrote_meanwhile(tmp_path):
    path = tmp_path / "config.json"
    app = Config(user_file=path)
    other = Config(user_file=path)  # a second process, or the same file edited by hand while the kiosk runs
    app.set("camera.rotation_deg", 90)
    other.set("audio.music", False)
    app.set("audio.volume.master", 0.5)
    assert stored(path) == {"camera": {"rotation_deg": 90}, "audio": {"music": False, "volume": {"master": 0.5}}}
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["kiosk"] = {"watchdog_s": 30.0}
    del edited["audio"]["music"]
    path.write_text(json.dumps(edited), encoding="utf-8")
    app.set("camera.rotation_deg", 180)
    assert stored(path) == {"camera": {"rotation_deg": 180}, "audio": {"volume": {"master": 0.5}},
                            "kiosk": {"watchdog_s": 30.0}}


def test_a_file_that_is_busy_for_a_moment_is_neither_overwritten_nor_ignored(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"kiosk": {"watchdog_s": 30.0}, "audio": {"music": False}}), encoding="utf-8")
    monkeypatch.setattr(config_module.time, "sleep", lambda seconds: None)
    real_read = Path.read_bytes
    busy = {"times": 0}

    def sometimes_busy(self: Path) -> bytes:
        if self == path and busy["times"] > 0:
            busy["times"] -= 1
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", sometimes_busy)

    busy["times"] = 3  # e.g. a virus scanner has the file while the kiosk starts
    config = Config(user_file=path)
    assert config.issues == () and config.get("kiosk.watchdog_s") == 30.0 and busy["times"] == 0

    busy["times"] = 2  # ... or while a setting is saved: what is in the file must survive
    assert config.set("camera.rotation_deg", 90) is True
    assert stored(path) == {"kiosk": {"watchdog_s": 30.0}, "audio": {"music": False}, "camera": {"rotation_deg": 90}}

    busy["times"] = 10_000  # locked for good: do not write blind, keep the change pending
    before = real_read(path)
    assert config.set("camera.rotation_deg", 180) is False and config.get("camera.rotation_deg") == 180
    assert real_read(path) == before
    assert config.reload() == () and config.get("kiosk.watchdog_s") == 30.0  # and do not fall back to defaults either
    assert [issue.source for issue in config.issues] == ["user"]
    busy["times"] = 0
    assert config.save() is True
    assert stored(path) == {"kiosk": {"watchdog_s": 30.0}, "audio": {"music": False}, "camera": {"rotation_deg": 180}}
    assert config.reload() == () and config.issues == ()

    busy["times"] = 10_000  # a kiosk that starts while the file is locked for good runs on defaults and says so
    locked_out = Config(user_file=path)
    assert locked_out.get("kiosk.watchdog_s") == 10.0 and len(locked_out.issues) == 1
    assert files(tmp_path) == ["config.json"]  # nothing was set aside: the file is not damaged


def test_two_writers_never_lose_each_others_settings(tmp_path):
    path = tmp_path / "config.json"
    errors: list[BaseException] = []

    def writer(key: str) -> None:  # each thread stands in for a process: its own Config on the shared file
        try:
            config = Config(user_file=path)
            for step in range(1, 26):
                assert config.set(key, step / 100.0) is True
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(key,)) for key in ("audio.volume.master", "audio.volume.speech")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert errors == []
    assert stored(path) == {"audio": {"volume": {"master": 0.25, "speech": 0.25}}}
    assert files(tmp_path) == ["config.json"]


def test_reload_picks_up_external_changes(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path, cli=["audio.volume.music=0.1"])
    config.set("camera.rotation_deg", 90)
    seen: list[tuple] = []
    config.subscribe(lambda key, old, new: seen.append((key, old, new)))
    path.write_text(json.dumps({
        "camera": {"rotation_deg": 180}, "audio": {"music": False, "volume": {"music": 0.9}},
        "privacy": {"never_store_frames": False}, "bogus": 1,
    }), encoding="utf-8")
    changed = config.reload()
    assert set(changed) == {"camera.rotation_deg", "audio.music"}
    assert sorted(seen) == [("audio.music", True, False), ("camera.rotation_deg", 90, 180)]
    assert config.get("audio.volume.music") == 0.1  # the start-up override still wins
    assert config.get("privacy.never_store_frames") is True  # protected: only at the next start
    assert [issue.key for issue in config.issues] == ["bogus"]
    assert config.reload() == () and [issue.key for issue in config.issues] == ["bogus"]  # no duplicates
    assert Config().reload() == ()


def test_reload_keeps_the_rules_between_settings(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"zone": {"x_max": 5.0}}), encoding="utf-8")
    config = Config(user_file=path, cli=["zone.x_min=2"])  # valid together: 2 < 5
    assert config.get("zone") == {"x_min": 2.0, "x_max": 5.0, "distance_min": 1.5, "distance_max": 3.5}
    path.write_text(json.dumps({"zone": {"distance_min": 2.0}}), encoding="utf-8")  # x_max is taken out of the file
    changed = config.reload()
    assert set(changed) == {"zone.x_min", "zone.x_max", "zone.distance_min"}
    assert config.get("zone") == {"x_min": -1.0, "x_max": 1.0, "distance_min": 2.0, "distance_max": 3.5}
    assert [(issue.source, issue.key) for issue in config.issues] == [("command_line", "zone.x_min")]
    assert config.source("zone.x_min") == "default"
    for values in (config.to_dict()["zone"],):
        assert values["x_min"] < values["x_max"] and values["distance_min"] < values["distance_max"]


def test_extreme_numbers_in_a_file_are_just_wrong_values(tmp_path):
    huge = "9" * 400  # an integer no float can hold
    path = tmp_path / "config.json"
    path.write_text('{"geometry": {"height_m": %s, "pitch_deg": 1e999, "hfov_deg": -1e999}, "camera": {"rotation_deg": %s},'
                    ' "display": {"rotation_deg": %s}, "content": {"duel_rounds": 4},'
                    ' "app": {"title": {"ko": "half a character \\ud83d"}}}' % (huge, huge, huge), encoding="utf-8")
    config = Config(user_file=path)
    assert config.get("content.duel_rounds") == 4  # the rest of the file still counts
    assert {issue.key for issue in config.issues} == {"geometry.height_m", "geometry.pitch_deg", "geometry.hfov_deg",
                                                      "camera.rotation_deg", "display.rotation_deg", "app.title.ko"}
    json.dumps(config.to_dict(), ensure_ascii=False).encode("utf-8")  # what goes over the wire can always be encoded
    assert config.get("geometry") == Config().get("geometry")
    assert files(tmp_path) == ["config.json"]  # reported and ignored, not treated as a damaged file


def test_no_file_content_can_break_the_configuration(tmp_path):
    """Property: whatever is in the user file, loading never raises and what is in force is always a valid whole."""
    rng = random.Random(20261114)
    junk = [None, True, False, 0, 1, -1, 90, 2**70, 0.5, -3.25, 1e300, float("nan"), float("inf"), "", "auto", "ko",
            "GPU", "12:30", "1920x1080@30", "x" * 300, "한글", [], [1], ["GPU"], ["ko", "ko"], [[]], {}, {"a": 1},
            ["NPU", "GPU", "CPU", "GPU.1"], 180, 3.5, "INFO", "blazepose"]
    keys = SCHEMA.keys()
    path = tmp_path / "config.json"
    reference = Config()
    for _ in range(150):
        tree: dict = {}
        for key in rng.sample(keys, rng.randint(0, 25)):
            *groups, leaf = key.split(".")
            node = tree
            for group in groups:
                if rng.random() < 0.03:  # sometimes a section is replaced by a scalar or a list
                    node[group] = rng.choice(junk)
                    node = None
                    break
                child = node.setdefault(group, {})
                if not isinstance(child, dict):
                    node = None
                    break
                node = child
            if node is None:
                continue
            good = reference.default(key) if rng.random() < 0.3 else rng.choice(junk)
            node[leaf if rng.random() > 0.05 else leaf + "_typo"] = good
        if rng.random() < 0.2:
            tree[rng.choice(["unknown", "_comment", "camera.rotation_deg", ""])] = rng.choice(junk)
        path.write_text(json.dumps(tree), encoding="utf-8")  # json.dumps writes NaN / Infinity like sloppy tools do

        config = Config(user_file=path)
        effective = {key: config.get(key) for key in keys}
        assert SCHEMA.violated(effective) == []
        for key, value in effective.items():
            assert SCHEMA[key].validate(value) == value, key
        json.dumps(config.to_dict(include_secrets=True), allow_nan=False).encode("utf-8")
        # one change later the file holds only clean content
        assert config.set("content.duel_rounds", config.get("content.duel_rounds") % 9 + 1) is True
        clean = Config(user_file=path)
        assert clean.issues == () and {key: clean.get(key) for key in keys} == {key: config.get(key) for key in keys}
    assert files(tmp_path) == ["config.json"]  # none of it counted as a damaged file


def test_no_override_text_can_break_the_configuration():
    rng = random.Random(7)
    texts = ["", " ", "null", "true", "0", "-1", "1e999", "NaN", "auto", "[", "[]", "{}", "[1,2]", "a,b", "GPU,CPU", ",",
             '"', '"x"', "한글", "90", "0.5", "x" * 500, "12:30", "=", "ko", '["ko"]', "9" * 400, "\x00", "INFO"]
    for _ in range(60):
        chosen = rng.sample(SCHEMA.keys(), 12)
        cli = [f"{key}={rng.choice(texts)}" for key in chosen] + [rng.choice(texts)]
        environ = overrides_to_environ({key: rng.choice(texts) for key in rng.sample(SCHEMA.keys(), 12)})
        config = Config(environ=environ, cli=cli)
        effective = {key: config.get(key) for key in config.keys()}
        assert SCHEMA.violated(effective) == []
        for key, value in effective.items():
            assert SCHEMA[key].validate(value) == value, key


# ------------------------------------------------------------------------------------------------------------ snapshot
def test_snapshot_for_another_process():
    config = Config(cli={"camera.rotation_deg": 90, "app.title.ko": "거울", "perception.devices.pose": ["CPU"]})
    snapshot = config.to_dict()
    assert "admin_pin_hash" not in snapshot["app"]  # secrets stay home
    assert "admin_pin_hash" in config.to_dict(include_secrets=True)["app"]
    wire = json.loads(json.dumps(snapshot))  # plain JSON, as it would cross a pipe
    twin = Config.from_snapshot(wire)
    assert twin.to_dict() == snapshot and twin.issues == ()
    assert twin.source("camera.rotation_deg") == "snapshot" and twin.user_file is None
    snapshot["camera"]["rotation_deg"] = 0  # a snapshot is a copy
    assert config.get("camera.rotation_deg") == 90
    # a snapshot from a newer or broken sender cannot hurt the receiver
    wire["camera"]["rotation_deg"] = 33
    wire["future"] = {"x": 1}
    careful = Config.from_snapshot(wire)
    assert careful.get("camera.rotation_deg") == 0 and {issue.key for issue in careful.issues} == {"camera.rotation_deg", "future"}


def test_secret_values_stay_out_of_the_log(caplog):
    secret = "pbkdf2_sha256$1000$c2FsdHNhbHRzYWx0c2FsdA==$ZGlnZXN0ZGlnZXN0ZGlnZXN0ZGlnZXN0ZGlnZXN0MTI="
    other = secret.replace("MTI=", "MTM=")
    with caplog.at_level(logging.DEBUG, logger="posekiosk.core.config"):
        config = Config(cli={"app.admin_pin_hash": secret})
        Config(cli={"app.admin_pin_hash": "garbage-secret"})
        config.set("app.admin_pin_hash", other)
        config.set("audio.music", False)
    assert config.get("app.admin_pin_hash") == other
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "(hidden)" in text and secret not in text and other not in text and "garbage-secret" not in text
    # every change leaves a trace in the log - with the value, unless it is a secret
    assert "setting app.admin_pin_hash changed (saved)" in text
    assert "setting audio.music changed: True -> False (saved)" in text


# ------------------------------------------------------------------------------------------------------------- threads
def test_concurrent_readers_and_writers(tmp_path):
    path = tmp_path / "config.json"
    config = Config(user_file=path)
    errors: list[BaseException] = []
    notified: list[tuple] = []
    config.subscribe(lambda key, old, new: notified.append((key, new)))
    stop = threading.Event()

    def write_volume(name: str) -> None:
        try:
            for step in range(40):
                config.set(f"audio.volume.{name}", round(step / 40.0, 3), persist=False)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    def write_file() -> None:
        try:
            for step in range(8):
                config.set("content.duel_rounds", 1 + step)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def read() -> None:
        try:
            while not stop.wait(0.001):  # yields between reads: the test must not hog a core
                snapshot = config.to_dict()
                assert 0.0 <= snapshot["audio"]["volume"]["music"] <= 1.0
                assert config.get("zone.x_min") < config.get("zone.x_max")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    writers = [threading.Thread(target=write_volume, args=(name,)) for name in ("master", "speech", "effects", "music")]
    writers.append(threading.Thread(target=write_file))
    readers = [threading.Thread(target=read) for _ in range(2)]
    for thread in readers + writers:
        thread.start()
    for thread in writers:
        thread.join(timeout=30)
    stop.set()
    for thread in readers:
        thread.join(timeout=30)
    assert errors == []
    assert config.get("audio.volume.music") == round(39 / 40.0, 3) and config.get("content.duel_rounds") == 8
    assert stored(path) == {"content": {"duel_rounds": 8}}
    # each writer's notifications arrived complete and in the order it made its changes
    for name in ("master", "speech", "effects", "music"):
        values = [value for key, value in notified if key == f"audio.volume.{name}"]
        assert values == [round(step / 40.0, 3) for step in range(40)]
