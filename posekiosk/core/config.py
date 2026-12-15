"""Layered, validated configuration (docs/ARCHITECTURE.md section 12).

Layers, later ones win::

    schema defaults  <-  config\\default.json  <-  <data root>\\config.json  <-  environment        <-  command line
    (in this file)       (built-in, documented)    (user overrides)             POSEKIOSK_CFG__A__B=v      --set a.b=v

* The **schema** below declares every setting: type, range or allowed values, description, whether an administrator
  may change it while the kiosk runs, and an embedded default. It is checked when this module is imported, so a
  mistake in it fails every test run immediately.
* ``config\\default.json`` is the documented rendering of those defaults (``python -m posekiosk.core.config
  --write-default`` regenerates it; a test keeps the two identical). It is read as the built-in layer, so a site can
  ship different factory defaults without touching code, and a missing or damaged copy only costs a log line: the
  embedded defaults take over key by key.
* The **user file** holds only values that differ from the defaults. It is written atomically. Unknown keys and
  wrong values in it are reported (``Config.issues`` and the log) and ignored. A file that is not valid JSON is moved
  aside as ``config.damaged-<timestamp>.json`` and the kiosk starts on defaults. Saving reads the file as it is at
  that moment and lays only this process's own changes over it (under the lock file ``config.json.lock``), so a
  hand edit or another process's change made while the kiosk runs is never undone; such edits take effect at the
  next start or :meth:`Config.reload`.
* **Environment and command line** overrides are for development and test sessions; they are never written back.

Nothing in :class:`Config` raises because of what is on disk. The only exceptions are answers to a caller's own
mistake: :class:`ConfigKeyError` (no such setting), :class:`ConfigValueError` (value not acceptable) and
:class:`ConfigLockedError` (setting is fixed while the kiosk runs).

Typical use::

    config = load_config(paths, cli=args.config_overrides)
    angle = config.get("camera.rotation_deg")
    stop = config.subscribe(lambda key, old, new: ..., "audio")      # every change below "audio"
    config.set("audio.volume.master", 0.6)                           # validated, saved, listeners told
    engine_side = Config.from_snapshot(config.to_dict())             # another process, same effective values
"""
from __future__ import annotations

import argparse
import difflib
import json
import logging
import math
import numbers
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .paths import Paths, atomic_write_text, get_paths, interprocess_lock, read_bytes_retry

#: Prefix of environment overrides: ``POSEKIOSK_CFG__CAMERA__ROTATION_DEG=90`` sets ``camera.rotation_deg``.
ENV_PREFIX = "POSEKIOSK_CFG__"

Kind = Literal["bool", "int", "float", "str", "enum", "list"]
ItemKind = Literal["int", "float", "str"]
Listener = Callable[[str, Any, Any], None]

_log = logging.getLogger(__name__)
_MAX_FILE_BYTES = 1 << 20  # a configuration file larger than this is not a configuration file
_KEEP_DAMAGED = 5  # damaged user files kept aside
_MAX_LOGGED_ISSUES = 40
_SEGMENT = r"[a-z][a-z0-9_]*"
_KEY_RE = re.compile(rf"{_SEGMENT}(\.{_SEGMENT})+")
_TRUE_WORDS = frozenset({"true", "1", "yes", "on"})
_FALSE_WORDS = frozenset({"false", "0", "no", "off"})


class _Sentinel:
    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name


_MISSING: Any = _Sentinel("<missing>")
_UNSET: Any = _Sentinel("<back to default>")


# -------------------------------------------------------------------------------------------------------------- errors
class ConfigError(Exception):
    """Base class of every error raised by this module. ``key`` names the setting, ``problem`` says what is wrong."""

    def __init__(self, key: str, problem: str) -> None:
        super().__init__(key, problem)
        self.key = key
        self.problem = problem

    def __str__(self) -> str:
        return f"{self.key}: {self.problem}" if self.key else self.problem


class ConfigSchemaError(ConfigError):
    """The schema itself is inconsistent (a programming error, raised when the schema is built)."""


class ConfigKeyError(ConfigError, KeyError):
    """There is no setting with this key."""


class ConfigValueError(ConfigError, ValueError):
    """The value is not acceptable for this setting, or it would break a rule between settings."""


class ConfigLockedError(ConfigError):
    """The setting cannot be changed while the kiosk is running (configuration file or command line only)."""


# -------------------------------------------------------------------------------------------------------------- schema
@dataclass(frozen=True, slots=True)
class Setting:
    """One configuration value: where it lives, what it may hold, and who may change it."""

    key: str  #: dotted path, for example ``camera.rotation_deg``
    kind: Kind
    default: Any  #: embedded default, already in canonical form
    description: str  #: one line for the defaults file and for developers (not a user-interface string)
    minimum: float | None = None  #: inclusive lower bound of a number, or of every item of a numeric list
    maximum: float | None = None  #: inclusive upper bound
    choices: tuple[Any, ...] | None = None  #: allowed values (of the value, or of every list item)
    pattern: str | None = None  #: regular expression a text value (or every text item) must match in full
    max_length: int = 256  #: longest accepted text value or text item
    item_kind: ItemKind = "str"  #: element type of a list
    min_items: int = 0
    max_items: int = 64
    unique: bool = False  #: list items must be distinct
    nullable: bool = False  #: JSON null is accepted and means "not set"
    runtime: bool = True  #: an administrator may change it while the kiosk is running
    secret: bool = False  #: left out of snapshots and never echoed into logs or error messages

    # ------------------------------------------------------------------ validation
    def validate(self, value: Any) -> Any:
        """Return ``value`` in canonical form (built-in ``bool``/``int``/``float``/``str``/``list``).

        Raises :class:`ConfigValueError` when the value does not fit. Whole-number floats are accepted for integer
        settings and integers for float settings; booleans are never numbers.
        """
        if value is None:
            if self.nullable:
                return None
            raise ConfigValueError(self.key, "must not be null")
        if self.kind != "list":
            return self._scalar(value, self.kind)
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ConfigValueError(self.key, f"expected a list, got {self._show(value)}")
        if not self.min_items <= len(value) <= self.max_items:
            raise ConfigValueError(self.key, f"needs {self.min_items} to {self.max_items} items, got {len(value)}")
        items = [self._scalar(item, self.item_kind) for item in value]
        if self.unique and len(set(items)) != len(items):
            raise ConfigValueError(self.key, "must not contain the same item twice")
        return items

    def parse_text(self, text: str) -> Any:
        """Turn text from the environment, the command line or a text field into a validated value.

        Numbers, lists and quoted strings are read as JSON; booleans also accept yes/no/on/off/1/0; a list may be
        written ``a,b,c``; ``null`` clears a nullable setting. Raises :class:`ConfigValueError` like
        :meth:`validate`.
        """
        stripped = text.strip()
        if self.nullable and stripped.lower() in ("null", "none", ""):
            return None
        if self.kind == "bool":
            word = stripped.lower()
            if word in _TRUE_WORDS:
                return True
            if word in _FALSE_WORDS:
                return False
            raise ConfigValueError(self.key, f"expected true or false, got {self._show(text)}")
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = _MISSING
        if self.kind == "str":
            return self.validate(parsed if isinstance(parsed, str) else text)
        if self.kind == "list":
            if not isinstance(parsed, list):
                parsed = [self._item_from_text(part) for part in stripped.split(",") if part.strip()]
            return self.validate(parsed)
        if self.kind == "enum" and parsed is not _MISSING:
            try:
                return self.validate(parsed)
            except ConfigValueError:
                pass  # e.g. the word auto is not JSON but is a legal choice as plain text
            return self.validate(stripped)
        return self.validate(stripped if parsed is _MISSING else parsed)

    def constraint_text(self) -> str:
        """Short human-readable statement of what the setting accepts, used in the documented defaults file."""
        if self.kind == "bool":
            parts = ["true or false"]
        elif self.kind == "enum":
            parts = ["one of " + self._choices_text()]
        elif self.kind == "str":
            parts = ["one of " + self._choices_text() if self.choices else "text"]
        elif self.kind == "list":
            item = {"str": "text", "int": "whole numbers", "float": "numbers"}[self.item_kind]
            detail = f" from {self._choices_text()}" if self.choices else self._range_text()
            parts = [f"list of {item}{detail}"]
        else:
            word = "whole number" if self.kind == "int" else "number"
            parts = [f"{word}, one of {self._choices_text()}" if self.choices else word + self._range_text()]
        if self.nullable:
            parts.append("or null")
        if not self.runtime:
            parts.append("cannot be changed while the kiosk is running")
        if self.secret:
            parts.append("secret")
        return "; ".join(parts)

    # ------------------------------------------------------------------ helpers
    def _scalar(self, value: Any, kind: str) -> Any:
        if kind == "bool":
            if isinstance(value, bool):
                return value
            if type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_"):
                return bool(value)
            raise ConfigValueError(self.key, f"expected true or false, got {self._show(value)}")
        if kind == "enum":
            return self._choice(value)
        if kind == "str":
            if not isinstance(value, str):
                raise ConfigValueError(self.key, f"expected text, got {self._show(value)}")
            text = str(value)
            if len(text) > self.max_length:
                raise ConfigValueError(self.key, f"is longer than {self.max_length} characters")
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:  # a lone surrogate from a broken input device or a "\ud800" escape in a file
                raise ConfigValueError(self.key, "contains a character that cannot be stored") from None
            if self.pattern is not None and re.fullmatch(self.pattern, text) is None:
                raise ConfigValueError(self.key, f"{self._show(text)} does not have the required form")
            if self.choices is not None and text not in self.choices:
                raise ConfigValueError(self.key, f"must be one of {self._choices_text()}, got {self._show(text)}")
            return text
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ConfigValueError(self.key, f"expected a number, got {self._show(value)}")
        number: int | float
        try:
            if kind == "float":
                number = float(value)
            elif isinstance(value, numbers.Integral):
                number = int(value)
            else:
                as_float = float(value)
                number = int(as_float) if as_float.is_integer() else as_float  # 90.0 is the integer 90
        except (OverflowError, ValueError, TypeError):  # e.g. an integer too large to be a float
            raise ConfigValueError(self.key, f"is not a usable number: {self._show(value)}") from None
        if isinstance(number, float) and not math.isfinite(number):
            raise ConfigValueError(self.key, "must be a finite number")
        if kind == "int" and not isinstance(number, int):
            raise ConfigValueError(self.key, f"expected a whole number, got {self._show(value)}")
        if self.minimum is not None and number < self.minimum:
            raise ConfigValueError(self.key, f"must be at least {_num(self.minimum)}, got {self._show(number)}")
        if self.maximum is not None and number > self.maximum:
            raise ConfigValueError(self.key, f"must be at most {_num(self.maximum)}, got {self._show(number)}")
        if self.choices is not None and number not in self.choices:
            raise ConfigValueError(self.key, f"must be one of {self._choices_text()}, got {self._show(number)}")
        return number

    def _choice(self, value: Any) -> Any:
        for choice in self.choices or ():
            if isinstance(choice, bool) or isinstance(value, bool):
                if value is choice:
                    return choice
            elif isinstance(choice, str):
                if isinstance(value, str) and value == choice:
                    return choice
            elif isinstance(value, numbers.Real) and value == choice:  # 90.0 is the choice 90
                return choice
        raise ConfigValueError(self.key, f"must be one of {self._choices_text()}, got {self._show(value)}")

    def _item_from_text(self, part: str) -> Any:
        part = part.strip()
        if self.item_kind == "str":
            return part
        try:
            return json.loads(part)
        except ValueError:
            return part

    def _choices_text(self) -> str:
        return ", ".join(json.dumps(choice, ensure_ascii=False) for choice in self.choices or ())

    def _range_text(self) -> str:
        if self.minimum is not None and self.maximum is not None:
            return f" from {_num(self.minimum)} to {_num(self.maximum)}"
        if self.minimum is not None:
            return f" of at least {_num(self.minimum)}"
        if self.maximum is not None:
            return f" of at most {_num(self.maximum)}"
        return ""

    def _show(self, value: Any) -> str:
        if self.secret:
            return "a hidden value"
        try:
            text = repr(value)
        except Exception:
            text = f"<{type(value).__name__}>"
        return text if len(text) <= 60 else text[:57] + "..."


@dataclass(frozen=True, slots=True)
class Rule:
    """A condition that involves more than one setting, for example ``zone.x_min < zone.x_max``."""

    keys: tuple[str, ...]  #: the settings the rule reads
    description: str
    check: Callable[[Mapping[str, Any]], bool]  #: receives every effective value by dotted key


@dataclass(frozen=True, slots=True)
class ConfigIssue:
    """Something in a configuration source that was ignored. Shown in the log and on the diagnostics page."""

    source: str  #: "defaults", "user", "environment", "command_line" or "snapshot"
    key: str  #: dotted key, or "" when the whole source is affected
    problem: str


class Schema:
    """The full set of settings and rules. Immutable after construction; construction verifies consistency."""

    def __init__(
        self,
        settings: Iterable[Setting],
        rules: Iterable[Rule] = (),
        sections: Mapping[str, str] | None = None,
    ) -> None:
        self.settings: tuple[Setting, ...] = tuple(settings)
        self.rules: tuple[Rule, ...] = tuple(rules)
        self.sections: dict[str, str] = dict(sections or {})  #: group path -> one-line description
        self._by_key: dict[str, Setting] = {}
        self._groups: dict[str, list[str]] = {"": []}  # group path -> leaf keys below it
        self._verify()

    # ------------------------------------------------------------------ lookup
    def __contains__(self, key: object) -> bool:
        return key in self._by_key

    def __getitem__(self, key: str) -> Setting:
        try:
            return self._by_key[key]
        except KeyError:
            raise ConfigKeyError(key, "no such setting" + self.hint(key)) from None

    def __iter__(self) -> Iterator[Setting]:
        return iter(self.settings)

    def __len__(self) -> int:
        return len(self.settings)

    def get(self, key: str) -> Setting | None:
        """The setting with this key, or None."""
        return self._by_key.get(key)

    def keys(self) -> tuple[str, ...]:
        """Every setting key in declaration order."""
        return tuple(self._by_key)

    def is_group(self, path: str) -> bool:
        """True when ``path`` is a section or sub-section (``"camera"``, ``"audio.volume"``); "" is the root."""
        return path in self._groups

    def keys_below(self, path: str) -> tuple[str, ...]:
        """The setting keys at or below ``path`` (a setting key, a group, or "" for everything)."""
        if path in self._by_key:
            return (path,)
        try:
            return tuple(self._groups[path])
        except KeyError:
            raise ConfigKeyError(path, "no such setting or section" + self.hint(path)) from None

    def defaults(self) -> dict[str, Any]:
        """A fresh flat mapping ``key -> embedded default``."""
        return {setting.key: _copy(setting.default) for setting in self.settings}

    def hint(self, key: str) -> str:
        """`` (did you mean 'x'?)`` for a mistyped key, else an empty string."""
        if not isinstance(key, str):
            return ""
        close = difflib.get_close_matches(key, [*self._by_key, *(g for g in self._groups if g)], n=1, cutoff=0.6)
        return f" (did you mean {close[0]!r}?)" if close else ""

    # ------------------------------------------------------------------ trees
    def flatten(self, tree: Mapping[str, Any], source: str, issues: list[ConfigIssue]) -> dict[str, Any]:
        """Validate a nested mapping (a parsed JSON file) and return ``key -> canonical value`` for what is usable.

        Unknown keys, wrong types and out-of-range values are appended to ``issues`` and left out. Names that start
        with an underscore are comments and are skipped silently.
        """
        found: dict[str, Any] = {}

        def walk(node: Mapping[str, Any], prefix: str) -> None:
            for name, value in node.items():
                if not isinstance(name, str) or name.startswith("_"):
                    continue
                key = f"{prefix}.{name}" if prefix else name
                setting = self._by_key.get(key)
                if setting is not None:
                    try:
                        found[key] = setting.validate(value)
                    except ConfigValueError as exc:
                        issues.append(ConfigIssue(source, key, exc.problem))
                elif name and key in self._groups:
                    if isinstance(value, Mapping):
                        walk(value, key)
                    else:
                        issues.append(ConfigIssue(source, key, "expected an object holding settings"))
                else:
                    issues.append(ConfigIssue(source, key or '""', "unknown setting" + self.hint(key)))

        walk(tree, "")
        return found

    def nest(self, flat: Mapping[str, Any]) -> dict[str, Any]:
        """Turn ``key -> value`` into the nested form used in files, in declaration order."""
        tree: dict[str, Any] = {}
        for setting in self.settings:
            if setting.key not in flat:
                continue
            *groups, leaf = setting.key.split(".")
            node = tree
            for group in groups:
                node = node.setdefault(group, {})
            node[leaf] = _copy(flat[setting.key])
        return tree

    def violated(self, values: Mapping[str, Any]) -> list[Rule]:
        """The rules that ``values`` (a complete flat mapping) does not satisfy."""
        broken: list[Rule] = []
        for rule in self.rules:
            try:
                ok = bool(rule.check(values))
            except Exception:  # a rule must never take the kiosk down; treat a failing check as "not satisfied"
                ok = False
            if not ok:
                broken.append(rule)
        return broken

    # ------------------------------------------------------------------ documents
    def render_document(self, values: Mapping[str, Any] | None = None) -> str:
        """The documented defaults file: every setting with its description and constraints as ``_name`` comments."""
        flat = self.defaults() if values is None else values
        document: dict[str, Any] = {"_": _DEFAULTS_NOTE}
        for setting in self.settings:
            parts = setting.key.split(".")
            node = document
            for depth, group in enumerate(parts[:-1], start=1):
                child = node.get(group)
                if child is None:
                    child = node[group] = {}
                    about = self.sections.get(".".join(parts[:depth]))
                    if about:
                        child["_"] = about
                node = child
            node["_" + parts[-1]] = f"{setting.description} [{setting.constraint_text()}]"
            node[parts[-1]] = _copy(flat[setting.key])
        return json.dumps(document, indent=2, ensure_ascii=False) + "\n"

    def render_overrides(self, overrides: Mapping[str, Any]) -> str:
        """The user file: a note plus the given overrides in nested form."""
        return json.dumps({"_": _USER_NOTE, **self.nest(overrides)}, indent=2, ensure_ascii=False) + "\n"

    # ------------------------------------------------------------------ consistency
    def _verify(self) -> None:
        problems: list[str] = []
        for setting in self.settings:
            key = setting.key
            if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
                problems.append(f"{key!r}: keys are lower-case words joined by dots, at least section.name")
                continue
            if key in self._by_key:
                problems.append(f"{key}: declared twice")
                continue
            self._by_key[key] = setting
            parts = key.split(".")
            self._groups[""].append(key)
            for depth in range(1, len(parts)):
                self._groups.setdefault(".".join(parts[:depth]), []).append(key)
            problems.extend(f"{key}: {problem}" for problem in _setting_problems(setting))
        for key in self._by_key:
            if key in self._groups:
                problems.append(f"{key}: is both a setting and a section")
        for path, about in self.sections.items():
            if path not in self._groups or not path:
                problems.append(f"section text for {path!r}, which is not a section")
            elif not about or "\n" in about:
                problems.append(f"section text for {path!r} must be one non-empty line")
        for top in sorted({key.split(".")[0] for key in self._by_key}):
            if top not in self.sections:
                problems.append(f"section {top!r} has no description")
        for rule in self.rules:
            unknown = [key for key in rule.keys if key not in self._by_key]
            if unknown or not rule.keys:
                problems.append(f"rule {rule.description!r} refers to unknown settings {unknown}")
        if not problems:
            problems.extend(f"defaults break the rule {rule.description!r}" for rule in self.violated(self.defaults()))
        if problems:
            raise ConfigSchemaError("", "inconsistent configuration schema: " + "; ".join(problems))


def _setting_problems(setting: Setting) -> list[str]:
    problems: list[str] = []
    if setting.kind not in ("bool", "int", "float", "str", "enum", "list"):
        return [f"unknown kind {setting.kind!r}"]
    if not setting.description.strip() or "\n" in setting.description:
        problems.append("needs a one-line description")
    if setting.kind == "enum" and not setting.choices:
        problems.append("an enum needs choices")
    if setting.kind == "list" and setting.item_kind not in ("int", "float", "str"):
        problems.append(f"unknown item kind {setting.item_kind!r}")
    if setting.minimum is not None and setting.maximum is not None and setting.minimum > setting.maximum:
        problems.append("minimum is above maximum")
    if setting.min_items > setting.max_items:
        problems.append("min_items is above max_items")
    if setting.pattern is not None:
        try:
            re.compile(setting.pattern)
        except re.error as exc:
            problems.append(f"pattern does not compile ({exc})")
            return problems
    try:
        canonical = setting.validate(setting.default)
    except ConfigValueError as exc:
        problems.append(f"default is not valid: {exc.problem}")
        return problems
    if canonical != setting.default or type(canonical) is not type(setting.default):
        problems.append(f"default {setting.default!r} must be written in canonical form {canonical!r}")
    if isinstance(canonical, list) and any(type(a) is not type(b) for a, b in zip(canonical, setting.default)):
        problems.append("default list items must be written in canonical form")
    return problems


def _less(lower: str, upper: str) -> Rule:
    return Rule((lower, upper), f"{lower} must be below {upper}", lambda values: values[lower] < values[upper])


def _member(item: str, collection: str) -> Rule:
    return Rule(
        (item, collection), f"{item} must be one of {collection}", lambda values: values[item] in values[collection]
    )


def _num(value: float) -> str:
    return f"{value:g}"


def _copy(value: Any) -> Any:
    return list(value) if isinstance(value, list) else value


_DEFAULTS_NOTE = (
    "PoseKiosk - built-in default configuration. Generated from the schema in posekiosk/core/config.py "
    "(regenerate: python -m posekiosk.core.config --write-default). To configure a kiosk do not edit this file: put only "
    "the settings you want to change into config.json in the data folder (var by default), with the same nesting. "
    "Names that start with an underscore are comments. Layers, later ones win: this file, the user file, environment "
    "variables (POSEKIOSK_CFG__SECTION__NAME=value), command line (--set section.name=value)."
)
_USER_NOTE = (
    "PoseKiosk - user settings. Only values that differ from config/default.json are stored here; the "
    "application rewrites this file when an administrator changes a setting. Hand edits take effect at the next start."
)

# ---------------------------------------------------------------------------------------------- the settings themselves
_NO_CONTROL = r"[^\x00-\x1f\x7f]*"  # single-line text
_ID = r"[a-z0-9][a-z0-9_-]{0,63}"
_CAPTURE_MODE = r"[1-9][0-9]{2,4}x[1-9][0-9]{2,4}(@[1-9][0-9]{0,2})?(:[A-Za-z0-9]{3,4})?"  # 1920x1080@30:MJPG
_DEVICE = r"(CPU|GPU|NPU)(\.[0-9])?"  # OpenVINO device name, optionally with an index
_PIN_HASH = r"pbkdf2_sha256\$[1-9][0-9]{3,6}\$[A-Za-z0-9+/]{11,88}={0,2}\$[A-Za-z0-9+/]{22,88}={0,2}"
#: Hash of the factory PIN (posekiosk.core.security.DEFAULT_PIN); a test keeps the two in step.
_FACTORY_PIN_HASH = "pbkdf2_sha256$600000$azy97LoFK7L4ocRO7JTbWA==$uoyamsj93T4QWrlmH3Ne8DxCZ5UyN8d45sZfqhJbKGE="

_SECTIONS: dict[str, str] = {
    "app": "Application behaviour: titles, languages, idle handling, administrator access.",
    "app.title": "Product title per language (a working title from the project documents; put the product name here).",
    "app.attract": "The screen shown while nobody is taking part.",
    "display": "How the user interface is fitted to the screen. Nothing is tied to the development monitor.",
    "camera": "Camera selection and capture. Nothing is tied to the development camera.",
    "geometry": "Nominal camera model used until the camera has been calibrated; calibration replaces these values.",
    "zone": "Floor rectangle, in metres, in which a person counts as a participant rather than a bystander.",
    "perception": "Pose estimation: network, devices and the frame-time governor.",
    "perception.devices": "OpenVINO device preference per pipeline stage, best first; the engine falls back along it.",
    "scoring": "Run-time thresholds and timings of the exercise automaton (docs/ARCHITECTURE.md section 9.4).",
    "content": "Which courses are offered and how long the sessions are.",
    "audio": "Speech, sound effects and music.",
    "audio.volume": "Volumes from 0 (silent) to 1 (full); each channel is multiplied by master.",
    "data": "What is recorded in the local database. Images are never recorded.",
    "kiosk": "Unattended operation: supervision and the daily maintenance restart.",
    "privacy": "Privacy safeguards.",
    "logging": "Log files under the data folder (one per process).",
}

_SETTINGS: tuple[Setting, ...] = (
    # ------------------------------------------------------------------ app
    Setting("app.title.ko", "str", "AI 인체 골격 추정 인터랙티브 교육 디바이스",
            "Title shown to visitors in Korean.", pattern=_NO_CONTROL, max_length=80),
    Setting("app.title.en", "str", "AI Human Pose Estimation Interactive Education Kiosk",
            "Title shown to visitors in English.", pattern=_NO_CONTROL, max_length=80),
    Setting("app.languages", "list", ["ko", "en"],
            "Languages a visitor can choose, in menu order, as two-letter codes; each needs a text catalogue.",
            pattern=r"[a-z]{2}", min_items=1, max_items=8, unique=True),
    Setting("app.default_language", "str", "ko",
            "Language every visitor session starts in; must be one of app.languages.", pattern=r"[a-z]{2}"),
    Setting("app.idle_timeout_s", "float", 45.0,
            "Seconds without a participant or any input before a visitor screen returns to the attract screen.",
            minimum=5.0, maximum=3600.0),
    Setting("app.attract.enabled", "bool", True,
            "Play the attract loop while nobody is taking part (false: show only the invitation to join)."),
    Setting("app.attract.show_mirror", "bool", True,
            "Show the live mirror image behind the attract content, so that passers-by see themselves."),
    Setting("app.admin_pin_hash", "str", _FACTORY_PIN_HASH,
            "Salted PBKDF2-HMAC-SHA256 hash of the administrator PIN, never the PIN itself. The built-in value is the "
            "hash of the factory PIN from the operator manual; removing a stored value brings the factory PIN back.",
            pattern=_PIN_HASH, secret=True),
    Setting("app.admin_pin_must_change", "bool", True,
            "True until the factory PIN has been replaced: the admin area demands a new PIN before anything else."),
    Setting("app.admin_idle_timeout_s", "float", 180.0,
            "Seconds without input after which the admin area closes itself, so it is never left open to visitors.",
            minimum=15.0, maximum=3600.0),
    Setting("app.survey_enabled", "bool", True,
            "Ask the satisfaction question (1 to 5) after a session; the answers feed the user-satisfaction KPI."),
    Setting("app.restart_private_mb", "int", 1500,
            "Memory safety net: when nobody takes part (attract, approach or join screen for 20 s, or 60 s while "
            "somebody stands in the zone; no player, nobody in view engaged or raising a hand) and the kiosk app's "
            "private memory exceeds this many megabytes, it exits with the "
            "supervisor's restart code and comes back fresh within seconds (0 switches the check off).",
            minimum=0, maximum=65536),
    # ------------------------------------------------------------------ display
    Setting("display.contrast", "enum", "normal",
            "Contrast of the visitor screens: \"high\" brightens secondary text and edges, makes glass panels opaque, "
            "switches glows off and draws the live skeleton thicker (for bright rooms or low-vision visitors).",
            choices=("normal", "high")),
    Setting("display.rotation_deg", "enum", "auto",
            "Rotation of the interface relative to the screen as Windows reports it. \"auto\" lets the application "
            "decide from the reported screen shape; a number forces it, for a panel that Windows reports unrotated.",
            choices=("auto", 0, 90, 180, 270)),
    Setting("display.fit_mode", "enum", "auto",
            "How the interface is fitted to the screen: \"auto\" turns it automatically (only a stretched bar panel "
            "that Windows reports landscape) and re-flows it to the screen's shape; \"tower\" keeps the fixed 1337 x "
            "3840 layout with black bars; \"rotate_90\" / \"rotate_270\" turn it for a panel that Windows reports "
            "unrotated. A number in display.rotation_deg (or --rotate) still decides the rotation. Chosen on the "
            "start-up display check or in the admin Settings (applies at once).",
            choices=("auto", "tower", "rotate_90", "rotate_270")),
    Setting("display.fit_prompt", "enum", "on_change",
            "When the start-up display check asks how to fit the screen: \"on_change\" on the first start and "
            "whenever the screen (name, resolution, orientation) differs from display.fit_screen, \"always\" at every "
            "start, \"never\" never (display.fit_mode applies silently). Preview, simulator and test runs never ask.",
            choices=("on_change", "always", "never")),
    Setting("display.fit_prompt_seconds", "int", 20,
            "Seconds the display check waits before it takes its default choice by itself, so an unattended restart "
            "never waits for an answer (input restarts the countdown, up to 180 s in all).", minimum=3, maximum=120),
    Setting("display.fit_screen", "str", "",
            "The screen display.fit_mode was chosen for (name|WIDTHxHEIGHT|orientation|Windows rotation), written by "
            "the display check; empty = none remembered, so the next start asks.", pattern=_NO_CONTROL,
            max_length=200),
    Setting("display.design_width", "int", 1337,
            "Width in pixels of the logical design canvas (the 79-inch bar panel in portrait is 1337 x 3840). The "
            "canvas is scaled uniformly to whatever screen is attached.", minimum=320, maximum=16384, runtime=False),
    Setting("display.design_height", "int", 3840,
            "Height in pixels of the logical design canvas.", minimum=320, maximum=16384, runtime=False),
    Setting("display.preview_scale", "float", 0.35,
            "Size of the development preview window as a fraction of the design canvas (0.35 gives 468 x 1344).",
            minimum=0.05, maximum=1.0),
    Setting("display.always_on_top", "bool", True,
            "Keep the kiosk window above every other window (not applied to a preview window)."),
    Setting("display.hide_cursor", "bool", True,
            "Hide the mouse pointer on visitor screens (not applied to a preview window)."),
    # ------------------------------------------------------------------ camera
    Setting("camera.device", "str", "auto",
            "Which camera to open: \"auto\" for the best working device, a number such as \"0\" for an index, or any "
            "part of the device name as Windows lists it.", pattern=r"[^\x00-\x1f\x7f]+", max_length=200),
    Setting("camera.preferred_modes", "list", ["1920x1080@30", "1280x720@30"],
            "Capture modes to try first, best first, written WIDTHxHEIGHT[@FPS][:FOURCC], e.g. \"1920x1080@30:MJPG\". "
            "If none is available the engine ranks the camera's own modes: frame rate, then resolution, then "
            "uncompressed over MJPEG.",
            pattern=_CAPTURE_MODE, max_items=16, unique=True),
    Setting("camera.rotation_deg", "int", 0,
            "Clockwise rotation in degrees applied to every captured frame before anything else, for a camera "
            "mounted on its side.", choices=(0, 90, 180, 270)),
    Setting("camera.mirror_display", "bool", True,
            "Show the video mirrored, as a mirror would. Display only: detection and geometry use the unmirrored "
            "image."),
    Setting("camera.exposure_lock", "bool", False,
            "Hold exposure and white balance fixed where the driver allows, which stops auto-exposure hunting and "
            "frame-time jitter under stable lighting. Off by default because venue lighting changes during the day."),
    Setting("camera.power_line_hz", "int", 60,
            "Mains frequency for the camera's anti-flicker filter where the driver supports it: 60 (Korea), 50, or 0 "
            "to leave the driver's own setting alone.", choices=(0, 50, 60)),
    Setting("camera.backlight_compensation", "int", -1,
            "Backlight compensation where the driver supports it, for visitors standing in front of a bright window: 1 "
            "on, 0 off, or -1 to leave the driver's own setting alone.", choices=(-1, 0, 1)),
    # ------------------------------------------------------------------ geometry
    Setting("geometry.hfov_deg", "float", 75.0,
            "Horizontal field of view in degrees of the frame as processed (after camera.rotation_deg).",
            minimum=20.0, maximum=170.0),
    Setting("geometry.height_m", "float", 1.9,
            "Height of the camera lens above the floor in metres.", minimum=0.2, maximum=4.0),
    Setting("geometry.pitch_deg", "float", 20.0,
            "Downward tilt of the camera in degrees (positive looks down).", minimum=-45.0, maximum=89.0),
    Setting("geometry.roll_deg", "float", 0.0,
            "Rotation of the camera about its optical axis in degrees (normally 0).", minimum=-45.0, maximum=45.0),
    Setting("geometry.k1", "float", 0.0,
            "Single radial lens-distortion coefficient (0 = ideal pinhole).", minimum=-1.0, maximum=1.0),
    Setting("geometry.calibrated", "bool", False,
            "True once the values above come from a calibration rather than from these nominal defaults."),
    # ------------------------------------------------------------------ zone
    Setting("zone.x_min", "float", -1.0,
            "Edge of the participant zone toward the visitor's right, metres from the camera axis.",
            minimum=-5.0, maximum=5.0),
    Setting("zone.x_max", "float", 1.0,
            "Edge of the participant zone toward the visitor's left, metres from the camera axis.",
            minimum=-5.0, maximum=5.0),
    Setting("zone.distance_min", "float", 1.5,
            "Nearest distance from the kiosk, in metres, at which a person can take part.", minimum=0.3, maximum=10.0),
    Setting("zone.distance_max", "float", 3.5,
            "Farthest distance from the kiosk, in metres, at which a person can take part.", minimum=0.3, maximum=10.0),
    # ------------------------------------------------------------------ perception
    Setting("perception.backend", "str", "blazepose",
            "Pose network family. \"blazepose\" is the licence-clean default; a family whose licence or training data "
            "restricts commercial use is refused unless perception.allow_restricted_models is true.",
            pattern=r"[a-z][a-z0-9_]{0,31}"),
    Setting("perception.model_size", "str", "heavy",
            "Pose landmark network: lite, full or heavy (BlazePose GHUM). heavy is the most accurate and the default "
            "(about 2.3 ms per person on the NPU); the engine reads it at start. Admin Settings > Pose model.",
            pattern=r"[a-z0-9][a-z0-9_]{0,15}"),
    Setting("perception.devices.detector", "list", ["NPU", "GPU", "CPU"],
            "Devices for the person detector, best first. On the NPU its input crops are cut on "
            "perception.npu_crop_device and the fused GPU detector is kept ready as a warm standby.",
            pattern=_DEVICE, min_items=1, max_items=4, unique=True),
    Setting("perception.devices.pose", "list", ["NPU", "GPU", "CPU"],
            "Devices for the pose network, best first. On the NPU its input crops are cut on "
            "perception.npu_crop_device and the fused GPU pose graph is kept ready as a warm standby.",
            pattern=_DEVICE, min_items=1, max_items=4, unique=True),
    Setting("perception.npu_crop_device", "enum", "GPU",
            "Where the input crops of networks on the NPU are cut (the NPU cannot take camera frames itself): GPU (a "
            "small f32 graph, steady when the processor is busy) or CPU (no GPU work, but slower under CPU load).",
            choices=("GPU", "CPU"), runtime=False),
    Setting("perception.npu_watchdog_ms", "float", 500.0,
            "Milliseconds an NPU request may take before the NPU counts as lost; both pipeline stages then switch to "
            "the GPU standby within the same frame (normal answers take 1-12 ms).",
            minimum=50.0, maximum=5000.0, runtime=False),
    Setting("perception.npu_restart_on_loss", "bool", True,
            "After the NPU was lost, restart the engine at the next idle moment (attract screen, nobody playing, "
            "10 s) to get it back; until then the GPU standby runs."),
    Setting("perception.npu_max_losses_per_day", "int", 2,
            "NPU losses within 24 hours after which the engine no longer restarts for the NPU and starts without it "
            "(quarantine) until the oldest of them is a day old; then it restarts at the next idle moment to use the "
            "NPU again (with perception.npu_restart_on_loss). An engine ended by a restart of the PC, a power cut or a "
            "sign-out does not count.", minimum=1, maximum=10),
    Setting("perception.allow_restricted_models", "bool", False,
            "Allow networks whose licence or training data restricts commercial use (comparison measurements only; "
            "never on a delivered kiosk).", runtime=False),
    Setting("perception.governor_budget_ms", "float", 33.0,
            "Frame-time budget in milliseconds, from frame arrival to published result, that the governor holds by "
            "stepping the network size, device or resolution down (33 ms is one frame at 30 frames per second).",
            minimum=5.0, maximum=200.0),
    # ------------------------------------------------------------------ scoring
    Setting("scoring.theta_in", "float", 0.7,
            "Live score at or above which a pose counts as reached (0 to 1).", minimum=0.05, maximum=1.0),
    Setting("scoring.theta_out", "float", 0.55,
            "Live score below which a reached pose counts as lost again; must be below scoring.theta_in.",
            minimum=0.0, maximum=0.95),
    Setting("scoring.enter_s", "float", 0.3,
            "Seconds the score must stay at or above theta_in before a movement step completes.",
            minimum=0.0, maximum=5.0),
    Setting("scoring.grace_s", "float", 0.8,
            "Seconds a hold may dip below theta_out before it counts as left.", minimum=0.0, maximum=10.0),
    Setting("scoring.gate_freeze_s", "float", 2.0,
            "Seconds hold credit stays frozen while the camera cannot see well enough to judge.",
            minimum=0.0, maximum=30.0),
    Setting("scoring.drain_rate", "float", 0.5,
            "Hold credit lost per second while out of the pose (seconds per second).", minimum=0.0, maximum=10.0),
    Setting("scoring.difficulty_scale", "float", 1.0,
            "Multiplies every tolerance of every exercise: above 1 is more forgiving, below 1 stricter.",
            minimum=0.5, maximum=2.0),
    Setting("scoring.hold_scale", "float", 1.0,
            "Multiplies every authored hold time (the admin 'hold time' setting); content.hold_seconds_override, "
            "when set, wins over it.", minimum=0.5, maximum=2.0),
    Setting("scoring.adapt_range", "bool", True,
            "Adapt targets to the comfortable range a visitor demonstrates (bounded; both the personal and the "
            "absolute result are reported)."),
    # ------------------------------------------------------------------ content
    Setting("content.default_course_ids", "list", [],
            "Ids of the courses offered on the course menu, in this order. Empty: every course in the built-in and "
            "user libraries, in library order.", pattern=_ID, max_items=64, unique=True),
    Setting("content.hold_seconds_override", "float", None,
            "If set, every hold lasts this many seconds instead of the time authored in the exercise (for "
            "demonstrations and busy events). null uses the authored times.",
            minimum=1.0, maximum=120.0, nullable=True),
    Setting("content.duel_rounds", "int", 3, "Number of rounds in a two-player duel.", minimum=1, maximum=9),
    # ------------------------------------------------------------------ audio
    Setting("audio.speech", "bool", True, "Speak coaching cues when a voice for the current language is installed."),
    Setting("audio.effects", "bool", True, "Play sound effects (countdown, success, repetition)."),
    Setting("audio.music", "bool", True, "Play background music."),
    Setting("audio.volume.master", "float", 0.8, "Overall volume.", minimum=0.0, maximum=1.0),
    Setting("audio.volume.speech", "float", 1.0, "Volume of spoken cues.", minimum=0.0, maximum=1.0),
    Setting("audio.volume.effects", "float", 0.7, "Volume of sound effects.", minimum=0.0, maximum=1.0),
    Setting("audio.volume.music", "float", 0.35, "Volume of background music.", minimum=0.0, maximum=1.0),
    # ------------------------------------------------------------------ data
    Setting("data.retention_days", "int", 365,
            "Days that session records (anonymous scores, timings, survey answers) are kept before they are purged. "
            "0 keeps them for ever.", minimum=0, maximum=3650),
    Setting("data.store_traces", "bool", False,
            "Also store the keypoint trace of every attempt (coordinates only, never images) for research."),
    # ------------------------------------------------------------------ kiosk
    Setting("kiosk.watchdog_s", "float", 10.0,
            "Seconds without a heartbeat from the engine or the application before the supervisor restarts it.",
            minimum=2.0, maximum=300.0),
    Setting("kiosk.nightly_restart_time", "str", "04:00",
            "Local time, HH:MM in 24-hour form, of the daily maintenance restart (done only while nobody is taking "
            "part). An empty text disables it.", pattern=r"((?:[01][0-9]|2[0-3]):[0-5][0-9])?"),
    # ------------------------------------------------------------------ privacy
    Setting("privacy.notice_required", "bool", True,
            "Show the privacy notice (the camera is used to analyse posture; no images are stored) before a session."),
    Setting("privacy.never_store_frames", "bool", True,
            "Camera frames are never written to disk. A test recording with frames is possible only after this has "
            "been set to false in the configuration file or on the command line and the kiosk has been restarted.",
            runtime=False),
    # ------------------------------------------------------------------ logging
    Setting("logging.level", "str", "INFO", "Least severe level that is written to the log files.",
            choices=("DEBUG", "INFO", "WARNING", "ERROR")),
    Setting("logging.max_file_mb", "int", 5,
            "Size in megabytes at which a log file is rotated.", minimum=1, maximum=100),
    Setting("logging.backup_count", "int", 5,
            "Rotated log files kept per process.", minimum=1, maximum=20),
)

_RULES: tuple[Rule, ...] = (
    _member("app.default_language", "app.languages"),
    _less("zone.x_min", "zone.x_max"),
    _less("zone.distance_min", "zone.distance_max"),
    _less("scoring.theta_out", "scoring.theta_in"),
)

#: The kiosk's configuration schema. Building it validates every embedded default (import-time check).
SCHEMA = Schema(_SETTINGS, _RULES, _SECTIONS)


# -------------------------------------------------------------------------------------------------------------- config
class Config:
    """The effective configuration of one process. Thread-safe.

    Reading never blocks on writers for longer than a dictionary copy. Writers are serialised; listeners are called
    on the writing thread, in the order the changes were applied, after the change is visible to readers. Listeners
    must return quickly and must not wait for another thread that itself writes to the configuration.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        *,
        defaults_file: str | os.PathLike[str] | None = None,
        user_file: str | os.PathLike[str] | None = None,
        environ: Mapping[str, str] | None = None,
        cli: Sequence[str] | Mapping[str, Any] | None = None,
    ) -> None:
        """Build a configuration from the given sources; every source is optional.

        ``Config()`` is the embedded defaults in memory only. ``defaults_file`` is the built-in layer
        (``config\\default.json``), ``user_file`` the persistent override layer, ``environ`` a mapping searched for
        ``POSEKIOSK_CFG__...`` names, ``cli`` either ``["section.name=value", ...]`` or ``{"section.name": value}``.
        """
        self._schema = schema if schema is not None else SCHEMA
        self._lock = threading.Lock()  # guards the layers, listeners and issues; never held while calling out
        self._write_lock = threading.RLock()  # serialises writers, saving and listener calls
        self._listeners: list[tuple[str, Listener]] = []
        self._issues: list[ConfigIssue] = []
        self._user_file = Path(user_file) if user_file is not None else None
        self._user: dict[str, Any] = {}
        self._session: dict[str, Any] = {}  # start-up overrides and unsaved run-time changes
        self._session_source: dict[str, str] = {}
        self._dirty: dict[str, Any] = {}  # changes not yet written to the user file (writers only)
        self._defaults = self._load_defaults(Path(defaults_file) if defaults_file is not None else None)
        if self._user_file is not None:
            _, self._user = self._load_user()
        if environ is not None:
            self._add_layer(self._parse_layer(_environment_items(environ), "environment"), "environment")
        if cli:
            self._add_layer(self._parse_layer(self._cli_items(cli), "command_line"), "command_line")
        self._report()

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def load(
        cls,
        paths: Paths | None = None,
        *,
        cli: Sequence[str] | Mapping[str, Any] | None = None,
        environ: Mapping[str, str] | None = None,
        schema: Schema | None = None,
    ) -> Config:
        """The configuration of a kiosk process: built-in defaults, user file, environment, command line.

        ``paths`` defaults to :func:`posekiosk.core.paths.get_paths`; ``environ`` defaults to the process environment.
        Never raises because of file contents.
        """
        where = paths if paths is not None else get_paths()
        return cls(
            schema,
            defaults_file=where.default_config_file,
            user_file=where.config_file,
            environ=os.environ if environ is None else environ,
            cli=cli,
        )

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any], *, schema: Schema | None = None) -> Config:
        """Rebuild the effective values of another process from its :meth:`to_dict`. In memory only.

        Values the snapshot does not carry (secrets, unless they were included) keep their defaults; anything
        invalid is reported in :attr:`issues` and ignored.
        """
        config = cls(schema)
        issues: list[ConfigIssue] = []
        values = config._schema.flatten(snapshot, "snapshot", issues)
        with config._lock:
            config._issues.extend(issues)
        config._add_layer(values, "snapshot")
        config._report(only="snapshot")
        return config

    # ------------------------------------------------------------------ reading
    @property
    def schema(self) -> Schema:
        """The schema this configuration follows (types, ranges, descriptions, run-time flags)."""
        return self._schema

    @property
    def user_file(self) -> Path | None:
        """Where overrides are saved, or None for an in-memory configuration."""
        return self._user_file

    @property
    def issues(self) -> tuple[ConfigIssue, ...]:
        """Everything that was found wrong in the sources and ignored."""
        with self._lock:
            return tuple(self._issues)

    def get(self, key: str) -> Any:
        """The effective value of a setting (``"camera.rotation_deg"``) or a nested dict of a section (``"zone"``).

        Raises :class:`ConfigKeyError` for an unknown key. Lists and dicts are copies; changing them changes nothing.
        """
        with self._lock:
            if key in self._defaults:
                return _copy(self._value(key))
            if key and self._schema.is_group(key):
                flat = {name: self._value(name) for name in self._schema.keys_below(key)}
            else:
                raise ConfigKeyError(key, "no such setting" + self._schema.hint(key))
        tree: Any = self._schema.nest(flat)
        for part in key.split("."):
            tree = tree[part]
        return tree

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def __contains__(self, key: object) -> bool:
        return key in self._schema

    def keys(self) -> tuple[str, ...]:
        """Every setting key."""
        return self._schema.keys()

    def default(self, key: str) -> Any:
        """The built-in default of a setting (the value it has when nothing overrides it)."""
        with self._lock:
            if key not in self._defaults:
                raise ConfigKeyError(key, "no such setting" + self._schema.hint(key))
            return _copy(self._defaults[key])

    def source(self, key: str) -> str:
        """Which layer the effective value comes from: "default", "user", "environment", "command_line",
        "snapshot" or "runtime" (changed in this process without saving)."""
        with self._lock:
            if key not in self._defaults:
                raise ConfigKeyError(key, "no such setting" + self._schema.hint(key))
            if key in self._session:
                return self._session_source.get(key, "runtime")
            return "user" if key in self._user else "default"

    def overrides(self) -> dict[str, Any]:
        """The saved user layer as ``key -> value``: exactly the values that differ from the defaults."""
        with self._lock:
            return {key: _copy(value) for key, value in self._user.items() if value != self._defaults[key]}

    def to_dict(self, *, include_secrets: bool = False) -> dict[str, Any]:
        """A nested, JSON-serialisable snapshot of every effective value, for another process, a log or a report.

        Secret settings (the admin PIN hash) are left out unless ``include_secrets`` is true.
        """
        with self._lock:
            flat = {
                setting.key: self._value(setting.key)
                for setting in self._schema
                if include_secrets or not setting.secret
            }
        return self._schema.nest(flat)

    # ------------------------------------------------------------------ writing
    def set(self, key: str, value: Any, *, persist: bool = True) -> bool:
        """Change one setting (or a whole section when ``value`` is a nested dict). See :meth:`update`."""
        return self.update({key: value}, persist=persist)

    def update(self, values: Mapping[str, Any], *, persist: bool = True) -> bool:
        """Change several settings as one step: all of them are applied, or none is.

        ``values`` maps dotted keys to values; a section key may map to a nested dict. With ``persist`` the change
        goes to the user file (atomically, and only if it differs from the default); without it the change lives in
        this process only, which is what a process does when another one tells it about a change.

        Returns False only when the change is in effect but could not be written to disk (logged; retried with the
        next save). Raises :class:`ConfigKeyError`, :class:`ConfigValueError` or :class:`ConfigLockedError` without
        changing anything.
        """
        request = self._request(values)
        with self._write_lock:
            with self._lock:
                user, session = dict(self._user), dict(self._session)
                for key, value in request.items():
                    if persist:
                        session.pop(key, None)
                        if value == self._defaults[key]:
                            user.pop(key, None)
                        else:
                            user[key] = value
                    else:
                        session[key] = value
                before = self._effective(self._user, self._session)
                after = self._effective(user, session)
                broken = self._schema.violated(after)
                if not broken and persist:
                    broken = self._schema.violated(self._effective(user, {}))  # still valid once overrides are gone
                if broken:
                    raise ConfigValueError(broken[0].keys[0], f"not accepted: {broken[0].description}")
                stored = [key for key in request if self._user.get(key, _UNSET) != user.get(key, _UNSET)]
                self._user, self._session = user, session
                for key in request:
                    if persist:
                        self._session_source.pop(key, None)
                    else:
                        self._session_source[key] = "runtime"
                changes = [(key, before[key], after[key]) for key in request if before[key] != after[key]]
            for key in stored:  # only what really changed in the saved layer is written
                self._dirty[key] = user.get(key, _UNSET)
            saved = self._save() if persist else True
            how = ("saved" if saved else "NOT saved: the disk refused") if persist else "this process only"
            self._log_changes(changes, how, logging.INFO if persist else logging.DEBUG)
            self._notify(changes)
        return saved

    def reset(self, prefix: str = "") -> bool:
        """Put a setting, a section, or everything (``""``) back to the defaults and save.

        Settings that are fixed at run time keep their value when a section is reset; resetting one of them by its
        own key raises :class:`ConfigLockedError`. Returns False when the result could not be saved.
        """
        with self._write_lock:
            keys = self._schema.keys_below(prefix)
            single = prefix in self._schema
            with self._lock:
                overridden = [key for key in keys if key in self._user or key in self._session]
                targets: dict[str, Any] = {}
                for key in overridden:
                    if self._schema[key].runtime:
                        targets[key] = _copy(self._defaults[key])
                    elif single:
                        raise ConfigLockedError(key, "cannot be changed while the kiosk is running")
            return self.update(targets) if targets else True

    def save(self) -> bool:
        """Write pending changes to the user file now. True on success or when there is nothing to do."""
        with self._write_lock:
            return self._save()

    def reload(self) -> tuple[str, ...]:
        """Read the user file again (after another process or a person changed it) and return the keys that changed.

        Listeners are told. Settings that are fixed at run time keep their current value until the next start;
        start-up overrides and unsaved changes of this process stay in force.
        """
        with self._write_lock:
            if self._user_file is None:
                return ()
            status, fresh = self._load_user(again=True)
            if status == "unreadable":  # a lock on the file is no reason to drop every setting
                self._report(only="user")
                return ()
            issues: list[ConfigIssue] = []
            with self._lock:
                for setting in self._schema:  # fixed at run time: the value in force stays
                    if not setting.runtime:
                        if setting.key in self._user:
                            fresh[setting.key] = self._user[setting.key]
                        else:
                            fresh.pop(setting.key, None)
                for key, value in self._dirty.items():  # this process's unsaved changes stay
                    if value is _UNSET:
                        fresh.pop(key, None)
                    else:
                        fresh[key] = value
                # The rules between settings must hold for what is now in force, exactly as after a start: first
                # for the file on its own, then for the overrides laid over it (an override that no longer fits
                # is dropped, as it would be at start-up).
                self._drop_rule_breakers(fresh, self._defaults, "user", issues)
                session = dict(self._session)
                misfits: list[ConfigIssue] = []
                self._drop_rule_breakers(session, {**self._defaults, **fresh}, "runtime", misfits)
                for misfit in misfits:
                    source = self._session_source.pop(misfit.key, "runtime")
                    issues.append(ConfigIssue(source, misfit.key, misfit.problem))
                before = self._effective(self._user, self._session)
                self._user, self._session = fresh, session
                after = self._effective(fresh, session)
                self._issues.extend(issues)
            changes = [(key, before[key], after[key]) for key in before if before[key] != after[key]]
            self._log_changes(changes, "read again from the user file", logging.INFO)
            self._notify(changes)
            self._report(only="user")
            return tuple(key for key, _, _ in changes)

    # ------------------------------------------------------------------ listeners
    def subscribe(self, callback: Listener, prefix: str = "") -> Callable[[], None]:
        """Call ``callback(key, old, new)`` after every change at or below ``prefix`` ("" = every setting).

        Returns a function that removes the subscription. An exception in a listener is logged and does not reach
        the code that changed the setting, nor the other listeners.
        """
        if prefix and prefix not in self._schema and not self._schema.is_group(prefix):
            raise ConfigKeyError(prefix, "no such setting or section" + self._schema.hint(prefix))
        entry = (prefix, callback)
        with self._lock:
            self._listeners.append(entry)

        def unsubscribe() -> None:
            with self._lock:
                try:
                    self._listeners.remove(entry)
                except ValueError:
                    pass

        return unsubscribe

    def __repr__(self) -> str:
        with self._lock:
            return f"Config(user_file={str(self._user_file)!r}, user={len(self._user)}, session={len(self._session)})"

    # ------------------------------------------------------------------ internals: values
    def _value(self, key: str) -> Any:
        if key in self._session:
            return self._session[key]
        if key in self._user:
            return self._user[key]
        return self._defaults[key]

    def _effective(self, user: Mapping[str, Any], session: Mapping[str, Any]) -> dict[str, Any]:
        return {**self._defaults, **user, **session}

    def _request(self, values: Mapping[str, Any]) -> dict[str, Any]:
        request: dict[str, Any] = {}

        def add(key: str, value: Any) -> None:
            setting = self._schema.get(key)
            if setting is not None:
                if not setting.runtime:
                    raise ConfigLockedError(key, "cannot be changed while the kiosk is running")
                request[key] = setting.validate(value)
            elif key and self._schema.is_group(key):
                if not isinstance(value, Mapping):
                    raise ConfigValueError(key, "is a section; expected a mapping of its settings")
                for name, child in value.items():
                    if not (isinstance(name, str) and name.startswith("_")):
                        add(f"{key}.{name}", child)
            else:
                raise ConfigKeyError(key, "no such setting" + self._schema.hint(key))

        for key, value in values.items():
            add(str(key), value)
        return request

    def _log_changes(self, changes: list[tuple[str, Any, Any]], how: str, level: int) -> None:
        """Leave a trace of who changed what: on an unattended kiosk the log is the only witness."""
        for key, old, new in changes:
            if self._schema[key].secret:
                _log.log(level, "setting %s changed (%s)", key, how)
            else:
                _log.log(level, "setting %s changed: %r -> %r (%s)", key, old, new, how)

    def _notify(self, changes: list[tuple[str, Any, Any]]) -> None:
        if not changes:
            return
        with self._lock:
            listeners = list(self._listeners)
        for key, old, new in changes:
            for prefix, callback in listeners:
                if not prefix or key == prefix or key.startswith(prefix + "."):
                    try:
                        callback(key, _copy(old), _copy(new))
                    except Exception:
                        _log.exception("configuration listener %r failed for %s", callback, key)

    # ------------------------------------------------------------------ internals: sources
    def _issue(self, source: str, key: str, problem: str) -> None:
        with self._lock:
            self._issues.append(ConfigIssue(source, key, problem))

    def _load_defaults(self, path: Path | None) -> dict[str, Any]:
        defaults = self._schema.defaults()
        if path is None:
            return defaults
        status, tree, problem = _read_json_object(path)
        if tree is None:
            reason = "is missing" if status == "absent" else problem
            self._issue("defaults", "", f"{path} {reason}; using the defaults built into the software")
            return defaults
        issues: list[ConfigIssue] = []
        found = self._schema.flatten(tree, "defaults", issues)
        issues.extend(
            ConfigIssue("defaults", key, "is missing from the defaults file; using the embedded default")
            for key in defaults
            if key not in found and not any(issue.key == key for issue in issues)
        )
        merged = {**defaults, **found}
        for rule in self._schema.violated(merged):
            issues.append(ConfigIssue("defaults", rule.keys[0], f"ignored, breaks the rule: {rule.description}"))
            for key in rule.keys:
                merged[key] = defaults[key]
        with self._lock:
            self._issues.extend(issues)
        return merged

    def _load_user(self, again: bool = False) -> tuple[str, dict[str, Any]]:
        """Read the user file: ``(status, usable values)``. Sets a damaged file aside; replaces the user issues."""
        path = self._user_file
        assert path is not None
        with self._lock:
            self._issues = [issue for issue in self._issues if issue.source != "user"]
        status, tree, problem = _read_json_object(path)
        if tree is None:
            if status == "damaged":
                aside = _set_aside(path)
                kept = f"was kept as {aside.name}" if aside else "could not be moved aside"
                self._issue("user", "", f"{path.name} {problem}; continuing with the defaults, the damaged file {kept}")
            elif status == "unreadable":
                outcome = "keeping the settings loaded earlier" if again else "continuing with the defaults"
                self._issue("user", "", f"{path.name} {problem}; {outcome}")
            return status, {}
        issues: list[ConfigIssue] = []
        found = self._schema.flatten(tree, "user", issues)
        self._drop_rule_breakers(found, self._defaults, "user", issues)
        with self._lock:
            self._issues.extend(issues)
        return status, found

    def _drop_rule_breakers(
        self, layer: dict[str, Any], below: Mapping[str, Any], source: str, issues: list[ConfigIssue]
    ) -> None:
        """Remove from ``layer`` the values that break a rule when laid over ``below`` (which is itself valid)."""
        for _ in range(len(self._schema.rules) + 1):
            broken = self._schema.violated({**below, **layer})
            removed = False
            for rule in broken:
                for key in rule.keys:
                    if key in layer:
                        del layer[key]
                        removed = True
                        issues.append(ConfigIssue(source, key, f"ignored, breaks the rule: {rule.description}"))
            if not removed:
                return

    def _cli_items(self, cli: Sequence[str] | Mapping[str, Any]) -> list[tuple[str, Any]]:
        if isinstance(cli, Mapping):
            return [(str(key), value) for key, value in cli.items()]
        if isinstance(cli, str):
            cli = [cli]
        items: list[tuple[str, Any]] = []
        for entry in cli:
            key, separator, text = str(entry).partition("=")
            if not separator or not key.strip():
                self._issue("command_line", str(entry), "expected section.name=value")
            else:
                items.append((key.strip(), text))
        return items

    def _parse_layer(self, items: Iterable[tuple[str, Any]], source: str) -> dict[str, Any]:
        layer: dict[str, Any] = {}
        for key, raw in items:
            setting = self._schema.get(key)
            if setting is None:
                self._issue(source, key, "unknown setting" + self._schema.hint(key))
                continue
            try:
                layer[key] = setting.parse_text(raw) if isinstance(raw, str) else setting.validate(raw)
            except ConfigValueError as exc:
                self._issue(source, key, exc.problem)
        return layer

    def _add_layer(self, layer: dict[str, Any], source: str) -> None:
        issues: list[ConfigIssue] = []
        with self._lock:
            self._drop_rule_breakers(layer, self._effective(self._user, self._session), source, issues)
            self._issues.extend(issues)
            for key, value in layer.items():
                self._session[key] = value
                self._session_source[key] = source

    def _report(self, only: str | None = None) -> None:
        """Log what was loaded: problems (of one source, if given), start-up overrides, and protected settings
        that are not at their default."""
        with self._lock:
            issues = [issue for issue in self._issues if only is None or issue.source == only]
            session = [(key, self._session_source.get(key, "runtime")) for key in self._session]
            user_count = len(self._user)
            protected = [
                setting.key
                for setting in self._schema
                if not setting.runtime and self._value(setting.key) != setting.default
            ]
            in_memory = self._user_file is None
        for issue in issues[:_MAX_LOGGED_ISSUES]:
            _log.warning("configuration problem (%s) %s: %s", issue.source, issue.key or "-", issue.problem)
        if len(issues) > _MAX_LOGGED_ISSUES:
            _log.warning("configuration: %d further problems not listed", len(issues) - _MAX_LOGGED_ISSUES)
        if only is None:
            for key, source in session:
                _log.info("configuration override from %s: %s = %s", source, key, self._shown(key))
        for key in protected:
            _log.warning(
                "protected setting %s is not at its default: %s (source: %s)", key, self._shown(key), self.source(key)
            )
        _log.log(
            logging.DEBUG if in_memory else logging.INFO,
            "configuration ready: %d user setting(s), %d start-up override(s), %d problem(s); user file %s",
            user_count, len(session), len(issues), self._user_file or "none (in memory)",
        )

    def _shown(self, key: str) -> str:
        return "(hidden)" if self._schema[key].secret else repr(self.get(key))

    # ------------------------------------------------------------------ internals: saving
    def _save(self) -> bool:
        """Write the user file. Caller holds the write lock."""
        path = self._user_file
        if path is None:
            self._dirty.clear()
            return True
        if not self._dirty:
            return True
        with self._lock:
            in_memory = dict(self._user)
            defaults = self._defaults
        # The file is the meeting point of everyone who changes settings: this process, another process, a person
        # with an editor. So a save is "read what is there now, lay my own changes over it, write it back", done
        # under a lock that other processes using this module respect. What others wrote is never undone.
        with interprocess_lock(path):
            status, tree, problem = _read_json_object(path)
            if status == "unreadable":  # do not write blind over a file whose content is unknown
                _log.error("cannot save the configuration: %s %s (the change stays pending)", path, problem)
                return False
            if status == "damaged":
                _set_aside(path)
                merged = in_memory  # all this process knows, its pending changes included
            else:
                # Entries that loading would reject (unknown, invalid, rule-breaking) are not carried over.
                merged = self._schema.flatten(tree, "user", []) if tree is not None else {}
                self._drop_rule_breakers(merged, defaults, "user", [])
                for key, value in self._dirty.items():
                    if value is _UNSET:
                        merged.pop(key, None)
                    else:
                        merged[key] = value
            overrides = {key: value for key, value in merged.items() if value != defaults[key]}
            try:
                atomic_write_text(path, self._schema.render_overrides(overrides))
            except (OSError, ValueError) as exc:  # ValueError: text that cannot be encoded - never a reason to crash
                _log.error("cannot save the configuration to %s: %s (the change stays pending)", path, exc)
                return False
        self._dirty.clear()
        return True


# ---------------------------------------------------------------------------------------------------- module helpers
def load_config(
    paths: Paths | None = None,
    *,
    cli: Sequence[str] | Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Load the configuration of a kiosk process (shorthand for :meth:`Config.load`)."""
    return Config.load(paths, cli=cli, environ=environ)


def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options every kiosk process understands: ``--data-dir DIR`` and repeatable ``--set KEY=VALUE``.

    After parsing use ``Paths.resolve(args.data_dir)`` and ``load_config(paths, cli=args.config_overrides)``.
    """
    parser.add_argument(
        "--data-dir", metavar="DIR", default=None,
        help="folder for everything the kiosk writes (default: var in the project folder, or POSEKIOSK_DATA_DIR)",
    )
    parser.add_argument(
        "--set", dest="config_overrides", action="append", default=[], metavar="KEY=VALUE",
        help="override one setting for this run, e.g. --set camera.rotation_deg=90 (repeatable, never saved)",
    )


def overrides_to_environ(overrides: Mapping[str, Any], schema: Schema | None = None) -> dict[str, str]:
    """Express ``{"section.name": value}`` as environment variables, for handing overrides to a child process.

    Values may be typed (as :meth:`Config.get` returns them) or the raw text of a ``--set`` option; either way the
    child reads back the same value.
    """
    known = schema if schema is not None else SCHEMA
    variables: dict[str, str] = {}
    for key, value in overrides.items():
        setting = known.get(key)
        raw_text = isinstance(value, str) and (setting is None or setting.kind != "str")
        name = ENV_PREFIX + key.upper().replace(".", "__")
        variables[name] = value if raw_text else json.dumps(value, ensure_ascii=False)
    return variables


def _environment_items(environ: Mapping[str, str]) -> list[tuple[str, str]]:
    items = [
        (name[len(ENV_PREFIX):].lower().replace("__", "."), value)
        for name, value in environ.items()
        if name.upper().startswith(ENV_PREFIX)
    ]
    return sorted(items)


def _read_json_object(path: Path) -> tuple[str, dict[str, Any] | None, str]:
    """Read a JSON object from ``path``: ``(status, tree, problem)`` with status "ok", "absent", "unreadable" or
    "damaged". UTF-8 with or without a byte-order mark and UTF-16/32 (as Windows tools write them) are accepted."""
    try:
        size = path.stat().st_size
        if size > _MAX_FILE_BYTES:
            return "damaged", None, f"is {size} bytes long, which no configuration file is"
        raw = read_bytes_retry(path)  # a program that holds the file for a moment is waited out
    except FileNotFoundError:
        return "absent", None, ""
    except OSError as exc:
        return "unreadable", None, f"cannot be read ({exc})"
    try:
        tree = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        return "damaged", None, f"is not valid JSON ({exc})"
    if not isinstance(tree, dict):
        return "damaged", None, "does not hold a JSON object"
    return "ok", tree, ""


def _set_aside(path: Path) -> Path | None:
    """Move a damaged file out of the way under a timestamped name; keep only the newest few."""
    stem = f"{path.stem}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
    target = path.with_name(stem + path.suffix)
    counter = 1
    while target.exists():
        counter += 1
        target = path.with_name(f"{stem}-{counter}{path.suffix}")
    try:
        os.replace(path, target)
    except OSError:
        try:
            shutil.copyfile(path, target)
        except OSError as exc:
            _log.error("cannot keep the damaged file %s aside: %s", path, exc)
            return None
    try:
        copies = path.parent.glob(f"{path.stem}.damaged-*{path.suffix}")
        for old in sorted(copies, key=lambda p: (p.stat().st_mtime_ns, p.name))[:-_KEEP_DAMAGED]:
            old.unlink()
    except OSError:
        pass
    return target


# ---------------------------------------------------------------------------------------------------------------- tool
def main(argv: Sequence[str] | None = None) -> int:
    """``python -m posekiosk.core.config``: show the effective configuration, or check / rewrite the defaults file."""
    parser = argparse.ArgumentParser(prog="python -m posekiosk.core.config", description=main.__doc__)
    add_cli_arguments(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-default", action="store_true", help="rewrite config/default.json from the schema")
    group.add_argument("--check", action="store_true", help="exit 1 if config/default.json differs from the schema")
    args = parser.parse_args(argv)
    paths = Paths.resolve(args.data_dir)
    rendered = SCHEMA.render_document()
    if args.write_default:
        atomic_write_text(paths.default_config_file, rendered)
        sys.stdout.write(f"wrote {paths.default_config_file}\n")
        return 0
    if args.check:
        try:
            current = json.loads(paths.default_config_file.read_bytes())
        except (OSError, ValueError) as exc:
            sys.stdout.write(f"{paths.default_config_file}: {exc}\n")
            return 1
        same = json.dumps(current, ensure_ascii=False) == json.dumps(json.loads(rendered), ensure_ascii=False)
        sys.stdout.write(f"{paths.default_config_file}: {'in step with the schema' if same else 'OUT OF DATE'}\n")
        return 0 if same else 1
    config = Config(defaults_file=paths.default_config_file, user_file=paths.data_root / "config.json",
                    environ=os.environ, cli=args.config_overrides)
    report = {
        "data_root": str(paths.data_root),
        "effective": config.to_dict(),
        "sources": {key: config.source(key) for key in config.keys() if config.source(key) != "default"},
        "problems": [f"({issue.source}) {issue.key or '-'}: {issue.problem}" for issue in config.issues],
    }
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    return 0


__all__ = [
    "ENV_PREFIX", "SCHEMA", "Config", "ConfigError", "ConfigIssue", "ConfigKeyError", "ConfigLockedError",
    "ConfigSchemaError", "ConfigValueError", "Rule", "Schema", "Setting", "add_cli_arguments", "load_config", "main",
    "overrides_to_environ",
]

if __name__ == "__main__":
    raise SystemExit(main())
