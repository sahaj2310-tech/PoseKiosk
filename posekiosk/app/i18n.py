"""Text catalogues and the ``I18n`` service exposed to QML (docs/APP_CONTRACT.md section 2).

Catalogues are nested JSON objects in ``posekiosk/app/i18n/<language>.json``; a key is the dotted path to a string
(``"menu.course.title"``). Every visitor-facing string lives there, Korean first, English second; both catalogues
must contain exactly the same keys (``tests/app/test_i18n.py``).

Templates use ``{name}`` placeholders filled from the ``args`` mapping. Korean needs the right particle after a
substituted word (을/를, 이/가, 은/는, 와/과, 으로/로), which depends on whether the word ends in a final consonant;
write ``{part|을}`` and the particle is chosen for the value (English catalogues simply never use the filter).

QML bindings re-evaluate on a language switch through the ``revision`` property::

    text: I18n.revision, I18n.t("attract.line")

``t`` never raises and never returns an empty string for a known key: a key missing in the current language falls back
to the other catalogue (logged once per key), an unknown key is returned as itself (also logged once).
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:  # the catalogues and the pure helpers must stay usable without Qt (tests, tools)
    from PySide6.QtCore import Property, QObject, Signal, Slot

    _HAVE_QT = True
except ImportError:  # pragma: no cover - PySide6 is part of the product, this only protects tooling
    _HAVE_QT = False

_log = logging.getLogger(__name__)

CATALOGUE_DIR = Path(__file__).resolve().parent / "i18n"
LANGUAGES: tuple[str, ...] = ("ko", "en")
DEFAULT_LANGUAGE = "ko"

# ---------------------------------------------------------------------------------------------------------- catalogues


def load_catalogue(language: str, directory: Path = CATALOGUE_DIR) -> dict[str, str]:
    """Read ``<directory>/<language>.json`` and flatten it to ``{"dotted.key": "text"}``."""
    path = directory / f"{language}.json"
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the catalogue must be a JSON object")
    return flatten(data)


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested mappings into dotted keys. Keys starting with ``_`` are comments and are skipped."""
    out: dict[str, str] = {}
    for key, value in tree.items():
        if key.startswith("_"):
            continue
        full = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, full + "."))
        elif isinstance(value, str):
            out[full] = value
        else:
            raise ValueError(f"catalogue entry {full!r} must be a string or an object, not {type(value).__name__}")
    return out


# ------------------------------------------------------------------------------------------------------ Korean particles
_HANGUL_FIRST, _HANGUL_LAST = 0xAC00, 0xD7A3
#: Particle pairs: (after a final consonant, after a vowel). 으로/로 is special-cased for a final ㄹ.
_JOSA: dict[str, tuple[str, str]] = {
    "을": ("을", "를"), "를": ("을", "를"),
    "이": ("이", "가"), "가": ("이", "가"),
    "은": ("은", "는"), "는": ("은", "는"),
    "과": ("과", "와"), "와": ("과", "와"),
    "으로": ("으로", "로"), "로": ("으로", "로"),
    "아": ("아", "야"), "야": ("아", "야"),
    "이에요": ("이에요", "예요"), "예요": ("이에요", "예요"),
}
_LATIN_CODA = set("bcdfghjklmnpqrstvxz")  # rough reading of a Latin word's last letter (nicknames, numbers)
_DIGIT_CODA = {"0": True, "1": True, "2": False, "3": True, "4": False, "5": False, "6": True, "7": True, "8": True,
               "9": False}


def _final_consonant(word: str) -> int:
    """0 = ends in a vowel, 1 = ends in a final consonant, 8 = ends in ㄹ (matters for 으로/로)."""
    for ch in reversed(word.strip()):
        code = ord(ch)
        if _HANGUL_FIRST <= code <= _HANGUL_LAST:
            jong = (code - _HANGUL_FIRST) % 28
            return 0 if jong == 0 else (8 if jong == 8 else 1)
        if ch.isdigit():
            return 1 if _DIGIT_CODA[ch] else 0
        if ch.isalpha():
            return 1 if ch.lower() in _LATIN_CODA else 0
    return 0


def josa(word: str, particle: str) -> str:
    """The Korean particle that fits after ``word``: ``josa("왼팔", "을") == "을"``, ``josa("머리", "을") == "를"``."""
    pair = _JOSA.get(particle)
    if pair is None:
        return particle
    coda = _final_consonant(word)
    if particle in ("으로", "로"):
        return "로" if coda in (0, 8) else "으로"
    return pair[0] if coda else pair[1]


# --------------------------------------------------------------------------------------------------------- formatting
_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?:\|([^{}]+))?\}")


def render(template: str, args: Mapping[str, Any] | None) -> str:
    """Fill ``{name}`` and ``{name|particle}`` placeholders. Unknown names are left visible (never raises)."""
    if "{" not in template:
        return template

    def sub(match: re.Match[str]) -> str:
        name, particle = match.group(1), match.group(2)
        if args is None or name not in args:
            return match.group(0)
        value = args[name]
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        text = str(value)
        return text + josa(text, particle) if particle else text

    return _FIELD.sub(sub, template)


def placeholders(template: str) -> set[str]:
    """Names used by a template (for the catalogue consistency test)."""
    return {m.group(1) for m in _FIELD.finditer(template)}


# ---------------------------------------------------------------------------------------------- body-part phrase helper
_VERBS = ("raise", "lower", "left", "right", "forward", "back", "closer")


class Catalogues:
    """Both catalogues plus the lookup rules, without Qt. ``I18n`` wraps one of these."""

    def __init__(self, directory: Path = CATALOGUE_DIR, languages: tuple[str, ...] = LANGUAGES) -> None:
        self.directory = directory
        self.languages = tuple(languages)
        self.tables: dict[str, dict[str, str]] = {}
        for lang in self.languages:
            try:
                self.tables[lang] = load_catalogue(lang, directory)
            except (OSError, ValueError) as exc:
                _log.error("text catalogue %s cannot be read: %s", lang, exc)
                self.tables[lang] = {}
        self._warned: set[tuple[str, str]] = set()

    def lookup(self, language: str, key: str) -> str:
        table = self.tables.get(language, {})
        text = table.get(key)
        if text is not None:
            return text
        for other in self.languages:
            if other != language and key in self.tables.get(other, {}):
                self._warn_once(language, key, f"text {key!r} is missing in {language!r}; using {other!r}")
                return self.tables[other][key]
        self._warn_once("*", key, f"unknown text key {key!r}")
        return key

    def has(self, key: str) -> bool:
        return any(key in t for t in self.tables.values())

    def add_directory(self, directory: Path) -> list[str]:
        """Merge a feature package's own catalogues (``<directory>/ko.json``, ``en.json``) into the tables.

        Feature packages (admin, studio, games, session) keep their strings next to their code so that they never edit
        the shared catalogues concurrently. Keys must be namespaced by the package (``studio.*``, ``admin.*``...);
        a key that already exists is not overwritten (logged). Returns the keys added.
        """
        added: list[str] = []
        for lang in self.languages:
            try:
                extra = load_catalogue(lang, directory)
            except (OSError, ValueError) as exc:
                _log.error("text catalogue %s in %s cannot be read: %s", lang, directory, exc)
                continue
            table = self.tables.setdefault(lang, {})
            for key, text in extra.items():
                if key in table and table[key] != text:
                    _log.warning("catalogue %s: key %r already defined; keeping the existing text", directory, key)
                    continue
                if key not in table:
                    table[key] = text
                    added.append(key)
        return sorted(set(added))

    def _warn_once(self, language: str, key: str, message: str) -> None:
        if (language, key) not in self._warned:
            self._warned.add((language, key))
            _log.warning(message)

    # ------------------------------------------------------------------ composed phrases
    def cue_args(self, language: str, args: Mapping[str, Any] | None) -> dict[str, Any]:
        """Values for a cue phrase's placeholders from the cue's measures (``element``, ``distance``, ``deg``):
        ``{element}`` becomes the body-part phrase (``part.segment.*``, else ``part.landmark.*``, else the generic
        part), ``{distance}`` is rounded to 0.5 m (left out when not positive), ``{deg}`` to whole degrees."""
        out: dict[str, Any] = {}
        if not args:
            return out
        element = str(args.get("element") or "").strip()
        if element:
            for group in ("part.segment", "part.landmark"):
                if self.has(f"{group}.{element}"):
                    out["element"] = self.lookup(language, f"{group}.{element}")
                    break
            else:
                out["element"] = self.lookup(language, "part.generic")
        try:
            distance = float(args.get("distance") or 0.0)
        except (TypeError, ValueError):
            distance = 0.0
        if math.isfinite(distance) and distance > 0.0:
            out["distance"] = max(0.5, round(distance * 2.0) / 2.0)
        try:
            deg = float(args.get("deg") or 0.0)
        except (TypeError, ValueError):
            deg = 0.0
        if math.isfinite(deg) and deg != 0.0:
            out["deg"] = int(round(abs(deg)))
        return out

    def cue(self, language: str, cue_key: str, args: Mapping[str, Any] | None = None) -> str:
        """Phrase for an engine cue key (``segment.l_upper_arm.raise``, ``relation.l_wrist-r_wrist.closer``,
        ``facing.turn_left``, ``visibility.step_back``); an empty key gives an empty string.

        ``args`` carries the cue's measures (``element``, ``distance`` in m, ``deg``, see :meth:`cue_args`); a phrase
        with placeholders whose values are missing falls back to the plain phrase of the same instruction
        (``visibility.<x>``), so a placeholder never shows. Keys the catalogues do not know (cue kinds a newer engine
        adds) never show as raw text either: a ``facing`` or ``visibility`` key falls back to the closest phrase of
        its kind (a known word in the key such as ``left`` or ``step_back``, else the kind's generic phrase), an
        unknown kind to such a word of any kind, else to ``cue.generic``."""
        if not cue_key:
            return ""
        text = self._cue(language, cue_key)
        if "{" not in text:
            return text
        filled = render(text, self.cue_args(language, args))
        if "{" not in filled:
            return filled
        parts = [p for p in str(cue_key).split(".") if p]
        plain = [f"visibility.{p}" for p in reversed(parts[1:])] + ["visibility.generic", "cue.generic"]
        for key in plain:
            if self.has(key) and "{" not in self.lookup(language, key):
                return self.lookup(language, key)
        return render(filled, {})

    def _cue(self, language: str, cue_key: str) -> str:
        """The (unfilled) phrase for a cue key; see :meth:`cue`."""
        direct = f"cue.key.{cue_key}"
        if self.has(direct):
            return self.lookup(language, direct)
        parts = [p for p in str(cue_key).split(".") if p]
        if not parts:
            return self.lookup(language, "cue.generic")
        kind = parts[0]
        if kind in ("facing", "visibility") and len(parts) >= 2:
            for part in reversed(parts[1:]):
                if self.has(f"cue.{kind}.{part}"):
                    return self.lookup(language, f"cue.{kind}.{part}")
            return self._cue_by_words(language, parts, kind)
        if kind == "segment" and len(parts) >= 3:
            segment, verb = parts[1], parts[2]
            part = self.lookup(language, f"part.segment.{segment}") if self.has(f"part.segment.{segment}") else ""
            if not part:
                part = self.lookup(language, "part.generic")
            return render(self.lookup(language, f"cue.verb.{verb if verb in _VERBS else 'adjust'}"), {"part": part})
        if kind == "relation" and len(parts) >= 3:
            name, verb = parts[1], parts[2]
            ends = name.split("-")
            if len(ends) == 2 and all(self.has(f"part.landmark.{e}") for e in ends):
                a = self.lookup(language, f"part.landmark.{ends[0]}")
                b = self.lookup(language, f"part.landmark.{ends[1]}")
                key = "cue.relation.closer" if verb == "closer" else f"cue.relation.move_{verb}"
                if not self.has(key):
                    key = "cue.relation.closer"
                return render(self.lookup(language, key), {"a": a, "b": b})
            return self.lookup(language, "cue.relation.generic")
        return self._cue_by_words(language, parts, "")

    def _cue_by_words(self, language: str, parts: list[str], kind: str) -> str:
        """The phrase for a cue key nobody wrote one for: a visibility or facing phrase named by a part of the key
        (``step_back``, ``turn_front``, ...; a turn with a bare ``left`` / ``right`` turns that way), then the generic
        phrase of the key's kind, then ``cue.generic``."""
        words = [w for p in parts for w in (p, *p.split("_"))]
        if kind in ("", "facing") and any(w in ("turn", "facing", "face", "rotate") for w in words):
            for side in ("left", "right"):
                if side in words and self.has(f"cue.facing.turn_{side}"):
                    return self.lookup(language, f"cue.facing.turn_{side}")
        for p in reversed(parts):
            for group in ("cue.visibility", "cue.facing", "visibility", "facing"):
                if self.has(f"{group}.{p}"):
                    return self.lookup(language, f"{group}.{p}")
        generic = {"facing": "cue.facing.generic", "visibility": "visibility.generic"}.get(kind, "")
        for key in (generic, "cue.generic"):
            if key and self.has(key):
                return self.lookup(language, key)
        return ""


if _HAVE_QT:

    class I18n(QObject):
        """Runtime-switchable text service. Registered to QML as the ``I18n`` singleton of ``Posekiosk.Native``."""

        languageChanged = Signal()
        revisionChanged = Signal()

        def __init__(self, language: str = DEFAULT_LANGUAGE, parent: QObject | None = None,
                     directory: Path = CATALOGUE_DIR) -> None:
            super().__init__(parent)
            self._cat = Catalogues(directory)
            self._language = language if language in self._cat.languages else DEFAULT_LANGUAGE
            self._revision = 0

        @property
        def catalogues(self) -> Catalogues:
            return self._cat

        # ------------------------------------------------------------------ properties
        def _get_language(self) -> str:
            return self._language

        def _get_revision(self) -> int:
            return self._revision

        def _get_languages(self) -> list[str]:
            return list(self._cat.languages)

        language = Property(str, _get_language, notify=languageChanged)
        revision = Property(int, _get_revision, notify=revisionChanged)
        languages = Property("QVariantList", _get_languages, constant=True)

        # ------------------------------------------------------------------ slots
        @Slot(str, result=bool)
        def setLanguage(self, code: str) -> bool:
            """Switch the visible language; returns False for an unknown code (nothing changes)."""
            code = (code or "").strip().lower()
            if code not in self._cat.languages:
                _log.warning("language %r is not available (have %s)", code, ", ".join(self._cat.languages))
                return False
            if code != self._language:
                self._language = code
                self._revision += 1
                _log.info("language switched to %s", code)
                self.languageChanged.emit()
                self.revisionChanged.emit()
            return True

        @Slot(result=str)
        def otherLanguage(self) -> str:
            """The next language in menu order (for a two-language toggle)."""
            langs = self._cat.languages
            return langs[(langs.index(self._language) + 1) % len(langs)]

        @Slot(str, result=str)
        @Slot(str, "QVariantMap", result=str)
        def t(self, key: str, args: dict[str, Any] | None = None) -> str:
            """The text for ``key`` in the current language with ``args`` filled in."""
            return render(self._cat.lookup(self._language, key), args)

        @Slot(str, str, result=str)
        @Slot(str, str, "QVariantMap", result=str)
        def tl(self, language: str, key: str, args: dict[str, Any] | None = None) -> str:
            """Like :meth:`t` but in an explicit language (bilingual admin labels)."""
            return render(self._cat.lookup(language, key), args)

        @Slot(str, result=bool)
        def has(self, key: str) -> bool:
            return self._cat.has(key)

        @Slot(str, result=str)
        @Slot(str, "QVariantMap", result=str)
        def cue(self, cue_key: str, args: dict[str, Any] | None = None) -> str:
            """Phrase for an engine cue key in the current language. ``args`` = the cue's measures ``{element,
            distance, deg}`` (``RunnerState.cueElement`` / ``cueDistance`` / ``cueDeg``): ``{element}`` becomes the
            body-part phrase, ``{distance}`` is rounded to 0.5 m, ``{deg}`` to whole degrees."""
            return self._cat.cue(self._language, cue_key, args)

        @Slot("QVariant", result=str)
        def pick(self, localized: Any) -> str:
            """Choose from a ``{"ko": ..., "en": ...}`` mapping sent by the engine (exercise names, about texts)."""
            if isinstance(localized, Mapping):
                for lang in (self._language, *self._cat.languages):
                    value = localized.get(lang)
                    if value:
                        return str(value)
                for value in localized.values():
                    return str(value)
                return ""
            return "" if localized is None else str(localized)

        @Slot(float, result=str)
        @Slot(float, int, result=str)
        def number(self, value: float, decimals: int = 0) -> str:
            """A number formatted for display (tabular digits come from the font features in QML)."""
            if decimals <= 0:
                return str(int(round(value)))
            return f"{value:.{decimals}f}"


__all__ = [
    "CATALOGUE_DIR", "LANGUAGES", "DEFAULT_LANGUAGE", "Catalogues", "load_catalogue", "flatten", "josa", "render",
    "placeholders", "I18n",
]
