"""Short UI tones and optional speech (docs/APP_CONTRACT.md section 2, docs/UI_DESIGN.md section 3 "Sound").

``Audio.play(name)`` plays one of the bundled tones (``join``, ``tick``, ``hold``, ``complete``, ``error``,
``select``) through ``QSoundEffect``; the effects are created lazily, so a muted or headless run never opens an audio
device. ``Audio.say(key)`` speaks the catalogue text for ``key`` through QtTextToSpeech *only* when a voice for the
current language is installed; otherwise it does nothing and logs that once per language.

The WAV files in ``assets/sounds`` are synthesised by this module (``python -m posekiosk.app.audio --write``): soft sine
partials with bell-like envelopes on consonant intervals, peak-normalised well below full scale, so they never clip and
stay pleasant when repeated all day. Regenerating them is deterministic.
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from PySide6.QtCore import Property, QObject, QUrl, Signal, Slot

    _HAVE_QT = True
except ImportError:  # pragma: no cover
    _HAVE_QT = False

_log = logging.getLogger(__name__)

SOUND_DIR = Path(__file__).resolve().parent / "assets" / "sounds"
SAMPLE_RATE = 48_000
PEAK_DBFS = -6.0  # soft: half of full scale

# ------------------------------------------------------------------------------------------------------- synthesis


@dataclass(frozen=True, slots=True)
class Note:
    """One bell-like note: start time, fundamental, duration, level and timbre."""

    t: float  #: start (s)
    freq: float  #: fundamental (Hz)
    dur: float  #: length of the decay tail (s)
    level: float = 1.0
    bright: float = 0.35  #: weight of the upper partials
    attack: float = 0.006  #: soft attack (s), avoids clicks


def _midi(n: float) -> float:
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


def _render_note(note: Note, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = int(round((note.attack + note.dur) * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Partials of a soft glass bell: fundamental, octave, a twelfth and a gentle inharmonic shimmer.
    partials = ((1.0, 1.0, 1.0), (2.0, 0.42 * note.bright / 0.35, 1.7), (3.0, 0.16 * note.bright / 0.35, 2.6),
                (4.2, 0.07 * note.bright / 0.35, 3.8))
    out = np.zeros(n, dtype=np.float64)
    for ratio, amp, decay_mul in partials:
        f = note.freq * ratio
        if f > sr * 0.45:
            continue
        env = np.exp(-t * decay_mul * 4.2 / max(note.dur, 1e-3))
        out += amp * env * np.sin(2.0 * math.pi * f * t)
    attack = np.clip(t / max(note.attack, 1e-4), 0.0, 1.0)
    attack = 0.5 - 0.5 * np.cos(math.pi * attack)  # raised-cosine fade-in
    release = np.clip((t[-1] - t) / 0.02, 0.0, 1.0)  # 20 ms fade-out at the very end
    return out * attack * release * note.level


def synth(notes: list[Note], tail: float = 0.05, sr: int = SAMPLE_RATE, peak_dbfs: float = PEAK_DBFS) -> np.ndarray:
    """Mix notes into one mono int16 signal normalised to ``peak_dbfs``."""
    end = max(n.t + n.attack + n.dur for n in notes) + tail
    buf = np.zeros(int(round(end * sr)) + 1, dtype=np.float64)
    for note in notes:
        x = _render_note(note, sr)
        i0 = int(round(note.t * sr))
        buf[i0:i0 + len(x)] += x[: len(buf) - i0]
    peak = float(np.max(np.abs(buf))) or 1.0
    target = 10.0 ** (peak_dbfs / 20.0)
    pcm = np.clip(buf / peak * target, -1.0, 1.0)
    return np.round(pcm * 32767.0).astype(np.int16)


#: The tone set. Intervals: major triads and fifths (consonant, "positive"), a soft falling minor third for errors.
TONES: dict[str, list[Note]] = {
    # Someone joined: a quick rising major arpeggio C5 E5 G5.
    "join": [Note(0.00, _midi(72), 0.55, 0.85), Note(0.09, _midi(76), 0.55, 0.85), Note(0.18, _midi(79), 0.9, 1.0)],
    # Countdown / dwell tick: a tiny, round blip (low brightness, short).
    "tick": [Note(0.0, _midi(84), 0.09, 1.0, bright=0.12, attack=0.003)],
    # Hold complete: a perfect fifth struck together, G5 + D6.
    "hold": [Note(0.0, _midi(79), 0.8, 1.0), Note(0.0, _midi(86), 0.8, 0.7)],
    # Exercise complete: C5 E5 G5 C6, the last one ringing.
    "complete": [Note(0.00, _midi(72), 0.5, 0.75), Note(0.11, _midi(76), 0.5, 0.75), Note(0.22, _midi(79), 0.6, 0.8),
                 Note(0.34, _midi(84), 1.4, 1.0)],
    # Gentle "not quite": a soft falling minor third A4 -> F#4, dark timbre. Never harsh.
    "error": [Note(0.0, _midi(69), 0.35, 0.9, bright=0.1), Note(0.14, _midi(66), 0.5, 0.9, bright=0.1)],
    # Selection confirmed: a bright single bell E6 with its fifth above, quieter.
    "select": [Note(0.0, _midi(88), 0.45, 1.0, bright=0.25), Note(0.0, _midi(95), 0.35, 0.35, bright=0.2)],
    # "Go!" after a countdown: an octave leap G5 -> G6, short and bright.
    "go": [Note(0.0, _midi(79), 0.3, 0.8, bright=0.3), Note(0.08, _midi(91), 0.6, 1.0, bright=0.3)],
}
#: Names the shared QML components use for the same tones.
ALIASES: dict[str, str] = {"hold_complete": "hold", "exercise_complete": "complete", "count": "tick",
                           "success": "complete"}


def volumes_from_config(get) -> tuple[float, float]:
    """``(effects, speech)`` volumes 0..1 from the settings: ``audio.volume.effects`` and ``audio.volume.speech``, each
    multiplied by ``audio.volume.master`` (docs: "each channel is multiplied by master"). ``get(key, default)``."""

    def vol(key: str, default: float) -> float:
        try:
            v = float(get(key, default))
        except (TypeError, ValueError):
            v = default
        return min(1.0, max(0.0, v)) if math.isfinite(v) else default

    master = vol("audio.volume.master", 0.8)
    return vol("audio.volume.effects", 0.7) * master, vol("audio.volume.speech", 1.0) * master


def write_wav(path: Path, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.astype("<i2").tobytes())


def write_all(directory: Path = SOUND_DIR) -> list[Path]:
    """(Re)generate every tone file; returns the paths written."""
    paths = []
    for name, notes in TONES.items():
        path = directory / f"{name}.wav"
        write_wav(path, synth(notes))
        paths.append(path)
    return paths


# ------------------------------------------------------------------------------------------------------------ service
if _HAVE_QT:

    class Audio(QObject):
        """Tone and speech facade, registered to QML as the ``Audio`` singleton of ``Posekiosk.Native``."""

        mutedChanged = Signal()
        speechAvailableChanged = Signal()

        def __init__(self, i18n: QObject | None = None, parent: QObject | None = None, muted: bool = False,
                     effects_volume: float = 0.7, speech_volume: float = 1.0, speech_enabled: bool = True,
                     directory: Path = SOUND_DIR) -> None:
            super().__init__(parent)
            self._i18n = i18n
            self._muted = bool(muted)
            self._volume = float(effects_volume)
            self._speech_volume = float(speech_volume)
            self._speech_enabled = bool(speech_enabled)
            self._dir = directory
            self._effects: dict[str, object] = {}
            self._tts: object | None = None
            self._tts_failed = False
            self._voice_language: str | None = None
            self._no_voice_logged: set[str] = set()
            self._unknown_logged: set[str] = set()
            self.played: list[str] = []  #: names played so far (tests, diagnostics); bounded
            if i18n is not None and hasattr(i18n, "languageChanged"):
                i18n.languageChanged.connect(self._on_language)

        # ------------------------------------------------------------------ properties
        def _get_muted(self) -> bool:
            return self._muted

        def _set_muted(self, value: bool) -> None:
            if bool(value) != self._muted:
                self._muted = bool(value)
                self.mutedChanged.emit()

        def _get_speech_available(self) -> bool:
            return self._voice_language is not None and self._voice_language == self._language()

        muted = Property(bool, _get_muted, _set_muted, notify=mutedChanged)
        speechAvailable = Property(bool, _get_speech_available, notify=speechAvailableChanged)

        @property
        def effects_volume(self) -> float:
            return self._volume

        @property
        def speech_volume(self) -> float:
            return self._speech_volume

        def set_volumes(self, effects: float | None = None, speech: float | None = None) -> None:
            """New volumes 0..1 (already multiplied by the master volume: :func:`volumes_from_config`). Tones use the
            effects volume from their next play; speech uses its volume at once, also for a voice already chosen."""
            if effects is not None:
                self._volume = min(1.0, max(0.0, float(effects)))
            if speech is not None:
                self._speech_volume = min(1.0, max(0.0, float(speech)))
                self._apply_speech_volume()

        def _apply_speech_volume(self) -> None:
            if self._tts is None:
                return
            try:
                self._tts.setVolume(self._speech_volume)  # type: ignore[attr-defined]
            except RuntimeError as exc:  # pragma: no cover - engine gone
                _log.warning("speech volume not set: %s", exc)

        # ------------------------------------------------------------------ tones
        @Slot(str)
        def play(self, name: str) -> None:
            """Play a short UI tone by name; unknown names are logged once and ignored."""
            name = ALIASES.get(name, name)
            if not name:
                return
            if name not in TONES:
                if name not in self._unknown_logged:
                    self._unknown_logged.add(name)
                    _log.warning("unknown tone %r", name)
                return
            self.played.append(name)
            del self.played[:-64]
            if self._muted:
                return
            effect = self._effects.get(name)
            if effect is None:
                effect = self._make_effect(name)
                if effect is None:
                    return
            try:
                effect.setVolume(self._volume)  # type: ignore[attr-defined]
                effect.play()  # type: ignore[attr-defined]
            except RuntimeError as exc:  # pragma: no cover - device vanished
                _log.warning("tone %s could not be played: %s", name, exc)

        def _make_effect(self, name: str) -> object | None:
            path = self._dir / f"{name}.wav"
            if not path.is_file():
                _log.warning("tone file missing: %s", path)
                self._effects[name] = None
                return None
            try:
                from PySide6.QtMultimedia import QSoundEffect
            except ImportError as exc:  # pragma: no cover
                _log.warning("QtMultimedia unavailable, tones disabled: %s", exc)
                self._muted = True
                return None
            effect = QSoundEffect(self)
            effect.setSource(QUrl.fromLocalFile(str(path)))
            self._effects[name] = effect
            return effect

        # ------------------------------------------------------------------ speech
        @Slot(str)
        @Slot(str, "QVariantMap")
        def say(self, key: str, args: dict | None = None) -> None:
            """Speak the catalogue text of ``key`` if a voice for the current language exists; else do nothing."""
            if self._muted or not self._speech_enabled:
                return
            lang = self._language()
            if not self._ensure_voice(lang):
                return
            text = self._i18n.t(key, args or {}) if self._i18n is not None else key  # type: ignore[attr-defined]
            if text and self._speech_volume <= 0.0:
                return  # turned all the way down: nothing to say
            if text:
                try:
                    self._tts.stop()  # type: ignore[union-attr]
                    self._tts.setVolume(self._speech_volume)  # type: ignore[union-attr]
                    self._tts.say(text)  # type: ignore[union-attr]
                except RuntimeError as exc:  # pragma: no cover
                    _log.warning("speech failed: %s", exc)

        @Slot()
        def stop(self) -> None:
            if self._tts is not None:
                try:
                    self._tts.stop()  # type: ignore[attr-defined]
                except RuntimeError:  # pragma: no cover
                    pass

        def _language(self) -> str:
            return str(getattr(self._i18n, "language", "ko")) if self._i18n is not None else "ko"

        def _on_language(self) -> None:
            self.speechAvailableChanged.emit()

        def _ensure_voice(self, lang: str) -> bool:
            if self._voice_language == lang:
                return True
            if lang in self._no_voice_logged or self._tts_failed:
                return False
            if self._tts is None:
                try:
                    from PySide6.QtTextToSpeech import QTextToSpeech

                    self._tts = QTextToSpeech(self)
                except Exception as exc:  # noqa: BLE001 - any engine failure only disables speech
                    self._tts_failed = True
                    _log.info("text-to-speech unavailable (%s); spoken cues are off", exc)
                    return False
            from PySide6.QtCore import QLocale

            want = QLocale.Language.Korean if lang == "ko" else QLocale.Language.English
            locales = [loc for loc in self._tts.availableLocales() if loc.language() == want]  # type: ignore[union-attr]
            if not locales:
                self._no_voice_logged.add(lang)
                _log.info("no %s voice is installed; spoken cues stay off for this language (tones still play)", lang)
                self.speechAvailableChanged.emit()
                return False
            self._tts.setLocale(locales[0])  # type: ignore[union-attr]
            self._tts.setVolume(self._speech_volume)  # type: ignore[union-attr]
            self._voice_language = lang
            self.speechAvailableChanged.emit()
            _log.info("speech voice for %s: %s", lang, locales[0].name())
            return True


def main(argv: list[str] | None = None) -> int:
    """``python -m posekiosk.app.audio --write`` regenerates the tone files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the WAV files to assets/sounds")
    parser.add_argument("--out", type=Path, default=SOUND_DIR)
    args = parser.parse_args(argv)
    if args.write:
        for path in write_all(args.out):
            sys.stdout.write(f"{path}\n")
    return 0


__all__ = ["TONES", "ALIASES", "SOUND_DIR", "Note", "synth", "write_wav", "write_all", "volumes_from_config", "Audio"]

if __name__ == "__main__":
    raise SystemExit(main())
