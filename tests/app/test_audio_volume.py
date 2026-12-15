"""Speech follows the volume settings (stability run 2026-11-15, defect 7: speech always played at 1.0).

``audio.volume.speech`` and ``audio.volume.master`` set the speech volume - at start-up and at once when the admin
changes them - exactly as ``audio.volume.effects`` and the master set the tones. The text-to-speech engine is replaced by
a fake that records what it was asked to do; no audio device is opened.
"""
from __future__ import annotations

import types

import pytest

from posekiosk.app.admin.backend import Admin
from posekiosk.app.audio import Audio, volumes_from_config
from posekiosk.core.config import Config


class FakeTTS:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def setVolume(self, v: float) -> None:  # noqa: N802 - Qt API
        self.calls.append(("volume", round(float(v), 6)))

    def stop(self) -> None:
        self.calls.append(("stop", None))

    def say(self, text: str) -> None:
        self.calls.append(("say", text))

    def volume_when_spoken(self) -> float:
        last = None
        for kind, value in self.calls:
            if kind == "volume":
                last = value
            elif kind == "say":
                return last
        raise AssertionError("nothing was said")


def _audio(effects: float, speech: float) -> tuple[Audio, FakeTTS]:
    audio = Audio(None, effects_volume=effects, speech_volume=speech)
    tts = FakeTTS()
    audio._tts = tts  # a voice is installed for the current language (ko without an i18n)
    audio._voice_language = "ko"
    return audio, tts


def _get(values: dict):
    return lambda key, default: values.get(key, default)


def test_each_channel_is_multiplied_by_master():
    assert volumes_from_config(_get({"audio.volume.master": 0.5, "audio.volume.speech": 0.6,
                                     "audio.volume.effects": 0.8})) == pytest.approx((0.4, 0.3))
    assert volumes_from_config(_get({})) == pytest.approx((0.7 * 0.8, 1.0 * 0.8))  # the schema defaults
    assert volumes_from_config(_get({"audio.volume.master": 7, "audio.volume.speech": "x"})) == pytest.approx((0.7, 1.0))
    defaults = Config()
    assert volumes_from_config(lambda k, d: defaults.get(k)) == pytest.approx((0.7 * 0.8, 1.0 * 0.8))


def test_speech_is_spoken_at_the_speech_volume():
    audio, tts = _audio(0.56, 0.3)
    audio.say("goodbye.title")
    assert tts.volume_when_spoken() == pytest.approx(0.3)


def test_a_new_volume_applies_to_the_next_cue_and_at_once():
    audio, tts = _audio(0.56, 0.8)
    audio.set_volumes(speech=0.25)
    assert ("volume", 0.25) in tts.calls  # set on the voice at once
    tts.calls.clear()
    audio.say("goodbye.title")
    assert tts.volume_when_spoken() == pytest.approx(0.25)
    assert audio.effects_volume == pytest.approx(0.56) and audio.speech_volume == pytest.approx(0.25)
    audio.set_volumes(effects=2.0, speech=-1.0)  # clamped
    assert (audio.effects_volume, audio.speech_volume) == (1.0, 0.0)


def test_speech_turned_all_the_way_down_says_nothing():
    audio, tts = _audio(0.56, 0.0)
    audio.say("goodbye.title")
    assert ("say", "goodbye.title") not in tts.calls


@pytest.mark.parametrize("key", ["audio.volume.master", "audio.volume.speech", "audio.volume.effects"])
def test_the_admin_applies_every_volume_setting_at_once(key):
    """``Admin.config_changed`` (a saved setting) updates both channels; before, master and speech left speech at 1."""
    config = Config()
    config.set("audio.volume.master", 0.5, persist=False)
    config.set("audio.volume.speech", 0.6, persist=False)
    config.set("audio.volume.effects", 0.4, persist=False)
    audio, tts = _audio(0.9, 1.0)
    admin = types.SimpleNamespace(_audio=audio, _ctx=None, _unsupported={"set_config"}, _idle_limit=180.0,
                                  config=config)
    admin._cfg = lambda k, d: Admin._cfg(admin, k, d)
    Admin.config_changed(admin, key, config.get(key))
    assert audio.speech_volume == pytest.approx(0.3) and audio.effects_volume == pytest.approx(0.2)
    audio.say("goodbye.title")
    assert tts.volume_when_spoken() == pytest.approx(0.3)

# (The start-up path - AppContext builds Audio with these volumes - is checked in a booted app:
# tests/app/test_present_latency.py.)
