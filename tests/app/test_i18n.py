"""Text catalogues and the I18n service."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from posekiosk.app.i18n import CATALOGUE_DIR, LANGUAGES, Catalogues, flatten, josa, load_catalogue, placeholders, render

from . import qt_app


def test_both_catalogues_have_exactly_the_same_keys():
    tables = {lang: load_catalogue(lang) for lang in LANGUAGES}
    ko, en = set(tables["ko"]), set(tables["en"])
    assert ko - en == set(), f"missing in en: {sorted(ko - en)}"
    assert en - ko == set(), f"missing in ko: {sorted(en - ko)}"
    assert len(ko) > 250


def test_no_empty_strings_and_same_placeholders():
    ko, en = load_catalogue("ko"), load_catalogue("en")
    for key in ko:
        assert ko[key].strip() and en[key].strip(), key
        assert placeholders(ko[key]) == placeholders(en[key]), key
        assert "|" not in en[key], key  # particle filters are Korean-only


def test_ui_design_sections_are_covered():
    ko = load_catalogue("ko")
    for key in ("attract.line", "approach.title", "approach.step_back", "join.title", "menu.course.title",
                "menu.duel.need_friend", "menu.wall.title", "notice.privacy", "notice.stand", "course.ready",
                "course.go", "course.side_left", "course.side_right", "cue.verb.raise", "cue.verb.lower",
                "cue.verb.left", "cue.verb.right", "cue.verb.forward", "cue.verb.back", "cue.facing.turn_left",
                "visibility.title", "results.title", "survey.title", "goodbye.title", "admin.pin",
                "score.label", "hold.label", "facing.good"):
        assert key in ko, key
    assert ko["attract.line"] == "가까이 오면 시작해요"
    assert ko["goodbye.title"] == "수고했어요!"


def test_component_strings_from_the_posekiosk_module_are_merged():
    path = CATALOGUE_DIR.parent / "qml" / "Posekiosk" / "strings.json"
    if not path.is_file():
        pytest.skip("Posekiosk QML module not present")
    data = json.loads(path.read_text(encoding="utf-8"))
    ko = load_catalogue("ko")
    for key in data["ko"]:
        assert key in ko, key


def test_korean_particles():
    assert josa("왼팔", "을") == "을" and josa("머리", "을") == "를"
    assert josa("고개", "이") == "가" and josa("상체", "는") == "는" and josa("손", "과") == "과"
    assert josa("발", "으로") == "로" and josa("팔꿈치", "으로") == "로" and josa("무릎", "으로") == "으로"
    assert render("{part|을} 조금 더 높이", {"part": "왼팔"}) == "왼팔을 조금 더 높이"
    assert render("{part|을} 조금 더 높이", {"part": "고개"}) == "고개를 조금 더 높이"
    assert render("{missing} ok", {}) == "{missing} ok"
    assert render("{n}초", {"n": 3.0}) == "3초"


def test_cue_phrases(caplog):
    cat = Catalogues()
    assert cat.cue("ko", "segment.l_upper_arm.raise") == "왼팔을 조금 더 올려요"
    assert cat.cue("en", "segment.l_upper_arm.raise") == "Raise your left arm a little more"
    assert cat.cue("ko", "segment.neck.left") == "고개를 왼쪽으로 옮겨요"
    assert cat.cue("ko", "relation.l_wrist-r_elbow.closer") == "왼손을 오른쪽 팔꿈치 쪽으로 더 가까이 가져가요"
    assert cat.cue("ko", "facing.turn_right") == "오른쪽으로 살짝 돌아 주세요"
    assert cat.cue("en", "visibility.cannot_see").startswith("I can't see you")
    assert cat.cue("ko", "") == ""
    with caplog.at_level(logging.WARNING):
        assert cat.cue("ko", "segment.unknown_part.raise")  # generic part, never an exception


def test_cue_phrases_with_the_cues_measures():
    """Scoring v2 visibility cues name the element and the distance (APP_CONTRACT 7.F): I18n.cue(key, args) fills
    {element} with the part phrase and {distance} rounded to 0.5 m; without them the plain instruction is used."""
    cat = Catalogues()
    args = {"element": "l_forearm", "distance": 0.8, "deg": 0.0}
    assert cat.cue("ko", "visibility.step_back", args) == "1m 뒤로 가 주세요 · 왼쪽 아래팔이 안 보여요"
    assert cat.cue("en", "visibility.step_back", args) == "Step back about 1 m · I can't see your left forearm"
    assert cat.cue("en", "visibility.step_left", {"element": "r_hand", "distance": 1.3}) == \
        "Step about 1.5 m to your left · I can't see your right hand"
    assert cat.cue("ko", "visibility.out_of_view", {"element": "neck"}) == "고개가 화면 밖으로 나갔어요"
    # no measures (an older engine): the plain phrase, never a placeholder
    assert cat.cue("ko", "visibility.step_back") == "한 걸음 뒤로 가 주세요"
    assert cat.cue("en", "visibility.step_right") == "Please take a step to your right"
    assert cat.cue("en", "visibility.out_of_view") == "Step back into the picture"
    assert cat.cue("ko", "visibility.step_back", {"element": "trunk"}) == "한 걸음 뒤로 가 주세요"  # no distance
    assert cat.cue_args("ko", {"distance": 0.2, "deg": -118.6}) == {"distance": 0.5, "deg": 119}


def test_korean_cue_verbs_end_politely():
    """Every Korean coaching verb is a complete, polite sentence (-요), not a fragment ("왼팔을 조금 더 높이")."""
    table = json.loads((Path(__file__).resolve().parents[2] / "posekiosk" / "app" / "i18n" / "ko.json")
                       .read_text(encoding="utf-8"))
    for group in ("verb", "relation", "facing", "visibility"):
        for key, text in table["cue"][group].items():
            assert text.endswith("요"), f"cue.{group}.{key}: {text}"


def test_fallback_to_the_other_language_is_logged_once(tmp_path, caplog):
    (tmp_path / "ko.json").write_text(json.dumps({"a": {"b": "가"}}), encoding="utf-8")
    (tmp_path / "en.json").write_text(json.dumps({"a": {"b": "a", "c": "only english"}}), encoding="utf-8")
    cat = Catalogues(tmp_path)
    with caplog.at_level(logging.WARNING, logger="posekiosk.app.i18n"):
        assert cat.lookup("ko", "a.c") == "only english"
        assert cat.lookup("ko", "a.c") == "only english"
        assert cat.lookup("ko", "no.such.key") == "no.such.key"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert flatten({"_comment": "x", "k": {"v": "1"}}) == {"k.v": "1"}


def test_i18n_runtime_switch_bumps_the_revision():
    qt_app()
    from posekiosk.app.i18n import I18n

    i18n = I18n("ko")
    seen = []
    i18n.revisionChanged.connect(lambda: seen.append(i18n.revision))
    assert i18n.t("menu.title") == "무엇을 해 볼까요?"
    assert i18n.setLanguage("en") is True
    assert i18n.t("menu.title") == "What shall we do?"
    assert i18n.language == "en" and seen == [1]
    assert i18n.setLanguage("en") is True and seen == [1]  # no change, no new revision
    assert i18n.setLanguage("xx") is False and i18n.language == "en"
    assert i18n.t("duel.round", {"n": 2, "count": 3}) == "Round 2 / 3"
    assert i18n.otherLanguage() == "ko"
    assert i18n.pick({"ko": "목", "en": "Neck"}) == "Neck"
    assert i18n.cue("segment.r_upper_arm.lower") == "Lower your right arm a little"
