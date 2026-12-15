"""Body quiz (posekiosk.app.games.quiz), pure Python: the bundled bank (bilingual, every answer a real key pose of the
library), choosing the question for the moment, and one round from asking to the reveal - answered by holding a pose
(identification rankings), by pointing, or not at all."""
from __future__ import annotations

import random
from functools import lru_cache

import pytest

from posekiosk.app.games import content
from posekiosk.app.games.quiz import Answer, QuizConfig, QuizRound, load_bank, parse_bank, pick_question


@lru_cache(maxsize=1)
def library_infos() -> dict:
    from posekiosk.app.session.library import library_dirs, load_library

    return content.info_map(load_library(library_dirs()).to_list())


def lookup(exercise: str, key: str):
    return content.pose_spec(library_infos().get(exercise), key)


def test_bank_has_enough_bilingual_questions_of_both_kinds():
    bank = load_bank()
    assert bank.problems == []
    assert len(bank.questions) >= 12
    kinds = {q.kind for q in bank.questions}
    assert kinds == {"which", "ox"}
    assert len({q.id for q in bank.questions}) == len(bank.questions)
    for q in bank.questions:
        for text in (q.question, q.explain):
            assert text.get("ko") and text.get("en"), q.id
            assert any("가" <= ch <= "힣" for ch in text["ko"]), q.id  # Korean first, really Korean
        for a in q.answers:
            assert a.label.get("ko") and a.label.get("en"), (q.id, a.candidate)
        assert q.correct in (0, 1)


def test_every_answer_is_a_key_pose_of_the_library():
    bank = load_bank()
    infos = library_infos()
    for q in bank.questions:
        for a in q.answers:
            assert a.exercise in infos, (q.id, a.exercise)
            assert lookup(a.exercise, a.key) is not None, (q.id, a.candidate)
        for ex in q.after:
            assert ex in infos, (q.id, ex)


def test_parse_bank_reports_broken_entries():
    doc = {
        "gestures": {"o": {"exercise": "e", "key": "o"}, "x": {"exercise": "e", "key": "x"}},
        "questions": [
            {"id": "ok", "kind": "ox", "correct": "x", "question": {"ko": "가", "en": "a"},
             "explain": {"ko": "나", "en": "b"}},
            {"id": "ok", "kind": "ox", "correct": "o", "question": {"ko": "가", "en": "a"},
             "explain": {"ko": "나", "en": "b"}},
            {"id": "one", "kind": "which", "answers": [{"exercise": "e", "key": "k"}], "question": "q", "explain": "e"},
            {"id": "same", "kind": "which", "answers": [{"exercise": "e", "key": "k"}, {"exercise": "e", "key": "k"}],
             "question": "q", "explain": "e"},
            {"id": "en_only", "kind": "which",
             "answers": [{"exercise": "e", "key": "a"}, {"exercise": "e", "key": "b"}],
             "question": {"en": "q"}, "explain": {"en": "e"}},
            {"id": "weird", "kind": "riddle"},
            "not an object",
        ],
    }
    bank = parse_bank(doc)
    assert [q.id for q in bank.questions] == ["ok"]
    assert bank.questions[0].correct == 1 and bank.questions[0].answers[1].key == "x"
    assert len(bank.problems) == 6


def test_pick_prefers_the_exercise_just_done_then_its_region_then_moving_questions():
    bank = load_bank()
    rng = random.Random(0)
    q = pick_question(bank, lookup, rng, after="neck_side_tilt")
    assert q is not None and "neck_side_tilt" in q.after
    q = pick_question(bank, lookup, rng, after="no_such_exercise", region="hips")
    assert q is not None and q.region == "hips"
    q = pick_question(bank, lookup, rng)
    assert q is not None and q.kind == "which"  # among equals the ones that get the visitor moving
    asked = [x.id for x in bank.questions if x.id != "hold_time"]
    assert pick_question(bank, lookup, rng, asked=asked).id == "hold_time"
    every = [x.id for x in bank.questions]
    assert pick_question(bank, lookup, rng, asked=every) is not None  # all asked: start over
    assert pick_question(bank, lambda e, k: None, rng) is None  # nothing the library can show


def _round(qid: str = "neck_side_muscles", seed: int = 0, cfg: QuizConfig | None = None) -> QuizRound:
    bank = load_bank()
    q = bank.by_id(qid)
    assert q is not None

    def mirrored(a: Answer):
        return [f"{a.exercise}#{a.key}~m"] if a.key == "left" else []

    r = QuizRound(q, random.Random(seed), cfg or QuizConfig(), mirrored)
    r.start(0.0)
    return r


def ranking(best: str, scores: dict[str, float], accepted: bool = True) -> dict:
    return {"best": best, "accepted": accepted,
            "ranked": [{"key": k, "score": v} for k, v in sorted(scores.items(), key=lambda kv: -kv[1])]}


def test_round_maps_candidates_to_cards_and_shuffles_which_questions():
    orders = {tuple(_round(seed=s).order) for s in range(12)}
    assert orders == {(0, 1), (1, 0)}
    r = _round()
    for pos in (0, 1):
        assert r.candidates[r.answer_at(pos).candidate] == pos
    tilt = "neck_side_tilt#left"
    assert r.candidates[tilt + "~m"] == r.candidates[tilt]  # either side counts
    ox = _round("no_bouncing")
    assert ox.order == [0, 1] and ox.correct_pos == 1  # O stays on the left; "bouncing helps" is false


def test_holding_a_pose_confirms_it_after_a_second():
    cfg = QuizConfig()
    r = _round(cfg=cfg)
    assert r.update(cfg.intro_s + 0.01) == ["ask"] and r.phase == "ask"
    pos = r.correct_pos
    key = r.answer_at(pos).candidate
    other = r.answer_at(1 - pos).candidate
    t = cfg.intro_s + 0.1
    entered = []
    while t < cfg.intro_s + 3.0 and not entered:
        r.on_identify(ranking(key, {key: 0.8, other: 0.3}), t)
        entered = r.update(t)
        if not entered:
            assert 0.0 <= r.lock[pos] < 1.0 and r.lock[1 - pos] == 0.0
        t += 0.1
    assert entered == ["reveal"] and r.chosen == pos and r.via == "pose" and r.is_correct
    assert t - (cfg.intro_s + 0.1) == pytest.approx(cfg.confirm_s, abs=0.25)
    assert r.meter[pos] > r.meter[1 - pos]
    res = r.result()
    assert res["kind"] == "quiz" and res["correct"] and res["answered"] and res["answer"] == key
    assert res["question"] == "neck_side_muscles" and res["via"] == "pose" and res["seconds"] > 0


def test_switching_or_weak_poses_do_not_confirm():
    cfg = QuizConfig()
    r = _round(cfg=cfg)
    r.update(cfg.intro_s + 0.01)
    a, b = r.answer_at(0).candidate, r.answer_at(1).candidate
    t = cfg.intro_s + 0.1
    for i in range(30):  # alternating every 0.6 s never holds one long enough
        best = a if (i // 6) % 2 == 0 else b
        r.on_identify(ranking(best, {best: 0.9}), t)
        assert r.update(t) == []
        t += 0.1
    for _ in range(30):  # a weak match is shown on the meter but never locks
        r.on_identify(ranking(a, {a: cfg.min_score - 0.1}), t)
        assert r.update(t) == []
        t += 0.1
    for _ in range(30):  # neither does a ranking the identifier did not accept
        r.on_identify(ranking(a, {a: 0.9}, accepted=False), t)
        assert r.update(t) == []
        t += 0.1
    assert r.chosen == -1 and r.lock == [0.0, 0.0] and r.meter[0] > 0.3


def test_pointing_answers_and_unanswered_rounds_time_out():
    cfg = QuizConfig()
    r = _round(cfg=cfg)
    assert not r.choose(0)  # not before the question is asked
    r.update(cfg.intro_s + 0.01)
    wrong = 1 - r.correct_pos
    assert r.choose(wrong) and r.phase == "reveal" and r.via == "cursor" and not r.is_correct
    assert not r.choose(r.correct_pos)  # one answer per round
    assert r.update(cfg.intro_s + 0.01 + cfg.reveal_s + 0.01) == ["done"]

    r = _round(cfg=cfg)
    r.update(cfg.intro_s + 0.01)
    assert r.update(cfg.intro_s + cfg.answer_s + 0.02) == ["reveal"]
    res = r.result()
    assert not res["answered"] and not res["correct"] and res["via"] == "timeout" and res["seconds"] is None
    assert r.time_left() == 0.0
