"""Body quiz (docs/UI_DESIGN.md 6.6): the question bank and one quiz round, pure Python (no Qt).

Every third exercise of a course the visitor gets a question about anatomy or safe stretching with two answers. Each
answer is a key pose of a library exercise, shown by a mannequin; the visitor answers by *doing* one of them (the
engine's pose identification, ``start_identify`` -> ``identify_result``) or by pointing at it with the hand cursor
(dwell, touch or mouse). Then the round reveals the right answer with a one-line explanation.

``which`` questions ask which stretch does something; ``ox`` questions are true / false statements answered with two
fixed gestures (O = both arms up, X = the star pose), a classic of Korean classrooms.

The round is a small state machine driven by :meth:`QuizRound.update` (time) and :meth:`QuizRound.on_identify`
(rankings); the Qt service in :mod:`.service` feeds it and shows its :meth:`QuizRound.snapshot`.
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BANK_FILE = Path(__file__).resolve().parent / "data" / "quiz_bank.json"
KINDS = ("which", "ox")

#: Phases of a round: ``intro`` -> ``ask`` -> ``reveal`` -> ``done``.
PHASES: tuple[str, ...] = ("intro", "ask", "reveal", "done")


@dataclass(frozen=True, slots=True)
class Answer:
    exercise: str
    key: str
    label: Mapping[str, str]

    @property
    def candidate(self) -> str:
        """The identification candidate (``exercise#key``)."""
        return f"{self.exercise}#{self.key}"


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    kind: str
    region: str
    after: tuple[str, ...]
    question: Mapping[str, str]
    answers: tuple[Answer, Answer]
    correct: int
    explain: Mapping[str, str]
    highlight: tuple[str, ...] = ()

    @property
    def exercises(self) -> set[str]:
        return {a.exercise for a in self.answers}


@dataclass(slots=True)
class Bank:
    questions: list[Question]
    problems: list[str] = field(default_factory=list)

    def by_id(self, qid: str) -> Question | None:
        return next((q for q in self.questions if q.id == qid), None)


def _bi(value: Any) -> dict[str, str]:
    if isinstance(value, Mapping):
        return {str(k): str(v) for k, v in value.items() if isinstance(v, str)}
    return {"ko": str(value), "en": str(value)} if isinstance(value, str) else {}


def parse_bank(doc: Mapping[str, Any]) -> Bank:
    """Questions of a bank document (``posekiosk.quiz/1``); malformed entries are skipped and reported."""
    problems: list[str] = []
    gestures: dict[str, Answer] = {}
    for name, g in (doc.get("gestures") or {}).items():
        if isinstance(g, Mapping) and g.get("exercise") and g.get("key"):
            gestures[str(name)] = Answer(str(g["exercise"]), str(g["key"]), _bi(g.get("label")))
    out: list[Question] = []
    seen: set[str] = set()
    for i, q in enumerate(doc.get("questions") or []):
        if not isinstance(q, Mapping):
            problems.append(f"question {i}: not an object")
            continue
        qid = str(q.get("id") or f"q{i}")
        kind = str(q.get("kind", "which"))
        try:
            if qid in seen:
                raise ValueError("duplicate id")
            if kind == "ox":
                o, x = gestures.get("o"), gestures.get("x")
                if o is None or x is None:
                    raise ValueError("the bank has no O / X gestures")
                answers = (o, x)
                correct = {"o": 0, "x": 1}[str(q.get("correct", "")).lower()]
            elif kind == "which":
                raw = q.get("answers") or []
                if len(raw) != 2:
                    raise ValueError("needs exactly two answers")
                answers = tuple(  # type: ignore[assignment]
                    Answer(str(a["exercise"]), str(a["key"]), _bi(a.get("label"))) for a in raw)
                correct = int(q.get("correct", 0))
                if correct not in (0, 1):
                    raise ValueError("correct must be 0 or 1")
            else:
                raise ValueError(f"unknown kind {kind!r}")
            text, explain = _bi(q.get("question")), _bi(q.get("explain"))
            if not text.get("ko") or not text.get("en") or not explain.get("ko") or not explain.get("en"):
                raise ValueError("question and explanation need Korean and English")
            if answers[0].candidate == answers[1].candidate:
                raise ValueError("the two answers are the same pose")
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"question {qid}: {exc}")
            continue
        seen.add(qid)
        out.append(Question(qid, kind, str(q.get("region", "")), tuple(str(a) for a in q.get("after") or ()),
                            text, answers, correct, explain, tuple(str(h) for h in q.get("highlight") or ())))
    return Bank(out, problems)


def load_bank(path: Path | str | None = None) -> Bank:
    p = Path(path) if path is not None else BANK_FILE
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return Bank([], [f"{p.name}: {exc}"])
    return parse_bank(doc if isinstance(doc, Mapping) else {})


#: ``(exercise, key) -> pose spec or None`` - where the answer poses come from (the exercise library).
PoseLookup = Callable[[str, str], Mapping[str, Any] | None]


def feasible(q: Question, lookup: PoseLookup) -> bool:
    """Both answer poses exist in the library (so the mannequins can show them and the engine can identify them)."""
    return all(lookup(a.exercise, a.key) is not None for a in q.answers)


def pick_question(bank: Bank, lookup: PoseLookup, rng: random.Random, after: str = "", region: str = "",
                  asked: Iterable[str] = ()) -> Question | None:
    """The question for this moment: one not asked in this visit, preferably about the exercise just done (``after``),
    then about its body region, then any; ``which`` questions first among equals (they get the visitor moving)."""
    done = set(asked)
    pool = [q for q in bank.questions if q.id not in done and feasible(q, lookup)]
    if not pool:
        pool = [q for q in bank.questions if feasible(q, lookup)]  # every question was asked: start over
    if not pool:
        return None

    def rank(q: Question) -> tuple[int, int]:
        tie = 0 if q.kind == "which" else 1
        if after and after in q.after:
            return (0, tie)
        if region and q.region == region:
            return (1, tie)
        return (2, tie)

    best = min(rank(q) for q in pool)
    choices = [q for q in pool if rank(q) == best]
    return choices[rng.randrange(len(choices))]


@dataclass(slots=True)
class QuizConfig:
    intro_s: float = 2.6  #: "몸 퀴즈!" and the question appearing
    answer_s: float = 24.0  #: time to answer before the round reveals the answer anyway
    confirm_s: float = 1.0  #: an identified pose held this long is the visitor's answer
    reveal_s: float = 7.0  #: answer + explanation
    min_score: float = 0.55  #: identification score that counts toward confirming a pose
    smoothing_s: float = 0.25  #: time constant of the per-answer match meters


class QuizRound:
    """One question from asking to the reveal (see the module docstring).

    ``order`` maps screen positions (0 = left card "A", 1 = right card "B") to answers of the question: ``which``
    questions are shuffled so the right answer is not always on the same side; O / X keep O on the left.
    ``candidates`` maps identification keys (``exercise#key`` and, for one-sided poses, the mirrored
    ``exercise#key~m``) to screen positions."""

    def __init__(self, question: Question, rng: random.Random, config: QuizConfig | None = None,
                 mirrored_keys: Callable[[Answer], Sequence[str]] | None = None) -> None:
        self.q = question
        self.cfg = config or QuizConfig()
        self.order: list[int] = [0, 1]
        if question.kind == "which" and rng.random() < 0.5:
            self.order = [1, 0]
        self.candidates: dict[str, int] = {}
        for pos, ai in enumerate(self.order):
            ans = question.answers[ai]
            self.candidates[ans.candidate] = pos
            for extra in (mirrored_keys(ans) if mirrored_keys is not None else ()):
                self.candidates.setdefault(str(extra), pos)
        self.phase = "intro"
        self.since: float | None = None
        self.t = 0.0
        self.meter = [0.0, 0.0]  #: smoothed identification score of each card
        self.lock = [0.0, 0.0]  #: 0..1 confirmation progress of each card
        self._lock_pos = -1
        self._lock_since = 0.0
        self._last_rank_t: float | None = None
        self.chosen = -1  #: screen position chosen (-1 = none)
        self.via = ""  #: pose | cursor | timeout
        self.answer_t = 0.0
        self._ask_since = 0.0

    # ------------------------------------------------------------------ queries
    @property
    def correct_pos(self) -> int:
        """Screen position of the right answer."""
        return self.order.index(self.q.correct)

    @property
    def is_correct(self) -> bool:
        return self.chosen >= 0 and self.chosen == self.correct_pos

    def answer_at(self, pos: int) -> Answer:
        return self.q.answers[self.order[pos]]

    def phase_time(self) -> float:
        return 0.0 if self.since is None else max(0.0, self.t - self.since)

    def time_left(self) -> float:
        return max(0.0, self.cfg.answer_s - self.phase_time()) if self.phase == "ask" else 0.0

    # ------------------------------------------------------------------ driving
    def start(self, t: float) -> None:
        self.t = t
        self.phase, self.since = "intro", t

    def _phase(self, name: str) -> None:
        self.phase, self.since = name, self.t

    def update(self, t: float) -> list[str]:
        """Advance the clock; returns the phases entered in this step."""
        if self.since is None:
            self.start(t)
        self.t = max(self.t, t)
        entered: list[str] = []
        if self.phase == "intro" and self.phase_time() >= self.cfg.intro_s:
            self._phase("ask")
            self._ask_since = self.t
            entered.append("ask")
        elif self.phase == "ask":
            if self._lock_pos >= 0:
                held = self.t - self._lock_since
                self.lock = [0.0, 0.0]
                self.lock[self._lock_pos] = min(1.0, held / self.cfg.confirm_s)
                if held >= self.cfg.confirm_s:
                    self._answer(self._lock_pos, "pose")
                    entered.append("reveal")
            if self.phase == "ask" and self.phase_time() >= self.cfg.answer_s:
                self.via = "timeout"
                self._phase("reveal")
                entered.append("reveal")
        elif self.phase == "reveal" and self.phase_time() >= self.cfg.reveal_s:
            self._phase("done")
            entered.append("done")
        return entered

    def on_identify(self, ranking: Mapping[str, Any], t: float) -> None:
        """Feed one ``identify_result`` (``{best, accepted, ranked: [{key, score}]}``)."""
        if self.phase != "ask":
            return
        dt = 0.1 if self._last_rank_t is None else max(0.0, min(0.5, t - self._last_rank_t))
        self._last_rank_t = t
        k = min(1.0, dt / max(self.cfg.smoothing_s, 1e-3))
        scores = [0.0, 0.0]
        for entry in ranking.get("ranked") or []:
            if not isinstance(entry, Mapping):
                continue
            pos = self.candidates.get(str(entry.get("key", "")))
            if pos is not None:
                scores[pos] = max(scores[pos], float(entry.get("score", 0.0) or 0.0))
        for i in (0, 1):
            self.meter[i] += (scores[i] - self.meter[i]) * k
        best = ranking.get("best") if ranking.get("accepted") else None
        pos = self.candidates.get(str(best)) if best else None
        if pos is not None and scores[pos] >= self.cfg.min_score:
            if pos != self._lock_pos:
                self._lock_pos, self._lock_since = pos, t
        else:
            self._lock_pos = -1
            self.lock = [0.0, 0.0]

    def choose(self, pos: int, via: str = "cursor") -> bool:
        """The visitor picked a card by pointing (dwell, touch or mouse)."""
        if self.phase != "ask" or pos not in (0, 1):
            return False
        self._answer(pos, via)
        return True

    def _answer(self, pos: int, via: str) -> None:
        self.chosen, self.via = pos, via
        self.answer_t = self.t - self._ask_since
        self.lock = [0.0, 0.0]
        self.lock[pos] = 1.0
        self._phase("reveal")

    def result(self) -> dict[str, Any]:
        """``quizFinished`` payload."""
        answer = self.answer_at(self.chosen) if self.chosen >= 0 else None
        return {
            "kind": "quiz", "question": self.q.id, "question_kind": self.q.kind, "correct": self.is_correct,
            "answered": self.chosen >= 0, "answer": answer.candidate if answer else "",
            "position": self.chosen, "correct_position": self.correct_pos, "via": self.via or "timeout",
            "seconds": round(self.answer_t, 2) if self.chosen >= 0 else None,
        }

    def snapshot(self) -> dict[str, Any]:
        return {"phase": self.phase, "phaseTime": round(self.phase_time(), 3), "timeLeft": round(self.time_left(), 2),
                "answerSeconds": self.cfg.answer_s, "meter": [round(m, 3) for m in self.meter],
                "lock": [round(v, 3) for v in self.lock], "chosen": self.chosen, "correctPosition": self.correct_pos,
                "correct": self.is_correct, "via": self.via}


__all__ = ["BANK_FILE", "KINDS", "PHASES", "Answer", "Question", "Bank", "parse_bank", "load_bank", "feasible",
           "pick_question", "QuizConfig", "QuizRound", "PoseLookup"]
