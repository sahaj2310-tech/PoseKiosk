"""Scores and result cards of the visitor flow (pure Python; no Qt).

Builders for ``Kiosk.session.results`` (docs/APP_CONTRACT.md 6.2): the course card (total, stars, per-exercise rows,
the body-region profile, the left-right balance note, one encouraging line, the quiz tally), the duel card (winner,
wins, round history) and the Pose Wall card (score, best streak, today's top five).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .board import RANK_SHOWN
from .library import REGION_ORDER

#: Results profile: five bars from the head down (UI_DESIGN 6.9), plus legs / full body when they were trained.
PROFILE_REGIONS: tuple[str, ...] = REGION_ORDER
BALANCE_MARGIN = 0.08


def stars_of(score: float) -> int:
    """1-3 stars from a 0..1 score (a low score still gets one: progress, never a red X)."""
    return 3 if score >= 0.85 else 2 if score >= 0.6 else 1


def encourage_of(total: float) -> str:
    return "high" if total >= 0.8 else "mid" if total >= 0.55 else "low"


def summary_of(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The exercise summary inside an ``exercise_complete`` event: ``{summary: {...}}`` (simulator) or the summary
    itself (engine, ``ExerciseSummary.to_dict()``)."""
    if not isinstance(data, Mapping):
        return None
    inner = data.get("summary")
    if isinstance(inner, Mapping):
        return dict(inner)
    if "score" in data and ("reps_total" in data or "side_scores" in data or "score_abs" in data):
        return dict(data)
    return None


def _f(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def exercise_score(summaries: Mapping[int, Mapping[str, Any]], live: Mapping[int, Sequence[float]],
                   slots: Sequence[int]) -> float:
    """Score of one exercise for the result card: the mean summary score of the players, or - when the engine sent
    no summary - the 80th percentile of the live scores (what a visitor sustained, not a lucky frame)."""
    scores = [_f(summaries[s].get("score")) for s in slots if s in summaries]
    if scores:
        return float(sum(scores) / len(scores))
    values = sorted(float(v) for s in slots for v in live.get(s, []))
    if not values:
        return 0.0
    k = 0.8 * (len(values) - 1)
    lo = int(math.floor(k))
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def balance_of(rows: Sequence[Mapping[str, Any]]) -> str:
    """``even`` / ``left`` / ``right``: the side that stretched less over the alternating exercises; ``none`` when no
    exercise measured both sides (the engine could not tell them apart - ``asymmetry`` null, ``sides_distinguishable``
    false - or there were no two-sided exercises): the screen then shows "-", never an "even" it did not measure."""
    left, right = [], []
    for row in rows:
        sides = row.get("sides") or {}
        if "left" in sides and "right" in sides:
            left.append(_f(sides["left"]))
            right.append(_f(sides["right"]))
    if not left:
        return "none"
    lm, rm = sum(left) / len(left), sum(right) / len(right)
    if abs(lm - rm) <= BALANCE_MARGIN:
        return "even"
    return "left" if lm < rm else "right"


def course_results(rows: Sequence[Mapping[str, Any]], quiz: Sequence[Mapping[str, Any]] = (),
                   seconds: float = 0.0) -> dict[str, Any]:
    """The course card. ``rows``: ``{id, name, score, stars, region, sides, outcome}`` per exercise."""
    done = [r for r in rows if r.get("outcome") != "skipped"]
    total = float(sum(_f(r.get("score")) for r in done) / len(done)) if done else 0.0
    regions: dict[str, list[float]] = {}
    for r in done:
        regions.setdefault(str(r.get("region") or "full"), []).append(_f(r.get("score")))
    profile = [{"key": k, "value": round(sum(regions[k]) / len(regions[k]), 4)} for k in PROFILE_REGIONS if regions.get(k)]
    best = max(done, key=lambda r: _f(r.get("score")), default=None)
    correct = sum(1 for q in quiz if q.get("correct"))
    return {
        "kind": "course", "total": round(total, 4), "stars": stars_of(total) if done else 0,
        "exercises": [{"id": r.get("id", ""), "name": dict(r.get("name") or {}), "score": round(_f(r.get("score")), 4),
                       "stars": int(r.get("stars", 0) or 0), "skipped": r.get("outcome") == "skipped"} for r in rows],
        "regions": profile, "balance": balance_of(done), "encourage": encourage_of(total),
        "best": {"id": best.get("id", ""), "name": dict(best.get("name") or {})} if best is not None else {},
        "quiz": {"correct": correct, "total": len(quiz)}, "count": len(done), "minutes": max(1, int(round(seconds / 60)))
        if seconds > 0 else 0,
    }


def duel_results(wins: Sequence[int], names: Sequence[str], history: Sequence[Mapping[str, Any]],
                 nicks: Sequence[Sequence[int]] | None = None) -> dict[str, Any]:
    """The duel card: wins, the winner (2 = a draw) and the rounds."""
    a, b = (int(wins[0]), int(wins[1])) if len(wins) >= 2 else (0, 0)
    winner = 0 if a > b else 1 if b > a else 2
    played = [h for h in history if not h.get("replay")]
    best = [max((float(h["means"][s]) for h in played), default=0.0) for s in (0, 1)]
    return {"kind": "duel", "wins": [a, b], "winner": winner, "names": list(names),
            "nicks": [list(n) for n in (nicks or [])], "rounds": [dict(h) for h in history],
            "best": [round(v, 4) for v in best]}


def wall_results(score: int, best: int, board: Sequence[Mapping[str, Any]], result: Mapping[str, Any] | None = None,
                 nick: Sequence[int] | None = None, names: Sequence[str] = (), rank: int | None = None) -> dict[str, Any]:
    """The Pose Wall card: score, best streak and today's top five (``board`` already holds this run, best first;
    ``rank`` is this run's place on it when the board told, else it is found by score and nickname)."""
    result = dict(result or {})
    top = sorted(board, key=lambda e: -int(e.get("score", 0) or 0))[:5]
    if rank is None:
        rank = 0
        for i, e in enumerate(top):
            if int(e.get("score", 0) or 0) == int(score) and list(e.get("nick") or []) == list(nick or []):
                rank = i + 1
                break
    elif rank > RANK_SHOWN:
        rank = 0  # far down today's list: no "#23 today"
    return {"kind": "wall", "score": int(score), "best": int(best), "passes": int(result.get("passes") or 0),
            "misses": int(result.get("misses") or 0), "top": [dict(e) for e in top], "rank": rank,
            "nick": list(nick or []), "names": list(names), "players": list(result.get("players") or [])}


__all__ = ["stars_of", "encourage_of", "summary_of", "exercise_score", "balance_of", "course_results", "duel_results",
           "wall_results", "PROFILE_REGIONS", "RANK_SHOWN"]
