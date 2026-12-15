"""What the visitor flow stores (pure Python; no Qt): :class:`VisitRecorder` over :class:`posekiosk.data.DataStore`.

Privacy (PROJECT_CONTEXT 7.6): no images, no faces, no names. A visit gets a random session id; participants are
anonymous rows (slot, stature, a body-proportion summary); nicknames are never stored, only the two small indices
the display derives them from (wall top five).

* **session** - when the play mode is chosen (notice): mode, language, participant count, engine / camera summary;
  ended with the reason (``completed``, ``abandoned``, ``timeout``, ``error``, ``admin``) and the languages used.
* **participant** - one per joined player.
* **attempt** - one per exercise per player from the engine's exercise summary, with its repetitions (``rep`` rows
  per repetition and side); duel rounds and Pose Wall runs as attempts as well.
* **event** - joins, leaves, cannot-see, language switches, quits, pauses, quiz answers, time-outs.
* **survey** - the satisfaction rating.
* **perf_sample** - every 5 s from :class:`posekiosk.data.PerfAggregator`, fed with the engine's status messages, the
  presentation latency of every frame shown (arrival -> frame swap, :mod:`posekiosk.app.present`) and, alongside, the
  arrival -> hand-over latency of every frame the application took; engine start-up frames are counted, not timed.

Every call returns at once: the store queues rows and commits them on its own writer thread. Reading today's Pose Wall
board (:class:`posekiosk.app.session.board.WallBoard`: the database is its only source) happens once, on a background
thread; after that the board in memory follows every run the flow stores.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .board import WALL_EXERCISE_ID, WallBoard

_log = logging.getLogger(__name__)

SIDES = ("none", "left", "right", "both")


def _num(value: Any, lo: float | None = None, hi: float | None = None) -> float | None:
    """A finite float inside ``[lo, hi]`` or None (the store complains about values outside its ranges)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if lo is not None and v < lo:
        return None
    if hi is not None and v > hi:
        return None
    return v


def _unit(value: Any) -> float | None:
    v = _num(value)
    return None if v is None else min(1.0, max(0.0, v))


def _int(value: Any, lo: int = 0) -> int | None:
    v = _num(value)
    if v is None or v != math.floor(v) or v < lo:
        return None
    return int(v)


def reps_from_summary(summary: Mapping[str, Any] | None) -> list[Any]:
    """``RepRecord`` rows (one per repetition and side) from an ``ExerciseSummary.to_dict()``."""
    from ...data import RepRecord

    if not isinstance(summary, Mapping):
        return []
    out: list[Any] = []
    for rep in summary.get("reps") or []:
        if not isinstance(rep, Mapping):
            continue
        legs = [leg for leg in rep.get("legs") or [] if isinstance(leg, Mapping)]
        by_side: dict[str, list[Mapping[str, Any]]] = {}
        for leg in legs:
            by_side.setdefault(str(leg.get("side", "none")), []).append(leg)
        index = _int(rep.get("index"))
        if index is None:
            continue
        for side, side_legs in by_side.items():
            weights = [max(0.0, _num(leg.get("weight"), 0.0) or 0.0) for leg in side_legs]
            wsum = sum(weights)
            score = (sum(w * (_num(leg.get("score"), 0.0, 1.0) or 0.0) for w, leg in zip(weights, side_legs))
                     / wsum) if wsum > 0 else None
            forward = [leg for leg in side_legs if not leg.get("returning")]
            reach = max((_num(leg.get("reach"), 0.0, 10.0) or 0.0 for leg in forward), default=None)
            forms = [_num(leg.get("form"), 0.0, 1.0) for leg in forward]
            forms = [f for f in forms if f is not None]
            hold = sum(_num(leg.get("credit_s"), 0.0) or 0.0 for leg in side_legs if leg.get("kind") == "hold")
            duration = sum(_num(leg.get("duration_s"), 0.0) or 0.0 for leg in side_legs)
            out.append(RepRecord(attempt_id="", index=index, side=side if side in SIDES else "none",
                                 score=_unit(score), reach=reach, form=(sum(forms) / len(forms)) if forms else None,
                                 hold_s=hold if any(leg.get("kind") == "hold" for leg in side_legs) else None,
                                 duration_s=duration or None))
    return out


def attempt_fields(summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """The ``AttemptRecord`` fields an exercise summary provides."""
    if not isinstance(summary, Mapping):
        return {}
    legs = [leg for rep in summary.get("reps") or [] if isinstance(rep, Mapping)
            for leg in rep.get("legs") or [] if isinstance(leg, Mapping)]
    legs += [leg for leg in summary.get("open_legs") or [] if isinstance(leg, Mapping)]
    forward = [leg for leg in legs if not leg.get("returning")]
    holds = [leg for leg in legs if leg.get("kind") == "hold"]
    alphas = [v for v in (_num(a, 0.0, 10.0) for a in (summary.get("alphas") or {}).values()) if v is not None]
    hold_need = 0.0
    for leg in holds:
        completion = _num(leg.get("hold_completion"), 0.0, 1.0)
        credit = _num(leg.get("credit_s"), 0.0) or 0.0
        if completion and completion > 0:
            hold_need += credit / completion
    score_abs = summary.get("score_abs", summary.get("score"))
    return {
        "score": _unit(score_abs), "personal_score": _unit(summary.get("score")),
        "passed": bool(summary["passed"]) if "passed" in summary else None,
        "repetitions": _int(summary.get("reps_counted")), "repetitions_target": _int(summary.get("reps_total")),
        "peak_reach": max((_num(leg.get("reach"), 0.0, 10.0) or 0.0 for leg in forward), default=None),
        "hold_s": sum(_num(leg.get("credit_s"), 0.0) or 0.0 for leg in holds) if holds else None,
        "hold_required_s": round(hold_need, 2) if hold_need > 0 else None,
        "asymmetry": _num(summary.get("asymmetry"), -100.0, 100.0) if summary.get("alternating") else None,
        "side": "both" if summary.get("alternating") else "none",
        "alpha": min(alphas) if alphas else None,
        "duration_s": _num(summary.get("duration_s"), 0.0, 86_400.0) or None,
    }


class VisitRecorder:
    """Stores visits (see the module docstring). ``store`` None records nothing but keeps the counters (tests)."""

    def __init__(self, store: Any = None, *, engine_info: Callable[[], Any] | None = None,
                 perf_period_s: float = 5.0, clock: Callable[[], float] = time.monotonic) -> None:
        from ...data import PerfAggregator

        self.store = store
        self.visit_id = ""
        self.mode = ""
        self.counts: Counter[str] = Counter()
        self._engine_info = engine_info
        self._participants: dict[int, str] = {}
        self._languages: list[str] = []
        self._perf = PerfAggregator(perf_period_s, clock=clock)
        self._perf_lock = threading.Lock()
        #: Today's Pose Wall board (read from the database once, then kept up to date by ``add_wall_score``).
        self.board = WallBoard()
        self._board_loading = False

    # ------------------------------------------------------------------ visits
    def start_visit(self, mode: str, language: str, players: Sequence[Any]) -> str:
        from ...data import SessionRecord

        if self.visit_id:
            self.end_visit("abandoned", language)
        self.mode = mode
        self._participants = {}
        self._languages = [language]
        engine, camera = None, None
        if self._engine_info is not None:
            try:
                engine, camera = self._engine_info()
            except Exception:  # noqa: BLE001 - decoration only
                engine, camera = None, None
        record = SessionRecord(mode=mode, language=language, participant_count=len(players), engine=engine,
                               camera=camera)
        self.visit_id = self._call("save_session", record) or ""
        self.counts["session"] += 1
        for p in players:
            self.add_player(p)
        return self.visit_id

    def add_player(self, player: Any) -> None:
        from ...data import ParticipantRecord

        if not self.visit_id:
            return
        slot = int(getattr(player, "slot", 0))
        if slot in self._participants:
            return
        stature = _num(getattr(player, "stature", None), 0.9, 2.3)
        record = ParticipantRecord(session_id=self.visit_id, slot=max(0, slot), stature_m=stature,
                                   proportions=getattr(player, "proportions", None))
        pid = self._call("save_participant", record)
        if pid:
            self._participants[slot] = pid
        self.counts["participant"] += 1

    def end_visit(self, reason: str, language: str) -> None:
        from ...data import SessionRecord

        if not self.visit_id:
            return
        if language and language not in self._languages:
            self._languages.append(language)
        if len(self._languages) > 1:
            self._call("save_session", SessionRecord(mode=self.mode, language=language, id=self.visit_id,
                                                     details={"languages": list(self._languages)}))
        self._call("end_session", self.visit_id, reason or "completed",
                   participant_count=len(self._participants) or None)
        self.counts["end"] += 1
        self.visit_id = ""
        self._participants = {}

    def language(self, code: str) -> None:
        if self.visit_id and code and code not in self._languages:
            self._languages.append(code)

    # ------------------------------------------------------------------ rows
    def attempt(self, slot: int, exercise_id: str, summary: Mapping[str, Any] | None, outcome: str,
                extra: Mapping[str, Any] | None = None) -> None:
        from ...data import AttemptRecord

        if not self.visit_id:
            return
        extra = dict(extra or {})
        fields = attempt_fields(summary)
        if not fields and extra.get("score") is not None:
            fields["score"] = _unit(extra.get("score"))
        details = {k: v for k, v in extra.items() if v is not None and k not in ("mean_coverage", "cannot_see")}
        if isinstance(summary, Mapping):
            for key in ("side_scores", "side_scores_abs", "reps_counted", "reps_total", "done"):
                if key in summary:
                    details[key] = summary[key]
        record = AttemptRecord(
            session_id=self.visit_id, exercise_id=str(exercise_id), participant_id=self._participants.get(slot),
            outcome=outcome if outcome in ("completed", "abandoned", "timeout", "skipped", "error") else "completed",
            mean_coverage=_unit(extra.get("mean_coverage")), cannot_see_count=_int(extra.get("cannot_see")),
            details=details or None, **fields,
        )
        if record.duration_s is None and summary is None:
            record.duration_s = 0.0 if outcome == "skipped" else None
        reps = reps_from_summary(summary)
        self._call("save_attempt", record, reps)
        self.counts["attempt"] += 1
        self.counts["rep"] += len(reps)

    def event(self, kind: str, slot: int | None = None, data: Any = None) -> None:
        from ...data import EventRecord

        self.language_from_event(kind, data)
        record = EventRecord(kind=str(kind), session_id=self.visit_id or None,
                             slot=slot if isinstance(slot, int) and slot >= 0 else None, data=data)
        self._call("add_event", record)
        self.counts["event"] += 1

    def language_from_event(self, kind: str, data: Any) -> None:
        if kind == "language" and isinstance(data, Mapping):
            self.language(str(data.get("to", "")))

    def survey(self, rating: int, slot: int | None = None) -> None:
        from ...data import SurveyRecord

        if not 1 <= int(rating) <= 5:
            return
        record = SurveyRecord(rating=int(rating), session_id=self.visit_id or None,
                              participant_id=self._participants.get(slot) if slot is not None else
                              next(iter(self._participants.values()), None))
        self._call("add_survey", record)
        self.counts["survey"] += 1

    # ------------------------------------------------------------------ performance
    def status(self, fields: Mapping[str, Any]) -> None:
        with self._perf_lock:
            self._perf.add_status(fields)

    def presented(self, latency_ms: float) -> None:
        """Frame arrival -> the frame swap that showed the result (the latency KPI, posekiosk.app.present)."""
        with self._perf_lock:
            self._perf.add_presentation(latency_ms)

    def handover(self, latency_ms: float) -> None:
        """Frame arrival -> the application took the result (the earlier measure, stored alongside)."""
        with self._perf_lock:
            self._perf.add_handover(latency_ms)

    def latency_excluded(self, n: int = 1) -> None:
        """Engine start-up frames left out of the latency figures."""
        with self._perf_lock:
            self._perf.add_excluded(n)

    def poll(self, force: bool = False) -> None:
        with self._perf_lock:
            sample = self._perf.poll(force=force)
        if sample is not None:
            self._call("add_perf_sample", sample)
            self.counts["perf_sample"] += 1

    # ------------------------------------------------------------------ Pose Wall board
    def load_board_async(self) -> None:
        """Read today's Pose Wall runs from the database on a background thread (never on the GUI thread)."""
        if self.store is None or self._board_loading or self.board.loaded:
            return
        self._board_loading = True
        store = self.store

        def work() -> None:
            try:
                self.board.load(store)
            except Exception:  # noqa: BLE001 - a missing board only shortens the top five
                _log.debug("today's wall board could not be read", exc_info=True)
            finally:
                self._board_loading = False

        threading.Thread(target=work, name="posekiosk-session-board", daemon=True).start()

    def wall_board(self) -> list[dict[str, Any]]:
        """Today's Pose Wall runs, best first (``{score, nick, time, visit, best_streak, passes, misses, players}``)."""
        return self.board.entries()

    def add_wall_score(self, score: int, nick: Sequence[int], **stats: Any) -> int:
        """Put a finished run on today's board (it is stored with the visit's attempts); returns its rank (0: none).
        ``stats``: ``best_streak``, ``passes``, ``misses``, ``players``."""
        return self.board.add(score, nick, visit=self.visit_id, **stats)

    def reset_wall_board(self) -> bool:
        """Clear today's board (administrator); the runs stay in the records. True when the reset was stored."""
        return self.board.reset(self.store)

    # ------------------------------------------------------------------ shutdown
    def close(self, timeout: float = 2.0) -> None:
        """End an open visit (``shutdown``), write the last performance sample and close the store."""
        if self.visit_id:
            self.end_visit("shutdown", self._languages[-1] if self._languages else "")
        self.poll(force=True)
        if self.store is not None:
            try:
                self.store.close(timeout)
            except Exception:  # noqa: BLE001
                _log.exception("data store did not close cleanly")

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if self.store is None:
            return None
        try:
            return getattr(self.store, name)(*args, **kwargs)
        except Exception:  # noqa: BLE001 - the store never raises by contract; be safe anyway
            _log.exception("data store %s failed", name)
            return None


__all__ = ["VisitRecorder", "reps_from_summary", "attempt_fields", "WALL_EXERCISE_ID"]
