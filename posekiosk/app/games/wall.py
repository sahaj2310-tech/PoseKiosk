"""Pose Wall game logic (docs/UI_DESIGN.md 6.8): pure Python, no Qt, deterministic for a given seed.

A wall with a body-shaped opening - the ghost of a goal pose in the player's own proportions - approaches every few
seconds. When it arrives the player has to be in the pose: during the last ``judge_s`` seconds of the approach (the
judging window) the live match score of every player is sampled, and each player whose mean score reaches
``pass_score`` fits through the opening. A wall that any player does not fit costs one of the team's ``lives``; three
misses end the run. Every wall comes a little faster (``speedup``) down to ``min_period_s``. Consecutive passes build a
streak that multiplies the points (x2 after 3, x3 after 6, ...). One or two players play together, each with their own
opening in the same wall.

The game is driven by :meth:`WallGame.update` with the current time and the live scores; it returns the events of
that step (``WallEvent``) and keeps a plain-data :meth:`WallGame.snapshot` for the screen. Time is whatever monotonic
clock the caller uses (the kiosk's flow clock, which tests run faster than real time).
"""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: Phases of a run, in order: ``intro`` -> (``approach`` -> ``result``)* -> ``gameover`` -> ``done``.
PHASES: tuple[str, ...] = ("intro", "approach", "result", "gameover", "done")


@dataclass(slots=True)
class WallConfig:
    """Rules and timings of a run (seconds of game time)."""

    lives: int = 3
    intro_s: float = 3.4  #: title, rules and a 3-2-1 before the first wall
    first_period_s: float = 5.6  #: travel time of the first wall
    min_period_s: float = 3.0  #: the fastest wall
    speedup: float = 0.93  #: each wall's period is the previous one times this
    judge_s: float = 1.2  #: the judging window at the end of the approach
    pass_score: float = 0.60  #: mean live score in the window that fits through the opening
    perfect_score: float = 0.85  #: mean score of a "perfect" fit (bonus points)
    result_s: float = 1.3  #: the pass / crash moment
    gameover_s: float = 4.5  #: the game-over card before the run ends
    base_points: int = 100
    perfect_bonus: int = 50
    streak_step: int = 3  #: the multiplier grows by one every this many consecutive passes
    max_multiplier: int = 5
    min_samples: int = 2  #: fewer samples than this in the window count as not seen (a miss)
    max_walls: int = 60  #: safety stop for a run nobody ends (the flow also has its own limit)

    def period(self, index: int) -> float:
        """Travel time of wall ``index`` (0-based)."""
        return max(self.min_period_s, self.first_period_s * self.speedup ** max(0, index))

    def multiplier(self, streak: int) -> int:
        """Points multiplier for a pass that makes the streak ``streak`` long."""
        return min(self.max_multiplier, 1 + max(0, streak - 1) // max(1, self.streak_step))


@dataclass(frozen=True, slots=True)
class WallPose:
    """One pose of the wall pool: the exercise and key pose it comes from, its pose spec (anatomical angles) and
    what the screen calls it."""

    exercise: str
    key: str
    spec: Mapping[str, Any]
    name: Mapping[str, str] = field(default_factory=dict)
    mirror: bool = False

    @property
    def id(self) -> str:
        return f"{self.exercise}#{self.key}" + ("~m" if self.mirror else "")


@dataclass(slots=True)
class WallEvent:
    """Something that happened in one :meth:`WallGame.update` step."""

    kind: str  #: wall | judge | pass | crash | gameover | done
    index: int = -1  #: wall index
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WallRound:
    """The record of one wall."""

    index: int
    pose: WallPose
    period: float
    started: float
    samples: dict[int, list[float]] = field(default_factory=dict)
    means: dict[int, float] = field(default_factory=dict)
    fits: dict[int, bool] = field(default_factory=dict)
    points: int = 0
    passed: bool = False
    perfect: bool = False
    window_open: bool = False  #: the judging window has been announced

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "exercise": self.pose.exercise, "key": self.pose.key, "mirror": self.pose.mirror,
                "passed": self.passed, "perfect": self.perfect, "points": self.points,
                "score": round(min(self.means.values()) if self.means else 0.0, 3),
                "means": {str(k): round(v, 3) for k, v in self.means.items()},
                "fits": {str(k): bool(v) for k, v in self.fits.items()}}


def plan_poses(poses: Sequence[WallPose], count: int, rng: random.Random) -> list[WallPose]:
    """A sequence of ``count`` poses from the pool: shuffled rounds of the whole pool, never the same pose twice in a
    row (nor the same exercise when the pool allows it)."""
    pool = list(poses)
    if not pool:
        return []
    several = len({p.exercise for p in pool}) > 1

    def fresh() -> list[WallPose]:
        batch = pool[:]
        rng.shuffle(batch)
        return batch

    def first(bag: list[WallPose], last: WallPose | None, strict: bool) -> int | None:
        for k, p in enumerate(bag):
            if last is None or (p.id != last.id and (not strict or not several or p.exercise != last.exercise)):
                return k
        return None

    out: list[WallPose] = []
    bag: list[WallPose] = []
    while len(out) < count:
        if not bag:
            bag = fresh()
        last = out[-1] if out else None
        k = first(bag, last, strict=True)
        if k is None:  # what is left of this round does not fit here: it waits for the next round's poses
            bag.extend(fresh())
            k = first(bag, last, strict=True)
        if k is None:
            k = first(bag, last, strict=False)
        out.append(bag.pop(k if k is not None else 0))
    return out


class WallGame:
    """One run of the Pose Wall for one or two players (see the module docstring)."""

    def __init__(self, slots: Sequence[int], poses: Sequence[WallPose], config: WallConfig | None = None,
                 seed: int = 0) -> None:
        if not poses:
            raise ValueError("the Pose Wall needs at least one pose")
        self.cfg = config or WallConfig()
        self.slots: tuple[int, ...] = tuple(sorted({int(s) for s in slots})) or (0,)
        self.rng = random.Random(seed)
        self.plan = plan_poses(poses, self.cfg.max_walls, self.rng)
        self.phase = "intro"
        self.phase_since: float | None = None
        self.t = 0.0
        self.lives = self.cfg.lives
        self.score = 0
        self.streak = 0
        self.best_streak = 0
        self.passes = 0
        self.misses = 0
        self.rounds: list[WallRound] = []
        self.slot_passes: dict[int, int] = dict.fromkeys(self.slots, 0)
        self.last: dict[str, Any] = {}
        self.result: dict[str, Any] | None = None

    # ------------------------------------------------------------------ queries
    @property
    def current(self) -> WallRound | None:
        return self.rounds[-1] if self.rounds else None

    @property
    def index(self) -> int:
        return len(self.rounds) - 1

    @property
    def multiplier(self) -> int:
        """Multiplier the next pass would earn."""
        return self.cfg.multiplier(self.streak + 1)

    def phase_time(self) -> float:
        return 0.0 if self.phase_since is None else max(0.0, self.t - self.phase_since)

    def progress(self) -> float:
        """Approach of the current wall, 0 (far) .. 1 (arrived)."""
        r = self.current
        if r is None or self.phase != "approach":
            return 1.0 if self.phase == "result" else 0.0
        return min(1.0, max(0.0, (self.t - r.started) / r.period))

    def judging(self) -> bool:
        r = self.current
        return (self.phase == "approach" and r is not None
                and self.t - r.started >= r.period - self.cfg.judge_s)

    def judge_progress(self) -> float:
        """0..1 through the judging window (0 before it opens)."""
        r = self.current
        if r is None or self.phase != "approach":
            return 0.0
        return min(1.0, max(0.0, (self.t - r.started - (r.period - self.cfg.judge_s)) / self.cfg.judge_s))

    def upcoming(self, n: int = 2) -> list[WallPose]:
        """The next ``n`` poses after the current wall."""
        i = len(self.rounds)
        return self.plan[i:i + n]

    # ------------------------------------------------------------------ driving
    def start(self, t: float) -> list[WallEvent]:
        self.t = t
        self.phase = "intro"
        self.phase_since = t
        return []

    def update(self, t: float, scores: Mapping[int, float] | None = None,
               seen: Mapping[int, bool] | None = None) -> list[WallEvent]:
        """Advance to time ``t`` with the players' live match scores (0..1) of the current wall's pose.

        ``seen`` tells whether the engine could measure each player; unmeasured samples are not recorded (a player the
        camera cannot see does not fit through)."""
        if self.phase_since is None:
            self.start(t)
        self.t = max(self.t, t)
        events: list[WallEvent] = []
        scores = scores or {}
        seen = seen or {}
        if self.phase == "intro":
            if self.phase_time() >= self.cfg.intro_s:
                events += self._next_wall()
        elif self.phase == "approach":
            r = self.current
            assert r is not None
            if self.judging():
                if not r.window_open:  # announced once, also when nobody can be measured
                    r.window_open = True
                    events.append(WallEvent("judge", r.index))
                for s in self.slots:
                    if s in scores and seen.get(s, True):
                        r.samples.setdefault(s, []).append(min(1.0, max(0.0, float(scores[s]))))
            if self.t - r.started >= r.period:
                events += self._judge(r)
        elif self.phase == "result":
            if self.phase_time() >= self.cfg.result_s:
                if self.lives <= 0 or len(self.rounds) >= len(self.plan):
                    self._phase("gameover")
                    events.append(WallEvent("gameover", self.index, self.summary()))
                else:
                    events += self._next_wall()
        elif self.phase == "gameover":
            if self.phase_time() >= self.cfg.gameover_s:
                self._phase("done")
                self.result = self.summary()
                events.append(WallEvent("done", self.index, dict(self.result)))
        return events

    def abort(self) -> dict[str, Any]:
        """End the run now; returns the summary with ``aborted``."""
        self._phase("done")
        self.result = dict(self.summary(), aborted=True)
        return self.result

    # ------------------------------------------------------------------ internals
    def _phase(self, name: str) -> None:
        self.phase = name
        self.phase_since = self.t

    def _next_wall(self) -> list[WallEvent]:
        i = len(self.rounds)
        pose = self.plan[i]
        r = WallRound(index=i, pose=pose, period=self.cfg.period(i), started=self.t)
        self.rounds.append(r)
        self._phase("approach")
        return [WallEvent("wall", i, {"pose": pose.id, "period": r.period})]

    def _judge(self, r: WallRound) -> list[WallEvent]:
        cfg = self.cfg
        for s in self.slots:
            samples = r.samples.get(s, [])
            r.means[s] = sum(samples) / len(samples) if len(samples) >= cfg.min_samples else 0.0
            r.fits[s] = r.means[s] >= cfg.pass_score
        r.passed = all(r.fits.values())
        r.perfect = r.passed and all(m >= cfg.perfect_score for m in r.means.values())
        fitted = [s for s in self.slots if r.fits[s]]
        for s in fitted:
            self.slot_passes[s] += 1
        if r.passed:
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.passes += 1
            mult = cfg.multiplier(self.streak)
        else:
            self.streak = 0
            self.misses += 1
            self.lives -= 1
            mult = 1
        # Every player who fits scores, also on a wall the team crashed into (two players: no one is punished twice).
        points = 0
        for s in fitted:
            points += (cfg.base_points + (cfg.perfect_bonus if r.means[s] >= cfg.perfect_score else 0)) * mult
        r.points = points
        self.score += points
        self.last = {"index": r.index, "passed": r.passed, "perfect": r.perfect, "points": points, "multiplier": mult,
                     "fits": dict(r.fits), "means": {k: round(v, 3) for k, v in r.means.items()},
                     "lives": self.lives, "streak": self.streak}
        self._phase("result")
        kind = "pass" if r.passed else "crash"
        return [WallEvent(kind, r.index, dict(self.last))]

    def summary(self) -> dict[str, Any]:
        """Plain-data result of the run (``wallFinished``): score, best streak, passes, misses and every wall."""
        return {
            "kind": "wall", "score": int(self.score), "best_streak": int(self.best_streak),
            "best": int(self.best_streak), "passes": int(self.passes), "misses": int(self.misses),
            "walls": len(self.rounds), "slots": list(self.slots),
            "slot_passes": {str(k): int(v) for k, v in self.slot_passes.items()},
            "rounds": [r.to_dict() for r in self.rounds],
        }

    def snapshot(self) -> dict[str, Any]:
        """Everything the screen shows, as plain data."""
        r = self.current
        return {
            "phase": self.phase, "phaseTime": round(self.phase_time(), 3), "index": self.index,
            "progress": round(self.progress(), 4), "judging": self.judging(),
            "judgeProgress": round(self.judge_progress(), 4),
            "period": r.period if r else self.cfg.first_period_s, "lives": self.lives, "maxLives": self.cfg.lives,
            "score": self.score, "streak": self.streak, "bestStreak": self.best_streak, "multiplier": self.multiplier,
            "passes": self.passes, "misses": self.misses, "pose": r.pose.id if r else "",
            "last": dict(self.last),
        }


# Today's board is not kept here: the database is its only source (posekiosk.app.session.board.WallBoard).
__all__ = ["PHASES", "WallConfig", "WallPose", "WallEvent", "WallRound", "WallGame", "plan_poses"]
