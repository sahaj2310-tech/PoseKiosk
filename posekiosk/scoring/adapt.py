"""Bounded range adaptation (docs/ARCHITECTURE.md section 9.4 item 6, research note R3 section 8.8).

Individual flexibility, not age, is the real spread between visitors: one person folds forward to the floor, another
stops at the knees, and both are stretching correctly. The adapter watches the *first* repetition. When a visitor
settles - steady, clearly on the way, clearly short of the authored goal - it proposes a factor ``alpha`` for that leg:
the share of the baseline-to-goal excursion the visitor sustains comfortably. The runner then moves the goal toward the
baseline by that factor (per-joint slerp), so the live percentage speaks about the visitor's own range, and it keeps
reporting the absolute percentage against the authored goal next to it.

Guarantees, enforced here and checked in ``tests/scoring/test_adapt.py``:

* **bounded** - ``alpha`` is clipped to ``[alpha_min, 1]`` (``alpha_min`` = 0.6): sandbagging the first repetition
  cannot buy more than a 40 % shorter range;
* **never extends** - a factor is never above 1, so a goal is never pushed beyond what the author posed;
* **one proposal per leg** - a factor is fixed once proposed, and nothing is proposed after :meth:`RangeAdapter.freeze`
  (the runner freezes the adapter when the first repetition ends);
* **off by default** - the runner only consults an adapter when ``RunnerParams.adapt_range`` is set; a duel compares
  absolute scores unless the application decides otherwise.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Hashable
from dataclasses import dataclass

#: Hard limits of the factor; ``AdaptParams`` can narrow them but never widen them.
ALPHA_FLOOR = 0.6
ALPHA_CEIL = 1.0


@dataclass(slots=True)
class AdaptParams:
    """Tunable constants of the plateau detector. Phases are fractions of the leg's excursion (0 = baseline, 1 = goal)."""

    alpha_min: float = ALPHA_FLOOR  #: lowest factor that may be proposed (clipped to ``ALPHA_FLOOR`` at least)
    plateau_s: float = 1.5  #: the visitor must stay put for this long before a plateau is accepted
    plateau_band: float = 0.08  #: largest spread (max - min) of the phase inside the plateau window
    steady_speed: float = 0.05  #: statures / s; RMS landmark speed must stay below this inside the window
    min_phase: float = 0.30  #: a plateau below this is "has not started yet", not a range limit
    short_of_goal: float = 0.90  #: a plateau at or beyond this needs no adaptation
    max_gap_s: float = 0.5  #: a longer pause between observations restarts the window


class RangeAdapter:
    """Detects a sustained plateau short of the goal and proposes a bounded range factor for the leg.

    Feed it one sample per frame with :meth:`observe` while the leg is being attempted. ``key`` identifies the leg
    (the runner uses the ``(start, goal)`` pose-key pair, so a hold shares the factor of the move that leads into it).
    """

    __slots__ = ("params", "_alpha", "_key", "_window", "_frozen")

    def __init__(self, params: AdaptParams | None = None) -> None:
        self.params: AdaptParams = params or AdaptParams()
        self._alpha: dict[Hashable, float] = {}
        self._key: Hashable | None = None
        self._window: deque[tuple[float, float, float]] = deque()
        self._frozen = False

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget every factor and observation (new visitor or exercise restart)."""
        self._alpha.clear()
        self._window.clear()
        self._key = None
        self._frozen = False

    def freeze(self) -> None:
        """Stop proposing: called when the observation phase (the first repetition) is over."""
        self._frozen = True
        self._window.clear()
        self._key = None

    @property
    def frozen(self) -> bool:
        """True once :meth:`freeze` has been called; :meth:`observe` then always returns ``None``."""
        return self._frozen

    def alpha(self, key: Hashable) -> float:
        """The factor in force for ``key`` (1.0 when nothing was proposed)."""
        return self._alpha.get(key, 1.0)

    def factors(self) -> dict[Hashable, float]:
        """A copy of every proposed factor, keyed like :meth:`observe`."""
        return dict(self._alpha)

    # ------------------------------------------------------------------ observation
    def observe(self, key: Hashable, phase: float, speed: float, t_s: float, measured: bool = True) -> float | None:
        """Feed one frame of the current leg; return a factor on the frame a plateau is confirmed, else ``None``.

        Args:
            key: identity of the leg being attempted.
            phase: fitted position along the leg's path in units of the *authored* excursion (0 baseline, 1 goal).
            speed: landmark speed normalised by body size (statures / s) - the runner's steadiness signal.
            t_s: time of the frame in seconds.
            measured: False when the visitor could not be measured in this frame (not visible, coverage gate
                closed); the plateau must be observed without such gaps, so the window restarts.
        """
        if self._frozen or key in self._alpha:
            return None
        p = self.params
        window = self._window
        if key != self._key:
            window.clear()
            self._key = key
        if not measured or not math.isfinite(phase) or not math.isfinite(speed):
            window.clear()
            return None
        if window and (t_s - window[-1][0] > p.max_gap_s or t_s < window[-1][0]):
            window.clear()
        window.append((float(t_s), float(phase), float(speed)))
        # Keep exactly one sample at or before the left edge of the window, so "the window is covered" is decidable.
        edge = t_s - p.plateau_s
        while len(window) >= 2 and window[1][0] <= edge + 1e-9:
            window.popleft()
        if window[0][0] > edge + 1e-9:
            return None  # not enough history yet

        lo = hi = window[0][1]
        total = 0.0
        speed2 = 0.0
        for _, u, v in window:
            lo = min(lo, u)
            hi = max(hi, u)
            total += u
            speed2 += v * v
        n = len(window)
        level = total / n
        rms_speed = math.sqrt(speed2 / n)
        if hi - lo > p.plateau_band or rms_speed > p.steady_speed:
            return None  # still moving, or shaking
        if level < p.min_phase or level >= p.short_of_goal:
            return None  # has not really started, or is close enough to the authored goal
        alpha = min(max(level, max(p.alpha_min, ALPHA_FLOOR)), ALPHA_CEIL)
        self._alpha[key] = alpha
        window.clear()
        return alpha


__all__ = ["ALPHA_FLOOR", "ALPHA_CEIL", "AdaptParams", "RangeAdapter"]
