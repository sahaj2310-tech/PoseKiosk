"""Timeline preview of the Pose Studio (pure Python; the controller samples it from a GUI-thread timer).

The beats of a :class:`~posekiosk.app.studio.document.DocState` become a schedule of segments, exactly in the order the
runner will ask for them: one pass through the beats per side and repetition, the right side being the mirror image
of the authored (left) side, ``alternate`` interleaving the sides and ``left_then_right`` doing every left repetition
first (ARCHITECTURE section 9.1 step 7). Moves ease with the minimum-jerk profile (R10 section 7: ``10x^3 - 15x^4 +
6x^5``) along the same anatomically plausible path the visitors' coach uses (:mod:`posekiosk.app.render.pose_path`), holds
stand still. When a pass ends somewhere else than it starts, a short return move is inserted so the loop never jumps.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ...core.rot import qslerp
from ...core.types import Pose
from ...kinematics.poseops import mirror_pose
from ..render.pose_path import PosePath
from .document import DocState

_log = logging.getLogger(__name__)

RETURN_S = 1.0  #: duration of the inserted move back to the start of a pass
_PATHS: OrderedDict[bytes, PosePath | None] = OrderedDict()  #: recent moves (each built once, about 1 ms)
_PATHS_MAX = 64


def min_jerk(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


@dataclass(frozen=True, slots=True)
class Segment:
    kind: str  #: "move" | "hold" | "return"
    start: float  #: seconds from the beginning of the schedule
    seconds: float
    qa: np.ndarray  #: float32[24, 4] pose at the start
    qb: np.ndarray  #: pose at the end
    beat: int  #: the beat this segment arrives at (or holds)
    side: str  #: "none" | "left" | "right"
    rep: int  #: 0-based repetition

    @property
    def end(self) -> float:
        return self.start + self.seconds


@dataclass(frozen=True, slots=True)
class Sample:
    quat: np.ndarray
    segment: int
    beat: int
    side: str
    rep: int
    progress: float  #: 0..1 inside the segment
    kind: str


def build_schedule(state: DocState) -> list[Segment]:
    """The preview schedule of ``state`` (see the module docstring)."""
    beats = state.beats
    if not beats:
        return []
    poses = {k: np.asarray(kp.quat, dtype=np.float32) for k, kp in state.keys}
    mirrored = {k: np.asarray(mirror_pose(Pose(q.copy())).quat, dtype=np.float32) for k, q in poses.items()}
    reps = max(1, int(state.repetitions))
    if state.sides == "alternate":
        passes = [(side, r) for r in range(reps) for side in ("left", "right")]
    elif state.sides == "left_then_right":
        passes = [("left", r) for r in range(reps)] + [("right", r) for r in range(reps)]
    else:
        passes = [("none", r) for r in range(reps)]
    out: list[Segment] = []
    t = 0.0
    current: np.ndarray | None = None

    def add(kind: str, seconds: float, qa: np.ndarray, qb: np.ndarray, beat: int, side: str, rep: int) -> None:
        nonlocal t
        if seconds <= 0.0:
            return
        out.append(Segment(kind, t, float(seconds), qa, qb, beat, side, rep))
        t += float(seconds)

    for side, rep in passes:
        table = mirrored if side == "right" else poses
        first = table[beats[0].key]
        if current is not None and not np.allclose(current, first, atol=1e-6):
            add("return", RETURN_S, current, first, 0, side, rep)
        current = first
        add("hold", beats[0].hold_s, first, first, 0, side, rep)
        for i in range(1, len(beats)):
            q = table[beats[i].key]
            add("move", beats[i].move_s, current, q, i, side, rep)
            current = q
            add("hold", beats[i].hold_s, q, q, i, side, rep)
    if not out and current is not None:  # a single pose without any hold: show it still
        out.append(Segment("hold", 0.0, 1.0, current, current, 0, passes[0][0], 0))
    return out


def duration(schedule: list[Segment]) -> float:
    return schedule[-1].end if schedule else 0.0


def sample(schedule: list[Segment], t: float, loop: bool = True) -> Sample | None:
    """The pose at time ``t`` (seconds); with ``loop`` the schedule repeats."""
    if not schedule:
        return None
    total = duration(schedule)
    if loop and total > 0:
        t = float(t) % total
    t = min(max(float(t), 0.0), total)
    # Linear scan is fine: schedules are a few dozen segments long.
    idx = len(schedule) - 1
    for i, seg in enumerate(schedule):
        if t < seg.end:
            idx = i
            break
    seg = schedule[idx]
    x = (t - seg.start) / seg.seconds if seg.seconds > 0 else 1.0
    x = min(max(x, 0.0), 1.0)
    if seg.kind == "hold":
        q = seg.qb
    else:
        q = move_pose(seg.qa, seg.qb, min_jerk(x))
    return Sample(q, idx, seg.beat, seg.side, seg.rep, x, seg.kind)


def move_pose(qa: np.ndarray, qb: np.ndarray, k: float) -> np.ndarray:
    """The pose ``k`` (0..1) of the way from ``qa`` to ``qb`` along the coach's path (cached per move)."""
    key = np.asarray(qa, dtype=np.float32).tobytes() + np.asarray(qb, dtype=np.float32).tobytes()
    path = _PATHS.get(key, False)
    if path is False:
        try:
            path = PosePath(qa, qb)
        except Exception:  # noqa: BLE001 - the preview falls back to the per-joint slerp
            _log.debug("no anatomical path for a preview move", exc_info=True)
            path = None
        _PATHS[key] = path
        if len(_PATHS) > _PATHS_MAX:
            _PATHS.popitem(last=False)
    else:
        _PATHS.move_to_end(key)
    if path is None:
        return np.asarray(qslerp(qa, qb, np.float32(k)), dtype=np.float32)
    return path.at(k)


__all__ = ["RETURN_S", "min_jerk", "Segment", "Sample", "build_schedule", "duration", "sample", "move_pose"]
