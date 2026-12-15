"""Mannequin moves (posekiosk.app.render.pose_path): every move the kiosk shows stays anatomically plausible.

The coach demonstrates each exercise's first move, the quiz cards and the Pose Wall's "next" thumbnails move from
standing to a key pose, and the coach cheers from the last wall pose to the cheer pose. For every library exercise
and every key pose (mirrored ones included) none of those moves may cross the arms (a wrist or elbow further across
the body's midline, or the two arms closer together, than at either end) or leave the joint limits of
``posekiosk.kinematics.limits`` part way. The former per-joint slerp failed exactly there (arms crossing on the way to
"arms up"); that is checked too, so the criteria cannot silently become toothless.
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import pytest

from posekiosk.app.render.pose_path import PosePath, plain_slerp
from posekiosk.core.skeleton_def import LANDMARK_INDEX as L
from posekiosk.kinematics.anatomy import pose_from_spec
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.kinematics.limits import limit_violations

#: Unit stature: 0.02 is about 3.5 cm on a 1.70 m figure.
CROSS_TOL = 0.02
CONTACT = 0.03
CONTACT_TOL = 0.01
LIMIT_TOL_DEG = 0.5
SAMPLES = 41
_ARM_SEGMENTS = {"l": (("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist")),
                 "r": (("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"))}


@lru_cache(maxsize=1)
def moves() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """``(label, start, end)`` of every move the kiosk shows for the library."""
    from posekiosk.app.games.content import cheer_spec
    from posekiosk.app.session.library import library_dirs, load_library

    infos = load_library(library_dirs()).to_list()
    rest = pose_from_spec({}).quat
    cheer = pose_from_spec(cheer_spec(infos)).quat
    out = []
    for info in infos:
        poses = {k: pose_from_spec(s).quat for k, s in (info.get("poses") or {}).items()}
        for key, q in poses.items():
            out.append((f"{info['id']}: standing -> {key}", rest, q))
            out.append((f"{info['id']}: {key} -> cheer", q, cheer))
        for demo in [info.get("demo") or {}] + list((info.get("sideDemo") or {}).values()):
            if demo.get("from") in poses and demo.get("to") in poses:
                out.append((f"{info['id']}: demo {demo['from']} -> {demo['to']}", poses[demo["from"]],
                            poses[demo["to"]]))
    assert len(out) > 60
    return out


def limit_excess(q: np.ndarray) -> float:
    return float(sum(abs(v) for joint in limit_violations(q).values() for v in joint.values()))


def _lm(q: np.ndarray) -> np.ndarray:
    lm, _ = pose_landmarks(np.asarray(q, dtype=np.float32))
    return lm


def crossing(lm: np.ndarray) -> float:
    """How far a wrist or elbow is across the body's midline (body frame: +X is the person's left)."""
    return max(0.0, -float(lm[L["l_wrist"], 0]), -float(lm[L["l_elbow"], 0]),
               float(lm[L["r_wrist"], 0]), float(lm[L["r_elbow"], 0]))


def _segment_gap(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    t = np.linspace(0.0, 1.0, 9)[:, None]
    a = p1 + (q1 - p1) * t
    b = p2 + (q2 - p2) * t
    return float(np.min(np.linalg.norm(a[:, None] - b[None], axis=-1)))


def arm_gap(lm: np.ndarray) -> float:
    """Smallest distance between the left and the right arm (upper arms and forearms)."""
    return min(_segment_gap(lm[L[a]], lm[L[b]], lm[L[c]], lm[L[d]])
               for a, b in _ARM_SEGMENTS["l"] for c, d in _ARM_SEGMENTS["r"])


def problems(qa: np.ndarray, qb: np.ndarray, pose_at) -> list[str]:
    """What is wrong with the intermediate frames of a move (empty: nothing)."""
    la, lb = _lm(qa), _lm(qb)
    cross_ok = max(crossing(la), crossing(lb)) + CROSS_TOL
    gap_ok = min(arm_gap(la), arm_gap(lb), CONTACT) - CONTACT_TOL
    limit_ok = max(limit_excess(qa), limit_excess(qb)) + LIMIT_TOL_DEG
    found = []
    for k in np.linspace(0.0, 1.0, SAMPLES)[1:-1]:
        q = pose_at(float(k))
        lm = _lm(q)
        if crossing(lm) > cross_ok:
            found.append(f"k={k:.3f}: arm {crossing(lm):.3f} across the midline")
        if arm_gap(lm) < gap_ok:
            found.append(f"k={k:.3f}: arms {arm_gap(lm):.3f} apart")
        if limit_excess(q) > limit_ok:
            found.append(f"k={k:.3f}: joint limits exceeded by {limit_excess(q):.1f} deg {limit_violations(q)}")
    return found


def test_no_move_crosses_the_arms_or_leaves_the_joint_limits():
    bad = {}
    for label, qa, qb in moves():
        path = PosePath(qa, qb)
        found = problems(qa, qb, path.at)
        if found:
            bad[label] = found[:3]
    assert not bad, "\n".join(f"{k}: {v}" for k, v in bad.items())


def test_the_ends_are_the_poses_themselves():
    for _label, qa, qb in moves()[::5]:
        path = PosePath(qa, qb)
        for k, q in ((0.0, qa), (1.0, qb)):
            got = path.at(k)
            assert np.allclose(np.abs(np.sum(got * q, axis=-1)), 1.0, atol=1e-5)
        # continuity: no jump between neighbouring frames
        frames = [path.at(k) for k in np.linspace(0.0, 1.0, 61)]
        steps = [float(np.max(2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(f0 * f1, axis=-1)), 0.0, 1.0)))))
                 for f0, f1 in zip(frames, frames[1:])]
        assert max(steps) < 25.0


def test_the_old_slerp_fails_the_same_check():
    """The criteria do catch the reported problem: crossed arms on the way from standing to arms up."""
    label, qa, qb = next(m for m in moves() if m[0] == "overhead_reach: standing -> up")
    assert problems(qa, qb, lambda k: plain_slerp(qa, qb, k)), label
    assert not problems(qa, qb, PosePath(qa, qb).at)


def test_clasped_hands_stay_joined():
    label, qa, qb = next(m for m in moves() if m[0].startswith("clasp_push_forward: demo"))
    path = PosePath(qa, qb)
    assert path.joined_hands, label
    seps = [float(np.linalg.norm(_lm(path.at(k))[L["l_wrist"]] - _lm(path.at(k))[L["r_wrist"]]))
            for k in np.linspace(0.0, 1.0, 21)]
    assert max(seps) < 0.11 and min(seps) > 0.02


@pytest.mark.parametrize("repeat", [3])
def test_a_frame_is_cheap(repeat):
    """The coach animates at 60 Hz on the GUI thread: building a path and drawing a frame stay well under a few ms
    (the timing is sensitive to the CPU load of other work; the best of a few runs is used)."""
    _label, qa, qb = next(m for m in moves() if m[0] == "overhead_reach: standing -> up")
    best_build, best_frame = 1e9, 1e9
    for _ in range(repeat):
        t0 = time.perf_counter()
        path = PosePath(qa, qb)
        best_build = min(best_build, time.perf_counter() - t0)
        t0 = time.perf_counter()
        for k in np.linspace(0.0, 1.0, 20):
            path.at(float(k))
        best_frame = min(best_frame, (time.perf_counter() - t0) / 20)
    assert best_build < 0.010 and best_frame < 0.002, (best_build, best_frame)
