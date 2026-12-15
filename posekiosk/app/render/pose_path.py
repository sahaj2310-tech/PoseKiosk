"""Anatomically plausible moves between two poses of the mannequin (pure NumPy, no Qt).

The course coach, the quiz cards and the Pose Wall's cheer animate the mannequin from one pose to another
(``MannequinItem.playPath``). Per-joint slerp of the local quaternions turns every joint along its own shortest
rotation, which is not how a body moves: on the way from standing to "arms up" the arms swung across the chest, and
the shoulders of "hands behind the head" or the hips of a deep lunge left their range of motion part way.
:class:`PosePath` moves in the anatomical angles of :mod:`posekiosk.kinematics.anatomy` instead:

* every joint's angles go in a straight line between the descriptions of the two end poses that lie inside the
  range-of-motion box of :mod:`posekiosk.kinematics.limits`. Each joint's box is convex, so a move between two poses
  inside the limits never leaves them;
* shoulders and hips use whichever of their two readings (the normative order or the flexion-first order) keeps
  both ends inside the box. The two readings move a limb differently: the normative order is singular for a limb
  pointing straight forward (its abduction and rotation there are large and nearly cancel, and a straight line
  through those numbers swings the arm across the body), and its abduction tilts an overhead arm toward the midline,
  whereas flexion-first abduction opens a raised arm sideways. When both readings are possible for the shoulders,
  each combination is tried on a few frames of the actual move and the one that keeps the arms on their own side and
  apart wins (the shorter way breaks ties); hips take the shorter way;
* elbows straighten early and bend late (power-law timing of the elbow flexion), the way people move: a long arm
  keeps the hands away from the body and from each other - hands behind the head go up first, then drop behind it;
* hands that are joined at both ends (clasped) stay joined: each frame both wrists are put back about their common
  midpoint at the separation interpolated between the two ends, by two-bone IK
  (:func:`posekiosk.kinematics.ik.move_limb_end`). Those frames are computed once on a grid of the path and blended.

The ends are reproduced exactly (``at(0)`` is the start pose, ``at(1)`` the end pose, as rotations).
``tests/app/test_pose_path.py`` checks every move the kiosk shows (standing to every library key pose, every coach
demonstration, every key pose to the cheer) for crossed arms and joint-limit violations.
"""
from __future__ import annotations

import logging
import math

import numpy as np

from ...core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_JOINTS
from ...kinematics.anatomy import SLOT_NAMES, compose_pose, decompose_pose

_log = logging.getLogger(__name__)

#: Power of the elbow timing: straightening follows ``1 - (1 - k) ** p``, bending ``k ** p``.
ELBOW_POWER = 2.0
#: Wrists closer than this (fraction of stature) at both ends count as joined hands.
JOINED_HANDS = 0.11
#: Joined-hands paths: frames computed with IK on this many intervals of the path, blended in between.
IK_STEPS = 48

#: Frames of the move on which the shoulder readings are compared.
CHOICE_SAMPLES = 9

_BALL = np.array([slots == ("abduction", "flexion", "rotation") for slots in SLOT_NAMES], dtype=bool)
_SHOULDERS = (JOINT_INDEX["l_shoulder"], JOINT_INDEX["r_shoulder"])
_ELBOWS = tuple((JOINT_INDEX[name], SLOT_NAMES[JOINT_INDEX[name]].index("flexion")) for name in ("l_elbow", "r_elbow"))
_WRISTS = (LANDMARK_INDEX["l_wrist"], LANDMARK_INDEX["r_wrist"])
#: The arm points of :func:`_arm_points` (joints whose landmarks sit on them), in this order.
_ARM_JOINTS = tuple(JOINT_INDEX[n] for n in ("l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"))
#: Joints from the pelvis to the wrists (parents first).
_ARM_CHAIN = tuple(JOINT_INDEX[n] for n in ("spine", "chest", "l_clavicle", "l_shoulder", "l_elbow", "l_wrist",
                                             "r_clavicle", "r_shoulder", "r_elbow", "r_wrist"))
#: Sign that makes "across the midline" positive for elbows and wrists of :func:`_arm_points` (+X = the person's left).
_CROSS_SIGN = np.array([0.0, -1.0, -1.0, 0.0, 1.0, 1.0])

try:
    from ...kinematics.limits import limit_arrays

    _LO, _HI = limit_arrays()
except Exception:  # pragma: no cover - the limits are part of the product; this only guards an import problem
    _LO = np.full((NUM_JOINTS, 3), -180.0)
    _HI = np.full((NUM_JOINTS, 3), 180.0)
    _log.warning("posekiosk.kinematics.limits unavailable: mannequin moves are not kept inside the joint limits")


def _excess(angles: np.ndarray) -> np.ndarray:
    """Total degrees outside the limit box per joint (``[NUM_JOINTS]``)."""
    return np.abs(np.maximum(angles - _HI, 0.0) + np.minimum(angles - _LO, 0.0)).sum(axis=-1)


def _unit_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(NUM_JOINTS, 4)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    return q / np.maximum(n, 1e-12)


class PosePath:
    """A move from pose ``qa`` to pose ``qb`` (local joint quaternions ``[24, 4]``); see the module docstring."""

    def __init__(self, qa: np.ndarray, qb: np.ndarray) -> None:
        a = _unit_quat(qa)
        b = _unit_quat(qb)
        self.qa = a.astype(np.float32)
        self.qb = b.astype(np.float32)
        an, bn = decompose_pose(a, _LO, _HI), decompose_pose(b, _LO, _HI)
        af = decompose_pose(a, _LO, _HI, flexion_first=True)
        bf = decompose_pose(b, _LO, _HI, flexion_first=True)
        self._readings = (an, bn, af, bf)
        ex_n, ex_f = _excess(an) + _excess(bn), _excess(af) + _excess(bf)
        tr_n, tr_f = np.abs(bn - an).sum(axis=-1), np.abs(bf - af).sum(axis=-1)
        tie = np.abs(ex_f - ex_n) <= 1e-6
        use_f = _BALL & ((ex_f < ex_n - 1e-6) | (tie & (tr_f < tr_n - 1e-6)))
        self._set_readings(use_f)
        both = [j for j in _SHOULDERS if tie[j]]  # shoulders that may move in either reading
        if both:
            self._choose_shoulders(both, tr_n, tr_f)
        self._joined: tuple[np.ndarray, np.ndarray] | None = self._joined_hands(a, b)
        self._grid: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ public
    @property
    def joined_hands(self) -> bool:
        """The hands are joined at both ends and kept together by IK on the way."""
        return self._joined is not None

    def at(self, k: float) -> np.ndarray:
        """The pose ``k`` (0..1) of the way along the move, ``float32[24, 4]``."""
        k = min(max(float(k), 0.0), 1.0)
        if k <= 0.0:
            return self.qa.copy()
        if k >= 1.0:
            return self.qb.copy()
        if self._joined is None:
            return self._angles_pose(k)
        x = k * IK_STEPS
        i = min(int(math.floor(x)), IK_STEPS - 1)
        f = x - i
        q0, q1 = self._grid_pose(i), self._grid_pose(i + 1)
        return _nlerp(q0, q1, f)

    # ------------------------------------------------------------------ internals
    def _set_readings(self, use_f: np.ndarray) -> None:
        an, bn, af, bf = self._readings
        self.flexion_first = np.asarray(use_f, dtype=bool)
        self._a = np.where(self.flexion_first[:, None], af, an)
        self._b = np.where(self.flexion_first[:, None], bf, bn)

    def _choose_shoulders(self, joints: list[int], tr_n: np.ndarray, tr_f: np.ndarray) -> None:
        """Try every reading of the shoulders in ``joints`` on a few frames of the move; keep the one whose arms stay
        on their own side of the body and apart (no worse than at the two ends), the shorter way on a tie."""
        base = self.flexion_first.copy()
        ks = np.arange(1, CHOICE_SAMPLES + 1, dtype=np.float64) / (CHOICE_SAMPLES + 1)
        ends = _arm_points(np.stack((self.qa, self.qb)))
        cross_ok = float(np.max(_crossing(ends))) + 0.005
        gap_ok = min(float(np.min(_arm_gap(ends))), 0.03) - 0.005

        def score(use: np.ndarray) -> tuple[float, float]:
            self._set_readings(use)
            pts = _arm_points(self._angles_pose(ks))
            bad = (np.maximum(_crossing(pts) - cross_ok, 0.0).sum() + np.maximum(gap_ok - _arm_gap(pts), 0.0).sum())
            return round(float(bad), 4), float(sum(tr_f[j] if use[j] else tr_n[j] for j in joints))

        best = (score(base), base)
        if best[0][0] > 0.0:  # the shorter way crosses the arms somewhere: try the other readings
            for bits in range(1 << len(joints)):
                use = base.copy()
                for i, j in enumerate(joints):
                    use[j] = bool(bits >> i & 1)
                if np.array_equal(use, base):
                    continue
                key = score(use)
                if key < best[0]:
                    best = (key, use)
        self._set_readings(best[1])

    def _weights(self, k: float | np.ndarray) -> np.ndarray:
        """Progress of every angle at path position(s) ``k``: ``[..., NUM_JOINTS, 3]``."""
        k = np.asarray(k, dtype=np.float64)[..., None, None]
        w = np.broadcast_to(k, k.shape[:-2] + self._a.shape).copy()
        for j, s in _ELBOWS:
            if self._b[j, s] < self._a[j, s]:  # straightening: early
                w[..., j, s] = 1.0 - (1.0 - k[..., 0, 0]) ** ELBOW_POWER
            elif self._b[j, s] > self._a[j, s]:  # bending: late
                w[..., j, s] = k[..., 0, 0] ** ELBOW_POWER
        return w

    def _angles_pose(self, k: float | np.ndarray) -> np.ndarray:
        """The angle-interpolated pose(s) at ``k``: ``float32[..., NUM_JOINTS, 4]``."""
        angles = self._a + (self._b - self._a) * self._weights(k)
        q = compose_pose(angles)
        if np.any(self.flexion_first):
            q = np.where(self.flexion_first[:, None], compose_pose(angles, flexion_first=True), q)
        return np.asarray(q, dtype=np.float32)

    @staticmethod
    def _joined_hands(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Wrist separations (left minus right, unit stature) at both ends when the hands are joined at both."""
        pts = _arm_points(np.stack((a, b)))
        sep = pts[:, 2] - pts[:, 5]
        if float(np.max(np.linalg.norm(sep, axis=-1))) > JOINED_HANDS:
            return None
        return np.asarray(sep[0], dtype=np.float64), np.asarray(sep[1], dtype=np.float64)

    def _grid_pose(self, i: int) -> np.ndarray:
        if i <= 0:
            return self.qa
        if i >= IK_STEPS:
            return self.qb
        hit = self._grid.get(i)
        if hit is None:
            hit = self._joined_pose(i / IK_STEPS)
            self._grid[i] = hit
        return hit

    def _joined_pose(self, k: float) -> np.ndarray:
        """The angle-interpolated pose with both wrists put back at the interpolated separation about their midpoint."""
        base = self._angles_pose(k)
        assert self._joined is not None
        try:
            from ...core.types import Pose
            from ...kinematics.ik import body_frames, move_limb_end

            sep = (1.0 - k) * self._joined[0] + k * self._joined[1]
            pose = Pose(base.copy())
            frames = body_frames(pose)
            mid = 0.5 * (frames.landmarks[_WRISTS[0]] + frames.landmarks[_WRISTS[1]])
            pose = move_limb_end(pose, None, "l_arm", mid + 0.5 * sep)
            pose = move_limb_end(pose, None, "r_arm", mid - 0.5 * sep)
            out = np.asarray(pose.quat, dtype=np.float32)
            return out if np.all(np.isfinite(out)) else base
        except Exception:  # noqa: BLE001 - the plain angle path is still a reasonable move
            _log.debug("joined-hands IK failed; using the angle path", exc_info=True)
            return base


def _quat_matrices(q: np.ndarray) -> np.ndarray:
    """Rotation matrices of quaternions ``[..., 4]`` (w, x, y, z) -> ``[..., 3, 3]``."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((
        np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), axis=-1),
        np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), axis=-1),
        np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1),
    ), axis=-2)


def _arm_points(q: np.ndarray) -> np.ndarray:
    """Shoulders, elbows and wrists (left then right) of poses ``q [..., 24, 4]`` relative to the pelvis, unit
    stature, body frame: ``[..., 6, 3]``. A small forward kinematics of the arm chains only (the full one costs about
    twenty times as much and the moves are checked on every new path)."""
    from ...core.skeleton_def import JOINT_PARENT, JOINT_REST_OFFSET

    m = _quat_matrices(np.asarray(q, dtype=np.float64) / np.maximum(
        np.linalg.norm(q, axis=-1, keepdims=True), 1e-12))
    rot = {0: m[..., 0, :, :]}
    pos = {0: np.zeros(m.shape[:-3] + (3,), dtype=np.float64)}
    for j in _ARM_CHAIN:
        p = JOINT_PARENT[j]
        pos[j] = pos[p] + np.einsum("...ij,j->...i", rot[p], JOINT_REST_OFFSET[j].astype(np.float64))
        rot[j] = rot[p] @ m[..., j, :, :]
    return np.stack([pos[j] for j in _ARM_JOINTS], axis=-2)


def _crossing(pts: np.ndarray) -> np.ndarray:
    """How far any elbow or wrist of :func:`_arm_points` is across the body's midline (``[...]``)."""
    return np.maximum((pts[..., 0] * _CROSS_SIGN).max(axis=-1), 0.0)


def _arm_gap(pts: np.ndarray) -> np.ndarray:
    """Smallest distance between the left and the right arm (upper arms and forearms) of :func:`_arm_points`."""
    t = np.linspace(0.0, 1.0, 7)[:, None]
    sides = []
    for s in (0, 3):
        a, b, c = pts[..., s, None, :], pts[..., s + 1, None, :], pts[..., s + 2, None, :]
        sides.append(np.concatenate((a + (b - a) * t, b + (c - b) * t), axis=-2))  # [..., 14, 3]
    d = np.linalg.norm(sides[0][..., :, None, :] - sides[1][..., None, :, :], axis=-1)
    return d.min(axis=(-2, -1))


def _nlerp(q0: np.ndarray, q1: np.ndarray, f: float) -> np.ndarray:
    """Per-joint normalised blend of two nearby poses (sign-aligned)."""
    q1 = np.where(np.sum(q0 * q1, axis=-1, keepdims=True) < 0.0, -q1, q1)
    q = (1.0 - f) * q0 + f * q1
    return (q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)).astype(np.float32)


def plain_slerp(qa: np.ndarray, qb: np.ndarray, k: float) -> np.ndarray:
    """The former per-joint slerp (fallback when a path cannot be built)."""
    from ...core.rot import qslerp

    return np.asarray(qslerp(np.asarray(qa, np.float32), np.asarray(qb, np.float32), np.float32(k)), dtype=np.float32)


__all__ = ["PosePath", "plain_slerp", "ELBOW_POWER", "JOINED_HANDS", "IK_STEPS"]
