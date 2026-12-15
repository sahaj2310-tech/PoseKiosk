"""Interactive inverse kinematics for the Pose Studio mannequin (docs/ARCHITECTURE.md sections 5, 11; R10 sections 3-5, 11).

The editing operations of a mannequin pose editor driven by one pointer: drag a hand or foot (analytic two-bone IK with a
swivel that is carried along), turn an elbow or knee about the shoulder-wrist / hip-ankle line, point a bone, move or
tilt the pelvis while pinned hands and feet stay where they are, bend the trunk and neck toward a handle, put a hand on
a body landmark. Everything is closed form or a few fixed-point steps; there is no general-purpose optimiser.

Frames and units
----------------
Positions are metres in the body frame B (+X the person's left, +Y up, +Z forward), **in the grounded frame of the pose
passed in**, i.e. exactly where :func:`posekiosk.kinematics.fk.grounded_joints` puts that pose (pelvis above the origin, the
lowest sole landmark on the floor). Every operation returns a new :class:`~posekiosk.core.types.Pose` - rotations only.
Positions are re-derived by forward kinematics, which grounds the figure again, so whenever an edit changes which sole
point is lowest, or moves the pelvis relative to pinned limbs, the new pose's grounded frame is a translated copy of the
old one. Limb drags keep the pelvis fixed in the old frame; :meth:`Pins.offset` gives the translation between a pose's
grounded frame and the frame its pins were captured in. Rotations are ``(w, x, y, z)`` quaternions (float32 in poses,
float64 internally). Angles are radians.

Limbs
-----
``"l_arm"``: l_shoulder (root) - l_elbow (hinge) - l_wrist (end); ``"l_leg"``: l_hip - l_knee - l_ankle; right side alike.
The two-bone solution places the mid joint in the plane spanned by the root-to-target axis ``n`` and a *pole*
direction; the root rotation is then fully determined (its axial twist follows from the hinge plane, so the hinge is
never bent sideways or backwards) and the mid joint becomes ``R_x(-flexion)`` (elbow) or ``R_x(+flexion)`` (knee)
followed by its previous twist (forearm pronation is kept). Elbow and knee flexion are confined to the hinge range of
:mod:`posekiosk.kinematics.limits` by clamping the reach distance: unreachable targets give a straight limb pointing at the
target, targets that are too close give maximum flexion.

*Swivel* is the angle of the mid joint about ``n``. ``keep_swivel=True`` carries the current pole to the new axis by the
shortest-arc rotation between the old and new axis (parallel transport). That is continuous everywhere, adds no turn
of its own, and exactly undoes itself when a drag returns along the same path, so repeated small drags neither drift
nor flip. The *absolute* swivel used by :func:`get_swivel` / :func:`set_swivel` is measured from a reference pole carried
the same way from a reference limb direction in the girdle frame (chest for arms, pelvis for legs): arms - reference
direction straight out to the side (T-pose) with the elbow pointing backward, singular only for an arm pointing
straight through the chest; legs - reference straight down with the knee pointing forward, singular only for a thigh
pointing straight up. Positive swivel turns the elbow or knee away from the midline (outward) for a hanging arm and a
standing leg, on both sides (the definition is mirror symmetric).

Limits
------
After the closed-form solve the limb's joints are checked against :mod:`posekiosk.kinematics.limits` (shoulders and hips in
both of its readings). If the requested swivel is outside the limits, the nearest swivel that is inside is used instead
(the limb still reaches the target); if no swivel is, the joints are clamped angle by angle, the hinge is re-aimed at
the target, and the target is missed by the remaining amount. Trunk, neck and head rotations are kept inside their
boxes the same way (a joint that reaches a stop drops out of the bend); the pelvis rotation of :func:`rotate_pelvis` is
clamped to the pelvis box. A fast pure-Python test (:func:`certainly_within_limits`, a sufficient condition derived
from the anatomy charts) answers the common "inside" case; ``limits.py`` decides everything else.

Pins
----
:class:`Pins` holds limb ends (wrist or ankle position, and optionally the world orientation of the hand or foot) fixed
in space while the pelvis or trunk is edited. :func:`move_pelvis`, :func:`rotate_pelvis` and :func:`bend_spine` first move
the pelvis to the nearest position from which every pinned limb can still reach its pin (alternating projection onto
the reach shells, R10 A6), then re-solve each pinned limb with its swivel carried along. When ``pins`` is ``None`` the
feet that currently support the figure are pinned (with their orientation), which is what a pelvis or trunk drag means.
A held foot fixes the knee's swivel in closed form - the ankle has no axial rotation, so the knee bends in the plane
that holds the foot's forward direction (knees over the toes) - and a held hand is kept by forearm pronation plus wrist
flexion / deviation. Where the ankle or wrist would need more than its range, it is clamped and that hand or foot turns
a little (its position still holds). The pins are expressed in the grounded frame of the pose being edited; for
incremental edits re-express them with :meth:`Pins.rebased`. Edits computed from the drag-start pose are exactly
reversible; incremental edits are too, except where a pin reached the end of its reach and the pelvis was moved.

Cost (measured on the target PC while other work was running): limb drags, swivel and hand placement 0.2-0.5 ms,
pelvis moves with two to four pins 0.5-0.9 ms, trunk bends about 1 ms; a limit violation that needs the swivel search
or the clamp fallback stays near 1 ms. The module builds its own float64 forward kinematics (:func:`body_frames`)
because :mod:`posekiosk.kinematics.fk`, batched and float32, is slower for a single pose.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..core.skeleton_def import (
    DERIVED_PAIRS,
    END_JOINTS,
    FOOT_LANDMARKS,
    JOINT_INDEX,
    JOINT_NAMES,
    JOINT_PARENT,
    JOINT_REST_OFFSET,
    LANDMARK_INDEX,
    LANDMARK_JOINT,
    LANDMARK_OFFSET,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
)
from ..core.types import BodyScale, Pose
from . import limits as _limits
from .anatomy import SLOT_NAMES, to_quat
from .fk import SUPPORT_BAND
from .poseops import BONE_AXIS, BONE_CHILD, pose_from_directions

_log = logging.getLogger(__name__)

#: The four two-bone limbs handled by the limb operations.
LIMBS: tuple[str, ...] = ("l_arm", "r_arm", "l_leg", "r_leg")
#: Handles accepted by :func:`bend_spine`: the bone whose far end follows the target.
SPINE_EFFECTORS: tuple[str, ...] = ("chest", "neck", "head")

_EPS = 1e-12
_IDENTITY3 = np.eye(3, dtype=np.float64)
_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
#: A configuration counts as inside the limits when ``limits.soft_limit_cost`` is below this: at most 0.0003 degree
#: beyond a stop, well inside ``limits.NOISE_DEG`` (0.001 degree), the level at which ``limit_violations`` reports.
_FEASIBLE_COST = math.radians(3e-4) ** 2
#: Candidates of the swivel search must clear every stop by this margin (degrees), so that float32 rounding of the
#: returned pose can never push a joint that sits on a limit boundary across it.
_SEARCH_MARGIN_DEG = 0.02
_PELVIS = JOINT_INDEX["pelvis"]
_PELVIS_LANDMARK = LANDMARK_INDEX["pelvis"]
_PARENT = np.array(JOINT_PARENT, dtype=np.intp)
_REST_OFFSET64 = JOINT_REST_OFFSET.astype(np.float64)
_LANDMARK_OFFSET64 = LANDMARK_OFFSET.astype(np.float64)
_SOLE = {
    side: np.array([LANDMARK_INDEX[n] for n in names if not n.endswith("ankle")], dtype=np.intp)
    for side, names in FOOT_LANDMARKS.items()
}


def _build_levels() -> list[np.ndarray]:
    depth = [0] * NUM_JOINTS
    for j, p in enumerate(JOINT_PARENT):
        depth[j] = 0 if p < 0 else depth[p] + 1
    return [np.array([j for j in range(NUM_JOINTS) if depth[j] == d], dtype=np.intp) for d in range(1, max(depth) + 1)]


_LEVELS = _build_levels()


# ---------------------------------------------------------------------------------------------- small float64 helpers
def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two 3-vectors (``np.cross`` costs ~10x more for single vectors)."""
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))


def _unit(v: np.ndarray) -> tuple[np.ndarray, float]:
    n = math.sqrt(float(v @ v))
    return (v / n if n > _EPS else v * 0.0), n


def _any_perp(n: np.ndarray) -> np.ndarray:
    """A deterministic unit vector perpendicular to unit ``n``."""
    helper = _X if abs(float(n[0])) < 0.9 else _Y
    p = _cross(n, helper)
    return p / math.sqrt(float(p @ p))


def _perp_unit(v: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit component of ``v`` perpendicular to unit ``n`` and its length before normalisation."""
    return _unit(v - float(v @ n) * n)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` (``b`` applied first), float64, broadcasting."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _qconj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _qaxis(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """Quaternion(s) for rotations of ``angle`` about the unit ``axis`` (angles broadcast to a leading batch)."""
    half = 0.5 * np.asarray(angle, dtype=np.float64)
    return np.concatenate((np.cos(half)[..., None], np.sin(half)[..., None] * axis), axis=-1)


def _qmat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[..., 3, 3]`` of quaternions ``[..., 4]`` (normalised here), float64."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), _EPS)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[..., 0, 1] = 2.0 * (x * y - w * z)
    m[..., 0, 2] = 2.0 * (x * z + w * y)
    m[..., 1, 0] = 2.0 * (x * y + w * z)
    m[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[..., 1, 2] = 2.0 * (y * z - w * x)
    m[..., 2, 0] = 2.0 * (x * z - w * y)
    m[..., 2, 1] = 2.0 * (y * z + w * x)
    m[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


def _mquat(m: np.ndarray) -> np.ndarray:
    """Unit quaternion (float64) of one rotation matrix (Shepperd's method)."""
    m00, m11, m22 = float(m[0, 0]), float(m[1, 1]), float(m[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    out = np.array(q, dtype=np.float64)
    return out / math.sqrt(float(out @ out))


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix for ``angle`` radians about the unit ``axis``."""
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    t = 1.0 - c
    return np.array(
        [
            [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
            [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
            [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
        ]
    )


def _rotvec_matrix(v: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (axis * angle)."""
    axis, angle = _unit(v)
    return _IDENTITY3.copy() if angle < 1e-15 else _rodrigues(axis, angle)


def _arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation matrix taking unit ``a`` to unit ``b`` (deterministic axis when they are opposite)."""
    axis = _cross(a, b)
    s = math.sqrt(float(axis @ axis))
    c = float(a @ b)
    if s < 1e-12:
        if c > 0.0:
            return _IDENTITY3.copy()
        return _rodrigues(_any_perp(a), math.pi)
    return _rodrigues(axis / s, math.atan2(s, c))


def _aligned(q_new: np.ndarray, q_old: np.ndarray) -> np.ndarray:
    """``q_new`` with the sign that puts it in the same hemisphere as ``q_old`` (keeps edits continuous)."""
    return -q_new if float(q_new @ np.asarray(q_old, dtype=np.float64)) < 0.0 else q_new


def _twist_about(q: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Twist part (rotation about ``axis``) of the swing-twist split ``q = swing * twist``, float64."""
    q = np.asarray(q, dtype=np.float64)
    proj = float(q[1:] @ axis) * axis
    t = np.array([q[0], proj[0], proj[1], proj[2]])
    n = math.sqrt(float(t @ t))
    return np.array([1.0, 0.0, 0.0, 0.0]) if n < 1e-9 else t / n


# --------------------------------------------------------------------------------------------- fast limit pre-check
# ``limits.py`` is the authority on joint limits, but one evaluation costs ~0.15 ms (it decomposes all 24 joints, in
# two readings for shoulders and hips). The interactive operations only need "is this joint inside?" for a handful of
# joints, almost always with the answer yes. ``_quick_inside`` answers that in pure Python as a *sufficient* test: it
# accepts a rotation only when one of its angle descriptions in the anatomy chart (both branches, 360-degree images;
# for shoulders and hips also the flexion-first reading) lies inside the limit box, which is exactly a case that
# ``limits.py`` also accepts. Near a singular configuration, or when no description fits, it says "unknown" (False) and
# the caller asks ``limits.py``. The charts are read from the public anatomy API (axis and sign of each anatomical
# angle from ``to_quat`` of a 1-degree rotation) so they cannot drift from it.
_QUICK_TOL_DEG = 5e-4  # below limits.NOISE_DEG, so nothing accepted here is ever reported as a violation
_QUICK_MIN_COS = 1e-3  # stay away from singular configurations, where the angle formulas are ill-conditioned


def _build_charts() -> dict[int, list[tuple[tuple[int, int, int], tuple[float, float, float], float, tuple[float, ...],
                                            tuple[float, ...]]]]:
    lo, hi = _limits.limit_arrays()
    charts: dict[int, list] = {}
    for j, name in enumerate(JOINT_NAMES):
        if name in END_JOINTS:
            continue
        slots = SLOT_NAMES[j]
        axes: list[int] = []
        signs: list[float] = []
        for slot in slots:
            if slot.startswith("residual_"):
                axes.append("xyz".index(slot[-1]))
                signs.append(1.0)
                continue
            v = to_quat(name, **{slot: 1.0}).astype(np.float64)[1:]
            a = int(np.argmax(np.abs(v)))
            axes.append(a)
            signs.append(1.0 if v[a] > 0.0 else -1.0)
        orders = [(0, 1, 2)]
        if tuple(slots) == ("abduction", "flexion", "rotation"):
            orders.append((1, 0, 2))  # the flexion-first reading of limits.py
        entries = []
        for order in orders:
            ax = tuple(axes[o] for o in order)
            parity = 1.0 if (ax[1] - ax[0]) % 3 == 1 else -1.0
            entries.append((ax, tuple(signs[o] for o in order), parity, tuple(float(lo[j, o]) for o in order),
                            tuple(float(hi[j, o]) for o in order)))
        charts[j] = entries
    return charts


_CHARTS = _build_charts()


def _quick_inside(q: np.ndarray, j: int) -> bool:
    """True only if local rotation ``q`` of joint ``j`` is certainly inside the default limits (see above)."""
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return False
    s2 = 2.0 / n
    m = (
        (1.0 - s2 * (y * y + z * z), s2 * (x * y - w * z), s2 * (x * z + w * y)),
        (s2 * (x * y + w * z), 1.0 - s2 * (x * x + z * z), s2 * (y * z - w * x)),
        (s2 * (x * z - w * y), s2 * (y * z + w * x), 1.0 - s2 * (x * x + y * y)),
    )
    for (i, jj, k), signs, parity, lo, hi in _CHARTS[j]:
        cos_mid = math.hypot(m[i][i], m[i][jj])
        if cos_mid < _QUICK_MIN_COS:
            continue
        e1 = math.atan2(parity * m[i][k], cos_mid)
        e0 = math.atan2(-parity * m[jj][k], m[k][k])
        e2 = math.atan2(-parity * m[i][jj], m[i][i])
        for triple in ((e0, e1, e2), (e0 + math.pi, math.pi - e1, e2 + math.pi)):
            for a, sg, low, high in zip(triple, signs, lo, hi, strict=True):
                d = math.degrees(a) * sg
                c = 0.5 * (low + high)
                d = c + ((d - c + 180.0) % 360.0) - 180.0
                if d < low - _QUICK_TOL_DEG or d > high + _QUICK_TOL_DEG:
                    break
            else:
                return True
    return False


def _quick_inside_batch(qs: np.ndarray, j: int, margin_deg: float = 0.0) -> np.ndarray:
    """Vectorised :func:`_quick_inside` for ``K`` rotations of joint ``j``: ``bool[K]``.

    With ``margin_deg`` every anatomical angle must also clear its stops by that margin (as
    ``limits.soft_limit_cost(margin_deg=...)``: the margin never reaches past the rest angle, and locked residual
    degrees of freedom keep the noise tolerance).
    """
    q = np.asarray(qs, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    m = _qmat(q)  # [K, 3, 3]
    ok = np.zeros(q.shape[0], dtype=bool)
    for (i, jj, k), signs, parity, lo, hi in _CHARTS[j]:
        cos_mid = np.hypot(m[:, i, i], m[:, i, jj])
        regular = cos_mid >= _QUICK_MIN_COS
        e1 = np.arctan2(parity * m[:, i, k], cos_mid)
        e0 = np.arctan2(-parity * m[:, jj, k], m[:, k, k])
        e2 = np.arctan2(-parity * m[:, i, jj], m[:, i, i])
        bounds = []
        for low, high in zip(lo, hi, strict=True):
            if high - low < 1e-9:  # locked residual degree of freedom
                bounds.append((low - _QUICK_TOL_DEG, high + _QUICK_TOL_DEG))
            else:
                anchor = min(max(0.0, low), high)
                bounds.append((min(low + margin_deg, anchor) - _QUICK_TOL_DEG,
                               max(high - margin_deg, anchor) + _QUICK_TOL_DEG))
        for triple in ((e0, e1, e2), (e0 + math.pi, math.pi - e1, e2 + math.pi)):
            inside = regular.copy()
            for a, sg, (low, high) in zip(triple, signs, bounds, strict=True):
                d = np.degrees(a) * sg
                c = 0.5 * (low + high)
                d = c + np.mod(d - c + 180.0, 360.0) - 180.0
                inside &= (d >= low) & (d <= high)
            ok |= inside
    return ok


def certainly_within_limits(q: np.ndarray, joint: int | str) -> bool:
    """Fast sufficient test that local rotation ``q`` of ``joint`` is inside the default limits of ``limits.py``.

    ``True`` guarantees that ``limits.limit_violations`` reports nothing for this joint; ``False`` means "not
    proven" (outside, on a singular configuration, or within a hair of a stop) - ask :mod:`posekiosk.kinematics.limits`.
    About 20 microseconds, pure Python. End joints (no rotation of their own) are always inside.
    """
    j = JOINT_INDEX[joint] if isinstance(joint, str) else int(joint)
    if j not in _CHARTS:
        return True
    return _quick_inside(np.asarray(q, dtype=np.float64), j)


def _inside(joint_quats: Mapping[int, np.ndarray]) -> bool:
    """Exact test (fast path first, ``limits.py`` otherwise) that every given joint rotation is inside its limits."""
    if all(_quick_inside(q, j) for j, q in joint_quats.items()):
        return True
    return bool(_limit_cost({j: np.asarray(q, dtype=np.float64)[None] for j, q in joint_quats.items()})[0]
                <= _FEASIBLE_COST)


# ------------------------------------------------------------------------------------------------ forward kinematics
@dataclass(slots=True)
class BodyFrames:
    """Joint frames and landmarks of one pose (float64, metres, body frame)."""

    pos: np.ndarray  #: float64[NUM_JOINTS, 3] joint positions
    rot: np.ndarray  #: float64[NUM_JOINTS, 3, 3] joint world rotation matrices (columns = joint axes in B)
    landmarks: np.ndarray  #: float64[NUM_LANDMARKS, 3]
    support: tuple[bool, bool]  #: (left foot, right foot) within ``fk.SUPPORT_BAND`` of the lowest sole point
    stature: float  #: stature in metres the frames were built for (1.0 when no scale was given)


def _scale_arrays(scale: BodyScale | None) -> tuple[np.ndarray, np.ndarray, float]:
    if scale is None:
        return _REST_OFFSET64.copy(), _LANDMARK_OFFSET64.copy(), 1.0
    js = np.asarray(scale.joint_scale, dtype=np.float64)
    ls = np.asarray(scale.landmark_scale, dtype=np.float64)
    loff = _LANDMARK_OFFSET64 * ls[:, None]
    if scale.landmark_offset is not None:
        personal = np.asarray(scale.landmark_offset, dtype=np.float64)
        loff = np.where(np.isfinite(personal), personal, loff)
    return _REST_OFFSET64 * js[:, None], loff, float(scale.stature_m)


def body_frames(
    pose: Pose | np.ndarray, scale: BodyScale | None = None, pelvis_at: np.ndarray | None = None
) -> BodyFrames:
    """Forward kinematics of one pose in float64, matching :func:`posekiosk.kinematics.fk.grounded_joints`.

    With ``pelvis_at`` the figure is placed with its pelvis joint at that point instead of being grounded (used to
    express an edited pose in the frame of the pose it came from).
    """
    quat = np.asarray(pose.quat if isinstance(pose, Pose) else pose, dtype=np.float64)
    if quat.shape != (NUM_JOINTS, 4):
        raise ValueError(f"expected one pose of shape [{NUM_JOINTS}, 4], got {quat.shape}")
    offsets, loff, stature = _scale_arrays(scale)
    local = _qmat(quat)
    rot = np.empty((NUM_JOINTS, 3, 3), dtype=np.float64)
    pos = np.empty((NUM_JOINTS, 3), dtype=np.float64)
    rot[0] = local[0]
    pos[0] = offsets[0]
    for idx in _LEVELS:
        par = _PARENT[idx]
        rp = rot[par]
        rot[idx] = rp @ local[idx]
        pos[idx] = pos[par] + np.einsum("nij,nj->ni", rp, offsets[idx])
    host = LANDMARK_JOINT
    base = pos[host] + np.einsum("lij,lj->li", rot[host], loff)
    derived = 0.5 * (base[DERIVED_PAIRS[:, 0]] + base[DERIVED_PAIRS[:, 1]])
    lm = np.concatenate((base, derived), axis=0)
    low_l = float(lm[_SOLE["l"], 1].min())
    low_r = float(lm[_SOLE["r"], 1].min())
    low = min(low_l, low_r)
    band = SUPPORT_BAND * stature
    support = (low_l - low <= band, low_r - low <= band)
    if pelvis_at is None:  # exactly fk.ground: the pelvis *landmark* above the origin, lowest sole point on the floor
        shift = np.array([-lm[_PELVIS_LANDMARK, 0], -low, -lm[_PELVIS_LANDMARK, 2]])
    else:
        shift = np.asarray(pelvis_at, dtype=np.float64) - pos[0]
    return BodyFrames(pos + shift, rot, lm + shift, support, stature)


def _translated(fr: BodyFrames, delta: np.ndarray) -> BodyFrames:
    return BodyFrames(fr.pos + delta, fr.rot, fr.landmarks + delta, fr.support, fr.stature)


# ---------------------------------------------------------------------------------------------------- two-bone solver
def solve_two_bone(
    root: np.ndarray,
    len_upper: float | np.ndarray,
    len_lower: float | np.ndarray,
    target: np.ndarray,
    pole: np.ndarray,
    *,
    min_bend: float = 0.0,
    max_bend: float | None = None,
) -> np.ndarray:
    """Mid joint (elbow / knee) of a two-bone chain whose end must reach ``target``; analytic, broadcasts.

    Args:
        root: ``[..., 3]`` position of the root joint (shoulder / hip).
        len_upper, len_lower: bone lengths (positive).
        target: ``[..., 3]`` desired end position.
        pole: ``[..., 3]`` direction (relative to the root, not a point) toward which the mid joint should stick out;
            only its component perpendicular to the root-target axis matters. If it is parallel to that axis a
            deterministic perpendicular is used.
        min_bend, max_bend: hinge range in radians (angle between the two bones, 0 = straight). Targets farther than
            the ``min_bend`` reach are reached as far as possible (a straight limb pointing at the target by default);
            targets closer than the ``max_bend`` reach give maximum flexion. ``max_bend=None`` allows a full fold.

    Returns:
        float32 ``[..., 3]`` mid-joint positions. The end joint lands on the segment from ``root`` toward ``target`` at
        the clamped distance; bone lengths are preserved exactly.
    """
    root = np.asarray(root, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pole = np.asarray(pole, dtype=np.float64)
    l1 = np.asarray(len_upper, dtype=np.float64)
    l2 = np.asarray(len_lower, dtype=np.float64)
    if np.any(l1 <= 0.0) or np.any(l2 <= 0.0):
        raise ValueError("bone lengths must be positive")
    hi = math.pi if max_bend is None else float(max_bend)
    v = target - root
    d = np.linalg.norm(v, axis=-1, keepdims=True)
    fallback_n = np.broadcast_to(np.array([0.0, -1.0, 0.0]), v.shape)
    n = np.where(d > _EPS, v / np.maximum(d, _EPS), fallback_n)
    d_lo = np.sqrt(np.maximum(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(hi), 0.0))
    d_hi = np.sqrt(np.maximum(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(min_bend), 0.0))
    dc = np.clip(d[..., 0], d_lo, d_hi)
    dc = np.maximum(dc, 1e-9)
    ca = np.clip((l1 * l1 + dc * dc - l2 * l2) / (2.0 * l1 * dc), -1.0, 1.0)
    sa = np.sqrt(np.maximum(1.0 - ca * ca, 0.0))
    w = pole - np.sum(pole * n, axis=-1, keepdims=True) * n
    wn = np.linalg.norm(w, axis=-1, keepdims=True)
    helper = np.where(np.abs(n[..., :1]) < 0.9, _X, _Y)
    alt = np.cross(n, helper)
    alt = alt / np.linalg.norm(alt, axis=-1, keepdims=True)
    w = np.where(wn > 1e-9, w / np.maximum(wn, 1e-12), alt)
    mid = root + l1[..., None] * (ca[..., None] * n + sa[..., None] * w)
    return mid.astype(np.float32)


@dataclass(slots=True)
class _Aim:
    """One closed-form limb solution (float64, body frame)."""

    n: np.ndarray  #: unit root -> effector axis
    w: np.ndarray  #: unit pole: direction the mid joint sticks out from the axis
    mid: np.ndarray  #: mid joint position
    effector: np.ndarray  #: where the effector actually lands (on the axis, at the reachable distance)
    theta: float  #: hinge rotation about the mid joint's local X (flexion = hinge_sign * theta >= 0)
    root_world: np.ndarray  #: 3x3 world rotation of the root joint


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _aim(
    root: np.ndarray,
    l1: float,
    eff: np.ndarray,
    target: np.ndarray,
    pole: np.ndarray,
    bend_max: float,
    hinge_sign: float,
    n_hint: np.ndarray,
    theta_hint: float = 0.0,
) -> _Aim:
    """Analytic two-bone solve for an effector rigidly attached to the lower bone.

    The upper bone runs from the root to the mid joint at ``(0, -l1, 0)`` in the root frame; ``eff`` is the effector
    in the mid joint's frame *after* its twist (``(0, -l2, 0)`` for the end joint itself, plus the palm offset for a
    hand), so the effector is ``(0, -l1, 0) + R_x(theta) @ eff`` in the root frame. The distance root-effector fixes the
    hinge angle ``theta`` by the law of cosines (within the hinge range: farther targets are reached at full
    extension, nearer ones at full flexion); the root rotation then turns that configuration so the effector lies on
    the root-target axis and the mid joint sticks out toward ``pole``.
    """
    n, d = _unit(target - root)
    if d <= 1e-9:
        n = n_hint
    ex_, ey_, ez_ = float(eff[0]), float(eff[1]), float(eff[2])
    rho = math.hypot(ey_, ez_)
    e2 = ex_ * ex_ + ey_ * ey_ + ez_ * ez_
    lo, hi = (0.0, bend_max) if hinge_sign > 0.0 else (-bend_max, 0.0)

    def reach(t: float) -> float:
        return math.sqrt(max(l1 * l1 + e2 - 2.0 * l1 * (ey_ * math.cos(t) - ez_ * math.sin(t)), 0.0))

    if rho < 1e-12:
        theta = min(max(theta_hint, lo), hi)
    else:
        phi0 = math.atan2(ez_, ey_)
        c = max(-1.0, min(1.0, (l1 * l1 + e2 - d * d) / (2.0 * l1 * rho)))
        psi = math.acos(c)
        best = None
        for cand in (_wrap(psi - phi0), _wrap(-psi - phi0)):
            t = min(max(cand, lo), hi)
            key = (round(abs(reach(t) - d), 12), abs(t - theta_hint))
            if best is None or key < best[0]:
                best = (key, t)
        assert best is not None
        theta = best[1]
    ct, st = math.cos(theta), math.sin(theta)
    m_loc = np.array([0.0, -l1, 0.0])
    p_loc = m_loc + np.array([ex_, ey_ * ct - ez_ * st, ey_ * st + ez_ * ct])
    a1, plen = _unit(p_loc)
    a2, an = _perp_unit(m_loc, a1)
    if an < 1e-9:  # straight limb: the mid joint sits on the axis; the hinge plane decides where it would go
        a2, _ = _perp_unit(np.array([0.0, 0.0, hinge_sign]), a1)
    w, wn = _perp_unit(pole, n)
    if wn < 1e-9:
        w = _any_perp(n)
    local = np.stack((a1, a2, _cross(a1, a2)), axis=1)
    world = np.stack((n, w, _cross(n, w)), axis=1)
    root_world = world @ local.T
    return _Aim(n, w, root + root_world @ m_loc, root + plen * n, theta, root_world)


# ------------------------------------------------------------------------------------------------------------- limbs
@dataclass(frozen=True, slots=True)
class _LimbDef:
    name: str
    girdle: int  #: frame of the swivel reference (chest for arms, pelvis for legs)
    root: int
    mid: int
    end: int
    hinge_sign: float  #: mid joint local rotation = R_x(hinge_sign * flexion): elbow -1, knee +1
    swivel_sign: float  #: +1: positive swivel is a right-handed turn about the root->end axis
    ref_axis: np.ndarray  #: girdle-frame root->end direction at which the swivel-0 pole is ``ref_pole``
    ref_pole: np.ndarray
    bend_max: float  #: maximum hinge flexion from the limits table (rad)
    end_landmark: int  #: landmark of the end effector point used by place_hand_on ("l_hand" / "l_heel")


def _make_limb(limb: str) -> _LimbDef:
    side = limb[0]
    arm = limb.endswith("arm")
    sx = 1.0 if side == "l" else -1.0
    root, mid, end = (("shoulder", "elbow", "wrist") if arm else ("hip", "knee", "ankle"))
    mid_name = f"{side}_{mid}"
    flex_hi = float(_limits.JOINT_LIMITS[mid_name]["flexion"][1])
    return _LimbDef(
        name=limb,
        girdle=JOINT_INDEX["chest" if arm else "pelvis"],
        root=JOINT_INDEX[f"{side}_{root}"],
        mid=JOINT_INDEX[mid_name],
        end=JOINT_INDEX[f"{side}_{end}"],
        hinge_sign=-1.0 if arm else 1.0,
        swivel_sign=sx if arm else -sx,
        ref_axis=np.array([sx, 0.0, 0.0]) if arm else np.array([0.0, -1.0, 0.0]),
        ref_pole=np.array([0.0, 0.0, -1.0]) if arm else np.array([0.0, 0.0, 1.0]),
        bend_max=math.radians(flex_hi),
        end_landmark=LANDMARK_INDEX[f"{side}_hand" if arm else f"{side}_heel"],
    )


_LIMB: dict[str, _LimbDef] = {name: _make_limb(name) for name in LIMBS}


def _limb(limb: str) -> _LimbDef:
    try:
        return _LIMB[limb]
    except KeyError:
        raise ValueError(f"unknown limb {limb!r}; expected one of {LIMBS}") from None


def limb_lengths(scale: BodyScale | None, limb: str) -> tuple[float, float]:
    """``(upper, lower)`` bone lengths of ``limb`` in metres (unit stature when ``scale`` is None)."""
    ld = _limb(limb)
    js = np.ones(NUM_JOINTS) if scale is None else np.asarray(scale.joint_scale, dtype=np.float64)
    l1 = float(np.linalg.norm(_REST_OFFSET64[ld.mid]) * js[ld.mid])
    l2 = float(np.linalg.norm(_REST_OFFSET64[ld.end]) * js[ld.end])
    return l1, l2


def _end_offset(scale: BodyScale | None, ld: _LimbDef) -> np.ndarray:
    """Rest offset of the end joint in the mid joint's frame (metres)."""
    js = 1.0 if scale is None else float(scale.joint_scale[ld.end])
    return _REST_OFFSET64[ld.end] * js


# The closed-form limb solver assumes every limb bone runs along -Y of its parent's rest frame (true for the canonical
# table: arms and legs hang straight down at rest).
for _ld in _LIMB.values():
    for _j in (_ld.mid, _ld.end):
        assert abs(_REST_OFFSET64[_j, 0]) < 1e-9 and abs(_REST_OFFSET64[_j, 2]) < 1e-9 and _REST_OFFSET64[_j, 1] < 0.0


def _limb_axis(fr: BodyFrames, ld: _LimbDef) -> np.ndarray:
    n, d = _unit(fr.pos[ld.end] - fr.pos[ld.root])
    return n if d > 1e-9 else -fr.rot[ld.root][:, 1]


def _current_pole(fr: BodyFrames, ld: _LimbDef, effector: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(n, w)``: current root->end (or root->``effector``) axis and the unit direction the mid joint sticks out."""
    s, m = fr.pos[ld.root], fr.pos[ld.mid]
    n = _limb_axis(fr, ld)
    if effector is not None:
        n_eff, de = _unit(effector - s)
        if de > 1e-9:
            n = n_eff
    u, _ = _unit(m - s)
    w_pos = u - float(u @ n) * n
    b = -ld.hinge_sign * fr.rot[ld.root][:, 2]  # bend direction the hinge would take (valid also when straight)
    w_frame, wf = _perp_unit(-b, n)
    if wf < 1e-9:
        w_frame = _any_perp(n)
    w, wn = _unit(w_pos + 1e-2 * w_frame)
    if wn < 1e-12:
        w = w_frame
    return n, w


def _reference_pole(fr: BodyFrames, ld: _LimbDef, n: np.ndarray) -> np.ndarray:
    """Swivel-0 pole for axis ``n`` (body frame): the reference pole carried from the reference axis."""
    g = fr.rot[ld.girdle]
    n_g = g.T @ n
    w_g = _arc(ld.ref_axis, n_g) @ ld.ref_pole
    w_g, wn = _perp_unit(w_g, n_g)
    if wn < 1e-9:
        w_g = _any_perp(n_g)
    return g @ w_g


def _signed_angle(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> float:
    return math.atan2(float(_cross(a, b) @ axis), float(a @ b))


def _limit_cost(joint_quats: Mapping[int, np.ndarray], margin_deg: float = 0.0) -> np.ndarray:
    """``limits.soft_limit_cost`` of candidate rotations of a few joints, all other joints at rest: ``float64[K]``."""
    k = next(iter(joint_quats.values())).shape[0]
    batch = np.zeros((k, NUM_JOINTS, 4), dtype=np.float32)
    batch[..., 0] = 1.0
    for j, q in joint_quats.items():
        batch[:, j] = q
    return np.atleast_1d(np.asarray(_limits.soft_limit_cost(batch, margin_deg=margin_deg), dtype=np.float64))


@dataclass(slots=True)
class _LimbResult:
    root_q: np.ndarray  #: float64[4] local rotation of the root joint
    mid_q: np.ndarray  #: float64[4] local rotation of the mid joint
    end_q: np.ndarray | None  #: float64[4] local rotation of the end joint (only when its orientation is held)
    effector: np.ndarray  #: float64[3] where the effector (end joint, or palm) actually is
    mid_world: np.ndarray  #: 3x3 world rotation of the mid joint
    pole: np.ndarray  #: unit direction in which the mid joint actually sticks out from the root-effector axis
    clamped: bool


def _mid_local(ld: _LimbDef, bend: float, old_mid_q: np.ndarray) -> np.ndarray:
    return _qmul(_qaxis(_X, ld.hinge_sign * bend), _twist_about(old_mid_q, _Y))


def _rotate_q(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _qmat(q) @ v


def _solve_limb(
    quat: np.ndarray,
    fr: BodyFrames,
    ld: _LimbDef,
    l1: float,
    target: np.ndarray,
    pole: np.ndarray,
    eff_mid: np.ndarray,
    keep_end_world: np.ndarray | None = None,
) -> _LimbResult:
    """Closed-form solve of one limb with limit handling. ``quat`` (float64) is read, not written.

    ``eff_mid`` is the effector in the mid joint's own frame: the end joint's rest offset for wrist / ankle targets,
    plus the palm offset for hand placement.
    """
    root_pos = fr.pos[ld.root]
    parent_rot = fr.rot[_PARENT[ld.root]]
    twist = _twist_about(quat[ld.mid], _Y)
    eff = _rotate_q(twist, eff_mid)
    aim = _aim(root_pos, l1, eff, target, pole, ld.bend_max, ld.hinge_sign, _limb_axis(fr, ld))
    mid_q = _qmul(_qaxis(_X, aim.theta), twist)
    mid_m = _qmat(mid_q)
    root_world = aim.root_world
    pole_used = aim.w
    if keep_end_world is not None and ld.hinge_sign > 0.0:
        # Leg with a planted foot: the ankle has no axial rotation, so the knee must bend in the plane that holds
        # the foot's forward direction (knee over the toes). That fixes the swivel in closed form.
        phi_foot = _foot_swivel(root_world @ mid_m, aim.n, keep_end_world)
        if phi_foot is not None and phi_foot != 0.0:
            spin = _rodrigues(aim.n, phi_foot)
            root_world = spin @ root_world
            pole_used = spin @ pole_used
    root_q = _mquat(parent_rot.T @ root_world)
    clamped = False
    if not (_quick_inside(root_q, ld.root) and _quick_inside(mid_q, ld.mid)):
        q_parent = _mquat(parent_rot)
        q_root0 = _mquat(root_world)

        def candidates(phis: np.ndarray) -> dict[int, np.ndarray]:
            spin_q = _qaxis(aim.n, phis)  # [K, 4] rotations of the whole solution about the axis
            world = _qmul(spin_q, q_root0)
            return {ld.root: _qmul(_qconj(q_parent), world), ld.mid: np.broadcast_to(mid_q, world.shape)}

        mid_ok = _quick_inside(mid_q, ld.mid)

        def quick(phis: np.ndarray) -> np.ndarray:
            if not mid_ok:
                return np.zeros(len(phis), dtype=bool)
            return _quick_inside_batch(candidates(phis)[ld.root], ld.root, _SEARCH_MARGIN_DEG)

        def exact(phis: np.ndarray) -> np.ndarray:
            return _limit_cost(candidates(phis), _SEARCH_MARGIN_DEG)

        if _limit_cost(candidates(np.zeros(1)))[0] > _FEASIBLE_COST:
            phi, ok = _feasible_swivel(quick, exact, ld.swivel_sign)
            spin = _rodrigues(aim.n, phi)
            root_world = spin @ root_world
            pole_used = spin @ pole_used
            root_q = _mquat(parent_rot.T @ root_world)
            clamped = not ok
    effector = aim.effector
    if clamped:
        root_q, mid_q, effector = _clamp_limb(quat, ld, root_pos, parent_rot, root_q, mid_q, target, l1, eff)
        root_world = parent_rot @ _qmat(root_q)
        n_now, _ = _unit(effector - root_pos)
        w_now, wn = _perp_unit(root_world @ np.array([0.0, -l1, 0.0]), n_now)
        if wn > 1e-9:
            pole_used = w_now
    mid_world = root_world @ _qmat(mid_q)
    end_q = None
    if keep_end_world is not None:
        if ld.hinge_sign < 0.0:
            # Arm with a held hand: the forearm takes the axial part by pronation, the wrist the rest.
            mid_q = _qmul(mid_q, _qaxis(_Y, _pronation_to_hold(mid_world, keep_end_world)))
            if not _quick_inside(mid_q, ld.mid) and not _inside({ld.mid: mid_q}):
                trial = np.array(quat, dtype=np.float32)
                trial[ld.mid] = mid_q
                mid_q = _limits.clamp_pose(Pose(trial), joints=[JOINT_NAMES[ld.mid]]).quat[ld.mid].astype(np.float64)
            mid_world = root_world @ _qmat(mid_q)
        end_q = _mquat(mid_world.T @ keep_end_world)
        if not _inside({ld.end: end_q}):
            trial = np.array(quat, dtype=np.float32)
            trial[ld.end] = end_q
            end_q = _limits.clamp_pose(Pose(trial), joints=[JOINT_NAMES[ld.end]]).quat[ld.end].astype(np.float64)
    return _LimbResult(root_q, mid_q, end_q, effector, mid_world, pole_used, clamped)


def _foot_swivel(mid_world: np.ndarray, n: np.ndarray, foot_world: np.ndarray) -> float | None:
    """Swivel (rad, about ``n``) that puts the knee axis perpendicular to the foot's forward axis, or None.

    The ankle rotates only about its own X (dorsiflexion) and Z (inversion) axes, so a foot whose world orientation is
    held needs ``x_shin . z_foot = 0`` (and ``x_shin . x_foot > 0``). Turning the whole leg about the hip-ankle axis
    ``n`` turns ``x_shin`` on a cone; this solves for the turn, taking the solution closest to zero.
    """
    x0 = mid_world[:, 0]
    zf = foot_world[:, 2]
    xf = foot_world[:, 0]
    xp, a = _perp_unit(x0, n)
    zp, b = _perp_unit(zf, n)
    if a < 1e-9 or b < 1e-9:
        return None
    c = float(x0 @ n) * float(zf @ n)
    r = -c / (a * b)
    if abs(r) > 1.0:
        return None
    alpha = _signed_angle(xp, zp, n)
    best = None
    for phi in (alpha - math.acos(r), alpha + math.acos(r)):
        phi = _wrap(phi)
        if float((_rodrigues(n, phi) @ x0) @ xf) <= 0.0:
            continue
        if best is None or abs(phi) < abs(best):
            best = phi
    return best


def _pronation_to_hold(forearm_world: np.ndarray, hand_world: np.ndarray) -> float:
    """Extra forearm pronation (rad, about the forearm's Y) after which the wrist needs no axial rotation.

    Writes ``forearm^T @ hand = R_y(d) R_z(a) R_x(b)`` (wrist = flexion about Z, deviation about X) and returns ``d``.
    """
    m = forearm_world.T @ hand_world
    return math.atan2(-float(m[2, 0]), float(m[0, 0]))


def _feasible_swivel(quick, exact, sign: float = 1.0) -> tuple[float, bool]:
    """Swivel offset closest to 0 whose limb configuration clears the limits; ``(offset, found)``.

    ``quick(phis) -> bool[K]`` is the vectorised sufficient test (cheap), ``exact(phis) -> cost[K]`` asks
    ``limits.py``; the exact test is used only when the quick one cannot prove any sample inside. ``sign`` is the
    limb's ``swivel_sign``: a right-handed turn ``phi`` about the limb axis is the turn ``-phi`` of the mirrored limb,
    so ``sign * phi`` is the same number for a limb and its mirror image.
    """
    phis = np.radians(np.arange(-180.0, 180.0, 10.0))
    ok = quick(phis)
    check = quick
    if not np.any(ok):
        cost = exact(phis)
        ok = cost <= _FEASIBLE_COST
        if not np.any(ok):
            return float(phis[int(np.argmin(cost))]), False

        def check(g: np.ndarray) -> np.ndarray:
            return exact(g) <= _FEASIBLE_COST

    def refine(good: float) -> float:
        bad = good - math.copysign(math.radians(10.0), good) if good != 0.0 else 0.0
        for _ in range(2):  # refine the boundary between the last infeasible and the first feasible sample
            if good == bad:
                break
            grid = np.linspace(bad, good, 8)[1:]
            sub = check(grid)
            first = int(np.argmax(sub))  # sub[-1] is the known feasible end, so argmax finds one
            good, bad = float(grid[first]), float(grid[first - 1]) if first > 0 else bad
        return good

    # A band of infeasible swivels around zero often has its first feasible grid samples at the same distance on both
    # sides (+-40 deg, say) while the true boundaries differ (-31.6 and +39 deg): refine every nearest sample and take
    # the nearer boundary. Refining only the first one returned -40 for the mirror image of a limb that got -31.6.
    dist = np.where(ok, np.abs(phis), np.inf)
    nearest = np.flatnonzero(dist <= float(dist.min()) + 1e-9)
    refined = [refine(float(phis[i])) for i in nearest]
    return min(refined, key=lambda g: (round(abs(g), 9), -float(sign) * g)), True


def _clamp_limb(
    quat: np.ndarray,
    ld: _LimbDef,
    root_pos: np.ndarray,
    parent_rot: np.ndarray,
    root_q: np.ndarray,
    mid_q: np.ndarray,
    target: np.ndarray,
    l1: float,
    eff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No swivel satisfies the limits: clamp root and mid angle by angle, then re-aim the hinge at the target.

    Returns ``(root_q, mid_q, effector position)``.
    """
    trial = np.array(quat, dtype=np.float32)
    trial[ld.root] = root_q
    trial[ld.mid] = mid_q
    names = [JOINT_NAMES[ld.root], JOINT_NAMES[ld.mid]]
    fixed = _limits.clamp_pose(Pose(trial), joints=names).quat
    root_q = fixed[ld.root].astype(np.float64)
    twist = _twist_about(fixed[ld.mid].astype(np.float64), _Y)
    eff = _rotate_q(twist, _rotate_q(_qconj(_twist_about(mid_q, _Y)), eff))  # follow a clamped pronation
    root_world = parent_rot @ _qmat(root_q)
    mid_pos = root_pos + root_world @ np.array([0.0, -l1, 0.0])
    t = root_world.T @ (target - mid_pos)
    # Effector relative to the mid joint, root frame: R_x(theta) @ eff. Pick the hinge angle that points it at the
    # target: maximise (R_x(theta) eff) . t over the hinge range.
    ey, ez = float(eff[1]), float(eff[2])
    theta = math.atan2(ey * float(t[2]) - ez * float(t[1]), ey * float(t[1]) + ez * float(t[2]))
    lo, hi = (0.0, ld.bend_max) if ld.hinge_sign > 0.0 else (-ld.bend_max, 0.0)
    theta = min(max(theta, lo), hi)
    mid_q = _qmul(_qaxis(_X, theta), twist)
    effector = mid_pos + root_world @ (_qmat(_qaxis(_X, theta)) @ eff)
    _log.debug("%s: no swivel inside the limits; clamped, the effector misses its target by %.4f m", ld.name,
               float(np.linalg.norm(effector - target)))
    return root_q, mid_q, effector


def _write(quat: np.ndarray, ld: _LimbDef, res: _LimbResult) -> None:
    quat[ld.root] = _aligned(res.root_q, quat[ld.root])
    quat[ld.mid] = _aligned(res.mid_q, quat[ld.mid])
    if res.end_q is not None:
        quat[ld.end] = _aligned(res.end_q, quat[ld.end])


def _to_pose(quat: np.ndarray) -> Pose:
    q = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return Pose(np.ascontiguousarray(q, dtype=np.float32))


def _finish(pose: Pose, quat: np.ndarray) -> Pose:
    """The edited pose: joints whose rotation was not changed keep their input quaternion bit for bit."""
    out = np.array(pose.quat, dtype=np.float32, copy=True)
    changed = np.any(quat != np.asarray(pose.quat, dtype=np.float64), axis=-1)
    if np.any(changed):
        q = quat[changed]
        out[changed] = (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)
    return Pose(out)


def _vec3(v: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return a


def get_swivel(pose: Pose, scale: BodyScale | None, limb: str) -> float:
    """Absolute swivel angle (rad, in (-pi, pi]) of the elbow / knee of ``limb`` (see the module docstring)."""
    ld = _limb(limb)
    fr = body_frames(pose, scale)
    n, w = _current_pole(fr, ld)
    ref = _reference_pole(fr, ld, n)
    return ld.swivel_sign * _signed_angle(ref, w, n)


def set_swivel(pose: Pose, scale: BodyScale | None, limb: str, angle: float) -> Pose:
    """Turn the elbow / knee of ``limb`` about the root-end line to absolute swivel ``angle`` (rad).

    The end (wrist / ankle) stays where it is; the bend is unchanged. If that swivel is outside the limits the nearest
    one inside is used. Every other joint is untouched.
    """
    ld = _limb(limb)
    fr = body_frames(pose, scale)
    quat = np.asarray(pose.quat, dtype=np.float64).copy()
    n = _limb_axis(fr, ld)
    pole = _rodrigues(n, ld.swivel_sign * float(angle)) @ _reference_pole(fr, ld, n)
    l1, _ = limb_lengths(scale, limb)
    res = _solve_limb(quat, fr, ld, l1, fr.pos[ld.end].copy(), pole, _end_offset(scale, ld))
    _write(quat, ld, res)
    return _finish(pose, quat)


def move_limb_end(
    pose: Pose,
    scale: BodyScale | None,
    limb: str,
    target_b: np.ndarray,
    keep_swivel: bool = True,
    *,
    keep_end_orientation: bool = False,
) -> Pose:
    """Move the wrist (arms) or ankle (legs) of ``limb`` to ``target_b`` by analytic two-bone IK.

    Args:
        pose: the pose being edited (not modified).
        scale: body scale (``None`` = unit stature).
        limb: ``"l_arm"``, ``"r_arm"``, ``"l_leg"`` or ``"r_leg"``.
        target_b: desired end position in the grounded body frame of ``pose`` (metres).
        keep_swivel: carry the current elbow / knee swivel along (continuous drags). ``False`` uses the natural
            swivel 0 (elbow back / out, knee forward).
        keep_end_orientation: also keep the hand / foot orientation in space by re-rotating the wrist / ankle (within
            its limits). By default the hand / foot moves rigidly with the forearm / shin and the end joint's local
            rotation is untouched.

    Returns:
        A new pose in which only the limb's root and mid joints (and the end joint with
        ``keep_end_orientation``) changed. Out-of-reach targets give a straight limb pointing at the target; elbow and
        knee never hyper-extend; the root joint stays inside its limits (the swivel is moved if needed).
    """
    ld = _limb(limb)
    target = _vec3(target_b, "target_b")
    fr = body_frames(pose, scale)
    quat = np.asarray(pose.quat, dtype=np.float64).copy()
    n_old, w_old = _current_pole(fr, ld)
    n_new, d = _unit(target - fr.pos[ld.root])
    if d <= 1e-9:
        n_new = n_old
    pole = _arc(n_old, n_new) @ w_old if keep_swivel else _reference_pole(fr, ld, n_new)
    keep = fr.rot[ld.end].copy() if keep_end_orientation else None
    l1, _ = limb_lengths(scale, limb)
    res = _solve_limb(quat, fr, ld, l1, target, pole, _end_offset(scale, ld), keep)
    _write(quat, ld, res)
    return _finish(pose, quat)


# ---------------------------------------------------------------------------------------------------- bone direction
def set_bone_direction(
    pose: Pose,
    joint: str,
    direction_b: np.ndarray,
    *,
    mode: Literal["transport", "swing_twist"] = "transport",
    clamp: bool = True,
) -> Pose:
    """Point the outgoing bone of ``joint`` (see ``poseops.BONE_CHILD``) along body-frame ``direction_b``.

    Forward-kinematics edit: bones further down the chain follow rigidly, nothing else changes.

    * ``mode="transport"`` (default): the joint turns by the shortest arc from the bone's current direction to the new
      one, so no axial twist is added or removed. Continuous for drags in every direction (also overhead), and a drag
      that comes back to where it started restores the joint exactly.
    * ``mode="swing_twist"``: the joint becomes ``swing(rest axis -> direction) * twist`` with its previous twist about
      the bone (exactly :func:`posekiosk.kinematics.poseops.pose_from_directions`): path independent, but ill-conditioned
      when the bone points nearly opposite to its rest direction (an arm straight overhead).

    Elbows and knees are hinges, so for them the forearm / shin direction is reached by turning the upper bone about
    its own axis until the hinge plane contains the direction and then setting the hinge angle (the upper bone keeps
    its direction). With ``clamp`` the edited joints are clamped to :mod:`posekiosk.kinematics.limits`.
    """
    if joint not in JOINT_INDEX:
        raise ValueError(f"unknown joint {joint!r}")
    if joint in END_JOINTS or joint not in BONE_CHILD:
        raise ValueError(f"{joint!r} is an end effector and has no outgoing bone")
    d = _vec3(direction_b, "direction_b")
    d, dn = _unit(d)
    if dn < 1e-9:
        raise ValueError("direction_b must be non-zero")
    j = JOINT_INDEX[joint]
    edited = [joint]
    if joint[2:] in ("elbow", "knee"):
        out = _point_hinge(pose, j, d)
        edited.append(JOINT_NAMES[_PARENT[j]])
    elif mode == "swing_twist":
        out = pose_from_directions({joint: d}, base=pose)
    elif mode == "transport":
        fr = body_frames(pose)
        quat = np.asarray(pose.quat, dtype=np.float64).copy()
        parent_rot = fr.rot[_PARENT[j]] if _PARENT[j] >= 0 else _IDENTITY3
        local = _qmat(quat[j])
        current = local @ BONE_AXIS[j].astype(np.float64)
        wanted = parent_rot.T @ d
        new_local = _arc(current, wanted) @ local
        quat[j] = _aligned(_mquat(new_local), quat[j])
        out = _finish(pose, quat)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if clamp:
        names = [n for n in edited if n not in END_JOINTS]
        out = _limits.clamp_pose(out, joints=names)
    return out


def _point_hinge(pose: Pose, j: int, d: np.ndarray) -> Pose:
    ld = next(ld for ld in _LIMB.values() if ld.mid == j)
    fr = body_frames(pose)
    quat = np.asarray(pose.quat, dtype=np.float64).copy()
    root_world = fr.rot[ld.root]
    u = -root_world[:, 1]
    bend = math.acos(max(-1.0, min(1.0, float(d @ u))))
    bend = min(bend, ld.bend_max)
    if bend > 1e-6:
        b_now = -ld.hinge_sign * root_world[:, 2]
        b_want, bn = _perp_unit(d, u)
        if bn > 1e-9:
            spin = _rodrigues(u, _signed_angle(b_now, b_want, u))
            root_world = spin @ root_world
            parent_rot = fr.rot[_PARENT[ld.root]]
            quat[ld.root] = _aligned(_mquat(parent_rot.T @ root_world), quat[ld.root])
    quat[ld.mid] = _aligned(_mid_local(ld, bend, quat[ld.mid]), quat[ld.mid])
    return _finish(pose, quat)


# -------------------------------------------------------------------------------------------------------------- pins
@dataclass(slots=True)
class Pins:
    """Limb ends held fixed in space while the pelvis or trunk is edited.

    ``position[limb]`` is the end joint (wrist / ankle) position and ``orientation[limb]`` the optional world rotation
    (quaternion) of the hand / foot to keep, both in the *pin frame*: the grounded body frame of the pose the pins
    were captured from. An edit that moves the pelvis relative to the pins re-grounds the result, so its grounded frame
    is shifted from the pin frame by :meth:`offset`.
    """

    position: dict[str, np.ndarray] = field(default_factory=dict)
    orientation: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def capture(
        cls, pose: Pose, scale: BodyScale | None, limbs: Iterable[str] = ("l_leg", "r_leg"), keep_orientation: bool = True
    ) -> Pins:
        """Pin the given limbs where they are in ``pose`` (with their hand / foot orientation if requested)."""
        return _pins_from_frames(body_frames(pose, scale), limbs, keep_orientation)

    @classmethod
    def supporting_feet(cls, pose: Pose, scale: BodyScale | None) -> Pins:
        """Pin the feet that currently support the figure (``fk.SUPPORT_BAND``), keeping their orientation."""
        return _supporting_pins(body_frames(pose, scale))

    @property
    def limbs(self) -> tuple[str, ...]:
        return tuple(limb for limb in LIMBS if limb in self.position)

    def __contains__(self, limb: object) -> bool:
        return limb in self.position

    def __len__(self) -> int:
        return len(self.position)

    def with_pin(self, limb: str, position_b: np.ndarray, orientation: np.ndarray | None = None) -> Pins:
        """A copy with ``limb`` pinned at ``position_b`` (and hand / foot ``orientation`` if given)."""
        _limb(limb)
        out = self.copy()
        out.position[limb] = _vec3(position_b, "position_b").copy()
        if orientation is None:
            out.orientation.pop(limb, None)
        else:
            q = np.asarray(orientation, dtype=np.float64)
            out.orientation[limb] = q / np.linalg.norm(q)
        return out

    def without(self, limb: str) -> Pins:
        out = self.copy()
        out.position.pop(limb, None)
        out.orientation.pop(limb, None)
        return out

    def copy(self) -> Pins:
        return Pins({k: v.copy() for k, v in self.position.items()}, {k: v.copy() for k, v in self.orientation.items()})

    def shifted(self, delta_b: np.ndarray) -> Pins:
        """The same pins expressed in a frame translated by ``-delta_b`` (positions minus ``delta_b``)."""
        delta = _vec3(delta_b, "delta_b")
        out = self.copy()
        for limb in out.position:
            out.position[limb] = out.position[limb] - delta
        return out

    def offset(self, pose: Pose, scale: BodyScale | None) -> np.ndarray:
        """Translation from the grounded frame of ``pose`` to the pin frame (mean over pins), float64[3].

        Add it to positions of ``pose`` (from forward kinematics) to compare them with the pins; zero without pins.
        """
        if not self.position:
            return np.zeros(3)
        fr = body_frames(pose, scale)
        return np.mean([self.position[limb] - fr.pos[_LIMB[limb].end] for limb in self.position], axis=0)

    def rebased(self, pose: Pose, scale: BodyScale | None) -> Pins:
        """These pins expressed in the grounded frame of ``pose`` (for incremental edits)."""
        return self.shifted(self.offset(pose, scale))

    def errors(self, pose: Pose, scale: BodyScale | None) -> dict[str, float]:
        """Distance (m) of each pinned end from its pin after aligning frames with :meth:`offset`."""
        fr = body_frames(pose, scale)
        off = self.offset(pose, scale)
        return {
            limb: float(np.linalg.norm(fr.pos[_LIMB[limb].end] + off - p)) for limb, p in self.position.items()
        }


def _pins_from_frames(fr: BodyFrames, limbs: Iterable[str], keep_orientation: bool = True) -> Pins:
    out = Pins()
    for limb in limbs:
        ld = _limb(limb)
        out.position[limb] = fr.pos[ld.end].copy()
        if keep_orientation:
            out.orientation[limb] = _mquat(fr.rot[ld.end])
    return out


def _supporting_pins(fr: BodyFrames) -> Pins:
    return _pins_from_frames(fr, [limb for limb, on in zip(("l_leg", "r_leg"), fr.support, strict=True) if on])


def _default_pins(pins: Pins | None, before: BodyFrames) -> Pins:
    if pins is None:
        return _supporting_pins(before)
    if not isinstance(pins, Pins):
        raise TypeError(f"pins must be a Pins instance or None, got {type(pins).__name__}")
    return pins


def _project_shell(y: np.ndarray, centre: np.ndarray, lo: float, hi: float) -> np.ndarray:
    v = y - centre
    d = math.sqrt(float(v @ v))
    if d > hi:
        return centre + v * (hi / d)
    if d < lo:
        return centre + (v / d if d > _EPS else _Y) * lo
    return y


def _project_pelvis(p: np.ndarray, shells: list[tuple[np.ndarray, float, float]], iterations: int = 48) -> np.ndarray:
    """Point nearest to ``p`` inside every shell ``lo <= |x - centre| <= hi`` (Dykstra's alternating projection).

    Plain alternating projection stops at *some* point of the intersection, which depends on the order of the pins: a
    symmetric stance raised beyond reach kept one knee bent and straightened the other. Dykstra's correction terms make
    the iteration converge to the nearest point (exactly so for the outer, convex bound that matters when rising), so
    the result is independent of the pin order and mirror symmetric. It converges in a few sweeps; the cap only bites
    when the pins cannot all be reached at once (empty intersection), where more sweeps would not help.
    """
    x = p.copy()
    if all(lo <= math.sqrt(float((x - c) @ (x - c))) <= hi for c, lo, hi in shells):
        return x
    incr = [np.zeros(3) for _ in shells]
    for _ in range(iterations):
        change = 0.0
        for i, (centre, lo, hi) in enumerate(shells):
            y = x + incr[i]
            z = _project_shell(y, centre, lo, hi)
            incr[i] = y - z
            change = max(change, float(np.abs(z - x).max()))
            x = z
        if change < 1e-10:
            break
    # Finish on the plain projections so that the result is inside every shell to rounding (Dykstra's iterate is the
    # limit of the sequence, not a feasible point after a finite number of steps).
    for _ in range(4):
        for centre, lo, hi in shells:
            x = _project_shell(x, centre, lo, hi)
    return x


def _resolve_pins(
    quat: np.ndarray, scale: BodyScale | None, pins: Pins, pelvis_target: np.ndarray, before: BodyFrames
) -> None:
    """Re-solve every pinned limb of ``quat`` (in place) with the pelvis as close to ``pelvis_target`` as the pins allow."""
    fr = body_frames(quat, scale, pelvis_at=pelvis_target)
    shells = []
    lengths = {}
    for limb in pins.limbs:
        ld = _LIMB[limb]
        l1, l2 = limb_lengths(scale, limb)
        lengths[limb] = (l1, l2)
        lo = math.sqrt(max(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(ld.bend_max), 0.0))
        shells.append((pins.position[limb] - (fr.pos[ld.root] - pelvis_target), lo, l1 + l2))
    p = _project_pelvis(pelvis_target, shells)
    if not np.allclose(p, pelvis_target, atol=1e-12, rtol=0.0):
        fr = _translated(fr, p - pelvis_target)
    for limb in pins.limbs:
        ld = _LIMB[limb]
        n_old, w_old = _current_pole(before, ld)
        n_new, d = _unit(pins.position[limb] - fr.pos[ld.root])
        if d <= 1e-9:
            n_new = n_old
        pole = _arc(n_old, n_new) @ w_old
        keep = _qmat(pins.orientation[limb]) if limb in pins.orientation else None
        res = _solve_limb(quat, fr, ld, lengths[limb][0], pins.position[limb], pole, _end_offset(scale, ld), keep)
        _write(quat, ld, res)


def move_pelvis(pose: Pose, scale: BodyScale | None, new_pelvis_b: np.ndarray, pins: Pins | None = None) -> Pose:
    """Move the pelvis to ``new_pelvis_b`` (grounded frame of ``pose``) while pinned limbs stay put.

    The pelvis goes to the point nearest to ``new_pelvis_b`` from which every pinned limb can still reach its pin (so a
    squat stops at maximum knee flexion and a rise at straight legs), the trunk and unpinned limbs move with it
    unchanged, and every pinned limb is re-solved with its swivel carried along and its hand / foot orientation kept.
    ``pins=None`` pins the supporting feet; without any pin the pose does not change (moving the pelvis is then a
    translation of the whole figure). Pins are in the grounded frame of ``pose``; :meth:`Pins.offset` relates the
    result's own grounded frame to it.
    """
    target = _vec3(new_pelvis_b, "new_pelvis_b")
    before = body_frames(pose, scale)
    pins = _default_pins(pins, before)
    if not pins.position:
        return pose.copy()
    quat = np.asarray(pose.quat, dtype=np.float64).copy()
    _resolve_pins(quat, scale, pins, target, before)
    return _finish(pose, quat)


def rotate_pelvis(pose: Pose, scale: BodyScale | None, quat: np.ndarray, pins: Pins | None = None) -> Pose:
    """Turn the pelvis by ``quat`` (a body-frame rotation applied on top of its current orientation) about the pelvis.

    The trunk, head and unpinned limbs turn with it; pinned limbs are re-solved so their pins stay put (forward folds
    over planted feet, pelvic tilts, hip swings). The resulting pelvis orientation is clamped to the pelvis limits,
    and the pelvis moves only if a pin would otherwise be out of reach. ``pins=None`` pins the supporting feet.
    """
    dq = np.asarray(quat, dtype=np.float64)
    if dq.shape != (4,) or not np.all(np.isfinite(dq)) or np.linalg.norm(dq) < 1e-9:
        raise ValueError("quat must be a finite, non-zero quaternion (w, x, y, z)")
    dq = dq / np.linalg.norm(dq)
    before = body_frames(pose, scale)
    pins = _default_pins(pins, before)
    q = np.asarray(pose.quat, dtype=np.float64).copy()
    q[_PELVIS] = _aligned(_qmul(dq, q[_PELVIS] / np.linalg.norm(q[_PELVIS])), q[_PELVIS])
    if not _inside({_PELVIS: q[_PELVIS]}):
        q[_PELVIS] = _limits.clamp_pose(_to_pose(q), joints=["pelvis"]).quat[_PELVIS].astype(np.float64)
    if pins.position:
        _resolve_pins(q, scale, pins, before.pos[_PELVIS].copy(), before)
    return _finish(pose, q)


# ------------------------------------------------------------------------------------------------------------- trunk
#: Share of a trunk bend taken by each joint, per handle. The pelvis takes part only when a leg is pinned (otherwise
#: turning it would swing the legs). Spine / chest split after R10 section 11 A1 (lumbar 0.6 / thoracic 0.4).
_SPINE_SHARE: dict[str, dict[str, float]] = {
    "chest": {"pelvis": 0.30, "spine": 0.42, "chest": 0.28},
    "neck": {"pelvis": 0.08, "spine": 0.14, "chest": 0.18, "neck": 0.60},
    "head": {"pelvis": 0.05, "spine": 0.08, "chest": 0.12, "neck": 0.45, "head": 0.30},
}
_TRUNK = np.array([JOINT_INDEX[n] for n in ("pelvis", "spine", "chest", "neck", "head", "head_top")], dtype=np.intp)
assert np.array_equal(_TRUNK, np.arange(6)), "trunk joints must be the first six joints of the skeleton table"
_EFFECTOR_POINT = {"chest": JOINT_INDEX["neck"], "neck": JOINT_INDEX["head"], "head": JOINT_INDEX["head_top"]}
_MAX_STEP = math.radians(25.0)
_TRUNK_TOL = 2e-6  # rad: direction error at which the trunk iteration stops (about 1 micrometre at the chest handle)


def _trunk_chain(local: np.ndarray, offsets: np.ndarray, p0: np.ndarray, upto: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and world rotations of trunk joints 0..``upto`` from local matrices (pelvis at ``p0``)."""
    pos = np.empty((upto + 1, 3))
    rot = np.empty((upto + 1, 3, 3))
    pos[0] = p0
    rot[0] = local[0]
    for j in range(1, upto + 1):
        pos[j] = pos[j - 1] + rot[j - 1] @ offsets[j]
        rot[j] = rot[j - 1] @ local[j]
    return pos, rot


def bend_spine(
    pose: Pose,
    scale: BodyScale | None,
    target_b: np.ndarray,
    effector: str = "chest",
    pins: Pins | None = None,
    *,
    max_iterations: int = 12,
) -> Pose:
    """Bend the trunk so the handle ``effector`` points at ``target_b``, sharing the rotation over the trunk joints.

    ``effector`` names the bone whose far end is the handle: ``"chest"`` (top of the thorax, C7), ``"neck"`` (skull
    base) or ``"head"`` (crown). The rotation is shared over pelvis / spine / chest / neck / head with fixed shares
    per handle (weighted least-norm, so each joint turns by about its share of the total bend, never about the bone's
    own axis: twist is left alone) and every joint stays inside its limits (a joint that reaches a stop drops out
    and the others take over). The handle follows the *direction* from the lowest moving joint to the target - its
    distance from that joint is what the bent chain gives - so dragging the chest handle around the hips is a stable,
    distance-insensitive gesture. The pelvis takes part only when a leg is pinned; ``pins=None`` pins the supporting
    feet, and pinned limbs are re-solved afterwards.
    """
    if effector not in _SPINE_SHARE:
        raise ValueError(f"unknown spine effector {effector!r}; expected one of {SPINE_EFFECTORS}")
    target = _vec3(target_b, "target_b")
    before = body_frames(pose, scale)
    pins = _default_pins(pins, before)
    quat = np.asarray(pose.quat, dtype=np.float64).copy()
    offsets, _, _ = _scale_arrays(scale)
    shares = dict(_SPINE_SHARE[effector])
    if not any(limb in pins for limb in ("l_leg", "r_leg")):
        shares.pop("pelvis")
    chain = np.array([JOINT_INDEX[n] for n in shares], dtype=np.intp)
    share = np.array(list(shares.values()), dtype=np.float64)
    tip = _EFFECTOR_POINT[effector]
    p0 = before.pos[_PELVIS].copy()
    local = _qmat(quat[: tip + 1])
    pos, rot = _trunk_chain(local, offsets, p0, tip)
    lever = np.maximum(np.linalg.norm(pos[tip] - pos[chain], axis=-1), 1e-6)
    weight = share / lever  # least-norm rotation of a joint grows with its lever: divide it out
    active = np.ones(len(chain), dtype=bool)
    base = int(chain[0])
    for _round in range(len(chain) + 1):
        for _ in range(max_iterations):
            pos, rot = _trunk_chain(local, offsets, p0, tip)
            chord = pos[tip] - pos[base]
            e_hat, r = _unit(chord)
            t_hat, tn = _unit(target - pos[base])
            if tn < 1e-9 or r < 1e-9:
                break
            axis = _cross(e_hat, t_hat)
            sin_a = math.sqrt(float(axis @ axis))
            angle = math.atan2(sin_a, float(e_hat @ t_hat))
            if angle < _TRUNK_TOL:
                break
            if angle > _MAX_STEP and sin_a > 1e-12:  # big drags: walk toward the target direction in bounded steps
                t_hat = _rodrigues(axis / sin_a, _MAX_STEP) @ e_hat
            err = r * (t_hat - e_hat)
            err = err - float(err @ e_hat) * e_hat
            arms = pos[tip] - pos[chain]
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            wk = weight[idx]
            ak = arms[idx]
            # Weighted least-norm rotations whose effect *across* the chord is ``err``; motion along the chord (the
            # chain curling up) is free, otherwise the joints above the base would be starved as the chain bends.
            a = np.sum(wk * np.einsum("ki,ki->k", ak, ak)) * _IDENTITY3 - np.einsum("k,ki,kj->ij", wk, ak, ak)
            proj = _IDENTITY3 - np.outer(e_hat, e_hat)
            tr = float(np.trace(a))
            a_p = proj @ a @ proj + tr * np.outer(e_hat, e_hat) + (1e-12 * tr + 1e-18) * _IDENTITY3
            mu = np.linalg.solve(a_p, err)
            mu = mu - float(mu @ e_hat) * e_hat
            for k in idx:
                j = int(chain[k])
                omega = weight[k] * _cross(arms[k], mu)
                local[j] = local[j] @ _rotvec_matrix(rot[j].T @ omega)
        trial = quat.copy()
        for j in chain:
            trial[j] = _aligned(_mquat(local[j]), quat[j])
        suspects = [k for k, j in enumerate(chain) if active[k] and not _quick_inside(trial[j], int(j))]
        hit: list[int] = []
        if suspects:
            trial_pose = _to_pose(trial)
            clamped = _limits.clamp_pose(trial_pose, joints=[JOINT_NAMES[chain[k]] for k in suspects]).quat
            hit = [k for k in suspects if not np.array_equal(clamped[chain[k]], trial_pose.quat[chain[k]])]
            for k in hit:
                j = int(chain[k])
                trial[j] = clamped[j].astype(np.float64)
                local[j] = _qmat(trial[j])
                active[k] = False
        quat = trial
        if not hit or not np.any(active):
            break
    if pins.position:
        _resolve_pins(quat, scale, pins, p0, before)
    return _finish(pose, quat)


# --------------------------------------------------------------------------------------------------------- contacts
_SAME_ARM_HOSTS = {
    side: {JOINT_INDEX[f"{side}_{n}"] for n in ("elbow", "wrist", "hand_tip")} for side in ("l", "r")
}


def _side(side: str) -> str:
    s = side.lower()
    if s in ("l", "left", "l_arm"):
        return "l"
    if s in ("r", "right", "r_arm"):
        return "r"
    raise ValueError(f"side must be 'l' or 'r', got {side!r}")


def _landmark_hosts(index: int) -> set[int]:
    if index < NUM_BASE_LANDMARKS:
        return {int(LANDMARK_JOINT[index])}
    a, b = DERIVED_PAIRS[index - NUM_BASE_LANDMARKS]
    return {int(LANDMARK_JOINT[a]), int(LANDMARK_JOINT[b])}


def place_hand_on(
    pose: Pose,
    scale: BodyScale | None,
    side: str,
    landmark_name: str,
    offset_b: np.ndarray | None = None,
) -> tuple[Pose, float]:
    """Put the palm (the ``l_hand`` / ``r_hand`` landmark) of arm ``side`` on a body landmark by arm IK.

    ``offset_b`` (metres, body frame) is added to the landmark position, e.g. to rest the hand on a surface rather than
    on the joint centre. Only the arm's shoulder and elbow turn (the wrist keeps its local rotation, the swivel is
    carried along, the limits hold), so landmarks that move with that arm (its own elbow, wrist or hand) are refused.
    Hand to hand (``"r_hand"``) is a clasp. Returns ``(pose, residual)``: the distance in metres between the palm and
    the target that remains (0 when reachable).
    """
    s = _side(side)
    if landmark_name not in LANDMARK_INDEX:
        raise ValueError(f"unknown landmark {landmark_name!r}")
    li = LANDMARK_INDEX[landmark_name]
    if _landmark_hosts(li) & _SAME_ARM_HOSTS[s]:
        raise ValueError(f"{landmark_name!r} moves with the {s} arm; the {s} hand cannot be placed on it")
    ld = _LIMB[f"{s}_arm"]
    fr = body_frames(pose, scale)
    quat = np.asarray(pose.quat, dtype=np.float64).copy()
    target = fr.landmarks[li].copy()
    if offset_b is not None:
        target = target + _vec3(offset_b, "offset_b")
    # The palm is rigid in the forearm (elbow) frame, so the arm is a two-bone chain whose lower "bone" ends at the
    # palm: solved in closed form like any limb, with the swivel carried along from the current pose.
    palm_mid = fr.rot[ld.mid].T @ (fr.landmarks[ld.end_landmark] - fr.pos[ld.mid])
    l1, _ = limb_lengths(scale, ld.name)
    n_old, w_old = _current_pole(fr, ld, fr.landmarks[ld.end_landmark])
    n_new, d = _unit(target - fr.pos[ld.root])
    pole = _arc(n_old, n_new if d > 1e-9 else n_old) @ w_old
    res = _solve_limb(quat, fr, ld, l1, target, pole, palm_mid)
    _write(quat, ld, res)
    return _finish(pose, quat), float(np.linalg.norm(res.effector - target))


__all__ = [
    "LIMBS", "SPINE_EFFECTORS", "BodyFrames", "body_frames", "certainly_within_limits", "solve_two_bone",
    "limb_lengths", "get_swivel",
    "set_swivel", "move_limb_end", "set_bone_direction", "Pins", "move_pelvis", "rotate_pelvis", "bend_spine",
    "place_hand_on",
]
