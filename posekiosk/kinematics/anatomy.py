"""Anatomical joint angles <-> local joint quaternions of the canonical skeleton.

People who author poses think in anatomical terms ("shoulder flexion 90, elbow flexion 30"); the rest of the system
works with one local quaternion per joint (docs/ARCHITECTURE.md section 5). This module is the only place where the two
vocabularies meet. All angles handled here are **degrees** (file format and human-facing unit); quaternions are
``(w, x, y, z)`` float32.

Definitions (normative)
-----------------------
Elementary rotations are about the joint rest-frame axes, which equal the body axes: X = the person's left, Y = up,
Z = forward. ``R_a(t)`` is the right-handed rotation by ``t`` about axis ``a``; products apply the right-most factor
first. Identical numbers on the left and the right side give mirror-image poses.

=========  ===========================  ==============================================================================
joint      angles                       quaternion
=========  ===========================  ==============================================================================
pelvis,    flexion (+ forward / chin    ``R_x(flexion) * R_z(-lateral) * R_y(twist)``
spine,     down), lateral (+ toward
chest,     the person's left), twist
neck,      (+ turn toward the left)
head
shoulder,  flexion (+ forward and up),  left:  ``R_z(+abduction) * R_x(-flexion) * R_y(+rotation)``
hip        abduction (+ away from the   right: ``R_z(-abduction) * R_x(-flexion) * R_y(-rotation)``
           midline), rotation
           (+ external)
elbow      flexion (+ forearm forward   ``R_x(-flexion) * R_y(-/+pronation)``  (left - , right +)
           and up), pronation
knee       flexion (+ heel to buttock)  ``R_x(+flexion)``
ankle      dorsiflexion (+ toes up),    ``R_x(-dorsiflexion) * R_z(-/+inversion)``  (left - , right +)
           inversion (+ sole turns
           toward the midline)
wrist      flexion (+ palm-ward),       ``R_z(-/+flexion) * R_x(-deviation)``  (left - , right +)
           deviation (+ radial, i.e.
           toward the thumb)
clavicle   elevation (+ shrug up),      ``R_z(+/-elevation) * R_y(-/+protraction)``  (left: +e, -p; right: -e, +p)
           protraction (+ forward)
=========  ===========================  ==============================================================================

Choices made here where the specification left freedom (all are mirror-consistent):

* **Hand orientation at rest.** The canonical rest pose is the goniometric neutral-zero position: arms hanging, palms
  facing the thighs, thumbs forward. Pronation 0 is therefore "thumb forward"; +90 turns the palm backward when the
  arm hangs (palm down when the elbow is flexed 90), -90 (supination) turns it forward / up.
* **Wrist.** Flexion bends the hand toward the palm, i.e. toward the midline at rest: a rotation about Z
  (left ``R_z(-f)``, right ``R_z(+f)``). Deviation tilts the hand toward the thumb (radial, +) or the little finger
  (ulnar, -): ``R_x(-d)`` on both sides. Flexion is the outer factor.
* **Ankle and clavicle factor order.** The first-named angle is the outer factor, as for the elbow. Inversion is thus a
  roll about the foot's own long axis, and clavicle protraction a swing about the clavicle's own vertical axis.

Every joint is one Tait-Bryan sequence ``q = R_a0(e0) * R_a1(e1) * R_a2(e2)`` over three distinct axes. The three
factors are called *slots* (outer, middle, inner). An anatomical angle is bound to one slot with a sign; a slot with no
anatomical angle is a *residual* degree of freedom the joint does not have (a knee cannot abduct). Residual slots are
named ``residual_x`` / ``residual_y`` / ``residual_z``.

Inverse decomposition and its singularities
-------------------------------------------
Every rotation has exactly two slot triples, ``(e0, e1, e2)`` and ``(e0 + 180, 180 - e1, e2 + 180)``. :func:`from_quat`
returns the one with the smaller inner angle (the twist / rotation / residual), so ``to_quat`` -> ``from_quat`` returns
the input whenever the inner angle is inside (-90, 90) and the middle angle is not +-90; outer and middle angles may be
anywhere in (-180, 180]. When the inner angle is +-90 exactly the two triples tie and the one with the smaller outer
angle is returned.

The decomposition is **singular when the middle angle is +-90 degrees**: the outer and inner factors then turn about
the same line and only their combination is defined. There the inner angle is returned as 0 (zero twist / rotation)
and the outer angle carries the combination. Singular configurations per joint:

* pelvis / spine / chest / neck / head: lateral = +-90 (flexion and twist merge; twist is returned as 0);
* shoulder / hip: flexion = +-90, limb pointing straight forward or back (abduction and rotation both spin the limb
  about its own axis; rotation is returned as 0 and abduction carries the spin);
* elbow: pronation = +-90; ankle: inversion = +-90; wrist: deviation = +-90; clavicle: protraction = +-90 (the outer
  angle merges with the residual, which is returned as 0).

Numerically the rule is applied in two steps. Within 0.0006 degrees of a singular configuration the inner angle is
always merged into the outer one, which reproduces the rotation to better than 0.002 degrees. Elsewhere it is merged
only when that changes the rotation by less than about 0.0001 degrees (``|inner| * cos(middle)`` below 2e-6 rad):
this removes inner angles that are nothing but float32 noise amplified by ``1 / cos(middle)`` near the pole and
returns exact zeros for angles that were authored as zero. Close to a singular configuration the outer and inner
angle are individually ill-conditioned even though the rotation they describe together is accurate.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.skeleton_def import END_JOINTS, JOINT_INDEX, JOINT_NAMES, NUM_JOINTS
from ..core.types import Pose

_log = logging.getLogger(__name__)

_X, _Y, _Z = 0, 1, 2
_HALF_PI = 0.5 * math.pi
#: ``|cos(middle angle)|`` below this is a singular configuration: outer and inner angle are interchangeable there
#: (exchanging them moves the rotation by at most ``pi * 1e-5`` rad, about 0.0018 degrees).
_SINGULAR_COS = 1e-5
#: Away from singular configurations the inner angle is merged into the outer one only when that changes the rotation
#: by less than this many radians (about 0.0001 degrees): the level of float32 noise, not of authored angles.
_FOLD = 2e-6
#: Width (radians) of the band around ``|inner| = 90 deg`` in which the two solutions are considered tied.
_TIE = 2e-6
_EYE = np.eye(3, dtype=np.float64)

# kind -> (sequence axes (outer, middle, inner), ((angle, slot, sign for midline or left, sign for right), ...)).
# An anatomical angle of ``v`` degrees contributes a right-handed rotation of ``sign * v`` about its slot's axis.
_KINDS: dict[str, tuple[tuple[int, int, int], tuple[tuple[str, int, float, float], ...]]] = {
    "trunk": ((_X, _Z, _Y), (("flexion", 0, 1.0, 1.0), ("lateral", 1, -1.0, -1.0), ("twist", 2, 1.0, 1.0))),
    "ball": ((_Z, _X, _Y), (("flexion", 1, -1.0, -1.0), ("abduction", 0, 1.0, -1.0), ("rotation", 2, 1.0, -1.0))),
    "elbow": ((_X, _Y, _Z), (("flexion", 0, -1.0, -1.0), ("pronation", 1, -1.0, 1.0))),
    "knee": ((_X, _Z, _Y), (("flexion", 0, 1.0, 1.0),)),
    "ankle": ((_X, _Z, _Y), (("dorsiflexion", 0, -1.0, -1.0), ("inversion", 1, -1.0, 1.0))),
    "wrist": ((_Z, _X, _Y), (("flexion", 0, -1.0, 1.0), ("deviation", 1, -1.0, -1.0))),
    "clavicle": ((_Z, _Y, _X), (("elevation", 0, 1.0, -1.0), ("protraction", 1, -1.0, 1.0))),
}
_STEM_KIND: dict[str, str] = {
    "pelvis": "trunk", "spine": "trunk", "chest": "trunk", "neck": "trunk", "head": "trunk",
    "clavicle": "clavicle", "shoulder": "ball", "elbow": "elbow", "wrist": "wrist",
    "hip": "ball", "knee": "knee", "ankle": "ankle",
}

#: Angles of midline joints that change sign under left/right mirroring.
MIDLINE_ODD_ANGLES: frozenset[str] = frozenset({"lateral", "twist"})


def _side_of(joint: str) -> str:
    return joint[0] if joint[:2] in ("l_", "r_") else ""


def _swap_side(joint: str) -> str:
    side = _side_of(joint)
    return joint if not side else ("r_" if side == "l" else "l_") + joint[2:]


@dataclass(frozen=True, slots=True)
class _Chart:
    """One way of writing every joint rotation as three slot angles (arrays are indexed by joint)."""

    axes: np.ndarray  #: intp[NUM_JOINTS, 3] sequence axes (outer, middle, inner)
    sign: np.ndarray  #: float64[NUM_JOINTS, 3] anatomical degrees * sign = right-handed degrees about the slot axis
    parity: np.ndarray  #: float64[NUM_JOINTS] +1 when the axes are a cyclic permutation of (X, Y, Z), else -1
    column: np.ndarray  #: intp[NUM_JOINTS, 3] column of each slot in the public ``SLOT_NAMES`` layout
    inverse: np.ndarray  #: intp[NUM_JOINTS, 3] slot that fills each public column


_KindTable = dict[str, tuple[tuple[int, int, int], tuple[tuple[str, int, float, float], ...]]]


def _build_chart(
    kinds: _KindTable, layout: tuple[tuple[str, str, str], ...] | None = None
) -> tuple[dict[str, tuple[str, ...]], tuple[tuple[str, str, str], ...], _Chart]:
    names: dict[str, tuple[str, ...]] = {}
    slot_names: list[tuple[str, str, str]] = []
    axes = np.tile(np.array([_X, _Z, _Y], dtype=np.intp), (NUM_JOINTS, 1))
    sign = np.ones((NUM_JOINTS, 3), dtype=np.float64)
    for j, joint in enumerate(JOINT_NAMES):
        if joint in END_JOINTS:
            slot_names.append(("residual_x", "residual_z", "residual_y"))
            continue
        side = _side_of(joint)
        seq, angle_defs = kinds[_STEM_KIND[joint[2:] if side else joint]]
        axes[j] = seq
        slots = ["residual_" + "xyz"[a] for a in seq]
        for name, slot, sign_left, sign_right in angle_defs:
            slots[slot] = name
            sign[j, slot] = sign_right if side == "r" else sign_left
        names[joint] = tuple(d[0] for d in angle_defs)
        slot_names.append((slots[0], slots[1], slots[2]))
    public = tuple(slot_names) if layout is None else layout
    column = np.array([[public[j].index(n) for n in slot_names[j]] for j in range(NUM_JOINTS)], dtype=np.intp)
    parity = np.where((axes[:, 1] - axes[:, 0]) % 3 == 1, 1.0, -1.0)
    return names, tuple(slot_names), _Chart(axes, sign, parity, column, np.argsort(column, axis=1))


#: joint name -> names of its anatomical angles (keyword names of :func:`to_quat`). End joints are absent.
ANGLE_NAMES: dict[str, tuple[str, ...]]
#: Per joint index: the names of the three slots (outer, middle, inner factor of the joint's rotation sequence).
#: Anatomical angle names, or ``residual_<axis>`` for a degree of freedom the joint does not have.
SLOT_NAMES: tuple[tuple[str, str, str], ...]
ANGLE_NAMES, SLOT_NAMES, _MAIN = _build_chart(_KINDS)
# The same joints with shoulder and hip written flexion-first (see ``decompose_pose(flexion_first=True)``):
# left ``R_x(-flexion) * R_z(+abduction) * R_y(+rotation)``, right ``R_x(-flexion) * R_z(-abduction) * R_y(-rotation)``.
_BALL_FLEXION_FIRST = ((_X, _Z, _Y), (("flexion", 0, -1.0, -1.0), ("abduction", 1, 1.0, -1.0), ("rotation", 2, 1.0, -1.0)))
_FLEXION_FIRST = _build_chart({**_KINDS, "ball": _BALL_FLEXION_FIRST}, SLOT_NAMES)[2]
_ARTICULATED = np.array([n not in END_JOINTS for n in JOINT_NAMES], dtype=bool)
_ALL = np.arange(NUM_JOINTS, dtype=np.intp)


# ------------------------------------------------------------------------------------------------- float64 internals
def _wrap_pi(x: np.ndarray) -> np.ndarray:
    """Wrap radians into (-pi, pi]."""
    return -(np.mod(-x + math.pi, 2.0 * math.pi) - math.pi)


def _wrap_deg(x: np.ndarray) -> np.ndarray:
    """Wrap degrees into (-180, 180]."""
    return -(np.mod(-x + 180.0, 360.0) - 180.0)


def _unit64(q: Any) -> np.ndarray:
    """Quaternion array as normalised float64; raises ``ValueError`` on bad input."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1:] != (4,):
        raise ValueError(f"quaternions must have a trailing dimension of 4, got shape {q.shape}")
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.all(np.isfinite(q)) or np.any(n < 1e-12):
        raise ValueError("quaternions must be finite and non-zero")
    return q / n


def _qmul64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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


def _geodesic_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between unit float64 quaternions (accurate for tiny angles, unlike an arccos of ``w``)."""
    d = _qmul64(a * np.array([1.0, -1.0, -1.0, -1.0]), b)
    return np.degrees(2.0 * np.arctan2(np.linalg.norm(d[..., 1:], axis=-1), np.abs(d[..., 0])))


def _matrix64(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - w * z)
    m[..., 0, 2] = 2 * (x * z + w * y)
    m[..., 1, 0] = 2 * (x * y + w * z)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - w * x)
    m[..., 2, 0] = 2 * (x * z - w * y)
    m[..., 2, 1] = 2 * (y * z + w * x)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _compose(euler: np.ndarray, idx: np.ndarray, chart: _Chart) -> np.ndarray:
    """Slot angles in radians ``[..., N, 3]`` of joints ``idx [N]`` -> unit float64 quaternions ``[..., N, 4]``."""
    half = 0.5 * euler
    c, s = np.cos(half), np.sin(half)
    unit = _EYE[chart.axes[idx]]  # [N, slot, 3]
    q = np.concatenate((c[..., 0, None], s[..., 0, None] * unit[:, 0, :]), axis=-1)
    for slot in (1, 2):
        q = _qmul64(q, np.concatenate((c[..., slot, None], s[..., slot, None] * unit[:, slot, :]), axis=-1))
    return q


def _decompose(q: np.ndarray, idx: np.ndarray, chart: _Chart) -> tuple[np.ndarray, np.ndarray]:
    """Canonical slot angles of unit float64 quaternions ``[..., N, 4]`` for joints ``idx [N]``.

    Returns ``(euler radians [..., N, 3], singular bool [..., N])``; see the module docstring for the branch rule.
    For ``M = R_i(e0) R_j(e1) R_k(e2)`` with parity ``s``: ``M[i,k] = s sin e1``, ``M[j,k] = -s sin e0 cos e1``,
    ``M[k,k] = cos e0 cos e1``, ``M[i,j] = -s cos e1 sin e2``, ``M[i,i] = cos e1 cos e2``; and with ``e2 = 0``
    ``M[k,j] = s sin e0``, ``M[j,j] = cos e0``.
    """
    m = _matrix64(q)
    n = np.arange(idx.shape[0])
    i, j, k = chart.axes[idx, 0], chart.axes[idx, 1], chart.axes[idx, 2]
    s = chart.parity[idx]
    m_ii, m_ij = m[..., n, i, i], m[..., n, i, j]
    cos_mid = np.hypot(m_ii, m_ij)
    singular = cos_mid < _SINGULAR_COS
    e1 = np.arctan2(s * m[..., n, i, k], cos_mid)
    e0 = np.arctan2(-s * m[..., n, j, k], m[..., n, k, k])
    e2 = np.arctan2(-s * m_ij, m_ii)
    # Two triples describe every rotation; keep the one with the smaller inner angle (ties: smaller outer angle).
    over = np.abs(e2) - _HALF_PI
    use_alt = (over > _TIE) | ((np.abs(over) <= _TIE) & (np.abs(e0) > _HALF_PI + _TIE))
    e0 = np.where(use_alt, e0 + math.pi, e0)
    e1 = np.where(use_alt, math.pi - e1, e1)
    e2 = _wrap_pi(np.where(use_alt, e2 + math.pi, e2))
    # Near the pole the inner factor turns about (almost) the same line as the outer one. At a singular configuration,
    # and wherever merging it into the outer angle changes the rotation by less than _FOLD, do so: this is the
    # "zero twist" rule, and it also removes inner angles that are nothing but float noise amplified by 1 / cos_mid.
    # ``arctan2(s M[k,j], M[j,j])`` is the outer angle of the description whose inner angle is zero.
    fold = singular | (np.abs(e2) * cos_mid < _FOLD)
    e0 = np.where(fold, np.arctan2(s * m[..., n, k, j], m[..., n, j, j]), e0)
    e2 = np.where(fold, 0.0, e2)
    return _wrap_pi(np.stack((e0, e1, e2), axis=-1)), singular  # (-pi, pi]: arctan2 alone can return -pi


def _toward_box(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The 360-degree-periodic image of ``a`` that lies closest to the interval ``[lo, hi]``."""
    centre = 0.5 * (lo + hi)
    return centre + np.mod(a - centre + 180.0, 360.0) - 180.0


def _excess(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance outside ``[lo, hi]``: positive above ``hi``, negative below ``lo``, zero inside."""
    return np.maximum(a - hi, 0.0) + np.minimum(a - lo, 0.0)


def _singular_fit(outer: float, kappa: float, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    """Best member of the singular family ``(outer - kappa * t, middle, t)`` for the box ``lo/hi [3]``.

    Returns ``(outer angle, inner angle)`` with the smallest total excursion outside the box, preferring the smallest
    inner angle (twist) among equally good members.
    """
    best: tuple[float, float, float, float] | None = None
    for shift in (0.0, -360.0, 360.0):
        base = outer + shift
        t_a, t_b = kappa * (base - hi[0]), kappa * (base - lo[0])
        t_lo, t_hi = max(min(t_a, t_b), lo[2]), min(max(t_a, t_b), hi[2])
        if t_lo <= t_hi:
            t, cost = min(max(0.0, t_lo), t_hi), 0.0
        else:  # no member satisfies both ranges: keep the inner angle legal and let the outer angle carry the excess
            t = float(hi[2]) if min(t_a, t_b) > hi[2] else float(lo[2])
            cost = abs(float(_excess(np.float64(base - kappa * t), lo[0], hi[0])))
        cand = (cost, abs(t), base - kappa * t, t)
        if best is None or cand[:2] < best[:2]:
            best = cand
    assert best is not None
    return best[2], best[3]


def _joint_index(joint: str) -> int:
    if joint not in JOINT_INDEX:
        raise ValueError(f"unknown joint {joint!r}; expected one of {', '.join(ANGLE_NAMES)}")
    if joint in END_JOINTS:
        raise ValueError(f"{joint!r} is an end effector and carries no rotation")
    return JOINT_INDEX[joint]


def _check_pose_array(quat: Any) -> np.ndarray:
    q = _unit64(quat)
    if q.shape[-2:] != (NUM_JOINTS, 4):
        raise ValueError(f"expected joint quaternions of shape [..., {NUM_JOINTS}, 4], got {q.shape}")
    return q


# ------------------------------------------------------------------------------------------------------ single joints
def to_quat(joint: str, **angles_deg: float) -> np.ndarray:
    """Local quaternion of ``joint`` for anatomical angles in degrees (omitted angles are 0).

    ``to_quat("l_shoulder", flexion=90)`` points the left arm straight forward. Valid keywords are
    ``ANGLE_NAMES[joint]``. Values may be arrays that broadcast against each other, giving ``float32[..., 4]``;
    scalars give ``float32[4]``. The result is unit length with ``w >= 0``.
    """
    j = _joint_index(joint)
    slots = SLOT_NAMES[j]
    unknown = sorted(set(angles_deg) - set(ANGLE_NAMES[joint]))
    if unknown:
        raise ValueError(f"{joint!r} has no angle(s) {unknown}; valid: {list(ANGLE_NAMES[joint])}")
    values = {name: np.asarray(v, dtype=np.float64) for name, v in angles_deg.items()}
    for name, v in values.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{joint}.{name} must be finite")
    shape = np.broadcast_shapes(*(v.shape for v in values.values())) if values else ()
    euler = np.zeros(shape + (3,), dtype=np.float64)
    for name, v in values.items():
        slot = slots.index(name)
        euler[..., slot] = np.radians(v) * _MAIN.sign[j, slot]
    q = _compose(euler[..., None, :], np.array([j], dtype=np.intp), _MAIN)[..., 0, :]
    q = np.where(q[..., :1] < 0.0, -q, q)
    return q.astype(np.float32)


def from_quat(joint: str, q: Any) -> dict[str, float]:
    """Anatomical angles in degrees of one local quaternion ``q`` (``[4]``, any sign, need not be normalised).

    Returns ``{angle name: degrees}`` for every name in ``ANGLE_NAMES[joint]``, each in (-180, 180]. The inverse of
    :func:`to_quat` under the branch and singularity rules of the module docstring: of the two equivalent angle sets
    the one with the smaller twist / rotation is returned, and at a singular configuration (middle angle +-90:
    shoulder or hip flexion +-90, trunk lateral +-90, ...) the twist / rotation is returned as 0.

    Joints with fewer than three anatomical angles cannot represent every rotation. The part they cannot represent is
    dropped silently; :func:`residual_deg` measures it.
    """
    j = _joint_index(joint)
    quat = _unit64(q)
    if quat.shape != (4,):
        raise ValueError(f"from_quat expects one quaternion of shape [4], got {quat.shape}")
    idx = np.array([j], dtype=np.intp)
    euler, _ = _decompose(quat[None, :], idx, _MAIN)
    deg = _wrap_deg(np.degrees(euler[0]) * _MAIN.sign[j])
    slots = SLOT_NAMES[j]
    return {name: float(deg[slots.index(name)]) + 0.0 for name in ANGLE_NAMES[joint]}


def residual_deg(joint: str, q: Any) -> float:
    """Rotation angle in degrees between ``q`` and its best anatomical description ``to_quat(joint, **from_quat(..))``.

    Zero (up to float noise) when the joint's anatomical angles describe ``q`` exactly; positive when ``q`` uses a
    degree of freedom the joint does not have (for example a knee that is bent sideways).
    """
    angles = from_quat(joint, q)
    return float(_geodesic_deg(_unit64(q), _unit64(to_quat(joint, **angles))))


# -------------------------------------------------------------------------------------------------------- whole poses
def decompose_pose(
    quat: Any, lo: np.ndarray | None = None, hi: np.ndarray | None = None, *, flexion_first: bool = False
) -> np.ndarray:
    """Slot angles in degrees of every joint: ``quat [..., NUM_JOINTS, 4]`` -> ``float64 [..., NUM_JOINTS, 3]``.

    ``result[..., j, s]`` is the angle named ``SLOT_NAMES[j][s]``, with its anatomical sign (residual slots: plain
    right-handed degrees about their axis). End joints give zeros.

    Without a box this is the canonical solution, identical to :func:`from_quat` joint by joint.

    With a box ``lo`` / ``hi`` (degrees, finite, ``[NUM_JOINTS, 3]`` in the same layout) the result is, for every
    joint, the angle triple with the smallest total excursion outside the box among *all* triples that describe the
    same rotation: the two branches, their 360-degree-periodic images and, at a singular configuration, the whole
    one-parameter family (smallest twist among equally good members). The canonical solution wins ties. This is what a
    range-of-motion check needs: a rotation is inside the limits when some description of it is.

    ``flexion_first=True`` reads shoulders and hips in the other factor order,
    ``R_x(-flexion) * R_z(+-abduction) * R_y(+-rotation)`` (abduction left +, right -), and leaves every other joint
    as it is. The result keeps the same layout and names. Both orders agree with :func:`to_quat` whenever flexion or
    abduction is zero, i.e. on the planes in which clinical ranges are measured; they differ for combined movements.
    This order is singular for a limb pointing straight sideways (abduction +-90) and well behaved for a limb pointing
    forward, exactly where the normative order is singular, and its abduction is the limb's deviation from the
    sagittal plane ("horizontal abduction" of a flexed limb). It exists for range-of-motion checks; it is **not** the
    authoring definition and :func:`to_quat` / :func:`from_quat` never use it.
    """
    chart = _FLEXION_FIRST if flexion_first else _MAIN
    q = _check_pose_array(quat)
    euler, singular = _decompose(q, _ALL, chart)
    deg = _wrap_deg(np.degrees(euler) * chart.sign)  # anatomical sign, each angle in (-180, 180]
    deg[..., ~_ARTICULATED, :] = 0.0
    if lo is None and hi is None:
        return np.take_along_axis(deg, np.broadcast_to(chart.inverse, deg.shape), axis=-1) + 0.0
    if lo is None or hi is None:
        raise ValueError("lo and hi must be given together")
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if lo.shape != (NUM_JOINTS, 3) or hi.shape != (NUM_JOINTS, 3) or not np.all(np.isfinite(lo) & np.isfinite(hi)):
        raise ValueError(f"lo and hi must be finite arrays of shape [{NUM_JOINTS}, 3]")
    if np.any(lo > hi):
        raise ValueError("lo must not exceed hi")
    lo = np.take_along_axis(lo, chart.column, axis=-1)  # public layout -> slot order of this chart
    hi = np.take_along_axis(hi, chart.column, axis=-1)
    can = _toward_box(deg, lo, hi)
    alt = _toward_box(np.stack((deg[..., 0] + 180.0, 180.0 - deg[..., 1], deg[..., 2] + 180.0), axis=-1), lo, hi)
    cost_can = np.abs(_excess(can, lo, hi)).sum(axis=-1)
    cost_alt = np.abs(_excess(alt, lo, hi)).sum(axis=-1)
    out = np.where(((cost_alt < cost_can - 1e-9) & ~singular)[..., None], alt, can)
    out[..., ~_ARTICULATED, :] = 0.0
    # Singular joints: redistribute between the outer and inner angle along the family (rare, so a plain loop).
    todo = singular & _ARTICULATED & (cost_can > 0.0)
    for where in np.argwhere(todo):
        j = int(where[-1])
        lead = tuple(int(v) for v in where[:-1])
        # e0 + parity * sign(sin e1) * e2 is invariant along the family; expressed with the anatomical slot signs:
        kappa = chart.sign[j, 0] * chart.sign[j, 2] * chart.parity[j] * (1.0 if euler[lead + (j, 1)] >= 0.0 else -1.0)
        outer, inner = _singular_fit(float(deg[lead + (j, 0)]), kappa, lo[j], hi[j])
        out[lead + (j, 0)] = outer
        out[lead + (j, 2)] = inner
    return np.take_along_axis(out, np.broadcast_to(chart.inverse, out.shape), axis=-1)


def compose_pose(angles_deg: Any, *, flexion_first: bool = False) -> np.ndarray:
    """Inverse of :func:`decompose_pose`: slot angles ``[..., NUM_JOINTS, 3]`` (degrees) -> ``float32 [..., NUM_JOINTS, 4]``.

    ``flexion_first`` must match the call that produced the angles. End joints get the identity. Quaternions are unit
    length with ``w >= 0``.
    """
    chart = _FLEXION_FIRST if flexion_first else _MAIN
    a = np.asarray(angles_deg, dtype=np.float64)
    if a.shape[-2:] != (NUM_JOINTS, 3):
        raise ValueError(f"expected slot angles of shape [..., {NUM_JOINTS}, 3], got {a.shape}")
    a = np.take_along_axis(a, np.broadcast_to(chart.column, a.shape), axis=-1)
    q = _compose(np.radians(a) * chart.sign, _ALL, chart)
    q = np.where(q[..., :1] < 0.0, -q, q)
    q[..., ~_ARTICULATED, :] = (1.0, 0.0, 0.0, 0.0)
    return q.astype(np.float32)


# -------------------------------------------------------------------------------------------------------------- specs
def pose_from_spec(spec: Mapping[str, Mapping[str, Any]], base: Pose | None = None) -> Pose:
    """Build a :class:`Pose` from the sparse authored form used in exercise files.

    ``spec`` maps joint names to either anatomical angles in degrees (``{"flexion": 90, "abduction": 20}``, omitted
    angles are 0) or a raw quaternion (``{"q": [w, x, y, z]}``, normalised on load). Joints that are not listed keep
    the rotation of ``base`` (rest pose when ``base`` is ``None``); a listed joint is replaced as a whole, it is not
    added on top of ``base``. ``base`` is not modified.
    """
    pose = base.copy() if base is not None else Pose.rest()
    pose.quat = np.array(pose.quat, dtype=np.float32)
    for joint, entry in spec.items():
        j = _joint_index(joint)
        if not isinstance(entry, Mapping):
            raise ValueError(f"{joint!r}: expected a mapping of angles or {{'q': [w, x, y, z]}}, got {type(entry).__name__}")
        if "q" in entry:
            if len(entry) != 1:
                raise ValueError(f"{joint!r}: 'q' cannot be combined with anatomical angles")
            q = _unit64(entry["q"])
            if q.shape != (4,):
                raise ValueError(f"{joint!r}: 'q' must hold exactly four numbers")
            pose.quat[j] = q.astype(np.float32)
        else:
            pose.quat[j] = to_quat(joint, **entry)
    return pose


def spec_from_pose(pose: Pose, tol_deg: float = 0.25, *, decimals: int = 3) -> dict[str, dict[str, Any]]:
    """The sparse authored form of ``pose`` (inverse of :func:`pose_from_spec`).

    * Joints whose rotation is within ``tol_deg`` of the identity are omitted (end joints always are).
    * A joint is written as anatomical angles, rounded to ``decimals`` places with zero angles left out, when those
      angles reproduce its quaternion within ``tol_deg``; if rounding alone breaks that, full-precision angles are
      written.
    * Otherwise (the rotation uses a degree of freedom the joint does not have) it is written as
      ``{"q": [w, x, y, z]}`` with ``w >= 0``.

    Joints appear in skeleton order, angles in ``ANGLE_NAMES`` order.
    """
    quat = _check_pose_array(pose.quat)
    if quat.shape != (NUM_JOINTS, 4):
        raise ValueError("spec_from_pose expects a single pose")
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    angles = decompose_pose(quat)
    spec: dict[str, dict[str, Any]] = {}
    for joint, names in ANGLE_NAMES.items():
        j = JOINT_INDEX[joint]
        if float(_geodesic_deg(quat[j], identity)) <= tol_deg:
            continue
        slots = SLOT_NAMES[j]
        exact = {name: float(angles[j, slots.index(name)]) for name in names}
        rounded = {name: round(v, decimals) + 0.0 for name, v in exact.items()}
        entry: dict[str, Any] | None = None
        for candidate in (rounded, exact):
            sparse = {name: v for name, v in candidate.items() if v != 0.0}
            if sparse and float(_geodesic_deg(quat[j], _unit64(to_quat(joint, **sparse)))) <= tol_deg:
                entry = sparse
                break
        if entry is None:
            _log.debug("%s is not expressible in anatomical angles within %.3g deg; writing a quaternion", joint, tol_deg)
            q = quat[j] if quat[j, 0] >= 0.0 else -quat[j]
            entry = {"q": [round(float(v), 8) + 0.0 for v in q]}
        spec[joint] = entry
    return spec


def mirror_spec(spec: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Left/right mirror image of an authored spec (a new dict; the input is not modified).

    ``l_*`` and ``r_*`` joints swap names and keep their numbers (the anatomical definitions are side-aware), midline
    joints negate ``lateral`` and ``twist``, and raw quaternions map ``(w, x, y, z) -> (w, x, -y, -z)``.
    ``pose_from_spec(mirror_spec(s))`` equals ``mirror_pose(pose_from_spec(s))``.
    """
    out: dict[str, dict[str, Any]] = {}
    for joint, entry in spec.items():
        _joint_index(joint)
        target = _swap_side(joint)
        if target in out:
            raise ValueError(f"spec lists joint {target!r} twice after mirroring")
        if "q" in entry:
            w, x, y, z = (float(v) for v in entry["q"])
            mirrored: dict[str, Any] = {k: v for k, v in entry.items() if k != "q"}
            mirrored["q"] = [w, x, -y + 0.0, -z + 0.0]
        elif _side_of(joint):
            mirrored = dict(entry)
        else:
            mirrored = {k: (-v + 0.0 if k in MIDLINE_ODD_ANGLES else v) for k, v in entry.items()}
        out[target] = mirrored
    return out


__all__ = [
    "ANGLE_NAMES", "SLOT_NAMES", "MIDLINE_ODD_ANGLES", "to_quat", "from_quat", "residual_deg", "decompose_pose",
    "compose_pose", "pose_from_spec", "spec_from_pose", "mirror_spec",
]
