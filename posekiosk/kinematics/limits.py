"""Anatomical range-of-motion limits for the canonical skeleton, in the vocabulary of :mod:`posekiosk.kinematics.anatomy`.

A table gives ``(min, max)`` in **degrees** for every anatomical angle of every articulated joint; on top of it:

* :func:`limit_violations` - which angles are outside their range and by how much;
* :func:`clamp_pose` - the nearest pose inside the limits (angle by angle), leaving in-range joints untouched;
* :func:`soft_limit_cost` - a smooth penalty for optimisers (inverse kinematics, pose fitting).

Model
-----
Each joint is a box in its own anatomical angles. Degrees of freedom a joint does not have (the ``residual_*`` slots of
``anatomy.SLOT_NAMES``: a knee bending sideways, an elbow's carrying axis, ...) are locked to 0.

Anatomical angles are not unique: every rotation has two angle triples, each 360-degree periodic, and a whole family
at a singular configuration (see :mod:`posekiosk.kinematics.anatomy`). A rotation counts as inside the limits when *some*
description of it is; all functions here therefore evaluate the description that lies closest to the box
(``anatomy.decompose_pose(quat, lo, hi)``). Excursions below :data:`NOISE_DEG` are float noise and are ignored.

Sources and their status
------------------------
Tags: ``[V]`` checked against the primary source by the project's research notes (research/notes/R9_exercise_specs.md
section 4.2 and R10_pose_authoring_ik.md section 4.2; the numbers below are copied from those notes, not re-checked
here); ``[R]`` recalled textbook value that nobody on the project has verified against the primary source;
``[I]`` inferred here, with the reason given.

* AAOS - American Academy of Orthopaedic Surgeons, "Joint Motion: Method of Measuring and Recording" (1965), the
  classic goniometry norms as tabulated in Norkin & White, "Measurement of Joint Motion: A Guide to Goniometry". [R]
* DSHS - Washington State DSHS Range of Joint Motion Evaluation Chart 13-585A (rev. 03/2014). [V]
* VA - 38 CFR 4.71a, Note (2) to the spine rating formula. [V]
* CDC - Normal Joint Range of Motion Study (Soucie et al., Haemophilia): passive goniometry, age-by-sex means for
  ages 9-69. [V]
* Troke - Troke et al. 2005, lumbar spine, 405 people aged 16-90. [V]
* Neumann - Neumann, "Kinesiology of the Musculoskeletal System": sternoclavicular and segmental spine ranges. [R]

The table is deliberately **permissive** (upper end of the published values): it is meant to stop a mannequin from
taking impossible poses, not to describe a comfortable or safe target. Safe exercise ceilings are a separate layer
(R9 section 5). Every function accepts a replacement table through ``limits=``.

Shoulders and hips: two readings of the same table
-------------------------------------------------
Clinical ranges are measured in single planes, and there the meaning of the numbers is unambiguous. For a combined
movement the value of "abduction" depends on the order of the factors. The normative order of the anatomy module,
``R_z(abduction) * R_x(-flexion) * R_y(rotation)``, is a longitude / latitude / spin chart whose pole is the limb
pointing straight forward or back: there abduction (the angle of the limb's shadow on the frontal plane) and rotation
both become large and nearly cancel, so an ordinary pose such as "thigh horizontal, knee a little outward" reads as
abduction -79, rotation -84. The other order, ``R_x(-flexion) * R_z(abduction) * R_y(rotation)``
(``decompose_pose(flexion_first=True)``), is regular there - its abduction is the limb's deviation from the sagittal
plane, the clinical "horizontal abduction" of a flexed limb - and singular for a limb pointing straight sideways,
where the normative order is regular. Both orders coincide on the two measurement planes.

A shoulder or hip rotation is therefore tested against the same table in **both** orders and counts as inside the
limits when either reading is; violations and clamping use the reading with the smaller total excursion (the
normative one on ties). The angle names reported are the same in both readings.

What a per-angle box still cannot do (R10 sections 4.1 and 4.3 propose a direction-dependent "star cone" for a later
version): it admits some combinations no body reaches, because each angle is limited independently of the others
and the axial rotation range does not depend on where the limb points. Two consequences are pinned by tests so that
nobody mistakes them for bugs. A hanging arm may be rotated by any amount, because "rotation 102" is the same
rotation as "abduction 180, flexion 180, rotation -78" and each of those is inside its own range. And with a limb
pointing exactly forward, where abduction and rotation are one spin, the two ranges add up. Treat shoulder and hip
limits as a plausibility prior rather than as anatomy; ``clamp_pose(..., joints=...)`` restricts hard clamping to
chosen joints.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import numpy as np

from ..core.skeleton_def import JOINT_INDEX, JOINT_NAMES, NUM_JOINTS
from ..core.types import Pose
from .anatomy import ANGLE_NAMES, SLOT_NAMES, compose_pose, decompose_pose

_log = logging.getLogger(__name__)

Range = tuple[float, float]
LimitTable = Mapping[str, Mapping[str, Range]]

#: Excursions smaller than this many degrees are float32 noise, not violations.
NOISE_DEG = 1e-3

# ---------------------------------------------------------------------------------------------------- midline joints
# Sign reminder: flexion + = bend forward (so extension is the negative end); lateral and twist are symmetric.
_MIDLINE_LIMITS: dict[str, dict[str, Range]] = {
    # The pelvis is the root: its rotation is the orientation of the pelvis in the body frame, produced physically by
    # the hips over planted feet. Ranges mirror hip motion [I]: forward tilt up to hip flexion 135 (CDC [V]), backward
    # 30 (AAOS [R], DSHS [V]); sideways tilt and turning 45 (hip abduction / rotation, AAOS [R]).
    "pelvis": {"flexion": (-30.0, 135.0), "lateral": (-45.0, 45.0), "twist": (-45.0, 45.0)},
    # Thoracolumbar totals, shared by "spine" (lumbar pivot) and "chest" (thoracic pivot):
    #   flexion 90 (DSHS, VA [V]; AAOS 80 [R]) = 60 + 30;   extension 30 (VA [V]; DSHS 25 [V]; AAOS 25 [R]) = 20 + 10;
    #   lateral 35 each side (AAOS [R]; VA 30 [V]; DSHS 25 [V]) = 20 + 15;
    #   rotation 45 each side (AAOS [R]; VA 30 [V]) = 10 + 35.
    # Split after Troke [V]: lumbar flexion 73 -> 40 and extension 29 -> 6 across ages 16-90, lateral flexion 28 -> 14,
    # axial rotation about 7 each way at every age; the thoracic pivot takes the remainder, i.e. most of the twist.
    "spine": {"flexion": (-20.0, 60.0), "lateral": (-20.0, 20.0), "twist": (-10.0, 10.0)},
    "chest": {"flexion": (-10.0, 30.0), "lateral": (-15.0, 15.0), "twist": (-35.0, 35.0)},
    # Cervical totals, shared by "neck" (C7 pivot, lower cervical) and "head" (skull-base pivot, upper cervical):
    #   flexion 50 (DSHS [V]; AAOS, VA 45) = 35 + 15;        extension 60 (DSHS [V]; AAOS, VA 45) = 40 + 20;
    #   lateral 45 each side (DSHS, VA [V]; AAOS [R]) = 30 + 15;
    #   rotation 80 each side (DSHS, VA [V]; AAOS 60 [R]) = 40 + 40.
    # Measured means of young adults lie around these totals (R9 section 4.2: flexion 54-66, extension 66-86,
    # lateral 39-49, rotation 66-77). Split [R]: the upper cervical joints give about half of the axial rotation
    # (atlanto-axial) and roughly a quarter to a third of flexion, extension and side bending (Neumann).
    "neck": {"flexion": (-40.0, 35.0), "lateral": (-30.0, 30.0), "twist": (-40.0, 40.0)},
    "head": {"flexion": (-20.0, 15.0), "lateral": (-15.0, 15.0), "twist": (-40.0, 40.0)},
}

# ------------------------------------------------------------------------------------------- paired (left/right) joints
# Identical numbers apply to both sides because the anatomical angles are side-aware.
_SIDED_LIMITS: dict[str, dict[str, Range]] = {
    # Sternoclavicular joint (Neumann [R]): elevation about 35-45, depression about 10, protraction and retraction
    # 15-30 each. R10 section 4.3 proposes a narrower editor default (shrug 0..30, +-20); the permissive end is used.
    "clavicle": {"elevation": (-10.0, 40.0), "protraction": (-30.0, 30.0)},
    "shoulder": {
        # Flexion 180 / extension 60 (AAOS [R]); CDC mean flexion 164-172 [V]; DSHS 150 / 50 [V].
        # The upper bound continues 45 past overhead [I]: an arm that points up *and back* (hands behind the head or
        # neck) is flexion 180..225 with a natural rotation value, whereas the same direction reached "through
        # abduction" needs the rotation angle shifted by 180 (Codman's paradox). The extra range adds no new arm
        # directions - abduction 180 with extension up to 60 already reaches them.
        "flexion": (-60.0, 225.0),
        # Abduction 180 (AAOS [R]; DSHS 150 [V]). Adduction: DSHS 30 [V], no AAOS value; 45 [I] so that the arm can
        # cross the trunk, hanging or at shoulder height (the cross-body stretch E06 is about flexion 90 with
        # horizontal adduction 40, which is how the flexion-first reading sees it).
        "abduction": (-45.0, 180.0),
        # External 90 / internal 70 (AAOS [R], not verified - R10 section 4.2). Internal widened to 90 [I]: hands on
        # hips with the elbows straight out needs exactly 90 in this parametrisation.
        "rotation": (-90.0, 90.0),
    },
    # Flexion 150 (AAOS [R], DSHS [V]; CDC means 144-150 [V]); no hyperextension (CDC means -0.7..6.4 [V], ignored so
    # a straight arm is the stop). Pronation 80 (AAOS [R], DSHS [V]; CDC 77-82 [V]); supination 90 (CDC means
    # 82-91 [V]; AAOS, DSHS 80).
    "elbow": {"flexion": (0.0, 150.0), "pronation": (-90.0, 80.0)},
    # Flexion 80 / extension 70 (AAOS [R]; DSHS 60 / 60 [V]); radial deviation 20 (+), ulnar 30 (-) (AAOS [R], DSHS [V]).
    "wrist": {"flexion": (-70.0, 80.0), "deviation": (-30.0, 20.0)},
    "hip": {
        # Flexion 135 (CDC means 127-135 [V]; AAOS 120 [R]; DSHS 100 [V]); extension 30 (AAOS [R], DSHS [V]; CDC
        # means 14-21 [V]).
        "flexion": (-30.0, 135.0),
        # Abduction 45 / adduction 30 (AAOS [R]); DSHS 40 / 20 [V]. For a flexed thigh the flexion-first reading
        # applies the same numbers to its deviation from the sagittal plane, so a deep wide squat (E12, knees about
        # 35-40 degrees out) is inside while a frontal-plane split is not.
        "abduction": (-30.0, 45.0),
        # Internal 45 / external 45 (AAOS [R], not verified - R10 section 4.2).
        "rotation": (-45.0, 45.0),
    },
    # Flexion 150 (DSHS [V]; AAOS 135 [R]; CDC means 133-142 [V]): the heel-to-buttock quadriceps stretch (E11) is a
    # passive end-range position of about 145-155 (R10 section 4.3). No hyperextension.
    "knee": {"flexion": (0.0, 150.0)},
    # Dorsiflexion 20 / plantarflexion 50 (AAOS [R]; DSHS 20 / 40 [V]; CDC means 12-17 / 49-62 [V]). Dorsiflexion is
    # raised to 30 [I]: the norms are non-weight-bearing, and a loaded ankle in a squat or lunge goes further.
    # Inversion 35 / eversion 15 (AAOS [R]; DSHS 30 / 20 [V]) -> 35 / 20.
    "ankle": {"dorsiflexion": (-50.0, 30.0), "inversion": (-20.0, 35.0)},
}


def _build_default() -> dict[str, dict[str, Range]]:
    table: dict[str, dict[str, Range]] = {}
    for joint in ANGLE_NAMES:
        source = _MIDLINE_LIMITS[joint] if joint in _MIDLINE_LIMITS else _SIDED_LIMITS[joint[2:]]
        table[joint] = dict(source)
    return table


#: joint name -> anatomical angle name -> ``(min_deg, max_deg)``, for every angle in ``anatomy.ANGLE_NAMES``.
#: Read-only: the functions below use arrays built from it at import. To change a range, pass a modified deep copy
#: through their ``limits=`` argument.
JOINT_LIMITS: dict[str, dict[str, Range]] = _build_default()


def limit_arrays(limits: LimitTable | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The limit table as arrays: ``(lo, hi)``, each ``float64[NUM_JOINTS, 3]`` in degrees.

    Layout matches ``anatomy.decompose_pose``: ``lo[j, s]`` bounds the angle named ``anatomy.SLOT_NAMES[j][s]``.
    Residual slots and end joints are locked: ``lo = hi = 0``. ``limits`` replaces :data:`JOINT_LIMITS`; it must give
    a finite ``(min, max)`` with ``min <= max`` for every anatomical angle of every articulated joint and nothing else.
    """
    if limits is None:
        return _DEFAULT_LO.copy(), _DEFAULT_HI.copy()
    return _arrays_from(limits)


def _arrays_from(limits: LimitTable) -> tuple[np.ndarray, np.ndarray]:
    unknown = sorted(set(limits) - set(ANGLE_NAMES))
    if unknown:
        raise ValueError(f"limit table names joints without anatomical angles: {unknown}")
    lo = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
    hi = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
    for joint, names in ANGLE_NAMES.items():
        if joint not in limits:
            raise ValueError(f"limit table has no entry for joint {joint!r}")
        entry = limits[joint]
        if set(entry) != set(names):
            raise ValueError(f"limits for {joint!r} must cover exactly {list(names)}, got {sorted(entry)}")
        j = JOINT_INDEX[joint]
        for name in names:
            low, high = (float(v) for v in entry[name])
            if not (np.isfinite(low) and np.isfinite(high)) or low > high:
                raise ValueError(f"limits for {joint}.{name} must be finite with min <= max, got ({low}, {high})")
            if not low <= 0.0 <= high:
                _log.warning("limits for %s.%s (%g, %g) exclude the rest pose", joint, name, low, high)
            slot = SLOT_NAMES[j].index(name)
            lo[j, slot], hi[j, slot] = low, high
    return lo, hi


_DEFAULT_LO, _DEFAULT_HI = _arrays_from(JOINT_LIMITS)
#: bool[NUM_JOINTS]: shoulders and hips, the joints with a second (flexion-first) reading.
_BALL = np.array([slots == ("abduction", "flexion", "rotation") for slots in SLOT_NAMES], dtype=bool)


def _quats(pose: Pose | np.ndarray) -> np.ndarray:
    q = np.asarray(pose.quat if isinstance(pose, Pose) else pose, dtype=np.float32)
    if q.shape[-2:] != (NUM_JOINTS, 4):
        raise ValueError(f"expected joint quaternions of shape [..., {NUM_JOINTS}, 4], got {q.shape}")
    return q


def _excess(angles: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance outside ``[lo, hi]``: positive above ``hi``, negative below ``lo``, zero inside."""
    return np.maximum(angles - hi, 0.0) + np.minimum(angles - lo, 0.0)


def _evaluate(
    quat: np.ndarray, limits: LimitTable | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Best description of every joint for the limit box.

    Returns ``(angles, excess, lo, hi)``, all ``[..., NUM_JOINTS, 3]`` degrees, and ``flexion_first [..., NUM_JOINTS]``
    marking the shoulders and hips whose angles are in the flexion-first reading.
    """
    lo, hi = (_DEFAULT_LO, _DEFAULT_HI) if limits is None else _arrays_from(limits)
    angles = decompose_pose(quat, lo, hi)
    excess = _excess(angles, lo, hi)
    flexion_first = np.zeros(angles.shape[:-1], dtype=bool)
    if np.any(excess[..., _BALL, :] != 0.0):
        other = decompose_pose(quat, lo, hi, flexion_first=True)
        other_excess = _excess(other, lo, hi)
        flexion_first = _BALL & (np.abs(other_excess).sum(axis=-1) < np.abs(excess).sum(axis=-1) - 1e-9)
        angles = np.where(flexion_first[..., None], other, angles)
        excess = np.where(flexion_first[..., None], other_excess, excess)
    return angles, excess, lo, hi, flexion_first


def limit_violations(
    pose: Pose | np.ndarray, limits: LimitTable | None = None, tol_deg: float = NOISE_DEG
) -> dict[str, dict[str, float]]:
    """Angles of ``pose`` that are outside their range: ``{joint: {angle: degrees beyond the limit}}``.

    The value is signed: ``+x`` means ``x`` degrees above the maximum, ``-x`` means ``x`` degrees below the minimum.
    Only excursions larger than ``tol_deg`` are listed, so a pose inside the limits gives ``{}``. A joint that uses a
    degree of freedom it does not have reports it under ``residual_x`` / ``residual_y`` / ``residual_z`` (degrees
    away from 0). Because anatomical angles are not unique, the excursions are those of the description of each
    rotation that lies closest to the limits; for shoulders and hips that may be the flexion-first reading (see the
    module docstring), so the numbers need not match ``anatomy.from_quat`` minus the limit.
    """
    quat = _quats(pose)
    if quat.ndim != 2:
        raise ValueError("limit_violations expects a single pose")
    _, excess, _, _, _ = _evaluate(quat, limits)
    out: dict[str, dict[str, float]] = {}
    for j in np.flatnonzero(np.any(np.abs(excess) > tol_deg, axis=-1)):
        out[JOINT_NAMES[j]] = {
            SLOT_NAMES[j][s]: float(excess[j, s]) for s in range(3) if abs(excess[j, s]) > tol_deg
        }
    return out


def clamp_pose(
    pose: Pose,
    limits: LimitTable | None = None,
    *,
    joints: Iterable[str] | None = None,
    tol_deg: float = NOISE_DEG,
) -> Pose:
    """Copy of ``pose`` with every out-of-range anatomical angle moved to its nearest limit.

    Joints whose angles are all within ``tol_deg`` of their ranges keep their quaternion bit for bit, so a pose inside
    the limits is returned unchanged and clamping twice equals clamping once. A violating joint is rebuilt from its
    clamped angles (residual degrees of freedom go to 0; shoulders and hips in whichever of their two readings was
    closer to the limits); the result keeps the sign of the input quaternion. This is an angle-by-angle clamp, not a
    search for the nearest admissible rotation. ``joints`` restricts clamping to the named joints (default: all).
    ``pose`` itself is not modified.
    """
    quat = _quats(pose)
    if quat.ndim != 2:
        raise ValueError("clamp_pose expects a single pose")
    angles, excess, lo, hi, flexion_first = _evaluate(quat, limits)
    bad = np.any(np.abs(excess) > tol_deg, axis=-1)
    if joints is not None:
        selected = np.zeros(NUM_JOINTS, dtype=bool)
        for name in joints:
            if name not in ANGLE_NAMES:
                raise ValueError(f"cannot clamp {name!r}: not an articulated joint")
            selected[JOINT_INDEX[name]] = True
        bad &= selected
    out = quat.copy()
    if np.any(bad):
        clipped = np.clip(angles, lo, hi)
        fixed = compose_pose(clipped)
        if np.any(flexion_first & bad):
            fixed = np.where(flexion_first[:, None], compose_pose(clipped, flexion_first=True), fixed)
        flip = np.sum(fixed * quat, axis=-1, keepdims=True) < 0.0
        out[bad] = np.where(flip, -fixed, fixed)[bad]
    return Pose(out)


def soft_limit_cost(
    pose: Pose | np.ndarray, limits: LimitTable | None = None, margin_deg: float = 0.0
) -> float | np.ndarray:
    """Smooth range-of-motion penalty for optimisers: the sum over all angles of ``(radians beyond the limit) ** 2``.

    Zero inside the limits, continuously differentiable where an angle crosses its limit, growing quadratically
    outside. ``margin_deg`` starts the penalty that many degrees *before* each limit so a solver is steered away
    from the stops instead of resting on them. The margin never reaches past the rest position: 0 (or, for a custom
    table that excludes 0, the in-range value nearest to it) is always free, so straight knees and elbows - which sit
    exactly on a limit - cost nothing. Accepts a :class:`Pose` or raw quaternions ``[..., NUM_JOINTS, 4]``; returns a
    ``float`` for a single pose and ``float64[...]`` for a batch.
    """
    if margin_deg < 0.0:
        raise ValueError("margin_deg must be non-negative")
    quat = _quats(pose)
    angles, _, lo, hi, _ = _evaluate(quat, limits)
    anchor = np.clip(0.0, lo, hi)
    excess = _excess(angles, np.minimum(lo + margin_deg, anchor), np.maximum(hi - margin_deg, anchor))
    cost = np.sum(np.radians(excess) ** 2, axis=(-2, -1))
    return float(cost) if cost.ndim == 0 else cost


__all__ = ["NOISE_DEG", "JOINT_LIMITS", "limit_arrays", "limit_violations", "clamp_pose", "soft_limit_cost"]
