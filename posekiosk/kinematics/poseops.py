"""Pose-level helpers of the canonical skeleton: mirroring, interpolation, distances, bone-direction posing, segments.

Built on :mod:`posekiosk.core.rot`. Conventions are those of docs/ARCHITECTURE.md sections 4-5: quaternions ``(w, x, y, z)``
float32, one local rotation per joint, body frame B with +X = the person's left, +Y = up, +Z = forward. Angles are
radians throughout this module. End joints (``head_top``, hand tips, toes) carry no rotation: their quaternions are
ignored by the comparisons here.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..core.rot import (
    q_from_axis_angle,
    q_from_two_vectors,
    q_identity,
    q_mirror_x,
    qconj,
    qmul,
    qnormalize,
    qrot,
    qslerp,
    swing_twist,
)
from ..core.skeleton_def import (
    END_JOINTS,
    JOINT_INDEX,
    JOINT_MIRROR,
    JOINT_NAMES,
    JOINT_PARENT,
    JOINT_REST_OFFSET,
    NUM_JOINTS,
    NUM_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_PARENT,
)
from ..core.types import Pose

_log = logging.getLogger(__name__)

_ARTICULATED = np.array([n not in END_JOINTS for n in JOINT_NAMES], dtype=bool)
_MIRROR = np.array(JOINT_MIRROR, dtype=np.intp)


def _build_bones() -> tuple[dict[str, str], np.ndarray]:
    child_of: dict[str, str] = {}
    axis = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    for j, joint in enumerate(JOINT_NAMES):
        children = [c for c, p in enumerate(JOINT_PARENT) if p == j]
        if not children:
            continue
        # Where a joint branches (pelvis, chest) the outgoing bone is the one that continues the trunk.
        midline = [c for c in children if JOINT_NAMES[c][:2] not in ("l_", "r_")]
        child = (midline or children)[0]
        child_of[joint] = JOINT_NAMES[child]
        axis[j] = JOINT_REST_OFFSET[child] / np.linalg.norm(JOINT_REST_OFFSET[child])
    return child_of, axis


#: joint name -> the child joint its *outgoing bone* leads to (``"l_shoulder" -> "l_elbow"`` is the upper arm,
#: ``"pelvis" -> "spine"`` and ``"chest" -> "neck"`` continue the trunk). End joints have no outgoing bone.
BONE_CHILD: dict[str, str]
#: float32[NUM_JOINTS, 3] unit direction of each joint's outgoing bone in the joint's own rest frame (zeros for ends).
BONE_AXIS: np.ndarray
BONE_CHILD, BONE_AXIS = _build_bones()


def _quats(pose: Pose | np.ndarray) -> np.ndarray:
    q = np.asarray(pose.quat if isinstance(pose, Pose) else pose, dtype=np.float32)
    if q.shape[-2:] != (NUM_JOINTS, 4):
        raise ValueError(f"expected joint quaternions of shape [..., {NUM_JOINTS}, 4], got {q.shape}")
    return q


def _joint_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-joint rotation angle between quaternion arrays, float64, accurate down to float32 noise."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    w = np.abs(np.sum(a * b, axis=-1))
    # |vector part| of conj(a) * b: aw*bv - bw*av - av x bv
    v = a[..., :1] * b[..., 1:] - b[..., :1] * a[..., 1:] - np.cross(a[..., 1:], b[..., 1:])
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), w)


# ---------------------------------------------------------------------------------------------------------- mirroring
def mirror_pose(pose: Pose) -> Pose:
    """Mirror image of ``pose`` across the sagittal plane: swap ``l_*`` / ``r_*`` joints and map every quaternion
    ``(w, x, y, z) -> (w, x, -y, -z)``. Applying it twice returns the original pose exactly."""
    return Pose(np.ascontiguousarray(q_mirror_x(_quats(pose)[..., _MIRROR, :]), dtype=np.float32))


# ------------------------------------------------------------------------------------------- interpolation, distance
def interpolate(pose_a: Pose | np.ndarray, pose_b: Pose | np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """Per-joint spherical interpolation from ``pose_a`` (``t = 0``) to ``pose_b`` (``t = 1``) along the shorter arc.

    ``t`` may be a scalar, giving ``float32[NUM_JOINTS, 4]``, or an array of any shape ``[...]``, giving
    ``float32[..., NUM_JOINTS, 4]`` (a whole movement path in one call, ready for forward kinematics). Values outside
    ``[0, 1]`` extrapolate along the same arc. Poses may also be passed as raw quaternion arrays.
    """
    a = _quats(pose_a)
    b = _quats(pose_b)
    t = np.asarray(t, dtype=np.float32)
    return qslerp(a, b, t[..., None]).astype(np.float32)


def pose_distance(pose_a: Pose | np.ndarray, pose_b: Pose | np.ndarray) -> np.ndarray:
    """Per-joint geodesic angle in radians between two poses: ``float32[..., NUM_JOINTS]``, each in ``[0, pi]``.

    The angle of the rotation that takes joint ``j`` of ``pose_a`` to joint ``j`` of ``pose_b``, both local. End
    joints report 0. Leading batch dimensions broadcast.
    """
    ang = _joint_angles(_quats(pose_a), _quats(pose_b))
    return np.where(_ARTICULATED, ang, 0.0).astype(np.float32)


def is_identity_pose(pose: Pose | np.ndarray, tol: float = 1e-4) -> bool:
    """True when every articulated joint is within ``tol`` radians of its rest rotation (end joints are ignored)."""
    q = _quats(pose)
    return bool(np.all(pose_distance(q, q_identity(q.shape[:-1])) <= tol))


# ------------------------------------------------------------------------------------------------ direction-based IK
def pose_from_directions(
    directions_b: Mapping[str, Any],
    base: Pose | None = None,
    twist: Mapping[str, float] | None = None,
) -> Pose:
    """Pose whose bones point along requested **body-frame** directions.

    ``directions_b`` maps a joint name to the direction (any non-zero length, body frame B) its outgoing bone must
    take: ``"l_shoulder"`` sets the upper arm, ``"l_elbow"`` the forearm, ``"l_wrist"`` the hand, ``"l_hip"`` the thigh,
    ``"l_knee"`` the shin, ``"l_ankle"`` the foot (ankle to ball), ``"l_clavicle"`` the collar bone,
    ``"pelvis"`` / ``"spine"`` / ``"chest"`` / ``"neck"`` / ``"head"`` the trunk, neck and head bones (see
    :data:`BONE_CHILD`).

    The tree is walked from the root. At each requested joint the target is expressed in the *current* parent frame
    (which already includes every change made higher up) and the joint becomes ``swing * twist``: ``swing`` is the
    shortest-arc rotation from the rest bone axis to that target and ``twist`` is the rotation about the bone axis the
    joint had in ``base`` (swing-twist decomposition), so axial rotation survives re-posing. ``twist`` overrides it:
    ``{joint: angle}`` in radians, right-handed about the bone axis pointing from the joint to its child; it may also
    name joints that are not in ``directions_b``, whose swing is then kept.

    Joints named in neither mapping keep their local rotation bit for bit, so bones further down a chain follow their
    parent unless they are requested too. ``base`` (rest pose when ``None``) is not modified. A target exactly
    opposite to the rest axis has no unique shortest arc; a deterministic perpendicular axis is used.
    """
    pose = base.copy() if base is not None else Pose.rest()
    quat = np.array(_quats(pose), dtype=np.float32)
    if quat.shape != (NUM_JOINTS, 4):
        raise ValueError("pose_from_directions works on a single pose")

    def index(name: str) -> int:
        if name not in JOINT_INDEX:
            raise ValueError(f"unknown joint {name!r}")
        if name not in BONE_CHILD:
            raise ValueError(f"{name!r} is an end effector and has no outgoing bone")
        return JOINT_INDEX[name]

    targets: dict[int, np.ndarray] = {}
    for name, direction in directions_b.items():
        d = np.asarray(direction, dtype=np.float64)
        norm = float(np.linalg.norm(d)) if d.shape == (3,) and np.all(np.isfinite(d)) else 0.0
        if norm < 1e-9:
            raise ValueError(f"direction for {name!r} must be a finite, non-zero 3-vector")
        targets[index(name)] = (d / norm).astype(np.float32)
    twists: dict[int, float] = {}
    for name, angle in (twist or {}).items():
        if not np.isfinite(angle):
            raise ValueError(f"twist for {name!r} must be finite")
        twists[index(name)] = float(angle)

    world = np.empty((NUM_JOINTS, 4), dtype=np.float32)
    for j in range(NUM_JOINTS):  # parents always precede children in the joint table
        p = JOINT_PARENT[j]
        if j in targets or j in twists:
            axis = BONE_AXIS[j]
            swing, tw = swing_twist(quat[j], axis)
            if j in twists:
                tw = q_from_axis_angle(axis, twists[j])
            if j in targets:
                target_parent = targets[j] if p < 0 else qrot(qconj(world[p]), targets[j])
                swing = q_from_two_vectors(axis, target_parent)
            quat[j] = qnormalize(qmul(swing, tw))
        world[j] = quat[j] if p < 0 else qmul(world[p], quat[j])
    pose.quat = quat
    return pose


# ----------------------------------------------------------------------------------------------------------- segments
def _segment_vectors(landmarks: np.ndarray) -> np.ndarray:
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.ndim < 2 or lm.shape[-2] != NUM_LANDMARKS:
        raise ValueError(f"expected landmarks of shape [..., {NUM_LANDMARKS}, D], got {lm.shape}")
    return lm[..., SEGMENT_CHILD, :] - lm[..., SEGMENT_PARENT, :]


def segment_directions(landmarks: np.ndarray) -> np.ndarray:
    """Unit vectors of the canonical segments (parent landmark -> child landmark).

    ``landmarks [..., NUM_LANDMARKS, 3]`` -> ``float32[..., NUM_SEGMENTS, 3]`` in the frame of the input. A segment of
    zero length has no direction and yields the zero vector. 2-D landmarks (image points) work the same way.
    """
    v = _segment_vectors(landmarks)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9), 0.0).astype(np.float32)


def segment_lengths(landmarks: np.ndarray) -> np.ndarray:
    """Lengths of the canonical segments: ``landmarks [..., NUM_LANDMARKS, D]`` -> ``float32[..., NUM_SEGMENTS]``."""
    return np.linalg.norm(_segment_vectors(landmarks), axis=-1).astype(np.float32)


__all__ = [
    "BONE_CHILD", "BONE_AXIS", "mirror_pose", "interpolate", "pose_distance", "is_identity_pose",
    "pose_from_directions", "segment_directions", "segment_lengths",
]
