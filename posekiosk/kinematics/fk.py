"""Forward kinematics of the canonical skeleton (normative, docs/ARCHITECTURE.md section 5).

All functions broadcast over arbitrary leading batch dimensions so that a whole movement path (T samples) can be
evaluated in one call.
"""
from __future__ import annotations

import numpy as np

from ..core.rot import qmul, qrot
from ..core.skeleton_def import (
    DERIVED_PAIRS,
    FOOT_LANDMARKS,
    JOINT_PARENT,
    JOINT_REST_OFFSET,
    LANDMARK_INDEX,
    LANDMARK_JOINT,
    LANDMARK_OFFSET,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
    NUM_LANDMARKS,
)
from ..core.types import BodyScale, Observation

_PELVIS = 0
_SOLE_LANDMARKS = {
    side: np.array([LANDMARK_INDEX[n] for n in names if not n.endswith("ankle")], dtype=np.int32)
    for side, names in FOOT_LANDMARKS.items()
}
_ALL_SOLE = np.concatenate([_SOLE_LANDMARKS["l"], _SOLE_LANDMARKS["r"]])

#: A foot counts as supporting when its lowest sole landmark is within this fraction of stature of the lowest point.
SUPPORT_BAND = 0.03


def forward_kinematics(quat: np.ndarray, scale: BodyScale | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Joint positions and world rotations for local joint rotations ``quat`` of shape ``[..., NUM_JOINTS, 4]``.

    The pelvis is placed at its rest height above the body-frame origin (no grounding yet).
    Returns ``(pos [..., NUM_JOINTS, 3], rot [..., NUM_JOINTS, 4])`` in the body frame, metres.
    """
    quat = np.asarray(quat, dtype=np.float32)
    js = (scale.joint_scale if scale is not None else np.ones(NUM_JOINTS, dtype=np.float32)).astype(np.float32)
    lead = quat.shape[:-2]
    pos = np.empty(lead + (NUM_JOINTS, 3), dtype=np.float32)
    rot = np.empty(lead + (NUM_JOINTS, 4), dtype=np.float32)
    for j in range(NUM_JOINTS):  # parents always precede children in the joint table
        p = JOINT_PARENT[j]
        offset = JOINT_REST_OFFSET[j] * js[j]
        if p < 0:
            rot[..., j, :] = quat[..., j, :]
            pos[..., j, :] = offset
        else:
            rot[..., j, :] = qmul(rot[..., p, :], quat[..., j, :])
            pos[..., j, :] = pos[..., p, :] + qrot(rot[..., p, :], offset)
    return pos, rot


def landmarks_from_joints(pos: np.ndarray, rot: np.ndarray, scale: BodyScale | None = None) -> np.ndarray:
    """All canonical landmarks ``[..., NUM_LANDMARKS, 3]`` (base landmarks followed by derived midpoints)."""
    ls = (scale.landmark_scale if scale is not None else np.ones(NUM_BASE_LANDMARKS, dtype=np.float32)).astype(np.float32)
    offsets = LANDMARK_OFFSET * ls[:, None]
    if scale is not None and scale.landmark_offset is not None:
        personal = np.asarray(scale.landmark_offset, dtype=np.float32)
        offsets = np.where(np.isfinite(personal), personal, offsets)
    host_pos = pos[..., LANDMARK_JOINT, :]
    host_rot = rot[..., LANDMARK_JOINT, :]
    base = host_pos + qrot(host_rot, offsets)
    derived = 0.5 * (base[..., DERIVED_PAIRS[:, 0], :] + base[..., DERIVED_PAIRS[:, 1], :])
    return np.concatenate((base, derived), axis=-2)


def ground(landmarks: np.ndarray, stature_m: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground a figure: lowest sole landmark on the floor (Y = 0) and the pelvis above the origin (X = Z = 0).

    Returns ``(grounded landmarks, shift [..., 3] that was added, support [..., 2] bool for (left, right) foot)``.
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)
    pelvis = landmarks[..., LANDMARK_INDEX["pelvis"], :]
    low_l = landmarks[..., _SOLE_LANDMARKS["l"], 1].min(axis=-1)
    low_r = landmarks[..., _SOLE_LANDMARKS["r"], 1].min(axis=-1)
    low = np.minimum(low_l, low_r)
    shift = np.stack((-pelvis[..., 0], -low, -pelvis[..., 2]), axis=-1)
    band = SUPPORT_BAND * stature_m
    support = np.stack((low_l - low <= band, low_r - low <= band), axis=-1)
    return landmarks + shift[..., None, :], shift, support


def pose_landmarks(quat: np.ndarray, scale: BodyScale | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Grounded canonical landmarks for joint rotations ``quat [..., NUM_JOINTS, 4]``.

    Returns ``(landmarks [..., NUM_LANDMARKS, 3] in B, support [..., 2])``.
    """
    pos, rot = forward_kinematics(quat, scale)
    lm = landmarks_from_joints(pos, rot, scale)
    stature = scale.stature_m if scale is not None else 1.0
    grounded, _, support = ground(lm, stature)
    return grounded, support


def grounded_joints(quat: np.ndarray, scale: BodyScale | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grounded joint positions, joint world rotations and grounded landmarks (for rendering and IK)."""
    pos, rot = forward_kinematics(quat, scale)
    lm = landmarks_from_joints(pos, rot, scale)
    stature = scale.stature_m if scale is not None else 1.0
    grounded, shift, _ = ground(lm, stature)
    return pos + shift[..., None, :], rot, grounded


#: Confidence at or above which a landmark counts as reported when a derived midpoint is filled (the matcher's default
#: ``MatchParams.min_conf``; a pose network's landmark outside the image is down-weighted below it).
REPORTED_CONF = 0.15


def fill_derived_observation(obs: Observation, reported: float = REPORTED_CONF) -> Observation:
    """Fill derived midpoint landmarks of an observation in place (position, confidence, sigma) and return it.

    A midpoint stands for a body region (the base of the neck, the middle of the pelvis, the middle of the face) that
    is in view whenever either side of it is: when both parents are reported its confidence is the *larger* of theirs -
    the far shoulder of a side view is inferred with a low confidence while the region between the shoulders is in
    plain view, and the position uncertainty of the inferred parent is carried by the midpoint's sigma. This is what
    the compiler's visibility model assumes (docs/ARCHITECTURE.md 9.1 item 4); taking the smaller confidence made a
    side view's trunk and neck "not seen" on a real network while the planner counted them as seen. When a parent is
    not reported at all (below ``reported``: outside the image, or dropped) the midpoint's position is not known and
    it takes the smaller confidence.
    """
    a = DERIVED_PAIRS[:, 0]
    b = DERIVED_PAIRS[:, 1]
    n = NUM_BASE_LANDMARKS
    obs.xy[n:NUM_LANDMARKS] = 0.5 * (obs.xy[a] + obs.xy[b])
    ca, cb = obs.conf[a], obs.conf[b]
    both = (ca >= reported) & (cb >= reported)
    obs.conf[n:NUM_LANDMARKS] = np.where(both, np.maximum(ca, cb), np.minimum(ca, cb))
    # Standard deviation of the mean of two independent estimates.
    obs.sigma_px[n:NUM_LANDMARKS] = 0.5 * np.sqrt(obs.sigma_px[a] ** 2 + obs.sigma_px[b] ** 2)
    if obs.z_rel is not None:
        obs.z_rel[n:NUM_LANDMARKS] = 0.5 * (obs.z_rel[a] + obs.z_rel[b])
    return obs


__all__ = [
    "SUPPORT_BAND", "REPORTED_CONF", "forward_kinematics", "landmarks_from_joints", "ground", "pose_landmarks",
    "grounded_joints", "fill_derived_observation",
]
