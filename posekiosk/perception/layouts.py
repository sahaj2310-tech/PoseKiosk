"""Mapping of pose-model keypoint layouts onto the canonical landmark set (docs/ARCHITECTURE.md section 5).

Each layout is a table ``canonical name -> source index`` or ``-> (index_a, index_b)`` (midpoint of two source points).
Canonical landmarks a model does not provide keep confidence 0, which the matcher treats as "not observed".
"""
from __future__ import annotations

import numpy as np

from ..core.skeleton_def import BASE_LANDMARK_NAMES, LANDMARK_INDEX, NUM_BASE_LANDMARKS
from ..core.types import Observation
from ..kinematics.fk import fill_derived_observation
from .blazepose import PoseLandmarks

#: BlazePose GHUM 33-point topology (subject's left/right).
BLAZEPOSE_NAMES: tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)

BLAZEPOSE_TO_CANONICAL: dict[str, int | tuple[int, int]] = {
    "nose": 0,
    "l_eye": 2, "r_eye": 5,
    "l_ear": 7, "r_ear": 8,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hand": (17, 19), "r_hand": (18, 20),  # midpoint of the pinky and index knuckles
    "pelvis": (23, 24),
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_big_toe": 31, "r_big_toe": 32,  # BlazePose "foot index" = tip of the foot between big and second toe
}

# Pre-computed gather tables: for every canonical base landmark, two source indices (equal when not a midpoint).
_SRC_A = np.full(NUM_BASE_LANDMARKS, -1, dtype=np.int64)
_SRC_B = np.full(NUM_BASE_LANDMARKS, -1, dtype=np.int64)
for _name, _src in BLAZEPOSE_TO_CANONICAL.items():
    _i = BASE_LANDMARK_NAMES.index(_name)
    if isinstance(_src, tuple):
        _SRC_A[_i], _SRC_B[_i] = _src
    else:
        _SRC_A[_i] = _SRC_B[_i] = _src
_HAS = _SRC_A >= 0


def blazepose_observation(pl: PoseLandmarks, width: int, height: int, frame_id: int = 0, t_capture_ns: int = 0,
                          edge_margin: float = 0.0) -> Observation:
    """Convert one BlazePose result into a canonical ``Observation``.

    Confidence = visibility x presence; landmarks outside the image (beyond ``edge_margin`` pixels) are down-weighted
    to 10 % because their positions are extrapolated. Relative depth comes from the world landmarks (metres, +farther).
    """
    obs = Observation.empty()
    a, b = _SRC_A[_HAS], _SRC_B[_HAS]
    idx = np.nonzero(_HAS)[0]
    obs.xy[idx] = 0.5 * (pl.xy[a] + pl.xy[b])
    conf = np.minimum(pl.visibility[a] * pl.presence[a], pl.visibility[b] * pl.presence[b])
    x, y = obs.xy[idx, 0], obs.xy[idx, 1]
    outside = (x < -edge_margin) | (x > width + edge_margin) | (y < -edge_margin) | (y > height + edge_margin)
    conf = np.where(outside, 0.1 * conf, conf)
    obs.conf[idx] = conf
    sig = np.where(a == b, pl.sigma_px[a], 0.5 * np.sqrt(pl.sigma_px[a] ** 2 + pl.sigma_px[b] ** 2))
    obs.sigma_px[idx] = sig
    z = np.zeros(obs.conf.shape[0], dtype=np.float32)
    z[idx] = 0.5 * (pl.world[a, 2] + pl.world[b, 2])
    obs.z_rel = z
    pts = obs.xy[idx][conf > 0.2]
    if len(pts):
        obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    obs.score = float(pl.score)
    obs.frame_id = frame_id
    obs.t_capture_ns = t_capture_ns
    return fill_derived_observation(obs)


def canonical_index(name: str) -> int:
    return LANDMARK_INDEX[name]


__all__ = ["BLAZEPOSE_NAMES", "BLAZEPOSE_TO_CANONICAL", "blazepose_observation", "canonical_index"]
