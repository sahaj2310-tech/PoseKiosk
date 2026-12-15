"""Synthetic observations with known ground truth.

Used by the property tests of the scoring stack and by the synthetic engine source: a pose of the canonical skeleton is
placed on the floor, viewed through a camera model, and turned into the same ``Observation`` a pose network would give.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..core.camera import CameraModel
from ..core.rot import rot_y
from ..core.skeleton_def import LANDMARK_INDEX, NUM_BASE_LANDMARKS, NUM_LANDMARKS
from ..core.types import BodyScale, Observation
from ..kinematics.fk import fill_derived_observation, pose_landmarks


def world_landmarks(quat: np.ndarray, scale: BodyScale | None, root_w: np.ndarray, heading: float) -> np.ndarray:
    """Grounded landmarks of a pose in the world frame: ``[NUM_LANDMARKS, 3]``."""
    lm_b, _ = pose_landmarks(quat, scale)
    return lm_b @ rot_y(heading).T + np.asarray(root_w, dtype=np.float32)


def synth_observation(
    quat: np.ndarray,
    scale: BodyScale | None,
    camera: CameraModel,
    root_w: np.ndarray,
    heading: float = 0.0,
    noise_px: float = 0.0,
    sigma_px: float = 6.0,
    conf: float = 1.0,
    drop: Iterable[str] = (),
    rng: np.random.Generator | None = None,
    frame_id: int = 0,
    t_capture_ns: int = 0,
    with_depth: bool = False,
) -> Observation:
    """Project a pose into the camera and return it as an ``Observation``.

    Args:
        quat: float32[NUM_JOINTS, 4] local joint rotations.
        scale: the synthetic person's body scale (None = unit stature).
        root_w: floor point below the pelvis in the world frame.
        heading: radians, 0 = facing the kiosk.
        noise_px: standard deviation of Gaussian pixel noise added to every base landmark.
        sigma_px: the localisation uncertainty reported in the observation (what a perception layer would claim).
        conf: confidence assigned to visible landmarks.
        drop: landmark names to mark as not observed (confidence 0).
    """
    world = world_landmarks(quat, scale, root_w, heading)
    uv, depth = camera.project(world)
    obs = Observation.empty()
    obs.xy[:] = uv
    obs.conf[:NUM_BASE_LANDMARKS] = conf
    obs.sigma_px[:] = sigma_px
    if noise_px > 0.0:
        rng = rng or np.random.default_rng(0)
        obs.xy[:NUM_BASE_LANDMARKS] += rng.normal(0.0, noise_px, size=(NUM_BASE_LANDMARKS, 2)).astype(np.float32)
    behind = depth[:NUM_BASE_LANDMARKS] <= 0.05
    obs.conf[:NUM_BASE_LANDMARKS][behind] = 0.0
    for name in drop:
        idx = LANDMARK_INDEX[name]
        if idx < NUM_BASE_LANDMARKS:
            obs.conf[idx] = 0.0
    visible = obs.conf[:NUM_BASE_LANDMARKS] > 0
    if np.any(visible):
        pts = obs.xy[:NUM_BASE_LANDMARKS][visible]
        obs.bbox[:] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    obs.frame_id = frame_id
    obs.t_capture_ns = t_capture_ns
    if with_depth:
        # Relative depth as a 3D pose network reports it: metres, + = farther from the camera, zero at the hip centre.
        hip_depth = 0.5 * (depth[LANDMARK_INDEX["l_hip"]] + depth[LANDMARK_INDEX["r_hip"]])
        obs.z_rel = (depth - hip_depth).astype(np.float32)
    fill_derived_observation(obs)
    assert obs.xy.shape == (NUM_LANDMARKS, 2)
    return obs


__all__ = ["world_landmarks", "synth_observation"]
