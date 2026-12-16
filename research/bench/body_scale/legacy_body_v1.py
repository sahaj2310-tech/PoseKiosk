"""Frozen copy of the as-built body-scale estimator (``posekiosk/engine/body.py`` at commit ffafbec), for before/after runs.

Research code: this file is the *baseline* of the body-scale-v2 comparison and must not be changed. It differs from the
product file of ffafbec only in its imports (absolute instead of package-relative) and in this docstring. The original
module docstring follows verbatim:

    Per-visitor body scale from what the camera sees (the "personalised" part of the reprojection matcher).

    Stature comes from the floor locator (``posekiosk.geometry.floor.PersonLocator``). Limb and girdle lengths are learned
    per visitor: a segment's projected length, converted to metres with its camera depth, can only be *shorter* than
    the true length (foreshortening), so a robust high quantile over time (``RobustMax``) converges to the true length
    from below while outliers (mis-detections) are gated. Ratios to the default proportions at the visitor's stature
    are clamped to a plausible band and blended toward 1 by the evidence collected, so a new visitor starts with default
    proportions and is personalised within seconds of moving naturally.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, SEGMENT_CHILD, SEGMENT_INDEX, SEGMENT_PARENT
from posekiosk.core.types import BodyScale, Observation, Pose
from posekiosk.geometry.filters import RobustMax
from posekiosk.kinematics.fk import pose_landmarks

#: Measured segment -> joints whose rest offsets it scales.
SEGMENT_JOINTS: dict[str, tuple[str, ...]] = {
    "l_upper_arm": ("l_elbow",), "r_upper_arm": ("r_elbow",),
    "l_forearm": ("l_wrist", "l_hand_tip"), "r_forearm": ("r_wrist", "r_hand_tip"),
    "l_thigh": ("l_knee",), "r_thigh": ("r_knee",),
    "l_shin": ("l_ankle", "l_toe"), "r_shin": ("r_ankle", "r_toe"),
    "shoulder_line": ("l_clavicle", "l_shoulder", "r_clavicle", "r_shoulder"),
    "pelvis_line": ("l_hip", "r_hip"),
}
#: Left and right limbs share one estimate (people are close to symmetric; it doubles the evidence).
SYMMETRIC: tuple[tuple[str, str], ...] = (
    ("l_upper_arm", "r_upper_arm"), ("l_forearm", "r_forearm"), ("l_thigh", "r_thigh"), ("l_shin", "r_shin"),
)
_MEASURED = ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "shoulder_line", "pelvis_line")


@dataclass(slots=True)
class BodyParams:
    min_conf: float = 0.6
    quantile: float = 0.92
    half_life: float = 600.0  #: samples
    ratio_lo: float = 0.82
    ratio_hi: float = 1.20
    evidence_full: float = 40.0  #: effective samples for full personalisation
    change_threshold: float = 0.02  #: relative change of any length that counts as a new scale version


def _default_lengths() -> dict[str, float]:
    lm, _ = pose_landmarks(Pose.rest().quat)
    out = {}
    for name in _MEASURED:
        s = SEGMENT_INDEX[name]
        out[name] = float(np.linalg.norm(lm[SEGMENT_CHILD[s]] - lm[SEGMENT_PARENT[s]]))
    return out


_DEFAULT_UNIT = _default_lengths()  # unit stature


class BodyEstimator:
    """Learns one visitor's limb proportions; ``scale`` returns the current ``BodyScale`` (``version`` bumps on change)."""

    def __init__(self, params: BodyParams | None = None) -> None:
        self.p = params or BodyParams()
        self._est = RobustMax(len(_MEASURED), 0.03, 1.2, quantile=self.p.quantile, half_life=self.p.half_life,
                              bins=240, gate_rel=0.25, gate_min_count=12.0, gate_patience=20)
        self._stature = 1.70
        self._scale = BodyScale.default(self._stature)
        self._lengths = {k: v * self._stature for k, v in _DEFAULT_UNIT.items()}
        self.version = 0

    def reset(self) -> None:
        self._est.reset()
        self._stature = 1.70
        self._scale = BodyScale.default(self._stature)
        self.version += 1

    @property
    def scale(self) -> BodyScale:
        return self._scale

    @property
    def evidence(self) -> float:
        """0..1 how personalised the limb proportions are."""
        n = float(np.median(self._est.effective_count))
        return min(1.0, n / self.p.evidence_full)

    def observe(self, obs: Observation, camera: CameraModel, depth_m: float, stature_m: float, **_ignored) -> bool:
        """Feed one observation (with the person's camera depth and running stature). Returns True on a new version.

        (The ``**_ignored`` catch-all is the only change to the signature: it lets the comparison harness call both
        estimators with the keyword arguments the new one accepts.)
        """
        if not math.isfinite(depth_m) or depth_m <= 0.3:
            return False
        px_to_m = depth_m / camera.f
        vals = np.full(len(_MEASURED), np.nan, dtype=np.float32)
        weights = np.zeros(len(_MEASURED), dtype=np.float32)
        for k, name in enumerate(_MEASURED):
            pairs = [name] + [b for a, b in SYMMETRIC if a == name]
            best = 0.0
            wsum = 0.0
            for seg in pairs:
                s = SEGMENT_INDEX[seg]
                pi, ci = SEGMENT_PARENT[s], SEGMENT_CHILD[s]
                c = float(min(obs.conf[pi], obs.conf[ci]))
                if c < self.p.min_conf:
                    continue
                length = float(np.linalg.norm(obs.xy[ci] - obs.xy[pi])) * px_to_m
                if length > best:
                    best, wsum = length, c
            if best > 0.0:
                vals[k] = best
                weights[k] = wsum
        if not np.any(weights > 0):
            return False
        self._est.update(np.where(weights > 0, vals, 0.0), weight=weights)
        if math.isfinite(stature_m) and 1.0 < stature_m < 2.3:
            self._stature = float(stature_m)
        return self._rebuild()

    def _rebuild(self) -> bool:
        est = self._est.estimate
        ev = np.clip(self._est.effective_count / self.p.evidence_full, 0.0, 1.0)
        scale = BodyScale.default(self._stature)
        changed = abs(self._stature - self._scale.stature_m) / self._stature > self.p.change_threshold
        new_lengths = {}
        for k, name in enumerate(_MEASURED):
            default = _DEFAULT_UNIT[name] * self._stature
            ratio = float(est[k]) / default if math.isfinite(float(est[k])) and est[k] > 0 else 1.0
            ratio = float(np.clip(ratio, self.p.ratio_lo, self.p.ratio_hi))
            ratio = 1.0 + (ratio - 1.0) * float(ev[k])
            new_lengths[name] = default * ratio
            prev = self._lengths.get(name, default)
            if abs(new_lengths[name] - prev) / prev > self.p.change_threshold:
                changed = True
            targets = list(SEGMENT_JOINTS[name])
            for a, b in SYMMETRIC:
                if a == name:
                    targets += SEGMENT_JOINTS[b]
            for j in targets:
                scale.joint_scale[JOINT_INDEX[j]] = self._stature * ratio
        if changed:
            self._scale = scale
            self._lengths = new_lengths
            self.version += 1
        return changed

    def lengths(self) -> dict[str, float]:
        return dict(self._lengths)


def signature(scale: BodyScale) -> np.ndarray:
    """Appearance-free identity vector: limb and girdle lengths relative to stature (used to keep player identity)."""
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    out = []
    for name in _MEASURED:
        s = SEGMENT_INDEX[name]
        out.append(float(np.linalg.norm(lm[SEGMENT_CHILD[s]] - lm[SEGMENT_PARENT[s]])) / scale.stature_m)
    out.append(scale.stature_m / 1.7)
    return np.array(out, dtype=np.float32)


__all__ = ["BodyParams", "BodyEstimator", "signature", "SEGMENT_JOINTS"]

assert LANDMARK_INDEX  # module relies on the canonical landmark table
