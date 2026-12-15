"""Pinhole camera model in the kiosk world frame (normative math of docs/ARCHITECTURE.md section 4).

World W: origin on the floor below the camera, +Y up, +Z from the play area toward the kiosk (visitors stand at
negative Z), +X toward the left-hand side of a visitor facing the kiosk (= the right side of the unmirrored image).
Camera C (OpenCV): +x right, +y down, +z forward. Pitch is positive when the camera looks down.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(slots=True)
class CameraModel:
    """Intrinsics + mounting of the kiosk camera. Image coordinates refer to the unmirrored, already-rotated frame."""

    width: int
    height: int
    f: float  #: focal length in pixels (square pixels)
    cx: float
    cy: float
    height_m: float = 1.5  #: lens height above the floor
    pitch: float = 0.0  #: radians, positive = looking down
    roll: float = 0.0  #: radians, rotation about the optical axis (normally 0)
    k1: float = 0.0  #: optional single radial distortion coefficient (0 = ideal pinhole)
    calibrated: bool = False  #: False while running on defaults

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float = 70.0,
        height_m: float = 1.5,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
    ) -> "CameraModel":
        f = 0.5 * width / math.tan(math.radians(hfov_deg) * 0.5)
        return cls(
            width=int(width), height=int(height), f=float(f), cx=width * 0.5, cy=height * 0.5,
            height_m=float(height_m), pitch=math.radians(pitch_deg), roll=math.radians(roll_deg),
        )

    def scaled(self, new_width: int, new_height: int) -> "CameraModel":
        """The same camera observed at another image resolution (uniform scaling assumed)."""
        s = new_width / float(self.width)
        return replace(
            self, width=int(new_width), height=int(new_height), f=self.f * s, cx=self.cx * s,
            cy=self.cy * (new_height / float(self.height)),
        )

    # ------------------------------------------------------------------ derived quantities
    @property
    def hfov(self) -> float:
        return 2.0 * math.atan(0.5 * self.width / self.f)

    @property
    def vfov(self) -> float:
        return 2.0 * math.atan(0.5 * self.height / self.f)

    @property
    def centre_w(self) -> np.ndarray:
        return np.array([0.0, self.height_m, 0.0], dtype=np.float32)

    @property
    def r_wc(self) -> np.ndarray:
        """3x3 matrix whose columns are the camera axes expressed in W (camera → world rotation)."""
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        x_c = np.array([1.0, 0.0, 0.0])
        y_c = np.array([0.0, -cp, sp])
        z_c = np.array([0.0, -sp, -cp])
        if self.roll != 0.0:
            cr, sr = math.cos(self.roll), math.sin(self.roll)
            x_c, y_c = cr * x_c + sr * y_c, -sr * x_c + cr * y_c
        return np.stack((x_c, y_c, z_c), axis=1).astype(np.float32)

    # ------------------------------------------------------------------ projection
    def to_camera(self, p_w: np.ndarray) -> np.ndarray:
        """World points ``[..., 3]`` → camera-frame points ``[..., 3]``."""
        p_w = np.asarray(p_w, dtype=np.float32)
        return (p_w - self.centre_w) @ self.r_wc

    def project(self, p_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points ``[..., 3]`` → (pixels ``[..., 2]``, camera depth ``[...]``).

        Points behind the camera get a depth <= 0; callers must mask on depth. Depth is clamped only for the division.
        """
        p_c = self.to_camera(p_w)
        z = p_c[..., 2]
        zs = np.maximum(z, 1e-3)
        xn = p_c[..., 0] / zs
        yn = p_c[..., 1] / zs
        if self.k1 != 0.0:
            r2 = xn * xn + yn * yn
            d = 1.0 + self.k1 * r2
            xn, yn = xn * d, yn * d
        uv = np.stack((self.cx + self.f * xn, self.cy + self.f * yn), axis=-1)
        return uv.astype(np.float32), z.astype(np.float32)

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """Pixels ``[..., 2]`` → unit ray directions in W ``[..., 3]`` (distortion ignored when k1 is small)."""
        uv = np.asarray(uv, dtype=np.float32)
        xn = (uv[..., 0] - self.cx) / self.f
        yn = (uv[..., 1] - self.cy) / self.f
        if self.k1 != 0.0:
            # One fixed-point step is ample for the mild distortion this model is meant for.
            r2 = xn * xn + yn * yn
            d = 1.0 + self.k1 * r2
            xn, yn = xn / d, yn / d
        r_c = np.stack((xn, yn, np.ones_like(xn)), axis=-1)
        r_w = r_c @ self.r_wc.T
        return r_w / np.linalg.norm(r_w, axis=-1, keepdims=True)

    def floor_point(self, uv: np.ndarray, y0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Intersect pixel rays with the horizontal plane ``Y = y0``.

        Returns (points ``[..., 3]``, valid ``[...]`` bool). A ray is valid when it actually hits the plane in front of
        the camera (for planes below the camera this means the ray points downward).
        """
        r = self.ray(uv)
        dy = y0 - self.height_m
        ry = r[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = dy / ry
        valid = np.isfinite(t) & (t > 0.0)
        t = np.where(valid, t, 0.0)
        p = self.centre_w + t[..., None] * r
        return p.astype(np.float32), valid

    def pixels_per_metre(self, depth: np.ndarray | float) -> np.ndarray:
        """Image length in pixels of a 1 m object parallel to the image plane at camera depth ``depth``."""
        return self.f / np.maximum(np.asarray(depth, dtype=np.float32), 1e-3)

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        return {
            "width": self.width, "height": self.height, "f": self.f, "cx": self.cx, "cy": self.cy,
            "height_m": self.height_m, "pitch_deg": math.degrees(self.pitch), "roll_deg": math.degrees(self.roll),
            "k1": self.k1, "calibrated": self.calibrated,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        return cls(
            width=int(d["width"]), height=int(d["height"]), f=float(d["f"]), cx=float(d["cx"]), cy=float(d["cy"]),
            height_m=float(d.get("height_m", 1.5)), pitch=math.radians(float(d.get("pitch_deg", 0.0))),
            roll=math.radians(float(d.get("roll_deg", 0.0))), k1=float(d.get("k1", 0.0)),
            calibrated=bool(d.get("calibrated", False)),
        )


__all__ = ["CameraModel"]
