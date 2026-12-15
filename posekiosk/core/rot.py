"""Quaternion and rotation helpers (NumPy, broadcasting over leading dimensions).

Convention (normative, see docs/ARCHITECTURE.md section 4): unit quaternions stored as ``(w, x, y, z)``; ``qrot(q, v)``
rotates vector ``v`` by ``q``; ``qmul(a, b)`` composes rotations so that ``b`` is applied first.
All functions accept arrays of shape ``[..., 4]`` / ``[..., 3]`` and broadcast.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


def q_identity(shape: tuple[int, ...] = ()) -> np.ndarray:
    """Identity quaternion(s) with leading shape ``shape``."""
    q = np.zeros(shape + (4,), dtype=np.float32)
    q[..., 0] = 1.0
    return q


def qnormalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, _EPS)


def qconj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return q * np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a ⊗ b`` (apply ``b`` first, then ``a``)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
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


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) ``v`` by quaternion(s) ``q``."""
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def q_from_axis_angle(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """Rotation of ``angle`` radians about ``axis`` (right-hand rule). ``axis`` need not be normalised."""
    axis = np.asarray(axis, dtype=np.float32)
    angle = np.asarray(angle, dtype=np.float32)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    unit = axis / np.maximum(n, _EPS)
    half = 0.5 * angle[..., None]
    return np.concatenate((np.cos(half), unit * np.sin(half)), axis=-1).astype(np.float32)


def q_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix/matrices ``[..., 3, 3]`` such that ``R @ v == qrot(q, v)``."""
    q = qnormalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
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


def q_from_matrix(m: np.ndarray) -> np.ndarray:
    """Quaternion from a single 3x3 rotation matrix (not batched)."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    return qnormalize(np.array(q, dtype=np.float32))


def q_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation taking direction ``a`` to direction ``b`` (single vectors or broadcast)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), _EPS)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), _EPS)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    axis = np.cross(a, b)
    q = np.concatenate((1.0 + dot, axis), axis=-1)
    # Antiparallel: pick any axis perpendicular to a.
    anti = (1.0 + dot[..., 0]) < 1e-6
    if np.any(anti):
        helper = np.where(np.abs(a[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0], np.float32), np.array([0.0, 1.0, 0.0], np.float32))
        perp = np.cross(a, helper)
        perp = perp / np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), _EPS)
        q_anti = np.concatenate((np.zeros_like(dot), perp), axis=-1)
        q = np.where(anti[..., None], q_anti, q)
    return qnormalize(q)


def qslerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Spherical interpolation from ``a`` (t=0) to ``b`` (t=1) along the shorter arc. ``t`` broadcasts against the batch."""
    a = qnormalize(a)
    b = qnormalize(b)
    t = np.asarray(t, dtype=np.float32)[..., None]
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-5
    safe = np.where(small, 1.0, sin_theta)
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / safe)
    wb = np.where(small, t, np.sin(t * theta) / safe)
    return qnormalize(wa * a + wb * b)


def q_mirror_x(q: np.ndarray) -> np.ndarray:
    """Mirror a rotation across the sagittal plane (the plane X = 0): ``(w, x, y, z) -> (w, x, -y, -z)``."""
    q = np.asarray(q, dtype=np.float32)
    return q * np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)


def q_angle(q: np.ndarray) -> np.ndarray:
    """Rotation angle in radians, in ``[0, pi]``."""
    q = qnormalize(q)
    return 2.0 * np.arccos(np.clip(np.abs(q[..., 0]), 0.0, 1.0))


def q_geodesic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in radians of the rotation taking ``a`` to ``b``."""
    return q_angle(qmul(qconj(a), b))


def swing_twist(q: np.ndarray, twist_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``q = swing ⊗ twist`` where ``twist`` rotates about ``twist_axis`` (unit, in the local frame)."""
    q = qnormalize(q)
    axis = np.asarray(twist_axis, dtype=np.float32)
    proj = np.sum(q[..., 1:] * axis, axis=-1, keepdims=True) * axis
    twist = np.concatenate((q[..., :1], proj), axis=-1)
    norm = np.linalg.norm(twist, axis=-1, keepdims=True)
    twist = np.where(norm < 1e-6, q_identity(q.shape[:-1]), twist / np.maximum(norm, _EPS))
    swing = qmul(q, qconj(twist))
    return qnormalize(swing), qnormalize(twist)


def rot_y(psi: np.ndarray | float) -> np.ndarray:
    """Rotation matrix/matrices about +Y by heading ``psi`` (body → world): ``[..., 3, 3]``."""
    psi = np.asarray(psi, dtype=np.float32)
    c, s = np.cos(psi), np.sin(psi)
    m = np.zeros(psi.shape + (3, 3), dtype=np.float32)
    m[..., 0, 0] = c
    m[..., 0, 2] = s
    m[..., 1, 1] = 1.0
    m[..., 2, 0] = -s
    m[..., 2, 2] = c
    return m


def q_about_y(psi: np.ndarray | float) -> np.ndarray:
    """Quaternion for a rotation about +Y by ``psi``."""
    return q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), psi)


__all__ = [
    "q_identity", "qnormalize", "qconj", "qmul", "qrot", "q_from_axis_angle", "q_to_matrix", "q_from_matrix",
    "q_from_two_vectors", "qslerp", "q_mirror_x", "q_angle", "q_geodesic", "swing_twist", "rot_y", "q_about_y",
]
