"""Fit a pose of the canonical skeleton to 3D landmarks ("capture my pose" in the Pose Studio).

``fit_pose_to_landmarks`` turns a set of body-frame landmarks (from a 3D pose estimate rotated into the body frame, a
recording, or a synthetic pose) into joint rotations, for a body of known proportions. It never uses SciPy:

1. **Hierarchical closed form**, from the root outward:

   * pelvis: X axis from the hip line, up axis turned from vertical toward the trunk direction (hip midpoint to
     neck / shoulder midpoint) by a share of the trunk's inclination, so pelvis tilt and spinal bend start out shared;
   * spine and chest: the remaining bend of the chord spine joint -> neck landmark (shortest arc, split 0.6 / 0.4 as
     in R10 A1) and the twist between the pelvis and the shoulder line (split 0.2 / 0.8);
   * neck and head: head orientation by weighted Kabsch on nose, eyes, ears and head top, the turn relative to the
     chest split 0.55 / 0.45 between neck and head;
   * arms and legs: upper bone direction by shortest arc; its axial twist from the plane of a bent elbow / knee
     (bend above 15 degrees), else from the foot direction (legs) or carried over from ``init``; hinge flexion from the
     angle between the bones; a missing elbow / knee is placed by two-bone IK from the wrist / ankle;
   * hand: wrist flexion / deviation from the wrist -> hand direction; foot: ankle orientation by Kabsch on heel and
     toes;
   * root translation: weighted mean offset.

2. **Levenberg-Marquardt** (NumPy only, analytic Jacobian) on all of it at once. Shoulders, hips, pelvis, spine, chest,
   neck and head are three-degree-of-freedom joints updated by local rotation vectors. Clavicles, elbows, wrists, knees
   and ankles are parametrised by their own anatomical angles (``anatomy`` charts), so the degrees of freedom they do
   not have stay exactly zero and their limits are simple bounds. A Huber loss (threshold ``robust`` x stature) limits
   the pull of a few bad landmarks. Because pelvis tilt and spinal bend are nearly interchangeable for landmarks (the
   pelvis tilt shows only through the short lever of the lumbar joint) the cost has shallow local minima, so:

   * three closed-form starts (pelvis share 0.5, 0 and 1 of the trunk inclination) get a few iterations each and the
     best one is refined;
   * that refinement runs without projecting the free joints onto their limits and lets elbow / knee flexion pass
     through zero: at a straight hinge the limb's twist has no gradient, and a solver held at the stop cannot turn the
     bend plane round. A hyper-extended elbow is then converted into the equivalent valid configuration (upper arm
     turned half a turn about its axis, flexion and wrist angles negated - same landmarks); a hyper-extended knee is
     straightened;
   * only if that leaves a joint outside its limits does a projected phase follow (free joints pulled back with
     ``limits.clamp_pose``, joints the projection had to clamp held for one step so the others get a consistent step).

   On noise-free synthetic poses inside the limits this reproduces every landmark to well under a millimetre; with
   1-2 cm of landmark noise the fitted body is closer to the truth than the noisy input (tests in
   ``tests/kinematics/test_fit.py``). A fit takes about 50 ms (up to about 0.1 s) on the target PC.

Landmarks with weight 0 (or non-finite coordinates) are missing: the joints they would determine keep the rotation of
``init`` (rest pose when ``init`` is None). Derived midpoints (``shoulder_mid`` ...) are ignored: they carry no
information beyond their two parents. The translation of the input is irrelevant (it is fitted and dropped: poses are
rotations only). Rotations that landmarks cannot see - forearm pronation, the axial twist of a straight arm, of a
straight leg without a visible foot - stay at ``init``.

The returned residual is the weighted root-mean-square distance in metres between the fitted and the given landmarks.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.skeleton_def import (
    END_JOINTS,
    JOINT_INDEX,
    JOINT_NAMES,
    JOINT_PARENT,
    JOINT_REST_OFFSET,
    LANDMARK_INDEX,
    LANDMARK_JOINT,
    LANDMARK_OFFSET,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
    NUM_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_PARENT,
)
from ..core.types import BodyScale, Pose
from . import limits as _limits
from .anatomy import SLOT_NAMES, from_quat, to_quat
from .fk import pose_landmarks
from .ik import body_frames, certainly_within_limits, solve_two_bone

_log = logging.getLogger(__name__)

_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])
_I3 = np.eye(3)
_PARENT = np.array(JOINT_PARENT, dtype=np.intp)

#: Joints fitted as free three-degree-of-freedom rotations (projected onto the limits after every step).
FREE_JOINTS: tuple[str, ...] = (
    "pelvis", "spine", "chest", "neck", "head", "l_shoulder", "r_shoulder", "l_hip", "r_hip",
)
#: Joints fitted in their own anatomical angles (residual degrees of freedom locked at zero).
ANGLE_JOINTS: tuple[str, ...] = (
    "l_clavicle", "r_clavicle", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_knee", "r_knee", "l_ankle", "r_ankle",
)
assert not set(FREE_JOINTS) & set(ANGLE_JOINTS)
assert set(FREE_JOINTS) | set(ANGLE_JOINTS) == {n for n in JOINT_NAMES if n not in END_JOINTS}

_BEND_FOR_TWIST = math.radians(15.0)  #: below this bend the hinge plane says nothing reliable about the twist
_PELVIS_SHARES = (0.5, 0.0, 1.0)  #: starting splits of the trunk's inclination between pelvis tilt and spine
_PROBE_ITERATIONS = 8  #: iterations each starting split gets before the most promising one is refined


# ------------------------------------------------------------------------------------------------- small helpers
def _unit(v: np.ndarray) -> tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-12 else v * 0.0), n


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = (float(a) for a in axis)
    t = 1.0 - c
    return np.array([
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ])


def _expmap(v: np.ndarray) -> np.ndarray:
    axis, angle = _unit(v)
    return _I3.copy() if angle < 1e-15 else _rodrigues(axis, angle)


def _logmap(m: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    q = _mquat(m)
    if q[0] < 0.0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-15:
        return np.zeros(3)
    return q[1:] / s * 2.0 * math.atan2(s, float(q[0]))


def _arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    c = float(a @ b)
    if s < 1e-12:
        if c > 0.0:
            return _I3.copy()
        helper = _X if abs(float(a[0])) < 0.9 else _Y
        perp, _ = _unit(np.cross(a, helper))
        return _rodrigues(perp, math.pi)
    return _rodrigues(axis / s, math.atan2(s, c))


def _qmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _mquat(m: np.ndarray) -> np.ndarray:
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    out = np.array(q, dtype=np.float64)
    return out / np.linalg.norm(out)


def _frame(x_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray | None:
    """Rotation whose X column is ``x_axis`` and whose Y column is ``y_hint`` made perpendicular to it."""
    x, nx = _unit(x_axis)
    if nx < 1e-9:
        return None
    y, ny = _unit(y_hint - float(y_hint @ x) * x)
    if ny < 1e-9:
        return None
    return np.stack((x, y, np.cross(x, y)), axis=1)


def _kabsch(model: np.ndarray, obs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimising ``sum w |R (m - m_c) - (o - o_c)|^2`` (weighted centroids)."""
    ws = w / w.sum()
    mc = ws @ model
    oc = ws @ obs
    h = (model - mc).T @ ((obs - oc) * ws[:, None])
    u, _, vt = np.linalg.svd(h)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


# ---------------------------------------------------------------------------------------------------------- charts
@dataclass(frozen=True, slots=True)
class _Chart:
    joint: int
    axes: tuple[int, int, int]  #: rotation axis index of each slot (outer, middle, inner)
    signs: tuple[float, float, float]  #: anatomical angle * sign = right-handed angle about the slot axis
    active: tuple[int, ...]  #: slots that carry an anatomical angle (the others are locked at 0)
    lo: np.ndarray  #: float64[3] radians (anatomical sign), slot order
    hi: np.ndarray
    lo_relaxed: np.ndarray  #: ``lo`` with elbow / knee flexion allowed to pass through zero (unconstrained phase)


def _build_charts() -> dict[str, _Chart]:
    lo_deg, hi_deg = _limits.limit_arrays()
    charts: dict[str, _Chart] = {}
    for name in ANGLE_JOINTS:
        j = JOINT_INDEX[name]
        axes: list[int] = []
        signs: list[float] = []
        active: list[int] = []
        for k, slot in enumerate(SLOT_NAMES[j]):
            if slot.startswith("residual_"):
                axes.append("xyz".index(slot[-1]))
                signs.append(1.0)
                continue
            v = to_quat(name, **{slot: 1.0}).astype(np.float64)[1:]  # 1 degree about the slot axis
            a = int(np.argmax(np.abs(v)))
            axes.append(a)
            signs.append(1.0 if v[a] > 0.0 else -1.0)
            active.append(k)
        lo = np.radians(lo_deg[j])
        hi = np.radians(hi_deg[j])
        relaxed = lo.copy()
        if name[2:] in ("elbow", "knee"):
            k_flex = SLOT_NAMES[j].index("flexion")
            relaxed[k_flex] = -hi[k_flex]
        charts[name] = _Chart(
            j, (axes[0], axes[1], axes[2]), (signs[0], signs[1], signs[2]), tuple(active), lo, hi, relaxed
        )
    return charts


_CHARTS = _build_charts()


Quat = tuple[float, float, float, float]


def _tq_mul(a: Quat, b: Quat) -> Quat:
    """Hamilton product of two quaternions given as tuples (pure Python: tiny inputs, no NumPy overhead)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _tq_exp(x: float, y: float, z: float) -> Quat:
    """Quaternion of the rotation vector ``(x, y, z)``."""
    angle = math.sqrt(x * x + y * y + z * z)
    if angle < 1e-15:
        return (1.0, 0.5 * x, 0.5 * y, 0.5 * z)
    s = math.sin(0.5 * angle) / angle
    return (math.cos(0.5 * angle), s * x, s * y, s * z)


def _tq_axis(axis: int, angle: float) -> Quat:
    s = math.sin(0.5 * angle)
    return (math.cos(0.5 * angle), s if axis == 0 else 0.0, s if axis == 1 else 0.0, s if axis == 2 else 0.0)


def _tq_norm(q: Quat) -> Quat:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _tq_rot_axis(q: Quat, axis: int) -> tuple[float, float, float]:
    """Image of coordinate axis ``axis`` under the rotation ``q`` (a column of its matrix)."""
    w, x, y, z = q
    if axis == 0:
        return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    if axis == 1:
        return (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def _axis_rot(axis: int, angle: float) -> np.ndarray:
    """Rotation matrix about coordinate axis ``axis`` (0 = X, 1 = Y, 2 = Z)."""
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _angles_from_quat(name: str, q: np.ndarray) -> np.ndarray:
    """Slot angles (radians, slot order, residual slots 0) of the joint's best anatomical description, boxed."""
    chart = _CHARTS[name]
    named = from_quat(name, q)
    slots = SLOT_NAMES[chart.joint]
    out = np.array([math.radians(named.get(slot, 0.0)) for slot in slots])
    return np.clip(out, chart.lo, chart.hi)


# --------------------------------------------------------------------------------------------------------- the state
_MOVES = np.zeros((NUM_BASE_LANDMARKS, NUM_JOINTS), dtype=bool)  #: landmark l moves when joint j turns
for _l in range(NUM_BASE_LANDMARKS):
    _j = int(LANDMARK_JOINT[_l])
    while _j >= 0:
        _MOVES[_l, _j] = True
        _j = JOINT_PARENT[_j]
_FREE_IDX = np.array([JOINT_INDEX[n] for n in FREE_JOINTS], dtype=np.intp)
_NUM_PARAMS = 3 * len(FREE_JOINTS) + sum(len(_CHARTS[n].active) for n in ANGLE_JOINTS) + 3


@dataclass(slots=True)
class _State:
    quat: np.ndarray  #: float64[NUM_JOINTS, 4] local rotations (angle joints kept in sync with ``angles``)
    angles: dict[str, np.ndarray]  #: angle joint -> float64[3] slot angles (radians)
    t: np.ndarray  #: float64[3] pelvis joint position
    #: angle joint -> partial products ``[I, R0, R0 R1]`` of its slot rotations (for the Jacobian)
    partial: dict[str, tuple[Quat, Quat, Quat]] = field(default_factory=dict)

    @classmethod
    def make(cls, quat: np.ndarray, t: np.ndarray) -> _State:
        """State from local rotations: angle joints are read as their best boxed anatomical description."""
        q = np.asarray(quat, dtype=np.float64).copy()
        state = cls(q, {n: _angles_from_quat(n, q[_CHARTS[n].joint]) for n in ANGLE_JOINTS}, np.asarray(t, float))
        state.refresh()
        return state

    def refresh(self) -> None:
        for name, ang in self.angles.items():
            chart = _CHARTS[name]
            q0: Quat = (1.0, 0.0, 0.0, 0.0)
            q1 = _tq_mul(q0, _tq_axis(chart.axes[0], chart.signs[0] * float(ang[0])))
            q2 = _tq_mul(q1, _tq_axis(chart.axes[1], chart.signs[1] * float(ang[1])))
            q3 = _tq_mul(q2, _tq_axis(chart.axes[2], chart.signs[2] * float(ang[2])))
            self.partial[name] = (q0, q1, q2)
            self.quat[chart.joint] = q3

    def copy(self) -> _State:
        return _State(self.quat.copy(), {k: v.copy() for k, v in self.angles.items()}, self.t.copy(),
                      dict(self.partial))

    def full_quat(self) -> np.ndarray:
        return self.quat.copy()


def _scale_lengths(scale: BodyScale) -> tuple[np.ndarray, np.ndarray]:
    js = np.asarray(scale.joint_scale, dtype=np.float64)
    loff = LANDMARK_OFFSET.astype(np.float64) * np.asarray(scale.landmark_scale, dtype=np.float64)[:, None]
    if scale.landmark_offset is not None:
        personal = np.asarray(scale.landmark_offset, dtype=np.float64)
        loff = np.where(np.isfinite(personal), personal, loff)
    return JOINT_REST_OFFSET.astype(np.float64) * js[:, None], loff


# --------------------------------------------------------------------------------------------- closed-form initial
class _Obs:
    """Observed landmarks with a validity mask."""

    def __init__(self, points: np.ndarray, weights: np.ndarray):
        self.p = points
        self.w = weights

    def ok(self, *names: str) -> bool:
        return all(self.w[LANDMARK_INDEX[n]] > 0.0 for n in names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.p[LANDMARK_INDEX[name]]

    def mid(self, a: str, b: str) -> np.ndarray | None:
        if self.ok(a, b):
            return 0.5 * (self[a] + self[b])
        return None


def _initial_state(obs: _Obs, scale: BodyScale, init: Pose, pelvis_share: float = 0.5) -> _State:
    """Closed-form starting state. ``pelvis_share`` is the part of the trunk's inclination given to the pelvis tilt
    (the rest goes to the spine and chest): landmarks barely tell the two apart, so the fit tries a few shares."""
    quat = np.asarray(init.quat, dtype=np.float64).copy()
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    offsets, loff = _scale_lengths(scale)
    init_frames = body_frames(quat, scale)

    # ---- pelvis
    hip_mid = obs.mid("l_hip", "r_hip")
    root = hip_mid if hip_mid is not None else (obs["pelvis"] if obs.ok("pelvis") else None)
    top_candidates = [p for p in (obs["neck"] if obs.ok("neck") else None, obs.mid("l_shoulder", "r_shoulder"))
                      if p is not None]
    trunk_up = None
    if root is not None and top_candidates:
        trunk_up, n_up = _unit(np.mean(top_candidates, axis=0) - root)
        if n_up < 1e-9:
            trunk_up = None
    x_axis = None
    if obs.ok("l_hip", "r_hip"):
        x_axis = obs["l_hip"] - obs["r_hip"]
    elif obs.ok("l_shoulder", "r_shoulder"):
        x_axis = obs["l_shoulder"] - obs["r_shoulder"]
    if x_axis is not None:
        if trunk_up is not None:
            axis, s = _unit(np.cross(_Y, trunk_up))
            tilt = math.atan2(s, float(_Y @ trunk_up))
            up_hint = _rodrigues(axis, pelvis_share * tilt) @ _Y if s > 1e-9 else trunk_up
        else:
            up_hint = init_frames.rot[0][:, 1]
        w0 = _frame(x_axis, up_hint)
        if w0 is not None:
            quat[0] = _mquat(w0)

    # ---- spine and chest: bend toward the neck, twist toward the shoulder line
    fr = body_frames(quat, scale)
    target_top = top_candidates[0] if top_candidates else None
    if target_top is not None and root is not None:
        w_pel = fr.rot[0]
        spine_pos = root + w_pel @ offsets[1]
        chord, n_c = _unit(w_pel.T @ (target_top - spine_pos))
        if n_c > 1e-9:
            bend = _logmap(_arc(_Y, chord))
            quat[1] = _mquat(_expmap(0.6 * bend))
            quat[2] = _mquat(_expmap(0.4 * bend))
    if obs.ok("l_shoulder", "r_shoulder"):
        fr = body_frames(quat, scale)
        w_chest = fr.rot[2]
        y = w_chest[:, 1]
        have, hn = _unit((w_chest[:, 0]) - float(w_chest[:, 0] @ y) * y)
        want_raw = obs["l_shoulder"] - obs["r_shoulder"]
        want, wn = _unit(want_raw - float(want_raw @ y) * y)
        if hn > 1e-9 and wn > 1e-9:
            tau = math.atan2(float(np.cross(have, want) @ y), float(have @ want))
            quat[1] = _mquat(_qmat(quat[1]) @ _rodrigues(_Y, 0.2 * tau))
            quat[2] = _mquat(_qmat(quat[2]) @ _rodrigues(_Y, 0.8 * tau))

    # ---- neck and head
    fr = body_frames(quat, scale)
    head_names = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "head_top")
    seen = [n for n in head_names if obs.ok(n)]
    if len(seen) >= 3:
        model = []
        for n in seen:
            li = LANDMARK_INDEX[n]
            host = int(LANDMARK_JOINT[li])
            local = loff[li] + (offsets[host] if host != JOINT_INDEX["head"] else 0.0)  # head_top: via its joint
            model.append(local)
        model_arr = np.array(model)
        obs_arr = np.array([obs[n] for n in seen])
        if np.linalg.matrix_rank(model_arr - model_arr.mean(axis=0), tol=1e-6) >= 2:
            w_head = _kabsch(model_arr, obs_arr, np.array([obs.w[LANDMARK_INDEX[n]] for n in seen]))
            total = fr.rot[2].T @ w_head  # chest -> head
            v = _logmap(total)
            neck = _expmap(0.55 * v)
            quat[3] = _mquat(neck)
            quat[4] = _mquat(neck.T @ total)

    # ---- limbs
    fr = body_frames(quat, scale)
    for side in ("l", "r"):
        _init_limb(quat, fr, init_frames, obs, scale, side, "arm")
        _init_limb(quat, fr, init_frames, obs, scale, side, "leg")
    state = _State.make(quat, np.zeros(3))
    # ---- translation: pelvis joint where the observed landmarks put it
    fr = body_frames(state.full_quat(), scale, pelvis_at=np.zeros(3))
    w = obs.w[:NUM_BASE_LANDMARKS]
    if w.sum() > 0.0:
        state.t = (w @ (obs.p[:NUM_BASE_LANDMARKS] - fr.landmarks[:NUM_BASE_LANDMARKS])) / w.sum()
    return state


def _init_limb(quat: np.ndarray, fr, init_fr, obs: _Obs, scale: BodyScale, side: str, kind: str) -> None:
    arm = kind == "arm"
    root, mid, end = (("shoulder", "elbow", "wrist") if arm else ("hip", "knee", "ankle"))
    jr, jm, je = (JOINT_INDEX[f"{side}_{n}"] for n in (root, mid, end))
    hinge = -1.0 if arm else 1.0  # mid local rotation = R_x(hinge * flexion)
    js = np.asarray(scale.joint_scale, dtype=np.float64)
    l1 = float(np.linalg.norm(JOINT_REST_OFFSET[jm]) * js[jm])
    l2 = float(np.linalg.norm(JOINT_REST_OFFSET[je]) * js[je])
    parent_rot = fr.rot[_PARENT[jr]]
    root_pos = obs[f"{side}_{root}"] if obs.ok(f"{side}_{root}") else fr.pos[jr]
    init_root_world = init_fr.rot[jr]
    mid_pos = obs[f"{side}_{mid}"] if obs.ok(f"{side}_{mid}") else None
    end_pos = obs[f"{side}_{end}"] if obs.ok(f"{side}_{end}") else None
    if mid_pos is None and end_pos is not None:
        # Place the missing elbow / knee by two-bone IK, bending the way the initial pose bends.
        pole = init_fr.pos[jm] - init_fr.pos[jr]
        mid_pos = solve_two_bone(root_pos, l1, l2, end_pos, pole, max_bend=math.radians(150.0)).astype(np.float64)
    if mid_pos is None:
        world = parent_rot @ (init_fr.rot[_PARENT[jr]].T @ init_root_world)  # keep the initial local rotation
        quat[jr] = _mquat(parent_rot.T @ world)
        return
    u, nu = _unit(mid_pos - root_pos)
    if nu < 1e-9:
        return
    init_u = -init_root_world[:, 1]
    if end_pos is not None:
        f, nf = _unit(end_pos - mid_pos)
    else:  # keep the initial bend relative to the upper bone
        f = (_arc(init_u, u) @ (init_fr.pos[je] - init_fr.pos[jm]))
        f, nf = _unit(f)
    bend = math.acos(max(-1.0, min(1.0, float(u @ f)))) if nf > 1e-9 else 0.0
    world = None
    if bend > _BEND_FOR_TWIST:
        b, _ = _unit(f - float(f @ u) * u)
        ey, ez = -u, -hinge * b
        world = np.stack((np.cross(ey, ez), ey, ez), axis=1)
    elif not arm and obs.ok(f"{side}_heel", f"{side}_big_toe", f"{side}_small_toe"):
        toe = 0.5 * (obs[f"{side}_big_toe"] + obs[f"{side}_small_toe"])
        g = toe - obs[f"{side}_heel"]
        world = _frame(np.cross(-u, g), -u)  # Y = -u, Z toward the toes
        if world is not None:
            world = np.stack((world[:, 0], world[:, 1], np.cross(world[:, 0], world[:, 1])), axis=1)
    if world is None:
        world = _arc(init_u, u) @ init_root_world  # twist carried over from the initial pose
    quat[jr] = _mquat(parent_rot.T @ world)
    flex = min(max(bend, 0.0), math.radians(150.0))
    twist = _twist_y(quat[jm])
    quat[jm] = _mquat(_rodrigues(_X, hinge * flex) @ _qmat(twist))
    mid_world = world @ _qmat(quat[jm])
    if arm and end_pos is not None and obs.ok(f"{side}_hand"):
        h, nh = _unit(obs[f"{side}_hand"] - end_pos)
        if nh > 1e-9:
            quat[je] = _mquat(_arc(-_Y, mid_world.T @ h))
    elif not arm and end_pos is not None and obs.ok(f"{side}_heel", f"{side}_big_toe", f"{side}_small_toe"):
        names = (f"{side}_heel", f"{side}_big_toe", f"{side}_small_toe")
        _, loff = _scale_lengths(scale)
        model = np.array([[0.0, 0.0, 0.0]] + [loff[LANDMARK_INDEX[n]] for n in names])
        seen = np.array([end_pos] + [obs[n] for n in names])
        w = np.array([1.0] + [obs.w[LANDMARK_INDEX[n]] for n in names])
        foot_world = _kabsch(model, seen, w)
        quat[je] = _mquat(mid_world.T @ foot_world)


def _twist_y(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    t = np.array([q[0], 0.0, q[2], 0.0])
    n = float(np.linalg.norm(t))
    return np.array([1.0, 0.0, 0.0, 0.0]) if n < 1e-9 else t / n


# ------------------------------------------------------------------------------------------------- refinement (LM)
def _model(state: _State, scale: BodyScale):
    return body_frames(state.full_quat(), scale, pelvis_at=state.t)


def _jacobian(state: _State, fr) -> np.ndarray:
    """``d landmarks / d params``: ``[NUM_BASE_LANDMARKS * 3, _NUM_PARAMS]``."""
    axes: list[np.ndarray] = []
    joints: list[int] = []
    for j in _FREE_IDX:
        for k in range(3):
            axes.append(fr.rot[j][:, k])
            joints.append(int(j))
    for name in ANGLE_JOINTS:
        chart = _CHARTS[name]
        partial = state.partial[name]
        parent_rot = fr.rot[_PARENT[chart.joint]]
        for k in chart.active:
            local_axis = np.array(_tq_rot_axis(partial[k], chart.axes[k]))
            axes.append(chart.signs[k] * (parent_rot @ local_axis))
            joints.append(chart.joint)
    u = np.array(axes)  # [C, 3]
    jc = np.array(joints, dtype=np.intp)
    x = fr.landmarks[:NUM_BASE_LANDMARKS]
    d = x[:, None, :] - fr.pos[jc][None, :, :]  # [L, C, 3]
    rot_cols = np.cross(u[None, :, :], d) * _MOVES[:, jc][..., None]  # [L, C, 3]
    j_rot = rot_cols.transpose(0, 2, 1).reshape(NUM_BASE_LANDMARKS * 3, len(jc))
    j_t = np.tile(_I3, (NUM_BASE_LANDMARKS, 1))
    return np.concatenate((j_rot, j_t), axis=1)


def _apply(state: _State, dx: np.ndarray, relaxed: bool = False) -> _State:
    out = state.copy()
    k = 0
    step = dx.tolist()
    for j in _FREE_IDX:
        q = out.quat[j].tolist()
        out.quat[j] = _tq_norm(_tq_mul((q[0], q[1], q[2], q[3]), _tq_exp(step[k], step[k + 1], step[k + 2])))
        k += 3
    for name in ANGLE_JOINTS:
        chart = _CHARTS[name]
        ang = out.angles[name]
        for slot in chart.active:
            ang[slot] = ang[slot] + dx[k]
            k += 1
        out.angles[name] = np.clip(ang, chart.lo_relaxed if relaxed else chart.lo, chart.hi)
    out.refresh()
    out.t = out.t + dx[k:k + 3]
    return out


def _unbend_hinges(state: _State) -> bool:
    """Turn hyper-extended hinges of the unconstrained phase into valid configurations with the same landmarks.

    An elbow bent backwards by ``f`` equals the elbow bent forwards by ``f`` with the upper arm turned half a turn
    about its own axis; the hand stays put if the wrist flexion and deviation change sign too. A knee bent backwards
    is simply straightened (the foot fixes the thigh's twist, so there is no equivalent).
    """
    changed = False
    for side in ("l", "r"):
        elbow = _CHARTS[f"{side}_elbow"]
        k = SLOT_NAMES[elbow.joint].index("flexion")
        ang = state.angles[f"{side}_elbow"]
        if ang[k] < 0.0:
            js = JOINT_INDEX[f"{side}_shoulder"]
            state.quat[js] = _mquat(_qmat(state.quat[js]) @ _axis_rot(1, math.pi))
            ang[k] = -ang[k]
            wrist = _CHARTS[f"{side}_wrist"]
            w = state.angles[f"{side}_wrist"]
            for slot in wrist.active:
                w[slot] = -w[slot]
            state.angles[f"{side}_wrist"] = np.clip(w, wrist.lo, wrist.hi)
            changed = True
        knee = _CHARTS[f"{side}_knee"]
        k = SLOT_NAMES[knee.joint].index("flexion")
        if state.angles[f"{side}_knee"][k] < 0.0:
            state.angles[f"{side}_knee"][k] = 0.0
            changed = True
    if changed:
        state.refresh()
    return changed


def _project(state: _State) -> np.ndarray:
    """Pull the free joints back inside their limits (angle joints are boxed by ``_apply``).

    Returns ``bool[len(FREE_JOINTS)]``: which free joints had to be clamped.
    """
    if all(certainly_within_limits(state.quat[j], int(j)) for j in _FREE_IDX):
        return np.zeros(len(FREE_JOINTS), dtype=bool)
    pose = Pose(state.quat.astype(np.float32))
    clamped = _limits.clamp_pose(pose, joints=FREE_JOINTS).quat
    changed = np.any(clamped != pose.quat, axis=-1)
    if np.any(changed):
        state.quat[changed] = clamped[changed].astype(np.float64)
    return changed[_FREE_IDX]


def _violates(state: _State) -> bool:
    """True when a free joint is outside its limits (angle joints are always boxed)."""
    if all(certainly_within_limits(state.quat[j], int(j)) for j in _FREE_IDX):
        return False
    return bool(_limits.limit_violations(Pose(state.quat.astype(np.float32))))


def _param_mask(state: _State, frozen_free: np.ndarray) -> np.ndarray:
    """``bool[_NUM_PARAMS]``: parameters that may move in the next step.

    Free joints that the last projection had to clamp are held for one step (a crude active set: the others then get
    the step that is right *given* the clamped joint, instead of one that assumes it can move further out). Angle
    joints sitting on a bound of their box are held in that slot when they would otherwise be pushed further out;
    that test is done by the caller through the clipped step, so here they are always free.
    """
    mask = np.ones(_NUM_PARAMS, dtype=bool)
    for i, frozen in enumerate(frozen_free):
        if frozen:
            mask[3 * i:3 * i + 3] = False
    return mask


def _residuals(fr, obs: _Obs) -> np.ndarray:
    return fr.landmarks[:NUM_BASE_LANDMARKS] - obs.p[:NUM_BASE_LANDMARKS]


def _robust_weights(res: np.ndarray, w: np.ndarray, k: float | None) -> np.ndarray:
    if k is None:
        return w
    dist = np.linalg.norm(res, axis=-1)
    return w * np.where(dist <= k, 1.0, k / np.maximum(dist, 1e-12))


def _cost(res: np.ndarray, w: np.ndarray, k: float | None) -> float:
    d = np.linalg.norm(res, axis=-1)
    if k is None:
        return float(0.5 * np.sum(w * d * d))
    rho = np.where(d <= k, 0.5 * d * d, k * (d - 0.5 * k))
    return float(np.sum(w * rho))


def _refine(
    state: _State, obs: _Obs, scale: BodyScale, iterations: int, k: float | None, constrained: bool = True
) -> tuple[_State, float]:
    """Levenberg-Marquardt from ``state``; returns the refined state and its (Huber) cost.

    With ``constrained`` the free joints are projected onto their limits after every step (with a one-step active
    set); without it only the angle joints are boxed, which lets the iteration cross a limit on its way to the valley
    of exact solutions.
    """
    project = _project if constrained else (lambda _s: np.zeros(len(FREE_JOINTS), dtype=bool))
    stature = float(scale.stature_m)
    wb = obs.w[:NUM_BASE_LANDMARKS]
    fr = _model(state, scale)
    res = _residuals(fr, obs)
    cost = _cost(res, wb, k)
    lam = 1e-3
    tiny = 1e-9 * stature * stature
    frozen = np.zeros(len(FREE_JOINTS), dtype=bool)
    stalled = 0
    for _ in range(iterations):
        jac = _jacobian(state, fr)
        we = np.repeat(_robust_weights(res, wb, k), 3)
        jw = jac * we[:, None]
        h = jac.T @ jw
        g = jw.T @ res.reshape(-1)
        mask = _param_mask(state, frozen)
        hm = h[np.ix_(mask, mask)]
        gm = g[mask]
        diag = np.diag(hm).copy()
        improved = False
        rel = 0.0
        clamped = frozen
        while lam < 1e8:
            try:
                step = -np.linalg.solve(hm + lam * np.diag(diag) + (lam * tiny + tiny) * np.eye(len(diag)), gm)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            dx = np.zeros(_NUM_PARAMS)
            dx[mask] = step
            trial = _apply(state, dx, relaxed=not constrained)
            clamped = project(trial)
            fr_t = _model(trial, scale)
            res_t = _residuals(fr_t, obs)
            cost_t = _cost(res_t, wb, k)
            if cost_t < cost:
                rel = (cost - cost_t) / max(cost, 1e-30)
                state, fr, res, cost = trial, fr_t, res_t, cost_t
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 4.0
        if improved:
            frozen = clamped  # hold whatever the projection had to clamp during the next step
        elif np.any(frozen):
            frozen = np.zeros_like(frozen)  # nothing more to gain with them held: release and try again
            lam = 1e-3
            stalled += 1
            if stalled > 3:
                break
            continue
        if not improved or cost < 1e-20 or (rel < 1e-10 and not np.any(frozen)):
            break
    return state, cost


def _estimate_stature(obs: _Obs) -> float:
    """Stature in metres from the observed segment lengths, relative to the unit-stature model (median ratio)."""
    unit_lm, _ = pose_landmarks(Pose.rest().quat)
    ratios = []
    for a, b in zip(SEGMENT_PARENT, SEGMENT_CHILD, strict=True):
        if a < NUM_BASE_LANDMARKS and b < NUM_BASE_LANDMARKS and obs.w[a] > 0.0 and obs.w[b] > 0.0:
            rest = float(np.linalg.norm(unit_lm[b] - unit_lm[a]))
            if rest > 0.05:
                ratios.append(float(np.linalg.norm(obs.p[b] - obs.p[a])) / rest)
    return float(np.median(ratios)) if ratios else 1.70


def fit_pose_to_landmarks(
    landmarks_b: np.ndarray,
    weights: np.ndarray | None = None,
    scale: BodyScale | None = None,
    init: Pose | None = None,
    *,
    iterations: int = 60,
    robust: float | None = 0.05,
) -> tuple[Pose, float]:
    """Joint rotations that reproduce body-frame landmarks (see the module docstring).

    Args:
        landmarks_b: ``float32[NUM_LANDMARKS, 3]`` (or ``[NUM_BASE_LANDMARKS, 3]``) positions in metres in the body
            frame (+X the person's left, +Y up, +Z forward); any translation.
        weights: ``float32[NUM_LANDMARKS]`` confidences >= 0 (0 = missing); default 1 for every finite base landmark.
        scale: body proportions of the person (``None``: default proportions with the stature estimated from the
            observed segment lengths).
        init: starting pose and fallback for whatever the landmarks do not determine (rest pose when ``None``).
        iterations: maximum number of Levenberg-Marquardt iterations.
        robust: Huber threshold as a fraction of stature (``None`` = plain least squares).

    Returns:
        ``(pose, residual)``: a pose inside the joint limits and the weighted RMS landmark distance in metres.
    """
    pts = np.asarray(landmarks_b, dtype=np.float64)
    if pts.shape not in ((NUM_LANDMARKS, 3), (NUM_BASE_LANDMARKS, 3)):
        raise ValueError(f"landmarks_b must have shape [{NUM_LANDMARKS}, 3], got {pts.shape}")
    full = np.zeros((NUM_LANDMARKS, 3))
    full[: pts.shape[0]] = np.where(np.isfinite(pts), pts, 0.0)
    w = np.zeros(NUM_LANDMARKS)
    if weights is None:
        w[:NUM_BASE_LANDMARKS] = 1.0
    else:
        given = np.asarray(weights, dtype=np.float64).reshape(-1)
        if given.shape[0] not in (NUM_LANDMARKS, NUM_BASE_LANDMARKS):
            raise ValueError(f"weights must have {NUM_LANDMARKS} entries, got {given.shape[0]}")
        w[: given.shape[0]] = np.where(np.isfinite(given), np.maximum(given, 0.0), 0.0)
    w[NUM_BASE_LANDMARKS:] = 0.0  # derived midpoints repeat their parents
    finite = np.zeros(NUM_LANDMARKS, dtype=bool)
    finite[: pts.shape[0]] = np.all(np.isfinite(pts), axis=-1)
    w = np.where(finite, w, 0.0)
    obs = _Obs(full, w)
    if scale is None:
        scale = BodyScale.default(_estimate_stature(obs))
    start = init.copy() if init is not None else Pose.rest()
    if not np.any(w > 0.0):
        _log.debug("fit_pose_to_landmarks: no landmark observed, returning the initial pose")
        return Pose(np.asarray(start.quat, dtype=np.float32).copy()), 0.0

    stature = float(scale.stature_m)
    k = None if robust is None else float(robust) * stature
    # Pelvis tilt and spinal bend are nearly interchangeable for landmarks and the cost has shallow local minima
    # between them: start from three splits, keep the most promising after a few steps.
    best: tuple[_State, float] | None = None
    for share in _PELVIS_SHARES:
        probe, probe_cost = _refine(_initial_state(obs, scale, start, share), obs, scale, _PROBE_ITERATIONS, k, False)
        if best is None or probe_cost < best[1]:
            best = (probe, probe_cost)
    assert best is not None
    # Unconstrained first (an exact solution is usually inside the limits; projecting on the way there can stall),
    # then, only if a joint ended up outside, project and continue under the limits.
    state, _ = _refine(best[0], obs, scale, iterations, k, constrained=False)
    unbent = _unbend_hinges(state)
    outside = _violates(state)
    if outside:
        _project(state)
    if unbent or outside:
        state, _ = _refine(state, obs, scale, iterations, k, constrained=True)
    wb = w[:NUM_BASE_LANDMARKS]
    quat = state.full_quat()
    pose = _limits.clamp_pose(Pose((quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)))
    fr = body_frames(pose, scale, pelvis_at=state.t)
    d = np.linalg.norm(fr.landmarks[:NUM_BASE_LANDMARKS] - obs.p[:NUM_BASE_LANDMARKS], axis=-1)
    residual = float(math.sqrt(float(wb @ (d * d)) / float(wb.sum())))
    return pose, residual


__all__ = ["FREE_JOINTS", "ANGLE_JOINTS", "fit_pose_to_landmarks"]
