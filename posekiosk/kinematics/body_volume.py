"""A simple volumetric body: capsules for self-occlusion prediction and for drawing the mannequin.

docs/ARCHITECTURE.md section 9.1 step 4: for every compiled key pose and every heading on a grid, the compiler needs
``vis[heading, landmark]`` - how visible each landmark is to the installation camera when the visitor stands at that
heading - and the studio and the coach draw the same body. Both come from the capsule set built here.

Body model
----------
Every primitive is a capsule (a segment swept by a sphere): ``p0``, ``p1`` and a radius. Radii are fixed fractions of
stature (table below; approximations of adult breadths and limb girths, e.g. a thigh about 0.1 of stature wide at the
top, chest about 0.2 wide and 0.13 deep; they are a cartoon, not anthropometry, and are deliberately a little slim so
that hands resting on the body are not swallowed by it). The head is a short vertical capsule (a sphere stretched by
0.03 of stature) centred slightly in front of the ear midpoint, so it covers chin to crown and back of skull to nose.

=============  ==========================================================================================  ========
primitive      axis (from landmarks; joints refine the trunk, neck and hand ends when given)                radius
=============  ==========================================================================================  ========
head           ear_mid + 0.12 (nose - ear_mid), +-0.015 along ear_mid -> head_top                           0.055
neck           neck landmark (C7 level) -> skull base (``head`` joint; else ear_mid - 0.043 up)             0.035
thorax         chest point -> neck landmark (chest joint; else pelvis + 0.59 (neck - pelvis))               0.070
abdomen        pelvis -> chest point                                                                        0.066
pelvis         l_hip -> r_hip                                                                               0.050
flank_l / _r   hip pulled 20 % toward the pelvis and raised a quarter of the way to the chest point          0.040
               -> 55 % of the way from the neck landmark to the shoulder, lowered by 0.035
upper arms     shoulder -> elbow                                                                            0.030
forearms       elbow -> wrist                                                                               0.024
hands          wrist -> hand tip (``*_hand_tip`` joint; else wrist + 2 (hand - wrist))                       0.020
thighs         hip -> knee                                                                                  0.048
shins          knee -> ankle                                                                                0.033
feet           heel -> toe midpoint, both lifted by the radius toward the ankle (the capsule rests on       0.022
               the sole points)
=============  ==========================================================================================  ========

Visibility
----------
A landmark is tested with the segment from the eye to the landmark, shortened at the landmark end by ``margin`` (about
the size of a joint) so that a hand resting *on* the chest or a thigh is not hidden by it. For every primitive the
clearance ``c`` = (distance between that segment and the capsule axis) - radius is computed, fully vectorised over
landmarks, primitives and eye points (closest points of two segments, Ericson, "Real-Time Collision Detection" 5.1.9).
The occlusion by one primitive is ``smoothstep(-c / softness)``: none while the ray clears the surface, total once it
passes ``softness`` metres inside; visibility is the product of ``1 - occlusion`` over all primitives, so it falls off
smoothly at silhouettes and a ray that grazes two primitives is darkened by both.

**Contact points inside another body part.** A landmark placed in contact with another body part can lie *inside*
that part's capsule (a palm on the other arm's elbow sits at the elbow's joint centre, interlocked hands sit inside
each other's hand and forearm capsules, a hand on the hip inside the pelvis and thigh capsules). Its ray would start
inside the capsule and the landmark would be predicted hidden from every heading, so the contact could never be
scored. For a containing primitive (distance from the landmark to the capsule axis ``d < r``):

* a limb thin enough for a hand to close around it (:data:`WRAPPABLE`: arms, hands, shins, feet) does not occlude the
  point at all - the two touching limbs form one surface, seen wherever it faces the camera;
* a thicker part (trunk, head, thigh) occludes it as it occludes the surface point radially outward from its axis,
  ``c + r (x - c) / |x - c|`` (``c`` the closest axis point): a hand on the side of the hip facing the camera is
  seen, a hand behind the head or on the far hip is not. Within a quarter of the radius from the axis that side is
  undefined, and the occlusion fades out toward the axis (``smoothstep(d / (0.25 r))``).

**Derived midpoints** (shoulder_mid, hip_mid, ear_mid, eye_mid) are not seen on the body surface; a pose network
derives them from their two parents. A midpoint is therefore measured (a) when both parents are, or (b) when the body
region it stands for is in view, because a network places a hidden parent consistently with the visible region around
it (in a side view the far shoulder is drawn behind the near one, and the trunk's direction is plainly visible). Its
visibility is ``max(min(v_a, v_b), v_own)``, where ``v_own`` is its own ray test, with the primitives of both parents
counting as its own (the shoulder midpoint also owns the thorax and the neck it is the top of). The previous rule, the
minimum of the parents alone (the rule of observation confidences), made the trunk, neck and face invisible in every
side view, so the view planner could not choose the side views that sagittal movements need.

Primitives a landmark belongs to are skipped (it sits inside or on them, and pose networks localise joint centres from
whatever surface is visible). Ownership table:

==========================================  ===========================================================
landmarks                                   ignored primitives
==========================================  ===========================================================
nose, eyes, ears, head_top                  head (and, except head_top, a facing test against the head surface)
neck                                        neck, thorax, flank_l, flank_r
l_shoulder                                  l_upper_arm, flank_l
l_elbow                                     l_upper_arm, l_forearm
l_wrist, l_hand                             l_forearm, l_hand
pelvis                                      pelvis, abdomen, flank_l, flank_r, l_thigh, r_thigh
l_hip                                       pelvis, abdomen, flank_l, l_thigh
l_knee                                      l_thigh, l_shin
l_ankle, l_heel, l_big_toe, l_small_toe     l_shin, l_foot
==========================================  ===========================================================

(right side alike); a derived midpoint owns the primitives of both of its parents. Face landmarks (nose, eyes, ears)
are on the head's surface, so instead of the head itself occluding them they must face the eye: with ``n`` the outward
normal of the head capsule at the landmark and ``v`` the unit direction to the eye, the facing factor is
``smoothstep((n.v + 0.6) / 0.35)`` - fully visible up to about 15 degrees past the silhouette (ears are seen from the
front), hidden from about 53 degrees past it (the nose from behind). The crown (head_top) has no facing test: from below
it is still the top of the head's outline.

Units: metres for positions, radii, ``softness`` and ``margin``. Visibility arrays are float32 in [0, 1].
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np

from ..core.camera import CameraModel
from ..core.rot import rot_y
from ..core.skeleton_def import (
    BASE_LANDMARK_NAMES,
    DERIVED_PAIRS,
    JOINT_INDEX,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
    NUM_LANDMARKS,
)
from ..core.types import BodyScale

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------- tables
#: Primitive names (the order is the primitive axis of every array returned here).
PRIMITIVE_NAMES: tuple[str, ...] = (
    "head", "neck", "thorax", "abdomen", "pelvis", "flank_l", "flank_r",
    "l_upper_arm", "l_forearm", "l_hand", "r_upper_arm", "r_forearm", "r_hand",
    "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot",
)
NUM_PRIMITIVES = len(PRIMITIVE_NAMES)
PRIMITIVE_INDEX: dict[str, int] = {n: i for i, n in enumerate(PRIMITIVE_NAMES)}
#: "l", "r" or "" (midline) per primitive, for left/right colour coding when drawing.
PRIMITIVE_SIDE: tuple[str, ...] = tuple(
    "l" if n.startswith("l_") or n.endswith("_l") else "r" if n.startswith("r_") or n.endswith("_r") else ""
    for n in PRIMITIVE_NAMES
)
#: Capsule radius of each primitive as a fraction of stature (see the module docstring).
PRIMITIVE_RADIUS: dict[str, float] = {
    "head": 0.055, "neck": 0.035, "thorax": 0.070, "abdomen": 0.066, "pelvis": 0.050, "flank_l": 0.040,
    "flank_r": 0.040, "l_upper_arm": 0.030, "l_forearm": 0.024, "l_hand": 0.020, "r_upper_arm": 0.030,
    "r_forearm": 0.024, "r_hand": 0.020, "l_thigh": 0.048, "l_shin": 0.033, "l_foot": 0.022, "r_thigh": 0.048,
    "r_shin": 0.033, "r_foot": 0.022,
}
_RADIUS_FRACTION = np.array([PRIMITIVE_RADIUS[n] for n in PRIMITIVE_NAMES], dtype=np.float64)
_HEAD_HALF_LENGTH = 0.015  #: fraction of stature, half the length of the head capsule's axis
_HEAD_CENTRE = 0.12  #: head centre = ear_mid + this * (nose - ear_mid)
_SKULL_BASE_DROP = 0.043  #: skull base = ear_mid - this * stature along the head's up axis (landmark-only build)
_CHEST_SHARE = 0.17 / 0.288  #: chest joint between pelvis (0.530) and neck landmark (0.818) at rest

#: Default softness of silhouettes as a fraction of stature (about 2 cm for an adult).
DEFAULT_SOFTNESS = 0.012
#: Facing test of face landmarks: n.v at which a landmark is fully hidden / fully visible.
_FACE_HIDDEN = -0.6
_FACE_VISIBLE = -0.25

_OWNERS: dict[str, tuple[str, ...]] = {
    "nose": ("head",), "l_eye": ("head",), "r_eye": ("head",), "l_ear": ("head",), "r_ear": ("head",),
    "head_top": ("head",),
    "neck": ("neck", "thorax", "flank_l", "flank_r"),
    "pelvis": ("pelvis", "abdomen", "flank_l", "flank_r", "l_thigh", "r_thigh"),
}
for _s in ("l", "r"):
    _OWNERS[f"{_s}_shoulder"] = (f"{_s}_upper_arm", f"flank_{_s}")
    _OWNERS[f"{_s}_elbow"] = (f"{_s}_upper_arm", f"{_s}_forearm")
    _OWNERS[f"{_s}_wrist"] = (f"{_s}_forearm", f"{_s}_hand")
    _OWNERS[f"{_s}_hand"] = (f"{_s}_forearm", f"{_s}_hand")
    _OWNERS[f"{_s}_hip"] = ("pelvis", "abdomen", f"flank_{_s}", f"{_s}_thigh")
    _OWNERS[f"{_s}_knee"] = (f"{_s}_thigh", f"{_s}_shin")
    for _n in ("ankle", "heel", "big_toe", "small_toe"):
        _OWNERS[f"{_s}_{_n}"] = (f"{_s}_shin", f"{_s}_foot")
assert set(_OWNERS) == set(BASE_LANDMARK_NAMES), "every base landmark needs an ownership entry"

#: bool[NUM_BASE_LANDMARKS, NUM_PRIMITIVES]: primitives ignored when testing each base landmark.
OWNERSHIP = np.zeros((NUM_BASE_LANDMARKS, NUM_PRIMITIVES), dtype=bool)
for _name, _prims in _OWNERS.items():
    for _p in _prims:
        OWNERSHIP[LANDMARK_INDEX[_name], PRIMITIVE_INDEX[_p]] = True
#: Primitives a derived midpoint lies in besides those of its parents (the shoulder midpoint is the top of the thorax).
_DERIVED_EXTRA_OWNERS: dict[str, tuple[str, ...]] = {"shoulder_mid": ("thorax", "neck")}
#: bool[NUM_LANDMARKS, NUM_PRIMITIVES]: the same for every landmark; a derived midpoint owns its parents' primitives.
OWNERSHIP_ALL = np.concatenate(
    (OWNERSHIP, OWNERSHIP[DERIVED_PAIRS[:, 0]] | OWNERSHIP[DERIVED_PAIRS[:, 1]]), axis=0
)
for _name, _prims in _DERIVED_EXTRA_OWNERS.items():
    for _p in _prims:
        OWNERSHIP_ALL[LANDMARK_INDEX[_name], PRIMITIVE_INDEX[_p]] = True
#: Limbs thin enough for a hand to close around (arms, hands, shins, feet): a contact point inside one of them is
#: seen wherever the joined surface faces the camera, so the containing capsule does not occlude it.
WRAPPABLE = np.array([n.endswith(("_upper_arm", "_forearm", "_hand", "_shin", "_foot")) for n in PRIMITIVE_NAMES])
#: Contact point inside a thicker body part (trunk, head, thigh): the side of the part it is on decides, except within
#: this fraction of the radius from the axis, where that side is undefined and the part's occlusion fades out.
_CONTACT_AXIS = 0.25
#: Landmarks on the head's surface that must face the eye (the eye midpoint as well: it lies on the face). The crown
#: is left out: seen from below it is still the top of the head's outline, which is what a model reports as "head top".
_FACE = np.array([LANDMARK_INDEX[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "eye_mid")], np.intp)
_HEAD = PRIMITIVE_INDEX["head"]


class Capsules(NamedTuple):
    """Capsule primitives of one or more bodies (metres, the frame of the input positions)."""

    p0: np.ndarray  #: float32[..., NUM_PRIMITIVES, 3] axis start
    p1: np.ndarray  #: float32[..., NUM_PRIMITIVES, 3] axis end (equal to p0 for a sphere)
    radius: np.ndarray  #: float32[NUM_PRIMITIVES]


def _stature(scale: BodyScale | float | None) -> float:
    if scale is None:
        return 1.0
    if isinstance(scale, BodyScale):
        return float(scale.stature_m)
    value = float(scale)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"stature must be a positive number of metres, got {scale!r}")
    return value


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.maximum(n, 1e-12), fallback)


def body_primitives(
    joint_pos: np.ndarray | None, landmarks: np.ndarray, scale: BodyScale | float | None
) -> Capsules:
    """Capsules of the body volume (see the module docstring for the table).

    Args:
        joint_pos: ``[..., NUM_JOINTS, 3]`` joint positions (e.g. from ``fk.grounded_joints``), or ``None`` to build
            everything from landmarks (what the compiler has for a compiled pose). When given, the spine/chest, neck
            and head joints shape the trunk and neck and the hand-tip joints end the hands.
        landmarks: ``[..., NUM_LANDMARKS, 3]`` landmark positions in the same frame (metres).
        scale: the body scale (or the stature in metres; ``None`` = unit stature); radii are fractions of stature.

    Returns:
        :class:`Capsules` with ``p0``, ``p1`` of shape ``[..., NUM_PRIMITIVES, 3]`` and ``radius [NUM_PRIMITIVES]``.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.shape[-2:] != (NUM_LANDMARKS, 3):
        raise ValueError(f"landmarks must have shape [..., {NUM_LANDMARKS}, 3], got {lm.shape}")
    stature = _stature(scale)
    jp = None
    if joint_pos is not None:
        jp = np.asarray(joint_pos, dtype=np.float64)
        if jp.shape[-2:] != (NUM_JOINTS, 3):
            raise ValueError(f"joint_pos must have shape [..., {NUM_JOINTS}, 3], got {jp.shape}")

    def L(name: str) -> np.ndarray:
        return lm[..., LANDMARK_INDEX[name], :]

    up_default = np.array([0.0, 1.0, 0.0])
    pelvis, neck_lm = L("pelvis"), L("neck")
    trunk_up = _unit(neck_lm - pelvis, up_default)
    ear_mid, nose, head_top = L("ear_mid"), L("nose"), L("head_top")
    head_up = _unit(head_top - ear_mid, trunk_up)
    if jp is not None:
        chest_pt = jp[..., JOINT_INDEX["chest"], :]
        neck_base = jp[..., JOINT_INDEX["neck"], :]
        skull_base = jp[..., JOINT_INDEX["head"], :]
        l_tip = jp[..., JOINT_INDEX["l_hand_tip"], :]
        r_tip = jp[..., JOINT_INDEX["r_hand_tip"], :]
    else:
        chest_pt = pelvis + _CHEST_SHARE * (neck_lm - pelvis)
        neck_base = neck_lm
        skull_base = ear_mid - _SKULL_BASE_DROP * stature * head_up
        l_tip = L("l_wrist") + 2.0 * (L("l_hand") - L("l_wrist"))
        r_tip = L("r_wrist") + 2.0 * (L("r_hand") - L("r_wrist"))
    head_c = ear_mid + _HEAD_CENTRE * (nose - ear_mid)
    head_h = _HEAD_HALF_LENGTH * stature * head_up

    def flank(side: str) -> tuple[np.ndarray, np.ndarray]:
        hip = L(f"{side}_hip")
        low = pelvis + 0.8 * (hip - pelvis) + 0.25 * (chest_pt - pelvis)
        high = neck_lm + 0.55 * (L(f"{side}_shoulder") - neck_lm) - 0.035 * stature * trunk_up
        return low, high

    def foot(side: str) -> tuple[np.ndarray, np.ndarray]:
        heel, ankle = L(f"{side}_heel"), L(f"{side}_ankle")
        toe = 0.5 * (L(f"{side}_big_toe") + L(f"{side}_small_toe"))
        axis = _unit(toe - heel, np.array([0.0, 0.0, 1.0]))
        rel = ankle - heel
        up = _unit(rel - np.sum(rel * axis, axis=-1, keepdims=True) * axis, up_default)
        lift = PRIMITIVE_RADIUS[f"{side}_foot"] * stature * up
        return heel + lift, toe + lift

    fl, fr_ = flank("l"), flank("r")
    ft_l, ft_r = foot("l"), foot("r")
    ends = {
        "head": (head_c - head_h, head_c + head_h),
        "neck": (neck_base, skull_base),
        "thorax": (chest_pt, neck_base),
        "abdomen": (pelvis, chest_pt),
        "pelvis": (L("l_hip"), L("r_hip")),
        "flank_l": fl,
        "flank_r": fr_,
        "l_upper_arm": (L("l_shoulder"), L("l_elbow")),
        "l_forearm": (L("l_elbow"), L("l_wrist")),
        "l_hand": (L("l_wrist"), l_tip),
        "r_upper_arm": (L("r_shoulder"), L("r_elbow")),
        "r_forearm": (L("r_elbow"), L("r_wrist")),
        "r_hand": (L("r_wrist"), r_tip),
        "l_thigh": (L("l_hip"), L("l_knee")),
        "l_shin": (L("l_knee"), L("l_ankle")),
        "l_foot": ft_l,
        "r_thigh": (L("r_hip"), L("r_knee")),
        "r_shin": (L("r_knee"), L("r_ankle")),
        "r_foot": ft_r,
    }
    lead = np.broadcast_shapes(lm.shape[:-2], () if jp is None else jp.shape[:-2])
    p0 = np.stack([np.broadcast_to(ends[n][0], lead + (3,)) for n in PRIMITIVE_NAMES], axis=-2)
    p1 = np.stack([np.broadcast_to(ends[n][1], lead + (3,)) for n in PRIMITIVE_NAMES], axis=-2)
    radius = (_RADIUS_FRACTION * stature).astype(np.float32)
    return Capsules(p0.astype(np.float32), p1.astype(np.float32), radius)


# ------------------------------------------------------------------------------------------------------- geometry
def _segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Distance between segments ``p1-q1`` and ``p2-q2`` (broadcasting ``[..., 3]``), float64.

    Closest points of two segments as in Ericson, "Real-Time Collision Detection" (2005), section 5.1.9, with every
    branch written as a ``np.where`` so that any number of segment pairs is handled at once.
    """
    eps = 1e-18
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    a_ok = a > eps
    e_ok = e > eps
    safe_a = np.where(a_ok, a, 1.0)
    safe_e = np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    s = np.where(denom > eps * np.maximum(a * e, eps), np.clip((b * f - c * e) / np.where(denom > 0, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / safe_e
    s = np.where(t < 0.0, np.clip(-c / safe_a, 0.0, 1.0), np.where(t > 1.0, np.clip((b - c) / safe_a, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    # Degenerate second segment (a sphere): closest point on the first segment to it.
    s = np.where(e_ok, s, np.clip(-c / safe_a, 0.0, 1.0))
    t = np.where(e_ok, t, 0.0)
    # Degenerate first segment (a point).
    t = np.where(a_ok, t, np.clip(f / safe_e, 0.0, 1.0) * e_ok)
    s = np.where(a_ok, s, 0.0)
    diff = (p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _contact_targets(
    x: np.ndarray, p0: np.ndarray, p1: np.ndarray, radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each point is tested against each primitive, and how much that primitive's occlusion counts.

    ``x [..., L, 1, 3]`` points, ``p0`` / ``p1 [..., 1, P, 3]`` capsule axes, ``radius [P]``. A point inside a capsule
    (closer to its axis than the radius) is a contact point: a :data:`WRAPPABLE` capsule does not occlude it (weight
    0); a thicker one is tested at the surface point radially outward from its axis, with its occlusion faded out
    within ``_CONTACT_AXIS`` of the radius from the axis. Returns ``(target [..., L, P, 3], weight [..., L, P],
    inside [..., L, P])``.
    """
    ab = p1 - p0  # [..., P, 3]
    denom = np.maximum(np.sum(ab * ab, axis=-1), 1e-18)
    t = np.clip(np.sum((x - p0) * ab, axis=-1) / denom, 0.0, 1.0)  # [..., L, P]
    closest = p0 + ab * t[..., None]
    offset = x - closest
    d = np.linalg.norm(offset, axis=-1)
    inside = d < radius
    surface = closest + offset / np.maximum(d, 1e-12)[..., None] * radius[:, None]
    target = np.where(inside[..., None], surface, x)
    side = _smoothstep(d / (_CONTACT_AXIS * radius))
    weight = np.where(inside, np.where(WRAPPABLE, 0.0, side), 1.0)
    return target, weight, inside


def landmark_visibility(
    landmarks_b: np.ndarray,
    primitives: Capsules,
    eye_b: np.ndarray,
    softness: float = 0.02,
    margin: float | None = None,
) -> np.ndarray:
    """Visibility in [0, 1] of every landmark from the eye point(s) (see the module docstring).

    Args:
        landmarks_b: ``[..., NUM_LANDMARKS, 3]`` landmark positions (metres); the derived midpoints are tested at the
            positions given here (the midpoints of their parents, as ``posekiosk.kinematics.fk`` computes them).
        primitives: capsules of the same body (``body_primitives``), ``p0`` / ``p1`` ``[..., NUM_PRIMITIVES, 3]``.
        eye_b: ``[..., 3]`` eye point(s) in the same frame. Leading dimensions of the three inputs broadcast, so one
            body seen from ``H`` eye points is ``landmarks [L, 3]``, ``primitives [P, 3]``, ``eye [H, 3]`` -> ``[H, L]``.
        softness: metres over which a ray passing into a capsule goes from unoccluded to fully occluded.
        margin: metres cut from the landmark end of each ray so contact with a surface does not count as occlusion
            (default 1.5 * ``softness``).

    Returns:
        float32 ``[..., NUM_LANDMARKS]``; a derived midpoint gets ``max(min(parents), its own ray test)``.
    """
    if softness <= 0.0:
        raise ValueError("softness must be positive")
    margin = 1.5 * softness if margin is None else float(margin)
    lm = np.asarray(landmarks_b, dtype=np.float64)
    if lm.shape[-2:] != (NUM_LANDMARKS, 3):
        raise ValueError(f"landmarks must have shape [..., {NUM_LANDMARKS}, 3], got {lm.shape}")
    eye = np.asarray(eye_b, dtype=np.float64)
    if eye.shape[-1:] != (3,):
        raise ValueError(f"eye_b must have a trailing dimension of 3, got {eye.shape}")
    p0 = np.asarray(primitives.p0, dtype=np.float64)
    p1 = np.asarray(primitives.p1, dtype=np.float64)
    radius = np.asarray(primitives.radius, dtype=np.float64)
    x = lm[..., :, None, :]  # [..., L, 1, 3]: base landmarks and derived midpoints alike
    q0, q1 = p0[..., None, :, :], p1[..., None, :, :]  # [..., 1, P, 3]
    target, weight, inside = _contact_targets(x, q0, q1, radius)  # [..., L, P, 3], [..., L, P]
    e = eye[..., None, None, :]  # [..., 1, 1, 3]
    if bool(np.any(inside & ~OWNERSHIP_ALL)):
        ray = target - e  # [..., L, P, 3]: contact points are tested per primitive
    else:
        target = x
        ray = x - e  # [..., L, 1, 3]
    length = np.linalg.norm(ray, axis=-1, keepdims=True)
    end = target - ray / np.maximum(length, 1e-12) * np.minimum(margin, 0.5 * length)
    dist = _segment_distance(e, end, q0, q1)  # [..., L, P]
    clearance = dist - radius
    occlusion = _smoothstep(-clearance / softness) * weight
    occlusion = np.where(OWNERSHIP_ALL, 0.0, occlusion)
    vis = np.prod(1.0 - occlusion, axis=-1)  # [..., L]
    # Face landmarks lie on the head's surface: they must face the eye.
    face = lm[..., _FACE, :]
    h0 = p0[..., _HEAD, :][..., None, :]
    h1 = p1[..., _HEAD, :][..., None, :]
    axis = h1 - h0
    t = np.clip(np.sum((face - h0) * axis, axis=-1) / np.maximum(np.sum(axis * axis, axis=-1), 1e-18), 0.0, 1.0)
    normal = face - (h0 + axis * t[..., None])
    normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    to_eye = eye[..., None, :] - face
    to_eye = to_eye / np.maximum(np.linalg.norm(to_eye, axis=-1, keepdims=True), 1e-12)
    cos = np.sum(normal * to_eye, axis=-1)
    facing = _smoothstep((cos - _FACE_HIDDEN) / (_FACE_VISIBLE - _FACE_HIDDEN))
    vis[..., _FACE] = vis[..., _FACE] * facing
    # Derived midpoints: measured through both parents, or through the body region they stand for.
    parents = np.minimum(vis[..., DERIVED_PAIRS[:, 0]], vis[..., DERIVED_PAIRS[:, 1]])
    vis[..., NUM_BASE_LANDMARKS:] = np.maximum(parents, vis[..., NUM_BASE_LANDMARKS:])
    return np.clip(vis, 0.0, 1.0).astype(np.float32)


def eye_points_for_headings(camera: CameraModel, root_distance_m: float, headings: np.ndarray) -> np.ndarray:
    """Camera centre in the body frame for a body standing ``root_distance_m`` in front of the camera.

    The body's floor point is ``root_w = (0, 0, -d)`` in the world frame of docs/ARCHITECTURE.md section 4 and
    ``P_w = root_w + R_y(heading) P_b``, so the camera centre ``C_w`` is ``R_y(heading)^T (C_w - root_w)`` in B.
    Returns ``float64[H, 3]``.
    """
    d = float(root_distance_m)
    if not np.isfinite(d) or d <= 0.0:
        raise ValueError("root_distance_m must be a positive distance")
    psi = np.atleast_1d(np.asarray(headings, dtype=np.float64))
    rel = np.asarray(camera.centre_w, dtype=np.float64) - np.array([0.0, 0.0, -d])
    r = rot_y(psi).astype(np.float64)  # [H, 3, 3] body -> world
    return np.einsum("hji,j->hi", r, rel)


def visibility_for_headings(
    landmarks_b: np.ndarray,
    scale_stature: float,
    camera: CameraModel,
    root_distance_m: float,
    headings: np.ndarray,
    softness: float | None = None,
) -> np.ndarray:
    """Predicted landmark visibility of grounded body poses seen by the camera at several headings.

    Args:
        landmarks_b: ``[NUM_LANDMARKS, 3]`` grounded landmarks in metres for a person of ``scale_stature`` (for a
            unit-stature compiled pose, multiply by the stature first), or ``[N, NUM_LANDMARKS, 3]`` for ``N`` poses
            of that person (one vectorised pass).
        scale_stature: the person's stature in metres (scales the capsule radii).
        camera: the installation camera; only its centre matters for occlusion (field of view and image bounds are
            not considered here).
        root_distance_m: distance of the body's floor point in front of the camera (``d = -Z``).
        headings: ``[H]`` radians, 0 = facing the kiosk, positive = turned toward the person's own left.
        softness: metres (default ``DEFAULT_SOFTNESS * scale_stature``).

    Returns:
        float32 ``[H, NUM_LANDMARKS]`` (``[N, H, NUM_LANDMARKS]`` for several poses).
    """
    lm = np.asarray(landmarks_b, dtype=np.float64)
    if lm.shape[-2:] != (NUM_LANDMARKS, 3) or lm.ndim not in (2, 3):
        raise ValueError(f"landmarks_b must have shape [{NUM_LANDMARKS}, 3] or [N, {NUM_LANDMARKS}, 3], got {lm.shape}")
    stature = _stature(scale_stature)
    prims = body_primitives(None, lm, stature)
    eyes = eye_points_for_headings(camera, root_distance_m, headings)
    soft = DEFAULT_SOFTNESS * stature if softness is None else float(softness)
    if lm.ndim == 3:  # [N, 1, L, 3] against eyes [H, 3]: [N, H, L]
        prims = Capsules(prims.p0[:, None], prims.p1[:, None], prims.radius)
        lm = lm[:, None]
    return landmark_visibility(lm, prims, eyes, softness=soft)


__all__ = [
    "PRIMITIVE_NAMES", "NUM_PRIMITIVES", "PRIMITIVE_INDEX", "PRIMITIVE_SIDE", "PRIMITIVE_RADIUS", "DEFAULT_SOFTNESS",
    "OWNERSHIP", "OWNERSHIP_ALL", "Capsules", "body_primitives", "landmark_visibility", "eye_points_for_headings",
    "visibility_for_headings",
]
