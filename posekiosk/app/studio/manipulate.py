"""Direct manipulation of the studio mannequin (pure NumPy over :mod:`posekiosk.kinematics.ik`; no Qt).

docs/UI_DESIGN.md section 8 "Direct manipulation", research note R10 sections 5 and 10.3. One pointer drags one handle;
what a drag does depends on the handle:

==============  =====================================================================================================
handle          drag
==============  =====================================================================================================
wrist / ankle   two-bone IK of the arm / leg (``ik.move_limb_end``), the elbow / knee swivel carried along. A foot near
                the floor slides flat on it and never sinks below it.
elbow / knee    with the hand / foot pinned (a planted foot is pinned unless the author unpinned it): turns the elbow /
                knee about the shoulder-wrist / hip-ankle line (``ik.set_swivel``); otherwise points the upper arm /
                thigh at the pointer (``ik.set_bone_direction``), the forearm / shin following.
chest / head    bends the trunk / neck toward the pointer (``ik.bend_spine``) over the pinned limbs.
pelvis          moves the pelvis with the pinned limbs held in place (``ik.move_pelvis``): squat, lunge, weight shift.
==============  =====================================================================================================

Every drag is computed from the pose at the start of the gesture (exactly reversible, no drift) and the pointer is
turned into a target on the plane through the handle that faces the viewer; :meth:`Drag.depth_target` moves the
target along the viewing direction instead (the depth control). Joint limits are always on (the IK enforces them);
when a limit or the reach of a limb stops the handle short of the pointer, :class:`DragResult` says where
(``limit``), so the stage can draw a soft arc there.

Positions are unit stature in the body frame. A pose is grounded (pelvis above the origin, lowest sole on the floor),
so a pelvis or trunk edit over planted feet changes which frame the new pose lives in; :attr:`DragResult.offset` is
the *display offset* that keeps the pinned limbs (or, for limb drags, the pelvis) where they were on the screen.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ...core.rot import q_mirror_x
from ...core.skeleton_def import END_JOINTS, JOINT_INDEX, JOINT_MIRROR, JOINT_NAMES, LANDMARK_INDEX, NUM_JOINTS
from ...core.types import Pose
from ...kinematics import ik
from ...kinematics.anatomy import ANGLE_NAMES, from_quat, to_quat
from ...kinematics.limits import JOINT_LIMITS
from ...kinematics.poseops import mirror_pose
from ..render import mannequin_geo as mg

#: Handles offered on the stage (the mannequin draws them).
HANDLES: tuple[str, ...] = tuple(mg.HANDLE_JOINTS)
HANDLE_LIMB: dict[str, str] = {
    "l_wrist": "l_arm", "l_elbow": "l_arm", "r_wrist": "r_arm", "r_elbow": "r_arm",
    "l_ankle": "l_leg", "l_knee": "l_leg", "r_ankle": "r_leg", "r_knee": "r_leg",
}
LIMB_END: dict[str, str] = {"l_arm": "l_wrist", "r_arm": "r_wrist", "l_leg": "l_ankle", "r_leg": "r_ankle"}
LIMB_MID: dict[str, str] = {"l_arm": "l_elbow", "r_arm": "r_elbow", "l_leg": "l_knee", "r_leg": "r_knee"}
LIMB_ROOT: dict[str, str] = {"l_arm": "l_shoulder", "r_arm": "r_shoulder", "l_leg": "l_hip", "r_leg": "r_hip"}
#: Joints whose anatomical angles the numbers panel shows for a handle.
PANEL_JOINTS: dict[str, tuple[str, ...]] = {
    "l_wrist": ("l_shoulder", "l_elbow", "l_wrist"), "r_wrist": ("r_shoulder", "r_elbow", "r_wrist"),
    "l_elbow": ("l_shoulder", "l_elbow"), "r_elbow": ("r_shoulder", "r_elbow"),
    "l_ankle": ("l_hip", "l_knee", "l_ankle"), "r_ankle": ("r_hip", "r_knee", "r_ankle"),
    "l_knee": ("l_hip", "l_knee"), "r_knee": ("r_hip", "r_knee"),
    "head": ("neck", "head"), "chest": ("spine", "chest"), "pelvis": ("pelvis",),
}
#: Joints "reset" returns to neutral for a handle.
RESET_JOINTS: dict[str, tuple[str, ...]] = {
    "l_wrist": ("l_clavicle", "l_shoulder", "l_elbow", "l_wrist"),
    "r_wrist": ("r_clavicle", "r_shoulder", "r_elbow", "r_wrist"),
    "l_elbow": ("l_clavicle", "l_shoulder", "l_elbow", "l_wrist"),
    "r_elbow": ("r_clavicle", "r_shoulder", "r_elbow", "r_wrist"),
    "l_ankle": ("l_hip", "l_knee", "l_ankle"), "r_ankle": ("r_hip", "r_knee", "r_ankle"),
    "l_knee": ("l_hip", "l_knee", "l_ankle"), "r_knee": ("r_hip", "r_knee", "r_ankle"),
    "head": ("neck", "head"), "chest": ("spine", "chest", "l_clavicle", "r_clavicle"),
    "pelvis": ("pelvis", "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle"),
}
#: Scoring segments that belong to a handle (numbers panel: importance / tolerance).
HANDLE_SEGMENTS: dict[str, tuple[str, ...]] = {
    "l_wrist": ("l_upper_arm", "l_forearm", "l_hand"), "r_wrist": ("r_upper_arm", "r_forearm", "r_hand"),
    "l_elbow": ("l_upper_arm", "l_forearm"), "r_elbow": ("r_upper_arm", "r_forearm"),
    "l_ankle": ("l_thigh", "l_shin", "l_foot"), "r_ankle": ("r_thigh", "r_shin", "r_foot"),
    "l_knee": ("l_thigh", "l_shin"), "r_knee": ("r_thigh", "r_shin"),
    "head": ("neck", "ear_line", "face"), "chest": ("trunk", "shoulder_line"), "pelvis": ("pelvis_line", "trunk"),
}
#: The handle that best shows a scoring segment (for "show me").
SEGMENT_HANDLE: dict[str, str] = {
    "l_upper_arm": "l_elbow", "l_forearm": "l_wrist", "l_hand": "l_wrist",
    "r_upper_arm": "r_elbow", "r_forearm": "r_wrist", "r_hand": "r_wrist",
    "l_thigh": "l_knee", "l_shin": "l_ankle", "l_foot": "l_ankle", "l_instep": "l_ankle",
    "r_thigh": "r_knee", "r_shin": "r_ankle", "r_foot": "r_ankle", "r_instep": "r_ankle",
    "trunk": "chest", "shoulder_line": "chest", "pelvis_line": "pelvis",
    "neck": "head", "ear_line": "head", "face": "head",
}
#: The handle of a landmark (relations).
LANDMARK_HANDLE: dict[str, str] = {
    "l_wrist": "l_wrist", "r_wrist": "r_wrist", "l_hand": "l_wrist", "r_hand": "r_wrist",
    "l_elbow": "l_elbow", "r_elbow": "r_elbow", "l_knee": "l_knee", "r_knee": "r_knee",
    "l_ankle": "l_ankle", "r_ankle": "r_ankle", "l_hip": "pelvis", "r_hip": "pelvis", "hip_mid": "pelvis",
    "pelvis": "pelvis", "l_shoulder": "chest", "r_shoulder": "chest", "shoulder_mid": "chest", "ear_mid": "head",
    "nose": "head", "head_top": "head",
}
#: The joint whose rotation a handle's angle edit / limit check concerns first.
JOINT_HANDLE: dict[str, str] = {
    "l_clavicle": "chest", "r_clavicle": "chest", "l_shoulder": "l_elbow", "r_shoulder": "r_elbow",
    "l_elbow": "l_wrist", "r_elbow": "r_wrist", "l_wrist": "l_wrist", "r_wrist": "r_wrist",
    "l_hip": "l_knee", "r_hip": "r_knee", "l_knee": "l_ankle", "r_knee": "r_ankle", "l_ankle": "l_ankle",
    "r_ankle": "r_ankle", "pelvis": "pelvis", "spine": "chest", "chest": "chest", "neck": "head", "head": "head",
}
SNAP_TARGETS: tuple[str, ...] = ("hip", "knee", "elbow", "head", "instep", "hand")

#: A foot whose ankle is closer than this to the floor slides flat on it.
FLOOR_ANKLE = 0.039
_FLOOR_SLIDE = 0.07
_MISS = 0.012  #: unit stature (about 2 cm): a handle this far short of the pointer has hit a limit or its reach
_MISS_DEG = 3.5  #: the same for direction drags (elbow, knee, trunk, head)
_SIDED = ("clavicle", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")


def _unit(v: np.ndarray) -> tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-12 else v * 0.0), n


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    ua, na = _unit(a)
    ub, nb = _unit(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ ub)))))


# ================================================================================================ geometry helpers
def handle_points(pose: Pose | np.ndarray, names: Iterable[str] = HANDLES) -> dict[str, np.ndarray]:
    """3D anchor of each handle in the grounded frame of ``pose`` - exactly where the mannequin draws it."""
    fr = ik.body_frames(pose)
    names = tuple(names)
    pts = mg.handle_points(fr.pos.astype(np.float32), fr.landmarks.astype(np.float32), names)
    return {n: pts[i].astype(np.float64) for i, n in enumerate(names)}


def supporting_limbs(pose: Pose | np.ndarray) -> set[str]:
    fr = ik.body_frames(pose)
    return {limb for limb, on in zip(("l_leg", "r_leg"), fr.support, strict=True) if on}


def effective_pins(pose: Pose | np.ndarray, overrides: Mapping[str, bool] | None = None) -> set[str]:
    """Limbs held in place during pelvis and trunk edits: planted feet (unless unpinned) and pinned hands."""
    pins = supporting_limbs(pose)
    for limb, on in (overrides or {}).items():
        if limb not in ik.LIMBS:
            continue
        if on:
            pins.add(limb)
        else:
            pins.discard(limb)
    return pins


# ======================================================================================================= dragging
@dataclass(slots=True)
class Limit:
    """Where a drag was stopped short of the pointer (display coordinates, unit stature)."""

    handle: str
    achieved: np.ndarray  #: where the handle went
    wanted: np.ndarray  #: where the pointer asked it to go


@dataclass(slots=True)
class DragResult:
    pose: Pose
    offset: np.ndarray  #: display offset of ``pose`` (add to its grounded positions to draw it in place)
    limit: Limit | None = None
    blocked: str = ""  #: why nothing could move ("no_pins": a pelvis drag with nothing pinned)


@dataclass(slots=True)
class Drag:
    """One gesture on one handle (see the module docstring). Coordinates are those of ``pose0``'s grounded frame."""

    handle: str
    pose0: Pose
    anchor0: np.ndarray  #: the handle's point at the start
    normal: np.ndarray  #: unit vector toward the viewer; the drag plane is perpendicular to it
    offset0: np.ndarray  #: display offset of pose0
    pins: frozenset[str]
    mode: str  #: "limb_end" | "swivel" | "bone" | "spine" | "pelvis"
    limb: str = ""
    symmetric: bool = False
    pins_obj: ik.Pins | None = None
    swivel0: float = 0.0
    depth: float = 0.0  #: displacement along ``normal`` added by the depth control
    plane_point: np.ndarray = field(default_factory=lambda: np.zeros(3))  #: last in-plane target (for depth)

    # ------------------------------------------------------------------ targets
    def ray_target(self, ray_origin_disp: np.ndarray, ray_dir: np.ndarray) -> np.ndarray:
        """Pointer ray (display coordinates) -> target on the drag plane (pose0 frame)."""
        o = np.asarray(ray_origin_disp, dtype=np.float64) - self.offset0
        d, dn = _unit(np.asarray(ray_dir, dtype=np.float64))
        p0 = self.anchor0 + self.normal * self.depth
        denom = float(d @ self.normal)
        if dn < 1e-9 or abs(denom) < 1e-6:
            return p0.copy()
        t = float((p0 - o) @ self.normal) / denom
        hit = o + t * d
        self.plane_point = hit - self.normal * self.depth
        return hit

    def depth_target(self, depth: float) -> np.ndarray:
        """Target after moving the handle ``depth`` (unit stature) toward the viewer (negative = away)."""
        self.depth = float(depth)
        base = self.plane_point if np.any(self.plane_point) else self.anchor0
        return base + self.normal * self.depth


def begin_drag(pose: Pose, handle: str, view_dir: np.ndarray, offset: np.ndarray | None = None,
               pin_overrides: Mapping[str, bool] | None = None, symmetric: bool = False) -> Drag:
    """Start a gesture on ``handle``. ``view_dir`` points from the viewer into the scene (camera forward)."""
    if handle not in HANDLES:
        raise ValueError(f"unknown handle {handle!r}")
    pose0 = pose.copy()
    anchor = handle_points(pose0, (handle,))[handle]
    n, nn = _unit(-np.asarray(view_dir, dtype=np.float64))
    if nn < 1e-9:
        n = np.array([0.0, 0.0, 1.0])
    pins = effective_pins(pose0, pin_overrides)
    limb = HANDLE_LIMB.get(handle, "")
    if handle in ("l_wrist", "r_wrist", "l_ankle", "r_ankle"):
        mode = "limb_end"
    elif handle in ("l_elbow", "r_elbow", "l_knee", "r_knee"):
        mode = "swivel" if limb in pins and _bent(pose0, limb) else "bone"
    elif handle in ("chest", "head"):
        mode = "spine"
    else:
        mode = "pelvis"
    drag = Drag(handle=handle, pose0=pose0, anchor0=anchor, normal=n,
                offset0=np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64).copy(),
                pins=frozenset(pins), mode=mode, limb=limb, symmetric=symmetric)
    drag.plane_point = anchor.copy()
    if mode in ("spine", "pelvis"):
        drag.pins_obj = ik.Pins.capture(pose0, None, [lb for lb in ik.LIMBS if lb in pins])
    if mode == "swivel":
        drag.swivel0 = ik.get_swivel(pose0, None, limb)
    return drag


def _bent(pose: Pose, limb: str) -> bool:
    """The limb is bent enough for its swivel to be meaningful (straight limbs have no elbow / knee circle)."""
    fr = ik.body_frames(pose)
    root = fr.pos[JOINT_INDEX[LIMB_ROOT[limb]]]
    mid = fr.pos[JOINT_INDEX[LIMB_MID[limb]]]
    end = fr.pos[JOINT_INDEX[LIMB_END[limb]]]
    return _angle_deg(mid - root, end - mid) > 12.0


def drag_to(drag: Drag, target: np.ndarray) -> DragResult:
    """The pose for the pointer at ``target`` (pose0 frame). Pure function of ``drag`` and ``target``."""
    t = np.asarray(target, dtype=np.float64).copy()
    p0 = drag.pose0
    if drag.symmetric and drag.mode in ("spine", "pelvis"):
        t[0] = drag.anchor0[0]  # symmetric editing keeps the trunk in the sagittal plane
    blocked = ""
    if drag.mode == "limb_end":
        if drag.limb.endswith("leg"):
            t[1] = max(t[1], FLOOR_ANKLE)
            keep = t[1] < _FLOOR_SLIDE
        else:
            keep = False
        new = ik.move_limb_end(p0, None, drag.limb, t, keep_swivel=True, keep_end_orientation=keep)
    elif drag.mode == "swivel":
        new = _swivel_to(p0, drag, t)
    elif drag.mode == "bone":
        fr = ik.body_frames(p0)
        root_pos = fr.pos[JOINT_INDEX[LIMB_ROOT[drag.limb]]]
        direction = t - root_pos
        if float(np.linalg.norm(direction)) < 1e-6:
            new = p0.copy()
        else:
            new = ik.set_bone_direction(p0, LIMB_ROOT[drag.limb], direction)
    elif drag.mode == "spine":
        effector = "head" if drag.handle == "head" else "chest"
        new = ik.bend_spine(p0, None, t, effector, drag.pins_obj)
    else:
        if not drag.pins:
            new, blocked = p0.copy(), "no_pins"
        else:
            new = ik.move_pelvis(p0, None, t, drag.pins_obj)
    if drag.symmetric:
        new = symmetrize(p0, new)
    offset = drag.offset0 + _frame_shift(drag, new)
    limit = _limit(drag, new, t, offset) if not blocked else None
    return DragResult(new, offset, limit, blocked)


def _swivel_to(p0: Pose, drag: Drag, target: np.ndarray) -> Pose:
    limb = drag.limb
    fr = ik.body_frames(p0)
    root = fr.pos[JOINT_INDEX[LIMB_ROOT[limb]]]
    mid = fr.pos[JOINT_INDEX[LIMB_MID[limb]]]
    end = fr.pos[JOINT_INDEX[LIMB_END[limb]]]
    n, _ = _unit(end - root)
    w_cur, wc = _unit((mid - root) - float((mid - root) @ n) * n)
    w_des, wd = _unit((target - root) - float((target - root) @ n) * n)
    if wc < 1e-6 or wd < 1e-6:
        return p0.copy()
    delta = math.atan2(float(np.cross(w_cur, w_des) @ n), float(w_cur @ w_des))
    best: tuple[float, Pose] | None = None
    for sign in (1.0, -1.0):
        cand = ik.set_swivel(p0, None, limb, drag.swivel0 + sign * delta)
        m = ik.body_frames(cand).pos[JOINT_INDEX[LIMB_MID[limb]]]
        d = float(np.linalg.norm(m - target))
        if best is None or d < best[0]:
            best = (d, cand)
    assert best is not None
    return best[1]


def _frame_shift(drag: Drag, new: Pose) -> np.ndarray:
    """Translation from ``new``'s grounded frame to pose0's (what keeps the anchoring parts still on screen)."""
    if drag.mode in ("spine", "pelvis") and drag.pins_obj is not None and len(drag.pins_obj):
        return np.asarray(drag.pins_obj.offset(new, None), dtype=np.float64)
    a = ik.body_frames(drag.pose0).pos[0]
    b = ik.body_frames(new).pos[0]
    return np.asarray(a - b, dtype=np.float64)


def _limit(drag: Drag, new: Pose, wanted: np.ndarray, offset: np.ndarray) -> Limit | None:
    """Where the handle stopped short of ``wanted`` (display coordinates), if it did."""
    shift = offset - drag.offset0
    achieved = handle_points(new, (drag.handle,))[drag.handle] + shift
    hit = False
    if drag.mode in ("limb_end", "pelvis"):
        hit = float(np.linalg.norm(achieved - wanted)) > _MISS
    elif drag.mode == "swivel":
        fr = ik.body_frames(drag.pose0)
        root = fr.pos[JOINT_INDEX[LIMB_ROOT[drag.limb]]]
        end = fr.pos[JOINT_INDEX[LIMB_END[drag.limb]]]
        n, _ = _unit(end - root)
        a = (achieved - root) - float((achieved - root) @ n) * n
        w = (wanted - root) - float((wanted - root) @ n) * n
        hit = _angle_deg(a, w) > 2.0 * _MISS_DEG
    else:
        fr = ik.body_frames(drag.pose0)
        pivot = fr.pos[JOINT_INDEX[LIMB_ROOT[drag.limb]]] if drag.mode == "bone" else fr.pos[0]
        hit = _angle_deg(achieved - pivot, wanted - pivot) > _MISS_DEG
    if not hit:
        return None
    return Limit(drag.handle, achieved + drag.offset0, wanted + drag.offset0)


# ==================================================================================================== whole poses
def _mirror_of(j: int) -> int:
    return int(JOINT_MIRROR[j])


def symmetrize(before: Pose, after: Pose) -> Pose:
    """Symmetric editing: copy every changed joint to its mirror twin; changed midline joints lose their lateral
    bend and twist (they stay in the sagittal plane)."""
    qa = np.asarray(after.quat, dtype=np.float32).copy()
    qb = np.asarray(before.quat, dtype=np.float32)
    changed = [j for j in range(NUM_JOINTS)
               if JOINT_NAMES[j] not in END_JOINTS and not np.allclose(qa[j], qb[j], atol=1e-7)]
    for j in changed:
        m = _mirror_of(j)
        if m != j:
            qa[m] = q_mirror_x(qa[j])
        else:
            w, x = float(qa[j, 0]), float(qa[j, 1])
            n = math.hypot(w, x)
            qa[j] = (w / n, x / n, 0.0, 0.0) if n > 1e-9 else (1.0, 0.0, 0.0, 0.0)
    return Pose(qa)


def mirror_copy(pose: Pose, source_side: str = "l") -> Pose:
    """Copy one side onto the other as its mirror image ("copy left to right" with ``source_side='l'``)."""
    if source_side not in ("l", "r"):
        raise ValueError("source_side must be 'l' or 'r'")
    dest = "r" if source_side == "l" else "l"
    out = np.asarray(pose.quat, dtype=np.float32).copy()
    mirrored = mirror_pose(pose).quat
    for stem in _SIDED:
        j = JOINT_INDEX[f"{dest}_{stem}"]
        out[j] = mirrored[j]
    return Pose(out)


def mirror_flip(pose: Pose) -> Pose:
    """The whole pose mirrored left/right."""
    return mirror_pose(pose)


def reset_joints(pose: Pose, joints: Iterable[str]) -> Pose:
    out = np.asarray(pose.quat, dtype=np.float32).copy()
    for name in joints:
        out[JOINT_INDEX[name]] = (1.0, 0.0, 0.0, 0.0)
    return Pose(out)


#: Where the elbow naturally points for each snap (body frame, x toward the snapping arm's own side): hands on the
#: hips are akimbo (elbows out), hands behind the head open the elbows wide, a clasp in front keeps them low and out.
#: ``None`` keeps the elbow's current swivel (the opposite-elbow grip depends on where that elbow is).
_SNAP_ELBOW: dict[str, tuple[float, float, float] | None] = {
    "hip": (1.0, -0.15, -0.30), "knee": (0.7, 0.0, 0.25), "head": (1.0, 0.25, 0.35), "instep": (0.4, 0.0, -0.6),
    "hand": (0.8, -0.5, 0.2), "elbow": None,
}
_SWIVEL_STEPS = 24


def _snap_spot(pose: Pose, side: str, target: str) -> tuple[str, np.ndarray]:
    """``(landmark, offset)`` of the spot the palm of ``side`` goes to for ``target`` (see :func:`snap_hand`)."""
    other = "r" if side == "l" else "l"
    sx = 1.0 if side == "l" else -1.0
    fr = ik.body_frames(pose)
    lm = fr.landmarks
    if target == "hip":
        return f"{side}_hip", np.array([sx * 0.065, 0.05, 0.0])
    if target == "knee":
        return f"{side}_knee", np.array([0.0, 0.015, 0.05])
    if target == "elbow":
        return f"{other}_elbow", np.zeros(3)
    if target == "hand":
        return f"{other}_hand", np.zeros(3)
    if target == "head":
        head_rot = fr.rot[JOINT_INDEX["head"]]
        spot = fr.pos[JOINT_INDEX["head"]] + head_rot @ np.array([sx * 0.02, 0.055, -0.085])
        return "ear_mid", spot - lm[LANDMARK_INDEX["ear_mid"]]
    # instep: on top of the foot, between the ankle and the toes
    ankle = lm[LANDMARK_INDEX[f"{side}_ankle"]]
    toe = lm[LANDMARK_INDEX[f"{side}_big_toe"]]
    foot_up = fr.rot[JOINT_INDEX[f"{side}_ankle"]][:, 1]
    return f"{side}_ankle", 0.5 * (ankle + toe) + 0.03 * foot_up - ankle


def _natural_swivel(pose: Pose, side: str, prefer: tuple[float, float, float]) -> Pose:
    """``pose`` with the elbow of arm ``side`` turned (wrist fixed) to point as close to ``prefer`` as the limits allow."""
    limb = f"{side}_arm"
    want, _ = _unit(np.array([prefer[0] * (1.0 if side == "l" else -1.0), prefer[1], prefer[2]]))
    s0 = ik.get_swivel(pose, None, limb)
    best: tuple[float, Pose] = (-2.0, pose)
    for k in range(_SWIVEL_STEPS):
        cand = ik.set_swivel(pose, None, limb, s0 + 2.0 * math.pi * k / _SWIVEL_STEPS)
        fr = ik.body_frames(cand)
        upper, _ = _unit(fr.pos[JOINT_INDEX[f"{side}_elbow"]] - fr.pos[JOINT_INDEX[f"{side}_shoulder"]])
        fore, _ = _unit(fr.pos[JOINT_INDEX[f"{side}_elbow"]] - fr.pos[JOINT_INDEX[f"{side}_wrist"]])
        score = float(upper @ want) + 0.5 * float(fore @ want)  # the elbow tip points along ``want``
        if score > best[0] + 1e-9:
            best = (score, cand)
    return best[1]


def snap_hand(pose: Pose, side: str, target: str) -> tuple[Pose, float]:
    """Put the palm of hand ``side`` ('l' / 'r') on: ``hip`` (same side), ``knee`` (same side), ``elbow`` (the other
    arm's), ``head`` (behind the head), ``instep`` (same side) or ``hand`` (the other hand: a clasp).

    The elbow takes the natural direction for that contact (out to the side for hands on the hips or behind the head)
    within the joint limits. Only that arm moves - except for a clasp the other hand cannot reach alone: then both
    hands meet between them (R10 A8). Returns ``(pose, residual)``: how far (unit stature) the palm stayed from the
    spot (0 when it is reachable).
    """
    if side not in ("l", "r") or target not in SNAP_TARGETS:
        raise ValueError(f"cannot snap the {side!r} hand to {target!r}")
    landmark, offset = _snap_spot(pose, side, target)
    out, residual = ik.place_hand_on(pose, None, side, landmark, offset)
    prefer = _SNAP_ELBOW.get(target)
    if prefer is not None:
        turned = _natural_swivel(out, side, prefer)
        landmark, offset = _snap_spot(turned, side, target)
        out, residual = ik.place_hand_on(turned, None, side, landmark, offset)  # the palm back on the spot
    if target == "hand" and residual > 0.01:
        out, residual = _clasp(out, side)
    return out, residual


@lru_cache(maxsize=1)
def _palm_reach() -> float:
    """Distance from the shoulder to the palm of a straight arm (unit stature)."""
    fr = ik.body_frames(Pose.rest())
    return float(np.linalg.norm(fr.landmarks[LANDMARK_INDEX["l_hand"]] - fr.pos[JOINT_INDEX["l_shoulder"]]))


def _clasp(pose: Pose, side: str) -> tuple[Pose, float]:
    """Both palms meet in front of the body, between where they are (a few rounds of each arm reaching the other)."""
    other = "r" if side == "l" else "l"
    fr = ik.body_frames(pose)
    a = fr.landmarks[LANDMARK_INDEX[f"{side}_hand"]]
    b = fr.landmarks[LANDMARK_INDEX[f"{other}_hand"]]
    chest = fr.pos[JOINT_INDEX["chest"]]
    meet = 0.5 * (a + b)
    meet = np.array([0.5 * meet[0], meet[1], max(float(meet[2]), float(chest[2]) + 0.12)])  # in front, near the midline
    # Keep the meeting point where both palms can get to (alternating projection onto the two reach spheres).
    shoulders = [fr.pos[JOINT_INDEX[f"{s}_shoulder"]] for s in (side, other)]
    reach = 0.9 * _palm_reach()
    for _ in range(12):
        for c in shoulders:
            v = meet - c
            d = float(np.linalg.norm(v))
            if d > reach:
                meet = c + v * (reach / d)
    out = pose
    residual = 1.0
    for _ in range(3):
        for s in (other, side):
            fr = ik.body_frames(out)
            target = meet if s == other else fr.landmarks[LANDMARK_INDEX[f"{other}_hand"]]
            anchor = fr.landmarks[LANDMARK_INDEX["hip_mid"]]
            out, residual = ik.place_hand_on(out, None, s, "hip_mid", target - anchor)
    fr = ik.body_frames(out)
    gap = float(np.linalg.norm(fr.landmarks[LANDMARK_INDEX["l_hand"]] - fr.landmarks[LANDMARK_INDEX["r_hand"]]))
    return out, gap


# ============================================================================================ anatomical angles
def angle_limits(joint: str, angle: str) -> tuple[float, float]:
    lo, hi = JOINT_LIMITS[joint][angle]
    return float(lo), float(hi)


def joint_angles(pose: Pose, joint: str) -> dict[str, float]:
    return from_quat(joint, np.asarray(pose.quat[JOINT_INDEX[joint]], dtype=np.float64))


def set_joint_angle(pose: Pose, joint: str, angle: str, value: float) -> Pose:
    """``pose`` with one anatomical angle of ``joint`` set (clamped to its range); the joint's other angles keep the
    values :func:`joint_angles` reads."""
    if angle not in ANGLE_NAMES.get(joint, ()):
        raise ValueError(f"{joint!r} has no angle {angle!r}")
    angles = joint_angles(pose, joint)
    lo, hi = angle_limits(joint, angle)
    angles[angle] = float(min(max(float(value), lo), hi))
    out = np.asarray(pose.quat, dtype=np.float32).copy()
    out[JOINT_INDEX[joint]] = to_quat(joint, **angles)
    return Pose(out)


def angle_rows(pose: Pose, handle: str) -> list[dict[str, object]]:
    """Rows of the numbers panel for ``handle``: ``{joint, angle, value, lo, hi, atLimit}`` (degrees)."""
    rows: list[dict[str, object]] = []
    for joint in PANEL_JOINTS.get(handle, ()):
        values = joint_angles(pose, joint)
        for angle in ANGLE_NAMES[joint]:
            lo, hi = angle_limits(joint, angle)
            v = float(values[angle])
            at = (abs(v - lo) < 0.6 and lo != 0.0) or (abs(v - hi) < 0.6 and hi != 0.0)
            rows.append({"joint": joint, "angle": angle, "value": round(v, 1), "lo": lo, "hi": hi,
                         "atLimit": bool(at)})
    return rows


__all__ = [
    "HANDLES", "HANDLE_LIMB", "LIMB_END", "PANEL_JOINTS", "RESET_JOINTS", "HANDLE_SEGMENTS", "SEGMENT_HANDLE",
    "LANDMARK_HANDLE", "JOINT_HANDLE", "SNAP_TARGETS", "handle_points", "supporting_limbs", "effective_pins", "Limit",
    "DragResult", "Drag", "begin_drag", "drag_to", "symmetrize", "mirror_copy", "mirror_flip", "reset_joints",
    "snap_hand", "angle_limits", "joint_angles", "set_joint_angle", "angle_rows",
]
