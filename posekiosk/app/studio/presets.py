"""Starting poses and exercise templates of the Pose Studio (UI_DESIGN section 8, R10 section 10.4).

Every preset is *built* with the editor's own kinematics (``posekiosk.kinematics.ik``) from neutral standing - a squat is
"the pelvis lowered with both feet planted", a forward fold "the pelvis tipped forward over planted feet" - so presets
always respect the joint limits, stand on the floor and look like what an administrator would have dragged. They are
computed once on first use (a few milliseconds) and cached.

Templates are the shapes of a new exercise: a held pose, a pose done on both sides, or a repeated movement.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ...core.skeleton_def import JOINT_INDEX
from ...core.types import Pose
from ...kinematics import ik
from ...kinematics.anatomy import pose_from_spec, to_quat

#: Preset ids in menu order; labels are ``studio.preset.<id>`` in the catalogues.
PRESET_IDS: tuple[str, ...] = (
    "rest", "arms_up", "t_pose", "hands_hips", "squat", "lunge", "fold", "side_bend", "knee_lift",
)

#: Template ids for a new exercise; labels are ``studio.template.<id>`` / ``studio.template.<id>_sub``.
TEMPLATE_IDS: tuple[str, ...] = ("hold", "sides", "repeat")


def _q(joint: str, **angles: float) -> np.ndarray:
    return to_quat(joint, **angles)


def _with(pose: Pose, **joints: dict[str, float]) -> Pose:
    out = pose.copy()
    for joint, angles in joints.items():
        out.quat[JOINT_INDEX[joint]] = _q(joint, **angles)
    return out


def _arms_down_in_world(pose: Pose) -> Pose:
    """Point both arms straight down in the body frame (after the trunk has moved), elbows soft."""
    out = pose
    for side in ("l", "r"):
        out = ik.set_bone_direction(out, f"{side}_shoulder", np.array([0.0, -1.0, 0.12]))
        out = ik.set_bone_direction(out, f"{side}_elbow", np.array([0.0, -1.0, 0.05]))
    return out


def _squat() -> Pose:
    base = pose_from_spec({"l_hip": {"abduction": 8}, "r_hip": {"abduction": 8}})
    fr = ik.body_frames(base)
    # Hips back and down over planted feet; shallow enough that the heels stay down (ankle dorsiflexion < 30).
    out = ik.move_pelvis(base, None, fr.pos[0] + np.array([0.0, -0.13, -0.09]))
    out = ik.bend_spine(out, None, ik.body_frames(out).pos[3] + np.array([0.0, 0.0, 0.10]), "chest")
    # Arms reach forward for balance.
    for side in ("l", "r"):
        out = ik.set_bone_direction(out, f"{side}_shoulder", np.array([0.0, -0.05, 1.0]))
    return out


def _lunge() -> Pose:
    base = Pose.rest()
    fr = ik.body_frames(base)
    # Left foot a long step forward (flat on the floor), right foot back on the ball of the foot (heel lifted 55
    # degrees), the pelvis sunk between them: the pins hold both feet and the pelvis goes as low as the legs allow.
    front = fr.pos[JOINT_INDEX["l_ankle"]] + np.array([0.0, 0.0, 0.28])
    rear = np.array([fr.pos[JOINT_INDEX["r_ankle"]][0], 0.13, -0.30])
    heel_up = np.array([math.cos(math.radians(27.5)), math.sin(math.radians(27.5)), 0.0, 0.0])
    pins = ik.Pins().with_pin("l_leg", front, np.array([1.0, 0.0, 0.0, 0.0])).with_pin("r_leg", rear, heel_up)
    out = ik.move_pelvis(base, None, fr.pos[0] + np.array([0.0, -0.16, 0.0]), pins)
    # Hands on the front knee.
    out, _ = ik.place_hand_on(out, None, "l", "l_knee", np.array([0.0, 0.03, 0.04]))
    out, _ = ik.place_hand_on(out, None, "r", "l_knee", np.array([-0.03, 0.04, 0.04]))
    return out


def _fold() -> Pose:
    base = Pose.rest()
    tip = np.array([math.cos(math.radians(35.0)), math.sin(math.radians(35.0)), 0.0, 0.0])  # 70 deg about +X
    out = ik.rotate_pelvis(base, None, tip)
    fr = ik.body_frames(out)
    out = ik.bend_spine(out, None, fr.pos[3] + np.array([0.0, -0.10, 0.04]), "chest")
    out = _with(out, neck={"flexion": 10.0})
    return _arms_down_in_world(out)


#: Hands on the hips with the elbows out to the sides (the library's verified "hips" key pose of the side bend).
_HANDS_ON_HIPS = {
    "l_shoulder": {"flexion": -20, "abduction": 41, "rotation": -66}, "l_elbow": {"flexion": 94},
    "r_shoulder": {"flexion": -20, "abduction": 41, "rotation": -66}, "r_elbow": {"flexion": 94},
}


def _hands_hips() -> Pose:
    return pose_from_spec(_HANDS_ON_HIPS)


def _side_bend() -> Pose:
    # The library's side bend to the left: left hand on the hip, right arm reaching over, wide stance.
    return pose_from_spec({
        "spine": {"lateral": 16}, "chest": {"lateral": 13},
        "l_shoulder": {"flexion": -24, "abduction": 56, "rotation": -70}, "l_elbow": {"flexion": 122},
        "r_clavicle": {"elevation": 20}, "r_shoulder": {"abduction": 175},
        "l_hip": {"abduction": 14}, "l_ankle": {"inversion": 14}, "r_hip": {"abduction": 14},
        "r_ankle": {"inversion": 14},
    })


def _knee_lift() -> Pose:
    base = Pose.rest()
    fr = ik.body_frames(base)
    knee_up = fr.pos[JOINT_INDEX["l_hip"]] + np.array([0.0, -0.02, 0.24])
    out = ik.set_bone_direction(base, "l_hip", knee_up - fr.pos[JOINT_INDEX["l_hip"]])
    out = _with(out, l_knee={"flexion": 105.0})
    # Both hands around the shin below the knee.
    out, _ = ik.place_hand_on(out, None, "l", "l_knee", np.array([0.02, -0.06, 0.06]))
    out, _ = ik.place_hand_on(out, None, "r", "l_knee", np.array([-0.02, -0.06, 0.06]))
    return out


_BUILDERS = {
    "rest": Pose.rest,
    "arms_up": lambda: pose_from_spec({"l_shoulder": {"abduction": 168}, "r_shoulder": {"abduction": 168}}),
    "t_pose": lambda: pose_from_spec({"l_shoulder": {"abduction": 90}, "r_shoulder": {"abduction": 90}}),
    "hands_hips": _hands_hips,
    "squat": _squat,
    "lunge": _lunge,
    "fold": _fold,
    "side_bend": _side_bend,
    "knee_lift": _knee_lift,
}


@lru_cache(maxsize=None)
def _cached(preset_id: str) -> np.ndarray:
    pose = _BUILDERS[preset_id]()
    q = np.asarray(pose.quat, dtype=np.float32).copy()
    q.setflags(write=False)
    return q


def preset_pose(preset_id: str) -> Pose:
    """A fresh copy of preset ``preset_id`` (one of :data:`PRESET_IDS`)."""
    if preset_id not in _BUILDERS:
        raise KeyError(f"unknown preset {preset_id!r}; expected one of {', '.join(PRESET_IDS)}")
    return Pose(_cached(preset_id).copy())


__all__ = ["PRESET_IDS", "TEMPLATE_IDS", "preset_pose"]
