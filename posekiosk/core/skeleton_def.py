"""Canonical skeleton, landmark and segment tables.

Pure data. **Indices and names here are a public contract** shared by authoring, compilation, scoring,
perception layouts, rendering and file formats (see docs/ARCHITECTURE.md section 5). Do not reorder.

Frame: body frame B, +X = the person's left, +Y = up, +Z = the person's forward. Rest pose = neutral standing,
arms hanging, expressed for unit stature (height 1.0) with the origin on the floor below the pelvis centre.
In the rest pose every joint frame is aligned with B, so a pose is one local quaternion per joint.

Default proportions follow the classic segment-length fractions of stature (Drillis & Contini 1966, as tabulated in
Winter, "Biomechanics and Motor Control of Human Movement"): ankle 0.039, knee 0.285, hip 0.530, shoulder 0.818,
upper arm 0.186, forearm 0.146, hand 0.108, foot length 0.152. Widths are set for keypoint-model joint centres rather
than body-surface breadths. All of them are only priors: lengths are personalised per visitor at run time.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------------------------------------------------
# Joints
# --------------------------------------------------------------------------------------------------------------------
JOINT_NAMES: tuple[str, ...] = (
    "pelvis", "spine", "chest", "neck", "head", "head_top",
    "l_clavicle", "l_shoulder", "l_elbow", "l_wrist", "l_hand_tip",
    "r_clavicle", "r_shoulder", "r_elbow", "r_wrist", "r_hand_tip",
    "l_hip", "l_knee", "l_ankle", "l_toe",
    "r_hip", "r_knee", "r_ankle", "r_toe",
)
JOINT_PARENT: tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4,
    2, 6, 7, 8, 9,
    2, 11, 12, 13, 14,
    0, 16, 17, 18,
    0, 20, 21, 22,
)
NUM_JOINTS = len(JOINT_NAMES)
JOINT_INDEX: dict[str, int] = {n: i for i, n in enumerate(JOINT_NAMES)}

#: End effectors carry no rotation of their own (their quaternion is ignored).
END_JOINTS: frozenset[str] = frozenset({"head_top", "l_hand_tip", "r_hand_tip", "l_toe", "r_toe"})

# Rest positions for unit stature in B (origin on the floor below the pelvis centre).
_SHOULDER_HALF = 0.105
_HIP_HALF = 0.055
_REST_POS = {
    "pelvis": (0.0, 0.530, 0.0),
    "spine": (0.0, 0.600, 0.0),
    "chest": (0.0, 0.700, 0.0),
    "neck": (0.0, 0.825, 0.0),
    "head": (0.0, 0.885, 0.0),
    "head_top": (0.0, 1.000, 0.0),
    "l_clavicle": (0.020, 0.800, 0.0),
    "l_shoulder": (_SHOULDER_HALF, 0.818, 0.0),
    "l_elbow": (_SHOULDER_HALF, 0.632, 0.0),
    "l_wrist": (_SHOULDER_HALF, 0.486, 0.0),
    "l_hand_tip": (_SHOULDER_HALF, 0.378, 0.0),
    "l_hip": (_HIP_HALF, 0.530, 0.0),
    "l_knee": (_HIP_HALF, 0.285, 0.0),
    "l_ankle": (_HIP_HALF, 0.039, 0.0),
    "l_toe": (_HIP_HALF, 0.000, 0.115),
}
for _n, _p in list(_REST_POS.items()):
    if _n.startswith("l_"):
        _REST_POS["r_" + _n[2:]] = (-_p[0], _p[1], _p[2])

#: float32[NUM_JOINTS, 3] rest joint positions (unit stature, body frame).
JOINT_REST_POS = np.array([_REST_POS[n] for n in JOINT_NAMES], dtype=np.float32)
#: float32[NUM_JOINTS, 3] rest offset of each joint from its parent (root: its rest position).
JOINT_REST_OFFSET = JOINT_REST_POS.copy()
for _j, _p in enumerate(JOINT_PARENT):
    if _p >= 0:
        JOINT_REST_OFFSET[_j] = JOINT_REST_POS[_j] - JOINT_REST_POS[_p]

#: Left/right joint swap table used by mirroring.
JOINT_MIRROR: tuple[int, ...] = tuple(
    JOINT_INDEX[("r_" + n[2:]) if n.startswith("l_") else ("l_" + n[2:]) if n.startswith("r_") else n]
    for n in JOINT_NAMES
)

# --------------------------------------------------------------------------------------------------------------------
# Landmarks: points rigidly attached to a joint frame. These are what camera models observe.
# (name, host joint, offset from the host joint in its rest frame, unit stature)
# --------------------------------------------------------------------------------------------------------------------
_BASE_LANDMARKS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("nose", "head", (0.0, 0.030, 0.062)),
    ("l_eye", "head", (0.018, 0.051, 0.050)),
    ("r_eye", "head", (-0.018, 0.051, 0.050)),
    ("l_ear", "head", (0.044, 0.043, 0.0)),
    ("r_ear", "head", (-0.044, 0.043, 0.0)),
    ("head_top", "head_top", (0.0, 0.0, 0.0)),
    ("neck", "chest", (0.0, 0.118, 0.0)),
    ("l_shoulder", "l_shoulder", (0.0, 0.0, 0.0)),
    ("r_shoulder", "r_shoulder", (0.0, 0.0, 0.0)),
    ("l_elbow", "l_elbow", (0.0, 0.0, 0.0)),
    ("r_elbow", "r_elbow", (0.0, 0.0, 0.0)),
    ("l_wrist", "l_wrist", (0.0, 0.0, 0.0)),
    ("r_wrist", "r_wrist", (0.0, 0.0, 0.0)),
    ("l_hand", "l_wrist", (0.0, -0.055, 0.0)),
    ("r_hand", "r_wrist", (0.0, -0.055, 0.0)),
    ("pelvis", "pelvis", (0.0, 0.0, 0.0)),
    ("l_hip", "l_hip", (0.0, 0.0, 0.0)),
    ("r_hip", "r_hip", (0.0, 0.0, 0.0)),
    ("l_knee", "l_knee", (0.0, 0.0, 0.0)),
    ("r_knee", "r_knee", (0.0, 0.0, 0.0)),
    ("l_ankle", "l_ankle", (0.0, 0.0, 0.0)),
    ("r_ankle", "r_ankle", (0.0, 0.0, 0.0)),
    ("l_heel", "l_ankle", (0.0, -0.039, -0.045)),
    ("r_heel", "r_ankle", (0.0, -0.039, -0.045)),
    ("l_big_toe", "l_ankle", (-0.012, -0.039, 0.125)),
    ("r_big_toe", "r_ankle", (0.012, -0.039, 0.125)),
    ("l_small_toe", "l_ankle", (0.030, -0.039, 0.090)),
    ("r_small_toe", "r_ankle", (-0.030, -0.039, 0.090)),
)
#: Derived landmarks are midpoints of two base landmarks, computed identically for targets and observations.
_DERIVED_LANDMARKS: tuple[tuple[str, str, str], ...] = (
    ("shoulder_mid", "l_shoulder", "r_shoulder"),
    ("hip_mid", "l_hip", "r_hip"),
    ("ear_mid", "l_ear", "r_ear"),
    ("eye_mid", "l_eye", "r_eye"),
)

BASE_LANDMARK_NAMES: tuple[str, ...] = tuple(n for n, _, _ in _BASE_LANDMARKS)
LANDMARK_NAMES: tuple[str, ...] = BASE_LANDMARK_NAMES + tuple(n for n, _, _ in _DERIVED_LANDMARKS)
NUM_BASE_LANDMARKS = len(BASE_LANDMARK_NAMES)
NUM_LANDMARKS = len(LANDMARK_NAMES)
LANDMARK_INDEX: dict[str, int] = {n: i for i, n in enumerate(LANDMARK_NAMES)}

#: int32[NUM_BASE_LANDMARKS] host joint of each base landmark.
LANDMARK_JOINT = np.array([JOINT_INDEX[j] for _, j, _ in _BASE_LANDMARKS], dtype=np.int32)
#: float32[NUM_BASE_LANDMARKS, 3] offset from the host joint in its rest frame (unit stature).
LANDMARK_OFFSET = np.array([o for _, _, o in _BASE_LANDMARKS], dtype=np.float32)
#: int32[NUM_DERIVED, 2] base-landmark index pairs whose midpoint forms each derived landmark.
DERIVED_PAIRS = np.array(
    [(BASE_LANDMARK_NAMES.index(a), BASE_LANDMARK_NAMES.index(b)) for _, a, b in _DERIVED_LANDMARKS], dtype=np.int32
)

#: Left/right landmark swap table used by mirroring (derived midpoints map to themselves).
LANDMARK_MIRROR: tuple[int, ...] = tuple(
    LANDMARK_INDEX[("r_" + n[2:]) if n.startswith("l_") else ("l_" + n[2:]) if n.startswith("r_") else n]
    for n in LANDMARK_NAMES
)

# --------------------------------------------------------------------------------------------------------------------
# Segments: ordered landmark pairs compared by the matcher. Real limbs and virtual segments are treated alike.
# (name, parent landmark, child landmark, group)
# --------------------------------------------------------------------------------------------------------------------
_SEGMENTS: tuple[tuple[str, str, str, str], ...] = (
    ("l_upper_arm", "l_shoulder", "l_elbow", "limb"),
    ("l_forearm", "l_elbow", "l_wrist", "limb"),
    ("r_upper_arm", "r_shoulder", "r_elbow", "limb"),
    ("r_forearm", "r_elbow", "r_wrist", "limb"),
    ("l_thigh", "l_hip", "l_knee", "limb"),
    ("l_shin", "l_knee", "l_ankle", "limb"),
    ("r_thigh", "r_hip", "r_knee", "limb"),
    ("r_shin", "r_knee", "r_ankle", "limb"),
    ("trunk", "hip_mid", "shoulder_mid", "trunk"),
    ("shoulder_line", "r_shoulder", "l_shoulder", "trunk"),
    ("pelvis_line", "r_hip", "l_hip", "trunk"),
    ("neck", "shoulder_mid", "ear_mid", "head"),
    ("ear_line", "r_ear", "l_ear", "head"),
    ("face", "ear_mid", "nose", "head"),
    ("l_foot", "l_heel", "l_big_toe", "foot"),
    ("r_foot", "r_heel", "r_big_toe", "foot"),
    ("l_instep", "l_ankle", "l_big_toe", "foot"),
    ("r_instep", "r_ankle", "r_big_toe", "foot"),
    ("l_hand", "l_wrist", "l_hand", "hand"),
    ("r_hand", "r_wrist", "r_hand", "hand"),
)
SEGMENT_NAMES: tuple[str, ...] = tuple(s[0] for s in _SEGMENTS)
NUM_SEGMENTS = len(SEGMENT_NAMES)
SEGMENT_INDEX: dict[str, int] = {n: i for i, n in enumerate(SEGMENT_NAMES)}
#: int32[NUM_SEGMENTS] landmark index of each segment's parent / child end.
SEGMENT_PARENT = np.array([LANDMARK_INDEX[s[1]] for s in _SEGMENTS], dtype=np.int32)
SEGMENT_CHILD = np.array([LANDMARK_INDEX[s[2]] for s in _SEGMENTS], dtype=np.int32)
SEGMENT_GROUP: tuple[str, ...] = tuple(s[3] for s in _SEGMENTS)
SEGMENT_GROUPS: tuple[str, ...] = ("limb", "trunk", "head", "foot", "hand")

#: Left/right segment swap table used by mirroring. Line segments that run right→left (shoulder_line, pelvis_line,
#: ear_line) map to themselves; mirroring negates their X component, which the direction mirror already does.
SEGMENT_MIRROR: tuple[int, ...] = tuple(
    SEGMENT_INDEX[("r_" + n[2:]) if n.startswith("l_") else ("l_" + n[2:]) if n.startswith("r_") else n]
    for n in SEGMENT_NAMES
)

#: Kinematic "upstream" relation between segments, used for the salience chain guard in the compiler:
#: a segment cannot be articulated correctly unless its upstream segments are also right.
SEGMENT_UPSTREAM: dict[str, tuple[str, ...]] = {
    "l_forearm": ("l_upper_arm",),
    "r_forearm": ("r_upper_arm",),
    "l_hand": ("l_forearm",),
    "r_hand": ("r_forearm",),
    "l_upper_arm": ("trunk",),
    "r_upper_arm": ("trunk",),
    "l_shin": ("l_thigh",),
    "r_shin": ("r_thigh",),
    "l_foot": ("l_shin",),
    "r_foot": ("r_shin",),
    "l_instep": ("l_shin",),
    "r_instep": ("r_shin",),
    "neck": ("trunk",),
    "ear_line": ("neck",),
    "face": ("neck",),
    "shoulder_line": ("trunk",),
}

#: Landmark pairs the compiler examines for contact constraints (hand-to-body and hand-to-hand relations).
CONTACT_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("l_wrist", "r_wrist"),
    ("l_wrist", "r_elbow"), ("r_wrist", "l_elbow"),
    ("l_wrist", "l_knee"), ("r_wrist", "r_knee"), ("l_wrist", "r_knee"), ("r_wrist", "l_knee"),
    ("l_wrist", "l_hip"), ("r_wrist", "r_hip"),
    ("l_wrist", "l_ankle"), ("r_wrist", "r_ankle"), ("l_wrist", "r_ankle"), ("r_wrist", "l_ankle"),
    ("l_wrist", "ear_mid"), ("r_wrist", "ear_mid"),
    ("l_wrist", "r_shoulder"), ("r_wrist", "l_shoulder"),
    ("l_wrist", "hip_mid"), ("r_wrist", "hip_mid"),
    ("l_ankle", "r_knee"), ("r_ankle", "l_knee"),
)

#: Foot landmarks used to ground a pose on the floor and to localise a person on the floor plane.
FOOT_LANDMARKS: dict[str, tuple[str, ...]] = {
    "l": ("l_heel", "l_big_toe", "l_small_toe", "l_ankle"),
    "r": ("r_heel", "r_big_toe", "r_small_toe", "r_ankle"),
}

__all__ = [
    "JOINT_NAMES", "JOINT_PARENT", "NUM_JOINTS", "JOINT_INDEX", "END_JOINTS", "JOINT_REST_POS", "JOINT_REST_OFFSET",
    "JOINT_MIRROR", "BASE_LANDMARK_NAMES", "LANDMARK_NAMES", "NUM_BASE_LANDMARKS", "NUM_LANDMARKS", "LANDMARK_INDEX",
    "LANDMARK_JOINT", "LANDMARK_OFFSET", "DERIVED_PAIRS", "LANDMARK_MIRROR", "SEGMENT_NAMES", "NUM_SEGMENTS",
    "SEGMENT_INDEX", "SEGMENT_PARENT", "SEGMENT_CHILD", "SEGMENT_GROUP", "SEGMENT_GROUPS", "SEGMENT_MIRROR",
    "SEGMENT_UPSTREAM", "CONTACT_CANDIDATES", "FOOT_LANDMARKS",
]
