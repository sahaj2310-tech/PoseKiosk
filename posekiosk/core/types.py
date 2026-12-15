"""Shared data contracts (docs/ARCHITECTURE.md section 6).

Pure containers: no I/O, no heavy logic. Everything that crosses a module boundary is one of these types or a plain
NumPy array whose shape is documented here. Per-frame arrays are float32.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .skeleton_def import NUM_BASE_LANDMARKS, NUM_JOINTS, NUM_LANDMARKS, NUM_SEGMENTS

Facing = Literal["auto", "front", "left", "right", "back", "any"]
Sides = Literal["none", "alternate", "left_then_right"]


# ---------------------------------------------------------------------------------------------------------------- pose
@dataclass(slots=True)
class Pose:
    """One body configuration of the canonical skeleton.

    ``quat[j]`` is the local rotation of joint ``j`` relative to its parent's frame (``(w, x, y, z)``, identity = rest).
    ``quat[0]`` (pelvis) is the pelvis orientation in the body frame B. Position on the floor is not part of a pose:
    poses are *grounded* (lowest supporting foot landmark on the floor, pelvis above the body-frame origin).
    """

    quat: np.ndarray  #: float32[NUM_JOINTS, 4]

    @classmethod
    def rest(cls) -> "Pose":
        q = np.zeros((NUM_JOINTS, 4), dtype=np.float32)
        q[:, 0] = 1.0
        return cls(q)

    def copy(self) -> "Pose":
        return Pose(self.quat.copy())


@dataclass(slots=True)
class BodyScale:
    """Person-specific size of the canonical skeleton.

    ``joint_scale[j]`` multiplies the unit-stature rest offset of joint ``j`` from its parent, giving metres.
    ``landmark_scale[l]`` does the same for base landmark offsets from their host joint.
    For a person with default proportions every entry equals ``stature_m``.
    """

    stature_m: float
    joint_scale: np.ndarray  #: float32[NUM_JOINTS]
    landmark_scale: np.ndarray  #: float32[NUM_BASE_LANDMARKS]
    #: Optional float32[NUM_BASE_LANDMARKS, 3] personalised landmark offsets in metres (rows of NaN = use the default
    #: table scaled by ``landmark_scale``). Used for head landmarks, whose layout differs between people and between
    #: pose networks: it is measured from the visitor's own neutral stance.
    landmark_offset: np.ndarray | None = None

    @classmethod
    def default(cls, stature_m: float = 1.70) -> "BodyScale":
        return cls(
            float(stature_m),
            np.full(NUM_JOINTS, stature_m, dtype=np.float32),
            np.full(NUM_BASE_LANDMARKS, stature_m, dtype=np.float32),
        )

    def copy(self) -> "BodyScale":
        return BodyScale(
            self.stature_m, self.joint_scale.copy(), self.landmark_scale.copy(),
            None if self.landmark_offset is None else self.landmark_offset.copy(),
        )


# --------------------------------------------------------------------------------------------------------- perception
@dataclass(slots=True)
class Observation:
    """One person as seen in one camera frame, already mapped to canonical landmarks.

    Landmarks a model does not provide have ``conf == 0``. Derived midpoints (shoulder_mid, hip_mid, ...) are filled by
    :func:`posekiosk.kinematics.fk.fill_derived_observation`: position = midpoint, confidence = the larger of the two
    parents' when both are reported (the region between them is in view), else the smaller.
    """

    xy: np.ndarray  #: float32[NUM_LANDMARKS, 2] pixels in the unmirrored image
    conf: np.ndarray  #: float32[NUM_LANDMARKS] in [0, 1]
    sigma_px: np.ndarray  #: float32[NUM_LANDMARKS] localisation standard deviation estimate in pixels
    bbox: np.ndarray  #: float32[4] x0, y0, x1, y1
    score: float = 1.0  #: person-level detection score
    z_rel: np.ndarray | None = None  #: optional float32[NUM_LANDMARKS] model-provided relative depth cue (metres, sign: + = farther)
    frame_id: int = 0
    t_capture_ns: int = 0

    @classmethod
    def empty(cls) -> "Observation":
        return cls(
            xy=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
            conf=np.zeros(NUM_LANDMARKS, dtype=np.float32),
            sigma_px=np.full(NUM_LANDMARKS, 8.0, dtype=np.float32),
            bbox=np.zeros(4, dtype=np.float32),
        )


@dataclass(slots=True)
class PersonModel:
    """What the engine knows about one tracked person beyond the current frame."""

    track_id: int
    slot: int = -1  #: player slot (0 = first/left player, 1 = second/right player), -1 = bystander
    scale: BodyScale = field(default_factory=BodyScale.default)
    scale_conf: float = 0.0  #: 0 = pure prior, 1 = fully personalised
    root_w: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -2.5], dtype=np.float32))  #: floor point below pelvis (W)
    heading: float = 0.0  #: radians, 0 = facing the kiosk
    signature: np.ndarray | None = None  #: appearance-free identity vector (segment-length ratios)
    in_zone: bool = False
    engaged: bool = False  #: has performed the join gesture / been accepted as a participant
    quality: float = 0.0  #: 0..1 overall observation quality (visibility, size, stability)

    @property
    def distance_m(self) -> float:
        return float(-self.root_w[2])


# ------------------------------------------------------------------------------------------------------------ scoring
@dataclass(slots=True)
class Relation:
    """A relative-placement constraint between two landmarks, inferred at compile time or authored.

    ``offset_b`` is the expected vector from ``b`` to ``a`` in the body frame for unit stature; a contact is the special
    case of a near-zero offset. ``radius`` is the full-marks tolerance and ``falloff`` the width of the decay, both as
    fractions of stature.
    """

    a: int  #: landmark index
    b: int  #: landmark index
    offset_b: np.ndarray  #: float32[3]
    radius: float
    falloff: float
    weight: float
    critical: bool = False
    label: str = ""


@dataclass(slots=True)
class CompiledPose:
    """A keyframe after compilation (unit stature, body frame). See docs/ARCHITECTURE.md section 9.1."""

    key: str
    pose: Pose
    landmarks_b: np.ndarray  #: float32[NUM_LANDMARKS, 3] grounded landmark positions for default proportions
    importance: np.ndarray  #: float32[NUM_SEGMENTS] author-facing importance (group default x override), >= 0
    dead: np.ndarray  #: float32[NUM_SEGMENTS] dead-band: angular error inside it counts as perfect (rad)
    tau: np.ndarray  #: float32[NUM_SEGMENTS] tolerance scale beyond the dead-band (rad)
    critical: np.ndarray  #: bool[NUM_SEGMENTS]
    relations: list[Relation] = field(default_factory=list)
    support: tuple[bool, bool] = (True, True)  #: (left foot grounded, right foot grounded)
    visibility: np.ndarray | None = None  #: float32[NUM_HEADINGS, NUM_LANDMARKS] predicted visibility per heading


@dataclass(slots=True)
class LegPlan:
    """One step of a compiled timeline: move from ``start`` to ``goal``, or hold ``goal``.

    For a hold, ``start`` is the key pose the hold was approached from; achievement is measured relative to it.
    """

    kind: Literal["move", "hold"]
    start: str  #: key of the baseline pose
    goal: str  #: key of the goal pose
    seconds: float  #: move: nominal duration; hold: required hold time
    side: Literal["none", "left", "right"] = "none"
    weight: float = 1.0  #: share in the repetition score (return legs count less)
    returning: bool = False  #: True for legs that go back toward neutral
    #: Planned heading for this leg (rad, 0 = facing the kiosk); None = the exercise's ``facing``. Lets the left and
    #: right side of an exercise be planned with mirror-image facings (a turn between the sides).
    facing: float | None = None
    #: Acceptable heading interval for this leg (rad); None = the exercise's ``facing_range``.
    facing_range: tuple[float, float] | None = None


@dataclass(slots=True)
class CompiledExercise:
    """An authored exercise after compilation. See docs/ARCHITECTURE.md sections 8-9."""

    id: str
    name: dict[str, str]
    category: str
    difficulty: int
    facing: float  #: recommended heading (rad), 0 = facing the kiosk
    facing_range: tuple[float, float]  #: acceptable heading interval (rad)
    vis_headings: np.ndarray  #: float32[NUM_HEADINGS] heading grid of every pose's ``visibility``
    poses: dict[str, CompiledPose]  #: authored keys plus generated mirror keys
    cycle: list[LegPlan]  #: one repetition (both sides when the exercise alternates)
    repetitions: int
    pass_score: float  #: 0..1
    safe_overshoot: float  #: how far past a goal still counts as on target, as a fraction of the leg's excursion
    about: dict[str, str] = field(default_factory=dict)
    cues: dict[str, dict[str, str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)  #: compile-time findings shown to the author
    source_hash: str = ""
    #: False when the compiler found that, from the planned facing(s), a performance on the wrong side cannot be told
    #: apart from the right one; the runner then reports no per-side results (asymmetry) for the exercise.
    sides_distinguishable: bool = True


@dataclass(slots=True)
class SegmentReport:
    score: float
    weight: float
    reliability: float
    err_rad: float
    correction_b: np.ndarray  #: float32[3] small rotation vector in B that would move the observed segment to the target


@dataclass(slots=True)
class MatchResult:
    """Outcome of matching one target (or one point on a movement path) against one observation."""

    score: float  #: 0..1 after the coverage adjustment
    raw_score: float  #: 0..1 weighted mean over observed elements
    coverage: float  #: 0..1 share of the target's weight that was actually observable
    heading: float  #: radians, the heading that explains the observation best
    seg_score: np.ndarray  #: float32[NUM_SEGMENTS]
    seg_reliability: np.ndarray  #: float32[NUM_SEGMENTS]
    seg_err: np.ndarray  #: float32[NUM_SEGMENTS] angular error (rad)
    rel_score: np.ndarray  #: float32[num_relations]
    rel_reliability: np.ndarray  #: float32[num_relations]
    target_xy: np.ndarray  #: float32[NUM_LANDMARKS, 2] personalised target projected at the best heading ("ghost")
    target_depth: np.ndarray  #: float32[NUM_LANDMARKS] camera depth of the ghost landmarks
    critical_failed: bool = False
    phase: float = 0.0  #: position along the movement path this result belongs to (0..1), if any


# ----------------------------------------------------------------------------------------------------------- utilities
def assert_shapes() -> None:
    """Cheap import-time sanity check used by tests."""
    assert NUM_SEGMENTS > 0 and NUM_LANDMARKS > NUM_BASE_LANDMARKS > 0 and NUM_JOINTS == 24


__all__ = [
    "Facing", "Sides", "Pose", "BodyScale", "Observation", "PersonModel", "Relation", "CompiledPose", "LegPlan",
    "CompiledExercise", "SegmentReport", "MatchResult", "assert_shapes",
]
