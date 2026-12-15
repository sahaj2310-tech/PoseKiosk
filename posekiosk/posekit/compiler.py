"""Compile an authored exercise into a scoring program (docs/ARCHITECTURE.md section 9.1).

``compile_exercise(exercise, camera) -> CompiledExercise`` produces exactly what ``posekiosk.scoring.runner.ExerciseRunner``
consumes; :func:`compile_report` returns the same plus the view plan and structured, bilingual warnings for the pose
studio.

Steps
-----
For every authored keyframe, and for the generated mirror of every keyframe a mirrored side uses:

1. **Geometry.** Forward kinematics with unit stature, grounded (``posekiosk.kinematics.fk.pose_landmarks``): landmarks in
   the body frame and the support state of each foot.
2. **Relations.** Each pair of :data:`RELATION_CANDIDATES` (``skeleton_def.CONTACT_CANDIDATES`` plus the ankle pair for
   crossed-leg ordering) becomes a *contact* when the pose brings the two landmarks within ``0.07`` stature of each
   other (and their offset moved by at least that much from neutral standing), or a *placement* when their offset
   differs from neutral by more than ``0.20`` stature while they are within ``0.30`` - but only between two limbs the
   pose moves with their own joints (:func:`moved_limbs`; crossed ankles or wrists), never a limb's placement relative
   to the trunk or head (already fixed by its scored segments), a passive limb's (carried by the trunk), or a limb
   whose segments have importance 0 (a free hand). One relation per pair of limbs: a contact makes the placements
   between the same two limbs redundant, and of several placements the closest pair is kept. Radius / tolerance:
   contacts 0.045 / 0.05, placements 0.06 / 0.08 stature; an inferred relation's importance grows with how far apart
   the pair is at rest (``clip(d_rest / 0.3, 0.3, 1)``), a relation an author entry names has importance 1 unless the
   entry says otherwise. Author entries change or remove inferred relations and add new ones to the keyframes they
   name (see :mod:`posekiosk.posekit.schema`).
3. **Importance, dead-band, tolerance scale** per segment from :data:`GROUP_DEFAULTS` (dead-band 5 deg limbs and trunk,
   4 deg head, 8 deg feet and hands; tolerance 10 / 12 / 10 / 15 / 15 deg; importance 1 / 1 / 1 / 0.5 / 0.3),
   overridden by the exercise and then by the keyframe; every tolerance scale (relations included) is multiplied by
   ``scoring.difficulty_scale``. ``CompiledPose.dead`` is what the runner hands to the matcher as ``TargetSpec.tol``
   and ``CompiledPose.tau`` as ``TargetSpec.falloff``.
4. **Visibility** of every landmark for every heading of a 15-degree grid, by ray tests against the body volume model
   (``posekiosk.kinematics.body_volume.visibility_for_headings``, every pose of the exercise in one vectorised pass) for the
   nominal visitor (1.70 m, 2.5 m from the camera) seen by the given camera, or by :func:`nominal_camera` (1.9 m high,
   pitched 20 deg down, 75 deg horizontal field of view) when there is none.
5. **View planning** and 6. **distinguishability** (from the start pose, and left side from right side):
   :mod:`posekiosk.posekit.viewplan`. Every distinct (baseline, goal) pair of the cycle is a leg; a goal with a distinct
   mirror image is also compared with it. The plan gives ``CompiledExercise.facing`` / ``facing_range``,
   ``sides_distinguishable`` and, when the visitor turns between the sides, ``LegPlan.facing`` / ``facing_range`` of
   every leg (mirror images; the exercise-level facing is then the left side's).
7. **Timeline -> cycle.** ``move`` and ``hold`` steps become ``LegPlan``s. A hold is measured from the pose it was
   approached from (the start of the move into it; for a leading hold, the pose the cycle ends in; else neutral
   standing, generated as ``~rest`` if no keyframe is neutral). A move is a *return* leg (weight 0.5) when it goes back
   to the pose the cycle starts from or to neutral standing (the author may say otherwise with ``"return"`` /
   ``"weight"``). ``sides: alternate`` appends the mirrored timeline (side ``right``) to the authored one (side
   ``left``) in one cycle; ``left_then_right`` puts every repetition of the left side before every repetition of the
   right side, which the runner's single repeated cycle can only express as one cycle (``repetitions = 1``).
   Symmetric keyframes (neutral standing) are reused for both sides; the others get mirror keys ``<key>~m``.

Compile-time warnings
---------------------
Joint-limit violations of combined rotations and raw quaternions (``posekiosk.kinematics.limits``), legs that cannot be
told apart from their baseline with one camera at their planned facing (``indistinguishable``), salient elements hidden
from it (``hidden``), an authored facing that sees the exercise poorly (``facing_poor``), moves that ask for no movement
(``no_motion``), balance problems (``balance``), and from the view plan: a leg whose predicted coverage stays below the
coverage gate for some visitor of the robustness population (``low_coverage``: who, and what to change - the camera
position or standing zone, the facing, or the movement), a plan that turns the visitor between the sides
(``per_side_facing``), a facing chosen to tell the sides apart (``facing_for_sides``), and sides one camera cannot
tell apart (``sides_indistinguishable``: the score a visitor doing the other side would still get). Messages are short
and in Korean and English (the pose studio shows them to administrators). Balance: the centre of mass of the pose
(segment masses after Dempster, as tabulated by Winter) projected more than ``balance_margin`` outside the support
polygon of the feet on the floor. The margin (0.08 stature) is what a visitor makes up by tilting the stance leg(s)
inside their tolerance band; a mannequin standing on one straight leg is about 0.05 off its foot, so ordinary one-leg
poses are not flagged while a pose leaning past its toes is.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.camera import CameraModel
from ..core.skeleton_def import (
    CONTACT_CANDIDATES,
    JOINT_INDEX,
    LANDMARK_INDEX,
    LANDMARK_NAMES,
    NUM_SEGMENTS,
    SEGMENT_GROUP,
    SEGMENT_GROUPS,
    SEGMENT_CHILD,
    SEGMENT_INDEX,
    SEGMENT_MIRROR,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from ..core.rot import qslerp, rot_y
from ..core.types import CompiledExercise, CompiledPose, LegPlan, Pose, Relation
from ..kinematics.fk import SUPPORT_BAND, pose_landmarks
from ..kinematics.limits import limit_violations
from ..kinematics.poseops import is_identity_pose, mirror_pose, pose_distance
from ..scoring.matcher import heading_grid
from .io import exercise_from_dict, source_hash
from .schema import (
    REST_KEY,
    Exercise,
    ExerciseValidationError,
    KeyScoring,
    RelationSpec,
    format_number,
    mirror_key,
    mirror_relation,
    resolve_poses,
    source_key,
    validate_exercise,
)
from .viewplan import (
    FACING_ANGLES,
    LegView,
    ViewParams,
    ViewPlan,
    framed_share,
    leg_view,
    plan_view,
    prepare_visitors,
    visitor_scale,
)

try:  # written in parallel by a colleague; without it every landmark counts as visible (and the author is told)
    from ..kinematics.body_volume import visibility_for_headings as _visibility_for_headings
except ImportError:  # pragma: no cover - only when the module is missing
    _visibility_for_headings = None

_log = logging.getLogger(__name__)

#: Segment group -> (dead-band deg, tolerance scale deg, importance): docs/ARCHITECTURE.md section 9.1 item 3.
GROUP_DEFAULTS: dict[str, tuple[float, float, float]] = {
    "limb": (5.0, 10.0, 1.0),
    "trunk": (5.0, 12.0, 1.0),
    "head": (4.0, 10.0, 1.0),
    "foot": (8.0, 15.0, 0.5),
    "hand": (8.0, 15.0, 0.3),
}
#: Landmark pairs examined for relations: the contact candidates plus the ankle pair (crossed-leg ordering).
RELATION_CANDIDATES: tuple[tuple[str, str], ...] = tuple(CONTACT_CANDIDATES) + (("l_ankle", "r_ankle"),)

#: Segment masses (Dempster, as tabulated in Winter, "Biomechanics and Motor Control of Human Movement"): (proximal
#: landmark, distal landmark, centre-of-mass position from proximal, mass fraction). The head and neck mass sits at the
#: ear midpoint, the hand mass at the hand landmark.
_MASS_TABLE: tuple[tuple[str, str, float, float], ...] = (
    ("hip_mid", "shoulder_mid", 0.5, 0.497),
    ("ear_mid", "ear_mid", 0.0, 0.081),
    ("l_shoulder", "l_elbow", 0.436, 0.028), ("r_shoulder", "r_elbow", 0.436, 0.028),
    ("l_elbow", "l_wrist", 0.430, 0.016), ("r_elbow", "r_wrist", 0.430, 0.016),
    ("l_hand", "l_hand", 0.0, 0.006), ("r_hand", "r_hand", 0.0, 0.006),
    ("l_hip", "l_knee", 0.433, 0.100), ("r_hip", "r_knee", 0.433, 0.100),
    ("l_knee", "l_ankle", 0.433, 0.0465), ("r_knee", "r_ankle", 0.433, 0.0465),
    ("l_heel", "l_big_toe", 0.5, 0.0145), ("r_heel", "r_big_toe", 0.5, 0.0145),
)
_MASS_A = np.array([LANDMARK_INDEX[a] for a, _, _, _ in _MASS_TABLE], dtype=np.intp)
_MASS_B = np.array([LANDMARK_INDEX[b] for _, b, _, _ in _MASS_TABLE], dtype=np.intp)
_MASS_T = np.array([t for _, _, t, _ in _MASS_TABLE], dtype=np.float64)
_MASS_W = np.array([w for _, _, _, w in _MASS_TABLE], dtype=np.float64)
_SOLE = {side: np.array([LANDMARK_INDEX[f"{side}_{n}"] for n in ("heel", "big_toe", "small_toe")], dtype=np.intp)
         for side in ("l", "r")}
_REST_LANDMARKS = pose_landmarks(Pose.rest().quat)[0].astype(np.float64)


# ---------------------------------------------------------------------------------------------------------- params
@dataclass(slots=True)
class CompileParams:
    """Constants of compilation. Lengths are fractions of stature unless the name says otherwise."""

    heading_step_deg: float = 15.0  #: visibility / view-planning grid
    contact_frac: float = 0.07  #: a candidate pair closer than this is a contact (if the pose brought it there)
    placement_change_frac: float = 0.20  #: ... or a placement when its offset moved more than this ...
    placement_within_frac: float = 0.30  #: ... while the two landmarks are closer than this
    contact_radius: float = 0.045
    contact_tolerance: float = 0.05
    placement_radius: float = 0.06
    placement_tolerance: float = 0.08
    relation_weight_ref: float = 0.30  #: rest distance at which an inferred relation reaches full importance
    relation_weight_min: float = 0.30
    relation_weight_named: float = 1.0  #: importance of a relation an author entry names (it is intended)
    #: A limb is moved by the pose when a joint of it turns by dead-band + this many tolerance scales (the grader's
    #: activity threshold, ``GradeParams.active_ratio``): only then may a placement of that limb be inferred.
    limb_active_ratio: float = 1.5
    hidden_visibility: float = 0.5  #: an active element predicted less visible than this counts as hidden ...
    hidden_salience: float = 0.5  #: ... when its salience is at least this
    #: Centre of mass this far outside the support polygon is a balance problem. A visitor makes up smaller offsets
    #: by tilting the stance leg(s) inside their tolerance band (leg length 0.49 x tan 8-10 deg), which is also what
    #: a mannequin standing on one straight leg needs (about 0.05).
    balance_margin: float = 0.08
    view: ViewParams = field(default_factory=ViewParams)


def nominal_camera(width: int = 1920, height: int = 1080) -> CameraModel:
    """The camera assumed when none is calibrated: 1.9 m high on the totem, pitched 20 deg down, 75 deg wide."""
    return CameraModel.from_fov(width, height, hfov_deg=75.0, height_m=1.9, pitch_deg=20.0)


# -------------------------------------------------------------------------------------------------------- warnings
_WARNINGS: dict[str, tuple[str, str]] = {
    "joint_limit": ("'{key}' 자세가 관절 가동 범위를 벗어납니다: {details}", "keyframe '{key}' exceeds the joint limits: {details_en}"),
    "balance": (
        "'{key}' 자세는 무게중심이 발 지지면에서 {cm} cm 벗어나 있습니다: 지지 없이는 유지하기 어렵습니다",
        "in keyframe '{key}' the centre of mass is {cm} cm outside the feet: the pose cannot be held without support",
    ),
    "no_motion": ("움직임이 없는 이동입니다: {start} → {goal}", "this move asks for no movement: {start} -> {goal}"),
    "indistinguishable": (
        "카메라 한 대로는 시작 자세와 구별할 수 없습니다: {start} → {goal} ({facing}에서 가장 잘 보이는 '{element}'도 "
        "허용 폭의 {ratio}배만 움직임, {need}배 필요)",
        "cannot be told apart from the starting pose with one camera: {start} -> {goal} (seen {facing_en}, the best "
        "element '{element}' moves only {ratio} tolerance scales; {need} needed)",
    ),
    "indistinguishable_hidden": (
        "카메라 한 대로는 시작 자세와 구별할 수 없습니다: {start} → {goal} ({facing}에서는 움직이는 부위가 모두 가려짐)",
        "cannot be told apart from the starting pose with one camera: {start} -> {goal} (seen {facing_en}, every "
        "moving part is hidden)",
    ),
    "hidden": (
        "추천 방향({facing})에서는 '{key}' 자세의 중요한 부위가 가려져 채점되지 않습니다: {elements}",
        "seen {facing_en}, salient parts of keyframe '{key}' are hidden and will not be scored: {elements}",
    ),
    "facing_poor": (
        "지정한 방향({facing})에서는 이 운동이 잘 보이지 않습니다: 관측도 {omega} (가장 좋은 방향: {best}, {best_omega})",
        "the authored facing ({facing_en}) observes this exercise poorly: observability {omega} "
        "(best: {best_en}, {best_omega})",
    ),
    "no_visibility_model": (
        "가림 예측 모델을 쓸 수 없어 모든 부위를 보이는 것으로 처리했습니다",
        "the occlusion model is unavailable: every landmark is treated as visible",
    ),
    "low_coverage": (
        "{facing}에서 카메라가 {start} → {goal} 동작을 충분히 보지 못합니다 (동작의 {cov}%만 보임, {need}% 필요; 가장 "
        "안 보이는 부위: {elements}). 모든 방문객을 충분히 보는 방향이 없으니, 카메라 쪽이 아닌 옆 방향으로 더 크게 "
        "움직이도록 동작을 바꾸거나 카메라 위치를 바꾸세요",
        "seen {facing_en}, the camera sees too little of {start} -> {goal} ({cov} % of the movement, {need} % needed; "
        "least seen: {elements}). No direction covers every visitor: make the movement larger and across the camera's "
        "view rather than toward it, or move the camera",
    ),
    "low_coverage_other_facing": (
        "{facing}에서 카메라가 {start} → {goal} 동작을 충분히 보지 못합니다 (동작의 {cov}%만 보임, {need}% 필요; 가장 "
        "안 보이는 부위: {elements}). {best}에서는 모든 방문객이 충분히 보이니, 화면을 마주볼 필요가 없다면 방향을 "
        "그쪽으로 지정하세요",
        "seen {facing_en}, the camera sees too little of {start} -> {goal} ({cov} % of the movement, {need} % needed; "
        "least seen: {elements}). Seen {best_en}, every visitor would be covered: set that facing if the exercise need "
        "not face the screen",
    ),
    "low_coverage_visitors": (
        "{facing}에서 {who}에게는 {start} → {goal} 동작이 충분히 보이지 않습니다 (동작의 {cov}%만 보임, {need}% 필요; "
        "가장 안 보이는 부위: {elements}). 카메라 위치나 서는 위치를 조정하세요",
        "seen {facing_en}, the camera sees too little of {start} -> {goal} for {who_en} ({cov} % of the movement, "
        "{need} % needed; least seen: {elements}). Adjust the camera position or the standing zone",
    ),
    "low_coverage_facing": (
        "지정한 방향({facing})에서는 카메라가 {start} → {goal} 동작을 충분히 보지 못합니다 (동작의 {cov}%만 보임, "
        "{need}% 필요). 방향을 'auto'로 하거나 {best}으로 바꾸세요",
        "the authored facing ({facing_en}) lets the camera see too little of {start} -> {goal} ({cov} % of the "
        "movement, {need} % needed): set the facing to 'auto' or {best_en}",
    ),
    "per_side_facing": (
        "한 방향에서는 카메라가 양쪽 동작을 모두 충분히 볼 수 없어, 왼쪽은 {left}, 오른쪽은 {right}에서 합니다 "
        "(쪽을 바꿀 때 몸을 돌림)",
        "no single facing lets the camera see enough of both sides' movement: the left side is done {left_en}, the "
        "right side {right_en} (the visitor turns at the side change)",
    ),
    "per_side_facing_sides": (
        "한 방향에서는 카메라가 왼쪽 동작과 오른쪽 동작을 구별할 수 없어, 왼쪽은 {left}, 오른쪽은 {right}에서 합니다 "
        "(쪽을 바꿀 때 몸을 돌림; 돌지 않으면 그 쪽은 채점하지 않음)",
        "from one facing the camera cannot tell the left side from the right side: the left side is done {left_en}, "
        "the right side {right_en} (the visitor turns at the side change; a side done without turning is not scored)",
    ),
    "out_of_frame": (
        "{facing}에서 {who}의 '{element}'(자세 '{pose}')가 화면 {edge} 밖으로 나가 {start} → {goal} 동작을 채점할 수 "
        "없습니다(한 걸음 물러서라는 안내가 나옵니다). {remedy}",
        "seen {facing_en}, the '{element}' of {who_en} leaves the picture at the {edge_en} in pose '{pose}': too much of "
        "{start} -> {goal} is outside the picture to grade it for them (they are asked to step). {remedy_en}",
    ),
    "facing_for_sides": (
        "카메라가 왼쪽 동작과 오른쪽 동작을 구별할 수 있도록 {facing}을 추천합니다",
        "planned {facing_en} so that the camera can tell the left side from the right side",
    ),
    "sides_indistinguishable": (
        "{facing}에서는 카메라가 왼쪽과 오른쪽 동작을 구별하지 못합니다: 반대쪽으로 해도 약 {score}%를 받으므로 어느 쪽을 "
        "했는지는 채점하지 않습니다 (가장 큰 차이: '{element}', 허용 폭의 {ratio}배). 바꾸려면 양쪽이 카메라에 다르게 "
        "보이도록 동작을 고치세요",
        "seen {facing_en}, the camera cannot tell the left side from the right side: doing the other side would still "
        "score about {score} %, so the score does not check which side is done (clearest difference: '{element}', "
        "{ratio} tolerance scales). To change that, make the two sides look different to the camera",
    ),
    "sides_indistinguishable_hidden": (
        "{facing}에서는 카메라가 왼쪽과 오른쪽 동작을 구별하지 못합니다: 반대쪽으로 해도 약 {score}%를 받으므로 어느 쪽을 "
        "했는지는 채점하지 않습니다 (양쪽이 다른 부위가 보이지 않음). 바꾸려면 양쪽이 카메라에 다르게 보이도록 동작을 "
        "고치세요",
        "seen {facing_en}, the camera cannot tell the left side from the right side: doing the other side would still "
        "score about {score} %, so the score does not check which side is done (no visible part differs). To change "
        "that, make the two sides look different to the camera",
    ),
}


@dataclass(frozen=True, slots=True)
class CompileWarning:
    """A compile-time finding for the author (``CompiledExercise.warnings`` holds ``str()`` of each)."""

    #: ``joint_limit``, ``balance``, ``no_motion``, ``indistinguishable``, ``hidden``, ``facing_poor``, ``low_coverage``,
    #: ``per_side_facing``, ``facing_for_sides``, ``sides_indistinguishable``, ``no_visibility_model``
    code: str
    ko: str
    en: str
    key: str = ""  #: keyframe concerned, if any
    start: str = ""  #: leg concerned, if any
    goal: str = ""

    def message(self, lang: str = "ko") -> str:
        """The message in ``lang`` (``"ko"`` or ``"en"``)."""
        return self.ko if lang == "ko" else self.en

    def __str__(self) -> str:
        return f"[{self.code}] {self.ko} / {self.en}"


def _warning(code: str, key: str = "", start: str = "", goal: str = "", template: str = "", **values: Any) -> CompileWarning:
    ko_t, en_t = _WARNINGS[template or code]
    fields = {"key": key, "start": start, "goal": goal, **values}
    return CompileWarning(code, ko_t.format(**fields), en_t.format(**fields), key, start, goal)


def _facing_words(psi: float) -> tuple[str, str]:
    """A heading in words (Korean, English)."""
    deg = math.degrees(math.atan2(math.sin(psi), math.cos(psi)))
    if abs(deg) < 7.5:
        return "정면", "facing the screen"
    if abs(deg) > 172.5:
        return "뒤로 돈 방향", "with the back to the screen"
    side_ko, side_en = ("왼쪽", "left") if deg > 0 else ("오른쪽", "right")
    return f"{side_ko}으로 {abs(deg):.0f}° 돈 방향", f"turned {abs(deg):.0f} deg to the {side_en}"


def _tenths_below(value: float) -> str:
    """A ratio rounded down to tenths (2.96 reads "2.9", never "3" next to "3 needed")."""
    return format_number(math.floor(max(value, 0.0) * 10.0 + 1e-9) / 10.0)


def _leg_facing(plan: ViewPlan, lv: LegView) -> float:
    """The heading planned for one leg (its side's facing when the sides are planned apart)."""
    if plan.per_side:
        for side in ("left", "right"):
            if side in lv.sides and side in plan.side_facing:
                return plan.side_facing[side]
    return plan.facing


def _best_feasible(plan: ViewPlan) -> int:
    """Grid index of the feasible heading with the highest Omega (``plan.feasible`` must not be empty)."""
    return int(np.argmax(np.where(plan.feasible, plan.omega, -np.inf)))


def _who(visitors: Sequence[tuple[float, float]],
         population: Sequence[tuple[float, float]] | None = None) -> tuple[str, str]:
    """The visitors ``(distance m, stature m)`` a warning is about, in words (Korean, English), worst off first:
    "visitors 2 m away" only when every visitor of the population at that distance is concerned, "visitors 1.95 m
    tall" only when every distance of that stature is, otherwise the statures and distances concerned, or "some
    visitors" with the worst one as the example."""
    if not visitors:
        return "방문객", "visitors"
    pop = list(population) if population is not None else list(visitors)
    distances = sorted({d for d, _ in visitors})
    statures = sorted({s for _, s in visitors})

    def num(x: float, digits: int) -> str:
        return format_number(round(x, digits))

    if len(distances) == 1 and len(statures) > 1:
        d = distances[0]
        every = {s for dd, s in pop if abs(dd - d) < 1e-6} <= set(statures)
        if every:
            return f"{num(d, 1)} m 거리의 방문객", f"visitors {num(d, 1)} m away"
        tall = ", ".join(num(s, 2) for s in statures)
        return f"{num(d, 1)} m 거리의 키 {tall} m 방문객", f"visitors {tall} m tall at {num(d, 1)} m"
    if len(statures) == 1:
        s = statures[0]
        every = {d for d, ss in pop if abs(ss - s) < 1e-6} <= set(distances)
        if every:
            return f"키 {num(s, 2)} m인 방문객", f"visitors {num(s, 2)} m tall"
        away = ", ".join(num(d, 1) for d in distances)
        return f"{away} m 거리의 키 {num(s, 2)} m 방문객", f"visitors {num(s, 2)} m tall at {away} m"
    d, s = visitors[0]
    return f"일부 방문객(예: 키 {num(s, 2)} m, {num(d, 1)} m 거리)", f"some visitors (e.g. {num(s, 2)} m tall at {num(d, 1)} m)"


@dataclass(slots=True)
class CompileReport:
    """Everything compilation found out: the compiled exercise, the view plan and the warnings."""

    compiled: CompiledExercise
    warnings: list[CompileWarning]
    view: ViewPlan
    camera: CameraModel  #: the camera the exercise was compiled for
    mirror_of: dict[str, str] = field(default_factory=dict)  #: generated mirror key -> authored key


# --------------------------------------------------------------------------------------------------- geometry tools
def centre_of_mass(landmarks_b: np.ndarray) -> np.ndarray:
    """Whole-body centre of mass ``[..., 3]`` from landmarks ``[..., NUM_LANDMARKS, 3]`` (segment mass table above)."""
    lm = np.asarray(landmarks_b, dtype=np.float64)
    a, b = lm[..., _MASS_A, :], lm[..., _MASS_B, :]
    points = a + _MASS_T[:, None] * (b - a)
    return (points * _MASS_W[:, None]).sum(axis=-2) / _MASS_W.sum()


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise, Andrew's monotone chain) of 2D points ``[N, 2]``."""
    pts = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts, dtype=np.float64).reshape(-1, 2)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _segment_distance_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    t = float(np.clip(np.dot(p - a, d) / max(float(np.dot(d, d)), 1e-18), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * d)))


def support_polygon(landmarks_b: np.ndarray, support: Sequence[bool]) -> np.ndarray:
    """Floor polygon ``[K, 2]`` (X, Z; counter-clockwise) of the sole landmarks of the supporting feet on the floor."""
    lm = np.asarray(landmarks_b, dtype=np.float64)
    soles = [_SOLE[s] for s, flag in zip(("l", "r"), support, strict=True) if flag]
    if not soles:
        soles = [_SOLE["l"], _SOLE["r"]]
    idx = np.concatenate(soles)
    low = float(lm[idx, 1].min())
    on_floor = idx[lm[idx, 1] <= low + SUPPORT_BAND]
    return _convex_hull(lm[on_floor][:, [0, 2]])


def balance_offset(landmarks_b: np.ndarray, support: Sequence[bool]) -> float:
    """How far (same unit as the landmarks) the centre of mass, projected on the floor, lies outside the support
    polygon of the feet; 0 when it is inside."""
    com = centre_of_mass(landmarks_b)
    point = np.array([com[0], com[2]], dtype=np.float64)
    hull = support_polygon(landmarks_b, support)
    n = hull.shape[0]
    if n == 0:
        return math.inf
    if n == 1:
        return float(np.linalg.norm(point - hull[0]))
    if n == 2:
        return _segment_distance_2d(point, hull[0], hull[1])
    edges = np.roll(hull, -1, axis=0) - hull
    rel = point - hull
    if bool(np.all(edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0] >= -1e-12)):
        return 0.0
    return min(_segment_distance_2d(point, hull[i], hull[(i + 1) % n]) for i in range(n))


def _relation_weight(rest_distance: float, p: CompileParams) -> float:
    return float(min(1.0, max(p.relation_weight_min, rest_distance / max(p.relation_weight_ref, 1e-6))))


#: The limb that carries each limb landmark of the relation candidates, and the joints that move it on their own.
_LIMB_OF: dict[str, str] = {f"{s}_{n}": f"{s}_{limb}" for s in ("l", "r")
                            for limb, names in (("arm", ("wrist", "elbow")), ("leg", ("ankle", "knee"))) for n in names}
_LIMB_JOINTS: dict[str, np.ndarray] = {
    f"{s}_{limb}": np.array([JOINT_INDEX[f"{s}_{j}"] for j in joints], dtype=np.intp)
    for s in ("l", "r") for limb, joints in (("arm", ("shoulder", "elbow")), ("leg", ("hip", "knee")))
}


_LIMB_SEGMENTS: dict[str, np.ndarray] = {
    f"{s}_{limb}": np.array([SEGMENT_INDEX[f"{s}_{n}"] for n in names], dtype=np.intp)
    for s in ("l", "r") for limb, names in (("arm", ("upper_arm", "forearm", "hand")),
                                            ("leg", ("thigh", "shin", "foot", "instep")))
}


def moved_limbs(quat: np.ndarray, params: CompileParams | None = None, importance: np.ndarray | None = None) -> set[str]:
    """Limbs (``l_arm``, ``r_arm``, ``l_leg``, ``r_leg``) a pose moves with their own joints: a shoulder or elbow (hip
    or knee) rotated from neutral by at least the grader's activity threshold for limbs (dead-band + 1.5 tolerance
    scales, 20 deg with the defaults). A limb only carried along by the trunk (a hanging arm in a side bend) is not,
    and neither is a limb whose segments all have importance 0 (``importance [NUM_SEGMENTS]``: a free hand)."""
    p = params or CompileParams()
    dead, tau, _ = GROUP_DEFAULTS["limb"]
    threshold = math.radians(dead + p.limb_active_ratio * tau)
    q = np.asarray(quat, dtype=np.float64)
    angle = 2.0 * np.arctan2(np.linalg.norm(q[:, 1:], axis=-1), np.abs(q[:, 0]))  # rotation from identity, per joint
    out = {limb for limb, joints in _LIMB_JOINTS.items() if float(angle[joints].max()) >= threshold}
    if importance is not None:
        imp = np.asarray(importance, dtype=np.float64)
        out = {limb for limb in out if float(imp[_LIMB_SEGMENTS[limb]].max()) > 0.0}
    return out


def infer_relations(landmarks_b: np.ndarray, params: CompileParams | None = None,
                    quat: np.ndarray | None = None, importance: np.ndarray | None = None) -> list[Relation]:
    """Contacts and placements the pose ``landmarks_b`` (unit stature, ``[NUM_LANDMARKS, 3]``) asks for (step 2).

    A *contact* (two landmarks the pose brings together) is always intended. A *placement* only between two limbs the
    pose moves on their own (:func:`moved_limbs`, from the joint rotations ``quat``): crossed ankles or wrists - two
    kinematic chains placed relative to each other, which their segment directions alone do not make salient. A limb's
    placement relative to the trunk or the head is already fixed by that limb's own (scored) segment directions, and
    a passive limb's is a by-product of the trunk (a hanging hand and the hip when the trunk bends): neither is
    inferred, nor is a placement of a limb whose segments all have importance 0 (``importance``). One relation per
    pair of limbs is enough: a contact between two limbs makes their placements redundant, and of several placements
    between the same two limbs only the closest pair is kept. Without ``quat`` every limb counts as moved and nothing
    is pruned (the pre-v2 behaviour, trunk placements included).
    """
    p = params or CompileParams()
    lm = np.asarray(landmarks_b, dtype=np.float64)
    moved = None if quat is None else moved_limbs(quat, p, importance)
    found: list[tuple[Relation, bool, float]] = []  # (relation, contact, distance)
    for a, b in RELATION_CANDIDATES:
        ia, ib = LANDMARK_INDEX[a], LANDMARK_INDEX[b]
        off = lm[ia] - lm[ib]
        off0 = _REST_LANDMARKS[ia] - _REST_LANDMARKS[ib]
        dist = float(np.linalg.norm(off))
        change = float(np.linalg.norm(off - off0))
        if dist < p.contact_frac and change >= p.contact_frac:
            radius, tolerance, contact = p.contact_radius, p.contact_tolerance, True
        elif change > p.placement_change_frac and dist < p.placement_within_frac:
            if moved is not None and not all(_LIMB_OF.get(n) in moved for n in (a, b)):
                continue  # incidental: relative to the trunk or head, or a limb the pose does not move
            radius, tolerance, contact = p.placement_radius, p.placement_tolerance, False
        else:
            continue
        found.append((Relation(a=ia, b=ib, offset_b=off.astype(np.float32), radius=float(radius),
                               falloff=float(tolerance), weight=_relation_weight(float(np.linalg.norm(off0)), p),
                               critical=False, label=f"{a}-{b}"), contact, dist))
    if moved is None:
        return [r for r, _, _ in found]
    out = []
    for r, contact, dist in found:
        if contact:
            out.append(r)
            continue
        pair = frozenset((_LIMB_OF[LANDMARK_NAMES[r.a]], _LIMB_OF[LANDMARK_NAMES[r.b]]))
        rivals = [(c, d) for q, c, d in found if q is not r and pair == frozenset(
            (_LIMB_OF.get(LANDMARK_NAMES[q.a]), _LIMB_OF.get(LANDMARK_NAMES[q.b])))]
        if not any(c or d < dist for c, d in rivals):
            out.append(r)
    return out


def _merge_relations(relations: list[Relation], entries: Sequence[tuple[RelationSpec, bool]], landmarks_b: np.ndarray,
                     p: CompileParams) -> list[Relation]:
    """Apply author entries ``(entry, may_add)`` to inferred relations: change or remove the relation of the entry's
    pair; add a new relation only when ``may_add`` (the entry names this keyframe)."""
    lm = np.asarray(landmarks_b, dtype=np.float64)
    out = list(relations)
    for e, may_add in entries:
        ia, ib = LANDMARK_INDEX[e.a], LANDMARK_INDEX[e.b]
        same = [i for i, r in enumerate(out) if {r.a, r.b} == {ia, ib}]
        if e.remove:
            out = [r for i, r in enumerate(out) if i not in same]
            continue
        if not same and not may_add:
            continue
        named_weight = float(e.weight) if e.weight is not None else p.relation_weight_named
        if same:
            r = out[same[0]]
            out[same[0]] = replace(
                r,
                radius=r.radius if e.radius is None else float(e.radius),
                falloff=r.falloff if e.tolerance is None else float(e.tolerance),
                weight=named_weight,
                critical=r.critical if e.critical is None else bool(e.critical),
                label=e.label or r.label,
            )
            continue
        off = lm[ia] - lm[ib]
        contact = float(np.linalg.norm(off)) < p.contact_frac
        out.append(Relation(
            a=ia, b=ib, offset_b=off.astype(np.float32),
            radius=float(e.radius if e.radius is not None else (p.contact_radius if contact else p.placement_radius)),
            falloff=float(e.tolerance if e.tolerance is not None else (p.contact_tolerance if contact else p.placement_tolerance)),
            weight=named_weight, critical=bool(e.critical), label=e.label or f"{e.a}-{e.b}",
        ))
    return out


def _apply_overrides(values: np.ndarray, overrides: Mapping[str, float] | None) -> None:
    if not overrides:
        return
    for group in SEGMENT_GROUPS:  # groups first, so that a segment entry wins over its group's entry
        if group in overrides:
            values[[i for i, g in enumerate(SEGMENT_GROUP) if g == group]] = float(overrides[group])
    for name, value in overrides.items():
        if name in SEGMENT_INDEX:
            values[SEGMENT_INDEX[name]] = float(value)


def _same_compiled(a: CompiledPose, b: CompiledPose) -> bool:
    """True when two compiled poses score identically (used to reuse symmetric keyframes for both sides)."""
    if float(np.max(pose_distance(a.pose, b.pose))) > 1e-4:
        return False
    for x, y in ((a.importance, b.importance), (a.dead, b.dead), (a.tau, b.tau)):
        if not np.allclose(x, y, atol=1e-6):
            return False
    if not np.array_equal(a.critical, b.critical):
        return False

    def sig(rels: list[Relation]) -> list[tuple[Any, ...]]:
        return sorted((tuple(sorted((r.a, r.b))), round(r.radius, 6), round(r.falloff, 6), round(r.weight, 6), r.critical)
                      for r in rels)

    return sig(a.relations) == sig(b.relations)


# -------------------------------------------------------------------------------------------------------- compiler
@dataclass(slots=True)
class _Draft:
    kind: str
    start: str
    goal: str
    seconds: float
    returning: bool
    weight: float


class _Compiler:
    def __init__(self, exercise: Exercise, camera: CameraModel, params: CompileParams) -> None:
        self.ex = exercise
        self.cam = camera
        self.p = params
        self.headings = heading_grid(0.0, 180.0, params.heading_step_deg)
        self.warnings: list[CompileWarning] = []
        if _visibility_for_headings is None:
            self.warnings.append(_warning("no_visibility_model"))

    # ------------------------------------------------------------------ keyframes
    def add_visibility(self, poses: dict[str, CompiledPose]) -> None:
        """Predicted visibility tables of every compiled pose, in one vectorised pass (step 4)."""
        if _visibility_for_headings is None or not poses:
            return
        s = self.p.view.stature_m
        stack = np.stack([np.asarray(c.landmarks_b, dtype=np.float64) for c in poses.values()]) * s
        vis = np.asarray(_visibility_for_headings(stack, s, self.cam, self.p.view.distance_m, self.headings),
                         dtype=np.float32)
        for key, table in zip(list(poses), vis, strict=True):
            poses[key] = replace(poses[key], visibility=table)

    def segment_arrays(self, scoring: KeyScoring | None, mirrored: bool) -> tuple[np.ndarray, ...]:
        dead = np.array([GROUP_DEFAULTS[g][0] for g in SEGMENT_GROUP], dtype=np.float64)
        tau = np.array([GROUP_DEFAULTS[g][1] for g in SEGMENT_GROUP], dtype=np.float64)
        imp = np.array([GROUP_DEFAULTS[g][2] for g in SEGMENT_GROUP], dtype=np.float64)
        crit = np.zeros(NUM_SEGMENTS, dtype=bool)
        sc = self.ex.scoring
        layers = [(sc.importance, sc.dead_deg, sc.tolerance_deg, sc.critical)]
        if scoring is not None:
            layers.append((scoring.importance, scoring.dead_deg, scoring.tolerance_deg, scoring.critical))
        for l_imp, l_dead, l_tau, l_crit in layers:
            _apply_overrides(imp, l_imp)
            _apply_overrides(dead, l_dead)
            _apply_overrides(tau, l_tau)
            for name in l_crit or ():
                crit[SEGMENT_INDEX[name]] = True
        if mirrored:  # overrides are authored for the left side
            perm = np.array(SEGMENT_MIRROR, dtype=np.intp)
            imp, dead, tau, crit = imp[perm], dead[perm], tau[perm], crit[perm]
        tau = tau * float(sc.difficulty_scale)
        return (imp.astype(np.float32), np.radians(dead).astype(np.float32), np.radians(tau).astype(np.float32), crit)

    def relations(self, src: str, landmarks_b: np.ndarray, scoring: KeyScoring | None, mirrored: bool,
                  quat: np.ndarray, importance: np.ndarray) -> list[Relation]:
        sc = self.ex.scoring
        # Exercise-level entries change or remove inferred relations everywhere; they add a relation only to the
        # keyframes they name. A keyframe's own entries may always add.
        entries: list[tuple[RelationSpec, bool]] = []
        if isinstance(sc.relations, list):
            entries += [(e, bool(e.keys)) for e in sc.relations if not e.keys or src in e.keys]
        if scoring is not None and scoring.relations:
            entries += [(e, True) for e in scoring.relations]
        if mirrored:
            entries = [(mirror_relation(e), add) for e, add in entries]
        inferred = infer_relations(landmarks_b, self.p, quat, importance) if sc.relations != "none" else []
        merged = _merge_relations(inferred, entries, landmarks_b, self.p)
        scale = float(sc.difficulty_scale)
        return [replace(r, falloff=float(r.falloff) * scale) for r in merged] if scale != 1.0 else merged

    def compile_pose(self, key: str, pose: Pose, src: str, mirrored: bool) -> CompiledPose:
        quat = np.ascontiguousarray(pose.quat, dtype=np.float32)
        lm, support = pose_landmarks(quat)
        lm = np.asarray(lm, dtype=np.float32)
        kf = self.ex.keyframes.get(src)
        ks = kf.scoring if kf is not None else None
        # Overrides are authored for the left side: segment arrays are built from them as written and permuted as a
        # whole for a mirrored key; relation entries are mirrored by name because relations are inferred on the
        # mirrored geometry itself.
        imp, dead, tau, crit = self.segment_arrays(ks, mirrored=mirrored)
        return CompiledPose(  # the visibility table is added for all poses at once (add_visibility)
            key=key, pose=Pose(quat.copy()), landmarks_b=lm, importance=imp, dead=dead, tau=tau, critical=crit,
            relations=self.relations(src, lm, ks, mirrored, quat, imp), support=(bool(support[0]), bool(support[1])),
        )

    # ------------------------------------------------------------------ timeline
    def drafts(self, authored: Mapping[str, Pose]) -> list[_Draft]:
        timeline = self.ex.timeline
        n = len(timeline)
        starts: list[str] = []
        for i, e in enumerate(timeline):
            if e.kind == "move":
                starts.append(e.start)
                continue
            key = e.goal
            prev = timeline[i - 1] if i > 0 else (timeline[-1] if n > 1 else None)
            prev_start = starts[i - 1] if i > 0 else None
            if prev is None:
                start = REST_KEY
            elif prev.kind == "move" and prev.goal == key:
                start = prev.start
            elif prev.kind == "hold" and prev.goal == key:
                start = prev_start if prev_start is not None else REST_KEY
            elif prev.goal != key:
                start = prev.goal
            else:
                start = REST_KEY
            starts.append(start)
        home = starts[0]
        out: list[_Draft] = []
        for e, start in zip(timeline, starts, strict=True):
            if e.kind == "move":
                is_rest = is_identity_pose(authored[e.goal], tol=1e-4)
                returning = e.returning if e.returning is not None else (e.goal == home or is_rest)
                weight = e.weight if e.weight is not None else (0.5 if returning else 1.0)
            else:
                # A hold in the cycle's start pose (or at rest) - "hold pull 1 s" after pulling back - is part of the
                # return, not a goal: flagged and weighted as the return it follows (the runner credits it, like the
                # return, with the share of the pose the visitor came back from).
                in_start = (e.goal == home or is_identity_pose(authored[e.goal], tol=1e-4)) and start != e.goal
                returning = in_start if e.returning is None else bool(e.returning)
                weight = e.weight if e.weight is not None else (0.5 if returning else 1.0)
            out.append(_Draft(e.kind, start, e.goal, float(e.seconds), bool(returning), float(weight)))
        return out

    # ------------------------------------------------------------------ main
    def run(self) -> CompileReport:
        ex, p = self.ex, self.p
        authored = resolve_poses(ex)
        drafts = self.drafts(authored)
        poses: dict[str, CompiledPose] = {key: self.compile_pose(key, pose, key, False) for key, pose in authored.items()}
        if any(REST_KEY in (d.start, d.goal) for d in drafts):
            rest_key = next((k for k, pose in authored.items() if is_identity_pose(pose, tol=1e-4)), None)
            if rest_key is None:
                rest_key = REST_KEY
                poses[REST_KEY] = self.compile_pose(REST_KEY, Pose.rest(), REST_KEY, False)
            for d in drafts:
                d.start = rest_key if d.start == REST_KEY else d.start

        # Sides: mirror every keyframe the timeline uses; symmetric ones serve both sides.
        mirror_map: dict[str, str] = {}
        mirror_of: dict[str, str] = {}
        if ex.sides != "none":
            for key in dict.fromkeys(k for d in drafts for k in (d.start, d.goal)):
                src = source_key(key)
                mirrored = self.compile_pose(mirror_key(key), mirror_pose(poses[key].pose), src, True)
                if _same_compiled(poses[key], mirrored):
                    mirror_map[key] = key
                else:
                    mirror_map[key] = mirrored.key
                    poses[mirrored.key] = mirrored
                    mirror_of[mirrored.key] = key

        def plans(side: str, keymap: Mapping[str, str] | None) -> list[LegPlan]:
            m = keymap or {}
            return [LegPlan(d.kind, m.get(d.start, d.start), m.get(d.goal, d.goal), d.seconds, side, d.weight, d.returning)  # type: ignore[arg-type]
                    for d in drafts]

        repetitions = int(ex.repetitions)
        if ex.sides == "alternate":
            cycle = plans("left", None) + plans("right", mirror_map)
        elif ex.sides == "left_then_right":
            cycle = plans("left", None) * repetitions + plans("right", mirror_map) * repetitions
            repetitions = 1
        else:
            cycle = plans("none", None)

        # View planning over every distinct (baseline, goal) pair of the cycle. A goal with a distinct mirror image
        # is also compared with it (the pose a visitor doing the other side shows): the side check.
        other = {**{k: v for k, v in mirror_map.items() if v != k}, **mirror_of}
        pairs = list(dict.fromkeys((lp.start, lp.goal) for lp in cycle))
        sides: dict[tuple[str, str], set[str]] = {pair: set() for pair in pairs}
        returning: dict[tuple[str, str], bool] = dict.fromkeys(pairs, True)
        for lp in cycle:
            sides[(lp.start, lp.goal)].add(lp.side)
            returning[(lp.start, lp.goal)] &= bool(lp.returning)
        self.add_visibility(poses)
        cache: dict[object, np.ndarray] = {}
        prepare_visitors(poses.values(), p.view, cache)
        legs = [leg_view(poses[s], poses[g], self.cam, self.headings, p.view,
                         wrong=poses[other[g]] if ex.sides != "none" and g in other else None,
                         sides=tuple(sorted(sides[(s, g)])), returning=returning[(s, g)], cache=cache)
                for s, g in pairs]
        plan = plan_view(legs, self.headings, ex.facing, p.view)
        if plan.per_side:  # mirror-image facings: every leg carries its side's heading and range
            cycle = [replace(lp, facing=plan.side_facing[lp.side], facing_range=plan.side_range[lp.side])
                     if lp.side in plan.side_facing else lp for lp in cycle]
        self.check(authored, poses, cycle, legs, plan)

        compiled = CompiledExercise(
            id=ex.id, name=dict(ex.name), category=ex.category, difficulty=int(ex.difficulty), facing=float(plan.facing),
            facing_range=(float(plan.facing_range[0]), float(plan.facing_range[1])),
            vis_headings=np.asarray(self.headings, dtype=np.float32), poses=poses, cycle=cycle, repetitions=repetitions,
            pass_score=float(ex.scoring.pass_score), safe_overshoot=float(ex.scoring.safe_overshoot),
            about=dict(ex.about), cues={k: dict(v) for k, v in ex.cues.items()},
            warnings=[str(w) for w in self.warnings], source_hash=source_hash(ex),
            sides_distinguishable=bool(plan.sides_distinguishable),
        )
        _log.debug("compiled %s: %d poses, %d legs, facing %.0f deg, %d warning(s)", ex.id, len(poses), len(cycle),
                   math.degrees(plan.facing), len(self.warnings))
        return CompileReport(compiled=compiled, warnings=list(self.warnings), view=plan, camera=self.cam,
                             mirror_of=mirror_of)

    # ------------------------------------------------------------------ findings
    def check(self, authored: Mapping[str, Pose], poses: Mapping[str, CompiledPose], cycle: Sequence[LegPlan],
              legs: Sequence[LegView], plan: ViewPlan) -> None:
        p = self.p
        warn = self.warnings.append
        for key in self.ex.keyframes:
            violations = limit_violations(authored[key])
            if violations:
                items = [f"{joint} {angle} {'+' if v > 0 else '-'}{abs(v):.0f}"
                         for joint, angles in violations.items() for angle, v in angles.items()]
                warn(_warning("joint_limit", key=key, details="; ".join(f"{i}°" for i in items),
                              details_en="; ".join(f"{i} deg" for i in items)))
            compiled = poses[key]
            offset = balance_offset(compiled.landmarks_b, compiled.support)
            if offset > p.balance_margin:
                warn(_warning("balance", key=key, cm=format_number(round(offset * p.view.stature_m * 100.0))))
        moves = {(lp.start, lp.goal) for lp in cycle if lp.kind == "move"}
        targets = {(lp.start, lp.goal) for lp in cycle if not lp.returning}
        reported: set[tuple[str, frozenset[str]]] = set()
        hidden_keys: set[str] = set()
        for lv in legs:
            pair = (lv.start, lv.goal)
            sig = frozenset((source_key(lv.start), source_key(lv.goal)))
            if not lv.moves:
                if pair in moves and ("no_motion", sig) not in reported:
                    reported.add(("no_motion", sig))
                    warn(_warning("no_motion", start=lv.start, goal=lv.goal))
                continue
            h = plan.leg_index(lv)  # each leg at the facing planned for it (its side's, when the sides differ)
            facing_ko, facing_en = _facing_words(_leg_facing(plan, lv))
            ratio, element, need = lv.distinguishable(h, p.view)
            if ratio < need - 1e-6 and ("indistinguishable", sig) not in reported:
                reported.add(("indistinguishable", sig))
                warn(_warning("indistinguishable", start=lv.start, goal=lv.goal, facing=facing_ko, facing_en=facing_en,
                              element=element, ratio=_tenths_below(ratio),
                              need=format_number(round(need, 1)),
                              template="indistinguishable" if element else "indistinguishable_hidden"))
            if pair in targets and source_key(lv.goal) not in hidden_keys:
                hidden = lv.hidden(h, p.hidden_salience, p.hidden_visibility)
                if hidden:
                    hidden_keys.add(source_key(lv.goal))
                    warn(_warning("hidden", key=lv.goal, facing=facing_ko, facing_en=facing_en,
                                  elements=", ".join(hidden)))
        framed_out = self.check_framing(poses, legs, plan)
        self.check_coverage(legs, plan, framed_out)
        self.check_sides(legs, plan)
        if self.ex.facing in FACING_ANGLES:
            h = plan.facing_index
            facing_ko, facing_en = _facing_words(plan.facing)
            best = float(plan.omega[plan.best_index])
            here = float(plan.omega[h])
            if here < p.view.acceptable_share * best:
                best_ko, best_en = _facing_words(plan.best_facing)
                warn(_warning("facing_poor", facing=facing_ko, facing_en=facing_en, omega=f"{here:.2f}",
                              best=best_ko, best_en=best_en, best_omega=f"{best:.2f}"))

    def check_framing(self, poses: Mapping[str, CompiledPose], legs: Sequence[LegView],
                      plan: ViewPlan) -> dict[tuple[str, str], set[int]]:
        """The in-frame check: for every moving leg - returns included - at its planned facing, the share of what a
        correct performance measures that is inside the picture in the goal pose (``LegView.framed``, the image
        itself: what a pose network reports), for every visitor of the planner's population (1.10-1.95 m tall at
        2.0-3.2 m). Below the runtime gate (``ViewParams.frame_gate``) the runner withholds the goal's grade for them
        and asks for a step - the leg cannot be completed there; above it the parts outside the picture are not
        required and the rest is graded (the coverage says how much is checked). One warning, for the leg most visitors
        are withheld on, naming the visitor worst off, the element and edge, and the remedy: the distance from which
        every one of them is graded (per stature, at most ``ViewParams.frame_far_m``), else a camera mounted in
        portrait when that frames them where they stand, else that the camera must be raised or re-tilted. Returns the
        visitors (indices) withheld on each warned leg."""
        vp = self.p.view
        visitors = plan.visitors
        worst: tuple[tuple[int, float], int, LegView, list[int]] | None = None
        for lv in legs:
            if not lv.moves or lv.out_of_frame.size == 0:
                continue
            h = plan.leg_index(lv)
            failing = [k for k in range(len(visitors)) if bool(lv.out_of_frame[k, h])]
            if not failing:
                continue
            key = (len(failing), -min(float(lv.framed[k, h]) for k in failing))
            if worst is None or key > worst[0]:
                worst = (key, h, lv, failing)
        if worst is None:
            return {}
        _, h, lv, failing = worst
        failing.sort(key=lambda k: (float(lv.framed[k, h]), -visitors[k][1], visitors[k][0]))  # worst off first
        psi = _leg_facing(plan, lv)
        goal = poses[lv.goal]
        rel_ends = np.array([(r.a, r.b) for r in goal.relations], dtype=np.intp).reshape(-1, 2)
        ends = np.concatenate((np.stack([SEGMENT_PARENT, SEGMENT_CHILD], axis=1).astype(np.intp), rel_ends))
        names = list(SEGMENT_NAMES) + list(lv.rel_labels)
        lm_cache: dict[float, np.ndarray] = {}
        q_start = np.asarray(poses[lv.start].pose.quat, dtype=np.float32)
        q_goal = np.asarray(goal.pose.quat, dtype=np.float32)
        shares_on_path = np.asarray((1.0,) + tuple(vp.frame_path), dtype=np.float32)  # the goal, then near it

        def landmarks(stature: float) -> np.ndarray:
            """[P, L, 3]: the goal pose and the path samples near it, for a visitor of this stature."""
            key = round(stature, 4)
            if key not in lm_cache:
                quats = qslerp(q_start[None], q_goal[None], shares_on_path[:, None])
                lm_cache[key] = pose_landmarks(quats, visitor_scale(stature, vp))[0]
            return lm_cache[key]

        def share(cam: CameraModel, k: int, dist: float) -> float:
            """``LegView.framed`` of visitor ``k`` standing ``dist`` from the camera."""
            weight = lv.frame_weight[k, h][: ends.shape[0]] if lv.frame_weight.size else np.ones(ends.shape[0])
            return max(framed_share(lm, weight, ends, cam, psi, dist, slack=vp.frame_slack)
                       for lm in landmarks(visitors[k][1]))

        # What leaves the picture in the goal pose, for the visitor worst off: the heaviest element outside it, and the
        # edge it leaves at.
        k0 = failing[0]
        d0, s0 = visitors[k0]
        weight0 = lv.frame_weight[k0, h][: ends.shape[0]] if lv.frame_weight.size else np.ones(ends.shape[0])
        uv, depth = self.cam.project(landmarks(s0)[0] @ rot_y(psi).T + np.array([0.0, 0.0, -d0], dtype=np.float32))
        sx, sy = vp.frame_slack * self.cam.width, vp.frame_slack * self.cam.height
        inside = ((depth > 0.2) & (uv[:, 0] >= -sx) & (uv[:, 0] < self.cam.width + sx) & (uv[:, 1] >= -sy)
                  & (uv[:, 1] < self.cam.height + sy))
        out_w = np.where(~(inside[ends[:, 0]] & inside[ends[:, 1]]), weight0, 0.0)
        e = int(np.argmax(out_w))
        lm_out = [int(i) for i in ends[e] if not inside[i]]
        v = float(uv[lm_out[0], 1]) if lm_out else 0.5 * self.cam.height
        edge = "top" if v < 0.0 else "bottom" if v >= self.cam.height else "side"
        element, where = (names[e] if float(out_w[e]) > 0.0 else ""), lv.goal

        # The remedy, per visitor withheld: the shortest standing distance (0.1 m steps) from which they are graded.
        def needed(k: int) -> float | None:
            d_k = visitors[k][0]
            for d in np.arange(d_k + 0.1, vp.frame_far_m + 1e-6, 0.1):
                if share(self.cam, k, float(d)) >= vp.frame_gate - 1e-6:
                    return float(d)
            return None

        distances = [needed(k) for k in failing]
        portrait = replace(self.cam, width=self.cam.height, height=self.cam.width, cx=self.cam.cy, cy=self.cam.cx)
        if all(d is not None for d in distances):
            step_back = math.ceil(max(d for d in distances if d is not None) * 10.0 - 1e-6) / 10.0
            remedy = (f"서는 위치를 카메라에서 {format_number(step_back)} m 이상으로 하세요",
                      f"Remedy: a standing zone at least {format_number(step_back)} m from the camera")
        elif self.cam.width > self.cam.height and all(
                share(portrait, k, visitors[k][0]) >= vp.frame_gate - 1e-6 for k in failing):
            remedy = ("카메라를 세로로 설치하세요", "Remedy: mount the camera in portrait")
        else:
            remedy = ("카메라를 더 높이 달거나 기울기를 바꾸세요",
                      f"Remedy: raise the camera or change its tilt (stepping back up to {format_number(vp.frame_far_m)} m "
                      "does not help)")
        who_ko, who_en = _who([visitors[k] for k in failing], visitors)
        facing_ko, facing_en = _facing_words(psi)
        edge_ko = {"top": "위쪽", "bottom": "아래쪽", "side": "옆쪽"}[edge]
        self.warnings.append(_warning("out_of_frame", start=lv.start, goal=lv.goal, facing=facing_ko,
                                      facing_en=facing_en, who=who_ko, who_en=who_en, element=element or "-",
                                      edge=edge_ko, edge_en=edge, pose=where, remedy=remedy[0], remedy_en=remedy[1]))
        return {(lv.start, lv.goal): set(failing)}

    def check_coverage(self, legs: Sequence[LegView], plan: ViewPlan,
                       framed_out: Mapping[tuple[str, str], set[int]] | None = None) -> None:
        """Warn when a leg's coverage at its planned facing stays below the gate for some visitor, and say what to
        change: the visitors' distance or the camera (only some visitors), the facing (an authored facing that
        another heading would cover), or the movement (no heading covers it for anybody). A leg the framing warning
        reported (``framed_out``: its withheld visitors) is not warned again for those visitors - the movement and the
        facing are not what to change for them."""
        if plan.covered:
            return
        need = plan.coverage_need
        reached = need - plan.coverage_slack - 1e-6
        framed_out = framed_out or {}

        def failing(lv: LegView) -> list[int]:
            h = plan.leg_index(lv)
            told = framed_out.get((lv.start, lv.goal), set())
            if lv.coverage_visitors.size == 0:
                return [] if plan.covered_leg(lv) else [0]
            rows = [k for k in range(len(plan.visitors)) if float(lv.coverage_visitors[k, h]) < reached and k not in told]
            return sorted(rows, key=lambda k: float(lv.coverage_visitors[k, h]))  # worst covered first

        def lowest(lv: LegView) -> float:
            """Coverage of the visitor worst covered among those this warning is about."""
            rows = failing(lv)
            if lv.coverage_visitors.size == 0 or not rows:
                return plan.coverage_at(lv)
            return float(lv.coverage_visitors[rows[0], plan.leg_index(lv)])

        short = [lv for lv in legs if lv.moves and not plan.covered_leg(lv) and failing(lv)]
        if not short:
            return
        lv = min(short, key=lowest)
        h = plan.leg_index(lv)
        facing_ko, facing_en = _facing_words(_leg_facing(plan, lv))
        values = dict(start=lv.start, goal=lv.goal, facing=facing_ko, facing_en=facing_en,
                      cov=format_number(round(100.0 * lowest(lv))), need=format_number(round(100.0 * need)),
                      elements=", ".join(lv.least_seen(h)) or "-")
        if float(lv.coverage_nominal[h]) >= reached:  # the movement is seen; some visitors are not
            who_ko, who_en = _who([plan.visitors[k] for k in failing(lv)], plan.visitors)
            self.warnings.append(_warning("low_coverage", start=lv.start, goal=lv.goal, template="low_coverage_visitors",
                                          who=who_ko, who_en=who_en, **{k: v for k, v in values.items()
                                                                        if k not in ("start", "goal")}))
        elif bool(plan.feasible.any()):  # another heading would cover everybody
            best_ko, best_en = _facing_words(float(plan.headings[_best_feasible(plan)]))
            self.warnings.append(_warning(
                "low_coverage", start=lv.start, goal=lv.goal, best=best_ko, best_en=best_en,
                template="low_coverage_facing" if self.ex.facing != "auto" else "low_coverage_other_facing",
                **{k: v for k, v in values.items() if k not in ("start", "goal")}))
        else:
            self.warnings.append(_warning("low_coverage", start=lv.start, goal=lv.goal,
                                          **{k: v for k, v in values.items() if k not in ("start", "goal")}))

    def check_sides(self, legs: Sequence[LegView], plan: ViewPlan) -> None:
        """Report sides planned apart, a facing chosen to tell the sides apart, and sides the camera confuses."""
        if plan.per_side:
            left_ko, left_en = _facing_words(plan.side_facing["left"])
            right_ko, right_en = _facing_words(plan.side_facing["right"])
            self.warnings.append(_warning("per_side_facing", left=left_ko, left_en=left_en, right=right_ko,
                                          right_en=right_en,
                                          template="per_side_facing_sides" if plan.per_side_reason == "sides"
                                          else "per_side_facing"))
        if not plan.side_check:
            return
        if plan.sides_distinguishable:
            if plan.facing_for_sides:
                facing_ko, facing_en = _facing_words(plan.facing)
                self.warnings.append(_warning("facing_for_sides", facing=facing_ko, facing_en=facing_en))
            return
        sided = [lv for lv in legs if lv.moves and lv.side_score is not None and not lv.returning]
        lv = max(sided, key=lambda x: float(x.side_score[plan.leg_index(x)]))  # type: ignore[index]
        h = plan.leg_index(lv)
        facing_ko, facing_en = _facing_words(_leg_facing(plan, lv))
        assert lv.side_score is not None and lv.side_ratio is not None
        # An element is named only when it differs by at least half a tolerance scale (below that it is noise).
        element = lv.side_element[h] if lv.side_element and float(lv.side_ratio[h]) >= 0.5 else ""
        self.warnings.append(_warning(
            "sides_indistinguishable", facing=facing_ko, facing_en=facing_en, element=element,
            score=format_number(round(100.0 * float(lv.side_score[h]))), ratio=_tenths_below(float(lv.side_ratio[h])),
            template="sides_indistinguishable" if element else "sides_indistinguishable_hidden"))


# ---------------------------------------------------------------------------------------------------- entry points
def compile_report(
    exercise: Exercise | Mapping[str, Any], camera: CameraModel | None = None, params: CompileParams | None = None
) -> CompileReport:
    """Compile and return the compiled exercise together with the view plan and structured warnings.

    ``exercise`` is an :class:`~posekiosk.posekit.schema.Exercise` or a decoded document; either is validated first
    (:class:`~posekiosk.posekit.schema.ExerciseValidationError` listing every error). ``camera`` is the camera the exercise
    will be scored with; ``None`` uses :func:`nominal_camera`.
    """
    if isinstance(exercise, Exercise):
        issues = validate_exercise(exercise)
        if any(i.severity == "error" for i in issues):
            raise ExerciseValidationError(issues, exercise.id)
        ex = exercise
    else:
        ex = exercise_from_dict(exercise)
    return _Compiler(ex, camera if camera is not None else nominal_camera(), params or CompileParams()).run()


def compile_exercise(
    exercise: Exercise | Mapping[str, Any], camera: CameraModel | None = None, params: CompileParams | None = None
) -> CompiledExercise:
    """Compile an authored exercise into the ``CompiledExercise`` the runner consumes (docs/ARCHITECTURE.md 9.1)."""
    return compile_report(exercise, camera, params).compiled


__all__ = [
    "GROUP_DEFAULTS", "RELATION_CANDIDATES", "CompileParams", "CompileWarning", "CompileReport", "nominal_camera",
    "centre_of_mass", "support_polygon", "balance_offset", "moved_limbs", "infer_relations", "compile_report",
    "compile_exercise",
]
