"""View planning: which way should the visitor face, and can one camera score every movement from there?

docs/ARCHITECTURE.md section 9.1, steps 5 (view planning) and 6 (distinguishability checks).

A kiosk has one camera. Whether a movement can be scored depends on how the visitor stands relative to it: a side
bend is seen perfectly from the front and hardly at all from the side, a lunge the other way round. For every leg of
the exercise (baseline pose -> goal pose) and every heading of the visibility grid the planner predicts **what the
runtime grader will compute** (``posekiosk.scoring.grade``), with the matcher's own observable-error model
(``posekiosk.scoring.matcher``), evaluated in one vectorised pass over headings and visitors:

* ``E_obs(psi)``, the **observable excursion** of each element: the angle (for a relation: the offset change, in
  stature fractions) the camera can see it travel from baseline to goal, after the component a single view cannot
  resolve has been shrunk by the landmark noise it is measured with (nominal noise: 0.7 % of the visitor's image
  height); ``seen = clip((E_obs - dead) / (E3d - dead))`` is the share of the 3D excursion the grader credits;
* ``quality(psi)``, what the view can measure of a correctly placed element at best (the matcher's
  ``seg_quality`` / ``rel_quality`` for a perfect observation);
* ``vis(psi)``, the compiled self-occlusion of the goal pose, looked up at the nearest grid heading exactly as the
  runtime does; and the confidence a pose network reports for each landmark, modelled as that same visibility (a
  network reports an occluded landmark with low confidence; ``ViewParams.confidence_follows_visibility``).

Per leg, heading and visitor two numbers follow::

    coverage(psi) = sum_act w vis q conf seen / sum_act w vis q      (the grader's coverage; w = importance * salience)
    Omega(psi)    = sum_act w vis seen / sum_act w                    (share of the asked movement the camera checks)

**Coverage** is the runtime definition: visibility is only a weight there and cancels out. Its coverage gate
``G = smoothstep((coverage - 0.35) / (0.70 - 0.35))`` is the share of a correct performance's score that survives:
full from ``gate_hi`` (0.70). Coverage is predicted for the nominal visitor (1.70 m, 2.5 m) and for a robustness
population - visitors 2.0, 2.6 and 3.2 m from the camera, 1.10 (child proportions, :func:`child_scale`), 1.45, 1.70 and
1.95 m tall - with landmark noise scaled to each visitor's image height (derived midpoints, the mean of two estimates,
with ``1/sqrt 2`` of it, as the runtime observation carries it). It agrees with the runner's own coverage of noise-free
correct performances to about 0.02 (``coverage_slack``; pinned against ``match_grid`` + ``grade`` by
``tests/posekit/test_viewplan.py``). **Omega** (fidelity) is that of the nominal visitor.

Choosing the facing (``facing: auto``)
--------------------------------------
For a group of legs (all of them, or one side's) and every grid heading:

* ``G_mean`` = the mean over the visitors of the gate of the leg each visitor is covered worst on (the expected share
  of a correct visitor's score kept), ``G_min`` = the worst visitor's (the requirement);
* the objective ``J = min over legs Omega x screen preference x G_mean`` (:func:`screen_preference`: 1 facing the
  screen, gentle while it is in view, firm behind), taken for a visitor standing up to half a grid step off (the gate
  of the worse neighbour counts half: a heading at the edge of a coverage cliff is not chosen for its peak);
* objectives within ``tie_share`` (5 %, the planner's resolution) are equal: the heading nearest the screen wins, then
  the one turned toward the visitor's left.

The coverage requirement (below) enters the choice through ``G_mean``: the expected loss of every visitor, not a hard
filter on the worst one. A hard filter turns everybody for one visitor - an overhead reach side-on for a child at
2.0 m - and contradicts what an exercise is for (the duel and the pose wall need their poses facing the screen). Where
another heading would cover every visitor, the warning names it and the author decides.

The plan is **one facing for every leg** (no turning for the visitor) - the best ``J``. It turns the visitor between
the sides (**mirror-image facings**: the left side's legs at ``psi``, the right side's at ``-psi``, in
``LegPlan.facing`` / ``facing_range``, and the compiler says so) only when one facing cannot do: when no single
heading covers every visitor on every leg and the best one would cost a correct visitor more than 20 % of the score
on average, or when the camera cannot tell the sides apart from it - and only if the mirror-image facings then cover
every visitor on both sides (and tell them apart). The planned facing is the left side's then.

**The sides (concern C).** On an alternating exercise a visitor doing the other side shows the mirror image of the
goal. For every forward leg whose goal differs from its mirror image the planner predicts the live score the grader
would give that pose - achievement, coverage gate and compliance, from the observable errors between the goal and its
mirror image - at the target heading within one grid step that suits it best (the runner fits the heading). The
camera tells the sides apart where that score stays below ``side_score_max`` (the runner's ``theta_out``, 0.55): the
other side can then never enter the pose, earn hold time or complete a move. A facing that tells the sides apart is
preferred when it costs at most ``1 - acceptable_share`` of the objective and does not turn the visitor's back to the
screen; when no plan tells them apart, ``ViewPlan.sides_distinguishable`` is False (the runner gives no per-side
results) and the compiler warns. ``LegView.side_ratio`` / ``side_element`` name the element that differs most (in
tolerance scales, the measure of step 6) for the warning.

The **acceptable range** around a planned facing is where ``J`` stays at least ``acceptable_share`` (0.8) of its
value at the facing (linearly interpolated between grid headings), at least 10 degrees each way, but never past
half-way to the first grid heading where the visitors' mean gate or the worst visitor's gate falls below 0.8 of its
value at the facing: between grid headings the runtime grades with the nearest heading's visibility table, so up to
half-way it grades with a heading where every visitor keeps the gate. A fixed facing (``front``, ``left`` = turned 90
degrees toward the visitor's own left, ``right``, ``back``) is kept as authored, with a range of 15 to 60 degrees each
way, cut the same way; ``any`` faces the kiosk and accepts every heading.

**Coverage requirement.** ``ViewPlan.covered``: every moving leg reaches ``gate_hi`` (within ``coverage_slack``) for
every visitor at its planned facing; otherwise the compiler tells the author who is not covered and what to change.

**Distinguishability (step 6).** At a leg's planned facing, the leg is distinguishable when at least one active
element that is predicted visible has an observable excursion of at least :attr:`ViewParams.distinguish_ratio` (3)
tolerance scales: ``E_obs >= 3 tau`` for a segment, an observed offset change of at least 3 tolerances for a relation.
Otherwise the compiler warns that the leg "cannot be told apart from the starting pose with one camera".
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, MutableMapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..core.camera import CameraModel
from ..core.rot import qslerp, rot_y
from ..core.skeleton_def import (
    JOINT_INDEX,
    LANDMARK_INDEX,
    LANDMARK_JOINT,
    NUM_BASE_LANDMARKS,
    NUM_JOINTS,
    SEGMENT_CHILD,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from ..core.types import BodyScale, CompiledPose, Pose
from ..kinematics.fk import pose_landmarks
from ..scoring.grade import GradeParams
from ..scoring.matcher import MatchParams

_log = logging.getLogger(__name__)

#: Heading (rad) of each fixed facing: positive = turned toward the visitor's own left (docs/ARCHITECTURE.md section 4).
FACING_ANGLES: dict[str, float] = {"front": 0.0, "left": math.pi / 2, "right": -math.pi / 2, "back": math.pi}
_TWO_PI = 2.0 * math.pi
_TINY = 1e-9


@dataclass(slots=True)
class ViewParams:
    """Constants of view planning. Lengths in metres, angles in degrees where the name says so."""

    stature_m: float = 1.70  #: the nominal visitor (fidelity Omega, distinguishability)
    distance_m: float = 2.5  #: nominal distance of the visitor's floor point from the camera
    noise_frac: float = 0.007  #: nominal landmark noise as a fraction of the visitor's image height (about 6 px)
    min_noise_px: float = 1.0
    acceptable_share: float = 0.8  #: the acceptable range keeps Omega x preference >= this share of the facing's
    screen_side: float = 0.08  #: preference lost when side-on to the screen (gentle while the screen is in view)
    screen_back: float = 0.50  #: further preference lost with the back to the screen (it is out of view there)
    distinguish_ratio: float = 3.0  #: observable excursion (in tolerance scales) a leg needs at its planned facing
    #: ... or this share of the movement's own excursion beyond the dead-band, when that is less (a movement hardly
    #: larger than three tolerance scales cannot show more: the camera is not what limits it)
    distinguish_share: float = 0.8
    visible: float = 0.5  #: predicted visibility below which an element does not count as seen
    auto_half_min_deg: float = 10.0  #: narrowest half-width of an automatic acceptable range (where feasible)
    fixed_half_min_deg: float = 15.0  #: half-width limits of the range around an authored facing
    fixed_half_max_deg: float = 60.0
    #: Visitors of the robustness check: every distance (m) with every stature (m). The coverage a leg needs must hold
    #: for all of them (and for the nominal visitor).
    robust_distances_m: tuple[float, ...] = (2.0, 2.6, 3.2)
    robust_statures_m: tuple[float, ...] = (1.10, 1.45, 1.70, 1.95)
    child_below_m: float = 1.30  #: statures below this get child proportions (:func:`child_scale`)
    #: The confidence a pose network reports for a landmark follows its predicted visibility (an occluded landmark is
    #: reported with low confidence). False: every landmark is reported with full confidence (synthetic tests).
    confidence_follows_visibility: bool = True
    #: Facings whose objectives differ by less than this share are equivalent (the planner's resolution): the one
    #: nearest the screen wins, then the one turned toward the visitor's left.
    tie_share: float = 0.05
    #: Coverage counts as reached within this of ``coverage_need``: the accuracy of the prediction, checked against the
    #: runner's own coverage for correct performances of every library exercise (``tests/posekit/test_viewplan.py``).
    coverage_slack: float = 0.02
    #: The sides are told apart where a visitor doing the other side would get a live score below this: the runner's
    #: ``theta_out`` (0.55), so that - with the prediction's error of about 0.1 - the other side stays below
    #: ``theta_in`` (0.70) and can never enter the pose, earn hold time or complete a move.
    side_score_max: float = 0.55
    side_ratio: float = 3.0  #: element difference (tolerance scales) reported as "clearly different" in the warnings
    #: The grader's parameters, with the planner's own **evidence scale** for the coverage gate: the planner judges how
    #: much of the movement the camera checks (absolute coverage) and values it on the smoothstep from 0.35 to 0.70 -
    #: full value from 0.70. (The runner's gate is a withhold / show switch judged against the plan's own expectation,
    #: ``GradeParams.gate_lo == gate_hi``; planning for full evidence is the conservative side of it.)
    grade: GradeParams = field(default_factory=lambda: GradeParams(gate_lo=0.35, gate_hi=0.70))
    match: MatchParams = field(default_factory=MatchParams)
    #: The framing check (``LegView.framed``): below this share of what a correct performance measures inside the
    #: picture (start or goal pose, the image itself - what a pose network reports) the runtime withholds the grade of
    #: the leg for that visitor - the runtime coverage gate (``GradeParams.gate_lo`` of the grader, 0.525). Above it the
    #: parts outside the picture are not required and the rest is graded (less of the movement is checked: the
    #: coverage says how much).
    frame_gate: float = field(default_factory=lambda: GradeParams().gate_lo)
    #: ... where the leg is completed: the goal, or the best of these path samples (share of the way from the start:
    #: the runner's pose entry happens at 70-90 % of the range, at 90 % at the latest - an earlier sample would excuse
    #: the overhead reach, whose arms are not in the pose at 75-85 %). Checked against the runtime on the library, four
    #: cameras, 504 on-axis visitors: every visitor it says is withheld fails, every other one passes unless their
    #: coverage (not the picture) is short.
    frame_path: tuple[float, ...] = (0.9,)
    #: ... with a part up to this share of the image width / height beyond the border still counted as in the picture
    #: (0: the image itself, what a pose network reports)
    frame_slack: float = 0.0
    #: Farthest standing distance (m) a framing remedy may ask for: the far end of the population plus a little.
    #: Beyond it the camera has to change (portrait, or raised / re-tilted).
    frame_far_m: float = 3.5

    @property
    def coverage_need(self) -> float:
        """Coverage at which the planner's evidence scale is full (``grade.gate_hi``, 0.70)."""
        return float(self.grade.gate_hi)

    def visitors(self) -> tuple[tuple[float, float], ...]:
        """``(distance, stature)`` of every visitor the coverage is predicted for; the nominal visitor first."""
        grid = tuple((float(d), float(s)) for d in self.robust_distances_m for s in self.robust_statures_m)
        return ((float(self.distance_m), float(self.stature_m)),) + grid


def wrap_angle(angle: float) -> float:
    """Wrap radians into (-pi, pi]."""
    w = math.atan2(math.sin(angle), math.cos(angle))
    return math.pi if w <= -math.pi + 1e-12 else w


def nominal_noise_px(camera: CameraModel, params: ViewParams | None = None, stature_m: float | None = None,
                     distance_m: float | None = None) -> float:
    """Landmark noise (pixels) assumed for a visitor (default: the nominal one): a share of their image height."""
    p = params or ViewParams()
    s = p.stature_m if stature_m is None else float(stature_m)
    d = p.distance_m if distance_m is None else float(distance_m)
    return max(p.min_noise_px, p.noise_frac * camera.f * s / max(d, 0.1))


def screen_preference(headings: np.ndarray, params: ViewParams | None = None) -> np.ndarray:
    """Gentle preference for headings from which the visitor can still see the screen: ``float32[H]`` in (0, 1].

    ``1 - side (1 - cos psi) - back max(0, -cos psi)``: 1 facing the kiosk, ``1 - side`` side-on, ``1 - 2 side - back``
    with the back to it.
    """
    p = params or ViewParams()
    c = np.cos(np.asarray(headings, dtype=np.float64))
    pref = 1.0 - p.screen_side * (1.0 - c) - p.screen_back * np.maximum(0.0, -c)
    return np.clip(pref, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------------------------------------- visitors
#: Proportions of a young child (about 5-6 years, 1.1 m) relative to the default adult table, applied to the bone
#: lengths before the body is rescaled to its stature: legs (hip to ankle) x0.89, head and neck above C7 together
#: with the face landmarks x1.35, arms x0.96. That gives a hip height of 0.47 of stature (adults 0.53; a sitting-height
#: ratio of about 0.56 against 0.52) and a C7-to-crown height of 0.23 (adults 0.175; the head is about a sixth of a
#: young child's stature against an eighth of an adult's). Approximate textbook growth proportions: a robustness
#: probe, not anthropometry.
CHILD_PROPORTIONS: dict[str, float] = {"legs": 0.89, "head": 1.35, "arms": 0.96}
_CHILD_JOINTS: dict[str, tuple[str, ...]] = {
    "legs": ("l_knee", "l_ankle", "r_knee", "r_ankle"),
    "head": ("head", "head_top"),
    "arms": ("l_elbow", "l_wrist", "l_hand_tip", "r_elbow", "r_wrist", "r_hand_tip"),
}


@lru_cache(maxsize=16)
def _child_factors() -> tuple[np.ndarray, np.ndarray, float]:
    js = np.ones(NUM_JOINTS, dtype=np.float32)
    ls = np.ones(NUM_BASE_LANDMARKS, dtype=np.float32)
    for part, joints in _CHILD_JOINTS.items():
        for j in joints:
            js[JOINT_INDEX[j]] *= CHILD_PROPORTIONS[part]
    for k in range(NUM_BASE_LANDMARKS):  # landmarks hosted by the head (face) and the wrists (hands) follow
        host = int(LANDMARK_JOINT[k])
        if host == JOINT_INDEX["head"]:
            ls[k] *= CHILD_PROPORTIONS["head"]
        elif host in (JOINT_INDEX["l_wrist"], JOINT_INDEX["r_wrist"]):
            ls[k] *= CHILD_PROPORTIONS["arms"]
    lm, _ = pose_landmarks(Pose.rest().quat, BodyScale(1.0, js, ls))
    return js, ls, float(lm[LANDMARK_INDEX["head_top"], 1])


def child_scale(stature_m: float) -> BodyScale:
    """Body scale of a young child of ``stature_m`` (:data:`CHILD_PROPORTIONS`); its rest pose is that tall."""
    js, ls, height = _child_factors()
    k = float(stature_m) / height
    return BodyScale(float(stature_m), (js * k).astype(np.float32), (ls * k).astype(np.float32))


def visitor_scale(stature_m: float, params: ViewParams | None = None) -> BodyScale:
    """Default adult proportions, or child proportions below ``ViewParams.child_below_m``."""
    p = params or ViewParams()
    return child_scale(stature_m) if stature_m < p.child_below_m else BodyScale.default(stature_m)


# ------------------------------------------------------------------------------------------- the matcher's error model
def _compare(v_hat: np.ndarray, m: np.ndarray, v: np.ndarray, sig_pair: np.ndarray, scale2: np.ndarray,
             mp: MatchParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``posekiosk.scoring.matcher``'s observable angular error of image vectors ``v`` against ``v_hat`` (no depth cue).

    Returns ``(err_eff, k_phi, k_theta)``. Kept formula for formula identical to the matcher (pinned by
    ``tests/posekit/test_viewplan.py``): the planner must predict what the grader will compute.
    """
    n_hat = np.linalg.norm(v_hat, axis=-1)
    n_obs = np.linalg.norm(v, axis=-1)
    cross = v_hat[..., 0] * v[..., 1] - v_hat[..., 1] * v[..., 0]
    dot = v_hat[..., 0] * v[..., 0] + v_hat[..., 1] * v[..., 1]
    dphi = np.abs(np.arctan2(cross, dot))
    rho_hat = np.clip(n_hat / m, 0.0, 1.0)
    rho = np.clip(n_obs / m, 0.0, 1.0)
    th_hat = np.arccos(rho_hat)
    th = np.arccos(rho)
    sin_hat = np.sqrt(np.maximum(1.0 - rho_hat * rho_hat, 0.0))
    sin_obs = np.sqrt(np.maximum(1.0 - rho * rho, 0.0))
    err = np.arccos(np.clip(rho_hat * rho * np.cos(dphi) + sin_hat * sin_obs, -1.0, 1.0))
    b_th = np.abs(th - th_hat)
    sig_phi = np.minimum(sig_pair / np.maximum(n_obs, mp.min_px), math.pi)
    coupling = np.sqrt(rho_hat * rho)
    b_phi = coupling * dphi
    sig_phi_eff = coupling * sig_phi
    sig_rho = np.sqrt((sig_pair / m) ** 2 + (rho * mp.len_rel_sigma) ** 2)
    sig_th = sig_rho / np.maximum(np.sin(0.5 * (th + th_hat)), mp.sin_floor)
    k_phi = scale2 / (scale2 + sig_phi_eff**2)
    k_th = scale2 / (scale2 + sig_th**2)
    num = k_phi * b_phi**2 + k_th * b_th**2
    den = b_phi**2 + b_th**2
    shrink = np.sqrt(np.where(den > 1e-12, num / np.maximum(den, 1e-12), 1.0))
    return err * shrink, k_phi, k_th


def _wrong_side_score(parts: Sequence[tuple[np.ndarray, ...]], gp: GradeParams) -> np.ndarray:
    """Live score ``[H]`` the grader would give a visitor whose pose is the mirrored goal: ``gate(coverage) x
    achievement x compliance``, as ``posekiosk.scoring.grade`` computes them. ``parts`` holds, for the segments and the
    relations of the leg, ``(active [E], best weight [H, E], confidence [H, E], seen [H, E], residual beyond the
    dead-band or radius [H, E], observable excursion [H, E], tolerance scale [E])``."""
    active = np.concatenate([q[0] for q in parts])
    best = np.concatenate([q[1] for q in parts], axis=-1)
    conf = np.concatenate([q[2] for q in parts], axis=-1)
    seen = np.concatenate([q[3] for q in parts], axis=-1)
    resid = np.concatenate([q[4] for q in parts], axis=-1)
    exc = np.concatenate([q[5] for q in parts], axis=-1)
    tol = np.concatenate([np.broadcast_to(q[6], q[4].shape[-1:]) for q in parts])
    omega = best * conf * np.where(active, seen, 1.0)
    z = resid / tol
    close = (1.0 - gp.beta) * np.clip(1.0 - resid / exc, 0.0, 1.0) + gp.beta * np.exp(-0.5 * z * z)
    close0 = gp.beta * np.exp(-0.5 * (exc / tol) ** 2)  # the baseline pose itself
    w_act = np.where(active, omega, 0.0)
    total = w_act.sum(axis=-1)
    safe = np.maximum(total, _TINY)
    a_raw = ((w_act * close**gp.power).sum(axis=-1) / safe) ** (1.0 / gp.power)
    a_zero = ((w_act * close0**gp.power).sum(axis=-1) / safe) ** (1.0 / gp.power)
    achievement = np.clip((a_raw - a_zero) / np.maximum(1.0 - a_zero, _TINY), 0.0, 1.0)
    coverage = total / np.maximum(np.where(active, best, 0.0).sum(axis=-1), _TINY)
    w_con = np.where(active, 0.0, omega)  # constraints can only subtract
    con_total = w_con.sum(axis=-1)
    d2 = (w_con * z * z).sum(axis=-1) / np.maximum(con_total, _TINY)
    compliance = np.where(con_total > _TINY, gp.compliance_min + (1.0 - gp.compliance_min) * np.exp(-0.5 * d2), 1.0)
    return np.where(total > _TINY, gate(coverage, gp) * achievement * compliance, 0.0)


# ------------------------------------------------------------------------------------------------------------ legs
@dataclass(slots=True)
class LegView:
    """Observability of one leg (baseline pose -> goal pose) at every candidate heading.

    Arrays over headings have shape ``[H, ...]``; segment arrays ``[..., NUM_SEGMENTS]``, relation arrays
    ``[..., R]`` with ``R = len(goal.relations)``. Angles in radians, relation lengths in stature fractions. The
    per-element arrays are those of the nominal visitor; ``coverage`` is the robust minimum over every visitor.
    """

    start: str
    goal: str
    headings: np.ndarray  #: float32[H]
    active: np.ndarray  #: bool[S] segments the leg asks to move
    salience: np.ndarray  #: float32[S]
    importance: np.ndarray  #: float32[S]
    dead: np.ndarray  #: float32[S]
    tau: np.ndarray  #: float32[S]
    excursion: np.ndarray  #: float32[S] view-independent 3D excursion
    observable: np.ndarray  #: float32[H, S] observable excursion E_obs
    seen: np.ndarray  #: float32[H, S] share of the excursion the grader credits
    vis: np.ndarray  #: float32[H, S] predicted visibility of the goal pose
    rel_labels: tuple[str, ...]
    rel_active: np.ndarray  #: bool[R]
    rel_salience: np.ndarray  #: float32[R]
    rel_importance: np.ndarray  #: float32[R]
    rel_radius: np.ndarray  #: float32[R]
    rel_falloff: np.ndarray  #: float32[R]
    rel_excursion: np.ndarray  #: float32[R]
    rel_observable: np.ndarray  #: float32[H, R] observable offset change beyond the radius
    rel_seen: np.ndarray  #: float32[H, R]
    rel_vis: np.ndarray  #: float32[H, R]
    omega: np.ndarray  #: float32[H] Omega_leg (fidelity, nominal visitor)
    #: float32[H] robust coverage: the grader's coverage of a correct performance, minimum over every visitor of
    #: ``ViewParams.visitors()`` (1 for a leg that moves nothing).
    coverage: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    coverage_nominal: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))  #: float32[H]
    #: int[H] index into ``ViewParams.visitors()`` of the visitor with the lowest coverage at each heading.
    worst_visitor: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    #: float32[V, H] coverage of every visitor (``ViewParams.visitors()`` order)
    coverage_visitors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    sides: tuple[str, ...] = ()  #: the cycle sides this leg belongs to (``left`` / ``right`` / ``none``)
    #: float32[H] how far the goal differs from its mirror image (tolerance scales, best active visible element);
    #: ``None`` when the leg has no side to tell apart (no mirrored goal, or a symmetric one).
    side_ratio: np.ndarray | None = None
    side_element: tuple[str, ...] = ()  #: [H] the element ``side_ratio`` comes from ("" when none qualifies)
    #: float32[H] live score the grader would give a visitor doing the other side (showing the mirrored goal) at each
    #: heading, nominal visitor; ``None`` with ``side_ratio``.
    side_score: np.ndarray | None = None
    returning: bool = False  #: every cycle step on this (start, goal) pair returns toward the start
    #: float32[V, H]: share of what a correct performance measures of the leg (its coverage weights) that is inside the
    #: picture in the goal pose - the framing check (the goal decides whether the leg can be completed)
    framed: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    #: float32[V, H]: the same in the start pose (diagnostics: a leg is armed by continuity and graded on the way)
    framed_start: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    #: bool[V, H]: ``framed`` below ``ViewParams.frame_gate``: the runtime withholds this leg's grade for that visitor
    #: at that heading (too much of the movement is outside the picture) - the ``out_of_frame`` warning
    out_of_frame: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    #: float32[V, H, S + R]: the coverage weight of each active segment and relation (0 elsewhere), per visitor and
    #: heading - for the compiler's framing remedies at other distances
    frame_weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.float32))
    #: float32[V, H]: ``coverage_visitors`` with the image unbounded - what the view allows; the acceptable facing
    #: range is judged on it (a part leaving the picture asks for a step, not a turn)
    coverage_view_visitors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))

    @property
    def moves(self) -> bool:
        """The leg asks at least one element to move."""
        return bool(self.active.any() or self.rel_active.any())

    def distinguishability(self, h: int, params: ViewParams | None = None) -> tuple[float, str]:
        """Largest observable excursion, in tolerance scales, of an active element predicted visible at heading
        index ``h``, and that element's name; ``(0.0, "")`` when no element qualifies."""
        p = params or ViewParams()
        seg_ok = self.active & (self.vis[h] >= p.visible)
        seg_ratio = np.where(seg_ok, self.observable[h] / np.maximum(self.tau, 1e-4), 0.0)
        rel_ok = self.rel_active & (self.rel_vis[h] >= p.visible)
        rel_ratio = np.where(rel_ok, (self.rel_observable[h] + self.rel_radius) / np.maximum(self.rel_falloff, 1e-4), 0.0)
        best, name = 0.0, ""
        if seg_ratio.size and float(seg_ratio.max()) > best:
            s = int(np.argmax(seg_ratio))
            best, name = float(seg_ratio[s]), SEGMENT_NAMES[s]
        if rel_ratio.size and float(rel_ratio.max()) > best:
            r = int(np.argmax(rel_ratio))
            best, name = float(rel_ratio[r]), self.rel_labels[r]
        return best, name

    def distinguishable(self, h: int, params: ViewParams | None = None) -> tuple[float, str, float]:
        """``(ratio, element, need)``: the active element predicted visible at heading index ``h`` that comes closest
        to what it needs, its observable excursion in tolerance scales (``ratio``) and what it needs (``need``,
        tolerance scales): :attr:`ViewParams.distinguish_ratio` (3), or - for a movement that is itself hardly
        larger than that - :attr:`ViewParams.distinguish_share` of its own excursion beyond the dead-band. The leg
        is distinguishable when ``ratio >= need``: a 35 degree neck tilt (31 degrees beyond the dead-band, 3.1
        tolerance scales) seen from the front at 2.9 scales shows the camera nearly all of it; the camera is not
        what limits it. ``(0.0, "", distinguish_ratio)`` when no element qualifies."""
        p = params or ViewParams()
        seg_ok = self.active & (self.vis[h] >= p.visible)
        tau = np.maximum(self.tau, 1e-4)
        seg_ratio = np.where(seg_ok, self.observable[h] / tau, 0.0)
        seg_need = np.minimum(p.distinguish_ratio, p.distinguish_share * np.maximum(self.excursion - self.dead, 0.0) / tau)
        rel_ok = self.rel_active & (self.rel_vis[h] >= p.visible)
        fall = np.maximum(self.rel_falloff, 1e-4)
        rel_ratio = np.where(rel_ok, (self.rel_observable[h] + self.rel_radius) / fall, 0.0)
        rel_need = np.minimum(p.distinguish_ratio, p.distinguish_share * np.maximum(self.rel_excursion, 0.0) / fall)
        best, name, need, score = 0.0, "", float(p.distinguish_ratio), -math.inf
        for ratios, needs, names in ((seg_ratio, seg_need, SEGMENT_NAMES), (rel_ratio, rel_need, self.rel_labels)):
            if ratios.size == 0:
                continue
            margin = np.where(ratios > 0.0, ratios / np.maximum(needs, 1e-6), -math.inf)
            k = int(np.argmax(margin))
            if float(margin[k]) > score:
                score, best, name, need = float(margin[k]), float(ratios[k]), names[k], float(needs[k])
        return best, name, need

    def hidden(self, h: int, min_salience: float, visible: float) -> list[str]:
        """Active elements with salience >= ``min_salience`` predicted less visible than ``visible`` at index ``h``."""
        out = [SEGMENT_NAMES[s] for s in np.flatnonzero(self.active & (self.salience >= min_salience) & (self.vis[h] < visible))]
        out += [self.rel_labels[r] for r in np.flatnonzero(
            self.rel_active & (self.rel_salience >= min_salience) & (self.rel_vis[h] < visible))]
        return out

    def least_seen(self, h: int, count: int = 2) -> list[str]:
        """Active elements of the largest weight whose movement the camera sees least at heading index ``h``
        (lowest ``vis x seen``): what to name when the coverage is too low."""
        w = np.where(self.active, self.importance * self.salience, 0.0)
        rw = np.where(self.rel_active, self.rel_importance * self.rel_salience, 0.0)
        lost = np.concatenate((w * (1.0 - self.vis[h] * self.seen[h]), rw * (1.0 - self.rel_vis[h] * self.rel_seen[h])))
        names = list(SEGMENT_NAMES) + list(self.rel_labels)
        order = [int(i) for i in np.argsort(-lost, kind="stable") if lost[int(i)] > 1e-3]
        return [names[i] for i in order[:count]]


def _in_picture(uv: np.ndarray, depth: np.ndarray, camera: CameraModel, min_depth: float,
                slack: float = 0.0) -> np.ndarray:
    """Projected landmarks inside the image (what a pose network reports), extended by ``slack`` (share of the width /
    height) beyond each border; bool of ``uv.shape[:-1]``."""
    u, v = uv[..., 0], uv[..., 1]
    sx, sy = slack * camera.width, slack * camera.height
    return (depth > min_depth) & (u >= -sx) & (u < camera.width + sx) & (v >= -sy) & (v < camera.height + sy)


def framed_share(pose_b: np.ndarray, weight: np.ndarray, ends: np.ndarray, camera: CameraModel, heading: float,
                 distance_m: float, min_depth: float = 0.2, slack: float = 0.0) -> float:
    """Share of the weight ``[E]`` of elements with landmark ends ``ends`` ``[E, 2]`` inside the picture (``slack``:
    :attr:`ViewParams.frame_slack`), for a pose (grounded landmarks ``[L, 3]``) of a visitor ``distance_m`` from the
    camera on its axis at ``heading`` (``LegView.framed`` for one visitor, with the goal pose)."""
    total = float(np.sum(weight))
    if total <= _TINY:
        return 1.0
    rot = rot_y(float(heading))
    root = np.array([0.0, 0.0, -float(distance_m)], dtype=np.float32)
    uv, depth = camera.project(np.asarray(pose_b, dtype=np.float32) @ rot.T + root)
    inside = _in_picture(uv, depth, camera, min_depth, slack)
    return float(np.sum(weight * (inside[ends[:, 0]] & inside[ends[:, 1]]))) / total


def _grid_visibility(pose: CompiledPose, headings: np.ndarray, vis_headings: np.ndarray | None) -> np.ndarray:
    """Predicted landmark visibility of a compiled pose at ``headings`` (nearest grid heading), ``[H, L]``."""
    if pose.visibility is None:
        return np.ones((headings.shape[0], pose.landmarks_b.shape[0]), dtype=np.float32)
    vis = np.asarray(pose.visibility, dtype=np.float32)
    grid = headings if vis_headings is None else np.asarray(vis_headings, dtype=np.float32)
    if vis.shape[0] != grid.shape[0]:
        raise ValueError(f"visibility table has {vis.shape[0]} headings, grid has {grid.shape[0]}")
    d = np.arctan2(np.sin(headings[:, None] - grid[None, :]), np.cos(headings[:, None] - grid[None, :]))
    return vis[np.argmin(np.abs(d), axis=1)]


def prepare_visitors(poses: Iterable[CompiledPose], params: ViewParams | None,
                     cache: MutableMapping[object, np.ndarray]) -> None:
    """Fill ``cache`` (shared by the :func:`leg_view` calls of one exercise) with the child-proportion landmarks of
    every pose, one forward-kinematics pass per child stature instead of one per pose and leg."""
    p = params or ViewParams()
    poses = list(poses)
    if not poses:
        return
    quats = np.stack([np.asarray(q.pose.quat, dtype=np.float32) for q in poses])
    for stature in sorted({s for _, s in p.visitors() if s < p.child_below_m}):
        lms, _ = pose_landmarks(quats, child_scale(stature))
        for q, lm in zip(poses, lms, strict=True):
            cache[("child", q.key, round(stature, 4))] = lm


def _visitor_landmarks(pose: CompiledPose, visitors: Sequence[tuple[float, float]], p: ViewParams,
                       cache: MutableMapping[object, np.ndarray] | None) -> np.ndarray:
    """Grounded landmarks ``float32[V, L, 3]`` (metres) of a compiled pose for every visitor."""
    unit = np.asarray(pose.landmarks_b, dtype=np.float32)
    out = np.empty((len(visitors),) + unit.shape, dtype=np.float32)
    for k, (_, stature) in enumerate(visitors):
        if stature < p.child_below_m:
            key = ("child", pose.key, round(stature, 4))
            lm = cache.get(key) if cache is not None else None
            if lm is None:
                lm = pose_landmarks(np.asarray(pose.pose.quat, dtype=np.float32), child_scale(stature))[0]
                if cache is not None:
                    cache[key] = lm
            out[k] = lm
        else:
            out[k] = unit * np.float32(stature)
    return out


def _path_landmarks(baseline: CompiledPose, goal: CompiledPose, shares: Sequence[float],
                    visitors: Sequence[tuple[float, float]], p: ViewParams) -> np.ndarray:
    """Grounded landmarks ``float32[P, V, L, 3]`` of path samples between two compiled poses (per-joint slerp, the
    runner's path) for every visitor."""
    quats = qslerp(np.asarray(baseline.pose.quat, dtype=np.float32)[None], np.asarray(goal.pose.quat, dtype=np.float32)[None],
                   np.asarray(shares, dtype=np.float32)[:, None])
    unit, _ = pose_landmarks(quats)  # [P, L, 3] unit stature, default proportions
    out = np.empty((len(shares), len(visitors)) + unit.shape[1:], dtype=np.float32)
    for k, (_, stature) in enumerate(visitors):
        if stature < p.child_below_m:
            out[:, k] = pose_landmarks(quats, child_scale(stature))[0]
        else:
            out[:, k] = unit * np.float32(stature)
    return out


def leg_view(
    baseline: CompiledPose,
    goal: CompiledPose,
    camera: CameraModel,
    headings: np.ndarray,
    params: ViewParams | None = None,
    vis_headings: np.ndarray | None = None,
    *,
    wrong: CompiledPose | None = None,
    sides: Sequence[str] = (),
    returning: bool = False,
    cache: MutableMapping[object, np.ndarray] | None = None,
) -> LegView:
    """How well one camera observes the leg ``baseline -> goal`` from every heading (see the module docstring).

    ``goal`` supplies the scoring parameters (importance, dead-band, tolerance scale, relations) and the visibility
    table, whose heading grid is ``vis_headings`` (default: ``headings``). ``wrong`` is the pose a visitor doing the
    other side would show (the mirrored goal), for the side check. ``cache`` is shared between the legs of one
    exercise (child-proportion landmarks).
    """
    p = params or ViewParams()
    mp, gp = p.match, p.grade
    headings = np.atleast_1d(np.asarray(headings, dtype=np.float32))
    h_count = headings.shape[0]
    visitors = p.visitors()
    v_count = len(visitors)
    dist = np.array([d for d, _ in visitors], dtype=np.float32)
    stat = np.array([s for _, s in visitors], dtype=np.float32)
    poses = [baseline, goal] + ([wrong] if wrong is not None else [])
    lm = np.stack([_visitor_landmarks(q, visitors, p, cache) for q in poses])  # [K, V, L, 3]

    # ---- project every pose for every visitor and heading ---------------------------------------------------------
    rot = rot_y(headings)  # [H, 3, 3]
    roots = np.zeros((v_count, 3), dtype=np.float32)
    roots[:, 2] = -dist
    world = np.einsum("hij,kvlj->kvhli", rot, lm) + roots[None, :, None, None, :]  # [K, V, H, L, 3]
    uv, depth = camera.project(world)
    # A path sample near the goal, for the framing check: the pose is entered at 70-90 % of the path, so a leg whose
    # last few percent leave the picture (a foot set down at the bottom edge) is still completed there.
    lm_path = _path_landmarks(baseline, goal, p.frame_path, visitors, p)  # [P, V, L, 3]
    uv_p, depth_p = camera.project(np.einsum("hij,kvlj->kvhli", rot, lm_path) + roots[None, :, None, None, :])
    in_path = _in_picture(uv_p, depth_p, camera, mp.min_depth, p.frame_slack)  # [P, V, H, L]
    # Landmark noise as the runtime observation carries it: the same for every base landmark, and for a derived
    # midpoint that of the mean of two estimates (``posekiosk.kinematics.fk.fill_derived_observation``).
    sigma_v = np.maximum(p.min_noise_px, p.noise_frac * camera.f * stat / np.maximum(dist, 0.1)).astype(np.float32)
    sigma = np.repeat(sigma_v[:, None], lm.shape[2], axis=1)  # [V, L]
    sigma[:, NUM_BASE_LANDMARKS:] *= np.float32(math.sqrt(0.5))
    pi, ci = SEGMENT_PARENT, SEGMENT_CHILD
    sig_pair = np.sqrt(sigma[:, pi] ** 2 + sigma[:, ci] ** 2)[:, None, :]  # [V, 1, S]

    # ---- segments ---------------------------------------------------------------------------------------------------
    dead = np.asarray(goal.dead, dtype=np.float32)
    importance = np.asarray(goal.importance, dtype=np.float32)
    vec = uv[:, :, :, ci, :] - uv[:, :, :, pi, :]  # [K, V, H, S, 2]
    seg3 = lm[:, :, ci, :] - lm[:, :, pi, :]  # [K, V, S, 3]
    cos3 = np.sum(seg3[0] * seg3[1], axis=-1) / np.maximum(
        np.linalg.norm(seg3[0], axis=-1) * np.linalg.norm(seg3[1], axis=-1), 1e-9)
    excursion_v = np.arccos(np.clip(cos3, -1.0, 1.0)).astype(np.float32)  # [V, S] 3D excursion per visitor
    tau = np.maximum(np.asarray(goal.tau, dtype=np.float32), 1e-4)
    seg_len = np.linalg.norm(seg3[1], axis=-1)  # [V, S] goal segment lengths
    z_seg = 0.5 * (depth[1][..., pi] + depth[1][..., ci])  # [V, H, S]
    m = np.maximum(camera.f * seg_len[:, None, :] / np.maximum(z_seg, mp.min_depth), _TINY)
    scale2 = tau * tau
    observable_v, _, _ = _compare(vec[1], m, vec[0], sig_pair, scale2, mp)  # [V, H, S]
    _, k_phi, k_th = _compare(vec[1], m, vec[1], sig_pair, scale2, mp)  # a perfect observation of the goal
    projectable = depth[1] > mp.min_depth  # [V, H, L]
    # Inside the picture: a pose network does not report a landmark outside it, so a moving part that leaves the image
    # of some visitor is not measured for that visitor. At run time such a part is not required (the view cannot show
    # it) but it stays unmeasured in the coverage: the gate decides whether the rest is a measurement. The coverage of
    # the goal uses the image itself; the framing check (``framed``) asks the same of the start pose as well.
    in_image = _in_picture(uv[1], depth[1], camera, mp.min_depth)  # [V, H, L] goal
    in_goal = _in_picture(uv[1], depth[1], camera, mp.min_depth, p.frame_slack)  # ... for the framing check
    in_start = _in_picture(uv[0], depth[0], camera, mp.min_depth, p.frame_slack)  # [V, H, L] start
    seg_frame = (in_image[..., pi] & in_image[..., ci]).astype(np.float32)  # [V, H, S]
    seg_frame1 = (in_goal[..., pi] & in_goal[..., ci]).astype(np.float32)
    seg_frame0 = (in_start[..., pi] & in_start[..., ci]).astype(np.float32)
    seg_ok = projectable[..., pi] & projectable[..., ci]
    quality = np.sqrt(np.maximum(k_phi, k_th)) * seg_ok  # [V, H, S]
    exc3 = np.maximum(excursion_v - dead, 1e-3)
    ratio3 = exc3 / tau
    active_v = ratio3 >= gp.active_ratio  # [V, S]
    sal_v = np.where(active_v, ratio3 * ratio3 / (1.0 + ratio3 * ratio3), 0.0)
    seen_v = np.clip(np.maximum(observable_v - dead, 1e-3) / exc3[:, None, :], 0.0, 1.0)  # [V, H, S]

    lm_vis = _grid_visibility(goal, headings, vis_headings)  # [H, L]
    vis = (lm_vis[:, pi] * lm_vis[:, ci]).astype(np.float32)  # [H, S]
    if p.confidence_follows_visibility:
        conf = np.where(lm_vis >= mp.min_conf, lm_vis, 0.0)
    else:
        conf = np.ones_like(lm_vis)
    seg_conf = np.sqrt(conf[:, pi] * conf[:, ci])  # [H, S]
    w_v = importance * sal_v  # [V, S]
    best = w_v[:, None, :] * vis[None] * quality  # [V, H, S]
    # What a correct performance has measured of each active element when it is in the picture (the coverage weights).
    seg_wt = np.where(active_v[:, None, :], best * seg_conf[None] * seen_v, 0.0).astype(np.float32)  # [V, H, S]
    cov_num = np.sum(seg_wt * seg_frame, axis=-1)
    cov_den = np.sum(np.where(active_v[:, None, :], best, 0.0), axis=-1)
    frame_goal = np.sum(seg_wt * seg_frame1, axis=-1)  # measured weight inside the picture, goal pose ...
    frame_start = np.sum(seg_wt * seg_frame0, axis=-1)  # ... and start pose ...
    frame_path = np.sum(seg_wt[None] * (in_path[..., pi] & in_path[..., ci]), axis=-1)  # ... near the goal [P, V, H]
    frame_all = np.sum(seg_wt, axis=-1)

    # ---- relations --------------------------------------------------------------------------------------------------
    relations = list(goal.relations)
    r_count = len(relations)
    if r_count:
        ra = np.array([r.a for r in relations], dtype=np.intp)
        rb = np.array([r.b for r in relations], dtype=np.intp)
        r_radius = np.array([r.radius for r in relations], dtype=np.float32)
        r_fall = np.maximum(np.array([r.falloff for r in relations], dtype=np.float32), 1e-4)
        r_imp = np.array([r.weight for r in relations], dtype=np.float32)
        off = uv[:, :, :, ra, :] - uv[:, :, :, rb, :]  # [K, V, H, R, 2]
        z_ab = 0.5 * (depth[1][..., ra] + depth[1][..., rb])  # [V, H, R]
        m_ref = np.maximum(camera.f * stat[:, None, None] / np.maximum(z_ab, mp.min_depth), _TINY)
        sig_d = np.sqrt(sigma[:, ra] ** 2 + sigma[:, rb] ** 2)[:, None, :] / m_ref
        k_rel = r_fall * r_fall / (r_fall * r_fall + sig_d**2)
        shrink_rel = np.sqrt(k_rel)
        r_ok = projectable[..., ra] & projectable[..., rb]
        r_quality = shrink_rel * r_ok  # [V, H, R]
        dist0 = np.linalg.norm(off[0] - off[1], axis=-1) / m_ref
        r_obs_v = np.maximum(dist0 * shrink_rel - r_radius, 0.0)  # [V, H, R]
        off3 = lm[:, :, ra, :] - lm[:, :, rb, :]  # [K, V, R, 3]
        r_exc_v = (np.linalg.norm(off3[0] - off3[1], axis=-1) / stat[:, None]).astype(np.float32)  # [V, R]
        r_exc3 = np.maximum(r_exc_v - r_radius, 1e-3)
        r_ratio = r_exc3 / r_fall
        r_active_v = r_ratio >= gp.rel_active_ratio
        r_sal_v = np.where(r_active_v, np.maximum(r_ratio * r_ratio / (1.0 + r_ratio * r_ratio), 0.5), 0.0)
        r_seen_v = np.clip(np.maximum(r_obs_v, 1e-3) / r_exc3[:, None, :], 0.0, 1.0)
        r_vis = (lm_vis[:, ra] * lm_vis[:, rb]).astype(np.float32)  # [H, R]
        r_conf = np.sqrt(conf[:, ra] * conf[:, rb])
        r_best = (r_imp * r_sal_v)[:, None, :] * r_vis[None] * r_quality
        r_frame = (in_image[..., ra] & in_image[..., rb]).astype(np.float32)
        r_frame1 = (in_goal[..., ra] & in_goal[..., rb]).astype(np.float32)
        r_frame0 = (in_start[..., ra] & in_start[..., rb]).astype(np.float32)
        r_wt = np.where(r_active_v[:, None, :], r_best * r_conf[None] * r_seen_v, 0.0).astype(np.float32)
        cov_num = cov_num + np.sum(r_wt * r_frame, axis=-1)
        frame_goal = frame_goal + np.sum(r_wt * r_frame1, axis=-1)
        frame_start = frame_start + np.sum(r_wt * r_frame0, axis=-1)
        frame_path = frame_path + np.sum(r_wt[None] * (in_path[..., ra] & in_path[..., rb]), axis=-1)
        frame_all = frame_all + np.sum(r_wt, axis=-1)
        cov_den = cov_den + np.sum(np.where(r_active_v[:, None, :], r_best, 0.0), axis=-1)
        r_labels = tuple(r.label or f"{r.a}-{r.b}" for r in relations)
    else:
        r_radius = r_fall = r_imp = np.zeros(0, dtype=np.float32)
        r_active_v = np.zeros((v_count, 0), dtype=bool)
        r_sal_v = r_exc_v = np.zeros((v_count, 0), dtype=np.float32)
        r_obs_v = r_seen_v = np.zeros((v_count, h_count, 0), dtype=np.float32)
        r_vis = np.zeros((h_count, 0), dtype=np.float32)
        r_wt = np.zeros((v_count, h_count, 0), dtype=np.float32)
        r_labels = ()

    # ---- framing: the share of what a correct performance measures of the leg that is inside the picture where the
    # leg is completed - the goal pose, or 90 % of the way (the pose is entered by then). Below the
    # runtime gate everywhere there, the grade is withheld for that visitor (the rest is not enough to be a measurement)
    # and the leg cannot be completed where they stand: the visitor has to step, and the compiler says so
    # (``out_of_frame``). The start pose does not decide it: a leg is armed by continuity and graded on the way and at
    # the goal (the quad stretch's feet at the bottom edge of the level camera's picture at 2.0 m still pass).
    safe_all = np.maximum(frame_all, _TINY)
    frame_best = np.maximum(frame_goal, frame_path.max(axis=0)) if frame_path.shape[0] else frame_goal
    framed_v = np.where(frame_all > _TINY, frame_best / safe_all, 1.0)
    framed_v = np.clip(framed_v, 0.0, 1.0).astype(np.float32)  # [V, H]
    framed_start = np.clip(np.where(frame_all > _TINY, frame_start / safe_all, 1.0), 0.0, 1.0).astype(np.float32)
    out_frame = framed_v < p.frame_gate - 1e-6

    # ---- coverage of a correct performance, every visitor ------------------------------------------------------------
    moves_v = active_v.any(axis=-1) | r_active_v.any(axis=-1)  # [V]
    coverage_v = np.where(cov_den > _TINY, cov_num / np.maximum(cov_den, _TINY), 0.0)
    coverage_v = np.where(moves_v[:, None], coverage_v, 1.0).astype(np.float32)  # [V, H]
    # ... and what the view alone allows (the image unbounded): the acceptable range of the facing is about the view,
    # not about where the visitor stands (a part outside the picture is a step to take, said by the framing check and
    # at run time by the step cue, not a reason to turn)
    coverage_view = np.where(cov_den > _TINY, frame_all / np.maximum(cov_den, _TINY), 0.0)
    coverage_view = np.where(moves_v[:, None], coverage_view, 1.0).astype(np.float32)  # [V, H]
    worst = np.argmin(coverage_v, axis=0)

    # ---- nominal visitor: fidelity Omega and the per-element arrays ---------------------------------------------------
    active, salience, observable, seen = active_v[0], sal_v[0].astype(np.float32), observable_v[0], seen_v[0]
    r_active, r_sal = r_active_v[0], r_sal_v[0].astype(np.float32)
    w = np.where(active, importance * salience, 0.0)
    rw = np.where(r_active, r_imp * r_sal, 0.0)
    den = float(w.sum() + rw.sum())
    if den > _TINY:
        omega = ((vis * seen) @ w + (r_vis * r_seen_v[0]) @ rw) / den
    else:  # nothing to move: any view will do
        omega = np.ones(h_count)

    # ---- the other side: what the grader would credit a visitor showing the mirrored goal --------------------------
    side_ratio = side_score = None
    side_element: tuple[str, ...] = ()
    if wrong is not None and (active.any() or r_active.any()):
        w_vis = _grid_visibility(wrong, headings, vis_headings)  # the other side's landmarks, as the network sees them
        w_conf = np.where(w_vis >= mp.min_conf, w_vis, 0.0) if p.confidence_follows_visibility else np.ones_like(w_vis)
        seg_conf_w = np.sqrt(w_conf[:, pi] * w_conf[:, ci])
        best0 = importance * np.where(active, salience, 1.0) * vis * quality[0]  # the grader's weights [H, S]
        exc0 = np.maximum(observable - dead, 1e-3)
        if r_count:
            r_best0 = r_imp * np.where(r_active, r_sal_v[0], 1.0) * r_vis * r_quality[0]
            r_conf_w = np.sqrt(w_conf[:, ra] * w_conf[:, rb])
            r_exc0 = np.maximum(r_obs_v[0], 1e-3)
        # The runner fits the heading, so the other side is graded at the target heading that suits it best: within
        # one grid step of where the visitor stands (``np.roll`` by -d puts target heading h + d at index h).
        uniform = h_count >= 8 and bool(np.allclose(np.diff(np.unwrap(headings.astype(np.float64))), _TWO_PI / h_count,
                                                    atol=1e-4))
        scores = []
        for d in ((0, -1, 1) if uniform else (0,)):
            def at(x: np.ndarray) -> np.ndarray:
                return np.roll(x, -d, axis=0)

            e_wrong, _, _ = _compare(at(vec[1, 0]), at(m[0]), vec[2, 0], sig_pair[0], scale2, mp)  # [H, S]
            parts = [(active, at(best0), seg_conf_w, at(seen), np.maximum(e_wrong - dead, 0.0), at(exc0), tau)]
            if r_count:
                d_wrong = np.linalg.norm(off[2, 0] - at(off[1, 0]), axis=-1) / at(m_ref[0]) * at(shrink_rel[0])
                parts.append((r_active, at(r_best0), r_conf_w, at(r_seen_v[0]), np.maximum(d_wrong - r_radius, 0.0),
                              at(r_exc0), r_fall))
            scores.append(_wrong_side_score(parts, gp))
            if d == 0:  # the element that differs most, as seen from where the visitor stands
                ratios = np.where(active & (vis >= p.visible), e_wrong / tau, 0.0)
                names = list(SEGMENT_NAMES)
                if r_count:
                    ratios = np.concatenate((ratios, np.where(r_active & (r_vis >= p.visible), d_wrong / r_fall, 0.0)),
                                            axis=-1)
                    names += list(r_labels)
                best_k = np.argmax(ratios, axis=-1)
                side_ratio = ratios[np.arange(h_count), best_k].astype(np.float32)
                side_element = tuple(names[int(k)] if side_ratio[h] > 0.0 else "" for h, k in enumerate(best_k))
        side_score = np.max(np.stack(scores), axis=0).astype(np.float32)

    return LegView(
        start=baseline.key, goal=goal.key, headings=headings, active=active, salience=salience, importance=importance,
        dead=dead, tau=tau, excursion=excursion_v[0], observable=observable.astype(np.float32),
        seen=seen.astype(np.float32), vis=vis, rel_labels=r_labels, rel_active=r_active, rel_salience=r_sal,
        rel_importance=r_imp, rel_radius=r_radius, rel_falloff=r_fall, rel_excursion=r_exc_v[0],
        rel_observable=r_obs_v[0].astype(np.float32), rel_seen=r_seen_v[0].astype(np.float32), rel_vis=r_vis,
        omega=np.asarray(omega, dtype=np.float32), coverage=coverage_v.min(axis=0), coverage_nominal=coverage_v[0],
        worst_visitor=worst.astype(np.intp), coverage_visitors=coverage_v, sides=tuple(sides), side_ratio=side_ratio,
        side_element=side_element, side_score=side_score, returning=bool(returning), framed=framed_v,
        framed_start=framed_start, out_of_frame=out_frame, coverage_view_visitors=coverage_view, frame_weight=np.concatenate((seg_wt, r_wt), axis=-1).astype(np.float32),
    )


# ------------------------------------------------------------------------------------------------------------ plan
@dataclass(slots=True)
class ViewPlan:
    """Recommended facing(s) of an exercise and the observability curves they come from."""

    mode: str  #: the authored ``facing`` (``auto``, ``front``, ``left``, ``right``, ``back``, ``any``)
    headings: np.ndarray  #: float32[H] candidate headings (the visibility grid)
    omega_legs: np.ndarray  #: float32[N, H] Omega of every moving leg
    omega_raw: np.ndarray  #: float32[H] minimum over legs
    preference: np.ndarray  #: float32[H] screen preference
    omega: np.ndarray  #: float32[H] exercise-level Omega = omega_raw * preference
    facing: float  #: recommended heading (rad, in (-pi, pi]); the left side's when the sides are planned apart
    facing_index: int  #: grid index nearest to ``facing``
    facing_range: tuple[float, float]  #: acceptable headings (rad), ``lo <= facing <= hi``
    best_index: int  #: grid index of the overall maximum of ``omega``
    legs: list[LegView] = field(default_factory=list)
    coverage_legs: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))  #: [N, H] robust
    coverage: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))  #: [H] minimum over legs
    coverage_need: float = 0.70  #: coverage every leg needs at its facing (``GradeParams.gate_hi``)
    feasible: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))  #: [H] one facing covers every leg
    #: True when the sides are planned apart: ``side_facing`` / ``side_range`` hold each side's heading and range.
    per_side: bool = False
    #: why the sides are planned apart: ``"sides"`` (the camera cannot tell them apart from one facing) or
    #: ``"coverage"`` (one facing cannot cover both sides' movement for every visitor); "" when not
    per_side_reason: str = ""
    side_facing: dict[str, float] = field(default_factory=dict)
    side_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    side_index: dict[str, int] = field(default_factory=dict)
    covered: bool = True  #: every moving leg reaches ``coverage_need`` at its planned facing
    side_check: bool = False  #: the exercise has sides whose goals differ (the side check applies)
    sides_distinguishable: bool = True  #: from the planned facing(s) the camera tells the left side from the right
    #: the side check moved the facing away from the one coverage and fidelity alone would choose
    facing_for_sides: bool = False
    visitors: tuple[tuple[float, float], ...] = ()  #: ``(distance m, stature m)`` of each coverage visitor
    #: float32[H] expected share of a correct performance's score kept by the coverage gate, mean over the visitors
    expected_gate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    coverage_slack: float = 0.0  #: a leg counts as covered from ``coverage_need - coverage_slack`` (prediction accuracy)

    def covered_leg(self, lv: LegView) -> bool:
        """Leg ``lv`` reaches the coverage it needs at its planned facing, for every visitor."""
        return self.coverage_at(lv) >= self.coverage_need - self.coverage_slack - 1e-6

    @property
    def best_facing(self) -> float:
        """The heading (rad) with the highest Omega, whatever the authored facing says."""
        return wrap_angle(float(self.headings[self.best_index]))

    def leg_index(self, lv: LegView) -> int:
        """Grid index of the facing planned for leg ``lv`` (its side's facing when the sides are planned apart)."""
        if self.per_side:
            for side in ("left", "right"):
                if side in lv.sides and side in self.side_index:
                    return self.side_index[side]
        return self.facing_index

    def coverage_at(self, lv: LegView) -> float:
        """Robust coverage of leg ``lv`` at its planned facing."""
        return float(lv.coverage[self.leg_index(lv)]) if lv.coverage.size else 1.0


#: Omega values closer than this are a tie (float32 noise breaks the left/right symmetry of symmetric exercises).
_TIE = 1e-4


def _best_index(omega: np.ndarray, headings: np.ndarray, allowed: np.ndarray | None = None, share: float = 0.0) -> int:
    """Index of the highest ``omega`` among ``allowed`` headings (all when ``None``). Values within ``share`` of the
    best count as a tie. Ties: nearest to facing the kiosk, then turned toward the visitor's left (deterministic)."""
    values = np.where(allowed, omega, -np.inf) if allowed is not None else omega
    top = float(values.max())
    candidates = np.flatnonzero(values >= top * (1.0 - share) - _TIE)
    wrapped = [wrap_angle(float(headings[i])) for i in candidates]
    # The magnitude is compared in whole thousandths of a degree: the float32 grid puts +30 and -30 deg 3e-7 rad
    # apart, which at six decimals of a radian made "nearest" pick the right-hand side.
    order = sorted(range(len(candidates)), key=lambda k: (round(abs(math.degrees(wrapped[k])), 3), -wrapped[k]))
    return int(candidates[order[0]])


def _nearest_index(headings: np.ndarray, psi: float) -> int:
    d = np.arctan2(np.sin(headings - psi), np.cos(headings - psi))
    return int(np.argmin(np.abs(d)))


def gate(coverage: np.ndarray | float, params: GradeParams | None = None) -> np.ndarray:
    """The grader's coverage gate (``posekiosk.scoring.grade``): the share of a score that survives a given coverage."""
    gp = params or GradeParams()
    x = np.clip((np.asarray(coverage, dtype=np.float64) - gp.gate_lo) / max(gp.gate_hi - gp.gate_lo, _TINY), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _visitor_coverage(lv: LegView, h_count: int, view: bool = False) -> np.ndarray:
    """Coverage ``[V, H]`` of a leg for every visitor (a leg built without it counts as covered); ``view``: with the
    image unbounded (``LegView.coverage_view_visitors``, what the view alone allows)."""
    cov = lv.coverage_view_visitors if view and lv.coverage_view_visitors.size else lv.coverage_visitors
    if cov.ndim == 2 and cov.shape[1] == h_count:
        return cov
    return np.ones((1, h_count), dtype=np.float32)


def _off_by_half_a_step(values: np.ndarray) -> np.ndarray:
    """``values`` for a visitor standing up to half a grid step off each heading: the mean with the worse of the two
    neighbours on the circular grid, when that is lower. A heading at the edge of a cliff loses half the drop."""
    neighbours = np.minimum(np.roll(values, 1), np.roll(values, -1))
    return np.minimum(values, 0.5 * (values + neighbours))


def _acceptable(omega: np.ndarray, idx: int, threshold: float, step: float) -> tuple[float, float] | None:
    """Offsets (rad) from heading ``idx`` to where ``omega`` falls below ``threshold`` on each side, linearly
    interpolated on the circular grid; ``None`` when it never does (the whole circle is acceptable)."""
    n = omega.shape[0]
    if bool(np.all(omega >= threshold)):
        return None
    offsets = []
    for direction in (1, -1):
        k = 0
        while omega[(idx + direction * (k + 1)) % n] >= threshold:
            k += 1
        inside = float(omega[(idx + direction * k) % n])
        outside = float(omega[(idx + direction * (k + 1)) % n])
        frac = (inside - threshold) / max(inside - outside, _TINY) if inside >= threshold else 0.0
        offsets.append(direction * (k + min(max(frac, 0.0), 1.0)) * step)
    return min(offsets[1], 0.0), max(offsets[0], 0.0)


def _feasible_run(feasible: np.ndarray, idx: int, step: float) -> tuple[float, float] | None:
    """Offsets (rad) from heading ``idx`` to the last feasible grid heading of its run on each side (the next one is
    the first infeasible heading); ``None`` when
    every heading is feasible."""
    n = feasible.shape[0]
    if bool(np.all(feasible)):
        return None
    out = []
    for direction in (-1, 1):
        k = 0
        while k < n and feasible[(idx + direction * (k + 1)) % n]:
            k += 1
        out.append(direction * k * step)
    return out[0], out[1]


def _range(objective: np.ndarray, gates: tuple[np.ndarray, ...], idx: int, facing: float, step: float, p: ViewParams,
           fixed: bool, apart: np.ndarray | None = None) -> tuple[float, float]:
    """Acceptable heading interval around grid index ``idx`` (see the module docstring): ``objective`` stays at least
    ``acceptable_share`` of its value at the facing (interpolated between grid headings), and so does every gate
    (the visitors' mean and the worst visitor's) - up to half-way to the first grid heading where one does not (the
    runtime grades a heading with the nearest grid heading's visibility table). ``apart`` (when the plan tells the
    sides apart): the sides must stay told apart as well - the range never reaches a heading where a visitor doing the
    other side would enter the pose."""
    rel = _acceptable(objective, idx, p.acceptable_share * float(objective[idx]), step)
    keep = np.all(np.stack([g >= p.acceptable_share * float(g[idx]) - 1e-6 for g in gates]), axis=0)
    if apart is not None and bool(apart[idx]):
        keep = keep & apart
    run = _feasible_run(keep, idx, step)
    if fixed:
        lo_cap, hi_cap = math.radians(p.fixed_half_min_deg), math.radians(p.fixed_half_max_deg)
        if rel is None:
            lo, hi = -hi_cap, hi_cap
        else:
            lo = -min(max(-rel[0], lo_cap), hi_cap)
            hi = min(max(rel[1], lo_cap), hi_cap)
    else:
        half_min = math.radians(p.auto_half_min_deg)
        if rel is None:
            lo, hi = -math.pi, math.pi
        else:
            lo, hi = min(rel[0], -half_min), max(rel[1], half_min)
    if run is not None:  # never past half-way to the first grid heading where a gate falls away
        lo, hi = max(lo, run[0] - 0.5 * step), min(hi, run[1] + 0.5 * step)
    if not fixed and math.cos(facing) >= -1e-6:
        # A planned facing with the screen in view keeps it in view: the range never reaches the back three-quarters
        # (the forward lunge on the bar-top camera, planned side-on at +90 deg, reached +139 deg - back to the display).
        # An authored facing keeps its 15-60 deg each way.
        lo, hi = max(lo, min(-0.5 * math.pi - facing, 0.0)), min(hi, max(0.5 * math.pi - facing, 0.0))
    return facing + lo, facing + hi


def plan_view(
    legs: Sequence[LegView], headings: np.ndarray, facing_mode: str = "auto", params: ViewParams | None = None
) -> ViewPlan:
    """Exercise-level observability, recommended facing(s), acceptable ranges and the side check (module docstring)."""
    p = params or ViewParams()
    headings = np.atleast_1d(np.asarray(headings, dtype=np.float32))
    h_count = headings.shape[0]
    step = _TWO_PI / h_count if h_count > 1 else _TWO_PI
    need = p.coverage_need
    moving = [lv for lv in legs if lv.moves]
    omega_legs = (np.stack([lv.omega for lv in moving]) if moving else np.ones((0, h_count))).astype(np.float32)
    omega_raw = omega_legs.min(axis=0) if moving else np.ones(h_count, dtype=np.float32)
    pref = screen_preference(headings, p)
    omega = (omega_raw * pref).astype(np.float32)
    best = _best_index(omega, headings)

    def cov(lv: LegView) -> np.ndarray:
        return lv.coverage if lv.coverage.size == h_count else np.ones(h_count, dtype=np.float32)

    coverage_legs = (np.stack([cov(lv) for lv in moving]) if moving else np.ones((0, h_count))).astype(np.float32)
    coverage = coverage_legs.min(axis=0) if moving else np.ones(h_count, dtype=np.float32)

    def group(side: str | None) -> list[LegView]:
        return [lv for lv in moving if side is None or side in lv.sides or not lv.sides]

    def masks(group_legs: list[LegView]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(objective J, J for a visitor half a grid step off, mean gate, worst gate, sides told apart) of a group of
        legs at every heading. The gates are those of the leg each visitor is covered worst on: their mean over the
        visitors is the expected share of a correct performance's score that survives the gate, their minimum the
        requirement. Standing a little off changes the fidelity little but can cost the gate (a cliff where a part
        disappears), so the robust objective uses the gate of a visitor half a grid step off."""
        if not group_legs:
            ones = np.ones(h_count)
            return pref.astype(np.float64), pref.astype(np.float64), ones, ones, np.ones(h_count, dtype=bool)
        per_visitor = _visitor_coverage(group_legs[0], h_count)  # [V, H]: the leg each visitor is covered worst on
        for lv in group_legs[1:]:
            per_visitor = np.minimum(per_visitor, _visitor_coverage(lv, h_count))
        g = gate(per_visitor, p.grade)
        g_mean, g_min = g.mean(axis=0), g.min(axis=0)
        fidelity = np.min(np.stack([lv.omega for lv in group_legs]), axis=0) * pref
        sided = [lv for lv in group_legs if lv.side_score is not None and not lv.returning]
        apart = (np.all(np.stack([lv.side_score <= p.side_score_max for lv in sided]), axis=0) if sided
                 else np.ones(h_count, dtype=bool))
        return fidelity * g_mean, fidelity * _off_by_half_a_step(g_mean), g_mean, g_min, apart

    def range_masks(group_legs: list[LegView]) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """(objective, (mean gate, worst gate)) for the acceptable range: judged on what the view allows - the image
        unbounded (``LegView.coverage_view_visitors``). A part leaving the picture asks for a step (the framing check,
        the runtime step cue), not a turn: judged with the picture, a 2.0 m visitor whose foot leaves its bottom at
        +-15 deg collapsed the side lunge's range on the totem camera from +-61.5 to +-7.5 deg, and visitors who score
        fine 13 deg off were told to turn."""
        if not group_legs:
            ones = np.ones(h_count)
            return pref.astype(np.float64), (ones, ones)
        per_visitor = _visitor_coverage(group_legs[0], h_count, view=True)
        for lv in group_legs[1:]:
            per_visitor = np.minimum(per_visitor, _visitor_coverage(lv, h_count, view=True))
        g = gate(per_visitor, p.grade)
        fidelity = np.min(np.stack([lv.omega for lv in group_legs]), axis=0) * pref
        return fidelity * g.mean(axis=0), (g.mean(axis=0), g.min(axis=0))

    in_view = np.cos(headings.astype(np.float64)) >= -1e-6  # the visitor can still see the screen

    def pick(robust: np.ndarray, apart: np.ndarray, g_min: np.ndarray) -> tuple[int, bool, bool]:
        """Best heading of a group by its robust objective: ``(index, sides told apart there, moved there to tell the
        sides apart)``. Objectives within ``tie_share`` of the best are equal (the heading nearest the screen wins);
        telling the sides apart is worth up to ``1 - acceptable_share`` of the objective, never at the price of
        turning the visitor's back to the screen. The screen is put out of view (the back three-quarters) only when
        no heading with the screen in view covers every visitor (for the side check: and tells the sides apart): a
        better objective is not worth a visitor holding a lunge facing away from the display."""
        best_any = _best_index(robust, headings, share=p.tie_share)
        if not bool(in_view[best_any]):
            feasible_here = in_view & (g_min >= covered_gate)
            allowed_here = in_view
            if side_check and bool(np.any(feasible_here & apart)):
                feasible_here &= apart
                allowed_here = in_view & apart
            if bool(feasible_here.any()):
                # The screen stays in view: the best heading with it in view by the objective - the expected loss of
                # every visitor, not a hard filter on the worst one (the module docstring). Restricted to the headings
                # that cover every visitor, the forward lunge on the bar-top camera was planned side-on (+90 deg, J
                # 0.18) instead of three-quarters (+60 deg, J 0.27; a 1.95 m visitor at 2.0 m short of coverage).
                best_any = _best_index(robust, headings, allowed_here, share=p.tie_share)
        if not side_check or bool(apart[best_any]):
            return best_any, True, False
        allowed = apart & (in_view | (not bool(in_view[best_any])))
        allowed &= robust >= p.acceptable_share * float(robust.max()) - _TIE
        if bool(allowed.any()):
            return _best_index(robust, headings, allowed, share=p.tie_share), True, True
        return best_any, False, False

    all_obj, all_robust, all_mean, all_min, all_apart = masks(group(None))
    side_check = any(lv.side_score is not None and not lv.returning for lv in moving)
    has_sides = any("left" in lv.sides for lv in moving) and any("right" in lv.sides for lv in moving)
    covered_gate = float(gate(need - p.coverage_slack, p.grade)) - 1e-9  # a visitor counts as covered from here
    plan = ViewPlan(
        mode=facing_mode, headings=headings, omega_legs=omega_legs, omega_raw=np.asarray(omega_raw, dtype=np.float32),
        preference=pref, omega=omega, facing=0.0, facing_index=0, facing_range=(-math.pi, math.pi),
        best_index=int(best), legs=list(legs), coverage_legs=coverage_legs, coverage=coverage.astype(np.float32),
        coverage_need=need, feasible=all_min >= covered_gate, side_check=side_check, visitors=p.visitors(),
        expected_gate=all_mean.astype(np.float32), coverage_slack=float(p.coverage_slack),
    )

    def single(idx: int, fixed: bool = False, facing: float | None = None) -> None:
        plan.facing_index = int(idx)
        plan.facing = wrap_angle(float(headings[idx]) if facing is None else facing)
        plan.sides_distinguishable = (not side_check) or bool(all_apart[idx])
        r_obj, r_gates = range_masks(group(None))
        lo, hi = _range(r_obj, r_gates, idx, plan.facing, step, p, fixed,
                        all_apart if side_check and plan.sides_distinguishable else None)
        plan.facing_range = (float(lo), float(hi))

    def per_side(require_apart: bool) -> bool:
        """Mirror-image facings per side, when every visitor is then covered on both sides (and, with
        ``require_apart``, the camera tells the sides apart from both)."""
        chosen: dict[str, tuple[int, bool]] = {}
        for side in ("left", "right"):
            _, robust, _, g_min, apart = masks(group(side))
            if side == "right":  # the mirror image of the left side's facing, when it serves the right side as well
                mirror = _nearest_index(headings, -float(headings[chosen["left"][0]]))
                if g_min[mirror] >= covered_gate and (bool(apart[mirror]) or not require_apart):
                    chosen[side] = (mirror, bool(apart[mirror]))
                    continue
            k, sides_apart, _ = pick(robust, apart, g_min)
            if g_min[k] < covered_gate or (require_apart and not sides_apart):
                return False
            chosen[side] = (k, sides_apart)
        plan.per_side = True
        for side, (k, k_apart) in chosen.items():
            apart = masks(group(side))[4]
            r_obj, r_gates = range_masks(group(side))
            psi = wrap_angle(float(headings[k]))
            plan.side_index[side] = k
            plan.side_facing[side] = psi
            plan.side_range[side] = _range(r_obj, r_gates, k, psi, step, p, False,
                                           apart if side_check and k_apart else None)
        plan.facing_index = plan.side_index["left"]
        plan.facing = plan.side_facing["left"]
        plan.facing_range = plan.side_range["left"]
        plan.sides_distinguishable = (not side_check) or all(apart for _, apart in chosen.values())
        return True

    if facing_mode == "any":
        single(_nearest_index(headings, 0.0), facing=0.0)
        plan.facing_range = (-math.pi, math.pi)
    elif facing_mode in FACING_ANGLES:
        psi = wrap_angle(FACING_ANGLES[facing_mode])
        single(_nearest_index(headings, psi), fixed=True, facing=psi)
    else:
        if facing_mode != "auto":
            _log.warning("unknown facing %r: planning as 'auto'", facing_mode)
        idx, _, for_sides = pick(all_robust, all_apart, all_min)
        single(idx)
        plan.facing_for_sides = for_sides
        # Turning between the sides only when one facing cannot do: no single facing covers every visitor on every
        # leg and the best one would cost a correct visitor more than 1 - acceptable_share of the score on average,
        # or the camera cannot tell the sides apart from it.
        costly = float(all_mean[idx]) < p.acceptable_share and not bool(plan.feasible.any())
        confused = side_check and not plan.sides_distinguishable
        if has_sides and (costly or confused) and per_side(require_apart=confused):
            plan.facing_for_sides = False
            plan.per_side_reason = "sides" if confused else "coverage"
    plan.covered = all(plan.coverage_at(lv) >= need - p.coverage_slack - 1e-6 for lv in moving)
    return plan


__all__ = [
    "FACING_ANGLES", "ViewParams", "wrap_angle", "nominal_noise_px", "screen_preference", "CHILD_PROPORTIONS",
    "child_scale", "visitor_scale", "gate", "LegView", "prepare_visitors", "leg_view", "ViewPlan", "plan_view",
    "framed_share",
]
