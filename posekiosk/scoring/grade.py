"""Grading: turn per-element matcher output into a live match percentage (docs/ARCHITECTURE.md section 9.3).

A *leg* goes from a baseline pose (neutral standing, or the previous key pose of a movement) to a goal pose. Elements
(segments and relations) that the leg asks to move are **active**; the rest are **constraints**.

* **Achievement** - evidence-weighted power mean over active elements of a closeness that blends a linear range ramp
  (how much of the baseline→goal excursion has been completed) with the matcher's precision kernel, then
  **baseline-corrected** so that staying in the baseline pose scores exactly 0 (the form of Cohen's kappa:
  ``(observed - chance) / (1 - chance)``). Progress is measured in the same *observable* metric as the live error. The
  kernel stays absolute: it is the form yardstick at the goal (a 25 degree lean at the top of an overhead reach must
  cost as much as on any other movement).
* **Progress** - the same power mean of each segment's plain share of its observable excursion (no kernel, no
  dead-band; relations: their ramp): the share of the range completed, 0 at the baseline and 1 at the goal, whatever
  the size of the movement. 70 % of a 160 degree reach is 45 degrees short and outside every precision kernel
  (achievement ~0.35), while 70 % of a 30 degree neck tilt still sits in it (~0.85); the runner credits partial range
  from ``progress`` ("progress credit", ``posekiosk.scoring.runner``).
* **Compliance** - constraints can only subtract: a Gaussian in their evidence-weighted mean squared normalised
  residual, floored at ``compliance_min``.
* **Coverage gate** - coverage is the share of the active weight that was actually measured, relative to what this view
  could measure at best. It falls when active limbs are hidden *and* when the leg's motion is along the line of sight:
  it is exactly the product of a *measured share* (confidence: what was reported of what this view shows) and a *view
  share* (the share of each element's excursion this view shows). The gate takes the measured share as it is and the
  view share relative to what the leg's view plan expects (``LegSpec.coverage_ref``, at least
  ``coverage_ref_floor``): a leg whose motion is partly in depth from its planned facing is not marked down for what the
  plan already accepted, while a landmark that was not measured is never excused (hiding the limb that is wrong must
  not pay). The gate is a **withhold / show switch** (patent experiment E5: a band that attenuates the shown number
  produced more misleading scores and silent false fails than a switch with an instruction): the grade is seen
  (``can_see``) when the judged coverage passes ``gate_lo`` *and* the frame reported what the view shows clearly - at
  least ``see_measured`` of the active weight and ``see_constraints`` of the constraints' weight
  (``measured``, ``con_measured``; only elements predicted clearly in view from every heading near the fitted one, and
  inside the picture where the visitor is and at the goal, must be reported; a derived midpoint only where both parents
  are). Otherwise the grade is withheld: the caller says the system cannot see well enough (turn, step back, "I can't
  see your left leg") instead of showing a guessed number. An element outside the picture is one the view cannot show:
  not required, still unmeasured in the coverage - the gate decides whether the rest is a measurement, and the caller
  asks for the step that brings it back (``framed_out``).
* **Hiding never pays** - an active element *missing* altogether (nothing reported at one of its ends; a derived
  midpoint without either parent) although the view shows it, inside the picture, counts as not moved: its baseline
  closeness and no progress, with the weight a report would have given it (``missing``). Elements the view shows only
  partly need not be reported, so without this a lazy visitor who hid the lazy head or far arm was graded on the rest
  and passed. An element that is merely unmeasurable (the far ear of a side view dropped: ``ear_mid`` not reported, the
  near ear reported) is left out as before.

``score = gate * achievement * compliance``, in ``[0, 1]`` with ``gate`` 0 or 1; ``ungated = achievement *
compliance`` is what the frame supports (the measured elements, and the missing ones as not moved).

The formulation follows research note R3 (section 8), adapted to segment directions compared by reprojection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.skeleton_def import NUM_SEGMENTS, SEGMENT_CHILD, SEGMENT_PARENT
from ..core.types import Relation
from .matcher import GridMatch, TargetSpec

_TINY = 1e-6


@dataclass(slots=True)
class GradeParams:
    beta: float = 0.35  #: share of the precision kernel in the closeness (the rest is the range ramp)
    power: float = 0.5  #: exponent of the power mean over active elements (<1 = stricter about the weakest element)
    compliance_min: float = 0.4  #: the most a broken constraint may cost is ``1 - compliance_min``
    active_ratio: float = 1.5  #: a segment is active when its excursion beyond the dead-band is >= this many tolerances
    rel_active_ratio: float = 0.5  #: a relation is active when the baseline misses it by >= this many tolerances
    #: The coverage gate is a **withhold / show switch** (patent experiment E5: a soft attenuation band between two
    #: bounds produced more misleading numbers and silent false fails than a switch with an instruction). At or above
    #: ``gate_hi`` (judged coverage, relative to the plan's) the score is shown as it is; below ``gate_lo`` it is
    #: withheld. The defaults make the two equal: no band. ``gate_lo < gate_hi`` restores a smoothstep band (research
    #: ablations only).
    gate_lo: float = 0.525
    gate_hi: float = 0.525
    see_gate: float = 0.5  #: the grade counts as seen (``can_see``) while the gate is at least this open
    #: A frame is a measurement only when at least this share of the active weight the view shows was reported at all
    #: (``Grade.measured``; confidence is weighed elsewhere). "A landmark that was not measured is never excused":
    #: hiding part of the limb that is wrong makes the frame not a measurement (withheld, with a cue naming the
    #: element) instead of grading what is left. (Drop-outs of a frame or two are bridged by the runner.)
    see_measured: float = 0.90
    #: ... and at least this share of the constraints' weight the view shows inside the picture
    #: (``Grade.con_measured``): an unreported constraint cannot be checked, so a frame without a good part of them
    #: cannot vouch that the rest of the body stayed put. (A whole leg or arm is 20-45 % of the constraint weight the
    #: view shows; one landmark 5-25 %.)
    see_constraints: float = 0.80
    #: Only elements the compiler predicts clearly in view (visibility of both ends' product at least this) must be
    #: reported for the frame to be a measurement: a pose network may drop a landmark the body partly hides, and the
    #: visibility tables are a 15 degree grid - hiding a limb in plain view is what the rule is about.
    clear_vis: float = 0.75
    #: An active element the view shows at least this well (predicted visibility at the goal and where the visitor
    #: is, inside the picture) that is *missing* altogether - nothing reported at one of its ends, a derived midpoint
    #: without either parent - counts as not moved (its baseline closeness, no progress) in the achievement, with the
    #: weight a report would have given it (which already scales with the predicted visibility, so 0: any element the
    #: view shows at all): hiding it can never raise the grade. (Partly visible elements need not be reported for the
    #: frame to be a measurement, ``clear_vis``; an element that is merely unmeasurable - the far ear of a side view
    #: dropped, so ``ear_mid`` is not reported while the near ear is - is left out as before.)
    missing_vis: float = 0.0
    coverage_ref_floor: float = 0.5  #: a leg's expected coverage is taken as at least this (bounds the gate's relief)
    critical_cap: float = 0.5  #: score cap when an element flagged critical clearly fails
    critical_fail_below: float = 0.35
    critical_min_evidence: float = 0.3


@dataclass(slots=True)
class LegSpec:
    """What one leg asks of each element. Build with :func:`make_leg`."""

    importance: np.ndarray  #: float32[NUM_SEGMENTS] author-facing importance (>= 0)
    excursion: np.ndarray  #: float32[NUM_SEGMENTS] 3D angle (rad) between baseline and goal direction of each segment
    rel_importance: np.ndarray  #: float32[R]
    rel_excursion: np.ndarray  #: float32[R] how far the offset between the two landmarks moves, stature fractions
    critical: np.ndarray = field(default_factory=lambda: np.zeros(NUM_SEGMENTS, dtype=bool))
    rel_critical: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    params: GradeParams = field(default_factory=GradeParams)
    #: Coverage the leg's view plan expects from its planned facing with every landmark reported (its view share: 1 =
    #: everything the leg moves is fully observable there). The coverage gate judges the live view share against it.
    coverage_ref: float = 1.0


@dataclass(slots=True)
class Grade:
    """Live grading result for one player at one instant."""

    score: float  #: 0..1
    achievement: float  #: 0..1
    compliance: float  #: compliance_min..1
    coverage: float  #: 0..1 share of the active weight that was measured
    gate: float  #: 0..1 multiplier derived from coverage
    active: np.ndarray  #: bool[NUM_SEGMENTS]
    closeness: np.ndarray  #: float32[NUM_SEGMENTS] 0..1 range ramp blended with precision (meaningful for active segments)
    z: np.ndarray  #: float32[NUM_SEGMENTS] residual beyond the dead-band in tolerance units
    weight: np.ndarray  #: float32[NUM_SEGMENTS] evidence-weighted contribution, normalised within active / constraint
    rel_active: np.ndarray  #: bool[R]
    rel_closeness: np.ndarray  #: float32[R]
    rel_z: np.ndarray  #: float32[R]
    critical_failed: bool = False
    can_see: bool = True  #: False while the coverage gate is less than ``see_gate`` open (the grade is not a measurement)
    #: float32[R] the relations' share of the same normalised contribution as ``weight`` (segments and relations of a
    #: group sum to 1 together). Exposed for cue ranking and for the runner's path fit; ``None`` only when a ``Grade``
    #: is built by hand.
    rel_weight: np.ndarray | None = None
    #: achievement x compliance (critical cap applied): the score the measured elements support before the coverage
    #: gate. ``score < ungated`` means "only partly seen", not "partly done". -1 when a ``Grade`` is built by hand.
    ungated: float = -1.0
    #: float32[NUM_SEGMENTS] share of each active segment's expected weight that was measured (confidence x the share
    #: of its excursion this view shows); 1 for constraints. The element with the lowest value is the one to name when
    #: the system cannot see well enough. ``None`` only when a ``Grade`` is built by hand.
    cover: np.ndarray | None = None
    #: 0..1 share of the range completed: the same evidence-weighted power mean as the achievement, of each active
    #: segment's plain share of its observable excursion (``1 - err / excursion``, no dead-band) and of each active
    #: relation's ramp instead of the closeness - 0 at the baseline, 1 at the goal, and without precision kernel or
    #: dead-band it does not depend on the size of the movement. The runner's partial-range credit.
    progress: float = 0.0
    #: Share of the active weight this view shows that was reported (confidence-weighted), and the same for the
    #: constraints. Below ``GradeParams.see_measured`` / ``see_constraints`` the grade does not count as seen.
    measured: float = 1.0
    con_measured: float = 1.0
    #: float32[NUM_SEGMENTS] expected weight of each constraint segment that was not reported (0 for active segments
    #: and for constraints the view cannot show): the constraint to name when it is what the system cannot see.
    con_lack: np.ndarray | None = None
    #: the view share judged against the plan's expectation passes the gate (False: the leg's motion runs along the
    #: line of sight from here, or the active limbs are hidden by the body - turn, rather than "show me your X").
    view_ok: bool = True
    #: float32[NUM_SEGMENTS] expected weight of each active segment that was not reported (0 elsewhere): the element
    #: to name when unreported active elements are why the grade is withheld.
    act_lack: np.ndarray | None = None
    #: bool[NUM_SEGMENTS] active segments not reported whose target lies outside the picture (where the visitor is or
    #: at the goal): not required, not graded, still missing from the coverage - the visitor can be told which step
    #: brings them back while the rest is graded. ``None`` when a ``Grade`` is built by hand.
    framed_out: np.ndarray | None = None
    #: bool[NUM_SEGMENTS] active segments missing altogether although the view shows them (``GradeParams.missing_vis``)
    #: and inside the picture: counted as not moved. ``None`` when a ``Grade`` is built by hand.
    missing: np.ndarray | None = None


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _power_mean(values: np.ndarray, weights: np.ndarray, power: float) -> float:
    total = float(weights.sum())
    if total <= _TINY:
        return 0.0
    v = np.clip(values, 0.0, 1.0)
    return float((float((weights * v**power).sum()) / total) ** (1.0 / power))


def make_leg(
    baseline_b: np.ndarray,
    goal_b: np.ndarray,
    relations: list[Relation] | None = None,
    importance: np.ndarray | None = None,
    stature_m: float = 1.0,
    critical: np.ndarray | None = None,
    params: GradeParams | None = None,
) -> LegSpec:
    """Derive a leg from two grounded landmark sets ``[NUM_LANDMARKS, 3]`` of the same body scale.

    Segment excursion is the 3D angle between the segment's direction in the baseline and in the goal pose. Relation
    excursion is how far the offset between its two landmarks moves between the two poses, in stature fractions.
    """
    baseline_b = np.asarray(baseline_b, dtype=np.float32)
    goal_b = np.asarray(goal_b, dtype=np.float32)
    d0 = baseline_b[SEGMENT_CHILD] - baseline_b[SEGMENT_PARENT]
    d1 = goal_b[SEGMENT_CHILD] - goal_b[SEGMENT_PARENT]
    n0 = np.linalg.norm(d0, axis=-1)
    n1 = np.linalg.norm(d1, axis=-1)
    cosang = np.sum(d0 * d1, axis=-1) / np.maximum(n0 * n1, 1e-9)
    excursion = np.arccos(np.clip(cosang, -1.0, 1.0)).astype(np.float32)
    rels = relations or []
    rel_exc = np.zeros(len(rels), dtype=np.float32)
    for i, r in enumerate(rels):
        o0 = baseline_b[r.a] - baseline_b[r.b]
        o1 = goal_b[r.a] - goal_b[r.b]
        rel_exc[i] = float(np.linalg.norm(o0 - o1)) / max(stature_m, 1e-6)
    return LegSpec(
        importance=(np.ones(NUM_SEGMENTS, dtype=np.float32) if importance is None else np.asarray(importance, dtype=np.float32)),
        excursion=excursion,
        rel_importance=np.array([r.weight for r in rels], dtype=np.float32),
        rel_excursion=rel_exc,
        critical=(np.zeros(NUM_SEGMENTS, dtype=bool) if critical is None else np.asarray(critical, dtype=bool)),
        rel_critical=np.array([r.critical for r in rels], dtype=bool),
        params=params or GradeParams(),
    )


def grade(grid: GridMatch, spec: TargetSpec, leg: LegSpec, t: int, h: int, t_vis: int | None = None) -> Grade:
    """Grade the observation against the goal pose at grid cell ``(t, h)`` of a matcher result.

    ``spec`` must be the ``TargetSpec`` the grid was computed with: its ``tol`` is the dead-band and its ``falloff``
    the tolerance scale of each segment. For exact zero at the baseline, compute the grid with ``baseline_b``.

    ``t_vis`` is the path sample that describes where the visitor *is* (the fitted phase): what the coverage expects
    to see is the predicted visibility there as well as at the goal (a landmark hidden in the start pose and visible in
    the goal is not missing while the visitor is still in the start pose). Default: the goal sample alone.
    """
    p = leg.params
    delta = np.asarray(spec.tol, dtype=np.float32)
    tau = np.maximum(np.asarray(spec.falloff, dtype=np.float32), 1e-4)
    seg_vis = grid.seg_vis[t, h]
    rel_vis = grid.rel_vis[t, h] if len(spec.relations) else None
    # Reported at all (both ends above the matcher's min_conf), whatever the confidence: what hiding a limb removes;
    # and predicted clearly in view (only these must be reported for the frame to be a measurement).
    reported = (np.asarray(grid.seg_conf) > 0.0).astype(np.float32)
    r_reported = (np.asarray(grid.rel_conf) > 0.0).astype(np.float32)
    seg_clear = grid.seg_vis_clear[t, h] if grid.seg_vis_clear is not None else seg_vis
    rel_clear = (grid.rel_vis_clear[t, h] if grid.rel_vis_clear is not None else rel_vis) if rel_vis is not None else None
    if t_vis is not None and t_vis != t:
        seg_vis = np.minimum(seg_vis, grid.seg_vis[t_vis, h])
        if grid.seg_vis_clear is not None:
            seg_clear = np.minimum(seg_clear, grid.seg_vis_clear[t_vis, h])
        if rel_vis is not None:
            rel_vis = np.minimum(rel_vis, grid.rel_vis[t_vis, h])
            if grid.rel_vis_clear is not None:
                rel_clear = np.minimum(rel_clear, grid.rel_vis_clear[t_vis, h])
    # Inside the picture (clear of its borders) at the goal and where the visitor is: an element outside it is one the
    # view cannot show - it need not be reported, and it stays unmeasured in the coverage (the gate decides whether the
    # rest is enough; the visitor is told which step brings it back).
    r_count = len(spec.relations)
    frame = (np.asarray(grid.seg_in_frame[t, h], dtype=bool) if grid.seg_in_frame is not None
             else np.ones(NUM_SEGMENTS, dtype=bool))
    r_frame = (np.asarray(grid.rel_in_frame[t, h], dtype=bool) if grid.rel_in_frame is not None
               else np.ones(r_count, dtype=bool))
    if t_vis is not None and t_vis != t:
        if grid.seg_in_frame is not None:
            frame = frame & grid.seg_in_frame[t_vis, h]
        if grid.rel_in_frame is not None and r_count:
            r_frame = r_frame & grid.rel_in_frame[t_vis, h]
    clear = ((np.asarray(seg_clear) >= p.clear_vis) & frame).astype(np.float32)
    r_clear = (((np.asarray(rel_clear) >= p.clear_vis) & r_frame).astype(np.float32) if rel_clear is not None
               else np.zeros(0, np.float32))
    # Missing altogether (nothing reported at an end; a derived midpoint without either parent) although the view shows
    # the element and it is inside the picture: hidden, not merely unmeasurable.
    present = np.asarray(grid.seg_present, dtype=bool) if grid.seg_present is not None else reported > 0.0
    r_present = np.asarray(grid.rel_present, dtype=bool) if grid.rel_present is not None else r_reported > 0.0
    absent = ~present & (np.asarray(seg_vis) >= p.missing_vis) & frame
    r_absent = (~r_present & (np.asarray(rel_vis) >= p.missing_vis) & r_frame) if rel_vis is not None \
        else np.zeros(0, dtype=bool)

    # ---- segments -------------------------------------------------------------------------------------------------
    resid = np.maximum(grid.seg_err_eff[t, h] - delta, 0.0)
    z = resid / tau
    m = np.exp(-0.5 * z * z)
    # Which elements the leg asks to move is a property of the two poses (3D, view-independent) ...
    exc3 = np.maximum(leg.excursion - delta, 1e-3)
    ratio3 = exc3 / tau
    active = ratio3 >= p.active_ratio
    sal = np.where(active, ratio3 * ratio3 / (1.0 + ratio3 * ratio3), 1.0)
    # ... but progress is judged in the same observable metric as the live error, so that the baseline pose itself
    # lands exactly on "nothing achieved yet". Without a baseline in the grid, fall back to the 3D excursion.
    if grid.seg_exc_eff is not None:
        exc = np.maximum(grid.seg_exc_eff[t, h] - delta, 1e-3)
        seen = np.clip(exc / exc3, 0.0, 1.0)  # share of the excursion this view can actually see
    else:
        exc = exc3
        seen = np.ones_like(exc3)
    ramp = np.clip(1.0 - resid / exc, 0.0, 1.0)
    # The plain share of the observable excursion still missing (no dead-band: the share of the range completed is
    # the same for a 30 degree tilt and a 160 degree reach; the dead-band would inflate it for small movements).
    share = np.clip(1.0 - grid.seg_err_eff[t, h] / (exc + delta), 0.0, 1.0)
    close = (1.0 - p.beta) * ramp + p.beta * m
    close0 = p.beta * np.exp(-0.5 * (exc / tau) ** 2)  # closeness of the baseline pose itself
    expect = leg.importance * sal * seg_vis  # weight the leg expects to be able to use
    best = expect * grid.seg_quality[t, h]  # ... given what this view can measure at all
    omega = best * grid.seg_conf * np.where(active, seen, 1.0)  # ... and what was actually measured

    # ---- relations ------------------------------------------------------------------------------------------------
    if r_count:
        r_tau = np.maximum(np.array([r.falloff for r in spec.relations], dtype=np.float32), 1e-4)
        r_radius = np.array([r.radius for r in spec.relations], dtype=np.float32)
        r_resid = grid.rel_resid[t, h]
        r_z = r_resid / r_tau
        r_m = np.exp(-0.5 * r_z * r_z)
        r_exc3 = np.maximum(leg.rel_excursion - r_radius, 1e-3)
        r_ratio3 = r_exc3 / r_tau
        # A relation is something the pose explicitly asks for, so it is active as soon as the baseline violates it.
        r_active = r_ratio3 >= p.rel_active_ratio
        r_sal = np.where(r_active, np.maximum(r_ratio3 * r_ratio3 / (1.0 + r_ratio3 * r_ratio3), 0.5), 1.0)
        if grid.rel_exc_resid is not None:
            r_exc = np.maximum(grid.rel_exc_resid[t, h], 1e-3)
            r_seen = np.clip(r_exc / r_exc3, 0.0, 1.0)
        else:
            r_exc = r_exc3
            r_seen = np.ones_like(r_exc3)
        r_ramp = np.clip(1.0 - r_resid / r_exc, 0.0, 1.0)
        r_close = (1.0 - p.beta) * r_ramp + p.beta * r_m
        r_close0 = p.beta * np.exp(-0.5 * (r_exc / r_tau) ** 2)
        r_expect = leg.rel_importance * r_sal * rel_vis
        r_best = r_expect * grid.rel_quality[t, h]
        r_omega = r_best * grid.rel_conf * np.where(r_active, r_seen, 1.0)
    else:
        r_z = r_m = r_ramp = r_seen = r_close = r_close0 = r_best = r_omega = np.zeros(0, dtype=np.float32)
        r_active = np.zeros(0, dtype=bool)

    # ---- achievement (active elements, baseline-corrected) and coverage ------------------------------------------
    act_w = np.concatenate((omega[active], r_omega[r_active]))
    act_c = np.concatenate((close[active], r_close[r_active]))
    act_c0 = np.concatenate((close0[active], r_close0[r_active]))
    act_best = float(best[active].sum() + r_best[r_active].sum())
    reference = min(max(float(leg.coverage_ref), p.coverage_ref_floor, _TINY), 1.0)
    # Hiding never pays: an active element missing altogether although the view shows it counts as not moved (its
    # baseline closeness, no progress) with the weight it would have had - its absence cannot raise the grade. It is
    # not a measurement, so the coverage below still counts it as unmeasured.
    miss = active & absent
    r_miss = r_active & r_absent if r_count else np.zeros(0, dtype=bool)
    sub_w = np.concatenate((np.where(miss, best * seen, omega)[active], np.where(r_miss, r_best * r_seen, r_omega)[r_active]))
    sub_c = np.concatenate((np.where(miss, close0, close)[active], np.where(r_miss, r_close0, r_close)[r_active]))
    sub_share = np.concatenate((np.where(miss, 0.0, share)[active], np.where(r_miss, 0.0, r_ramp)[r_active]))
    if active.any() or r_active.any():
        a_raw = _power_mean(sub_c, sub_w, p.power)
        a_zero = _power_mean(act_c0, sub_w, p.power)
        achievement = float(np.clip((a_raw - a_zero) / max(1.0 - a_zero, _TINY), 0.0, 1.0))
        progress = _power_mean(sub_share, sub_w, p.power)
        coverage = float(act_w.sum()) / act_best if act_best > _TINY else 0.0
        # Coverage = measured share (of what this view shows) x view share (of the excursion this view shows). The
        # plan's expectation relaxes the view share only: a landmark that was not measured is never excused.
        viewed = float((best[active] * seen[active]).sum() + (r_best[r_active] * r_seen[r_active]).sum())
        if viewed > _TINY and act_best > _TINY:
            meas_share = min(float(act_w.sum()) / viewed, 1.0)
            view_share = min(viewed / act_best / reference, 1.0)
            judged = meas_share * view_share
            # The share of what the view shows clearly (predicted visibility >= clear_vis: a partly hidden landmark
            # may be dropped by a pose network; inside the picture) that was reported at all, whatever the
            # confidence: what hiding removes.
            need = (best * seen * clear)[active].sum() + (r_best * r_seen * r_clear)[r_active].sum()
            rep_viewed = float((best * seen * clear * reported)[active].sum()
                               + (r_best * r_seen * r_clear * r_reported)[r_active].sum())
            rep_share = min(rep_viewed / float(need), 1.0) if need > _TINY else 1.0
        else:
            meas_share = view_share = judged = rep_share = 0.0
    else:
        # A leg with nothing to move (for example "stand tall"): only compliance can be graded.
        achievement = progress = 1.0
        all_best = float(best.sum() + r_best.sum())
        coverage = float(omega.sum() + r_omega.sum()) / all_best if all_best > _TINY else 0.0
        judged = meas_share = coverage
        rep_share = 1.0
        view_share = 1.0

    # ---- compliance (constraints can only subtract) ---------------------------------------------------------------
    con_w = np.concatenate((omega[~active], r_omega[~r_active]))
    con_z = np.concatenate((z[~active], r_z[~r_active]))
    con_total = float(con_w.sum())
    if con_total > _TINY:
        d2 = float((con_w * con_z * con_z).sum()) / con_total
        compliance = p.compliance_min + (1.0 - p.compliance_min) * math.exp(-0.5 * d2)
    else:
        compliance = 1.0
    # What the view shows of the constraints, and how much of it was reported: compliance is computed over the
    # reported ones only, so a frame that lacks a good part of them cannot vouch for the rest of the body.
    # (A constraint outside the picture - where the visitor is or at the goal - is one this view cannot show, like a
    # predicted self-occlusion: standing a little close leaves the feet below the frame of a level camera. ``clear``
    # already requires the picture.)
    con_seen = best * clear
    con_seen_total = float(con_seen[~active].sum())
    con_meas_total = float((con_seen * reported)[~active].sum())
    if r_count:
        con_seen_total += float((r_best * r_clear)[~r_active].sum())
        con_meas_total += float((r_best * r_clear * r_reported)[~r_active].sum())
    con_measured = min(con_meas_total / con_seen_total, 1.0) if con_seen_total > _TINY else 1.0
    con_lack = np.where(active, 0.0, con_seen * (1.0 - reported)).astype(np.float32)

    # ---- coverage gate (a withhold / show switch) and criticals ---------------------------------------------------
    coverage = min(max(coverage, 0.0), 1.0)
    gate = _smoothstep((judged - p.gate_lo) / max(p.gate_hi - p.gate_lo, _TINY))
    view_ok = gate >= max(p.see_gate, _TINY)
    complete = rep_share >= p.see_measured - 1e-6 and con_measured >= p.see_constraints - 1e-6
    if not complete:
        gate = 0.0  # not a measurement: withheld, never shown as a low number
    ungated = achievement * compliance
    measured = grid.seg_evidence[t, h] * grid.seg_vis[t, h]
    crit = bool(np.any(leg.critical & (measured >= p.critical_min_evidence) & (m < p.critical_fail_below)))
    if r_count and leg.rel_critical.size == r_count:
        r_measured = grid.rel_evidence[t, h] * grid.rel_vis[t, h]
        crit = crit or bool(np.any(leg.rel_critical & (r_measured >= p.critical_min_evidence) & (r_m < p.critical_fail_below)))
    if crit:
        ungated = min(ungated, p.critical_cap)
    score = gate * ungated

    group_w = np.zeros(NUM_SEGMENTS, dtype=np.float32)
    rel_group_w = np.zeros(r_count, dtype=np.float32)
    if float(act_w.sum()) > _TINY:
        group_w[active] = omega[active] / float(act_w.sum())
        if r_count:
            rel_group_w[r_active] = r_omega[r_active] / float(act_w.sum())
    if con_total > _TINY:
        group_w[~active] = omega[~active] / con_total
        if r_count:
            rel_group_w[~r_active] = r_omega[~r_active] / con_total
    return Grade(
        score=float(score),
        achievement=float(achievement),
        compliance=float(compliance),
        coverage=float(coverage),
        gate=float(gate),
        active=active,
        closeness=close.astype(np.float32),
        z=z.astype(np.float32),
        weight=group_w,
        rel_active=r_active,
        rel_closeness=np.asarray(r_close, dtype=np.float32),
        rel_z=np.asarray(r_z, dtype=np.float32),
        critical_failed=crit,
        can_see=gate >= max(p.see_gate, _TINY),
        rel_weight=rel_group_w,
        ungated=float(ungated),
        cover=(grid.seg_conf * np.where(active, seen, 1.0)).astype(np.float32),
        progress=float(progress),
        measured=float(rep_share),
        con_measured=float(con_measured),
        con_lack=con_lack,
        view_ok=bool(view_ok),
        act_lack=np.where(active, best * seen * clear * (1.0 - reported), 0.0).astype(np.float32),
        framed_out=active & ~frame & (reported <= 0.0),
        missing=miss,
    )


def select_cell(grid: GridMatch, goal_index: int | None = None) -> tuple[int, int]:
    """Choose the heading from the path sample that fits the observation best, and return ``(goal_index, heading)``.

    The visitor is usually *somewhere along* a movement rather than at its end, so the heading is taken from the
    best-fitting path sample (plateau-free fit times heading prior), and the goal pose is then graded at that heading.
    With ``goal_index=None`` the best-fitting sample itself is returned.
    """
    t_fit, h = np.unravel_index(int(np.argmax(grid.objective)), grid.objective.shape)
    return (int(t_fit) if goal_index is None else int(goal_index)), int(h)


__all__ = ["GradeParams", "LegSpec", "Grade", "make_leg", "grade", "select_cell"]
