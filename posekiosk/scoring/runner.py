"""Exercise runner: movements, holds, repetitions and sides (docs/ARCHITECTURE.md section 9.4).

One ``ExerciseRunner`` per (exercise, player) turns a ``CompiledExercise`` into live feedback and a final result.
Call :meth:`ExerciseRunner.update` once per camera frame.

Per frame
---------
1. **Personalised path.** For the current leg the runner caches landmarks, in the visitor's own proportions, of the
   baseline, a few samples along the path to the goal (per-joint quaternion slerp, batched FK), the goal, and samples
   beyond the goal up to ``exercise.safe_overshoot``. The cache is rebuilt only when the leg or the body scale changes.
   It also holds the **coverage the plan expects**: the coverage of the personalised goal pose observed from the leg's
   planned facing at the planner's nominal distance and noise. The coverage gate judges the live coverage relative to
   it (``grade.LegSpec.coverage_ref``), so a leg whose motion is partly in depth from its planned facing is not marked
   down for what the view plan already accepted.
2. **One matcher call** over those samples and a heading window around the previous heading (a wider sweep on reset,
   at a planned turn, when the fit is poor and once per second). The heading comes from the best-fitting sample
   (``grade.select_cell``). The window is centred on the current leg's planned facing until a heading is known.
3. **Live score** = gate x compliance x the better of (a) the achievement of the best ``grade`` among the goal sample
   and the samples beyond it - going a little past the goal of a stretch is fine, and it is never rewarded beyond the
   safe limit - and (b) the **progress credit**: the grade's ``progress`` (the share of the range completed, from the
   range ramp alone; exactly 0 at the baseline) against the authored goal, capped at ``progress_cap x theta_in``, times
   the on-path fit at the fitted phase. The grade's precision kernel is absolute (it is the form yardstick at the
   goal), so on its own it leaves 70 % of a 160 degree reach with nothing but the range ramp (live score ~0.35) while
   70 % of a 30 degree neck tilt is still inside the kernel (~0.85). The progress credit gives partial range a fair
   floor that does not depend on the size of the movement; a pose off the movement's path earns none of it (the other
   side shares features with the goal, but it is not partial progress), and since it stays below ``theta_in``,
   entering the pose still takes the pose.
   **Phase** = fitted position along the path. The weighted squared error of the leg's active elements, in tolerance
   units, is a parabola in the phase near its minimum, so three neighbouring samples give the continuous phase and the
   remaining misfit there - the distance from the path (R3 section 8.6). The phase is lightly smoothed and tied to its
   previous value by a weak prior, so it cannot jump on weak evidence.
4. **Leg automaton**, forward-only inside a cycle. A ``move`` leg completes when the live score has stayed at or above
   ``theta_in`` for ``t_enter_s`` *and the reach has peaked*: at once when the sustained reach is already at the goal
   (``reach_done``), otherwise when it has not grown for ``t_settle_s``, or ``t_settle_max_s`` after the pose was
   entered once the visitor is no longer advancing along the path (and ``t_settle_hard_s`` after it at the latest).
   (Ending the leg the moment the threshold is passed would record a lower reach for a slow, careful mover than for a
   fast one - the opposite of what a stretching coach wants.) A ``hold`` leg accumulates credit as a leaky integrator
   that is never hard-reset. Every leg has a generous timeout, so an unattended kiosk never stalls: the leg is closed
   with whatever was reached and the runner moves on.
5. **Results** per leg, repetition, side and exercise (below).

Seeing, not seeing
------------------
``can_see`` is the grade's withhold / show switch (``posekiosk.scoring.grade``): the view shows enough of the movement and
the frame reported what the view shows clearly (the moving parts and most of the parts that should stay put). A
landmark that stops being reported is first held at its last position for ``landmark_hold_s`` (a tracker's
persistence). A frame that is not seen is not a measurement: hold credit and arming freeze (for at most
``t_freeze_s``, then credit drains), the score shows 0 and the visitor is told why (``cannot_see`` event, a visibility
cue naming the element missing or covered worst - or, when it is outside the picture, the step that brings it back,
``cues.out_of_view_cue``). Partial occlusion therefore never costs more than total occlusion, and hiding the limb that
is wrong never pays. A gap of at most ``t_bridge_s`` between two frames in the pose of a hold is credited as time in
the pose when the visitor reappears there. (A research gate with a band, ``gate_lo < gate_hi``, can still produce
**view-limited** frames: seen, the measured part in the pose, only the gate holding the score below ``theta_in`` - the
same freeze and cue, never a drain.)

Hold credit (R3 section 8.5)
----------------------------
The debounced flag ``in_pose`` turns on when the score has been >= ``theta_in`` for ``t_enter_s`` and off when it has
been < ``theta_out`` for ``t_grace_s``. Credit then changes by

    +1 s/s        while in pose and the score is at or above ``theta_out``, once the visitor has arrived (below)
    -kappa s/s    while in pose but below ``theta_out`` (the grace time of a dip)
     0            while a (re-)entry is being confirmed (score >= ``theta_in``, flag not yet on), and while the visitor
                  is in the pose but still arriving (the raw phase stepped forward within ``t_enter_s``)
    +w s/s        out of pose with ``partial_floor`` < p < ``theta_in``: w = (p - partial_floor) / (theta_in -
                  partial_floor), the **partial rate**, p = the progress credit as a live score against the authored
                  goal (share of the range completed, on the path, x compliance x gate) - a visitor who holds part of
                  the range is credited for that share instead of waiting for the timeout with nothing; in the pose a
                  hold is about precision (the live score), out of it about range (the share held)
    -kappa s/s    otherwise - out of pose - with a floor at 0
     0            while the frame is not a full measurement (not seen, no observation), for at most ``t_freeze_s``
                  (a gap of at most ``t_bridge_s`` between two frames in the pose is credited afterwards); and while
                  the visitor turns to a new planned facing (below)

so a one-second dip from the pose costs about ``kappa x t_grace_s`` of credit instead of the whole hold, and credit
can never exceed the time actually spent holding. **The hold counts from the arrival**: the end of the visitor's own
movement - the last forward step (of ``cue_progress``) of the raw fitted phase - not the pose entry (at 70-90 % of
the path, while the visitor is still on the way: counted from there a 1 s hold closed 0.1 s after the visitor got
there) and not the end of the move leg (which lets go once the reach has peaked). Once the visitor has settled (no
step for ``t_enter_s``) the time in the pose since that step is credited at once, and the clock runs from then: the
hold is the time in the pose since getting there, which is what a visitor counting the seconds counts.

Forward-only legs and arming
----------------------------
A leg's achievement is measured from its own baseline, so it only counts once the visitor is known to be near that
baseline. **Continuity**: when the leg before ended where this one starts (the same key pose, or one within the
dead-band of every segment) and the visitor got somewhere on it (its level - a hold's quality, a move's live peak -
at least ``return_from_reach``), the visitor was measured at this leg's start: it is armed at once, wherever their phase
on this path is fitted (a visitor who starts promptly, turns while unseen at a side change, or comes back from part of
the range is not locked out). Otherwise a leg is *armed* once the visitor has been seen, for ``t_enter_s``, **on its
path** (off-path distance inside the tunnel) and **near its start** (smoothed phase <= ``arm_phase``); measured time
near the start accumulates, and only contrary measurements lasting ``t_enter_s`` reset it. One noisy frame cannot arm
a leg, and neither can a pose far from the goal: the visitor who stands still in an exercise's start pose sits
half-way along a chained leg such as "look up -> look down" and never arms it. A leg that **goes back over the movement
before it** - a return leg, or a chained leg back to an earlier pose ("fold -> clasp" after "clasp -> fold") - counts
only from where the visitor really went (the last leg of the same repetition that ended at its start pose must have
reached ``return_from_reach``: returning from the other side, or from nowhere, earns nothing), and when it arms
without continuity it does so anywhere in the first half of its path (``return_arm_phase``). Until a leg is armed its
live score, reach and hold credit stay at zero. The first leg after a reset is armed from the start, a leg with nothing
to move is armed at once, and a hold inherits the state of the leg that led into it on the same path in the same
repetition. A leg whose goal is met although it never armed has nothing to wait for and nothing to credit: it is closed
like a timeout after ``skip_unarmed_s`` (not counted while the visitor turns), so the session flows on.

Planned facing per leg, turns
-----------------------------
Every place that needs the exercise's facing uses the current leg's (``LegPlan.facing`` / ``facing_range``, falling
back to the exercise's): the facing flag and cue, the heading prior of the matcher, the initial heading and the centre
of the heading search; ``RunnerState.facing_target`` reports it. When a leg starts whose planned facing differs from the
previous leg's by more than the facing tolerance (typically at a side change), the runner gives the visitor a **turn
allowance**: until the heading is inside the new acceptable range, for at most ``turn_allowance_s``, the leg clock
(timeout) and the hold credit are paused, the heading is searched afresh, and the only cue is the turn toward the new
facing (``RunnerState.turning``). A visitor who never turns keeps the turn cue; a leg with a planned facing of its own
whose goal differs from its mirror image is measured only inside its facing range (from the other side's facing the
camera cannot tell the sides apart): elsewhere the frame is withheld - ``can_see`` False, the turn cue first - and
``LegResult.off_facing_s`` / ``ExerciseSummary.off_facing_sides`` say that a side was not measured for its facing. A
leg back to a symmetric start pose (the side lunge's return to the wide stance) asks the same of both sides: it is
measured wherever the visitor stands, and - when the visitor did this side - turning toward the next leg's facing
already is fine (anywhere on the way between the two ranges): the app announces the turn in advance, and a visitor who
anticipated it was withheld, told to turn back, and failed. The facing flag, the turn cue and ``facing_target`` are
camera-relative (``matcher.view_bearing``): a visitor beside the camera's axis faces the planned view when turned
toward the camera as well.

Results (R3 sections 8.5-8.7)
-----------------------------
* ``reach``  - sustained peak: max over time of the minimum, over a 0.1 s window, of gate x achievement low-passed
  with a 0.1 s time constant (progress credit included; what was *seen* to be achieved: hiding the limb that is wrong
  cannot raise it). Low-pass first, then the minimum: the minimum of raw noisy samples over R3's 0.2 s falls with the
  number of samples in the window, i.e. with the frame rate (0.97 at 10 fps, 0.85 for a slow mover at 30 fps on the
  same neck tilt). Frames that are not a full measurement are left out, not counted as zero.
* ``form``   - compliance x on-path fit averaged over *forward phase increments* (tempo-invariant); for a hold, the
  time average while in pose (while holding at all, if never in the pose). On-path fit = exp(-max(0, d - 1.5)^2 / 2),
  d = distance from the path in tolerance units at the fitted phase; compliance is taken at the fitted path sample.
* ``quality`` (hold) = the hold's level: the best mean, over a stretch of the required length of measured wall time
  from the moment the hold begins to be credited, of the live score in the pose (dips included) and of the share of
  the range held on the path out of it (a stretch never that long is averaged over the required length: what is
  missing counts 0); ``stillness`` = exp(-((m - osc_free) / osc_scale)^2 / 2), m = the lower median per-second travel
  along the movement (range of the fitted phase over each second in the pose) - a bounce is not a hold; a hold that
  dipped once (fell ``osc_free`` below the furthest point it held, or left the pose once) leaves the seconds of that
  dip out, and fewer than two seconds left cannot tell a dip from a bounce (1); ``held_s`` = time credited in
  the pose; ``hold_completion`` = min(1, peak
  credit / required seconds); ``attempt_s`` = time the hold was credited at all; ``steadiness`` = exp(-(v_rms / v0)^2)
  from landmark speed normalised by body size while in pose (the first half second in the pose and the reported
  localisation jitter are left out); ``tempo`` penalises only "too fast", measured as the time the phase takes from
  0.25 to 0.75.
* ``live_peak`` - the same sustained peak of the live score itself (gate x compliance x achievement, progress credit
  included).
* move leg score (R3 8.6) = min(reach x form, live_peak) x tempo, for a return leg also x min(1, live_peak of the leg
  it returns from / ``reach_done``) - a return from part of the range is a return over part of the path, and without
  this a visitor who never reaches the pose would still earn every return leg's full weight (enough to pass a cycle).
  Reach is taken at its peak and form along the way, so their product alone can credit a movement whose form broke at
  the end - a wrong side whose arms look like the goal while the other leg rises, a lean that fakes the last part -
  more than the live score ever showed; ``live_peak`` bounds it (a clean movement is not affected: its live peak is
  about reach x form), and for the same reason it is the share of the pose a return leg returns from (the reach of
  look-alike arms on the wrong side is not the pose). The same share applies to any leg that goes back over the
  movement before it (a chained leg back to an earlier pose), and to a hold that continues such a leg (a hold in the
  start pose); the level returned from is a hold's quality or a move's live peak (``LegResult.from_share``). Hold leg
  score (R3 8.5) = quality x (1 - 0.15 (1 - steadiness)) x stillness x from_share - the level the hold was kept at for
  the required time. The approach to the pose does not count against it, a dip costs its drained credit (time) and its
  level for its duration, a partial hold earns its level (not marked down a second time for its slower credit), "a
  moment in the pose, then a slump" is diluted by the slump, a bounce costs its stillness, and a hold that never earned
  credit scores 0.
* A **repetition counts** when every leg of the cycle completed in order with reach >= 0.5 - a move taking at least
  0.4 s, a hold held in the pose for at least ``hold_count_share`` of its required time and still (stillness >=
  ``osc_count``). The runner always walks through ``exercise.repetitions`` cycles, counted or not, so an exercise ends
  in bounded time.
* **Sides**: weighted mean leg score per side; an alternating exercise combines them by the harmonic mean (skipping a
  side gives 0) and reports the asymmetry. When the compiler found that the sides cannot be told apart from the
  planned facing (``CompiledExercise.sides_distinguishable`` False), every sided leg is matched against its own path
  *and* the mirror image (the other side's corresponding leg) and graded on whichever explains the observation - a
  mirror performance is not the wrong side - and the summary reports no per-side results (``asymmetry`` None,
  exercise score = plain weighted mean).
* **Exercise score** in [0, 1] over the *required* repetitions (legs not performed count 0); **passed** = score >=
  ``exercise.pass_score`` and at least one repetition counted (a visitor who never reaches the pose, or does not hold
  it, earns a fair partial score, never a pass).

Range adaptation (optional, off by default): see ``posekiosk.scoring.adapt``. When a factor is in force the goal has
moved toward the baseline, the live score is personal, and every result also carries the absolute value against the
authored goal (``*_abs``). Partial-range credit (progress credit, partial hold rate) is always the share of the
*authored* range: adaptation decides what counts as being in the pose, and a short range is never credited twice -
once by moving the goal (to at least ``AdaptParams.alpha_min``), again by crediting the shortfall from the moved goal.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ..core.camera import CameraModel
from ..core.rot import qslerp, rot_y
from ..core.skeleton_def import (
    DERIVED_PAIRS,
    LANDMARK_INDEX,
    LANDMARK_MIRROR,
    NUM_BASE_LANDMARKS,
    NUM_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_CHILD,
    SEGMENT_PARENT,
)
from ..core.types import BodyScale, CompiledExercise, CompiledPose, LegPlan, Observation
from ..kinematics.fk import fill_derived_observation, pose_landmarks
from .adapt import AdaptParams, RangeAdapter
from .cues import Cue, CueParams, CueSelector, authored_index, cue_candidates, facing_cue, lost_cue, match_authored
from .grade import Grade, GradeParams, LegSpec, grade, make_leg, select_cell
from .matcher import GridMatch, MatchParams, TargetSpec, heading_grid, match_grid, view_bearing
from .synth import synth_observation

_LOG = logging.getLogger(__name__)

EVENT_LEG_COMPLETE = "leg_complete"  #: the current leg reached its goal (move) or its hold time (hold)
EVENT_LEG_TIMEOUT = "leg_timeout"  #: the current leg was closed by its timeout with whatever was reached
EVENT_REP_COMPLETE = "rep_complete"  #: a cycle ended and counts as a repetition
EVENT_SIDE_CHANGE = "side_change"  #: the next leg belongs to another side than the one just closed
EVENT_EXERCISE_COMPLETE = "exercise_complete"  #: the last required cycle ended
EVENT_CANNOT_SEE = "cannot_see"  #: the coverage gate has been closed for ``cannot_see_after_s``
EVENT_CAN_SEE = "can_see"  #: the coverage gate reopened after a ``cannot_see``
EVENT_LOST = "lost"  #: there has been no observation for ``lost_after_s``

_PELVIS = LANDMARK_INDEX["pelvis"]
_LANDMARK_MIRROR = np.asarray(LANDMARK_MIRROR, dtype=np.intp)
_TWO_PI = 2.0 * math.pi
_TINY = 1e-6


# ------------------------------------------------------------------------------------------------------------ parameters
@dataclass(slots=True)
class RunnerParams:
    """Tunable constants of the runner. Defaults follow research note R3 section 8.11 where it gives one."""

    # ---- path sampling
    path_samples: int = 5  #: samples from the baseline (phase 0) to the goal (phase 1), both included
    overshoot_samples: int = 2  #: samples beyond the goal, up to ``exercise.safe_overshoot``
    tolerance_scale: float = 1.0  #: multiplies every tolerance scale of the exercise (the admin "strictness" slider)
    prebuild: bool = True  #: build the per-leg caches at construction instead of on first use
    scale_tol: float = 0.002  #: relative body-scale change below which ``set_scale`` keeps the caches
    # ---- heading search
    heading_window_deg: float = 20.0  #: half-width of the per-frame window around the previous heading
    heading_step_deg: float = 5.0  #: step inside the window
    sweep_step_deg: float = 20.0  #: step of the full-circle sweep (the window refines it on the next frames)
    sweep_interval_s: float = 1.0  #: a full sweep at least this often
    sweep_retry_s: float = 0.3  #: minimum spacing of sweeps triggered by a poor fit
    poor_fit: float = 0.45  #: matcher fit below which the heading is considered unreliable
    heading_switch_margin: float = 0.03  #: a far heading (or the mirror path) must beat the local best by this share
    heading_tau_s: float = 0.15  #: smoothing time constant of the reported heading (and of the ghost)
    heading_snap_deg: float = 25.0  #: a larger change of heading is taken at once
    facing_tolerance_deg: float = 5.0  #: slack around the leg's facing range before the facing counts as wrong
    turn_allowance_s: float = 5.0  #: longest wait (leg clock, hold credit) for a turn to a new planned facing
    # ---- phase
    phase_tau_s: float = 0.10  #: smoothing time constant of the phase
    phase_jump_sigma: float = 1.0  #: width (in phase units) of the weak prior tying the phase to its previous value
    tunnel: float = 1.5  #: distance from the path, in tolerance units, that costs no form (R3 8.6)
    # ---- leg automaton (R3 8.11)
    theta_in: float = 0.70  #: live score needed to enter the pose
    theta_out: float = 0.55  #: live score below which the visitor is out of the pose
    t_enter_s: float = 0.3  #: time at or above ``theta_in`` before the pose counts as entered (also debounces arming)
    t_grace_s: float = 0.8  #: time below ``theta_out`` before the pose counts as left
    reach_done: float = 0.97  #: a move leg ends at once when its sustained reach is this high ...
    t_settle_s: float = 0.4  #: ... or when the reach has not grown for this long after the pose was entered ...
    t_settle_max_s: float = 1.5  #: ... or this long after the pose was entered once the visitor stops advancing ...
    t_settle_hard_s: float = 4.0  #: ... and at the latest this long after the pose was entered
    t_freeze_s: float = 2.0  #: longest time hold credit stays frozen while the frame is not a full measurement
    #: A gap of at most this long in the measurement of a hold (a landmark dropped for a few frames, a partly hidden
    #: limb) between two frames in the pose is credited as time in the pose once the next frame shows the visitor still
    #: there: the hold clock keeps wall time under ordinary drop-outs. A longer gap stays frozen (then drains).
    t_bridge_s: float = 0.5
    #: share of a hold's required time that must have been spent in the pose (not at the partial rate) for the
    #: repetition to count: touching the pose and holding part of the range is a partial hold, not a repetition
    hold_count_share: float = 0.5
    kappa: float = 0.5  #: hold credit drained per second out of pose
    partial_floor: float = 0.30  #: live score at or below which a hold out of pose earns nothing (and drains)
    #: Most the progress credit (share of the range completed, on the path) can be worth, as a share of ``theta_in``:
    #: below 1, so entering the pose still takes the pose itself (the precision the achievement asks for).
    progress_cap: float = 0.93
    #: Below this fitted phase (share of the way along the movement) the precision grade says no more than the share
    #: of the range (the pose needs the pose *and* the path). Pose entry then happens at 70-90 % of the range for small
    #: and large movements alike, where the absolute tolerance alone let 60 % of a small movement (a neck tilt) count
    #: as the pose.
    enter_phase: float = 0.75
    release: float = 0.30  #: largest achievement at which the visitor still counts as near a leg's baseline
    arm_phase: float = 0.35  #: largest smoothed phase at which the visitor counts as near a leg's baseline (arming)
    return_arm_phase: float = 0.5  #: the same for a return leg whose predecessor reached ``return_from_reach``
    #: a return leg arms only after the leg it returns from reached this much (its sustained live peak)
    return_from_reach: float = 0.30
    skip_unarmed_s: float = 3.0  #: a leg whose goal is already met but that never armed is closed (no credit) after this
    hold_time_scale: float = 1.0  #: multiplies every required hold time (admin setting)
    # ---- timeouts
    move_timeout_s: float = 12.0  #: shortest timeout of a move leg
    move_timeout_factor: float = 4.0  #: ... or this many times its nominal duration, whichever is longer
    hold_timeout_factor: float = 2.0  #: timeout of a hold leg = this many times the required time ...
    hold_timeout_extra_s: float = 12.0  #: ... plus this
    max_dt_s: float = 0.5  #: longest frame interval integrated at once (a stalled pipeline must not jump the clocks)
    #: A landmark the pose network stops reporting is kept at its last reported position for this long (with a
    #: larger sigma), as a tracker does: a drop-out of a frame or two is not "cannot see". Hiding a limb for longer
    #: is seen as hidden; holding a stale position this briefly gains nothing.
    landmark_hold_s: float = 0.25
    landmark_hold_sigma: float = 1.5  #: the sigma of a held landmark is multiplied by this
    # ---- results
    #: Window of the sustained-peak rule, applied after a low-pass of ``reach_tau_s``: together they ask for about the
    #: 0.2 s of R3's sustained peak, without the dependence of a minimum of raw samples on their number (frame rate).
    reach_window_s: float = 0.1
    reach_tau_s: float = 0.1
    rep_min_reach: float = 0.5  #: reach every leg needs for its repetition to count
    rep_min_duration_s: float = 0.4  #: duration every leg needs for its repetition to count
    tempo_fast_ratio: float = 0.35  #: a move faster than this share of its nominal duration is "too fast"
    tempo_log_sigma: float = 0.5  #: width of the log-normal tempo penalty (R3 8.6)
    tempo_lo: float = 0.25  #: the movement time is measured between these two phases ...
    tempo_hi: float = 0.75  #: ... and scaled to the whole leg
    form_min_phase: float = 0.10  #: forward phase needed before the phase-weighted form is used
    steady_tau_s: float = 0.25  #: time constant of the landmark-speed estimate
    steady_v0: float = 0.10  #: statures / s at which steadiness has fallen to 1/e
    steady_jitter_share: float = 0.5  #: share of the reported localisation noise treated as frame-to-frame jitter
    steady_weight: float = 0.15  #: share of a hold score that depends on steadiness (R3 8.5)
    steady_skip_s: float = 0.5  #: in-pose time ignored by the steadiness statistic (arriving in the pose is motion)
    #: Oscillation (a hold is static): the lower median, over the seconds of the hold spent in the pose, of how far along
    #: the movement the visitor travelled within each second (range of the fitted phase). A steady hold moves < 0.1 of
    #: the range per second (noise); a bounce of 30 % of the range moves 0.3, of 50 % 0.5. The hold score is multiplied
    #: by exp(-((range - osc_free) / osc_scale)^2 / 2) and a hold that bounced (factor below ``osc_count``) does not
    #: count a repetition. A single dip is not judged here (it costs drained credit and its level instead): a hold that
    #: fell ``osc_free`` below the furthest point it held only once leaves the seconds of that dip out, and at least two
    #: seconds must be left (a 2 s hold with one 0.6 s dip scored 0.662 and failed when the median of its two windows
    #: was taken).
    osc_window_s: float = 1.0
    osc_free: float = 0.10
    osc_scale: float = 0.15
    osc_count: float = 0.5
    # ---- coverage the plan expects (the view planner's nominal visitor: posekiosk.posekit.viewplan.ViewParams)
    ref_distance_m: float = 2.5  #: distance of the reference observation
    ref_noise_frac: float = 0.007  #: its landmark noise as a share of the visitor's image height
    # ---- events and cues
    lost_after_s: float = 0.4  #: no observation for this long raises ``lost``
    cannot_see_after_s: float = 0.4  #: closed coverage gate for this long raises ``cannot_see``
    cue_progress: float = 0.05  #: forward phase that counts as "the visitor is getting on with it" ...
    cue_settle_s: float = 0.5  #: ... form corrections are only considered when there was none for this long
    # ---- range adaptation (off by default: a duel compares absolute scores)
    adapt_range: bool = False
    # ---- parameters of the layers below
    match: MatchParams = field(default_factory=MatchParams)
    grade: GradeParams = field(default_factory=GradeParams)
    cues: CueParams = field(default_factory=CueParams)
    adapt: AdaptParams = field(default_factory=AdaptParams)


# --------------------------------------------------------------------------------------------------------------- results
@dataclass(slots=True)
class LegResult:
    """Outcome of one leg of one repetition."""

    rep: int  #: repetition (cycle) index, 0-based
    index: int  #: index of the leg inside the cycle
    kind: str  #: ``move`` | ``hold``
    side: str  #: ``none`` | ``left`` | ``right``
    start: str  #: key of the baseline pose
    goal: str  #: key of the goal pose
    weight: float  #: share in the repetition score
    returning: bool
    completed: bool  #: reached its goal / hold time (False = closed by the timeout)
    timed_out: bool
    duration_s: float  #: from the leg becoming current to its end
    reach: float  #: sustained peak of gate x achievement (progress credit included), 0..1
    form: float  #: compliance x on-path fit over forward phase increments (hold: time average in pose), 0..1
    quality: float  #: hold: best mean live score over a stretch of the required length; move: equals ``reach``
    hold_completion: float  #: min(1, peak credit / required seconds); 1 for a move leg
    steadiness: float  #: exp(-(v_rms / v0)^2) while in pose; 1 for a move leg
    tempo: float  #: 1 unless the movement was too fast
    travel_s: float  #: measured movement time scaled to the whole leg (move legs; 0 when not measured)
    credit_s: float  #: peak hold credit in seconds
    score: float  #: leg score 0..1 against the personal goal (the goal itself unless range adaptation is in force)
    alpha: float = 1.0  #: range factor in force for this leg (1 = the authored goal)
    reach_abs: float = 0.0  #: ``reach`` against the authored goal
    quality_abs: float = 0.0  #: ``quality`` against the authored goal
    score_abs: float = 0.0  #: leg score against the authored goal
    attempt_s: float = 0.0  #: hold: seconds the hold was credited at all (in pose or at the partial rate); 0 for a move
    #: sustained peak of the live score (the same low-pass and window as ``reach``, of gate x compliance x achievement
    #: incl. the progress credit): a move leg's ``reach x form`` is credited up to it, and a return leg is worth the
    #: share of the pose it returns from that the leg leading there showed this way
    live_peak: float = 0.0
    live_peak_abs: float = 0.0  #: ``live_peak`` against the authored goal
    #: hold: seconds credited *in the pose* (bridged gaps and the time in the pose at the end of the move leg that led
    #: into it included); a repetition counts only when it is at least ``hold_count_share`` of the required time
    held_s: float = 0.0
    #: share of the leg's credit kept for where it started from: a leg that goes back over the movement before it
    #: (a return, or a chained leg back to an earlier pose) is worth the share of the pose it returns from - the level
    #: of the hold (or the live peak of the move) that led there; 1 otherwise
    from_share: float = 1.0
    #: hold: 1 for a static hold, falling with the median per-second travel along the movement while in the pose (a
    #: bounce); multiplies the hold score, and a hold below ``RunnerParams.osc_count`` does not count a repetition
    stillness: float = 1.0
    #: seconds the visitor was seen but the leg was not measured because they stood outside its facing range (a side
    #: planned with a facing of its own, the turn allowance excluded): what was not measured is not a 0 the visitor
    #: earned - ``ExerciseSummary.off_facing_sides`` says so
    off_facing_s: float = 0.0


@dataclass(slots=True)
class RepResult:
    """Outcome of one cycle."""

    index: int  #: cycle index, 0-based
    counted: bool  #: every leg completed in order with enough reach and duration
    score: float  #: weighted mean of the leg scores, 0..1
    score_abs: float  #: the same against the authored goals
    duration_s: float
    legs: list[LegResult] = field(default_factory=list)


@dataclass(slots=True)
class ExerciseSummary:
    """Result of an exercise so far (final once ``done``)."""

    exercise_id: str
    done: bool
    score: float  #: 0..1 over the required repetitions, personal goals; legs not performed count 0
    score_abs: float  #: the same against the authored goals (equal to ``score`` without range adaptation)
    passed: bool  #: ``score >= exercise.pass_score`` and at least one repetition counted
    reps_counted: int
    reps_total: int
    alternating: bool  #: the cycle has both left and right legs, combined by the harmonic mean
    side_scores: dict[str, float] = field(default_factory=dict)  #: weighted mean leg score per side present in the cycle
    side_scores_abs: dict[str, float] = field(default_factory=dict)
    #: (left - right) / max(left, right); 0 when not alternating; None when the sides cannot be told apart
    asymmetry: float | None = 0.0
    alphas: dict[str, float] = field(default_factory=dict)  #: range factors in force, keyed ``"start>goal"``
    duration_s: float = 0.0
    reps: list[RepResult] = field(default_factory=list)  #: finished cycles
    open_legs: list[LegResult] = field(default_factory=list)  #: closed legs of the cycle in progress
    #: False when the compiler found the sides cannot be told apart: no per-side results (``side_scores`` empty,
    #: ``asymmetry`` None), a mirror performance counts for the side asked for, plain weighted mean over all legs.
    sides_distinguishable: bool = True
    #: Sides that were mostly not measured because the visitor did not face the side's own planned facing (a plan
    #: that turns the visitor between the sides): their legs were withheld with the turn cue for at least half of
    #: their time. Their low score means "not turned", not "not done" - say so instead of showing a plain 0.
    off_facing_sides: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Plain-data form (JSON-serialisable) for the engine protocol and the result store."""
        return asdict(self)


@dataclass(slots=True)
class RunnerState:
    """Everything a UI needs about one player in one frame.

    Scalar field names match the ``runners`` entry of the engine protocol (``posekiosk.core.protocol.FRAME_FIELDS``).
    All per-frame measurements describe the leg that was evaluated in this frame; when that leg closes in the same
    frame the events say so and the next frame reports the next leg.
    """

    t_s: float
    exercise_id: str
    leg: int  #: index of the current leg inside the cycle
    leg_count: int  #: legs per cycle
    kind: str  #: ``move`` | ``hold``
    side: str  #: ``none`` | ``left`` | ``right``
    goal: str  #: key of the goal pose of the current leg
    rep: int  #: index of the current repetition (cycle), 0-based
    reps: int  #: repetitions counted so far
    reps_total: int  #: repetitions required
    phase: float  #: fitted position along the leg's path: 0 baseline, 1 goal, a little above 1 when overshooting
    score: float  #: live score 0..1 (0 until the leg is armed, and while the frame is not a measurement)
    score_abs: float  #: live score against the authored goal (equals ``score`` without range adaptation)
    achievement: float  #: 0..1 (the goal grade's, before the progress credit)
    compliance: float  #: compliance_min..1
    coverage: float  #: 0..1 share of the active weight that was measured
    can_see: bool  #: False when there is no observation or the coverage gate is less than half open
    visible: bool  #: False when there was no observation in this frame
    in_pose: bool  #: debounced "the visitor is in the goal pose"
    armed: bool  #: the leg may count (the visitor has been seen near its baseline)
    hold_s: float  #: hold credit in seconds (0 for a move leg)
    hold_need_s: float  #: required hold seconds (0 for a move leg)
    leg_time_s: float  #: time spent on the current leg (turn allowance excluded)
    leg_timeout_s: float  #: value of ``leg_time_s`` at which the current leg is closed
    heading: float  #: fitted heading (rad), smoothed; 0 = facing the kiosk
    facing_ok: bool  #: the heading lies inside the current leg's acceptable facing range
    alpha: float  #: range factor in force for the current leg (1 = the authored goal)
    ghost_xy: np.ndarray  #: float32[NUM_LANDMARKS, 2] personalised goal pose projected at the fitted heading
    ghost_depth: np.ndarray  #: float32[NUM_LANDMARKS] camera depth of the ghost landmarks
    #: Per-segment colouring, relative to the goal (to the on-target sample nearest to the visitor once they are
    #: past the goal): float32[NUM_SEGMENTS] closeness 0..1 (meaningful where ``seg_active``), bool[NUM_SEGMENTS]
    #: segments the leg asks to move, float32[NUM_SEGMENTS] residual beyond the dead-band in tolerance units.
    seg_closeness: np.ndarray
    seg_active: np.ndarray
    seg_z: np.ndarray
    rel_closeness: np.ndarray  #: float32[R] the same three for the goal pose's relations
    rel_active: np.ndarray  #: bool[R]
    rel_z: np.ndarray  #: float32[R]
    cues: list[Cue] = field(default_factory=list)  #: at most two stable corrections, the first is the more important
    events: list[str] = field(default_factory=list)  #: ``EVENT_*`` raised in this frame
    done: bool = False  #: the exercise is over
    leg_result: LegResult | None = None  #: the leg that closed in this frame
    rep_result: RepResult | None = None  #: the cycle that ended in this frame (counted or not)
    facing_target: float = 0.0  #: planned heading (rad) of the current leg; 0 = facing the kiosk
    turning: bool = False  #: the turn allowance is in force: leg clock and hold credit wait for the visitor to turn
    #: Hold credit rate in this frame (s/s): 1 holding the pose, 0..1 partial, 0 frozen or confirming, < 0 draining.
    hold_rate: float = 0.0
    #: The coverage gate is open enough to measure, the measured part is in the pose, and only the gate holds the
    #: score below ``theta_in``: part of what the leg moves is not seen (frozen, never drained; a visibility cue says
    #: why).
    view_limited: bool = False

    def to_fields(self) -> dict[str, object]:
        """Scalar part in the engine protocol's field names (arrays travel separately, see :meth:`arrays`)."""
        return {
            "exercise_id": self.exercise_id, "leg": self.leg, "leg_count": self.leg_count, "kind": self.kind,
            "side": self.side, "goal": self.goal, "phase": self.phase, "score": self.score, "score_abs": self.score_abs,
            "achievement": self.achievement, "compliance": self.compliance, "coverage": self.coverage,
            "can_see": self.can_see, "visible": self.visible, "in_pose": self.in_pose, "armed": self.armed,
            "hold_s": self.hold_s, "hold_need_s": self.hold_need_s, "rep": self.rep, "reps": self.reps,
            "reps_total": self.reps_total, "heading": self.heading, "facing_ok": self.facing_ok, "alpha": self.alpha,
            "done": self.done, "events": list(self.events), "cues": [c.to_dict() for c in self.cues],
            "facing_target": self.facing_target, "turning": self.turning, "hold_rate": self.hold_rate,
            "view_limited": self.view_limited, "leg_time_s": self.leg_time_s, "leg_timeout_s": self.leg_timeout_s,
        }

    def arrays(self) -> dict[str, np.ndarray]:
        """Array part in the engine protocol's names (``seg_active`` as uint8)."""
        return {
            "ghost_xy": self.ghost_xy, "ghost_depth": self.ghost_depth, "seg_closeness": self.seg_closeness,
            "seg_active": self.seg_active.astype(np.uint8), "seg_z": self.seg_z,
        }


# ------------------------------------------------------------------------------------------------------------- internals
@dataclass(slots=True)
class _LegCache:
    """Personalised path of one (start, goal) pose pair for one body scale, range factor and planned facing."""

    alpha: float
    u: np.ndarray  #: float32[T] phase of each sample (1 = personal goal)
    u_list: list[float]
    targets: np.ndarray  #: float32[T, L, 3]
    baseline: np.ndarray  #: float32[L, 3]
    goal_b: np.ndarray  #: float32[L, 3] the personal goal
    spec: TargetSpec
    leg: LegSpec  #: baseline -> personal goal
    leg_abs: LegSpec  #: baseline -> authored goal (the same object when alpha == 1)
    i_goal: int
    i_abs: int
    beyond: tuple[int, ...]  #: samples past the personal goal that still count as on target
    abs_beyond: tuple[int, ...]  #: samples past the authored goal that still count as on target
    inv_tau: np.ndarray  #: float32[S]
    rel_inv_fall: np.ndarray  #: float32[R]
    importance: np.ndarray  #: float32[S]
    facing: float = 0.0  #: planned heading (rad) the path was built for (heading prior and coverage reference)
    moves: bool = True  #: the leg asks at least one element to move (else there is no baseline to be near)


@dataclass(slots=True)
class _LegRun:
    """Mutable state of the leg in progress."""

    plan: LegPlan
    index: int
    rep: int
    t_start: float
    timeout: float
    need: float
    armed: bool = False
    can_arm: bool = True  # False for a return leg whose predecessor reached nothing
    arm_phase: float = 0.35  # largest smoothed phase at which this leg may arm
    from_share: float = 1.0  # return leg: share of the pose it returns from that was reached (its credit factor)
    from_share_abs: float = 1.0
    arm_s: float = 0.0  # how long the visitor has been seen near the baseline without lasting contrary evidence
    contra_s: float = 0.0  # how long the measurements have contradicted "near the baseline" in a row
    in_pose: bool = False
    prev_open: bool = False
    prev_above: bool = False
    prev_below: bool = False
    enter_s: float = 0.0
    out_s: float = 0.0
    blind_s: float = 0.0
    skip_s: float = 0.0  # time the goal has been met while the leg is not armed
    credit: float = 0.0
    credit_max: float = 0.0
    rate: float = 0.0  # hold credit rate of the last frame
    reach: float = 0.0
    reach_abs: float = 0.0
    live_peak: float = 0.0  # sustained peak of the live score (bounds a move leg's credit)
    live_peak_abs: float = 0.0
    ema: float | None = None  # low-passed seen achievement (None = no counted sample yet)
    ema_abs: float = 0.0
    ema_live: float = 0.0  # low-passed live score
    ema_live_abs: float = 0.0
    window: deque = field(default_factory=deque)  # (t, low-passed achievement, absolute, live score, absolute)
    u: float | None = None  # smoothed phase
    u_max: float = 0.0  # furthest phase reached (forward increments are measured against it)
    form_num: float = 0.0  # phase-weighted
    form_den: float = 0.0
    form_t_num: float = 0.0  # time-weighted over armed, measured frames
    form_t_den: float = 0.0
    form_p_num: float = 0.0  # time-weighted while in pose
    form_p_den: float = 0.0
    form_a_num: float = 0.0  # time-weighted while the hold is credited at all
    form_a_den: float = 0.0
    pose_s: float = 0.0  # hold: time in the pose (steadiness statistics)
    held_pose_s: float = 0.0  # hold: time credited in the pose (bridged gaps and the carried arrival included)
    attempt_s: float = 0.0  # hold: time credited at all
    begun: bool = False  # hold: credit has begun - from here every measured frame counts toward the hold's level
    pending_s: float = 0.0  # hold: unmeasured time since the last measurement (bridged if the visitor is still in pose)
    last_s: float = 0.0  # live score of the last measured frame (and its absolute twin)
    last_s_abs: float = 0.0
    pose_since: float | None = None  # when the current stay in the pose began (its confirmation included)
    #: (start, dt, s, s_abs) of the frame intervals in the pose not credited yet: a move leg's stay, a hold's until the
    #: visitor has arrived (the part after the arrival is credited at the levels it was held at)
    pose_frames: list = field(default_factory=list)
    #: hold: the visitor has arrived - in the pose and no forward step of the raw phase for ``t_enter_s`` (their
    #: movement has ended); hold credit in the pose runs from then, counted back to that last step (``t_raw``)
    settled: bool = False
    held: deque = field(default_factory=deque)  # hold: (dt, s dt, s_abs dt) of the measured frames, last ``need`` s
    held_t: float = 0.0  # ... and their running sums
    held_s: float = 0.0
    held_abs: float = 0.0
    held_best: float = 0.0  # best mean live score over ``need`` seconds of measured time
    held_best_abs: float = 0.0
    v2_sum: float = 0.0
    v2_s: float = 0.0
    osc_t: float = 0.0  # hold: in-pose time in the current oscillation window ...
    osc_t0: float = 0.0  # ... when it began ...
    osc_lo: float = math.inf  # ... and the lowest / highest phase in it
    osc_hi: float = -math.inf
    osc_ranges: list = field(default_factory=list)  # (start, end, phase range) of every full window
    osc_ref: float = -math.inf  # hold: the furthest phase held in the pose (dips are measured from it)
    dips: list = field(default_factory=list)  # hold: [start, end] of every dip (end inf while it lasts)
    t_low: float | None = None  # last time the phase was at or below the lower tempo mark
    t_high: float | None = None  # first time after that it reached the upper mark
    t_in: float | None = None  # when the pose was entered (move legs wait for the reach to peak)
    t_reach: float = 0.0  # last time the sustained reach grew
    u_mark: float = 0.0  # phase at the last forward progress worth the name
    t_mark: float = 0.0  # ... and when that was
    raw_mark: float | None = None  # the same for the raw fitted phase (no smoothing lag): where the movement ended ...
    t_raw: float = 0.0  # ... and when (the arrival a hold is counted back to)
    raw_recent: deque = field(default_factory=deque)  # (t, raw phase) of the last three fits (their median steps)
    pause_s: float = 0.0  # time the leg clock stood still (turn allowance)
    turning: bool = False  # the turn allowance is in force
    turn_s: float = 0.0  # time spent turning
    off_facing_s: float = 0.0  # time seen but withheld because the visitor stood outside the leg's facing range
    mirror: bool = False  # the mirror path explained the last observation better (sides indistinguishable)


@dataclass(slots=True)
class _Frame:
    """What one matcher call established."""

    grid: GridMatch
    h: int
    cache: _LegCache  # the path the frame was graded on (the leg's own, or its mirror image)
    best: Grade  # the grade the live score comes from (goal, or a sample beyond it)
    g_abs: Grade  # the same against the authored goal
    near: Grade  # grade of the on-target sample nearest to the visitor: reference of cues and per-segment colouring
    t_near: int
    u_fit: float | None
    f_path: float | None  # compliance x on-path fit at the fitted phase
    on_path: float  # on-path fit alone (1 inside the tunnel; 0 when the phase could not be fitted)
    off_path: float | None  # distance from the path in tolerance units (None when the phase could not be fitted)
    speed: float


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _heading_in_range(psi: float, lo: float, hi: float, tol: float) -> bool:
    span = hi - lo
    if span >= _TWO_PI - 1e-6:
        return True
    span %= _TWO_PI
    d = (psi - lo) % _TWO_PI
    return d <= span + tol or d >= _TWO_PI - tol


def _parabola(x0: float, x1: float, x2: float, y0: float, y1: float, y2: float) -> tuple[float, float, float]:
    """Newton coefficients ``(d01, a, x_vertex)`` of the parabola through three points (vertex NaN if not convex)."""
    d01 = (y1 - y0) / (x1 - x0)
    d12 = (y2 - y1) / (x2 - x1)
    a = (d12 - d01) / (x2 - x0)
    vertex = 0.5 * (x0 + x1) - d01 / (2.0 * a) if a > 1e-9 else math.nan
    return d01, a, vertex


def _mirror_partners(cycle: list[LegPlan]) -> dict[int, int]:
    """Leg index -> the corresponding leg of the other side (k-th left leg <-> k-th right leg, same kind)."""
    left = [i for i, lp in enumerate(cycle) if lp.side == "left"]
    right = [i for i, lp in enumerate(cycle) if lp.side == "right"]
    if len(left) != len(right):
        return {}
    out: dict[int, int] = {}
    for a, b in zip(left, right):
        if cycle[a].kind == cycle[b].kind and cycle[a].returning == cycle[b].returning:
            out[a], out[b] = b, a
    return out


# ---------------------------------------------------------------------------------------------------------------- runner
class ExerciseRunner:
    """Live evaluation of one compiled exercise for one player (docs/ARCHITECTURE.md section 9.4)."""

    def __init__(
        self,
        exercise: CompiledExercise,
        scale: BodyScale,
        camera: CameraModel,
        params: RunnerParams | None = None,
    ) -> None:
        """
        Args:
            exercise: the compiled exercise (poses, cycle of legs, repetitions, facing, pass mark).
            scale: the visitor's body scale; replace it later with :meth:`set_scale`.
            camera: the calibrated camera; replace it later with :meth:`set_camera`.
            params: tunable constants; defaults follow research note R3.
        """
        self.exercise: CompiledExercise = exercise
        self.params: RunnerParams = params or RunnerParams()
        p = self.params
        for plan in exercise.cycle:
            for key in (plan.start, plan.goal):
                if key not in exercise.poses:
                    raise ValueError(f"exercise {exercise.id!r}: leg refers to unknown pose {key!r}")
            if plan.kind not in ("move", "hold"):
                raise ValueError(f"exercise {exercise.id!r}: unknown leg kind {plan.kind!r}")
        self._camera: CameraModel = camera
        self._scale: BodyScale = scale.copy()
        self._win: np.ndarray = heading_grid(0.0, p.heading_window_deg, p.heading_step_deg)
        sweep = heading_grid(0.0, 180.0, p.sweep_step_deg)
        off = np.arctan2(np.sin(sweep), np.cos(sweep))
        self._far: np.ndarray = sweep[np.abs(off) > math.radians(p.heading_window_deg) + 1e-6]
        self._authored: dict[str, str] = authored_index(exercise.cues)
        self._cue_selector = CueSelector(p.cues)
        self._adapter = RangeAdapter(p.adapt)
        self._caches: dict[tuple[str, str, float], _LegCache] = {}
        self._personal: dict[str, np.ndarray] = {}  # the visitor's own version of adapted key poses (quaternions)
        self._alpha: dict[tuple[str, str], float] = {}
        self._places: dict[tuple[str, str], bool] = {}
        self._cache_builds = 0
        self._warned_bad_obs = False
        self._zero_seg = np.zeros(NUM_SEGMENTS, dtype=np.float32)
        #: sided leg -> its mirror-image leg, used when the compiler found the sides cannot be told apart
        self._partner: dict[int, int] = {} if exercise.sides_distinguishable else _mirror_partners(list(exercise.cycle))
        #: Legs measured only from their own facing: a side planned with a facing of its own (the plan turns the visitor
        #: between the sides) whose goal differs from its mirror image - from the other side's facing the camera cannot
        #: tell it from the other side. A leg back to a symmetric start pose (the return of a side lunge to the wide
        #: stance) asks for the same pose on both sides: it is measured wherever the visitor stands, and a visitor who
        #: already turns toward the next side's facing while coming back is not told to turn back.
        self._side_bound: list[bool] = [plan.facing is not None and not self._mirror_alike(plan.goal)
                                        for plan in exercise.cycle]
        self._init_state()
        if p.prebuild:
            self.warm_up()

    # ------------------------------------------------------------------ public control
    def reset(self) -> None:
        """Start the exercise again from its first leg (same visitor, scale and camera). Range factors are dropped."""
        if self._alpha:
            self._alpha.clear()
            self._personal.clear()
            self._caches.clear()
        self._adapter.reset()
        self._cue_selector.reset()
        self._init_state()

    def set_scale(self, scale: BodyScale) -> None:
        """Use another body scale. The path caches are rebuilt only if it differs noticeably from the current one."""
        if not self._scale_differs(scale):
            return
        self._scale = scale.copy()
        self._caches.clear()

    def set_camera(self, camera: CameraModel) -> None:
        """Use another camera model (after a calibration update). The next frame sweeps the heading again."""
        self._camera = camera
        self._caches.clear()  # the coverage the plan expects depends on the camera
        self._t_sweep = -math.inf
        self._poor = True
        self._slow_xy = None

    def warm_up(self) -> None:
        """Build the personalised path of every leg now, so that no frame pays for it later."""
        for plan in self.exercise.cycle:
            self._cache(plan)

    @property
    def done(self) -> bool:
        """True once the last required cycle has ended."""
        return self._done

    @property
    def cache_builds(self) -> int:
        """How many personalised leg paths have been built so far (diagnostics: it grows only when a leg is met for
        the first time, when the body scale or the camera changes, or when a range factor is applied)."""
        return self._cache_builds

    @property
    def scale(self) -> BodyScale:
        """The body scale in use (a private copy)."""
        return self._scale

    @property
    def camera(self) -> CameraModel:
        """The camera model in use."""
        return self._camera

    def leg_facing(self, plan: LegPlan) -> float:
        """Planned heading (rad) of a leg: its own, else the exercise's."""
        return float(self.exercise.facing if plan.facing is None else plan.facing)

    def leg_facing_range(self, plan: LegPlan) -> tuple[float, float]:
        """Acceptable heading interval (rad) of a leg: its own, else the exercise's."""
        rng = self.exercise.facing_range if plan.facing_range is None else plan.facing_range
        return float(rng[0]), float(rng[1])

    # ------------------------------------------------------------------ per frame
    def update(self, obs: Observation | None, root_w: np.ndarray | None, t_s: float) -> RunnerState:
        """Advance by one camera frame.

        Args:
            obs: the visitor's landmarks in this frame (derived midpoints filled), or ``None`` when the visitor was
                not detected.
            root_w: float32[3] floor point below the visitor's pelvis in the world frame (``None`` keeps the last one).
            t_s: time of the frame in seconds on a monotonic clock.
        """
        p = self.params
        t_s = float(t_s)
        dt = 0.0 if self._t_prev is None else min(max(t_s - self._t_prev, 0.0), p.max_dt_s)
        self._t_prev = t_s
        if self._t0 is None:
            self._t0 = t_s
        if root_w is not None:
            self._root = np.asarray(root_w, dtype=np.float32).reshape(3)
        if self._done:
            return self._idle_state(t_s)
        if self._run is None:
            self._start_leg(t_s, None, False)
        run = self._run
        assert run is not None
        plan = run.plan
        own = self._cache(plan)
        mirror = self._cache(self.exercise.cycle[self._partner[run.index]]) if run.index in self._partner else None
        events: list[str] = []
        if obs is not None and not bool(np.isfinite(obs.xy).all()):
            # A landmark without finite pixels is a landmark that was not observed; never let NaN reach the scores.
            if not self._warned_bad_obs:
                self._warned_bad_obs = True
                _LOG.warning("exercise %s: observation with non-finite landmarks; treating them as not observed", self.exercise.id)
            finite = np.isfinite(obs.xy).all(axis=1)
            obs = replace(obs, xy=np.where(finite[:, None], obs.xy, 0.0).astype(np.float32),
                          conf=np.where(finite, obs.conf, 0.0).astype(np.float32))
        if obs is not None:
            obs = self._hold_landmarks(obs, t_s)

        # ---- measure ------------------------------------------------------------------------------------------
        root = self._root
        frame = self._measure(obs, root, own, mirror, run, t_s, dt) if (obs is not None and root is not None) else None
        cache = frame.cache if frame is not None else own
        # Planned facings are camera-relative (what the camera sees of an on-axis visitor): a visitor standing to the
        # side faces the planned view when turned by the bearing toward the camera as well.
        bearing = view_bearing(root) if root is not None else 0.0
        facing = self.leg_facing(plan)
        lo, hi = self.leg_facing_range(plan)
        tol = math.radians(p.facing_tolerance_deg)
        facing_ok = _heading_in_range(self._heading_s - bearing, lo, hi, tol)
        side_bound = self._side_bound[run.index]
        n_legs = len(self.exercise.cycle)
        last = run.index == n_legs - 1 and run.rep >= int(self.exercise.repetitions) - 1
        if (not facing_ok and plan.facing is not None and not side_bound and not last
                and run.from_share >= p.return_from_reach):
            # Coming back to a symmetric start pose of a plan that turns the visitor between the sides, from a side
            # the visitor did: turning toward the next leg's facing already is fine (the coach announces the turn),
            # not a reason to turn back - anywhere on the way from this side's range to the next one's. (A visitor who
            # never turned to this side keeps the turn cue.)
            nxt = self.exercise.cycle[(run.index + 1) % n_legs]
            if nxt.facing is not None:
                n_lo, n_hi = self.leg_facing_range(nxt)
                a_lo, a_hi = min(lo, n_lo), max(hi, n_hi)  # the turn between the two ranges (the short way round)
                if a_hi - a_lo <= math.pi:
                    facing_ok = _heading_in_range(self._heading_s - bearing, a_lo, a_hi, tol)
                else:
                    facing_ok = _heading_in_range(self._heading_s - bearing, n_lo, n_hi, tol)
        # A side planned with a facing of its own (the plan turns the visitor between the sides) can only be told from
        # the other side from that facing: elsewhere the frame is not a measurement of it (withheld, with the turn cue,
        # ``can_see`` False).
        in_view = facing_ok or not side_bound
        view_limited = False
        if frame is not None:
            best: Grade | None = frame.best
            near: Grade | None = frame.near
            visible = True
            gate_open = frame.best.can_see
            # Progress credit: the share of the range completed (the grade's range ramp, exactly 0 at the baseline),
            # on the path, up to just below theta_in. It is the share of the *authored* range on both scales: range
            # adaptation decides what counts as being in the pose, partial credit is never measured against a goal
            # that was moved toward the visitor - otherwise a short range would be credited twice.
            cap = p.progress_cap * p.theta_in
            prog = min(frame.g_abs.progress, cap) * frame.on_path
            part = prog * frame.best.compliance  # the progress credit as a live score (before the gate)
            part_abs = prog * frame.g_abs.compliance
            if frame.best.critical_failed:
                part = min(part, p.grade.critical_cap)
            if frame.g_abs.critical_failed:
                part_abs = min(part_abs, p.grade.critical_cap)
            # Being in the pose takes the precision grade *and* the path: while the fitted phase says the visitor has
            # come less than enter_phase of the way, the precision grade says no more than the share of the range (an
            # absolute tolerance is a large share of a small movement: 60 % of a 30 degree tilt sits inside it, and
            # a sag to half of it would stay "in the pose").
            ach, ach_abs = frame.best.achievement, frame.g_abs.achievement
            ung, ung_abs = frame.best.ungated, frame.g_abs.ungated
            if frame.u_fit is not None and cache.moves:
                u_now = frame.u_fit if run.u is None else run.u + (1.0 - math.exp(-dt / max(p.phase_tau_s, 1e-3))) * (frame.u_fit - run.u)
                if u_now < p.enter_phase:
                    ach, ung = min(ach, prog), min(ung, part)
                if u_now < p.enter_phase * cache.u_list[cache.i_abs]:
                    ach_abs, ung_abs = min(ach_abs, prog), min(ung_abs, part_abs)
            ungated = max(ung, part)
            ungated_abs = max(ung_abs, part_abs)
            raw, raw_abs = frame.best.gate * ungated, frame.g_abs.gate * ungated_abs
            part, part_abs = frame.best.gate * part, frame.g_abs.gate * part_abs
            seen = frame.best.gate * max(ach, prog)  # what was seen to be achieved
            seen_abs = frame.g_abs.gate * max(ach_abs, prog)
            u_fit, f_path, speed = frame.u_fit, frame.f_path, frame.speed
            # (Only a research gate with a band, gate_lo < gate_hi, can hold a seen score below theta_in.)
            view_limited = gate_open and frame.best.gate < 1.0 - 1e-6 and ungated >= p.theta_in and raw < p.theta_in
            self._lost_s, self._lost = 0.0, False
            if gate_open:
                self._unseen_s = 0.0
                if self._unseen:
                    self._unseen = False
                    events.append(EVENT_CAN_SEE)
            else:
                self._unseen_s += dt
                if not self._unseen and self._unseen_s >= p.cannot_see_after_s:
                    self._unseen = True
                    events.append(EVENT_CANNOT_SEE)
        else:
            best = near = None
            visible = gate_open = False
            raw = raw_abs = seen = seen_abs = speed = part = part_abs = 0.0
            u_fit = f_path = None
            self._poor = True
            self._lost_s += dt
            if not self._lost and self._lost_s >= p.lost_after_s:
                self._lost = True
                events.append(EVENT_LOST)
        measured = gate_open and not view_limited and in_view  # a full measurement: the automaton may move on it

        # ---- turn allowance -----------------------------------------------------------------------------------
        if run.turning:
            if facing_ok or run.turn_s >= p.turn_allowance_s - 1e-9:
                run.turning = False
            else:
                run.turn_s += dt
                run.pause_s += dt
        if frame is not None and not in_view and not run.turning:
            run.off_facing_s += dt  # seen, but not from the facing this side is measured from

        # ---- phase, form, tempo marks -------------------------------------------------------------------------
        if u_fit is not None:
            if run.u is None:
                run.u = run.u_max = run.u_mark = u_fit
            else:
                run.u += (1.0 - math.exp(-dt / max(p.phase_tau_s, 1e-3))) * (u_fit - run.u)
            # Forward steps of the raw phase (a median of the last three fits, so that a single noisy fit is not a
            # step; it lags one frame): the last one is where the visitor's own movement ended.
            run.raw_recent.append((t_s, u_fit))
            if len(run.raw_recent) > 3:
                run.raw_recent.popleft()
            t_med, u_med = sorted(run.raw_recent, key=lambda x: x[1])[len(run.raw_recent) // 2]
            if (run.raw_mark is None or u_med >= run.raw_mark + p.cue_progress
                    or u_med < run.raw_mark - 3.0 * p.cue_progress):
                run.raw_mark, run.t_raw = u_med, t_med
        if run.u is not None:
            if run.u >= run.u_mark + p.cue_progress:  # still getting on with it: no form corrections yet
                run.u_mark, run.t_mark = run.u, t_s
            elif run.u < run.u_mark - 3.0 * p.cue_progress:  # fell back clearly: progress is measured from here again
                run.u_mark = run.u
            if plan.kind == "move":  # movement time between two phase marks (only a real passage through both counts)
                if run.u <= p.tempo_lo:
                    run.t_low, run.t_high = t_s, None
                elif run.u >= p.tempo_hi and run.t_high is None and run.t_low is not None:
                    run.t_high = t_s

        # ---- range adaptation (first repetition only, never on the way back) -----------------------------------
        if p.adapt_range and visible and run.u is not None and run.rep == 0 and not plan.returning and not run.mirror:
            pair = (plan.start, plan.goal)
            if pair not in self._alpha:
                proposed = self._adapter.observe(pair, run.u, speed, t_s, measured=measured)
                if proposed is not None and proposed < 1.0 - 1e-3:
                    self._apply_alpha(pair, proposed, run)

        # ---- arming and the credited live score ---------------------------------------------------------------
        if measured and frame is not None:
            near_start = (run.u is not None and frame.off_path is not None and run.u <= run.arm_phase
                          and frame.off_path <= p.tunnel)
            # Evidence and contrary evidence are debounced alike: measured time near the start accumulates (a dropped
            # frame in between does not restart it), and only contrary measurements lasting t_enter_s reset it - one
            # noisy frame can neither arm a leg nor disarm its timer.
            if near_start:
                run.arm_s += dt
                run.contra_s = 0.0
            else:
                run.contra_s += dt
                if run.contra_s >= p.t_enter_s - 1e-9:
                    run.arm_s = 0.0
            if not run.armed and run.can_arm and near_start and run.arm_s >= p.t_enter_s - 1e-9:
                run.armed = True
            # The goal is met although the leg never armed: nothing to wait for, nothing to credit.
            run.skip_s = run.skip_s + dt if (not run.armed and raw >= p.theta_in and not run.turning) else 0.0
        live = gate_open and run.armed and in_view  # the live score is shown (view-limited frames included) ...
        counts = measured and run.armed  # ... the automaton and the results move on full measurements only
        s = raw if live else 0.0
        s_abs = raw_abs if live else 0.0

        # ---- sustained peaks of the reach and of the live score: low-pass, then the minimum over the window -----
        if counts:
            if run.ema is None:
                run.ema, run.ema_abs, run.ema_live, run.ema_live_abs = seen, seen_abs, s, s_abs
            else:
                g = 1.0 - math.exp(-dt / max(p.reach_tau_s, 1e-3))
                run.ema += g * (seen - run.ema)
                run.ema_abs += g * (seen_abs - run.ema_abs)
                run.ema_live += g * (s - run.ema_live)
                run.ema_live_abs += g * (s_abs - run.ema_live_abs)
            self._push_reach(run, t_s, run.ema, run.ema_abs, run.ema_live, run.ema_live_abs)
        elif measured:  # seen, but the leg does not count yet: nothing has been achieved on it
            run.ema = None
            self._push_reach(run, t_s, 0.0, 0.0, 0.0, 0.0)

        # ---- form over forward phase increments ---------------------------------------------------------------
        if counts and f_path is not None and run.u is not None:
            du = run.u - run.u_max
            if du > 0.0:
                run.form_num += f_path * du
                run.form_den += du
            run.form_t_num += f_path * dt
            run.form_t_den += dt
        if run.u is not None and run.u > run.u_max:
            run.u_max = run.u

        # ---- hysteresis flag and hold credit ------------------------------------------------------------------
        hold = plan.kind == "hold"
        rate = 0.0
        if run.turning:
            pass  # waiting for the visitor to turn: neither the flag nor the credit moves
        elif measured:
            gap = run.pending_s
            run.blind_s = run.pending_s = 0.0
            above = s >= p.theta_in
            below = s < p.theta_out
            was_in = run.in_pose
            step = dt if run.prev_open else 0.0
            run.enter_s = (run.enter_s + step if run.prev_above else 0.0) if above else 0.0
            run.out_s = (run.out_s + step if run.prev_below else 0.0) if below else 0.0
            run.prev_above, run.prev_below = above, below
            if not run.in_pose and above and run.enter_s >= p.t_enter_s - 1e-9:
                run.in_pose = True
                run.pose_since = t_s - run.enter_s  # the confirmation was spent in the pose as well
            elif run.in_pose and below and run.out_s >= p.t_grace_s - 1e-9:
                run.in_pose = False
                run.pose_since = None
            if not run.in_pose:
                run.pose_frames = []
            elif not was_in:  # the confirmation before this frame was spent in the pose as well
                run.pose_frames = [(t_s - run.enter_s, run.enter_s - dt, s, s_abs)] if run.enter_s > dt else []
            if hold:
                # The hold begins when the visitor arrives in the pose: in it, and no forward step of the phase for
                # t_enter_s (their movement has ended) - counted back to that last step, the time in the pose a visitor
                # counting the seconds counts. (The pose is entered at 70-90 % of the path, while the visitor is still
                # on the way: counted from the entry a 1 s hold closed 0.1 s after the visitor got there.)
                if run.in_pose and not below and not run.settled and t_s - run.t_raw >= p.t_enter_s - 1e-9:
                    run.settled = True
                    since = max(run.t_raw, run.pose_since if run.pose_since is not None else t_s)
                    room = max(run.need - run.credit, 0.0)
                    for f_t, f_dt, f_s, f_abs in run.pose_frames:  # the frames in the pose since the arrival
                        part = min(f_t + f_dt - max(f_t, since), room)
                        if part <= 1e-9:
                            continue
                        room -= part
                        run.credit += part
                        run.held_pose_s += part
                        run.attempt_s += part
                        run.begun = True
                        self._hold_level(run, part, f_s, f_abs)
                # A short gap in the measurement between two frames in the pose was spent in the pose: bridge it.
                if 0.0 < gap <= p.t_bridge_s + 1e-9 and was_in and run.in_pose and not below and run.settled:
                    run.credit += gap
                    run.held_pose_s += gap
                    run.attempt_s += gap
                    run.begun = True  # credited time in the pose: the hold has begun
                    self._hold_level(run, gap, min(s, run.last_s), min(s_abs, run.last_s_abs))
                # In the pose a hold is credited at the live score (precision); out of it, for the share of the range
                # it holds: the progress credit - judged against the authored goal and only on the path (a different
                # pose that shares features with the goal, such as the other side, is not partial progress).
                level, level_abs = s, s_abs
                if run.in_pose:
                    # (still arriving: neither earns nor costs - credited back to the last step once settled)
                    rate = -p.kappa if below else (1.0 if run.settled else 0.0)
                elif not above:  # (an entry being confirmed neither earns nor costs)
                    level, level_abs = (part, part_abs) if run.armed else (0.0, 0.0)
                    w = (level_abs - p.partial_floor) / max(p.theta_in - p.partial_floor, 1e-6)
                    rate = min(w, 1.0) if w > 0.0 else -p.kappa
                    if w <= 0.0:  # at or below the partial floor a pose out of the pose holds nothing
                        level, level_abs = 0.0, 0.0
                # The hold's level is taken over its required length of measured time from the moment it begins to be
                # credited: in the pose (dips included) the live score, out of it the share of the range it holds on
                # the path - a dip counts at the level it dipped to (as well as costing drained credit), a sag or a
                # bounce is held at the level it is held at, and the approach before credit begins does not count. A
                # pose that earns no credit - short of the authored range, or off the path - never begins a hold.
                if rate > 0.0 or (above and not run.in_pose):
                    run.begun = True
                if run.begun:
                    self._hold_level(run, dt, level, level_abs)
                if rate > 0.0:
                    run.attempt_s += dt
                    if f_path is not None:
                        run.form_a_num += f_path * dt
                        run.form_a_den += dt
                if run.u is not None and (run.in_pose or run.dips):
                    # Dips: stretches where the phase falls more than osc_free below the furthest point held in the
                    # pose (a sag, a dip, a departure from the pose). One is a dip, judged by its level and its drained
                    # credit; repeated ones are a bounce, judged by the stillness as well.
                    if run.in_pose:
                        run.osc_ref = max(run.osc_ref, run.u)
                    low = run.u < run.osc_ref - p.osc_free
                    if low and (not run.dips or run.dips[-1][1] < math.inf):
                        run.dips.append([t_s - dt, math.inf])
                    elif not low and run.dips and run.dips[-1][1] == math.inf and run.u >= run.osc_ref - 0.5 * p.osc_free:
                        run.dips[-1][1] = t_s
                if run.in_pose and run.u is not None:  # (dips included: a bounce dips again and again)
                    if run.osc_t <= 0.0:
                        run.osc_t0 = t_s - dt
                    run.osc_t += dt
                    run.osc_lo, run.osc_hi = min(run.osc_lo, run.u), max(run.osc_hi, run.u)
                    if run.osc_t >= p.osc_window_s - 1e-9:
                        run.osc_ranges.append((run.osc_t0, t_s, run.osc_hi - run.osc_lo))
                        run.osc_t, run.osc_lo, run.osc_hi = 0.0, math.inf, -math.inf
                elif was_in and not run.in_pose:
                    run.osc_t, run.osc_lo, run.osc_hi = 0.0, math.inf, -math.inf  # a window never spans an exit
                if run.in_pose and not below:
                    run.pose_s += dt
                    if run.settled:
                        run.held_pose_s += dt
                    if run.pose_s >= p.steady_skip_s:
                        run.v2_sum += speed * speed * dt
                        run.v2_s += dt
                    if f_path is not None:
                        run.form_p_num += f_path * dt
                        run.form_p_den += dt
            if run.in_pose and not below and not (hold and run.settled):
                run.pose_frames.append((t_s - dt, dt, s, s_abs))  # in the pose, not credited yet (the arrival)
            run.last_s, run.last_s_abs = s, s_abs
        else:  # not a full measurement: freeze, and treat a long gap as out of pose
            run.blind_s += dt
            run.pending_s += dt
            if run.blind_s > p.t_freeze_s:
                run.in_pose = False
                run.enter_s = run.out_s = 0.0
                run.prev_above = run.prev_below = False
                run.pose_since = None
                run.pose_frames = []
                run.osc_t, run.osc_lo, run.osc_hi = 0.0, math.inf, -math.inf  # a window never spans a long gap
                if hold:
                    rate = -p.kappa
        if hold and rate != 0.0:
            run.credit = max(0.0, run.credit + rate * dt)
        run.rate = rate
        run.prev_open = measured
        if run.credit > run.credit_max:
            run.credit_max = run.credit

        # ---- heading / facing / ghost / cues ------------------------------------------------------------------
        facing_error = 0.0 if facing_ok else _wrap(facing + bearing - self._heading_s)
        if run.turning:  # one message while turning: where to turn
            candidates = [facing_cue(facing_error, p.cues)] if facing_error != 0.0 else []
            for c in candidates:
                c.authored = match_authored(c, self._authored)
        elif frame is not None:
            candidates = cue_candidates(
                frame.grid, frame.t_near, frame.h, frame.near, cache.spec, cache.targets[frame.t_near], self._camera,
                obs, float(frame.grid.headings[frame.h]), facing_error=facing_error, importance=cache.importance,
                params=p.cues, grade_params=p.grade, authored=self._authored,
                form=(t_s - run.t_mark) >= p.cue_settle_s, root_w=root, view_limited=view_limited,
            )
        else:
            nudge = lost_cue(p.cues)
            nudge.authored = match_authored(nudge, self._authored)
            candidates = [nudge]
        cues = self._cue_selector.select(candidates, t_s)
        if root is not None:
            world = cache.goal_b @ rot_y(self._heading_s).T + root
            self._ghost_xy, self._ghost_depth = self._camera.project(world)

        n_rel = len(cache.spec.relations)
        if near is not None:
            self._seg_active = near.active
        state = RunnerState(
            t_s=t_s, exercise_id=self.exercise.id, leg=run.index, leg_count=len(self.exercise.cycle), kind=plan.kind,
            side=plan.side, goal=plan.goal, rep=run.rep, reps=self._reps_counted, reps_total=int(self.exercise.repetitions),
            phase=float(min(max(run.u, 0.0), cache.u_list[-1])) if run.u is not None else 0.0,
            score=float(s), score_abs=float(s_abs),
            achievement=float(best.achievement) if best is not None else 0.0,
            compliance=float(best.compliance) if best is not None else 0.0,
            coverage=float(best.coverage) if best is not None else 0.0,
            can_see=bool(gate_open and in_view), visible=visible, in_pose=run.in_pose, armed=run.armed,
            hold_s=float(min(run.credit, run.need)) if hold else 0.0, hold_need_s=float(run.need) if hold else 0.0,
            leg_time_s=t_s - run.t_start - run.pause_s, leg_timeout_s=run.timeout,
            heading=float(self._heading_s), facing_ok=bool(facing_ok), alpha=cache.alpha,
            ghost_xy=self._ghost_xy, ghost_depth=self._ghost_depth,
            seg_closeness=near.closeness if near is not None else self._zero_seg,
            seg_active=self._seg_active,
            seg_z=near.z if near is not None else self._zero_seg,
            rel_closeness=near.rel_closeness if near is not None else np.zeros(n_rel, dtype=np.float32),
            rel_active=near.rel_active if near is not None else np.zeros(n_rel, dtype=bool),
            rel_z=near.rel_z if near is not None else np.zeros(n_rel, dtype=np.float32),
            cues=cues, events=events, facing_target=_wrap(facing + bearing), turning=run.turning,
            hold_rate=float(rate) if hold else 0.0,
            view_limited=bool(view_limited),
        )

        # ---- leg automaton: completion, timeout, advance ------------------------------------------------------
        if hold:
            completed = run.credit >= run.need - 1e-9 and (run.need > 0.0 or run.in_pose)
        elif run.in_pose:  # entered: wait until the reach has peaked, so that a slow, careful mover is not cut short
            if run.t_in is None:
                run.t_in = t_s
            # "Has not grown for t_settle_s" counts from the pose entry at the earliest: the sustained reach lags the
            # live score by its window (longer after a blind frame), so a growth stamp from before the entry would
            # close the leg in the entry frame itself, with a reach far below what is being shown.
            # A stall of the (noisy) sustained reach alone is not the end of the movement while the phase - the more
            # robust signal - is still advancing toward the goal.
            advancing = (t_s - run.t_mark) < p.t_settle_s
            settled = (t_s - max(run.t_reach, run.t_in)) >= p.t_settle_s and not advancing
            at_goal = run.reach >= p.reach_done and (settled or cache.i_abs == cache.i_goal)
            entered = t_s - run.t_in
            completed = (at_goal or settled or (entered >= p.t_settle_max_s and not advancing)
                         or entered >= p.t_settle_hard_s)
        else:
            run.t_in = None
            completed = False
        leg_time = t_s - run.t_start - run.pause_s
        timed_out = not completed and (leg_time >= run.timeout or run.skip_s >= p.skip_unarmed_s)
        if completed or timed_out:
            result = self._close_leg(run, t_s, completed)
            state.leg_result = result
            events.append(EVENT_LEG_COMPLETE if completed else EVENT_LEG_TIMEOUT)
            self._rep_legs.append(result)
            self._leg += 1
            if self._leg >= len(self.exercise.cycle):
                rep = self._close_rep(t_s)
                state.rep_result = rep
                state.reps = self._reps_counted
                if rep.counted:
                    events.append(EVENT_REP_COMPLETE)
                self._leg = 0
                self._rep += 1
                self._adapter.freeze()  # range factors are only learnt during the first repetition
                if self._rep >= int(self.exercise.repetitions):
                    self._done = True
                    events.append(EVENT_EXERCISE_COMPLETE)
                    state.done = True
                    if _LOG.isEnabledFor(logging.DEBUG):
                        _LOG.debug("exercise %s complete: score %.3f", self.exercise.id, self.summary().score)
            if not self._done:
                if self.exercise.cycle[self._leg].side != plan.side:
                    events.append(EVENT_SIDE_CHANGE)
                self._start_leg(t_s, run, completed)
        self._last_state = state
        return state

    def summary(self) -> ExerciseSummary:
        """The result so far: scores, repetitions, sides, asymmetry (final once the exercise is done)."""
        ex = self.exercise
        required = max(int(ex.repetitions), 0)
        closed = [leg for rep in self._reps for leg in rep.legs] + list(self._rep_legs)
        total: dict[str, float] = {}
        for plan in ex.cycle:
            total[plan.side] = total.get(plan.side, 0.0) + float(plan.weight) * required
        got: dict[str, float] = dict.fromkeys(total, 0.0)
        got_abs: dict[str, float] = dict.fromkeys(total, 0.0)
        for leg in closed:
            got[leg.side] = got.get(leg.side, 0.0) + leg.weight * leg.score
            got_abs[leg.side] = got_abs.get(leg.side, 0.0) + leg.weight * leg.score_abs
        side = {k: (got[k] / w if w > _TINY else 0.0) for k, w in total.items()}
        side_abs = {k: (got_abs[k] / w if w > _TINY else 0.0) for k, w in total.items()}
        distinguishable = bool(ex.sides_distinguishable)
        alternating = distinguishable and total.get("left", 0.0) > _TINY and total.get("right", 0.0) > _TINY
        score = self._combine(side, total, alternating)
        score_abs = self._combine(side_abs, total, alternating)
        asymmetry: float | None = 0.0
        if not distinguishable:
            asymmetry = None  # which side was performed cannot be told: no per-side results at all
            side, side_abs = {}, {}
        elif alternating and max(side["left"], side["right"]) > _TINY:
            asymmetry = (side["left"] - side["right"]) / max(side["left"], side["right"])
        # Sides withheld for facing most of their time (only legs measured from their own facing count).
        off_t: dict[str, float] = {}
        off_d: dict[str, float] = {}
        for leg in closed:
            if 0 <= leg.index < len(self._side_bound) and self._side_bound[leg.index]:
                off_t[leg.side] = off_t.get(leg.side, 0.0) + leg.off_facing_s
                off_d[leg.side] = off_d.get(leg.side, 0.0) + leg.duration_s
        off_facing = sorted(k for k, d in off_d.items() if d > _TINY and off_t[k] >= 0.5 * d)
        return ExerciseSummary(
            exercise_id=ex.id, done=self._done, score=float(score), score_abs=float(score_abs),
            # A pass needs the mark *and* one repetition done properly (every goal reached, every hold held in the
            # pose): partial range, a touch-and-sag or a pulse can earn a fair share of the score, never a pass.
            passed=bool(score >= float(ex.pass_score) and self._reps_counted >= 1),
            reps_counted=self._reps_counted, reps_total=required,
            alternating=alternating, side_scores=side, side_scores_abs=side_abs,
            asymmetry=None if asymmetry is None else float(asymmetry),
            alphas={f"{a}>{b}": float(v) for (a, b), v in self._alpha.items()},
            duration_s=0.0 if (self._t0 is None or self._t_prev is None) else float(self._t_prev - self._t0),
            reps=list(self._reps), open_legs=list(self._rep_legs), sides_distinguishable=distinguishable,
            off_facing_sides=off_facing,
        )

    # ------------------------------------------------------------------ state helpers
    def _init_state(self) -> None:
        ex = self.exercise
        self._done: bool = (not ex.cycle) or int(ex.repetitions) <= 0
        self._rep = 0
        self._leg = 0
        self._run: _LegRun | None = None
        self._rep_legs: list[LegResult] = []
        self._reps: list[RepResult] = []
        self._reps_counted = 0
        self._t_prev: float | None = None
        self._t0: float | None = None
        self._root: np.ndarray | None = None
        self._heading_fit: float | None = None  # last fitted heading: centre of the next window
        # smoothed heading: reported, and used for the ghost
        self._heading_s: float = self.leg_facing(ex.cycle[0]) if ex.cycle else float(ex.facing)
        self._t_sweep = -math.inf
        self._poor = True
        self._slow_xy: np.ndarray | None = None
        self._slow_ok = np.zeros(NUM_BASE_LANDMARKS, dtype=bool)
        self._t_obs = -math.inf
        self._lost_s = 0.0
        self._lost = False
        self._unseen_s = 0.0
        self._unseen = False
        self._ghost_xy = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
        self._ghost_depth = np.zeros(NUM_LANDMARKS, dtype=np.float32)
        self._seg_active = np.zeros(NUM_SEGMENTS, dtype=bool)
        self._last_state: RunnerState | None = None
        # last reported position of every base landmark (short drop-outs are bridged, see _hold_landmarks)
        self._lm_xy: np.ndarray | None = None
        self._lm_conf: np.ndarray | None = None
        self._lm_sigma: np.ndarray | None = None
        self._lm_t: np.ndarray | None = None

    def _idle_state(self, t_s: float) -> RunnerState:
        last = self._last_state
        if last is not None:
            return replace(last, t_s=t_s, score=0.0, score_abs=0.0, in_pose=False, cues=[], events=[], done=True,
                           leg_result=None, rep_result=None, turning=False, hold_rate=0.0, view_limited=False)
        ex = self.exercise
        return RunnerState(
            t_s=t_s, exercise_id=ex.id, leg=0, leg_count=len(ex.cycle), kind="move", side="none", goal="", rep=0,
            reps=0, reps_total=max(int(ex.repetitions), 0), phase=0.0, score=0.0, score_abs=0.0, achievement=0.0,
            compliance=0.0, coverage=0.0, can_see=False, visible=False, in_pose=False, armed=False, hold_s=0.0,
            hold_need_s=0.0, leg_time_s=0.0, leg_timeout_s=0.0, heading=float(self._heading_s), facing_ok=True, alpha=1.0,
            ghost_xy=self._ghost_xy, ghost_depth=self._ghost_depth, seg_closeness=self._zero_seg,
            seg_active=self._seg_active, seg_z=self._zero_seg, rel_closeness=np.zeros(0, dtype=np.float32),
            rel_active=np.zeros(0, dtype=bool), rel_z=np.zeros(0, dtype=np.float32), done=True,
            facing_target=float(ex.facing),
        )

    def _scale_differs(self, scale: BodyScale) -> bool:
        cur, tol = self._scale, self.params.scale_tol
        if abs(scale.stature_m - cur.stature_m) > tol * max(cur.stature_m, _TINY):
            return True
        if not np.allclose(scale.joint_scale, cur.joint_scale, rtol=tol, atol=1e-6):
            return True
        if not np.allclose(scale.landmark_scale, cur.landmark_scale, rtol=tol, atol=1e-6):
            return True
        a, b = scale.landmark_offset, cur.landmark_offset
        if (a is None) != (b is None):
            return True
        return a is not None and b is not None and not np.allclose(a, b, rtol=tol, atol=1e-4, equal_nan=True)

    def _hold_landmarks(self, obs: Observation, t_s: float) -> Observation:
        """Keep a landmark that just stopped being reported at its last reported position for ``landmark_hold_s``
        (a copy of the observation is returned when anything is filled in)."""
        p = self.params
        n = NUM_BASE_LANDMARKS
        if p.landmark_hold_s <= 0.0:
            return obs
        conf = np.asarray(obs.conf[:n], dtype=np.float32)
        ok = conf >= p.match.min_conf
        if self._lm_t is None:
            self._lm_xy = np.zeros((n, 2), dtype=np.float32)
            self._lm_conf = np.zeros(n, dtype=np.float32)
            self._lm_sigma = np.zeros(n, dtype=np.float32)
            self._lm_t = np.full(n, -math.inf, dtype=np.float64)
        self._lm_xy[ok] = obs.xy[:n][ok]
        self._lm_conf[ok] = conf[ok]
        self._lm_sigma[ok] = np.asarray(obs.sigma_px[:n], dtype=np.float32)[ok]
        self._lm_t[ok] = t_s
        fill = (~ok) & (t_s - self._lm_t <= p.landmark_hold_s + 1e-9)
        if not bool(fill.any()):
            return obs
        xy, conf_all, sigma = obs.xy.copy(), obs.conf.copy(), obs.sigma_px.copy()
        xy[:n][fill] = self._lm_xy[fill]
        conf_all[:n][fill] = self._lm_conf[fill]
        sigma[:n][fill] = self._lm_sigma[fill] * p.landmark_hold_sigma
        held = replace(obs, xy=xy, conf=conf_all, sigma_px=sigma,
                       z_rel=None if obs.z_rel is None else obs.z_rel.copy())
        return fill_derived_observation(held)

    def _same_place(self, a: str, b: str) -> bool:
        """Two key poses are the same place for the automaton: the same key, or poses whose every segment direction
        agrees within its dead-band (a mirrored "neutral" of a one-sided exercise is still standing in neutral)."""
        if a == b:
            return True
        key = (a, b) if a < b else (b, a)
        same = self._places.get(key)
        if same is None:
            pa, pb = self.exercise.poses.get(a), self.exercise.poses.get(b)
            if pa is None or pb is None:
                same = False
            else:
                la = np.asarray(pa.landmarks_b, dtype=np.float32)
                lb = np.asarray(pb.landmarks_b, dtype=np.float32)
                da = la[SEGMENT_CHILD] - la[SEGMENT_PARENT]
                db = lb[SEGMENT_CHILD] - lb[SEGMENT_PARENT]
                cosang = np.sum(da * db, axis=-1) / np.maximum(np.linalg.norm(da, axis=-1) * np.linalg.norm(db, axis=-1), 1e-9)
                angle = np.arccos(np.clip(cosang, -1.0, 1.0))
                dead = np.minimum(np.asarray(pa.dead, dtype=np.float32), np.asarray(pb.dead, dtype=np.float32))
                same = bool(np.all(angle <= dead + 1e-6))
            self._places[key] = same
        return same

    def _mirror_alike(self, key: str) -> bool:
        """A key pose is its own mirror image: every segment direction agrees with that of the mirrored pose within
        its dead-band (the wide stance, neutral standing) - the same pose for the left side and the right side."""
        pose = self.exercise.poses.get(key)
        if pose is None:
            return False
        lm = np.asarray(pose.landmarks_b, dtype=np.float32)
        mirrored = lm[_LANDMARK_MIRROR] * np.array([-1.0, 1.0, 1.0], dtype=np.float32)  # +X is the visitor's left
        da = lm[SEGMENT_CHILD] - lm[SEGMENT_PARENT]
        db = mirrored[SEGMENT_CHILD] - mirrored[SEGMENT_PARENT]
        cosang = np.sum(da * db, axis=-1) / np.maximum(np.linalg.norm(da, axis=-1) * np.linalg.norm(db, axis=-1), 1e-9)
        angle = np.arccos(np.clip(cosang, -1.0, 1.0))
        return bool(np.all(angle <= np.asarray(pose.dead, dtype=np.float32) + 1e-6))

    @staticmethod
    def _level(leg: LegResult) -> tuple[float, float]:
        """How much of its goal pose a closed leg reached and kept: a hold's level, a move's live peak."""
        if leg.kind == "hold":
            return float(leg.quality), float(leg.quality_abs)
        return float(leg.live_peak), float(leg.live_peak_abs)

    @staticmethod
    def _run_level(run: _LegRun) -> float:
        """:meth:`_level` of a leg that has just been closed (from its running state)."""
        return float(run.held_best if run.plan.kind == "hold" else run.live_peak)

    @staticmethod
    def _hold_level(run: _LegRun, dt: float, s: float, s_abs: float) -> None:
        """Feed one measured frame of a hold: best mean live score over a stretch of ``need`` seconds of measured time
        (a stretch shorter than ``need`` is averaged over ``need``: what is missing counts 0)."""
        held = run.held
        held.append((dt, s * dt, s_abs * dt))
        run.held_t += dt
        run.held_s += s * dt
        run.held_abs += s_abs * dt
        while len(held) > 1 and run.held_t - held[0][0] >= run.need - 1e-9:
            old_dt, old_s, old_abs = held.popleft()
            run.held_t -= old_dt
            run.held_s -= old_s
            run.held_abs -= old_abs
        span = max(run.need, run.held_t, _TINY)
        run.held_best = max(run.held_best, run.held_s / span)
        run.held_best_abs = max(run.held_best_abs, run.held_abs / span)

    def _push_reach(self, run: _LegRun, t_s: float, value: float, value_abs: float, live: float,
                    live_abs: float) -> None:
        """Feed one sample to the sustained-peak rule: max over time of the minimum over the last ``reach_window_s``
        (of the seen achievement - the reach - and of the live score - the bound of a move leg's credit)."""
        p = self.params
        window = run.window
        window.append((t_s, value, value_abs, live, live_abs))
        edge = t_s - p.reach_window_s + 1e-9
        while len(window) >= 2 and window[1][0] <= edge:
            window.popleft()
        if window[0][0] <= edge:
            sustained = min(w[1] for w in window)
            if sustained > run.reach:
                if sustained > run.reach + 0.005:
                    run.t_reach = t_s
                run.reach = sustained
            sustained = min(w[2] for w in window)
            if sustained > run.reach_abs:
                if sustained > run.reach_abs + 0.005:
                    run.t_reach = t_s
                run.reach_abs = sustained
            run.live_peak = max(run.live_peak, min(w[3] for w in window))
            run.live_peak_abs = max(run.live_peak_abs, min(w[4] for w in window))

    # ------------------------------------------------------------------ personalised paths
    def _cache(self, plan: LegPlan) -> _LegCache:
        facing = self.leg_facing(plan)
        key = (plan.start, plan.goal, round(facing, 6))
        cache = self._caches.get(key)
        if cache is None:
            cache = self._build_cache(plan.start, plan.goal, facing)
            self._caches[key] = cache
        return cache

    def _build_cache(self, start: str, goal: str, facing: float) -> _LegCache:
        ex, p = self.exercise, self.params
        base_pose, goal_pose = ex.poses[start], ex.poses[goal]
        alpha = float(self._alpha.get((start, goal), 1.0))
        q0 = self._personal.get(start, np.asarray(base_pose.pose.quat, dtype=np.float32))
        q1 = np.asarray(goal_pose.pose.quat, dtype=np.float32)  # always the authored goal: alpha scales the arc to it

        # Sample phases in personal units (1 = the personal goal = alpha of the way to the authored goal).
        u_path = np.linspace(0.0, 1.0, max(int(p.path_samples), 2)).tolist()
        u_abs = 1.0 / alpha
        u_between: list[float] = []
        if alpha < 1.0 - 1e-6:  # the stretch between the personal and the authored goal stays "on target"
            n_seg = max(int(math.ceil((u_abs - 1.0) / 0.2 - 1e-9)), 1)
            u_between = [1.0 + (u_abs - 1.0) * i / n_seg for i in range(1, n_seg + 1)]
        over = max(float(ex.safe_overshoot), 0.0)
        n_over = max(int(p.overshoot_samples), 0) if over > 1e-6 else 0
        u_over = [u_abs * (1.0 + over * j / n_over) for j in range(1, n_over + 1)]
        u_list = u_path + u_between + u_over
        u = np.asarray(u_list, dtype=np.float32)
        i_goal = len(u_path) - 1
        i_abs = i_goal + len(u_between)

        quats = qslerp(q0[None], q1[None], (alpha * u)[:, None])
        targets, _ = pose_landmarks(quats, self._scale)
        targets = np.ascontiguousarray(targets, dtype=np.float32)

        importance = np.asarray(goal_pose.importance, dtype=np.float32)
        falloff = np.asarray(goal_pose.tau, dtype=np.float32) * float(p.tolerance_scale)
        relations = list(goal_pose.relations)
        if relations and p.tolerance_scale != 1.0:
            relations = [replace(r, falloff=r.falloff * float(p.tolerance_scale)) for r in relations]
        visibility = self._path_visibility(base_pose, goal_pose, np.clip(alpha * u, 0.0, 1.0))
        spec = TargetSpec(
            weights=importance, tol=np.asarray(goal_pose.dead, dtype=np.float32), falloff=falloff,
            critical=np.asarray(goal_pose.critical, dtype=bool), relations=relations, visibility=visibility,
            vis_headings=np.asarray(ex.vis_headings, dtype=np.float32) if visibility is not None else None,
            expected_heading=float(facing),
        )
        stature = self._scale.stature_m
        self._cache_builds += 1
        leg = make_leg(targets[0], targets[i_goal], relations, importance, stature, spec.critical, p.grade)
        leg_abs = leg if i_abs == i_goal else make_leg(targets[0], targets[i_abs], relations, importance, stature,
                                                       spec.critical, p.grade)
        moves = self._moves(leg, spec)
        reference = self._coverage_reference(quats[i_goal], targets, i_goal, spec, leg, facing) if moves else 1.0
        leg.coverage_ref = reference
        if leg_abs is not leg:
            leg_abs.coverage_ref = reference
        return _LegCache(
            alpha=alpha, u=u, u_list=u_list, targets=targets, baseline=targets[0], goal_b=targets[i_goal], spec=spec,
            leg=leg, leg_abs=leg_abs, i_goal=i_goal, i_abs=i_abs, beyond=tuple(range(i_goal + 1, len(u_list))),
            abs_beyond=tuple(range(i_abs + 1, len(u_list))), inv_tau=(1.0 / np.maximum(falloff, 1e-4)).astype(np.float32),
            rel_inv_fall=np.array([1.0 / max(r.falloff, 1e-4) for r in relations], dtype=np.float32),
            importance=importance, facing=float(facing), moves=moves,
        )

    @staticmethod
    def _moves(leg: LegSpec, spec: TargetSpec) -> bool:
        """The leg asks at least one element to move (the activity rule of ``grade.grade``)."""
        gp = leg.params
        exc = np.maximum(leg.excursion - np.asarray(spec.tol, dtype=np.float32), 1e-3)
        if bool(np.any(exc / np.maximum(np.asarray(spec.falloff, dtype=np.float32), 1e-4) >= gp.active_ratio)):
            return True
        for r, rel in enumerate(spec.relations):
            if max(float(leg.rel_excursion[r]) - rel.radius, 1e-3) / max(rel.falloff, 1e-4) >= gp.rel_active_ratio:
                return True
        return False

    def _coverage_reference(self, goal_quat: np.ndarray, targets: np.ndarray, i_goal: int, spec: TargetSpec,
                            leg: LegSpec, facing: float) -> float:
        """Coverage the leg's view plan expects: the personalised goal pose, observed from the planned facing at the
        planner's nominal distance and landmark noise, graded like a live frame (every landmark reported)."""
        p = self.params
        cam = self._camera
        root = np.array([0.0, 0.0, -p.ref_distance_m], dtype=np.float32)
        sigma = max(1.0, p.ref_noise_frac * cam.f * self._scale.stature_m / max(p.ref_distance_m, 0.1))
        obs = synth_observation(goal_quat, self._scale, cam, root, facing, sigma_px=sigma)
        grid = match_grid(targets[i_goal:i_goal + 1], spec, obs, cam, root, np.array([facing], dtype=np.float32),
                          self._scale.stature_m, p.match, baseline_b=targets[0])
        return float(grade(grid, spec, leg, 0, 0).coverage)

    @staticmethod
    def _path_visibility(base: CompiledPose, goal: CompiledPose, share: np.ndarray) -> np.ndarray | None:
        """Predicted landmark visibility ``[T or 1, Hv, L]`` of the path samples (blend of the two key poses)."""
        v0, v1 = base.visibility, goal.visibility
        if v0 is None and v1 is None:
            return None
        if v0 is None or v1 is None or np.shape(v0) != np.shape(v1):
            only = v1 if v1 is not None else v0
            return np.asarray(only, dtype=np.float32)[None]
        v0 = np.asarray(v0, dtype=np.float32)
        v1 = np.asarray(v1, dtype=np.float32)
        w = share.astype(np.float32)[:, None, None]
        return ((1.0 - w) * v0[None] + w * v1[None]).astype(np.float32)

    def _apply_alpha(self, pair: tuple[str, str], alpha: float, run: _LegRun) -> None:
        """Move the goal of ``pair`` toward its baseline by ``alpha`` (never beyond the authored goal)."""
        alpha = min(max(float(alpha), self.params.adapt.alpha_min), 1.0)
        start, goal = pair
        poses = self.exercise.poses
        q0 = self._personal.get(start, np.asarray(poses[start].pose.quat, dtype=np.float32))
        q1 = np.asarray(poses[goal].pose.quat, dtype=np.float32)
        self._alpha[pair] = alpha
        self._personal[goal] = qslerp(q0, q1, alpha)
        for key in [k for k in self._caches if goal in k[:2]]:  # every leg that starts or ends at this pose is stale
            del self._caches[key]
        if run.u is not None:  # the same body position in the new, shorter phase units
            run.u /= alpha
            run.u_max /= alpha
            run.u_mark /= alpha
        _LOG.debug("range factor %.2f for %s -> %s", alpha, start, goal)

    # ------------------------------------------------------------------ measurement
    def _measure(self, obs: Observation, root: np.ndarray, own: _LegCache, mirror: _LegCache | None, run: _LegRun,
                 t_s: float, dt: float) -> _Frame:
        p = self.params
        last = self._heading_fit
        known = last is not None
        centre = last if last is not None else own.facing + view_bearing(root)
        since = t_s - self._t_sweep
        sweep = (not known) or since >= p.sweep_interval_s or (self._poor and since >= p.sweep_retry_s)
        n_local = self._win.shape[0]
        if sweep:
            headings = np.concatenate((self._win + np.float32(centre), self._far + np.float32(centre)))
            self._t_sweep = t_s
        else:
            headings = self._win + np.float32(centre)
        cache = own
        present = self._present(obs, t_s)
        grid = match_grid(own.targets, own.spec, obs, self._camera, root, headings, self._scale.stature_m, p.match,
                          baseline_b=own.baseline)
        self._mark_present(grid, own.spec, present)
        if mirror is not None:
            # The sides cannot be told apart: the mirror image of the leg is an equally valid reading. Take whichever
            # path explains the observation better, keeping the current one on a near tie.
            other = match_grid(mirror.targets, mirror.spec, obs, self._camera, root, headings, self._scale.stature_m,
                               p.match, baseline_b=mirror.baseline)
            self._mark_present(other, mirror.spec, present)
            mine, theirs = float(grid.objective.max()), float(other.objective.max())
            if run.mirror:
                mine, theirs = theirs, mine
            if theirs > mine * (1.0 + p.heading_switch_margin):
                run.mirror = not run.mirror
            if run.mirror:
                cache, grid = mirror, other

        # Heading from the best-fitting sample. A far heading found by the sweep must clearly beat the local best.
        t_fit, h = select_cell(grid)
        top = float(grid.objective[t_fit, h])
        if h >= n_local and known:
            local = grid.objective[:, :n_local]
            j = int(np.argmax(local))
            if top <= float(local.flat[j]) * (1.0 + p.heading_switch_margin):
                t_fit, h = divmod(j, n_local)
                top = float(grid.objective[t_fit, h])
        centre_h = n_local // 2
        if h != centre_h:  # on a tie (nothing in view tells headings apart) stay where we were
            column = grid.objective[:, centre_h]
            j = int(np.argmax(column))
            if float(column[j]) >= top * (1.0 - 1e-4):
                t_fit, h = j, centre_h
        psi = float(headings[h])
        at_edge = h in (0, n_local - 1)
        if 0 < h < n_local - 1:  # refine between window headings
            row = grid.objective[t_fit]
            y0, y1, y2 = float(row[h - 1]), float(row[h]), float(row[h + 1])
            den = y0 - 2.0 * y1 + y2
            if den < -1e-12:
                psi += min(max(0.5 * (y0 - y2) / den, -0.5), 0.5) * math.radians(p.heading_step_deg)
        self._poor = at_edge or float(grid.fit[t_fit, h]) < p.poor_fit
        self._heading_fit = _wrap(psi)
        d_psi = _wrap(psi - self._heading_s)
        if not known or abs(d_psi) > math.radians(p.heading_snap_deg):
            self._heading_s = _wrap(psi)
        else:
            self._heading_s = _wrap(self._heading_s + (1.0 - math.exp(-dt / max(p.heading_tau_s, 1e-3))) * d_psi)

        # Grades: the goal, and the samples beyond it that the visitor may be at.
        spec, leg = cache.spec, cache.leg
        i_goal = cache.i_goal
        g_goal = grade(grid, spec, leg, i_goal, h)
        k, u_fit, misfit = self._fit_phase(grid, h, cache, g_goal, run)
        if k is not None and k != i_goal:
            # What the coverage expects to see is what the view shows of the visitor where they are (the fitted
            # sample) as well as at the goal: a landmark hidden in the start pose is not missing at the start.
            g_goal = grade(grid, spec, leg, i_goal, h, t_vis=k)
        best, t_best = g_goal, i_goal
        near, t_near = g_goal, i_goal  # the on-target sample nearest to where the visitor is: what corrections refer to
        if k is not None and k >= i_goal:
            for i in cache.beyond:
                if abs(i - k) <= 1:
                    g = grade(grid, spec, leg, i, h, t_vis=k)
                    if g.score > best.score:
                        best, t_best = g, i
                    if i == k:
                        near, t_near = g, i
        if cache.i_abs == i_goal:
            g_abs = best
        else:  # range adaptation in force: the absolute score is graded against the authored goal
            g_abs = grade(grid, spec, cache.leg_abs, cache.i_abs, h, t_vis=k)
            if k is not None and k >= cache.i_abs:
                for i in cache.abs_beyond:
                    if abs(i - k) <= 1:
                        g = grade(grid, spec, cache.leg_abs, i, h, t_vis=k)
                        if g.score > g_abs.score:
                            g_abs = g

        # Form sample: compliance at the fitted sample x tunnel kernel of the distance from the path.
        f_path = None
        on_path = 0.0
        off_path = None
        if k is not None and misfit is not None:
            if k == t_near:
                compliance = near.compliance
            elif k == t_best:
                compliance = best.compliance
            else:
                compliance = grade(grid, spec, leg, k, h).compliance
            off_path = math.sqrt(max(misfit, 0.0))
            beyond_tunnel = max(off_path - p.tunnel, 0.0)
            on_path = math.exp(-0.5 * beyond_tunnel * beyond_tunnel)
            f_path = compliance * on_path

        speed = self._landmark_speed(obs, float(grid.depth[i_goal, h, _PELVIS]), t_s, dt)
        return _Frame(grid=grid, h=h, cache=cache, best=best, g_abs=g_abs, near=near, t_near=t_near, u_fit=u_fit,
                      f_path=f_path, on_path=on_path, off_path=off_path, speed=speed)

    def _present(self, obs: Observation, t_s: float) -> np.ndarray:
        """bool[NUM_LANDMARKS]: landmarks present for the "missing altogether" rule of the grade - reported now, or
        last reported at most ``t_bridge_s`` ago (a drop-out of a few frames is not a hidden limb: the element is left
        out of that frame, not counted as not moved); a derived midpoint when either parent is."""
        p = self.params
        n = NUM_BASE_LANDMARKS
        present = np.asarray(obs.conf, dtype=np.float32) >= p.match.min_conf
        present = present.copy()
        if self._lm_t is not None:
            present[:n] |= (t_s - self._lm_t) <= p.t_bridge_s + 1e-9
        if present.shape[0] > n:
            present[n:] = present[n:] | present[DERIVED_PAIRS[:, 0]] | present[DERIVED_PAIRS[:, 1]]
        return present

    @staticmethod
    def _mark_present(grid: GridMatch, spec: TargetSpec, present: np.ndarray) -> None:
        """Use the runner's ``present`` landmarks (recent drop-outs included) for the grade's missing-element rule."""
        grid.seg_present = present[SEGMENT_PARENT] & present[SEGMENT_CHILD]
        if spec.relations:
            ra = np.array([r.a for r in spec.relations], dtype=np.intp)
            rb = np.array([r.b for r in spec.relations], dtype=np.intp)
            grid.rel_present = present[ra] & present[rb]

    def _fit_phase(
        self, grid: GridMatch, h: int, cache: _LegCache, g_goal: Grade, run: _LegRun
    ) -> tuple[int | None, float | None, float | None]:
        """Nearest path sample, continuous phase and remaining misfit of the leg's active elements.

        The misfit ``J(t)`` is the evidence-weighted mean over active elements of the squared observable error in
        tolerance units. Near its minimum it is a parabola in the phase, so three samples give the vertex (the
        phase) and the value there (the squared distance from the path).
        """
        w = np.where(g_goal.active, g_goal.weight, 0.0)
        total = float(w.sum())
        e = grid.seg_err_eff[:, h, :] * cache.inv_tau
        misfit = (e * e) @ w
        if cache.rel_inv_fall.shape[0] and g_goal.rel_weight is not None:
            rw = np.where(g_goal.rel_active, g_goal.rel_weight, 0.0)
            r_total = float(rw.sum())
            if r_total > 0.0:
                zr = grid.rel_resid[:, h, :] * cache.rel_inv_fall
                misfit = misfit + (zr * zr) @ rw
                total += r_total
        if total < 1e-6:
            return None, None, None  # nothing the leg moves could be measured
        j_raw = (misfit / total).tolist()
        u = cache.u_list
        n = len(u)
        if run.u is not None:  # weak prior toward the previous phase: no jumps on weak evidence
            inv = 1.0 / max(self.params.phase_jump_sigma, 1e-3) ** 2
            j_reg = [j + (x - run.u) ** 2 * inv for j, x in zip(j_raw, u)]
        else:
            j_reg = j_raw
        k = min(range(n), key=j_reg.__getitem__)
        if n < 3:
            return k, u[k], j_raw[k]
        c = min(max(k, 1), n - 2)
        x0, x1, x2 = u[c - 1], u[c], u[c + 1]
        _, _, vertex = _parabola(x0, x1, x2, j_reg[c - 1], j_reg[c], j_reg[c + 1])
        if vertex != vertex:  # not convex: stay on the sample
            return k, u[k], j_raw[k]
        u_fit = min(max(vertex, u[max(k - 1, 0)]), u[min(k + 1, n - 1)])
        d01, a, _ = _parabola(x0, x1, x2, j_raw[c - 1], j_raw[c], j_raw[c + 1])
        at_fit = j_raw[c - 1] + d01 * (u_fit - x0) + a * (u_fit - x0) * (u_fit - x1)
        return k, u_fit, min(max(at_fit, 0.0), j_raw[k])

    def _landmark_speed(self, obs: Observation, depth: float, t_s: float, dt: float) -> float:
        """RMS speed of the confident landmarks in statures per second (low-pass "dirty derivative")."""
        p = self.params
        xy = obs.xy[:NUM_BASE_LANDMARKS]
        ok = obs.conf[:NUM_BASE_LANDMARKS] >= p.match.min_conf
        gap = t_s - self._t_obs
        self._t_obs = t_s
        if self._slow_xy is None or gap > p.max_dt_s or gap < 0.0:
            self._slow_xy = xy.astype(np.float32, copy=True)
            self._slow_ok = ok
            return 0.0
        slow = self._slow_xy
        fresh = ok & ~self._slow_ok  # a landmark that just (re)appeared has no history
        if bool(fresh.any()):
            slow[fresh] = xy[fresh]
        self._slow_ok = ok
        n = int(ok.sum())
        r = xy - slow
        tau = max(p.steady_tau_s, 1e-3)
        gain = 1.0 - math.exp(-dt / tau)
        slow += gain * r
        if n == 0:
            return 0.0
        px_per_stature = self._camera.f * self._scale.stature_m / max(depth, p.match.min_depth)
        mean_r2 = float((r * r).sum(axis=1)[ok].sum()) / n
        # Jitter of the landmarks themselves looks like speed: take out what the reported noise accounts for
        # (variance of "sample minus its running mean" for white noise, two image axes).
        jitter = p.steady_jitter_share * obs.sigma_px[:NUM_BASE_LANDMARKS]
        mean_r2 -= float((jitter * jitter)[ok].sum()) / n * (4.0 / (2.0 - gain))
        return math.sqrt(max(mean_r2, 0.0)) / (tau * px_per_stature)

    # ------------------------------------------------------------------ leg automaton
    def _start_leg(self, t_s: float, prev: _LegRun | None, prev_completed: bool) -> None:
        p = self.params
        plan = self.exercise.cycle[self._leg]
        hold = plan.kind == "hold"
        need = max(float(plan.seconds), 0.0) * p.hold_time_scale if hold else 0.0
        if hold:
            timeout = p.hold_timeout_factor * need + p.hold_timeout_extra_s
        else:
            timeout = max(p.move_timeout_s, p.move_timeout_factor * max(float(plan.seconds), 0.0))
        run = _LegRun(plan=plan, index=self._leg, rep=self._rep, t_start=t_s, timeout=timeout, need=need,
                      t_reach=t_s, t_mark=t_s, arm_phase=p.arm_phase)
        same_path = prev is not None and (prev.plan.start, prev.plan.goal) == (plan.start, plan.goal)
        continues = False  # a hold that continues the leg that led into it
        if prev is None:
            run.armed = True  # first leg after a reset: nothing can have been skipped yet
        elif same_path:
            run.u = prev.u  # the phase is a property of the body and the path, not of the leg
            run.mirror = prev.mirror
            if hold and prev.rep == run.rep:  # a hold continues the leg that led into it
                continues = True
                run.u_max, run.u_mark, run.t_mark = prev.u_max, prev.u_mark, prev.t_mark
                run.raw_mark, run.t_raw, run.raw_recent = prev.raw_mark, prev.t_raw, deque(prev.raw_recent)
                run.armed = prev.armed
                run.can_arm = prev.can_arm
                run.from_share, run.from_share_abs = prev.from_share, prev.from_share_abs
                if prev_completed:
                    run.in_pose = prev.in_pose
                    run.prev_open, run.prev_above = prev.prev_open, prev.prev_above
                    run.enter_s = prev.enter_s
                    # The hold continues the stay in the pose: it begins when the visitor arrived - their movement
                    # ended - not when the move leg let go of them (counted back to the phase's last forward step once
                    # the visitor has settled; see the hold branch of ``update``).
                    run.pose_since = prev.pose_since if prev.in_pose else None
                    run.pose_frames = list(prev.pose_frames) if prev.in_pose else []
                    run.last_s, run.last_s_abs = prev.last_s, prev.last_s_abs
                    if prev.in_pose and run.armed:
                        run.reach, run.reach_abs = prev.reach, prev.reach_abs  # the same pose, already reached
            elif prev.u is not None:  # the same path again (a new repetition without a return leg): a new traversal
                run.u_max = run.u_mark = prev.u
        if not run.armed and not self._cache(plan).moves:
            run.armed = True  # nothing to move: there is no baseline to be seen near
        if not continues:
            # A leg that goes back over the movement before it - a return, or a chained leg back to an earlier pose
            # ("fold -> clasp" after "clasp -> fold") - is a return over that path: it only counts from where the
            # visitor really went (not from the other side, not from nowhere), and it is worth the share of that pose
            # the visitor reached and kept: the level of the hold that led there, or the live peak of the move (the
            # live score, not the reach: look-alike limbs on the wrong side are not the pose to return from).
            came_from = next((lg for lg in reversed(self._rep_legs) if self._same_place(lg.goal, plan.start)), None)
            back = came_from is not None and self._same_place(plan.goal, came_from.start)
            if plan.returning or back:
                if came_from is not None:
                    level, level_abs = self._level(came_from)
                    done = max(p.reach_done, _TINY)
                    run.from_share = min(1.0, level / done)
                    run.from_share_abs = min(1.0, level_abs / done)
                    if not run.armed:
                        run.can_arm = level >= p.return_from_reach
                        run.arm_phase = max(p.arm_phase, p.return_arm_phase)
            # Continuity: the leg before ended where this one starts and the visitor got somewhere on it (it was
            # measured there): they are at this leg's start, wherever their phase on this path is fitted - a visitor
            # who starts promptly, turns while unseen at a side change, or comes back from part of the range is not
            # locked out by the "near the start for t_enter_s" rule, which remains for a leg whose predecessor left
            # the visitor's whereabouts unknown.
            if (not run.armed and run.can_arm and prev is not None and prev.armed
                    and self._same_place(prev.plan.goal, plan.start)
                    and self._run_level(prev) >= p.return_from_reach):
                run.armed = True
        if prev is not None:
            turn = abs(_wrap(self.leg_facing(plan) - self.leg_facing(prev.plan)))
            if turn > math.radians(p.facing_tolerance_deg) and p.turn_allowance_s > 0.0:
                run.turning = True  # a planned turn: wait for the visitor (see the module docstring)
                self._t_sweep = -math.inf  # and look for them all around
                self._poor = True
        if not same_path:
            self._cue_selector.reset(keep_nudges=True)  # another goal: the old form corrections are stale
        self._run = run
        _LOG.debug("rep %d leg %d: %s %s -> %s", self._rep, self._leg, plan.kind, plan.start, plan.goal)

    def _close_leg(self, run: _LegRun, t_s: float, completed: bool) -> LegResult:
        p = self.params
        plan = run.plan
        duration = t_s - run.t_start
        window = run.window
        if window and window[0][0] > t_s - p.reach_window_s + 1e-9:
            # The leg ended before its first full reach window (a short hold at a low frame rate completes in two
            # frames): its sustained reach is the minimum over the whole leg, not "nothing sustained yet".
            run.reach = max(run.reach, min(w[1] for w in window))
            run.reach_abs = max(run.reach_abs, min(w[2] for w in window))
            run.live_peak = max(run.live_peak, min(w[3] for w in window))
            run.live_peak_abs = max(run.live_peak_abs, min(w[4] for w in window))
        cache = self._caches.get((plan.start, plan.goal, round(self.leg_facing(plan), 6)))
        alpha = cache.alpha if cache is not None else float(self._alpha.get((plan.start, plan.goal), 1.0))
        travel = 0.0
        tempo = 1.0
        if plan.kind == "hold":
            completion = 1.0 if completed else (min(1.0, run.credit_max / run.need) if run.need > 0.0 else 0.0)
            # The level the hold was kept at over its best stretch of the required length: an approach or a dip
            # outside that stretch does not count against it, a partial hold earns its level, and a stretch that was
            # never long enough is diluted by what is missing (no separate completion factor: nothing counts twice).
            quality, quality_abs = run.held_best, run.held_best_abs
            v_rms = math.sqrt(run.v2_sum / run.v2_s) if run.v2_s > _TINY else 0.0
            steadiness = math.exp(-((v_rms / max(p.steady_v0, 1e-6)) ** 2))
            if run.form_p_den > _TINY:
                form = run.form_p_num / run.form_p_den
            elif run.form_a_den > _TINY:  # never in the pose: the form while holding part of it
                form = run.form_a_num / run.form_a_den
            else:
                form = 0.0
            steady = 1.0 - p.steady_weight * (1.0 - steadiness)
            # A hold is static: bouncing through it (pulsing in and out of the pose) is not holding it, whatever level
            # the pulses average to. The lower median of the per-second travel along the movement over the seconds in
            # the pose. A single dip does not count here (it costs its level and its drained credit): when the hold
            # dipped (or sagged out of the pose) only once, the windows that saw the dip are left out - a dip of
            # 0.6 s spans two one-second windows of a 3 s hold; and at least two windows are needed - a hold in the
            # pose for less than that cannot tell a dip from a bounce (with two windows the steadier one counts, a
            # bounce shows in both). Repeated dips are a bounce: every window counts.
            dip = run.dips[0] if len(run.dips) == 1 else None
            windows = [w[2] for w in run.osc_ranges if dip is None or w[1] <= dip[0] or w[0] >= dip[1]]
            if len(windows) >= 2:
                travel_s = float(sorted(windows)[(len(windows) - 1) // 2])
                over = max(travel_s - p.osc_free, 0.0) / max(p.osc_scale, 1e-6)
                stillness = math.exp(-0.5 * over * over)
            else:
                stillness = 1.0
            # A hold that continues a return (a hold at the cycle's start pose after coming back to it) is worth the
            # share of the pose the visitor came back from, like the return itself.
            score = quality * steady * stillness * run.from_share
            score_abs = quality_abs * steady * stillness * run.from_share_abs
        else:
            completion = steadiness = stillness = 1.0
            if run.form_den >= p.form_min_phase:
                form = run.form_num / run.form_den
            elif run.form_t_den > _TINY:  # hardly any forward travel was seen: fall back to the time average
                form = run.form_t_num / run.form_t_den
            else:
                form = 0.0
            if run.t_high is not None and run.t_low is not None and run.t_high > run.t_low:
                travel = (run.t_high - run.t_low) / max(p.tempo_hi - p.tempo_lo, 1e-3)
                fastest = p.tempo_fast_ratio * max(float(plan.seconds), 0.0)
                if 0.0 < travel < fastest:
                    tempo = math.exp(-(math.log(travel / fastest) ** 2) / (2.0 * p.tempo_log_sigma**2))
            quality, quality_abs = run.reach, run.reach_abs
            # Reach is taken at its peak, form along the way: never credit more than the live score showed at a
            # sustained moment (a form that breaks at the end - the other leg rising on the wrong side, a lean that
            # fakes the last part - is charged where it happened, not averaged away).
            score = min(run.reach * form, run.live_peak) * tempo * run.from_share
            score_abs = min(run.reach_abs * form, run.live_peak_abs) * tempo * run.from_share_abs
        return LegResult(
            rep=run.rep, index=run.index, kind=plan.kind, side=plan.side, start=plan.start, goal=plan.goal,
            weight=float(plan.weight), returning=bool(plan.returning), completed=completed, timed_out=not completed,
            duration_s=float(duration), reach=float(run.reach), form=float(min(max(form, 0.0), 1.0)),
            quality=float(quality), hold_completion=float(completion), steadiness=float(steadiness), tempo=float(tempo),
            travel_s=float(travel), credit_s=float(run.credit_max), score=float(min(max(score, 0.0), 1.0)),
            alpha=float(alpha), reach_abs=float(run.reach_abs), quality_abs=float(quality_abs),
            score_abs=float(min(max(score_abs, 0.0), 1.0)),
            attempt_s=float(run.attempt_s) if plan.kind == "hold" else 0.0,
            live_peak=float(run.live_peak), live_peak_abs=float(run.live_peak_abs),
            held_s=float(run.held_pose_s) if plan.kind == "hold" else 0.0, from_share=float(run.from_share),
            stillness=float(stillness), off_facing_s=float(run.off_facing_s),
        )

    def _close_rep(self, t_s: float) -> RepResult:
        p = self.params
        legs = self._rep_legs
        self._rep_legs = []
        weight = sum(leg.weight for leg in legs)
        score = sum(leg.weight * leg.score for leg in legs) / weight if weight > _TINY else 0.0
        score_abs = sum(leg.weight * leg.score_abs for leg in legs) / weight if weight > _TINY else 0.0
        # A repetition counts when every leg completed in order with enough reach - a move taking at least
        # rep_min_duration_s, a hold held *in the pose* for at least hold_count_share of its required time (touching
        # the pose and then holding part of the range completes a hold at the partial rate, but it is not a
        # repetition of the stretch).
        counted = len(legs) == len(self.exercise.cycle) and all(
            leg.completed and leg.reach >= p.rep_min_reach
            and ((leg.held_s >= p.hold_count_share * self._need(leg) - 1e-6 and leg.stillness >= p.osc_count)
                 if leg.kind == "hold" else leg.duration_s >= p.rep_min_duration_s - 1e-9)
            for leg in legs
        )
        rep = RepResult(index=self._rep, counted=counted, score=float(score), score_abs=float(score_abs),
                        duration_s=float(sum(leg.duration_s for leg in legs)), legs=legs)
        self._reps.append(rep)
        if counted:
            self._reps_counted += 1
        _LOG.debug("rep %d ended: counted=%s score=%.3f", rep.index, counted, score)
        return rep

    def _need(self, leg: LegResult) -> float:
        return max(float(self.exercise.cycle[leg.index].seconds), 0.0) * self.params.hold_time_scale

    @staticmethod
    def _combine(side: dict[str, float], total: dict[str, float], alternating: bool) -> float:
        """Exercise score from per-side means: harmonic mean of left and right when the exercise alternates."""
        weight = sum(total.values())
        if weight <= _TINY:
            return 0.0
        if not alternating:
            return sum(side[k] * total[k] for k in total) / weight
        left, right = side["left"], side["right"]
        both = 2.0 * left * right / (left + right) if (left + right) > _TINY else 0.0
        sided = total["left"] + total["right"]
        rest = sum(side[k] * total[k] for k in total if k not in ("left", "right"))
        return (rest + both * sided) / weight


__all__ = [
    "EVENT_LEG_COMPLETE", "EVENT_LEG_TIMEOUT", "EVENT_REP_COMPLETE", "EVENT_SIDE_CHANGE", "EVENT_EXERCISE_COMPLETE",
    "EVENT_CANNOT_SEE", "EVENT_CAN_SEE", "EVENT_LOST", "RunnerParams", "LegResult", "RepResult", "ExerciseSummary",
    "RunnerState", "ExerciseRunner",
]
