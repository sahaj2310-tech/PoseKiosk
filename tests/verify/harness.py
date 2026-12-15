"""Synthetic world of the verification tests: cameras, people, degraded observations, visitors and a frame loop.

Everything a synthetic visitor does is derived from the *compiled* exercise and the runner's *public* state only, and
every frame goes through ``posekiosk.scoring.synth.synth_observation`` and is then degraded the way a pose network degrades
it:

* Gaussian pixel noise (3 px by default) with a reported localisation sigma that may be honest or pessimistic;
* landmarks that fall outside the image are not reported (confidence 0): ``synth_observation`` itself does not know the
  image bounds, a pose network does - without this rule a test at 2 m from a low camera would "see" feet that are
  outside the picture;
* occasional random drop-outs of single landmarks, in short bursts;
* optional hiding of named landmarks (occlusion tests).

People are built with ``BodyScale`` per-joint factors (longer arms, shorter legs) and their ``stature_m`` is the
height of the resulting rest pose, i.e. what a person modeller would measure. The runner is given either the true
proportions (``known_scale``, a personalised visitor) or default proportions for the measured stature (a walk-up
visitor whose proportions were not learnt yet).

Visitors stand where the coach asks them to (:class:`Turner`): at the facing the runner shows for the current leg
(``RunnerState.facing_target``, the leg's planned ``LegPlan.facing`` or the exercise's), plus the setup's offset, and
when it changes - a plan that turns the visitor between the sides - they turn at a person's pace after a reaction time.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import qslerp
from posekiosk.core.skeleton_def import (
    BASE_LANDMARK_NAMES,
    DERIVED_PAIRS,
    JOINT_INDEX,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale, CompiledExercise, Observation, Pose
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.kinematics.poseops import mirror_pose
from posekiosk.posekit import io
from posekiosk.posekit.compiler import CompileReport, compile_report
from posekiosk.scoring.grade import make_leg
from posekiosk.scoring.runner import (
    EVENT_CANNOT_SEE,
    EVENT_LEG_COMPLETE,
    EVENT_LEG_TIMEOUT,
    EVENT_SIDE_CHANGE,
    ExerciseRunner,
    ExerciseSummary,
    RunnerParams,
    RunnerState,
)
from posekiosk.scoring.synth import synth_observation, world_landmarks

LIBRARY = Path(__file__).resolve().parents[2] / "library"
LIBRARY_IDS: tuple[str, ...] = tuple(
    sorted(p.name[: -len(io.EXERCISE_SUFFIX)] for p in LIBRARY.glob("*" + io.EXERCISE_SUFFIX))
)

#: The two installations of the verification: the compiler's nominal totem camera (1.9 m, 20 deg down, 75 deg wide) and
#: a camera at chest height looking straight ahead with the dev camera's 90 deg lens.
CAMERAS: dict[str, CameraModel] = {
    "high": CameraModel.from_fov(1920, 1080, hfov_deg=75.0, height_m=1.9, pitch_deg=20.0),
    "low": CameraModel.from_fov(1920, 1080, hfov_deg=90.0, height_m=1.2, pitch_deg=0.0),
}

_ARM_JOINTS = ("elbow", "wrist", "hand_tip")
_LEG_JOINTS = ("knee", "ankle")


# ------------------------------------------------------------------------------------------------------------- people
@dataclass(frozen=True, slots=True)
class Person:
    """A body: default proportions for ``base_m``, then arms (upper arm, forearm, hand) and legs (thigh, shin) scaled."""

    base_m: float = 1.70
    arms: float = 1.0
    legs: float = 1.0

    def scale(self) -> BodyScale:
        """The true body scale; ``stature_m`` is the height of its rest pose (what a person modeller measures)."""
        s = BodyScale.default(self.base_m)
        for side in ("l", "r"):
            for j in _ARM_JOINTS:
                s.joint_scale[JOINT_INDEX[f"{side}_{j}"]] *= self.arms
            s.landmark_scale[LANDMARK_INDEX[f"{side}_hand"]] *= self.arms
            for j in _LEG_JOINTS:
                s.joint_scale[JOINT_INDEX[f"{side}_{j}"]] *= self.legs
        lm, _ = pose_landmarks(Pose.rest().quat, s)
        s.stature_m = float(lm[LANDMARK_INDEX["head_top"], 1])
        return s

    def default_scale(self) -> BodyScale:
        """Default proportions for the measured stature (proportions not personalised yet)."""
        return BodyScale.default(self.scale().stature_m)

    @property
    def label(self) -> str:
        extra = ("" if self.arms == 1.0 else f" arms x{self.arms:g}") + ("" if self.legs == 1.0 else f" legs x{self.legs:g}")
        return f"{self.base_m:.2f} m{extra}"


#: The people of the verification: three statures and two proportion outliers.
PEOPLE: dict[str, Person] = {
    "small": Person(1.45),
    "mid": Person(1.70),
    "tall": Person(1.90),
    "long_arms": Person(1.70, arms=1.15),
    "short_legs": Person(1.70, legs=0.85),
    "tall_long_arms": Person(1.90, arms=1.15),
    "small_short_legs": Person(1.45, legs=0.85),
}


@dataclass(frozen=True, slots=True)
class Setup:
    """Where and how a visitor is seen."""

    camera: str = "high"
    distance_m: float = 2.6
    person: Person = Person()
    #: heading relative to the facing planned for the current leg (+ = toward their left)
    facing_offset_deg: float = 0.0
    lateral_m: float = 0.0  #: floor X of the visitor (+ = toward their left when facing the kiosk)
    noise_px: float = 3.0
    sigma_px: float = 6.0  #: localisation sigma the "pose network" reports
    dropout: float = 0.02  #: chance per landmark and frame that a drop-out burst starts
    known_scale: bool = True  #: the runner knows the visitor's true proportions
    fps: float = 8.0

    @property
    def cam(self) -> CameraModel:
        return CAMERAS[self.camera]

    @property
    def root(self) -> np.ndarray:
        return np.array([self.lateral_m, 0.0, -self.distance_m], dtype=np.float32)

    def runner_scale(self) -> BodyScale:
        return self.person.scale() if self.known_scale else self.person.default_scale()

    @property
    def label(self) -> str:
        return (f"{self.camera} cam, {self.distance_m:g} m, {self.person.label}, facing {self.facing_offset_deg:+g} deg"
                f"{'' if self.known_scale else ', default proportions'}")


# ----------------------------------------------------------------------------------------------------------- compiling
@lru_cache(maxsize=None)
def report(ex_id: str, camera: str = "high") -> CompileReport:
    """The library exercise compiled for one of :data:`CAMERAS` (cached)."""
    return compile_report(io.load_exercise(LIBRARY / f"{ex_id}{io.EXERCISE_SUFFIX}"), CAMERAS[camera])


def compiled(ex_id: str, camera: str = "high", repetitions: int | None = 1) -> CompiledExercise:
    c = report(ex_id, camera).compiled
    return c if repetitions is None else replace(c, repetitions=int(repetitions))


def first_forward_leg(c: CompiledExercise) -> int:
    """Index of the first non-returning move of the cycle (the leg that asks for the exercise's first goal)."""
    return next(i for i, lp in enumerate(c.cycle) if lp.kind == "move" and not lp.returning)


def active_landmarks(c: CompiledExercise, leg_index: int, scale: BodyScale | None = None) -> list[str]:
    """Base landmarks of every active element (segments and relations) of one leg, as the grader decides activity."""
    lp = c.cycle[leg_index]
    start, goal = c.poses[lp.start], c.poses[lp.goal]
    lm0, _ = pose_landmarks(start.pose.quat, scale)
    lm1, _ = pose_landmarks(goal.pose.quat, scale)
    stature = 1.0 if scale is None else scale.stature_m
    leg = make_leg(lm0, lm1, goal.relations, goal.importance, stature)
    ratio = np.maximum(leg.excursion - goal.dead, 1e-3) / np.maximum(goal.tau, 1e-4)
    seg_active = ratio >= leg.params.active_ratio
    names: set[int] = set()
    for s in np.flatnonzero(seg_active):
        names.update((int(SEGMENT_PARENT[s]), int(SEGMENT_CHILD[s])))
    for k, r in enumerate(goal.relations):
        r_ratio = max(float(leg.rel_excursion[k]) - r.radius, 1e-3) / max(r.falloff, 1e-4)
        if r_ratio >= leg.params.rel_active_ratio:
            names.update((r.a, r.b))
    out: set[str] = set()
    for i in names:  # a derived midpoint hides with its two parents
        if i < NUM_BASE_LANDMARKS:
            out.add(BASE_LANDMARK_NAMES[i])
        else:
            a, b = DERIVED_PAIRS[i - NUM_BASE_LANDMARKS]
            out.update((BASE_LANDMARK_NAMES[a], BASE_LANDMARK_NAMES[b]))
    return sorted(out)


def leg_facing(c: CompiledExercise, leg_index: int) -> float:
    """Planned heading (rad) of one leg: its own (a plan that turns the visitor between the sides), else the
    exercise's - what ``ExerciseRunner.leg_facing`` uses."""
    lp = c.cycle[leg_index]
    return float(c.facing if lp.facing is None else lp.facing)


def active_segments(c: CompiledExercise, leg_index: int) -> list[str]:
    lp = c.cycle[leg_index]
    start, goal = c.poses[lp.start], c.poses[lp.goal]
    leg = make_leg(pose_landmarks(start.pose.quat)[0], pose_landmarks(goal.pose.quat)[0])
    ratio = np.maximum(leg.excursion - goal.dead, 1e-3) / np.maximum(goal.tau, 1e-4)
    return [SEGMENT_NAMES[s] for s in np.flatnonzero(ratio >= leg.params.active_ratio)]


# ------------------------------------------------------------------------------------------------------------ visitors
def next_leg(state: RunnerState | None) -> tuple[int, int]:
    """``(rep, leg)`` the runner evaluates in the next frame, from its public state alone."""
    if state is None:
        return 0, 0
    if EVENT_LEG_COMPLETE in state.events or EVENT_LEG_TIMEOUT in state.events:
        leg = state.leg + 1
        return (state.rep + 1, 0) if leg >= state.leg_count else (state.rep, leg)
    return state.rep, state.leg


class Visitor:
    """Base class: ``quat(t, state)`` gives the visitor's local joint rotations at time ``t``."""

    def quat(self, t: float, state: RunnerState | None) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class Still(Visitor):
    """Stands in one pose for the whole exercise (neutral standing by default)."""

    def __init__(self, pose: np.ndarray | None = None) -> None:
        self.pose = Pose.rest().quat if pose is None else np.asarray(pose, dtype=np.float32)

    def quat(self, t: float, state: RunnerState | None) -> np.ndarray:
        return self.pose


class Follower(Visitor):
    """A cooperative visitor who does what the runner's current leg asks, at the authored tempo.

    Forward legs go ``reach`` of the way from the leg's start pose to its goal (per-joint slerp); return legs go all the
    way back. ``mirror`` performs the mirror image of every pose (the other side). ``freeze_after`` stops following
    after that many forward goals (the visitor then holds that pose for the rest of the exercise). ``dip`` makes the
    visitor sag out of a hold once: ``(hold credit at which it starts, seconds, share of the way back to the start)``.
    """

    def __init__(
        self,
        ex: CompiledExercise,
        reach: float = 1.0,
        *,
        mirror: bool = False,
        react_s: float = 0.3,
        tempo: float = 1.0,
        freeze_after: int | None = None,
        dip: tuple[float, float, float] | None = None,
        overshoot: float = 0.0,
    ) -> None:
        self.ex, self.reach, self.mirror, self.react_s, self.tempo = ex, float(reach), mirror, react_s, float(tempo)
        self.freeze_after, self.dip, self.overshoot = freeze_after, dip, float(overshoot)
        self.current = np.asarray(ex.poses[ex.cycle[0].start].pose.quat, dtype=np.float32).copy()
        self._from = self._to = self.current
        self._t0, self._dur = 0.0, 1.0
        self._leg: tuple[int, int] | None = None
        self._path: tuple[str, str] | None = None
        self._goals = 0
        self._dip_t: float | None = None
        self.dip_window: tuple[float, float] | None = None  #: (start, end) of the dip once it happened

    def _target(self, t: float, state: RunnerState | None) -> None:
        leg = next_leg(state)
        if leg == self._leg or (state is not None and state.done):
            return
        self._leg = leg
        if self.freeze_after is not None and self._goals >= self.freeze_after:
            return
        plan = self.ex.cycle[leg[1]]
        if (plan.start, plan.goal) == self._path:
            return
        self._path = (plan.start, plan.goal)
        a = self.ex.poses[plan.start].pose.quat
        b = self.ex.poses[plan.goal].pose.quat
        self._from = self.current
        if plan.returning:
            self._to = np.asarray(b, dtype=np.float32)
        else:
            self._to = qslerp(a, b, self.reach * (1.0 + self.overshoot)).astype(np.float32)
            self._goals += 1
        self._t0 = t + self.react_s
        self._dur = max(float(plan.seconds) / self.tempo, 0.6)

    def quat(self, t: float, state: RunnerState | None) -> np.ndarray:
        self._target(t, state)
        w = min(max((t - self._t0) / self._dur, 0.0), 1.0)
        q = qslerp(self._from, self._to, w * w * (3.0 - 2.0 * w)).astype(np.float32)
        if self.dip is not None and state is not None and state.kind == "hold":
            at_credit, seconds, depth = self.dip
            if self._dip_t is None and state.hold_s >= at_credit:
                self._dip_t = t
                self.dip_window = (t, t + seconds)
            if self._dip_t is not None and self.dip_window is not None and t < self.dip_window[1] + 0.2:
                # 0.15 s down, hold, 0.15 s up: a clear one-second sag toward the leg's start pose.
                u = t - self._dip_t
                share = min(u / 0.15, 1.0, max((seconds - u) / 0.15, 0.0)) if u <= seconds else 0.0
                start = self.ex.poses[self.ex.cycle[state.leg].start].pose.quat
                q = qslerp(q, start, depth * share).astype(np.float32)
        self.current = q
        return mirror_pose(Pose(q)).quat if self.mirror else q


class Turner:
    """Where a cooperative visitor faces: the facing the runner shows for the current leg
    (``RunnerState.facing_target``; before the first frame, the first leg's planned facing) plus ``offset_deg``.

    When the shown facing changes (a plan that turns the visitor between the sides), the visitor starts turning
    ``react_s`` later, the shortest way round, at ``speed_deg_s`` on average with a smooth start and stop - a person
    turns in place at roughly 90 degrees per second. ``turns`` records ``(start, end, degrees)`` of every turn.
    """

    def __init__(self, ex: CompiledExercise, offset_deg: float = 0.0, *, react_s: float = 0.5,
                 speed_deg_s: float = 90.0) -> None:
        self.offset = math.radians(offset_deg)
        self.react_s, self.speed = float(react_s), math.radians(max(float(speed_deg_s), 1e-3))
        self.target = leg_facing(ex, 0) if ex.cycle else float(ex.facing)
        self.heading = self.target + self.offset
        self._from = self.heading
        self._delta = 0.0
        self._t0 = self._dur = 0.0
        self.turns: list[tuple[float, float, float]] = []

    def __call__(self, t: float, state: RunnerState | None) -> float:
        target = float(state.facing_target) if state is not None else self.target
        delta = math.atan2(math.sin(target - self.target), math.cos(target - self.target))
        if abs(delta) > 1e-6:
            self.target = target
            self._from = self.heading
            self._delta = math.atan2(math.sin(target + self.offset - self.heading),
                                     math.cos(target + self.offset - self.heading))
            self._t0 = t + self.react_s
            self._dur = abs(self._delta) / self.speed
            self.turns.append((self._t0, self._t0 + self._dur, math.degrees(self._delta)))
        w = min(max((t - self._t0) / self._dur, 0.0), 1.0) if self._dur > 0.0 else 1.0
        self.heading = self._from + self._delta * w * w * (3.0 - 2.0 * w)
        return self.heading


# ---------------------------------------------------------------------------------------------------------- the loop
@dataclass(slots=True)
class Run:
    """Everything one simulated performance produced."""

    states: list[RunnerState]
    summary: ExerciseSummary
    setup: Setup

    @property
    def done(self) -> bool:
        return self.summary.done

    def count(self, event: str) -> int:
        return sum(e == event for s in self.states for e in s.events)

    @property
    def legs_completed(self) -> int:
        return self.count(EVENT_LEG_COMPLETE)

    def peak_score(self, forward_only: bool = True, ex: CompiledExercise | None = None) -> float:
        vals = [s.score for s in self.states if not (forward_only and ex is not None and ex.cycle[s.leg].returning)]
        return max(vals, default=0.0)

    def blind_share(self) -> float:
        """Share of frames in which the coverage gate was closed (or nobody was seen)."""
        return float(np.mean([not s.can_see for s in self.states])) if self.states else 1.0

    @property
    def cannot_see_events(self) -> int:
        return self.count(EVENT_CANNOT_SEE)


class Degrader:
    """Turns a perfect projection into what a pose network reports: image bounds and burst drop-outs (explicit hiding
    goes through ``synth_observation(drop=...)``)."""

    def __init__(self, setup: Setup, seed: int) -> None:
        self.setup = setup
        self.rng = np.random.default_rng([seed, 7])
        self.burst = np.zeros(NUM_BASE_LANDMARKS, dtype=np.int32)

    def apply(self, obs: Observation) -> Observation:
        """Zero the confidence of landmarks outside the image or in a drop-out burst (in place) and re-derive the
        midpoints. The image test uses the reported (noisy) pixels, as a network's crop would."""
        cam = self.setup.cam
        uv = obs.xy[:NUM_BASE_LANDMARKS]
        out = (uv[:, 0] < 0) | (uv[:, 0] >= cam.width) | (uv[:, 1] < 0) | (uv[:, 1] >= cam.height)
        if self.setup.dropout > 0.0:
            start = (self.rng.random(NUM_BASE_LANDMARKS) < self.setup.dropout) & (self.burst <= 0)
            self.burst[start] = self.rng.integers(1, 4, size=int(start.sum()))
            out |= self.burst > 0
            self.burst = np.maximum(self.burst - 1, 0)
        if np.any(out):
            obs.conf[:NUM_BASE_LANDMARKS][out] = 0.0
            fill_derived_observation(obs)
        return obs


def perform(
    ex: CompiledExercise,
    visitor: Visitor,
    setup: Setup = Setup(),
    params: RunnerParams | None = None,
    seconds: float | None = None,
    seed: int = 0,
    *,
    hide: Callable[[float, RunnerState | None], Sequence[str]] | None = None,
    stop: Callable[[RunnerState], bool] | None = None,
    heading_fn: Callable[[float], float] | None = None,
    turner: Turner | None = None,
) -> Run:
    """Feed one synthetic visitor to a fresh runner, frame by frame, until the exercise is done (or ``stop``).

    The visitor faces where the runner asks (``turner``, by default a :class:`Turner` with the setup's offset);
    ``heading_fn(t)`` overrides that with a heading of its own (a visitor who does not turn, or turns at will).
    """
    true_scale = setup.person.scale()
    runner = ExerciseRunner(ex, setup.runner_scale(), setup.cam, params or RunnerParams())
    rng = np.random.default_rng(seed)
    degrade = Degrader(setup, seed)
    if seconds is None:
        seconds = 3.0 * sum(float(lp.seconds) for lp in ex.cycle) * max(int(ex.repetitions), 1) + 30.0
    turner = turner if turner is not None else Turner(ex, setup.facing_offset_deg)
    states: list[RunnerState] = []
    state: RunnerState | None = None
    for i in range(int(seconds * setup.fps) + 1):
        t = i / setup.fps
        q = visitor.quat(t, state)
        psi = heading_fn(t) if heading_fn is not None else turner(t, state)
        hidden = tuple(hide(t, state)) if hide is not None else ()
        obs = synth_observation(q, true_scale, setup.cam, setup.root, psi, noise_px=setup.noise_px,
                                sigma_px=setup.sigma_px, drop=hidden, rng=rng, frame_id=i, t_capture_ns=int(t * 1e9))
        state = runner.update(degrade.apply(obs), setup.root, t)
        states.append(state)
        if state.done or (stop is not None and stop(state)):
            break
    return Run(states, runner.summary(), setup)


def patient(hold_time_scale: float = 0.3) -> RunnerParams:
    """Runner parameters for visitors who never arrive somewhere: short timeouts so a missed leg ends quickly (a
    move still gets 1.5 times its authored duration, so a slow partial mover reaches its furthest point)."""
    return RunnerParams(hold_time_scale=hold_time_scale, move_timeout_s=4.0, move_timeout_factor=1.5,
                        hold_timeout_factor=1.0, hold_timeout_extra_s=2.0)


def quick(hold_time_scale: float = 0.3) -> RunnerParams:
    return RunnerParams(hold_time_scale=hold_time_scale)


@dataclass(slots=True)
class Outcome:
    """Compact numbers of one run for assertions and failure messages."""

    score: float
    reps: int
    reps_total: int
    legs: int
    peak: float
    blind: float
    sides: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        sides = ", ".join(f"{k} {v:.2f}" for k, v in self.sides.items())
        return (f"score {self.score:.3f} reps {self.reps}/{self.reps_total} legs {self.legs} peak {self.peak:.2f} "
                f"blind {self.blind:.2f} sides [{sides}]")


def outcome(run: Run, ex: CompiledExercise) -> Outcome:
    s = run.summary
    return Outcome(s.score, s.reps_counted, s.reps_total, run.legs_completed, run.peak_score(True, ex),
                   run.blind_share(), dict(s.side_scores))


def closed_legs(run: Run) -> list:
    """Every leg the runner closed, in order (finished cycles first, then the cycle in progress)."""
    return [leg for rep in run.summary.reps for leg in rep.legs] + list(run.summary.open_legs)


def closed_score(run: Run, *, returning: bool | None = None) -> float:
    """Weighted mean leg score over the closed legs (optionally only forward / only returning legs)."""
    legs = [lg for lg in closed_legs(run) if returning is None or lg.returning == returning]
    total = sum(lg.weight for lg in legs)
    return sum(lg.weight * lg.score for lg in legs) / total if total > 0.0 else 0.0


def first_side_done(state: RunnerState) -> bool:
    """Stop predicate: the first side of an alternating exercise (or the whole cycle) has been closed."""
    return EVENT_SIDE_CHANGE in state.events or state.done


def first_hold_done(state: RunnerState) -> bool:
    """Stop predicate: the first hold leg has been closed (the exercise's first goal was approached and held)."""
    return state.done or (state.leg_result is not None and state.leg_result.kind == "hold")


def framing(ex: CompiledExercise, setup: Setup, margin: float = 0.02) -> float:
    """Smallest share, over the forward moves of the cycle, of their active base landmarks inside the image - in the
    leg's start pose and in its goal pose (the parts a leg moves must be in the picture all the way: the runner does not
    grade a frame that lacks part of them, it asks for a step).

    The oracle of the framing rule: 1.0 means the camera can see every part the exercise asks to move (whatever the
    scorer thinks), below 1 some of them are outside the picture for this person, distance and camera. Each pose is
    seen at the facing planned for its leg plus the setup's offset, as :class:`Turner` stands.
    """
    cam = setup.cam
    scale = setup.person.scale()
    worst = 1.0
    for i, lp in enumerate(ex.cycle):
        if lp.kind != "move" or lp.returning:
            continue
        # (activity as the runner decides it, on the visitor's own proportions)
        names = [n for n in active_landmarks(ex, i, setup.runner_scale()) if n in BASE_LANDMARK_NAMES]
        if not names:
            continue
        heading = leg_facing(ex, i) + math.radians(setup.facing_offset_deg)
        for key in (lp.start, lp.goal):
            world = world_landmarks(ex.poses[key].pose.quat, scale, setup.root, heading)
            uv, depth = cam.project(world[[LANDMARK_INDEX[n] for n in names]])
            mx, my = margin * cam.width, margin * cam.height
            inside = ((uv[:, 0] >= mx) & (uv[:, 0] < cam.width - mx) & (uv[:, 1] >= my) & (uv[:, 1] < cam.height - my)
                      & (depth > 0.05))
            worst = min(worst, float(inside.mean()))
    return worst


def turns_between_sides(ex: CompiledExercise) -> bool:
    """The plan turns the visitor between the sides: the legs carry facings of their own (``LegPlan.facing``)."""
    return len({round(leg_facing(ex, i), 6) for i in range(len(ex.cycle))}) > 1


def in_facing_range(ex: CompiledExercise, heading: float, slack_deg: float = 5.0, leg_index: int = 0) -> bool:
    """The heading lies inside the acceptable facing range of a leg (the first by default: its own range when the plan
    gives one, else the exercise's), with the runner's default slack."""
    lp = ex.cycle[leg_index] if ex.cycle else None
    span = ex.facing_range if lp is None or lp.facing_range is None else lp.facing_range
    lo, hi = (float(x) for x in span)
    span = hi - lo
    if span >= 2.0 * math.pi - 1e-6:
        return True
    d = (heading - lo) % (2.0 * math.pi)
    tol = math.radians(slack_deg)
    return d <= span + tol or d >= 2.0 * math.pi - tol


__all__ = [
    "LIBRARY", "LIBRARY_IDS", "CAMERAS", "Person", "PEOPLE", "Setup", "report", "compiled", "first_forward_leg",
    "active_landmarks", "leg_facing", "active_segments", "next_leg", "Visitor", "Still", "Follower", "Turner", "Run",
    "Degrader", "perform", "patient", "quick", "Outcome", "outcome", "closed_legs", "closed_score", "first_side_done",
    "first_hold_done", "framing", "turns_between_sides", "in_facing_range",
]
