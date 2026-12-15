"""Hand-built compiled exercises and synthetic visitors for the runner, cue, identification and adaptation tests.

The posekit compiler that produces ``CompiledExercise`` objects does not exist yet, so the exercises here are assembled
by hand from raw quaternion poses, with the group defaults of docs/ARCHITECTURE.md section 9.1 (dead-band, tolerance
scale, importance per segment group). Visitors are synthetic: a pose that moves through time is projected through the
camera with ``posekiosk.scoring.synth.synth_observation`` and fed to the runner frame by frame.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, q_mirror_x, qmul, qslerp
from posekiosk.core.skeleton_def import JOINT_INDEX, JOINT_MIRROR, NUM_SEGMENTS, SEGMENT_GROUP, SEGMENT_INDEX
from posekiosk.core.types import BodyScale, CompiledExercise, CompiledPose, LegPlan, Pose, Relation
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.scoring.matcher import heading_grid
from posekiosk.scoring.runner import EVENT_LEG_COMPLETE, EVENT_LEG_TIMEOUT, ExerciseRunner, RunnerParams, RunnerState
from posekiosk.scoring.synth import synth_observation

X = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)

CAM = CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=1.9, pitch_deg=20)
SCALE = BodyScale.default(1.7)
ROOT = np.array([0.0, 0.0, -2.6], dtype=np.float32)
VIS_HEADINGS = heading_grid(0.0, 180.0, 15.0)

#: Group defaults of the compiler (docs/ARCHITECTURE.md 9.1 item 3): dead-band deg, tolerance scale deg, importance.
GROUP_DEFAULTS: dict[str, tuple[float, float, float]] = {
    "limb": (5.0, 10.0, 1.0),
    "trunk": (5.0, 12.0, 1.0),
    "head": (4.0, 10.0, 1.0),
    "foot": (8.0, 15.0, 0.5),
    "hand": (8.0, 15.0, 0.3),
}


def J(name: str) -> int:
    return JOINT_INDEX[name]


# ------------------------------------------------------------------------------------------------------------------ poses
def rest() -> Pose:
    return Pose.rest()


def arms(left_deg: float, right_deg: float | None = None) -> Pose:
    """Arms abducted sideways in the frontal plane: 0 = hanging, 90 = horizontal, 180 = straight up."""
    right_deg = left_deg if right_deg is None else right_deg
    pose = Pose.rest()
    pose.quat[J("l_shoulder")] = q_from_axis_angle(Z, math.radians(left_deg))
    pose.quat[J("r_shoulder")] = q_from_axis_angle(Z, -math.radians(right_deg))
    return pose


def neck_tilt(left_deg: float) -> Pose:
    """Head tilted toward the visitor's own left shoulder by ``left_deg`` (negative = toward the right)."""
    pose = Pose.rest()
    pose.quat[J("neck")] = q_from_axis_angle(Z, -math.radians(left_deg))  # +Z rotation takes the head toward -X
    return pose


def lean(pose: Pose, left_deg: float) -> Pose:
    """The same pose with the trunk leaning toward the visitor's left by ``left_deg`` (bend at the lumbar joint)."""
    out = pose.copy()
    out.quat[J("spine")] = qmul(q_from_axis_angle(Z, -math.radians(left_deg)), out.quat[J("spine")])
    return out


def mirror(pose: Pose) -> Pose:
    """Mirror a pose across the sagittal plane (docs/ARCHITECTURE.md section 5)."""
    return Pose(q_mirror_x(pose.quat[list(JOINT_MIRROR)]).astype(np.float32))


def blend(a: Pose, b: Pose, w: float) -> Pose:
    """Per-joint slerp from ``a`` (w = 0) to ``b`` (w = 1); ``w`` may exceed 1 (overshoot)."""
    return Pose(qslerp(a.quat, b.quat, float(w)).astype(np.float32))


# --------------------------------------------------------------------------------------------------------------- compiling
def compiled(key: str, pose: Pose, relations: list[Relation] | None = None, visibility: np.ndarray | None = None,
             importance: dict[str, float] | None = None) -> CompiledPose:
    """A keyframe "compiled" by hand: unit-stature landmarks plus the group defaults for every segment."""
    lm, support = pose_landmarks(pose.quat)
    dead = np.array([math.radians(GROUP_DEFAULTS[g][0]) for g in SEGMENT_GROUP], dtype=np.float32)
    tau = np.array([math.radians(GROUP_DEFAULTS[g][1]) for g in SEGMENT_GROUP], dtype=np.float32)
    imp = np.array([GROUP_DEFAULTS[g][2] for g in SEGMENT_GROUP], dtype=np.float32)
    if importance:
        for name, value in importance.items():
            imp[SEGMENT_INDEX[name]] = value
    return CompiledPose(
        key=key, pose=pose.copy(), landmarks_b=lm.astype(np.float32), importance=imp, dead=dead, tau=tau,
        critical=np.zeros(NUM_SEGMENTS, dtype=bool), relations=list(relations or []),
        support=(bool(support[0]), bool(support[1])), visibility=visibility,
    )


def exercise(ex_id: str, poses: dict[str, Pose], cycle: list[LegPlan], repetitions: int = 1, facing_deg: float = 0.0,
             facing_range_deg: tuple[float, float] = (-30.0, 30.0), safe_overshoot: float = 0.15, pass_score: float = 0.7,
             cues: dict[str, dict[str, str]] | None = None, relations: dict[str, list[Relation]] | None = None) -> CompiledExercise:
    relations = relations or {}
    return CompiledExercise(
        id=ex_id, name={"en": ex_id}, category="test", difficulty=1, facing=math.radians(facing_deg),
        facing_range=(math.radians(facing_range_deg[0]), math.radians(facing_range_deg[1])), vis_headings=VIS_HEADINGS,
        poses={k: compiled(k, p, relations.get(k)) for k, p in poses.items()}, cycle=cycle, repetitions=repetitions,
        pass_score=pass_score, safe_overshoot=safe_overshoot, cues=cues or {},
    )


def arm_raise_hold(hold_s: float = 2.0, repetitions: int = 1, raise_deg: float = 90.0, **kwargs) -> CompiledExercise:
    """Raise both arms sideways, hold, lower: move - hold - return."""
    cycle = [
        LegPlan("move", "neutral", "up", 1.5),
        LegPlan("hold", "neutral", "up", hold_s),
        LegPlan("move", "up", "neutral", 1.5, weight=0.5, returning=True),
    ]
    return exercise("arm_raise_hold", {"neutral": rest(), "up": arms(raise_deg)}, cycle, repetitions, **kwargs)


def out_and_back(repetitions: int = 3, raise_deg: float = 90.0, seconds: float = 1.5, **kwargs) -> CompiledExercise:
    """Two-leg movement without a hold: arms out, arms back."""
    cycle = [
        LegPlan("move", "neutral", "up", seconds),
        LegPlan("move", "up", "neutral", seconds, weight=0.5, returning=True),
    ]
    return exercise("out_and_back", {"neutral": rest(), "up": arms(raise_deg)}, cycle, repetitions, **kwargs)


def neck_alternate(hold_s: float = 1.0, repetitions: int = 1, tilt_deg: float = 30.0, **kwargs) -> CompiledExercise:
    """Neck side tilt, alternating: centre -> left (hold) -> centre -> right (hold) -> centre."""
    left = neck_tilt(tilt_deg)
    cycle = [
        LegPlan("move", "neutral", "left", 1.5, side="left"),
        LegPlan("hold", "neutral", "left", hold_s, side="left"),
        LegPlan("move", "left", "neutral", 1.5, side="left", weight=0.5, returning=True),
        LegPlan("move", "neutral", "right", 1.5, side="right"),
        LegPlan("hold", "neutral", "right", hold_s, side="right"),
        LegPlan("move", "right", "neutral", 1.5, side="right", weight=0.5, returning=True),
    ]
    return exercise("neck_alternate", {"neutral": rest(), "left": left, "right": mirror(left)}, cycle, repetitions, **kwargs)


def quick_params(**overrides) -> RunnerParams:
    """Runner parameters with short timeouts, so that tests of stalled visitors stay fast."""
    params = RunnerParams(move_timeout_s=3.0, move_timeout_factor=1.0, hold_timeout_factor=1.0, hold_timeout_extra_s=3.0)
    for name, value in overrides.items():
        setattr(params, name, value)
    return params


# ---------------------------------------------------------------------------------------------------------------- visitors
class Script:
    """A visitor whose pose is a fixed function of time: per-joint slerp between ``(time, pose)`` keys."""

    def __init__(self, keys: Sequence[tuple[float, Pose]]) -> None:
        self.times = [float(t) for t, _ in keys]
        self.poses = [p for _, p in keys]

    def quat(self, t: float, state: RunnerState | None = None) -> np.ndarray:
        times, poses = self.times, self.poses
        if t <= times[0]:
            return poses[0].quat
        if t >= times[-1]:
            return poses[-1].quat
        i = max(j for j in range(len(times)) if times[j] <= t)
        w = (t - times[i]) / max(times[i + 1] - times[i], 1e-9)
        return qslerp(poses[i].quat, poses[i + 1].quat, w).astype(np.float32)


class Wave:
    """A visitor who oscillates between two poses: ``w(t) = mid + amp * sin(2 pi t / period)`` of the way from a to b."""

    def __init__(self, a: Pose, b: Pose, mid: float, amp: float, period_s: float, start_s: float = 0.0) -> None:
        self.a, self.b, self.mid, self.amp, self.period, self.start = a, b, mid, amp, period_s, start_s

    def quat(self, t: float, state: RunnerState | None = None) -> np.ndarray:
        if t < self.start:
            return qslerp(self.a.quat, self.b.quat, self.mid * t / max(self.start, 1e-9)).astype(np.float32)
        w = self.mid + self.amp * math.sin(2.0 * math.pi * (t - self.start) / self.period)
        return qslerp(self.a.quat, self.b.quat, w).astype(np.float32)


def next_leg(state: RunnerState | None) -> tuple[int, int]:
    """``(rep, leg)`` the runner will evaluate in the next frame, from the public state alone."""
    if state is None:
        return 0, 0
    if EVENT_LEG_COMPLETE in state.events or EVENT_LEG_TIMEOUT in state.events:
        leg = state.leg + 1
        return (state.rep + 1, 0) if leg >= state.leg_count else (state.rep, leg)
    return state.rep, state.leg


class Follower:
    """A cooperative visitor: moves to the goal of the runner's current leg at a steady pace and waits there.

    ``reach`` scales how far along each non-returning leg the visitor goes (1 = the goal). Legs whose side is not in
    ``sides`` are ignored (the visitor stays where they are), which models "doing only one side".
    """

    def __init__(self, ex: CompiledExercise, move_s: float = 1.0, reach: float = 1.0, react_s: float = 0.15,
                 sides: Iterable[str] = ("none", "left", "right")) -> None:
        self.ex, self.move_s, self.reach, self.react_s = ex, move_s, reach, react_s
        self.sides = set(sides)
        self.current = ex.poses[ex.cycle[0].start].pose.quat.copy()
        self._from = self.current
        self._to = self.current
        self._t_begin = 0.0
        self._leg: tuple[int, int] | None = None
        self._target_key: tuple[str, str] | None = None

    def quat(self, t: float, state: RunnerState | None = None) -> np.ndarray:
        if state is None or not state.done:
            leg = next_leg(state)
            if leg != self._leg:
                self._leg = leg
                plan = self.ex.cycle[leg[1]]
                if plan.side in self.sides and (plan.start, plan.goal) != self._target_key:
                    self._target_key = (plan.start, plan.goal)
                    start_q, goal_q = self.ex.poses[plan.start].pose.quat, self.ex.poses[plan.goal].pose.quat
                    self._from = self.current
                    self._to = goal_q if plan.returning else qslerp(start_q, goal_q, self.reach).astype(np.float32)
                    self._t_begin = t + self.react_s
        w = min(max((t - self._t_begin) / max(self.move_s, 1e-6), 0.0), 1.0)
        self.current = qslerp(self._from, self._to, w).astype(np.float32)
        return self.current


# -------------------------------------------------------------------------------------------------------------- simulation
def simulate(
    runner: ExerciseRunner,
    visitor,
    duration: float,
    fps: float = 12.0,
    camera: CameraModel = CAM,
    scale: BodyScale = SCALE,
    root: np.ndarray = ROOT,
    heading: float | Callable[[float], float] = 0.0,
    noise_px: float = 0.0,
    seed: int = 0,
    hidden: Callable[[float], bool] | None = None,
    drop: Callable[[float], Iterable[str]] | None = None,
    stop_when_done: bool = True,
    t0: float = 0.0,
) -> list[RunnerState]:
    """Feed a synthetic visitor to a runner frame by frame and return every state.

    ``hidden(t)`` True means the visitor is not detected at all in that frame (``obs = None``); ``drop(t)`` names
    landmarks the pose network fails to report in that frame.
    """
    rng = np.random.default_rng(seed)
    states: list[RunnerState] = []
    state: RunnerState | None = None
    for i in range(int(round(duration * fps)) + 1):
        t = t0 + i / fps
        quat = visitor.quat(t, state)
        psi = heading(t) if callable(heading) else heading
        if hidden is not None and hidden(t):
            obs = None
        else:
            obs = synth_observation(quat, scale, camera, root, psi, noise_px=noise_px, rng=rng,
                                    drop=tuple(drop(t)) if drop is not None else ())
        state = runner.update(obs, root, t)
        states.append(state)
        if state.done and stop_when_done:
            break
    return states


def events_of(states: Sequence[RunnerState]) -> list[tuple[float, str]]:
    """Every event of a run as ``(time, name)``."""
    return [(s.t_s, e) for s in states for e in s.events]


def count(states: Sequence[RunnerState], event: str) -> int:
    return sum(e == event for s in states for e in s.events)
