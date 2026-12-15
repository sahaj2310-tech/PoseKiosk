"""Adversarial verification, part 3: the findings of the scoring v2 review (round 1), as regression tests.

* Arming: a correct visitor is never locked out of a leg - not when starting promptly, not after an unseen turn at a
  side change, not when coming back from part of a chained movement; a leg continues where the previous one left the
  visitor (``RunnerParams`` docstring: continuity).
* Holds are held: touching the pose and sagging, pulsing (bouncing) through it or touching it now and then earns a
  partial score, never a counted repetition or a pass; a correct visitor who counts the hold seconds and follows the
  authored timeline is not left behind by a hold clock slowed by drop-outs.
* A pass needs a repetition done properly: a visitor who never reaches the pose does not pass, whatever share of the
  range earns.
* Hiding the limb that is wrong never pays; a side planned with its own facing is not credited from the other side's
  facing; a visitor standing to the side of the camera is graded on the view the camera has of them.
* Real pose networks: landmarks hidden by the body come with a low confidence - a side view's trunk still counts as
  seen (derived midpoints), and a leg's start is not "unseen" because the goal would show more.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.rot import qslerp
from posekiosk.core.skeleton_def import BASE_LANDMARK_NAMES, NUM_BASE_LANDMARKS
from posekiosk.core.types import Pose
from posekiosk.kinematics.body_volume import visibility_for_headings
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.kinematics.poseops import mirror_pose
from posekiosk.scoring.runner import EVENT_SIDE_CHANGE, RunnerParams
from tests.verify import harness as Hv
from tests.verify.harness import (
    LIBRARY_IDS,
    PEOPLE,
    Follower,
    Person,
    Setup,
    Turner,
    closed_legs,
    compiled,
    first_hold_done,
    next_leg,
    outcome,
    patient,
    perform,
    quick,
)
from tests.verify.test_library_chain import HIGH


# ------------------------------------------------------------------------------------------------------------ arming
@pytest.mark.parametrize("camera,fps,react,seed,reps", [
    ("high", 15.0, 0.1, 13, 1), ("low", 15.0, 0.2, 13, 1), ("high", 12.0, 0.0, 11, 1), ("high", 12.0, 0.0, 11, None),
])
def test_a_prompt_visitor_is_never_locked_out_of_a_leg(camera: str, fps: float, react: float, seed: int, reps):
    """A correct visitor who starts each movement 0.0-0.2 s after it is shown (the harness's usual 0.3 s hides this):
    formerly the first leg of the second side could miss its arming window ("near the start for 0.3 s of consecutive
    measurements"), its hold and return followed, and the harmonic mean made the exercise 0.000. A leg that starts
    where the previous one ended - and the visitor got there - is armed at once (continuity)."""
    ex = compiled("knee_lift_march", camera, repetitions=reps)
    run = perform(ex, Follower(ex, react_s=react), Setup(camera, 2.6, PEOPLE["mid"], fps=fps), quick(0.3), seed=seed)
    o = outcome(run, ex)
    never = {(s.rep, s.leg) for s in run.states} - {(s.rep, s.leg) for s in run.states if s.armed}
    assert not never, (never, o)
    assert run.done and o.reps == o.reps_total and o.score > HIGH and run.summary.passed, o


@pytest.mark.parametrize("label,distance,stature,blind", [
    ("2.0 m, 1.95 m tall", 2.0, 1.95, False), ("2.0 m, 1.70 m tall", 2.0, 1.70, False),
    ("2.6 m, unseen while turning", 2.6, 1.70, True),
])
def test_the_first_leg_after_a_planned_turn_arms(label: str, distance: float, stature: float, blind: bool):
    """The side lunge on the level camera turns the visitor from +60 to -60 deg at the side change. A visitor at 2.0 m
    (unseen while turning) or whose tracker loses them for the whole turn starts lunging at once and is first seen
    past the start of the leg: formerly never armed, the right side scored 0 and the exercise 0.000."""
    ex = compiled("side_lunge", "low")
    turner = Turner(ex)
    box: dict[str, float] = {}

    def hide(t, state):
        if state is not None and EVENT_SIDE_CHANGE in state.events and "t" not in box:
            box["t"] = t
        if blind and "t" in box and turner.turns and t <= turner.turns[-1][1]:
            return BASE_LANDMARK_NAMES
        return ()

    run = perform(ex, Follower(ex), Setup("low", distance, Person(stature), fps=6.0), quick(0.25), seed=2,
                  turner=turner, hide=hide)
    o = outcome(run, ex)
    assert run.done and o.reps == 1 and min(o.sides.values()) > HIGH, (label, o)


def test_coming_back_from_part_of_a_chained_movement_is_credited_continuously():
    """The wide fold: clasp the hands, fold, come back up to the clasp, release. A visitor who folds only 60 or 70 %
    of the way comes back up from there: formerly the come-back leg (and the release after it) armed only when the
    fold reached 70 % - 0.50 at 65 %, 0.83 at 70 %, and the frame rate decided the verdict. Now the come-back leg is
    a return over the fold's path, worth the share of the fold that was held: the score grows smoothly with the
    range, does not depend on the frame rate, and partial range never passes (no repetition counts)."""
    ex = compiled("wide_fold_clasp", "high")
    scores = {}
    for share, fps in ((0.6, 10.0), (0.7, 10.0), (0.7, 30.0)):
        visitor = _Limited(ex, "fold", share)
        run = perform(ex, visitor, Setup("high", 2.6, PEOPLE["mid"], fps=fps), quick(0.3), seed=1)
        legs = closed_legs(run)
        back = next(lg for lg in legs if lg.start == "fold" and lg.goal == "clasp")
        assert back.completed and 0.5 < back.from_share < 0.85, (share, fps, back)
        assert not run.summary.passed and run.summary.reps_counted == 0
        scores[(share, fps)] = run.summary.score
    assert scores[(0.6, 10.0)] < scores[(0.7, 10.0)] < scores[(0.6, 10.0)] + 0.12, scores
    assert abs(scores[(0.7, 10.0)] - scores[(0.7, 30.0)]) < 0.05, scores


class _Limited(Follower):
    """A correct visitor except that one key pose is reached only ``share`` of the way from the leg's start."""

    def __init__(self, ex, key: str, share: float) -> None:
        super().__init__(ex)
        self.key, self.share = key, share

    def _target(self, t, state):
        before = self._path
        super()._target(t, state)
        if self._path != before and self._path is not None and self._path[1] == self.key:
            a = self.ex.poses[self._path[0]].pose.quat
            self._to = qslerp(a, self.ex.poses[self.key].pose.quat, self.share).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ holds
class _HoldGame(Follower):
    """A correct visitor who does not hold the holds: ``sag`` (touches the pose, then sinks ``depth`` of the way back to
    the leg's start within 0.6 s and stays there), ``bounce`` (pulses between the goal and ``depth`` of the way back,
    period ``period``), ``touch`` (rests ``depth`` of the way back and touches the goal for 0.5 s every 2 s)."""

    def __init__(self, ex, mode: str, depth: float, period: float = 1.4) -> None:
        super().__init__(ex)
        self.mode, self.depth, self.period = mode, depth, period
        self._key: tuple[int, int] | None = None
        self._t0 = 0.0

    def quat(self, t, state):
        q = super().quat(t, state)
        if state is None or state.done or state.kind != "hold":
            return q
        lp = self.ex.cycle[state.leg]
        if lp.returning:
            return q
        if (state.rep, state.leg) != self._key:
            self._key, self._t0 = (state.rep, state.leg), t
        u = t - self._t0
        if self.mode == "sag":
            w = min(max((u - 0.3) / 0.6, 0.0), 1.0)
            share = self.depth * w * w * (3.0 - 2.0 * w)
        elif self.mode == "bounce":
            share = self.depth * (0.5 - 0.5 * math.cos(2.0 * math.pi * u / self.period))
        else:
            ph = (u % 2.0) / 2.0
            share = self.depth * (1.0 - math.sin(math.pi * ph / 0.25)) if ph < 0.25 else self.depth
        start = self.ex.poses[lp.start].pose.quat
        q = qslerp(q, start, share).astype(np.float32)
        self.current = q
        return mirror_pose(Pose(q)).quat if self.mirror else q


HOLD_CASES = ("cross_body_shoulder", "neck_side_tilt", "forward_lunge_hold", "star_stretch")


@pytest.mark.parametrize("ex_id", HOLD_CASES)
@pytest.mark.parametrize("mode,depth", [("sag", 0.5), ("bounce", 1.0), ("bounce", 0.5), ("touch", 1.0)])
def test_a_hold_that_is_not_held_earns_no_repetition_and_no_pass(ex_id: str, mode: str, depth: float):
    """Formerly a visitor who touched the pose and sagged to half the range passed 16/18 exercises with every
    repetition counted on 10, and pulsing back to the start every 1.4 s passed 18/18 (0.82-0.93): the hold's level was
    the mean over *credited* time, dips were not part of it, and a partial-rate hold completed the repetition. Now the
    level is taken over the hold's measured wall time, a bounce costs its stillness, a repetition needs half the hold
    in the pose and still - and a pass needs a repetition. The steady visitor is the reference."""
    ex = compiled(ex_id, "high", repetitions=1)
    setup = Setup("high", 2.6, PEOPLE["mid"], fps=10.0)
    params = RunnerParams(hold_time_scale=0.5)
    run = perform(ex, _HoldGame(ex, mode, depth), setup, params, seed=3)
    holds = [lg for lg in closed_legs(run) if lg.kind == "hold" and not lg.returning]
    assert run.summary.reps_counted == 0 and not run.summary.passed, (mode, depth, outcome(run, ex))
    assert holds and max(lg.score for lg in holds) < 0.8, [round(lg.score, 3) for lg in holds]
    steady = perform(ex, Follower(ex), setup, params, seed=3)
    assert steady.summary.passed and steady.summary.score > 0.9, outcome(steady, ex)
    assert run.summary.score < steady.summary.score - 0.15


def test_a_visitor_who_never_reaches_the_pose_does_not_pass():
    """The clasp push at 70 % of the push: formerly 0.733 and passed with 0/4 repetitions, carried by the weight-1
    hold in the start pose. The hold in the start pose is part of the return now (weight 0.5, worth the share of the
    pose the visitor came back from), and a pass needs a counted repetition."""
    ex = compiled("clasp_push_forward", "high", repetitions=None)
    start_hold = ex.cycle[-1]
    assert start_hold.kind == "hold" and start_hold.returning and start_hold.weight == 0.5
    run = perform(ex, Follower(ex, reach=0.7), Setup("high", 2.6, PEOPLE["mid"], fps=10.0), quick(0.5), seed=7)
    assert not any(s.in_pose for s in run.states if not ex.cycle[s.leg].returning)
    assert not run.summary.passed and run.summary.reps_counted == 0 and run.summary.score < 0.7, outcome(run, ex)


@pytest.mark.parametrize("ex_id", LIBRARY_IDS)
def test_sixty_percent_of_the_range_never_enters_the_pose(ex_id: str):
    """Pose entry needs the precision grade *and* the path (``RunnerParams.enter_phase``): 60 % of a small movement
    sat inside the absolute tolerance, so 60 % of the neck tilt and of the side lunge passed while 85 % of the overhead
    reach failed. 60 % of the range never enters the pose now, on any exercise."""
    k = LIBRARY_IDS.index(ex_id)
    camera = ("high", "low")[k % 2]
    ex = compiled(ex_id, camera)
    run = perform(ex, Follower(ex, reach=0.6), Setup(camera, 2.6, PEOPLE["mid"], fps=10.0), patient(), seed=71 + k,
                  stop=first_hold_done)
    entered = [s for s in run.states if s.in_pose and not ex.cycle[s.leg].returning]
    assert not entered, f"{ex_id}: in the pose at 60 % of the range ({len(entered)} frames)"


def test_a_visitor_who_counts_the_hold_and_follows_the_timeline_is_not_left_behind():
    """A visitor who performs the authored timeline at its own pace (leaving every hold when its seconds are up, from
    the moment they arrived) while landmarks drop out: formerly the hold clock froze on every frame with a dropped
    landmark (10-18 % of them), the runner closed the hold after the visitor had started back, the return never armed,
    and the runner stayed a leg behind (neck side tilt 0.000). Short gaps are bridged now, the hold counts from the
    arrival in the pose, and every leg continues where the previous one left the visitor."""
    ex = compiled("neck_side_tilt", "high", repetitions=1)
    visitor = _OpenLoop(ex, pause_s=0.3)
    run = perform(ex, visitor, Setup("high", 2.6, PEOPLE["mid"], fps=10.0, dropout=0.03), RunnerParams(), seed=6)
    o = outcome(run, ex)
    assert run.done and o.reps == 1 and o.score > HIGH, o


class _OpenLoop(Hv.Visitor):
    """The authored timeline at the authored tempo, ignoring the runner: every move takes its seconds, every hold its
    seconds after the pose is reached, plus ``pause_s``; then the last pose."""

    def __init__(self, ex, pause_s: float = 0.0, start_s: float = 0.5) -> None:
        self.segments = []
        t = start_s
        cur = np.asarray(ex.poses[ex.cycle[0].start].pose.quat, dtype=np.float32)
        for lp in ex.cycle:
            goal = np.asarray(ex.poses[lp.goal].pose.quat, dtype=np.float32)
            if lp.kind == "move":
                self.segments.append((t, t + lp.seconds, cur, goal))
                t += lp.seconds + pause_s
                cur = goal
            else:
                t += lp.seconds
        self.end, self.last = t, cur
        self.first = np.asarray(ex.poses[ex.cycle[0].start].pose.quat, dtype=np.float32)

    def quat(self, t, state):
        q = self.first
        for t0, t1, a, b in self.segments:
            if t >= t1:
                q = b
            elif t >= t0:
                w = (t - t0) / max(t1 - t0, 1e-6)
                return qslerp(a, b, w * w * (3.0 - 2.0 * w)).astype(np.float32)
        return q


# ------------------------------------------------------------------------------------------------------------ hiding
class _Lazy(Follower):
    """A correct visitor except one limb, which stays as in the cycle's start pose."""

    LIMBS = {"l_arm": ("l_shoulder", "l_elbow", "l_wrist", "l_hand_tip"),
             "r_arm": ("r_shoulder", "r_elbow", "r_wrist", "r_hand_tip"),
             "l_leg": ("l_hip", "l_knee", "l_ankle", "l_toe")}
    LANDMARKS = {"l_arm": ("l_elbow", "l_wrist", "l_hand"), "r_arm": ("r_elbow", "r_wrist", "r_hand"),
                 "l_leg": ("l_knee", "l_ankle", "l_heel", "l_big_toe", "l_small_toe")}

    def __init__(self, ex, limb: str) -> None:
        super().__init__(ex)
        from posekiosk.core.skeleton_def import JOINT_INDEX
        self.idx = [JOINT_INDEX[j] for j in self.LIMBS[limb]]
        self.s0 = np.asarray(ex.poses[ex.cycle[0].start].pose.quat, dtype=np.float32)

    def quat(self, t, state):
        q = np.array(super().quat(t, state), dtype=np.float32, copy=True)
        q[self.idx] = self.s0[self.idx]
        return q


@pytest.mark.parametrize("ex_id,limb", [("wide_fold_clasp", "l_leg"), ("standing_side_bend", "l_arm"),
                                        ("standing_knee_hug", "l_leg"), ("forward_lunge_hold", "r_arm")])
def test_hiding_the_limb_that_is_wrong_never_pays(ex_id: str, limb: str):
    """A visitor leaves one limb as in the start pose; seen, that costs score. Formerly, with the limb not reported
    (outside the picture, behind something), the frames counted on what was left: 0.62 -> 0.98 (wide fold), 0.45 ->
    0.85 (forward lunge). A frame that lacks part of what the leg moves, or a good part of the constraints, that the
    view shows clearly is not a measurement now: hiding scores at most what being seen scores."""
    ex = compiled(ex_id, "high", repetitions=1)
    setup = Setup("high", 2.6, PEOPLE["mid"], fps=10.0)
    params = RunnerParams(hold_time_scale=0.4)
    seen = perform(ex, _Lazy(ex, limb), setup, params, seed=3)
    hidden = perform(ex, _Lazy(ex, limb), setup, params, seed=3, hide=lambda t, s: _Lazy.LANDMARKS[limb])
    assert hidden.summary.score <= seen.summary.score + 0.02, (seen.summary.score, hidden.summary.score)
    assert not hidden.summary.passed


# ------------------------------------------------------------------------------------------------------ facing, view
class _SameSide(Follower):
    """Repeats the first side on the second (the mirror image of what a right-side leg asks)."""

    def quat(self, t, state):
        q = super().quat(t, state)
        if self.ex.cycle[next_leg(state)[1]].side == "right":
            return mirror_pose(Pose(q)).quat
        return q


def test_a_side_planned_with_its_own_facing_is_not_credited_from_the_other_sides_facing():
    """The side lunge on the level camera turns the visitor between the sides because from one facing the camera
    cannot tell the left lunge from the right one. A visitor who never turns and repeats the left lunge passed (24/24
    runs, 0.70-0.76); the turn cue stayed up but the right legs were graded from where the visitor stood. Now a side
    with a facing of its own is measured only in its facing range (with the turn cue): nothing to credit."""
    ex = compiled("side_lunge", "low")
    assert Hv.turns_between_sides(ex)
    run = perform(ex, _SameSide(ex), Setup("low", 2.6, PEOPLE["mid"], fps=8.0), quick(0.25), seed=7,
                  heading_fn=lambda t: math.radians(60.0))
    right = [lg for lg in closed_legs(run) if lg.side == "right" and not lg.returning]
    assert right and max(lg.score for lg in right) < 0.1, [(lg.kind, round(lg.score, 3)) for lg in right]
    assert not run.summary.passed and run.summary.score < 0.2, outcome(run, ex)
    told = {c.key for s in run.states if s.side == "right" for c in s.cues}
    assert "facing.turn_right" in told


def test_a_visitor_beside_the_cameras_axis_is_graded_on_the_view_the_camera_has():
    """The quad stretch on the level camera is planned side-on (+60 deg). A visitor 0.8 m beside the camera's axis
    who shows the camera that view is turned 17 deg less in the world: formerly the self-occlusion tables were looked
    up at the world heading (0.6 m beside it at 2.0 m: coverage 0, "cannot see", score 0.000). Visibility, the facing
    check and the turn cue are camera-relative now (``matcher.view_bearing``)."""
    ex = compiled("standing_quad_stretch", "low")
    setup = Setup("low", 2.6, PEOPLE["mid"], lateral_m=0.8, fps=8.0)
    assert Hv.framing(ex, setup) == 1.0
    bearing = math.atan2(-0.8, 2.6)  # the heading facing the camera from there
    turner = Turner(ex)
    run = perform(ex, Follower(ex), setup, quick(0.25), seed=13, turner=turner)
    o = outcome(run, ex)
    # The runner reports the target in the world frame: the planned view plus the bearing toward the camera.
    first = run.states[5]
    assert first.facing_target == pytest.approx(Hv.leg_facing(ex, first.leg) + bearing, abs=1e-6)
    assert run.done and o.reps == 1 and o.score > HIGH, o
    assert np.mean([s.facing_ok for s in run.states if s.visible and not s.turning]) > 0.9


# ------------------------------------------------------------------------------------------------ real confidences
class _NetworkConfidences(Hv.Degrader):
    """A pose network's confidences on top of the harness's degradation: landmarks the body hides from the camera
    (the body-volume ray test at the visitor's true heading) are reported with confidence ``hidden_conf`` and 10 px
    more noise; visible ones with 0.9."""

    def __init__(self, setup, seed, person, hidden_conf: float = 0.3) -> None:
        super().__init__(setup, seed)
        self.person, self.hidden_conf = person, hidden_conf
        self.rng2 = np.random.default_rng([seed, 11])
        self.heading = 0.0
        self.quat = None

    def apply(self, obs):
        obs = super().apply(obs)
        if self.quat is None:
            return obs
        scale = self.person.scale()
        lm, _ = pose_landmarks(self.quat, scale)
        root = self.setup.root
        local = np.asarray(lm, dtype=np.float64)
        # visibility_for_headings expects the visitor on the camera axis at a distance; use the setup's distance.
        vis = visibility_for_headings(local[None], scale.stature_m, self.setup.cam, float(-root[2]),
                                      np.array([self.heading], dtype=np.float32))[0, 0]
        base = obs.conf[:NUM_BASE_LANDMARKS]
        hidden = (vis[:NUM_BASE_LANDMARKS] < 0.5) & (base > 0.0)
        base[(base > 0.0) & ~hidden] = 0.9
        base[hidden] = self.hidden_conf
        obs.xy[:NUM_BASE_LANDMARKS][hidden] += self.rng2.normal(0.0, 10.0, size=(int(hidden.sum()), 2)).astype(np.float32)
        fill_derived_observation(obs)
        return obs


def test_a_side_views_trunk_counts_as_seen_with_a_networks_confidences():
    """The crossed-leg fold is planned side-on (+60 deg) on the level camera. A pose network reports the far shoulder
    and hip with a low confidence; the trunk, neck and face midpoints took the *smaller* parent confidence, so the side
    view's trunk read as not seen and every correct visitor failed (0.13-0.37). A midpoint of two reported landmarks
    takes the larger one now - the region between them is in view, as the planner models it."""
    ex = compiled("crossed_leg_fold", "low", repetitions=1)
    setup = Setup("low", 2.6, PEOPLE["mid"], fps=8.0)
    visitor = Follower(ex)
    degrade = _NetworkConfidences(setup, 11, setup.person)
    turner = Turner(ex)

    def heading(t, state=None):
        return turner(t, state)

    # perform() with the network's confidences: drive the loop by hand (the harness's degrader is fixed).
    from posekiosk.scoring.runner import ExerciseRunner
    from posekiosk.scoring.synth import synth_observation
    runner = ExerciseRunner(ex, setup.runner_scale(), setup.cam, quick(0.3))
    rng = np.random.default_rng(11)
    state = None
    for i in range(int(120 * setup.fps)):
        t = i / setup.fps
        q = visitor.quat(t, state)
        psi = turner(t, state)
        degrade.quat, degrade.heading = q, psi
        obs = synth_observation(q, setup.person.scale(), setup.cam, setup.root, psi, noise_px=3.0, sigma_px=6.0, rng=rng)
        state = runner.update(degrade.apply(obs), setup.root, t)
        if state.done:
            break
    summary = runner.summary()
    assert summary.done and summary.reps_counted == 1 and summary.score > HIGH, summary.score
