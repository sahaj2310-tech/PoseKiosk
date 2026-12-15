"""The built-in exercise library: ``library/*.exercise.json`` and ``library/courses.json``.

* every file validates, is in the canonical text of ``posekiosk.posekit.io``, and compiles for the nominal kiosk camera
  with no warning other than predicted self-occlusion;
* ids are unique, the 13 deck exercises are present and the library exceeds 14 exercises, texts are bilingual;
* the R9 safety corrections hold: the scored targets reach R9's full-credit values and, with the runner's allowed
  overshoot, stay under R9's ceilings (sub-maximal neck extension, capped reach);
* courses, the duel pool and the pose-wall pool refer to existing exercises and keep their rules (budgets with the
  visitor flow's own transition times, forward folds last and gated, no balance item after a fold, duel and wall
  exercises planned facing the screen, wall poses told apart), and the application's two readers see them as authored;
* every exercise passes the synthetic-performance criteria (research/library_check/simulate.py runs the same with
  full timelines): a correct performance at the recommended facing with 3 px noise scores > 0.85 and completes every
  repetition, standing still scores < 0.1 and never completes a leg, and a half-range performance lands clearly in
  between. One repetition, holds scaled to 30 % and 8 frames per second keep it fast;
* the supported variant of the standing quadriceps stretch (free hand on a rail) scores like the deck version.
"""
from __future__ import annotations

import json
import math
import re
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from posekiosk.core.rot import qslerp
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX
from posekiosk.core.types import BodyScale, CompiledExercise, Pose
from posekiosk.kinematics.anatomy import to_quat
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.kinematics.poseops import mirror_pose
from posekiosk.posekit import io
from posekiosk.posekit.compiler import CompileReport, compile_report, nominal_camera
from posekiosk.scoring.identify import PoseIdentifier
from posekiosk.scoring.matcher import heading_grid
from posekiosk.scoring.runner import EVENT_LEG_COMPLETE, EVENT_LEG_TIMEOUT, ExerciseRunner, RunnerParams, RunnerState
from posekiosk.scoring.synth import synth_observation

LIBRARY = Path(__file__).resolve().parents[2] / "library"
FILES = sorted(LIBRARY.glob("*" + io.EXERCISE_SUFFIX))
IDS = [p.name[: -len(io.EXERCISE_SUFFIX)] for p in FILES]
CAM = nominal_camera()
SCALE = BodyScale.default(1.70)
ROOT = np.array([0.0, 0.0, -2.6], dtype=np.float32)

#: The 13 exercises of the company deck (E01-E13), by library id.
DECK = (
    "neck_side_tilt", "neck_extension_flexion", "clasp_push_forward", "hands_behind_back_opener", "overhead_triceps",
    "cross_body_shoulder", "standing_side_bend", "crossed_leg_fold", "wide_fold_clasp", "standing_knee_hug",
    "standing_quad_stretch", "wide_squat_shoulder_twist", "forward_lunge_hold",
)
HEAD_DOWN = {"crossed_leg_fold", "wide_fold_clasp"}
#: Compile-time findings that are information, not defects: salient parts predicted hidden at the recommended facing
#: (hands behind the head or back, the far arm of a side-on pose, the far ear of a turned head), and coverage below the
#: gate for part of the planner's robustness population (2.0-3.2 m, 1.10-1.95 m tall): mostly small children close to
#: the 1.9 m totem camera, which looks steeply down on them, and the side lunge's bent knee, which comes toward the
#: camera from the front for visitors far away (its duel use needs the front; the warning names the 60 deg
#: alternative). They describe the installation, not a defect of the file.
#: ``out_of_frame`` is installation advice from the framing check (a raised hand of a tall visitor above the picture of
#: the nominal camera looking down, a foot of a visitor standing at 2.0 m below it), not an authoring error.
ALLOWED_WARNINGS = {"hidden", "low_coverage", "out_of_frame"}
#: The one library exercise whose sides one camera cannot tell apart: which leg crosses in front differs by less than
#: two tolerances from every direction, while the fold itself is the same on both sides.
SIDES_ALIKE = {"crossed_leg_fold"}
#: R9 (research/notes/R9_exercise_specs.md, section 5) criteria with a full-credit value F and a "do not reward beyond"
#: ceiling: (exercise, keyframe, measure, F, ceiling). Measures in degrees, see :data:`MEASURES`.
R9_RANGES = (
    ("neck_side_tilt", "left", "head_roll", 30.0, 45.0),  # E01
    ("neck_extension_flexion", "up", "head_up", 35.0, 55.0),  # E02 1a: sub-maximal look-up, not "face to the sky"
    ("neck_extension_flexion", "down", "head_down", 30.0, 50.0),  # E02 1b
    ("hands_behind_back_opener", "open", "arm_off_trunk", 22.0, 50.0),  # E04 A3 arms lift off the back, upright
    ("hands_behind_back_opener", "open", "head_up", 10.0, 40.0),  # E04 A5 optional gaze up
    ("hands_behind_back_opener", "bow", "head_down", 25.0, 50.0),  # E04 B1
    ("cross_body_shoulder", "left", "head_yaw", 35.0, 70.0),  # E06 head turned away from the reach
    ("standing_side_bend", "left", "trunk_lat", 15.0, 35.0),  # E07 trunk chord, not "as far as possible"
    ("wide_fold_clasp", "fold", "arm_off_trunk", 40.0, 75.0),  # E09 clasped arms off the back
    ("standing_knee_hug", "left", "hip_flexion", 95.0, 135.0),  # E10 knee height, not the instructor's depth
    ("standing_quad_stretch", "left", "thigh_behind", -8.0, 25.0),  # E11 thigh about vertical, knee not pulled back
    ("wide_squat_shoulder_twist", "press_left", "trunk_twist", 30.0, 60.0),  # E12 shoulder-in twist
)

_REPORTS: dict[str, CompileReport] = {}


def report_of(ex_id: str) -> CompileReport:
    """Compiled exercise for the nominal camera (cached for the module)."""
    if ex_id not in _REPORTS:
        _REPORTS[ex_id] = compile_report(io.load_exercise(LIBRARY / f"{ex_id}{io.EXERCISE_SUFFIX}"), CAM)
    return _REPORTS[ex_id]


def courses() -> dict:
    return json.loads((LIBRARY / "courses.json").read_text(encoding="utf-8"))


def frontal(c: CompiledExercise) -> bool:
    """Planned facing within the session library's ``FRONT_DEG`` of the screen (no "turn sideways" intro)."""
    from posekiosk.app.session.library import FRONT_DEG

    return abs((math.degrees(c.facing) + 180.0) % 360.0 - 180.0) <= FRONT_DEG


# ------------------------------------------------------------------------------------------------------- the files
def test_library_has_the_deck_and_more_with_unique_ids():
    items = io.discover_library(LIBRARY, include_user=False)
    assert [i.id for i in items] == sorted(set(IDS)) and len(IDS) == len(set(IDS))
    assert all(i.ok and not i.errors for i in items), [(i.id, [str(e) for e in i.errors]) for i in items if not i.ok]
    assert set(DECK) <= set(IDS) and len(IDS) > 14
    for item in items:
        ex = item.exercise
        assert ex.id == item.path.name[: -len(io.EXERCISE_SUFFIX)]
        for text in (ex.name, ex.about):
            assert text.get("ko", "").strip() and text.get("en", "").strip() and text["en"].isascii()
        assert ex.cues and all(c.get("ko") and c.get("en") for c in ex.cues.values())
        assert {"start"} <= set(ex.cues)
        assert ex.timeline and ex.repetitions >= 1


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_file_is_canonical_and_compiles_cleanly(path: Path):
    text = path.read_text(encoding="utf-8")
    ex = io.loads_exercise(text, path.name)
    assert io.dumps_exercise(ex) == text, "not in canonical form: run research/library_check/canonical.py --fix"
    report = report_of(ex.id)
    c = report.compiled
    allowed = ALLOWED_WARNINGS | ({"sides_indistinguishable"} if ex.id in SIDES_ALIKE else set())
    unexpected = [str(w) for w in report.warnings if w.code not in allowed]
    assert not unexpected, unexpected
    assert c.cycle and c.repetitions == ex.repetitions
    lo, hi = c.facing_range
    assert lo <= c.facing <= hi
    for pose in c.poses.values():  # authored poses keep at least one foot on the floor
        assert pose.support[0] or pose.support[1]
    # The nominal camera serves every library exercise with one facing (no turn between the sides).
    assert all(lp.facing is None and lp.facing_range is None for lp in c.cycle)


def test_the_compiler_tells_the_sides_of_every_one_sided_exercise_apart_but_one():
    """The side check (concern 'sides indistinguishable'): from its planned facing the nominal camera tells the left
    side from the right side of every alternating library exercise except the crossed-leg fold, which is declared
    indistinguishable (the runner then reports no per-side results) with a warning that gives the score a visitor
    doing the other side would still get. (Which leg crosses in front is depth only from the front and differs by
    less than two tolerances even side-on, while the fold is the same on both sides.)"""
    for ex_id in IDS:
        report = report_of(ex_id)
        c = report.compiled
        alternating = any(lp.side == "right" for lp in c.cycle)
        assert c.sides_distinguishable == (ex_id not in SIDES_ALIKE or not alternating), ex_id
        codes = [w.code for w in report.warnings]
        assert ("sides_indistinguishable" in codes) == (ex_id in SIDES_ALIKE), (ex_id, codes)
    warning = next(w for w in report_of("crossed_leg_fold").warnings if w.code == "sides_indistinguishable")
    score = int(re.search(r"would still score about (\d+) %", warning.en).group(1))  # type: ignore[union-attr]
    assert score >= 70 and f"{score}%" in warning.ko


def _lm(quat: np.ndarray) -> np.ndarray:
    """Body-frame landmarks of a pose (+X the person's left, +Y up, +Z forward)."""
    return pose_landmarks(quat)[0].astype(np.float64)


def _mid(lm: np.ndarray, a: str, b: str) -> np.ndarray:
    return 0.5 * (lm[LANDMARK_INDEX[a]] + lm[LANDMARK_INDEX[b]])


def _line(lm: np.ndarray, a: str, b: str) -> np.ndarray:
    return lm[LANDMARK_INDEX[b]] - lm[LANDMARK_INDEX[a]]


def _between(u: np.ndarray, v: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))


def _pitch(lm: np.ndarray) -> float:
    """Elevation of the ear-midpoint -> nose line (degrees, up positive)."""
    d = lm[LANDMARK_INDEX["nose"]] - _mid(lm, "l_ear", "r_ear")
    return math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))


def _deg(y: float, x: float) -> float:
    return math.degrees(math.atan2(y, x))


_REST_PITCH = _pitch(_lm(Pose.rest().quat))
#: R9's formulas on the stick figure: head roll = ear line against the shoulder line; head pitch relative to neutral
#: standing; head yaw of the ear-midpoint -> nose line; trunk side bend = the hip-mid -> shoulder-mid chord; arm or thigh
#: against the trunk line (shoulder-mid -> hip-mid); thigh behind vertical in the sagittal plane (behind = +); trunk
#: twist = shoulder line against the hip line about vertical.
MEASURES = {
    "head_roll": lambda lm: abs(_deg(*_line(lm, "r_ear", "l_ear")[[1, 0]])
                                - _deg(*_line(lm, "r_shoulder", "l_shoulder")[[1, 0]])),
    "head_up": lambda lm: _pitch(lm) - _REST_PITCH,
    "head_down": lambda lm: _REST_PITCH - _pitch(lm),
    "head_yaw": lambda lm: abs(_deg(*(lm[LANDMARK_INDEX["nose"]] - _mid(lm, "l_ear", "r_ear"))[[0, 2]])),
    "trunk_lat": lambda lm: abs(_deg(*(_mid(lm, "l_shoulder", "r_shoulder") - _mid(lm, "l_hip", "r_hip"))[[0, 1]])),
    "arm_off_trunk": lambda lm: _between(_line(lm, "l_shoulder", "l_elbow"),
                                         _mid(lm, "l_hip", "r_hip") - _mid(lm, "l_shoulder", "r_shoulder")),
    "hip_flexion": lambda lm: _between(_line(lm, "l_hip", "l_knee"),
                                       _mid(lm, "l_hip", "r_hip") - _mid(lm, "l_shoulder", "r_shoulder")),
    "thigh_behind": lambda lm: _deg(-_line(lm, "l_hip", "l_knee")[2], -_line(lm, "l_hip", "l_knee")[1]),
    "trunk_twist": lambda lm: abs(_deg(*_line(lm, "r_shoulder", "l_shoulder")[[2, 0]])
                                  - _deg(*_line(lm, "r_hip", "l_hip")[[2, 0]])),
}


@pytest.mark.parametrize("ex_id,key,measure,full,ceiling", R9_RANGES,
                         ids=[f"{r[0]}-{r[1]}-{r[2]}" for r in R9_RANGES])
def test_targets_reach_r9_full_credit_and_stay_under_its_ceilings(ex_id, key, measure, full, ceiling):
    """The goal earns R9's full credit, and the farthest pose the runner still counts as on target - the move toward
    the goal continued by ``safe_overshoot`` of its excursion, joint by joint - stays under R9's ceiling."""
    c = report_of(ex_id).compiled
    f = MEASURES[measure]
    goal = c.poses[key].pose.quat
    assert f(_lm(goal)) >= full, (ex_id, key, f(_lm(goal)))
    legs = [leg for leg in c.cycle if leg.kind == "move" and leg.goal == key]
    assert legs
    for leg in legs:
        farthest = qslerp(c.poses[leg.start].pose.quat, goal, 1.0 + c.safe_overshoot)
        assert f(_lm(farthest)) <= ceiling, (ex_id, leg.start, key, f(_lm(farthest)), c.safe_overshoot)


# ----------------------------------------------------------------------------------------------------- courses
def _nominal(c: CompiledExercise, repetitions: int | None = None, hold_scale: float = 1.0) -> float:
    cycle = sum(p.seconds * (hold_scale if p.kind == "hold" else 1.0) for p in c.cycle)
    return cycle * int(c.repetitions if repetitions is None else repetitions)


#: The application's session and admin packages (the course readers) live in the application work, which is rebuilt
#: elsewhere and is not always present in a checkout of the core: the course tests run whenever it is.
_APP_ABSENT = "the application package (posekiosk.app.session / posekiosk.app.admin) is not in this checkout"


def test_courses_refer_to_existing_exercises_and_keep_their_rules():
    flow = pytest.importorskip("posekiosk.app.session.flow", reason=_APP_ABSENT)

    doc = courses()
    assert doc["schema"] == "posekiosk.courses/1"
    # The time around every course item is the visitor flow's: intro, "ready", result; non-frontal items get the
    # longer intro that also reads the facing instruction.
    transition = flow.COURSE_INTRO_S + flow.COURSE_READY_S + flow.COURSE_RESULT_S
    turn = flow.COURSE_INTRO_TURN_S - flow.COURSE_INTRO_S
    assert doc["timing"] == {"transition_seconds": transition, "turn_extra_seconds": turn}
    ids = [c["id"] for c in doc["courses"]]
    assert len(ids) == len(set(ids)) and {"walkup_90s", "stretch_3min", "full_course"} <= set(ids)
    for gate in doc["gates"].values():
        assert gate["title"]["ko"] and gate["title"]["en"] and gate["notice"]["ko"] and gate["notice"]["en"]
    for course in doc["courses"]:
        assert course["name"]["ko"] and course["name"]["en"] and course["about"]["ko"] and course["about"]["en"]
        items = course["items"]
        seq = [i["exercise"] for i in items]
        assert set(seq) <= set(IDS), set(seq) - set(IDS)
        assert len(seq) == len(set(seq))  # the session reader drops repeated ids
        total = 0.0
        for item in items:
            assert set(item) <= {"exercise", "repetitions", "hold_scale", "gate"}
            assert int(item.get("repetitions", 1)) >= 1 and 0.0 < float(item.get("hold_scale", 1.0)) <= 1.0
            assert item.get("gate") is None or item["gate"] in doc["gates"]
            c = report_of(item["exercise"]).compiled
            total += _nominal(c, item.get("repetitions"), float(item.get("hold_scale", 1.0))) + transition
            total += 0.0 if frontal(c) else turn
        if course["budget_seconds"] is not None:
            assert total <= float(course["budget_seconds"]) + 1e-6, (course["id"], total)
        folds = [k for k, e in enumerate(seq) if e in HEAD_DOWN]
        assert all(items[k].get("gate") == "head_down" for k in folds)
        if folds:  # forward folds come last (only the closing upright reset may follow) ...
            assert min(folds) >= len(seq) - len(folds) - 1
        for k in folds:  # ... and are never followed by a balance item
            assert k + 1 == len(seq) or report_of(seq[k + 1]).compiled.category != "balance"
        if course["audience"] == "walkup":  # unattended: no head-down positions, front-observable items first
            assert not folds
            flags = [frontal(report_of(e).compiled) for e in seq]
            assert flags == sorted(flags, reverse=True), (course["id"], flags)
    walkup = next(c for c in doc["courses"] if c["id"] == "walkup_90s")
    assert all(report_of(i["exercise"]).compiled.facing == 0.0 for i in walkup["items"])
    full = next(c for c in doc["courses"] if c["id"] == "full_course")
    assert set(DECK) <= {i["exercise"] for i in full["items"]}
    default = next(c for c in doc["courses"] if c["id"] == doc["default"])
    assert doc["course"] == [i["exercise"] for i in default["items"]]


def test_courses_read_as_authored_by_the_application():
    CoursesDoc = pytest.importorskip("posekiosk.app.admin.courses", reason=_APP_ABSENT).CoursesDoc
    parse_courses = pytest.importorskip("posekiosk.app.session.library", reason=_APP_ABSENT).parse_courses

    doc = courses()
    parsed, pools, problems = parse_courses(doc, IDS)
    assert not problems
    assert [(c.id, c.exercises) for c in parsed] == [(c["id"], [i["exercise"] for i in c["items"]])
                                                    for c in doc["courses"]]
    assert [c.id for c in parsed if c.default] == [doc["default"]]
    assert pools == {"duel": doc["duel"], "wall": doc["wall"]}
    admin = CoursesDoc.from_dict(doc, source="builtin")
    assert [(c.id, c.exercise_ids) for c in admin.courses] == [(c.id, c.exercises) for c in parsed]
    assert admin.default == doc["default"] and admin.pools == pools
    front = {i for i in IDS if frontal(report_of(i).compiled)}
    assert admin.issues(set(IDS), front) == []
    assert {"gates", "timing", "wall_poses"} <= set(admin.to_dict())  # kept when the administrator saves


def test_duel_pool_is_front_observable():
    duel = courses()["duel"]
    assert len(duel) >= 5 and set(duel) <= set(IDS) and len(duel) == len(set(duel))
    for ex_id in duel:
        c = report_of(ex_id).compiled
        assert c.facing == 0.0 and c.category != "balance" and ex_id not in HEAD_DOWN, ex_id


@pytest.mark.parametrize("engine_style", [True, False], ids=["as-start_identify", "with-visibility"])
def test_pose_wall_poses_are_told_apart(engine_style: bool):
    doc = courses()
    wall = doc["wall"]
    # The session's built-in wall steps through its pool three entries at a time: a pool size that is a multiple of 3
    # would show only a third of it.
    assert len(wall) >= 3 and len(wall) % 3 != 0 and len(wall) == len(set(wall))
    candidates = {}
    for entry in doc["wall_poses"]:
        ex_id, _, key = entry.partition("#")
        c = report_of(ex_id).compiled
        assert ex_id in wall and key in c.poses and c.facing == 0.0, entry
        candidates[entry] = c.poses[key]
    assert {e.partition("#")[0] for e in doc["wall_poses"]} == set(wall)
    if engine_style:  # as posekiosk.engine.pipeline builds it for start_identify
        ident = PoseIdentifier(candidates, SCALE)
    else:
        ident = PoseIdentifier(candidates, SCALE, vis_headings=report_of(wall[0]).compiled.vis_headings,
                               expected_heading=0.0)
    headings = heading_grid(0.0, 30.0, 10.0)
    rng = np.random.default_rng(5)
    for label, pose in candidates.items():
        obs = synth_observation(pose.pose.quat, SCALE, CAM, ROOT, 0.0, noise_px=3.0, rng=rng)
        assert ident.identify(obs, CAM, ROOT, headings).best == label
    obs = synth_observation(Pose.rest().quat, SCALE, CAM, ROOT, 0.0, noise_px=3.0, rng=rng)
    assert ident.identify(obs, CAM, ROOT, headings).best is None


# -------------------------------------------------------------------------------------------------- performances
def _next_leg(state: RunnerState | None) -> tuple[int, int]:
    if state is None:
        return 0, 0
    if EVENT_LEG_COMPLETE in state.events or EVENT_LEG_TIMEOUT in state.events:
        leg = state.leg + 1
        return (state.rep + 1, 0) if leg >= state.leg_count else (state.rep, leg)
    return state.rep, state.leg


class _Follower:
    """A visitor who follows the coach at the authored tempo; ``reach`` < 1 stops part of the way (half range)."""

    def __init__(self, ex: CompiledExercise, reach: float = 1.0, react_s: float = 0.3) -> None:
        self.ex, self.reach, self.react_s = ex, reach, react_s
        self.current = ex.poses[ex.cycle[0].start].pose.quat.copy()
        self._from = self._to = self.current
        self._t0, self._dur = 0.0, 1.0
        self._leg: tuple[int, int] | None = None
        self._path: tuple[str, str] | None = None

    def quat(self, t: float, state: RunnerState | None) -> np.ndarray:
        leg = _next_leg(state)
        if leg != self._leg and not (state is not None and state.done):
            self._leg = leg
            plan = self.ex.cycle[leg[1]]
            if (plan.start, plan.goal) != self._path:
                self._path = (plan.start, plan.goal)
                a, b = self.ex.poses[plan.start].pose.quat, self.ex.poses[plan.goal].pose.quat
                self._from = self.current
                self._to = b if plan.returning else qslerp(a, b, self.reach).astype(np.float32)
                self._t0, self._dur = t + self.react_s, max(float(plan.seconds), 0.8)
        w = min(max((t - self._t0) / self._dur, 0.0), 1.0)
        self.current = qslerp(self._from, self._to, w * w * (3.0 - 2.0 * w)).astype(np.float32)
        return self.current


def _perform(c: CompiledExercise, visitor, params: RunnerParams, seconds: float, seed: int, fps: float = 8.0):
    """Returns (summary, legs completed, peak live score on legs that do not return toward the start)."""
    runner = ExerciseRunner(c, SCALE, CAM, params)
    rng = np.random.default_rng(seed)
    state, completed, peak = None, 0, 0.0
    for i in range(int(seconds * fps) + 1):
        t = i / fps
        obs = synth_observation(visitor.quat(t, state), SCALE, CAM, ROOT, c.facing, noise_px=3.0, rng=rng)
        state = runner.update(obs, ROOT, t)
        completed += sum(e == EVENT_LEG_COMPLETE for e in state.events)
        if not c.cycle[state.leg].returning:
            peak = max(peak, state.score)
        if state.done:
            break
    return runner.summary(), completed, peak


class _Still:
    def quat(self, t: float, state: RunnerState | None) -> np.ndarray:
        return Pose.rest().quat


QUICK = RunnerParams(hold_time_scale=0.3)
#: For visitors who never arrive: short timeouts so a missed leg ends quickly (the scores are what is checked).
PATIENT = RunnerParams(hold_time_scale=0.3, move_timeout_s=6.0, move_timeout_factor=1.0, hold_timeout_factor=1.0,
                       hold_timeout_extra_s=3.0)


@pytest.mark.parametrize("ex_id", IDS)
def test_synthetic_performances_score_as_expected(ex_id: str):
    c = report_of(ex_id).compiled
    c = replace(c, repetitions=1)
    span = sum(p.seconds for p in c.cycle) + 10.0
    good, _, _ = _perform(c, _Follower(c), QUICK, 3.0 * span, seed=1)
    assert good.done and good.reps_counted == good.reps_total == 1 and good.score > 0.85, (ex_id, good.score)
    still, still_legs, _ = _perform(c, _Still(), PATIENT, min(span, 40.0), seed=2)
    assert still.score < 0.1 and still_legs == 0, (ex_id, still.score, still_legs)
    half, _, peak = _perform(c, _Follower(c, reach=0.5), PATIENT, 4.0 * span, seed=3)
    assert still.score + 0.02 < half.score < good.score - 0.30, (ex_id, still.score, half.score, good.score)
    assert 0.15 <= peak <= 0.90, (ex_id, peak)
    assert math.isfinite(half.score)


def test_supported_quad_stretch_scores_like_the_deck_version():
    """R9: offer E11 with one hand on a rail. The free arm is not scored, so the supported variant loses nothing."""
    c = replace(report_of("standing_quad_stretch").compiled, repetitions=1)
    held = c.poses["left"].pose.quat.copy()
    held[JOINT_INDEX["r_shoulder"]] = to_quat("r_shoulder", abduction=35.0, flexion=10.0)  # hand out to a rail
    held[JOINT_INDEX["r_elbow"]] = to_quat("r_elbow", flexion=20.0)
    poses = dict(c.poses)
    poses["left"] = replace(c.poses["left"], pose=Pose(held))
    poses["left~m"] = replace(c.poses["left~m"], pose=mirror_pose(Pose(held)))
    supported = replace(c, poses=poses)
    span = sum(p.seconds for p in c.cycle) + 10.0
    deck, _, _ = _perform(c, _Follower(c), QUICK, 3.0 * span, seed=11)
    rail, _, _ = _perform(c, _Follower(supported), QUICK, 3.0 * span, seed=11)
    assert deck.done and rail.done and rail.reps_counted == rail.reps_total
    assert rail.score > 0.85 and abs(rail.score - deck.score) < 0.03, (deck.score, rail.score)


def _load_tool(name: str):
    import importlib.util
    import sys

    key = f"_library_check_{name}"
    if key not in sys.modules:  # (registered first: its dataclasses look their module up while it loads)
        path = LIBRARY.parent / "research" / "library_check" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(key, path)
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


def test_the_criteria_tools_cover_the_planning_cameras_and_other_bodies():
    """The library criteria tools measured one body (1.70 m, default proportions) on two cameras (integration review):
    compare_versions.py and simulate.py (common.py) now offer the four planning installations and a 1.60 m, a 1.85 m
    and a 1.25 m child's body, the same in both tools, and compare_versions flags the rows that miss the limits."""
    common, cv = _load_tool("common"), _load_tool("compare_versions")
    assert cv.BODIES == common.BODIES and {"adult170", "adult185", "child125"} <= set(common.BODIES)
    for name in common.BODIES:
        s = common.body_scale(name)
        rest_height = float(pose_landmarks(Pose.rest().quat, s)[0][LANDMARK_INDEX["head_top"], 1])
        assert abs(rest_height - common.BODIES[name][0]) < 1e-3, name
    child, adult = common.body_scale("child125"), BodyScale.default(1.25)
    assert not np.allclose(child.joint_scale, adult.joint_scale)  # a child's proportions, not a small adult's
    m = types.SimpleNamespace(CameraModel=type(CAM), np=np)
    for tool_name, common_name in (("high", "totem"), ("low", "level"), ("bar_top", "bar_top"), ("cam08", "low")):
        a, b = cv._camera(m, tool_name), common.CAMERAS[common_name]
        assert (a.width, a.height) == (b.width, b.height) and np.allclose(a.r_wc, b.r_wc, atol=1e-6), tool_name
        assert abs(a.f - b.f) < 1e-3 and abs(a.height_m - b.height_m) < 1e-6, tool_name
    row = {k: {"score": 0.0, "reps": "0/0"} for k in cv.VISITORS}
    row["correct"] = {"score": 0.979, "reps": "1/1"}
    row |= {"still": {"score": 0.002, "reps": "0/1"}, "p70": {"score": 0.652, "reps": "0/1"},
            "mirror": {"score": 0.128, "reps": "0/1"}}
    assert cv.criteria_failures(row) == ["wrong side 0.128"]  # the side lunge on the 0.8 m camera
    row["p70"]["score"] = 0.711
    assert cv.criteria_failures(row) == ["70 % 0.711", "wrong side 0.128"]
