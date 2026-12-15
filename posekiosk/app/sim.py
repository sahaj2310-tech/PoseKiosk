"""SimulatedEngine: an in-process stand-in for the engine that speaks the real protocol (docs/APP_CONTRACT.md 4, 6.4, 7).

Virtual visitors are canonical-skeleton poses animated through time - they walk in, stand, breathe, raise a hand to
join, point at menu tiles with a hand cursor, follow exercises like a careful visitor (a reaction time, their own tempo,
reach a little short of the goal at most), turn to the heading an exercise is planned for, strike a pose when a quiz
asks for one, and leave. Each frame they are projected through a :class:`~posekiosk.core.camera.CameraModel` with
:func:`posekiosk.scoring.synth.synth_observation`, evaluated by the real :class:`~posekiosk.scoring.runner.ExerciseRunner`,
and drawn into a synthetic NV12 camera image: a dim room with a soft, clearly visible body silhouette of every
visitor, built from their projected landmarks so overlay alignment can be judged by eye.

**The library is the real one** when ``library/*.exercise.json`` exists: every file is compiled with
:mod:`posekiosk.posekit` for the nominal camera (the simulator's camera has the same height, pitch and field of view),
``courses.json`` provides the course and the duel / wall pools. Without the files a small built-in library of
hand-built exercises is used. ``hello`` carries both forms: full exercise infos (``exercises``, with key poses and
legs for the coach) like a development engine would, and the engine's ``library`` / ``courses`` fields. The library
is compiled lazily, on the simulator's own thread when it serves a connection.

Every message is produced with :func:`posekiosk.core.protocol.encode` and the pixels go through a real shared-memory
:class:`~posekiosk.core.frames.FrameRing`, so the app's link decodes exactly what the engine would send. Frames carry the
smoothed landmarks and their velocity (``xy_s``, ``vxy``) for latency-compensated drawing; while serving, frames are
stamped with the host's monotonic clock like a camera arrival (stepping by hand keeps virtual stamps, deterministic).

Commands: ``ping``, ``set_mode``, ``set_players``, ``release_players``, ``engage``, ``start_exercise`` (by id or
inline), ``stop_exercise``, ``preview_exercise``, ``capture_pose`` (answered after the capture window),
``pose_from_image`` (the studio's photo import: a library key pose chosen by the picture's content, nobody in a blank
picture; answered after a moment), ``start_identify`` / ``stop_identify`` (``identify_result`` events from the
visitor's pose through :class:`posekiosk.scoring.identify.PoseIdentifier`), ``get_status``, ``reload_library``,
``set_zone``, ``set_config``, ``set_camera``, ``shutdown``. People carry ``body_evidence`` like the engine's tracker.

The virtual visitors perform an exercise the way ``research/library_check/common.py``'s ``Follower`` does (``FOLLOW_*``:
the compiled key poses at the coached tempo, facing the planned heading), and the virtual perception claims a landmark
uncertainty scaled to this image's size and the confidence of a clearly seen landmark, so a careful visitor scores
what the library checks expect (0.85-0.99 on every library exercise) rather than an artefact of the simulation. Feature packages plug in their own simulator support (APP_CONTRACT 7: "the package that
needs a command in the simulator adds it there"): ``posekiosk.app.studio.simsupport`` (preview, inline try-it, capture,
engage - preferred over the fallbacks here) and ``posekiosk.app.admin.simext`` (calibration, recording, camera, zone,
library reload, hello / status extras).

Scenarios: ``attract | approach | join | menu | course | duel | wall | tour | studio`` (``tour`` cycles course ->
duel -> wall with timed visitors; its course is three exercises long so that the body quiz appears). Everything is
deterministic for a given seed: time inside the simulator is virtual (``frame_index * speed / fps``) and every random
choice comes from one seeded generator; only the wall-clock pacing of the background thread is real time.

The hand-cursor convention used here: ``hand_cursor = {"l": [u, v, active], "r": [u, v, active]}`` with ``u, v`` in
0..1 of a shoulder-anchored reach box *as the visitor sees it in the mirror* (``u`` grows toward the visitor's own
right, ``v`` grows downward; head top = 0, shoulder height = 1). The engine sends ``{x, y, active}``; the app accepts
both (APP_CONTRACT 7.1).
"""
from __future__ import annotations

import collections
import itertools
import logging
import math
import multiprocessing.connection as mpc
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core import protocol
from ..core.camera import CameraModel
from ..core.frames import FrameRing
from ..core.rot import q_from_two_vectors, qslerp, rot_y
from ..core.skeleton_def import (
    JOINT_INDEX,
    LANDMARK_INDEX,
    LANDMARK_NAMES,
    NUM_BASE_LANDMARKS,
    NUM_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_GROUP,
    SEGMENT_NAMES,
)
from ..core.types import BodyScale, Pose
from ..kinematics.anatomy import mirror_spec, pose_from_spec
from ..kinematics.fk import fill_derived_observation, pose_landmarks
from ..scoring.synth import synth_observation

try:  # the real evaluator; the simulator scripts the runner fields if it is unavailable
    from ..core.types import CompiledExercise, CompiledPose, LegPlan
    from ..scoring.matcher import heading_grid
    from ..scoring.runner import ExerciseRunner, RunnerParams

    HAVE_RUNNER = True
except Exception as _exc:  # noqa: BLE001 - any import problem only downgrades the simulation
    HAVE_RUNNER = False
    _RUNNER_IMPORT_ERROR = repr(_exc)

_log = logging.getLogger(__name__)


def _admin_support() -> Any:
    """The admin package's simulator support (calibration, recording, camera, zone, library reload; APP_CONTRACT 7),
    or None when the package is absent."""
    try:
        from .admin import simext
    except Exception:  # noqa: BLE001 - the simulator keeps working without the admin package
        return None
    return simext


def _studio_support() -> Any:
    """The studio package's simulator support (preview, inline try-it, capture, engage), or None."""
    try:
        from .studio import simsupport
    except Exception:  # noqa: BLE001 - the simulator keeps working without the studio package
        return None
    return simsupport


SCENARIOS: tuple[str, ...] = ("attract", "approach", "join", "menu", "course", "duel", "wall", "tour", "studio")
#: The Kiosk mode the application should start in for each scenario.
INITIAL_MODE: dict[str, str] = {
    "attract": "attract", "approach": "attract", "join": "attract", "menu": "menu", "course": "course",
    "duel": "duel", "wall": "wall", "tour": "attract", "studio": "studio",
}
TOUR_MODES: tuple[str, ...] = ("course", "duel", "wall")
#: Exercises in the course of the ``tour`` scenario (three, so that the body quiz round appears).
TOUR_COURSE_ITEMS = 3
#: The tour's course when these exist in the library: front-observable moves a newcomer follows well (each about 35 s).
TOUR_PREFERRED: tuple[str, ...] = ("neck_side_tilt", "standing_side_bend", "goalpost_chest_opener")
#: Menu tiles in the order the menu screen stacks them (the sim points at ``MENU_TILE_V[name]``).
MENU_TILES: tuple[str, ...] = ("course", "duel", "wall")
MENU_TILE_SPAN = 0.8  #: the three tiles share the top 80 % of the menu's pointing area; the language tile is below
PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: Landmark uncertainty of the perception layer on a 1080p image (``posekiosk.scoring.synth.synth_observation``'s default).
SIGMA_PX_1080P = 6.0
#: Confidence of a clearly seen landmark. The runner's coverage weighs landmarks by it, and steeply: with 0.92 (the
#: former value) a careful visitor's right-side forward lunge scored 0.42 instead of 0.83 (0.95: 0.46, 0.97: 0.77).
LANDMARK_CONF = 0.98


def menu_tile_centre(name: str) -> tuple[float, float]:
    """Normalised centre of a menu tile in the menu's pointing area (shared convention with MenuScreen.qml).

    The menu's course picker puts the default course where the "course" tile was, so pointing at the course tile
    twice picks the default course."""
    i = MENU_TILES.index(name)
    return 0.5, (i + 0.5) * MENU_TILE_SPAN / len(MENU_TILES)


def survey_star_centre(stars: int) -> tuple[float, float]:
    """Normalised centre of star ``stars`` (1..5) in the survey's pointing area (shared with SurveyScreen.qml)."""
    return (stars - 0.5) / 5.0, 0.5


# --------------------------------------------------------------------------------------------------------- the library
#: Authored key poses of the built-in fallback library (the same sparse form as exercise files).
POSE_SPECS: dict[str, dict[str, dict[str, float]]] = {
    "neutral": {},
    "neck_left": {"neck": {"lateral": 26}, "head": {"lateral": 10}},
    "side_left": {"spine": {"lateral": 12}, "chest": {"lateral": 12}, "r_shoulder": {"abduction": 165},
                  "l_shoulder": {"abduction": 20}, "l_elbow": {"flexion": 30}},
    "arms_up": {"l_shoulder": {"abduction": 165}, "r_shoulder": {"abduction": 165}},
    "t_pose": {"l_shoulder": {"abduction": 90}, "r_shoulder": {"abduction": 90}},
    "star": {"l_shoulder": {"abduction": 135}, "r_shoulder": {"abduction": 135},
             "l_hip": {"abduction": 14}, "r_hip": {"abduction": 14}},
    "l_up": {"l_shoulder": {"abduction": 170}, "r_shoulder": {"abduction": 80}},
}
POSE_SPECS["neck_right"] = mirror_spec(POSE_SPECS["neck_left"])
POSE_SPECS["side_right"] = mirror_spec(POSE_SPECS["side_left"])
_REGION = {"neck": "neck", "shoulder": "shoulders", "trunk": "trunk", "hip": "hips", "leg": "legs",
           "balance": "balance", "full": "full", "shoulders": "shoulders", "hips": "hips", "legs": "legs"}


@dataclass(slots=True)
class SimExercise:
    """One exercise of the simulated library: what the app sees in ``hello`` plus the cycle the runner evaluates."""

    id: str
    name: dict[str, str]
    about: dict[str, str]
    region: str
    roles: tuple[str, ...]
    keys: tuple[str, ...]  #: pose keys used (for the coach mannequin)
    cycle: list[tuple[str, str, str, float, str, bool]]  #: (kind, start, goal, seconds, side, returning)
    repetitions: int = 1
    compiled: Any = None
    quats: dict[str, np.ndarray] = field(default_factory=dict)  #: key -> float32[NUM_JOINTS, 4]
    info: dict[str, Any] | None = None  #: full exercise info (real library)
    facing: float = 0.0  #: recommended heading (rad)
    builtin_library: bool = True

    def quat(self, key: str) -> np.ndarray:
        q = self.quats.get(key)
        if q is not None:
            return q
        if key in POSE_SPECS:
            return pose_from_spec(POSE_SPECS[key]).quat
        if self.compiled is not None and key in getattr(self.compiled, "poses", {}):
            return np.asarray(self.compiled.poses[key].pose.quat, dtype=np.float32)
        return Pose.rest().quat

    def describe(self) -> dict[str, Any]:
        if self.info is not None:
            out = dict(self.info)
            out["roles"] = list(self.roles)
            return out
        legs = [{"kind": c[0], "start": c[1], "goal": c[2], "seconds": c[3], "side": c[4], "returning": c[5]}
                for c in self.cycle]
        seconds = sum(float(c[3]) for c in self.cycle if c[3] < 100) * self.repetitions
        demo = next(({"from": c[1], "to": c[2]} for c in self.cycle if c[0] == "move" and not c[5]), {})
        return {
            "id": self.id, "name": self.name, "about": self.about, "region": self.region, "category": self.region,
            "difficulty": 1, "roles": list(self.roles), "poses": {k: POSE_SPECS[k] for k in self.keys if k in POSE_SPECS},
            "legs": legs, "repetitions": self.repetitions, "facing": "front", "facingDeg": 0.0, "frontal": True,
            "seconds": round(seconds, 1), "minutes": round(seconds / 60.0, 1), "cues": {}, "labels": {},
            "demo": demo, "sideDemo": {}, "warnings": [], "builtin": True,
        }


def _alternate(left: str, right: str, hold_s: float, move_s: float = 2.0) -> list:
    return [
        ("move", "neutral", left, move_s, "left", False), ("hold", "neutral", left, hold_s, "left", False),
        ("move", left, "neutral", move_s * 0.8, "left", True),
        ("move", "neutral", right, move_s, "right", False), ("hold", "neutral", right, hold_s, "right", False),
        ("move", right, "neutral", move_s * 0.8, "right", True),
    ]


def _hold(goal: str, hold_s: float, move_s: float = 2.0) -> list:
    return [("move", "neutral", goal, move_s, "none", False), ("hold", "neutral", goal, hold_s, "none", False),
            ("move", goal, "neutral", move_s * 0.8, "none", True)]


def _pose(goal: str) -> list:
    return [("move", "neutral", goal, 1.2, "none", False), ("hold", "neutral", goal, 600.0, "none", False)]


def builtin_library() -> dict[str, SimExercise]:
    """The hand-built fallback library (front-observable moves only, as walk-up content should be)."""
    lib = [
        SimExercise("neck_side_tilt", {"ko": "목 옆으로 기울이기", "en": "Neck side tilt"},
                    {"ko": "목 옆 근육을 부드럽게 늘려요", "en": "Gently stretches the sides of the neck"},
                    "neck", ("course",), ("neutral", "neck_left", "neck_right"),
                    _alternate("neck_left", "neck_right", 3.0)),
        SimExercise("side_reach", {"ko": "옆구리 늘리기", "en": "Side reach"},
                    {"ko": "옆구리와 등 옆쪽을 길게 늘려요", "en": "Lengthens the side of the trunk"},
                    "trunk", ("course",), ("neutral", "side_left", "side_right"),
                    _alternate("side_left", "side_right", 3.0)),
        SimExercise("arms_overhead", {"ko": "두 팔 위로 뻗기", "en": "Overhead reach"},
                    {"ko": "어깨와 등을 위로 시원하게 펴요", "en": "Opens the shoulders and lengthens the back"},
                    "shoulders", ("course",), ("neutral", "arms_up"), _hold("arms_up", 4.0)),
        SimExercise("chest_opener", {"ko": "팔 벌려 가슴 열기", "en": "Chest opener"},
                    {"ko": "가슴과 어깨 앞쪽을 열어요", "en": "Opens the chest and the front of the shoulders"},
                    "shoulders", ("course",), ("neutral", "t_pose"), _hold("t_pose", 3.0)),
        SimExercise("pose_t", {"ko": "T 자세", "en": "T pose"}, {"ko": "", "en": ""}, "shoulders",
                    ("duel", "wall"), ("neutral", "t_pose"), _pose("t_pose")),
        SimExercise("pose_up", {"ko": "만세 자세", "en": "Hands up"}, {"ko": "", "en": ""}, "shoulders",
                    ("duel", "wall"), ("neutral", "arms_up"), _pose("arms_up")),
        SimExercise("pose_side", {"ko": "기울기 자세", "en": "Side lean"}, {"ko": "", "en": ""}, "trunk",
                    ("duel", "wall"), ("neutral", "side_left"), _pose("side_left")),
        SimExercise("pose_star", {"ko": "별 자세", "en": "Star"}, {"ko": "", "en": ""}, "full",
                    ("duel", "wall"), ("neutral", "star"), _pose("star")),
        SimExercise("pose_l", {"ko": "한 팔 만세", "en": "One arm up"}, {"ko": "", "en": ""}, "shoulders",
                    ("wall",), ("neutral", "l_up"), _pose("l_up")),
    ]
    out = {ex.id: ex for ex in lib}
    if HAVE_RUNNER:
        for ex in out.values():
            ex.compiled = _compile(ex)
    return out


def from_compiled(compiled: Any, exercise: Any = None, roles: tuple[str, ...] = ()) -> SimExercise:
    """A simulator exercise from a compiled authored exercise (real library or an inline studio exercise)."""
    info: dict[str, Any] | None
    try:
        from .session.library import info_from_compiled

        info = info_from_compiled(compiled, exercise, True)
    except Exception:  # noqa: BLE001 - the coach then has no poses; scoring is unaffected
        _log.debug("no exercise info for %s", getattr(compiled, "id", "?"), exc_info=True)
        info = None
    cycle = [(lp.kind, lp.start, lp.goal, float(lp.seconds), lp.side, bool(lp.returning)) for lp in compiled.cycle]
    category = str(getattr(compiled, "category", "full") or "full")
    return SimExercise(
        id=compiled.id, name=dict(compiled.name), about=dict(getattr(compiled, "about", {}) or {}),
        region=_REGION.get(category, "full"), roles=roles, keys=tuple(compiled.poses), cycle=cycle,
        repetitions=int(compiled.repetitions), compiled=compiled,
        quats={k: np.asarray(p.pose.quat, dtype=np.float32) for k, p in compiled.poses.items()}, info=info,
        facing=float(getattr(compiled, "facing", 0.0)), builtin_library=False,
    )


def real_library(directory: Path | None = None,
                 directories: tuple[Path, ...] | list[Path] = ()) -> tuple[dict[str, SimExercise], Any]:
    """The exercise files compiled for the nominal camera, plus the parsed ``courses.json`` document of the last folder
    that has one. ``directories`` (built-in first, then the administrator's, as the engine reads them) wins over
    ``directory``; the default is the project's ``library/``.

    Returns ``({}, None)`` when there are no files (or nothing compiles)."""
    dirs = list(directories) or [directory or PROJECT_ROOT / "library"]
    try:
        from .session.library import compile_file, scan
    except Exception:  # noqa: BLE001
        _log.info("session library helpers unavailable; using the built-in simulator library")
        return {}, None
    files, courses, problems = scan(dirs)
    out: dict[str, SimExercise] = {}
    for ex_id, (path, _builtin) in files.items():
        try:
            exercise, compiled = compile_file(path)
        except Exception as exc:  # noqa: BLE001 - one broken file must not stop the simulator
            _log.info("simulator: %s does not compile (%s)", path.name,
                      str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__)
            continue
        out[ex_id] = from_compiled(compiled, exercise)
    for problem in problems:
        _log.info("simulator library: %s", problem)
    return out, (courses[-1][1] if courses else None)


def _with_options(ex: SimExercise, options: dict[str, Any]) -> tuple[SimExercise, float]:
    """A course item's ``start_exercise`` options applied as the engine applies them (APP_CONTRACT 7.E):
    ``repetitions`` (1..20) replaces the authored count, ``hold_scale`` (0.1..4) scales every hold - in the runner
    through its hold-time scale, in the virtual visitor's script through the cycle. Returns the exercise to run and the
    hold scale; the library's own entry is never changed."""
    from dataclasses import replace

    out = ex
    reps = options.get("repetitions")
    if reps is not None:
        r = min(max(int(reps), 1), 20)
        compiled = replace(ex.compiled, repetitions=r) if ex.compiled is not None else None
        out = replace(out, repetitions=r, compiled=compiled)
    scale = 1.0
    if options.get("hold_scale") is not None:
        scale = min(max(float(options["hold_scale"]), 0.1), 4.0)
        out = replace(out, cycle=[(k, s, g, sec * scale if (k == "hold" and sec < 100) else sec, side, ret)
                                  for (k, s, g, sec, side, ret) in out.cycle])
    return out, scale


def plan_fields(ex: SimExercise, hold_scale: float = 1.0, demo: bool = False) -> dict[str, Any]:
    """The plan fields of the engine's ``start_exercise`` reply (``legs`` as one row per leg with its planned facing,
    ``leg_count``, ``seconds``, ``facing_deg``, ``facing_range_deg``, ``sides_distinguishable``; docs/APP_CONTRACT.md
    7.F), built by the same function as the engine's (``protocol.exercise_plan_fields``): from the compiled exercise
    when the simulator runs the real library, else from the simulated cycle facing the exercise's facing.

    ``demo`` (``POSEKIOSK_SIM_V2_DEMO``) stages a plan the nominal camera never needs on top of that: a sided exercise's
    sides planned ``SIM_TURN_RAD`` apart (a turn at each side change, ``_stage_turn``), the reply's facing the first
    side's (as the engine answers for a plan that turns the visitor) and sides that cannot be told apart."""
    from types import SimpleNamespace

    from ..core.types import LegPlan

    if ex.compiled is not None and hasattr(ex.compiled, "cycle"):
        out = protocol.exercise_plan_fields(ex.compiled, hold_scale)
    else:
        cycle = [LegPlan(k, s, g, float(sec) / (hold_scale if k == "hold" and hold_scale > 0 else 1.0), side,
                         0.5 if ret else 1.0, bool(ret)) for (k, s, g, sec, side, ret) in ex.cycle]
        shim = SimpleNamespace(cycle=cycle, repetitions=int(ex.repetitions), facing=float(ex.facing),
                               facing_range=(-math.pi, math.pi), sides_distinguishable=True)
        out = protocol.exercise_plan_fields(shim, hold_scale)
    if demo:
        sided = _stage_turn(out["legs"])
        if sided is not None:
            out["facing_deg"], out["facing_range_deg"] = sided["facing_deg"], list(sided["facing_range_deg"])
        out["sides_distinguishable"] = False
    return out


def build_library(real: bool | None = None) -> dict[str, SimExercise]:
    """The simulator's library: the real exercise files when they exist (``real`` None or True), else built-in."""
    if real is not False:
        lib, _ = real_library()
        if lib:
            return lib
    return builtin_library()


#: Group defaults of the compiler (docs/ARCHITECTURE.md 9.1 item 3): dead-band deg, tolerance scale deg, importance.
_GROUP_DEFAULTS: dict[str, tuple[float, float, float]] = {
    "limb": (5.0, 10.0, 1.0), "trunk": (5.0, 12.0, 1.0), "head": (4.0, 10.0, 1.0), "foot": (8.0, 15.0, 0.5),
    "hand": (8.0, 15.0, 0.3),
}


def _compile(ex: SimExercise) -> Any:
    """Assemble a ``CompiledExercise`` by hand for the built-in library (no view planning needed)."""
    dead = np.array([math.radians(_GROUP_DEFAULTS[g][0]) for g in SEGMENT_GROUP], dtype=np.float32)
    tau = np.array([math.radians(_GROUP_DEFAULTS[g][1]) for g in SEGMENT_GROUP], dtype=np.float32)
    imp = np.array([_GROUP_DEFAULTS[g][2] for g in SEGMENT_GROUP], dtype=np.float32)
    poses = {}
    for key in ex.keys:
        pose = pose_from_spec(POSE_SPECS[key])
        lm, support = pose_landmarks(pose.quat)
        poses[key] = CompiledPose(
            key=key, pose=pose, landmarks_b=lm.astype(np.float32), importance=imp.copy(), dead=dead.copy(),
            tau=tau.copy(), critical=np.zeros(NUM_SEGMENTS, dtype=bool), relations=[],
            support=(bool(support[0]), bool(support[1])), visibility=None,
        )
        ex.quats[key] = np.asarray(pose.quat, dtype=np.float32)
    cycle = [LegPlan(kind, start, goal, seconds, side=side, weight=0.5 if ret else 1.0, returning=ret)
             for kind, start, goal, seconds, side, ret in ex.cycle]
    return CompiledExercise(
        id=ex.id, name=dict(ex.name), category=ex.region, difficulty=1, facing=0.0,
        facing_range=(math.radians(-30.0), math.radians(30.0)), vis_headings=heading_grid(0.0, 180.0, 15.0),
        poses=poses, cycle=cycle, repetitions=ex.repetitions, pass_score=0.7, safe_overshoot=0.15,
        about=dict(ex.about),
    )


# ------------------------------------------------------------------------------------------------------------ visitors
_J = JOINT_INDEX
_L = LANDMARK_INDEX
_REST = Pose.rest().quat
_DOWN = np.array([0.0, -1.0, 0.0], dtype=np.float32)

#: Clothing colours in YUV (BT.601), one per visitor in turn: muted teal, coral, mustard, lavender.
_SHIRTS = ((113, 143, 97), (120, 111, 178), (150, 83, 149), (128, 150, 140))
_SKIN = (186, 108, 152)
_PANTS = (62, 140, 122)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _approach(cur: float, target: float, rate: float, dt: float) -> float:
    return target + (cur - target) * math.exp(-rate * dt)


#: How a virtual visitor performs an exercise: like ``research/library_check/common.py`` ``Follower``, which the library
#: checks validate (a cooperative visitor at the coached tempo scores about 0.9-1.0 on every library exercise). The
#: visitor first settles into the pose the cycle starts from ("get ready"), then moves to the goal of every leg the
#: runner asks for, at the leg's authored duration times a personal tempo, after a short reaction time, and faces the
#: planned heading. The demos therefore show the scores a careful visitor would get.
FOLLOW_READY_S = 2.0
FOLLOW_REACT_S = (0.25, 0.45)
FOLLOW_TEMPO = (0.95, 1.10)
FOLLOW_MIN_MOVE_S = 0.8
#: Share of the way to every forward goal a visitor goes (1 = all of it; a little variety between visitors).
FOLLOW_REACH = (0.97, 1.0)


@dataclass
class _Follow:
    """How a visitor is following the runner (see ``FOLLOW_*``)."""

    leg: tuple[int, int] | None = None
    path: tuple[str, str] | None = None  #: (start, goal) keys of the move being made
    from_q: np.ndarray | None = None
    to_q: np.ndarray | None = None
    t_begin: float = 0.0
    dur: float = 1.0
    ready_until: float | None = None  #: end of the "get ready" settling (None: not started)
    heading: float | None = None  #: the planned heading of the current leg (None: the exercise's)


def _planned_heading(ex: SimExercise, leg: int) -> float | None:
    """The heading the runner plans for leg ``leg`` (radians), when the compiled exercise carries one per leg (the
    scoring's turn instruction at a side change); None otherwise (the exercise's facing applies)."""
    cycle = getattr(ex.compiled, "cycle", None) if ex.compiled is not None else None
    if not cycle or not 0 <= leg < len(cycle):
        return None
    for name in ("facing", "heading", "planned_facing"):
        value = getattr(cycle[leg], name, None)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


#: Runner v2 (docs/APP_CONTRACT.md 7.F) as the simulator plays it. ``POSEKIOSK_SIM_V2_DEMO=1`` also stages what the
#: nominal camera never needs, so that every v2 rendering can be seen without the scoring-v2 engine: a planned turn at
#: each side change of a sided exercise (``turning`` for about ``SIM_TURN_S``, the new side planned ``SIM_TURN_RAD``
#: away), a stretch of ``view_limited`` with visibility cues that name a body part and a distance (``step_back``, then
#: ``step_left``) and exercise summaries with ``asymmetry`` None and ``sides_distinguishable`` False.
SIM_TURN_S = 1.7
SIM_TURN_RAD = 0.7
SIM_V2_DEMO_ENV = "POSEKIOSK_SIM_V2_DEMO"
#: Runner fields the demonstration stages over the runner's own values (the planned facing of the staged plan, the
#: staged turn and limited view, and the leg clock that stands still while the visitor turns).
_DEMO_KEYS = frozenset({"facing_target", "turning", "view_limited", "leg_time_s"})


def sim_v2_demo() -> bool:
    """The v2 demonstration is on (environment ``POSEKIOSK_SIM_V2_DEMO``)."""
    return os.environ.get(SIM_V2_DEMO_ENV, "").strip() not in ("", "0", "false", "no")


def _stage_turn(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The demonstration's turn (``POSEKIOSK_SIM_V2_DEMO``), applied in place to leg plan rows built by
    ``protocol.leg_plan_rows``: each sided leg is planned ``SIM_TURN_RAD / 2`` toward its own side (+ for left, - for
    right) of the facing the engine planned, with a range of +-20 deg around it. Returns the first sided row (the
    reply's facing for a plan that turns the visitor), or None for an exercise without sides."""
    first = None
    for row in rows:
        side = row.get("side")
        if side not in ("left", "right"):
            continue
        deg = round(float(row["facing_deg"]) + math.degrees(SIM_TURN_RAD / 2) * (1.0 if side == "left" else -1.0), 1)
        row["facing_deg"], row["facing_range_deg"] = deg, [round(deg - 20.0, 1), round(deg + 20.0, 1)]
        first = first or row
    return first


def leg_plan_rows(ex: SimExercise, hold_scale: float = 1.0, demo: bool = False) -> list[dict[str, Any]]:
    """The cycle as the engine's ``start_exercise`` reply rows (7.F): ``{kind, side, start, goal, seconds,
    returning, facing_deg, facing_range_deg}`` per leg, from :func:`plan_fields` (``protocol.leg_plan_rows``, the
    engine's builder); a hold's seconds include the run's ``hold_scale``. With ``demo``, a sided exercise's sides are
    planned ``SIM_TURN_RAD`` apart, as a plan that turns the visitor between the sides (``_stage_turn``)."""
    return plan_fields(ex, hold_scale, demo)["legs"]


class Visitor:
    """A virtual person in front of the kiosk."""

    def __init__(self, vid: int, stature: float, root: tuple[float, float], heading: float, rng: np.random.Generator,
                 shirt: int) -> None:
        self.vid = vid
        self.track_id = -1
        self.scale = BodyScale.default(stature)
        self.stature = float(stature)
        self.root = np.array([root[0], 0.0, root[1]], dtype=np.float32)
        self.heading = float(heading)
        self.face = float(heading)  #: heading the visitor turns toward
        self.rng = rng
        self.shirt = _SHIRTS[shirt % len(_SHIRTS)]
        self.phase0 = float(rng.uniform(0, 2 * math.pi))
        #: How the visitor performs exercises (``FOLLOW_*``): reach (and, below, tempo).
        self.reach = float(rng.uniform(*FOLLOW_REACH))
        self.skill = self.reach  # former name, kept for tools that read it
        # motion
        self.target: np.ndarray | None = None
        self.speed = float(rng.uniform(0.8, 1.05))
        self.tempo = float(rng.uniform(*FOLLOW_TEMPO))
        self.gait = 0.0
        self.walk_w = 0.0  #: 0 standing .. 1 walking (blends the gait in and out)
        # arm override (raise / point)
        self.arm = "r"
        self.arm_goal_dir: np.ndarray | None = None
        self.arm_dir = _DOWN.copy()
        self.arm_w = 0.0
        # engine-side bookkeeping
        self.slot = -1
        self.engaged = False
        self.join_s = 0.0
        self.evidence = 0.0  #: the tracker's body_evidence (0..1) for this visitor's track
        self.seen = False
        self.gone = False
        self.leave_x: float | None = None
        self.runner: Any = None
        self.runner_ex: SimExercise | None = None
        self.runner_state: Any = None
        self.identifier: Any = None
        self.identify_keys: list[str] = []
        self.identify_at = 0.0
        self.follow = _Follow()
        self.exercise_q = _REST.copy()
        self.exercise_w = 0.0
        self.posing = False  #: hold exercise_q without a runner (studio scenario: the admin demonstrates poses)
        #: A pose the visitor holds without a runner (quiz answers, pose identification).
        self.strike_q: np.ndarray | None = None
        self.quat = _REST.copy()
        self.lm_b = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
        self.prev_uv: np.ndarray | None = None

    # ------------------------------------------------------------------ intents
    def walk_to(self, x: float, z: float) -> None:
        self.target = np.array([x, 0.0, z], dtype=np.float32)

    def leave(self, side: float) -> None:
        self.leave_x = 3.6 * (1.0 if side >= 0 else -1.0)
        self.walk_to(self.leave_x, float(self.root[2]))
        self.point(None)
        self.strike_q = None

    def raise_hand(self, up: bool = True, partial: float = 1.0) -> None:
        if not up:
            self.arm_goal_dir = None
            return
        side = -1.0 if self.arm == "r" else 1.0  # the visitor's right is -X in the body frame
        d = np.array([0.22 * side, 1.0 * partial - 0.9 * (1.0 - partial), 0.12], dtype=np.float32)
        self.arm_goal_dir = d / np.linalg.norm(d)

    def point(self, uv: tuple[float, float] | None) -> None:
        """Hold the arm so that the engine's cursor for that hand lands on ``uv`` (None lowers the arm)."""
        if uv is None:
            self.arm_goal_dir = None
            return
        u, v = uv
        s = self.stature
        side = -1.0 if self.arm == "r" else 1.0
        shoulder = np.array([0.105 * side, 0.818, 0.0]) * s
        top = 1.0 * s
        length = 0.332 * s
        x = shoulder[0] - (u - 0.5) * length  # u grows toward the visitor's right (-X)
        y = top - v * (top - shoulder[1])
        dx, dy = x - shoulder[0], y - shoulder[1]
        dz = math.sqrt(max(length * length - dx * dx - dy * dy, 0.0025))
        d = np.array([dx, dy, dz], dtype=np.float32)
        self.arm_goal_dir = d / np.linalg.norm(d)

    # ------------------------------------------------------------------ motion
    def update(self, t: float, dt: float) -> None:
        # locomotion
        moving = False
        if self.target is not None:
            delta = self.target - self.root
            dist = float(np.hypot(delta[0], delta[2]))
            if dist > 0.03:
                moving = True
                step = min(dist, self.speed * dt)
                self.root = self.root + delta * (step / dist)
                self.face = math.atan2(float(delta[0]), float(delta[2]))
            else:
                self.target = None
                self.face = self._exercise_facing() if self.leave_x is None else self.face
        elif self.leave_x is None:
            self.face = self._exercise_facing()
        if self.leave_x is not None and abs(float(self.root[0])) >= abs(self.leave_x) - 0.05:
            self.gone = True
        self.heading = self._turn(self.heading, self.face, 5.0, dt)
        self.walk_w = _approach(self.walk_w, 1.0 if moving else 0.0, 8.0, dt)
        if moving:
            self.gait += dt * 2.0 * math.pi * 0.95 * self.speed
        # arm
        goal = self.arm_goal_dir
        self.arm_w = _approach(self.arm_w, 1.0 if goal is not None else 0.0, 7.0, dt)
        if goal is not None:
            a = 1.0 - math.exp(-6.0 * dt)
            d = self.arm_dir + (goal - self.arm_dir) * a
            self.arm_dir = (d / max(float(np.linalg.norm(d)), 1e-6)).astype(np.float32)
        # exercise / struck pose / studio pose blend
        if self.runner is None and self.strike_q is not None:
            self.exercise_q = self.strike_q
        posed = self.runner is not None or self.posing or self.strike_q is not None
        self.exercise_w = _approach(self.exercise_w, 1.0 if posed else 0.0, 4.0, dt)
        self.quat = self._compose(t)
        self.lm_b, _ = pose_landmarks(self.quat, self.scale)

    def _exercise_facing(self) -> float:
        """Visitors turn to the heading the exercise is planned for (the facing hint asks them to): the current leg's
        planned heading when the compiled exercise has one, else the exercise's."""
        ex = self.runner_ex
        if ex is None or self.runner is None:
            return 0.0
        planned = self.follow.heading
        return float(ex.facing) if planned is None else float(planned)

    @staticmethod
    def _turn(cur: float, target: float, rate: float, dt: float) -> float:
        diff = math.atan2(math.sin(target - cur), math.cos(target - cur))
        return cur + diff * (1.0 - math.exp(-rate * dt))

    def _compose(self, t: float) -> np.ndarray:
        q = _REST.copy()
        # breathing and idle sway: small, slow, never zero
        br = math.sin(2 * math.pi * 0.22 * t + self.phase0)
        q[_J["spine"]] = _axis_q((1, 0, 0), math.radians(1.2 * br))
        q[_J["neck"]] = _axis_q((0, 0, 1), math.radians(1.5 * math.sin(2 * math.pi * 0.11 * t + self.phase0)))
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            q[_J[f"{side}_shoulder"]] = _axis_q((0, 0, 1), sgn * math.radians(4.0 + 1.0 * br))
            q[_J[f"{side}_elbow"]] = _axis_q((1, 0, 0), -math.radians(8.0))
        # walking gait
        if self.walk_w > 0.01:
            w = self.walk_w
            s = math.sin(self.gait)
            for side, sgn in (("l", 1.0), ("r", -1.0)):
                hip = math.radians(24.0) * s * sgn * w
                knee = math.radians(10.0 + 22.0 * max(0.0, -s * sgn)) * w
                q[_J[f"{side}_hip"]] = _axis_q((1, 0, 0), -hip)
                q[_J[f"{side}_knee"]] = _axis_q((1, 0, 0), knee)
                q[_J[f"{side}_shoulder"]] = _mul(q[_J[f"{side}_shoulder"]], _axis_q((1, 0, 0), hip * 0.8))
        # exercise (follower pose) blended in
        if self.exercise_w > 0.01:
            q = qslerp(q, self.exercise_q, self.exercise_w).astype(np.float32)
        # raised / pointing arm
        if self.arm_w > 0.01:
            j = _J[f"{self.arm}_shoulder"]
            target = q_from_two_vectors(_DOWN, self.arm_dir).astype(np.float32)
            q[j] = qslerp(q[j], target, self.arm_w).astype(np.float32)
            e = _J[f"{self.arm}_elbow"]
            q[e] = qslerp(q[e], _REST[e], self.arm_w).astype(np.float32)
        return q

    # ------------------------------------------------------------------ exercise following
    def follow_runner(self, t: float, library: dict[str, SimExercise]) -> None:
        """Choose the pose to aim for from the runner's public state (``FOLLOW_*``: a careful visitor)."""
        ex = self.runner_ex
        if ex is None:
            return
        state = self.runner_state
        f = self.follow
        done = state is not None and bool(getattr(state, "done", False))
        if f.ready_until is None:  # get ready: settle into the pose the cycle starts from
            first = ex.cycle[0] if ex.cycle else None
            f.from_q = self.exercise_q.copy()
            f.to_q = ex.quat(first[1]) if first is not None else _REST
            f.path = (first[1], first[1]) if first is not None else None
            f.t_begin, f.dur = t, 0.8 * FOLLOW_READY_S
            f.ready_until = t + FOLLOW_READY_S
            f.heading = _planned_heading(ex, 0)
        if done:
            if f.leg != (-1, -1):  # finished: back to standing
                f.leg, f.path = (-1, -1), None
                f.from_q, f.to_q = self.exercise_q.copy(), _REST
                f.t_begin, f.dur = t + float(self.rng.uniform(*FOLLOW_REACT_S)), 1.5
        elif t >= f.ready_until:
            leg = _next_leg(state)
            if leg != f.leg and 0 <= leg[1] < len(ex.cycle):
                f.leg = leg
                kind, start, goal, seconds, _side, returning = ex.cycle[leg[1]]
                f.heading = _planned_heading(ex, leg[1])
                if (start, goal) != f.path:  # a hold continues the move it belongs to
                    f.path = (start, goal)
                    start_q, goal_q = ex.quat(start), ex.quat(goal)
                    reach = 1.0 if returning else self.reach
                    f.from_q = self.exercise_q.copy()
                    f.to_q = (goal_q if reach >= 1.0 else qslerp(start_q, goal_q, reach)).astype(np.float32)
                    f.t_begin = t + float(self.rng.uniform(*FOLLOW_REACT_S))
                    f.dur = max(float(seconds) * self.tempo, FOLLOW_MIN_MOVE_S) if seconds < 30 else 1.4
        if f.to_q is None or f.from_q is None:
            return
        w = _smooth((t - f.t_begin) / max(f.dur, 1e-3))
        self.exercise_q = qslerp(f.from_q, f.to_q, w).astype(np.float32)


def _next_leg(state: Any) -> tuple[int, int]:
    """``(rep, leg)`` the runner will evaluate next, from its public state (as in the scoring tests)."""
    if state is None:
        return 0, 0
    events = getattr(state, "events", [])
    if "leg_complete" in events or "leg_timeout" in events:
        leg = state.leg + 1
        return (state.rep + 1, 0) if leg >= state.leg_count else (state.rep, leg)
    return state.rep, state.leg


def _axis_q(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    s = math.sin(angle / 2.0)
    return np.array([math.cos(angle / 2.0), a[0] * s, a[1] * s, a[2] * s], dtype=np.float32)


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dtype=np.float32)


# ------------------------------------------------------------------------------------------------------------ renderer
#: Body capsules: (landmark a, landmark b, radius as a fraction of stature, material) - 0 skin, 1 shirt, 2 trousers.
_CAPSULES: tuple[tuple[str, str, float, int], ...] = (
    ("l_hip", "l_knee", 0.058, 2), ("r_hip", "r_knee", 0.058, 2), ("l_knee", "l_ankle", 0.044, 2),
    ("r_knee", "r_ankle", 0.044, 2), ("l_heel", "l_big_toe", 0.026, 2), ("r_heel", "r_big_toe", 0.026, 2),
    ("l_hip", "r_hip", 0.07, 2),
    ("shoulder_mid", "hip_mid", 0.1, 1), ("l_shoulder", "l_hip", 0.06, 1), ("r_shoulder", "r_hip", 0.06, 1),
    ("l_shoulder", "r_shoulder", 0.05, 1), ("l_shoulder", "l_elbow", 0.036, 1), ("r_shoulder", "r_elbow", 0.036, 1),
    ("l_elbow", "l_wrist", 0.029, 0), ("r_elbow", "r_wrist", 0.029, 0), ("l_wrist", "l_hand", 0.03, 0),
    ("r_wrist", "r_hand", 0.03, 0), ("shoulder_mid", "neck", 0.036, 0),
)
_CAP_A = np.array([_L[a] for a, _, _, _ in _CAPSULES])
_CAP_B = np.array([_L[b] for _, b, _, _ in _CAPSULES])


class Renderer:
    """Draws the synthetic NV12 camera image (pure NumPy, half-resolution masks)."""

    def __init__(self, camera: CameraModel, zone: tuple[float, float, float, float]) -> None:
        self.cam = camera
        self.w, self.h = camera.width, camera.height
        self.hw, self.hh = self.w // 2, self.h // 2
        bg_y, bg_uv = self._background(zone)
        self.bg_nv12 = np.empty((self.h * 3 // 2, self.w), dtype=np.uint8)
        self.bg_nv12[: self.h] = np.round(bg_y).astype(np.uint8)
        self.bg_nv12[self.h:] = np.round(bg_uv).astype(np.uint8).reshape(self.hh, self.w)
        self._yy, self._xx = np.mgrid[0:self.hh, 0:self.hw].astype(np.float32)

    def _background(self, zone: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        cam, w, h = self.cam, self.w, self.h
        v = np.arange(h, dtype=np.float32)[:, None]
        u = np.arange(w, dtype=np.float32)[None, :]
        # where the floor meets the back wall (wall 6 m away)
        wall_v = float(cam.project(np.array([0.0, 0.0, -6.0], dtype=np.float32))[0][1])
        floor = np.clip((v - wall_v) / max(h - wall_v, 1.0), 0.0, 1.0)
        y = np.where(v < wall_v, 30.0 + 8.0 * (v / max(wall_v, 1.0)), 44.0 + 22.0 * floor)
        y = y + 6.0 * np.exp(-((v - wall_v) / 3.0) ** 2)  # a soft skirting highlight
        # ceiling light pools on the wall
        for cx in (0.25, 0.75):
            y = y + 10.0 * np.exp(-(((u - cx * w) / (0.18 * w)) ** 2 + ((v - 0.1 * h) / (0.22 * h)) ** 2))
        # play-zone outline on the floor, faint
        x0, x1, z0, z1 = zone
        corners = np.array([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]], dtype=np.float32)
        pts, _ = cam.project(corners)
        for i in range(4):
            p, q = pts[i], pts[(i + 1) % 4]
            d = _segment_distance(u, v, p, q)
            y = y + 9.0 * np.exp(-(d / 1.6) ** 2)
        # vignette and a little fixed sensor grain
        r2 = ((u - w / 2) / (w / 2)) ** 2 + ((v - h / 2) / (h / 2)) ** 2
        y = y * (1.0 - 0.28 * np.clip(r2, 0, 1.6))
        grain = np.random.default_rng(1234).normal(0.0, 1.4, size=(h, w)).astype(np.float32)
        y_plane = np.clip(y + grain, 16, 235).astype(np.float32)
        uv = np.empty((h // 2, w // 2, 2), dtype=np.float32)
        uv[..., 0] = 129.0
        uv[..., 1] = 131.0
        return y_plane, uv

    def render(self, figures: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, tuple[int, int, int]]]) -> np.ndarray:
        """``figures``: (uv [L, 2], depth [L], stature, root uv [2], shirt yuv). Returns NV12 ``[h*3/2, w]`` uint8."""
        out = self.bg_nv12.copy()
        y_plane = out[: self.h]
        uv_plane = out[self.h:].reshape(self.hh, self.hw, 2)
        f = self.cam.f
        for uv_px, depth, stature, root_uv, shirt in sorted(figures, key=lambda fig: -float(np.median(fig[1]))):
            if not np.all(np.isfinite(uv_px)):
                continue
            pts = uv_px * 0.5
            d_mid = float(np.median(depth[depth > 0.1])) if np.any(depth > 0.1) else 3.0
            px_per_m = f * 0.5 / max(d_mid, 0.3)
            pad = 0.25 * stature * px_per_m
            x0 = int(max(0, math.floor(min(pts[:, 0].min(), root_uv[0] * 0.5) - pad)))
            x1 = int(min(self.hw, math.ceil(max(pts[:, 0].max(), root_uv[0] * 0.5) + pad)))
            y0 = int(max(0, math.floor(pts[:, 1].min() - pad)))
            y1 = int(min(self.hh, math.ceil(max(pts[:, 1].max(), root_uv[1] * 0.5) + pad)))
            if x1 <= x0 or y1 <= y0:
                continue
            xx, yy = self._xx[y0:y1, x0:x1], self._yy[y0:y1, x0:x1]
            loc = pts - np.array([x0, y0], dtype=np.float32)
            gx, gy = xx - x0, yy - y0
            # soft floor shadow under the feet
            rx = 0.32 * px_per_m
            sh = np.exp(-(((xx - root_uv[0] * 0.5) / rx) ** 2 + ((yy - root_uv[1] * 0.5) / (0.3 * rx)) ** 2))
            masks = [np.zeros(xx.shape, dtype=np.float32) for _ in range(4)]  # skin, shirt, trousers, hair
            for k, (a, b) in enumerate(zip(_CAP_A, _CAP_B, strict=True)):
                _capsule(masks[_CAPSULES[k][3]], gx, gy, loc[a], loc[b], _CAPSULES[k][2] * stature * px_per_m)
            head = 0.5 * (loc[_L["ear_mid"]] + loc[_L["head_top"]])
            face = head + (loc[_L["nose"]] - head) * 0.3
            _capsule(masks[0], gx, gy, face, face, 0.064 * stature * px_per_m)
            crown = head + (loc[_L["head_top"]] - head) * 0.55
            _capsule(masks[3], gx, gy, crown, loc[_L["head_top"]] + (head - loc[_L["head_top"]]) * 0.1,
                     0.05 * stature * px_per_m)
            top = float(loc[_L["head_top"], 1])
            bottom = float(max(loc[_L["l_heel"], 1], loc[_L["r_heel"], 1]))
            light = 1.0 + 0.18 * np.clip(1.0 - (gy - top) / max(bottom - top, 1.0), 0.0, 1.0)  # lit from above
            col = np.zeros(xx.shape, dtype=np.float32)  # premultiplied luma of the figure
            alpha = np.zeros(xx.shape, dtype=np.float32)
            uv_reg = uv_plane[y0:y1, x0:x1].astype(np.float32)
            for mask, (cy, cu, cv) in ((masks[2], _PANTS), (masks[1], shirt), (masks[0], _SKIN),
                                       (masks[3], (52, 132, 130))):
                col = col * (1.0 - mask) + (cy * light) * mask
                alpha = alpha * (1.0 - mask) + mask
                uv_reg[..., 0] += (cu - uv_reg[..., 0]) * mask
                uv_reg[..., 1] += (cv - uv_reg[..., 1]) * mask
            uv_plane[y0:y1, x0:x1] = np.clip(uv_reg, 16, 240)
            # Luma at full resolution: composite each of the four 2x2 phases against the half-resolution layers
            # (no upsampled temporaries): y = col + y * (1 - shadow) * (1 - alpha).
            keep = (1.0 - 0.45 * sh) * (1.0 - alpha)
            reg_view = y_plane[2 * y0:2 * y1, 2 * x0:2 * x1]
            for dy in (0, 1):
                for dx in (0, 1):
                    phase = reg_view[dy::2, dx::2]
                    phase[...] = np.clip(col + phase * keep, 16, 235)
        return out


def _segment_distance(u: np.ndarray, v: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    d = q - p
    ll = float(d[0] * d[0] + d[1] * d[1]) or 1.0
    t = np.clip(((u - p[0]) * d[0] + (v - p[1]) * d[1]) / ll, 0.0, 1.0)
    return np.hypot(u - (p[0] + t * d[0]), v - (p[1] + t * d[1]))


def _capsule(mask: np.ndarray, xx: np.ndarray, yy: np.ndarray, p: np.ndarray, q: np.ndarray, r: float) -> None:
    feather = max(1.2, 0.18 * r)
    x0 = int(max(0, math.floor(min(p[0], q[0]) - r - feather)))
    x1 = int(min(mask.shape[1], math.ceil(max(p[0], q[0]) + r + feather) + 1))
    y0 = int(max(0, math.floor(min(p[1], q[1]) - r - feather)))
    y1 = int(min(mask.shape[0], math.ceil(max(p[1], q[1]) + r + feather) + 1))
    if x1 <= x0 or y1 <= y0:
        return
    d = _segment_distance(xx[y0:y1, x0:x1], yy[y0:y1, x0:x1], p, q)
    a = np.clip((r + feather - d) / (2.0 * feather), 0.0, 1.0)
    np.maximum(mask[y0:y1, x0:x1], a, out=mask[y0:y1, x0:x1])


# ------------------------------------------------------------------------------------------------------------- engine
@dataclass
class SimOptions:
    scenario: str = "tour"
    seed: int = 0
    fps: float = 30.0
    width: int = 960
    height: int = 540
    speed: float = 1.0  #: virtual seconds per real second (tests run faster than life)
    hfov_deg: float = 75.0
    camera_height_m: float = 1.9
    pitch_deg: float = 20.0
    zone: tuple[float, float, float, float] = (-1.0, 1.0, -3.5, -1.5)  #: x_min, x_max, z_min, z_max (metres)
    noise_px: float = 1.2
    use_runner: bool = True
    use_ring: bool = True
    render: bool = True
    #: Course of the ``tour`` scenario (empty: the first exercises of the library's default course).
    tour_course: tuple[str, ...] = ()
    #: Course of the other scenarios (empty: the library's default course).
    course: tuple[str, ...] = ()
    #: None: the real library when its files exist; False: always the built-in one.
    real_library: bool | None = None
    #: Library folders, built-in first (like the engine: ``library/`` then ``<data>/library/``, a later file wins).
    #: Empty: the project's ``library/`` only (the application passes both folders).
    library_dirs: tuple[Path, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


class SimulatedEngine:
    """Deterministic engine stand-in; see the module docstring."""

    _ring_counter = itertools.count()

    def __init__(self, options: SimOptions | None = None) -> None:
        self.opt = options or SimOptions()
        if self.opt.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.opt.scenario!r}; choose from {', '.join(SCENARIOS)}")
        self.rng = np.random.default_rng(self.opt.seed)
        self.camera = CameraModel.from_fov(self.opt.width, self.opt.height, self.opt.hfov_deg,
                                           self.opt.camera_height_m, self.opt.pitch_deg)
        #: The landmark uncertainty the virtual perception claims, in pixels of *this* image: a pose model's 6 px on a
        #: 1080p frame (what ``synth_observation`` assumes) is 3 px on the simulator's 960 x 540 one. Claiming 6 px here
        #: doubled the uncertainty relative to the body and cost careful visitors half their score on some exercises.
        self.sigma_px = SIGMA_PX_1080P * self.opt.width / 1920.0
        self._library: dict[str, SimExercise] | None = None
        self._courses_doc: Any = None
        self._pool_cache: dict[str, list[str]] = {}
        self._lib_lock = threading.RLock()
        self.use_runner = bool(self.opt.use_runner and HAVE_RUNNER)
        if self.opt.use_runner and not HAVE_RUNNER:
            _log.warning("ExerciseRunner unavailable (%s); the simulator scripts the runner fields",
                         globals().get("_RUNNER_IMPORT_ERROR"))
        self.renderer = Renderer(self.camera, self.opt.zone) if self.opt.render else None
        self.frame_index = 0
        self.t = 0.0
        self.dt = self.opt.speed / self.opt.fps
        self.visitors: list[Visitor] = []
        self._vid = itertools.count()
        self._track = itertools.count(1)
        self.wanted_players = 2
        self.engine_mode = "attract"
        self.screen = INITIAL_MODE[self.opt.scenario]
        self.screen_since = 0.0
        self._pending_events: list[tuple[str, int, dict[str, Any]]] = []
        self._next_status = 0.0
        self._recent: dict[int, np.ndarray] = {}
        self.ring: FrameRing | None = None
        self._thread: threading.Thread | None = None
        self._life = threading.Lock()  #: guards creating / starting / taking ``_thread`` (start vs. stop)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._director = _Director(self)
        self.sent_counts: dict[str, int] = {}
        #: Frames are stamped with the host's monotonic clock while serving (like a camera's arrival time).
        self._wallclock = False
        #: Fault injection (tests, robustness checks): pending (mode, seconds) and the time a restart is allowed again.
        self._fault: tuple[str, float] | None = None
        self._down_until = 0.0
        #: Replies due later (virtual time, maker of the encoded messages): e.g. capture_pose after its window.
        self.deferred: list[tuple[float, Callable[[], list[bytes]]]] = []

    # ------------------------------------------------------------------ library (built lazily, off the GUI thread)
    @property
    def library(self) -> dict[str, SimExercise]:
        with self._lib_lock:
            if self._library is None:
                t0 = time.perf_counter()
                lib: dict[str, SimExercise] = {}
                if self.opt.real_library is not False:
                    lib, self._courses_doc = real_library(directories=self.opt.library_dirs)
                if not lib:
                    lib, self._courses_doc = builtin_library(), None
                self._library = lib
                self._assign_roles()
                _log.info("simulator library: %d exercises (%s) in %.0f ms", len(lib),
                          "built-in" if next(iter(lib.values())).builtin_library else "library files",
                          (time.perf_counter() - t0) * 1000)
            return self._library

    @library.setter
    def library(self, value: dict[str, SimExercise]) -> None:
        with self._lib_lock:
            self._library = dict(value)
            self._assign_roles()

    def _pools(self) -> dict[str, list[str]]:
        lib = self._library or {}
        builtin = bool(lib) and next(iter(lib.values())).builtin_library
        if builtin:
            return {role: [i for i, ex in lib.items() if role in ex.roles] for role in ("course", "duel", "wall")}
        doc = self._courses_doc if isinstance(self._courses_doc, dict) else {}
        pools: dict[str, list[str]] = {}
        try:
            from .session.library import default_pool, fallback_course, parse_courses

            courses, doc_pools, _ = parse_courses(doc, lib) if doc else ([], {}, [])
            infos = {i: (ex.info or ex.describe()) for i, ex in lib.items()}
            course = next((c for c in courses if c.default), courses[0] if courses else None) or fallback_course(infos)
            pools["course"] = list(course.exercises) if course is not None else []
            front = default_pool(infos)
            for role in ("duel", "wall"):
                pools[role] = [i for i in doc_pools.get(role, []) if i in lib] or front or list(lib)[:4]
        except Exception:  # noqa: BLE001 - pools are a convenience for the director
            _log.debug("simulator pools", exc_info=True)
            ids = list(lib)
            pools = {"course": ids[:4], "duel": ids[:4], "wall": ids[:4]}
        return pools

    def _assign_roles(self) -> None:
        self._pool_cache = self._pools()
        for ex_id, ex in (self._library or {}).items():
            ex.roles = tuple(role for role in ("course", "duel", "wall") if ex_id in self._pool_cache.get(role, []))

    def pool(self, role: str) -> list[str]:
        _ = self.library
        return list(self._pool_cache.get(role, []))

    def scenario_course(self) -> list[str]:
        lib = self.library
        if self.opt.scenario == "tour":
            wanted = [i for i in self.opt.tour_course if i in lib]
            preferred = [i for i in TOUR_PREFERRED if i in lib]
            if not wanted and len(preferred) == len(TOUR_PREFERRED):
                wanted = preferred
            return wanted or self.pool("course")[:TOUR_COURSE_ITEMS]
        wanted = [i for i in self.opt.course if i in lib]
        return wanted or self.pool("course")

    # ------------------------------------------------------------------ hello
    def hello(self) -> bytes:
        lib = self.library
        ring = self.ring.describe() if self.ring is not None else {"name": None}
        ring.update({"format": "nv12", "image_width": self.opt.width, "image_height": self.opt.height})
        fields = {
            "protocol": protocol.PROTOCOL_VERSION, "engine": "posekiosk-sim", "version": "sim-2", "simulated": True,
            "scenario": self.opt.scenario, "frames": ring, "camera": self.camera.to_dict(),
            "landmarks": list(LANDMARK_NAMES), "segments": list(SEGMENT_NAMES),
            "exercises": [ex.describe() for ex in lib.values()],
            "library": [{"id": ex.id, "name": ex.name, "category": (ex.info or {}).get("category", ex.region),
                         "difficulty": (ex.info or {}).get("difficulty", 1),
                         "facing": (ex.info or {}).get("facing", "front"), "builtin": True, "error": ""}
                        for ex in lib.values()],
            "courses": self._courses_doc if self._courses_doc is not None else {},
            "course": self.scenario_course(),
            "duel": self.pool("duel"),
            "wall": self.pool("wall"),
            # as the engine announces it: z_min / z_max are distances from the kiosk (SimOptions.zone is world z)
            "zone": {"x_min": self.opt.zone[0], "x_max": self.opt.zone[1], "z_min": -self.opt.zone[3],
                     "z_max": -self.opt.zone[2]},
            "fps": self.opt.fps,
        }
        admin = _admin_support()
        if admin is not None:  # pose devices / self-tests, calibrated camera, courses.json pools
            fields.update(admin.hello_fields(self))
        return protocol.encode(protocol.MSG_HELLO, fields)

    # ------------------------------------------------------------------ commands
    def handle_command(self, blob: bytes) -> list[bytes]:
        """Apply one encoded command; returns the replies to send now (a capture answers later, from ``step``)."""
        kind, fields, arrays = protocol.decode(blob)
        if kind != protocol.MSG_COMMAND:
            return []
        msg_id = int(fields.get("id", 0))
        cmd = str(fields.get("cmd", ""))
        args = fields.get("args") or {}
        studio = _studio_support()  # Pose Studio commands (APP_CONTRACT 7): preview, inline try-it, capture, engage
        if studio is not None and studio.handles(cmd, args):
            return studio.handle(self, msg_id, cmd, args)
        admin = _admin_support()
        if admin is not None and admin.handles(cmd, args):
            return admin.handle(self, msg_id, cmd, args)
        try:
            if cmd == "capture_pose":
                return self._capture(msg_id, args)
            if cmd == "pose_from_image":
                return self._pose_from_image(msg_id, args, arrays)
            data = self._command(cmd, args)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            return [protocol.reply(msg_id, ok=False, error=str(exc))]
        return [protocol.reply(msg_id, ok=True, data=data)]

    def _command(self, cmd: str, args: dict[str, Any]) -> dict[str, Any]:
        if cmd == "ping":
            return {"t_ns": int(self.t * 1e9)}
        if cmd == "set_mode":
            self.engine_mode = str(args.get("mode", self.engine_mode))
            screen = str(args.get("screen", self.engine_mode))
            if screen != self.screen:
                self.screen, self.screen_since = screen, self.t
            return {}
        if cmd == "set_players":
            self.wanted_players = max(1, min(2, int(args.get("count", 2))))
            return {}
        if cmd == "release_players":
            for v in self.visitors:
                if v.engaged:
                    self._pending_events.append(("player_left", v.slot, {"track_id": v.track_id, "reason": "released"}))
                v.engaged, v.slot, v.runner, v.runner_ex, v.runner_state = False, -1, None, None, None
                v.identifier, v.strike_q = None, None
            return {}
        if cmd == "engage":
            return {"ok": self._engage(int(args["track_id"]))}
        if cmd == "start_exercise":
            slot = int(args["slot"])
            v = self._player(slot)
            if v is None:
                raise ValueError(f"no player in slot {slot}")
            if isinstance(args.get("exercise"), dict):  # inline (studio "try it"), when the studio plug-in is absent
                ex = self._inline(args["exercise"])
            else:
                ex = self.library[str(args["exercise_id"])]
            options = args.get("options") if isinstance(args.get("options"), dict) else {}
            ex, hold_scale = _with_options(ex, options)
            self._start_runner(v, ex, hold_scale)
            # As the scoring-v2 engine answers (7.F, protocol.exercise_plan_fields), with the demonstration's staging
            # (a turn between the sides, sides that cannot be told apart) on top when it is on.
            return {"exercise_id": ex.id, **plan_fields(ex, hold_scale, sim_v2_demo())}
        if cmd == "stop_exercise":
            slot = args.get("slot")
            summaries = {}
            for v in self.visitors:
                if v.runner_ex is not None and (slot is None or v.slot == int(slot)):
                    summaries[str(v.slot)] = self._summary(v)
                    v.runner, v.runner_ex, v.runner_state = None, None, None
            return {"summary": summaries.get(str(slot)) if slot is not None else summaries}
        if cmd == "preview_exercise":
            return self._preview(args["exercise"])
        if cmd == "start_identify":
            return self._start_identify(int(args.get("slot", 0)), args.get("candidates") or [])
        if cmd == "stop_identify":
            slot = args.get("slot")
            for v in self.visitors:
                if slot is None or v.slot == int(slot):
                    v.identifier = None
                    v.identify_keys = []
                    v.strike_q = None
            return {}
        if cmd == "get_status":
            return self._status_fields()
        if cmd == "reload_library":
            with self._lib_lock:
                self._library = None
            return {"exercises": list(self.library), "problems": []}
        if cmd in ("set_zone", "set_config", "shutdown", "set_camera"):
            return {}
        raise ValueError(f"command {cmd!r} is not supported by the simulator")

    def _player(self, slot: int) -> Visitor | None:
        return next((v for v in self.visitors if v.engaged and v.slot == slot), None)

    def _engage(self, track_id: int) -> bool:
        v = next((v for v in self.visitors if v.seen and v.track_id == track_id and not v.gone), None)
        if v is None or v.engaged:
            return False
        taken = {p.slot for p in self.visitors if p.engaged}
        if len(taken) >= max(self.wanted_players, 1) or len(taken) >= 2:
            return False
        v.slot = min(s for s in range(2) if s not in taken)
        v.engaged = True
        v.join_s = 0.0
        self._pending_events.append(("player_joined", v.slot, {"track_id": v.track_id, "stature_m": round(v.stature, 3)}))
        return True

    def _inline(self, document: dict[str, Any]) -> SimExercise:
        from ..posekit import compile_report

        return from_compiled(compile_report(document, self.camera).compiled, None)

    def _preview(self, document: dict[str, Any]) -> dict[str, Any]:
        """Compile an unsaved exercise against the simulator's camera (the engine's reply layout)."""
        from ..posekit import compile_report

        report = compile_report(document, self.camera)
        c = report.compiled
        return _clean({
            "compiled": {
                "id": c.id, "facing_deg": round(math.degrees(c.facing), 1),
                "facing_range_deg": [round(math.degrees(v), 1) for v in c.facing_range],
                "legs": [{"kind": p.kind, "start": p.start, "goal": p.goal, "seconds": p.seconds, "side": p.side}
                         for p in c.cycle],
                "poses": sorted(c.poses), "repetitions": c.repetitions, "pass_score": c.pass_score,
            },
            "warnings": [{"code": w.code, "ko": w.ko, "en": w.en, "key": w.key, "start": w.start, "goal": w.goal}
                         for w in report.warnings],
            "view": report.view, "camera": report.camera.to_dict(),
        })

    def _capture(self, msg_id: int, args: dict[str, Any]) -> list[bytes]:
        """``capture_pose`` (fallback): answered after the capture window with the visitor's own pose."""
        from ..kinematics.anatomy import spec_from_pose

        slot = args.get("slot")
        v = self._player(int(slot)) if slot is not None else None
        if v is None:
            v = next((p for p in self.visitors if p.seen and not p.gone), None)
        if v is None:
            return [protocol.reply(msg_id, ok=False, error="nobody in view")]
        seconds = float(args.get("seconds", 1.0) or 1.0)
        frames = max(1, int(round(seconds * self.opt.fps)))

        def finish() -> list[bytes]:
            if v not in self.visitors or not v.seen or v.gone:
                return [protocol.reply(msg_id, ok=False, error="the person left the camera view")]
            spec = spec_from_pose(Pose(np.asarray(v.quat, dtype=np.float32).copy()))
            return [protocol.reply(msg_id, ok=True, data=_clean({"pose": spec, "residual": 0.012, "frames": frames,
                                                                 "track_id": v.track_id}))]

        self.deferred.append((self.t + max(0.2, seconds), finish))
        return []

    def _pose_from_image(self, msg_id: int, args: dict[str, Any], arrays: dict[str, np.ndarray]) -> list[bytes]:
        """``pose_from_image`` (studio "import from a photo"), answered like the engine after a moment's work.

        The simulator has no pose model: a picture without detail (a blank image) has nobody in it; any other picture
        "shows" one of the library's key poses, chosen from the picture's content (the same photo always gives the
        same pose), with a quality that varies the same way. The image is read here and dropped, never stored."""
        import hashlib

        from ..kinematics.anatomy import spec_from_pose
        from ..kinematics.poseops import mirror_pose

        image = arrays.get("image") if isinstance(arrays, dict) else None
        if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            return [protocol.reply(msg_id, ok=False, error="pose_from_image needs the array 'image' uint8[H, W, 3]")]
        h, w = int(image.shape[0]), int(image.shape[1])
        if max(h, w) > protocol.MAX_IMAGE_SIDE or min(h, w) < 16:
            return [protocol.reply(msg_id, ok=False, error=f"image of {w} x {h} pixels: the longest side must be "
                                                           f"16..{protocol.MAX_IMAGE_SIDE}")]
        small = np.ascontiguousarray(image[:: max(1, h // 48), :: max(1, w // 48)])
        digest = int.from_bytes(hashlib.sha1(small.tobytes()).digest()[:4], "little")
        keys = sorted((ex_id, key) for ex_id, ex in self.library.items() for key in ex.quats
                      if key != "neutral" and not key.endswith("~m"))
        if float(small.astype(np.float32).std()) < 3.0 or not keys:
            data: dict[str, Any] = {
                "pose": None, "residual": None, "quality": 0.0, "people": 0, "box": None, "ms": 41.0,
                "warnings": [{"code": "no_person", "ko": "사진에서 사람을 찾지 못했어요",
                              "en": "No person was found in the photo"}]}
        else:
            ex_id, key = keys[digest % len(keys)]
            pose = Pose(np.asarray(self.library[ex_id].quat(key), dtype=np.float32).copy())
            if bool(args.get("mirror", False)):
                pose = mirror_pose(pose)
            quality = 0.55 + 0.4 * ((digest >> 12) % 101) / 100.0
            warnings = [] if quality >= 0.7 else [{"code": "low_confidence",
                                                    "ko": "사람이 또렷하게 보이지 않아요: 결과를 꼭 확인해 주세요",
                                                    "en": "The person is not clearly visible: check the result"}]
            data = {"pose": spec_from_pose(pose), "residual": round(0.02 + 0.1 * (1.0 - quality), 4),
                    "quality": round(quality, 3), "people": 1, "warnings": warnings, "ms": 88.0,
                    "box": [round(w * 0.3, 1), round(h * 0.08, 1), round(w * 0.7, 1), round(h * 0.95, 1)]}
        payload = _clean(data)
        self.deferred.append((self.t + 0.6, lambda: [protocol.reply(msg_id, ok=True, data=payload)]))
        return []

    def _start_identify(self, slot: int, candidates: list[Any]) -> dict[str, Any]:
        from ..scoring.identify import PoseIdentifier

        v = self._player(slot)
        if v is None:
            raise ValueError(f"no player in slot {slot}")
        lib = self.library
        found: dict[str, Any] = {}
        for item in candidates:
            ex_id, _, key = str(item).partition("#")
            ex = lib.get(ex_id)
            if ex is None or ex.compiled is None:
                continue
            keys = [key] if key else [k for k in ex.compiled.poses if "~" not in k and k != "neutral"]
            for k in keys:
                if k in ex.compiled.poses:
                    found[f"{ex_id}#{k}"] = ex.compiled.poses[k]
        if not found:
            raise ValueError("no usable candidates")
        v.identifier = PoseIdentifier(found, v.scale)
        v.identify_keys = list(found)
        v.identify_at = self.t
        v.strike_q = None
        return {"candidates": sorted(found)}

    def _start_runner(self, v: Visitor, ex: SimExercise, hold_scale: float = 1.0) -> None:
        v.runner_ex = ex
        v.runner_state = None
        v.follow = _Follow()
        v.strike_q = None
        #: Runner v2 bookkeeping (``_v2_fields``): the current leg and when it began, the side, a planned turn.
        v.v2 = {"leg": -1, "leg_t0": self.t, "side": "", "turn_until": -1.0, "turn_freeze": 0.0, "limited": 0,
                "hold_scale": float(hold_scale), "rows": {}}
        if self.use_runner and ex.compiled is not None:
            params = RunnerParams(move_timeout_s=10.0, hold_timeout_extra_s=8.0,
                                  hold_time_scale=min(max(float(hold_scale), 0.1), 4.0))
            v.runner = ExerciseRunner(ex.compiled, v.scale, self.camera, params)
        else:
            v.runner = _ScriptedRunner(ex)

    def _summary(self, v: Visitor) -> dict[str, Any] | None:
        if v.runner is None:
            return None
        try:
            s = v.runner.summary()
            out = _clean(s.to_dict() if hasattr(s, "to_dict") else dict(s))
        except Exception:  # noqa: BLE001 - a summary is optional decoration
            _log.debug("summary failed", exc_info=True)
            return None
        if isinstance(out, dict):
            out.setdefault("sides_distinguishable", True)
            if sim_v2_demo():  # the sides could not be told apart: no per-side results (7.F)
                out.update(asymmetry=None, sides_distinguishable=False, side_scores={}, side_scores_abs={},
                           alternating=False)
        return out

    def _v2_fields(self, v: Visitor, fields: dict[str, Any], t: float) -> None:
        """The runner v2 fields (7.F): the leg's planned facing, a turn in progress at a side change (demo), the hold
        rate, view_limited with a visibility cue that names the part (demo), and the leg clock.

        Without the demonstration a runner that sends them (the scoring-v2 ``RunnerState.to_fields`` sends all six)
        keeps its own values; these fill in only what a runner leaves out. With it (``POSEKIOSK_SIM_V2_DEMO``) the staged
        values win (``_DEMO_KEYS``; the hold rate while a turn or a limited view is staged), because the real runner
        always sends ``turning`` and ``view_limited`` False on the nominal camera and the demo exists to show those
        renderings."""
        ex = v.runner_ex
        st = getattr(v, "v2", None)
        if ex is None or st is None:
            return
        demo = sim_v2_demo()
        leg = int(fields.get("leg", 0) or 0)
        side = str(fields.get("side", "none") or "none")
        kind = str(fields.get("kind", "") or "")
        cache = st.setdefault("rows", {})
        if demo not in cache:  # the plan of this run, as the start_exercise reply gave it
            cache[demo] = leg_plan_rows(ex, float(st.get("hold_scale", 1.0)), demo)
        rows = cache[demo]
        row = rows[leg % len(rows)] if rows else {}
        target = math.radians(float(row.get("facing_deg", math.degrees(float(ex.facing)))))
        if leg != st["leg"]:
            st["leg"], st["leg_t0"], st["turn_freeze"] = leg, t, 0.0
        if demo and side in ("left", "right") and st["side"] in ("left", "right") and side != st["side"]:
            st["turn_until"] = t + SIM_TURN_S  # a side change of a plan that turns the visitor
        st["side"] = side if side in ("left", "right") else st["side"]
        turning = demo and t < st["turn_until"]
        if turning:
            st["turn_freeze"] += self.dt  # the leg clock waits while the visitor turns
        seconds = float(row.get("seconds", 5.0) or 5.0)
        in_pose = bool(fields.get("in_pose", False))
        # A stretch of a limited view in the middle of every hold (demo): the camera loses the forearm, then the
        # visitor is asked to step left.
        hold_t = t - st["leg_t0"]
        limited = demo and kind == "hold" and not turning and 1.0 <= hold_t < 1.0 + min(3.0, 0.6 * seconds)
        out = {
            "facing_target": round(target, 4), "turning": turning,
            "hold_rate": (0.0 if turning or limited else (1.0 if in_pose else 0.0)) if kind == "hold" else 0.0,
            "view_limited": limited,
            "leg_time_s": round(max(0.0, t - st["leg_t0"] - st["turn_freeze"]), 2),
            "leg_timeout_s": round(seconds + (8.0 if kind == "hold" else 10.0), 2),
        }
        for key, value in out.items():
            if demo and (key in _DEMO_KEYS or (key == "hold_rate" and (turning or limited))):
                fields[key] = value  # the staged rendering wins over the runner's own value
            else:
                fields.setdefault(key, value)
        if turning:
            delta = (target - float(v.heading) + math.pi) % (2 * math.pi) - math.pi
            fields["cues"] = [{"key": "facing.turn_left" if delta >= 0 else "facing.turn_right", "element": "",
                               "dir": [0.0, 0.0, 0.0], "deg": round(abs(math.degrees(delta)), 1), "priority": 3}]
        elif limited:
            step = "visibility.step_back" if hold_t < 1.0 + min(1.5, 0.3 * seconds) else "visibility.step_left"
            fields["cues"] = [{"key": step, "element": "l_forearm" if step.endswith("back") else "r_hand",
                               "dir": [0.0, 0.0, -1.0] if step.endswith("back") else [1.0, 0.0, 0.0],
                               "distance": 0.5 if step.endswith("back") else 0.4, "deg": 0.0, "priority": 4}]

    # ------------------------------------------------------------------ one frame
    def step(self) -> tuple[list[bytes], np.ndarray | None]:
        """Advance one camera frame. Returns the encoded messages and the NV12 frame (also kept for lookup)."""
        with self._lock:
            return self._step()

    def _step(self) -> tuple[list[bytes], np.ndarray | None]:
        lib = self.library
        t, dt = self.t, self.dt
        t_capture = time.monotonic_ns() if self._wallclock else int(t * 1e9)
        self._director.update(t)
        msgs: list[bytes] = []
        people: list[dict[str, Any]] = []
        xy_list, conf_list, xys_list, vxy_list = [], [], [], []
        runners: list[dict[str, Any]] = []
        r_arrays: dict[str, list[np.ndarray]] = {k: [] for k in ("ghost_xy", "ghost_depth", "seg_closeness",
                                                                 "seg_active", "seg_z")}
        figures = []
        for v in list(self.visitors):
            if v.runner is not None:
                v.follow_runner(t, lib)
            v.update(t, dt)
            if v.gone:
                self._remove(v)
                continue
            world = v.lm_b @ rot_y(v.heading).T + v.root
            uv, depth = self.camera.project(world)
            root_uv = self.camera.project(v.root[None])[0][0]
            figures.append((uv, depth, v.stature, root_uv, v.shirt))
            pelvis_u = float(uv[_L["pelvis"], 0])
            in_view = -40.0 < pelvis_u < self.opt.width + 40.0 and float(depth[_L["pelvis"]]) > 0.3
            if not in_view:
                if v.seen:
                    self._lose(v)
                v.prev_uv = None
                continue
            if not v.seen:
                v.seen = True
                v.track_id = next(self._track)
                self._pending_events.append(("person_entered", -1, {"track_id": v.track_id}))
            obs = synth_observation(v.quat, v.scale, self.camera, v.root, v.heading, noise_px=self.opt.noise_px,
                                    sigma_px=self.sigma_px, conf=LANDMARK_CONF, rng=self.rng, frame_id=self.frame_index,
                                    t_capture_ns=int(t * 1e9))
            outside = ((obs.xy[:, 0] < 0) | (obs.xy[:, 0] >= self.opt.width) | (obs.xy[:, 1] < 0)
                       | (obs.xy[:, 1] >= self.opt.height))
            obs.conf[:NUM_BASE_LANDMARKS][outside[:NUM_BASE_LANDMARKS]] = 0.0
            fill_derived_observation(obs)
            in_zone = self._in_zone(v)
            self._join_logic(v, in_zone, dt)
            # Body measurement, as the tracker reports it: every frame with the limbs in view adds evidence, full
            # after about 40 frames (posekiosk.engine.body.BodyEstimator, evidence_full).
            limbs = obs.conf[[_L["l_shoulder"], _L["r_shoulder"], _L["l_elbow"], _L["r_elbow"], _L["l_wrist"],
                              _L["r_wrist"], _L["l_hip"], _L["r_hip"], _L["l_knee"], _L["r_knee"]]]
            if float(np.median(limbs)) >= 0.5:
                v.evidence = min(1.0, v.evidence + 1.0 / 40.0)
            person = {
                "track_id": v.track_id, "slot": v.slot, "engaged": v.engaged, "in_zone": in_zone,
                "quality": round(float(np.mean(obs.conf[:NUM_BASE_LANDMARKS])), 4),
                "heading": round(float(v.heading), 4), "root_w": [round(float(c), 4) for c in v.root],
                "stature_m": round(v.stature, 3), "bbox": [round(float(c), 1) for c in obs.bbox],
                "join_progress": round(min(1.0, v.join_s / 0.8), 3), "body_evidence": round(v.evidence, 3),
            }
            if v.engaged:
                person["hand_cursor"] = self._hand_cursor(v)
            people.append(person)
            xy_list.append(obs.xy)
            conf_list.append(obs.conf)
            # display landmarks: the noise-free projection (a perfect smoother) and its velocity in px per real second
            true_uv = np.asarray(uv, dtype=np.float32)
            vel = np.zeros_like(true_uv) if v.prev_uv is None else (true_uv - v.prev_uv) * np.float32(self.opt.fps)
            v.prev_uv = true_uv
            xys_list.append(true_uv)
            vxy_list.append(np.where(np.isfinite(vel), vel, 0.0).astype(np.float32))
            if v.runner is not None and v.engaged:
                state = v.runner.update(obs, v.root, t)
                v.runner_state = state
                fields = _clean(state.to_fields())
                fields["slot"] = v.slot
                self._v2_fields(v, fields, t)
                runners.append(fields)
                for name, arr in state.arrays().items():
                    r_arrays[name].append(arr)
                for ev in state.events:
                    kind = "cannot_see" if ev == "lost" else ev
                    if kind in protocol.EVENTS:
                        data: dict[str, Any] = {"exercise_id": v.runner_ex.id if v.runner_ex else "",
                                                "leg": state.leg, "side": state.side, "kind": state.kind}
                        if kind == "exercise_complete":
                            data["summary"] = self._summary(v)
                        if ev == "lost":
                            data["reason"] = "lost"
                        self._pending_events.append((kind, v.slot, data))
            if v.identifier is not None and v.engaged and self.frame_index % 2 == 0:
                try:
                    ranking = v.identifier.identify(obs, self.camera, v.root, heading_grid(0.0, 40.0, 10.0))
                    self._pending_events.append(("identify_result", v.slot, ranking.to_dict()))
                except Exception:  # noqa: BLE001 - identification is decoration for the simulator
                    _log.debug("identify failed", exc_info=True)
        frame = None
        if self.renderer is not None:
            frame = self.renderer.render(figures)
            self._recent[self.frame_index] = frame
            self._recent.pop(self.frame_index - 3, None)
        arrays: dict[str, np.ndarray] = {
            "xy": np.stack(xy_list).astype(np.float32) if xy_list else np.zeros((0, NUM_LANDMARKS, 2), np.float32),
            "conf": np.stack(conf_list).astype(np.float32) if conf_list else np.zeros((0, NUM_LANDMARKS), np.float32),
            "xy_s": np.stack(xys_list).astype(np.float32) if xys_list else np.zeros((0, NUM_LANDMARKS, 2), np.float32),
            "vxy": np.stack(vxy_list).astype(np.float32) if vxy_list else np.zeros((0, NUM_LANDMARKS, 2), np.float32),
        }
        shapes = {"ghost_xy": (NUM_LANDMARKS, 2), "ghost_depth": (NUM_LANDMARKS,), "seg_closeness": (NUM_SEGMENTS,),
                  "seg_active": (NUM_SEGMENTS,), "seg_z": (NUM_SEGMENTS,)}
        for name, items in r_arrays.items():
            dtype = np.uint8 if name == "seg_active" else np.float32
            arrays[name] = (np.stack(items).astype(dtype) if items else np.zeros((0, *shapes[name]), dtype))
        frame_fields = {
            "frame_id": self.frame_index, "t_capture_ns": t_capture, "t_done_ns": t_capture + 12_000_000,
            "mode": self.engine_mode, "people": people, "runners": runners,
        }
        admin = _admin_support()
        if admin is not None:  # calibration sampling and progress events, test recording, a fresh hello
            msgs.extend(admin.step(self, t))
        msgs.append(protocol.encode(protocol.MSG_FRAME, frame_fields, arrays))
        for kind, slot, data in self._pending_events:
            msgs.append(protocol.encode(protocol.MSG_EVENT, {"kind": kind, "slot": slot, "t_ns": int(t * 1e9),
                                                             "data": _clean(data)}))
        self._pending_events.clear()
        if self.deferred:
            due = [make for t_due, make in self.deferred if t_due <= t]
            self.deferred = [d for d in self.deferred if d[0] > t]
            for make in due:
                msgs.extend(make())
        if t >= self._next_status:
            self._next_status = t + 1.0
            msgs.append(protocol.encode(protocol.MSG_STATUS, self._status_fields()))
        self.frame_index += 1
        self.t = self.frame_index * self.dt
        return msgs, frame

    def _status_fields(self) -> dict[str, Any]:
        jitter = float(self.rng.normal(0.0, 0.25))
        n_view = sum(1 for v in self.visitors if v.seen)
        n_zone = sum(1 for v in self.visitors if v.seen and self._in_zone(v))
        n_eng = sum(1 for v in self.visitors if v.engaged)
        fields = {
            "fps_camera": round(self.opt.fps, 2), "fps_pipeline": round(self.opt.fps - abs(jitter), 2),
            # the engine's stages (protocol.STATUS_FIELDS): pose = the tracker update, landmarks / detect = the network
            # calls inside it (detect over the frames that search for people only)
            "ms": {"pose": 13.5, "runners": 2.4, "publish": 0.6, "total": round(20.7 + jitter, 2), "landmarks": 8.2,
                   "detect": 4.5},
            "ms_p95_total": round(27.0 + abs(jitter), 2), "dropped": 0,
            # the engine's keys (BlazePose.stage_devices); posekiosk.app.admin.simext adds the NPU block and staging
            "devices": {"detector": "SIM", "pose": "SIM", "crop": "SIM", "standby": "SIM (fused)", "degraded": []},
            "camera": {"ok": True, "device": "Simulated camera",
                       "mode": f"{self.opt.width}x{self.opt.height}@{self.opt.fps:g} NV12", "exposure_locked": False},
            "people": {"in_view": n_view, "in_zone": n_zone, "engaged": n_eng},
            "memory_mb": 0.0, "mode": self.engine_mode,
        }
        admin = _admin_support()
        if admin is not None:  # camera modes and controls, as the engine's camera describe() reports them
            admin.status_fields(self, fields)
        return fields

    def _in_zone(self, v: Visitor) -> bool:
        x0, x1, z0, z1 = self.opt.zone
        return bool(x0 <= v.root[0] <= x1 and z0 <= v.root[2] <= z1)

    def _join_logic(self, v: Visitor, in_zone: bool, dt: float) -> None:
        hand_up = bool(v.lm_b[_L["r_wrist"], 1] > v.lm_b[_L["head_top"], 1]
                       or v.lm_b[_L["l_wrist"], 1] > v.lm_b[_L["head_top"], 1])
        if v.engaged or not in_zone:
            v.join_s = 0.0
            return
        v.join_s = v.join_s + dt if hand_up else max(0.0, v.join_s - 2.0 * dt)
        if v.join_s >= 0.8:
            taken = {p.slot for p in self.visitors if p.engaged}
            if len(taken) >= self.wanted_players:
                return
            v.slot = min(s for s in range(2) if s not in taken)
            v.engaged = True
            v.join_s = 0.0
            self._pending_events.append(("join_gesture", v.slot, {"track_id": v.track_id}))
            self._pending_events.append(("player_joined", v.slot, {"track_id": v.track_id,
                                                                   "stature_m": round(v.stature, 3)}))

    def _hand_cursor(self, v: Visitor) -> dict[str, list[float]]:
        lm = v.lm_b
        s = v.stature
        out = {}
        top = float(lm[_L["head_top"], 1])
        hip_y = float(lm[_L["hip_mid"], 1])
        for hand in ("l", "r"):
            wrist = lm[_L[f"{hand}_wrist"]]
            shoulder = lm[_L[f"{hand}_shoulder"]]
            length = 0.332 * s
            u = 0.5 - (float(wrist[0]) - float(shoulder[0])) / length
            v_ = (top - float(wrist[1])) / max(top - float(shoulder[1]), 1e-3)
            active = bool(float(wrist[1]) > hip_y + 0.12 * s and float(wrist[2]) > 0.05 * s)
            out[hand] = [round(float(np.clip(u, 0.0, 1.0)), 4), round(float(np.clip(v_, 0.0, 1.0)), 4), active]
        return out

    def _lose(self, v: Visitor) -> None:
        v.seen = False
        v.evidence = 0.0  # a new track measures the body again
        self._pending_events.append(("person_left", -1, {"track_id": v.track_id}))
        if v.engaged:
            self._pending_events.append(("player_left", v.slot, {"track_id": v.track_id, "reason": "left"}))
            v.engaged, v.slot, v.runner, v.runner_ex = False, -1, None, None
            v.identifier = None

    def _remove(self, v: Visitor) -> None:
        if v.seen:
            self._lose(v)
        self.visitors.remove(v)

    def spawn(self, x: float, z: float, heading: float = 0.0, stature: float | None = None,
              engaged_slot: int | None = None) -> Visitor:
        vid = next(self._vid)
        stature = float(stature if stature is not None else self.rng.uniform(1.52, 1.84))
        v = Visitor(vid, stature, (x, z), heading, np.random.default_rng(self.rng.integers(1 << 31)), shirt=vid)
        v.arm = "r"
        v.update(self.t, 0.0)
        if engaged_slot is not None:
            v.seen = True
            v.track_id = next(self._track)
            v.engaged, v.slot = True, int(engaged_slot)
            self._pending_events.append(("person_entered", -1, {"track_id": v.track_id}))
            self._pending_events.append(("player_joined", v.slot, {"track_id": v.track_id,
                                                                   "stature_m": round(stature, 3)}))
        self.visitors.append(v)
        return v

    # ------------------------------------------------------------------ pixels
    def frame_pixels(self, frame_id: int) -> np.ndarray | None:
        frame = self._recent.get(int(frame_id))
        return None if frame is None else frame

    # ------------------------------------------------------------------ background thread
    def kill(self, seconds: float = 3.0, mode: str = "drop") -> None:
        """Simulate an engine outage of ``seconds`` (thread-safe). ``drop``: the connection closes at once, as when
        the engine process dies; ``stall``: the pipe stays open but nothing is sent, as when the engine hangs.
        The simulated world keeps running (players stay joined); :meth:`accepting` says when a new connection may
        be served again."""
        if mode not in ("drop", "stall"):
            raise ValueError(f"unknown fault mode {mode!r}")
        self._fault = (mode, max(0.0, float(seconds)))

    def accepting(self) -> bool:
        """True when the simulator can serve a new connection (not running and not inside a simulated outage)."""
        running = self._thread is not None and self._thread.is_alive()
        return not running and not self._stop.is_set() and time.monotonic() >= self._down_until

    def start(self, conn: mpc.Connection) -> None:
        """Serve ``conn`` from a background thread in real time until :meth:`stop` (or a simulated outage)."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("simulator already running")
        if self.ring is not None:  # the ring of a previous connection goes away with it, as with a restarted engine
            self.ring.close()
            self.ring = None
        if self.opt.use_ring and self.renderer is not None:
            name = f"posekiosk_sim_{os.getpid()}_{next(self._ring_counter)}_{self.opt.seed}"
            try:
                self.ring = FrameRing.create(name, self.opt.width, self.opt.height * 3 // 2, 1, slots=3)
            except OSError as exc:
                _log.warning("simulator cannot create a frame ring (%s); pixels are handed over in-process", exc)
                self.ring = None
        self._stop.clear()
        self._wallclock = True
        # Created and started under the lock: the link may restart the simulator from its reader thread while the
        # application stops it from the GUI thread, and joining a thread that is not started yet raises.
        with self._life:
            self._thread = threading.Thread(target=self._serve, args=(conn,), name="posekiosk-sim", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        with self._life:
            thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread() and thread.ident is not None:
            thread.join(timeout)
        if self.ring is not None:
            self.ring.close()
            self.ring = None

    def _serve(self, conn: mpc.Connection) -> None:
        period = 1.0 / self.opt.fps
        # Commands are read by a thread of their own, as the engine's server does: the app's link writes a large
        # command (a pose_from_image photo is megabytes) without reading meanwhile, so a simulator that read only
        # between its own sends would block in send with the pipe full of frames, and both sides would wait for ever.
        inbox: collections.deque[bytes] = collections.deque()
        quit_rx = threading.Event()

        def receive() -> None:
            try:
                while not quit_rx.is_set():
                    if conn.poll(0.05):
                        inbox.append(conn.recv_bytes(protocol.MAX_COMMAND_BYTES))
            except (EOFError, OSError, BrokenPipeError, ValueError):
                pass  # the pipe closed: the serving loop notices on its next send

        rx = threading.Thread(target=receive, name="posekiosk-sim-recv", daemon=True)
        try:
            rx.start()  # before anything is sent: the hello alone can fill the pipe
            _ = self.library  # compiled here, on the simulator's own thread, never on the GUI thread
            conn.send_bytes(self.hello())
            next_t = time.perf_counter()
            while not self._stop.is_set():
                if self._fault is not None:
                    mode, seconds = self._fault
                    self._fault = None
                    self._down_until = time.monotonic() + seconds
                    _log.warning("simulated engine outage: %s for %.1f s", mode, seconds)
                    if mode == "drop":
                        break  # the finally clause closes the pipe, as a dying engine process would
                    self._stop.wait(seconds)  # stall: keep the pipe open and say nothing
                    inbox.clear()  # a hung engine never answers what it was sent meanwhile
                    next_t = time.perf_counter()
                while inbox:
                    for out in self.handle_command(inbox.popleft()):
                        conn.send_bytes(out)
                msgs, frame = self.step()
                if frame is not None and self.ring is not None:
                    self.ring.publish(frame.reshape(frame.shape[0], frame.shape[1], 1), self.frame_index - 1,
                                      int((self.frame_index - 1) * self.dt * 1e9))
                for m in msgs:
                    conn.send_bytes(m)
                next_t += period
                delay = next_t - time.perf_counter()
                if delay < -0.25:
                    next_t = time.perf_counter()  # we fell behind (debugger, slow machine): do not try to catch up
                elif delay > 0:
                    self._stop.wait(delay)
        except (EOFError, OSError, BrokenPipeError) as exc:
            if not self._stop.is_set():
                _log.info("simulator pipe closed: %s", exc)
        except Exception:  # noqa: BLE001 - log, then end the stream like a crashed engine would
            _log.exception("simulator crashed")
        finally:
            quit_rx.set()
            if rx.is_alive():
                rx.join(0.5)
            try:
                conn.close()
            except OSError:  # pragma: no cover
                pass


class _ScriptedRunner:
    """Fallback when the real runner cannot be imported: fakes a plausible runner state over time."""

    def __init__(self, ex: SimExercise) -> None:
        self.ex = ex
        self.t0: float | None = None
        self.leg = 0
        self.rep = 0
        self.leg_t = 0.0

    def update(self, obs: Any, root: Any, t: float) -> Any:
        if self.t0 is None:
            self.t0 = t
        kind, _start, _goal, seconds, side, _ret = self.ex.cycle[self.leg]
        events: list[str] = []
        self.leg_t = t - self.t0
        done = False
        if self.leg_t > min(seconds, 30.0) + 0.8:
            events.append("leg_complete")
            self.leg += 1
            self.t0 = t
            if self.leg >= len(self.ex.cycle):
                self.leg = len(self.ex.cycle) - 1
                events += ["rep_complete", "exercise_complete"]
                done = True
        score = float(np.clip(self.leg_t / max(seconds, 1.0), 0, 1))
        return _FakeState(self.ex.id, self.leg, len(self.ex.cycle), kind, side, self.rep, score, done, events,
                          hold_need=seconds if kind == "hold" else 0.0, hold=min(self.leg_t, seconds))

    def summary(self) -> dict[str, Any]:
        return {"exercise_id": self.ex.id, "score": 0.8, "score_abs": 0.8, "passed": True, "reps_total": 1,
                "reps_counted": 1, "side_scores": {}}


@dataclass
class _FakeState:
    exercise_id: str
    leg: int
    leg_count: int
    kind: str
    side: str
    rep: int
    score: float
    done: bool
    events: list[str]
    hold_need: float = 0.0
    hold: float = 0.0

    def to_fields(self) -> dict[str, Any]:
        return {"exercise_id": self.exercise_id, "leg": self.leg, "leg_count": self.leg_count, "kind": self.kind,
                "side": self.side, "phase": self.score, "score": self.score, "achievement": self.score,
                "compliance": 1.0, "coverage": 1.0, "can_see": True, "hold_s": self.hold if self.kind == "hold" else 0.0,
                "hold_need_s": self.hold_need, "rep": self.rep, "reps": 0, "reps_total": 1, "heading": 0.0,
                "facing_ok": True, "done": self.done, "events": list(self.events), "cues": []}

    def arrays(self) -> dict[str, np.ndarray]:
        return {"ghost_xy": np.zeros((NUM_LANDMARKS, 2), np.float32),
                "ghost_depth": np.zeros(NUM_LANDMARKS, np.float32),
                "seg_closeness": np.full(NUM_SEGMENTS, self.score, np.float32),
                "seg_active": np.zeros(NUM_SEGMENTS, np.uint8), "seg_z": np.zeros(NUM_SEGMENTS, np.float32)}


def _clean(value: Any) -> Any:
    """JSON-safe copy: NumPy scalars to Python, non-finite floats to 0, tuples to lists."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if hasattr(value, "__dataclass_fields__"):
        return _clean({k: getattr(value, k) for k in value.__dataclass_fields__})
    return value


# ------------------------------------------------------------------------------------------------------------ director
class _Director:
    """Scripts the virtual visitors of a scenario, reacting to the screen the app reports with ``set_mode``."""

    def __init__(self, sim: SimulatedEngine) -> None:
        self.sim = sim
        self.scenario = sim.opt.scenario
        self.stage = "init"
        self.stage_t = 0.0
        self.loop = 0
        self.actors: list[Visitor] = []
        self.next_passer = 2.0
        self.menu_hover = 0
        self.rng = np.random.default_rng(sim.opt.seed + 7)

    def go(self, stage: str, t: float) -> None:
        self.stage, self.stage_t = stage, t

    def update(self, t: float) -> None:
        handler: Callable[[float], None] = getattr(self, f"_run_{self.scenario}")
        handler(t)

    # ------------------------------------------------------------------ helpers
    def _since(self, t: float) -> float:
        return t - self.stage_t

    def _screen_for(self, t: float) -> float:
        return t - self.sim.screen_since

    def _arrive(self, x: float, z: float, from_side: float, t: float, stature: float | None = None) -> Visitor:
        v = self.sim.spawn(3.2 * from_side, z - 0.25, heading=-from_side * math.pi / 2, stature=stature)
        v.walk_to(x, z)
        self.actors.append(v)
        return v

    def _passers(self, t: float, z: float) -> None:
        if t >= self.next_passer:
            side = 1.0 if self.rng.random() < 0.5 else -1.0
            v = self.sim.spawn(3.4 * side, z + float(self.rng.uniform(-0.4, 0.4)), heading=-side * math.pi / 2)
            v.leave(-side)
            self.next_passer = t + float(self.rng.uniform(6.0, 10.0))

    def _in_screen(self, *names: str) -> bool:
        return self.sim.screen in names

    def _engaged(self) -> list[Visitor]:
        return [v for v in self.actors if v.engaged and not v.gone]

    def _strike(self, v: Visitor, t: float) -> None:
        """Answer a quiz / pose identification: after a moment of thought, strike one of the candidate poses."""
        keys = v.identify_keys
        if not keys or t - v.identify_at < 2.2 or v.strike_q is not None:
            return
        choice = keys[int(self.rng.integers(len(keys)))]
        ex_id, _, key = choice.partition("#")
        ex = self.sim.library.get(ex_id)
        if ex is not None:
            v.strike_q = qslerp(_REST, ex.quat(key), float(self.rng.uniform(0.9, 1.05))).astype(np.float32)

    def _behave_session(self, t: float, choice: str) -> None:
        """Shared behaviour of joined players across menu / notice / play / quiz / results / survey."""
        screen = self.sim.screen
        dwell = self._screen_for(t)
        players = sorted(self._engaged(), key=lambda v: v.slot)
        for v in players:
            if v.runner is not None:
                v.point(None)
                continue
            if v.identifier is not None:
                v.point(None)
                self._strike(v, t)
                continue
            v.strike_q = None
            if screen == "menu" and v.slot == 0:
                need = 2 if choice == "duel" else 1
                if len(players) >= need and dwell > 1.6:
                    v.point(menu_tile_centre(choice))
                else:
                    v.point(None)
            elif screen == "survey" and v.slot == 0 and dwell > 1.2:
                v.point(survey_star_centre(5))
            else:
                v.point(None)

    # ------------------------------------------------------------------ scenarios
    def _run_attract(self, t: float) -> None:
        self._passers(t, -5.0)

    def _run_approach(self, t: float) -> None:
        if self.stage == "init" or (self.stage == "gone" and self._since(t) > 3.0):
            self.actors = [a for a in self.actors if not a.gone]
            self._arrive(0.1, -1.15, 1.0 if self.loop % 2 == 0 else -1.0, t)
            self.loop += 1
            self.go("in", t)
        v = self.actors[-1] if self.actors else None
        if v is None:
            return
        if self.stage == "in" and v.target is None and self._since(t) > 2.0:
            self.go("close", t)
        elif self.stage == "close" and self._since(t) > 3.5:
            v.walk_to(0.0, -2.5)
            self.go("back", t)
        elif self.stage == "back" and v.target is None and self._since(t) > 5.0:
            v.leave(1.0)
            self.go("gone", t)

    def _run_join(self, t: float) -> None:
        if self.stage == "init" or (self.stage == "gone" and self._since(t) > 4.0):
            self.actors = [a for a in self.actors if not a.gone]
            self._arrive(0.0, -2.5, -1.0 if self.loop % 2 == 0 else 1.0, t)
            self.loop += 1
            self.go("in", t)
        v = self.actors[-1]
        if self.stage == "in" and v.target is None and self._since(t) > 1.5:
            v.raise_hand(True, partial=0.35)  # a hesitant first try, below the head
            self.go("try", t)
        elif self.stage == "try" and self._since(t) > 1.3:
            v.raise_hand(False)
            self.go("pause", t)
        elif self.stage == "pause" and self._since(t) > 1.0:
            v.raise_hand(True)
            self.go("raise", t)
        elif self.stage == "raise" and (v.engaged and self._since(t) > 1.2):
            v.raise_hand(False)
            self.go("joined", t)
        elif self.stage == "joined" and self._since(t) > 7.0:
            v.leave(1.0)
            self.go("gone", t)

    def _run_menu(self, t: float) -> None:
        if self.stage == "init":
            self.actors.append(self.sim.spawn(0.0, -2.5, engaged_slot=0))
            self.go("menu", t)
        v = self.actors[0]
        if self.sim.screen == "menu" and self._screen_for(t) > 1.5:
            # hover across the tiles without ever dwelling long enough to choose
            k = int((t - self.stage_t) / 0.9) % 4
            if k == 3:
                v.point(None)
            else:
                v.point(menu_tile_centre(MENU_TILES[k]))
        else:
            v.point(None)

    def _run_course(self, t: float) -> None:
        if self.stage == "init":
            self.actors.append(self.sim.spawn(-0.05, -2.5, engaged_slot=0))
            self.go("play", t)
        self._behave_session(t, "course")

    def _run_duel(self, t: float) -> None:
        if self.stage == "init":
            self.actors.append(self.sim.spawn(0.42, -2.6, engaged_slot=0, stature=1.74))
            self.actors.append(self.sim.spawn(-0.42, -2.6, engaged_slot=1, stature=1.58))
            self.go("play", t)
        self._behave_session(t, "duel")

    def _run_wall(self, t: float) -> None:
        if self.stage == "init":
            self.actors.append(self.sim.spawn(0.0, -2.5, engaged_slot=0))
            self.go("play", t)
        self._behave_session(t, "wall")

    def _run_studio(self, t: float) -> None:
        from .studio import simsupport  # one administrator demonstrating poses for the Pose Studio

        simsupport.run_studio(self, t)

    def _run_tour(self, t: float) -> None:
        choice = TOUR_MODES[self.loop % len(TOUR_MODES)]
        if self.stage == "init":
            self.go("empty", t)
        if self.stage == "empty" and self._since(t) > 2.5:
            self.actors = []
            two = choice == "duel"
            self._arrive(0.42 if two else -0.05, -2.55, 1.0 if two else -1.0, t)
            if two:
                self._arrive(-0.42, -2.6, -1.0, t + 1.2, stature=1.6)
                self.actors[-1].speed *= 0.8
            self.go("arrive", t)
        elif self.stage == "arrive":
            ready = [v for v in self.actors if v.target is None and not v.engaged]
            for v in ready:
                if self._since(t) > 1.0:
                    v.raise_hand(True)
            for v in self.actors:
                if v.engaged and v.arm_goal_dir is not None and v.runner is None:
                    v.raise_hand(False)
            if len(self._engaged()) == len(self.actors) and self.actors:
                for v in self.actors:
                    v.raise_hand(False)
                self.go("session", t)
        elif self.stage == "session":
            self._behave_session(t, choice)
            if self.sim.screen in ("goodbye", "attract") and self._since(t) > 5.0:
                for i, v in enumerate(self.actors):
                    v.leave(-1.0 if i == 0 else 1.0)
                self.go("leaving", t)
        elif self.stage == "leaving":
            if all(v.gone for v in self.actors) or self._since(t) > 8.0:
                for v in list(self.actors):
                    if not v.gone and v in self.sim.visitors:
                        self.sim._remove(v)
                self.loop += 1
                self.go("empty", t)


__all__ = [
    "SCENARIOS", "INITIAL_MODE", "TOUR_MODES", "MENU_TILES", "MENU_TILE_SPAN", "menu_tile_centre",
    "survey_star_centre", "POSE_SPECS", "SimExercise", "build_library", "builtin_library", "real_library",
    "from_compiled", "SimOptions", "SimulatedEngine", "Visitor", "Renderer", "HAVE_RUNNER",
]
