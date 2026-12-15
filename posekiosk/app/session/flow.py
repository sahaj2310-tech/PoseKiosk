"""The visitor flow of docs/UI_DESIGN.md section 6 as a plain state machine (no Qt).

    attract -> approach -> join -> menu -> notice (+ body check) -> course | duel | wall (| quiz) -> results
            -> survey -> goodbye -> attract,      plus idle time-outs, leaving the zone and the visitor's "그만하기".

:class:`VisitorFlow` is driven from outside by five inputs and acts only through its :class:`FlowHost`:

* :meth:`VisitorFlow.enter` / :meth:`VisitorFlow.exit` - the kiosk switched mode (the flow's own ``host.go`` calls
  come back through here, as do admin / offline switches);
* :meth:`VisitorFlow.tick` - about 20 times a second;
* :meth:`VisitorFlow.observe` - once per engine frame, with a :class:`Snapshot` of people, players and runners;
* :meth:`VisitorFlow.event` / :meth:`VisitorFlow.reply` - engine events and command replies;
* :meth:`VisitorFlow.choose` - a selection (hand-cursor dwell, touch, mouse, keyboard), plus the games' results.

All times are *flow seconds* (``host`` clocks may run faster than real time in tests). Everything the screens show
goes through ``host.set(**fields)`` (the fields of ``Kiosk.session``, docs/APP_CONTRACT.md 6.2); everything stored
goes through the recorder (:mod:`posekiosk.app.session.records`). The unit tests drive this class with a fake host.
"""
from __future__ import annotations

import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .library import REGION_ORDER, Library
from .results import (
    balance_of,
    course_results,
    duel_results,
    encourage_of,
    exercise_score,
    stars_of,
    summary_of,
    wall_results,
)

_log = logging.getLogger(__name__)

PLAY_MODES: tuple[str, ...] = ("course", "duel", "wall", "quiz")
#: Modes in which a visitor who leaves the zone pauses the session (and, after a while, ends it).
SESSION_MODES: tuple[str, ...] = ("menu", "notice", "course", "duel", "wall", "quiz")
#: Modes that belong to a visit (a data session is running).
VISIT_MODES: tuple[str, ...] = ("notice", "course", "duel", "wall", "quiz", "results", "survey")
#: Data-store session mode per kiosk play mode (posekiosk.data.schema.MODES).
DATA_MODE = {"course": "course", "duel": "duel", "wall": "game", "quiz": "quiz"}

# --------------------------------------------------------------------------------------------------- timings (flow s)
APPROACH_AFTER_S = 0.8
APPROACH_LOST_S = 2.5
JOIN_AFTER_S = 0.5
JOIN_LOST_S = 3.0
TO_MENU_AFTER_S = 0.9
FRIEND_WAIT_S = 10.0
NOTICE_MIN_S = 6.5
NOTICE_MAX_S = 14.0
NOTICE_SLOW = 0.25  #: progress speed while the body check reports a problem
#: The engine's ``body_evidence`` at which a visitor's proportions count as measured: the notice's ring does not close
#: before every player reaches it (or NOTICE_MAX_S passes). The tracker reaches 1.0 after about 40 clear frames.
BODY_READY = 0.6
#: Evidence that has not grown for this long (with no other hint) means the camera does not see the limbs clearly.
BODY_STALL_S = 3.0
BODY_GROWTH = 0.01
COURSE_INTRO_S = 5.0
COURSE_INTRO_TURN_S = 6.5  #: intro of an exercise seen best from the side (the facing instruction is read too)
COURSE_INTRO_GATE_S = 9.0  #: intro of an item behind a gate notice (time to read it and to choose "skip")
COURSE_READY_S = 2.0
COURSE_RESULT_S = 4.0
REST_MAX_S = 60.0  #: longest pause after a course item a ``rest_s`` in courses.json can ask for
LIVE_MIN_S = 30.0
LIVE_MAX_S = 150.0
QUIZ_EVERY = 3
QUIZ_MAX_S = 45.0
DUEL_INTRO_S = 3.0
DUEL_COUNT_S = 3.0
DUEL_LIVE_S = 6.0
DUEL_VERDICT_S = 2.8
DUEL_TIE = 0.02
WALL_GAMES_MAX_S = 300.0
WALL_INTRO_S = 2.5
WALL_FIRST_PERIOD_S = 5.0
WALL_MIN_PERIOD_S = 2.8
WALL_JUDGE_S = 1.2
WALL_PASS = 0.6
WALL_LIVES = 3
RESULTS_S = {"course": 12.0, "duel": 9.0, "wall": 10.0}
SURVEY_S = 9.0
SURVEY_THANKS_S = 1.8
GOODBYE_S = 3.5
PAUSE_AFTER_S = 4.0
LEAVE_END_S = 10.0
ENGAGE_RETRY_S = 1.5
MENU_IDLE_FLOOR_S = 20.0
#: After the flow releases its players (goodbye, a menu idle time-out, leaving the zone) the frames still show them
#: engaged until the engine has handled ``release_players``. Their engagement is not believed until the engine has
#: answered and a frame has followed the answer, or for at most this long. (Without this the kiosk went attract -> menu
#: about 60 ms after every goodbye: stability run 2026-11-15, defect 6.)
RELEASE_WAIT_S = 1.5
#: ... and a released person is not engaged again by standing still or by the flow's own re-engagement for this long
#: (the engine holds back their raised hand for the same time: posekiosk.engine.tracker ``rejoin_cooldown_s``). Nobody the
#: flow has released (goodbye, menu idle time-out, left the zone) is started hands-free again until they have left:
#: someone who stays on the footprints after a goodbye was otherwise started again about 6 s later.
REENGAGE_COOLDOWN_S = 3.0
#: ... "left": out of the zone or out of the frames' people for this long (a single missed frame - a presence dip, the
#: zone edge flickering - is not leaving), or the engine ended their track (``person_left``).
NO_STILL_FORGET_S = 1.5
#: Hands-free start (join): one person standing still on the footprints, facing the kiosk, no hand raised, for this
#: long is engaged through the usual ``engage`` path (for visitors who cannot raise a hand above the head).
STILL_START_S = 3.0
#: "Still": the floor position stays within this distance (m) of where the wait began (tracker jitter is ~5 cm).
STILL_MOVE_M = 0.15
#: "On the footprints": this close (m) to the middle of the play zone, where the floor map draws them.
FOOTPRINT_R_M = 0.45
#: "Facing the kiosk": the heading within this many degrees of the screen (when the engine reports it).
FACING_MAX_DEG = 35.0
#: Course live: no rep or hold progress for this long and the screen says it is fine to move on (``stuck``).
STUCK_S = 15.0
#: A walk-up course moves on by itself this long after the exercise's nominal length, while the visitor is stuck.
WALKUP_MOVE_ON_S = 15.0
#: Hold credit that counts as progress (s).
HOLD_PROGRESS_S = 0.2


# ------------------------------------------------------------------------------------------------------------- inputs
@dataclass(slots=True)
class Person:
    """Someone in view (a ``Kiosk.people`` entry)."""

    track_id: int
    slot: int = -1
    engaged: bool = False
    in_zone: bool = False
    x: float = 0.0
    z: float = -2.5
    join: float = 0.0
    #: Radians, 0 = facing the kiosk; None when the engine does not say.
    heading: float | None = None
    #: A hand is raised (the engine's hand cursor is active for this person).
    hand_up: bool = False


@dataclass(slots=True)
class Player:
    """An engaged participant in ``slot`` (0 = P1, 1 = P2)."""

    slot: int
    track_id: int = -1
    in_zone: bool = True
    stature: float = 0.0
    quality: float = 1.0
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  #: x, y, w, h image pixels
    cursor: bool = False
    z: float = -2.5
    proportions: Any = None
    #: How far the engine has measured the body proportions, 0..1 (``people[].body_evidence``); -1 = not reported.
    evidence: float = -1.0


@dataclass(slots=True)
class Runner:
    """The live exercise state of one player (a ``runners[]`` entry)."""

    slot: int
    exercise_id: str = ""
    kind: str = ""
    side: str = "none"
    leg: int = 0
    score: float = 0.0
    score_abs: float = 0.0
    can_see: bool = True
    coverage: float = 0.0
    done: bool = False
    in_pose: bool = False
    reps: int = 0
    #: Hold credit of the current leg (s).
    hold_s: float = 0.0


@dataclass(slots=True)
class Snapshot:
    """What one engine frame says about the room."""

    t: float = 0.0
    people: list[Person] = field(default_factory=list)
    players: dict[int, Player] = field(default_factory=dict)
    runners: dict[int, Runner] = field(default_factory=dict)
    image: tuple[int, int] = (0, 0)
    zone: dict[str, float] = field(default_factory=lambda: {"xMin": -1.0, "xMax": 1.0, "zMin": -3.5, "zMax": -1.5})


@dataclass(slots=True)
class FlowConfig:
    idle_timeout_s: float = 45.0
    survey_enabled: bool = True
    duel_rounds: int = 3
    quiz_every: int = QUIZ_EVERY
    adapt_range: bool = True
    difficulty_scale: float = 1.0
    course_ids: tuple[str, ...] = ()  #: content.default_course_ids
    seed: int = 0


class FlowHost(Protocol):
    """What the flow needs from its surroundings (``posekiosk.app.session.service.Session`` in the app)."""

    def send(self, cmd: str, args: dict[str, Any]) -> int: ...

    def go(self, mode: str) -> None: ...

    def set(self, **fields: Any) -> None: ...

    def play(self, tone: str) -> None: ...

    def say(self, key: str, args: dict[str, Any] | None = None) -> None: ...

    def language(self) -> str: ...

    def toggle_language(self) -> None: ...

    def nickname(self, slot: int) -> str: ...

    def nick_parts(self, slot: int) -> list[int]: ...

    def best(self, action: str) -> None: ...

    def games(self) -> Any: ...


class NullRecorder:
    """A recorder that stores nothing (tests, or no data store)."""

    visit_id = ""

    def start_visit(self, mode: str, language: str, players: Sequence[Player]) -> str:
        return ""

    def add_player(self, player: Player) -> None:
        pass

    def attempt(self, slot: int, exercise_id: str, summary: Mapping[str, Any] | None, outcome: str,
                extra: Mapping[str, Any] | None = None) -> None:
        pass

    def event(self, kind: str, slot: int | None = None, data: Any = None) -> None:
        pass

    def survey(self, rating: int, slot: int | None = None) -> None:
        pass

    def end_visit(self, reason: str, language: str) -> None:
        pass

    def wall_board(self) -> list[dict[str, Any]]:
        return []

    def add_wall_score(self, score: int, nick: Sequence[int], **stats: Any) -> int:
        return 0


# ------------------------------------------------------------------------------------------------------- run state
@dataclass
class CourseRun:
    course_id: str
    items: list[str]
    index: int = 0
    scores: list[dict[str, Any]] = field(default_factory=list)
    quiz: list[dict[str, Any]] = field(default_factory=list)
    resume: bool = False  #: coming back from a quiz round: continue with ``index``
    course: Any = None  #: the library Course (per-item overrides and gates), None for a derived list

    def item(self, index: int) -> dict[str, Any]:
        if self.course is not None:
            item = self.course.item(index)
            if item:
                return item
        return {"exercise": self.items[index]} if 0 <= index < len(self.items) else {}


@dataclass
class ExerciseRun:
    """One exercise of the course for every player."""

    exercise_id: str
    index: int
    started: float = 0.0
    live_since: float | None = None
    summaries: dict[int, dict[str, Any]] = field(default_factory=dict)
    complete: set[int] = field(default_factory=set)
    live: dict[int, list[float]] = field(default_factory=dict)
    coverage: dict[int, list[float]] = field(default_factory=dict)
    cannot_see: dict[int, int] = field(default_factory=dict)
    recorded: set[int] = field(default_factory=set)
    outcome: str = "completed"
    stop_id: int = -1
    slots: tuple[int, ...] = ()
    #: Live progress (a rep, a new leg, hold credit): flow time of the last one, and what each runner had then.
    progress_t: float = 0.0
    seen: dict[int, tuple[int, int, float]] = field(default_factory=dict)
    stuck: bool = False
    #: ``start_exercise`` message ids of this exercise (their replies carry the engine's leg plan, 7.F).
    start_ids: set[int] = field(default_factory=set)


@dataclass
class DuelRun:
    pool: list[str]
    rounds: int
    round: int = 1
    wins: list[int] = field(default_factory=lambda: [0, 0])
    tie_replayed: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[int, list[float]] = field(default_factory=lambda: {0: [], 1: []})
    started_runners: bool = False

    def exercise(self) -> str:
        return self.pool[(self.round - 1) % len(self.pool)] if self.pool else ""


# ------------------------------------------------------------------------------------------------------------- flow
class VisitorFlow:
    """The visitor flow. See the module docstring."""

    def __init__(self, host: FlowHost, library: Library | None = None, config: FlowConfig | None = None,
                 recorder: Any = None, initial_mode: str = "attract") -> None:
        self.host = host
        self.lib = library or Library()
        self.cfg = config or FlowConfig()
        self.rec = recorder if recorder is not None else NullRecorder()
        self.rng = random.Random(self.cfg.seed)
        self.mode = ""
        self.now = 0.0
        self.snap = Snapshot()
        self.hello: dict[str, Any] = {}
        # stage clock
        self.stage = ""
        self.stage_since = 0.0
        self.stage_duration = 0.0
        self._stage_paused = 0.0
        self._paused_at: float | None = None
        # bookkeeping
        self.last_activity = 0.0
        self.last_people_t = -1e9
        self._zone_since: float | None = None
        self._approach_since: float | None = None
        self._joined_at: float | None = None
        self._gone_since: float | None = None
        self._engage_at = -1e9
        self._friend_until = 0.0
        self._pending_mode = ""
        self._course_id = ""
        self._notice_progress = 0.0
        self._body_hint = ""
        #: Body evidence per player slot during the notice: (highest value seen, flow time it last grew).
        self._evidence: dict[int, tuple[float, float]] = {}
        self._side: dict[int, str] = {}
        self._kind: dict[int, str] = {}
        # runs
        self.visit_active = False
        self.visit_mode = ""
        self._end_reason = ""
        self._visit_slots: set[int] = set()
        self.course: CourseRun | None = None
        self.ex: ExerciseRun | None = None
        self.duel: DuelRun | None = None
        self._wall_games = False
        self._wall_judge: list[float] = []
        self._quiz_spec: dict[str, Any] | None = None
        self._results: dict[str, Any] = {}
        self._initial = initial_mode
        #: Hands-free start: {track, since, x, z} of the person waiting on the footprints, or None.
        self._still: dict[str, Any] | None = None
        # release_players (RELEASE_WAIT_S, REENGAGE_COOLDOWN_S): the message id of the last one sent, when, whether
        # the engine has answered it, the released track ids whose engagement is not believed yet, the cool-down of
        # each released track (flow time until which it is not engaged automatically), and every released track with
        # the last time it was seen in the zone (no hands-free start until it has left: NO_STILL_FORGET_S).
        self._release_id = -1
        self._release_t = -1e9
        self._release_acked = False
        self._releasing: set[int] = set()
        self._cooling: dict[int, float] = {}
        self._no_still: dict[int, float] = {}

    # ================================================================================================ inputs
    def start(self, now: float) -> None:
        """Enter the initial mode (call once the host is ready)."""
        self.now = now
        self.mode = self._initial
        self.enter(self._initial, now)

    def set_library(self, library: Library) -> None:
        self.lib = library
        if self.mode in PLAY_MODES and self.stage == "waiting":
            self._try_start(self.now)

    def set_hello(self, fields: Mapping[str, Any]) -> None:
        self.hello = dict(fields)

    def enter(self, mode: str, now: float) -> None:
        """The kiosk switched to ``mode`` (entry actions)."""
        self.now = now
        previous, self.mode = self.mode, mode
        self.last_activity = now
        self._zone_since = None
        self._approach_since = None
        self._gone_since = None
        if self._paused_at is not None:
            self._paused_at = None
        self.host.set(paused=False, canQuit=mode in ("menu", "notice", "results", "survey", "join"))
        if mode == "attract":
            self._enter_attract(previous)
        elif mode in ("approach", "join"):
            self._still = None
            self.host.set(stillProgress=0.0, stillTrack=-1)
            self._stage(mode)
        elif mode == "menu":
            self._enter_menu(previous)
        elif mode == "notice":
            self._enter_notice()
        elif mode == "course":
            self._enter_course()
        elif mode == "duel":
            self._enter_duel()
        elif mode == "wall":
            self._enter_wall()
        elif mode == "quiz":
            self._stage("quiz", QUIZ_MAX_S)
        elif mode == "results":
            self._stop_all()
            kind = str(self._results.get("kind", "course"))
            self.host.set(results=dict(self._results), canQuit=True)
            self._stage("show", RESULTS_S.get(kind, 10.0))
        elif mode == "survey":
            self.host.set(surveyRating=0)
            self._stage("ask", SURVEY_S)
        elif mode == "goodbye":
            self._stop_all()
            self._end_visit(self._end_reason or "completed")
            self._stage("bye", GOODBYE_S)
            self.host.say("goodbye.title")
        elif mode in ("admin", "studio", "offline"):
            self._stop_all()
            self._end_visit("admin" if mode in ("admin", "studio") else "error")
            self._stage("" if mode != "offline" else "wait")

    def exit(self, mode: str, now: float) -> None:
        """The kiosk leaves ``mode``."""
        self.now = now
        if mode == "quiz" and self._quiz_spec is not None and self.mode != "course":
            self._stop_games("left")
        elif mode == "wall" and self._wall_games:
            # The games package still runs the wall (no wallFinished yet): the visitor quit, the admin area opened or
            # the engine went away. Stop it now rather than when the kiosk is back in attract, so its timers, tones and
            # engine commands end with the screen.
            self._stop_games("left")

    def tick(self, now: float) -> None:
        self.now = now
        t = self.stage_t()
        dur = self.stage_duration
        fields: dict[str, Any] = {"stageTime": round(t, 2)}
        if self.mode != "notice":
            fields["stageProgress"] = min(1.0, t / dur) if dur > 0 else 0.0
        self.host.set(**fields)
        handler = getattr(self, f"_tick_{self.mode}", None)
        if handler is not None:
            handler(now, t)
            if self.mode not in SESSION_MODES:
                return
        if self.mode in SESSION_MODES:
            self._check_leaving(now)
        if self.mode == "menu":
            self._check_menu_idle(now)

    def observe(self, snap: Snapshot) -> None:
        """One engine frame: people, players and runners."""
        self.snap = snap
        self.now = max(self.now, snap.t)
        if self._releasing and (self._release_acked or snap.t - self._release_t > RELEASE_WAIT_S):
            self._releasing = set()  # a frame after the engine's answer: what it says about players is current
        if self._cooling:
            self._cooling = {tid: until for tid, until in self._cooling.items() if until > snap.t}
        if self._no_still:
            for p in snap.people:
                if p.in_zone and p.track_id in self._no_still:
                    self._no_still[p.track_id] = snap.t
            self._no_still = {tid: seen for tid, seen in self._no_still.items()
                              if snap.t - seen <= NO_STILL_FORGET_S}
        if snap.people:
            self.last_people_t = snap.t
        if any(p.cursor for p in self._players().values()):
            self.last_activity = snap.t
        for slot, r in snap.runners.items():
            prev = self._side.get(slot)
            if r.side in ("left", "right") and prev in ("left", "right") and r.side != prev:
                self._side_change(slot, r.side)
            self._side[slot] = r.side
            self._kind[slot] = r.kind
        if self.mode == "course" and self.stage == "live" and self.ex is not None:
            for slot, r in snap.runners.items():
                if r.exercise_id and r.exercise_id != self.ex.exercise_id:
                    continue
                self.ex.live.setdefault(slot, []).append(r.score)
                self.ex.coverage.setdefault(slot, []).append(r.coverage)
                self._track_progress(slot, r, snap.t)
        elif self.mode == "join" or (self.mode == "menu" and self._friend_until > snap.t):
            self._track_still(snap, friend=self.mode == "menu")
        elif self.mode == "duel" and self.stage == "live" and self.duel is not None:
            for slot in (0, 1):
                r = snap.runners.get(slot)
                if r is not None:
                    self.duel.scores[slot].append(r.score_abs if r.can_see else 0.0)
                elif slot in snap.players:
                    self.duel.scores[slot].append(0.0)
        elif self.mode == "notice":
            self._body_check(snap)

    def event(self, kind: str, slot: int, data: Mapping[str, Any] | None, now: float) -> None:
        """One engine event."""
        self.now = now
        data = data or {}
        if kind in ("player_joined", "join_gesture", "person_entered"):
            self.last_activity = now
        if kind == "player_joined":
            self.host.play("join")
            if self.mode in ("attract", "approach", "join"):
                self._joined_at = now
            if self.visit_active and slot not in self._visit_slots and slot in self.snap.players:
                self._visit_slots.add(slot)
                self.rec.add_player(self.snap.players[slot])
        elif kind == "leg_complete":
            if str(data.get("kind", self._kind.get(slot, ""))) == "hold":
                self.host.play("hold")
            self._progressed(now)
        elif kind == "rep_complete":
            self._progressed(now)
        elif kind == "side_change":
            nxt = data.get("next_side") or data.get("to")
            if nxt in ("left", "right"):
                self._side_change(slot, str(nxt))
        elif kind == "exercise_complete":
            self._exercise_complete(slot, data)
        elif kind in ("cannot_see", "lost"):
            lost = kind == "lost" or data.get("reason") == "lost"
            self.host.set(visibility="cue.visibility.lost" if lost else "visibility.step_back")
            if self.ex is not None and self.stage == "live":
                self.ex.cannot_see[slot] = self.ex.cannot_see.get(slot, 0) + 1
        elif kind == "can_see":
            self.host.set(visibility="")
        elif kind == "person_left":  # the track has ended: its id will not come back
            self._no_still.pop(int(data.get("track_id", -1) if isinstance(data, Mapping) else -1), None)
        if kind in ("player_joined", "player_left", "exercise_complete", "cannot_see", "lost", "camera_lost",
                    "camera_restored", "engine_degraded", "rep_complete"):
            payload = {k: v for k, v in data.items() if k != "summary" and not isinstance(v, (dict, list))} \
                if isinstance(data, Mapping) else None
            if kind == "exercise_complete":
                payload = {"exercise_id": data.get("exercise_id") or (summary_of(data) or {}).get("exercise_id")}
            self.rec.event(kind, slot if slot >= 0 else None, payload)

    def reply(self, msg_id: int, ok: bool, data: Any) -> None:
        """A command reply (``stop_exercise`` carries the summaries of an exercise closed early; ``start_exercise``
        the engine's leg plan, APP_CONTRACT 7.F; ``release_players`` that the engine has let the players go)."""
        if msg_id == self._release_id and msg_id >= 0:
            self._release_acked = True
            return
        ex = self.ex
        if ex is not None and msg_id in ex.start_ids:
            ex.start_ids.discard(msg_id)
            if ok and isinstance(data, Mapping):
                self._leg_plan(data)
            return
        if ex is None or msg_id != ex.stop_id or msg_id < 0:
            return
        summaries = (data or {}).get("summary") if isinstance(data, Mapping) else None
        if isinstance(summaries, Mapping) and summaries and "score" in summaries and len(ex.slots) == 1:
            summaries = {str(ex.slots[0]): summaries}
        if isinstance(summaries, Mapping):
            for key, value in summaries.items():
                try:
                    slot = int(key)
                except (TypeError, ValueError):
                    continue
                if isinstance(value, Mapping) and slot not in ex.summaries:
                    ex.summaries[slot] = dict(value)
        if self.mode == "course" and self.stage == "result":
            self._show_score()
            self._record_exercise(final=False)

    def choose(self, name: str, slot: int = -1) -> None:
        """A selection: tiles, stars, language, quit, skip, ``course:<id>``, ``back``, ``engage``."""
        self.last_activity = self.now
        mode = self.mode
        if name == "language":
            self.host.toggle_language()
            self.rec.event("language", None, {"to": self.host.language()})
            return
        if name == "quit":
            self.rec.event("quit", slot if slot >= 0 else None, {"mode": mode, "stage": self.stage})
            if mode in ("attract", "approach", "join"):
                self.host.go("attract")
            elif mode in ("results", "survey"):
                self.host.go("goodbye")
            else:
                self._end_reason = "abandoned" if self.visit_active else "completed"
                self.host.go("goodbye")
            return
        if name == "engage":
            self.engage(-1)
            return
        if mode == "menu":
            self._choose_menu(name)
        elif mode == "course" and name in ("skip", "next"):
            self._skip_exercise()
        elif mode == "survey":
            if name.startswith("star"):
                rating = int(name[4:] or 0) if name[4:].isdigit() else 0
                if 1 <= rating <= 5 and self.stage == "ask":
                    self.host.set(surveyRating=rating)
                    self.rec.survey(rating, slot if slot >= 0 else None)
                    self._stage("thanks", SURVEY_THANKS_S)
            elif name == "skip":
                self.rec.event("survey_skipped")
                self.host.go("goodbye")
        elif mode == "results" and name in ("next", "skip"):
            self._after_results()

    def engage(self, track_id: int, auto: bool = False) -> bool:
        """Make a person a player without the gesture (touch / mouse): ``-1`` = the best candidate in the zone.
        ``auto``: the flow's own choice (re-engagement, hands-free start): never someone just released
        (REENGAGE_COOLDOWN_S)."""
        if self.now - self._engage_at < 0.5:
            return False
        candidates = [p for p in self.snap.people if not p.engaged or p.track_id in self._releasing]
        if auto:
            candidates = [p for p in candidates if not self.cooling(p.track_id)]
        if track_id >= 0:
            candidates = [p for p in candidates if p.track_id == track_id]
        if not candidates:
            return False
        z = self.snap.zone
        zc = 0.5 * (z["zMin"] + z["zMax"])
        best = min(candidates, key=lambda p: (not p.in_zone, abs(p.x) + abs(p.z - zc)))
        self._engage_at = self.now
        self.host.send("engage", {"track_id": int(best.track_id)})
        self.last_activity = self.now
        return True

    def quiz_finished(self, result: Mapping[str, Any] | None) -> None:
        """The games package's ``quizFinished``."""
        if self._quiz_spec is None:
            return
        res = dict(result or {})
        self._quiz_spec = None
        if self.course is not None:
            self.course.quiz.append({"correct": bool(res.get("correct")), "answered": bool(res.get("answered", True)),
                                     "question": str(res.get("question", ""))})
        self.rec.event("quiz_answer", None, {k: res.get(k) for k in ("question", "answer", "correct", "answered",
                                                                      "seconds") if k in res})
        if self.mode == "quiz":
            self.host.go("course")

    def wall_finished(self, result: Mapping[str, Any] | None) -> None:
        """The games package's ``wallFinished``."""
        if not self._wall_games or self.mode != "wall":
            return
        self._wall_games = False
        self._finish_wall(dict(result or {}))

    # ================================================================================================ stage clock
    def _stage(self, name: str, duration: float = 0.0) -> None:
        self.stage = name
        self.stage_since = self.now
        self.stage_duration = float(duration)
        self._stage_paused = 0.0
        self._paused_at = self.now if self._paused_at is not None else None
        self.host.set(stage=name, stageTime=0.0, stageDuration=float(duration), stageProgress=0.0,
                      canQuit=self._can_quit(name))

    def stage_t(self) -> float:
        frozen = (self.now - self._paused_at) if self._paused_at is not None else 0.0
        return max(0.0, self.now - self.stage_since - self._stage_paused - frozen)

    def _can_quit(self, stage: str) -> bool:
        """Whether the hand cursor may reach "그만하기" now (always for touch / mouse): never mid-exercise."""
        if self.mode in ("menu", "notice", "results", "survey", "join"):
            return True
        if self.mode == "course":
            return stage in ("intro", "result", "waiting")
        if self.mode == "duel":
            return stage in ("intro", "verdict")
        if self.mode == "wall":
            return stage in ("intro", "gameover")
        return False

    def _pause(self, on: bool) -> None:
        if on and self._paused_at is None:
            self._paused_at = self.now
            self.host.set(paused=True)
            self.rec.event("paused", None, {"mode": self.mode, "stage": self.stage})
        elif not on and self._paused_at is not None:
            self._stage_paused += self.now - self._paused_at
            self._paused_at = None
            self.host.set(paused=False, leaving=0)

    # ================================================================================================ helpers
    def _players(self) -> dict[int, Player]:
        """The players of the last frame, less those the flow has released and the engine has not let go of yet."""
        if not self._releasing:
            return self.snap.players
        return {s: p for s, p in self.snap.players.items() if p.track_id not in self._releasing}

    def _zone_people(self) -> list[Person]:
        """People in the zone who may start a visit: not someone released a moment ago (REENGAGE_COOLDOWN_S)."""
        return [p for p in self.snap.people if p.in_zone and not self.cooling(p.track_id)]

    def cooling(self, track_id: int) -> bool:
        """``track_id`` was released less than REENGAGE_COOLDOWN_S ago (or its release is not through yet)."""
        return track_id in self._releasing or self._cooling.get(track_id, -1e9) > self.now

    def _release_players(self) -> None:
        """Send ``release_players`` (once per moment) and start the cool-down of the released people; none of them is
        started hands-free again until they have left (NO_STILL_FORGET_S)."""
        ids = {p.track_id for p in self.snap.players.values() if p.track_id >= 0}
        for tid in ids:
            self._no_still[tid] = self.now
        if self.now - self._release_t < 1e-6 and self._release_id >= 0:
            self._releasing |= ids  # (sent a moment ago: the menu time-out goes on to attract, which releases too)
        else:
            self._release_id = self._send("release_players", {})
            self._release_t = self.now
            self._release_acked = False
            self._releasing = set(ids)
        until = self.now + REENGAGE_COOLDOWN_S
        for tid in ids:
            self._cooling[tid] = max(self._cooling.get(tid, -1e9), until)

    def _send(self, cmd: str, args: dict[str, Any] | None = None) -> int:
        return int(self.host.send(cmd, args or {}))

    def _stop_all(self) -> None:
        self._send("stop_exercise", {"slot": None})

    def _games(self) -> Any:
        try:
            return self.host.games()
        except Exception:  # noqa: BLE001 - the games package is optional
            return None

    def _stop_games(self, reason: str) -> None:
        games = self._games()
        stop = getattr(games, "stop", None)
        if callable(stop):
            try:
                stop(reason)
            except Exception:  # noqa: BLE001
                _log.exception("Games.stop failed")
        self._quiz_spec = None
        self._wall_games = False

    def _info(self, ex_id: str) -> dict[str, Any]:
        return self.lib.info(ex_id)

    def _side_change(self, slot: int, side: str) -> None:
        key = f"course.side_{side}"
        if self.mode == "course" and self.stage == "live" and slot == min(self._players() or {0: None}):
            self.host.set(sideNotice=key)
            self.host.say(key)
            self._progressed(self.now)  # a new side is progress (and a fresh start for the stuck clock)

    # ------------------------------------------------------------------ live progress (stuck visitors)
    def _track_progress(self, slot: int, r: Runner, t: float) -> None:
        """A rep counted, a new leg, or hold credit growing is progress; ``STUCK_S`` without any publishes
        ``stuck`` (the screen says it is fine to move on) and a walk-up course moves on by itself (``_tick_course``)."""
        ex = self.ex
        if ex is None:
            return
        cur = (int(r.reps), int(r.leg), float(r.hold_s))
        prev = ex.seen.get(slot)
        ex.seen[slot] = cur
        if prev is None:
            return
        if cur[0] > prev[0] or cur[1] != prev[1] or cur[2] >= prev[2] + HOLD_PROGRESS_S:
            self._progressed(t)
        elif cur[2] > prev[2]:
            ex.seen[slot] = (cur[0], cur[1], prev[2])  # small credits add up before they count

    def _progressed(self, t: float) -> None:
        ex = self.ex
        if ex is None or self.mode != "course" or self.stage != "live":
            return
        ex.progress_t = max(ex.progress_t, t)
        if ex.stuck:
            ex.stuck = False
            self.host.set(stuck=False, movingOn=False)

    def _walkup(self) -> bool:
        """The running course is a walk-up course (not a staffed class course)."""
        course = self.course.course if self.course is not None else None
        return course is None or str(getattr(course, "audience", "walkup")) != "class"

    def _leg_plan(self, data: Mapping[str, Any]) -> None:
        """The engine's leg plan of the exercise (``start_exercise`` reply, 7.F): rows with each leg's planned facing;
        an older engine sends ``legs`` as a count, which leaves the library's plan in place."""
        rows = data.get("legs")
        if not isinstance(rows, list) or not rows or not all(isinstance(r, Mapping) for r in rows):
            return
        plan = [dict(r) for r in rows]
        facings = [_num(r.get("facing_deg"), math.nan) for r in plan]
        facings = [f for f in facings if math.isfinite(f)]
        turns = bool(facings) and max(facings) - min(facings) > 20.0
        self.host.set(legPlan=plan, turnsHalfway=turns)

    # ================================================================================================ visit
    def _start_visit(self, mode: str) -> None:
        if self.visit_active:
            return
        players = [self._players()[s] for s in sorted(self._players())]
        self.visit_active = True
        self.visit_mode = mode
        self._end_reason = ""
        self._visit_slots = {p.slot for p in players}
        vid = self.rec.start_visit(DATA_MODE.get(mode, mode), self.host.language(), players)
        self.host.set(visitMode=mode)
        _log.info("visit %s started: %s, %d player(s)", vid or "-", mode, len(players))

    def _end_visit(self, reason: str) -> None:
        if not self.visit_active:
            return
        self.visit_active = False
        self.rec.end_visit(reason or "completed", self.host.language())
        _log.info("visit ended: %s", reason)
        self._end_reason = ""

    def _check_leaving(self, now: float) -> None:
        players = self._players()
        if self.mode == "duel":
            present = sum(1 for p in players.values() if p.in_zone) >= 2
        else:
            present = any(p.in_zone for p in players.values())
        if present:
            self._gone_since = None
            if self._paused_at is not None:
                self._pause(False)
                self._resume_after_pause()
            return
        if self._gone_since is None:
            self._gone_since = now
        gone = now - self._gone_since
        if gone > PAUSE_AFTER_S and self._paused_at is None:
            self._pause(True)
        if self._paused_at is not None:
            self.host.set(leaving=max(0, int(math.ceil(LEAVE_END_S - gone))))
            self._re_engage(now)
        if gone > LEAVE_END_S:
            _log.info("players left the zone for %.0f s; ending (%s)", gone, self.mode)
            self.rec.event("left_zone", None, {"mode": self.mode, "stage": self.stage})
            self._pause(False)
            if self.mode == "duel" and self.duel is not None:
                self._finish_duel()
            elif self.mode in PLAY_MODES or self.mode == "notice":
                self._end_reason = "abandoned"
                self.host.go("goodbye")
            else:
                self._release_players()
                self.host.go("attract")

    def _re_engage(self, now: float) -> None:
        """Players released by the engine while away: whoever stands in the zone again takes their place (not someone
        the flow itself has just released)."""
        if len(self._players()) >= max(1, len(self._visit_slots)) or now - self._engage_at < ENGAGE_RETRY_S:
            return
        if any(p.in_zone and not p.engaged and not self.cooling(p.track_id) for p in self.snap.people):
            self.engage(-1, auto=True)

    def _resume_after_pause(self) -> None:
        """Back in the zone: an exercise whose runner the engine dropped starts again from "ready"."""
        if self.mode == "course" and self.stage in ("ready", "live") and self.ex is not None:
            runners = self.snap.runners
            missing = [s for s in self._players() if s not in runners]
            if missing:
                self._start_runners(self.ex.exercise_id, course=True)
                self._stage("ready", COURSE_READY_S)
        elif self.mode == "duel" and self.stage in ("count", "live") and self.duel is not None:
            self.duel.started_runners = False
            self._stage("intro", DUEL_INTRO_S)

    def _check_menu_idle(self, now: float) -> None:
        idle = max(MENU_IDLE_FLOOR_S, float(self.cfg.idle_timeout_s))
        if self._friend_until > now:
            return
        if now - self.last_activity > idle:
            _log.info("menu idle for %.0f s; back to attract", now - self.last_activity)
            self.rec.event("idle_timeout", None, {"mode": "menu"})
            self._release_players()
            self.host.go("attract")

    # ================================================================================================ attract .. menu
    def _enter_attract(self, previous: str) -> None:
        if self.visit_active:
            self._end_visit(self._end_reason or "completed")
        self._stop_all()
        if previous and previous not in ("attract", "offline", ""):
            self._release_players()
        self._stop_games("attract")
        self.course = None
        self.ex = None
        self.duel = None
        self._pending_mode = ""
        self._course_id = ""
        self._friend_until = 0.0
        self._results = {}
        self._joined_at = None
        self._send("set_players", {"count": 2})
        self.host.set(**RESET_FIELDS)
        self._stage("idle")

    def _tick_attract(self, now: float, t: float) -> None:
        if self._players():
            self.host.go("menu")
            return
        if self._zone_people():
            self.host.go("join")
            return
        z = self.snap.zone
        # (someone just released - goodbye, idle time-out - who stays in front of the kiosk does not move it on)
        near = [p for p in self.snap.people if p.z >= z["zMin"] - 1.0 and not self.cooling(p.track_id)]
        if near:
            self._approach_since = self._approach_since if self._approach_since is not None else now
            if now - self._approach_since >= APPROACH_AFTER_S:
                self.host.go("approach")
        else:
            self._approach_since = None

    def _approach_hint(self) -> str:
        people = self.snap.people
        if not people:
            return ""
        z = self.snap.zone
        zc = 0.5 * (z["zMin"] + z["zMax"])
        p = min(people, key=lambda q: abs(q.x) + abs(q.z - zc))
        if p.z > z["zMax"]:
            return "approach.step_back"
        if p.z < z["zMin"]:
            return "approach.step_forward"
        if p.x > z["xMax"]:
            return "approach.move_right"  # +X is the visitor's own left: they should move to their right
        if p.x < z["xMin"]:
            return "approach.move_left"
        return "approach.good"

    def _tick_approach(self, now: float, t: float) -> None:
        self.host.set(approachHint=self._approach_hint())
        if self._players():
            self.host.go("menu")
            return
        if self._zone_people():
            self._zone_since = self._zone_since if self._zone_since is not None else now
            if now - self._zone_since >= JOIN_AFTER_S:
                self.host.go("join")
                return
        else:
            self._zone_since = None
        if now - self.last_people_t > APPROACH_LOST_S:
            self.host.go("attract")

    def _track_still(self, snap: Snapshot, friend: bool = False) -> None:
        """Hands-free start (UI_DESIGN 5): one person alone in the zone, on the footprints, facing the kiosk, with no
        hand raised, who stands still for ``STILL_START_S`` is engaged as if they had raised a hand. Anyone else -
        two people, someone moving, a passer-by, a raised hand (the gesture is on its way) - resets the wait.
        ``friend``: the menu waits for a duel partner - the one person in the zone who is not playing yet, standing
        still beside the player (the footprints are taken)."""
        cand = None
        if friend or not self._players():
            in_zone = [p for p in snap.people if p.in_zone and not p.engaged and not self.cooling(p.track_id)
                       and p.track_id not in self._no_still]
            others = [p for p in snap.people if p.in_zone and p.engaged and p.track_id not in self._releasing]
            if len(in_zone) == 1 and (friend or not others):
                p = in_zone[0]
                z = snap.zone
                xc, zc = 0.5 * (z["xMin"] + z["xMax"]), 0.5 * (z["zMin"] + z["zMax"])
                on_feet = friend or math.hypot(p.x - xc, p.z - zc) <= FOOTPRINT_R_M
                facing = p.heading is None or abs(_wrap(p.heading)) <= math.radians(FACING_MAX_DEG)
                calm = not p.hand_up and p.join <= 0.02
                cand = p if on_feet and facing and calm else None
        st = self._still
        if cand is None:
            self._still = None
            self.host.set(stillProgress=0.0, stillTrack=-1)
            return
        if (st is None or st["track"] != cand.track_id
                or math.hypot(cand.x - st["x"], cand.z - st["z"]) > STILL_MOVE_M):
            self._still = {"track": cand.track_id, "since": snap.t, "x": cand.x, "z": cand.z}
            self.host.set(stillProgress=0.0, stillTrack=cand.track_id)
            return
        progress = min(1.0, (snap.t - st["since"]) / STILL_START_S)
        self.host.set(stillProgress=round(progress, 2), stillTrack=cand.track_id)
        if progress >= 1.0 and snap.t - self._engage_at >= ENGAGE_RETRY_S:
            if self.engage(cand.track_id, auto=True):
                self.rec.event("still_start", None, {"track_id": int(cand.track_id)})

    def _tick_join(self, now: float, t: float) -> None:
        if self._players():
            if self._still is not None:
                self._still = None
                self.host.set(stillProgress=0.0, stillTrack=-1)
            self._joined_at = self._joined_at if self._joined_at is not None else now
            if now - self._joined_at >= TO_MENU_AFTER_S:
                self._joined_at = None
                self.host.go("menu")
            return
        if not self._zone_people():
            self._zone_since = self._zone_since if self._zone_since is not None else now
            if now - self._zone_since > JOIN_LOST_S:
                self.host.go("approach" if self.snap.people else "attract")
        else:
            self._zone_since = None

    def _enter_menu(self, previous: str) -> None:
        self._pending_mode = ""
        self._friend_until = 0.0
        self._send("set_players", {"count": 2})
        choices = [c.to_dict(self.lib) for c in self.lib.offered(self.cfg.course_ids)]
        self.host.set(pendingMode="", waitFriend=0, courseChoices=choices)
        self._stage("menu")
        if previous in ("join", "attract", "approach"):
            names = [self.host.nickname(s) for s in sorted(self._players())]
            if names:
                self.host.say("join.welcome", {"name": names[0]})

    def _choose_menu(self, name: str) -> None:
        if name == "back":
            if self.stage == "courses":
                self._stage("menu")
            return
        if name.startswith("course:"):
            cid = name.split(":", 1)[1]
            if self.lib.course(cid) is not None:
                self._course_id = cid
                self._pending_mode = "course"
                self.host.set(pendingMode="course", waitFriend=0)
                self.host.go("notice")
            return
        if name not in ("course", "duel", "wall"):
            return
        if name == "course":
            offered = self.lib.offered(self.cfg.course_ids)
            if len(offered) > 1 and self.stage != "courses":
                self._stage("courses")
                return
            self._course_id = offered[0].id if offered else ""
        if name == "duel" and len(self._players()) < 2:
            self._friend_until = self.now + FRIEND_WAIT_S
            self._pending_mode = "duel"
            self._send("set_players", {"count": 2})
            self.host.set(pendingMode="duel", waitFriend=int(FRIEND_WAIT_S))
            self.host.say("menu.duel.need_friend")
            self.rec.event("invite_friend")
            return
        self._pending_mode = name
        self.host.set(pendingMode=name, waitFriend=0)
        self.host.go("notice")

    def _tick_menu(self, now: float, t: float) -> None:
        if self._pending_mode == "duel" and self._friend_until > 0:
            left = self._friend_until - now
            if len(self._players()) >= 2:
                self._friend_until = 0.0
                self._still = None
                self.host.set(waitFriend=0, stillProgress=0.0, stillTrack=-1)
                self.host.go("notice")
            elif left <= 0:
                self._friend_until = 0.0
                self._pending_mode = ""
                self._still = None
                self.last_activity = now
                self.host.set(waitFriend=0, pendingMode="", stillProgress=0.0, stillTrack=-1)
            else:
                self.host.set(waitFriend=int(math.ceil(left)))

    # ================================================================================================ notice
    def _enter_notice(self) -> None:
        mode = self._pending_mode or "course"
        self._pending_mode = mode
        self._notice_progress = 0.0
        self._body_hint = ""
        self._evidence = {}
        self.host.set(pendingMode=mode, bodyHint="", stageProgress=0.0)
        self._start_visit(mode)
        self._stage("measure", NOTICE_MIN_S)

    def _body_check(self, snap: Snapshot) -> None:
        """A concrete hint when the visitor is too close, too far or not fully visible (UI_DESIGN 6.5).

        The image heuristics (quality, a body box touching the image edge, a floor position outside the zone) come
        first; then the engine's own measurement of the body (``people[].body_evidence``): evidence that has not
        grown for ``BODY_STALL_S`` while still short of ``BODY_READY`` means the camera does not see the limbs well
        enough to measure them, which the visitor fixes by standing fully in view."""
        hint = ""
        w, h = snap.image
        z = snap.zone
        for slot in sorted(snap.players):
            p = snap.players[slot]
            bx, by, bw, bh = p.bbox
            if p.quality < 0.3:
                hint = "notice.not_visible"
            elif h > 0 and bh > 0 and (by < 0.012 * h or by + bh > 0.988 * h):
                hint = "notice.too_close"
            elif p.z > z["zMax"] + 0.05:
                hint = "notice.too_close"
            elif p.z < z["zMin"] - 0.05:
                hint = "notice.too_far"
            elif w > 0 and bw > 0 and (bx < 0.005 * w or bx + bw > 0.995 * w):
                hint = "notice.not_visible"
            if hint:
                break
        stalled = self._track_evidence(snap)
        if not hint and stalled:
            hint = "notice.not_visible"
        if hint != self._body_hint:
            self._body_hint = hint
            self.host.set(bodyHint=hint)

    def _track_evidence(self, snap: Snapshot) -> bool:
        """Follow every player's body evidence; True when one of them stopped growing short of ``BODY_READY``."""
        now = snap.t
        stalled = False
        for slot, p in snap.players.items():
            if p.evidence < 0.0:  # the engine does not report it
                self._evidence.pop(slot, None)
                continue
            best, grew = self._evidence.get(slot, (-1.0, now))
            if p.evidence > best + BODY_GROWTH or best < 0.0:
                best, grew = max(best, p.evidence), now
            self._evidence[slot] = (best, grew)
            if best < BODY_READY and now - grew >= BODY_STALL_S and self.stage_t() >= BODY_STALL_S:
                stalled = True
        for slot in [s for s in self._evidence if s not in snap.players]:
            del self._evidence[slot]
        return stalled

    def body_measured(self) -> float:
        """How far the engine has measured the players' bodies for the notice, 0..1 (1 when it does not report it):
        the least measured player's evidence over ``BODY_READY``."""
        known = [best for best, _grew in self._evidence.values()]
        return 1.0 if not known else min(1.0, max(0.0, min(known) / BODY_READY))

    def _tick_notice(self, now: float, t: float) -> None:
        dt = max(0.0, min(0.25, now - getattr(self, "_notice_t", now)))
        self._notice_t = now
        if self._paused_at is None and self._players():
            rate = NOTICE_SLOW if self._body_hint else 1.0
            self._notice_progress = min(1.0, self._notice_progress + rate * dt / NOTICE_MIN_S)
        # The ring shows the slower of the two: the minimum notice time and the engine's measurement of the body.
        shown = min(self._notice_progress, self.body_measured())
        self.host.set(stageProgress=round(shown, 3))
        if (shown >= 1.0 and t >= NOTICE_MIN_S * 0.9) or (t >= NOTICE_MAX_S and self._players()):
            if shown < 1.0:
                self.rec.event("body_check_incomplete", None,
                               {"hint": self._body_hint, "measured": round(self.body_measured(), 3)})
            self.host.go(self._pending_mode or "course")

    # ================================================================================================ course
    def _ready_to_play(self) -> bool:
        return bool(self.lib.exercises) and bool(self._players())

    def _try_start(self, now: float) -> None:
        if self.mode == "course":
            self._enter_course()
        elif self.mode == "duel":
            self._enter_duel()
        elif self.mode == "wall":
            self._enter_wall()

    def _enter_course(self) -> None:
        if self.course is not None and self.course.resume:
            self.course.resume = False
            self.course.index += 1
            self._next_or_finish()
            return
        if not self._ready_to_play():
            self._stage("waiting")
            return
        self._start_visit("course")
        course = self.lib.course(self._course_id, self.cfg.course_ids)
        if course is not None and course.audience == "class" and not self._course_id:
            offered = self.lib.offered(self.cfg.course_ids)  # a walk-up visitor never lands in a class course
            course = offered[0] if offered else course
        items = list(course.exercises) if course is not None else []
        if not items:
            course = None
            items = [i for i in self.lib.ids()][:3]
        self.course = CourseRun(course_id=course.id if course is not None else "", items=items, course=course)
        self.host.set(courseItems=[self._item(i, self.course.item(n)) for n, i in enumerate(items)],
                      exerciseCount=len(items), exerciseIndex=0, lastScore=0.0, lastStars=0,
                      courseId=self.course.course_id, courseName=dict(course.name) if course is not None else {})
        players = len(self._players())
        self._send("set_players", {"count": max(1, players)})
        self.rec.event("course_start", None, {"course": self.course.course_id, "items": items})
        self._intro(0)

    def _item(self, ex_id: str, item: Mapping[str, Any] | None = None) -> dict[str, Any]:
        info = self._info(ex_id)
        seconds = self.lib.item_seconds(item) if item else float(info.get("seconds", 0) or 0)
        return {"id": ex_id, "name": info.get("name", {}), "region": info.get("region", ""),
                "minutes": round(seconds / 60.0, 1), "seconds": round(seconds, 1)}

    def _quiz_due(self, index: int) -> bool:
        every = max(0, int(self.cfg.quiz_every))
        return every > 0 and (index + 1) % every == 0 and callable(getattr(self._games(), "start_quiz", None))

    def _intro(self, index: int) -> None:
        assert self.course is not None
        self.course.index = index
        ex_id = self.course.items[index]
        info = self._info(ex_id)
        gate = self.lib.gate(self.course.item(index))
        self.ex = ExerciseRun(exercise_id=ex_id, index=index, started=self.now)
        turn = not bool(info.get("frontal", True))
        self.host.set(exercise=dict(info), exerciseIndex=index, sideNotice="", visibility="", lastScore=0.0,
                      lastStars=0, bestBox=[], bestScore=0.0, quizNext=self._quiz_due(index), gate=gate)
        # The library's compile says whether the plan turns the visitor between the sides (the engine's start_exercise
        # reply confirms it for the camera it has, _leg_plan); no stuck line from the previous exercise.
        self.host.set(legPlan=[], turnsHalfway=bool(info.get("turns", False)), stuck=False, movingOn=False)
        self.host.best("reset")
        duration = COURSE_INTRO_GATE_S if gate else (COURSE_INTRO_TURN_S if turn else COURSE_INTRO_S)
        self._stage("intro", duration)
        self.host.say("session.say.next", {"name": self._name(info)})

    def _name(self, info: Mapping[str, Any]) -> str:
        name = info.get("name") or {}
        if isinstance(name, Mapping):
            return str(name.get(self.host.language()) or name.get("ko") or next(iter(name.values()), ""))
        return str(name)

    def _engine_knows(self, ex_id: str) -> bool:
        """The engine (or simulator) announced this exercise in its hello, so it can run it by id."""
        for key in ("library", "exercises"):
            for entry in self.hello.get(key) or []:
                if isinstance(entry, Mapping) and str(entry.get("id", "")) == ex_id and not entry.get("error"):
                    return True
        return False

    def _start_runners(self, ex_id: str, course: bool) -> None:
        options: dict[str, Any] = {"adapt_range": bool(self.cfg.adapt_range) if course else False,
                                   "difficulty_scale": float(self.cfg.difficulty_scale)}
        # A course item's overrides (repetitions, hold_scale) travel as start_exercise options when the engine knows
        # the exercise: it applies them to its cached compile (APP_CONTRACT 7.E). Only an exercise the engine has not
        # announced is sent as the adjusted document inline (the engine then compiles it on its loop, 20-60 ms).
        document = None
        if course and self.course is not None and self.ex is not None:
            item = self.course.item(self.ex.index)
            if self._engine_knows(ex_id):
                if item.get("repetitions") is not None:
                    options["repetitions"] = max(1, min(20, int(item["repetitions"])))
                if item.get("hold_scale") is not None:
                    options["hold_scale"] = max(0.1, min(4.0, float(item["hold_scale"])))
            else:
                document = self.lib.document_for(item)
        for slot in sorted(self._players()):
            args: dict[str, Any] = {"slot": slot, "options": options}
            if document is not None:
                args["exercise"] = document
            else:
                args["exercise_id"] = ex_id
            msg_id = self._send("start_exercise", args)
            if course and self.ex is not None and msg_id >= 0:
                self.ex.start_ids.add(msg_id)

    def _nominal(self) -> float:
        """Nominal length of the running course item (s), after its overrides."""
        if self.course is not None and self.ex is not None:
            return float(self.lib.item_seconds(self.course.item(self.ex.index)) or 40.0)
        info = self._info(self.ex.exercise_id) if self.ex is not None else {}
        return float(info.get("seconds", 40.0) or 40.0)

    def _live_timeout(self) -> float:
        return min(LIVE_MAX_S, max(LIVE_MIN_S, self._nominal() * 1.8 + 15.0))

    def _live_limit(self) -> float:
        """The longest the live stage of this item can last: the timeout (a walk-up course may move on earlier)."""
        return self._live_timeout()

    def _tick_course(self, now: float, t: float) -> None:
        stage = self.stage
        if stage == "waiting":
            if self._ready_to_play():
                self._enter_course()
            return
        if self.course is None or self.ex is None:
            return
        if self._paused_at is not None:
            return
        if stage == "intro" and t >= self.stage_duration:
            if not self._players():
                return
            self.ex.slots = tuple(sorted(self._players()))
            self._start_runners(self.ex.exercise_id, course=True)
            self._stage("ready", COURSE_READY_S)
            self.host.say("course.ready")
        elif stage == "ready" and t >= COURSE_READY_S:
            self.ex.live_since = now
            self.ex.progress_t = now
            self.ex.seen = {}
            self.ex.stuck = False
            self.host.best("capture")
            # The live stage's duration is the longest it can last (the time ring of the phase bar reads it).
            self._stage("live", self._live_limit())
            self.host.set(stuck=False, movingOn=False)
            self.host.play("go")
        elif stage == "live":
            slots = self.ex.slots or tuple(sorted(self._players()))
            done = bool(slots) and all(s in self.ex.complete for s in slots)
            stuck = now - self.ex.progress_t >= STUCK_S
            if stuck != self.ex.stuck:
                self.ex.stuck = stuck
                self.host.set(stuck=stuck)
                if stuck:
                    self.rec.event("stuck", None, {"exercise_id": self.ex.exercise_id, "t": round(t, 1)})
            moving_on = stuck and self._walkup() and t >= self._nominal() + WALKUP_MOVE_ON_S - 3.0
            self.host.set(movingOn=moving_on)
            if done:
                self._finish_exercise("completed")
            elif t >= self._live_timeout():
                self._finish_exercise("timeout")
            elif stuck and self._walkup() and t >= self._nominal() + WALKUP_MOVE_ON_S:
                # A walk-up visitor who cannot do the move is never stuck in front of it (frontend pass V9).
                self.rec.event("moved_on", None, {"exercise_id": self.ex.exercise_id, "t": round(t, 1)})
                self._finish_exercise("timeout")
        elif stage == "result" and t >= max(COURSE_RESULT_S, self.stage_duration):
            self._record_exercise(final=True)
            self._after_exercise()

    def _exercise_complete(self, slot: int, data: Mapping[str, Any]) -> None:
        summary = summary_of(data)
        ex = self.ex
        if ex is None:
            return
        ex_id = str(data.get("exercise_id") or (summary or {}).get("exercise_id") or "")
        if ex_id and ex_id != ex.exercise_id:
            return
        if summary is not None:
            ex.summaries[slot] = summary
        ex.complete.add(slot)
        if self.mode == "course" and self.stage == "result" and summary is not None:
            self._show_score()

    def _finish_exercise(self, outcome: str) -> None:
        ex = self.ex
        assert ex is not None
        ex.outcome = outcome
        missing = [s for s in (ex.slots or tuple(self._players())) if s not in ex.summaries]
        if missing or outcome != "completed":
            ex.stop_id = self._send("stop_exercise", {"slot": None})
        self.host.best("freeze")
        self.host.play("complete")
        self._show_score()
        self.host.set(sideNotice="", visibility="", stuck=False, movingOn=False)
        self._stage("result", self._result_seconds())

    def _result_seconds(self) -> float:
        """Length of the result card after the current item: the course item's ``rest_s`` (courses.json, set on the
        admin's Courses page) when it asks for a longer pause than the card's own few seconds."""
        rest = 0.0
        if self.course is not None and self.ex is not None:
            try:
                rest = float(self.course.item(self.ex.index).get("rest_s") or 0.0)
            except (TypeError, ValueError):
                rest = 0.0
        return max(COURSE_RESULT_S, min(REST_MAX_S, rest))

    def _show_score(self) -> None:
        ex = self.ex
        if ex is None:
            return
        score = exercise_score(ex.summaries, ex.live, ex.slots or tuple(self._players()))
        self.host.set(lastScore=round(score, 4), lastStars=stars_of(score))

    def _record_exercise(self, final: bool) -> None:
        """Store one attempt per player (once; ``final`` also stores players whose summary never came)."""
        ex, course = self.ex, self.course
        if ex is None:
            return
        slots = ex.slots or tuple(sorted(self._players()))
        for slot in slots:
            if slot in ex.recorded or (slot not in ex.summaries and not final):
                continue
            ex.recorded.add(slot)
            summary = ex.summaries.get(slot)
            live = ex.live.get(slot, [])
            cov = ex.coverage.get(slot, [])
            extra = {"index": ex.index, "course": course.course_id if course else "", "stars": None,
                     "mean_coverage": (sum(cov) / len(cov)) if cov else None,
                     "cannot_see": ex.cannot_see.get(slot, 0),
                     "live_p80": _percentile(live, 80.0) if live else None}
            score = _num(summary.get("score")) if summary else (extra["live_p80"] or 0.0)
            extra["stars"] = stars_of(score)
            self.rec.attempt(slot, ex.exercise_id, summary, ex.outcome if summary or ex.outcome != "completed"
                             else "timeout", extra)
        if final and course is not None and not any(s.get("index") == ex.index for s in course.scores):
            score = exercise_score(ex.summaries, ex.live, slots)
            info = self._info(ex.exercise_id)
            sides: dict[str, float] = {}
            for summary in ex.summaries.values():
                side_scores = summary.get("side_scores")
                # A side the engine could not tell apart has no score (None): it is left out of the balance note.
                for k, v in (side_scores.items() if isinstance(side_scores, Mapping) else ()):
                    if v is not None and math.isfinite(_num(v, math.nan)):
                        sides[str(k)] = _num(v)
            course.scores.append({"index": ex.index, "id": ex.exercise_id, "score": score, "stars": stars_of(score),
                                  "region": info.get("region", "") or "full", "sides": sides,
                                  "outcome": ex.outcome, "name": info.get("name", {})})

    def _skip_exercise(self) -> None:
        ex, course = self.ex, self.course
        if ex is None or course is None or self.stage not in ("intro", "ready", "live"):
            return
        self.rec.event("skip", None, {"exercise_id": ex.exercise_id, "stage": self.stage})
        self.host.set(stuck=False, movingOn=False)
        if self.stage in ("ready", "live"):
            self._send("stop_exercise", {"slot": None})
        ex.outcome = "skipped"
        for slot in ex.slots or tuple(sorted(self._players())):
            if slot not in ex.recorded:
                ex.recorded.add(slot)
                self.rec.attempt(slot, ex.exercise_id, None, "skipped", {"index": ex.index, "course": course.course_id})
        course.scores.append({"index": ex.index, "id": ex.exercise_id, "score": 0.0, "stars": 0,
                              "region": self._info(ex.exercise_id).get("region", "") or "full", "sides": {},
                              "outcome": "skipped", "name": self._info(ex.exercise_id).get("name", {})})
        self._after_exercise()

    def _after_exercise(self) -> None:
        course = self.course
        assert course is not None
        if self._quiz_due(course.index) and self._start_quiz():
            return
        course.index += 1
        self._next_or_finish()

    def _next_or_finish(self) -> None:
        course = self.course
        assert course is not None
        if course.index < len(course.items):
            self._intro(course.index)
        else:
            self._finish_course()

    def _start_quiz(self) -> bool:
        course = self.course
        assert course is not None
        games = self._games()
        info = self._info(course.items[course.index])
        players = sorted(self._players())
        spec = {"visit": getattr(self.rec, "visit_id", ""), "slot": players[0] if players else 0,
                "language": self.host.language(), "index": len(course.quiz), "after": course.items[course.index],
                "done": list(course.items[: course.index + 1]), "region": info.get("region", ""),
                "candidates": [i for i in self.lib.ids() if self._info(i).get("frontal", True)]}
        try:
            ok = bool(games.start_quiz(spec))
        except Exception:  # noqa: BLE001 - a broken quiz must not stop the course
            _log.exception("Games.startQuiz failed")
            ok = False
        if not ok:
            return False
        self._quiz_spec = spec
        course.resume = True
        self.rec.event("quiz_start", None, {"after": spec["after"], "index": spec["index"]})
        self.host.go("quiz")
        return True

    def _tick_quiz(self, now: float, t: float) -> None:
        if t >= QUIZ_MAX_S:
            _log.info("quiz round timed out")
            self._stop_games("timeout")
            self.rec.event("quiz_timeout")
            if self.course is not None:
                self.course.quiz.append({"correct": False, "answered": False, "question": ""})
            self.host.go("course")

    def _finish_course(self) -> None:
        course = self.course
        assert course is not None
        self._results = course_results(course.scores, course.quiz, self.now - (self.ex.started if self.ex else self.now))
        self._results["courseId"] = course.course_id
        self.rec.event("course_end", None, {"course": course.course_id, "total": self._results.get("total")})
        self.ex = None
        self.host.go("results")

    # ================================================================================================ duel
    def _enter_duel(self) -> None:
        if not self._ready_to_play():
            self._stage("waiting")
            return
        self._start_visit("duel")
        pool = list(self.lib.pool("duel"))
        self.rng.shuffle(pool)
        rounds = max(1, int(self.cfg.duel_rounds))
        self.duel = DuelRun(pool=pool, rounds=rounds)
        self.host.set(round=1, roundCount=rounds, wins=[0, 0], means=[0.0, 0.0], roundWinner=-1, countdown=0,
                      roundHistory=[], exercise=dict(self._info(self.duel.exercise())))
        self._send("set_players", {"count": 2})
        self._stage("intro", DUEL_INTRO_S)

    def _tick_duel(self, now: float, t: float) -> None:
        duel = self.duel
        if self.stage == "waiting":
            if self._ready_to_play():
                self._enter_duel()
            return
        if duel is None or self._paused_at is not None:
            return
        ex_id = duel.exercise()
        stage = self.stage
        if stage == "intro":
            if not duel.started_runners and self._players() and ex_id:
                self._start_runners(ex_id, course=False)
                duel.started_runners = True
            if t >= DUEL_INTRO_S and duel.started_runners:
                self._stage("count", DUEL_COUNT_S)
                self.host.set(countdown=3)
                self.host.play("tick")
        elif stage == "count":
            left = int(math.ceil(DUEL_COUNT_S - t))
            if 0 < left < 3 and left != getattr(self, "_last_count", 3):
                self.host.set(countdown=left)
                self.host.play("tick")
            self._last_count = left
            if t >= DUEL_COUNT_S:
                self._last_count = 3
                duel.scores = {0: [], 1: []}
                self.host.set(countdown=0, means=[0.0, 0.0])
                self.host.play("go")
                self._stage("live", DUEL_LIVE_S)
        elif stage == "live":
            means = [_mean(duel.scores[s]) for s in (0, 1)]
            self.host.set(means=[round(m, 3) for m in means])
            if t >= DUEL_LIVE_S:
                self._duel_verdict(means)
        elif stage == "verdict" and t >= DUEL_VERDICT_S:
            self._next_round()

    def _duel_verdict(self, means: list[float]) -> None:
        duel = self.duel
        assert duel is not None
        a, b = means
        wins = list(duel.wins)
        tie = abs(a - b) < DUEL_TIE
        if tie and not duel.tie_replayed:
            duel.tie_replayed = True
            winner = 2
            replay = True
        elif tie:
            wins = [wins[0] + 1, wins[1] + 1]
            winner = 2
            replay = False
            duel.tie_replayed = False
        else:
            winner = 0 if a > b else 1
            wins[winner] += 1
            replay = False
            duel.tie_replayed = False
        duel.wins = wins
        info = self._info(duel.exercise())
        duel.history.append({"round": duel.round, "exercise": duel.exercise(), "name": info.get("name", {}),
                             "means": [round(a, 4), round(b, 4)], "winner": winner, "replay": replay})
        for slot, score in ((0, a), (1, b)):
            if slot in self._players():
                self.rec.attempt(slot, duel.exercise(), None, "completed",
                                 {"duel_round": duel.round, "score": score, "winner": winner, "tie": tie,
                                  "replay": replay})
        self.host.set(wins=wins, roundWinner=winner, roundHistory=list(duel.history), roundReplay=replay)
        self.host.play("hold" if winner != 2 else "tick")
        self._stage("verdict", DUEL_VERDICT_S)

    def _next_round(self) -> None:
        duel = self.duel
        assert duel is not None
        need = duel.rounds // 2 + 1
        replay = bool(duel.history and duel.history[-1]["replay"])
        if not replay and (max(duel.wins) >= need or duel.round >= duel.rounds):
            self._finish_duel()
            return
        self._send("stop_exercise", {"slot": None})
        if not replay:
            duel.round += 1
        duel.started_runners = False
        self.host.set(round=duel.round, roundWinner=-1, means=[0.0, 0.0], roundReplay=False,
                      exercise=dict(self._info(duel.exercise())))
        self._stage("intro", DUEL_INTRO_S)

    def _finish_duel(self) -> None:
        duel = self.duel
        assert duel is not None
        names = [self.host.nickname(s) for s in (0, 1)]
        self._results = duel_results(duel.wins, names, duel.history, [self.host.nick_parts(s) for s in (0, 1)])
        self.rec.event("duel_end", None, {"wins": duel.wins, "winner": self._results.get("winner")})
        self.host.play("complete")
        self.host.go("results")

    # ================================================================================================ wall
    def _enter_wall(self) -> None:
        if not self._ready_to_play():
            self._stage("waiting")
            return
        self._start_visit("wall")
        games = self._games()
        start = getattr(games, "start_wall", None)
        self._wall_games = False
        if callable(start):
            spec = {"visit": getattr(self.rec, "visit_id", ""), "slots": sorted(self._players()),
                    "pool": list(self.lib.pool("wall")), "poses": [dict(p) for p in self.lib.wall_poses],
                    "language": self.host.language()}
            try:
                self._wall_games = bool(start(spec))
            except Exception:  # noqa: BLE001 - fall back to the built-in wall
                _log.exception("Games.startWall failed; using the built-in wall")
                self._wall_games = False
        self.host.set(wallScore=0, wallStreak=0, wallBest=0, wallLives=WALL_LIVES, wallLast="", wallCount=0,
                      wallPeriod=WALL_FIRST_PERIOD_S, wallProgress=0.0, wallSource="games" if self._wall_games
                      else "session")
        self._wall_stats = {"passes": 0, "misses": 0, "rounds": []}
        self._send("set_players", {"count": max(1, len(self._players()))})
        if self._wall_games:
            self._stage("games", WALL_GAMES_MAX_S)
        else:
            self._stage("intro", WALL_INTRO_S)

    def _tick_wall(self, now: float, t: float) -> None:
        if self.stage == "waiting":
            if self._ready_to_play():
                self._enter_wall()
            return
        if self._paused_at is not None:
            return
        if self.stage == "games":
            if t >= WALL_GAMES_MAX_S:
                self._stop_games("timeout")
                self._finish_wall({"score": 0, "aborted": True})
            return
        self._tick_builtin_wall(now, t)

    def _next_wall(self) -> None:
        pool = self.lib.pool("wall")
        n = int(getattr(self, "_wall_count", 0))
        ex_id = pool[(n * 3 + 1) % len(pool)] if pool else ""
        self._wall_count = n + 1
        self.host.set(exercise=dict(self._info(ex_id)), wallCount=n + 1, wallProgress=0.0, wallLast="")
        self._wall_ex = ex_id
        if ex_id:
            self._start_runners(ex_id, course=False)
        self._wall_judge = []
        self._stage("wall", float(self._wall_period))

    def _tick_builtin_wall(self, now: float, t: float) -> None:
        stage = self.stage
        if stage == "intro":
            if not hasattr(self, "_wall_period") or t < 0.05:
                self._wall_period = WALL_FIRST_PERIOD_S
                self._wall_count = 0
                self._wall_score = 0
                self._wall_streak = 0
                self._wall_best = 0
                self._wall_lives = WALL_LIVES
            if t >= WALL_INTRO_S and self._players():
                self._next_wall()
        elif stage == "wall":
            period = float(self._wall_period)
            self.host.set(wallProgress=min(1.0, t / period))
            if t >= period - WALL_JUDGE_S:
                best = max((r.score_abs for r in self.snap.runners.values()), default=0.0)
                self._wall_judge.append(best)
            if t >= period:
                ok = bool(self._wall_judge) and _mean(self._wall_judge) >= WALL_PASS
                if ok:
                    self._wall_streak += 1
                    self._wall_score += 100 * (1 + self._wall_streak // 3)
                    self._wall_best = max(self._wall_best, self._wall_streak)
                    self._wall_stats["passes"] += 1
                    self.host.set(wallScore=self._wall_score, wallStreak=self._wall_streak, wallBest=self._wall_best,
                                  wallLast="pass")
                    self.host.play("hold")
                else:
                    self._wall_streak = 0
                    self._wall_lives -= 1
                    self._wall_stats["misses"] += 1
                    self.host.set(wallStreak=0, wallLives=self._wall_lives, wallLast="miss")
                    self.host.play("error")
                self._wall_stats["rounds"].append({"exercise": getattr(self, "_wall_ex", ""), "passed": ok,
                                                   "score": round(_mean(self._wall_judge), 3)})
                self._stage("verdict", 1.0)
        elif stage == "verdict" and t >= 1.0:
            if self._wall_lives <= 0:
                self._stage("gameover", 2.0)
                self._send("stop_exercise", {"slot": None})
            else:
                self._wall_period = max(WALL_MIN_PERIOD_S, float(self._wall_period) * 0.93)
                self.host.set(wallPeriod=self._wall_period)
                self._next_wall()
        elif stage == "gameover" and t >= 2.0:
            self._finish_wall({"score": self._wall_score, "best_streak": self._wall_best,
                               "passes": self._wall_stats["passes"], "misses": self._wall_stats["misses"],
                               "rounds": self._wall_stats["rounds"]})

    def _finish_wall(self, result: dict[str, Any]) -> None:
        score = int(result.get("score", 0) or 0)
        best = int(result.get("best_streak", result.get("best", 0)) or 0)
        players = sorted(self._players())
        nick = self.host.nick_parts(players[0]) if players else [0, 0]
        rank = 0
        if not result.get("aborted") and score > 0:  # a run without points is not ranked
            stats = {"best_streak": best, "passes": result.get("passes"), "misses": result.get("misses"),
                     "players": len(players) or 1}
            try:
                rank = self.rec.add_wall_score(score, nick, **stats)
            except TypeError:  # a recorder of the older form (score, nick)
                rank = self.rec.add_wall_score(score, nick)
        for slot in players:
            self.rec.attempt(slot, "pose_wall", None, "completed" if not result.get("aborted") else "abandoned",
                             {"points": score, "best_streak": best, "passes": result.get("passes"),
                              "misses": result.get("misses"), "nick": nick})
        self._results = wall_results(score, best, self.rec.wall_board(), result, nick,
                                     [self.host.nickname(s) for s in (0, 1)],
                                     rank=rank if isinstance(rank, int) and rank > 0 else None)
        self.host.play("complete")
        self.host.go("results")

    # ================================================================================================ after
    def _tick_results(self, now: float, t: float) -> None:
        if t >= self.stage_duration:
            self._after_results()

    def _after_results(self) -> None:
        self.host.go("survey" if self.cfg.survey_enabled else "goodbye")

    def _tick_survey(self, now: float, t: float) -> None:
        if (self.stage == "ask" and t >= SURVEY_S) or (self.stage == "thanks" and t >= SURVEY_THANKS_S):
            if self.stage == "ask":
                self.rec.event("survey_timeout")
            self.host.go("goodbye")

    def _tick_goodbye(self, now: float, t: float) -> None:
        if t >= GOODBYE_S:
            self.host.go("attract")


#: Session fields back to their defaults when a new visitor comes (subset of state.SESSION_FIELDS).
RESET_FIELDS: dict[str, Any] = {
    "pendingMode": "", "exercise": {}, "exerciseIndex": 0, "exerciseCount": 0, "courseItems": [], "lastScore": 0.0,
    "lastStars": 0, "results": {}, "round": 0, "roundCount": 0, "wins": [0, 0], "means": [0.0, 0.0],
    "roundWinner": -1, "countdown": 0, "waitFriend": 0, "paused": False, "surveyRating": 0, "approachHint": "",
    "visibility": "", "sideNotice": "", "bestBox": [], "bestScore": 0.0, "bodyHint": "", "roundHistory": [],
    "visitMode": "", "quizNext": False, "leaving": 0, "courseId": "", "courseName": {}, "gate": {},
}


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _wrap(a: float) -> float:
    """An angle in radians wrapped to (-pi, pi]."""
    a = math.fmod(float(a) + math.pi, 2.0 * math.pi)
    return (a + 2.0 * math.pi if a <= 0.0 else a) - math.pi


def _num(value: Any, default: float = 0.0) -> float:
    """A finite float from an engine value (None, text, NaN: ``default``)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    k = (len(ordered) - 1) * min(max(q, 0.0), 100.0) / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


__all__ = [
    "VisitorFlow", "FlowHost", "FlowConfig", "Snapshot", "Person", "Player", "Runner", "NullRecorder",
    "PLAY_MODES", "SESSION_MODES", "VISIT_MODES", "DATA_MODE", "RESET_FIELDS", "REGION_ORDER", "balance_of",
    "encourage_of",
]
