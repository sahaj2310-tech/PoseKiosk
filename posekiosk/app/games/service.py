"""``Games``: the QML singleton of the games package (docs/APP_CONTRACT.md 7) - Pose Wall runs and body-quiz rounds.

Session API (Python, also callable from QML in camelCase):

* ``start_wall(spec) -> bool`` / ``startWall`` - ``spec = {slots: [int], pool: [exercise ids], language, visit}``.
  Starts a Pose Wall run for the joined players and returns True when it runs; the result arrives as
  ``wallFinished(result)`` (and ``finished(result)``): ``{kind: "wall", score, best_streak, passes, misses, walls,
  rounds: [...], rank, nick}``.
* ``start_quiz(spec) -> bool`` / ``startQuiz`` - ``spec = {slot, language, index, after: exercise id, done: [ids],
  region, candidates: [ids], visit}``. Picks a question that suits the exercise just done, asks the engine to identify
  which answer pose the visitor strikes, and returns True; the result arrives as ``quizFinished(result)`` (and
  ``finished(result)``): ``{kind: "quiz", question, correct, answered, answer, via, seconds}``.
* ``stop(reason="")`` - abort what runs (no result signal: the caller already knows).

QML reads ``Games.wall`` and ``Games.quiz`` (one notify signal per field) and calls ``Games.chooseAnswer(pos)``
when the visitor points at an answer card. ``PoseWallItem`` (:mod:`.items`) draws the wall from :meth:`openings`.

Today's board is the session's (:class:`posekiosk.app.session.board.WallBoard`: the database is its only source): the
game-over card shows the rank the run will get and today's top five with the run in it; the session stores the run
when ``wallFinished`` arrives. Without the session package the service keeps a board of its own in memory.

Until the engine's ghost of a new wall's pose arrives (a frame or two after ``start_exercise``), the opening is the
authored pose itself, projected at each player's place and size through the camera of ``hello`` - so a wall never
appears without its opening.

Engine traffic goes through ``Kiosk.command`` only: ``start_exercise`` with an inline exercise per wall pose,
``stop_exercise``, ``start_identify`` / ``stop_identify``; frames (ghost landmarks of the wall pose) arrive through the
link's ``frameReceived`` and identification results through ``Kiosk.eventRaised``. Time is the kiosk's flow clock
(``Kiosk.now()``), so tests can run the games faster than real time; a paused visit (players away) freezes them.
"""
from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot

from ..session.board import RANK_SHOWN  # the game-over card announces today's rank as far down as the results card
from . import content
from .quiz import Bank, QuizConfig, QuizRound, load_bank, pick_question
from .wall import WallConfig, WallGame, WallPose

_log = logging.getLogger(__name__)

TICK_MS = 33
#: Ghost updates move the opening only when a landmark moved this far (image pixels) or this much time passed.
GHOST_MOVE_PX = 2.5
GHOST_MIN_S = 0.12


# ------------------------------------------------------------------------------------------------------ field states
def _fresh(value: Any) -> Any:
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value


class _FieldBase(QObject):
    """Read-only Qt properties backed by a dict, each with its own ``<name>Changed`` signal (like ``SessionState``),
    so the 30 Hz progress updates never re-evaluate bindings on maps and lists."""

    changed = Signal()
    FIELDS: dict[str, tuple[Any, Any]] = {}

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._data: dict[str, Any] = {k: _fresh(v) for k, (_t, v) in self.FIELDS.items()}

    def get(self, key: str) -> Any:
        return self._data[key]

    def set(self, **values: Any) -> None:
        changed = []
        for key, value in values.items():
            if key not in self._data:
                raise KeyError(key)
            if self._data[key] != value:
                self._data[key] = value
                changed.append(key)
        for key in changed:
            getattr(self, f"{key}Changed").emit()
        if changed:
            self.changed.emit()

    def reset(self) -> None:
        self.set(**{k: _fresh(v) for k, (_t, v) in self.FIELDS.items()})


def _state_class(name: str, fields: dict[str, tuple[Any, Any]]) -> type:
    ns: dict[str, Any] = {"FIELDS": fields, "__doc__": f"{name}: see the module docstring of posekiosk.app.games.service."}
    for key, (qt_type, _default) in fields.items():
        sig = Signal()
        ns[f"{key}Changed"] = sig
        ns[key] = Property(qt_type, (lambda k: lambda self: self._data[k])(key), notify=sig)
    return type(name, (_FieldBase,), ns)


WALL_FIELDS: dict[str, tuple[Any, Any]] = {
    "active": (bool, False), "phase": (str, ""), "phaseTime": (float, 0.0), "index": (int, -1),
    "progress": (float, 0.0), "judging": (bool, False), "judgeProgress": (float, 0.0), "period": (float, 5.6),
    "lives": (int, 3), "maxLives": (int, 3), "score": (int, 0), "streak": (int, 0), "bestStreak": (int, 0),
    "multiplier": (int, 1), "passes": (int, 0), "misses": (int, 0), "last": ("QVariantMap", {}),
    #: The current wall's pose: ``{id, exercise, key, mirror, name{ko,en}, spec}``; ``next``: the following poses.
    "pose": ("QVariantMap", {}), "next": ("QVariantList", []),
    #: Live fit of each player (slot order of ``slots``) in the current pose, 0..1.
    "fits": ("QVariantList", [0.0, 0.0]), "slots": ("QVariantList", []), "openings": (int, 0),
    "countdown": (int, 0), "crackSeed": (int, 0), "rank": (int, 0), "todayBest": (int, 0),
    "board": ("QVariantList", []), "newBest": (bool, False), "nick": (str, ""),
    #: The pose the coach strikes to cheer at the game over (a pose spec; empty: stand).
    "cheer": ("QVariantMap", {}),
    #: Two players' pictures for the run (``ScreenBase.mirrorSplit``): ``rows`` when a pose of the run is wide (arms
    #: out), ``columns`` otherwise; chosen once when the run starts and kept for the whole run.
    "split": (str, ""),
}
QUIZ_FIELDS: dict[str, tuple[Any, Any]] = {
    "active": (bool, False), "phase": (str, ""), "phaseTime": (float, 0.0), "timeLeft": (float, 0.0),
    "answerSeconds": (float, 24.0),
    #: ``{id, kind, region, text{ko,en}, explain{ko,en}, highlight[]}``.
    "question": ("QVariantMap", {}),
    #: The two cards, left to right: ``{label{ko,en}, exercise, key, spec, name{ko,en}, letter}``.
    "answers": ("QVariantList", []),
    "meter": ("QVariantList", [0.0, 0.0]), "lock": ("QVariantList", [0.0, 0.0]), "chosen": (int, -1),
    "correctPosition": (int, -1), "correct": (bool, False), "via": (str, ""), "slot": (int, 0),
    "identifying": (bool, False), "index": (int, 0),
}
WallState = _state_class("WallState", WALL_FIELDS)
QuizState = _state_class("QuizState", QUIZ_FIELDS)


def _plain(value: Any) -> Any:
    to_variant = getattr(value, "toVariant", None)
    if callable(to_variant):
        value = to_variant()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


# ------------------------------------------------------------------------------------------------------------ service
class Games(QObject):
    """The games singleton (see the module docstring)."""

    activeChanged = Signal()
    finished = Signal("QVariantMap")
    wallFinished = Signal("QVariantMap")
    quizFinished = Signal("QVariantMap")
    #: Python-side: the ghost landmarks of the wall's openings changed (``PoseWallItem`` rebuilds).
    openingsChanged = Signal()

    _instance: Games | None = None

    def __init__(self, kiosk: QObject | None = None, link: QObject | None = None, i18n: Any = None,
                 audio: Any = None, data_root: Path | None = None, library_dirs: list[Path] | None = None,
                 parent: QObject | None = None, seed: int | None = None,
                 wall_config: WallConfig | None = None, quiz_config: QuizConfig | None = None,
                 board: Any = None) -> None:
        super().__init__(parent)
        Games._instance = self
        self._kiosk = kiosk
        self._link = link
        self._i18n = i18n
        self._audio = audio
        self._data_root = Path(data_root) if data_root is not None else None
        self._library_dirs = list(library_dirs or [])
        #: Today's Pose Wall board: a WallBoard, or a callable returning the session's (looked up when needed).
        self._board_source: Any = board
        self._own_board: Any = None
        self._rng = random.Random(seed if seed is not None else int(time.time()))
        self.wall_config = wall_config or WallConfig()
        self.quiz_config = quiz_config or QuizConfig()
        self._wall = WallState(self)
        self._quiz = QuizState(self)
        self._active = ""
        self._game: WallGame | None = None
        self._wall_ids: dict[str, str] = {}  # wall pose id -> inline exercise id
        self._round: QuizRound | None = None
        self._quiz_slot = 0
        self._bank: Bank = load_bank()
        for problem in self._bank.problems:
            _log.warning("quiz bank: %s", problem)
        self._asked: dict[str, list[str]] = {}
        self._paused_at: float | None = None
        self._pause_total = 0.0
        self._openings: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._openings_version = 0
        self._openings_t = -1e9
        #: The openings shown are the authored pose's projection (the engine's ghost has not arrived yet) for some
        #: player; ``_ghost_slots``: the players whose engine ghost of the current wall has arrived.
        self._openings_provisional = False
        self._ghost_slots: set[int] = set()
        self._last_result: dict[str, Any] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)
        if link is not None and hasattr(link, "frameReceived"):
            link.frameReceived.connect(self._on_frame)
        if kiosk is not None and hasattr(kiosk, "eventRaised"):
            kiosk.eventRaised.connect(self._on_event)

    @classmethod
    def instance(cls) -> Games | None:
        inst = cls._instance
        try:
            import shiboken6

            return inst if inst is not None and shiboken6.isValid(inst) else None
        except ImportError:  # pragma: no cover
            return inst

    # ------------------------------------------------------------------ properties
    wall = Property(QObject, lambda s: s._wall, constant=True)
    quiz = Property(QObject, lambda s: s._quiz, constant=True)
    active = Property(str, lambda s: s._active, notify=activeChanged)

    @property
    def bank(self) -> Bank:
        return self._bank

    @property
    def game(self) -> WallGame | None:
        return self._game

    @property
    def round(self) -> QuizRound | None:
        return self._round

    def _set_active(self, name: str) -> None:
        if name != self._active:
            self._active = name
            self.activeChanged.emit()

    # ------------------------------------------------------------------ clock
    def now(self) -> float:
        """Game time: the kiosk's flow clock minus the time the visit was paused."""
        t = float(self._kiosk.now()) if self._kiosk is not None and hasattr(self._kiosk, "now") else time.monotonic()
        paused = self._session_paused()
        if paused and self._paused_at is None:
            self._paused_at = t
        elif not paused and self._paused_at is not None:
            self._pause_total += t - self._paused_at
            self._paused_at = None
        frozen = (t - self._paused_at) if self._paused_at is not None else 0.0
        return t - self._pause_total - frozen

    def _session_paused(self) -> bool:
        session = getattr(self._kiosk, "session", None) if self._kiosk is not None else None
        try:
            return bool(session.property("paused")) if session is not None else False
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------ helpers
    def _command(self, name: str, args: dict[str, Any]) -> int:
        if self._kiosk is None:
            return -1
        try:
            return int(self._kiosk.command(name, args))
        except Exception:  # noqa: BLE001 - a lost command must not stop a game
            _log.exception("command %s failed", name)
            return -1

    def _play(self, name: str) -> None:
        if self._audio is not None:
            try:
                self._audio.play(name)
            except Exception:  # noqa: BLE001
                pass

    def _say(self, key: str) -> None:
        if self._audio is not None and hasattr(self._audio, "say"):
            try:
                self._audio.say(key)
            except Exception:  # noqa: BLE001
                pass

    def exercises(self) -> list[dict[str, Any]]:
        """The exercise infos the app knows (``Kiosk.exercises``)."""
        if self._kiosk is None:
            return []
        try:
            value = self._kiosk.property("exercises")
        except Exception:  # noqa: BLE001
            value = None
        value = _plain(value) if value is not None else getattr(self._kiosk, "_exercises", [])
        return [dict(e) for e in value or [] if isinstance(e, Mapping)]

    def _runner(self, slot: int) -> Any:
        if self._kiosk is None:
            return None
        try:
            return self._kiosk.property(f"runner{int(slot)}")
        except Exception:  # noqa: BLE001
            return None

    def _nickname(self, slot: int) -> str:
        if self._kiosk is None:
            return ""
        try:
            player = self._kiosk.property(f"player{int(slot)}")
            return str(player.property("nickname") or "") if player is not None else ""
        except Exception:  # noqa: BLE001
            return ""

    def _players(self) -> list[int]:
        if self._kiosk is None:
            return []
        out = []
        for s in (0, 1):
            try:
                p = self._kiosk.property(f"player{s}")
                if p is not None and bool(p.property("present")):
                    out.append(s)
            except Exception:  # noqa: BLE001
                continue
        return out

    # ================================================================================================= Pose Wall
    @Slot("QVariant", result=bool)
    def startWall(self, spec: Any = None) -> bool:  # noqa: N802 - QML API
        return self.start_wall(_plain(spec) if spec is not None else {})

    def start_wall(self, spec: Mapping[str, Any] | None = None) -> bool:
        """Start a Pose Wall run (see the module docstring); False when there are no players or no poses."""
        spec = dict(spec or {})
        self.stop("restart")
        slots = sorted({int(s) for s in spec.get("slots") or self._players() if int(s) in (0, 1)})
        if not slots:
            _log.info("Pose Wall: nobody to play")
            return False
        infos = self.exercises()
        poses = content.wall_poses(infos, content.read_courses(self._library_dirs), spec.get("pool") or ())
        if not poses:
            _log.warning("Pose Wall: no usable wall poses in the library")
            return False
        self._game = WallGame(slots, poses, self.wall_config, seed=self._rng.randrange(1 << 30))
        self._wall_ids = {p.id: content.wall_exercise_id(p) for p in poses}
        self._game.start(self.now())
        self._openings = {}
        self._openings_provisional = False
        self._openings_version += 1
        nick = self._nickname(slots[0])
        board = self.board()
        upcoming = [self._pose_info(p) for p in self._game.upcoming(2)]
        # One layout for the whole run (switching it between walls made the pictures glide and re-frame while the next
        # wall was already coming): stacked when any pose of the run is wide, side by side otherwise.
        widest = max((content.wall_pose_aspect(p) for p in poses), default=0.0)
        self._wall.reset()
        self._wall.set(active=True, slots=list(slots), maxLives=self.wall_config.lives, lives=self.wall_config.lives,
                       nick=nick, todayBest=board.best(), board=board.top(5),
                       cheer=content.cheer_spec(infos),
                       period=self.wall_config.first_period_s,
                       next=upcoming, split=content.split_for(widest))
        self._set_active("wall")
        self._timer.start()
        self._push_wall()
        _log.info("Pose Wall: %d player(s), %d poses", len(slots), len(poses))
        return True

    def _pose_info(self, pose: WallPose) -> dict[str, Any]:
        """What the screens know of a wall pose; ``aspect`` / ``split``: its frontal width / height and the
        two-player layout it asks for (``posekiosk.app.session.library.pose_aspect``)."""
        aspect = content.wall_pose_aspect(pose)
        return {"id": pose.id, "exercise": pose.exercise, "key": pose.key, "mirror": pose.mirror,
                "name": dict(pose.name), "spec": dict(pose.spec), "aspect": aspect,
                "split": content.split_for(aspect)}

    def _wall_tick(self, t: float) -> None:
        game = self._game
        if game is None:
            return
        cur = game.current
        want = self._wall_ids.get(cur.pose.id, "") if cur is not None else ""
        scores: dict[int, float] = {}
        seen: dict[int, bool] = {}
        fits: list[float] = []
        for s in game.slots:
            r = self._runner(s)
            ok = (r is not None and bool(r.property("active")) and want
                  and str(r.property("exerciseId")) == want)
            score = float(r.property("scoreAbs") or 0.0) if ok else 0.0
            scores[s] = score
            seen[s] = bool(r.property("canSee")) if ok else False
            fits.append(round(score, 3))
        for ev in game.update(t, scores, seen):
            self._on_wall_event(ev.kind, ev.index, ev.data)
        self._wall.set(fits=fits)
        self._push_wall()

    def _push_wall(self) -> None:
        game = self._game
        if game is None:
            return
        snap = game.snapshot()
        countdown = 0
        if game.phase == "intro":
            left = self.wall_config.intro_s - game.phase_time()
            countdown = max(0, min(3, int(left + 0.999))) if left <= 3.0 else 0
        self._wall.set(phase=snap["phase"], phaseTime=snap["phaseTime"], index=snap["index"],
                       progress=snap["progress"], judging=snap["judging"], judgeProgress=snap["judgeProgress"],
                       period=float(snap["period"]), lives=snap["lives"], score=snap["score"], streak=snap["streak"],
                       bestStreak=snap["bestStreak"], multiplier=snap["multiplier"], passes=snap["passes"],
                       misses=snap["misses"], countdown=countdown)

    def _on_wall_event(self, kind: str, index: int, data: dict[str, Any]) -> None:
        game = self._game
        assert game is not None
        if kind == "wall":
            pose = game.current.pose if game.current is not None else None
            if pose is not None:
                doc = content.inline_exercise(pose)
                for s in game.slots:
                    self._command("start_exercise", {"slot": s, "exercise": doc,
                                                     "options": {"adapt_range": False, "difficulty_scale": 1.0}})
                # The engine's ghost of this pose arrives with its next frames; until then the opening is the
                # authored pose at each player's place and size (never a wall without an opening).
                self._openings = self.provisional_openings(pose, game.slots)
                self._openings_provisional = bool(self._openings)
                self._ghost_slots = set()
                self._openings_t = time.monotonic()
                self._openings_version += 1
                self._wall.set(pose=self._pose_info(pose), next=[self._pose_info(p) for p in game.upcoming(2)],
                               openings=self._openings_version, last={})
                self.openingsChanged.emit()
            self._play("tick" if index > 0 else "go")
        elif kind == "judge":
            self._play("tick")
        elif kind in ("pass", "crash"):
            self._wall.set(last=_plain(dict(data, kind=kind, slots=list(game.slots))))
            if kind == "pass":
                self._play("complete" if data.get("perfect") else "hold")
            else:
                self._wall.set(crackSeed=int(self._wall.get("crackSeed")) + 1)
                self._play("error")
        elif kind == "gameover":
            self._command("stop_exercise", {"slot": None})
            # The session stores the run when it gets wallFinished; the card shows the place it will take.
            board = self.board()
            before = board.best()
            rank = board.rank_of(game.score) if game.score > 0 else 0
            top = board.preview(game.score, self._nick_parts(game.slots[0]), 5)
            self._wall.set(rank=rank if 0 < rank <= RANK_SHOWN else 0, board=top,
                           newBest=game.score > before and game.score > 0, todayBest=max(before, game.score))
            self._play("complete")
        elif kind == "done":
            result = dict(data, rank=int(self._wall.get("rank")), nick=str(self._wall.get("nick")),
                          new_best=bool(self._wall.get("newBest")))
            self._finish("wall", result)

    # ------------------------------------------------------------------ ghosts (openings)
    def openings(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Ghost landmarks of the current wall pose per slot: ``{slot: (xy [L, 2] image px, conf [L])}``."""
        return dict(self._openings)

    @property
    def openings_provisional(self) -> bool:
        """Some opening is still the authored pose's projection (the engine's ghost has not arrived yet)."""
        return self._openings_provisional

    def provisional_openings(self, pose: WallPose, slots: Any) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """The opening of ``pose`` for each player until the engine's ghost arrives: the authored pose with default
        proportions at the player's stature, standing where the player stands, facing the screen, projected through
        the engine's camera (``hello.camera``) - the way the engine draws its ghost. Without a camera model or a
        player's floor position there is none for that player."""
        camera = self._camera()
        if camera is None:
            return {}
        try:
            from ...core.rot import rot_y
            from ...core.types import BodyScale
            from ...kinematics.anatomy import pose_from_spec
            from ...kinematics.fk import pose_landmarks

            quat = pose_from_spec(dict(pose.spec)).quat
        except Exception:  # noqa: BLE001 - no provisional opening; the engine's ghost still comes
            _log.debug("no provisional opening for %s", pose.id, exc_info=True)
            return {}
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for slot in slots:
            place = self._player_place(int(slot))
            if place is None:
                continue
            x, z, stature = place
            lm, _ = pose_landmarks(quat, BodyScale.default(stature))
            world = np.asarray(lm, dtype=np.float64) @ rot_y(0.0).T + np.array([x, 0.0, z])
            xy, depth = camera.project(world.astype(np.float32))
            xy = np.asarray(xy, dtype=np.float32)
            if np.all(np.isfinite(xy)) and np.ptp(xy[:, 1]) > 4.0:
                out[int(slot)] = (xy, (np.asarray(depth) > 0.05).astype(np.float32))
        return out

    def _camera(self) -> Any:
        """The engine's camera model (``hello.camera``) at the size of the frames on screen, or None."""
        hello = getattr(self._kiosk, "hello", None) if self._kiosk is not None else None
        cam = hello.get("camera") if isinstance(hello, Mapping) else None
        if not isinstance(cam, Mapping):
            return None
        try:
            from ...core.camera import CameraModel

            model = CameraModel.from_dict(dict(cam))
            w = int(self._kiosk.property("sourceWidth") or 0)
            h = int(self._kiosk.property("sourceHeight") or 0)
            if w > 0 and h > 0 and (w, h) != (model.width, model.height):
                model = model.scaled(w, h)
            return model
        except Exception:  # noqa: BLE001 - a camera the app cannot read gives no provisional opening
            _log.debug("hello camera unusable", exc_info=True)
            return None

    def _player_place(self, slot: int) -> tuple[float, float, float] | None:
        """``(x, z, stature)`` of the player in ``slot`` (floor metres, world z negative in front of the kiosk)."""
        if self._kiosk is None:
            return None
        try:
            player = self._kiosk.property(f"player{slot}")
            track = int(player.property("trackId")) if player is not None else -1
            stature = float(player.property("statureM") or 0.0) if player is not None else 0.0
            people = _plain(self._kiosk.property("people")) or []
        except Exception:  # noqa: BLE001
            return None
        for p in people:
            if isinstance(p, Mapping) and int(p.get("slot", -1)) == slot and (track < 0 or p.get("trackId") == track):
                x, z = float(p.get("x", 0.0)), float(p.get("z", 0.0))
                if math.isfinite(x) and math.isfinite(z) and z < -0.3:
                    return x, z, stature if 1.0 < stature < 2.3 else 1.65
        return None

    @property
    def openings_version(self) -> int:
        return self._openings_version

    @Slot(object, object)
    def _on_frame(self, fields: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        game = self._game
        if self._active != "wall" or game is None or game.current is None or game.phase not in ("approach", "result"):
            return
        want = self._wall_ids.get(game.current.pose.id, "")
        ghost = arrays.get("ghost_xy") if isinstance(arrays, Mapping) else None
        depth = arrays.get("ghost_depth") if isinstance(arrays, Mapping) else None
        if ghost is None or not want:
            return
        found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for i, r in enumerate(fields.get("runners") or []):
            if not isinstance(r, Mapping) or i >= len(ghost):
                continue
            slot = int(r.get("slot", -1))
            if slot in game.slots and str(r.get("exercise_id", "")) == want:
                xy = np.array(ghost[i], dtype=np.float32)
                conf = ((np.asarray(depth[i]) > 0.05).astype(np.float32) if depth is not None and i < len(depth)
                        else np.ones(xy.shape[0], np.float32))
                if np.all(np.isfinite(xy)) and np.ptp(xy[:, 1]) > 4.0:
                    found[slot] = (xy, conf)
        if not found:
            return
        now = time.monotonic()
        if self._openings_provisional:
            # The engine's ghost replaces the authored pose's projection at once, player by player.
            self._ghost_slots |= set(found)
            self._openings = {**self._openings, **found}
            self._openings_provisional = not set(game.slots) <= self._ghost_slots
            self._openings_t = now
            self._openings_version += 1
            self._wall.set(openings=self._openings_version)
            self.openingsChanged.emit()
            return
        moved = set(found) != set(self._openings)
        if not moved:
            for s, (xy, _c) in found.items():
                if float(np.max(np.abs(xy - self._openings[s][0]))) > GHOST_MOVE_PX:
                    moved = True
                    break
        if moved and (now - self._openings_t >= GHOST_MIN_S or set(found) != set(self._openings)):
            self._openings = found
            self._openings_t = now
            self._openings_version += 1
            self._wall.set(openings=self._openings_version)
            self.openingsChanged.emit()

    # ================================================================================================= body quiz
    @Slot("QVariant", result=bool)
    def startQuiz(self, spec: Any = None) -> bool:  # noqa: N802 - QML API
        return self.start_quiz(_plain(spec) if spec is not None else {})

    def _lookup(self) -> Any:
        infos = content.info_map(self.exercises())

        def lookup(exercise: str, key: str) -> dict[str, Any] | None:
            return content.pose_spec(infos.get(exercise), key)

        return lookup, infos

    def start_quiz(self, spec: Mapping[str, Any] | None = None) -> bool:
        """Start one quiz round (see the module docstring); False when no question fits the library."""
        spec = dict(spec or {})
        self.stop("restart")
        lookup, infos = self._lookup()
        visit = str(spec.get("visit", ""))
        asked = self._asked.setdefault(visit, [])
        q = pick_question(self._bank, lookup, self._rng, after=str(spec.get("after", "") or ""),
                          region=str(spec.get("region", "") or ""), asked=asked)
        if q is None:
            _log.info("body quiz: no question fits the library")
            return False

        def mirrored(answer: Any) -> list[str]:
            info = infos.get(answer.exercise)
            if info is not None and content.one_sided(info) and not answer.key.endswith(content.MIRROR):
                return [f"{answer.exercise}#{answer.key}{content.MIRROR}"]
            return []

        rnd = QuizRound(q, self._rng, self.quiz_config, mirrored)
        rnd.start(self.now())
        asked.append(q.id)
        players = self._players()
        slot = int(spec.get("slot", players[0] if players else 0))
        self._round, self._quiz_slot = rnd, slot
        # The quiz takes the slot over: an exercise left running from the course would keep the engine (and the
        # simulator's visitor) busy with it while the visitor answers.
        self._command("stop_exercise", {"slot": slot})
        cards = []
        for pos in (0, 1):
            ans = rnd.answer_at(pos)
            info = infos.get(ans.exercise) or {}
            cards.append({"letter": "AB"[pos] if q.kind == "which" else "OX"[pos], "label": dict(ans.label),
                          "exercise": ans.exercise, "key": ans.key, "spec": lookup(ans.exercise, ans.key) or {},
                          "name": dict(info.get("name") or {}), "candidate": ans.candidate})
        self._quiz.reset()
        self._quiz.set(active=True, question={"id": q.id, "kind": q.kind, "region": q.region, "text": dict(q.question),
                                              "explain": dict(q.explain), "highlight": list(q.highlight)},
                       answers=cards, correctPosition=rnd.correct_pos, slot=slot,
                       answerSeconds=self.quiz_config.answer_s, index=int(spec.get("index", 0) or 0))
        self._set_active("quiz")
        self._timer.start()
        self._push_quiz()
        _log.info("body quiz: %s (correct %s)", q.id, "AB"[rnd.correct_pos])
        return True

    def _identify(self, on: bool) -> None:
        rnd = self._round
        if on and rnd is not None:
            ok = self._command("start_identify", {"slot": self._quiz_slot, "candidates": list(rnd.candidates)}) >= 0
            self._quiz.set(identifying=ok)
        else:
            self._command("stop_identify", {"slot": None})
            self._quiz.set(identifying=False)

    def _quiz_tick(self, t: float) -> None:
        rnd = self._round
        if rnd is None:
            return
        for phase in rnd.update(t):
            if phase == "ask":
                self._identify(True)
                self._play("go")
            elif phase == "reveal":
                self._identify(False)
                self._play("complete" if rnd.is_correct else "select")
                self._say("games.quiz.correct" if rnd.is_correct else "games.quiz.nice_try")
            elif phase == "done":
                self._finish("quiz", rnd.result())
                return
        self._push_quiz()

    def _push_quiz(self) -> None:
        rnd = self._round
        if rnd is None:
            return
        snap = rnd.snapshot()
        self._quiz.set(phase=snap["phase"], phaseTime=snap["phaseTime"], timeLeft=snap["timeLeft"],
                       meter=snap["meter"], lock=snap["lock"], chosen=snap["chosen"], correct=snap["correct"],
                       via=snap["via"])

    @Slot(int, result=bool)
    def chooseAnswer(self, pos: int) -> bool:  # noqa: N802 - QML API
        """The visitor pointed at answer card ``pos`` (0 = left, 1 = right) by dwell, touch or mouse."""
        rnd = self._round
        if rnd is None or not rnd.choose(int(pos), "cursor"):
            return False
        self._identify(False)
        self._play("complete" if rnd.is_correct else "select")
        self._push_quiz()
        return True

    @Slot(str, int, "QVariant")
    def _on_event(self, kind: str, slot: int, data: Any) -> None:
        if kind != "identify_result" or self._round is None or self._active != "quiz":
            return
        if int(slot) != self._quiz_slot:
            return
        ranking = _plain(data)
        if isinstance(ranking, Mapping):
            self._round.on_identify(ranking, self.now())

    # ================================================================================================= common
    @Slot()
    def _tick(self) -> None:
        if not self._active:
            self._timer.stop()
            return
        t = self.now()
        try:
            if self._active == "wall":
                self._wall_tick(t)
            elif self._active == "quiz":
                self._quiz_tick(t)
        except Exception:  # noqa: BLE001 - a bug in a game must not freeze the kiosk: end the game
            _log.exception("games tick failed; ending %s", self._active)
            self.stop("error")

    def _finish(self, kind: str, result: dict[str, Any]) -> None:
        self._last_result = dict(result)
        self._timer.stop()
        if kind == "wall":
            self._wall.set(active=False)
            self._game = None
        else:
            self._quiz.set(active=False)
            self._round = None
        self._set_active("")
        _log.info("%s finished: %s", kind, {k: v for k, v in result.items() if k != "rounds"})
        (self.wallFinished if kind == "wall" else self.quizFinished).emit(dict(result))
        self.finished.emit(dict(result))

    @Slot()
    @Slot(str)
    def stop(self, reason: str = "") -> None:
        """Abort the running game or quiz (no result signal)."""
        if self._game is not None:
            self._command("stop_exercise", {"slot": None})
            self._game = None
            self._wall.set(active=False)
        if self._round is not None:
            self._identify(False)
            self._round = None
            self._quiz.set(active=False)
        if self._active:
            _log.info("games stopped (%s)", reason or "stop")
        self._set_active("")
        self._timer.stop()

    @property
    def last_result(self) -> dict[str, Any]:
        return dict(self._last_result)

    # ------------------------------------------------------------------ board
    def board(self) -> Any:
        """Today's Pose Wall board (``posekiosk.app.session.board.WallBoard``): the session's, which the database feeds,
        else one of the service's own in memory (no session package, tests)."""
        source = self._board_source
        found = None
        try:
            found = source() if callable(source) and not hasattr(source, "rank_of") else source
        except Exception:  # noqa: BLE001 - the session is optional
            _log.debug("session board unavailable", exc_info=True)
        if found is not None and hasattr(found, "rank_of"):
            return found
        if self._own_board is None:
            from ..session.board import WallBoard

            self._own_board = WallBoard()
        return self._own_board

    def _nick_parts(self, slot: int) -> list[int]:
        """Adjective and animal index of the nickname of the player in ``slot`` (what the board stores)."""
        parts = getattr(self._kiosk, "nick_parts", None) if self._kiosk is not None else None
        try:
            player = self._kiosk.property(f"player{int(slot)}") if self._kiosk is not None else None
            track = int(player.property("trackId")) if player is not None else -1
            return [int(v) for v in parts(track)][:2] if callable(parts) else [0, 0]
        except Exception:  # noqa: BLE001
            return [0, 0]

    def shutdown(self) -> None:
        self.stop("shutdown")
        if Games._instance is self:
            Games._instance = None


__all__ = ["Games", "WallState", "QuizState", "WALL_FIELDS", "QUIZ_FIELDS"]
