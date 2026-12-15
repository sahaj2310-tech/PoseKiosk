"""``Session``: the Qt host of the visitor flow and the QML singleton ``Session`` (docs/APP_CONTRACT.md 7.1).

It owns the :class:`~posekiosk.app.session.flow.VisitorFlow`, the :class:`~posekiosk.app.session.library.Library` and the
:class:`~posekiosk.app.session.records.VisitRecorder`, and plugs them into ``Kiosk``:

* ``Kiosk`` calls the ``flow_*`` hooks synchronously (mode switches, the 20 Hz tick, every frame, events, replies,
  selections, status, presented frames), always on the GUI thread;
* the flow acts through the :class:`FlowHost` methods below (``Kiosk.go``, ``Kiosk.session.set``, engine commands,
  tones and speech, the best-moment skeleton, the games package);
* the library is compiled on a background thread and handed over with a queued signal; data rows are written by the
  data store's own writer thread. Nothing here blocks the GUI thread.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from . import library as libmod
from .flow import FlowConfig, Person, Player, Runner, Snapshot, VisitorFlow
from .records import VisitRecorder

_log = logging.getLogger(__name__)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if v == v and v not in (float("inf"), float("-inf")) else default


#: Visitor-flow fields of the session package that ``Kiosk.session`` (state.SESSION_FIELDS, owned by the core) does
#: not carry: name -> (Qt type, default). QML reads them as ``Session.extra.<name>``; a field the core adds to
#: ``Kiosk.session`` later is written there too.
EXTRA_FIELDS: dict[str, tuple[Any, Any]] = {
    #: Hands-free start (join): progress 0..1 of the one person standing still on the footprints, and their track id.
    "stillProgress": (float, 0.0), "stillTrack": (int, -1),
    #: Course live: no rep or hold progress for flow.STUCK_S - the screen says it is fine to move on.
    "stuck": (bool, False),
    #: Course live: the walk-up course is about to move on by itself (shown with the "stuck" line).
    "movingOn": (bool, False),
    #: The engine's leg plan of the running exercise (start_exercise reply ``legs`` rows, APP_CONTRACT 7.F: {kind,
    #: side, start, goal, seconds, returning, facing_deg, facing_range_deg}); [] until it arrives.
    "legPlan": ("QVariantList", []),
    #: The running exercise turns the visitor between its sides (from legPlan, else the library's compile).
    "turnsHalfway": (bool, False),
}


def _extra_class() -> type:
    from PySide6.QtCore import Property as _P
    from PySide6.QtCore import Signal as _S

    ns: dict[str, Any] = {"__doc__": "Session.extra: see EXTRA_FIELDS."}
    for key, (qt_type, _default) in EXTRA_FIELDS.items():
        sig = _S()
        ns[f"{key}Changed"] = sig
        ns[key] = _P(qt_type, (lambda k: lambda self: self._data[k])(key), notify=sig)
    return type("SessionExtra", (_ExtraBase,), ns)


class _ExtraBase(QObject):
    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._data: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, (_t, v) in EXTRA_FIELDS.items()}

    def get(self, key: str) -> Any:
        return self._data[key]

    def set(self, **values: Any) -> None:
        changed = []
        for key, value in values.items():
            if key in self._data and self._data[key] != value:
                self._data[key] = value
                changed.append(key)
        for key in changed:
            getattr(self, f"{key}Changed").emit()
        if changed:
            self.changed.emit()


SessionExtra = _extra_class()


class Session(QObject):
    """Visitor-flow service (QML singleton ``Session`` of ``Posekiosk.Native``)."""

    libraryChanged = Signal()
    visitChanged = Signal()
    visitStarted = Signal(str, str)
    visitEnded = Signal(str, str)
    _libraryLoaded = Signal(object)  # worker thread -> GUI thread

    def __init__(self, kiosk: Any, link: Any = None, i18n: Any = None, audio: Any = None, config: Any = None,
                 data_root: Path | None = None, project_root: Path | None = None, store: Any = None,
                 games_lookup: Any = None, record: bool = True, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._kiosk = kiosk
        self._link = link
        self._i18n = i18n
        self._audio = audio
        self._config = config
        self._games_lookup = games_lookup
        self._games_connected: Any = None
        self._hello: dict[str, Any] = {}
        self._status: dict[str, Any] = {}
        self._files = libmod.Library()
        self._lib = libmod.Library()
        self._closed = False
        self._extra = SessionExtra(self)
        #: What the engine says about each person beyond Kiosk.people (heading, a raised hand), by track id: the
        #: hands-free start needs it (``_on_link_frame``).
        self._raw_people: dict[int, dict[str, Any]] = {}
        if link is not None and hasattr(link, "frameReceived"):
            link.frameReceived.connect(self._on_link_frame)
        dirs = libmod.env_library_dirs() or libmod.library_dirs(project_root, data_root)
        self._dirs = dirs
        if store is None and record:
            store = self._open_store(data_root)
        self.recorder = VisitRecorder(store, engine_info=self._engine_info)
        self.recorder.load_board_async()
        self.flow = VisitorFlow(self, self._lib, self._read_config(), self.recorder,
                                initial_mode=str(getattr(kiosk, "mode", "attract") or "attract"))
        self._libraryLoaded.connect(self._on_library_loaded)
        self._loading = True
        self._reload_pending = False
        self._loader = threading.Thread(target=self._load_files, name="posekiosk-session-library", daemon=True)
        self._loader.start()
        kiosk.attach_flow(self)

    # ------------------------------------------------------------------ set-up
    def _cfg(self, key: str, default: Any) -> Any:
        if self._config is None:
            return default
        try:
            value = self._config.get(key)
        except Exception:  # noqa: BLE001 - a missing key falls back to the default
            return default
        return default if value is None else value

    def _read_config(self) -> FlowConfig:
        ids = self._cfg("content.default_course_ids", [])
        return FlowConfig(
            idle_timeout_s=float(self._cfg("app.idle_timeout_s", 45.0)),
            survey_enabled=bool(self._cfg("app.survey_enabled", True)),
            duel_rounds=int(self._cfg("content.duel_rounds", 3)),
            adapt_range=bool(self._cfg("scoring.adapt_range", True)),
            difficulty_scale=1.0,
            course_ids=tuple(str(i) for i in ids) if isinstance(ids, (list, tuple)) else (),
        )

    def _open_store(self, data_root: Path | None) -> Any:
        try:
            from ...data import DataStore

            days = self._cfg("data.retention_days", 365)
            retention = float(days) if days and float(days) > 0 else None
            return DataStore(data_root, retention_days=retention,
                             traces_enabled=False)
        except Exception:  # noqa: BLE001 - the kiosk runs without storing rather than not at all
            _log.exception("data store unavailable; visits are not recorded")
            return None

    def _engine_info(self) -> tuple[Any, Any]:
        h, s = self._hello, self._status
        engine = {"engine": h.get("engine") or "posekiosk-engine", "version": h.get("version") or h.get("engine_version"),
                  "simulated": bool(h.get("simulated", False)),
                  "devices": (s.get("devices") if isinstance(s.get("devices"), dict) else None)}
        cam = s.get("camera") if isinstance(s.get("camera"), dict) else {}
        camera = {"device": cam.get("device"), "mode": cam.get("mode")} if cam else None
        return engine, camera

    # ------------------------------------------------------------------ library
    def _load_files(self) -> None:
        t0 = time.perf_counter()
        try:
            lib = libmod.load_library(self._dirs)
        except Exception:  # noqa: BLE001 - never kill the loader thread silently
            _log.exception("exercise library could not be loaded")
            lib = libmod.Library()
        _log.info("library files: %s (%.0f ms)", libmod.describe(lib), (time.perf_counter() - t0) * 1000)
        for problem in lib.problems[:20]:
            _log.info("library: %s", problem)
        if not self._closed:
            self._libraryLoaded.emit(lib)

    @Slot(object)
    def _on_library_loaded(self, lib: Any) -> None:
        self._loading = False
        self._files = lib
        self._rebuild_library()
        if self._reload_pending:  # files changed again while that scan ran
            self._reload_pending = False
            self.reload()

    @Slot()
    def reload(self) -> None:
        """Rescan the exercise files and ``courses.json`` in the background (a saved studio exercise, edited courses,
        exercises switched on or off). ``Kiosk.command("reload_library")`` triggers it for every package; unchanged
        files come from the compile cache, so a rescan costs a few milliseconds per changed file."""
        if self._closed:
            return
        if self._loading:
            self._reload_pending = True
            return
        self._loading = True
        self._loader = threading.Thread(target=self._load_files, name="posekiosk-session-library", daemon=True)
        self._loader.start()

    def _rebuild_library(self) -> None:
        lib = libmod.merge(self._files, self._hello)
        self._lib = lib
        self.flow.set_library(lib)
        setter = getattr(self._kiosk, "set_exercises", None)
        if callable(setter):
            setter(lib.to_list())
        _log.info("library in use: %s", libmod.describe(lib))
        self.libraryChanged.emit()

    # ------------------------------------------------------------------ Kiosk hooks (GUI thread)
    def flow_start(self, mode: str) -> None:
        self.flow._initial = mode
        self.flow.start(self._now())

    def flow_enter(self, mode: str) -> None:
        was = self.recorder.visit_id
        self.flow.enter(mode, self._now())
        self._visit_signals(was)

    def flow_exit(self, mode: str) -> None:
        self.flow.exit(mode, self._now())

    def flow_tick(self) -> None:
        was = self.recorder.visit_id
        self.flow.tick(self._now())
        self.recorder.poll()
        self._visit_signals(was)

    def flow_frame(self) -> None:
        self.flow.observe(self._snapshot())

    def flow_event(self, kind: str, slot: int, data: Any) -> None:
        self.flow.event(kind, slot, data if isinstance(data, dict) else {}, self._now())

    def flow_reply(self, msg_id: int, ok: bool, data: Any) -> None:
        self.flow.reply(msg_id, ok, data)

    def flow_choose(self, name: str, slot: int = -1) -> None:
        was = self.recorder.visit_id
        self.flow.choose(str(name), int(slot))
        self._visit_signals(was)

    def flow_hello(self, fields: dict[str, Any]) -> None:
        self._hello = dict(fields)
        self.flow.set_hello(fields)
        self._rebuild_library()

    def flow_status(self, fields: dict[str, Any]) -> None:
        self._status = dict(fields)
        self.recorder.status(fields)

    def flow_presented(self, latency_ms: float) -> None:
        """A frame's result reached the screen (frame swap) ``latency_ms`` after the frame arrived: the KPI."""
        self.recorder.presented(latency_ms)

    def flow_handover(self, latency_ms: float) -> None:
        """The GUI took a frame's result ``latency_ms`` after the frame arrived (the earlier measure, kept alongside)."""
        self.recorder.handover(latency_ms)

    def flow_latency_excluded(self) -> None:
        """An engine start-up frame (``warmup``): left out of both latency figures, counted."""
        self.recorder.latency_excluded()

    def flow_reload_library(self) -> None:
        """``Kiosk.command("reload_library")`` was sent (studio save, admin courses / library): rescan the files."""
        self.reload()

    def shutdown(self) -> None:
        """Close the open visit and the data store (``Kiosk.shutdown`` calls this)."""
        if self._closed:
            return
        self._closed = True
        games = self._games_connected
        if games is not None:
            for name, slot in (("quizFinished", self._on_quiz_finished), ("wallFinished", self._on_wall_finished)):
                try:
                    getattr(games, name).disconnect(slot)
                except (AttributeError, RuntimeError, TypeError):
                    pass
        self.recorder.close(2.0)

    def _visit_signals(self, before: str) -> None:
        after = self.recorder.visit_id
        if after == before:
            return
        if before:
            self.visitEnded.emit(before, "")
        if after:
            self.visitStarted.emit(after, self.flow.visit_mode)
        self.visitChanged.emit()

    def _now(self) -> float:
        now = getattr(self._kiosk, "now", None)
        return float(now()) if callable(now) else time.monotonic()

    @Slot(object, object)
    def _on_link_frame(self, fields: Any, _arrays: Any) -> None:
        """Keep each person's heading and raised hand from the engine's frame (not in ``Kiosk.people``)."""
        raw: dict[int, dict[str, Any]] = {}
        people = fields.get("people") if isinstance(fields, dict) else None
        for p in people if isinstance(people, list) else []:
            if not isinstance(p, dict):
                continue
            try:
                tid = int(p.get("track_id", -1))
            except (TypeError, ValueError):
                continue
            heading = p.get("heading")
            hc = p.get("hand_cursor")
            hand = False
            if isinstance(hc, dict):
                if "active" in hc:
                    hand = bool(hc.get("active"))
                for side in ("l", "r"):
                    v = hc.get(side)
                    if isinstance(v, (list, tuple)) and len(v) >= 3 and bool(v[2]):
                        hand = True
            raw[tid] = {"heading": _f(heading) if heading is not None else None, "hand": hand}
        self._raw_people = raw

    def _snapshot(self) -> Snapshot:
        k = self._kiosk
        now = self._now()
        people = []
        raw = self._raw_people
        for p in getattr(k, "_people", []):
            tid = int(p.get("trackId", -1))
            extra = raw.get(tid, {})
            people.append(Person(track_id=tid, slot=int(p.get("slot", -1)),
                                 engaged=bool(p.get("engaged")), in_zone=bool(p.get("inZone")), x=_f(p.get("x")),
                                 z=_f(p.get("z"), -2.5), join=_f(p.get("joinProgress")),
                                 heading=extra.get("heading"), hand_up=bool(extra.get("hand", False))))
        z_of = {int(p.get("trackId", -1)): _f(p.get("z"), -2.5) for p in getattr(k, "_people", [])}
        players = {}
        for slot in getattr(k, "_player_slots", ()):
            ps = k._players[slot]
            r = ps._bbox
            players[slot] = Player(slot=slot, track_id=int(ps._track_id), in_zone=bool(ps._in_zone),
                                   stature=_f(ps._stature), quality=_f(ps._quality, 1.0),
                                   bbox=(r.x(), r.y(), r.width(), r.height()), cursor=bool(ps._cursor_active),
                                   z=z_of.get(int(ps._track_id), -2.5), proportions=getattr(ps, "proportions", None),
                                   evidence=_f(getattr(ps, "_body_evidence", -1.0), -1.0))
        runners = {}
        for slot in getattr(k, "_runner_slots", ()):
            rs = k._runners[slot]
            runners[slot] = Runner(slot=slot, exercise_id=rs._exercise_id, kind=rs._kind, side=rs._side, leg=rs._leg,
                                   score=rs._score, score_abs=rs._score_abs, can_see=rs._can_see,
                                   coverage=rs._coverage, done=rs._done, in_pose=rs._in_pose, reps=rs._reps,
                                   hold_s=_f(getattr(rs, "_hold_s", 0.0)))
        zone = dict(getattr(k, "_zone", {}) or {}) or {"xMin": -1.0, "xMax": 1.0, "zMin": -3.5, "zMax": -1.5}
        return Snapshot(t=now, people=people, players=players, runners=runners,
                        image=(int(getattr(k, "_source_w", 0)), int(getattr(k, "_source_h", 0))), zone=zone)

    # ------------------------------------------------------------------ FlowHost
    def send(self, cmd: str, args: dict[str, Any]) -> int:
        return int(self._kiosk.command(cmd, args))

    def go(self, mode: str) -> None:
        self._kiosk.go(mode)

    def set(self, **fields: Any) -> None:
        """Publish flow fields: ``Kiosk.session`` takes the ones it has (state.SESSION_FIELDS), ``Session.extra`` the
        session package's own (EXTRA_FIELDS; written to both when the core carries one too)."""
        from ..state import SESSION_FIELDS

        core = {k: v for k, v in fields.items() if k in SESSION_FIELDS}
        extra = {k: v for k, v in fields.items() if k in EXTRA_FIELDS}
        unknown = [k for k in fields if k not in SESSION_FIELDS and k not in EXTRA_FIELDS]
        if unknown:
            raise KeyError(", ".join(unknown))
        if core:
            self._kiosk.session.set(**core)
        if extra:
            self._extra.set(**extra)

    def play(self, tone: str) -> None:
        if self._audio is not None:
            self._audio.play(tone)

    def say(self, key: str, args: dict[str, Any] | None = None) -> None:
        if self._audio is not None:
            try:
                self._audio.say(key, args or {})
            except TypeError:
                self._audio.say(key)

    def language(self) -> str:
        return str(getattr(self._i18n, "language", "ko")) if self._i18n is not None else "ko"

    def toggle_language(self) -> None:
        if self._i18n is not None:
            self._i18n.setLanguage(self._i18n.otherLanguage())

    def nickname(self, slot: int) -> str:
        try:
            return str(self._kiosk._players[slot]._nickname)
        except (AttributeError, IndexError):
            return ""

    def nick_parts(self, slot: int) -> list[int]:
        try:
            tid = int(self._kiosk._players[slot]._track_id)
        except (AttributeError, IndexError):
            tid = -1
        parts = getattr(self._kiosk, "nick_parts", None)
        if callable(parts):
            return list(parts(tid))
        return [0, 0] if tid < 0 else [(tid * 7 + 3) % 12, (tid * 5 + 1) % 12]

    def best(self, action: str) -> None:
        fn = getattr(self._kiosk, f"best_{action}", None)
        if callable(fn):
            fn()

    def games(self) -> Any:
        games = self._games_lookup() if callable(self._games_lookup) else None
        if games is not None and games is not self._games_connected:
            self._connect_games(games)
        return _GamesAdapter(games) if games is not None else None

    def _connect_games(self, games: Any) -> None:
        self._games_connected = games
        for name, slot in (("quizFinished", self._on_quiz_finished), ("wallFinished", self._on_wall_finished)):
            sig = getattr(games, name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(slot)
                except (RuntimeError, TypeError):
                    _log.warning("Games.%s could not be connected", name)

    @Slot("QVariantMap")
    def _on_quiz_finished(self, result: Any) -> None:
        if hasattr(result, "toVariant"):
            result = result.toVariant()
        self.flow.quiz_finished(result if isinstance(result, dict) else {})

    @Slot("QVariantMap")
    def _on_wall_finished(self, result: Any) -> None:
        if hasattr(result, "toVariant"):
            result = result.toVariant()
        self.flow.wall_finished(result if isinstance(result, dict) else {})

    # ------------------------------------------------------------------ QML API
    def _get_library(self) -> list[dict[str, Any]]:
        return self._lib.to_list()

    def _get_courses(self) -> list[dict[str, Any]]:
        return [c.to_dict(self._lib) for c in self._lib.courses]

    library = Property("QVariantList", _get_library, notify=libraryChanged)
    courses = Property("QVariantList", _get_courses, notify=libraryChanged)
    duelPool = Property("QVariantList", lambda s: s._lib.pool("duel"), notify=libraryChanged)
    wallPool = Property("QVariantList", lambda s: s._lib.pool("wall"), notify=libraryChanged)
    visitId = Property(str, lambda s: s.recorder.visit_id, notify=visitChanged)
    #: The session package's own flow fields (EXTRA_FIELDS), one notify signal each: ``Session.extra.stuck`` ...
    extra = Property(QObject, lambda s: s._extra, constant=True)

    @property
    def lib(self) -> libmod.Library:
        return self._lib

    @Slot(str)
    def choose(self, name: str) -> None:
        self._kiosk.choose(name)

    @Slot()
    def quit(self) -> None:
        self._kiosk.choose("quit")

    @Slot()
    def skip(self) -> None:
        self._kiosk.choose("skip")

    @Slot(int, result=bool)
    def engage(self, track_id: int) -> bool:
        return self.flow.engage(int(track_id))

    @Slot(str, result="QVariantMap")
    def exerciseInfo(self, exercise_id: str) -> dict[str, Any]:  # noqa: N802 - QML API
        return dict(self._lib.info(str(exercise_id)))


#: The quiz plays on its own screen (mode ``quiz``, created by the games package - APP_CONTRACT 7). Without that screen
#: the course goes on without quizzes instead of sending the visitor to an empty page.
QUIZ_SCREEN = Path(__file__).resolve().parents[1] / "qml" / "screens" / "QuizScreen.qml"
_quiz_screen_missing_logged = False


class _GamesAdapter:
    """The games singleton seen through the flow's snake_case calls (``startQuiz`` -> ``start_quiz``)."""

    def __init__(self, games: Any, quiz_screen: Path | None = QUIZ_SCREEN) -> None:
        global _quiz_screen_missing_logged
        self._g = games
        for qml, py in (("startQuiz", "start_quiz"), ("startWall", "start_wall"), ("stop", "stop")):
            fn = getattr(games, qml, None) or getattr(games, py, None)
            if not callable(fn):
                continue
            if py == "start_quiz" and quiz_screen is not None and not quiz_screen.is_file():
                if not _quiz_screen_missing_logged:
                    _quiz_screen_missing_logged = True
                    _log.info("no %s: courses run without the body quiz", quiz_screen.name)
                continue
            setattr(self, py, fn)


__all__ = ["Session"]
