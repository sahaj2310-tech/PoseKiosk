"""The ``Admin`` singleton (QML ``Posekiosk.Native 1.0``): entry, navigation and the wiring of the admin pages.

* **Entry and security.** ``Kiosk.go("admin")`` (wordmark held for 3 s, ``Ctrl+Shift+A``) shows the PIN pad
  (:mod:`.pin`); a right PIN opens the area, the factory PIN must be changed first, wrong PINs lock the entry for a
  growing time that survives restarts (:mod:`posekiosk.core.security`). Leaving the area always returns to ``attract``.
  The area closes itself after ``app.admin_idle_timeout_s`` without input (60 s on the PIN pad), and it stays open
  across a visit to the Pose Studio (mode ``studio``).
* **Engine.** Commands go out through ``Kiosk.command`` and their replies are routed back by id; engine status, hello,
  log messages and events come from the link / Kiosk signals (APP_CONTRACT 7).
* **Mouse cursor and kiosk mode.** The kiosk hides the mouse pointer for visitors; the admin area shows it again.
  "Stop kiosk mode" turns the full-screen, always-on-top window into an ordinary window (to reach the desktop for
  maintenance); "Start kiosk mode" restores it and returns to the visitor experience.
* **Exit to desktop** quits the application with exit code 0, which tells the supervisor to stop the kiosk.
* **Unsaved drafts are never lost silently.** The Courses and Play-zone pages edit drafts. Changing the page, locking,
  leaving or opening the Pose Studio while a draft has unsaved changes asks first (``pending``: the QML shows the
  question with Save, Discard and Cancel and answers through :meth:`Admin.resolvePending`). Entering a page whose
  draft is dirty does not reload it. The idle close does not ask: it keeps the drafts in memory (the navigation marks
  their pages "not saved"), and with unsaved changes in the Pose Studio it waits up to ``STUDIO_DIRTY_IDLE_S`` and
  then keeps a recovery copy of the exercise (:meth:`StudioController.saveRecovery`).

Nothing here blocks the GUI thread; slow work goes through :class:`~.qtstate.Jobs`.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QCoreApplication, QEvent, QObject, Qt, QTimer, Signal, Slot

from .models import (
    CameraPage,
    CoursesPage,
    DashModel,
    DataPage,
    DiagPage,
    LibraryPage,
    PinModel,
    SettingsPage,
    ZonePage,
)
from .pin import PinFlow, default_auth_factory
from .qtstate import Jobs, state_class
from .zone import Zone

_log = logging.getLogger(__name__)

PAGES: tuple[str, ...] = ("dashboard", "camera", "zone", "library", "courses", "settings", "data", "diagnostics")
ADMIN_MODES = ("admin", "studio")
PIN_IDLE_S = 60.0  #: the PIN pad goes back to the visitors after this long without input
IDLE_WARN_S = 15.0  #: the "closing soon" notice appears this long before the admin area closes
STUDIO_DIRTY_IDLE_S = 600.0  #: with unsaved Pose Studio changes the idle close waits this long (at least)
TODAY_REFRESH_S = 30.0
DRAFT_PAGES = ("courses", "zone")  #: pages that edit a draft (saved only when the administrator says so)
PENDING_ACTIONS = ("page", "lock", "leave", "studio", "kiosk")
NO_ARG = "@none"  #: openStudio() without an exercise (the caller has told the studio what to open)
INPUT_EVENTS = {
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseMove, QEvent.Type.Wheel,
    QEvent.Type.KeyPress, QEvent.Type.TouchBegin, QEvent.Type.TouchUpdate, QEvent.Type.TabletPress,
}

AdminState = state_class("AdminState", {
    "unlocked": (bool, False), "page": (str, "dashboard"), "kioskMode": (bool, True), "previewWindow": (bool, False),
    "engine": ("QVariantMap", {}), "idleLeft": (int, -1), "studioAvailable": (bool, False), "open": (bool, False),
    "canExit": (bool, True),
    # an action waiting for the answer to "save the unsaved changes?": {action, arg, drafts: [page, ...]} or {}
    "pending": ("QVariantMap", {}),
})


class _Activity(QObject):
    """Window event filter: any mouse, key or touch input counts as administrator activity."""

    def __init__(self, admin: Admin) -> None:
        super().__init__(admin)
        self._admin = admin
        self._last = 0.0

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() in INPUT_EVENTS:
            now = time.monotonic()
            if now - self._last > 0.25:
                self._last = now
                self._admin.touch()
        return False


class Admin(AdminState):  # type: ignore[misc,valid-type]
    """Root object of the administrator area; see the module docstring."""

    toast = Signal(str, "QVariantMap", str)  #: catalogue key, arguments, tone (info | success | warn | error)

    def __init__(self, ctx: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx
        self._kiosk = ctx.kiosk
        self._link = ctx.link
        self._i18n = ctx.i18n
        self._audio = ctx.audio
        self.config = ctx.config
        self.paths = ctx.paths
        self.jobs = Jobs(self)
        self._replies: dict[int, Any] = {}
        self._hello: dict[str, Any] = {}
        self._camera_model: dict[str, Any] = {}
        self._store: Any = None
        self._own_store = False
        self._unsupported: set[str] = set()
        self._last_input = time.monotonic()
        self._last_today = 0.0
        self._last_people = 0.0
        self._cursor_pushed = False
        self._filter_on: Any = None
        self._activity = _Activity(self)
        self._closed = False
        self._idle_limit = float(self._cfg("app.admin_idle_timeout_s", 180.0))
        lock_file = self.paths.admin_lock_file if self.paths is not None else None
        self.pin_flow = PinFlow(default_auth_factory(self.config, lock_file))
        self._pin = PinModel(self, self.pin_flow, self._on_unlocked, self)
        self._dash = DashModel(self, self)
        self._camera = CameraPage(self, self)
        self._zone = ZonePage(self, self._camera, self)
        self._courses = CoursesPage(self, self)
        self._library = LibraryPage(self, self._courses, self)
        self._settings = SettingsPage(self, self)
        self._datapage = DataPage(self, self)
        self._diag = DiagPage(self, self)
        self._library.itemsChanged.connect(self._on_library_items)
        self.set(previewWindow=self._is_preview(), kioskMode=not self._is_preview())
        self._ticker = QTimer(self)
        self._ticker.setInterval(1000)
        self._ticker.timeout.connect(self._tick)
        self._connect()

    # ------------------------------------------------------------------ child models
    pin = Property(QObject, lambda s: s._pin, constant=True)
    dash = Property(QObject, lambda s: s._dash, constant=True)
    camera = Property(QObject, lambda s: s._camera, constant=True)
    zone = Property(QObject, lambda s: s._zone, constant=True)
    library = Property(QObject, lambda s: s._library, constant=True)
    courses = Property(QObject, lambda s: s._courses, constant=True)
    settings = Property(QObject, lambda s: s._settings, constant=True)
    data = Property(QObject, lambda s: s._datapage, constant=True)
    diag = Property(QObject, lambda s: s._diag, constant=True)

    @property
    def page_models(self) -> dict[str, QObject]:
        return {"pin": self._pin, "dash": self._dash, "camera": self._camera, "zone": self._zone,
                "library": self._library, "courses": self._courses, "settings": self._settings, "data": self._datapage,
                "diag": self._diag}

    # ------------------------------------------------------------------ wiring
    def _connect(self) -> None:
        k = self._kiosk
        k.modeChanged.connect(self._on_mode)
        k.commandReplied.connect(self._on_reply)
        k.eventRaised.connect(self._on_event)
        k.engineConnectedChanged.connect(self._on_connected)
        k.peopleChanged.connect(self._on_people_changed)
        if self._link is not None:
            self._link.helloReceived.connect(self._on_hello)
            self._link.statusReceived.connect(self._on_status)
            self._link.logReceived.connect(self._on_log)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)
        self._on_connected()

    # ------------------------------------------------------------------ hub API used by the page models
    def send(self, name: str, args: dict[str, Any], on_reply: Any = None) -> int:
        """Send an engine command through ``Kiosk.command``; ``on_reply(ok, data)`` gets the answer. Returns the id
        (-1 when the engine is not connected; ``on_reply`` is then called at once with ``ok=False``)."""
        msg_id = -1
        try:
            msg_id = int(self._kiosk.command(name, args))
        except Exception:  # noqa: BLE001
            _log.exception("command %s could not be sent", name)
        if msg_id < 0:
            if on_reply is not None:
                on_reply(False, {"error": "not connected"})
            return -1
        if on_reply is not None:
            self._replies[msg_id] = on_reply
        return msg_id

    def notify(self, key: str, args: dict[str, Any] | None = None, tone: str = "info") -> None:
        self.toast.emit(key, dict(args or {}), tone)

    def store(self) -> Any:
        """The application's data store: ``ctx.store``, else the visitor session's (one writer per database, see
        posekiosk.data.store), else one of our own, created on first use and closed on shutdown."""
        if self._store is None:
            existing = getattr(self._ctx, "store", None)
            if existing is None:
                recorder = getattr(getattr(self._ctx, "session", None), "recorder", None)
                existing = getattr(recorder, "store", None)
            if existing is not None:
                self._store = existing
            elif self.paths is not None:
                try:
                    from ...data import DataStore

                    self._store = DataStore(self.paths.data_root)
                    self._own_store = True
                    try:
                        self._ctx.store = self._store
                    except AttributeError:
                        pass
                except Exception:  # noqa: BLE001 - the data pages say "no data store"
                    _log.exception("data store unavailable")
                    self._store = None
        return self._store

    def hello(self) -> dict[str, Any]:
        return dict(self._hello)

    def wall_board(self) -> Any:
        """Today's Pose Wall board of the visitor session (``posekiosk.app.session.board.WallBoard``, fed by the
        database), or None without the session package."""
        recorder = getattr(getattr(self._ctx, "session", None), "recorder", None)
        return getattr(recorder, "board", None)

    def engine_library(self) -> list[dict[str, Any]]:
        lib = list(self._kiosk.exercises or [])
        if not lib:
            raw = self._hello.get("library") or self._hello.get("exercises") or []
            lib = [dict(e) for e in raw if isinstance(e, dict)]
        return lib

    def tr(self, key: str, args: dict[str, Any] | None = None, language: str | None = None) -> str:
        if self._i18n is None:
            return key
        if language:
            return str(self._i18n.tl(language, key, args or {}))
        return str(self._i18n.t(key, args or {}))

    def kiosk_people(self) -> list[dict[str, Any]]:
        return list(self._kiosk.people or [])

    def camera_model(self) -> dict[str, Any] | None:
        return dict(self._camera_model) if self._camera_model else None

    def set_kiosk_zone(self, zone: dict[str, float]) -> None:
        """Tell the visitor screens (``Kiosk.zone``) about the new zone right away."""
        setter = getattr(self._kiosk, "set_zone", None) or getattr(self._kiosk, "setZone", None)
        if callable(setter):
            setter(zone)
            return
        try:
            self._kiosk._zone = dict(zone)  # noqa: SLF001 - Kiosk has no public setter (APP_CONTRACT 7 note)
            self._kiosk.zoneChanged.emit()
        except Exception:  # noqa: BLE001
            _log.debug("Kiosk.zone could not be updated", exc_info=True)

    def config_changed(self, key: str, value: Any, on_reply: Any = None) -> None:
        """A setting was saved: apply what can be applied at once and tell the engine (``set_config``, APP_CONTRACT
        7.E); ``on_reply(ok, data)`` hears whether the engine applied it."""
        audio = self._audio
        muted_by_option = bool(getattr(getattr(self._ctx, "opt", None), "mute", False))
        if audio is not None:
            if key == "audio.effects" and not muted_by_option:
                audio.muted = not bool(value)
            elif key == "audio.speech" and hasattr(audio, "_speech_enabled"):
                audio._speech_enabled = bool(value)  # noqa: SLF001 - Audio has no setter for it
            elif key in ("audio.volume.master", "audio.volume.effects", "audio.volume.speech"):
                from ..audio import volumes_from_config

                effects, speech = volumes_from_config(self._cfg)
                if hasattr(audio, "set_volumes"):
                    audio.set_volumes(effects=effects, speech=speech)
                elif hasattr(audio, "_volume"):
                    audio._volume = effects  # noqa: SLF001 - an Audio from before set_volumes
        if key == "app.admin_idle_timeout_s":
            self._idle_limit = float(value)
        if key == "display.contrast":
            shell = getattr(self._ctx, "shell", None)
            if shell is not None and hasattr(shell, "setContrast"):
                try:
                    shell.setContrast(str(value))  # the visitor screens follow at once (Theme reads Shell.contrast)
                except Exception:  # noqa: BLE001 - a display preference never breaks saving a setting
                    _log.debug("Shell.setContrast failed", exc_info=True)
        if key == "display.fit_mode":
            fit = getattr(self._ctx, "display_fit", None)
            if fit is not None and hasattr(fit, "apply_mode"):
                try:
                    fit.apply_mode(str(value))  # turns / re-flows the kiosk canvas now and remembers this screen
                except Exception:  # noqa: BLE001 - a display preference never breaks saving a setting
                    _log.debug("display fit not applied", exc_info=True)
        if "set_config" in self._unsupported:
            if on_reply is not None:
                on_reply(False, {"error": "set_config is not supported by this engine"})
            return

        def reply(ok: bool, data: Any) -> None:
            if not ok and "unknown command" in str((data or {}).get("error", "")):
                self._unsupported.add("set_config")
            if on_reply is not None:
                on_reply(ok, data)

        self.send("set_config", {"path": key, "value": value}, reply)

    # ------------------------------------------------------------------ unsaved drafts
    def dirty_drafts(self) -> list[str]:
        """Pages whose draft has unsaved changes (``courses``, ``zone``)."""
        out = []
        if self._courses.get("dirty"):
            out.append("courses")
        if self._zone.get("dirty"):
            out.append("zone")
        return out

    def _guard(self, action: str, arg: str = "") -> bool:
        """True when `action` may run now; else the question is asked (``pending``) and the action waits for it."""
        if not self.get("unlocked"):
            return True
        drafts = self.dirty_drafts()
        if not drafts:
            return True
        self.touch()
        self.set(pending={"action": action, "arg": str(arg or ""), "drafts": drafts})
        return False

    @Slot(str)
    def resolvePending(self, choice: str) -> None:  # noqa: N802
        """The answer to the pending question: ``save`` (save every dirty draft, then go on; a draft that cannot be
        saved stops here and says why), ``discard`` (reload the drafts from what is saved, then go on) or ``cancel``
        (stay)."""
        pending = dict(self.get("pending") or {})
        self.set(pending={})
        if not pending or choice not in ("save", "discard") or not self.get("unlocked"):
            return
        self.touch()
        if choice == "save":
            if self._courses.get("dirty"):
                self._courses.save()
                if self._courses.get("dirty"):
                    return
            if self._zone.get("dirty"):
                self._zone.apply()
                if self._zone.get("dirty"):
                    return
        else:
            if self._courses.get("dirty"):
                self._courses.reload()
            if self._zone.get("dirty"):
                self._zone.revert()
        self._perform(str(pending.get("action", "")), str(pending.get("arg", "")))

    def _perform(self, action: str, arg: str) -> None:
        if action == "page":
            self._set_page_now(arg)
        elif action == "lock":
            self._lock_now()
        elif action == "leave":
            self._leave_now()
        elif action == "studio":
            self._open_studio_now(arg)
        elif action == "kiosk":
            self._start_kiosk_now()

    # ------------------------------------------------------------------ QML slots
    @Slot(str)
    def setPage(self, name: str) -> None:  # noqa: N802
        if name not in PAGES or not self.get("unlocked"):
            return
        self.touch()
        if name != self.get("page") and not self._guard("page", name):
            return
        self._set_page_now(name)

    def _set_page_now(self, name: str) -> None:
        if name != self.get("page"):
            self.set(page=name)
        self._load_page(name)

    @Slot()
    def touch(self) -> None:
        self._last_input = time.monotonic()
        if self.get("idleLeft") >= 0:
            self.set(idleLeft=-1)

    @Slot()
    def leave(self) -> None:
        """Close the admin area and return to the visitor experience (asks first about unsaved drafts)."""
        if self._guard("leave"):
            self._leave_now()

    def _leave_now(self) -> None:
        self.set(pending={})
        self._close()
        if self._kiosk.mode in ADMIN_MODES:
            self._kiosk.go("attract")

    @Slot()
    def lock(self) -> None:
        """Lock without leaving (the PIN pad comes back; asks first about unsaved drafts)."""
        if self.get("unlocked") and self._guard("lock"):
            self._lock_now()

    def _lock_now(self) -> None:
        if self.get("unlocked"):
            self.set(pending={})
            self._close(keep_open=True)
            self.pin_flow.open()
            self._pin.sync()

    @Slot(bool)
    def setKioskMode(self, on: bool) -> None:  # noqa: N802
        if self._is_preview():
            self.set(kioskMode=False)
            return
        self._window_mode(bool(on))
        self.set(kioskMode=bool(on))

    @Slot()
    def startKiosk(self) -> None:  # noqa: N802
        """Back to the visitor experience in full-screen kiosk mode."""
        if self._guard("kiosk"):
            self._start_kiosk_now()

    def _start_kiosk_now(self) -> None:
        if not self._is_preview():
            self._window_mode(True)
            self.set(kioskMode=True)
        self._leave_now()

    @Slot()
    @Slot(str)
    def openStudio(self, exercise_id: str | None = None) -> None:  # noqa: N802
        """Switch to the Pose Studio. ``openStudio(id)`` also tells ``Studio`` what to open (``""``: the start sheet);
        without an argument the caller has done so (APP_CONTRACT 7). Asks first about unsaved drafts. The area
        stays unlocked."""
        if not self.get("unlocked"):
            return
        if not self._studio_available():
            self.notify("admin.lib.msg.no_studio", {}, "warn")
            return
        arg = NO_ARG if exercise_id is None else str(exercise_id)
        if self._guard("studio", arg):
            self._open_studio_now(arg)

    def _open_studio_now(self, arg: str = NO_ARG) -> None:
        if not self.get("unlocked"):
            return
        self.touch()
        studio = getattr(self._ctx, "studio", None)
        if arg != NO_ARG and studio is not None and hasattr(studio, "open"):
            studio.open(arg)  # (switches the mode itself)
        if self._kiosk.mode != "studio":
            self._kiosk.go("studio")

    @Slot()
    def exitToDesktop(self) -> None:  # noqa: N802
        """Quit the application with exit code 0 (the supervisor then stops the kiosk)."""
        if not self.get("unlocked"):
            return
        _log.warning("administrator chose 'exit to desktop': the application quits with exit code 0")
        self._diag.recordStop()
        self._close()
        QTimer.singleShot(250, self._exit_to_desktop_now)

    def _exit_to_desktop_now(self) -> None:
        # The one planned exit with code 0 (posekiosk.supervisor: EXIT_STOP stops the kiosk); every other end of the
        # event loop with 0 is mapped to EXIT_UNEXPECTED_QUIT by AppContext.exit_status and restarts the app.
        request = getattr(self._ctx, "request_exit", None)
        if callable(request):
            request(0, "administrator: exit to desktop")
        else:
            QCoreApplication.exit(0)

    @Slot(str)
    def setLanguage(self, code: str) -> None:  # noqa: N802
        self._kiosk.setLanguage(code)

    # ------------------------------------------------------------------ mode changes
    @Slot()
    def _on_mode(self) -> None:
        mode = self._kiosk.mode
        if mode == "admin":
            self._open()
        elif mode == "studio":
            if self.get("unlocked"):
                self._grant(True)
            else:
                # The Pose Studio (its photo picker reads the administrator's folders) is reached only through the PIN:
                # the admin area's own buttons check it, and so does this - any other way in leads to the PIN pad.
                _log.warning("the Pose Studio was opened while the admin area is locked: back to the PIN pad")
                self._open()
                QTimer.singleShot(0, self._studio_needs_pin)
        elif self.get("open"):
            self._close()

    def _studio_needs_pin(self) -> None:
        if self._kiosk.mode == "studio" and not self.get("unlocked"):  # (after the mode switch has finished)
            self._kiosk.go("admin")

    def _open(self) -> None:
        first = not self.get("open")
        self.set(open=True, studioAvailable=self._studio_available())
        self.touch()
        self._show_cursor(True)
        self._install_filter(True)
        if not self._ticker.isActive():
            self._ticker.start()
        if self.get("unlocked"):
            self._grant(True)
            self._load_page(self.get("page"))
        elif first or self.pin_flow.view.stage not in ("enter", "locked", "checking"):
            self.pin_flow.open()
            self._pin.sync()

    def _close(self, keep_open: bool = False) -> None:
        if self._diag.recording_active:
            self._diag.recordStop()
        if self._camera.wiz.stage in ("starting", "collecting"):
            self._camera.calibCancel()
        was = self.get("unlocked")
        self.pin_flow.lock()
        self._pin.sync()
        self.set(unlocked=False, idleLeft=-1, pending={})
        if was:
            _log.info("admin area closed")
        self._grant(False)
        if keep_open:
            return
        self.set(open=False)
        self._ticker.stop()
        self._install_filter(False)
        self._show_cursor(False)
        if not self._is_preview() and not self.get("kioskMode"):
            self._window_mode(True)
            self.set(kioskMode=True)

    def _on_unlocked(self) -> None:
        if self.get("unlocked"):
            return
        _log.info("admin area opened")
        self.set(unlocked=True, page=self.get("page") or "dashboard")
        self._grant(True)
        self.touch()
        self._settings.refresh()
        self._diag.refresh()
        self._load_page(self.get("page"))

    def _grant(self, unlocked: bool) -> None:
        """Keep ``Kiosk.adminUnlocked`` in step with the admin area (other packages read it, e.g. the studio)."""
        k = self._kiosk
        if bool(k.adminUnlocked) == unlocked:
            return
        if not unlocked:
            k.adminLock()
            return
        setter = getattr(k, "set_admin_unlocked", None)
        if callable(setter):
            setter(True)
            return
        try:
            k._admin_unlocked = True  # noqa: SLF001 - see APP_CONTRACT 7 (admin package owns the PIN check)
            k.adminChanged.emit()
        except Exception:  # noqa: BLE001
            _log.debug("Kiosk.adminUnlocked could not be set", exc_info=True)

    def _load_page(self, name: str) -> None:
        if not self.get("unlocked"):
            return
        if name == "dashboard":
            self._dash.refresh()
            self._last_today = time.monotonic()
        elif name == "camera":
            self._camera._read_config()  # noqa: SLF001
        elif name == "zone":
            self._on_people(force=True)
        elif name == "library":
            if not self._courses.get("loaded"):
                self._courses.reload()
            self._library.refresh()
        elif name == "courses":
            if not self._courses.get("dirty"):  # an unsaved draft is never thrown away by coming back to it
                self._courses.reload()
            if not self._library.get("items"):
                self._library.refresh()
        elif name == "settings":
            self._settings.refresh()
        elif name == "data":
            self._datapage.refresh()
        elif name == "diagnostics":
            self._diag.refresh()

    # ------------------------------------------------------------------ engine signals
    @Slot(int, bool, "QVariant")
    def _on_reply(self, msg_id: int, ok: bool, data: Any) -> None:
        handler = self._replies.pop(int(msg_id), None)
        if handler is None:
            return
        if hasattr(data, "toVariant"):
            data = data.toVariant()
        try:
            handler(bool(ok), data if isinstance(data, dict) else {})
        except Exception:  # noqa: BLE001
            _log.exception("handling the reply to command %d failed", msg_id)

    @Slot(str, int, "QVariant")
    def _on_event(self, kind: str, slot: int, data: Any) -> None:
        if not (kind.startswith("calibration_") or kind == "recording_stopped"):
            return
        if hasattr(data, "toVariant"):
            data = data.toVariant()
        data = data if isinstance(data, dict) else {}
        if kind == "recording_stopped":
            self._diag.on_recording_stopped(data)
        else:
            self._camera.on_event(kind, data)

    @Slot(object)
    def _on_hello(self, fields: dict[str, Any]) -> None:
        self._hello = dict(fields)
        camera = fields.get("camera")
        if isinstance(camera, dict) and camera:
            self._camera_model = dict(camera)
            self._camera.set_camera_model(camera)
            self._zone.on_camera(camera)
        zone = fields.get("zone")
        if isinstance(zone, dict) and {"x_min", "x_max", "z_min", "z_max"} <= set(zone):
            try:
                self._zone.adopt(Zone.from_engine(zone))
            except (TypeError, ValueError):
                pass
        self._camera.on_hello(fields)
        self._diag.on_hello(fields)
        self._settings.on_hello(fields)
        self._update_engine()

    @Slot(object)
    def _on_status(self, fields: dict[str, Any]) -> None:
        self._dash.on_status(fields)
        if self.get("open"):
            self._camera.on_status(fields)
            self._diag.on_status(fields)

    @Slot(object)
    def _on_log(self, fields: dict[str, Any]) -> None:
        if isinstance(fields, dict):
            self._diag.on_log(fields)

    @Slot()
    def _on_connected(self) -> None:
        self._settings.on_connected(bool(self._kiosk.engineConnected))
        self._update_engine()

    def _update_engine(self) -> None:
        h = self._hello
        self.set(engine={"connected": bool(self._kiosk.engineConnected), "simulated": bool(self._kiosk.simulated),
                         "name": str(h.get("engine") or ("posekiosk-engine" if h else "")),
                         "version": str(h.get("version") or h.get("engine_version") or ""),
                         "scenario": str(h.get("scenario") or "")})
        self._dash.set_engine(self.get("engine"))

    @Slot()
    def _on_people_changed(self) -> None:
        self._on_people(False)

    def _on_people(self, force: bool = False) -> None:
        if not self.get("unlocked") or self.get("page") != "zone":
            return
        now = time.monotonic()
        if not force and now - self._last_people < 0.1:
            return
        self._last_people = now
        self._zone.on_people(self.kiosk_people())

    def _on_library_items(self) -> None:
        self._courses.set_catalog(self._library.get("items"))

    # ------------------------------------------------------------------ ticking: countdowns, idle, refreshes
    @Slot()
    def _tick(self) -> None:
        now = time.monotonic()
        self._pin.tick()
        if not self.get("open"):
            return
        unlocked = self.get("unlocked")
        if unlocked:
            self._camera.tick()
            self._dash.tick()
            self._diag.tick()
            if self.get("page") == "dashboard" and now - self._last_today > TODAY_REFRESH_S:
                self._last_today = now
                self._dash.refresh()
        limit = self._idle_limit if unlocked else PIN_IDLE_S
        studio_dirty = unlocked and self._kiosk.mode == "studio" and self._studio_dirty()
        if studio_dirty:
            limit = max(limit, STUDIO_DIRTY_IDLE_S)  # an unsaved exercise is worth a longer wait
        idle = now - self._last_input
        if self.pin_flow.view.stage == "locked":
            idle = min(idle, limit - IDLE_WARN_S - 1)  # a lock-out countdown is not an abandoned admin area
        if idle >= limit:
            _log.info("admin area idle for %.0f s; closing it", idle)
            if studio_dirty:
                self._save_studio_recovery()
            self._leave_now()  # the idle close never asks: unsaved drafts stay in memory, marked "not saved"
            return
        left = int(limit - idle)
        self.set(idleLeft=left if left <= IDLE_WARN_S and unlocked else -1)

    # ------------------------------------------------------------------ window, cursor, input
    def _is_preview(self) -> bool:
        opt = getattr(self._ctx, "opt", None)
        return opt is None or getattr(opt, "preview", None) is not None or not getattr(opt, "show", True)

    def _studio_dirty(self) -> bool:
        studio = getattr(self._ctx, "studio", None)
        try:
            return bool(studio is not None and studio.dirty)
        except (AttributeError, RuntimeError):
            return False

    def _save_studio_recovery(self) -> None:
        studio = getattr(self._ctx, "studio", None)
        save = getattr(studio, "saveRecovery", None)
        if callable(save):
            try:
                save()
            except Exception:  # noqa: BLE001 - never let the studio break the admin area's idle close
                _log.exception("the studio's recovery copy could not be saved")

    def _studio_available(self) -> bool:
        from ..application import QML_DIR

        return (Path(QML_DIR) / "screens" / "StudioScreen.qml").is_file()

    def _window(self) -> Any:
        try:
            return self._ctx.window
        except Exception:  # noqa: BLE001
            return None

    def _install_filter(self, on: bool) -> None:
        win = self._window()
        if on and win is not None and self._filter_on is None:
            win.installEventFilter(self._activity)
            self._filter_on = win
        elif not on and self._filter_on is not None:
            try:
                self._filter_on.removeEventFilter(self._activity)
            except RuntimeError:
                pass
            self._filter_on = None

    def _show_cursor(self, visible: bool) -> None:
        """The kiosk hides the pointer for visitors (an override cursor); the admin area needs it."""
        from PySide6.QtGui import QCursor, QGuiApplication

        if visible and not self._cursor_pushed:
            current = QGuiApplication.overrideCursor()
            if current is not None and current.shape() == Qt.CursorShape.BlankCursor:
                QGuiApplication.setOverrideCursor(QCursor(Qt.CursorShape.ArrowCursor))
                self._cursor_pushed = True
        elif not visible and self._cursor_pushed:
            QGuiApplication.restoreOverrideCursor()
            self._cursor_pushed = False

    def _window_mode(self, kiosk: bool) -> None:
        win = self._window()
        if win is None:
            return
        screen = win.screen()
        if kiosk:
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
            if self._cfg("display.always_on_top", True):
                flags |= Qt.WindowType.WindowStaysOnTopHint
            win.setFlags(flags)
            if screen is not None:
                win.setGeometry(screen.geometry())
            win.showFullScreen()
        else:
            win.setFlags(Qt.WindowType.Window)
            if screen is not None:
                geo = screen.availableGeometry()
                w, h = int(geo.width() * 0.8), int(geo.height() * 0.85)
                win.setGeometry(geo.x() + (geo.width() - w) // 2, geo.y() + (geo.height() - h) // 2, w, h)
            win.showNormal()
            win.raise_()
            win.requestActivate()

    # ------------------------------------------------------------------ helpers
    def _cfg(self, key: str, default: Any) -> Any:
        if self.config is None:
            return default
        try:
            value = self.config.get(key)
        except Exception:  # noqa: BLE001
            return default
        return default if value is None else value

    @Slot()
    def shutdown(self) -> None:
        """Stop timers and jobs, close the data store this package opened (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._ticker.stop()
        self._install_filter(False)
        self.jobs.close()
        self.jobs.wait(2.0)
        if self._own_store and self._store is not None:
            try:
                self._store.close(2.0)
            except Exception:  # noqa: BLE001
                _log.debug("data store close failed", exc_info=True)


__all__ = ["Admin", "PAGES"]
