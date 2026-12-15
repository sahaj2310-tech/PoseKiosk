"""QGuiApplication + QQmlApplicationEngine set-up, QML type registration and the kiosk window.

docs/APP_CONTRACT.md sections 1, 2 and 5; docs/UI_DESIGN.md section 2; research note R7 (PySide6 pitfalls).

* Graphics: Direct3D 11 with the default threaded render loop and vsync, unless the software scene graph is requested
  (``QT_QUICK_BACKEND=software`` or ``--software``, used by the headless tests).
* Every Qt / QML message goes through :func:`qt_message_handler` into Python logging (logger ``posekiosk.qt``), so
  warnings are never lost and tests can assert there were none.
* The bundled Pretendard files are registered before any QML is loaded.
* ``Posekiosk.Native 1.0`` gets the singletons ``Kiosk``, ``I18n``, ``Audio`` and ``Shell`` and the creatable types
  ``VideoFeed``, ``SkeletonItem``, ``MannequinItem`` (from :mod:`posekiosk.app.items`). If they cannot be registered,
  the error is logged as critical and a minimal fallback screen keeps the process alive.
* Window: a frameless full-screen window on the chosen display (kiosk), or ``--preview`` with the tower aspect scaled
  to the monitor. ``--rotate`` turns the canvas for panels Windows reports unrotated.

Nothing here blocks the GUI thread, and no Python callable is ever connected to a render-thread signal.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)
_qt_log = logging.getLogger("posekiosk.qt")

APP_DIR = Path(__file__).resolve().parent
QML_DIR = APP_DIR / "qml"
FONT_DIR = APP_DIR / "assets" / "fonts"
MAIN_QML = QML_DIR / "Main.qml"
GALLERY_QML = QML_DIR / "dev" / "Gallery.qml"
QML_URI = "Posekiosk.Native"
CANVAS_W, CANVAS_H = 1337, 3840
#: Data folder of simulator runs that name none (relative to the project root): ``var\sim``, beside the kiosk's ``var``.
SIM_DATA_DIR = os.path.join("var", "sim")
#: Memory safety net: how often the private bytes are checked, and how long attract must have been idle (seconds).
MEMORY_CHECK_S = 30.0
MEMORY_IDLE_S = 20.0
#: ... and how long the screen must have stayed unchanged while somebody stands in the zone without joining (a visitor
#: reading the join prompt before raising a hand is not cut off; a bystander who stays there for this long is).
MEMORY_ZONE_IDLE_S = 60.0
#: Screens on which the memory safety net may restart the app (nobody engaged; bystanders may be in view).
MEMORY_IDLE_MODES = ("attract", "approach", "join")
#: Supervisor heartbeat: the GUI thread beats this often (seconds). The supervisor's watchdog (``kiosk.watchdog_s``,
#: 10 s) only sees beats while the GUI thread runs its event loop, so a blocked GUI thread - or a render thread the GUI
#: thread waits for - is caught as a hang.
HEARTBEAT_S = 0.25
#: Planned-exit reason (code 0) when the Windows session ends (sign-out, shutdown, restart): see
#: :meth:`AppContext.session_ending`.
SESSION_END_REASON = "Windows session ending"
#: Modes in which nobody takes part (bystanders may stand on the join screen): with no player the heartbeat reports
#: ``idle`` there - the supervisor's nightly restart waits for it. Everything else (a visit, the admin area or the
#: Pose Studio in use) is ``session``.
IDLE_MODES = ("attract", "approach", "join", "goodbye", "offline")


# ---------------------------------------------------------------------------------------------------------- options
@dataclass
class Options:
    """Everything ``python -m posekiosk.app`` accepts (see :mod:`posekiosk.app.__main__`)."""

    sim: str | None = None  #: simulator scenario, or None to connect to the engine
    engine: str | None = None  #: engine pipe address (default: POSEKIOSK_ENGINE_ADDRESS or \\.\pipe\posekiosk-engine)
    preview: str | None = None  #: None = kiosk full screen; "" = tower aspect fitted to the monitor; "WxH"
    rotate: str = "config"  #: 0 | 90 | 180 | 270 | auto | config
    screen: str | None = None  #: display preference (index, device or name)
    lang: str | None = None
    mode: str | None = None
    gallery: bool = False
    shot: str | None = None  #: render one frame to this PNG and exit
    shot_delay: float = 3.0
    shot_mode: str | None = None  #: take the shot once this mode is reached (plus shot_delay)
    speed: float = 1.0  #: flow + simulator speed factor (tests)
    seed: int = 0
    mute: bool = False
    software: bool = False
    data_dir: str | None = None
    overrides: list[str] = field(default_factory=list)
    log_level: str | None = None
    configure_logging: bool = True
    exit_after: float | None = None  #: quit after this many seconds (tests, demos)
    #: False creates and sizes the window but never shows it: ``grabWindow()`` then renders offscreen (screenshot
    #: tools, so that no window appears on the screen while other work runs on the machine).
    show: bool = True
    #: The start-up display check (posekiosk.app.displayfit): None = by ``display.fit_prompt`` on a kiosk run, never in
    #: preview / simulator / screenshot / test runs; True = show it in any run (``--display-check``); False = never.
    display_check: bool | None = None


# ---------------------------------------------------------------------------------------------- Qt message routing
#: Qt messages that are known upstream defects with no visible effect. They are logged at DEBUG and counted under
#: "benign" instead of "warning", so that real warnings stay visible and tests can demand none.
#: * QSGVideoNode::setCurrentFrame() lays out the (empty) subtitle text with the node rectangle before the geometry
#:   has been set, so every newly created video node computes a font of 0.045 * 0 = 0 pt (qtmultimedia 6.12,
#:   qsgvideonode_p.cpp updateSubtitle -> qvideotexturehelper.cpp SubtitleLayout::update).
BENIGN_QT_MESSAGES: tuple[str, ...] = ("QFont::setPointSize: Point size <= 0 (0), must be greater than 0",)
qt_message_counts: dict[str, int] = {"debug": 0, "info": 0, "warning": 0, "critical": 0, "fatal": 0, "benign": 0}
qt_messages: list[tuple[str, str]] = []  #: (level, text) of every warning and worse (bounded)


def qt_message_handler(mode: Any, context: Any, message: str) -> None:
    """Route Qt / QML diagnostics into Python logging."""
    from PySide6.QtCore import QtMsgType

    levels = {
        QtMsgType.QtDebugMsg: ("debug", logging.DEBUG), QtMsgType.QtInfoMsg: ("info", logging.INFO),
        QtMsgType.QtWarningMsg: ("warning", logging.WARNING), QtMsgType.QtCriticalMsg: ("critical", logging.ERROR),
        QtMsgType.QtFatalMsg: ("fatal", logging.CRITICAL),
    }
    name, level = levels.get(mode, ("warning", logging.WARNING))
    if name == "warning" and message in BENIGN_QT_MESSAGES:
        name, level = "benign", logging.DEBUG
    qt_message_counts[name] = qt_message_counts.get(name, 0) + 1
    where = ""
    try:
        if context is not None and context.file:
            where = f" ({Path(context.file).name}:{context.line})"
    except Exception:  # noqa: BLE001 - context fields may be unavailable
        where = ""
    text = f"{message}{where}"
    if level >= logging.WARNING:
        qt_messages.append((name, text))
        del qt_messages[:-200]
    _qt_log.log(level, "%s", text)


# ------------------------------------------------------------------------------------------------------- Shell object
def _make_shell_class() -> type:
    from PySide6.QtCore import Property, QObject, QUrl, Signal, Slot

    class Shell(QObject):
        """Facts about this run of the application for QML (rotation, preview, available components, touch input,
        contrast mode)."""

        changed = Signal()
        contrastChanged = Signal()

        def __init__(self, rotation: int, auto_rotate: bool, preview: bool, scenario: str, native: dict[str, bool],
                     parent: QObject | None = None, contrast: str = "normal", reflow: bool = True) -> None:
            super().__init__(parent)
            self._rotation = int(rotation)
            self._auto_rotate = bool(auto_rotate)
            self._reflow = bool(reflow)
            self._display_fit: QObject | None = None
            self._preview = bool(preview)
            self._scenario = scenario
            self._native = dict(native)
            self._components = _qmldir_components(QML_DIR / "Posekiosk")
            self._has_touch = _touch_screen_present()
            self._contrast = contrast if contrast in CONTRAST_MODES else "normal"

        rotation = Property(int, lambda s: s._rotation, notify=changed)
        autoRotate = Property(bool, lambda s: s._auto_rotate, notify=changed)
        preview = Property(bool, lambda s: s._preview, constant=True)
        scenario = Property(str, lambda s: s._scenario, constant=True)
        version = Property(str, lambda s: "0.1", constant=True)
        #: A touch screen was attached when the application started (QInputDevice lists a TouchScreen).
        hasTouch = Property(bool, lambda s: s._has_touch, constant=True)
        #: "normal" | "high" (config display.contrast; Theme follows it).
        contrast = Property(str, lambda s: s._contrast, notify=contrastChanged)
        #: KioskCanvas.reflow of the kiosk canvas: false only for the fit mode "tower" (config display.fit_mode).
        reflow = Property(bool, lambda s: s._reflow, notify=changed)
        #: The start-up display check (posekiosk.app.displayfit.DisplayFit), or null.
        displayFit = Property(QObject, lambda s: s._display_fit, constant=True)

        def apply_fit(self, rotation: int, reflow: bool) -> None:
            """Turn and re-flow the kiosk canvas now (a fit mode chosen on the display check or in the settings)."""
            rotation, reflow = int(rotation) % 360, bool(reflow)
            if (rotation, reflow) != (self._rotation, self._reflow):
                self._rotation, self._reflow = rotation, reflow
                _log.info("display: rotation %d, reflow %s", rotation, reflow)
                self.changed.emit()

        @Slot(str)
        def setContrast(self, mode: str) -> None:  # noqa: N802 - QML API
            """Switch the contrast mode at once (the admin's setting, a test); unknown modes are ignored."""
            mode = str(mode or "").strip().lower()
            if mode not in CONTRAST_MODES:
                _log.warning("contrast %r is not one of %s", mode, ", ".join(CONTRAST_MODES))
                return
            if mode != self._contrast:
                self._contrast = mode
                _log.info("contrast: %s", mode)
                self.contrastChanged.emit()

        @Slot(str, result=bool)
        def has(self, name: str) -> bool:
            """True when the Posekiosk QML module provides component ``name``."""
            return name in self._components

        @Slot(str, result=QUrl)
        def url(self, name: str) -> QUrl:
            path = self._components.get(name)
            return QUrl.fromLocalFile(str(path)) if path else QUrl()

        @Slot(str, result=bool)
        def isNative(self, name: str) -> bool:  # noqa: N802 - QML API
            """True when the Python item type ``name`` was registered."""
            return bool(self._native.get(name, False))

    return Shell


CONTRAST_MODES: tuple[str, ...] = ("normal", "high")


def _touch_screen_present() -> bool:
    """True when Qt lists a touch screen among the input devices (checked once, at start-up)."""
    try:
        from PySide6.QtGui import QInputDevice

        return any(d.type() == QInputDevice.DeviceType.TouchScreen for d in QInputDevice.devices())
    except Exception:  # noqa: BLE001 - no input-device information: assume no touch screen
        return False


def _qmldir_components(directory: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    qmldir = directory / "qmldir"
    if not qmldir.is_file():
        return out
    for line in qmldir.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if parts and parts[0] == "singleton":
            parts = parts[1:]
        if len(parts) == 3 and parts[2].endswith(".qml") and (directory / parts[2]).is_file():
            out[parts[0]] = directory / parts[2]
    return out


# ------------------------------------------------------------------------------------------------------ registration
def register_types(kiosk: Any, i18n: Any, audio: Any, shell: Any) -> dict[str, bool]:
    """Register ``Posekiosk.Native 1.0`` (APP_CONTRACT section 2): the singletons and the native item types.

    Returns which item types were registered. If the item package fails, Main.qml cannot load and the application
    shows its minimal fallback screen (logged as critical) rather than a kiosk with silently missing video.
    """
    from PySide6.QtQml import qmlRegisterSingletonInstance

    for name, obj in (("Kiosk", kiosk), ("I18n", i18n), ("Audio", audio), ("Shell", shell)):
        qmlRegisterSingletonInstance(type(obj), QML_URI, 1, 0, name, obj)
    native = {"VideoFeed": False, "SkeletonItem": False, "MannequinItem": False}
    try:
        from .items import register_types as register_items

        register_items(QML_URI, 1, 0)
        native = dict.fromkeys(native, True)
    except Exception:  # noqa: BLE001 - reported loudly; the fallback screen keeps the process alive
        _log.critical("native items (VideoFeed, SkeletonItem, MannequinItem) could not be registered", exc_info=True)
    return native


#: Feature packages that plug into the application (APP_CONTRACT section 7). Each module may define
#: ``register(ctx: AppContext) -> None``, called after the core singletons exist and before QML loads; it registers its
#: own singletons / types under ``Posekiosk.Native`` (or its own URI) and may connect to ``ctx.kiosk`` / ``ctx.link``.
#: A missing package is skipped silently; a package whose ``register`` raises is logged and skipped.
EXTENSIONS: tuple[str, ...] = ("posekiosk.app.session", "posekiosk.app.admin", "posekiosk.app.studio", "posekiosk.app.games")


def register_extensions(ctx: Any) -> list[str]:
    import importlib

    loaded: list[str] = []
    for name in EXTENSIONS:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name and name.startswith(exc.name):
                continue  # the package does not exist (yet)
            _log.error("extension %s failed to import", name, exc_info=True)
            continue
        except Exception:  # noqa: BLE001
            _log.error("extension %s failed to import", name, exc_info=True)
            continue
        register = getattr(module, "register", None)
        if register is None:
            continue
        try:
            register(ctx)
            loaded.append(name)
        except Exception:  # noqa: BLE001 - one broken feature must not take the kiosk down
            _log.error("extension %s failed to register", name, exc_info=True)
    if loaded:
        _log.info("extensions: %s", ", ".join(loaded))
    return loaded


def load_fonts() -> list[str]:
    """Register the bundled Pretendard files; returns the family names (normally ``["Pretendard"]``)."""
    from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication

    families: list[str] = []
    for path in sorted(FONT_DIR.glob("*.otf")) + sorted(FONT_DIR.glob("*.ttf")):
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id < 0:
            _log.warning("font %s could not be loaded", path.name)
            continue
        for fam in QFontDatabase.applicationFontFamilies(font_id):
            if fam not in families:
                families.append(fam)
    if families:
        font = QFont(families[0])
        font.setPixelSize(54)
        QGuiApplication.setFont(font)
        _log.info("fonts: %s (%d files)", ", ".join(families), len(list(FONT_DIR.glob('*.otf'))))
    else:
        _log.warning("no bundled font loaded; Korean text falls back to the system font")
    return families


# ------------------------------------------------------------------------------------------------------- application
class AppContext:
    """One running application: Qt objects, engine link (or simulator), state and window."""

    def __init__(self, options: Options) -> None:
        self.opt = options
        self.app: Any = None
        self.engine: Any = None
        self._has_window = False
        self.kiosk: Any = None
        self.link: Any = None
        self.sim: Any = None
        self.i18n: Any = None
        self.audio: Any = None
        self.shell: Any = None
        self.config: Any = None
        self.paths: Any = None
        self.modes_seen: list[str] = []
        self.fallback_ui = False
        self._shot_timer: Any = None
        self._memory_timer: Any = None
        self._tuned = False
        self.extensions: list[str] = []
        #: Exit code the run ends with (EXIT_RESTART after the memory safety net asked for a restart).
        self.exit_code = 0
        #: ``(code, reason)`` once something ended the event loop on purpose (:meth:`request_exit`), else None.
        self.planned_exit: tuple[int, str] | None = None
        self._beat_timer: Any = None
        self.beats = 0  #: heartbeats sent (diagnostics, tests)
        self.swap_timed = False  #: the window's frame swaps are timed (posekiosk.app.present: the latency KPI)
        #: Windows asked whether the session may end (WM_QUERYENDSESSION -> ``commitDataRequest``).
        self._session_query = False
        #: The start-up display check (posekiosk.app.displayfit.DisplayFit; None when it could not be set up).
        self.display_fit: Any = None
        self._reflow = True
        self._fit_plan: Any = None  #: (ScreenFacts, Decision, auto rotation, rotation override) from _display

    # ------------------------------------------------------------------ build
    def build(self) -> AppContext:
        opt = self.opt
        self._environment()
        self._config_and_logging()
        from PySide6.QtCore import QCoreApplication, qInstallMessageHandler
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtQuick import QQuickWindow, QSGRendererInterface

        qInstallMessageHandler(qt_message_handler)
        software = opt.software or os.environ.get("QT_QUICK_BACKEND", "").lower() == "software"
        QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software if software
                                    else QSGRendererInterface.GraphicsApi.Direct3D11)
        self.app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
        QCoreApplication.setOrganizationName("POSEKIOSK")
        QCoreApplication.setApplicationName("POSEKIOSK Kiosk")
        sys.setswitchinterval(0.002)  # R7 5: shorter GIL slices keep the GUI thread responsive next to the reader
        load_fonts()

        from .audio import Audio, volumes_from_config
        from .i18n import I18n
        from .link import EngineLink
        from .state import Kiosk

        lang = opt.lang or self._cfg("app.default_language", "ko")
        self.i18n = I18n(lang)
        effects_volume, speech_volume = volumes_from_config(self._cfg)
        self.audio = Audio(self.i18n, muted=opt.mute or not self._cfg("audio.effects", True),
                           effects_volume=effects_volume, speech_volume=speech_volume,
                           speech_enabled=bool(self._cfg("audio.speech", True)))
        self.link = EngineLink()
        initial = opt.mode
        if self.opt.sim:
            from .sim import INITIAL_MODE

            initial = initial or INITIAL_MODE.get(self.opt.sim, "attract")
        self.kiosk = Kiosk(self.link, self.i18n, self.audio, self.config, initial_mode=initial or "attract",
                           speed=opt.speed)
        self.kiosk.modeChanged.connect(self._on_mode)
        self.modes_seen.append(self.kiosk.mode)

        rotation, auto_rotate, screen = self._display()
        Shell = _make_shell_class()
        self.shell = Shell(rotation, auto_rotate, opt.preview is not None, opt.sim or "", {},
                           contrast=str(self._cfg("display.contrast", "normal")), reflow=self._reflow)
        self.display_fit = self._make_display_fit()
        self.shell._display_fit = self.display_fit
        native = register_types(self.kiosk, self.i18n, self.audio, self.shell)
        self.shell._native = native
        self.extensions = register_extensions(self)
        self._load_qml()
        self._place_window(screen)
        self.swap_timed = bool(self.window is not None and self.kiosk.attach_window(self.window))  # latency KPI
        self._start_link()
        self._arm_shot()
        self._arm_memory_guard()
        self._arm_heartbeat()
        if self.display_fit is not None and self.display_fit.open:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self.display_fit.start)  # the countdown begins once the event loop runs
        if opt.exit_after:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(int(opt.exit_after * 1000), lambda: self.request_exit(0, "--exit-after"))
        self.app.commitDataRequest.connect(self._on_session_query)
        self.app.aboutToQuit.connect(self._on_about_to_quit)
        return self

    def _environment(self) -> None:
        os.environ.setdefault("QT_D3D_MAX_FRAME_LATENCY", "1")  # R7 7.5: one frame of swap-chain latency
        if self.opt.shot:
            # grabWindow() blocks the GUI thread (holding the GIL) until the render thread has rendered, and the
            # render thread runs the Python updatePaintNode of the native items: with the threaded loop that is a
            # deadlock. Screenshot runs therefore render on the GUI thread.
            os.environ.setdefault("QSG_RENDER_LOOP", "basic")
        if os.environ.get("QT_QPA_PLATFORM", "").startswith("offscreen"):
            # The offscreen platform has no system fonts; point it at the bundled ones (also silences its warning).
            os.environ.setdefault("QT_QPA_FONTDIR", str(FONT_DIR))

    def _config_and_logging(self) -> None:
        opt = self.opt
        try:
            from ..core.config import load_config
            from ..core.paths import ENV_DATA_DIR, Paths, set_paths

            data_dir = opt.data_dir
            if opt.sim and not data_dir and not os.environ.get(ENV_DATA_DIR, "").strip():
                # Simulated visits never mix with the kiosk's own records: the deck KPIs (satisfaction, latency,
                # throughput) are computed from that database, and the simulator's visitors always rate 5 stars.
                # Without an explicit data folder a simulator run keeps its own (settings, PIN, library, records).
                data_dir = SIM_DATA_DIR
            self.paths = Paths.resolve(data_dir)
            set_paths(self.paths)
            self.config = load_config(self.paths, cli=list(opt.overrides))
        except Exception:  # noqa: BLE001 - the app must start even with a broken configuration
            logging.getLogger(__name__).exception("configuration could not be loaded; using built-in defaults")
            self.config = None
        if opt.configure_logging:
            try:
                from ..core.logging_setup import configure_logging

                level = opt.log_level or self._cfg("logging.level", "INFO")
                log_dir = self.paths.log_dir if self.paths is not None else None
                configure_logging("app", log_dir, level, console=None)
            except Exception:  # noqa: BLE001
                logging.basicConfig(level=logging.INFO)
                _log.exception("logging set-up failed; using basic console logging")

    def _cfg(self, key: str, default: Any) -> Any:
        if self.config is None:
            return default
        try:
            value = self.config.get(key)
        except Exception:  # noqa: BLE001
            return default
        return default if value is None else value

    # ------------------------------------------------------------------ display
    def _display(self) -> tuple[int, bool, Any]:
        """Choose the screen, the canvas rotation and re-flow (the fit mode, :mod:`.displayfit`) and whether the
        display check asks at start-up. Returns (rotation_deg, auto, QScreen); the re-flow goes to ``_reflow``."""
        from PySide6.QtGui import QGuiApplication

        from . import displayfit

        screens = QGuiApplication.screens()
        screen = QGuiApplication.primaryScreen()
        pref = self.opt.screen
        info = None
        if os.environ.get("QT_QPA_PLATFORM", "") != "offscreen":
            try:
                from ..platform import displays

                info = displays.choose_kiosk_display(pref)
                if info.monitor is not None:
                    m = info.monitor
                    for s in screens:
                        g = s.geometry()
                        if s.name().endswith(m.device.lstrip("\\.")) or (g.x(), g.y()) == (m.x, m.y):
                            screen = s
                            break
            except Exception:  # noqa: BLE001 - platform helpers are optional
                _log.debug("display helper unavailable", exc_info=True)
                info = None
        if info is None and pref not in (None, "", "auto"):
            try:
                screen = screens[int(str(pref).lstrip("#"))]
            except (ValueError, IndexError):
                match = [s for s in screens if str(pref).lower() in (s.name() + s.model()).lower()]
                screen = match[0] if match else screen
        geo = screen.geometry() if screen is not None else None
        # Automatic rotation: only for a stretched bar panel reported unrotated (the 3840 x 1337 case); an ordinary
        # landscape monitor keeps rotation 0 and the canvas re-flows to its "landscape" class instead.
        bar = bool(info.bar_panel) if info is not None else bool(geo and geo.width() > 2.2 * geo.height())
        auto_rot = 90 if (bar and geo is not None and geo.width() > geo.height()) else 0
        # An explicit rotation (--rotate, a number in display.rotation_deg) wins over the fit mode's rotation.
        override = displayfit.rotation_override(self.opt.rotate, self._cfg("display.rotation_deg", "auto"))
        facts = self._screen_facts(screen, info, bar, auto_rot)
        opt = self.opt
        skip = displayfit.automatic_skip(preview=opt.preview is not None, sim=bool(opt.sim), shot=bool(opt.shot),
                                         gallery=bool(opt.gallery), show=bool(opt.show),
                                         exit_after=bool(opt.exit_after))
        decision = displayfit.decide(str(self._cfg("display.fit_prompt", "on_change")),
                                     str(self._cfg("display.fit_screen", "")), facts.signature,
                                     str(self._cfg("display.fit_mode", displayfit.RECOMMENDED)), skip=skip,
                                     forced=opt.display_check)
        rotation, self._reflow = displayfit.fit(decision.default_mode, auto_rot, override)
        self._fit_plan = (facts, decision, auto_rot, override)
        _log.info("display: %s %s, rotation %d, fit %s (reflow %s); display check: %s (%s)",
                  screen.name() if screen else "?", f"{geo.width()}x{geo.height()}" if geo else "?", rotation,
                  decision.default_mode, self._reflow, "ask" if decision.ask else "no", skip or decision.reason)
        return rotation, False, screen

    def _screen_facts(self, screen: Any, info: Any, bar: bool, auto_rot: int) -> Any:
        """What the display check reports and remembers: the monitor (``posekiosk.platform.displays``), else Qt's screen,
        or for a preview the preview window."""
        from . import displayfit

        if self.opt.preview is not None:
            avail = screen.availableGeometry() if screen is not None else None
            w, h = _preview_size(self.opt.preview, avail.width() if avail else 1280, avail.height() if avail else 1440,
                                 auto_rot)
            return displayfit.ScreenFacts("preview", w, h, virtual=True, bar_panel=displayfit.is_bar(w, h))
        monitor = getattr(info, "monitor", None)
        if monitor is not None:
            return displayfit.ScreenFacts(str(monitor.name or monitor.device), int(monitor.width), int(monitor.height),
                                          int(monitor.orientation_deg or 0), str(monitor.device), False, bool(bar))
        if screen is None:
            return displayfit.ScreenFacts("screen", CANVAS_W, CANVAS_H)
        geo = screen.geometry()
        dpr = float(screen.devicePixelRatio() or 1.0)
        name = (screen.model() or screen.name() or "screen").strip()
        return displayfit.ScreenFacts(name, int(round(geo.width() * dpr)), int(round(geo.height() * dpr)),
                                      device=str(screen.name()), bar_panel=bool(bar))

    def _make_display_fit(self) -> Any:
        """The display check object (``Shell.displayFit``); None when it cannot be built (the kiosk runs anyway with
        the fit chosen in :meth:`_display`)."""
        if self._fit_plan is None:
            return None
        try:
            from .displayfit import DEFAULT_SECONDS, DisplayFit

            facts, decision, auto_rot, override = self._fit_plan
            seconds = float(self._cfg("display.fit_prompt_seconds", DEFAULT_SECONDS))
            return DisplayFit(self.shell, self.config, facts, decision, auto_rot=auto_rot, override=override,
                              seconds=seconds, parent=self.shell)
        except Exception:  # noqa: BLE001 - the display check must never keep the kiosk from starting
            _log.exception("the display check could not be set up; the stored fit is used")
            return None

    # ------------------------------------------------------------------ QML
    def _load_qml(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtQml import QQmlApplicationEngine

        self.engine = QQmlApplicationEngine()
        self.engine.addImportPath(str(QML_DIR))
        main = GALLERY_QML if self.opt.gallery and GALLERY_QML.is_file() else MAIN_QML
        if main.is_file() and (QML_DIR / "Posekiosk" / "qmldir").is_file():
            self.engine.load(QUrl.fromLocalFile(str(main)))
        roots = self.engine.rootObjects()
        if not roots:
            _log.error("%s could not be loaded; showing the minimal fallback screen", main.name)
            self.fallback_ui = True
            self.engine.loadData(FALLBACK_QML.encode("utf-8"), QUrl.fromLocalFile(str(QML_DIR / "Fallback.qml")))
            roots = self.engine.rootObjects()
        if not roots:
            raise RuntimeError("no QML window could be created")
        self._has_window = True
        # Asynchronous Loaders (ScreenHost) incubate in the window's idle time between frames - only with the window's
        # incubation controller on the engine (without one they would build a whole screen in one go).
        try:
            if self.engine.incubationController() is None and hasattr(roots[0], "incubationController"):
                self.engine.setIncubationController(roots[0].incubationController())
        except Exception:  # noqa: BLE001 - an engine without incubation still works (synchronously)
            _log.debug("incubation controller not set", exc_info=True)

    @property
    def window(self) -> Any:
        """The root ``QQuickWindow``, looked up afresh each time.

        PySide may invalidate a long-lived Python wrapper of the engine-owned root window while the window itself
        lives on (observed with 6.12: "Internal C++ object already deleted" on a window that was still shown), so the
        wrapper is never cached.
        """
        if self.engine is None or not self._has_window:
            return None
        import shiboken6

        if not shiboken6.isValid(self.engine):
            return None
        roots = self.engine.rootObjects()
        return roots[0] if roots else None

    def _place_window(self, screen: Any) -> None:
        from PySide6.QtCore import QRect, QSizeF, Qt
        from PySide6.QtGui import QCursor, QGuiApplication

        win = self.window
        if screen is not None:
            win.setScreen(screen)
        avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 1280, 1440)
        rotation = self.shell._rotation
        if self.opt.preview is not None:
            w, h = _preview_size(self.opt.preview, avail.width(), avail.height(), rotation)
            win.setFlags(Qt.WindowType.Window)
            win.resize(w, h)
            win.setPosition(avail.x() + (avail.width() - w) // 2, avail.y() + max(0, (avail.height() - h) // 2))
            win.setTitle("POSEKIOSK kiosk - preview")
            if self.opt.show:
                win.show()
            else:
                # A window that is never shown receives no resize event: size the content item explicitly.
                win.contentItem().setSize(QSizeF(w, h))
            return
        if not self.opt.show:
            geo = screen.geometry() if screen is not None else QRect(0, 0, CANVAS_W, CANVAS_H)
            win.resize(geo.width(), geo.height())
            win.contentItem().setSize(QSizeF(geo.width(), geo.height()))
            return
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        if self._cfg("display.always_on_top", True):
            flags |= Qt.WindowType.WindowStaysOnTopHint
        win.setFlags(flags)
        if screen is not None:
            win.setGeometry(screen.geometry())
        win.showFullScreen()
        if self._cfg("display.hide_cursor", True):
            QGuiApplication.setOverrideCursor(QCursor(Qt.CursorShape.BlankCursor))
        if os.environ.get("QT_QPA_PLATFORM", "") != "offscreen":
            try:
                from ..platform import win as winplat

                winplat.tune_process("app")
                self._tuned = True
            except Exception:  # noqa: BLE001 - optional platform tuning
                _log.debug("process tuning unavailable", exc_info=True)

    # ------------------------------------------------------------------ engine
    def _start_link(self) -> None:
        if self.opt.sim:
            from .sim import SimOptions, SimulatedEngine

            zone = (float(self._cfg("zone.x_min", -1.0)), float(self._cfg("zone.x_max", 1.0)),
                    -float(self._cfg("zone.distance_max", 3.5)), -float(self._cfg("zone.distance_min", 1.5)))
            # the same folders the visitor flow reads (and the engine): built-in, then the administrator's
            from .session import library as session_library

            dirs = session_library.env_library_dirs() or session_library.library_dirs(
                getattr(self.paths, "project_root", None), getattr(self.paths, "data_root", None))
            self.sim = SimulatedEngine(SimOptions(scenario=self.opt.sim, seed=self.opt.seed, speed=self.opt.speed,
                                                  zone=zone, library_dirs=tuple(dirs)))
            self.link.use_simulator(self.sim)
            _log.info("running against the simulator (scenario %s, seed %d, speed %.2f)", self.opt.sim,
                      self.opt.seed, self.opt.speed)
        else:
            from .link import DEFAULT_ADDRESS, DEFAULT_AUTHKEY

            self.link.connect_to(self.opt.engine or DEFAULT_ADDRESS, DEFAULT_AUTHKEY)

    # ------------------------------------------------------------------ screenshots
    def _arm_shot(self) -> None:
        if not self.opt.shot:
            return
        from PySide6.QtCore import QTimer

        if self.opt.shot_mode:
            def check() -> None:
                if self.kiosk.mode == self.opt.shot_mode:
                    QTimer.singleShot(int(self.opt.shot_delay * 1000), self._take_shot)
                else:
                    QTimer.singleShot(100, check)
            QTimer.singleShot(100, check)
        else:
            QTimer.singleShot(int(self.opt.shot_delay * 1000), self._take_shot)

    def _take_shot(self) -> None:
        try:
            path = Path(self.opt.shot).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            win = self.window
            if win is None:
                raise RuntimeError("no window to grab")
            image = win.grabWindow()
            ok = image.save(str(path))
            _log.info("screenshot %s (%dx%d): %s", path, image.width(), image.height(), "ok" if ok else "FAILED")
        except Exception:  # noqa: BLE001 - a failed shot must still end the run
            _log.exception("screenshot failed")
        finally:
            self.request_exit(0, "screenshot taken")

    def _on_mode(self) -> None:
        mode = self.kiosk.mode
        if not self.modes_seen or self.modes_seen[-1] != mode:
            self.modes_seen.append(mode)

    # ------------------------------------------------------------------ memory safety net
    def _arm_memory_guard(self) -> None:
        """Every ``MEMORY_CHECK_S`` look at the private bytes; see :meth:`memory_restart_due`."""
        if int(self._cfg("app.restart_private_mb", 1500) or 0) <= 0 or self.opt.shot:
            return
        from PySide6.QtCore import QTimer

        self._memory_timer = QTimer()
        self._memory_timer.setInterval(int(MEMORY_CHECK_S * 1000))
        self._memory_timer.timeout.connect(self.check_memory)
        self._memory_timer.start()

    def memory_restart_due(self, private_mb: float) -> bool:
        """True when the app should restart itself to give memory back: its private bytes exceed
        ``app.restart_private_mb`` while nobody takes part - attract, approach or join unchanged for at least
        ``MEMORY_IDLE_S`` (``MEMORY_ZONE_IDLE_S`` while somebody stands in the zone: a visitor reading the join prompt
        is not cut off), no player, and nobody in view engaged or raising a hand to join - so no visitor ever loses a
        visit to it. Bystanders do not hold it back for ever: in the 2026-11-15 stability run the replayed people
        stood in view all night, so the net could never fire. (PySide6 keeps the Python wrapper of every QML-created
        Python object: the items and feeds release their buffers, the wrappers themselves stay; research/tmp/fe_audit.)"""
        limit = int(self._cfg("app.restart_private_mb", 1500) or 0)
        k = self.kiosk
        if limit <= 0 or k is None or private_mb <= limit:
            return False
        if k.mode not in MEMORY_IDLE_MODES or k.playerCount != 0:
            return False
        idle_s = MEMORY_IDLE_S
        for person in k.people or []:
            try:
                if person.get("engaged") or float(person.get("joinProgress") or 0.0) > 0.05:
                    return False
                if person.get("inZone"):
                    idle_s = MEMORY_ZONE_IDLE_S
            except (AttributeError, TypeError, ValueError):
                return False
        return k.now() - k._mode_since >= idle_s * k._speed

    def check_memory(self, private_mb: float | None = None) -> bool:
        """Check now (``private_mb`` given by tests); on a restart the event loop ends with the supervisor's
        ``EXIT_RESTART`` (10) and the supervisor starts a fresh app within seconds. Returns whether it did."""
        if private_mb is None:
            try:
                from ..platform.sysinfo import process_memory

                mem = process_memory()
            except Exception:  # noqa: BLE001 - no memory figures: no safety net
                return False
            if mem is None:
                return False
            private_mb = float(mem.private_mb)
        if not self.memory_restart_due(private_mb):
            return False
        from ..supervisor import EXIT_RESTART

        _log.warning("private memory %.0f MB > app.restart_private_mb while nobody takes part (%s): restarting "
                     "(exit %d)", private_mb, getattr(self.kiosk, "mode", "?"), EXIT_RESTART)
        self.request_exit(EXIT_RESTART, "memory safety net")
        return True

    # ------------------------------------------------------------------ supervisor heartbeat
    def _arm_heartbeat(self) -> None:
        """Beat for the supervisor from a GUI-thread timer every ``HEARTBEAT_S`` (only when supervised).

        The timer runs on the GUI thread on purpose: while that thread is blocked - by Python code, by Qt, or waiting
        for a stuck render thread - nothing beats and the supervisor's watchdog (``kiosk.watchdog_s``) kills and
        restarts the application. The first beat comes from the running event loop, so the QML load before it is
        covered by the supervisor's longer start-up limit."""
        from ..supervisor import heartbeat

        if not heartbeat.supervised():
            return
        from PySide6.QtCore import QTimer

        self._beat_timer = QTimer()
        self._beat_timer.setInterval(int(HEARTBEAT_S * 1000))
        self._beat_timer.timeout.connect(self.beat)
        self._beat_timer.start()
        _log.info("supervised: beating every %.0f ms from the GUI thread", HEARTBEAT_S * 1000)

    def activity(self) -> str:
        """``idle`` while nobody takes part (``IDLE_MODES`` and no player), else ``session``."""
        from ..supervisor.heartbeat import STATE_IDLE, STATE_SESSION

        k = self.kiosk
        if k is None:
            return STATE_IDLE
        try:
            busy = k.mode not in IDLE_MODES or int(k.playerCount) > 0
        except Exception:  # noqa: BLE001 - a half-built kiosk counts as idle
            busy = False
        return STATE_SESSION if busy else STATE_IDLE

    def beat(self) -> bool:
        """One heartbeat (GUI thread); ends the event loop when the supervisor asks for an orderly stop. Returns
        whether a stop was requested."""
        from ..supervisor import heartbeat

        mode = getattr(self.kiosk, "mode", "") if self.kiosk is not None else ""
        stop = heartbeat.beat("app", state=self.activity(), mode=str(mode)[:12])
        self.beats += 1
        if stop and self.planned_exit is None:
            _log.info("the supervisor asked the application to stop")
            self.request_exit(0, "supervisor stop request")
        return stop

    # ------------------------------------------------------------------ run / stop
    def _on_session_query(self, _manager: Any = None) -> None:
        """``commitDataRequest``: Windows asked (WM_QUERYENDSESSION) whether the session may end - a sign-out, a
        shutdown or a restart (Windows Update, the nightly ``shutdown /r``). Another program may still veto it."""
        if not self._session_query:
            _log.info("Windows asks whether the session may end (sign-out / shutdown / restart)")
        self._session_query = True

    def session_ending(self) -> bool:
        """True when the event loop is ending because the Windows session ends.

        Qt answers WM_ENDSESSION(TRUE) by emitting ``aboutToQuit`` and only then quitting, so the window is still
        shown when that signal arrives; on every other unplanned end (the last window closed by Alt+F4, another
        program's WM_CLOSE, ``Qt.quit()``) the window is closed first. A WM_QUERYENDSESSION must also have come before
        - a sign-out that another program vetoed leaves that flag set, but not a shown window at ``aboutToQuit``."""
        if not self._session_query:
            return False
        try:
            win = self.window
            return bool(win is not None and win.isVisible())
        except Exception:  # noqa: BLE001 - a window already gone: not a session end
            return False

    def _on_about_to_quit(self) -> None:
        """``aboutToQuit``: book a Windows session end as a planned stop (exit 0, no restart, no failure in the
        supervisor's bookkeeping), then stop the link and the rest (:meth:`shutdown`)."""
        if self.planned_exit is None and self.session_ending():
            self.request_exit(0, SESSION_END_REASON)
        self.shutdown()

    def request_exit(self, code: int, reason: str) -> None:
        """End the event loop on purpose with ``code`` (the process exit code; see :mod:`posekiosk.supervisor`): ``0`` only
        for the administrator's "exit to desktop", the supervisor's stop request and the end of the Windows session
        (:meth:`session_ending`), ``EXIT_RESTART`` for a planned
        restart. The first request wins. ``QCoreApplication.exit``, not ``quit``: Qt 6's ``quit()`` first asks every
        window to close and gives up when one refuses."""
        if self.planned_exit is None:
            self.planned_exit = (int(code), str(reason))
            self.exit_code = int(code)
            _log.info("application exit requested: code %d (%s)", int(code), reason)
        if self.app is not None:
            self.app.exit(self.planned_exit[0])

    def exit_status(self, loop_code: int) -> int:
        """The process exit code for an event loop that returned ``loop_code``.

        A planned exit keeps its code. Under the supervisor an *unplanned* end with 0 - the last window closed by
        anything but the administrator (Alt+F4, another program's WM_CLOSE, a stray ``Qt.quit()``) - becomes
        ``EXIT_UNEXPECTED_QUIT`` (11): the supervisor restarts the application instead of stopping the kiosk (and
        ``run_kiosk.ps1 -OnStop SignOut`` never signs Windows out for it). After the supervisor's own stop request
        the code is irrelevant and stays 0. A Windows sign-out / shutdown / restart is a planned exit with 0 (booked
        in :meth:`_on_about_to_quit`), so it is no failure and the kiosk stops with the session. Outside a supervisor
        nothing is changed."""
        from ..supervisor import EXIT_STOP, EXIT_UNEXPECTED_QUIT, heartbeat

        if self.planned_exit is not None:
            return self.planned_exit[0]
        if loop_code != EXIT_STOP or not heartbeat.supervised() or heartbeat.stop_requested():
            return int(loop_code)
        _log.error("the event loop ended with code 0 but nobody asked the application to exit (its window was "
                   "closed?): exiting with %d so that the supervisor restarts it", EXIT_UNEXPECTED_QUIT)
        self.exit_code = EXIT_UNEXPECTED_QUIT
        return EXIT_UNEXPECTED_QUIT

    def exec(self) -> int:
        code = self.exit_status(int(self.app.exec()))
        if self._beat_timer is not None:
            self._beat_timer.stop()
            from ..supervisor import heartbeat

            # A fresh watchdog budget for what follows the event loop (release() and interpreter finalization).
            # shutdown() already ran inside app.exec() (aboutToQuit) and beat once itself when it began.
            heartbeat.beat("app", state="idle", mode="exiting")
        return code

    def _teardown_beat(self) -> None:
        """One heartbeat at the start of :meth:`shutdown` (supervised only): in Qt 6 ``aboutToQuit`` - and with it
        ``shutdown`` - runs inside ``app.exec()``, after the last 250 ms timer beat, so it gets a full
        ``kiosk.watchdog_s`` of its own; a teardown stuck longer is killed."""
        if self._beat_timer is None:
            return
        try:
            from ..supervisor import heartbeat

            heartbeat.beat("app", state="idle", mode="exiting")
        except Exception:  # noqa: BLE001 - a lost beat only shortens the budget
            _log.debug("teardown beat failed", exc_info=True)

    def shutdown(self) -> None:
        """Stop the link and the simulator (idempotent)."""
        if getattr(self, "_stopped", False):
            return
        self._stopped = True
        self._teardown_beat()
        t0 = time.perf_counter()
        if self._memory_timer is not None:
            self._memory_timer.stop()
        if self.display_fit is not None:
            try:
                self.display_fit.shutdown()
            except RuntimeError:  # already deleted with its parent
                pass
        if self.link is not None:
            self.link.stop()
        if self.kiosk is not None:
            self.kiosk.shutdown()
        if self.audio is not None:
            self.audio.stop()
        if self._tuned:
            try:
                from ..platform import win as winplat

                winplat.restore_process()
            except Exception:  # noqa: BLE001
                pass
            self._tuned = False
        _log.info("application stopped in %.0f ms", (time.perf_counter() - t0) * 1000)

    def release(self) -> None:
        """Destroy the QML engine (and with it every screen) while the state singletons are still alive, before the
        application object goes away (R7 13.10). Otherwise bindings re-evaluate against deleted singletons."""
        import shiboken6

        win = self.window
        if win is not None and shiboken6.isValid(win):
            win.close()
        self._has_window = False
        if self.engine is not None:
            if shiboken6.isValid(self.engine):
                shiboken6.delete(self.engine)
            self.engine = None


def _preview_size(spec: str, avail_w: int, avail_h: int, rotation: int) -> tuple[int, int]:
    """Window size for ``--preview``: "" fits the tower aspect into 92 % of the monitor height; "WxH" is literal."""
    if spec:
        try:
            w, h = (int(v) for v in spec.lower().split("x"))
            return max(64, w), max(64, h)
        except ValueError:
            _log.warning("--preview %r is not WxH; fitting the tower aspect instead", spec)
    if rotation in (90, 270):
        w = int(avail_w * 0.92)
        return w, int(round(w * CANVAS_W / CANVAS_H))
    h = int(avail_h * 0.92)
    return int(round(h * CANVAS_W / CANVAS_H)), h


FALLBACK_QML = """
import QtQuick
import QtQuick.Window
import Posekiosk.Native

Window {
    width: 501; height: 1440; visible: false; color: "#09080D"
    Column {
        anchors.centerIn: parent
        spacing: 24
        Text { anchors.horizontalCenter: parent.horizontalCenter; text: I18n.revision, I18n.t("app.wordmark")
               color: "#FFFFFF"; font.pixelSize: 64; font.weight: Font.Black }
        Text { anchors.horizontalCenter: parent.horizontalCenter; text: Kiosk.mode
               color: "#E2C285"; font.pixelSize: 32 }
    }
}
"""


def run(options: Options) -> int:
    """Build, run and tear down the application; returns the process exit code."""
    ctx = AppContext(options).build()
    code = ctx.exec()
    ctx.shutdown()
    ctx.release()
    return code


__all__ = ["Options", "AppContext", "run", "register_types", "load_fonts", "qt_message_handler", "qt_messages",
           "qt_message_counts", "BENIGN_QT_MESSAGES", "QML_DIR", "MAIN_QML"]
